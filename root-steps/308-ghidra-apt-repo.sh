#!/usr/bin/env bash
# 308 - Ghidra through apt: a local apt repository that builds every new Ghidra release by itself (2026-12-02;
#   Jordan: "Can you make an auto updater for my zip ghidra installation" / "could you add it to my standard apt
#   package manager").
# Why: Ghidra 12.2 runs from the official zip in ~/Applications/ghidra_12.2_PUBLIC (the snap was the first try, see
#   307). Release zips have no linux_arm_64 natives (decompile, sleigh, demanglers, lzfse), so Jordan built them with
#   gradle buildNatives (~8 min). Nothing updates that copy.
# What it does (stops at the first problem; PROGRESS.md STARTING/DONE; CHANGELOG.md line at the end):
#   1. Installs root-owned copies of ~/alta-npu/system/ghidra-apt/: /usr/local/lib/ghidra-apt/ghidra-apt-{build,publish},
#      /etc/systemd/system/ghidra-apt-update.{service,timer}, /etc/apt/sources.list.d/ghidra-local.sources
#      (file:/var/local/ghidra-apt, Trusted: yes; the directory is root-owned 755, only root writes it).
#   2. Runs ghidra-apt-update.service once (~15 min, its log is shown):
#      - build, as a throwaway systemd DynamicUser (no /home, writes only /var/lib/ghidra-apt), nice 19, 2 workers:
#        GitHub latest release -> zip -> SHA-256 vs GitHub's asset digest -> gradle buildNatives -> natives moved
#        to <module>/os/linux_arm_64 -> launch.properties JAVA_HOME_OVERRIDE = /usr/lib/jvm/java-<java.min>-openjdk-arm64
#        -> .deb "ghidra" <ver>+<date>-1: /opt/ghidra, /usr/bin/ghidra, /usr/bin/ghidra-analyzeHeadless, menu entry,
#        icon; Depends openjdk-<java.min>-jdk.
#      - publish, as root: checks the .deb (no maintainer scripts, only those paths, plain root-owned files, nothing
#        setuid), copies it to /var/local/ghidra-apt (newest 2 kept), writes Packages/Release, apt update for it.
#   3. apt-get install ghidra; moves Jordan's menu entry ~/.local/share/applications/ghidra.desktop (it starts the
#      zip copy and would hide the package's entry) to ghidra.desktop.pre-308.
#   4. Enables ghidra-apt-update.timer: 30 min after boot, then every 24 h of uptime (+ up to 1 h random delay).
#      A new release then shows up as an ordinary upgrade: sudo apt upgrade, or Software Updater.
# Not touched: ~/Applications/ghidra_12.2_PUBLIC (898 MB) and ~/Downloads/ghidra-12.2-zip (570 MB): delete them by
#   hand once the apt copy works. Ghidra's settings (~/.config/ghidra/ghidra_12.2_PUBLIC) carry over: same version.
# Risk: low. New files and one apt source; no existing system file changes. Root installs what the build makes from
#   GitHub's zip, as with any package; the publish checks stop a bad build from running code as root at install
#   time. Needs ~2.5 GB free on / during a build, ~1.2 GB kept (2 .debs). A build uses 2 cores for ~10 min.
# Run:    sudo bash ~/alta-npu/root-steps/308-ghidra-apt-repo.sh
# Revert: sudo systemctl disable --now ghidra-apt-update.timer; sudo apt-get remove ghidra
#         sudo rm -rf /etc/systemd/system/ghidra-apt-update.service /etc/systemd/system/ghidra-apt-update.timer \
#           /usr/local/lib/ghidra-apt /etc/apt/sources.list.d/ghidra-local.sources /var/local/ghidra-apt \
#           /var/lib/private/ghidra-apt /var/lib/ghidra-apt
#         sudo systemctl daemon-reload
#         mv ~/.local/share/applications/ghidra.desktop.pre-308 ~/.local/share/applications/ghidra.desktop
# Verify: apt policy ghidra (Installed = Candidate, from file:/var/local/ghidra-apt); ghidra (opens 12.2);
#         systemctl list-timers ghidra-apt-update.timer; journalctl -u ghidra-apt-update
#         Check now: sudo systemctl start ghidra-apt-update.service ; /usr/local/lib/ghidra-apt/ghidra-apt-build --check
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
SRC=$here/system/ghidra-apt
LIB=/usr/local/lib/ghidra-apt
REPO=/var/local/ghidra-apt
SOURCES=/etc/apt/sources.list.d/ghidra-local.sources
U=$(stat -c %U "$here")
prog() { "$here/scripts/progress" 308 "$@" || true; }
fail() { prog FAILED "$*"; echo "308: FAILED: $*" >&2; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "308: run it with sudo" >&2; exit 1; }

# ---- 0. checks ----------------------------------------------------------------------------------------------
for t in curl jq unzip gcc g++ make dpkg-deb apt-ftparchive python3 sha256sum; do
  command -v "$t" > /dev/null || fail "$t is missing"
done
for f in ghidra-apt-build ghidra-apt-publish ghidra-apt-update.service ghidra-apt-update.timer ghidra-local.sources; do
  [ -f "$SRC/$f" ] || fail "$SRC/$f is missing"
done
[ "$(df --output=avail -k / | tail -1)" -gt 3000000 ] || fail "under 3 GB free on /"
if grep -q 'ok installed' <<< "$(dpkg-query -W -f '${Status}' ghidra 2> /dev/null || true)"; then
  fail "a ghidra package is already installed ($(dpkg-query -W -f '${Version}' ghidra)); nothing changed"
fi
prog STARTING "Ghidra local apt repo (/var/local/ghidra-apt) + ghidra-apt-update.timer; first build of the latest release"

# ---- 1. install the updater ---------------------------------------------------------------------------------
install -d -m 755 -o root -g root "$LIB" "$REPO"
install -m 755 -o root -g root "$SRC/ghidra-apt-build" "$SRC/ghidra-apt-publish" "$LIB/"
install -m 644 -o root -g root "$SRC/ghidra-apt-update.service" "$SRC/ghidra-apt-update.timer" /etc/systemd/system/
install -m 644 -o root -g root "$SRC/ghidra-local.sources" "$SOURCES"
systemctl daemon-reload
echo "308: updater installed"

# ---- 2. first build -----------------------------------------------------------------------------------------
echo "308: first build (download ~570 MB, native build ~10-15 min); its log:"
journalctl -f -n 0 -o cat -u ghidra-apt-update.service &
jp=$!
trap 'kill $jp 2> /dev/null || true' EXIT
systemctl start ghidra-apt-update.service || fail "first build failed: journalctl -u ghidra-apt-update"
sleep 2
kill $jp 2> /dev/null || true

# ---- 3. install the package ---------------------------------------------------------------------------------
grep -q "file:$REPO" <<< "$(apt-cache policy ghidra)" || fail "apt does not see the package in $REPO (apt-cache policy ghidra)"
DEBIAN_FRONTEND=noninteractive apt-get install -y ghidra || fail "apt-get install ghidra"
for f in /opt/ghidra/ghidraRun /opt/ghidra/Ghidra/Features/Decompiler/os/linux_arm_64/decompile /usr/bin/ghidra; do
  [ -x "$f" ] || fail "$f missing after install"
done
d=$(getent passwd "$U" | cut -d: -f6)/.local/share/applications/ghidra.desktop
if [ -f "$d" ] && grep -q 'Applications/ghidra_' "$d"; then
  runuser -u "$U" -- mv "$d" "$d.pre-308"
  echo "308: moved $d to ghidra.desktop.pre-308 (the menu now starts /usr/bin/ghidra)"
fi

# ---- 4. timer -----------------------------------------------------------------------------------------------
systemctl enable --now ghidra-apt-update.timer
systemctl list-timers ghidra-apt-update.timer --no-pager || true

# ---- 5. record ----------------------------------------------------------------------------------------------
v=$(dpkg-query -W -f '${Version}' ghidra)
printf '| %s | Ghidra via apt (root step 308, Jordan: "make an auto updater for my zip ghidra installation" / "add it to my standard apt package manager") | ghidra %s installed from the local repo file:/var/local/ghidra-apt (/etc/apt/sources.list.d/ghidra-local.sources, Trusted: yes, root-owned). ghidra-apt-update.timer (30 min after boot, then every 24 h) builds new GitHub releases as a DynamicUser (SHA-256 vs GitHub digest, arm64 natives built, /opt/ghidra) and publishes them as root after checking the .deb; upgrades arrive with apt upgrade. ~/.local/share/applications/ghidra.desktop -> .pre-308; the zip copy in ~/Applications is left. Revert: see the step header |\n' \
  "$(date +%F)" "$v" >> "$here/CHANGELOG.md"
prog DONE "ghidra $v installed from the local apt repo; ghidra-apt-update.timer enabled"
echo "308: done. Ghidra $v: start it from the menu or with 'ghidra'. New releases arrive with 'sudo apt upgrade'."
echo "308: the zip copy (~/Applications/ghidra_12.2_PUBLIC) and ~/Downloads/ghidra-12.2-zip can go once you're happy."
