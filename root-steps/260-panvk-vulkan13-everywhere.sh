#!/usr/bin/env bash
# 260 - make Mesa-main panvk (Vulkan 1.3 on the Mali-G52) the Vulkan driver for every program.
# Jordan's decision 2026-11-24 ("use the broken driver for everything"): this deliberately overrides handoff rules
# R8 (gate variable only per command) and R9 (no Mesa build installed system-wide). The handoff text was amended
# the same day.
#
# What it does:
#  1. Copies the staged build ~/Documents/AI_Projects/mesa-panvk/stage-arm64 (upstream Mesa main 8a9009e0482c,
#     27.0.0-devel, NO patches, panvk only) into /usr/local:
#       /usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so
#       /usr/local/share/vulkan/icd.d/panfrost_icd.aarch64.json     (the loader searches /usr/local/share)
#       /usr/local/share/drirc.d/00-mesa-defaults.conf, 00-panvk-defaults.conf   (read only by this build)
#     Nothing under /usr is overwritten. Copies, so it works even without the SD card mounted.
#  2. dpkg-diverts Ubuntu's /usr/share/vulkan/icd.d/panfrost_icd.json to panfrost_icd.json.ubuntu-25.2.8, so the
#     loader stops loading Ubuntu's panvk 25.2.8 (Vulkan 1.0): with the gate variable global it would show the
#     Mali a second time, as a 1.0 device. mesa-vulkan-drivers upgrades write to the diverted name, so it sticks.
#     The file is shared with mesa-vulkan-drivers:armhf, so 32-bit ARM programs lose panvk (none known to use it).
#  3. Sets PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 for every login, in two places:
#       /etc/environment                    (pam_env: GDM/GNOME, xrdp, ssh logins)
#       /etc/environment.d/90-alta-panvk.conf  (systemd user manager: GNOME session apps, user services)
#     plus GSK_RENDERER=ngl (handoff section 11 / lockup cause L4: keep GTK4 drawing with GL. GTK 4.14 on this
#     board already does; this covers newer GTK inside snaps/flatpaks). Delete that line if you want GTK on Vulkan.
#
# When it applies: the driver files at once, for programs started afterwards; the variables at the next login
# (log out and back in; no reboot needed).
# Risk: panvk on v7 is non-conformant (that is why Mesa gates it); every Vulkan program gets it now. Mesa main is a
# development snapshot. Device discovery still opens the NPU's render node briefly (Ubuntu's panvk already did
# that today for every Vulkan program, even when it refused to load); no NPU jobs are sent.
#
# Run:     sudo bash ~/alta-npu/root-steps/260-panvk-vulkan13-everywhere.sh
#          bash ~/alta-npu/root-steps/260-panvk-vulkan13-everywhere.sh --check     (no root: show what it would do)
# Verify (after logging back in, in a new terminal):
#          vulkaninfo --summary        -> ONE GPU: Mali-G52 MC2, apiVersion 1.3.368, Mesa 27.0.0-devel (git-8a9009e048)
#          ~/Documents/AI_Projects/panvk13/check.sh                     -> check.sh: ALL PASS
# Revert:  sudo bash ~/alta-npu/root-steps/260-panvk-vulkan13-everywhere.sh --revert   (then log out and in)
set -euo pipefail

ST=/home/jordan/Documents/AI_Projects/mesa-panvk/stage-arm64/usr/local
FILES=(lib/aarch64-linux-gnu/libvulkan_panfrost.so
       share/vulkan/icd.d/panfrost_icd.aarch64.json
       share/drirc.d/00-mesa-defaults.conf
       share/drirc.d/00-panvk-defaults.conf)
UB=/usr/share/vulkan/icd.d/panfrost_icd.json
DIV=/usr/share/vulkan/icd.d/panfrost_icd.json.ubuntu-25.2.8
ENVF=/etc/environment
ENVD=/etc/environment.d/90-alta-panvk.conf
BEGIN='# alta root step 260 (begin): Mesa-main panvk for everything, see ~/alta-npu/root-steps/260-*'
END='# alta root step 260 (end)'
VARS='PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1
GSK_RENDERER=ngl'

state() {
  echo "Staged build:"
  for f in "${FILES[@]}"; do
    if [ -f "$ST/$f" ]; then echo "  $(sha256sum "$ST/$f" | cut -c1-16)  $ST/$f"; else echo "  MISSING $ST/$f"; fi
  done
  echo "Installed in /usr/local:"
  for f in "${FILES[@]}"; do [ -f "/usr/local/$f" ] && echo "  /usr/local/$f" || echo "  (none) /usr/local/$f"; done
  echo "Diversion: $(dpkg-divert --list "$UB" 2>/dev/null || true)"
  [ -n "$(dpkg-divert --list "$UB" 2>/dev/null)" ] || echo "  (none: Ubuntu's panvk ICD is active)"
  echo "$ENVF block: $(grep -c '^# alta root step 260' "$ENVF" 2>/dev/null || true) marker line(s)"
  echo "$ENVD: $([ -f "$ENVD" ] && echo present || echo absent)"
}

case "${1:-install}" in
--check)
  state
  printf '\nWould: copy the 4 staged files into /usr/local, divert %s -> %s,\nappend to %s and write %s:\n%s\n' \
    "$UB" "$DIV" "$ENVF" "$ENVD" "$VARS"
  exit 0 ;;
install|--revert) ;;
*) echo "usage: $0 [--check|--revert]"; exit 1 ;;
esac
[ "$(id -u)" = 0 ] || { echo "Run with sudo (or --check)."; exit 1; }

if [ "${1:-install}" = --revert ]; then
  for f in "${FILES[@]}"; do rm -f "/usr/local/$f"; done
  rmdir --ignore-fail-on-non-empty /usr/local/share/vulkan/icd.d /usr/local/share/vulkan /usr/local/share/drirc.d \
        /usr/local/lib/aarch64-linux-gnu 2>/dev/null || true
  if [ -n "$(dpkg-divert --list "$UB")" ]; then
    dpkg-divert --local --rename --divert "$DIV" --remove "$UB"
  fi
  sed -i "/^# alta root step 260 (begin)/,/^# alta root step 260 (end)/d" "$ENVF"
  rm -f "$ENVD"
  echo "Reverted: Ubuntu's panvk 25.2.8 is the Vulkan driver again, variables gone at the next login."
  state
  exit 0
fi

for f in "${FILES[@]}"; do [ -f "$ST/$f" ] || { echo "Staged file missing: $ST/$f"; exit 1; }; done
grep -q '"library_path": "/usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so"' "$ST/share/vulkan/icd.d/panfrost_icd.aarch64.json" \
  || { echo "Staged ICD does not point at /usr/local; rebuild the stage."; exit 1; }

# 1. driver files (copy to a temp name, then rename: running programs keep their mapped copy)
for f in "${FILES[@]}"; do
  install -d -m 755 "$(dirname "/usr/local/$f")"
  install -m 644 "$ST/$f" "/usr/local/$f.alta-tmp"
  mv -f "/usr/local/$f.alta-tmp" "/usr/local/$f"
done
echo "Installed Mesa-main panvk into /usr/local."

# 2. hide Ubuntu's panvk ICD
if [ -z "$(dpkg-divert --list "$UB")" ]; then
  dpkg-divert --local --rename --divert "$DIV" --add "$UB"
else
  echo "Ubuntu's ICD already diverted."
fi

# 3. variables for every login
[ -f "$ENVF.alta-260.bak" ] || cp -a "$ENVF" "$ENVF.alta-260.bak"
sed -i "/^# alta root step 260 (begin)/,/^# alta root step 260 (end)/d" "$ENVF"
printf '%s\n%s\n%s\n' "$BEGIN" "$VARS" "$END" >> "$ENVF"
printf '%s\n%s\n' "$BEGIN" "$VARS" > "$ENVD"
chmod 644 "$ENVD"
echo "Set the variables in $ENVF (backup $ENVF.alta-260.bak) and $ENVD."

state
echo
echo "Done. Log out and back in, then: vulkaninfo --summary  and  ~/Documents/AI_Projects/panvk13/check.sh"
