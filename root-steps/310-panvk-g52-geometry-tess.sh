#!/usr/bin/env bash
# 310 - replace the system Vulkan driver from root step 309 (g52-geometry at 7db7eb171733, step 0 layer fixes) with
# g52-geometry at 158391293ccc = steps 1-7: geometry shaders, multi-draw indirect and tessellation on the Mali-G52,
# and switch the geometry and tessellation features ON for every login.
# Jordan's request 2026-12-15: "Make the install system wide steam and all for all upgrades".
#
# Commits since 309 (all on branch g52-geometry, nothing pushed): steps 1-5 (geometry shaders through src/poly compute,
# 2026-12-13/14), 09e91502d521 (step 6: PANVK_G52_GEOMETRY opt-in switch), 632681fa1757 (7a: multiDrawIndirect on v7,
# always on), 158391293ccc (7b-7e: PANVK_G52_TESSELLATION opt-in switch; also fixes two upstream JM bugs: meta ops
# dropping the TCS/TES and the varying relink after a vertex-shader-only change).
#
# What it does:
#  1. Replaces ONE file, /usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so, with the staged release build
#     ~/Documents/AI_Projects/mesa-panvk-step7/stage-arm64 (clean worktree at 158391293ccc, prefix /usr/local, asserts
#     off, same build options as steps 260-309, panvk13/build-step7-release.sh). The ICD json and the two drirc files
#     must be byte-identical to the installed ones (checked; they are left alone). The old library is saved in
#     /var/backups/alta-310/ first. The new library's sha256 is pinned below: a rebuilt (untested) stage is refused.
#  2. Turns the two opt-in switches on for every login, in its own block/file (step 260's are not touched):
#       /etc/environment                          (pam_env: GDM/GNOME, xrdp, ssh logins)
#       /etc/environment.d/91-alta-panvk-g52.conf (systemd user manager: GNOME session apps, user services)
#     PANVK_G52_GEOMETRY=1      -> geometryShader + GS limits (Vulkan minimums)
#     PANVK_G52_TESSELLATION=1  -> tessellationShader + limits (Vulkan minimums)
#     Steam's x86 copies read the same variables (they reach Steam through the session like
#     PAN_I_WANT_A_BROKEN_VULKAN_DRIVER does). --switches-off removes only these two.
#
# Tested before writing this step: see the "Tested" lines printed by --check and panvk13/GEOMETRY-STEPS-2-6.md (log
# 2026-12-15): the same source (asserts on) changed 0 of 5935 CTS results with the switches off, with geometry on and
# with geometry + tessellation on; geometry/tessellation CTS lists 0 failures; test/gs and test/tess all pass; 0 GPU
# faults. The staged release library itself was tested through a temporary ICD before its sha256 was pinned.
# The staged library (sha256 7a594b48..., 0 build warnings), 2026-12-15, panvk13/test-stage-arm64.sh, NPU guard:
#   switches off: geometryShader/tessellationShader false, multiDrawIndirect true, vk13_test ALL PASS;
#   switches on: all three true, vk13_test ALL PASS; fp16_test + fp16_strict PASS; probe_test 13 PASS 0 FAIL;
#   nullrp_test direct + indirect at 1/4/16 layers 262656 samples (correct); test/gs direct + indirect all pass
#   (2 KNOWN upstream instancing cases); test/tess 14/14; 0 GPU faults. ICD + drirc byte-identical to /usr/local.
#
# When it applies: the library at once, for programs started afterwards (running ones keep the old copy mapped);
# the switches at the next login (log out and back in; no reboot needed).
# Not affected: OpenGL (Ubuntu's panfrost), the NPU. Steam's x86 copies are installed separately (no root:
# ~/Documents/AI_Projects/x86-mesa-panvk/install-x86-panvk.sh).
#
# Run:     sudo bash ~/alta-npu/root-steps/310-panvk-g52-geometry-tess.sh
#          bash ~/alta-npu/root-steps/310-panvk-g52-geometry-tess.sh --check          (no root: show what it would do)
# Verify (after logging back in, in a new terminal):
#          vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverInfo"  -> Mali-G52 MC2, Mesa 27.0.0-devel (git-158391293c)
#          vulkaninfo 2>/dev/null | grep -E "geometryShader|tessellationShader|multiDrawIndirect"   -> all three = true
#          ~/Documents/AI_Projects/panvk13/check.sh                                       -> check.sh: ALL PASS
# Revert:  sudo bash ~/alta-npu/root-steps/310-panvk-g52-geometry-tess.sh --revert        (309's library back, switches off)
#          sudo bash ~/alta-npu/root-steps/310-panvk-g52-geometry-tess.sh --switches-off  (keep the library, features off)
set -euo pipefail

ST=/home/jordan/Documents/AI_Projects/mesa-panvk-step7/stage-arm64/usr/local
OLDST=/home/jordan/Documents/AI_Projects/mesa-panvk-step0/stage-arm64/usr/local   # step 309's stage (fallback for --revert)
LIB=lib/aarch64-linux-gnu/libvulkan_panfrost.so
SAME=(share/vulkan/icd.d/panfrost_icd.aarch64.json
      share/drirc.d/00-mesa-defaults.conf
      share/drirc.d/00-panvk-defaults.conf)
NEW_SHA=7a594b48f4fb554e3b942790810d0509cf8c5b7377077c0049cd97524159d28f          # git-158391293c, tested 2026-12-15
OLD_SHA=bf5535fd3bdf836bc08cf0d81ea106f2a0d619688a54a9469c265216dec8fa31          # git-7db7eb1717 (step 309)
BK=/var/backups/alta-310
OLDBK=$BK/libvulkan_panfrost.so.git-7db7eb1717
UB=/usr/share/vulkan/icd.d/panfrost_icd.json
ENVF=/etc/environment
ENVD=/etc/environment.d/91-alta-panvk-g52.conf
BEGIN='# alta root step 310 (begin): panvk geometry + tessellation on, see ~/alta-npu/root-steps/310-*'
END='# alta root step 310 (end)'
VARS='PANVK_G52_GEOMETRY=1
PANVK_G52_TESSELLATION=1'

sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
name() {
  case "$1" in
    "$NEW_SHA") echo "steps 1-7 git-158391293c" ;;
    "$OLD_SHA") echo "step 0 layer fixes git-7db7eb1717 (step 309)" ;;
    "") echo "missing" ;;
    *) echo "unknown build" ;;
  esac
}

state() {
  local cur; cur=$(sha "/usr/local/$LIB")
  echo "Installed: /usr/local/$LIB = $(name "$cur") ($(echo "$cur" | cut -c1-16))"
  echo "Staged:    $ST/$LIB = $(name "$(sha "$ST/$LIB")")"
  echo "Backup:    $([ -f "$OLDBK" ] && echo "$OLDBK" || echo none)"
  for f in "${SAME[@]}"; do
    if [ "$(sha "$ST/$f")" = "$(sha "/usr/local/$f")" ]; then echo "  same in both: /usr/local/$f"; else echo "  DIFFERS: /usr/local/$f"; fi
  done
  echo "Step 260 diversion: $(dpkg-divert --list "$UB" 2>/dev/null | grep -q . && echo present || echo MISSING)"
  echo "Switches: $ENVF block $(grep -q '^# alta root step 310 (begin)' "$ENVF" && echo present || echo absent), $ENVD $([ -f "$ENVD" ] && echo present || echo absent)"
}

switches_off() {
  sed -i "/^# alta root step 310 (begin)/,/^# alta root step 310 (end)/d" "$ENVF"
  rm -f "$ENVD"
  echo "Switches removed from $ENVF and $ENVD (takes effect at the next login)."
}
switches_on() {
  [ -f "$ENVF.alta-310.bak" ] || cp -a "$ENVF" "$ENVF.alta-310.bak"
  sed -i "/^# alta root step 310 (begin)/,/^# alta root step 310 (end)/d" "$ENVF"
  printf '%s\n%s\n%s\n' "$BEGIN" "$VARS" "$END" >> "$ENVF"
  printf '%s\n%s\n' "$BEGIN" "$VARS" > "$ENVD"
  chmod 644 "$ENVD"
  echo "Switches set in $ENVF (backup $ENVF.alta-310.bak) and $ENVD (takes effect at the next login)."
}

case "${1:-install}" in
--check)
  state
  printf '\nWould: save the current library to %s, replace /usr/local/%s with the staged steps 1-7 build,\n' "$BK" "$LIB"
  printf 'and add to %s and %s:\n%s\n' "$ENVF" "$ENVD" "$VARS"
  exit 0 ;;
install|--revert|--switches-off|--switches-on) ;;
*) echo "usage: $0 [--check|--revert|--switches-off|--switches-on]"; exit 1 ;;
esac
[ "$(id -u)" = 0 ] || { echo "Run with sudo (or --check)."; exit 1; }

case "${1:-install}" in
--switches-off) switches_off; state; exit 0 ;;
--switches-on)  switches_on;  state; exit 0 ;;
esac

put() {  # copy to a temp name, then rename: running programs keep their mapped copy
  install -m 644 "$1" "/usr/local/$LIB.alta-tmp"
  mv -f "/usr/local/$LIB.alta-tmp" "/usr/local/$LIB"
}

if [ "${1:-install}" = --revert ]; then
  src=$OLDBK
  [ "$(sha "$src")" = "$OLD_SHA" ] || src="$OLDST/$LIB"
  [ "$(sha "$src")" = "$OLD_SHA" ] || { echo "No copy of the 7db7eb1717 library with the expected checksum found."; exit 1; }
  put "$src"
  echo "Reverted: /usr/local/$LIB is step 309's 7db7eb1717 build again (from $src)."
  switches_off
  state
  exit 0
fi

# Preconditions: step 260 in place, the stage is the tested build, the other files really are identical.
[ "$NEW_SHA" != PIN_AFTER_TEST ] || { echo "This step is not finished: the tested library's sha256 is not pinned yet."; exit 1; }
[ -n "$(dpkg-divert --list "$UB")" ] && [ -f "/usr/local/${SAME[0]}" ] \
  || { echo "Root step 260 is not in place (no diversion or no /usr/local ICD). Run 260 first."; exit 1; }
[ "$(sha "$ST/$LIB")" = "$NEW_SHA" ] \
  || { echo "Staged library is not the tested build (sha256 differs). Re-test and update NEW_SHA first."; exit 1; }
for f in "${SAME[@]}"; do
  [ "$(sha "$ST/$f")" = "$(sha "/usr/local/$f")" ] || { echo "/usr/local/$f differs from the stage; this step only swaps the library."; exit 1; }
done

cur=$(sha "/usr/local/$LIB")
if [ "$cur" = "$NEW_SHA" ]; then
  echo "Library already installed."
else
  install -d -m 755 "$BK"
  if [ "$cur" = "$OLD_SHA" ]; then
    [ -f "$OLDBK" ] || install -m 644 "/usr/local/$LIB" "$OLDBK"
  else
    echo "Note: the installed library is an unknown build; saving it as $BK/libvulkan_panfrost.so.unknown-$cur"
    install -m 644 "/usr/local/$LIB" "$BK/libvulkan_panfrost.so.unknown-$cur"
  fi
  put "$ST/$LIB"
  [ "$(sha "/usr/local/$LIB")" = "$NEW_SHA" ] || { echo "Copy check failed!"; exit 1; }
  echo "Installed the steps 1-7 driver (git-158391293c) into /usr/local."
fi
switches_on
state
echo
echo "Log out and back in for the switches. Then: vulkaninfo checks above, and panvk13/check.sh."
