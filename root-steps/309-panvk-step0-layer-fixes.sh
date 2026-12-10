#!/usr/bin/env bash
# 309 - replace the system Vulkan driver from root step 270 (Jordan's fp16 branch, git-0a219dbe19) with branch
# g52-geometry at 7db7eb171733 = the same driver plus six commits written by Jordan (all Assisted-by: LLM):
#   98078162e4  panvk: Pass the VS image attribute-buffer offset as an index          (2026-11-28)
#   bcecec8462  panvk: Re-emit the VS descriptor copy job on every draw that needs it  (2026-11-28)
#   4ecf35b77a  panvk/jm: Draw once when multiview is off and the VS omits gl_Layer     (2026-12-08)
#   7db7eb1717  panvk/jm: Skip fragment jobs for unused layers in attachmentless batches (2026-12-08)
#   3c331c3708  pan: Align the 64-bit members of pan_shader_info                      (2026-11-27)
#   349a9c9dd0  pan/bi: Align printf_buffer_address in the precompiled kernel sysvals  (2026-11-27)
# (the last two fix the 32-bit x86 builds; on arm64 those members were already 8-byte aligned).
# Jordan's request 2026-12-09: "You can install step 0".
#
# What it does:
#   Replaces ONE file, /usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so, with the staged release build
#   ~/Documents/AI_Projects/mesa-panvk-step0/stage-arm64 (clean worktree at 7db7eb171733, prefix /usr/local, asserts off,
#   same build options as steps 260/270). The ICD json and the two drirc files are byte-identical to the installed ones;
#   the script checks that and leaves them alone. The old library is saved in /var/backups/alta-309/ first.
#   The new library's sha256 is pinned below: a rebuilt (untested) stage is refused.
#
# Tested before writing this step (the staged library itself, through a temporary ICD, under the NPU guard, 2026-12-09):
#   test/vk13_test ALL PASS; fp16_test PASS; fp16_strict PASS; dxvk-probe probe_test 13 PASS 0 FAIL;
#   nullrp_test 1/4/16 layers direct + indirect: 262656 samples (correct); 16384x16384 x 256 layers 46.6 ms, correct;
#   no GPU faults. The same source (asserts on) changed 0 of 5935 CTS results against the bcecec8462 baseline, and its
#   32-bit x86 build ran Portal 2's sp_a1_intro2 (which used to hang the GPU) with 0 faults on 2026-12-08.
#
# When it applies: for Vulkan programs started afterwards (running ones keep the old copy mapped). No logout needed.
# What changes for programs: draws without gl_Layer land only in layer 0 (they were drawn into every layer), and
#   attachment-less layered passes no longer run one fragment job per layer (no more GPU timeouts there). VS image and
#   texel-buffer descriptors are right on every draw. Not affected: OpenGL (Ubuntu's panfrost), the Steam snap's x86
#   copies (~/Documents/AI_Projects/x86-mesa-panvk), the NPU.
#
# Run:     sudo bash ~/alta-npu/root-steps/309-panvk-step0-layer-fixes.sh
#          bash ~/alta-npu/root-steps/309-panvk-step0-layer-fixes.sh --check      (no root: show what it would do)
# Verify (new terminal):
#          vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverInfo"  -> Mali-G52 MC2, Mesa 27.0.0-devel (git-7db7eb1717)
#          ~/Documents/AI_Projects/panvk13/check.sh                            -> check.sh: ALL PASS
# Revert:  sudo bash ~/alta-npu/root-steps/309-panvk-step0-layer-fixes.sh --revert   (puts the 0a219dbe19 library back)
set -euo pipefail

ST=/home/jordan/Documents/AI_Projects/mesa-panvk-step0/stage-arm64/usr/local
OLDST=/home/jordan/Documents/AI_Projects/mesa-panvk-fp16/stage-arm64/usr/local    # step 270's stage (fallback for --revert)
LIB=lib/aarch64-linux-gnu/libvulkan_panfrost.so
SAME=(share/vulkan/icd.d/panfrost_icd.aarch64.json
      share/drirc.d/00-mesa-defaults.conf
      share/drirc.d/00-panvk-defaults.conf)
NEW_SHA=bf5535fd3bdf836bc08cf0d81ea106f2a0d619688a54a9469c265216dec8fa31   # git-7db7eb1717, tested 2026-12-09
OLD_SHA=ff9bf849dbf240830a7da809795b7e1cf020dd845887f21fb8e167c5169b70e7   # git-0a219dbe19 (step 270)
BK=/var/backups/alta-309
OLDBK=$BK/libvulkan_panfrost.so.git-0a219dbe19
UB=/usr/share/vulkan/icd.d/panfrost_icd.json

sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
name() {
  case "$1" in
    "$NEW_SHA") echo "step 0 layer fixes git-7db7eb1717" ;;
    "$OLD_SHA") echo "fp16 branch git-0a219dbe19 (step 270)" ;;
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
}

case "${1:-install}" in
--check)
  state
  printf '\nWould: save the current library to %s, then replace /usr/local/%s with the staged step 0 build.\n' "$BK" "$LIB"
  exit 0 ;;
install|--revert) ;;
*) echo "usage: $0 [--check|--revert]"; exit 1 ;;
esac
[ "$(id -u)" = 0 ] || { echo "Run with sudo (or --check)."; exit 1; }

put() {  # copy to a temp name, then rename: running programs keep their mapped copy
  install -m 644 "$1" "/usr/local/$LIB.alta-tmp"
  mv -f "/usr/local/$LIB.alta-tmp" "/usr/local/$LIB"
}

if [ "${1:-install}" = --revert ]; then
  src=$OLDBK
  [ "$(sha "$src")" = "$OLD_SHA" ] || src="$OLDST/$LIB"
  [ "$(sha "$src")" = "$OLD_SHA" ] || { echo "No copy of the 0a219dbe19 library with the expected checksum found."; exit 1; }
  put "$src"
  echo "Reverted: /usr/local/$LIB is step 270's 0a219dbe19 build again (from $src)."
  state
  exit 0
fi

# Preconditions: step 260 in place, the stage is the tested build, the other files really are identical.
[ -n "$(dpkg-divert --list "$UB")" ] && [ -f "/usr/local/${SAME[0]}" ] \
  || { echo "Root step 260 is not in place (no diversion or no /usr/local ICD). Run 260 first."; exit 1; }
[ "$(sha "$ST/$LIB")" = "$NEW_SHA" ] \
  || { echo "Staged library is not the tested build (sha256 differs). Re-test and update NEW_SHA first."; exit 1; }
for f in "${SAME[@]}"; do
  [ "$(sha "$ST/$f")" = "$(sha "/usr/local/$f")" ] || { echo "/usr/local/$f differs from the stage; this step only swaps the library."; exit 1; }
done

cur=$(sha "/usr/local/$LIB")
if [ "$cur" = "$NEW_SHA" ]; then echo "Already installed."; state; exit 0; fi
install -d -m 755 "$BK"
if [ "$cur" = "$OLD_SHA" ]; then
  [ -f "$OLDBK" ] || install -m 644 "/usr/local/$LIB" "$OLDBK"
else
  echo "Note: the installed library is an unknown build; saving it as $BK/libvulkan_panfrost.so.unknown-$cur"
  install -m 644 "/usr/local/$LIB" "$BK/libvulkan_panfrost.so.unknown-$cur"
fi
put "$ST/$LIB"
[ "$(sha "/usr/local/$LIB")" = "$NEW_SHA" ] || { echo "Copy check failed!"; exit 1; }
echo "Installed the step 0 driver (git-7db7eb1717) into /usr/local."
state
echo
echo "Done. New Vulkan programs get it now. Check: vulkaninfo --summary ; ~/Documents/AI_Projects/panvk13/check.sh"
