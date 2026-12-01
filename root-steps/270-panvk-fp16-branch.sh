#!/usr/bin/env bash
# 270 - replace the system Vulkan driver from root step 260 (Mesa main 8a9009e048) with Jordan's fp16 branch build
# (branch panvk-fp16 = the same 8a9009e0482c plus two commits written by Jordan, both Assisted-by: LLM):
#   bce5c9180c  panvk: Advertise shaderFloat16 on Bifrost v7            (shaderFloat16 + shaderFmaFloat16 for v7)
#   0a219dbe19  pan/bi: Flush fp16 denormals in f16<->f32 conversions on Bifrost
# Jordan's request 2026-11-27: "install the fp16 branch driver system-wide".
#
# What it does:
#   Replaces ONE file, /usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so, with the staged build
#   ~/Documents/AI_Projects/mesa-panvk-fp16/stage-arm64 (prefix /usr/local, same build options as step 260).
#   The other three files step 260 installed (ICD json, 00-mesa-defaults.conf, 00-panvk-defaults.conf) are
#   byte-identical in the new build; the script checks that and leaves them alone. The old library is saved in
#   /var/backups/alta-270/ first. Step 260's diversion of Ubuntu's ICD and the login variables stay as they are.
#   The new library's sha256 is pinned below: a rebuilt (untested) stage is refused.
#
# Tested before writing this step (the staged library itself, through a temporary ICD, under the NPU guard):
#   test/vk13_test ALL PASS; test/fp16/fp16_test PASS (shaderFloat16 1); Vulkan CTS 1.4.7.0 smoke list + the 18
#   former failures: 49 Pass, 7 NotSupported. Same source as the full CTS run (72413 fp16 tests, 0 Fail; 7399
#   fp32/fp64 float-controls tests identical to the 8a9009e048 driver). Notes: panvk13/FP16.md, vk-cts/README.md.
#
# When it applies: for Vulkan programs started afterwards (running ones keep the old copy mapped). No logout needed.
# What changes for programs: the Mali now reports shaderFloat16 and VK_KHR_shader_fma's shaderFmaFloat16, so Vulkan
#   programs that check for fp16 may start using fp16 shaders (e.g. compute libraries such as llama.cpp's or ncnn's
#   Vulkan backends). Everything else is the same driver. Not affected: OpenGL (Ubuntu's panfrost 25.2.8), the
#   x86 copy in the Steam snap (~/Documents/AI_Projects/x86-mesa-panvk, still 8a9009e048), the NPU.
#
# Run:     sudo bash ~/alta-npu/root-steps/270-panvk-fp16-branch.sh
#          bash ~/alta-npu/root-steps/270-panvk-fp16-branch.sh --check      (no root: show what it would do)
# Verify (new terminal):
#          vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverInfo"  -> Mali-G52 MC2, Mesa 27.0.0-devel (git-0a219dbe19)
#          vulkaninfo 2>/dev/null | grep -m1 shaderFloat16                     -> shaderFloat16 = true
#          ~/Documents/AI_Projects/panvk13/check.sh                            -> check.sh: ALL PASS
# Revert:  sudo bash ~/alta-npu/root-steps/270-panvk-fp16-branch.sh --revert   (puts the 8a9009e048 library back)
set -euo pipefail

ST=/home/jordan/Documents/AI_Projects/mesa-panvk-fp16/stage-arm64/usr/local
OLDST=/home/jordan/Documents/AI_Projects/mesa-panvk/stage-arm64/usr/local    # step 260's stage (fallback for --revert)
LIB=lib/aarch64-linux-gnu/libvulkan_panfrost.so
SAME=(share/vulkan/icd.d/panfrost_icd.aarch64.json
      share/drirc.d/00-mesa-defaults.conf
      share/drirc.d/00-panvk-defaults.conf)
NEW_SHA=ff9bf849dbf240830a7da809795b7e1cf020dd845887f21fb8e167c5169b70e7   # git-0a219dbe19, tested 2026-11-27
OLD_SHA=4575485789031757257c5e7d5941708039a4e8b0b13a749e57a70cbea00a0a1d   # git-8a9009e048 (step 260)
BK=/var/backups/alta-270
UB=/usr/share/vulkan/icd.d/panfrost_icd.json

sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
name() {
  case "$1" in
    "$NEW_SHA") echo "fp16 branch git-0a219dbe19" ;;
    "$OLD_SHA") echo "step 260 build git-8a9009e048" ;;
    "") echo "missing" ;;
    *) echo "unknown build" ;;
  esac
}

state() {
  local cur; cur=$(sha "/usr/local/$LIB")
  echo "Installed: /usr/local/$LIB = $(name "$cur") ($(echo "$cur" | cut -c1-16))"
  echo "Staged:    $ST/$LIB = $(name "$(sha "$ST/$LIB")")"
  echo "Backup:    $([ -f "$BK/libvulkan_panfrost.so.git-8a9009e048" ] && echo "$BK/libvulkan_panfrost.so.git-8a9009e048" || echo none)"
  for f in "${SAME[@]}"; do
    if [ "$(sha "$ST/$f")" = "$(sha "/usr/local/$f")" ]; then echo "  same in both: /usr/local/$f"; else echo "  DIFFERS: /usr/local/$f"; fi
  done
  echo "Step 260 diversion: $(dpkg-divert --list "$UB" 2>/dev/null | grep -q . && echo present || echo MISSING)"
}

case "${1:-install}" in
--check)
  state
  printf '\nWould: save the current library to %s, then replace /usr/local/%s with the staged fp16 build.\n' "$BK" "$LIB"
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
  src="$BK/libvulkan_panfrost.so.git-8a9009e048"
  [ "$(sha "$src")" = "$OLD_SHA" ] || src="$OLDST/$LIB"
  [ "$(sha "$src")" = "$OLD_SHA" ] || { echo "No copy of the 8a9009e048 library with the expected checksum found."; exit 1; }
  put "$src"
  echo "Reverted: /usr/local/$LIB is step 260's 8a9009e048 build again (from $src)."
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
  [ -f "$BK/libvulkan_panfrost.so.git-8a9009e048" ] || install -m 644 "/usr/local/$LIB" "$BK/libvulkan_panfrost.so.git-8a9009e048"
else
  echo "Note: the installed library is an unknown build; saving it as $BK/libvulkan_panfrost.so.unknown-$cur"
  install -m 644 "/usr/local/$LIB" "$BK/libvulkan_panfrost.so.unknown-$cur"
fi
put "$ST/$LIB"
[ "$(sha "/usr/local/$LIB")" = "$NEW_SHA" ] || { echo "Copy check failed!"; exit 1; }
echo "Installed the fp16 branch driver (git-0a219dbe19) into /usr/local."
state
echo
echo "Done. New Vulkan programs get it now. Check: vulkaninfo --summary ; ~/Documents/AI_Projects/panvk13/check.sh"
