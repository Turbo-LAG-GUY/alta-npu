#!/usr/bin/env bash
# 280 - shrink the contiguous memory pool (CMA) from 512 MiB to 128 MiB (or another size you pass, e.g. 192M).
# Jordan's request 2026-11-28 ("the system needs it way more than the GPU"). Run step 281 first.
#
# What the pool is: RAM set aside at boot for drivers that need one unbroken block per buffer. On the Alta that is
#   the display (meson-drm: TV screen buffers, the boot console) and small audio buffers. The Mali (panfrost) and
#   the NPU (etnaviv) have their own MMUs and never use it.
# Why smaller: programs' ordinary memory may borrow the pool's free part, but memory that can't be moved can't:
#   kernel memory, every NPU buffer (etnaviv allocates them GFP_HIGHUSER without __GFP_MOVABLE, etnaviv_drv.c:544)
#   and GPU buffers. With 512 MiB those must all fit in 3254 of the 3766 MiB; with 128 MiB, in 3638.
#   2026-11-27 02:00:53: a kernel allocation (zswap writeback, GFP_KERNEL) failed with 13 MB free, 12.4 MB of it
#   inside the pool.
# Why 128 is enough: drivers hold 49 MiB in normal use (16 at boot + ~33 per gnome-shell on the TV; ~82 with the
#   login screen and a TV session both up), from the guard's root-side numbers in /var/log/display-wake-guard.log.
#   The failures the 512 was meant to cure are a leak in gnome-shell on the TV (sets of 32.4 MiB, freed only when
#   it exits): 229 of 256 MiB held at 256, 476-479 of 512 at 512. A bigger pool only delays it; step 281's guard
#   ends the leaking login screen instead.
#
# What it does:
#   - cma=512M -> cma=<size> in /etc/default/grub (GRUB_CMDLINE_LINUX_DEFAULT) and in /etc/grub.d/42_pc-monitor
#     (its kernel line is hard-coded).
#   - regenerates the boot menu with grub-mkconfig into a temporary file and installs it as /boot/grub/grub.cfg ONLY
#     if it equals the current menu with cma= changed and nothing else (then grub-script-check). Otherwise both
#     files are put back, the difference is shown, and nothing is installed.
#   - backups in /var/backups/alta-280/ (*.orig = before the first run, *.<time> = before each run).
#   - Takes effect at the next boot. Kernel, initramfs, device tree, GRUB_DEFAULT: untouched.
# Run:     sudo bash ~/alta-npu/root-steps/280-cma-128m.sh [SIZE]      SIZE default 128M (64M..512M, steps of 4M)
#          bash ~/alta-npu/root-steps/280-cma-128m.sh --check [SIZE]    no root: the state and the plan
# Verify after the reboot:
#          grep CmaTotal /proc/meminfo                                -> 131072 kB
#          bash ~/alta-npu/root-steps/280-cma-128m.sh --check         -> kernel cma=128M, drivers ~49 MiB, 0 failed
#          the TV shows the login screen once woken
# Revert:  sudo bash ~/alta-npu/root-steps/280-cma-128m.sh --revert    (back to the value in grub.orig, same checks),
#          then reboot. By hand: cma=128M -> cma=512M in both files, sudo update-grub, reboot.
set -euo pipefail
DEF=/etc/default/grub
PCM=/etc/grub.d/42_pc-monitor
CFG=/boot/grub/grub.cfg
BK=/var/backups/alta-280
LOG=/var/log/display-wake-guard.log
SIZE=128M; MODE=apply
for a in "$@"; do
  case $a in --check) MODE=check ;; --revert) MODE=revert ;; [0-9]*M) SIZE=$a ;; *) echo "unknown argument: $a"; exit 2 ;; esac
done
die() { echo "280: $*" >&2; exit 1; }
tok() { grep -oE '\bcma=[0-9]+[MG]\b' "$1" || true; }
ntok() { tok "$1" | grep -c . || true; }
pg=$(( $(getconf PAGESIZE) / 1024 ))

echo "Running kernel: $(grep -oE '\bcma=[^ ]+' /proc/cmdline || echo 'no cma= (device-tree default, 256 MiB)')"
echo "  $(grep -E '^CmaTotal' /proc/meminfo | tr -s ' ')   $(grep -E '^CmaFree' /proc/meminfo | tr -s ' ') (programs borrow the free part)"
held=0
for d in /sys/kernel/mm/cma/*/; do
  a=$(cat "$d/alloc_pages_success"); r=$(cat "$d/release_pages_success" 2>/dev/null || echo 0); f=$(cat "$d/alloc_pages_fail")
  held=$(( held + (a - r) * pg / 1024 ))
  echo "  pool $(basename "$d"): drivers hold $(( (a - r) * pg / 1024 )) MiB now; $f pages failed this boot"
done
last=$(grep -E ' periodic ' "$LOG" 2>/dev/null | tail -1 | grep -oE 'cma_used_pages=[0-9]+ cma_maxchunk_pages=[0-9]+' || true)
[ -n "$last" ] && echo "  guard's last reading: $last"
echo "Boot settings:"
echo "  $DEF: $(tok "$DEF" | tr '\n' ' ')"
echo "  $PCM: $(tok "$PCM" | tr '\n' ' ')"
echo "  $CFG: $(tok "$CFG" | sort | uniq -c | sed 's/^ *//' | tr '\n' ' ')"

if [ "$MODE" = revert ]; then
  [ -f "$BK/grub.orig" ] || die "no $BK/grub.orig to revert to"
  SIZE=$(tok "$BK/grub.orig" | head -1); SIZE=${SIZE#cma=}
  [ -n "$SIZE" ] || die "$BK/grub.orig has no cma= value"
fi
num=${SIZE%M}
{ [[ $num =~ ^[0-9]+$ ]] && [ "$num" -ge 64 ] && [ "$num" -le 512 ] && [ $((num % 4)) -eq 0 ]; } \
  || die "size must be 64M..512M in steps of 4M (got $SIZE)"
NEW=cma=$SIZE
[ "$(ntok "$DEF")" = 1 ] || die "$DEF has $(ntok "$DEF") cma= values, expected 1"
[ "$(ntok "$PCM")" = 1 ] || die "$PCM has $(ntok "$PCM") cma= values, expected 1"
echo "Plan: $(tok "$DEF") -> $NEW in both files; boot menu rebuilt only if nothing but cma= changes; reboot to apply."
[ "$MODE" = check ] && exit 0
[ "$(id -u)" = 0 ] || die "run with sudo (or --check)"
if [ "$(tok "$DEF")" = "$NEW" ] && [ "$(tok "$PCM")" = "$NEW" ] && [ -z "$(tok "$CFG" | grep -vx "$NEW" || true)" ]; then
  echo "Already $NEW everywhere; nothing to do."; exit 0
fi
if [ "$MODE" = apply ] && [ $((held * 2)) -gt "$num" ] && [ "${FORCE:-0}" != 1 ]; then
  die "drivers hold $held MiB right now, more than half of $SIZE. A reboot resets that; FORCE=1 to go ahead anyway"
fi

mkdir -p "$BK"; ts=$(date +%Y%m%d-%H%M%S)
[ -f "$BK/grub.orig" ] || cp -a "$DEF" "$BK/grub.orig"
[ -f "$BK/42_pc-monitor.orig" ] || cp -a "$PCM" "$BK/42_pc-monitor.orig"
[ -f "$BK/grub.cfg.orig" ] || cp -a "$CFG" "$BK/grub.cfg.orig"
cp -a "$DEF" "$BK/grub.$ts"; cp -a "$PCM" "$BK/42_pc-monitor.$ts"; cp -a "$CFG" "$BK/grub.cfg.$ts"
restore() { cp -a "$BK/grub.$ts" "$DEF"; cp -a "$BK/42_pc-monitor.$ts" "$PCM"; }

sed -i -E "s/\bcma=[0-9]+[MG]\b/$NEW/" "$DEF" "$PCM"
{ [ "$(tok "$DEF")" = "$NEW" ] && [ "$(tok "$PCM")" = "$NEW" ]; } || { restore; die "edit did not take; files restored"; }

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
if ! grub-mkconfig -o "$tmp/grub.cfg" 2> "$tmp/mkconfig.log"; then
  restore; cat "$tmp/mkconfig.log"; die "grub-mkconfig failed; files restored, boot menu unchanged"
fi
sed -E "s/\bcma=[0-9]+[MG]\b/$NEW/g" "$CFG" > "$tmp/expected"
if ! diff -u "$tmp/expected" "$tmp/grub.cfg" > "$tmp/diff"; then
  restore
  echo "The rebuilt boot menu differs from the current one in more than cma= (first 60 lines):"; head -60 "$tmp/diff"
  die "nothing installed; files restored. Show this to Claude, or run update-grub yourself after checking it"
fi
grub-script-check "$tmp/grub.cfg" || { restore; die "grub-script-check failed; files restored"; }
install -m 0644 "$tmp/grub.cfg" "$CFG.alta280-new"; sync; mv -f "$CFG.alta280-new" "$CFG"; sync
echo "Boot menu now: $(tok "$CFG" | sort | uniq -c | sed 's/^ *//' | tr '\n' ' ')"
echo "280 done ($NEW, backups in $BK). Reboot to apply."
