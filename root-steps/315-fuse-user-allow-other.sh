#!/usr/bin/env bash
# 315 - Let user FUSE mounts opt in to 'allow_other' (one line in /etc/fuse.conf), for the FPGA file store.
# What: uncomments (or adds) 'user_allow_other' in /etc/fuse.conf and keeps the old file as /etc/fuse.conf.pre-315.
#   Nothing else changes; no service restarts, nothing to reboot. Mounts made after this can pass '-o allow_other'.
# Why: Jordan 2026-12-25 chose "Like a USB stick" for the file store on the Tang Nano 20K's TF card (64 GB, FAT32):
#   ~/FPGA (fpgafs.py, run as jordan) will offer the card's file partition as ~/FPGA/storage.img, and
#   'udisksctl loop-setup' hands that file to the kernel's loop driver so GNOME mounts the FAT32 filesystem with its
#   usual eject button. The loop device is opened by udisksd, which runs as root, and FUSE refuses every user but the
#   mounting one, root included, unless the mount was made with allow_other. A user may ask for allow_other only if
#   /etc/fuse.conf says user_allow_other.
# Exposure: allow_other is per mount and only for mounts that ask for it. fpgafs.py asks for it together with
#   default_permissions, so file modes still apply: storage.img is 0600 (jordan only), the recorder files 0444, and
#   /home/jordan is 0750, so other local accounts can't reach ~/FPGA at all. Root could already read any file. Network
#   services (xrdp, ssh) are unaffected.
# Risk: very low (one config line, read by fusermount at mount time). Revert restores the saved file.
# Run:    sudo bash ~/alta-npu/root-steps/315-fuse-user-allow-other.sh
#         bash ~/alta-npu/root-steps/315-fuse-user-allow-other.sh --check     (no root: shows the current state)
# Revert: sudo bash ~/alta-npu/root-steps/315-fuse-user-allow-other.sh --revert
set -uo pipefail
CONF=/etc/fuse.conf
BACKUP=$CONF.pre-315

enabled() { grep -Eq '^[[:space:]]*user_allow_other[[:space:]]*$' "$CONF" 2>/dev/null; }

case "${1:-}" in
--check)
    if enabled; then echo "315: user_allow_other is ON in $CONF"; else echo "315: user_allow_other is off in $CONF (run the step to turn it on)"; fi
    [ -e "$BACKUP" ] && echo "315: backup present: $BACKUP"
    exit 0 ;;
--revert)
    [ "$(id -u)" = 0 ] || { echo "315: run with sudo"; exit 1; }
    [ -e "$BACKUP" ] || { echo "315: no $BACKUP to restore; nothing to do"; exit 0; }
    cp -p "$BACKUP" "$CONF" && rm -f "$BACKUP" && echo "315: restored $CONF from $BACKUP"
    enabled && echo "315: note: the restored file still has user_allow_other" || echo "315: user_allow_other is off"
    exit 0 ;;
"") ;;
*) echo "usage: $0 [--check|--revert]"; exit 2 ;;
esac

[ "$(id -u)" = 0 ] || { echo "315: run with sudo (or use --check)"; exit 1; }
[ -e "$CONF" ] || { echo "315: $CONF is missing; is the fuse3 package installed?"; exit 1; }
if enabled; then echo "315: user_allow_other is already ON; nothing to do"; exit 0; fi
[ -e "$BACKUP" ] || cp -p "$CONF" "$BACKUP" || { echo "315: couldn't back up $CONF"; exit 1; }
if grep -Eq '^[[:space:]]*#[[:space:]]*user_allow_other[[:space:]]*$' "$CONF"; then          # only the bare '#user_allow_other' line
    sed -i -E 's/^[[:space:]]*#[[:space:]]*user_allow_other[[:space:]]*$/user_allow_other/' "$CONF"
else
    printf '\n# root step 315 (2026-12-25): user FUSE mounts may ask for allow_other (FPGA file store)\nuser_allow_other\n' >> "$CONF"
fi
if enabled; then echo "315: done: user_allow_other is ON (backup $BACKUP)"; else echo "315: FAILED: $CONF unchanged?"; exit 1; fi
