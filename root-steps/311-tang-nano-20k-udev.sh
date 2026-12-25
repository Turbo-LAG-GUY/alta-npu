#!/usr/bin/env bash
# 311 - let jordan program the Tang Nano 20K FPGA and open its serial port without sudo.
# Written by the FPGA toolchain session, 2026-12-23, for ~/Documents/Projects/FPGAs (TANG_NANO_20K_FINDINGS.md).
#
# What it does: installs ONE udev rule, /etc/udev/rules.d/70-tang-nano-20k.rules (from ../system/), that matches only
# the Tang Nano's BL616 debugger (FTDI FT2232 id 0403:6010):
#   - the USB device: group plugdev, mode 0664 + uaccess  -> openFPGALoader works as jordan (no sudo)
#   - its ttyUSB ports: group plugdev, mode 0660 + uaccess -> jordan is not in 'dialout', so this is needed
#   - a fixed symlink /dev/tangnano20k for the UART (interface 01), since ttyUSBn changes after every load
# Nothing else is touched: no group changes, no kernel modules (ftdi_sio is already in this kernel as a module).
# Caveat: any other FT2232-based adapter (0403:6010) plugged in gets the same permissions.
#
# Run:    sudo bash ~/alta-npu/root-steps/311-tang-nano-20k-udev.sh
# Applies: on the next plug-in of the Tang Nano (unplug and replug it). No reboot, no 'udevadm trigger' needed.
# Revert: sudo rm /etc/udev/rules.d/70-tang-nano-20k.rules && sudo udevadm control --reload
set -euxo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
install -m 0644 "$here/system/70-tang-nano-20k.rules" /etc/udev/rules.d/70-tang-nano-20k.rules
udevadm verify /etc/udev/rules.d/70-tang-nano-20k.rules 2>/dev/null || true   # systemd >= 255 only
udevadm control --reload
echo "Done. Unplug and replug the Tang Nano 20K, then check: ls -l /dev/tangnano20k /dev/ttyUSB*"
