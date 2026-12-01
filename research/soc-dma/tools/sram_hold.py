#!/usr/bin/env python3
"""Hold a CPU/GPU allocation of the AXI SRAM for root step 305 (SoC DMA engine <-> SRAM test).

usage: sram_hold.py SIZE_KIB OUTFILE
Allocates SIZE_KIB through /dev/alta-sram (alta_sram v4: CPU/GPU allocations come from the top down, above the NPU's
floor, and no NPU reservation or other allocation is ever placed on top of a live one), writes "offset size pid" to
OUTFILE, then sleeps until SIGTERM/SIGINT. Closing the file (exit) frees the allocation. It never maps the memory:
alta_dma maps the window itself (write-combine) while it tests.
"""
import fcntl
import os
import signal
import struct
import sys

ALLOC = (3 << 30) | (24 << 16) | (0xA5 << 8) | 0x01   # _IOWR(0xA5, 0x01, struct alta_sram_alloc), 24 bytes


def main():
    size = int(sys.argv[1]) * 1024
    out = sys.argv[2]
    fd = os.open("/dev/alta-sram", os.O_RDWR | os.O_CLOEXEC)
    buf = bytearray(struct.pack("=QIIQ", size, 0, 0, 0))   # size, flags (0 = write-combine), pad, offset (out)
    fcntl.ioctl(fd, ALLOC, buf, True)
    got, _flags, _pad, off = struct.unpack("=QIIQ", buf)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{off} {got} {os.getpid()}\n")
    os.rename(tmp, out)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    signal.signal(signal.SIGINT, lambda *a: sys.exit(0))
    while True:
        signal.pause()


if __name__ == "__main__":
    main()
