#!/usr/bin/env python3
"""Pull alta_dma.c's descriptor builder + checker into extracted.inc for shim_test.c (user-space test).
Run: python3 extract.py && gcc -O1 -Wall -fsanitize=address,undefined -fno-sanitize-recover=undefined \
       -o shim_test shim_test.c && ASAN_OPTIONS=detect_leaks=0 ./shim_test"""
import os

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "alta_dma.c")).read()


def fn(head):
    i = src.index(head + "(")
    start = src.rfind("\n\n", 0, i) + 2
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[start:k + 1]
    raise SystemExit(f"unbalanced braces after {head}")


NAMES = ["static inline dma_addr_t bda", "static size_t btotal", "static bool in_buf", "static bool in_sram",
         "static u32 ep_addr", "static size_t ep_room", "static size_t ep_total", "static int build_x",
         "static int build_copy", "static int validate"]
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "extracted.inc"), "w").write(
    "\n\n".join(fn(n) for n in NAMES) + "\n")
# v6: the sramdiag pattern + classifier (defines, enum, struct, g32, all_bytes, dfill, dclass)
a = src.index("#define DIAG_TAG")
b = src.index("/* CPU: write the pass pattern")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "extracted_diag.inc"), "w").write(src[a:b])
