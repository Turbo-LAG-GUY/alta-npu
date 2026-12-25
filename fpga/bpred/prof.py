#!/usr/bin/env python3
"""prof.py PROFILE NM_FILE [TOTAL_LINES]: instructions per function from rvtrace's PROFILE dump."""
import struct, sys
counts = struct.unpack("<%dI" % (1 << 18), open(sys.argv[1], "rb").read())
syms = []
for l in open(sys.argv[2]):
    p = l.split()
    if len(p) == 3 and p[1] in "tT":
        syms.append((int(p[0], 16), p[2]))
syms.sort()
import bisect
addrs = [a for a, _ in syms]
per = {}
for i, c in enumerate(counts):
    if c:
        j = bisect.bisect_right(addrs, 0x40000000 + 4 * i) - 1
        name = syms[j][1] if j >= 0 else "?"
        per[name] = per.get(name, 0) + c
tot = sum(per.values())
lines = float(sys.argv[3]) if len(sys.argv) > 3 else 0
print(f"{tot} instructions" + (f", {tot / lines:.0f} per line" if lines else ""))
for n, c in sorted(per.items(), key=lambda x: -x[1])[:16]:
    print(f"  {n:28s} {c:11d} {100 * c / tot:5.1f}%" + (f" {c / lines:8.0f}/line" if lines else ""))
