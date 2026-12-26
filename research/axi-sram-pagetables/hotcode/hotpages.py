#!/usr/bin/env python3
"""hotpages: the hottest 4 KiB code pages from a perf profile, as a page list for sramtext (idea 3, 2026-12-25).

  perf record -e cpu-clock:u -F 10000 -o perf.data -- python3 wakebench.py ... --dump-maps maps.txt
  perf script -i perf.data -F pid,ip > samples.txt
  hotpages.py samples.txt maps.txt BUDGET_KIB > pages.txt     # "<path> <hex file offset>" lines, hottest first

Samples of every pid are resolved through the one maps file (a single-process profile). Prints the coverage on stderr.
"""
import bisect
import collections
import sys


def load_maps(path):
    rows = []
    for line in open(path):
        p = line.split()
        if len(p) < 6 or "x" not in p[1] or not p[5].startswith("/"):
            continue
        a, b = (int(x, 16) for x in p[0].split("-"))
        rows.append((a, b, int(p[2], 16), p[5]))
    rows.sort()
    return rows


def main():
    samples, maps, budget = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rows = load_maps(maps)
    starts = [r[0] for r in rows]
    pages = collections.Counter()
    n = miss = 0
    for line in open(samples):
        p = line.split()
        if len(p) < 2:
            continue
        ip = int(p[1], 16)
        n += 1
        i = bisect.bisect_right(starts, ip) - 1
        if i < 0 or ip >= rows[i][1]:
            miss += 1
            continue
        a, b, off, f = rows[i]
        pages[(f, (off + ip - a) // 4096 * 4096)] += 1
    out, cum = [], 0
    for (f, off), c in pages.most_common():
        if (len(out) + 1) * 4 > budget:
            break
        out.append((f, off))
        cum += c
    for f, off in out:
        print(f"{f} {off:x}")
    print(f"hotpages: {n} samples ({miss} outside file-backed code), {len(pages)} pages touched; "
          f"{len(out)} pages = {len(out) * 4} KiB cover {100 * cum / max(n, 1):.1f}% of the samples", file=sys.stderr)


if __name__ == "__main__":
    main()
