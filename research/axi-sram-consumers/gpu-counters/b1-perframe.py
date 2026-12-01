#!/usr/bin/env python3
"""Per-frame view of a b1-counters.sh run: idle (desktop) subtracted, frames = fps x DUR.
Table 1: GPU cycles per frame by part, hog/spin ratio. Table 2: KB per frame read by unit, latency shares.
Usage: b1-perframe.py RUN_DIR [DUR_SECONDS]"""
import csv
import re
import sys

d = sys.argv[1]
dur = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
D = {r["label"]: r for r in csv.DictReader(open(d + "/counters.csv"))}
fps = {}
for line in open(d + "/results.txt"):
    m = re.search(r"label=(\S+).*fps=(\S+)", line)
    if m:
        fps[m.group(1)] = float(m.group(2)) if m.group(2) != "NA" else None
conds = ["spin", "hog"]
idle = {c: {k: float(v) / float(D["idle|" + c]["span_ms"]) for k, v in D["idle|" + c].items() if k != "label"}
        for c in ["none"] + conds if "idle|" + c in D}


def per_frame(lab, k, kb=False):
    s, c = lab.split("|")
    r = D[lab]
    span = float(r["span_ms"])
    x = float(r[k])
    if s != "idle":
        x -= idle[c][k] * span
        n = fps[lab] * dur
    else:
        n = span / 1000.0  # idle: per second
    return x * 16 / 1024 / n if kb else x / n


scenes = []
for lab in D:
    s = lab.split("|")[0]
    if s not in scenes and s != "idle":
        scenes.append(s)

T1 = [("MaliGPUActiveCy", "gpu"), ("MaliFragQueueActiveCy", "js0"), ("MaliNonFragQueueActiveCy", "js1"),
      ("MaliCoreActiveCy", "core"), ("MaliTilerActiveCy", "tiler"), ("MaliEngStarveCy", "starve"),
      ("MaliEngInstr", "instr"), ("MaliFragQueueWaitRdCy", "js0rd"), ("MaliNonFragQueueWaitRdCy", "js1rd"),
      ("MaliExtBusRdStallCy", "rdstall"), ("MaliL2CacheRdStallCy", "l2rdstall")]
print("Table 1: kilo-cycles per frame (instr: kilo-instructions), desktop (idle run) subtracted; x = hog / spin")
print(f"{'scene':<28}{'c':<5}{'fps':>6}{'ms/f':>7}" + "".join(f"{n:>10}" for _, n in T1) + f"{'rd%gpu':>8}")
for s in scenes:
    v = {}
    for c in conds:
        lab = s + "|" + c
        v[c] = {n: per_frame(lab, k) for k, n in T1}
        rdshare = 100 * (v[c]["js0rd"] + v[c]["js1rd"]) / v[c]["gpu"] if v[c]["gpu"] > 0 else float("nan")
        print(f"{s[:28]:<28}{c:<5}{fps[lab]:>6.0f}{1000 / fps[lab]:>7.2f}"
              + "".join(f"{v[c][n] / 1e3:>10.1f}" for _, n in T1) + f"{rdshare:>8.2f}")
    ratio = [v["hog"][n] / v["spin"][n] if v["spin"][n] else float("nan") for _, n in T1]
    print(f"{'':<28}{'x':<5}{'':>6}{fps[s + '|spin'] / fps[s + '|hog']:>7.2f}" + "".join(f"{x:>10.2f}" for x in ratio))

T2 = [("MaliSCBusFFEExtRdBt", "FFEext"), ("MaliSCBusLSExtRdBt", "LSext"), ("MaliSCBusTexExtRdBt", "Texext"),
      ("MaliTilerRdBt", "TilerRd"), ("MaliExtBusRdBt", "ExtTot"), ("MaliSCBusFFEL2RdBt", "FFE_L2"),
      ("MaliSCBusLSL2RdBt", "LS_L2"), ("MaliSCBusTexL2RdBt", "Tex_L2"), ("MaliSCBusOtherL2RdBt", "Oth_L2"),
      ("MaliSCBusTileWrBt", "TileWr")]
LAT = ["MaliExtBusRdLat0", "MaliExtBusRdLat128", "MaliExtBusRdLat192", "MaliExtBusRdLat256", "MaliExtBusRdLat320",
       "MaliExtBusRdLat384"]
print("\nTable 2: KB per frame (idle row: KB per second), 16-byte beats; *ext = from DDR (L2 miss), *_L2 = all reads"
      " the unit sent to the L2; Oth = other shader-core reads (descriptors, uniforms, instructions); latency = share"
      " of DDR read beats answered in >= 384 / >= 256 GPU cycles")
print(f"{'scene':<28}{'c':<5}" + "".join(f"{n:>8}" for _, n in T2) + f"{'>=384%':>8}{'>=256%':>8}")
for lab in D:
    s, c = lab.split("|")
    if c not in conds:
        continue
    L = [float(D[lab][k]) for k in LAT]
    t = sum(L) or 1
    print(f"{s[:28]:<28}{c:<5}" + "".join(f"{per_frame(lab, k, kb=True):>8.0f}" for k, _ in T2)
          + f"{100 * L[5] / t:>8.0f}{100 * (L[3] + L[4] + L[5]) / t:>8.0f}")
