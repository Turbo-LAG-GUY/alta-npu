#!/usr/bin/env python3
"""report.py (2026-12-02): one table of every planner result in WORK/results (eval_planner.py + sim_check.py)."""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WORK  # noqa: E402

KINDS = ["files", "web", "web-fact", "both", "read", "none", "follow-files", "follow-web", "follow-none", "follow-both"]
print("| run | prompt tokens | real (79) | val | " + " | ".join(KINDS) + " |")
print("|---|---|---|---|" + "---|" * len(KINDS))
for p in sorted(glob.glob(WORK + "/results/*.json")):
    d = json.load(open(p))
    if os.path.basename(p).startswith("sim"):
        s = d["summary"]
        by = {}
        for i in d["items"]:
            k = by.setdefault(i["kind"], [0, 0])
            k[0] += i["ok"]
            k[1] += 1
        print("| %s (8-bit sim%s) | | %d/%d (fp %d; same reply %d) | | %s |" % (
            d["ref"], {"P": ", pessimistic", "F": ": NO quantization (rotation check)", "W": ": int8 weights only"}.get(
                os.path.basename(p)[3], ""), s["correct"], s["n"], s["fp_correct"], s["same_reply"],
            " | ".join("%d/%d" % tuple(by[k]) if k in by else "" for k in KINDS)))
        continue
    sets = d["sets"]
    r = sets.get("real", {}).get("summary", {})
    v = sets.get("val", {}).get("summary", {})
    bk = r.get("by_kind", {})
    print("| %s | %s | %s | %s | %s |" % (
        d["name"], d.get("prompt_tokens_fixed", ""), "%d/%d" % (r["correct"], r["n"]) if r else "",
        "%d/%d" % (v["correct"], v["n"]) if v else "", " | ".join(bk.get(k, "") for k in KINDS)))
