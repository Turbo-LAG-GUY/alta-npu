#!/usr/bin/env python3
"""probe_compare.py (2026-12-03): the engine's probe scores (probe_serve_test.py OUT.json, --npu or --ref) against the
PC simulator's on the same token spans (probe_sim.py, the same probe file: topic-l16-gen = trained on the generated
questions only, so these hand-written ones are held out), and both against the Qwen3-8B judge's labels.
Usage: probe_compare.py OUT.json [SIM.json]"""
import json
import math
import sys

import numpy as np


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    out = json.load(open(sys.argv[1]))
    sims = {r["q"]: r for r in json.load(open(sys.argv[2]))["rows"]} if len(sys.argv) > 2 else {}
    pairs = {"source": [], "subject": [], "support": []}
    for row in out["rows"]:
        sim = sims.get(row["q"]) or row.get("sim") or {}
        ss = {x["s"]: x for x in sim.get("sources", [])}
        for x in row["sources"]:
            s = ss.get(x["s"])
            if s and not math.isnan(x["engine"][0]):
                pairs["source"].append((x["engine"][0], s["probe"], s["judge"] >= 0.5))
        es = {x["s"]: x for x in sim.get("sentences", [])}
        for x in row["sentences"]:
            s = es.get(x["s"])
            if s and not math.isnan(x["engine"][1]):
                pairs["subject"].append((x["engine"][1], s["subject"], s["judge"] >= 0.5))
                pairs["support"].append((x["engine"][2], s["support"], s["support_judge"] >= 0.5))
    print("%s engine vs the PC's 8-bit simulator, same probe (%s):" % (out["backend"], out["probe"].split("/")[-1]))
    for k, v in pairs.items():
        if len(v) < 3:
            print("  %-8s %d rows: too few" % (k, len(v)))
            continue
        a = np.array([(e, s) for e, s, _ in v])
        y = np.array([j for _, _, j in v])
        print("  %-8s %3d spans: correlation %.3f, mean |diff| %.2f logits; AUC vs judge: engine %.3f, simulator %.3f"
              % (k, len(v), np.corrcoef(a[:, 0], a[:, 1])[0, 1], np.abs(a[:, 0] - a[:, 1]).mean(),
                 auc(a[:, 0], y), auc(a[:, 1], y)))
    pr = out.get("protocol")
    if pr:
        print("protocol (SCOREs while streaming): %s" % ("PASS" if pr["ok"] else "FAIL"))
    for row in out["rows"]:
        print("  q=%d prefill %s | %s" % (row["q"], " ".join(row["prefill"][0][2:6]),
                                         " ".join(row["prefill"][1][2:6]) if row["prefill"][1] else "-"))


if __name__ == "__main__":
    main()
