#!/usr/bin/env python3
"""test_certainty_eval.py (2026-12-03): does certainty.check() tell right answers from wrong ones? Offline, CPU only:
the saved PC A/B runs (runs/chat-agent-autotune-ab-*: replies + the gold regex per board question, sources.pkl = the
passages each question got; topic-pack answers get the pack's text). Not a unit test (named test_* so search_files
leaves it out). Prints, per level, how many answers held the gold fact, and the wrong answers it called "sure".
Usage: test_certainty_eval.py [RUN_DIR ...]   (default: every run with a sources.pkl)"""
import glob
import json
import os
import pickle
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cag  # noqa: E402
import certainty  # noqa: E402
import test_ab_autotune as T  # noqa: E402

RUNS = os.path.expanduser("~/alta-npu/runs")


def pack_texts():
    packs = cag.Packs(lambda s: len(s) // 4, 1200)
    return {p.id: p.text for p in packs.load()}


def main(dirs):
    gold = {qid: g for qid, _grp, _q, g in T.QUESTIONS}
    packs = pack_texts()
    rows = []
    for d in dirs:
        c = pickle.load(open(os.path.join(d, "sources.pkl"), "rb"))
        meta = {x["q"]: x for x in json.load(open(os.path.join(d, "sources.json")))}
        for arm in glob.glob(os.path.join(d, "arm-*.jsonl")):
            for ln in open(arm):
                r = json.loads(ln)
                if r["group"] not in "LW" or r.get("err"):
                    continue
                srcs = [s.get("text", "") for s in (c["tools"].get(r["q"]) or [[]])[0]]
                pk = (meta.get(r["q"]) or {}).get("pack")
                if pk:
                    srcs.append(packs.get(pk, ""))
                res = certainty.check(r["reply"], srcs, r["q"])
                right = bool(re.search(gold[r["id"]], r["reply"], re.I))
                rows.append((res["level"], right, r["group"], r["q"], r["reply"], res["why"]))
    print("%-10s %6s %6s %6s" % ("level", "answers", "right", "share"))
    for lv in ("sure", "unsure", "dont_know", "unchecked"):
        xs = [x for x in rows if x[0] == lv]
        if xs:
            k = sum(1 for x in xs if x[1])
            print("%-10s %6d %6d %5.0f%%" % (lv, len(xs), k, 100.0 * k / len(xs)))
    k = sum(1 for x in rows if x[1])
    print("%-10s %6d %6d %5.0f%%" % ("all", len(rows), k, 100.0 * k / len(rows)))
    print("\nwrong but 'sure' (the costly mistake):")
    for x in rows:
        if x[0] == "sure" and not x[1]:
            print("  %s | %s" % (x[3][:50], re.sub(r"\s+", " ", x[4])[:150]))
    print("\nright but 'unsure' (a needless warning), why:")
    for x in rows:
        if x[0] == "unsure" and x[1]:
            print("  %s | %s" % (x[3][:50], x[5][:110]))


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(d for d in glob.glob(os.path.join(RUNS, "chat-agent-autotune-ab-*"))
                                if os.path.exists(os.path.join(d, "sources.pkl"))))
