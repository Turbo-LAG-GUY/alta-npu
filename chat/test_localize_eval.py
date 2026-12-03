#!/usr/bin/env python3
"""test_localize_eval.py (2026-12-02): score Agent.localize on the planner LoRA's 79 questions, CPU only. The adapter's
(reply) and fp32's (fp_reply) tool calls, re-routed by the 97d99d0 rule (copied below) and by agent.py now, against the
gold tools. Not a unit test (named test_* so search_files leaves it out). Prints the questions where raw / old / new
differ or miss (F = search_files, W = web_search, - = no tool), then the scores.
Usage: test_localize_eval.py [RESULTS.json]   (default: the planner LoRA's eng-qv-r8-v2-npu.json)"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402

OLD_OWN = re.compile(r"\b(this board|the board|alta|npu|etnaviv|mesa|teflon|ladders?|root steps?|incidents?|"
                     r"upscaler|a311d|jb_\w+|kernel|patch(es)?|notes?|logs?|runs?|progress|handoff|"
                     r"\d+(\.\d+)?[mb]|smollm\w*|alta chat|my (model|chat|setup|board|computer|system|files?))\b|"
                     r"\b[A-Za-z0-9]+_[A-Za-z0-9_]+\b", re.I)


def old_localize(calls, text):
    if A.WEB_CUES.search(text) or not OLD_OWN.search(text):
        return calls, False
    out = [dict(name="search_files", arguments=c.get("arguments")) if c.get("name") == "web_search" else c
           for c in calls]
    seen, uniq = set(), []
    for c in out:
        k = (c["name"], json.dumps(c.get("arguments"), sort_keys=True))
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq, out != calls


def parse(reply):
    m = re.search(r"<tool_call>(.*?)</tool_call>", reply or "", re.S)
    try:
        return json.loads(m.group(1)) if m else []
    except Exception:
        return []


RESULTS = os.path.expanduser("~/Documents/AI_Projects/npu-llm/lora/results/eng-qv-r8-v2-npu.json")
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else RESULTS))
for field in ("reply", "fp_reply"):
    score = {"raw": 0, "old": 0, "new": 0}
    for it in d["items"]:
        gold = sorted(set(it["gold"]))
        calls = parse(it[field])
        inp = it["input"]
        follow = inp.startswith("Earlier question:")
        text = inp.split("Question: ", 2)[-1] if follow else inp
        res = {"raw": calls, "old": old_localize(calls, text)[0],
               "new": A.Agent.localize(calls, inp if follow else text)[0]}
        names = {k: sorted({c.get("name") for c in v}) for k, v in res.items()}
        for k in score:
            score[k] += names[k] == gold
        if field == "reply" and len({str(v) for v in names.values()} | {str(gold)}) > 1:
            tag = lambda k: "ok " if names[k] == gold else "BAD"
            short = lambda k: "+".join(n.replace("search_files", "F").replace("web_search", "W")
                                       for n in names[k]) or "-"
            print("%-12s gold %-4s raw %s %-4s old %s %-4s new %s %-4s | %s" % (
                it["kind"], "+".join(n.replace("search_files", "F").replace("web_search", "W") for n in gold),
                tag("raw"), short("raw"), tag("old"), short("old"), tag("new"), short("new"),
                inp.replace("\n", " / ")[:80]))
    print(field, score, "of", len(d["items"]))
