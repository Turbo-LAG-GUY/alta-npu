#!/usr/bin/env python3
"""slot_test.py (2026-12-02, planner LoRA step 4, CPU only): one engine (jb_prefill --serve) client run for
lora-wiring-135m.sh: N planner prompts, each greedily in slot 0 and in slot 1 (40 new tokens), then the SAVE / LOAD
fingerprint check (slot 1's prefix saved; LOAD into slot 0 must be refused when only one slot has an adapter, LOAD into
slot 1 must work). Writes OUT.json {"info", "ids": {"0": [[..]..], "1": [..]}, "paths": .., "saveload": {..}}.
Usage: slot_test.py SOCK OUT.json [--n 6] [--kv]"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import Prompter  # noqa: E402
from engine_check import Engine, load_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sock")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--kv", action="store_true")
    a = ap.parse_args()
    pr = Prompter(os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-135M-Instruct/tokenizer.json"))
    qs = [q["input"] for q in load_items("qv-r8-v2-none")[:a.n]]
    e = Engine(a.sock)
    res = {"info": e.info, "ids": {"0": [], "1": []}, "paths": {"0": [], "1": []}}
    for q in qs:
        for sl in (0, 1):
            assert e.line("SLOT %d" % sl).startswith("OK")
            out, pre, end = e.gen(pr.ids(q, "none"), max_new=40)
            res["ids"][str(sl)].append(out)
            res["paths"][str(sl)].append(pre[1])
            print("slot %d %-18s %s" % (sl, pre[1], repr(pr.dec(out))[:90]), flush=True)
    if a.kv:
        sv = {}
        assert e.line("SLOT 1").startswith("OK")
        n1 = len(pr.ids(qs[-1], "none")) + len(res["ids"]["1"][-1]) - 1
        sv["save1"] = e.line("SAVE %d lora-slot-test" % n1)
        assert e.line("SLOT 0").startswith("OK")
        sv["load_into_0"] = e.line("LOAD lora-slot-test")
        assert e.line("SLOT 1").startswith("OK")
        e.line("RESET")
        sv["load_into_1"] = e.line("LOAD lora-slot-test")
        res["saveload"] = sv
        print(json.dumps(sv), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    e.line("QUIT")


if __name__ == "__main__":
    main()
