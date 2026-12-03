#!/usr/bin/env python3
"""probe_sim.py (2026-12-03): PROBE-PLAN.md step 6 on the x86 PC (CPU, numpy). Do the probes still work on the states
the board's engine has? The LoRA session's simulator of today's 8-bit 1.7B (llm/ref via lora/sim_check.py: rotation,
4 jobs per step, static input scales, int8 weights): the answer prompt through the NPU's 8-bit prefill format, the
reply teacher-forced through the CPU decode path (int8 weights, float activations), as the engine runs a turn.
State read = layer L's qkv input = x / rms(x) in the rotated basis (the rotation folds the norm weight into the
weights: ln1 = 1), turned back with Q.back (m.pre_head); what the engine reads after layer L-1's down scatter.

Usage (in npu-llm/probe/): probe_sim.py ROWS-j.jsonl PROBE.npz OUT.json [--groups hand|all] [--limit N]
  PROBE.npz from `probe_pc.py fit ... gen` (trained on the generated questions only: the hand-written ones are a
  held-out test). OUT: per source / sentence the probe score from the 8-bit states, beside the PC's bf16 states.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/alta-npu/lora"))
import sim_check as SC  # noqa: E402  (sets up llm/ref's import path + today's layout env)
import numpy as np  # noqa: E402
import l2_quality  # noqa: E402
from smollm import SmolLM, Quant  # noqa: E402

import probe_pc as PP  # noqa: E402


class Grab:
    """wraps a quant object: keeps the float input of '<L>.qkv' (rows of x / rms(x), rotated)"""

    def __init__(self, inner, key):
        self.inner, self.key, self.rows = inner, key, []

    def __getattr__(self, n):
        return getattr(self.inner, n)

    def __setattr__(self, n, v):
        if n in ("inner", "key", "rows"):
            object.__setattr__(self, n, v)
        else:
            setattr(self.inner, n, v)

    def linear(self, key, x, W):
        if key == self.key:
            self.rows.append(np.array(x, np.float32))
        return self.inner.linear(key, x, W)


def setup():
    from tokenizers import Tokenizer
    t0 = time.monotonic()
    tok = Tokenizer.from_file(SC.MD + "/tokenizer.json")
    m = SmolLM(SC.MD)
    Quant.CACHE, Quant.F64 = True, False
    calib, _ = l2_quality.texts(tok)
    SC.G.rotate(m, m.layers)
    for d in m.layers:
        for n in ("q", "k", "v", "o", "gate", "up", "down"):
            d[n] = SC.memo(d[n])
        SC.G.fused(d)
    rec, _chin, chout = SC.G.calibrate3(m, calib)
    prng = SC.S.piece_ranges(m, calib, SC.K)
    SC.Side.deltas = {}
    Quant.WGROUPS, Quant.WGROUPS_BY = SC.JOBS, None
    pre = SC.Prefill(SC.K, prng, "w8a8", True, rec, chout=chout, per_job_out=True, quant_head=False, fp_first=True,
                     jobs=SC.JOBS)
    dec = SC.Decode("w8", True, quant_head=False)
    dec.group_by = "w"
    print("setup %.0f s" % (time.monotonic() - t0), flush=True)
    return m, pre, dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("probe")
    ap.add_argument("out")
    ap.add_argument("--groups", default="hand")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(PP.LM)
    P = dict(np.load(a.probe))
    L = int(P["layer"])
    probes = {n: {k: P["%s_%s" % (n, k)] for k in ("mu", "sd", "w1", "b1", "w2", "b2")}
              for n in ("source", "subject", "support")}
    rows = PP.load(a.rows)
    pick = [(i, r) for i, r in enumerate(rows) if a.groups == "all" or not r["group"].startswith("gen-")]
    if a.limit:
        pick = pick[:a.limit]
    m, pre, dec = setup()
    out = []
    t0 = time.monotonic()
    for n, (qi, r) in enumerate(pick):
        t = time.monotonic()
        prefix, uoff = PP.chat_prefix(r)
        enc = hf(prefix, return_offsets_mapping=True, add_special_tokens=False)
        pids, offs = enc["input_ids"], enc["offset_mapping"]
        rep = (r.get("replies") or [None])[0]
        gp, gd = Grab(pre, "%d.qkv" % L), Grab(dec, "%d.qkv" % L)
        cache = []
        m.forward(pids, gp, cache)
        states = [np.concatenate(gp.rows)]
        if rep and rep["ids"]:
            m.forward(rep["ids"], gd, cache)
            states.append(np.concatenate(gd.rows))
        H = m.pre_head(np.concatenate(states))           # back from the rotated basis
        H = H / np.sqrt((H.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-6)   # (already ~1)
        res = dict(q=qi, group=r["group"], sources=[], sentences=[])
        for si, s in enumerate(r["sources"]):
            lo, hi = uoff + s["span"][0], uoff + s["span"][1]
            tk = [k for k, (x, y) in enumerate(offs) if x >= lo and y <= hi and y > x]
            if tk:
                v = H[tk].mean(0, keepdims=True)
                res["sources"].append(dict(s=si, probe=float(PP.mlp_apply(probes["source"], v)[0]),
                                           judge=s.get("judge")))
        if rep:
            ends = [len(hf.decode(rep["ids"][:k + 1])) for k in range(len(rep["ids"]))]
            for sj, sen in enumerate(rep.get("sentences", [])):
                lo, hi = sen["span"]
                tk = [len(pids) + k for k, e in enumerate(ends) if e > lo and (k == 0 or ends[k - 1] < hi)]
                if tk:
                    v = H[tk].mean(0, keepdims=True)
                    res["sentences"].append(dict(s=sj, subject=float(PP.mlp_apply(probes["subject"], v)[0]),
                                                 support=float(PP.mlp_apply(probes["support"], v)[0]),
                                                 judge=sen.get("judge"), support_judge=sen.get("support_judge")))
        out.append(res)
        json.dump(dict(layer=L, rows=out), open(a.out, "w"))
        print("%d/%d  %.0f s  (%d prompt + %d reply tokens)  %s" % (
            n + 1, len(pick), time.monotonic() - t, len(pids), len(rep["ids"]) if rep else 0, r["q"][:50]), flush=True)
    print("done %.0f min" % ((time.monotonic() - t0) / 60))


if __name__ == "__main__":
    main()
