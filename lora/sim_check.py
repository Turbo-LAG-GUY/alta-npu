#!/usr/bin/env python3
"""sim_check.py (2026-12-02, x86 PC, CPU only): does the planner still pick the same tools when the base model runs
in the engine's 8-bit format? Uses llm/ref's simulator of today's 1.7B layout (as l2k_int16.py "base": rotation,
4 jobs per step, per-job output scales, static input scales from the usual calibration texts, position 0 on the
CPU, down = 4 input pieces x 4 range-grouped jobs, head fp32).
A LoRA is NOT merged: it runs as a float side path beside each step (what the engine would do on the CPU). Its
delta dW = (alpha / r) B A goes through the same transform as the step's weight (llm/ref rotate(): norm weight
folded in, residual rotation Q, per-head R on v / o, block Hadamard on the down input), and y += x dW^T.
Per question, as the engine runs it: the prompt goes through the NPU's 8-bit format (one prefill; its last position
picks reply token 0), then the fp32 reply from eval_planner.py (results/<ref>.json, reply_ids) is teacher-forced
through the CPU decode path (the jobs' int8 weights, float activations; the engine uses int16 activations). All reply
tokens = the sim's argmax -> same reply. At the first difference the sim takes over: the cache is cut there and the
reply continues greedily on the decode path. --pessimistic: the reply through the 8-bit prefill too (first version).
Usage: sim_check.py --ref RESULTS_NAME --mode full|none [--adapter DIR] [--set real] [--limit N]
Writes WORK/results/sim-<ref>.json.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.expanduser("~/alta-npu/llm/ref")
MD = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct")
os.environ.setdefault("OPENBLAS_CORETYPE", "ZEN")
os.environ["L2J_GROUP"], os.environ["L2J_JOBS"], os.environ["L2J_KS"] = "range", "4", "4"   # today's down layout
sys.argv[1:1] = [MD, "256"]                    # l2g_outliers / l2j_down_split read MODEL_DIR TOKENS at import
sys.path.insert(0, REF)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import l2g_outliers as G  # noqa: E402
import l2_quality  # noqa: E402
import l2j_down_split as S  # noqa: E402
from smollm import SmolLM, Quant, _w  # noqa: E402
from common import IM_END, PATH_RX, WORK, Prompter, parse, toolset, useful_query  # noqa: E402

del sys.argv[1:3]
K, JOBS = 4, 4
STEPS = {"qkv": ("q", "k", "v"), "o": ("o",), "gateup": ("gate", "up"), "down": ("down",)}
PEFT = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def memo(f):
    box = []

    def g(**kw):
        if kw:                       # called with W=delta: the transform itself, not cached
            return f(**kw)
        if not box:
            box.append(np.ascontiguousarray(f(), np.float32))
        return box[0]
    return g


def load_lora(path, m):
    """PEFT adapter -> {layer: {name: dW (out, in) fp32}}"""
    from safetensors.numpy import load_file
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    t = load_file(os.path.join(path, "adapter_model.safetensors"))
    scale = cfg["lora_alpha"] / cfg["r"]
    out = {}
    for li in range(m.L):
        for n, hf in PEFT.items():
            a = "base_model.model.model.layers.%d.%s.lora_A.weight" % (li, hf)
            b = "base_model.model.model.layers.%d.%s.lora_B.weight" % (li, hf)
            if a in t:
                out.setdefault(li, {})[n] = scale * (t[b].astype(np.float32) @ t[a].astype(np.float32))
    return out, cfg


class Side:
    """mix-in: y = the step's quantized output + x @ D^T (D = the rotated LoRA delta of the fused step)"""
    deltas = {}

    def linear(self, key, x, W):
        y = super().linear(key, x, W)
        D = self.deltas.get(key)
        return y if D is None else (y + x @ D.T).astype(np.float32)


class Prefill(Side, S.SplitDown):
    pass


class FP(Side, Quant):
    """--fp32: no quantization at all (the rotated model in fp32 + the side path): checks the delta rotation"""


class Decode(Side, Quant):
    """the CPU decode: the jobs' int8 weights (QuantG groups), float activations"""

    def linear(self, key, x, W):
        if key == "head":
            return x @ _w(W).T if not self.quant_head else super().linear(key, x, W)
        (Wq, sw), gid = G.QuantG.wgroups(self, key, W)
        y = (x @ Wq.T.astype(np.float32)) * sw[None, :]
        D = self.deltas.get(key)
        return y.astype(np.float32) if D is None else (y + x @ D.T).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="results name from eval_planner.py (fp32 replies)")
    ap.add_argument("--mode", choices=["full", "none"], required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--set", default="real")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--pessimistic", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--w8only", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    t0 = time.monotonic()
    pr = Prompter()
    ref = json.load(open(WORK + "/results/%s.json" % a.ref))["sets"][a.set]["items"]
    if a.limit:
        ref = ref[:a.limit]
    tok = Tokenizer.from_file(MD + "/tokenizer.json")
    m = SmolLM(MD)
    Quant.CACHE, Quant.F64 = True, False          # int8 weights kept (1.7 GB); float32 accumulation (as l2k on big)
    calib, _ = l2_quality.texts(tok)
    orig = [dict(d) for d in m.layers]            # the rotation lambdas take W=delta too
    what = G.rotate(m, m.layers)
    rot = m.layers
    for d in rot:                                 # rotated weights computed once (fp32, ~6.8 GB)
        for n in ("q", "k", "v", "o", "gate", "up", "down"):
            d[n] = memo(d[n])
        G.fused(d)
    rec, chin, chout = G.calibrate3(m, calib)
    prng = S.piece_ranges(m, calib, K)
    print("setup: %s; calibration %.0f s" % (what, time.monotonic() - t0), flush=True)
    deltas, lcfg = {}, None
    if a.adapter:
        lora, lcfg = load_lora(a.adapter, m)
        for li, dd in lora.items():
            for step, names in STEPS.items():
                if not any(n in dd for n in names):
                    continue
                parts = []
                for n in names:
                    W = orig[li][n]
                    shape = W.shape if hasattr(W, "shape") else _w(W).shape
                    dW = dd.get(n, np.zeros(shape, np.float32))
                    parts.append(rot[li][n](W=dW))     # the same transform as the weight
                deltas["%d.%s" % (li, step)] = np.ascontiguousarray(np.concatenate(parts), np.float32)
        print("LoRA %s: %d steps with a side path" % (a.adapter, len(deltas)), flush=True)
    Side.deltas = deltas
    Quant.WGROUPS, Quant.WGROUPS_BY = JOBS, None
    pre = Prefill(K, prng, "w8a8", True, rec, chout=chout, per_job_out=True, quant_head=False, fp_first=True,
                  jobs=JOBS)
    dec = Decode("w8", True, quant_head=False)
    dec.group_by = "w"
    if a.fp32:
        pre = dec = FP("fp32", True, quant_head=False)
    if a.w8only:                                  # diagnosis: int8 weights everywhere, no 8-bit activations
        pre = dec
    items, same, ok_n = [], 0, 0
    for i, r in enumerate(ref):
        t = time.monotonic()
        p = pr.ids(r["input"], a.mode)
        rep = list(r["reply_ids"]) + ([IM_END] if len(r["reply_ids"]) < 96 else [])   # 96 = cut, no end token
        ids = p + rep
        cache = []
        if a.pessimistic:
            logits = m.forward(ids, pre, cache)
            am = np.argmax(logits[len(p) - 1:len(ids) - 1], -1)
        else:
            lp = m.forward(p, pre, cache)                       # the prompt: NPU 8-bit format
            am = [int(np.argmax(lp[-1]))]
            if len(rep) > 1:                                    # the reply: CPU decode path, teacher-forced
                am += list(np.argmax(m.forward(rep[:-1], dec, cache), -1))
            am = np.asarray(am)
        diff = np.nonzero(am != np.asarray(rep))[0]
        if len(diff) == 0:
            out = r["reply_ids"]
            first = None
        else:
            first = int(diff[0])
            keep = len(p) + first
            cache[:] = [(k[:keep], v[:keep]) for k, v in cache]
            out = rep[:first] + [int(am[first])]
            while out[-1] != IM_END and len(out) < 96:
                lg = m.forward([out[-1]], dec, cache)
                out.append(int(np.argmax(lg[-1])))
            out = [x for x in out if x != IM_END]
        text = pr.dec(out)
        calls, has = parse(text)
        got = toolset(calls)
        paths = PATH_RX.findall(r["input"])
        it = dict(input=r["input"], kind=r.get("kind"), gold=r["gold"], fp_got=r["got"], fp_ok=r["ok"], got=got,
                  ok=got == r["gold"], same_reply=first is None, first_diff=first, reply=text, fp_reply=r["reply"],
                  query_ok=all(useful_query(c) for c in calls),
                  path_ok=all(str((c.get("arguments") or {}).get("path")) in paths for c in calls
                              if c.get("name") == "read_file"))
        items.append(it)
        same += first is None
        ok_n += it["ok"]
        print("%3d/%d same=%s ok=%s fp_ok=%s  %.0f s  %s" % (i + 1, len(ref), first is None, it["ok"], r["ok"],
                                                            time.monotonic() - t, r["input"][:60].replace("\n", " ")),
              flush=True)
    summ = dict(n=len(items), same_reply=same, correct=ok_n, fp_correct=sum(i["fp_ok"] for i in items),
                tools_changed=sum(i["got"] != i["fp_got"] for i in items), minutes=round((time.monotonic() - t0) / 60, 1))
    out = dict(ref=a.ref, mode=a.mode, adapter=a.adapter, lora=lcfg and dict(r=lcfg["r"], alpha=lcfg["lora_alpha"],
               targets=lcfg["target_modules"]), layout="l2k base (today's 1.7B 8-bit) + float LoRA side path",
               summary=summ, items=items)
    out["path"] = "pessimistic: reply through the 8-bit prefill" if a.pessimistic else "prompt 8-bit, reply decode"
    json.dump(out, open(WORK + "/results/sim%s-%s.json" % (a.tag, a.ref), "w"), indent=1, default=str)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
