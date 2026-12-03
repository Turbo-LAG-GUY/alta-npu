#!/usr/bin/env python3
"""eval_planner.py (2026-12-02, x86 PC, GPU): scores the Alta Chat planner. The SmolLM2-1.7B-Instruct in fp32 (--dtype), greedy,
96 new tokens, stop at <|im_end|>; prompt ids built like agent.py (common.Prompter); replies parsed with agent.py's
regex (no <tool_call> block or bad JSON = no tool).
  --mode full  today's planner (524-token system prompt)      --mode none  no system message (the LoRA's setting)
  --adapter DIR  a PEFT LoRA on top
Correct = the set of tools called equals the gold set (eval_real.jsonl: hand-labeled; val.jsonl: generated, held
out). Also counted: replies with a <tool_call> block, queries with a content word, read_file path = the message's.
Usage: eval_planner.py --mode full|none [--adapter DIR] [--sets real,val] [--name NAME]
Writes WORK/results/<name>.json (summary + every reply).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, IM_END, MODEL_17B, PATH_RX, WORK, Prompter, parse, toolset, useful_query  # noqa: E402


def load_set(name):
    path = os.path.join(HERE, "eval_real.jsonl") if name == "real" else WORK + "/data/%s.jsonl" % name
    rows = [json.loads(ln) for ln in open(path)]
    for r in rows:
        if "gold" not in r:
            r["gold"] = toolset(r["calls"])
    return rows


def load_model(adapter=None, device="cuda:0", dtype="float32"):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODEL_17B, dtype=getattr(torch, dtype)).to(device)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    return m


def generate(model, pr, prompts, max_new=96, bs=16):
    """greedy replies for lists of prompt ids (left-padded batches); -> list of (reply ids, reply text)"""
    import torch
    dev = next(model.parameters()).device
    out = []
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    res = [None] * len(prompts)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        L = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), L), IM_END, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for j, i in enumerate(idx):
            p = prompts[i]
            ids[j, L - len(p):] = torch.tensor(p)
            att[j, L - len(p):] = 1
        with torch.no_grad():
            g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), max_new_tokens=max_new,
                               do_sample=False, eos_token_id=IM_END, pad_token_id=IM_END)
        for j, i in enumerate(idx):
            r = g[j, L:].tolist()
            if IM_END in r:
                r = r[:r.index(IM_END)]
            res[i] = (r, pr.dec(r))
    return res


def score(rows, replies):
    items, by = [], {}
    for r, (ids, text) in zip(rows, replies):
        calls, has = parse(text)
        got = toolset(calls)
        ok = got == r["gold"]
        paths = PATH_RX.findall(r["input"])
        path_ok = all(str((c.get("arguments") or {}).get("path")) in paths for c in calls if c.get("name") == "read_file")
        q_ok = all(useful_query(c) for c in calls)
        items.append(dict(input=r["input"], kind=r.get("kind"), gold=r["gold"], got=got, ok=ok, tool_call=has,
                          path_ok=path_ok, query_ok=q_ok, reply=text, n_tokens=len(ids), reply_ids=ids))
        k = by.setdefault(r.get("kind", "?"), [0, 0])
        k[0] += ok
        k[1] += 1
    n = len(items)
    summ = dict(n=n, correct=sum(i["ok"] for i in items), acc=round(sum(i["ok"] for i in items) / max(1, n), 4),
                tool_call_block=sum(i["tool_call"] for i in items), path_ok=sum(i["path_ok"] for i in items),
                query_ok=sum(i["query_ok"] for i in items),
                mean_reply_tokens=round(sum(i["n_tokens"] for i in items) / max(1, n), 1),
                by_kind={k: "%d/%d" % tuple(v) for k, v in sorted(by.items())})
    return summ, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "none"], required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--sets", default="real,val")
    ap.add_argument("--name")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--dtype", default="float32")             # fp32 = the simulator's reference
    a = ap.parse_args()
    name = a.name or ("base-%s" % a.mode if not a.adapter else "%s-%s" % (os.path.basename(a.adapter.rstrip("/")),
                                                                         a.mode))
    pr = Prompter()
    model = load_model(a.adapter, a.device, a.dtype)
    out = dict(name=name, mode=a.mode, adapter=a.adapter, dtype=a.dtype, prompt_tokens_fixed=len(pr.ids("", a.mode)),
               time=time.strftime("%Y-%m-%d %H:%M:%S"), sets={})
    for s in a.sets.split(","):
        rows = load_set(s)
        t = time.monotonic()
        replies = generate(model, pr, [pr.ids(r["input"], a.mode) for r in rows], bs=a.bs)
        summ, items = score(rows, replies)
        summ["seconds"] = round(time.monotonic() - t, 1)
        out["sets"][s] = dict(summary=summ, items=items)
        print(name, s, json.dumps(summ), flush=True)
    os.makedirs(WORK + "/results", exist_ok=True)
    json.dump(out, open(WORK + "/results/%s.json" % name, "w"), indent=1)


if __name__ == "__main__":
    main()
