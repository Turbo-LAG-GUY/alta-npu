#!/usr/bin/env python3
"""train_lora.py (2026-12-02, x86 PC, one GPU): a LoRA that makes SmolLM2-1.7B-Instruct act as Alta Chat's tool
planner WITHOUT the 524-token system prompt. Input = agent.py's planner ids with no system message (common.Prompter
mode 'none'); target = common.render(calls) + <|im_end|>; loss on the target only. bf16 weights, fp32 LoRA, AdamW,
cosine schedule; val loss after each epoch; the adapter of the last epoch is saved (PEFT format).
  --targets qv | all   q_proj,v_proj (cheapest beside the NPU) or every linear layer
Usage: train_lora.py --name NAME [--targets qv] [--rank 8] [--epochs 3] [--lr 2e-4] [--device cuda:0]
Writes WORK/adapters/NAME/ (adapter + train_log.json).
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import IM_END, MODEL_17B, WORK, Prompter, render  # noqa: E402

TARGETS = {"qv": ["q_proj", "v_proj"], "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                  "down_proj"]}


def examples(pr, path):
    out = []
    for ln in open(path):
        r = json.loads(ln)
        p = pr.ids(r["input"], "none")
        t = pr.enc(render(r["calls"])) + [IM_END]
        out.append((p + t, len(p)))
    return out


def batches(ex, bs, rng=None):
    idx = list(range(len(ex)))
    if rng:
        rng.shuffle(idx)
    for b in range(0, len(idx), bs):
        yield [ex[i] for i in idx[b:b + bs]]


def collate(batch, torch, dev):
    L = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), L), IM_END, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for j, (x, np_) in enumerate(batch):          # right padding (training)
        ids[j, :len(x)] = torch.tensor(x)
        lab[j, np_:len(x)] = torch.tensor(x[np_:])
        att[j, :len(x)] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--targets", choices=list(TARGETS), default="qv")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    pr = Prompter()
    tr, va = examples(pr, WORK + "/data/train.jsonl"), examples(pr, WORK + "/data/val.jsonl")
    model = AutoModelForCausalLM.from_pretrained(MODEL_17B, dtype=torch.bfloat16).to(a.device)
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha or 2 * a.rank, lora_dropout=0.05, target_modules=TARGETS[a.targets],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()                  # LoRA weights in fp32, the base stays bf16
    ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("train %d val %d examples; LoRA %s r%d: %d params" % (len(tr), len(va), a.targets, a.rank, ntrain),
          flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(tr) / a.bs)
    warm = max(1, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) *
                                              0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    log = dict(args=vars(a), params=ntrain, n_train=len(tr), n_val=len(va), epochs=[])

    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in batches(va, a.bs):
                ids, lab, att = collate(b, torch, a.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=ids, attention_mask=att, labels=lab)
                k = int((lab[:, 1:] != -100).sum())
                tot += float(out.loss) * k
                n += k
        model.train()
        return tot / max(1, n)

    t0, step = time.monotonic(), 0
    log["val_loss_before"] = val_loss()
    print("val loss before %.4f" % log["val_loss_before"], flush=True)
    model.train()
    for ep in range(a.epochs):
        run, cnt = 0.0, 0
        for b in batches(tr, a.bs, rng):
            ids, lab, att = collate(b, torch, a.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            run += float(loss)
            cnt += 1
            step += 1
            if step % 50 == 0:
                print("  step %d/%d loss %.4f  %.0f s" % (step, steps, run / cnt, time.monotonic() - t0), flush=True)
        vl = val_loss()
        log["epochs"].append(dict(epoch=ep + 1, train_loss=run / max(1, cnt), val_loss=vl,
                                  seconds=round(time.monotonic() - t0, 1)))
        print("epoch %d train %.4f val %.4f" % (ep + 1, run / max(1, cnt), vl), flush=True)
    out = WORK + "/adapters/" + a.name
    model.save_pretrained(out)
    json.dump(log, open(out + "/train_log.json", "w"), indent=1)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
