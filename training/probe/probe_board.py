#!/usr/bin/env python3
"""probe_board.py (2026-12-03): phase A of ~/Documents/AI_Projects/ALTA_NPU_TRAINING_COMPUTE_AND_SRAM.md applied to
Alta Chat's topic probe (chat/PROBE-PLAN.md): the probe's three MLP heads (source / subject / support) trained ON THE
BOARD with the PC's recipe (chat/probe_pc.py _mlp_weights), numpy + OpenBLAS on the A73s, then compared with the
PC-trained heads. The features are the PC's (HF bf16 SmolLM2-1.7B, layer 16, x / rms(x), mean over each span; the
engine's 8-bit states correlate 0.96-0.997 with them). Features made by the board's own engine need NPU runs
(Jordan's OK per step).

Private data (built from Jordan's notes): inputs and outputs stay in ~/Documents/AI_Projects/alta-chat-data/
probe-board/ (mode 700), never in the public repo; the log and summary hold numbers only. Shipped heads
(npu-llm/models/jb/probe/, alta-chat-data/probe/) are read, never written.

Recipe = probe_pc.py: in = (x - mu) / (sd + 1e-4), sd unbiased (as torch.std); Dropout 0.2 -> Linear(2048, 128) ->
exact GELU -> Dropout 0.2 -> Linear(128, 1); mean BCE with logits on the judge's soft labels; AdamW lr 1e-3, betas
0.9 / 0.999, eps 1e-8, weight decay 1e-2 on every parameter (torch's default group); 400 full-batch steps; torch's
Linear init (uniform +-1/sqrt(fan_in)). The RNG is not torch's, so compare scores and AUC, not weights.

usage: probe_board.py strict|fit|both|time [--steps 400] [--out DIR]
  strict  train on the generated questions ("gen-*"), score the hand-written ones (the PC's honest split) and do
          the same with the PC's gen-only heads (probe-gen.npz): AUC vs the judge (label >= 0.5), score correlation
  fit     the final heads on all rows -> probe-board-all.npz; score correlation and AUC next to the shipped
          probe-all.npz (in-sample for both)
  time    5 steps of the subject head only: the step time
"""
import argparse
import json
import math
import os
import platform
import sys
import time

import numpy as np

HOME = os.path.expanduser("~")
DATA = HOME + "/Documents/AI_Projects/alta-chat-data/probe-board"
FEAT = DATA + "/l16-sources-20261203-021802.npz"
PC_ALL = HOME + "/Documents/AI_Projects/npu-llm/models/jb/probe/probe-all.npz"
PC_GEN = HOME + "/Documents/AI_Projects/alta-chat-data/probe/probe-gen.npz"
HEADS = ("source", "subject", "support")
INV_SQ2 = np.float32(1.0 / math.sqrt(2.0))
INV_SQ2PI = np.float32(1.0 / math.sqrt(2.0 * math.pi))


def log(*a):
    print(*a, flush=True)


def erf(x):
    """erf of a float32 array: Numerical Recipes' erfcc (Chebyshev fit, fractional error < 1.2e-7 in erfc)"""
    z = np.abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    r = t * np.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (
        -0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    return np.where(x >= 0, 1.0 - r, r - 1.0).astype(x.dtype)


def erf_selftest():
    x = np.linspace(-6, 6, 20001).astype(np.float32)
    ref = np.array([math.erf(float(v)) for v in x])
    return float(np.abs(erf(x).astype(np.float64) - ref).max())


def gelu_parts(h):
    """exact GELU (torch's default) and its derivative"""
    phi = 0.5 * (1.0 + erf(h * INV_SQ2))
    return h * phi, phi + h * np.exp(-0.5 * h * h) * INV_SQ2PI


def auc(score, y):                                      # = chat/probe_compare.py's (ties get their average rank)
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def score(P, X):
    """the head's logit, eval mode (no dropout): w2 . gelu(W1 (x - mu) / sd + b1) + b2"""
    h = ((X.astype(np.float32) - P["mu"]) / P["sd"]) @ P["w1"].T + P["b1"]
    return gelu_parts(h)[0] @ P["w2"] + P["b2"][0]


def forward_backward(P, Xd, y, mh):
    """mean BCE-with-logits loss and the gradients of [W1, b1, w2, b2]; Xd = the (dropped, scaled) input,
    mh = the hidden layer's dropout mask times 1/keep (ones = no dropout)"""
    W1, b1, w2, b2 = P
    H = Xd @ W1.T
    H += b1
    G, dG = gelu_parts(H)
    G *= mh
    z = G @ w2 + b2[0]
    p = 0.5 * (1.0 + np.tanh(0.5 * z))                     # sigmoid without overflow
    dz = (p - y) / y.dtype.type(len(y))
    dH = np.outer(dz, w2)
    dH *= mh
    dH *= dG
    loss = float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))
    return loss, [dH.T @ Xd, dH.sum(0), G.T @ dz, np.array([dz.sum()], dz.dtype)]


def gradcheck(seed=3):
    """analytic gradients vs central differences, float64, no dropout"""
    rng = np.random.default_rng(seed)
    N, D, hid = 40, 12, 6
    X, y = rng.standard_normal((N, D)), rng.random(N)
    P = [rng.standard_normal((hid, D)) * 0.4, rng.standard_normal(hid) * 0.1, rng.standard_normal(hid) * 0.4,
         rng.standard_normal(1) * 0.1]
    _, g = forward_backward(P, X, y, np.ones((N, hid)))
    worst, eps = 0.0, 1e-6
    for pi, p in enumerate(P):
        for j in range(min(p.size, 20)):
            idx = np.unravel_index(j * 7 % p.size, p.shape)
            old = p[idx]
            p[idx] = old + eps
            lp, _ = forward_backward(P, X, y, np.ones((N, hid)))
            p[idx] = old - eps
            lm, _ = forward_backward(P, X, y, np.ones((N, hid)))
            p[idx] = old
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - g[pi][idx]) / max(1e-8, abs(num) + abs(g[pi][idx])))
    return worst


def fit_mlp(X, soft, hidden=128, steps=400, lr=1e-3, wd=1e-2, drop=0.2, seed=7, tag=""):
    X = X.astype(np.float32)
    y = np.asarray(soft, np.float32)
    N, D = X.shape
    mu = X.mean(0, dtype=np.float64).astype(np.float32)
    sd = (X.std(0, ddof=1, dtype=np.float64) + 1e-4).astype(np.float32)
    Xn = (X - mu) / sd
    rng = np.random.default_rng(seed)
    bd, bh = 1.0 / math.sqrt(D), 1.0 / math.sqrt(hidden)
    P = [rng.uniform(-bd, bd, (hidden, D)), rng.uniform(-bd, bd, hidden), rng.uniform(-bh, bh, hidden),
         rng.uniform(-bh, bh, 1)]
    P = [p.astype(np.float32) for p in P]
    M = [np.zeros_like(p) for p in P]
    V = [np.zeros_like(p) for p in P]
    keep = 1.0 - drop
    inv = np.float32(1.0 / keep)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    Xd = np.empty_like(Xn)
    t0 = time.monotonic()
    for t in range(1, steps + 1):
        np.multiply(Xn, rng.random((N, D), dtype=np.float32) < keep, out=Xd)
        Xd *= inv
        mh = (rng.random((N, hidden), dtype=np.float32) < keep).astype(np.float32) * inv
        loss, grads = forward_backward(P, Xd, y, mh)
        bc1, bc2 = 1.0 - beta1 ** t, 1.0 - beta2 ** t
        for p_, g_, m_, v_ in zip(P, grads, M, V):        # = torch.optim.AdamW (single tensor path)
            p_ *= np.float32(1.0 - lr * wd)
            m_ *= np.float32(beta1)
            m_ += np.float32(1.0 - beta1) * g_
            v_ *= np.float32(beta2)
            v_ += np.float32(1.0 - beta2) * g_ * g_
            p_ -= np.float32(lr / bc1) * m_ / (np.sqrt(v_) / np.float32(math.sqrt(bc2)) + np.float32(eps))
        if t == 1 or t % 100 == 0 or t == steps:
            log("  %-16s step %3d / %d  train loss (dropout on) %.4f  %.1f s" % (tag, t, steps, loss,
                                                                                 time.monotonic() - t0))
    return dict(mu=mu, sd=sd, w1=P[0], b1=P[1], w2=P[2], b2=P[3]), time.monotonic() - t0


def load():
    z = np.load(FEAT)
    sm, em = json.loads(str(z["src_meta"])), json.loads(str(z["sent_meta"]))
    return {
        "source": (z["src"], np.array([m["judge"] for m in sm], np.float32),
                   np.array([m["group"].startswith("gen-") for m in sm])),
        "subject": (z["sent_mean"], np.array([m["judge"] for m in em], np.float32),
                    np.array([m["group"].startswith("gen-") for m in em])),
        "support": (z["sent_mean"], np.array([m["support_judge"] for m in em], np.float32),
                    np.array([m["group"].startswith("gen-") for m in em])),
    }


def pc_head(path, h):
    z = np.load(path)
    return {k: z["%s_%s" % (h, k)].astype(np.float32) for k in ("mu", "sd", "w1", "b1", "w2", "b2")}


def run_strict(data, steps, out):
    res = {}
    for h in HEADS:
        X, soft, gen = data[h]
        y = soft >= 0.5
        P, secs = fit_mlp(X[gen], soft[gen], steps=steps, tag=h + " (gen)")
        sb, sp = score(P, X[~gen]), score(pc_head(PC_GEN, h), X[~gen])
        res[h] = dict(train_rows=int(gen.sum()), test_rows=int((~gen).sum()), test_yes=int(y[~gen].sum()),
                      train_s=round(secs, 1), auc_board=round(auc(sb, y[~gen]), 4), auc_pc=round(auc(sp, y[~gen]), 4),
                      score_r=round(float(np.corrcoef(sb, sp)[0, 1]), 4))
        log("STRICT %-8s hand-written %d rows (%d yes): AUC board %.4f, PC %.4f; score r %.4f; %.0f s" % (
            h, res[h]["test_rows"], res[h]["test_yes"], res[h]["auc_board"], res[h]["auc_pc"], res[h]["score_r"],
            secs))
        np.savez(DATA + "/probe-board-gen-%s.npz" % h, **P)
    return res


def run_fit(data, steps, out):
    res, allP = {}, {"layer": np.array(16)}
    for h in HEADS:
        X, soft, _ = data[h]
        y = soft >= 0.5
        P, secs = fit_mlp(X, soft, steps=steps, tag=h + " (all)")
        allP.update({"%s_%s" % (h, k): v for k, v in P.items()})
        sb, sp = score(P, X), score(pc_head(PC_ALL, h), X)
        res[h] = dict(rows=int(len(X)), yes=int(y.sum()), train_s=round(secs, 1),
                      auc_board_in_sample=round(auc(sb, y), 4), auc_pc_in_sample=round(auc(sp, y), 4),
                      score_r=round(float(np.corrcoef(sb, sp)[0, 1]), 4))
        log("FIT    %-8s all %d rows: in-sample AUC board %.4f, shipped PC head %.4f; score r %.4f; %.0f s" % (
            h, res[h]["rows"], res[h]["auc_board_in_sample"], res[h]["auc_pc_in_sample"], res[h]["score_r"], secs))
    np.savez(DATA + "/probe-board-all.npz", **allP)
    log("wrote %s/probe-board-all.npz (same keys as probe-all.npz)" % DATA)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("strict", "fit", "both", "time", "seeds"))
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out", default="")
    ap.add_argument("--head", default="subject", choices=HEADS)
    ap.add_argument("--seeds", default="8,9,10")
    a = ap.parse_args()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    summary = dict(what=a.what, steps=a.steps, host=platform.node(), numpy=np.__version__,
                   blas_threads=os.environ.get("OPENBLAS_NUM_THREADS", "default"),
                   affinity=sorted(os.sched_getaffinity(0)), erf_max_abs_err=erf_selftest(),
                   gradcheck_worst_rel=gradcheck())
    log("probe_board: %s, %d steps; erf max abs error %.2e; gradient check worst rel %.2e; OPENBLAS_NUM_THREADS=%s; "
        "CPUs %s" % (a.what, a.steps, summary["erf_max_abs_err"], summary["gradcheck_worst_rel"],
                     summary["blas_threads"], summary["affinity"]))
    if summary["gradcheck_worst_rel"] > 1e-5 or summary["erf_max_abs_err"] > 5e-7:
        log("self-test FAILED: not training")
        return 1
    data = load()
    t0 = time.monotonic()
    if a.what == "time":
        X, soft, _ = data["subject"]
        _, secs = fit_mlp(X, soft, steps=5, tag="subject (time)")
        summary["subject_s_per_step"] = round(secs / 5, 3)
        log("subject head, %d rows: %.3f s per step -> %.0f s for 400" % (len(X), secs / 5, secs / 5 * 400))
    if a.what == "seeds":                                 # strict split, one head, other seeds: the noise floor
        X, soft, gen = data[a.head]
        y = soft >= 0.5
        seeds = [int(s) for s in a.seeds.split(",")]
        aucs = []
        for s in seeds:
            P, secs = fit_mlp(X[gen], soft[gen], steps=a.steps, seed=s, tag="%s seed %d" % (a.head, s))
            aucs.append(round(auc(score(P, X[~gen]), y[~gen]), 4))
            log("SEED   %-8s seed %d: hand-written AUC %.4f (%.0f s)" % (a.head, s, aucs[-1], secs))
        summary["seeds"] = dict(head=a.head, seeds=seeds, auc_board=aucs,
                                auc_pc=round(auc(score(pc_head(PC_GEN, a.head), X[~gen]), y[~gen]), 4),
                                mean=round(float(np.mean(aucs)), 4), sd=round(float(np.std(aucs, ddof=1)), 4))
        log("SEEDS  %s" % json.dumps(summary["seeds"]))
    if a.what in ("strict", "both"):
        summary["strict"] = run_strict(data, a.steps, a.out)
    if a.what in ("fit", "both"):
        summary["fit"] = run_fit(data, a.steps, a.out)
    summary["total_s"] = round(time.monotonic() - t0, 1)
    if a.out:
        with open(os.path.join(a.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
    log(json.dumps(summary))


if __name__ == "__main__":
    sys.exit(main())
