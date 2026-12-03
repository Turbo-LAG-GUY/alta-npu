#!/usr/bin/env python3
"""probe_pc.py (2026-12-03): steps 2-5 of PROBE-PLAN.md, on the x86 PC (~/Documents/AI_Projects/.venv-lora: torch,
transformers; GPUs). Input: probe_data.py's sources-*.jsonl from the board. Work dir: npu-llm/probe/ (private data).

  replies  IN OUT      the 1.7B (HF, bf16) writes 2 replies per question from the agent's exact prompt: temp 0.2
                       (Auto's grounded setting) and 0.8 (more drift to learn from); max 160 new tokens
  label    IN OUT      teacher = BAAI/bge-reranker-v2-m3 (568M cross-encoder; the board's reranker is jina-tiny):
                       each (question, source) and (question, reply sentence) pair, and each sentence's best match
                       among its sources
  judge    IN OUT      Qwen3-8B (bf16 over both GPUs, no thinking), P(yes) from one forward pass: is each source
                       about the question; does each reply sentence still answer it (the whole reply in view, the
                       sentence marked: the reranker alone scored "It is used to ..." 0.001 for losing the subject)
  features IN OUT.npz  the residual stream (x / rms(x), the engine's x before the final norm) after layers LAYERS,
                       mean over each source span and over each reply sentence (and its last token)
  train    IN.npz LAB  logistic probes per layer, 5 folds grouped by question; AUC against the teacher's labels,
                       next to what Alta Chat has now (jina-tiny score, coverage, kb.relevance's flag; for sentences
                       the share of the question's words)
"""
import json
import os
import re
import sys
import time

import numpy as np
import torch

LM = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct")
JUDGE = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/Qwen3-8B")
RERANK = "BAAI/bge-reranker-v2-m3"
LAYERS = [4, 8, 12, 16, 20, 24]
STOP = set("the a an of to in on for and or is are was were be been it its this that these those with as at by from "
           "what which who how why when where does do did can could should would will my your our me you i".split())


def load(path):
    return [json.loads(ln) for ln in open(path)]


def dump(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def chat_prefix(r):
    """the chat template as agent.py builds it (system, user, assistant header); returns text, user offset"""
    head = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n" % r["system"]
    return head + r["user"] + "<|im_end|>\n<|im_start|>assistant\n", len(head)


def sentences(text):
    """reply -> [(start, end)] char spans: sentence ends and line breaks (lists)"""
    out, st = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        if text[st:m.start()].strip():
            out.append((st, m.start()))
        st = m.end()
    if text[st:].strip():
        out.append((st, len(text)))
    return [(a, b) for a, b in out if len(text[a:b].split()) >= 3]


# ---------------------------------------------------------------- replies
def replies(inp, out, temps=(0.2, 0.8), max_new=160, bs=16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LM)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(LM, dtype=torch.bfloat16).cuda().eval()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    rows = load(inp)
    torch.manual_seed(7)
    t0 = time.monotonic()
    for i in range(0, len(rows), bs):
        part = rows[i:i + bs]
        enc = tok([chat_prefix(r)[0] for r in part], return_tensors="pt", padding=True).to("cuda")
        for temp in temps:
            with torch.no_grad():
                g = model.generate(**enc, do_sample=True, temperature=temp, top_p=0.9, top_k=40, max_new_tokens=max_new,
                                   eos_token_id=end, pad_token_id=tok.pad_token_id)
            for r, ids in zip(part, g[:, enc["input_ids"].shape[1]:].tolist()):
                ids = ids[:ids.index(end)] if end in ids else ids
                ids = [t for t in ids if t != tok.pad_token_id]
                r.setdefault("replies", []).append(dict(temp=temp, ids=ids, text=tok.decode(ids)))
        print("%d / %d, %.0f s" % (i + len(part), len(rows), time.monotonic() - t0), flush=True)
    dump(rows, out)


# ---------------------------------------------------------------- labels
class Reranker:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(RERANK)
        self.model = AutoModelForSequenceClassification.from_pretrained(RERANK, dtype=torch.float16).cuda().eval()

    def __call__(self, pairs, bs=32):
        out = []
        for i in range(0, len(pairs), bs):
            enc = self.tok([a for a, _ in pairs[i:i + bs]], [b for _, b in pairs[i:i + bs]], padding=True,
                           truncation=True, max_length=512, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out += torch.sigmoid(self.model(**enc).logits.float().view(-1)).tolist()
        return out


def body(src_text):
    return re.sub(r"^\[\d+\] \(from [^\n]*\)\n", "", src_text)


def label(inp, out):
    rr = Reranker()
    rows = load(inp)
    t0 = time.monotonic()
    for i, r in enumerate(rows):
        srcs = [body(s["text"]) for s in r["sources"]]
        for s, v in zip(r["sources"], rr([(r["q"], t) for t in srcs])):
            s["teacher"] = v
        for rep in r.get("replies", []):
            sp = sentences(rep["text"])
            sents = [rep["text"][a:b] for a, b in sp]
            on = rr([(r["q"], s) for s in sents]) if sents else []
            sup = rr([(s, t) for s in sents for t in srcs]) if sents and srcs else []
            rep["sentences"] = [dict(span=[a, b], on_topic=on[k],
                                     support=max(sup[k * len(srcs):(k + 1) * len(srcs)]) if srcs else 0.0)
                                for k, (a, b) in enumerate(sp)]
        if i % 50 == 0:
            print("%d / %d, %.0f s" % (i + 1, len(rows), time.monotonic() - t0), flush=True)
    dump(rows, out)


def judge(inp, out, bs=8):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(JUDGE)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map="auto",
                                                 max_memory={0: "10GiB", 1: "10GiB"}).eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]

    def ask(prompts):
        out = []
        for i in range(0, len(prompts), bs):
            texts = [tok.apply_chat_template([dict(role="user", content=p)], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for p in prompts[i:i + bs]]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                lg = model(**enc).logits[:, -1].float()
            p = torch.softmax(lg, -1)
            py, pn = p[:, yes].sum(-1), p[:, no].sum(-1)
            out += (py / (py + pn + 1e-9)).tolist()
        return out
    rows = load(inp)
    t0 = time.monotonic()
    for i, r in enumerate(rows):
        srcs = [body(s["text"])[:1500] for s in r["sources"]]
        for s, v in zip(r["sources"], ask(["Question: %s\n\nPassage:\n%s\n\nDoes this passage contain information "
                                           "that helps answer the question? Answer yes or no." % (r["q"], t)
                                           for t in srcs])):
            s["judge"] = v
        notes = "\n\n".join("[%d] %s" % (k + 1, t) for k, t in enumerate(srcs))
        for rep in r.get("replies", []):
            subj, sup = [], []
            for sen in rep.get("sentences", []):
                a, b = sen["span"]
                marked = rep["text"][:a] + ">>> " + rep["text"][a:b] + " <<<" + rep["text"][b:]
                # two labels (the loose "on topic" wording passed 124 of 128 sample sentences, "The agent uses
                # recall ..." in a JB_HEAD8 answer too): drift = off the thing asked about; support = in the notes
                subj.append("Question: %s\n\nReply:\n%s\n\nLook only at the sentence between >>> and <<<. Is it "
                            "about the specific thing the question asks about? Answer no if it talks about something "
                            "else (another tool, program or setting, the system in general, other topics from the "
                            "reply's sources). A sentence saying the answer is unknown counts as yes. Answer yes or no."
                            % (r["q"], marked))
                sup.append("Notes:\n%s\n\nQuestion: %s\n\nSentence: %s\n\nIs everything this sentence states "
                           "supported by the notes? Answer yes or no." % (notes, r["q"], rep["text"][a:b]))
            for sen, v, w in zip(rep.get("sentences", []), ask(subj), ask(sup) if srcs else [None] * len(subj)):
                sen["judge"], sen["support_judge"] = v, w
        if i % 25 == 0:
            print("%d / %d, %.0f s" % (i + 1, len(rows), time.monotonic() - t0), flush=True)
    dump(rows, out)


# ---------------------------------------------------------------- features
def features(inp, out):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LM)
    model = AutoModelForCausalLM.from_pretrained(LM, dtype=torch.bfloat16).cuda().eval()
    grab = {}
    hooks = [model.model.layers[l - 1].register_forward_hook(
        lambda m, a, o, l=l: grab.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0].float()))
        for l in LAYERS]
    rows = load(inp)
    S, SM, SL, smeta, ssrc = [], [], [], [], []      # sentence mean / last; sources
    srcf = []
    t0 = time.monotonic()
    for qi, r in enumerate(rows):
        prefix, uoff = chat_prefix(r)
        enc = tok(prefix, return_offsets_mapping=True, add_special_tokens=False)
        pids, offs = enc["input_ids"], enc["offset_mapping"]
        reps = r.get("replies") or [dict(ids=[], text="", sentences=[])]
        for ri, rep in enumerate(reps):
            ids = pids + rep["ids"]
            with torch.no_grad():
                model(torch.tensor([ids], device="cuda"))
            H = {l: grab[l] / grab[l].pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() for l in LAYERS}
            if ri == 0:                               # sources: the prompt is the same for every reply
                for si, s in enumerate(r["sources"]):
                    a, b = uoff + s["span"][0], uoff + s["span"][1]
                    tk = [k for k, (x, y) in enumerate(offs) if x >= a and y <= b and y > x]
                    if not tk:
                        continue
                    srcf.append(np.stack([H[l][tk].mean(0).cpu().numpy() for l in LAYERS]).astype(np.float16))
                    ssrc.append(dict(q=qi, s=si, teacher=s.get("teacher"), judge=s.get("judge"),
                                     rerank=s.get("rerank"),
                                     coverage=s.get("coverage"), relevant=s.get("relevant"), tier=s.get("tier"),
                                     group=r["group"]))
            # sentences: char offsets of the generated ids by decoding prefixes
            ends = [len(tok.decode(rep["ids"][:k + 1])) for k in range(len(rep["ids"]))]
            for sj, sen in enumerate(rep.get("sentences", [])):
                a, b = sen["span"]
                tk = [len(pids) + k for k, e in enumerate(ends) if e > a and (k == 0 or ends[k - 1] < b)]
                if not tk:
                    continue
                SM.append(np.stack([H[l][tk].mean(0).cpu().numpy() for l in LAYERS]).astype(np.float16))
                SL.append(np.stack([H[l][tk[-1]].cpu().numpy() for l in LAYERS]).astype(np.float16))
                text = rep["text"][a:b]
                qw = [w for w in re.findall(r"[a-z0-9_]{3,}", r["q"].lower()) if w not in STOP]
                overlap = sum(1 for w in qw if w in text.lower()) / max(1, len(qw))
                notes = " ".join(body(x["text"]) for x in r["sources"]).lower()
                sw = [w for w in re.findall(r"[a-z0-9_.]{4,}", text.lower()) if w not in STOP]
                in_notes = sum(1 for w in sw if w in notes) / max(1, len(sw))
                smeta.append(dict(q=qi, r=ri, s=sj, temp=rep.get("temp"), on_topic=sen["on_topic"],
                                  judge=sen.get("judge"), support_judge=sen.get("support_judge"),
                                  in_notes=in_notes,
                                  support=sen["support"], overlap=overlap, pos=sj, group=r["group"]))
        if qi % 50 == 0:
            print("%d / %d, %.0f s" % (qi + 1, len(rows), time.monotonic() - t0), flush=True)
    for h in hooks:
        h.remove()
    np.savez(out, src=np.stack(srcf), sent_mean=np.stack(SM), sent_last=np.stack(SL), layers=np.array(LAYERS),
             src_meta=json.dumps(ssrc), sent_meta=json.dumps(smeta))
    print("features: %d sources, %d sentences -> %s" % (len(srcf), len(SM), out))


# ---------------------------------------------------------------- training
def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]      # ties get their average rank (2026-12-03: plain ranks
    #                                                     made yes/no flags and tied word shares look far worse)
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def fit_logistic(X, y, w=None, l2=1e-2, steps=300):
    X = torch.tensor(X, dtype=torch.float32, device="cuda")
    y = torch.tensor(y, dtype=torch.float32, device="cuda")
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Xn = (X - mu) / sd
    lin = torch.nn.Linear(X.shape[1], 1).cuda()
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(Xn).view(-1), y) + \
            l2 * lin.weight.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return lambda Z: lin((torch.tensor(Z, dtype=torch.float32, device="cuda") - mu) / sd).view(-1).detach().cpu().numpy()


def cv_scores(X, soft, groups, folds=5, seed=7):
    """out-of-fold probe scores, folds by question"""
    uq = np.unique(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(uq)
    out = np.zeros(len(X))
    for f in range(folds):
        test = np.isin(groups, uq[f::folds])
        pred = fit_logistic(X[~test], soft[~test])
        out[test] = pred(X[test])
    return out


def fit_mlp(X, y, hidden=128, steps=400, wd=1e-2):
    X = torch.tensor(X, dtype=torch.float32, device="cuda")
    y = torch.tensor(y, dtype=torch.float32, device="cuda")
    mu, sd = X.mean(0), X.std(0) + 1e-4
    net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Dropout(0.2), torch.nn.Linear(hidden, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    Xn = (X - mu) / sd
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(net(Xn).view(-1), y).backward()
        opt.step()
    net.eval()
    return lambda Z: net((torch.tensor(Z, dtype=torch.float32, device="cuda") - mu) / sd).view(-1).detach().cpu().numpy()


def fit_autoencoder(X, y, code=64, steps=600):
    """learns the states of positives only (on-topic / supported); score = minus the reconstruction error, so an
    unfamiliar state scores low. The labels choose what it learns from, they are not its target"""
    X = torch.tensor(X[np.asarray(y) >= 0.5], dtype=torch.float32, device="cuda")
    mu, sd = X.mean(0), X.std(0) + 1e-4
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.GELU(), torch.nn.Linear(256, code),
                              torch.nn.GELU(), torch.nn.Linear(code, 256), torch.nn.GELU(),
                              torch.nn.Linear(256, X.shape[1])).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    Xn = (X - mu) / sd
    for _ in range(steps):
        opt.zero_grad()
        (net(Xn) - Xn).pow(2).mean().backward()
        opt.step()
    net.eval()

    def score(Z):
        Zn = (torch.tensor(Z, dtype=torch.float32, device="cuda") - mu) / sd
        return -(net(Zn) - Zn).pow(2).mean(-1).detach().cpu().numpy()
    return score


FITS = {"logistic": lambda X, y: fit_logistic(X, y), "mlp": fit_mlp, "autoenc": fit_autoencoder}


def cv_scores(X, soft, groups, fit=fit_logistic, folds=5, seed=7):
    """out-of-fold scores, folds by question (no question is in both its train and test part)"""
    uq = np.unique(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(uq)
    out = np.zeros(len(X))
    for f in range(folds):
        test = np.isin(groups, uq[f::folds])
        out[test] = fit(X[~test], soft[~test])(X[test])
    return out


def _report(name, X_by_layer, layers, soft, y, g, now, fits=("logistic",)):
    """now: {name: per-row values} = what Alta Chat has today; also fitted together (logistic on them) and with the
    best probe score added"""
    N = np.stack([np.asarray(v, float) for v in now.values()], 1)
    print("  now   " + "   ".join("%s %.3f" % (k, auc(v, y)) for k, v in now.items()) +
          "   all of them %.3f" % auc(cv_scores(N, soft, g), y))
    best = (0, None, None)
    for fit in fits:
        for li, l in enumerate(layers):
            sc = cv_scores(X_by_layer[:, li].astype(np.float32), soft, g, FITS[fit])
            a = auc(sc, y)
            print("  %-8s %-9s layer %2d AUC %.3f" % (fit, name, l, a), flush=True)
            if a > best[0]:
                best = (a, sc, "%s %s layer %d" % (fit, name, l))
    both = cv_scores(np.concatenate([N, best[1][:, None]], 1), soft, g)
    print("  best: %s %.3f; with today's signals %.3f" % (best[2], best[0], auc(both, y)))
    return best


def transfer(name, X_by_layer, layers, soft, meta, now, cut=0.5, at=(12, 16)):
    """stricter split: train on the generated questions only, test on the hand-written ones (search eval, reference,
    general, A/B, planner eval); the same note chunk can't sit on both sides under a near-copy of one question"""
    tr = np.array([m["group"].startswith("gen-") for m in meta])
    y = soft >= cut
    N = np.stack([np.asarray(v, float) for v in now.values()], 1)
    print("  hand-written test: %d rows (%d yes), trained on %d generated" % ((~tr).sum(), y[~tr].sum(), tr.sum()))
    print("    now   " + "   ".join("%s %.3f" % (k, auc(np.asarray(v, float)[~tr], y[~tr])) for k, v in now.items()) +
          "   all of them %.3f" % auc(fit_logistic(N[tr], soft[tr])(N[~tr]), y[~tr]))
    for fit in ("logistic", "mlp"):
        for l in at:
            li = layers.index(l)
            X = X_by_layer[:, li].astype(np.float32)
            sc = FITS[fit](X[tr], soft[tr])(X[~tr])
            print("    %-8s %-9s layer %2d AUC %.3f" % (fit, name, l, auc(sc, y[~tr])), flush=True)


def train(inp, cut=0.5, fits="logistic,mlp,autoenc"):
    z = np.load(inp)
    layers = list(z["layers"])
    fits = fits.split(",")
    sm = json.loads(str(z["src_meta"]))
    soft = np.array([m["judge"] for m in sm])
    y = soft >= cut
    g = np.array([m["q"] for m in sm])
    print("SOURCES about the question (Qwen3-8B judge): %d sources, %d yes, %d questions" % (len(sm), y.sum(),
                                                                                             len(np.unique(g))))
    _report("source", z["src"], layers, soft, y, g, {
        "jina-tiny": [m["rerank"] or 0 for m in sm], "coverage": [m["coverage"] or 0 for m in sm],
        "kb.relevance": [1.0 if m["relevant"] else 0.0 for m in sm], "own files": [-(m["tier"] or 0) for m in sm]},
        fits)
    transfer("source", z["src"], layers, soft, sm, {
        "jina-tiny": [m["rerank"] or 0 for m in sm], "coverage": [m["coverage"] or 0 for m in sm],
        "kb.relevance": [1.0 if m["relevant"] else 0.0 for m in sm], "own files": [-(m["tier"] or 0) for m in sm]})
    em = json.loads(str(z["sent_meta"]))
    g = np.array([m["q"] for m in em])
    now = {"question words": [m["overlap"] for m in em], "words in notes": [m["in_notes"] for m in em],
           "later sentence": [-m["pos"] for m in em]}
    for lab, what in (("judge", "ON SUBJECT"), ("support_judge", "SUPPORTED by the notes")):
        soft = np.array([m[lab] for m in em])
        y = soft >= cut
        print("SENTENCES %s: %d sentences, %d yes" % (what, len(em), y.sum()))
        for kind in ("sent_mean", "sent_last"):
            _report(kind, z[kind], layers, soft, y, g, now, fits)
        transfer("sent_mean", z["sent_mean"], layers, soft, em, now)


def _mlp_weights(X, soft, hidden=128, steps=400, wd=1e-2, seed=7):
    """fit_mlp, returning the weights: in = (x / rms(x) - mu) / sd; h = gelu(W1 in + b1); score = w2 . h + b2"""
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32, device="cuda")
    y = torch.tensor(soft, dtype=torch.float32, device="cuda")
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-4
    net = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(),
                              torch.nn.Dropout(0.2), torch.nn.Linear(hidden, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    Xn = (Xt - mu) / sd
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(net(Xn).view(-1), y).backward()
        opt.step()
    c = lambda t: t.detach().cpu().numpy().astype(np.float32)
    return dict(mu=c(mu), sd=c(sd), w1=c(net[1].weight), b1=c(net[1].bias), w2=c(net[4].weight).reshape(-1),
                b2=c(net[4].bias).reshape(-1))


def mlp_apply(P, X):
    """numpy forward of _mlp_weights (exact GELU, as torch's default); this is what the engine computes"""
    from math import sqrt
    import numpy as _np
    h = ((X - P["mu"]) / P["sd"]) @ P["w1"].T + P["b1"]
    erf = _np.vectorize(__import__("math").erf)
    h = 0.5 * h * (1 + erf(h / sqrt(2)))
    return h @ P["w2"] + P["b2"][0]


def fit(inp, out, only="", layer=16):
    """final probes (MLP, one layer) -> OUT.npz: source_* / subject_* / support_* weights. only=gen: train on the
    generated questions only (the honest check on the hand-written ones)"""
    z = np.load(inp)
    li = list(z["layers"]).index(layer)
    sm, em = json.loads(str(z["src_meta"])), json.loads(str(z["sent_meta"]))
    ks = np.array([only != "gen" or m["group"].startswith("gen-") for m in sm])
    ke = np.array([only != "gen" or m["group"].startswith("gen-") for m in em])
    res = {"layer": np.array(layer)}
    for name, X, soft, keep in (
            ("source", z["src"][:, li], [m["judge"] for m in sm], ks),
            ("subject", z["sent_mean"][:, li], [m["judge"] for m in em], ke),
            ("support", z["sent_mean"][:, li], [m["support_judge"] for m in em], ke)):
        P = _mlp_weights(X[keep].astype(np.float32), np.array(soft, np.float32)[keep])
        res.update({"%s_%s" % (name, k): v for k, v in P.items()})
        print("%s: trained on %d rows" % (name, keep.sum()), flush=True)
    np.savez(out, **res)


def oof(inp, out, layer=16):
    """out-of-fold MLP scores (5 folds by question) per source and per reply sentence, for reply-level comparisons"""
    z = np.load(inp)
    li = list(z["layers"]).index(layer)
    sm, em = json.loads(str(z["src_meta"])), json.loads(str(z["sent_meta"]))
    res = dict(layer=layer, sources=[], sentences=[])
    sc = cv_scores(z["src"][:, li].astype(np.float32), np.array([m["judge"] for m in sm]),
                   np.array([m["q"] for m in sm]), fit_mlp)
    res["sources"] = [dict(q=m["q"], s=m["s"], probe=float(v)) for m, v in zip(sm, sc)]
    g = np.array([m["q"] for m in em])
    X = z["sent_mean"][:, li].astype(np.float32)
    sup = cv_scores(X, np.array([m["support_judge"] for m in em]), g, fit_mlp)
    sub = cv_scores(X, np.array([m["judge"] for m in em]), g, fit_mlp)
    res["sentences"] = [dict(q=m["q"], r=m["r"], s=m["s"], support=float(a), subject=float(b))
                        for m, a, b in zip(em, sup, sub)]
    json.dump(res, open(out, "w"))
    print("oof: %d sources, %d sentences -> %s" % (len(sm), len(em), out))


def ids(inp, out, groups="hand"):
    """token ids + spans for the engine test (probe_serve_test.py on the board): per row the prompt ids exactly as
    features() / probe_sim.py tokenized them, the first reply's ids, the sources' and sentences' token spans"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LM)
    res = []
    for qi, r in enumerate(load(inp)):
        if groups == "hand" and r["group"].startswith("gen-"):
            continue
        prefix, uoff = chat_prefix(r)
        enc = tok(prefix, return_offsets_mapping=True, add_special_tokens=False)
        pids, offs = enc["input_ids"], enc["offset_mapping"]
        rep = (r.get("replies") or [None])[0]
        src = []
        for si, s in enumerate(r["sources"]):
            a, b = uoff + s["span"][0], uoff + s["span"][1]
            tk = [k for k, (x, y) in enumerate(offs) if x >= a and y <= b and y > x]
            if tk:
                src.append(dict(s=si, a=tk[0], b=tk[-1] + 1, n=len(tk)))
        sen = []
        if rep:
            ends = [len(tok.decode(rep["ids"][:k + 1])) for k in range(len(rep["ids"]))]
            for sj, x in enumerate(rep.get("sentences", [])):
                a, b = x["span"]
                tk = [k for k, e in enumerate(ends) if e > a and (k == 0 or ends[k - 1] < b)]
                if tk:
                    sen.append(dict(s=sj, a=len(pids) + tk[0], b=len(pids) + tk[-1] + 1, n=len(tk)))
        res.append(dict(q=qi, group=r["group"], prompt=pids, reply=rep["ids"] if rep else [], sources=src,
                        sentences=sen))
    json.dump(res, open(out, "w"))
    print("ids: %d rows -> %s (spans contiguous: %s)" % (len(res), out, all(
        x["b"] - x["a"] == x["n"] for r in res for x in r["sources"] + r["sentences"])))


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    {"replies": replies, "label": label, "judge": judge, "features": features, "train": train, "oof": oof, "fit": fit, "ids": ids}.get(
        cmd, lambda *a: sys.exit(__doc__))(*args)
