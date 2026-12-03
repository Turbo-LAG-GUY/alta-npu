#!/usr/bin/env python3
"""probe_learn.py (2026-12-03; Jordan: "keep the board learning", NPU OK for the engine's feature log): Alta Chat's
topic-probe heads learn from the board's OWN 8-bit NPU states.

Until now the heads (chat/PROBE-PLAN.md) learned from states the x86 PC computed with the bf16 model. Here the board's
engine computes them: jb_prefill-52818d8e --serve --probe P --probe-log FILE runs every labelled question (the PC's
replies, Qwen3-8B's labels: alta-chat-data/probe/sources-*-j.jsonl) through the 1.7B, prompt chunks on the NPU's 8 NN
cores, and SCOREs each source and reply sentence; the engine appends each span's mean state (the heads' exact input)
to FILE (8288 bytes per span). Between engine sessions (never while the 1.7B is up: RAM) the heads are retrained on
those states on the board CPU (probe_board.py's recipe) and scored on the hand-written questions' board states.

Commands:
  ids                CPU: token ids + spans of every labelled row -> alta-chat-data/probe-board/learn-ids.json, the
                     same tokenization as chat/probe_pc.py features() (checked: span counts = the PC's feature rows,
                     and the hand-written rows = chat's probe-ids.json)
  run [--minutes M]  NPU: engine sessions through scripts/npu-attempt (Alta Chat's own settings): once the check
                     (serve-npu-1.json's 8 rows in its flow + the streaming protocol test), then every labelled row not
                     done yet, hand-written first; between sessions and at the end `train`. Resumable. Run detached
                     (README.md "Commands"); stop: systemctl --user stop alta-probe-learn (the engine gets QUIT)
  train [--final]    CPU: heads from the board states so far -> a learning-curve point (strict split: train on the
                     generated questions' rows, test on the hand-written ones); --final adds the PC-state heads on the
                     same rows, the all-rows fit and its export (topic-l16-board-npu.jba, new name)
  status             CPU: what is done
Private data (texts, ids, states, labels) stays in alta-chat-data/probe-board (mode 700); the run folder gets numbers."""
import argparse
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = "/home/jordan/alta-npu"
sys.path.insert(0, HERE)
sys.path.insert(1, KIT + "/chat")
import plog  # noqa: E402
import probe_board as PB  # noqa: E402

AI = "/home/jordan/Documents/AI_Projects"
DATA = AI + "/alta-chat-data/probe-board"
LAB = AI + "/alta-chat-data/probe"
BATCHES = {"A": LAB + "/sources-20261203-021802-j.jsonl"}        # tag prefix -> labelled rows (one letter each)
LM = AI + "/npu-llm/models/SmolLM2-1.7B-Instruct"
IDS = DATA + "/learn-ids.json"
PLOG = DATA + "/board-l16.plog"
INDEX = DATA + "/learn-index.jsonl"
STATE = DATA + "/learn-state.json"
FEAT = PB.FEAT                                                    # the PC's states, same rows
ENGINE = AI + "/npu-llm/bin/jb_prefill-52818d8e"
PROBE = AI + "/npu-llm/models/jb/probe/topic-l16-gen.jba"        # serve-npu-1.json's probe: its scores are comparable
CAP_GB = 16.0                                                     # Jordan: "limit the learning file size to 10~20GB"
UNIT_ENGINE = "alta-probe-learn-engine"
HEADS = PB.HEADS
OUT = os.environ.get("PROBE_LEARN_OUT", "")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    if OUT:
        with open(os.path.join(OUT, "log.txt"), "a") as f:
            f.write(s + "\n")


def save_json(path, obj, mode=0o600):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


# ------------------------------------------------------------------ ids (CPU)
def chat_prefix(r):                                   # = chat/probe_pc.py chat_prefix
    head = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n" % r["system"]
    return head + r["user"] + "<|im_end|>\n<|im_start|>assistant\n", len(head)


def cmd_ids(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LM)
    out, t0 = {}, time.monotonic()
    for b, path in BATCHES.items():
        res = []
        for qi, r in enumerate(json.loads(ln) for ln in open(path)):
            prefix, uoff = chat_prefix(r)
            enc = tok(prefix, return_offsets_mapping=True, add_special_tokens=False)
            pids, offs = enc["input_ids"], enc["offset_mapping"]
            src = []
            for si, s in enumerate(r["sources"]):         # = features(): tokens wholly inside the source's span
                x0, x1 = uoff + s["span"][0], uoff + s["span"][1]
                tk = [k for k, (x, y) in enumerate(offs) if x >= x0 and y <= x1 and y > x]
                if tk:
                    src.append([si, tk[0], tk[-1] + 1, len(tk)])
            reps = []
            for rep in r.get("replies") or []:            # = features(): generated tokens touching the sentence
                ends = [len(tok.decode(rep["ids"][:k + 1])) for k in range(len(rep["ids"]))]
                sen = []
                for sj, x in enumerate(rep.get("sentences", [])):
                    x0, x1 = x["span"]
                    tk = [k for k, e in enumerate(ends) if e > x0 and (k == 0 or ends[k - 1] < x1)]
                    if tk:
                        sen.append([sj, len(pids) + tk[0], len(pids) + tk[-1] + 1, len(tk)])
                reps.append(dict(ids=rep["ids"], sentences=sen))
            res.append(dict(q=qi, gen=r["group"].startswith("gen-"), prompt=pids, sources=src, replies=reps))
        out[b] = res
        log("ids %s: %d rows, %d source spans, %d sentence spans, %.0f s" % (
            b, len(res), sum(len(x["sources"]) for x in res),
            sum(len(p["sentences"]) for x in res for p in x["replies"]), time.monotonic() - t0))
    ok = True
    z = np.load(FEAT)
    sm, em = json.loads(str(z["src_meta"])), json.loads(str(z["sent_meta"]))
    A = out["A"]
    ks = [(x["q"], s[0]) for x in A for s in x["sources"]]
    ke = [(x["q"], ri, s[0]) for x in A for ri, p in enumerate(x["replies"]) for s in p["sentences"]]
    same_s = ks == [(m["q"], m["s"]) for m in sm]
    same_e = ke == [(m["q"], m["r"], m["s"]) for m in em]
    log("ids A vs the PC's feature rows: sources %d / %d %s, sentences %d / %d %s" % (
        len(ks), len(sm), "same keys in the same order" if same_s else "DIFFER",
        len(ke), len(em), "same keys in the same order" if same_e else "DIFFER"))
    ok &= same_s and same_e
    ref = json.load(open(LAB + "/probe-ids.json"))     # chat's ids for the hand-written rows (first reply)
    bad = 0
    for r in ref:
        x = A[r["q"]]
        rep = x["replies"][0] if x["replies"] else dict(ids=[], sentences=[])
        bad += not (x["prompt"] == r["prompt"] and rep["ids"] == r["reply"] and
                    [[s["s"], s["a"], s["b"], s["n"]] for s in r["sources"]] == x["sources"] and
                    [[s["s"], s["a"], s["b"], s["n"]] for s in r["sentences"]] == rep["sentences"])
    log("ids A vs chat's probe-ids.json: %d hand-written rows, %d differ" % (len(ref), bad))
    ok &= bad == 0
    save_json(IDS, out)
    log("wrote %s (%s)" % (IDS, "PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ------------------------------------------------------------------ engine (NPU)
class Conn:
    def __init__(self, sock):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(sock)
        self.f = self.s.makefile("rb")
        ln = self.line()
        if not ln.startswith("READY "):
            raise RuntimeError(ln)
        self.info = json.loads(ln[6:])

    def line(self):
        ln = self.f.readline().decode()
        if not ln:
            raise RuntimeError("engine closed the connection")
        return ln.strip()

    def send(self, s):
        self.s.sendall((s + "\n").encode())

    def ask(self, s, want):
        self.send(s)
        ln = self.line()
        if not ln.startswith(want):
            raise RuntimeError("%s -> %s" % (s.split()[0], ln))
        return ln

    def gen(self, ids, max_new=1, during=None):
        """greedy; returns (PREFILL words, tokens, END words, SCORES lines seen while streaming)"""
        self.send("GEN %d 0 1 1 1 1 %d %s" % (max_new, len(ids), " ".join(map(str, ids))))
        pre, toks, scores = None, [], []
        while True:
            w = self.line().split()
            if w[0] == "PREFILL":
                pre = w
            elif w[0] == "TOK":
                toks.append(int(w[1]))
                x = during(len(toks)) if during else None
                if x:
                    self.send(x)
            elif w[0] == "SCORES":
                scores.append(w)
            elif w[0] == "END":
                return pre, toks, w, scores
            else:
                raise RuntimeError(" ".join(w))

    def score(self, tag, spans):
        out = []
        for i in range(0, len(spans), 24):
            ln = self.ask("SCORE %s %s" % (tag, " ".join("%d %d" % (a, b) for a, b in spans[i:i + 24])),
                          "SCORES " + tag + " ")
            v = ln.split()[2:]
            out += [[float(x) for x in v[j:j + 3]] for j in range(0, len(v), 3)]
        return out


def sock_path():
    import engine as E
    return os.path.join(E.RUNDIR, "probe-learn.sock")


def preflight():
    """the rules before every NPU session; returns a reason to stop, or None"""
    if os.path.exists(KIT + "/runs/STOP"):
        return "runs/STOP exists"
    if subprocess.run(["pgrep", "-i", "steam"], capture_output=True).returncode == 0:   # = ladder2.sh
        return "Steam is running (it can open the NPU's render node)"
    for u in ("alta-chat-engine", UNIT_ENGINE):
        if subprocess.run(["systemctl", "--user", "is-active", "-q", u]).returncode == 0:
            return "%s is active (the NPU is in use)" % u
    return None


def start_engine(max_s):
    import engine as E
    m = E.MODELS["SmolLM2 1.7B"]
    sock = sock_path()
    os.makedirs(os.path.dirname(sock), exist_ok=True)
    for p in (sock, sock + ".status"):
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass
    other = sum(os.path.getsize(os.path.join(DATA, f)) for f in os.listdir(DATA)
                if f.endswith(".plog") and os.path.join(DATA, f) != PLOG)
    cap = CAP_GB - other / 1e9
    eng = [ENGINE, "--npu", "--serve", sock, "--slots", "%d,%d" % (m["ctx"], m["planner"]), "--probe", PROBE,
           "--probe-log", PLOG, "--probe-log-max-gb", "%.3f" % cap, "--readout", "zero", "--pair",
           "--max-s", str(int(max_s)), m["packs"], m["aux"]]
    cmd = ["env"] + E.NPU_ENV + E.CPU_ENV + m["env"] + ["NPU_DEADLINE=%d" % (max_s + 1800),
                                                        KIT + "/scripts/npu-attempt", "PROBE-LEARN", "--"] + eng
    subprocess.run(["systemctl", "--user", "reset-failed", UNIT_ENGINE], capture_output=True)
    r = subprocess.run(["systemd-run", "--user", "--unit=" + UNIT_ENGINE, "--collect", "--working-directory=" + KIT,
                        "--description=probe learning engine (1.7B, NPU, --probe-log)"] + cmd,
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("engine start failed: " + r.stderr.strip())
    t0 = time.monotonic()
    while time.monotonic() - t0 < 900:
        st = open(sock + ".status").read().strip() if os.path.exists(sock + ".status") else ""
        if st.startswith("ready"):
            return Conn(sock), time.monotonic() - t0
        active = subprocess.run(["systemctl", "--user", "is-active", UNIT_ENGINE], capture_output=True,
                                text=True).stdout.strip()
        if st.startswith(("error", "stopped")) or active not in ("active", "activating"):
            raise RuntimeError("engine did not start: %s / %s" % (st[:200], active))
        time.sleep(2)
    raise RuntimeError("engine start timed out")


def stop_engine(c):
    try:
        if c:
            c.send("QUIT")
    except OSError:
        pass
    for _ in range(60):
        if subprocess.run(["systemctl", "--user", "is-active", "-q", UNIT_ENGINE]).returncode != 0:
            return
        time.sleep(1)
    subprocess.run(["systemctl", "--user", "stop", UNIT_ENGINE])


def check_phase(c):
    """serve-npu-1.json (chat session, aaaf6fd4, same probe file) again with the logging engine: its 8 rows in its
    flow and order on a fresh engine. Equal PREFILL path -> the scores must be equal to the last digit; else a
    tolerance (another path = other 8-bit states). Then the streaming protocol test."""
    ref = json.load(open(LAB + "/serve-npu-1.json"))
    rows = json.load(open(LAB + "/probe-ids.json"))[:len(ref["rows"])]
    c.ask("SLOT 0", "OK")
    res, same_path, exact, worst = [], 0, 0, 0.0
    for r, rr in zip(rows, ref["rows"]):
        assert r["q"] == rr["q"]
        pre1, _, _, _ = c.gen(r["prompt"])
        src = c.score("c%d.src" % r["q"], [(x["a"], x["b"]) for x in r["sources"]])
        sen, pre2 = [], None
        if r["reply"] and r["sentences"]:
            pre2, _, _, _ = c.gen(r["prompt"] + r["reply"])
            sen = c.score("c%d.sen" % r["q"], [(x["a"], x["b"]) for x in r["sentences"]])
        mine = [pre1, pre2]
        for k, (p, q) in enumerate(zip(mine, rr["prefill"])):
            if p is None or q is None:
                continue
            path_eq = p[2:6] == q[2:6]
            vals = src if k == 0 else sen
            refv = [x["engine"] for x in (rr["sources"] if k == 0 else rr["sentences"])]
            d = max((abs(a - b) for u, w in zip(vals, refv) for a, b in zip(u, w)), default=0.0)
            same_path += path_eq
            exact += path_eq and d == 0.0
            worst = max(worst, d) if path_eq else worst
            res.append(dict(q=r["q"], gen=k, path=p[2:6], ref_path=q[2:6], max_abs_diff=d, prefill_ms=float(p[1])))
        log("check row q=%d: prefill %s / %s (ref %s / %s)" % (
            r["q"], " ".join(pre1[2:6]), " ".join(pre2[2:6]) if pre2 else "-", " ".join(rr["prefill"][0][2:6]),
            " ".join(rr["prefill"][1][2:6]) if rr["prefill"][1] else "-"))
    n = len(res)
    log("check: %d GENs, %d with the reference's PREFILL path, %d of those with every score equal (worst diff %.4f); "
        "other paths: %s" % (n, same_path, exact, worst,
                             ", ".join("q%d/%d %.3f" % (x["q"], x["gen"], x["max_abs_diff"]) for x in res
                                       if x["path"] != x["ref_path"]) or "none"))
    # the streaming protocol (as chat/probe_serve_test.py): SCOREs while a GEN streams must not change its tokens
    r = rows[0]
    c.ask("RESET", "OK")
    _, plain, _, _ = c.gen(r["prompt"], 24)
    n0, sent = len(r["prompt"]), {}

    def during(k):
        if k == 2 and "a" not in sent:
            sent["a"] = 1
            return "SCORE live1 %d %d" % (r["sources"][0]["a"], r["sources"][0]["b"])
        if k == 4 and "b" not in sent:
            sent["b"] = 1
            return "SCORE live2 %d %d" % (n0, n0 + 8)
        return None
    c.ask("RESET", "OK")
    _, live, _, sc = c.gen(r["prompt"], 24, during)
    proto = live == plain and sorted(x[1] for x in sc) == ["live1", "live2"] and all("nan" not in x for x in sc)
    log("check protocol: tokens %s, SCORES while streaming %s -> %s" % (
        "identical" if live == plain else "DIFFER", [x[1] for x in sc], "PASS" if proto else "FAIL"))
    ok = proto and same_path > 0 and exact == same_path
    return dict(ok=ok, gens=n, same_path=same_path, exact=exact, worst_same_path=worst, rows=res, protocol=proto)


def row_order(ids, done):
    hand = [("A", x["q"]) for x in ids["A"] if not x["gen"]]
    gen = [("A", x["q"]) for x in ids["A"] if x["gen"]]
    random.Random(7).shuffle(gen)
    return [k for k in hand + gen if "%s%d" % k not in done]


def featurize_row(c, b, x):
    """one labelled question: GEN prompt + reply 0 (sources + its sentences), GEN prompt + reply 1 (its sentences);
    one SCORE per span, tag <batch><q>.s<source> / <batch><q>.<reply>.<sentence>"""
    key = "%s%d" % (b, x["q"])
    reps = x["replies"] or [dict(ids=[], sentences=[])]
    gens, nspan = [], 0
    for ri, rep in enumerate(reps):
        ids = x["prompt"] + rep["ids"]
        if len(ids) + 2 >= 1024:
            gens.append(dict(r=ri, skipped="too long: %d" % len(ids)))
            continue
        pre, _, _, _ = c.gen(ids)
        if ri == 0:
            for si, a, bb, _n in x["sources"]:
                c.score("%s.s%d" % (key, si), [(a, bb)])
                nspan += 1
        for sj, a, bb, _n in rep["sentences"]:
            c.score("%s.%d.%d" % (key, ri, sj), [(a, bb)])
            nspan += 1
        gens.append(dict(r=ri, n=len(ids), prefill=pre[1:6]))
    return key, gens, nspan


def cmd_run(a):
    ids = json.load(open(IDS))
    byq = {b: {x["q"]: x for x in rows} for b, rows in ids.items()}
    st = json.load(open(STATE)) if os.path.exists(STATE) else dict(check=None, done=[])
    done = set(st["done"])
    deadline = time.monotonic() + a.minutes * 60
    stop = {"why": None}

    def on_term(sig, frm):
        stop["why"] = "signal %d" % sig
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, on_term)
    session = 0
    while True:
        todo = row_order(ids, done)
        left = deadline - time.monotonic()
        if not todo and st["check"]:
            log("all %d labelled rows done" % len(done))
            break
        if left < 600:
            log("time budget used (%.0f min)" % a.minutes)
            break
        why = preflight()
        if why:
            log("not starting an engine session: " + why)
            break
        sess_s = min(a.session_min * 60, left - 300)
        session += 1
        c = None
        try:
            c, load_s = start_engine(sess_s + 600)
            log("session %d: engine ready in %.0f s (%s); %d rows to go" % (session, load_s,
                                                                         json.dumps(c.info)[:160], len(todo)))
            t_sess = time.monotonic()
            if not st["check"]:
                st["check"] = check_phase(c)
                save_json(STATE, dict(check=st["check"], done=sorted(done)))
                if not st["check"]["ok"]:
                    log("check FAILED: stopping before the learning rows")
                    stop["why"] = "check failed"
                    break
            c.ask("RESET", "OK")
            c.ask("SLOT 0", "OK")
            n, t_rows, spans = 0, time.monotonic(), 0
            for b, q in todo:
                if time.monotonic() - t_sess > sess_s or time.monotonic() > deadline - 300:
                    break
                t = time.monotonic()
                key, gens, ns = featurize_row(c, b, byq[b][q])
                with open(INDEX, "a") as f:
                    f.write(json.dumps(dict(key=key, s=round(time.monotonic() - t, 2), gens=gens)) + "\n")
                os.chmod(INDEX, 0o600)
                done.add(key)
                n += 1
                spans += ns
                save_json(STATE, dict(check=st["check"], done=sorted(done)))
                if n % 10 == 0:
                    el = time.monotonic() - t_rows
                    log("session %d: %d rows (%d spans) in %.0f s, %.1f s per row; %d / %d done" % (
                        session, n, spans, el, el / n, len(done), sum(len(v) for v in ids.values())))
            log("session %d ends: %d rows, %d spans, %.0f min" % (session, n, spans, (time.monotonic() - t_sess) / 60))
        except SystemExit:
            log("stopped (%s): the engine gets QUIT" % stop["why"])
            raise
        except Exception as e:  # noqa: BLE001
            log("session %d FAILED: %s" % (session, e))
            stop["why"] = "failure"
            break
        finally:
            stop_engine(c)
            log("session %d: engine stopped" % session)
        train(final=False)
    if stop["why"] is None and not row_order(ids, done):
        train(final=True)
    return 0 if stop["why"] is None else 1


# ------------------------------------------------------------------ training (CPU)
def board_states():
    m = plog.read(PLOG)
    idx = {}
    for i, t in enumerate(m["tag"]):                   # the latest record per tag
        t = t.decode()
        if t[:1] in BATCHES:
            idx[t] = i
    return m, idx


def train(final=False):
    if subprocess.run(["systemctl", "--user", "is-active", "-q", UNIT_ENGINE]).returncode == 0:
        log("train: the engine is up; not training now (RAM)")
        return None
    t0 = time.monotonic()
    m, idx = board_states()
    z = np.load(FEAT)
    sm, em = json.loads(str(z["src_meta"])), json.loads(str(z["sent_meta"]))
    keys = {"source": ["A%d.s%d" % (x["q"], x["s"]) for x in sm],
            "sent": ["A%d.%d.%d" % (x["q"], x["r"], x["s"]) for x in em]}
    point = dict(questions=len({k.split(".")[0] for k in idx}), spans=len(idx))
    for h in HEADS:
        kk = keys["source" if h == "source" else "sent"]
        meta = sm if h == "source" else em
        have = np.array([k in idx for k in kk])
        soft = np.array([x["judge"] if h != "support" else x["support_judge"] for x in meta], np.float32)
        gen = np.array([x["group"].startswith("gen-") for x in meta])
        Xb = np.zeros((len(kk), m["v"].shape[1]), np.float32)
        Xb[have] = m["v"][[idx[k] for k in kk if k in idx]]
        Xp = (z["src"] if h == "source" else z["sent_mean"]).astype(np.float32)
        y = soft >= 0.5
        test, trn = have & ~gen, have & gen
        res = dict(train_rows=int(trn.sum()), test_rows=int(test.sum()))
        if test.sum() >= 50 and y[test].any() and (~y[test]).any():
            res["state_cos"] = round(float(np.mean(np.sum(Xb[have] * Xp[have], 1) / np.linalg.norm(
                Xb[have], axis=1) / np.linalg.norm(Xp[have], axis=1))), 4)
            pcg = PB.pc_head(PB.PC_GEN, h)
            res["auc_pc_heads_pc_states"] = round(PB.auc(PB.score(pcg, Xp[test]), y[test]), 4)
            res["auc_pc_heads_board_states"] = round(PB.auc(PB.score(pcg, Xb[test]), y[test]), 4)
            if trn.sum() >= 200:
                P, secs = PB.fit_mlp(Xb[trn], soft[trn], tag=h + " (board states, gen rows)")
                res["auc_board_heads"] = round(PB.auc(PB.score(P, Xb[test]), y[test]), 4)
                res["fit_s"] = round(secs)
                np.savez(DATA + "/probe-learn-gen-%s.npz" % h, **P)
                if final:
                    Q, _ = PB.fit_mlp(Xp[trn], soft[trn], tag=h + " (PC states, same rows)")
                    res["auc_pc_states_same_rows_on_board"] = round(PB.auc(PB.score(Q, Xb[test]), y[test]), 4)
        point[h] = res
        log("TRAIN %-8s %s" % (h, json.dumps(res)))
    point["train_s"] = round(time.monotonic() - t0)
    if OUT:
        with open(os.path.join(OUT, "curve.jsonl"), "a") as f:
            f.write(json.dumps(point) + "\n")
    if final:
        fit_all(m, idx, z, sm, em, keys)
    return point


def fit_all(m, idx, z, sm, em, keys):
    """the deployable heads: every row's board state (gen + hand-written), probe-all.npz's keys -> engine file"""
    out = {}
    for h in HEADS:
        kk = keys["source" if h == "source" else "sent"]
        meta = sm if h == "source" else em
        sel = [i for i, k in enumerate(kk) if k in idx]
        X = m["v"][[idx[kk[i]] for i in sel]].astype(np.float32)
        soft = np.array([meta[i]["judge"] if h != "support" else meta[i]["support_judge"] for i in sel], np.float32)
        P, _ = PB.fit_mlp(X, soft, tag=h + " (board states, all rows)")
        out.update({"%s_%s" % (h, k): v for k, v in P.items()})
    pc = np.load(PB.PC_ALL)
    for k in pc.files:                                 # whatever else probe-all.npz carries (layer, ...)
        out.setdefault(k, pc[k])
    path = DATA + "/probe-learn-all.npz"
    np.savez(path, **out)
    os.chmod(path, 0o600)
    log("wrote %s; export: LOG_DIR=OUT ./export_check.sh %s topic-l16-board-npu" % (path, path))


def cmd_status(a):
    ids = json.load(open(IDS)) if os.path.exists(IDS) else {}
    st = json.load(open(STATE)) if os.path.exists(STATE) else dict(check=None, done=[])
    total = sum(len(v) for v in ids.values())
    size = os.path.getsize(PLOG) if os.path.exists(PLOG) else 0
    print("rows done %d / %d; check %s; log %.1f MB (cap %.0f GB)" % (
        len(st["done"]), total, "not run" if not st["check"] else ("PASS" if st["check"]["ok"] else "FAIL"),
        size / 1e6, CAP_GB))
    return 0


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("ids", "run", "train", "status"))
    ap.add_argument("--minutes", type=float, default=180)
    ap.add_argument("--session-min", type=float, default=75)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.out:
        OUT = a.out
        os.makedirs(OUT, exist_ok=True)
    os.makedirs(DATA, mode=0o700, exist_ok=True)
    os.umask(0o077)
    if a.what == "ids":
        return cmd_ids(a)
    if a.what == "run":
        return cmd_run(a)
    if a.what == "train":
        return 0 if train(final=a.final) is not None else 1
    return cmd_status(a)


if __name__ == "__main__":
    sys.exit(main())
