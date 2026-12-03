#!/usr/bin/env python3
"""probe_serve_test.py (2026-12-03): PROBE-PLAN.md steps 6-7 on the board: jb_prefill --probe through its serve
protocol, on the PC's exact token ids (probe_pc.py ids -> alta-chat-data/probe/probe-ids.json).

Per row (the hand-written questions, in the order probe_sim.py ran them):
  1 GEN prompt (1 token, greedy): the prompt's states (NPU chunks on --npu; --ref: JB_SERVE_REF_CHUNK=2 = chunks too)
  2 SCORE the sources' token spans                       -> the source head
  3 GEN prompt + the PC's reply (1 token): the reply's states, SCORE the sentences' spans -> subject / support heads
Then once, the protocol test: a greedy GEN of 24 tokens with SCOREs sent while it streams (one for a source span,
answered at once; one for a span over generated tokens, answered when they are decoded); the tokens must equal the
same GEN without SCOREs.
Scores go to OUT.json next to the PC simulator's (sim-hand.json from probe_sim.py, the same probe file): their
agreement is the 8-bit check, the judge's labels give AUCs.
Usage: probe_serve_test.py --backend ref|npu --probe FILE --rows N OUT.json [--sim SIM.json] [--engine BIN]
  --backend npu goes through npu-attempt (the app's NPU settings): only with Jordan's OK.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402

DATA = E.AI + "/alta-chat-data/probe"
UNIT = "alta-probe-engine"
SOCK = os.path.join(E.RUNDIR, "probe.sock")


def start(binary, backend, probe, ref_chunk):
    m = E.MODELS["SmolLM2 1.7B"]
    for p in (SOCK, SOCK + ".status"):
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass
    eng = [binary, "--npu" if backend == "npu" else "--ref", "--serve", SOCK, "--slots", "%d,%d" % (m["ctx"],
           m["planner"]), "--probe", probe]
    if backend == "npu":
        eng += ["--readout", "zero", "--pair"]
    eng += ["--max-s", "5400", m["packs"], m["aux"]]
    if backend == "npu":
        cmd = ["env"] + E.NPU_ENV + E.CPU_ENV + m["env"] + ["NPU_DEADLINE=7200", E.KIT + "/scripts/npu-attempt",
                                                            "PROBE-1p7b", "--"] + eng
    else:
        cmd = ["env"] + E.CPU_ENV + m["env"] + ["JB_SERVE_REF_CHUNK=%d" % ref_chunk] + eng
    subprocess.run(["systemctl", "--user", "reset-failed", UNIT], capture_output=True)
    r = subprocess.run(["systemd-run", "--user", "--unit=" + UNIT, "--collect", "--working-directory=" + E.KIT,
                        "--description=probe test engine (%s)" % backend] + cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit("start failed: " + r.stderr)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 900:
        st = open(SOCK + ".status").read() if os.path.exists(SOCK + ".status") else ""
        if st.startswith("ready"):
            return st
        if st.startswith(("error", "stopped")) or subprocess.run(
                ["systemctl", "--user", "is-active", UNIT], capture_output=True, text=True).stdout.strip() not in (
                "active", "activating"):
            sys.exit("engine did not start: %s\n%s" % (st, subprocess.run(
                ["journalctl", "--user", "-u", UNIT, "-n", "20", "--no-pager", "-o", "cat"], capture_output=True,
                text=True).stdout))
        time.sleep(2)
    sys.exit("engine start timed out")


class Conn:
    def __init__(self):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(SOCK)
        self.f = self.s.makefile("rb")
        ln = self.line()
        assert ln.startswith("READY "), ln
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
        """greedy; during(n_tokens_so_far) -> a line to send while it streams, or None. Returns (prefill words,
        tokens, END words, SCORES lines seen while streaming)"""
        self.send("GEN %d 0 1 1 1 1 %d %s" % (max_new, len(ids), " ".join(map(str, ids))))
        pre, toks, scores = None, [], []
        while True:
            w = self.line().split()
            if w[0] == "PREFILL":
                pre = w
            elif w[0] == "TOK":
                toks.append(int(w[1]))
                if during:
                    x = during(len(toks))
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
            ln = self.ask("SCORE %s %s" % (tag, " ".join("%d %d" % ab for ab in spans[i:i + 24])), "SCORES " + tag)
            v = ln.split()[2:]
            out += [[float(x) for x in v[j:j + 3]] for j in range(0, len(v), 3)]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--backend", default="ref")
    ap.add_argument("--probe", default=E.AI + "/npu-llm/models/jb/probe/topic-l16-gen.jba")
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--ref-chunk", type=int, default=2)
    ap.add_argument("--engine", default=E.AI + "/npu-llm/bin/jb_prefill-aaaf6fd4")
    ap.add_argument("--sim", default=DATA + "/sim-hand.json")
    a = ap.parse_args()
    rows = json.load(open(DATA + "/probe-ids.json"))[:a.rows]
    sim = {r["q"]: r for r in json.load(open(a.sim))["rows"]} if os.path.exists(a.sim) else {}
    t0 = time.monotonic()
    st = start(a.engine, a.backend, a.probe, a.ref_chunk)
    print("engine ready in %.0f s: %s" % (time.monotonic() - t0, st[:200]), flush=True)
    c = Conn()
    assert "probe" in c.info, c.info
    c.ask("SLOT 0", "OK")
    res = []
    try:
        for r in rows:
            t = time.monotonic()
            pre1, _, _, _ = c.gen(r["prompt"])
            src = c.score("src", [(x["a"], x["b"]) for x in r["sources"]])
            sen = []
            if r["reply"] and r["sentences"]:
                pre2, _, _, _ = c.gen(r["prompt"] + r["reply"])
                sen = c.score("sen", [(x["a"], x["b"]) for x in r["sentences"]])
            else:
                pre2 = None
            s = sim.get(r["q"], {})
            res.append(dict(q=r["q"], prefill=[pre1, pre2],
                            sources=[dict(s=x["s"], engine=v) for x, v in zip(r["sources"], src)],
                            sentences=[dict(s=x["s"], engine=v) for x, v in zip(r["sentences"], sen)],
                            sim=s))
            json.dump(dict(backend=a.backend, probe=a.probe, engine=a.engine, rows=res), open(a.out, "w"))
            print("row q=%d: %d sources, %d sentences, %.0f s (prefill %s / %s)" % (
                r["q"], len(src), len(sen), time.monotonic() - t, " ".join(pre1[2:6]),
                " ".join(pre2[2:6]) if pre2 else "-"), flush=True)
        # protocol: SCOREs while a GEN streams; the tokens must not change
        r = rows[0]
        c.send("RESET")
        c.line()
        _, plain, _, _ = c.gen(r["prompt"], 24)
        n = len(r["prompt"])
        sent = {}

        def during(k):
            if k == 2 and "a" not in sent:
                sent["a"] = 1
                return "SCORE live1 %d %d" % (r["sources"][0]["a"], r["sources"][0]["b"])
            if k == 4 and "b" not in sent:
                sent["b"] = 1
                return "SCORE live2 %d %d" % (n, n + 8)          # generated positions n..n+7: decoded later
            return None
        c.send("RESET")
        c.line()
        _, live, end, sc = c.gen(r["prompt"], 24, during)
        ok = live == plain and sorted(x[1] for x in sc) == ["live1", "live2"] and all("nan" not in x for x in sc)
        print("protocol: tokens %s, SCORES while streaming: %s -> %s" % (
            "identical" if live == plain else "DIFFER", [" ".join(x) for x in sc], "PASS" if ok else "FAIL"))
        out = json.load(open(a.out))
        out["protocol"] = dict(ok=ok, plain=plain, live=live, scores=sc)
        json.dump(out, open(a.out, "w"))
    finally:
        try:
            c.send("QUIT")
        except OSError:
            pass
    print("done %.0f min" % ((time.monotonic() - t0) / 60))


if __name__ == "__main__":
    main()
