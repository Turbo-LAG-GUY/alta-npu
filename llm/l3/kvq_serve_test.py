#!/usr/bin/env python3
"""kvq_serve_test.py (2026-12-09, CPU only): the k6v4 cache (JB_KVQ=1) through jb_prefill --serve --ref.
Starts the engine (under the NPU guard, --ref: the NPU is never opened), then over its socket:
  1. GEN prompt A (N tokens, CPU-reference chunks with JB_SERVE_REF_CHUNK=2) + greedy tokens
  2. the same GEN again: the cache answers (prefix reuse), the same tokens must come back
  3. GEN A' = A with the last third changed: the prefix is reused, the rest rewritten (window bookkeeping)
  4. SAVE half of A, RESET, LOAD it, GEN A: runs from the loaded codes (no window for the loaded part)
  5. SLOT 1 / SLOT 0 round trip, INFO
and prints every reply; with --compare ENGINE_LOG (an earlier run of the same script with the half cache) it reports
how many greedy tokens agree. Usage: kvq_serve_test.py ENGINE PACKS AUX TOKENS.i32 OUTDIR [--n 600] [--gen 24] [env..]
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time

GUARD = "/home/jordan/Documents/AI_Projects/npu-upscale/gpu-speed/build/no-npu-guard.so"


class Conn:
    def __init__(self, path):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(path)
        self.buf = b""

    def line(self, timeout=1800):
        self.s.settimeout(timeout)
        while b"\n" not in self.buf:
            d = self.s.recv(65536)
            if not d:
                raise EOFError("engine closed the socket")
            self.buf += d
        ln, self.buf = self.buf.split(b"\n", 1)
        return ln.decode()

    def send(self, txt):
        self.s.sendall((txt + "\n").encode())

    def gen(self, ids, n_new):
        self.send("GEN %d 0 1 1.0 1.0 1 %d %s" % (n_new, len(ids), " ".join(map(str, ids))))
        toks, pre, end = [], None, None
        while True:
            ln = self.line()
            if ln.startswith("PREFILL"):
                pre = ln
            elif ln.startswith("TOK"):
                toks.append(int(ln.split()[1]))
            elif ln.startswith("END") or ln.startswith("ERR"):
                end = ln
                break
        return toks, pre, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("packs")
    ap.add_argument("aux")
    ap.add_argument("tokens")
    ap.add_argument("outdir")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--slots", default="1024,640")
    ap.add_argument("--env", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    kvdir = os.path.join(a.outdir, "kvcache")
    os.makedirs(kvdir, mode=0o700, exist_ok=True)
    sock = os.path.join(a.outdir, "engine.sock")
    if os.path.exists(sock):
        os.unlink(sock)
    import array
    ids = array.array("i")
    with open(a.tokens, "rb") as f:
        ids.frombytes(f.read())
    A = list(ids[:a.n])
    env = dict(os.environ, LD_PRELOAD=GUARD, OMP_NUM_THREADS="4", GOMP_CPU_AFFINITY="2-5", JB_SERVE_REF_CHUNK="2")
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    log = open(os.path.join(a.outdir, "engine.log"), "w")
    eng = subprocess.Popen([a.engine, "--ref", "--serve", sock, "--slots", a.slots, "--kv-dir", kvdir, "--max-s", "7200",
                            a.packs, a.aux], stdout=log, stderr=subprocess.STDOUT, env=env)
    res = {}
    try:
        t0 = time.monotonic()
        while not os.path.exists(sock):
            if eng.poll() is not None:
                raise SystemExit("engine exited: see %s/engine.log" % a.outdir)
            time.sleep(0.5)
        c = Conn(sock)
        ready = c.line(timeout=900)
        print(ready[:400], "(%.0f s)" % (time.monotonic() - t0))
        res["ready"] = ready

        def step(name, fn):
            t = time.monotonic()
            r = fn()
            shown = r[1:] if len(r) == 3 else r                  # gen: (tokens, PREFILL, END); others: (line,)
            print("%-10s %-60s %.1f s" % (name, str(shown)[:220], time.monotonic() - t))
            res[name] = r
            sys.stdout.flush()
            return r

        g1 = step("gen1", lambda: c.gen(A, a.gen))
        g2 = step("gen2", lambda: c.gen(A, a.gen))
        print("   gen2 == gen1:", g1[0] == g2[0])
        Ap = A[:2 * a.n // 3] + list(ids[a.n + 50:a.n + 50 + a.n - 2 * a.n // 3])
        step("gen3", lambda: c.gen(Ap, a.gen))
        half = a.n // 2
        c.send("SAVE %d kvqtest" % half)
        step("save", lambda: (c.line(),))
        c.send("RESET")
        step("reset", lambda: (c.line(),))
        c.send("LOAD kvqtest")
        step("load", lambda: (c.line(),))
        g4 = step("gen4", lambda: c.gen(A, a.gen))
        print("   gen4 == gen1 (loaded prefix, no window for it):", g4[0] == g1[0],
              "first %d tokens agree" % next((i for i, (x, y) in enumerate(zip(g1[0], g4[0])) if x != y), len(g1[0])))
        c.send("SLOT 1")
        step("slot1", lambda: (c.line(),))
        g5 = step("gen5", lambda: c.gen(A[:200], 8))
        c.send("SLOT 0")
        step("slot0", lambda: (c.line(),))
        c.send("INFO")
        step("info", lambda: (c.line(),))
        c.send("QUIT")
        fsz = os.path.getsize(os.path.join(kvdir, "kvqtest"))
        res["file_bytes"] = fsz
        print("SAVE file: %d bytes" % fsz)
        json.dump({k: v for k, v in res.items()}, open(os.path.join(a.outdir, "result.json"), "w"), indent=1)
    finally:
        try:
            eng.wait(timeout=60)
        except subprocess.TimeoutExpired:
            eng.terminate()
        print("engine rc", eng.returncode)


if __name__ == "__main__":
    main()
