#!/usr/bin/env python3
"""kvq_chat_check.py (2026-12-09, CPU only): Alta Chat's compressed-cache context modes (engine.context_modes) end to
end, through the app's own classes (engine.Client, agent.JbBackend, cag.PrefixCache), without the NPU.

Runs engine.start()'s exact command line for MODEL / CTX on the CPU backend, except: --ref under the NPU guard, the
socket, --kv-dir and --probe-log moved to OUTDIR (Jordan's saved prefixes and probe log untouched), and
JB_SERVE_REF_CHUNK=1 (prompts run as CPU-reference chunks, the NPU backend's path, so the slot fills past the
standard size in minutes). Then:
  1. INFO: slots, kvq window, LoRA on slot 1, probe
  2. GEN a prompt of N1 tokens, then the same + more up to N2 (prefix reuse, chunks late in the slot), greedy
  3. SCORE spans on slot 0 (the topic probe)
  4. SLOT 1 (planner, LoRA): a short GEN
  5. the saved-prefix name (k6v4 label), SAVE / RESET / LOAD a prefix, GEN on it
Usage: kvq_chat_check.py OUTDIR [--model "SmolLM2 1.7B"] [--ctx 4096] [--tokens FILE.i32] [--n1 1400] [--n2 3000]
"""
import argparse
import array
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402
import agent as A  # noqa: E402
import cag  # noqa: E402

GUARD = E.AI + "/npu-upscale/gpu-speed/build/no-npu-guard.so"


def command(model, ctx, outdir):
    """engine.start()'s command line (systemd-run not called), with the test's paths: set before start() runs, so it
    never touches the app's own socket, saved prefixes or probe log"""
    sock = os.path.join(outdir, "engine.sock")
    E.SOCK, E.STATUS = sock, sock + ".status"
    E.KVDIR, E.PROBE_LOG_DIR = os.path.join(outdir, "kvcache"), os.path.join(outdir, "probe-log")
    got = []

    class R:
        returncode, stdout, stderr = 0, "", ""

    real = E.subprocess.run

    def fake(cmd, **kw):
        if cmd[0] == "systemd-run":
            got.append(cmd)
        return R() if cmd[0] in ("systemd-run", "systemctl") else real(cmd, **kw)

    E.subprocess.run = fake
    try:
        E.start(model, "cpu", ctx)
    finally:
        E.subprocess.run = real
    out = got[0][got[0].index("env") + 1:]
    i = next(i for i, x in enumerate(out) if "=" not in x)
    env = dict(kv.split("=", 1) for kv in out[:i])
    return env, out[i:], sock


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--model", default="SmolLM2 1.7B")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--tokens", default=E.AI + "/npu-llm/runs/kvq-20261209/engine/readme-4400.i32")
    ap.add_argument("--n1", type=int, default=1400)
    ap.add_argument("--n2", type=int, default=3000)
    ap.add_argument("--gen", type=int, default=16)
    a = ap.parse_args()
    for d in ("", "kvcache", "probe-log"):
        os.makedirs(os.path.join(a.outdir, d), mode=0o700, exist_ok=True)
    env, argv, sock = command(a.model, a.ctx, a.outdir)
    assert argv[1] == "--ref", argv
    if os.path.exists(sock):
        os.unlink(sock)
    penv = dict(os.environ, LD_PRELOAD=GUARD, JB_SERVE_REF_CHUNK="1", **env)
    print("engine:", " ".join(k + "=" + v for k, v in env.items()), " ".join(argv), flush=True)
    log = open(os.path.join(a.outdir, "engine.log"), "w")
    eng = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=penv)
    ids = array.array("i")
    with open(a.tokens, "rb") as f:
        ids.frombytes(f.read())
    ids = list(ids)
    res, t0 = {"env": env, "argv": argv}, time.monotonic()
    try:
        while not os.path.exists(sock):
            if eng.poll() is not None:
                raise SystemExit("engine exited: see %s/engine.log" % a.outdir)
            time.sleep(0.5)
        while True:
            try:
                c = E.Client()
                break
            except OSError:
                time.sleep(1)
        print("ready in %.0f s: %s" % (time.monotonic() - t0, json.dumps(c.info)), flush=True)
        res["info"] = c.info
        be = A.JbBackend(c)
        res["kv_format"] = be.kv_format
        res["slots"] = be.slots
        pc = cag.PrefixCache(be, os.path.basename(os.path.dirname(E.MODELS[a.model]["tok"])) + be.kv_format,
                             os.path.join(a.outdir, "kvcache"))
        greedy = dict(max_new=a.gen, temp=0, top_k=1, top_p=1.0, rep_pen=1.0, seed=1)

        def gen(name, prompt):
            t = time.monotonic()
            toks, ev = [], []
            for e in c.gen(prompt, **greedy):
                if e[0] == "TOK":
                    toks.append(e[1])
                else:
                    ev.append(e)
            res[name] = dict(n=len(prompt), toks=toks, events=ev, s=time.monotonic() - t)
            print("%-6s %5d tokens in, %s, %.0f s  %s" % (name, len(prompt), toks, time.monotonic() - t,
                                                          [x for x in ev if x[0] != "SCORES"]), flush=True)
            return toks

        c.slot(0)
        g1 = gen("gen1", ids[:a.n1])
        gen("gen2", ids[:a.n2])
        if be.probe:
            t = time.monotonic()
            sc = c.score("chk", [(10, 40), (a.n1 - 30, a.n1), (a.n2 - 30, a.n2)])
            res["scores"] = sc
            print("SCORES (%.1f s): %s" % (time.monotonic() - t, sc), flush=True)
        c.slot(1)
        gen("plan", ids[:300])
        c.slot(0)
        name = pc.name(ids[:1000])
        res["prefix_name"] = name
        print("saved-prefix name:", name, flush=True)
        n, nbytes, ms = c.save(1000, name)
        res["save"] = (n, nbytes, ms)
        print("SAVE %d positions: %d bytes, %.0f ms" % (n, nbytes, ms), flush=True)
        c.cmd("RESET")
        n, ms = c.load(name)
        res["load"] = (n, ms)
        print("LOAD %d positions, %.0f ms" % (n, ms), flush=True)
        g4 = gen("gen4", ids[:a.n1])
        res["gen4_vs_gen1"] = next((i for i, (x, y) in enumerate(zip(g1, g4)) if x != y), len(g1))
        print("gen4 vs gen1: first %d tokens agree" % res["gen4_vs_gen1"], flush=True)
        c.quit()
    finally:
        try:
            eng.wait(timeout=120)
        except subprocess.TimeoutExpired:
            eng.terminate()
            eng.wait(timeout=30)
        res["rc"] = eng.returncode
        res["total_s"] = time.monotonic() - t0
        json.dump(res, open(os.path.join(a.outdir, "result.json"), "w"), indent=1, default=str)
        print("engine rc", eng.returncode, "total %.0f s" % res["total_s"], flush=True)


if __name__ == "__main__":
    main()
