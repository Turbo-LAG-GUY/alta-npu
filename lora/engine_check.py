#!/usr/bin/env python3
"""engine_check.py (2026-12-02, planner LoRA step 4, board CPU, no NPU): the planner questions through the real engine
(jb_prefill --serve, normally --ref) with the adapter on a slot, greedy like eval_planner.py / sim_check.py, scored
the same way and compared reply by reply with the fp32 run and the simulator.
  serve SOCK [--slot 1] [--mode none] [--ref qv-r8-v2-none] [--sim sim-qv-r8-v2-none] [--limit N] [--only i,j,..]
        [--tag NAME]   -> WORK/results/eng-NAME.json
  tokens OUT.i32 [--n 360]  planner turns (prompt + the fp32 reply + <|im_end|>\\n) back to back, for --offset-test
The engine must be running (e.g. lora/engine-serve.sh). Greedy = GEN temp 0, no repetition penalty, 96 new tokens
(eval_planner.py's cut).
"""
import argparse
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import IM_END, PATH_RX, WORK, Prompter, parse, toolset, useful_query  # noqa: E402


class Engine:
    def __init__(self, sock):
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.connect(sock)
        self.f = self.s.makefile("rb")
        ln = self.f.readline().decode().strip()
        if not ln.startswith("READY "):
            raise RuntimeError(ln)
        self.info = json.loads(ln[6:])

    def line(self, cmd):
        self.s.sendall((cmd + "\n").encode())
        return self.f.readline().decode().strip()

    def gen(self, ids, max_new=96):
        self.s.sendall(("GEN %d 0 1 1 1 1 %d %s\n" % (max_new, len(ids), " ".join(map(str, ids)))).encode())
        out, pre, end = [], None, None
        while True:
            w = self.f.readline().decode().split()
            if not w:
                raise RuntimeError("engine closed the connection")
            if w[0] == "TOK":
                out.append(int(w[1]))
            elif w[0] == "PREFILL":
                pre = (float(w[1]), w[2], int(w[4]), int(w[5]))   # ms, path, chunks, decode steps
            elif w[0] == "END":
                end = (w[1], float(w[3]))
                return out, pre, end
            elif w[0] == "ERR":
                raise RuntimeError(" ".join(w))


def load_items(name):
    d = json.load(open(os.path.join(WORK, "results", name + ".json")))
    return d["sets"]["real"]["items"] if "sets" in d else d["items"]


def serve(a):
    pr = Prompter()
    ref = load_items(a.ref)
    sim = load_items(a.sim) if a.sim else None
    idx = list(range(len(ref)))
    if a.only:
        idx = [int(x) for x in a.only.split(",")]
    elif a.limit:
        idx = idx[:a.limit]
    e = Engine(a.sock)
    print("engine:", json.dumps(e.info), flush=True)
    r = e.line("SLOT %d" % a.slot)
    assert r.startswith("OK"), r
    items, t0 = [], time.monotonic()
    path = os.path.join(WORK, "results", "eng-%s.json" % a.tag)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for n, i in enumerate(idx):
        q = ref[i]
        t = time.monotonic()
        out, pre, end = e.gen(pr.ids(q["input"], a.mode))
        out = [x for x in out if x not in (IM_END, 0)]
        text = pr.dec(out)
        calls, has = parse(text)
        got = toolset(calls)
        paths = PATH_RX.findall(q["input"])
        it = dict(i=i, input=q["input"], kind=q.get("kind"), gold=q["gold"], got=got, ok=got == q["gold"],
                  fp_ok=q["ok"], same_fp=out == list(q["reply_ids"]), reply=text, fp_reply=q["reply"],
                  prefill=pre, end=end, query_ok=all(useful_query(c) for c in calls),
                  path_ok=all(str((c.get("arguments") or {}).get("path")) in paths for c in calls
                              if c.get("name") == "read_file"))
        if sim:
            it.update(sim_ok=sim[i]["ok"], same_sim=text == sim[i]["reply"])
        items.append(it)
        print("%3d/%d #%d ok=%d fp_ok=%d same_fp=%d%s  %s %.0f ms prompt, %.0f s  %s" % (
            n + 1, len(idx), i, it["ok"], it["fp_ok"], it["same_fp"],
            " sim_ok=%d same_sim=%d" % (it["sim_ok"], it["same_sim"]) if sim else "", pre[1], pre[0],
            time.monotonic() - t, q["input"][:60].replace("\n", " ")), flush=True)
        json.dump(dict(engine=e.info, slot=a.slot, mode=a.mode, partial=True, items=items), open(path, "w"), indent=1)
    s = dict(n=len(items), correct=sum(x["ok"] for x in items), fp_correct=sum(x["fp_ok"] for x in items),
             same_fp=sum(x["same_fp"] for x in items), minutes=round((time.monotonic() - t0) / 60, 1))
    if sim:
        s.update(sim_correct=sum(x["sim_ok"] for x in items), same_sim=sum(x["same_sim"] for x in items))
    json.dump(dict(engine=e.info, slot=a.slot, mode=a.mode, ref=a.ref, sim=a.sim, summary=s, items=items),
              open(path, "w"), indent=1)
    print(json.dumps(s), flush=True)
    print("wrote", path)
    if a.quit:
        e.s.sendall(b"QUIT\n")


def tokens(a):
    import struct
    pr = Prompter()
    ref = load_items(a.ref)
    ids = []
    for q in ref:
        ids += pr.ids(q["input"], a.mode) + list(q["reply_ids"]) + [IM_END] + pr.enc("\n")
        if len(ids) >= a.n:
            break
    with open(a.out, "wb") as f:
        f.write(struct.pack("<%di" % len(ids), *ids))
    print("wrote %s: %d tokens" % (a.out, len(ids)))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("serve")
    s.add_argument("sock")
    s.add_argument("--slot", type=int, default=1)
    s.add_argument("--mode", default="none")
    s.add_argument("--ref", default="qv-r8-v2-none")
    s.add_argument("--sim", default="sim-qv-r8-v2-none")
    s.add_argument("--limit", type=int)
    s.add_argument("--only")
    s.add_argument("--tag", required=True)
    s.add_argument("--quit", action="store_true", help="stop the engine afterwards (QUIT)")
    t = sp.add_parser("tokens")
    t.add_argument("out")
    t.add_argument("--n", type=int, default=360)
    t.add_argument("--ref", default="qv-r8-v2-none")
    t.add_argument("--mode", default="none")
    a = ap.parse_args()
    {"serve": serve, "tokens": tokens}[a.cmd](a)


if __name__ == "__main__":
    main()
