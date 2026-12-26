#!/usr/bin/env python3
"""chat_e2e.py (2026-12-25): Alta Chat picture turns end to end with the real language model on the CPU backend (no
NPU job): engine.start(model, "cpu") like the app, vision.look on the CPU, agent.turn(image=...), a follow-up without
the picture, then the engine quits. Usage: python3 vision/chat_e2e.py [--model "SmolLM2 1.7B"] [--max-new 120]"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/alta-npu/chat"))
import agent as A  # noqa: E402
import engine as E  # noqa: E402
import vision as V  # noqa: E402

AI = os.path.expanduser("~/Documents/AI_Projects")
TURNS = [
    ("What is in this picture?", AI + "/npu-demo/models/grace_hopper.bmp"),
    ("What is that usually worn for?", None),
    ("What animal is this?", AI + "/npu-vision/imagenetv2-1k/207/" +
     sorted(os.listdir(AI + "/npu-vision/imagenetv2-1k/207"))[0]),          # class 207: golden retriever
]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="SmolLM2 1.7B")
ap.add_argument("--max-new", type=int, default=120)
a = ap.parse_args()
if E.unit_active():
    sys.exit("an Alta Chat engine is already running: not touching it")
t0 = time.monotonic()
r = E.start(a.model, "cpu")
if r.returncode:
    sys.exit("engine start failed: " + (r.stderr or r.stdout))
while not E.status().startswith("ready"):
    if E.status().startswith("error") or (time.monotonic() - t0 > 10 and not E.unit_active()):
        sys.exit("engine failed: %s\n%s" % (E.status(), E.journal_tail(15)))
    time.sleep(1)
print("engine ready in %.0f s (%s, CPU)" % (time.monotonic() - t0, a.model), flush=True)
c = E.Client()
try:
    ag = A.Agent(A.JbBackend(c), E.MODELS[a.model]["tok"], store=False, planner=E.MODELS[a.model].get("route", "model"),
                 max_new=a.max_new)
    out = []
    for q, pic in TURNS:
        ev, t1, img = [], time.monotonic(), None
        if pic:
            res = V.look(pic, "cpu")
            name = os.path.basename(pic)
            img = dict(name=name, path=pic, text=V.note(res, name), labels=V.labels(res))
            print("\n[look] %s: %s (%.0f ms)" % (name, ", ".join("%s %.0f%%" % (lab, p * 100) for lab, p in res["top"]),
                                                  res["ms"]), flush=True)
        reply = ag.turn(q, lambda kind, *x: ev.append([kind] + [str(v)[:120] for v in x]),
                        dict(temp=0, max_new=a.max_new), image=img)
        t = ag.turns[-1]
        rec = dict(q=q, picture=bool(pic), seconds=round(time.monotonic() - t1, 1), reply=reply,
                   certainty=t.get("certainty"), sources=[s.get("kind") for s in t["sources"]],
                   tools=[e for e in ev if e[0] in ("tool", "plan")])
        out.append(rec)
        print("Q: %s%s\nA: %s\n   (%.0f s, certainty %s, sources %s, tools %s)" % (
            q, " [picture]" if pic else "", reply, rec["seconds"], rec["certainty"], rec["sources"], rec["tools"]),
            flush=True)
    path = AI + "/npu-vision/runs/chat-e2e-%s.json" % time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(dict(model=a.model, backend="cpu", turns=out), open(path, "w"), indent=1)
    print("\nlog:", path)
finally:
    c.quit()
