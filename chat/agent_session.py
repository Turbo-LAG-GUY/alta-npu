#!/usr/bin/env python3
"""agent_session.py (2026-11-28): a scripted Alta Chat agent session against the running chat engine, with timings.

Starts the engine like the app does (engine.start: npu-attempt -> npu-run for --npu), waits for it, runs the turns
through agent.Agent (store=False: nothing is kept in the knowledge base), then QUITs the engine. Per turn: route,
tools, every engine call (slot, prompt tokens, new tokens, NPU chunks / decode steps, prompt ms, ms per token),
MemAvailable minimum and swap-ins. Output: runs/chat-agent-<time>/session.log + session.json.
Usage: agent_session.py [--model "SmolLM2 1.7B"] [--backend npu|cpu] [--max-new 200]
"""
import argparse
import json
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import engine as E  # noqa: E402

TURNS = ["What does JB_HEAD8 do?",
         "Why does that save memory?",
         "What's the latest Mesa release?",
         "Why did the half ladder hang the NPU?",
         "Make this more formal: gonna be late, sorry",
         "Remember that my board has 3.7 GB of RAM.",
         "How much RAM does my board have?",
         "What was that 8-bit word table flag you told me about earlier?",
         "What have we talked about so far?"]
# cache-augmented answers + exact prefix reuse + compaction (2026-11-29): packs saved, held, loaded back from the SD
# card; RAG turns in between overwrite the chat slot; follow-ups reuse the whole last exchange; the chat grows past
# the compaction trigger (archive, pinned fact, overview, recall from the archive)
CAG_TURNS = ["What CPU cores does the Alta board have?",          # pack board: computed, SAVEd
             "What clock speed do they run at?",                  # follow-up: pack held
             "What does JB_HEAD8 do?",                            # RAG: chat slot overwritten
             "Why does that save memory?",                        # follow-up: same sources deduped, prefix reused
             "Why did the board freeze at the first NPU job?",    # pack npu-freeze: SAVEd
             "How was it fixed?",                                 # follow-up: held
             "What evidence shows the fix works?",                # the same pack (sticky)
             "What GPU is on the A311D board?",                   # pack board again: LOADed from the SD card
             "Does Alta Chat need the NPU in CPU mode?",          # pack alta-chat: SAVEd
             "How much memory does the 1.7B need in Alta Chat?",  # held
             "What's the latest Mesa release?",                   # web
             "Remember that my board has 3.7 GB of RAM.",         # pinned fact
             "Which kernel version does the board run?",          # pack board: LOADed, pinned fact in view
             "What have we talked about so far?",                 # overview of all turns
             "What was that 8-bit word table flag you told me about earlier?"]   # recall from the archive

# certainty labels + asking back (certainty.py, 2026-12-03, Jordan's OK for this session): vague questions, the answers
# to the questions asked back ("<pick>" = the first option the agent offered), number / name questions it labels
CHECK_TURNS = ["Why does it hang?",                                   # dangling: asked back, no search, no generation
               "the NPU",                                             # merged: "Why does it hang? (the NPU)"
               "What does the ladder do?",                            # several ladders in the hits: which one?
               "<pick>",                                              # "the <first option> one"
               "How much free memory does the 1.7B model need?",      # number: checked against the sources
               "How big is the NPU's on-chip SRAM?",                  # number the search misses (0/5 on the PC)
               "Which CPU cores does the Alta Chat engine run on?",   # name: "CPU cores" alone isn't one
               "What did memwatch report last night?",                # likely not in the sources: asks for context
               "thanks"]                                              # not merged into the old question
# the topic probe (PROBE-PLAN.md, 2026-12-03, Jordan's OK: "after the engine change you can run the NPU"): questions whose
# PC replies drifted or made things up (JB_HEAD8, SRAM size, CPU cores), own notes, a man page, the 8-bit flag
PROBE_TURNS = ["What does JB_HEAD8 do?",
               "How big is the NPU's on-chip SRAM?",
               "Which CPU cores does the Alta Chat engine run on?",
               "Why did the half ladder hang the NPU?",
               "How much free memory does the 1.7B model need?",
               "What does memwatch do?",
               "What does rsync --delete do?",
               "How do I make a systemd timer run every hour?"]


def meminfo():
    d = {}
    for ln in open("/proc/meminfo"):
        k, v = ln.split(":")
        d[k] = int(v.split()[0]) // 1024
    vm = {ln.split()[0]: int(ln.split()[1]) for ln in open("/proc/vmstat")}
    return d["MemAvailable"], d["SwapTotal"] - d["SwapFree"], vm.get("pswpin", 0), vm.get("pswpout", 0)


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.min_avail, self.go = 10 ** 9, True
        _, _, self.pin0, self.pout0 = meminfo()

    def reset(self):
        self.min_avail = 10 ** 9
        _, _, self.pin0, self.pout0 = meminfo()

    def snapshot(self):
        a, sw, pin, pout = meminfo()
        return dict(min_avail_mb=min(self.min_avail, a), swap_used_mb=sw, swap_in_pages=pin - self.pin0,
                    swap_out_pages=pout - self.pout0)

    def run(self):
        while self.go:
            self.min_avail = min(self.min_avail, meminfo()[0])
            time.sleep(0.5)


class Logged:
    """the backend, with every engine call recorded"""

    def __init__(self, be):
        self.be, self.calls = be, []

    def __getattr__(self, k):
        return getattr(self.be, k)

    def gen(self, slot, ids, max_new, **kw):
        rec = dict(slot=slot, prompt_tokens=len(ids))
        t0 = time.monotonic()
        user = kw.pop("on_event", None)

        def on(*ev):
            if ev[0] == "PREFILL":
                rec.update(prefill_ms=ev[1], path=ev[2], new=ev[3], chunks=ev[4] if len(ev) > 4 else None,
                           decode_steps=ev[5] if len(ev) > 5 else None)
            if user:
                user(*ev)
        toks, info = self.be.gen(slot, ids, max_new, on_event=on, **kw)
        rec["_info"] = info                           # agent.py adds the topic probe's scores after this returns
        e = info.get("end")
        if e:
            rec.update(why=e[1], generated=e[2], ms_per_token=e[3])
        rec["wall_s"] = round(time.monotonic() - t0, 2)
        self.calls.append(rec)
        return toks, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SmolLM2 1.7B")
    ap.add_argument("--backend", default="npu", choices=["npu", "cpu"])
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--turns", choices=["agent", "cag", "check", "probe"], default="agent")
    ap.add_argument("--probe", action="store_true", help="engine.PROBE_ENGINE with the topic probe (engine.PROBE_FILE)")
    ap.add_argument("--trial-engine", action="store_true",
                    help="NPU mode with engine.ENGINE although it is not proven on the NPU yet (needs Jordan's OK)")
    ap.add_argument("--ctx", type=int, default=0,
                    help="the chat slot's size (engine.context_modes; 0 = the model's standard size)")
    ap.add_argument("--trial-kvq", action="store_true",
                    help="NPU mode with a compressed-cache size although it has no NPU check yet (needs Jordan's OK)")
    ap.add_argument("--no-probe-log", action="store_true",
                    help="the probe without its feature log (scripted test turns stay out of Jordan's own chat log)")
    a = ap.parse_args()
    if a.no_probe_log:
        E.PROBE_LOG = False
    if a.trial_engine:
        E.NEW_ENGINE_NPU_PROVEN = True
    if a.trial_kvq:
        E.KVQ_NPU_PROVEN = True
    ctx = a.ctx or E.MODELS[a.model]["ctx"]
    if a.probe:
        E.PROBE = True
    out = os.path.join(E.KIT, "runs", "chat-agent-" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out)
    logf = open(os.path.join(out, "session.log"), "w")

    def log(s):
        line = "%s %s" % (time.strftime("%H:%M:%S"), s)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()
    bad = E.preflight(a.backend, a.model, ctx)
    if bad:
        log("preflight: " + "; ".join(bad))
        return 2
    smp = Sampler()
    smp.start()
    a0, sw0, _, _ = meminfo()
    log("start: %s on %s (%s), ctx %d, MemAvailable %d MB, swap used %d MB" % (
        a.model, a.backend, os.path.basename(
            ((E.KVQ_SRAM_ENGINE if a.backend == "npu" else E.KVQ_ENGINE) if E._kvq(a.model, ctx) else
             ((E.PROBE_LOG_ENGINE if E.PROBE and E.PROBE_LOG and a.model == "SmolLM2 1.7B" else E.PROBE_ENGINE)
              if E.PROBE else E.ENGINE) if a.backend != "npu" or E.NEW_ENGINE_NPU_PROVEN else E.ENGINE_PROVEN)),
        ctx, a0, sw0))
    t0 = time.monotonic()
    r = E.start(a.model, a.backend, ctx)
    if r.returncode:
        log("engine start failed: " + (r.stderr or r.stdout).strip())
        return 2
    while True:
        st = E.status()
        if st.startswith("ready"):
            break
        if st.startswith("error") or (time.monotonic() - t0 > 5 and not E.unit_active()):
            log("engine failed to load: %s\n%s" % (st, E.journal_tail(15)))
            return 3
        time.sleep(1)
    load_s = time.monotonic() - t0
    snap = smp.snapshot()
    log("engine ready in %.0f s; MemAvailable min %d MB during the load, swap-ins %d pages" % (
        load_s, snap["min_avail_mb"], snap["swap_in_pages"]))
    c = E.Client()
    log("engine: " + json.dumps(c.info))
    be = Logged(A.JbBackend(c))
    ag = A.Agent(be, E.MODELS[a.model]["tok"], store=False, planner=E.MODELS[a.model].get("route", "model"),
                 max_new=a.max_new)
    results = dict(model=a.model, backend=a.backend, engine=c.info, load_s=load_s, load_mem=snap, turns=[])
    reply = ""
    for i, q in enumerate({"cag": CAG_TURNS, "check": CHECK_TURNS, "probe": PROBE_TURNS}.get(a.turns, TURNS), 1):
        if q == "<pick>":
            m = re.search(r"mean: the (\S+) \w+", reply)
            q = "the %s one" % m.group(1) if m else "the first one"
        smp.reset()
        be.calls = []
        ev, t1 = [], time.monotonic()

        def emit(kind, *x):
            if kind in ("plan", "tool", "tool_done", "compaction", "error", "cache", "certainty"):
                ev.append([kind] + [str(v)[:200] if not hasattr(v, "original_tokens") else
                                    "%d -> %d" % (v.original_tokens, v.model_tokens) for v in x])
        try:
            reply = ag.turn(q, emit, dict(temp=0, max_new=a.max_new))
        except Exception as e:  # noqa: BLE001
            reply = "(failed: %s)" % e
        dt = time.monotonic() - t1
        snap = smp.snapshot()
        rec = dict(turn=i, question=q, seconds=round(dt, 1), reply=reply, events=ev, calls=be.calls, mem=snap)
        results["turns"].append(rec)
        log("== turn %d (%.1f s): %s" % (i, dt, q))
        for e in ev:
            log("   %s" % " | ".join(e))
        for cl in be.calls:
            log("   engine slot %d: prompt %d tokens, %s new via %s (%s chunks, %s decode steps) %.0f ms; "
                "%s generated at %.0f ms/token; %.1f s" % (
                    cl["slot"], cl["prompt_tokens"], cl.get("new"), cl.get("path"), cl.get("chunks"),
                    cl.get("decode_steps"), cl.get("prefill_ms", 0), cl.get("generated", 0),
                    cl.get("ms_per_token", 0), cl["wall_s"]))
            pr = cl.pop("_info", {}).get("probe")
            if pr:
                cl["probe"] = pr
                f = lambda v: "-" if v is None else "%.2f" % v  # noqa: E731
                log("   probe: sources %s; sentences (subject, support) %s%s" % (
                    " ".join(f(v) for v in pr["sources"]), " ".join("(%s, %s)" % (f(x), f(y)) for x, y in
                                                                   pr["sentences"]),
                    "; STOPPED: drifted" if pr.get("drift_cut") else "") +
                    ("; left out: %s" % "; ".join(pr["dropped"]) if pr.get("dropped") else ""))
        log("   memory: MemAvailable min %d MB, swap used %d MB, swap-ins %d / outs %d pages" % (
            snap["min_avail_mb"], snap["swap_used_mb"], snap["swap_in_pages"], snap["swap_out_pages"]))
        log("   reply: " + reply.replace("\n", " ")[:600])
        json.dump(results, open(os.path.join(out, "session.json"), "w"), indent=1)
    c.quit()
    for _ in range(60):
        if not E.unit_active():
            break
        time.sleep(1)
    log("done: engine stopped=%s; %s" % (not E.unit_active(), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
