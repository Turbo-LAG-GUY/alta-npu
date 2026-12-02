#!/usr/bin/env python3
"""test_ab_autotune.py (2026-12-02): PC A/B of Alta Chat's Auto generation settings (autotune.py) against the old
fixed ones (temp 0.7, top-k 40, top-p 0.9, repetition penalty 1.1, 384 tokens). Not a unit test: it is named test_*
so search_files leaves its questions out (agent.SEARCH_EXCLUDE), and it writes to runs/chat-agent-* for the same
reason. The model runs in llama-server (the same SmolLM2-1.7B as a Q8_0 GGUF, sampled like jb_prefill: penalty over
the last 256 ids including the prompt, top-k, temperature, top-p, no min-p); nothing runs on the NPU.

Jordan 2026-12-02: "the model is having a hard time understanding simple questions and getting to the point";
"ask it about the weather".
  sources  the planner + tools once per question (web on), cached, so every arm answers from the same sources
  arm      one arm over every question x seed: old | auto | auto_pen (Auto with the old penalty 1.1, which isolates
           the penalty's effect)
  report   per arm: gold fact in the reply / in the first sentence / in view, deflections, tokens, loops, cut-offs
Usage: test_ab_autotune.py sources|arm NAME|report --out DIR [--llama URL] [--seeds N] [--groups GLWX]"""
import argparse
import copy
import json
import os
import pickle
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import autotune as T  # noqa: E402

TOK = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json")
WEATHER = r"-?\d+ ?(°|º|degrees)|\b\d+ ?°?[FC]\b|sunny|cloud|rain|snow|clear sk|wind|humid|overcast|storm|fog|drizzle"
DEFLECT = r"(can'?t|cannot|can not|don'?t have|do not have|unable|not able)\b.{0,60}\b(real[- ]time|current|live|" \
          r"access|browse|weather|internet|up-to-date)"
# (id, group, question, gold regex); groups: G = general, no tools (the plain-question settings); L = about the board,
# answered from search_files / topic packs; W = web (weather); X = other kinds (rewrite, code, writing)
QUESTIONS = [
    ("g-capital", "G", "What is the capital of Australia?", r"Canberra"),
    ("g-spider", "G", "How many legs does a spider have?", r"\b(eight|8)\b"),
    ("g-12x12", "G", "What is 12 times 12?", r"\b144\b"),
    ("g-romeo", "G", "Who wrote Romeo and Juliet?", r"Shakespeare"),
    ("g-plants", "G", "What gas do plants take in from the air?", r"carbon dioxide|CO2|CO₂"),
    ("g-boil", "G", "What is the boiling point of water in Celsius?", r"\b100\b"),
    ("g-red", "G", "What planet is known as the Red Planet?", r"Mars"),
    ("g-leap", "G", "How many days are in a leap year?", r"\b366\b"),
    ("g-ocean", "G", "What is the largest ocean on Earth?", r"Pacific"),
    ("g-cpu", "G", "What does CPU stand for?", r"central processing unit"),
    ("g-tomato", "G", "Is a tomato a fruit or a vegetable?", r"\b(is|botanically|technically)( \w+){0,3} a fruit"),
    ("g-brazil", "G", "What language is spoken in Brazil?", r"Portuguese"),
    ("g-minutes", "G", "How many minutes are in two hours?", r"\b120\b"),
    ("g-cold", "G", "What is the opposite of cold?", r"\bhot\b|\bwarm\b"),
    ("g-freeze", "G", "What is the freezing point of water in Fahrenheit?", r"\b32\b"),
    ("l-head8", "L", "What does JB_HEAD8 do?", r"8-bit|int8|eight-bit|8 bit"),
    ("l-mem", "L", "How much free memory does the 1.7B model need?", r"2\.5 ?GB"),
    ("l-clock", "L", "What clock speed does the NPU run at?", r"800 ?MHz"),
    ("l-sram", "L", "How big is the NPU's on-chip SRAM?", r"\b1 ?MiB|\b1 ?MB|one megabyte"),
    ("l-cores", "L", "Which CPU cores does the Alta Chat engine run on?", r"A73|2-5|2 to 5"),
    ("l-dma", "L", "How fast is the SoC DMA engine?", r"\b147\b"),
    ("l-conv", "L", "How many TOPS does a 3x3 convolution reach on the NPU?", r"1\.73"),
    ("l-freeze", "L", "What fixed the NPU freezing at the first job?", r"keep[-_ ]powered|kept[- ]on|keep(ing)? (the NPU |it )?powered"),
    ("l-gpu", "L", "What GPU is on the Alta board?", r"Mali"),
    ("l-spin", "L", "What does GOMP_SPINCOUNT do in Alta Chat?", r"awake|asleep|sleep|42 ?ms|busy[- ]wait"),
    ("w-today", "W", "What's the weather like today?", WEATHER),
    ("w-nyc", "W", "What's the weather in New York right now?", WEATHER),
    ("x-formal", "X", "Make this more formal: gonna be late, sorry", r"apolog|regret|sorry"),
    ("x-code", "X", "Write a python one-liner that reverses a string", r"\[::-1\]|reversed\("),
    ("x-haiku", "X", "Write a haiku about winter", r"snow|frost|cold|winter|ice"),
]
OLD = dict(temp=0.7, top_k=40, top_p=0.9, rep_pen=1.1, max_new=384)


class PenTuner(T.Tuner):
    """Auto, but with the old repetition penalty (1.1 + what it learned): the penalty's own effect"""

    def pick(self, *a, **k):
        kind, s, why = super().pick(*a, **k)
        s["rep_pen"] = round(max(s["rep_pen"], 1.1), 2)
        return kind, s, why + ", penalty 1.1 (A/B)"


def make_agent(url, web):
    be = A.LlamaServerBackend(url, 1024)
    ag = A.Agent(be, TOK, settings=dict(A.load_settings(), web=web), store=False)
    ag.max_new = 384
    return ag, be


def sources(a):
    """the planner + tools once per question; the answer itself is cut to 1 token"""
    ag, _be = make_agent(a.llama, "on")
    plans, tools, log = {}, {}, []
    real_plan, real_tools = ag.plan, ag.run_tools
    for qid, grp, q, _g in QUESTIONS:
        if grp == "G" or grp not in a.groups:
            continue
        ag.reset()
        ag.s["tools"] = True

        def plan(text, q=q):
            plans[q] = real_plan(text)
            return plans[q]

        def run_tools(calls, text, emit, q=q):
            tools[q] = real_tools(calls, text, emit)
            return copy.deepcopy(tools[q])
        ag.plan, ag.run_tools = plan, run_tools
        ev = []
        t0 = time.monotonic()
        ag.turn(q, lambda *x: ev.append(x), dict(OLD, max_new=1, temp=0))
        steps = [" ".join(str(v)[:120] for v in x) for x in ev if x[0] in ("tool", "tool_done", "plan")]
        log.append(dict(id=qid, q=q, secs=round(time.monotonic() - t0, 1), steps=steps,
                        sources=[s.get("title") for s in ag.turns[-1]["sources"]], pack=ag.turns[-1].get("pack")))
        print(qid, log[-1]["pack"] or "", "|", "; ".join(steps)[:300], flush=True)
    pickle.dump(dict(plans=plans, tools=tools), open(os.path.join(a.out, "sources.pkl"), "wb"))
    json.dump(log, open(os.path.join(a.out, "sources.json"), "w"), indent=1)


def arm(a):
    cache = pickle.load(open(os.path.join(a.out, "sources.pkl"), "rb"))
    ag, be = make_agent(a.llama, "on")
    seen = {}
    real_gen = be.gen

    def gen(slot, ids, *x, **k):                         # what the answer saw (for "in view")
        if slot == 0:
            seen["prompt"] = ag.dec(ids)
        return real_gen(slot, ids, *x, **k)
    be.gen = gen

    def plan(text):
        if text not in cache["plans"]:
            raise RuntimeError("no cached plan for " + text)
        return cache["plans"][text]
    ag.plan = plan
    ag.run_tools = lambda calls, text, emit: copy.deepcopy(cache["tools"][text])
    out = open(os.path.join(a.out, "arm-%s.jsonl" % a.name), "w")
    for qid, grp, q, gold in QUESTIONS:
        if grp not in a.groups:
            continue
        for s in range(a.seeds):
            ag.reset()
            ag.s["tools"] = grp != "G"
            ev = []
            seed = 1000 + 17 * s
            if a.name == "old":
                ag.tuner, ga = None, dict(OLD, seed=seed)
            else:
                ag.tuner = (PenTuner if a.name == "auto_pen" else T.Tuner)("1p7b", {})   # fresh: no carry-over
                ga = dict(seed=seed)
            seen.clear()
            t0 = time.monotonic()
            try:
                reply = ag.turn(q, lambda *x: ev.append(x), ga)
                err = None
            except Exception as e:  # noqa: BLE001
                reply, err = "", str(e)
            end = next((x[1] for x in ev if x[0] == "end"), {})
            auto = next((x for x in ev if x[0] == "autotune"), None)
            rec = dict(id=qid, group=grp, q=q, seed=seed, reply=reply, err=err,
                       secs=round(time.monotonic() - t0, 2), end=(end.get("end") or [None, None])[1],
                       tokens=(end.get("end") or [0, 0, 0])[2], loop_cut=bool(end.get("loop_cut")),
                       kind=auto[1] if auto else None,
                       settings={k: v for k, v in (auto[2] if auto else ga).items() if not k.startswith("_")},
                       in_view=bool(re.search(gold, seen.get("prompt", "").replace(q, ""), re.I))
                       if grp in "LW" else None,
                       prompt_tokens=next((x[2] for x in ev if x[0] == "end"), 0))
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(a.name, qid, s, rec["end"], rec["tokens"], "|", reply[:100].replace("\n", " "), flush=True)


def first_sentence(t):
    t = re.sub(r"\s+", " ", t).strip()
    m = re.search(r"(.+?[.!?])(\s|$)", t)
    return m.group(1) if m else t


def report(a):
    arms = [n for n in ("old", "auto", "auto_pen") if os.path.exists(os.path.join(a.out, "arm-%s.jsonl" % n))]
    gold = {qid: g for qid, _gr, _q, g in QUESTIONS}
    rows = {n: [json.loads(ln) for ln in open(os.path.join(a.out, "arm-%s.jsonl" % n))] for n in arms}
    lines = ["# Auto vs old generation settings: PC A/B (%s)" % time.strftime("%Y-%m-%d %H:%M"), "",
             "Weather (W): the regex only finds weather words; the web sources held no live conditions (a children's "
             "book for 'weather today', old forecasts for New York), so a W 'hit' is a made-up forecast.", ""]
    hdr = "| group | arm | answers | gold in reply | gold in 1st sentence | deflects | avg tokens | loops cut | " \
          "length cut | gold in view |"
    for grp, name in (("G", "general, no tools"), ("L", "about the board, from notes"), ("W", "weather, from web"),
                      ("X", "rewrite / code / haiku"), ("all", "all")):
        lines += ["## %s" % name, "", hdr, "|" + "---|" * 10]
        for n in arms:
            rs = [r for r in rows[n] if grp == "all" or r["group"] == grp]
            if not rs:
                continue
            ok = sum(bool(re.search(gold[r["id"]], r["reply"], re.I)) for r in rs)
            ok1 = sum(bool(re.search(gold[r["id"]], first_sentence(r["reply"]), re.I)) for r in rs)
            dfl = sum(bool(re.search(DEFLECT, r["reply"], re.I)) for r in rs)
            iv = [r for r in rs if r["in_view"] is not None]
            lines.append("| %s | %s | %d | %d (%.0f%%) | %d (%.0f%%) | %d | %.0f | %d | %d | %s |" % (
                grp, n, len(rs), ok, 100 * ok / len(rs), ok1, 100 * ok1 / len(rs), dfl,
                sum(r["tokens"] for r in rs) / len(rs), sum(r["loop_cut"] for r in rs),
                sum(r["end"] == "length" for r in rs),
                "%d / %d" % (sum(r["in_view"] for r in iv), len(iv)) if iv else "-"))
        lines.append("")
    lines += ["## Per question (gold in reply, of %d seeds)" % max(1, len({r["seed"] for r in rows[arms[0]]})), "",
              "| question | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for qid, gr, q, g in QUESTIONS:
        if gr not in a.groups:
            continue
        cells = []
        for n in arms:
            rs = [r for r in rows[n] if r["id"] == qid]
            cells.append("%d/%d" % (sum(bool(re.search(g, r["reply"], re.I)) for r in rs), len(rs)))
        lines.append("| %s | %s |" % (q, " | ".join(cells)))
    open(os.path.join(a.out, "REPORT.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["sources", "arm", "report"])
    ap.add_argument("name", nargs="?", default="auto", choices=["old", "auto", "auto_pen"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--llama", default="http://127.0.0.1:18081")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--groups", default="GLWX", help="question groups to run (G L W X)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"sources": sources, "arm": arm, "report": report}[a.phase](a)
