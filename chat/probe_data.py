#!/usr/bin/env python3
"""probe_data.py (2026-12-03): step 1 of PROBE-PLAN.md, on the board (CPU only: kb's embed + rerank servers).

For each question: the agent's file search (search_files: the hits, their reranker score, coverage, tier and
kb.relevance() flags) and the exact user message the 1.7B would get ("<question>\\n\\nUse these notes to answer ...",
the sources block cut as the agent cuts it), with each source's character span in that message. The PC then builds
the chat template around it, runs the 1.7B, and reads the residual stream over each span.

Questions: test_search_eval (36), test_relevance_eval (22), test_ab_autotune (30), the planner LoRA's eval (79, first
turns) and a sample of its generated questions (questions.jsonl from the PC, kinds files / web / both / none).
Output (private, outside the public repo): alta-chat-data/probe/sources-<time>.jsonl
Usage: probe_data.py [--generated N] [--questions PATH]"""
import argparse
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import kb  # noqa: E402

OUT = os.path.join(kb.DATA, "probe")
TOK = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json")
LORA_EVAL = os.path.expanduser("~/Documents/AI_Projects/npu-llm/lora/results/eng-qv-r8-v2-npu.json")
MARK = re.compile(r"^\[(\d+)\] \(from ", re.M)


def questions(gen_path, n_gen, seed=7):
    import test_ab_autotune as T
    import test_relevance_eval as R
    import test_search_eval as S
    qs = [(c[0], "local") for c in S.CASES + S.HELDOUT] + [(q, "reference") for q, _ in R.REFERENCE] + \
        [(q, "none") for q in R.NONE] + [(q, "ab-" + g) for _i, g, q, _r in T.QUESTIONS]
    try:
        qs += [(it["input"], "lora-eval") for it in json.load(open(LORA_EVAL))["items"]
               if not it["input"].startswith("Earlier question")]
    except OSError:
        pass
    if gen_path and os.path.exists(gen_path):
        gen = [json.loads(ln) for ln in open(gen_path)]
        gen = [g for g in gen if g.get("kind") in ("files", "web", "both", "none") and len(g["input"]) > 8]
        random.Random(seed).shuffle(gen)
        qs += [(g["input"], "gen-" + g["kind"]) for g in gen[:n_gen]]
    seen, out = set(), []
    for q, grp in qs:
        if q.lower() not in seen:
            seen.add(q.lower())
            out.append((q, grp))
    return out


def user_message(ag, q, srcs):
    """the agent's answer message (Agent._user_text, the sources branch) + each source's span in it"""
    reply_room = min(ag.max_new, max(160, 1024 // 4))
    budget = ag.s["sources_tokens"] or max(240, min(700, (1024 - reply_room) * 2 // 3))
    block = ag._sources_block(srcs, budget)
    head = "%s\n\nUse these notes to answer in two or three sentences:\n\n" % q
    text = head + block + "\n\nIf the notes do not answer the question, say so."
    marks = [(int(m.group(1)), m.start()) for m in MARK.finditer(block)]
    spans = {}
    for i, (n, st) in enumerate(marks):
        end = marks[i + 1][1] if i + 1 < len(marks) else len(block)
        spans[n] = (len(head) + st, len(head) + len(block[:end].rstrip()))
    return text, spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generated", type=int, default=500)
    ap.add_argument("--questions", default=os.path.join(OUT, "questions.jsonl"))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.chmod(OUT, 0o700)
    ag = A.Agent(None, TOK, settings=dict(A.load_settings(), web="off"), store=False, planner="rules")
    qs = questions(a.questions, a.generated)
    path = os.path.join(OUT, "sources-%s.jsonl" % time.strftime("%Y%m%d-%H%M%S"))
    t0 = time.monotonic()
    with open(path, "w") as f:
        for i, (q, grp) in enumerate(qs):
            ag._query_words = tuple(w for w in re.findall(r"[a-z0-9_]{3,}", q.lower()) if w not in kb.STOP)
            try:
                srcs = ag.search_files(q, q)
            except Exception as e:  # noqa: BLE001
                print("skip %r: %s" % (q, e), flush=True)
                continue
            if not srcs:
                continue
            text, spans = user_message(ag, q, srcs)
            rows = []
            for s in srcs:
                if s.get("n") not in spans:
                    continue                          # not in the block (budget)
                rows.append(dict(n=s["n"], title=s["title"], path=s["ref"], tier=s.get("tier"),
                                 relevant=s.get("relevant"), strong=s.get("strong"), rerank=s.get("rerank"),
                                 coverage=s.get("coverage"), span=spans[s["n"]],
                                 text=text[spans[s["n"]][0]:spans[s["n"]][1]]))
            f.write(json.dumps(dict(q=q, group=grp, user=text, system=A.CHAT_SYSTEM, sources=rows)) + "\n")
            f.flush()
            if i % 25 == 0:
                print("%d / %d questions, %.0f s" % (i + 1, len(qs), time.monotonic() - t0), flush=True)
    os.chmod(path, 0o600)
    print("done: %d questions -> %s" % (len(qs), path))


if __name__ == "__main__":
    main()
