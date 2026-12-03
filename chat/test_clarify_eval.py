#!/usr/bin/env python3
"""test_clarify_eval.py (2026-12-03): how often Alta Chat would ask back (certainty.dangling / ambiguous), on clear
questions (should not ask) and on vague ones (should). CPU only: ambiguous() needs the file search's hits, so it runs
search_files (kb's embed + rerank servers). Not a unit test (named test_* so search_files leaves it out).
Clear questions: the planner LoRA's 79 (first-turn ones), the PC A/B questions, test_search_eval's 36."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import certainty as C  # noqa: E402
import test_ab_autotune as T  # noqa: E402
import test_search_eval as S  # noqa: E402

MIN_KINDS = int(os.environ.get("MIN_KINDS", "2"))
LORA = os.path.expanduser("~/Documents/AI_Projects/npu-llm/lora/results/eng-qv-r8-v2-npu.json")
VAGUE = [  # (question, how it should be asked back)
    ("Why does it hang?", "dangling"), ("How do I fix that?", "dangling"), ("Is it faster?", "dangling"),
    ("What is it?", "dangling"), ("Make it shorter", "dangling"), ("Why did they fail?", "dangling"),
    ("What does the ladder do?", "ambiguous"), ("Why did the test fail?", "ambiguous"),
    ("Is the patch upstream?", "ambiguous"), ("What does the script do?", "ambiguous"),
    ("Why did the ladder hang?", "ambiguous"), ("What did the benchmark show?", "ambiguous"),
    ("What did the probe find?", "ambiguous"), ("How long did the session take?", "ambiguous"),
]


def clear_questions():
    qs = [q for _i, _g, q, _r in T.QUESTIONS] + [c[0] for c in S.CASES + S.HELDOUT]
    try:
        qs += [it["input"] for it in json.load(open(LORA))["items"] if not it["input"].startswith("Earlier question")]
    except OSError:
        pass
    return list(dict.fromkeys(qs))


def main():
    ag = A.Agent(None, T.TOK, settings=dict(A.load_settings(), web="off"), store=False, planner="rules")
    hits_for = {}

    def hits(q):
        if q not in hits_for:
            hits_for[q] = ag.search_files(q, q)
        return hits_for[q]

    def verdict(q):
        if C.dangling(q, 0):
            return "dangling"
        if any(m in q.lower() for m in (" the ", " my ", " that ", " this ", " your ")) and \
                any(k in q.lower() for k in C.KINDS):
            got = C.ambiguous(q, hits(q), MIN_KINDS)
            if got:
                return "ambiguous " + C.ask_text(*got)
        return None

    clear = clear_questions()
    wrong = [(q, v) for q in clear for v in [verdict(q)] if v]
    print("clear questions: %d, asked back on %d" % (len(clear), len(wrong)))
    for q, v in wrong:
        print("  ASKED  %-60s %s" % (q[:60], v[:110]))
    ok = 0
    print("\nvague questions: %d" % len(VAGUE))
    for q, want in VAGUE:
        v = verdict(q)
        ok += bool(v and v.startswith(want))
        print("  %-5s %-40s %s" % ("ok" if v and v.startswith(want) else "MISS", q, (v or "-")[:120]))
    print("asked back on %d of %d vague questions" % (ok, len(VAGUE)))


if __name__ == "__main__":
    main()
