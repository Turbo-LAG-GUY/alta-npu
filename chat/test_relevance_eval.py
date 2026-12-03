#!/usr/bin/env python3
"""test_relevance_eval.py (2026-12-03): does file search adapt to the question, beyond this project's notes?
Jordan: "knowledge base shouldn't be so limited just to this space; the model should be able to adapt on the most
relevant info". Three groups, CPU only (kb's embed + rerank servers), not a unit test (test_* so search_files leaves
it out):
  LOCAL      test_search_eval's 36 questions about the user's own notes: the answer must stay in the top 4 and be
             kept by kb.Searcher.relevance()
  REFERENCE  general questions the board's own reference docs answer (man pages, kernel Documentation,
             /usr/share/doc): the answer should be found
  NONE       questions no file on the board answers: every hit should fall under the cut, so the agent goes to the
             web or the model's own knowledge instead of handing it junk
Usage: test_relevance_eval.py [--scores]   (--scores: print each question's best relevance score)"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import kb  # noqa: E402
import test_search_eval as S  # noqa: E402

REFERENCE = [  # (question, answer regex)
    ("How do I make a systemd timer run every hour?", r"OnCalendar=\s*hourly|OnCalendar=.*\*:00|hourly"),
    ("What does rsync --delete do?", r"delete extraneous files"),
    ("What does the Linux CMA allocator do?", r"[Cc]ontiguous [Mm]emory [Aa]llocat"),
    ("How do I enable the sshd jail in fail2ban?", r"\[sshd\]|enabled\s*=\s*true"),
    ("What does the -p flag of mkdir do?", r"no error if existing|make parent directories"),
    ("How do I list open files of a process?", r"lsof|/proc/\S*/fd"),
    ("What does the swappiness sysctl control?", r"swappiness"),
    ("How do I change the CPU frequency governor?", r"scaling_governor|cpupower"),
    ("What does journalctl --since do?", r"--since|since"),
    ("How do I mount a filesystem read-only?", r"\bro\b|read-only"),
]
NONE = [
    "Who painted the Mona Lisa?",
    "What is the boiling point of water at sea level in Fahrenheit?",
    "How do I bake sourdough bread?",
    "What year did the Berlin Wall fall?",
    "What is the capital of Australia?",
    "How many players are on a soccer team?",
    "What causes the northern lights?",
    "Who wrote Pride and Prejudice?",
    "What is photosynthesis?",
    "How do vaccines work?",
    "What is the tallest mountain in Africa?",
    "How do I tie a bowline knot?",
]


def best(hits):
    return max((h.get("rerank") or 0.0) for h in hits) if hits else 0.0


def kept(hits, rx):
    """(answer in the top 4, the answer is among the hits relevance() keeps, hits kept)"""
    gold = [h for h in hits if rx and re.search(rx, h["text"], re.I)]
    return bool(gold), any(h["relevant"] for h in gold), sum(1 for h in hits if h["relevant"])


def main(show):
    s = kb.Searcher()
    kw = dict(k=4, exclude=A.Agent.SEARCH_EXCLUDE, demote=A.Agent.SEARCH_DEMOTE)
    t0 = time.monotonic()
    rows = []
    cases = [("LOCAL", q, rx) for q, _kq, rx, _t in S.CASES + S.HELDOUT] + \
        [("REFERENCE", q, rx) for q, rx in REFERENCE] + [("NONE", q, None) for q in NONE]
    for grp, q, rx in cases:
        hits = s.relevance(q, s.search(q, **kw))
        rows.append((grp, q, kept(hits, rx), hits))
    print("%.1f s / search" % ((time.monotonic() - t0) / len(rows)))
    for grp in ("LOCAL", "REFERENCE", "NONE"):
        rs = [r for r in rows if r[0] == grp]
        if grp == "NONE":
            print("%-9s %2d questions: nothing relevant kept: %2d" % (grp, len(rs), sum(1 for r in rs if not r[2][2])))
        else:
            print("%-9s %2d questions: answer in the top 4: %2d, kept as relevant: %2d, nothing kept: %2d" % (
                grp, len(rs), sum(1 for r in rs if r[2][0]), sum(1 for r in rs if r[2][1]),
                sum(1 for r in rs if not r[2][2])))
    if show:
        for grp, q, (found, ok, n), hits in rows:
            flag = {"LOCAL": "LOST" if found and not ok else "", "REFERENCE": "" if ok else "miss",
                    "NONE": "JUNK" if n else ""}[grp]
            print("  %-9s %-4s %-58s kept %d" % (grp, flag, q[:58], n))
            if show > 1 and (flag or grp != "LOCAL"):
                for h in hits:
                    print("        %s rr=%.3f cov=%.2f t=%s %s" % ("+" if h["relevant"] else "-", h.get("rerank") or 0,
                                                              h["coverage"], h.get("tier"), h["path"][-70:]))


if __name__ == "__main__":
    main(2 if "--paths" in sys.argv else 1 if "--scores" in sys.argv else 0)
