#!/usr/bin/env python3
"""test_select.py (2026-12-01): compaction.select() (budgeted maximum coverage, exact branch and bound), the
salient excerpt built on it, and the agent's source block (source_select "optimize").
Run: python3 -m unittest chat/test_select.py   (or python3 chat/test_select.py)"""
import copy
import itertools
import os
import random
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import compaction as C  # noqa: E402

TOK = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json")


def value(units, sel, wt, adj, decay=None):
    cnt = {}
    for i in sel:
        for c in set(units[i]["concepts"]):
            cnt[c] = cnt.get(c, 0) + 1
    d = decay or {}
    s = set(sel)
    return sum(wt.get(c, 1.0) * sum(d.get(c, 0.0) ** k for k in range(m)) for c, m in cnt.items()) + \
        sum(units[i]["bonus"] for i in sel) + adj * sum(
        max(units[i].get("link", 1.0), units[j].get("link", 1.0)) for i in sel for j in s
        if units[i]["group"] == units[j]["group"] and units[j]["pos"] == units[i]["pos"] + 1)


class Select(unittest.TestCase):
    def test_exact_against_brute_force(self):
        rnd = random.Random(7)
        for _ in range(150):
            n = rnd.randint(1, 10)
            units = [dict(cost=rnd.randint(1, 30), bonus=rnd.choice([0, 0.5, 2]), group=rnd.randint(0, 2), pos=i,
                          link=rnd.choice([0, 0.5, 1]),
                          concepts=rnd.sample("abcdefgh", rnd.randint(0, 3))) for i in range(n)]
            wt = {c: rnd.choice([0.2, 1, 3]) for c in "abcdefgh"}
            adj, budget = rnd.choice([0, 0.5, 2]), rnd.randint(5, 100)
            dec = {c: rnd.choice([0, 0, 0.5, 0.9]) for c in "abcdefgh"}
            best = max(value(units, sel, wt, adj, dec) for k in range(n + 1)
                       for sel in itertools.combinations(range(n), k) if sum(units[i]["cost"] for i in sel) <= budget)
            r = C.select(units, budget, weights=wt, adjacency=adj, decay=dec)
            self.assertTrue(r.exact)
            self.assertLessEqual(sum(units[i]["cost"] for i in r.picked), budget)
            self.assertAlmostEqual(value(units, r.picked, wt, adj, dec), best, places=6)
            self.assertAlmostEqual(r.value, best, places=6)

    def test_a_concept_counts_once(self):
        # A and B say the same thing; C says something else: A + C, not A + B
        units = [dict(cost=5, concepts=["x"]), dict(cost=5, concepts=["x"]), dict(cost=6, concepts=["y"])]
        self.assertEqual(C.select(units, 11).picked, [0, 2])

    def test_greedy_trap(self):
        # best value per cost first (unit 0) leaves no room for the two that are worth more together
        units = [dict(cost=6, bonus=7.0), dict(cost=5, bonus=5.0), dict(cost=5, bonus=5.0)]
        self.assertEqual(C.select(units, 10).picked, [1, 2])

    def test_node_cap_returns_a_feasible_answer(self):
        rnd = random.Random(3)
        units = [dict(cost=rnd.randint(5, 60), bonus=rnd.random() * 4, group=i // 20, pos=i % 20,
                      concepts=rnd.sample(range(300), rnd.randint(3, 20))) for i in range(80)]
        r = C.select(units, 480, default_weight=0.2, adjacency=0.5, max_nodes=50)
        self.assertFalse(r.exact)
        self.assertLessEqual(sum(units[i]["cost"] for i in r.picked), 480)
        self.assertGreater(r.value, 0)

    def test_empty_and_too_small(self):
        self.assertEqual(C.select([], 10).picked, [])
        self.assertEqual(C.select([dict(cost=20, bonus=1)], 10).picked, [])


class Excerpt(unittest.TestCase):
    def test_important_caps_are_case_sensitive(self):
        self.assertEqual([m.group(0) for m in C.IMPORTANT.finditer("The test looked fine and then FAILED with "
                                                                   "JB_HEAD8 at 26.3.1")],
                         ["FAILED", "JB_HEAD8", "26.3.1"])

    def test_repeated_fact_does_not_win(self):
        # the old pass summed matches per sentence: the sentence repeating "error 42" won the whole budget
        t = ("Intro line. Error 42, error 42, error 42 and error 42 again in the log. The fix was keep_powered=1. "
             "Driver build 250 loaded. Closing line.")
        e = C.salient_excerpt(t, 60)
        self.assertLessEqual(len(e), 60)
        self.assertIn("keep_powered=1", e)
        self.assertNotIn("again", e)


class SourceBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ag = A.Agent(None, TOK, settings=dict(A.load_settings(), web="off"), store=False, planner="rules")

    def block(self, sources, budget, words, mode="optimize"):
        self.ag.s["source_select"] = mode
        self.ag._query_words = tuple(words)
        return self.ag._sources_block(sources, budget)

    def sources(self):
        # the 2026-11-29 turn 4 shape: the note names the topic at the top, the answer sits deep in it and shares no
        # word with the question
        filler = " ".join("Step %d of the run printed normal numbers." % i for i in range(30))
        deep = "# Incident: the half ladder hung the NPU.\n" + filler + \
            " What is new: the kept image filled the SRAM with an 8-wide tile."
        return [dict(title="~/alta-npu/incidents/half-ladder/README.md:1", text=deep),
                dict(title="~/alta-npu/incidents/other/NOTES.md:1", text="Another hang: 24 kernels per core. " * 12),
                dict(title="~/notes/unrelated.md:1", text="Some unrelated text about cooking pasta. " * 20)]

    def test_fits_budget_and_keeps_the_deep_answer(self):
        words = ["half", "ladder", "hung", "npu"]
        for budget in (160, 240, 400):
            b = self.block(self.sources(), budget, words)
            self.assertLessEqual(self.ag.ntok(b), budget)
            self.assertIn("8-wide tile", b, budget)
            self.assertIn("half ladder hung", b, budget)
        # the old window starts at the first query word and stops before the answer
        self.assertNotIn("8-wide tile", self.block(self.sources(), 240, words, "window"))

    def test_numbers_follow_the_block(self):
        src = self.sources()
        b = self.block(src, 200, ["half", "ladder", "hung"])
        shown = [int(x) for x in re.findall(r"^\[(\d+)\] \(from", b, re.M)]
        self.assertEqual(shown, list(range(1, len(shown) + 1)))
        self.assertEqual([s.get("n") for s in src if s.get("n")], shown)

    def test_everything_fits_unchanged(self):
        src = [dict(title="a.md:1", text="Short note one."), dict(title="b.md:1", text="Short note two.")]
        self.assertEqual(self.block(copy.deepcopy(src), 400, ["note"]),
                         "[1] (from a.md:1)\nShort note one.\n\n[2] (from b.md:1)\nShort note two.")


class SearchExclude(unittest.TestCase):
    def test_search_files_skips_own_answers(self):
        import fnmatch
        paths = ["/home/jordan/alta-npu/runs/chat-agent-20261129-050840/session.json", "chat://20261129/3",
                 "/home/jordan/alta-npu/llm/DESIGN.md", "/home/jordan/alta-npu/runs/20261124-185102-CHAT-135M/stdout.txt"]

        class FakeSearcher:
            def search(self, query, k=5, exclude=(), **kw):
                keep = [p for p in paths if not any(fnmatch.fnmatch(p, x) for x in exclude)]
                return [dict(path=p, line=1, text="x") for p in keep][:k]
        ag = A.Agent(None, TOK, settings=dict(A.load_settings(), web="off"), store=False, planner="rules")
        ag._searcher = lambda: FakeSearcher()
        self.assertEqual([s["ref"] for s in ag.search_files("JB_HEAD8", "What does JB_HEAD8 do?")],
                         ["/home/jordan/alta-npu/llm/DESIGN.md",
                          "/home/jordan/alta-npu/runs/20261124-185102-CHAT-135M/stdout.txt"])


if __name__ == "__main__":
    unittest.main()
