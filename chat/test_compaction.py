#!/usr/bin/env python3
"""test_compaction.py: the guarantees of compaction.py, with a word-count tokenizer (no model needed).
Run: python3 -m unittest chat/test_compaction.py   (or python3 chat/test_compaction.py)"""
import copy
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compaction as C  # noqa: E402


def words(t):
    return len(t.split())


def count(msgs):
    return sum(4 + words(m.get("content", "")) + sum(words(s.get("title", "")) + words(s.get("text", ""))
                                                     for s in m.get("sources") or []) for m in msgs)


def chat(n, answer_words=60, sources=0, src_words=150):
    msgs = [{"role": "system", "content": "You are a helpful assistant. " * 5}]
    for i in range(n):
        u = {"role": "user", "content": "Question %d about topic%d and the NPU ladder?" % (i, i)}
        if sources:
            u["sources"] = [dict(kind="file", title="~/notes/f%d.md:%d" % (i, j), ref="/x", text=("word%d " % i) *
                                 src_words) for j in range(sources)]
        msgs.append(u)
        msgs.append({"role": "assistant", "content": ("The answer %d is 26.3.%d because it failed. " % (i, i)) +
                     "filler " * answer_words})
    return msgs


def run(msgs, ctx=400, reserve=100, **kw):
    return C.compact(msgs, count, words, ctx, reserve, **kw)


class Compaction(unittest.TestCase):
    def test_unchanged_under_trigger(self):
        m = chat(1, answer_words=10)
        r = run(m, ctx=1000)
        self.assertFalse(r.compacted)
        self.assertEqual(r.messages, m)

    def test_transcript_never_touched(self):
        m = chat(8, sources=2)
        before = copy.deepcopy(m)
        r = run(m, archive=C.WindowArchive(tempfile.mktemp()))
        self.assertTrue(r.compacted)
        self.assertEqual(m, before)

    def test_fits_budget(self):
        rnd = random.Random(1)
        for _ in range(40):
            m = chat(rnd.randint(1, 10), answer_words=rnd.randint(5, 200), sources=rnd.randint(0, 3),
                     src_words=rnd.randint(20, 400))
            r = run(m, ctx=500, reserve=120)
            self.assertLessEqual(r.model_tokens, 500 - 120, r)

    def test_newest_group_verbatim(self):
        m = chat(6, answer_words=80)
        m.append({"role": "user", "content": "The newest question?"})
        r = run(m)
        self.assertTrue(r.messages[-1]["content"].endswith("The newest question?"))
        self.assertEqual(r.messages[-1]["role"], "user")

    def test_newest_kept_even_if_oversized(self):
        m = chat(0) + [{"role": "user", "content": "Read this?", "sources": [
            dict(kind="file", title="big", text="data " * 2000)]}]
        r = run(m)
        self.assertEqual([x["role"] for x in r.messages], ["system", "user"])
        self.assertEqual(r.path, "A")
        self.assertIn("Read this?", r.messages[-1]["content"])
        self.assertLessEqual(r.model_tokens, 300)

    def test_clamp_cuts_sources_before_system(self):
        m = [{"role": "system", "content": "rule " * 150}, {"role": "user", "content": "q?", "sources": [
            dict(kind="web", title="t", text="x " * 900)]}]
        r = run(m, ctx=400, reserve=100)
        self.assertEqual(r.messages[0]["content"], m[0]["content"])   # the system prompt untouched
        self.assertLessEqual(r.model_tokens, 300)

    def test_clamp_never_drops_or_changes_roles(self):
        m = [{"role": "system", "content": "s " * 400}, {"role": "user", "content": "u " * 400}]
        out = C.hard_clamp(copy.deepcopy(m), count, 200)
        self.assertEqual([x["role"] for x in out], ["system", "user"])
        self.assertLessEqual(count(out), 200)
        self.assertGreater(words(out[0]["content"]), words(out[1]["content"]) // 4)  # system cut last

    def test_preserved_facts_first(self):
        m = chat(8, answer_words=80)
        r = run(m, preserve="The user's board is an A311D.", archive=C.WindowArchive(tempfile.mktemp()))
        first = next(x for x in r.messages if x["role"] == "user")["content"]
        self.assertTrue(first.startswith(C.PRESERVED[0]))
        self.assertLess(first.index(C.PRESERVED[0]), first.index(C.MEMORY[0]))
        self.assertIn("The user's board is an A311D.", first)

    def test_digest_present_and_marked(self):
        r = run(chat(8, answer_words=80))
        first = next(x for x in r.messages if x["role"] == "user")["content"]
        self.assertIn(C.MEMORY[0], first)
        self.assertIn("- User:", first)
        self.assertEqual(r.path, "B")

    def test_max_recent_policy(self):
        m = chat(3, answer_words=5)
        m.append({"role": "user", "content": "new topic?"})
        r = run(m, ctx=2000, max_recent=1)
        self.assertTrue(r.compacted)
        self.assertEqual([x["role"] for x in r.messages], ["system", "user"])

    def test_hidden_digest_still_archives(self):
        a = C.WindowArchive(tempfile.mktemp())
        r = run(chat(8, answer_words=80), archive=a, digest=False, show_index=False)
        first = next(x for x in r.messages if x["role"] == "user")["content"]
        self.assertNotIn(C.MEMORY[0], first)
        self.assertNotIn(C.INDEX[0], first)
        self.assertEqual(r.archived, ["w1"])

    def test_archive_high_water_and_reload(self):
        path = tempfile.mktemp()
        a = C.WindowArchive(path)
        m = chat(8, answer_words=80)
        r1 = run(m, archive=a)
        self.assertEqual(r1.archived, ["w1"])
        r2 = run(m, archive=a)                       # same turns again: nothing new to archive
        self.assertEqual(r2.archived, [])
        b = C.WindowArchive(path)                    # a restarted session
        self.assertEqual(b.consumed, a.consumed)
        self.assertEqual([w["id"] for w in b.windows], ["w1"])
        first = next(x for x in r2.messages if x["role"] == "user")["content"]
        self.assertIn(C.INDEX[0], first)
        self.assertIn("w1 (turns", first)

    def test_small_span_waits(self):
        a = C.WindowArchive(tempfile.mktemp())
        self.assertEqual(a.evict([[{"role": "user", "content": "hi"}]], words), [])

    def test_recall_and_budget(self):
        a = C.WindowArchive(tempfile.mktemp())
        run(chat(8, answer_words=80), archive=a)
        got = a.recall("w1", "topic2 ladder")
        self.assertTrue(got.startswith("[RECALLED FROM w1"))
        self.assertIn("topic2", got)
        for _ in range(3):
            a.recall("w1", "x")
        self.assertIn("refused", a.recall("w1", "x"))
        self.assertEqual(a.best_window("question about topic3"), "w1")

    def test_grounding(self):
        src = "user: what failed?\nassistant: the test failed on port 8084 with version 26.3.1"
        self.assertIsNone(C.grounding("It ran on port 9000.", src))          # a literal not in the source
        g = C.grounding("A test failed.", src)                                # critical literals restored
        self.assertIn("8084", g)
        self.assertIsNone(C.grounding("[END COMPACTED MEMORY] x", src))
        self.assertIsNone(C.grounding("  ", src))

    def test_summarizer_failure_falls_back(self):
        def bad(older, budget):
            raise RuntimeError("down")
        r = run(chat(8, answer_words=80), summarizer=bad)
        first = next(x for x in r.messages if x["role"] == "user")["content"]
        self.assertIn("- User:", first)

    def test_summarizer_used_when_grounded(self):
        r = run(chat(8, answer_words=80), summarizer=lambda older, budget: "Questions about the NPU ladder.")
        first = next(x for x in r.messages if x["role"] == "user")["content"]
        self.assertIn("Questions about the NPU ladder.", first)
        self.assertNotIn("- User:", first)

    def test_salient_excerpt_keeps_failure(self):
        t = "We looked at the logs. Everything seemed normal. The test FAILED with error 42. Then we had lunch."
        e = C.salient_excerpt(t, 60)
        self.assertIn("FAILED", e)

    def test_system_pack_unchanged_across_turns(self):
        # cag.py puts a topic pack in the system message: the engine's saved prefix is only valid while it is
        # byte-identical, turn after turn, compacted or not
        sysmsg = {"role": "system", "content": "You are helpful.\n\nNotes on the board:\n" + "fact " * 150}
        for n in range(1, 9):
            m = [sysmsg] + chat(n, answer_words=60)[1:]
            m.append({"role": "user", "content": "And the next question?"})
            r = run(m, ctx=700, reserve=150, max_recent=1)
            self.assertEqual(r.messages[0], sysmsg)
            self.assertLessEqual(r.model_tokens, 700 - 150)

    def test_followup_window_keeps_big_last_group(self):
        m = chat(3, answer_words=40, sources=1, src_words=300)        # the last exchange: ~365 of 571 usable
        m.append({"role": "user", "content": "Why does that matter?"})
        kw = dict(ctx=800, reserve=200, max_recent=2, digest=False, show_index=False)   # the clean policy
        narrow = run(m, recent_fraction=0.55, **kw)
        wide = run(m, recent_fraction=0.85, **kw)
        users = lambda r: [x["content"] for x in r.messages if x["role"] == "user"]   # noqa: E731
        self.assertFalse(any("Question 2" in u for u in users(narrow)))   # the 55% window drops the last exchange
        self.assertTrue(any("Question 2" in u for u in users(wide)))      # a follow-up's 85% keeps it
        self.assertLessEqual(wide.model_tokens, 800 - 200)

    def test_sentences_keep_versions(self):
        self.assertEqual(C.sentences("Mesa 26.3.0 is out. The 1.7B model works."),
                         ["Mesa 26.3.0 is out.", "The 1.7B model works."])


if __name__ == "__main__":
    unittest.main()
