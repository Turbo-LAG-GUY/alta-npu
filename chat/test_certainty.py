#!/usr/bin/env python3
"""certainty.py and its use in agent.turn() (2026-12-03, Jordan: "The model needs to know if it's certain or uncertain
with an answer; if the model needs context it should be able to ask me to clarify"). CPU only, no engine: a fake
backend writes the replies, run_tools is stubbed."""
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import certainty as C  # noqa: E402

TOK = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json")
SRC = ["## Memory (1.7B) The 1.7B needs about 2.5 GB of free memory; below that the board swaps and replies slow "
       "from ~0.3 s to ~3 s per token."]


class Check(unittest.TestCase):
    def test_levels(self):
        q = "How much free memory does the 1.7B model need?"
        self.assertEqual(C.check("It needs about 2.5 GB of free memory.", SRC, q)["level"], "sure")
        r = C.check("It needs about 1.1 GB of free memory.", SRC, q)
        self.assertEqual((r["level"], r["missing"]), ("unsure", ["1.1"]))
        self.assertEqual(C.check("The 1.7B model has 1.7 billion parameters.", SRC, q)["level"], "unsure")
        self.assertEqual(C.check("The notes do not mention how much memory it needs.", SRC, q)["level"],
                         "dont_know")
        self.assertEqual(C.check("It needs 2.5 GB.", [], q)["level"], "unchecked")
        self.assertEqual(C.check("It probably needs about 2.5 GB.", SRC, q)["level"], "unsure")

    def test_a_number_needs_the_right_unit(self):
        q = "How much free memory does the 1.7B model need?"
        self.assertEqual(C.check("Replies slow to 3 s per token below that.", SRC, q)["level"], "unsure")

    def test_made_up_names_and_ordinary_words(self):
        q = "What does JB_HEAD8 do?"
        src = ["JB_HEAD8=1 (1.7B only): an 8-bit copy of the word table. The bf16 table's pages are dropped."]
        r = C.check("JB_HEAD8 is a setting in the Alta NLU agent that keeps an 8-bit copy of the word table.", src, q)
        self.assertEqual(r["level"], "unsure")
        self.assertIn("NLU", r["missing"])
        r = C.check("JB_HEAD8 keeps an 8-bit copy of the word table (Tera Operations aside).", src, q)
        self.assertEqual(r["level"], "sure", r)

    def test_which_question_wants_a_real_name(self):
        q = "Which CPU cores does the Alta Chat engine run on?"
        src = ["The engine's threads are pinned to the four A73 cores; the NPU runs the prompt chunks."]
        self.assertEqual(C.check("It runs on the four A73 cores.", src, q)["level"], "sure")
        self.assertEqual(C.check("It runs on CPU cores and uses the NPU.", src, q)["level"], "unsure")


class AskBack(unittest.TestCase):
    def test_dangling(self):
        for t in ("Why does it hang?", "How do I fix that?", "Is it faster?", "Make it shorter"):
            self.assertTrue(C.dangling(t, 0), t)
        for t in ("Why does the NPU hang?", "What time is it?", "Is it going to rain today?", "Thanks, that helps",
                  "Does it support Vulkan?"):
            self.assertIsNone(C.dangling(t, 0), t)
        self.assertIsNone(C.dangling("Why does it hang?", 1))         # a follow-up: the last turn says what

    def test_ambiguous(self):
        # an ordinary word names a ladder once it comes up twice; a coined name (npupar) at once; code doesn't count
        hits = [dict(path="/n/a.md", text="The half ladder hung at rung 3. The pair ladder passed, half ladder not."),
                dict(path="/n/b.md", text="npupar ladder: 7/7 PASS. The pair ladder again. The fun ladder."),
                dict(path="/n/c.py", text="void ladder() { } void ladder2() { }")]
        kind, quals = C.ambiguous("What does the ladder do?", hits)
        self.assertEqual(kind, "ladder")
        self.assertEqual(set(quals), {"half", "pair", "npupar"})
        self.assertIsNone(C.ambiguous("What does the half ladder do?", hits))
        self.assertIsNone(C.ambiguous("What did the latest ladder show?", hits))
        self.assertIsNone(C.ambiguous("What does the ladder do?", hits[:1]))    # one document: nothing to pick
        self.assertIn("the half ladder", C.ask_text(kind, quals))


class FakeBE:
    def __init__(self):
        self.slots, self.kv_files, self.held, self.calls = [1024, 640], False, {}, 0
        self.reply = lambda ids: []

    def ctx(self, slot):
        return self.slots[min(slot, 1)]

    def gen(self, slot, ids, max_new, **kw):
        self.calls += 1
        toks = self.reply(ids)
        return toks, {"end": ("END", "stop", len(toks), 1.0, 1.0)}

    def stop(self):
        pass


class InTurn(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.be = FakeBE()
        self.ag = A.Agent(self.be, TOK, settings=dict(A.load_settings(), packs="off", web="off", check="on"),
                          store=False, planner="rules")
        self.ag.cache.dir = self.dir
        self.ag.release_models = lambda: None
        self.tools = []
        self.calls = []
        self.ag.run_tools = lambda calls, text, emit: (self.tools.append(text) or self.calls.append(calls) or
                                                       list(self.hits), [])
        self.ag.rules = lambda text: [dict(name="search_files", arguments=dict(query=text))]
        self.hits = [dict(kind="file", title="~/n/m.md:1", ref="/n/m.md", line=1, text=SRC[0])]
        self.ev = []

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def say(self, reply):
        self.be.reply = lambda ids: self.ag.enc(reply) + [A.IM_END]

    def turn(self, text):
        self.ev = []
        return self.ag.turn(text, lambda *x: self.ev.append(x), dict(seed=1))

    def test_a_dangling_first_message_is_asked_back(self):
        out = self.turn("Why does it hang?")
        self.assertIn('What does "it" refer to?', out)
        self.assertEqual(self.be.calls, 0)                            # no generation, no search
        self.assertEqual(self.tools, [])
        self.say("The NPU hung because it lost power.")
        self.turn("the NPU")
        self.assertEqual(self.ag.turns[-1]["user"], "Why does it hang? (the NPU)")
        self.assertEqual(self.tools, ["Why does it hang? (the NPU)"])

    def test_an_ambiguous_kind_is_asked_back_after_search(self):
        self.hits = [dict(kind="file", title="~/n/a.md:1", ref="/n/a.md", line=1,
                          text="The half ladder hung. The pair ladder passed."),
                     dict(kind="file", title="~/n/b.md:1", ref="/n/b.md", line=1,
                          text="npupar ladder: 7/7 PASS. half ladder and pair ladder: see a.md")]
        out = self.turn("What does the ladder do?")
        self.assertTrue(out.startswith("Which ladder do you mean"), out)
        self.assertEqual(self.be.calls, 0)
        self.say("The half ladder runs each rung on the NPU.")
        self.turn("the half one")
        self.assertEqual(self.ag.turns[-1]["user"], "What does the ladder do? (the half one)")
        self.assertEqual(self.be.calls, 1)                            # answered, not asked again

    def test_an_answer_to_an_ask_always_searches_for_what_it_names(self):
        # 2026-12-03 NPU session: the planner chose no tools for "What does the ladder do? (the step6f one)"
        self.hits = [dict(kind="file", title="~/n/a.md:1", ref="/n/a.md", line=1,
                          text="The step6f ladder hung. The npupar ladder passed."),
                     dict(kind="file", title="~/n/b.md:1", ref="/n/b.md", line=1,
                          text="cs6f ladder: 7/7 PASS. step6f ladder and npupar ladder: see a.md")]
        self.turn("What does the ladder do?")
        self.ag.rules = lambda text: None                             # no rule: the planner decides
        self.ag.route_rules = lambda text: []                         # ... and it picks no tools
        self.say("The step6f ladder runs compute-port step 6f on the NPU.")
        self.turn("the step6f one")
        self.assertEqual(self.calls[-1], [dict(name="search_files",
                                               arguments=dict(query="What does the ladder do? (the step6f one)"))])
        self.ag.route_rules = lambda text: [dict(name="search_files", arguments=dict(query="ladder function"))]
        self.ag.reset()
        self.ag.rules = lambda text: [dict(name="search_files", arguments=dict(query=text))]
        self.turn("What does the ladder do?")
        self.ag.rules = lambda text: None
        self.turn("the step6f one")
        self.assertEqual(self.calls[-1][0]["arguments"]["query"], "step6f ladder function")

    def test_own_setup_answer_without_notes_is_not_sure(self):
        self.ag.rules = lambda text: []                               # no tools ran
        self.say("Alta Chat runs on all six cores.")
        out = self.turn("Which cores does Alta Chat run on?")
        self.assertIn("without anything from your notes", out)
        self.assertEqual([e[1]["level"] for e in self.ev if e[0] == "certainty"], ["unsure"])
        self.ag.reset()
        self.say("Paris.")
        self.assertEqual(self.turn("What is the capital of France?"), "Paris.")   # general knowledge: no note

    def test_unsure_and_sure_notes(self):
        self.say("The 1.7B needs about 1.1 GB of free memory.")
        out = self.turn("How much free memory does the 1.7B model need?")
        self.assertIn("Not sure: the sources don't mention 1.1.", out)
        self.assertEqual([e[1]["level"] for e in self.ev if e[0] == "certainty"], ["unsure"])
        self.ag.reset()
        self.say("The 1.7B needs about 2.5 GB of free memory.")
        out = self.turn("How much free memory does the 1.7B model need?")
        self.assertEqual(out, "The 1.7B needs about 2.5 GB of free memory.")
        self.assertEqual([e[1]["level"] for e in self.ev if e[0] == "certainty"], ["sure"])

    def test_no_answer_asks_for_context_and_takes_it(self):
        self.say("The notes do not mention what memwatch reported.")
        out = self.turn("What did memwatch report last night?")
        self.assertIn("Can you tell me more", out)
        self.assertEqual(self.ag.turns[-1]["clarify"], "context")
        self.turn("its log is memwatch-data/events.log")
        self.assertEqual(self.ag.turns[-1]["user"],
                         "What did memwatch report last night? (its log is memwatch-data/events.log)")

    def test_thanks_or_never_mind_is_not_merged(self):
        for reply in ("thanks", "never mind", "ok"):
            self.ag.reset()
            self.turn("Why does it hang?")
            self.turn(reply)
            self.assertEqual(self.ag.turns[-1]["user"], reply)

    def test_a_new_question_is_not_merged(self):
        self.turn("Why does it hang?")
        self.say("Mesa 26.3.1 is the latest release.")
        self.turn("What is the latest Mesa release?")
        self.assertEqual(self.ag.turns[-1]["user"], "What is the latest Mesa release?")

    def test_off_switch(self):
        self.ag.s["check"] = "off"
        self.say("The 1.7B needs about 1.1 GB of free memory.")
        self.assertEqual(self.turn("Why does it hang?"), "The 1.7B needs about 1.1 GB of free memory.")
        self.assertFalse([e for e in self.ev if e[0] == "certainty"])


if __name__ == "__main__":
    unittest.main()
