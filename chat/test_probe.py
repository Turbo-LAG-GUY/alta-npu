#!/usr/bin/env python3
"""test_probe.py (2026-12-03): the topic probe in agent.py (PROBE-PLAN.md) against a fake engine that streams tokens
and answers SCORE like jb_prefill --probe (a token later while streaming, at once between GENs). The fake's heads read
the span's own text: "Steam" = off subject (and a source off the question), "invented" = not in the notes."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402

TOK = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json")
SRC = "JB_HEAD8=1 keeps an int8 copy of the tied head (101 MB per token instead of 201 MB of file pages)."


class FakeProbeBE:
    def __init__(self, ag_ref, probe=True):
        self.slots, self.kv_files, self.held, self.calls = [1024, 640], False, {}, 0
        self.probe = {"name": "topic-l16.jba", "layer": 16} if probe else {}
        self.ag, self.reply, self.sent, self.stopped, self.queue, self.seq = ag_ref, lambda ids: [], [], False, [], []
        self.prompts = []

    def ctx(self, slot):
        return self.slots[min(slot, 1)]

    def heads(self, a, b):
        text = self.ag[0].dec(self.seq[a:b])
        off = -5.0 if "Steam" in text else 5.0
        return [-5.0 if "Steam" in text else 3.0, off, -5.0 if "invented" in text else 5.0], text

    def score_send(self, tag, spans):
        self.sent.append((tag, [self.heads(a, b)[1] for a, b in spans]))
        self.queue.append((tag, [self.heads(a, b)[0] for a, b in spans]))

    def score(self, slot, tag, spans):
        self.sent.append((tag, [self.heads(a, b)[1] for a, b in spans]))
        return [self.heads(a, b)[0] for a, b in spans]

    def stop(self):
        self.stopped = True

    def gen(self, slot, ids, max_new, on_event=None, **kw):
        self.calls += 1
        self.stopped = False
        toks, out = self.reply(ids), []
        self.seq = list(ids)
        self.prompts.append(self.ag[0].dec(ids))
        on_event("PREFILL", 10.0, "npu-chunk", len(ids), 2, 0)
        for t in toks:
            if self.stopped:
                break
            out.append(t)
            self.seq.append(t)
            on_event("TOK", t)
            q, self.queue = self.queue, []           # answered after the next token, like the engine
            for tag, v in q:
                on_event("SCORES", tag, v)
        return out, {"end": ("END", "user" if self.stopped else "stop", len(out), 1.0, 1.0)}


class Probe(unittest.TestCase):
    def make(self, engine_probe=True, **settings):
        ref = [None]
        self.be = FakeProbeBE(ref, engine_probe)
        self.ag = A.Agent(self.be, TOK, settings=dict(A.load_settings(), packs="off", web="off", **settings),
                          store=False, planner="rules")
        ref[0] = self.ag
        self.ag.release_models = lambda: None
        self.ag.run_tools = lambda calls, text, emit: ([dict(kind="file", title="~/n/m.md:1", ref="/n/m.md", line=1,
                                                             text=SRC)], [])
        self.ag.rules = lambda text: [dict(name="search_files", arguments=dict(query=text))]

    def turn(self, text, reply):
        self.be.reply = lambda ids: self.ag.enc(reply) + [A.IM_END]
        self.ev = []
        return self.ag.turn(text, lambda *x: self.ev.append(x), dict(seed=1))

    def test_sources_are_scored_on_their_own_tokens(self):
        self.make()
        self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head.")
        src = [v for tag, v in self.be.sent if tag.endswith(".src")]
        self.assertEqual(len(src), 1)
        self.assertTrue(src[0][0].startswith("[1] (from ~/n/m.md:1)"), src[0][0])
        self.assertTrue(src[0][0].rstrip().endswith("file pages)."), src[0][0])
        self.assertAlmostEqual(self.ag.turns[-1]["sources"][0]["probe"], 1 / (1 + 2.718281828 ** -3), places=3)

    def test_a_drifting_sentence_stops_the_reply(self):
        self.make()
        out = self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head. It saves memory on "
                        "the 1.7B. Steam games also run on the Mali GPU of the board. Steam needs a launcher fix too.")
        self.assertTrue(self.be.stopped)
        self.assertIn("saves memory", out)
        self.assertNotIn("Steam", out)
        end = [e for e in self.ev if e[0] == "end"][0][1]
        self.assertTrue(end.get("drift_cut"))
        self.assertEqual([round(x[0], 2) for x in end["probe"]["sentences"]], [0.99, 0.99])

    def test_a_drift_stop_leaves_no_dangling_list_number(self):
        self.make()
        out = self.turn("How do I make a timer run every hour?", "To make a timer run every hour, write a unit file "
                        "first.\n\n1. Write the timer file with OnCalendar=hourly in it.\n\n2. Steam needs its own "
                        "launcher on this board too. Then it runs games on the Mali GPU.")
        self.assertTrue(self.be.stopped)
        self.assertTrue(out.split("\n\nNot sure")[0].rstrip().endswith("OnCalendar=hourly in it."), out)

    def test_a_drifting_last_sentence_is_trimmed(self):
        self.make()
        out = self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head. Steam games also run on "
                        "the Mali GPU of the board.")
        self.assertFalse(self.be.stopped)                              # it ended by itself
        self.assertNotIn("Steam", out)
        self.assertTrue([e for e in self.ev if e[0] == "end"][0][1].get("drift_cut"))

    def test_the_first_sentence_is_never_cut(self):
        self.make()
        out = self.turn("What does JB_HEAD8 do?", "Steam games use the Mali GPU on this board for rendering.")
        self.assertFalse(self.be.stopped)
        self.assertIn("Steam", out)

    def test_unbacked_sentences_make_it_unsure(self):
        self.make()
        out = self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head. It was invented by the "
                        "maker of the board for older chips.")
        cert = [e[1] for e in self.ev if e[0] == "certainty"][0]
        self.assertEqual(cert["level"], "unsure")
        self.assertEqual(cert["probe"]["unsupported"], ["It was invented by the maker of the board for older chips."])
        self.assertIn("the sources don't back this part", out)
        self.assertIn("“It was invented by the maker", out)

    def test_drift_cut_off_keeps_the_reply(self):
        self.make(drift_cut=0)
        out = self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head. Steam games also run "
                        "on the Mali GPU of the board.")
        self.assertFalse(self.be.stopped)
        self.assertIn("Steam", out)

    def two_sources(self, **off):
        good = dict(kind="file", title="~/n/m.md:1", ref="/n/m.md", line=1, text=SRC, rerank=0.02)
        bad = dict(dict(kind="file", title="~/n/steam.md:4", ref="/n/steam.md", line=4, rerank=0.02,
                        text="Steam runs games through FEX on this board; the launcher keeps it on the Mali."), **off)
        self.ag.run_tools = lambda calls, text, emit: ([dict(good), dict(bad)], [])

    def test_an_off_topic_source_is_left_out(self):
        self.make()
        self.two_sources()
        out = self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head.")
        self.assertEqual(self.be.calls, 2)                             # stopped a token in, written again
        self.assertIn("FEX", self.be.prompts[0])
        self.assertNotIn("FEX", self.be.prompts[1])
        self.assertEqual([x["title"] for x in self.ag.turns[-1]["sources"]], ["~/n/m.md:1"])
        step = [e for e in self.ev if e[:2] == ("tool", "probe")]
        self.assertEqual(len(step), 1)
        self.assertIn("~/n/steam.md:4", step[0][2])
        self.assertEqual([e for e in self.ev if e[0] == "end"][0][1]["probe"]["dropped"], ["~/n/steam.md:4"])
        self.assertEqual(out.strip(), "JB_HEAD8 keeps an int8 copy of the head.")

    def test_sources_that_stay(self):
        for off in (dict(rerank=0.3), dict(kind="web"), dict(text=SRC.replace("JB_HEAD8", "Steam"))):
            self.make(**({"drop_cut": 0} if off.get("text") else {}))   # drop_cut 0 = off
            self.two_sources(**({} if off.get("text") else off))
            self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head.")
            self.assertEqual(self.be.calls, 1, off)
            self.assertEqual(len(self.ag.turns[-1]["sources"]), 2, off)

    def test_nothing_is_left_out_without_a_good_source(self):
        self.make()
        self.two_sources()
        self.ag.run_tools = lambda calls, text, emit: ([dict(kind="file", title="~/n/s%d.md:1" % i, ref="/n/s.md",
                                                             line=1, text="Steam on the Mali, part %d." % i)
                                                        for i in range(2)], [])
        self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head.")
        self.assertEqual(self.be.calls, 1)
        self.assertEqual(len(self.ag.turns[-1]["sources"]), 2)

    def test_a_stale_scores_is_ignored(self):
        self.make()
        send = self.be.score_send

        def with_stale(tag, spans):                   # an earlier pass's late answer: off subject, unbacked
            send(tag, spans)
            self.be.queue.append(("000000-0.s1", [[-5.0, -5.0, -5.0]]))
        self.be.score_send = with_stale
        out = self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head. It saves memory on "
                        "the 1.7B board.")
        self.assertFalse(self.be.stopped)
        self.assertIn("saves memory", out)

    def test_the_probe_log_texts(self):
        path = os.path.join(tempfile.mkdtemp(), "probe-log", "texts.jsonl")
        old, A.PROBE_LOG_TEXTS = A.PROBE_LOG_TEXTS, path
        self.addCleanup(setattr, A, "PROBE_LOG_TEXTS", old)
        self.make()
        self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head.")
        self.assertFalse(os.path.exists(path))                         # the engine keeps no features: no texts
        self.be.probe["log"] = 1                                       # jb_prefill 52818d8e --probe-log
        self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy of the head. It saves memory on "
                  "the 1.7B board.")
        with open(path) as f:
            recs = [json.loads(line) for line in f]
        self.assertEqual([r["kind"] for r in recs], ["source", "sentence", "sentence", "turn"])
        self.assertTrue(recs[0]["texts"][0].startswith("[1] (from ~/n/m.md:1)"), recs[0]["texts"][0])
        self.assertEqual(recs[0]["titles"], ["~/n/m.md:1"])
        self.assertEqual([x for r in recs[1:3] for x in r["texts"]],
                         ["JB_HEAD8 keeps an int8 copy of the head.", "It saves memory on the 1.7B board."])
        self.assertEqual(recs[3]["q"], "What does JB_HEAD8 do?")
        sent = [tag for tag, _ in self.be.sent[-3:]]                   # what the engine was asked, in order
        self.assertEqual(sent, [r["tag"] for r in recs[:3]])
        self.assertEqual(len({r["tag"].split(".")[0] for r in recs}), 1)
        self.assertTrue(all(len(r["tag"]) <= 31 and " " not in r["tag"] for r in recs))
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(os.path.dirname(path)).st_mode & 0o777, 0o700)

    def test_no_probe_no_scores(self):
        for engine_probe, setting in ((False, "on"), (True, "off")):   # an engine without it; the setting off
            self.make(engine_probe, probe=setting)
            out = self.turn("What does JB_HEAD8 do?", "JB_HEAD8 keeps an int8 copy. Steam games run on the Mali GPU.")
            self.assertEqual(self.be.sent, [])
            self.assertIn("Steam", out)


if __name__ == "__main__":
    unittest.main()
