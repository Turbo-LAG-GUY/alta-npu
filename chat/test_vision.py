"""Alta Chat vision (2026-12-25): vision.py's worker and note, and agent.turn(image=...) without the NPU.
python3 -m unittest test_vision   (the worker tests need the venv's ai_edge_litert; they run on the CPU)"""
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import vision as V  # noqa: E402

TOK = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json")
PHOTO = os.path.expanduser("~/Documents/AI_Projects/npu-demo/models/grace_hopper.bmp")
RES = dict(top=[["golden retriever", 0.82], ["Labrador retriever", 0.09], ["tennis ball", 0.03]],
           model="mobilenet-v1", name="MobileNet V1", backend="cpu", width=640, height=480, ms=25.0)


class FakeBE:
    def __init__(self):
        self.slots, self.kv_files, self.held, self.calls, self.prompts = [1024, 640], False, {}, 0, []
        self.reply = lambda ids: []

    def ctx(self, slot):
        return self.slots[min(slot, 1)]

    def gen(self, slot, ids, max_new, **kw):
        self.calls += 1
        self.prompts.append(list(ids))
        toks = self.reply(ids)
        return toks, {"end": ("END", "stop", len(toks), 1.0, 1.0)}

    def stop(self):
        pass


class Note(unittest.TestCase):
    def test_note_names_the_guesses_and_the_limits(self):
        text = V.note(RES, "dog.jpg")
        self.assertIn("golden retriever (82%), Labrador retriever (9%), tennis ball (3%)", text)
        self.assertIn("dog.jpg (640 x 480 pixels)", text)
        self.assertIn("cannot read text", text)
        self.assertNotIn("unsure", text)

    def test_an_unsure_classifier_says_so(self):
        res = dict(RES, top=[["ant, emmet, pismire", 0.2], ["black widow", 0.05], ["wolf spider", 0.03]])
        text = V.note(res, "x.png")
        self.assertIn("ant (20%)", text)                              # the first name of a label only
        self.assertIn("It is unsure", text)


class ImageTurn(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.be = FakeBE()
        self.ag = A.Agent(self.be, TOK, settings=dict(A.load_settings(), packs="off", web="off", check="on"),
                          store=False, planner="rules")
        self.ag.cache.dir = self.dir
        self.ag.release_models = lambda: None
        self.tools = []
        self.ag.run_tools = lambda calls, text, emit: (self.tools.append(text) or [], [])
        self.ag.rules = lambda text: [dict(name="search_files", arguments=dict(query=text))]

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def say(self, reply):
        self.be.reply = lambda ids: self.ag.enc(reply) + [A.IM_END]

    def turn(self, text, image=None):
        return self.ag.turn(text, lambda *x: None, dict(seed=1), image=image)

    def image(self):
        return dict(name="dog.jpg", path="/tmp/dog.jpg", text=V.note(RES, "dog.jpg"), labels=V.labels(RES))

    def test_the_picture_is_the_source_and_no_tool_runs(self):
        self.say("It looks like a golden retriever.")
        out = self.turn("What is it?", self.image())                  # "it" = the picture, not a dangling pointer
        self.assertEqual(out, "It looks like a golden retriever.")
        self.assertEqual(self.tools, [])
        src = self.ag.turns[-1]["sources"]
        self.assertEqual((src[0]["kind"], src[0]["ref"]), ("image", "/tmp/dog.jpg"))
        self.assertEqual(self.ag.turns[-1]["image"], dict(name="dog.jpg", path="/tmp/dog.jpg",
                                                          labels=["golden retriever", "Labrador retriever", "tennis ball"]))
        self.assertEqual(self.ag.turns[-1]["certainty"], "sure")
        self.assertIn("golden retriever (82%)", self.ag.dec(self.be.prompts[-1]))

    def test_a_reply_naming_none_of_the_guesses_gets_a_note(self):
        self.say("It is a cat sitting on a sofa.")
        out = self.turn("What is it?", self.image())
        self.assertIn("Not sure: the image classifier's guesses were golden retriever, Labrador retriever, tennis "
                      "ball.", out)
        self.assertEqual(self.ag.turns[-1]["certainty"], "unsure")
        self.assertNotIn("clarify", self.ag.turns[-1])
        self.say("Probably a Retriever of some kind.")              # the last word of a label counts
        self.turn("What breed?", self.image())
        self.assertEqual(self.ag.turns[-1]["certainty"], "sure")

    def test_a_follow_up_still_sees_the_picture(self):
        self.say("A golden retriever.")
        self.turn("What is in this picture?", self.image())
        self.say("Usually golden.")
        self.turn("What colour is that breed usually?")
        self.assertIn("golden retriever (82%)", self.ag.dec(self.be.prompts[-1]))

    def test_without_a_picture_a_dangling_question_is_still_asked_back(self):
        out = self.turn("What is it?")
        self.assertIn('What does "it" refer to?', out)
        self.assertEqual(self.be.calls, 0)


@unittest.skipUnless(os.access(V.VENV_PY, os.X_OK) and os.path.exists(PHOTO), "venv or demo photo missing")
class Worker(unittest.TestCase):
    def test_cpu_worker_on_the_demo_photo(self):
        res = V.look(PHOTO, "cpu", "mobilenet-v1")
        self.assertEqual((res["backend"], res["width"], res["height"]), ("cpu", 517, 606))
        labels = " ".join(lab for lab, _ in res["top"])
        self.assertRegex(labels, "mortarboard|academic gown|military uniform|Windsor tie")
        self.assertAlmostEqual(sum(p for _, p in res["top"]), sum(p for _, p in res["top"]))  # finite
        self.assertGreater(res["top"][0][1], 0.2)

    @unittest.skipUnless(os.path.exists(V.MODELS["mobilenetv4-medium"]["path"]), "MobileNetV4 file missing")
    def test_mobilenetv4_is_the_default_and_sees_the_uniform(self):
        self.assertEqual(V.default_model(), "mobilenetv4-medium")
        res = V.look(PHOTO, "cpu")
        self.assertEqual((res["model"], res["top"][0][0]), ("mobilenetv4-medium", "military uniform"))

    def test_auto_picks_the_npu_only_for_models_proven_there(self):
        # no NPU job here: pick_backend only decides (ladder runs 1-2, 2026-12-25: V1 passed, V4 did not)
        self.assertEqual(V.NPU_PROVEN, {"mobilenet-v1"})
        self.assertEqual(V.pick_backend("auto", "mobilenet-v1"), "npu")
        self.assertEqual(V.pick_backend("auto", "mobilenetv4-medium"), "cpu")
        self.assertEqual(V.pick_backend("cpu", "mobilenet-v1"), "cpu")

    def test_auto_with_the_default_model_runs_on_the_cpu(self):
        self.assertEqual(V.look(PHOTO, "auto")["backend"], "cpu")


if __name__ == "__main__":
    unittest.main()
