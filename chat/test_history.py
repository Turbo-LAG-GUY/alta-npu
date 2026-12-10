"""Exercise saved chats with the regular agent and a fake generation backend."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import agent as A
import memory
from test_probe import FakeProbeBE, TOK


class History(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(memory, "CHATS", directory))
        self.enterContext(patch.object(memory.ChatMemory, "_store"))
        self.folder = Path(directory)

    def agent(self):
        ref = [None]
        be = FakeProbeBE(ref, probe=False)
        settings = dict(A.load_settings(), web="off", tools=False, packs="off", check="off", kv_cache="off")
        ag = ref[0] = A.Agent(be, TOK, settings=settings, planner="rules")
        ag.release_models = lambda: None
        return ag

    def test_save_reset_resume_and_append(self):
        ag = self.agent()
        ag.be.reply = lambda _: ag.enc("The board uses an A311D.") + [A.IM_END]
        ag.turn("What chip does the board use?")
        chat_id = ag.memory.id
        ag.turn("Remember that my board has 4 GB.")
        self.assertEqual(memory.chat_history()[0][1:], (chat_id, "What chip does the board use?"))
        ag.reset()
        self.assertNotEqual(ag.memory.id, chat_id)
        self.assertEqual(ag.turns, [])
        ag.resume(memory.load_chat(chat_id))
        self.assertEqual(ag.memory.pinned, ["my board has 4 GB"])
        ag.be.reply = lambda _: ag.enc("It uses 4 GB of RAM.") + [A.IM_END]
        ag.turn("How much memory does it have?")
        self.assertIn("Remember that my board has 4 GB", ag.be.prompts[-1])
        self.assertEqual(len(memory.load_chat(chat_id)["turns"]), 3)
        self.assertEqual(len(memory.chat_history()), 1)

    def test_legacy_transcript_restores_recall(self):
        chat_id = "20261129-000030"
        first = dict(user="A topic about the NPU", reply="The NPU handles the prompt.", pack=None,
                     sources=[dict(kind="file", title="Notes", ref="/tmp/notes")])
        (self.folder / f"{chat_id}.json").write_text(json.dumps(dict(id=chat_id, turns=[first])))
        (self.folder / "20261129-000031.json").write_text("{")
        (self.folder / f"{chat_id}.windows.jsonl").write_text("")
        self.assertEqual(len(memory.chat_history()), 1)
        ag = self.agent()
        ag.resume(memory.load_chat(chat_id))
        self.assertEqual(ag.turns[0]["sources"], [])
        class MatchingVector:
            def __matmul__(self, other):
                return 1.0

        with patch.object(memory.kb, "embed", return_value=[MatchingVector()]):
            recalled = ag.memory.recall("What did you say about the NPU?", 1)
        self.assertIn(first["reply"], recalled[0]["text"])
        ag.turn("Remember that the NPU is on the board.")
        self.assertEqual(memory.load_chat(chat_id)["turns"][0]["sources"], first["sources"])

    def test_generated_file_and_display_prompt_are_saved(self):
        ag = self.agent()
        ag.be.reply = lambda _: ag.enc("hello from Alta") + [A.IM_END]
        ag.turn("Say hello", filename="hello.txt", display_user="/file hello.txt Say hello")
        turn, = memory.load_chat(ag.memory.id)["turns"]
        self.assertEqual(turn["display_user"], "/file hello.txt Say hello")
        self.assertEqual(turn["attachment"], dict(name="hello.txt", raw="hello from Alta"))


if __name__ == "__main__":
    unittest.main()
