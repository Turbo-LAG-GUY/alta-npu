import unittest

from agent import Agent
from reply_format import file_contents, file_request


class ReplyFormatTest(unittest.TestCase):
    def test_file_command(self):
        self.assertEqual(file_request('/file "setup notes.md" Write notes'),
                         ("setup notes.md", "Write notes"))
        self.assertEqual(file_request("Explain this"), (None, "Explain this"))
        for text in ("/file", "/file ../notes.md Write notes", "/file notes.pdf Write notes"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                file_request(text)

    def test_file_payload_preserves_markdown_and_unicode(self):
        markdown = "# Résumé\n\n```python\nprint(42)\n```\n"
        self.assertEqual(file_contents(markdown), markdown)
        self.assertEqual(file_contents("````markdown\n" + markdown + "````"), markdown)
        self.assertEqual(file_contents("~~~csv\nkey,value\nα,4\n~~~~\n"), "key,value\nα,4\n")

    def test_unclosed_fence_is_not_a_complete_file(self):
        self.assertIsNone(file_contents("```csv\nheader,value\n"))
        self.assertIsNone(file_contents("````\n```"))

    def test_source_cleanup_preserves_code(self):
        code = '```python\nprint("hello")\n\n\n# another line\nSources:\n```'
        answer = "Before.\n\n" + code + "\n\nSources:\n[1] /some/path"
        self.assertEqual(Agent.clean(answer), "Before.\n\n" + code)


if __name__ == "__main__":
    unittest.main()
