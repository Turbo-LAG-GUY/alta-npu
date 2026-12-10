"""Markdown parsing and the text file format shared by the chat UI and agent."""
import re

from markdown_it import MarkdownIt

MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
FILENAME = re.compile(r"[\w-][\w .+-]{0,119}", re.UNICODE)
BINARY_EXTENSIONS = frozenset(
    "pdf doc docx xls xlsx ppt pptx odt ods odp zip gz tar bz2 xz 7z rar "
    "png jpg jpeg webp gif bmp ico mp3 wav mp4 exe bin".split()
)


def file_request(text):
    """Return the filename and model prompt for /file, or the ordinary message."""
    words = text.split(maxsplit=1)
    if not words or words[0] != "/file":
        return None, text
    rest = words[1] if len(words) == 2 else ""
    if rest.startswith('"'):
        name, _, prompt = rest[1:].partition('"')
    else:
        parts = rest.split(maxsplit=1)
        name, prompt = (parts + ["", ""])[:2]
    prompt = prompt.strip()
    if not FILENAME.fullmatch(name) or name.endswith((" ", ".")) or not prompt:
        raise ValueError('Use /file filename.ext followed by what to write. Quote names that contain spaces.')
    if name.rpartition(".")[2].lower() in BINARY_EXTENSIONS:
        raise ValueError("Alta Chat generates text files, such as Markdown, CSV, JSON, and source code.")
    return name, prompt


def file_contents(reply):
    """Extract the payload from a single wrapped file or an unwrapped text reply."""
    tokens = MARKDOWN.parse(reply)
    if len(tokens) == 1 and tokens[0].type == "fence":
        fence = tokens[0]
        start, end = fence.map
        lines = reply.split("\n")
        marker = re.escape(fence.markup[0])
        closing = rf" {{0,3}}{marker}{{{len(fence.markup)},}}[ \t\r]*"
        if end <= start + 1 or not re.fullmatch(closing, lines[end - 1]):
            return None
        return fence.content if fence.content else None
    return reply if reply.strip() else None
