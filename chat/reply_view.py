"""Render Markdown as native GTK widgets."""
from html import escape

from gi.repository import Adw, Gtk, Pango
from markdown_it.tree import SyntaxTreeNode
from pygments import lex
from pygments.lexers import get_lexer_by_name
from pygments.styles import get_style_by_name
from pygments.util import ClassNotFound

from reply_format import MARKDOWN

INLINE_TAGS = {"em": "i", "strong": "b", "s": "s"}
CODE_STYLES = {False: get_style_by_name("default"), True: get_style_by_name("monokai")}


def inline_markup(node):
    kind = node.type
    if kind == "text":
        return escape(node.content)
    if kind in ("softbreak", "hardbreak"):
        return "\n"
    if kind == "code_inline":
        return "<tt>%s</tt>" % escape(node.content)
    content = "".join(inline_markup(child) for child in node.children)
    if kind in INLINE_TAGS:
        tag = INLINE_TAGS[kind]
        return f"<{tag}>{content}</{tag}>"
    if kind == "link":
        url = node.attrs.get("href", "")
        if url.lower().startswith(("https://", "http://", "mailto:")):
            return f'<a href="{escape(url, quote=True)}">{content}</a>'
    return content


def markup_label(markup, open_link, width=70):
    label = Gtk.Label(wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR, xalign=0, selectable=True,
                      max_width_chars=width, width_chars=1)
    label.connect("activate-link", open_link)
    label.set_markup(markup)
    return label


def code_markup(content, language, dark):
    try:
        lexer = get_lexer_by_name(language, stripnl=False, ensurenl=False, tabsize=0)
    except ClassNotFound:
        return escape(content)
    style = CODE_STYLES[dark]
    parts = []
    for token, value in lex(content, lexer):
        color = style.style_for_token(token)["color"]
        escaped = escape(value)
        parts.append(f'<span foreground="#{color}">{escaped}</span>' if color else escaped)
    return "".join(parts)


def code_block(content, language, save):
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, css_classes=["reply-code"])
    bar = Gtk.Box(spacing=6, css_classes=["reply-code-toolbar"])
    bar.append(Gtk.Label(label=language or "Code", xalign=0, hexpand=True))
    copy = Gtk.Button(icon_name="edit-copy-symbolic", tooltip_text="Copy code", css_classes=["flat"])
    copy.connect("clicked", lambda button: button.get_clipboard().set(content))
    bar.append(copy)
    if save:
        try:
            lexer = get_lexer_by_name(language)
            suffix = next((name[1:] for name in lexer.filenames if name.startswith("*.") and
                           name[2:].isalnum()), ".txt")
        except ClassNotFound:
            suffix = ".txt"
        button = Gtk.Button(icon_name="document-save-symbolic", tooltip_text="Save code as a file",
                            css_classes=["flat"])
        button.connect("clicked", lambda *_: save("code" + suffix, content))
        bar.append(button)
    box.append(bar)

    view = Gtk.TextView(editable=False, cursor_visible=False, monospace=True, accepts_tab=False,
                        left_margin=10, right_margin=10, top_margin=8, bottom_margin=8)
    buffer = view.get_buffer()
    # Keep the trailing newline when copying/saving, but skip its empty display line.
    shown = content.removesuffix("\n")
    manager = Adw.StyleManager.get_default()

    def highlight(*_):
        buffer.set_text("")
        buffer.insert_markup(buffer.get_end_iter(), code_markup(shown, language, manager.get_dark()), -1)

    highlight()
    view.connect("realize", lambda widget: setattr(widget, "_theme_handler",
                                                  manager.connect("notify::dark", highlight)))
    view.connect("unrealize", lambda widget: manager.disconnect(widget._theme_handler))
    scroll = Gtk.ScrolledWindow(child=view, propagate_natural_height=True, min_content_height=38, min_content_width=210,
                                max_content_height=360, hscrollbar_policy=Gtk.PolicyType.AUTOMATIC)
    box.append(scroll)
    return box


def render_markdown(text, open_link, save=None):
    tree = SyntaxTreeNode(MARKDOWN.parse(text))
    return render_blocks(tree.children, open_link, save)


def render_blocks(nodes, open_link, save):
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    for node in nodes:
        kind = node.type
        if kind in ("paragraph", "heading"):
            label = markup_label(inline_markup(node), open_link)
            if kind == "heading":
                level = min(int(node.tag[1:]), 4)
                label.add_css_class(f"title-{level}")
            box.append(label)
        elif kind in ("fence", "code_block") and node.content:
            language = node.info.split()[0] if node.info.strip() else ""
            box.append(code_block(node.content, language, save))
        elif kind == "blockquote":
            quote = render_blocks(node.children, open_link, save)
            quote.add_css_class("reply-quote")
            box.append(quote)
        elif kind in ("ordered_list", "bullet_list"):
            start = int(node.attrs.get("start", 1))
            for index, item in enumerate(node.children, start):
                row = Gtk.Box(spacing=8)
                row.append(Gtk.Label(label=f"{index}." if kind == "ordered_list" else "•", yalign=0))
                row.append(render_blocks(item.children, open_link, save))
                box.append(row)
        elif kind == "hr":
            box.append(Gtk.Separator())
        elif kind == "table":
            grid = Gtk.Grid(column_spacing=12, row_spacing=6)
            row = 0
            for section in node.children:
                for cells in section.children:
                    for column, cell in enumerate(cells.children):
                        markup = inline_markup(cell)
                        if section.type == "thead":
                            markup = f"<b>{markup}</b>"
                        grid.attach(markup_label(markup, open_link, width=28), column, row, 1, 1)
                    row += 1
            box.append(Gtk.ScrolledWindow(child=grid, propagate_natural_height=True,
                                           vscrollbar_policy=Gtk.PolicyType.NEVER))
    return box
