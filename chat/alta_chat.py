#!/usr/bin/env python3
"""Alta Chat (2026-11-24): a chat window for the 8-bit LLM engine on the A311D -- the prompt runs on the NPU,
the reply is generated on the CPU from the NPU's own weight buffers. CPU mode = everything on the CPU.
2026-11-26: agentic (agent.py): a tool planner picks search_files / web_search / read_file, the answer cites the
sources, which are listed under it (click to open). Settings: tools on / off, web search on / ask / off.
2026-12-02: generation settings Auto / Manual (autotune.py: Auto picks them per message from what the turn is, cuts
runaway loops and learns per model) and a Light / Dark / Auto (time of day) theme; both kept in
~/.config/alta-chat/ui.json.
Run: chat/alta-chat (the launcher preloads the NPU guard: nothing in this window can open the NPU's node)."""
import os
import shutil
import sys
import threading
import time

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Adw, Gdk, GdkPixbuf, Gio, GLib, GObject, Gtk, Pango  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import autotune as T  # noqa: E402
import memory  # noqa: E402
import vision as VI  # noqa: E402
from reply_format import file_contents, file_request  # noqa: E402
from reply_view import render_markdown  # noqa: E402

# the meta line's word for certainty.check()'s level (agent emits "certainty")
CERT_LABEL = dict(sure="sure", unsure="not sure", dont_know="not in the sources", unchecked="not checked",
                  ask="asking you")
import engine as E  # noqa: E402

APP_ID = "io.github.turbolagguy.AltaChat"
CSS = b"""
.bubble { padding: 10px 14px; border-radius: 16px; }
.bubble.user { background: alpha(@accent_bg_color, 0.9); color: @accent_fg_color; }
.bubble.bot { background: alpha(@card_bg_color, 1); border: 1px solid alpha(@borders, 0.6); }
.bubble.note { background: transparent; color: alpha(@window_fg_color, 0.6); font-size: smaller; }
.stats { font-size: smaller; color: alpha(@window_fg_color, 0.65); font-feature-settings: "tnum"; }
.composer { padding: 8px 10px; border-radius: 14px; background: @card_bg_color; border: 1px solid alpha(@borders, .7); }
.image-chip { padding: 4px 8px; border-radius: 10px; background: @card_bg_color; border: 1px solid alpha(@borders, .7); }
.step { font-size: smaller; color: alpha(@window_fg_color, 0.6); }
.reply-code { border: 1px solid @borders; border-radius: 8px; }
.reply-code-toolbar { padding: 0 6px 0 10px; background: alpha(@window_fg_color, .06); }
.reply-quote { padding-left: 10px; border-left: 3px solid alpha(@window_fg_color, .35); }
.sources { font-size: smaller; }
.autohint { font-size: smaller; color: alpha(@window_fg_color, 0.65); }
"""
BACKENDS = [("npu", "NPU prompt + CPU reply"), ("cpu", "CPU only")]
AUTO_ROOM = 384     # Auto: the agent's max_new for its context budget (reply room) = the Manual default, so the
                    # source and topic-pack budgets (and the packs' saved cache prefixes) stay the same
SPECS = [("Temperature (0 = greedy)", "temp", 0, 2, 0.05, 2), ("Top-k", "top_k", 0, 200, 1, 0),
         ("Top-p", "top_p", 0.05, 1, 0.05, 2), ("Repetition penalty", "rep_pen", 1, 2, 0.05, 2),
         ("Max reply tokens", "max_new", 16, 8192, 16, 0)]


PICTURES = os.path.join(A.kb.DATA, "pictures")   # attached pictures, kept for the chat history (private data)
PASTE_DIR = os.path.join(E.RUNDIR, "paste")


def thumbnail(path, w, h):
    """a texture at most w x h, or None when the file is not a picture GdkPixbuf can read"""
    try:
        return Gdk.Texture.new_for_pixbuf(GdkPixbuf.Pixbuf.new_from_file_at_scale(path, w, h, True))
    except (GLib.Error, TypeError):
        return None


class Bubble(Gtk.Box):
    def __init__(self, kind, text="", save=None):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.label = Gtk.Label(label=text, wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR, xalign=0, selectable=True)
        self.label.set_max_width_chars(70)
        self.body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, css_classes=["bubble", kind])
        self.body.append(self.label)
        self.append(self.body)
        self.save = save
        self.set_halign(Gtk.Align.END if kind == "user" else Gtk.Align.START)
        self.set_margin_start(60 if kind == "user" else 12)
        self.set_margin_end(12 if kind == "user" else 60)
        self.set_margin_top(4)
        self.set_margin_bottom(4)
        self.meta = None
        self.src = None
        if kind == "bot":
            self.src = Gtk.Label(xalign=0, wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR, use_markup=True,
                                 css_classes=["sources"], visible=False)
            self.src.set_margin_start(6)
            self.src.set_margin_top(4)
            self.src.connect("activate-link", self.open_link)
            self.append(self.src)
            self.meta = Gtk.Label(xalign=0, css_classes=["stats"])
            self.meta.set_margin_start(6)
            self.meta.set_margin_top(2)
            self.append(self.meta)
        elif kind == "user":
            self.set_markdown(text)

    def add_picture(self, path):
        """an attached picture above the user's text (vision.py, 2026-12-25)"""
        tex = thumbnail(path, 240, 180)
        if tex:
            pic = Gtk.Picture.new_for_paintable(tex)
            pic.set_halign(Gtk.Align.END)
            pic.set_tooltip_text(os.path.basename(path))
            self.body.prepend(pic)

    def set_markdown(self, text):
        rendered = render_markdown(text, self.open_link, self.save)
        if rendered.get_first_child():
            self.body.remove(self.label)
            self.body.append(rendered)
        else:
            self.set_text(text)

    def add_file(self, filename, content):
        button = Gtk.Button(label=f"Save {filename}", halign=Gtk.Align.START)
        button.connect("clicked", lambda *_: self.save(filename, content))
        self.body.append(button)

    def set_text(self, t):
        self.label.set_text(t)

    def set_sources(self, sources):
        if not sources:
            self.src.set_visible(False)
            return
        rows = []
        for i, sr in enumerate(sources, 1):
            n = sr.get("n", i)
            if sr["kind"] == "chat":                  # recalled from this chat (memory.py): no link
                rows.append("[%d] %s" % (n, GLib.markup_escape_text(sr["title"])))
                continue
            if sr["kind"] == "web":
                uri, label = sr["ref"], "%s - %s" % (sr["title"][:70], GLib.uri_parse(sr["ref"], 0).get_host() or "")
            elif sr["ref"].startswith("web://"):      # a page kept from an earlier web search
                uri, label = sr["ref"][6:], sr["title"].replace("web://", "")
            else:
                uri, label = GLib.filename_to_uri(sr["ref"], None), sr["title"]
            rows.append("[%d] <a href=\"%s\">%s</a>" % (n, GLib.markup_escape_text(uri),
                                                       GLib.markup_escape_text(label)))
        self.src.set_markup("\n".join(rows))
        self.src.set_visible(True)

    def open_link(self, _label, uri):
        Gio.AppInfo.launch_default_for_uri_async(uri, None, None, None, None)
        return True


class Window(Adw.ApplicationWindow):
    def __init__(self, app):
        super().__init__(application=app, title="Alta Chat", default_width=760, default_height=860)
        self.client = None
        self.conv = None
        self.chat_id = None
        self.model = None
        self.backend = None
        self.busy = False
        self.stop_flag = False
        self.prefs = T.load_prefs()                 # ~/.config/alta-chat/ui.json: modes, Manual values, learned
        self.settings = self.prefs["manual"]        # the Manual values (the spin buttons in Manual mode)
        self.agent_settings = A.load_settings()
        self.agent = None
        self.tuner = None
        self._sync = False                          # spin buttons being set by the program (Auto's picks)
        self.apply_theme()
        GLib.timeout_add_seconds(60, self.theme_tick)

        tv = Adw.ToolbarView()
        hb = Adw.HeaderBar()
        self.title = Adw.WindowTitle(title="Alta Chat", subtitle="no model loaded")
        hb.set_title_widget(self.title)
        self.new_btn = Gtk.Button(icon_name="list-add-symbolic", tooltip_text="New chat")
        self.new_btn.connect("clicked", lambda *_: self.new_chat())
        hb.pack_start(self.new_btn)
        self.history_popover = Gtk.Popover()
        self.history_popover.connect("notify::visible", self.refresh_history)
        self.history_btn = Gtk.MenuButton(icon_name="document-open-recent-symbolic",
                                          tooltip_text="Chat history", popover=self.history_popover)
        hb.pack_start(self.history_btn)
        self.model_btn = Gtk.Button(label="Load model", visible=False)
        self.model_btn.connect("clicked", self.show_model_setup)
        hb.pack_start(self.model_btn)
        menu = Gio.Menu()
        look = Gio.Menu()
        look.append("Light", "win.theme::light")
        look.append("Dark", "win.theme::dark")
        look.append("Auto (dark %s\u2013%s)" % (self.prefs["dark_from"], self.prefs["light_from"]),
                    "win.theme::auto")
        menu.append_section("Appearance", look)
        rest = Gio.Menu()
        rest.append("Unload model", "win.unload")
        rest.append("Engine log", "win.log")
        rest.append("About Alta Chat", "win.about")
        menu.append_section(None, rest)
        ta = Gio.SimpleAction.new_stateful("theme", GLib.VariantType.new("s"), GLib.Variant("s", self.prefs["theme"]))
        ta.connect("activate", self.on_theme)
        self.add_action(ta)
        hb.pack_end(Gtk.MenuButton(icon_name="open-menu-symbolic", menu_model=menu, tooltip_text="Menu"))
        self.set_btn = Gtk.MenuButton(icon_name="preferences-system-symbolic", tooltip_text="Generation settings",
                                      popover=self.settings_popover())
        hb.pack_end(self.set_btn)
        for name, cb in (("unload", self.unload), ("log", self.show_log), ("about", self.about)):
            a = Gio.SimpleAction.new(name, None)
            a.connect("activate", lambda *_a, f=cb: f())
            self.add_action(a)
        tv.add_top_bar(hb)

        self.stack = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE)
        self.stack.add_named(self.setup_page(), "setup")
        self.stack.add_named(self.chat_page(), "chat")
        tv.set_content(self.stack)
        self.toasts = Adw.ToastOverlay(child=tv)
        self.set_content(self.toasts)
        self.connect("close-request", self.on_close)
        self.new_btn.set_sensitive(False)
        GLib.timeout_add(500, self.poll)
        if E.unit_active():                         # an engine from an earlier window: reattach
            self.load_status.set_text("Reconnecting to the running engine...")
            self.loading = True
        else:
            self.loading = False

    # ---------- pages
    def setup_page(self):
        sp = Adw.StatusPage(icon_name=APP_ID, title="Alta Chat",
                            description="A small language model on the A311D's NPU.\nThe prompt runs on the NPU, "
                                        "the reply is written on the CPU from the NPU's own weight buffers.")
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14, halign=Gtk.Align.CENTER, width_request=380)
        grp = Adw.PreferencesGroup()
        self.model_row = Adw.ComboRow(title="Model", model=Gtk.StringList.new(list(E.MODELS)))
        self.model_row.set_subtitle("135M loads in seconds; 1.7B takes ~1.5 min and ~2.3 GB")
        self.back_row = Adw.ComboRow(title="Runs on", model=Gtk.StringList.new([b[1] for b in BACKENDS]))
        # context modes (2026-12-09): the chat slot's size; the bigger ones run the compressed k6v4 cache
        self.ctx_row = Adw.ComboRow(title="Context")
        self.model_row.connect("notify::selected", lambda *_: self.fill_ctx_row())
        grp.add(self.model_row)
        grp.add(self.ctx_row)
        grp.add(self.back_row)
        self.fill_ctx_row()
        box.append(grp)
        self.load_btn = Gtk.Button(label="Load model", css_classes=["suggested-action", "pill"],
                                   halign=Gtk.Align.CENTER)
        self.load_btn.connect("clicked", lambda *_: self.load())
        box.append(self.load_btn)
        self.progress = Gtk.ProgressBar(visible=False)
        box.append(self.progress)
        self.load_status = Gtk.Label(wrap=True, justify=Gtk.Justification.CENTER, css_classes=["stats"])
        box.append(self.load_status)
        sp.set_child(box)
        return sp

    def fill_ctx_row(self):
        model = list(E.MODELS)[self.model_row.get_selected()]
        self.ctx_modes = E.context_modes(model)
        names = ["%d tokens%s" % (c, (" (compressed cache%s)" % ("" if E.KVQ_NPU_PROVEN else ", CPU only for now"))
                                     if q else "") for c, q in self.ctx_modes]
        self.ctx_row.set_model(Gtk.StringList.new(names))
        last = self.prefs["context"].get(E.MODELS[model].get("label", model))
        self.ctx_row.set_selected(next((i for i, (c, _) in enumerate(self.ctx_modes) if c == last), 0))
        self.ctx_row.set_visible(len(self.ctx_modes) > 1)
        self.ctx_row.set_subtitle("More history in view; the compressed cache stores keys in 6 bits and values in "
                                  "4 (newest 128 tokens exact). Prompts late in a long chat take longer."
                                  if len(self.ctx_modes) > 1 else "")

    def chat_page(self):
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.scroll = Gtk.ScrolledWindow(vexpand=True, hscrollbar_policy=Gtk.PolicyType.NEVER)
        self.msgs = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.msgs.set_margin_top(10)
        self.msgs.set_margin_bottom(10)
        clamp = Adw.Clamp(maximum_size=820, child=self.msgs)
        self.scroll.set_child(clamp)
        outer.append(self.scroll)
        comp = Gtk.Box(spacing=8, css_classes=["composer"])
        comp.set_margin_start(12)
        comp.set_margin_end(12)
        comp.set_margin_bottom(6)
        self.entry = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR, hexpand=True, accepts_tab=False)
        self.entry.set_size_request(-1, 44)
        kc = Gtk.EventControllerKey()
        kc.connect("key-pressed", self.on_key)
        self.entry.add_controller(kc)
        es = Gtk.ScrolledWindow(child=self.entry, hexpand=True, max_content_height=160, propagate_natural_height=True,
                                hscrollbar_policy=Gtk.PolicyType.NEVER)
        self.attach_btn = Gtk.Button(icon_name="insert-image-symbolic", css_classes=["flat", "circular"],
                                     valign=Gtk.Align.END, tooltip_text="Attach a picture (or drop or paste one)")
        self.attach_btn.connect("clicked", lambda *_: self.pick_image())
        comp.append(self.attach_btn)
        comp.append(es)
        self.send_btn = Gtk.Button(icon_name="go-up-symbolic", css_classes=["suggested-action", "circular"],
                                   valign=Gtk.Align.END, tooltip_text="Send (Enter)")
        self.send_btn.connect("clicked", lambda *_: self.send_or_stop())
        comp.append(self.send_btn)
        self.image = None                            # (path, name) of the picture to send with the next message
        self.img_row = Gtk.Box(spacing=8, css_classes=["image-chip"], visible=False, halign=Gtk.Align.START)
        self.img_pic = Gtk.Picture()
        self.img_lab = Gtk.Label(xalign=0, ellipsize=Pango.EllipsizeMode.MIDDLE, max_width_chars=40)
        rm = Gtk.Button(icon_name="window-close-symbolic", css_classes=["flat", "circular"], valign=Gtk.Align.CENTER,
                        tooltip_text="Remove the picture")
        rm.connect("clicked", lambda *_: self.set_image(None))
        for w in (self.img_pic, self.img_lab, rm):
            self.img_row.append(w)
        col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        col.append(self.img_row)
        col.append(comp)
        self.composer = Adw.Clamp(maximum_size=820, child=col)
        outer.append(self.composer)
        drop = Gtk.DropTarget.new(Gdk.FileList, Gdk.DragAction.COPY)
        drop.connect("drop", self.on_drop)
        outer.add_controller(drop)
        self.stats = Gtk.Label(xalign=0.5, css_classes=["stats"])
        self.stats.set_margin_bottom(8)
        outer.append(self.stats)
        return outer

    def settings_popover(self):
        pop = Gtk.Popover()
        pop.connect("closed", lambda *_: self.save_prefs())
        g = Gtk.Grid(row_spacing=8, column_spacing=12)
        for m in ("set_margin_start", "set_margin_end", "set_margin_top", "set_margin_bottom"):
            getattr(g, m)(12)
        # Auto / Manual (2026-12-02): Auto picks the values below for each message (autotune.py); Manual uses them
        g.attach(Gtk.Label(label="Settings", xalign=0, css_classes=["heading"]), 0, 0, 1, 1)
        seg = Gtk.Box(css_classes=["linked"], halign=Gtk.Align.END)
        self.auto_btn = Gtk.ToggleButton(label="Auto", tooltip_text="Picked for each message from what it asks")
        self.man_btn = Gtk.ToggleButton(label="Manual", group=self.auto_btn, tooltip_text="Your values, used as set")
        seg.append(self.auto_btn)
        seg.append(self.man_btn)
        g.attach(seg, 1, 0, 1, 1)
        self.auto_hint = Gtk.Label(xalign=0, wrap=True, max_width_chars=44, css_classes=["autohint"])
        g.attach(self.auto_hint, 0, 1, 2, 1)
        self.spins = {}
        for i, (lab, key, lo, hi, st, dg) in enumerate(SPECS, 2):
            g.attach(Gtk.Label(label=lab, xalign=0), 0, i, 1, 1)
            sb = Gtk.SpinButton.new_with_range(lo, hi, st)
            sb.set_digits(dg)
            sb.set_value(self.settings[key])
            sb.connect("value-changed", self.on_spin, key, dg)
            g.attach(sb, 1, i, 1, 1)
            self.spins[key] = sb
        self.auto_btn.set_active(self.prefs["gen_mode"] == "auto")
        self.man_btn.set_active(self.prefs["gen_mode"] != "auto")
        self.auto_btn.connect("toggled", lambda b: self.set_gen_mode("auto" if b.get_active() else "manual"))
        self.show_mode()
        r = len(SPECS) + 2                         # the rows below start after the header, hint and spin buttons
        g.attach(Gtk.Label(label="Tools (files, web, read file)", xalign=0), 0, r, 1, 1)
        self.tools_sw = Gtk.Switch(active=self.agent_settings["tools"], halign=Gtk.Align.END)
        self.tools_sw.connect("notify::active", lambda w, _p: self.agent_settings.__setitem__("tools", w.get_active()))
        g.attach(self.tools_sw, 1, r, 1, 1)
        g.attach(Gtk.Label(label="Web search", xalign=0), 0, r + 1, 1, 1)
        webs = ["on", "ask", "off"]
        self.web_dd = Gtk.DropDown.new_from_strings(["On", "Ask first", "Off"])
        self.web_dd.set_selected(webs.index(self.agent_settings["web"]) if self.agent_settings["web"] in webs else 0)
        self.web_dd.connect("notify::selected", lambda w, _p: self.agent_settings.__setitem__("web",
                                                                                              webs[w.get_selected()]))
        g.attach(self.web_dd, 1, r + 1, 1, 1)
        lab = Gtk.Label(label="Check answers, ask when unclear", xalign=0)
        lab.set_tooltip_text("Checks each answer's facts against its sources (sure / not sure / not in the sources) "
                             "and asks you back when a question is unclear")
        g.attach(lab, 0, r + 2, 1, 1)
        self.check_sw = Gtk.Switch(active=self.agent_settings.get("check", "on") == "on", halign=Gtk.Align.END)
        self.check_sw.connect("notify::active", lambda w, _p: self.agent_settings.__setitem__(
            "check", "on" if w.get_active() else "off"))
        g.attach(self.check_sw, 1, r + 2, 1, 1)
        lab = Gtk.Label(label="Topic check (NPU probe)", xalign=0)
        lab.set_tooltip_text("A small net reads the 1.7B's own state: leaves out sources that are off the question, "
                             "stops a reply that drifts off it, and names sentences the sources don't back "
                             "(1.7B on the probe engine only)")
        g.attach(lab, 0, r + 3, 1, 1)
        self.probe_sw = Gtk.Switch(active=self.agent_settings.get("probe", "on") == "on", halign=Gtk.Align.END)
        self.probe_sw.connect("notify::active", lambda w, _p: self.agent_settings.__setitem__(
            "probe", "on" if w.get_active() else "off"))
        g.attach(self.probe_sw, 1, r + 3, 1, 1)
        g.attach(Gtk.Label(label="System prompt", xalign=0), 0, r + 4, 2, 1)
        self.sys_entry = Gtk.Entry(text=A.CHAT_SYSTEM, width_chars=40)
        self.sys_entry.set_tooltip_text("Takes effect with the next new chat")
        g.attach(self.sys_entry, 0, r + 5, 2, 1)
        pop.set_child(g)
        return pop

    def on_spin(self, w, key, dg):
        if self._sync or self.prefs["gen_mode"] == "auto":
            return
        self.settings[key] = w.get_value() if dg else int(w.get_value())

    def set_gen_mode(self, mode):
        if mode == self.prefs["gen_mode"]:
            return
        self.prefs["gen_mode"] = mode
        self.show_mode()
        self.save_prefs()

    def show_mode(self):
        """Auto: the spin buttons are greyed and show the last message's picks; Manual: the user's values"""
        auto = self.prefs["gen_mode"] == "auto"
        last = getattr(self, "last_auto", None)
        vals = (last[1] if last else None) if auto else self.settings
        self._sync = True
        for key, sb in self.spins.items():
            sb.set_sensitive(not auto)
            if vals and key in vals:
                sb.set_value(vals[key])
        self._sync = False
        if not auto:
            self.auto_hint.set_text("Manual: these values are used as set.")
        elif last:
            self.auto_hint.set_text("Auto: picked for each message. Last one: %s." % last[2])
        else:
            self.auto_hint.set_text("Auto: picked for each message from what it asks (notes, code, writing, chat). "
                                    "Long replies aren't cut short; runaway repeats are stopped.")

    def show_auto(self, kind, picked, why):
        self.last_auto = (kind, picked, why)
        if self.prefs["gen_mode"] == "auto":
            self.show_mode()
        return False

    def save_prefs(self):
        try:
            T.save_prefs(self.prefs)
        except OSError as e:
            self.toast("Could not save settings: %s" % e)
        return False

    # ---------- theme: light / dark / auto (time of day)
    def apply_theme(self):
        sm = Adw.StyleManager.get_default()
        want = Adw.ColorScheme.FORCE_DARK if T.is_dark(self.prefs) else Adw.ColorScheme.FORCE_LIGHT
        if sm.get_color_scheme() != want:
            sm.set_color_scheme(want)

    def theme_tick(self):
        if self.prefs["theme"] == "auto":
            self.apply_theme()
        return True

    def on_theme(self, action, value):
        action.set_state(value)
        self.prefs["theme"] = value.get_string()
        self.apply_theme()
        self.save_prefs()

    # ---------- engine lifecycle
    def load(self):
        self.model = list(E.MODELS)[self.model_row.get_selected()]
        self.backend = BACKENDS[self.back_row.get_selected()][0]
        ctx = self.ctx_modes[min(self.ctx_row.get_selected(), len(self.ctx_modes) - 1)][0]
        bad = E.preflight(self.backend, self.model, ctx)
        if bad:
            self.load_status.set_text("\n".join(bad))
            return
        warn = E.warnings(self.model, ctx)
        if warn and not getattr(self, "warned", False):
            self.warned = True                        # shown once; pressing Load again goes ahead
            self.load_status.set_text("\n".join(warn) + "\n\nPress Load model again to go ahead.")
            return
        self.warned = False
        self.prefs["context"][E.MODELS[self.model].get("label", self.model)] = ctx
        self.save_prefs()
        r = E.start(self.model, self.backend, ctx)
        if r.returncode:
            self.load_status.set_text("could not start the engine: " + (r.stderr or r.stdout).strip())
            return
        self.loading = True
        self.t_load = time.monotonic()
        self.load_btn.set_sensitive(False)
        self.progress.set_visible(True)
        self.progress.set_fraction(0)
        self.load_status.set_text("Starting the engine...")

    def poll(self):
        if self.loading:
            st = E.status()
            w = st.split()
            if w and w[0] == "loading":
                l, n, ms, avail = int(w[1]), int(w[2]), float(w[3]), w[4]
                self.progress.set_fraction(l / max(n, 1))
                self.load_status.set_text("Loading and compiling layer %d of %d for the NPU  (%.0f s, %s MB free)"
                                          % (l, n, ms / 1e3, avail) if self.backend != "cpu" else
                                          "Loading layer %d of %d  (%.0f s)" % (l, n, ms / 1e3))
            elif w and w[0] == "ready":
                self.connect_engine()
            elif w and w[0] == "error":
                self.load_failed(st)
            elif not E.unit_active() and getattr(self, "t_load", 0) and time.monotonic() - self.t_load > 3:
                self.load_failed("the engine stopped while loading")
            elif not E.unit_active() and not getattr(self, "t_load", 0):
                self.loading = False
                self.load_status.set_text("")
        elif self.client and not self.busy and not E.unit_active():
            self.client = None
            self.go_setup("The engine has stopped.\n" + E.journal_tail(4))
        return True

    def load_failed(self, why):
        self.loading = False
        self.load_btn.set_sensitive(True)
        self.progress.set_visible(False)
        self.load_status.set_text("%s\n\n%s" % (why, E.journal_tail(8)))

    def connect_engine(self):
        try:
            self.client = E.Client()
        except OSError:
            return                                   # socket not accepting yet: next poll
        self.loading = False
        info = self.client.info
        if not self.model:                           # reattached: find the model from the packs path
            self.model = next((k for k, m in E.MODELS.items() if m["packs"] == info["packs"]), list(E.MODELS)[0])
            self.backend = "cpu" if info["backend"].startswith("cpu") else "npu"
        self.agent = A.Agent(A.JbBackend(self.client), E.MODELS[self.model]["tok"], self.agent_settings,
                             planner=E.MODELS[self.model].get("route", "model"))
        self.agent.logical_ctx = E.MODELS[self.model].get("logical_ctx", self.agent.be.ctx(0))
        self.agent.cancelled = lambda: self.stop_flag
        self.agent.ask_web = self.ask_web
        label = E.MODELS[self.model].get("label", self.model)
        self.tuner = T.Tuner(label, self.prefs["autotune"].setdefault(label, {}),
                             on_change=lambda: GLib.idle_add(self.save_prefs))
        where = "NPU + CPU" if self.backend == "npu" else "CPU"
        context = "%d-token window" % info["ctx"] + (" (compressed)" if info.get("kvq") else "")
        if self.agent.logical_ctx > info["ctx"]:
            context += " · %d with compaction" % self.agent.logical_ctx
        self.title.set_subtitle("%s · %s · %s" % (self.model, where, context))
        self.progress.set_visible(False)
        self.load_btn.set_sensitive(True)
        self.new_btn.set_sensitive(True)
        self.model_btn.set_visible(False)
        self.composer.set_visible(True)
        if not self.chat_id or not self.open_chat(self.chat_id):
            self.new_chat()
        self.entry.grab_focus()

    def go_setup(self, msg=""):
        self.show_model_setup()
        self.title.set_subtitle("no model loaded")
        self.load_btn.set_sensitive(True)
        self.progress.set_visible(False)
        self.load_status.set_text(msg)

    def show_model_setup(self, *_):
        self.stack.set_visible_child_name("setup")
        self.new_btn.set_sensitive(False)
        self.model_btn.set_visible(False)

    def unload(self):
        if self.busy:
            self.toast("Stop the reply first")
            return
        if self.client:
            self.client.quit()
            self.client = None
        elif E.unit_active():
            subprocess_stop()
        self.go_setup("Model unloaded.")

    # ---------- chat
    def new_chat(self):
        if self.busy:
            return
        self.chat_id = None
        self.clear_chat()
        if not self.client:
            self.model_btn.set_visible(False)
            self.new_btn.set_sensitive(False)
            self.stack.set_visible_child_name("setup")
            return
        self.agent.reset()
        self.agent.system = self.sys_entry.get_text().strip() or A.CHAT_SYSTEM
        self.add_bubble("note", "New chat with %s. Enter sends, Shift+Enter adds a line. Tools: %s, web search: %s, "
                                "settings: %s. Use /file filename.ext to generate a text file." % (self.model, "on" if self.agent_settings["tools"] else "off",
                                                   self.agent_settings["web"], self.prefs["gen_mode"]))
        self.stack.set_visible_child_name("chat")
        self.entry.grab_focus()

    def clear_chat(self):
        while child := self.msgs.get_first_child():
            self.msgs.remove(child)
        self.stats.set_text("")
        self.entry.get_buffer().set_text("")

    def refresh_history(self, popover, _prop):
        if not popover.get_visible():
            return
        rows = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        entries = memory.chat_history()
        if not entries:
            rows.append(Gtk.Label(label="No saved conversations"))
        for updated, chat_id, title in entries:
            row = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            row.append(Gtk.Label(label=title or "Untitled chat", xalign=0, max_width_chars=42,
                                 ellipsize=Pango.EllipsizeMode.END))
            row.append(Gtk.Label(label=time.strftime("%b %d, %Y · %H:%M", time.localtime(updated)),
                                 xalign=0, css_classes=["stats"]))
            button = Gtk.Button(child=row, css_classes=["flat"], tooltip_text=title)
            button.connect("clicked", self.select_chat, chat_id)
            rows.append(button)
        popover.set_child(Gtk.ScrolledWindow(child=rows, min_content_width=280, max_content_height=440,
                                            propagate_natural_height=True,
                                            hscrollbar_policy=Gtk.PolicyType.NEVER))

    def select_chat(self, _button, chat_id):
        self.history_popover.popdown()
        if chat_id != self.chat_id or self.stack.get_visible_child_name() != "chat":
            self.open_chat(chat_id)

    def open_chat(self, chat_id):
        if self.busy:
            return False
        try:
            chat = memory.load_chat(chat_id)
            if self.client:
                self.agent.system = self.sys_entry.get_text().strip() or A.CHAT_SYSTEM
                self.agent.resume(chat)
        except (OSError, ValueError) as error:
            self.toast(f"Could not open conversation: {error}")
            return False
        self.chat_id = chat_id
        self.clear_chat()
        for turn in chat["turns"]:
            user = self.add_bubble("user", turn.get("display_user") or turn["user"])
            bot = self.add_bubble("bot")
            reply, note = turn["reply"], turn.get("note")
            bot.set_markdown((reply + "\n\n" + note if note else reply) or "(no reply)")
            pack = turn.get("pack_source")
            bot.set_sources(([pack] if pack else []) + turn.get("sources", []))
            bot.meta.set_text(CERT_LABEL.get(turn.get("certainty"), ""))
            if turn.get("image"):
                user.add_picture(turn["image"].get("path", ""))
            attachment = turn.get("attachment")
            if attachment:
                content = file_contents(attachment["raw"])
                if content is not None:
                    bot.add_file(attachment["name"], content)
        self.new_btn.set_sensitive(True)
        self.model_btn.set_visible(not self.client)
        self.composer.set_visible(bool(self.client))
        self.stack.set_visible_child_name("chat")
        if self.client:
            self.entry.grab_focus()
        GLib.idle_add(self.scroll_end)
        return True

    def add_bubble(self, kind, text=""):
        b = Bubble(kind, text, save=self.save_file if kind == "bot" else None)
        self.msgs.append(b)
        GLib.idle_add(self.scroll_end)
        return b

    def scroll_end(self):
        adj = self.scroll.get_vadjustment()
        adj.set_value(adj.get_upper())
        return False

    def on_key(self, ctl, keyval, code, state):
        if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter) and not state & Gdk.ModifierType.SHIFT_MASK:
            self.send_or_stop()
            return True
        if keyval in (Gdk.KEY_v, Gdk.KEY_V) and state & Gdk.ModifierType.CONTROL_MASK and self.paste_image():
            return True
        return False

    # ---- pictures (vision.py, 2026-12-25): attach, drop or paste one; it goes with the next message
    def set_image(self, path, name=None):
        if path:
            tex = thumbnail(path, 48, 48)
            if not tex:
                self.toast("Not a picture: %s" % os.path.basename(path))
                return
            self.image = (path, name or os.path.basename(path))
            self.img_pic.set_paintable(tex)
            self.img_lab.set_text(self.image[1])
        else:
            self.image = None
        self.img_row.set_visible(bool(self.image))
        self.entry.grab_focus()

    def pick_image(self):
        dialog = Gtk.FileDialog(title="Attach a picture")
        flt = Gtk.FileFilter(name="Pictures")
        flt.add_pixbuf_formats()
        store = Gio.ListStore.new(Gtk.FileFilter)
        store.append(flt)
        dialog.set_filters(store)

        def chosen(dialog, result):
            try:
                file = dialog.open_finish(result)
            except GLib.Error:
                return
            if file and file.get_path():
                self.set_image(file.get_path())
        dialog.open(self, None, chosen)

    def on_drop(self, _target, value, _x, _y):
        files = [f.get_path() for f in value.get_files() if f.get_path()]
        if not files:
            return False
        self.set_image(files[0])
        return True

    def paste_image(self):
        """Ctrl+V with a picture (or a copied picture file) on the clipboard; text pastes as before"""
        cb = self.entry.get_clipboard()
        formats = cb.get_formats()
        if formats.contain_gtype(Gdk.FileList):
            def got_files(cb, result):
                try:
                    files = [f.get_path() for f in cb.read_value_finish(result).get_files() if f.get_path()]
                except GLib.Error:
                    return
                pics = [f for f in files if thumbnail(f, 8, 8)]
                if pics:
                    self.set_image(pics[0])
                else:                                # not a picture: paste the path, as before
                    self.entry.get_buffer().insert_at_cursor(" ".join(files))
            cb.read_value_async(Gdk.FileList, GLib.PRIORITY_DEFAULT, None, got_files)
            return True
        if any(GObject.type_is_a(t, Gdk.Texture) for t in formats.get_gtypes() or []) or \
                any(m.startswith("image/") for m in formats.get_mime_types() or []):   # GdkMemoryTexture, image/png
            def got_texture(cb, result):
                try:
                    tex = cb.read_texture_finish(result)
                    os.makedirs(PASTE_DIR, mode=0o700, exist_ok=True)
                    path = os.path.join(PASTE_DIR, time.strftime("pasted-%Y%m%d-%H%M%S.png"))
                    tex.save_to_png(path)
                except GLib.Error as error:
                    self.toast("Could not paste the picture: %s" % error.message)
                    return
                self.set_image(path, "pasted picture")
            cb.read_texture_async(None, got_texture)
            return True
        return False

    def look_at(self, image, emit, info):
        """worker thread: vision.py on the picture -> the agent's image dict, or None (info["err"])"""
        path, name = image
        try:                                         # a copy beside the chat history, so its link keeps working
            os.makedirs(PICTURES, mode=0o700, exist_ok=True)
            keep = os.path.join(PICTURES, time.strftime("%Y%m%d-%H%M%S-") + os.path.basename(path))
            shutil.copy2(path, keep)
        except OSError:
            keep = path
        emit("tool", "look", name)
        try:
            res = VI.look(keep)
        except Exception as e:  # noqa: BLE001
            info["err"], info["err_plain"] = "Could not look at the picture: %s" % e, True
            return None
        emit("tool_done", "look", 0, "%s on the %s (%.0f ms): %s%s" % (
            res["name"], res["backend"].upper(), res["ms"], ", ".join(VI.labels(res)),
            "; " + res["note"] if res.get("note") else ""))
        return dict(name=name, path=keep, text=VI.note(res, name), labels=VI.labels(res))

    def send_or_stop(self):
        if self.busy:
            self.stop_flag = True
            try:
                self.client.stop()
            except OSError:
                pass
            return
        buf = self.entry.get_buffer()
        text = buf.get_text(buf.get_start_iter(), buf.get_end_iter(), False).strip()
        image = self.image
        if image and not text:
            text = "What is in this picture?"
        if not text or not self.client:
            return
        try:
            filename, prompt = file_request(text)
        except ValueError as error:
            self.toast(str(error))
            return
        buf.set_text("")
        user = self.add_bubble("user", text)
        if image:
            user.add_picture(image[0])
            self.set_image(None)
        bot = self.add_bubble("bot", "…")
        self.busy = True
        self.history_btn.set_sensitive(False)
        self.stop_flag = False
        self.send_btn.set_icon_name("media-playback-stop-symbolic")
        self.send_btn.set_tooltip_text("Stop")
        threading.Thread(target=self.worker, args=(prompt, bot, filename, text, image), daemon=True).start()

    def worker(self, text, bot, filename, display_user, image=None):
        info, steps = {}, {}
        s = self.settings
        seed = int(time.time() * 1000) & 0x7FFFFFFF
        if self.prefs["gen_mode"] == "auto":         # the agent asks the tuner once it knows what the turn is
            ga = dict(seed=seed)
            self.agent.tuner = self.tuner
            self.agent.max_new = AUTO_ROOM
        else:
            ga = dict(temp=s["temp"], top_k=int(s["top_k"]), top_p=s["top_p"], rep_pen=s["rep_pen"],
                      max_new=int(s["max_new"]), seed=seed)
            self.agent.tuner = None
            self.agent.max_new = int(s["max_new"])

        def emit(kind, *a):
            if kind == "token":
                GLib.idle_add(self.update_bot, bot, a[0])
            elif kind == "status":
                GLib.idle_add(self.stats.set_text, a[0])
            elif kind == "tool" and a[0] == "probe":  # the topic probe left sources out (2026-12-03): a plain line
                GLib.idle_add(self.add_step, bot, a[0], a[1], steps)
            elif kind == "tool":
                what = {"search_files": "Searching your files for", "web_search": "Searching the web for",
                        "read_file": "Reading", "recall": "Looking back:",
                        "look": "Looking at the picture"}.get(a[0], a[0])
                GLib.idle_add(self.add_step, bot, a[0], "%s \u201c%s\u201d\u2026" % (what, a[1][:80]), steps)
            elif kind == "tool_done":
                GLib.idle_add(self.finish_step, a[0], a[1], a[2], steps)
            elif kind == "plan":
                if not a[0]:
                    GLib.idle_add(self.stats.set_text, "No tools needed (%.1f s) \u00b7 writing..." % a[2])
            elif kind == "sources":
                GLib.idle_add(bot.set_sources, a[0])
            elif kind == "prefill":
                info["prefill"] = a
                GLib.idle_add(self.stats.set_text, "prompt: %d new tokens in %.2f s (%s) \u00b7 writing..." %
                              (a[2], a[0] / 1e3, a[1]))
            elif kind == "end":
                info["end"] = a[0].get("end")
                info["loop_cut"] = a[0].get("loop_cut")
                info["drift_cut"] = a[0].get("drift_cut")  # the topic probe stopped it (2026-12-03)
                info["n"] = a[1]
            elif kind == "certainty":
                info["certainty"] = a[0]
            elif kind == "autotune":
                info["auto"] = a[0]
                GLib.idle_add(self.show_auto, *a)
            elif kind == "compaction":
                info["compacted"] = a[0].original_tokens
            elif kind == "file_content":
                info["file_content"] = a[0]
            elif kind == "error":
                info["err"] = a[0]
            elif kind == "history_error":
                info["history_error"] = True
        img = None
        if image:
            img = self.look_at(image, emit, info)
            if img is None:
                GLib.idle_add(self.finish, bot, "", info, filename)
                return
        before = len(self.agent.turns)
        try:
            reply = self.agent.turn(text, emit, ga, filename=filename, format_code=bool(T.CODE.search(text)),
                                    display_user=display_user, image=img)
        except Exception as e:  # noqa: BLE001
            reply, info["err"] = "", str(e)
        if len(self.agent.turns) > before:
            if info.get("err") or self.agent.turns[-1]["reply_ids"] is None:
                self.agent.turns.pop()
            elif not info.get("history_error"):
                info["chat_id"] = self.agent.memory.id
        GLib.idle_add(self.finish, bot, reply, info, filename)

    def add_step(self, bot, name, text, steps):
        lab = Gtk.Label(label=text, xalign=0, wrap=True, css_classes=["step"])
        lab.set_margin_start(18)
        # steps go between the question and the reply bubble, in order
        self.msgs.insert_child_after(lab, steps.get("_last") or bot.get_prev_sibling())
        steps[name] = steps["_last"] = lab
        self.scroll_end()
        return False

    def finish_step(self, name, n, note, steps):
        lab = steps.get(name)
        if lab:
            lab.set_text(lab.get_text().rstrip("\u2026") + "  \u2192 %s" % (
                ("%d result%s, %s" % (n, "" if n == 1 else "s", note)) if n else note))
        return False

    def update_bot(self, bot, text):
        bot.set_text(text or "…")
        self.scroll_end()
        return False

    def finish(self, bot, reply, info, filename):
        self.busy = False
        self.history_btn.set_sensitive(True)
        self.chat_id = info.get("chat_id", self.chat_id)
        if info.get("history_error"):
            self.toast("Could not save this conversation to history.")
        self.send_btn.set_icon_name("go-up-symbolic")
        self.send_btn.set_tooltip_text("Send (Enter)")
        bot.set_markdown(reply or "(no reply)")
        if info.get("err"):
            self.toast(info["err"] if info.get("err_plain") else "Engine: " + info["err"])
            if "context full" in info["err"]:
                self.add_bubble("note", "The conversation fills the context. Start a new chat (+).")
            return False
        p, e = info.get("prefill"), info.get("end")
        if filename:
            complete = e and e[1] == "stop" and not (info.get("loop_cut") or info.get("drift_cut"))
            content = file_contents(info.get("file_content", "")) if complete else None
            if content is None:
                self.toast("No complete file was generated.")
            else:
                bot.add_file(filename, content)
        GLib.idle_add(self.scroll_end)
        if e:
            why = {"stop": "", "length": " · hit the length limit", "user": " · stopped",
                   "context": " · context full"}.get(e[1], "")
            if info.get("loop_cut"):
                why = " · stopped a repeat loop"
            if info.get("drift_cut"):
                why = " · stopped: it drifted off the question"
            if info.get("auto"):
                why += " · auto: " + T.LABEL.get(info["auto"], info["auto"])
            cert = info.get("certainty")
            if cert:                                  # certainty.py (2026-12-03): how sure, checked against the sources
                why += " · " + CERT_LABEL.get(cert["level"], cert["level"])
                bot.meta.set_tooltip_text(cert.get("why"))
            tps = 1e3 / e[3] if e[3] > 0 else 0
            bot.meta.set_text(("%d tokens · %.1f tok/s%s" % (e[2], tps, why)) if e[2] else why.lstrip(" ·"))
            path = p[1] if p else "?"
            path = "NPU" if path.startswith("npu-chunk") else "CPU" if path == "decode" else path
            self.stats.set_text("prompt: %d new tokens in %.2f s on the %s · reply: %.1f tok/s · context %d / %d%s"
                                % (p[2] if p else 0, (p[0] if p else 0) / 1e3, path, tps, info.get("n", 0),
                                   self.agent.be.ctx(0), " (compacted from %d)" % info["compacted"]
                                   if info.get("compacted") else ""))
        return False

    def save_file(self, filename, content):
        dialog = Gtk.FileDialog(title="Save generated file", initial_name=filename)
        data = GLib.Bytes.new(content.encode("utf-8"))

        def saved(file, result):
            try:
                file.replace_contents_finish(result)
            except GLib.Error as error:
                self.toast(f"Could not save file: {error.message}")
            else:
                self.toast(f"Saved {file.get_basename()}")

        def chosen(dialog, result):
            try:
                file = dialog.save_finish(result)
            except GLib.Error as error:
                if not error.matches(Gtk.DialogError.quark(), Gtk.DialogError.DISMISSED):
                    self.toast(f"Could not choose a file: {error.message}")
                return
            file.replace_contents_bytes_async(data, None, False, Gio.FileCreateFlags.NONE, None, saved)

        dialog.save(self, None, chosen)

    def ask_web(self, query):
        """settings web = ask: a yes / no dialog from the worker thread"""
        ev, ans = threading.Event(), {}

        def show():
            d = Adw.MessageDialog(transient_for=self, heading="Search the web?",
                                  body="Alta Chat wants to send this query to the web search:\n\n\u201c%s\u201d" % query)
            d.add_response("no", "Don't search")
            d.add_response("yes", "Search")
            d.set_response_appearance("yes", Adw.ResponseAppearance.SUGGESTED)

            def resp(_d, r):
                ans["ok"] = r == "yes"
                ev.set()
            d.connect("response", resp)
            d.present()
            return False
        GLib.idle_add(show)
        ev.wait(300)
        return ans.get("ok", False)

    # ---------- misc
    def toast(self, t):
        self.toasts.add_toast(Adw.Toast(title=t, timeout=4))

    def show_log(self):
        d = Adw.MessageDialog(transient_for=self, heading="Engine log", body=E.journal_tail(25) or "(empty)")
        d.add_response("ok", "Close")
        d.present()

    def about(self):
        Adw.AboutWindow(transient_for=self, application_name="Alta Chat", application_icon=APP_ID,
                        version="0.1 (2026-11-24)", developer_name="Jordan",
                        comments="SmolLM2 on the Amlogic A311D: 8-bit prompt processing on the NPU (etnaviv), "
                                 "replies on the CPU from the NPU's weight buffers.",
                        website="https://github.com/Turbo-LAG-GUY/alta-npu").present()

    def on_close(self, *_):
        if not E.unit_active():
            return False
        d = Adw.MessageDialog(transient_for=self, heading="Unload the model?",
                              body="Keeping it loaded makes the next start instant, but it holds memory "
                                   "(and, in NPU mode, the NPU) until you unload it.")
        d.add_response("keep", "Keep loaded")
        d.add_response("unload", "Unload")
        d.set_response_appearance("unload", Adw.ResponseAppearance.SUGGESTED)
        d.set_default_response("unload")

        def resp(_d, r):
            if r == "unload":
                if self.busy and self.client:
                    self.client.stop()
                if self.client:
                    self.client.quit()
                else:
                    subprocess_stop()
            elif self.client:
                self.client.s.close()
            self.get_application().quit()
        d.connect("response", resp)
        d.present()
        return True


def subprocess_stop():
    """no connection: ask the engine to quit over a fresh one, else stop the unit"""
    try:
        E.Client().quit()
    except Exception:  # noqa: BLE001
        import subprocess
        subprocess.run(["systemctl", "--user", "stop", E.UNIT], capture_output=True)


class App(Adw.Application):
    def __init__(self):
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)

    def do_activate(self):
        w = self.props.active_window
        if not w:
            prov = Gtk.CssProvider()
            prov.load_from_data(CSS)
            Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), prov,
                                                      Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
            icons = Gtk.IconTheme.get_for_display(Gdk.Display.get_default())
            icons.add_search_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons"))
            w = Window(self)
        w.present()


if __name__ == "__main__":
    sys.exit(App().run(sys.argv))
