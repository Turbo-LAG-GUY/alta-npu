#!/usr/bin/env python3
"""Alta Chat picture input, without a screen or an engine (2026-12-25): runs the real window on a private Broadway
display and drives attach / reject / remove / drop / paste / look / the bubble thumbnail. Usage:
  gtk4-broadwayd :7 &  GDK_BACKEND=broadway BROADWAY_DISPLAY=:7 python3 vision/ui_smoke.py
No engine is started (the window only starts one on Load); pictures go to a temp folder, not alta-chat-data."""
import os
import shutil
import sys
import tempfile
import threading

sys.path.insert(0, os.path.expanduser("~/alta-npu/chat"))
import gi  # noqa: E402

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # noqa: E402
import alta_chat as C  # noqa: E402

PHOTO = os.path.expanduser("~/Documents/AI_Projects/npu-demo/models/grace_hopper.bmp")
TMP = tempfile.mkdtemp(prefix="alta-ui-smoke-")
C.PICTURES, C.PASTE_DIR = os.path.join(TMP, "pictures"), os.path.join(TMP, "paste")
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def steps(w):
    w.set_image(PHOTO)
    check("attach", w.image == (PHOTO, "grace_hopper.bmp") and w.img_row.get_visible() and
          w.img_pic.get_paintable() is not None)
    w.set_image("/etc/hostname")
    check("not-a-picture refused", w.image == (PHOTO, "grace_hopper.bmp"))
    w.set_image(None)
    check("remove", w.image is None and not w.img_row.get_visible())
    files = Gdk.FileList.new_from_list([Gio.File.new_for_path(PHOTO)])
    check("drop", w.on_drop(None, files, 0, 0) and w.image and w.image[0] == PHOTO)
    w.set_image(None)
    b = C.Bubble("user", "What is in this picture?")
    b.add_picture(PHOTO)
    check("bubble thumbnail", isinstance(b.body.get_first_child(), Gtk.Picture))
    cb = w.entry.get_clipboard()
    cb.set_content(Gdk.ContentProvider.new_for_value(Gdk.Texture.new_from_filename(PHOTO)))

    def after_paste():
        ok = w.image is not None and w.image[1] == "pasted picture" and os.path.exists(w.image[0])
        check("paste", ok, w.image[0] if w.image else "")
        w.set_image(None)
        out, ev, info = {}, [], {}

        def look():
            out["img"] = w.look_at((PHOTO, "grace_hopper.bmp"), lambda *a: ev.append(a), info)
            GLib.idle_add(after_look)

        def after_look():
            img = out["img"]
            check("look", img is not None and "Its top guesses" in img["text"] and os.path.exists(img["path"]) and
                  img["path"].startswith(C.PICTURES), img and img["text"][:110])
            check("look steps", [e[0] for e in ev] == ["tool", "tool_done"] and ev[0][1] == "look",
                  ev[-1][3] if ev else info)
            w.get_application().quit()
            return False
        threading.Thread(target=look, daemon=True).start()
        return False
    w.paste_image()
    GLib.timeout_add(1500, after_paste)
    return False


class Smoke(Adw.Application):
    def __init__(self):
        super().__init__(application_id="io.github.turbolagguy.AltaChatSmoke", flags=Gio.ApplicationFlags.NON_UNIQUE)

    def do_activate(self):
        w = C.Window(self)
        w.present()
        GLib.timeout_add(300, self.guarded, steps, w)
        GLib.timeout_add_seconds(90, self.guarded, lambda w: check("finished in time", False), w)

    def guarded(self, f, w):
        try:
            return f(w)
        except Exception as e:  # noqa: BLE001
            check("no exception", False, repr(e))
            self.quit()
            return False


Smoke().run([])
shutil.rmtree(TMP, ignore_errors=True)
print("ALL PASS" if results and all(results) else "FAILED (%d of %d)" % (results.count(False), len(results)))
sys.exit(0 if results and all(results) else 1)
