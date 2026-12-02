#!/usr/bin/env python3
"""cag.py (2026-11-29): cache-augmented answers for Alta Chat.

- Topic packs: a few fixed notes ("the Alta board", "the NPU freeze and its fix", "Alta Chat"), built from this
  repo's own write-ups and cut to a token budget. A question that clearly matches one (bge-small meaning, strict
  threshold + lead) is answered from that pack alone: no planner, no search. The pack sits in the system message, so
  the prompt starts with the same tokens every time.
- PrefixCache: those fixed prefixes (a pack's system message, the planner's tool list) are computed once by the engine,
  saved with SAVE into engine.KVDIR (SD card) and swapped back in with LOAD when the slot holds something else. Exact:
  the engine reuses only rows whose token ids match (jb_prefill 18d24e48, --kv-dir). An LRU size cap keeps the folder
  small.
Only when a pack is asked about does it enter the context: the 1.7B weaves any text it can see into unrelated answers
(2026-11-28 policy test), so packs are never always-on.
"""
import hashlib
import os
import re
import struct
import time

import kb

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KVDIR = os.path.expanduser("~/Documents/AI_Projects/alta-chat-data/kvcache")   # = engine.KVDIR (SD card, private)
PACK_MIN, PACK_LEAD = 0.62, 0.04            # calibrated 2026-11-29 (see AGENT-PLAN.md): strict, a miss falls back to RAG
STICKY_MIN = 0.56                            # the last turn's pack again ("What evidence shows the fix works?" 0.574)
MIN_PREFIX = 64                              # shorter prefixes are cheaper to recompute than to load
CAP_BYTES = 4 << 30                          # the kvcache folder's size cap (LRU by use)

PACKS = [
    dict(id="board", title="the Alta board",
         desc="The Alta board's hardware and software: the Amlogic A311D SoC, its Cortex-A73 and Cortex-A53 CPU cores "
              "and clock speeds, the Mali-G52 GPU, the RAM, the NPU (VIPNano-QI, GC8000), the OS, kernel and the NPU "
              "inference stack (etnaviv, Mesa Teflon, LiteRT).",
         parts=[("README.md", "## Hardware and software", 1.0)],
         # what the text covers under other names (Pack.missing): "4x Cortex-A73", "4 GB LPDDR4", "2.2 GHz"
         also="cpu cpus core processor processors ram memory soc chip hardware specs specification clock speed"),
    dict(id="npu-freeze", title="the NPU freeze and its fix",
         desc="Why the board froze at a program's first NPU job: the NPU powered off when idle and back on with no "
              "reset; Amlogic's driver keeps it powered; the keep-powered + reset fix, its results and evidence.",
         parts=[("README.md", "# Alta NPU", 0.74), ("README.md", "## What went wrong", 0.26)],
         also="hang hung lockup lock crash froze freezing problem issue reason solve solved"),
    dict(id="alta-chat", title="Alta Chat",
         desc="Alta Chat, the chat app on this board: NPU mode and CPU mode, the jb_prefill engine, context reuse and "
              "cache slots, the agent's tools and routing, compaction, and its memory needs and settings.",
         parts=[("chat/README.md", "# Alta Chat", 0.55), ("chat/README.md", "## Memory (1.7B)", 0.45)],
         also="app application model models llm ram"),
]


def section(text, heading):
    """the lines under a markdown heading, up to the next heading of the same or a higher level (a top-level "# "
    heading: its introduction only, up to the next heading of any level)"""
    lines = text.split("\n")
    lvl = len(heading) - len(heading.lstrip("#"))
    lvl = 6 if lvl == 1 else lvl
    out, on = [], False
    for ln in lines:
        m = re.match(r"^(#+)\s", ln)
        if on and m and len(m.group(1)) <= lvl:
            break
        if on and m and len(m.group(1)) > lvl:       # a sub-heading: keep its text as a line
            out.append(ln.lstrip("#").strip() + ":")
            continue
        if on:
            out.append(ln)
        elif ln.strip() == heading:
            on = True
    return "\n".join(out)


def plain(md):
    """markdown -> compact plain text: links -> their text, table rows -> 'a: b', no emphasis or code marks"""
    out = []
    for ln in md.split("\n"):
        s = ln.strip()
        if re.match(r"^\|?\s*:?-{3,}", s) or s in ("| | |", "|---|---|"):
            continue
        s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
        s = s.replace("**", "").replace("`", "")
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            cells = [c for c in cells if c]
            if not cells:
                continue
            s = cells[0] + ": " + "; ".join(cells[1:]) if len(cells) > 1 else cells[0]
        s = re.sub(r"^[-*]\s+", "- ", s)
        if not s:
            continue
        # a hard-wrapped line continues the paragraph or list item above it
        if out and not re.match(r"^(- |\d+\. |\S[^:]{0,40}: )", s) and not out[-1].endswith(":") and \
                not ln.startswith(("|", "#")):
            out[-1] += " " + s
        else:
            out.append(s)
    return "\n".join(out)


def cut(text, ntok, budget):
    """the text's start up to `budget` tokens, ending at a line or sentence end"""
    if ntok(text) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:                                   # the longest char prefix within budget
        mid = (lo + hi + 1) // 2
        if ntok(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    t = text[:lo]
    end = max(t.rfind("\n"), t.rfind(". "))
    return (t[:end + 1] if end > len(t) // 2 else t).rstrip()


# question words that say nothing about what is asked (on top of kb.STOP): they never decide whether a pack covers it
GENERIC = set("what's whats explain describe mean means meant work works worked working use uses used using need needs "
              "needed run runs ran running have has had get gets got make makes made know thing things way ways kind "
              "sort type again also just really actually exactly much many more most did done doing does like lot "
              "happen happens happened something anything everything stuff shows showed shown version versions big "
              "fast size".split())


def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


class Pack:
    def __init__(self, spec, ntok, budget):
        self.id, self.title, self.desc = spec["id"], spec["title"], spec["desc"]
        texts, self.files = [], []
        for rel, head, share in spec["parts"]:      # each part gets its share of the budget
            p = os.path.join(KIT, rel)
            try:
                body = section(open(p, encoding="utf-8").read(), head)
            except OSError:
                continue
            if body.strip():
                texts.append(cut(plain(body), ntok, int(budget * share)))
                self.files.append(p)
        self.text = cut("\n".join(texts), ntok, budget)
        self.tokens = ntok(self.text)
        low = (self.title + "\n" + self.text + "\n" + spec.get("also", "")).lower()
        self._low = low
        self._stems = {_stem(w) for w in re.findall(r"[a-z0-9]+", low)}

    def missing(self, question, names_only=False):
        """the question's words this pack's text never uses (2026-12-02, Jordan: fix 1 of the PC A/B): names (an _ or
        a digit, inner capitals, a capital past the first word: GOMP_SPINCOUNT, A73, CPU, Alta) must appear as they
        are; other content words (not kb.STOP / GENERIC) by stem ("freezing" = "freeze"). A pack matched the question
        by topic as a whole: "What does GOMP_SPINCOUNT do in Alta Chat?" 0.74 and "Which CPU cores does the Alta Chat
        engine run on?" 0.80 took the Alta Chat pack, which holds neither answer, so file search never ran and every
        A/B arm made one up. names_only: follow-ups ("What clock speed do they run at?" leans on the last turn)"""
        out = []
        for i, raw in enumerate(re.findall(r"[A-Za-z0-9][A-Za-z0-9_.+'-]*", question)):
            raw = re.sub(r"('s|')$", "", raw.rstrip(".-+'"))
            if len(raw) < 2:
                continue
            w = raw.lower()
            name = bool(re.search(r"[_0-9]", raw)) or any(c.isupper() for c in raw[1:]) or \
                (raw[0].isupper() and i > 0)
            if name:
                if w not in kb.STOP and w not in GENERIC and w not in self._low:
                    out.append(raw)
                continue
            if names_only or len(w) < 3 or w in kb.STOP or w in GENERIC:
                continue
            s = _stem(w)
            if s not in self._stems and not any(p.startswith(s) or (len(p) >= 4 and s.startswith(p))
                                                for p in self._stems):
                out.append(raw)
        return out

    def system(self, base):
        return "%s\n\nNotes on %s (use them when they answer the question):\n%s" % (base, self.title, self.text)

    def source(self):
        return dict(kind="pack", title="topic notes: %s (%s)" % (self.title, ", ".join(
            os.path.relpath(f, KIT) for f in dict.fromkeys(self.files))), ref=self.files[0] if self.files else KIT,
            text=self.text)


class Packs:
    def __init__(self, ntok, budget, specs=PACKS):
        self.ntok, self.budget, self.specs = ntok, budget, specs
        self.packs, self.vecs, self.error = None, None, None

    def load(self):
        if self.packs is None:
            self.packs = [p for p in (Pack(s, self.ntok, self.budget) for s in self.specs) if p.text]
        return self.packs

    def get(self, pid):
        return next((p for p in self.load() if p.id == pid), None)

    def scores(self, question):
        packs = self.load()
        if not packs:
            return []
        if self.vecs is None:
            self.vecs = kb.embed(["%s. %s\n%s" % (p.title, p.desc, p.text) for p in packs])
        q = kb.embed([question], query=True)[0]
        return sorted(((float(v @ q), p) for v, p in zip(self.vecs, packs)), key=lambda x: -x[0])

    def match(self, question, min_sim=PACK_MIN, lead=PACK_LEAD, prefer=None):
        """(pack, score) when one pack clearly covers the question, else (None, best score); prefer = the last turn's
        pack id: it wins at STICKY_MIN"""
        sc = None
        for _ in range(2):                           # one retry: the embedder may be (re)starting
            try:
                sc = self.scores(question)
                break
            except Exception as e:  # noqa: BLE001  - no embedder: no packs (the normal tools still run)
                self.error = str(e)
        if sc is None:
            return None, 0.0
        if not sc:
            return None, 0.0
        best = sc[0][0]
        second = sc[1][0] if len(sc) > 1 else 0.0
        if prefer and sc[0][1].id == prefer:
            min_sim = min(min_sim, STICKY_MIN)
        if best >= min_sim and best - second >= lead:
            return sc[0][1], best
        return None, best


class PrefixCache:
    """saved engine cache prefixes in kvdir: prepare() before a GEN, after() once it finished"""

    def __init__(self, be, label, kvdir, cap_bytes=CAP_BYTES):
        self.be, self.label, self.dir, self.cap = be, label, kvdir, cap_bytes
        self.ok = bool(getattr(be, "kv_files", False))
        self.pending, self.events = {}, []

    def name(self, ids):
        return "%s-%s.kv" % (re.sub(r"[^A-Za-z0-9]", "", self.label),
                             hashlib.sha1(struct.pack("<%di" % len(ids), *ids)).hexdigest()[:20])

    def prepare(self, slot, prefix):
        """-> ("held" | "loaded" | "new" | None, info): makes the slot hold `prefix` if a saved copy exists"""
        if not self.ok or len(prefix) < MIN_PREFIX:
            return None, None
        if self.be.holds(slot, prefix):
            return "held", None
        nm = self.name(prefix)
        path = os.path.join(self.dir, nm)
        if os.path.exists(path):
            try:
                n, ms = self.be.load(slot, nm, prefix)
                os.utime(path)
                self.events.append(("load", slot, n, ms))
                return "loaded", (n, ms)
            except RuntimeError as e:                # a stale or broken file: drop it, recompute + save again
                self.events.append(("load-failed", slot, str(e)))
                try:
                    os.unlink(path)
                except OSError:
                    pass
        self.pending[slot] = (nm, len(prefix))
        return "new", None

    def after(self, slot):
        job = self.pending.pop(slot, None)
        if not job or not self.ok:
            return None
        try:
            n, nbytes, ms = self.be.save(slot, job[1], job[0])
        except RuntimeError as e:
            self.events.append(("save-failed", slot, str(e)))
            return None
        self.events.append(("save", slot, n, ms, nbytes))
        self.trim()
        return n, nbytes, ms

    def trim(self):
        try:
            fs = [(os.path.getmtime(os.path.join(self.dir, f)), os.path.getsize(os.path.join(self.dir, f)), f)
                  for f in os.listdir(self.dir) if f.endswith(".kv")]
        except OSError:
            return
        total = sum(s for _, s, _ in fs)
        for _, s, f in sorted(fs):
            if total <= self.cap:
                break
            try:
                os.unlink(os.path.join(self.dir, f))
                total -= s
            except OSError:
                pass
        now = time.time()                            # a SAVE that died half-way leaves name.tmpPID
        for f in os.listdir(self.dir):
            if ".kv.tmp" in f and now - os.path.getmtime(os.path.join(self.dir, f)) > 600:
                try:
                    os.unlink(os.path.join(self.dir, f))
                except OSError:
                    pass
