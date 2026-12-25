"""Alta Chat's Auto generation settings and window preferences (2026-12-02, Jordan: "an auto mode and a manual mode
in its Generation settings", "a light, dark and auto mode based on the time of day").

Auto picks the sampling settings for each reply from what the turn is, right before the model writes it (agent.py
Agent.turn, after the tools ran):
  grounded   the answer comes from notes (file / web search, a read file, a topic pack, recall, the last turn's
             sources): cool and with no repetition penalty, because the engine's penalty covers the last 256 ids of
             the PROMPT too (jb_prefill.c sample()), i.e. the sources and the question; 1.1 there pushes the model
             away from the very words it should quote
  code       near-greedy, no penalty (code repeats names by design)
  transform  rewrite / translate / summarize the text in the message: cool, no penalty (it re-uses that text)
  creative   story, poem, joke, ideas: warm
  smalltalk  "hi", "thanks"
  chat       everything else: 0.5 (cooler than the old 0.7 default, to stay on the question)
Reply length: no tight budget (Jordan 2026-12-02: the model is slow to get to the point; a small cap would cut answers
off before it gets there). Each kind has a generous ceiling, clamped to the context room left, and a reply that still
hits it raises that kind's ceiling next time. Runaway loops are cut instead: a reply whose tail repeats one span (3
times, 6 for spans under 8 tokens), or whose lines turn into a run of growing near copies (LineLoop, 2026-12-10), is
stopped and trimmed to one copy, and that kind's repetition penalty goes up a step for next time (back down slowly
with clean replies). What it learned is kept per model in UI_CONFIG.
Manual = the values in the settings popover, used as set (no loop cut)."""
import json
import os
import re
import time

UI_CONFIG = os.path.expanduser("~/.config/alta-chat/ui.json")

# kind -> sampling settings; max_new = the ceiling (clamped to the context room)
BASE = {
    "grounded": dict(temp=0.2, top_k=20, top_p=0.85, rep_pen=1.0, max_new=448),
    "code": dict(temp=0.15, top_k=20, top_p=0.9, rep_pen=1.0, max_new=768),
    "transform": dict(temp=0.3, top_k=30, top_p=0.9, rep_pen=1.0, max_new=512),
    "creative": dict(temp=0.85, top_k=60, top_p=0.95, rep_pen=1.1, max_new=640),
    "smalltalk": dict(temp=0.6, top_k=40, top_p=0.9, rep_pen=1.05, max_new=160),
    "chat": dict(temp=0.5, top_k=40, top_p=0.9, rep_pen=1.05, max_new=512),
}
LABEL = {"grounded": "answer from notes", "code": "code", "transform": "rewrite", "creative": "creative writing",
         "smalltalk": "small talk", "chat": "plain question"}
# the 135M loops more and wanders sooner: a little cooler, a little more penalty
MODEL_ADJ = {"135M": dict(temp=-0.05, rep_pen=0.05)}

CREATIVE = re.compile(r"\b(poems?|poetry|haikus?|limericks?|sonnets?|stor(y|ies)|tales?|jokes?|riddles?|songs?|lyrics|"
                      r"raps?|slogans?|taglines?|brainstorm|ideas? for|names? for|imagine|pretend|role-?play|fiction|"
                      r"creative|fun facts?)\b", re.I)
CODE = re.compile(r"```|\bc(?:\+\+|#)(?!\w)|\b(code|script|function|regexp?|regular expression|bash|shell (command|script)|python|"
                  r"javascript|typescript|rust|golang|sql|snippet|one-?liner|compile[sd]?|syntax|makefile|"
                  r"systemd unit)\b", re.I)
BRIEF = re.compile(r"\b(brief(ly)?|short(ly)?|quick(ly)?|in (one|a|1) (sentence|line|word)|tl;?dr|concise(ly)?|"
                   r"yes or no|just the)\b", re.I)
DETAIL = re.compile(r"\b(in detail|detailed|step[- ]by[- ]step|thorough(ly)?|in depth|everything about|essay|"
                    r"full (list|explanation|guide)|long)\b", re.I)

REP_STEP, REP_MAX, REP_DECAY = 0.05, 0.15, 0.01         # learned penalty: + per loop, cap, - per clean reply
LEN_GROW, LEN_MAX, LEN_DECAY = 1.5, 2.0, 0.97           # learned ceiling factor: x per cut-off reply, cap, decay


def classify(text, grounded, smalltalk=None, transform=None):
    """-> one of BASE's kinds. smalltalk / transform: agent.py's own regexes (match objects or bools)"""
    if smalltalk and not grounded:
        return "smalltalk"
    if transform:
        return "transform"
    if CREATIVE.search(text) and re.search(r"\b(write|make|tell|give|compose|create|come up|suggest|invent|"
                                           r"brainstorm|imagine|pretend)\b", text, re.I):
        return "creative"
    if CODE.search(text):
        return "code"
    return "grounded" if grounded else "chat"


def find_loop(toks, max_span=64):
    """a reply caught in a loop: its tail is one span repeated (3 times for spans of 8+ tokens, 6 for 3-7).
    -> the length to keep (up to the end of the span's first copy in that run), or None"""
    n = len(toks)
    for L in range(3, max_span + 1):
        reps = 3 if L >= 8 else 6
        if n < L * reps:
            if L >= 8:                              # longer spans need even more tokens
                break
            continue
        tail = toks[n - L:]
        if all(toks[n - L * (i + 1):n - L * i] == tail for i in range(1, reps)):
            # walk back over further copies so the kept text ends after the run's first copy
            start = n - L * reps
            while start >= L and toks[start - L:start] == tail:
                start -= L
            return start + L
    return None


def _near(a, b, cap):
    """True if the edit distance between token lists a and b is at most cap (banded: only cells within cap of the
    diagonal; gives up once a whole row is above cap)"""
    n, m = len(a), len(b)
    if abs(n - m) > cap:
        return False
    big = cap + 1
    prev = [j if j <= cap else big for j in range(m + 1)]
    for i in range(1, n + 1):
        lo, hi = max(1, i - cap), min(m, i + cap)
        cur = [big] * (m + 1)
        if i <= cap:
            cur[0] = i
        x = a[i - 1]
        for j in range(lo, hi + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != b[j - 1]))
        if min(cur[lo - 1:hi + 1]) > cap:
            return False
        prev = cur
    return prev[m] <= cap


class LineLoop:
    """near-copy line loops, which find_loop can't see (2026-12-10, Jordan: "Repeat loops/loop termination might be
    still be a problem"). The 1.7B, asked for a small neural net in C++, wrote '#include <tensorflow/core/platform/
    logging_tensorflow_cpu_shared_exclusive_exclusive.inc>' lines, each an earlier line plus one more '_exclusive',
    alternating cpu / gpu, for 400+ tokens until Jordan pressed Stop: no span ever repeats exactly. A line (6+ tokens)
    is a near copy if it is within 20% (edit distance, tokens) of one of the 2 lines before it. A run of 6+ near
    copies whose newest line is 1.5x as long as the run's shortest is a loop (the copies keep growing), and so is any
    run of 24+. Legit text stays well below both: 896 pieces (Alta Chat's saved and logged replies plus this repo's
    code, tables and notes, 961k tokens) reach at most 1.27x in runs of 6+, and runs of 10; that reply fires 9 lines
    into its loop (token 313 of 710). feed(reply) after each token -> the length to keep (through the line the run
    copies), or None. One per reply: it reads only the tokens it hasn't seen."""
    RUN, GROW, LONG = 6, 1.5, 24
    MIN_LEN, BACK, FRAC = 6, 2, 0.2

    def __init__(self, is_nl):
        self.is_nl = is_nl
        self.seen = self.start = self.run = self.short = 0
        self.lines = []                             # (start, end) of the last BACK lines that count; end = after "\n"
        self.origin = None                          # the line the current run copies

    def feed(self, toks):
        if len(toks) < self.seen:                   # the caller trimmed the reply: start over
            self.__init__(self.is_nl)
        keep = None
        for i in range(self.seen, len(toks)):
            if self.is_nl(toks[i]):
                if i - self.start >= self.MIN_LEN:
                    k = self._line(toks, self.start, i + 1)
                    if keep is None:
                        keep = k
                self.start = i + 1
        self.seen = len(toks)
        return keep

    def _line(self, toks, a, e):
        line = toks[a:e - 1]
        near = any(_near(line, toks[pa:pe - 1], max(2, int(self.FRAC * max(len(line), pe - 1 - pa))))
                   for pa, pe in reversed(self.lines))
        if near:
            if self.run == 0:
                self.origin = self.lines[-1]
                self.short = self.origin[1] - 1 - self.origin[0]
            self.run += 1
            self.short = min(self.short, len(line))
        else:
            self.run = 0
        self.lines = (self.lines + [(a, e)])[-self.BACK:]
        if self.run >= self.LONG or (self.run >= self.RUN and len(line) >= self.GROW * self.short):
            return self.origin[1]
        return None


class Tuner:
    """per-model learned adjustments: state = {kind: {"rep": +penalty, "len": ceiling factor}}"""

    def __init__(self, model, state=None, on_change=None):
        self.model = model
        self.state = state if state is not None else {}
        self.on_change = on_change              # called after observe() changed something (the UI saves the file)

    def pick(self, text, grounded, room, smalltalk=None, transform=None):
        """-> (kind, settings dict with max_new, reason text)"""
        kind = classify(text, grounded, smalltalk, transform)
        s = dict(BASE[kind])
        why = [LABEL[kind]]
        for k, d in MODEL_ADJ.get(self.model, {}).items():
            s[k] += d
        st = self.state.get(kind, {})
        if st.get("rep", 0) > 0.001:
            s["rep_pen"] += st["rep"]
            why.append("repetition penalty +%.2f (loops seen)" % st["rep"])
        ceil = s["max_new"] * st.get("len", 1.0)
        if BRIEF.search(text):
            ceil *= 0.5
            why.append("asked for brief")
        elif DETAIL.search(text):
            ceil *= 1.5
            why.append("asked for detail")
        ceil = max(96, int(ceil))
        s["max_new"] = max(16, min(ceil, int(room)))
        s["temp"] = round(max(0.05, s["temp"]), 2)
        s["rep_pen"] = round(max(1.0, s["rep_pen"]), 2)
        s["_ceiling"] = ceil
        return kind, s, ", ".join(why)

    def observe(self, kind, n_tokens, end_reason, looped, picked):
        """after a reply: a loop raises the kind's penalty, a clean reply lowers it a little; a reply cut off at the
        kind's ceiling (not by the context) raises the ceiling, a short one lets it decay toward 1"""
        st = dict(self.state.get(kind, {}))
        old = dict(st)
        if looped:
            st["rep"] = round(min(REP_MAX, st.get("rep", 0) + REP_STEP), 3)
        elif n_tokens >= 16 and st.get("rep", 0) > 0:
            st["rep"] = round(max(0.0, st["rep"] - REP_DECAY), 3)
        ceil = picked.get("_ceiling", picked.get("max_new", 0))
        if not looped and end_reason == "length" and picked.get("max_new", 0) >= ceil:
            st["len"] = round(min(LEN_MAX, st.get("len", 1.0) * LEN_GROW), 3)
        elif st.get("len", 1.0) > 1.0 and n_tokens < 0.5 * picked.get("max_new", 1):
            st["len"] = round(max(1.0, st["len"] * LEN_DECAY), 3)
        st = {k: v for k, v in st.items() if not ((k == "rep" and v <= 0) or (k == "len" and v <= 1.0))}
        if st != old:
            if st:
                self.state[kind] = st
            else:
                self.state.pop(kind, None)
            if self.on_change:
                self.on_change()
        return st


# ---------------------------------------------------------------- window preferences
DEFAULT_PREFS = dict(gen_mode="auto", manual=dict(temp=0.7, top_k=40, top_p=0.9, rep_pen=1.1, max_new=384),
                     theme="auto", dark_from="19:00", light_from="07:00", autotune={},
                     context={})                     # model label -> the chat slot size picked last (engine.context_modes)


def load_prefs(path=UI_CONFIG):
    p = json.loads(json.dumps(DEFAULT_PREFS))
    try:
        with open(path) as f:
            got = json.load(f)
    except (OSError, ValueError):
        return p
    if isinstance(got, dict):
        for k, v in got.items():
            if k == "manual" and isinstance(v, dict):
                p["manual"].update({kk: vv for kk, vv in v.items() if kk in p["manual"]})
            elif k in p and type(v) is type(p[k]):
                p[k] = v
    if p["gen_mode"] not in ("auto", "manual"):
        p["gen_mode"] = "auto"
    if p["theme"] not in ("light", "dark", "auto"):
        p["theme"] = "auto"
    for k in ("dark_from", "light_from"):
        if parse_hm(p[k]) is None:
            p[k] = DEFAULT_PREFS[k]
    return p


def save_prefs(p, path=UI_CONFIG):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(p, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def parse_hm(s):
    """"19:00" -> minutes after midnight, or None"""
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(s))
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def is_dark(prefs, now=None):
    """theme dark / light / auto: auto = dark from dark_from to light_from (wall clock, local time; may wrap past
    midnight). The window re-checks every minute, so a clock jump (no RTC on the board) is followed within a minute."""
    if prefs["theme"] != "auto":
        return prefs["theme"] == "dark"
    t = time.localtime(now)
    m = t.tm_hour * 60 + t.tm_min
    d, l = parse_hm(prefs["dark_from"]), parse_hm(prefs["light_from"])
    if d == l:
        return False
    return (m >= d or m < l) if d > l else (d <= m < l)
