#!/usr/bin/env python3
"""excerpt.py: the lines of a big file that answer a question, within a size budget.

Copied, never written: the lines are chosen by compaction.select() (budgeted max coverage, the same optimizer as
Alta Chat's source_select="optimize"), so an excerpt can miss a fact but cannot invent one. Built 2026-12-14 for
Claude Code sessions (Jordan: save tokens): read ~1500 tokens of PROGRESS.md (~300k tokens whole) instead of the file.

Usage: excerpt.py FILE [FILE ...] -q "question" [--budget TOKENS] [--no-meaning] [--stats]
Output, per file: a header, then blocks of "L<n>: text" in file order (a block starts with its section heading);
"..." = lines skipped, "…" inside a line = part of a long line skipped. Read around a line number for more.

How lines are chosen (units = lines; a line longer than PIECE chars is cut into sentence pieces):
  - query words: each word's units score its weight (3 for identifiers, 2 for words) x its rarity in the file
    (a word in every line is worth little), with diminishing returns (1, 1/2, 1/4 ...) so a word repeated in 40
    lines does not take the budget; relevance = the query weight a line holds x the share of the query it holds;
  - meaning: the file's chunks in Alta Chat's search index (bge-small vectors, kb.py) closest to the question
    make their lines candidates and add a concept each, so a question worded unlike the notes still finds them
    (needs the index; stale chunks are found by their text; skipped quietly when unavailable, --no-meaning);
  - content words / literals (paths, versions, numbers) shared with the hit lines: small weights, counted once;
  - neighbours kept together earn ADJ (fewer gaps); the cost of a unit is its length.
"""
import argparse
import math
import os
import re
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compaction  # noqa: E402

CHARS_PER_TOKEN = 3.5          # Claude's tokens, roughly, for English + code notes
PIECE = 360                    # longer lines are cut into sentence pieces of about this size
LINE_COST = 8                  # "L1234: " and the newline
Q_WEIGHT, Q_IDENT_WEIGHT, Q_NOVEL, Q_DECAY = 2.0, 3.0, 0.3, 0.5
MEANING, MEANING_K, MEANING_SPAN = 0.3, 8, 0.08
WORD_WEIGHT, LITERAL_WEIGHT, NUMBER_WEIGHT, ADJ = 0.03, 0.08, 0.04, 0.4
MAX_CAND = 300
SUFFIXES = ("ings", "ing", "edly", "ed", "es", "ers", "er", "ly", "s")
TOKEN = re.compile(r"[a-z0-9_]+(?:[.\-][a-z0-9_]+)*")
STOP = compaction.STOP | set("what which who whom whose when where why how does did do done can could would should "
                             "will shall may might about into over under than then there here they them their "
                             "you your yours me my mine we our us he she his her has have had not no yes".split())


def est_tokens(chars):
    return int(math.ceil(chars / CHARS_PER_TOKEN))


def stem(t):
    """light suffix stripping, same on both sides: freeze / freezes / freezing -> freez, fixed / fixes -> fix
    (prefix matching made "freeze" match "free")"""
    if not t.isalpha() or len(t) <= 3:
        return t
    for suf in SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 3 and not (suf == "s" and t.endswith("ss")):
            t = t[:-len(suf)]
            break
    return t[:-1] if len(t) > 4 and t.endswith("e") else t


def query_words(q):
    """-> [(word, weight)]: lower-case words of 3+ chars (or holding a digit), stop words out"""
    out = {}
    for raw in re.findall(r"[A-Za-z0-9_]+(?:[.\-][A-Za-z0-9_]+)*", q):
        w = raw.lower().replace("-", "_")
        if w in STOP or (len(w) < 3 and not re.search(r"\d", w)):
            continue
        ident = bool(re.search(r"[_\d]|[a-z][A-Z]", raw)) or (raw.isupper() and len(raw) >= 3)
        out[w] = max(out.get(w, 0), Q_IDENT_WEIGHT if ident else Q_WEIGHT)
    return list(out.items())


def split_line(line):
    """a long line -> sentence pieces of about PIECE chars (very long sentences cut at spaces)"""
    if len(line) <= PIECE * 1.3:
        return [line]
    sents = [s for s in re.split(r"(?<=[.!?;])\s+", line) if s]
    pieces, cur = [], ""
    for s in sents:
        while len(s) > PIECE * 2:                       # one huge sentence: cut at a space
            cut = s.rfind(" ", 0, PIECE)
            cut = cut if cut > PIECE // 2 else PIECE
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(s[:cut])
            s = s[cut:].lstrip()
        if cur and len(cur) + 1 + len(s) > PIECE:
            pieces.append(cur)
            cur = s
        else:
            cur = cur + " " + s if cur else s
    if cur:
        pieces.append(cur)
    return pieces


def read_units(path, fi):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().split("\n")
    units, heads, head = [], [], None
    for n, line in enumerate(lines, 1):
        s = line.rstrip()
        if re.match(r"#{1,4} \S", s):
            head = (n, s[:120])
        heads.append(head)
        if not s.strip():
            continue
        parts = split_line(s)
        for k, p in enumerate(parts):
            units.append(dict(file=fi, line=n, k=k, last=k == len(parts) - 1, text=p))
    return lines, heads, units


def meaning_lines(path, question, lines, log):
    """-> [(first line, last line, score 0..1)] of the file's index chunks closest to the question, or []"""
    try:
        import kb                                       # puts the venv's site-packages on sys.path
        import numpy as np
        rp = os.path.realpath(path)
        db = kb.connect()
        rows = db.execute("SELECT c.id, f.body FROM files fi JOIN chunks c ON c.hash = fi.hash "
                          "JOIN fts f ON f.rowid = c.id WHERE fi.path = ?", (rp,)).fetchall()
        if not rows:
            return []
        V, ids = np.load(kb.VEC, mmap_mode="r"), np.load(kb.VEC_IDS)
        want = {cid: body for cid, body in rows}
        sel = np.flatnonzero(np.isin(ids, np.fromiter(want, dtype=ids.dtype)))
        if not len(sel):
            return []
        q = kb.embed([question], query=True)[0].astype(np.float32)
        sc = np.asarray(V[sel], dtype=np.float32) @ q
        order = np.argsort(-sc)[:MEANING_K]
        top = float(sc[order[0]])
        text = "\n".join(lines)
        starts = [0]
        for ln in lines:
            starts.append(starts[-1] + len(ln) + 1)
        out = []
        for j in order:
            s = float(sc[j])
            if s < top - MEANING_SPAN:
                break
            body = want[int(ids[sel[j]])]
            probe = next((ln.strip() for ln in body.split("\n") if len(ln.strip()) >= 25), body.strip())[:80]
            at = text.find(probe) if probe else -1
            if at < 0:                                  # the file changed since the index: chunk gone
                continue
            first = next(i for i in range(len(starts)) if starts[i + 1] > at) + 1
            nl = body.count("\n")
            out.append((first, first + max(0, nl), 1.0 - (top - s) / MEANING_SPAN * 0.5))
        return out
    except Exception as e:                              # no index, no embed server: words only
        log("meaning search skipped: %s" % (str(e)[:120]))
        return []


def excerpt(paths, question, budget_tokens=1500, meaning=True, log=lambda s: None):
    t0 = time.monotonic()
    qw = query_words(question)
    files, units = [], []
    for fi, p in enumerate(paths):
        lines, heads, us = read_units(p, fi)
        files.append(dict(path=p, lines=lines, heads=heads, chars=sum(len(x) + 1 for x in lines)))
        units += us
    n = max(1, len(units))
    toks = [{t.replace("-", "_") for t in TOKEN.findall(u["text"].lower())} for u in units]   # keep-powered = keep_powered
    stems = [{stem(t) for t in tk} for tk in toks]
    qs = {}
    for w, wq in qw:
        qs[stem(w)] = max(qs.get(stem(w), 0), wq)
    hitw = [{w for w in qs if w in st} for st in stems]
    df = Counter(w for h in hitw for w in h)
    # each query word: its weight x its rarity in the file (a word in every line is worth little)
    wt = {w: wq * max(0.1, math.log(1 + n / df[w]) / math.log(1 + n)) for w, wq in qs.items() if df[w]}
    total = sum(wt.values()) or 1.0

    # meaning: one concept per close index chunk, worth MEANING x the whole query's weight x its score, earned ONCE
    # (by any piece of the chunk): as a per-line bonus it paid every piece of a long line and pushed exact word
    # matches out ("3x3 conv throughput in TOPS": bge-small's top 8 chunks were within 0.08 cosine, none the answer)
    mconc, weight = {}, {}
    if meaning and question.strip():
        line_at = {}
        for i, u in enumerate(units):
            line_at.setdefault((u["file"], u["line"]), []).append(i)
        for fi, f in enumerate(files):
            for a, b, s in meaning_lines(f["path"], question, f["lines"], log):
                c = "M:%d:%d" % (fi, a)
                weight[c] = MEANING * total * s
                for ln in range(a, b + 1):
                    for i in line_at.get((fi, ln), ()):
                        mconc.setdefault(i, []).append(c)

    def rel(i):
        """relevance: the query weight a unit holds x the share of the query it holds (coordination)"""
        s = sum(wt.get(w, 0.0) for w in hitw[i])
        return s * s / total
    rels = [rel(i) for i in range(len(units))]
    first = [rels[i] + max((weight[c] for c in mconc.get(i, ())), default=0.0) for i in range(len(units))]
    hits = sorted((i for i in range(len(units)) if first[i] > 0), key=lambda i: (-first[i], i))[:MAX_CAND]
    cand = set(hits)
    for i in hits[:MAX_CAND // 5]:                      # the best hits bring their neighbours (context)
        cand.update(j for j in (i - 1, i + 1) if 0 <= j < len(units) and units[j]["file"] == units[i]["file"])
    cand = sorted(cand)
    if not cand:
        return dict(files=files, picked=[], units=units, question=question, budget=budget_tokens,
                    seconds=time.monotonic() - t0, candidates=0, exact=True)

    # novelty: query words, content words and literals count ONCE across the excerpt (a near-copy of a kept
    # line earns only its relevance, not its facts again)
    decay, sel_units = {}, []
    for w in wt:
        weight["Q:" + w] = Q_NOVEL * wt[w]
        decay["Q:" + w] = Q_DECAY
    for i in cand:
        u, txt = units[i], units[i]["text"]
        lits = {"L:" + x.lower() for x in compaction.literals(txt)}
        words = {"W:" + t for t in stems[i] if t not in STOP and len(t) >= 4 and not t[0].isdigit()}
        for c in lits | words:
            weight.setdefault(c, NUMBER_WEIGHT if re.fullmatch(r"L:[\d.,:/%-]+", c) else
                              LITERAL_WEIGHT if c[0] == "L" else WORD_WEIGHT)
        sel_units.append(dict(cost=len(txt) + (LINE_COST if u["k"] == 0 else 1),
                              concepts=["Q:" + w for w in hitw[i]] + mconc.get(i, []) + sorted(lits | words),
                              bonus=rels[i], group=u["file"], pos=i, link=1.0 if first[i] > 0 else 0.0))
    budget_chars = int(budget_tokens * CHARS_PER_TOKEN * 0.92)   # headers + gap marks take the rest
    s = compaction.select(sel_units, budget_chars, weights=weight, adjacency=ADJ * total / 4, decay=decay)
    picked = sorted(cand[j] for j in s.picked)
    return dict(files=files, picked=picked, units=units, question=question, budget=budget_tokens,
                seconds=time.monotonic() - t0, candidates=len(cand), exact=s.exact)


def render(r):
    units, files, picked = r["units"], r["files"], r["picked"]
    out = []
    by = {}
    for i in picked:
        by.setdefault(units[i]["file"], []).append(i)
    for fi, f in enumerate(files):
        idx = by.get(fi, [])
        whole = est_tokens(f["chars"])
        out.append("== %s (%d lines, ~%dk tokens whole) | %s" % (f["path"], len(f["lines"]), max(1, round(whole / 1000)),
                                                              "nothing matched" if not idx else
                                                              "%d of %d lines shown" % (len({units[i]["line"] for i in idx}),
                                                                                         len(f["lines"]))))
        prev_line, prev_i, cur, last_head = None, None, None, None
        for i in idx:
            u = units[i]
            if u["line"] != prev_line:
                if cur is not None:
                    out.append(cur + ("" if units[prev_i]["last"] else " …"))
                if prev_line is None or u["line"] > prev_line + 1:
                    head = f["heads"][u["line"] - 1]
                    if head and head != last_head and head[0] != u["line"]:
                        if prev_line is None or head[0] > prev_line:
                            out.append("%sL%d: %s" % ("...\n" if prev_line else "", head[0], head[1]))
                            if head[0] + 1 < u["line"]:
                                out.append("...")
                        elif prev_line is not None:
                            out.append("...")
                        last_head = head
                    elif prev_line is not None:
                        out.append("...")
                cur = "L%d: %s%s" % (u["line"], "… " if u["k"] > 0 else "", u["text"])
            else:
                cur += (" " if u["k"] == units[prev_i]["k"] + 1 else " … ") + u["text"]
            prev_line, prev_i = u["line"], i
        if cur is not None:
            out.append(cur + ("" if units[prev_i]["last"] else " …"))
    return "\n".join(out)


def main(argv):
    ap = argparse.ArgumentParser(prog="excerpt.py", description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("-q", "--question", required=True)
    ap.add_argument("-b", "--budget", type=int, default=1500, help="Claude tokens, roughly (default 1500)")
    ap.add_argument("--no-meaning", action="store_true", help="words only: skip the search index's vectors")
    ap.add_argument("--stats", action="store_true", help="timing and size on stderr")
    a = ap.parse_args(argv)
    for p in a.files:
        if not os.path.isfile(p):
            ap.error("not a file: %s" % p)
    r = excerpt(a.files, a.question, a.budget, not a.no_meaning,
                log=lambda s: print("excerpt: " + s, file=sys.stderr))
    text = render(r)
    print(text)
    if a.stats:
        whole = sum(f["chars"] for f in r["files"])
        print("excerpt: %.2f s, %d candidates%s, shown %d chars (~%d tokens) of %d (~%d tokens)" % (
            r["seconds"], r["candidates"], "" if r["exact"] else " (best found)", len(text), est_tokens(len(text)),
            whole, est_tokens(whole)), file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
