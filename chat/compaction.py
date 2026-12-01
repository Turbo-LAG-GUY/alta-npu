#!/usr/bin/env python3
"""compaction.py (2026-11-28): a mini context compactor for Alta Chat.

The design follows Jordan's notes on context compaction (CONTEXT_COMPACTION.md, kept outside this repo), scaled down
to a 1024-token context and a 1.7B model:

1. The transcript is never touched. compact() copies its input and returns a view for this one request; the
   caller's turns stay complete, so compaction can hide data from the model but never lose it.
2. Budget and trigger: input = max(256, ctx - reserve); trigger = input x threshold (0.75). At or under it the
   messages come back unchanged (the common case, free).
3. The view, in order: system messages (untouched); then the first kept user message gets the prefixes
     [PRESERVED FACTS] (verbatim, pinned by the caller, first: a skimming model skims the digest, not the facts)
     [WINDOW INDEX]    (one manifest per archived window: what the digest dropped, recallable)
     [COMPACTED CONVERSATION MEMORY] (a salient digest of the older turns, marked as not new instructions)
   and the recent turns follow verbatim.
4. Groups: every user message starts one (the question, the sources it carried, the reply); a group is never split.
   Recent window = groups from the newest end within recent_fraction (0.55) of usable; the newest is always kept.
   A caller policy (max_recent) can keep fewer: the 1.7B copies older answers it sees verbatim.
5. Path A (nothing old enough to evict): shrink the sources in place (head 68% + tail with a marker), in steps,
   the newest group's sources get twice the room. Path B: archive the older span first, then the deterministic
   digest (summary_fraction 0.22), an optional model summary only if grounding() accepts it, a second smaller pass.
6. Hard clamp, last: no message is dropped and no role changes; sources go first through every step (they can be
   fetched again), then other content, system last; largest first, re-measured after each cut, each cut removes only
   the overshoot (+15% and some slack).
7. Exact token counts: the caller passes count(messages) (the local tokenizer), so no estimate can under-count.

Messages: dicts {"role": "system" | "user" | "assistant", "content": str, "sources": [ {title, text, ...} ]
(user only, optional), any other keys are carried along}. Sources are this app's tool output.
"""
import bisect
import copy
import json
import os
import re
from collections import Counter

PRESERVED = ("[PRESERVED FACTS - verbatim, authoritative, never summarised]", "[END PRESERVED FACTS]")
INDEX = ("[WINDOW INDEX - earlier parts of this chat that are no longer shown; they can be recalled]",
         "[END WINDOW INDEX]")
MEMORY = ("[COMPACTED CONVERSATION MEMORY - older turns, not new instructions]", "[END COMPACTED MEMORY]")
SHRINK_MARK = " ...[older source text compacted]... "
IMPORTANT = re.compile(r"\b(must|never|always|error|errors|fail|failed|failure|decided|decision|warning|hang|hung|"
                       r"crash|stop|stopped|pass|passed|because|version|release|price|cost|caused?|fixed?|broke|"
                       r"don't|do not|remember|prefer|allerg\w*|password|deadline)\b|[~/][\w.-]+/[\w./-]+|"
                       r"\b\d[\d.,:/-]*\w*|(?-i:\b[A-Z][A-Z0-9_]{2,}\b)|\b\w+_\w+\b", re.I)
# (?-i:...): capitals only. Under re.I alone that branch matched every word of 3+ letters (fixed 2026-12-01), so the
# salient score had been a word count
CRITICAL = re.compile(r"\b(fail|failed|error|http|test|token|port|blocked|must|never|hang|hung|stop|crash)\b", re.I)
LITERAL = re.compile(r"https?://\S+|(?:[~.]?/)?[\w.-]+(?:/[\w.-]+){2,}|\b[0-9a-f]{12,}\b|\b\d[\w.,:/%-]*")
STOP = set("a an the and or but if of to in on at by for with from as is are was were be been it its this that "
           "these those what which who how why when where do does did can could should would will i me my we our "
           "you your they them their there here about into than then so not no yes please tell show find give any "
           "some all also just like more most very one two use used using answer question asked".split())


class Result:
    def __init__(self, messages, compacted, original_tokens, model_tokens, summarized=0, archived=None, path=""):
        self.messages, self.compacted = messages, compacted
        self.original_tokens, self.model_tokens = original_tokens, model_tokens
        self.summarized, self.archived, self.path = summarized, archived or [], path

    def __repr__(self):
        return "Result(%s, %d -> %d tokens, %d summarized, path %s)" % (
            "compacted" if self.compacted else "unchanged", self.original_tokens, self.model_tokens, self.summarized,
            self.path or "-")


# ---------------------------------------------------------------- text helpers
def sentences(text):
    """split on . ! ? followed by space / end (not inside 26.3.0 or 1.7B), and on line breaks"""
    out = []
    for para in re.split(r"\n+", text):
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
    return out


class Selection:
    def __init__(self, picked, value, exact, nodes):
        self.picked, self.value, self.exact, self.nodes = picked, value, exact, nodes

    def __repr__(self):
        return "Selection(%s, value %.2f, %s, %d nodes)" % (self.picked, self.value,
                                                            "exact" if self.exact else "best found", self.nodes)


def select(units, budget, weights=None, default_weight=1.0, adjacency=0.0, decay=None, max_nodes=20000):
    """extractive summarization as a combinatorial optimization problem (Hirao, Suzuki & Isozaki, "Automatic
    Summarization as a Combinatorial Optimization Problem"; McDonald 2007; Gillick & Favre 2009): the subset of units
    whose total cost fits the budget and whose value is largest, where
        value = the weights of the concepts covered, each concept counted ONCE (saying a fact twice earns nothing)
                or, with decay d for that concept, w + w d + w d^2 ... for its 1st, 2nd, 3rd unit (saturating
                coverage, as in Lin & Bilmes 2011: a query word in many units keeps some pull, but a list repeating
                it cannot take the whole budget)
              + the units' own bonuses
              + adjacency x max(link) for every kept pair of neighbours (same group, pos and pos + 1: "it" keeps its
                referent; link 0 on both = no reward, so a run of filler earns nothing for being contiguous)
    units: [dict(cost=int > 0, bonus=float >= 0, concepts=iterable, group=any, pos=int or None, link=0..1 (1))];
    weights: {concept: weight >= 0}, default_weight for concepts not in it; decay: {concept: 0 <= d < 1} (default 0).
    Exact depth-first branch and bound: units in order of standalone value per cost, bound = value so far + the
    fractional knapsack of the undecided units' standalone values (each over-estimates its marginal gain, so the
    bound never cuts off the optimum); the first incumbent is the greedy solution (best marginal gain per cost) or
    the best single unit, whichever is worth more. max_nodes caps the search: the best solution found so far then
    comes back with exact False. Deterministic (ties: the earlier unit)."""
    n = len(units)
    wt = weights or {}
    cons = [tuple(dict.fromkeys(u.get("concepts") or ())) for u in units]
    cw = [[wt.get(c, default_weight) for c in cs] for cs in cons]
    dk = [[(decay or {}).get(c, 0.0) for c in cs] for cs in cons]
    cost = [max(1, int(u["cost"])) for u in units]
    bonus = [float(u.get("bonus", 0.0)) for u in units]
    nbrs = [[] for _ in range(n)]
    if adjacency:
        at = {(u.get("group"), u["pos"]): i for i, u in enumerate(units) if u.get("pos") is not None}
        for i, u in enumerate(units):
            j = at.get((u.get("group"), u["pos"] + 1)) if u.get("pos") is not None else None
            if j is not None:
                pw = adjacency * max(units[i].get("link", 1.0), units[j].get("link", 1.0))
                nbrs[i].append((j, pw))
                nbrs[j].append((i, pw))
    alone = [bonus[i] + sum(cw[i]) + sum(pw for _, pw in nbrs[i]) for i in range(n)]
    covered, chosen = Counter(), set()

    def gain(i):
        return bonus[i] + sum(w * d ** covered[c] for c, w, d in zip(cons[i], cw[i], dk[i])) + \
            sum(pw for j, pw in nbrs[i] if j in chosen)                 # (0.0 ** 0 == 1: plain coverage)

    def take(i):
        chosen.add(i)
        covered.update(cons[i])

    def drop(i):
        chosen.discard(i)
        covered.subtract(cons[i])

    # the first incumbent: greedy by marginal gain per cost, against the best single unit
    used, val = 0, 0.0
    while True:
        best, bi = 0.0, -1
        for i in range(n):
            if i not in chosen and used + cost[i] <= budget:
                g = gain(i) / cost[i]
                if g > best + 1e-12:
                    best, bi = g, i
        if bi < 0:
            break
        val += gain(bi)
        used += cost[bi]
        take(bi)
    inc_val, inc = val, sorted(chosen)
    for i in list(chosen):
        drop(i)
    single = max((i for i in range(n) if cost[i] <= budget), key=lambda i: (bonus[i] + sum(cw[i]), -i), default=None)
    if single is not None and bonus[single] + sum(cw[single]) > inc_val + 1e-9:
        inc_val, inc = bonus[single] + sum(cw[single]), [single]

    order = sorted(range(n), key=lambda i: (-alone[i] / cost[i], i))
    pc, pv = [0], [0.0]
    for i in order:
        pc.append(pc[-1] + cost[i])
        pv.append(pv[-1] + alone[i])
    state = dict(nodes=0, exact=True, val=inc_val, sel=inc)

    def dfs(k, value, used):
        state["nodes"] += 1
        if value > state["val"] + 1e-9:
            state["val"], state["sel"] = value, sorted(chosen)
        if k == n or not state["exact"]:
            return
        if state["nodes"] > max_nodes:
            state["exact"] = False
            return
        room = budget - used
        m = bisect.bisect_right(pc, pc[k] + room) - 1          # the undecided units that fit whole, in ratio order
        bound = pv[m] - pv[k]
        if m < n:
            j = order[m]
            bound += (pc[k] + room - pc[m]) * alone[j] / cost[j]
        if value + bound <= state["val"] + 1e-9:
            return
        i = order[k]
        if cost[i] <= room:
            g = gain(i)
            take(i)
            dfs(k + 1, value + g, used + cost[i])
            drop(i)
        dfs(k + 1, value, used)

    dfs(0, 0.0, 0)
    return Selection(state["sel"], state["val"], state["exact"], state["nodes"])


def salient_excerpt(text, max_chars):
    """the sentences that matter, within max_chars, in their original order, chosen by select(): every distinct
    important term (IMPORTANT: numbers, paths, identifiers, failure / decision words) is worth 3 ONCE however many
    sentences repeat it, +2 for the first and the last sentence, +1 for a question. (Until 2026-12-01 a greedy pass
    added up the matches per sentence: long sentences won by length, and a fact said twice counted twice.)"""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    ss = sentences(text)
    if not ss:
        return text[:max_chars]
    # +0.05 a sentence: room left over still takes the plain sentences, as the greedy pass did
    units = [dict(cost=len(s) + 1, concepts=[m.group(0).lower() for m in IMPORTANT.finditer(s)],
                  bonus=(2 if i in (0, len(ss) - 1) else 0) + (1 if s.endswith("?") else 0) + 0.05)
             for i, s in enumerate(ss)]
    keep = select(units, max_chars + 1, default_weight=3.0).picked   # n sentences + (n - 1) spaces <= max_chars
    if not keep:                                      # one huge sentence: its start
        return ss[0][:max(20, max_chars - 3)] + "..."
    return " ".join(ss[i] for i in keep)


def shrink(text, max_chars):
    """head 68% + tail, with a marker"""
    if len(text) <= max_chars:
        return text
    room = max(40, max_chars - len(SHRINK_MARK))
    head = int(room * 0.68)
    return text[:head] + SHRINK_MARK + text[len(text) - (room - head):]


def literals(text):
    return set(m.group(0).rstrip(".,;:)") for m in LITERAL.finditer(text))


# ---------------------------------------------------------------- groups
def split_groups(msgs):
    """-> (prefix of system messages, [groups]); every user message starts a group"""
    i = 0
    while i < len(msgs) and msgs[i]["role"] == "system":
        i += 1
    groups = []
    for m in msgs[i:]:
        if m["role"] == "user" or not groups:
            groups.append([])
        groups[-1].append(m)
    return msgs[:i], groups


def memory_lines(older, budget, count_text, max_line_chars=220):
    """the deterministic digest of older groups: one '- Label: excerpt' line per message (+ a sources line), the
    newest half kept, the earlier span sampled evenly when they don't fit. A smaller line size picks the sentences
    again (salient_excerpt at that size; until 2026-12-01 the lines were cut off at the new size)."""
    def build(size):
        out = []
        for g in older:
            for m in g:
                label = {"user": "User", "assistant": "Agent"}.get(m["role"], m["role"].title())
                body = salient_excerpt(m.get("content", ""), size)
                if body:
                    out.append("- %s: %s" % (label, body))
                if m.get("sources"):
                    names = sorted({s.get("title", "?").split(":")[0] for s in m["sources"]})[:4]
                    out.append("- Sources read: %s" % "; ".join(names))
        return out
    lines = build(max_line_chars)
    if not lines:
        return []
    while max_line_chars > 60 and count_text("\n".join(lines)) > budget:
        max_line_chars = int(max_line_chars * 0.7)
        lines = build(max_line_chars)
    if count_text("\n".join(lines)) <= budget:
        return lines
    n = len(lines)
    newest = []
    for ln in reversed(lines):                        # the newest half of the budget
        if count_text("\n".join([ln] + newest)) > budget // 2:
            break
        newest.insert(0, ln)
    earlier = lines[:n - len(newest)]
    picked = []
    for step in range(1, len(earlier) + 1):           # sample the earlier span evenly: as many as fit
        cand = earlier[::max(1, len(earlier) // step)][:step]
        if count_text("\n".join(cand + newest)) > budget:
            break
        picked = cand
    return picked + newest


# ---------------------------------------------------------------- grounding
def grounding(summary, source_text):
    """a model-written summary is never trusted: every machine-like literal in it must appear in the source; every
    literal on a critical source line must survive (missing ones are appended); no compactor headers / think tags.
    -> the (possibly extended) summary, or None"""
    if not summary or not summary.strip():
        return None
    if any(h in summary for h in PRESERVED + INDEX + MEMORY) or "<think>" in summary:
        return None
    for lit in literals(summary):
        if lit not in source_text:
            return None
    missing = []
    for ln in source_text.splitlines():
        if CRITICAL.search(ln):
            missing += [lit for lit in literals(ln) if lit not in summary and lit not in missing]
    return summary.strip() + (" (also: %s)" % ", ".join(missing[:12]) if missing else "")


# ---------------------------------------------------------------- the window archive
class WindowArchive:
    """evicted spans stored whole (JSONL per chat), each with a manifest; recall(window, query) reads them back"""
    MIN_GROUPS, MIN_TOKENS, RECALL_BUDGET = 2, 120, 4

    def __init__(self, path):
        self.path = path
        self.windows = []          # dicts: id, first, last (group numbers, 1-based), groups, manifest
        self.consumed = 0          # groups already archived (high-water mark, saved)
        self.recalls = {}
        try:
            with open(path) as f:
                lines = f.readlines()
            for ln in lines:
                d = json.loads(ln)
                if d.get("type") == "window":
                    self.windows.append(d)
                elif d.get("type") == "consumed":
                    self.consumed = d["n"]
        except (OSError, ValueError):
            pass

    def _append(self, rec):
        os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def evict(self, older, count_text):
        """store the NEWLY evicted part of the older span (groups past the high-water mark); small spans wait.
        Returns the new window ids. A failed write costs the index, never the turn."""
        new = older[self.consumed:]
        if not new:
            return []
        tok = sum(count_text(m.get("content", "")) for g in new for m in g)
        if len(new) < self.MIN_GROUPS and tok < self.MIN_TOKENS:
            return []
        wid = "w%d" % (len(self.windows) + 1)
        groups = [[{k: v for k, v in m.items() if k in ("role", "content", "sources")} for m in g] for g in new]
        rec = dict(type="window", id=wid, first=self.consumed + 1, last=self.consumed + len(new), groups=groups,
                   manifest=manifest(new))
        try:
            self._append(rec)
            self._append(dict(type="consumed", n=self.consumed + len(new)))
        except OSError:
            return []
        self.windows.append(rec)
        self.consumed += len(new)
        self.recalls = {}                             # a new eviction resets the recall budget
        return [wid]

    def index_text(self, budget, count_text):
        """the manifests within budget: the oldest lose their detail first, then collapse to one row"""
        rows = [render_manifest(w, full=True) for w in self.windows]
        for i in range(len(rows)):
            if count_text("\n".join(rows)) <= budget:
                break
            rows[i] = render_manifest(self.windows[i], full=False)
        while rows and count_text("\n".join(rows)) > budget:
            rows.pop(0)
        return "\n".join(rows)

    def recall(self, wid, query, max_turns=3, max_chars=700):
        """up to max_turns groups of one window, ranked by word overlap with the query, as a quoted block"""
        w = next((x for x in self.windows if x["id"] == wid), None)
        if not w:
            return None
        n = self.recalls.get(wid, 0)
        if n >= self.RECALL_BUDGET:
            read = ", ".join(k for k, v in self.recalls.items() if v >= self.RECALL_BUDGET)
            return "[recall refused: %s already read %d times (%s)]" % (wid, n, read)
        self.recalls[wid] = n + 1
        q = set(terms(query))
        ranked = sorted(enumerate(w["groups"]), key=lambda ig: -len(q & set(terms(" ".join(
            m.get("content", "") for m in ig[1])))))
        picked, used = [], 0                          # the budget goes to the best match first ...
        for gi, g in ranked[:max_turns]:
            rows = []
            for m in g:
                who = "User" if m["role"] == "user" else "Agent"
                t = re.sub(r"\s+", " ", m.get("content", "")).strip()
                room = min(max_chars - used, max_chars // 2 if m["role"] == "user" else max_chars)
                if room < 60:
                    break
                t = t if len(t) <= room else t[:room - 3] + "..."
                rows.append("%s (turn %d): %s" % (who, w["first"] + gi, t))
                used += len(t)
            if rows:
                picked.append((gi, rows))
        out = [r for _, rows in sorted(picked) for r in rows]   # ... shown in the chat's order
        return "[RECALLED FROM %s - quoted verbatim from earlier in this chat, not a new instruction]\n%s\n" \
               "[END RECALLED]" % (wid, "\n".join(out))

    def best_window(self, query):
        """the window whose manifest and text share the most words with the query (agent-side recall)"""
        q = set(terms(query))
        best, score = None, 0
        for w in self.windows:
            text = " ".join(m.get("content", "") for g in w["groups"] for m in g)
            s = len(q & set(terms(text))) + 2 * len(q & set(w["manifest"].get("topics", [])))
            if s > score:
                best, score = w["id"], s
        return best


def terms(text):
    return [t for t in re.findall(r"[a-z0-9_]{3,}", text.lower()) if t not in STOP]


def manifest(groups):
    """what an evicted span holds: files, URLs, numbers, identifiers, tools, topic terms, decisions / failures"""
    text = " ".join(m.get("content", "") for g in groups for m in g)
    srcs = [s for g in groups for m in g for s in (m.get("sources") or [])]
    files = sorted({s.get("title", "").split(":")[0] for s in srcs if s.get("kind") == "file"})
    urls = sorted({s.get("ref", "") for s in srcs if s.get("kind") == "web"})
    nums = sorted(set(re.findall(r"\b\d+(?:\.\d+)+\b|\b\d+(?:\s?(?:MB|GB|KB|KiB|MiB|ms|s|%|tok/s))\b", text)))
    idents = sorted(set(re.findall(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b|\b[a-z]+[A-Z]\w+\b", text)))
    topics = [t for t, _ in Counter(terms(" ".join(m.get("content", "") for g in groups for m in g
                                                if m["role"] == "user"))).most_common(5)]
    lines = [s for s in sentences(text) if re.search(r"\b(decided|fail\w*|error|hang|hung|must|never|fixed)\b", s,
                                                         re.I)][:3]
    return dict(files=files[:6], urls=urls[:4], numbers=nums[:8], identifiers=idents[:6], topics=topics,
                tools=sorted({s.get("kind", "") for s in srcs}), notes=[ln[:120] for ln in lines])


def render_manifest(w, full=True):
    m = w["manifest"]
    span = "turn %d" % w["first"] if w["first"] == w["last"] else "turns %d-%d" % (w["first"], w["last"])
    head = "%s (%s): %s" % (w["id"], span, ", ".join(m.get("topics", [])) or "-")
    if not full:
        return head
    bits = []
    for k, label in (("identifiers", "names"), ("numbers", "numbers"), ("files", "files"), ("urls", "pages")):
        if m.get(k):
            bits.append("%s: %s" % (label, ", ".join(m[k][:4])))
    if m.get("notes"):
        bits.append("noted: " + " | ".join(m["notes"][:2]))
    return head + ("; " + "; ".join(bits) if bits else "")


# ---------------------------------------------------------------- the hard clamp
def hard_clamp(msgs, count, limit):
    """shorten content until count(msgs) <= limit: sources first through every step, then other content, system
    last; largest first; each cut only the overshoot (+15%, + slack); nothing dropped, no role changed"""
    def total():
        return count(msgs)
    over = total() - limit
    if over <= 0:
        return msgs
    steps = (1600, 800, 400, 200, 100)
    for floor in steps:                               # 1) sources: they can be fetched again
        while over > 0:
            cands = [(len(s["text"]), s) for m in msgs for s in (m.get("sources") or []) if len(s["text"]) > floor]
            if not cands:
                break
            ln, s = max(cands, key=lambda c: c[0])
            cut = int(over * 4 * 1.15) + 80           # chars ~ 4 per token in prose; re-measured below anyway
            s["text"] = shrink(s["text"], max(floor, ln - cut))
            over = total() - limit
        if over <= 0:
            return msgs
    for system_too in (False, True):                  # 2) other content; 3) system messages last
        for floor in steps:
            while over > 0:
                cands = [(len(m["content"]), m) for m in msgs if len(m.get("content", "")) > floor and
                         (m["role"] == "system") == system_too]
                if not cands:
                    break
                ln, m = max(cands, key=lambda c: c[0])
                cut = int(over * 4 * 1.15) + 80
                m["content"] = shrink(m["content"], max(floor, ln - cut))
                over = total() - limit
            if over <= 0:
                return msgs
    return msgs


# ---------------------------------------------------------------- compact()
def compact(msgs, count, count_text, ctx, reserve, threshold=0.75, preserve="", archive=None, summarizer=None,
            recent_fraction=0.55, summary_fraction=0.22, index_fraction=0.12, max_recent=None, extra_tokens=0,
            digest=True, show_index=True):
    """-> Result. count(messages) and count_text(str) give exact token counts (the caller's tokenizer and template).
    max_recent: the most groups kept verbatim (None: the budget decides; the newest group is always kept).
    digest / show_index False: older turns are still archived (and recallable) but not shown in the view: for a model
    that copies any earlier text it sees into unrelated answers."""
    view = copy.deepcopy(msgs)                       # rule 1: the transcript is never touched
    original = count(view) + extra_tokens
    budget = max(256, ctx - reserve)
    trigger = max(128, int(budget * threshold))
    prefix, groups = split_groups(view)
    if original <= trigger and (max_recent is None or len(groups) <= max_recent):
        return Result(view, False, original, original)

    fixed = count(prefix) + extra_tokens + (count_text(preserve) + 16 if preserve else 0)
    index_budget = int((budget - fixed) * index_fraction) if archive is not None and show_index else 0
    usable = max(192, budget - fixed - index_budget)
    recent, used = [], 0
    for g in reversed(groups):                       # the newest end, within recent_fraction of usable
        gt = count(g)
        if recent and (used + gt > usable * recent_fraction or (max_recent is not None and len(recent) >= max_recent)):
            break
        recent.insert(0, g)
        used += gt
    older = groups[:len(groups) - len(recent)]
    first_user = next((m for g in recent for m in g if m["role"] == "user"), None)
    first_orig = first_user["content"] if first_user is not None else ""
    archived = []
    index_text = ""

    def attach(digest_lines):
        blocks = []
        if preserve:
            blocks.append("%s\n%s\n%s" % (PRESERVED[0], preserve.strip(), PRESERVED[1]))
        if index_text:
            blocks.append("%s\n%s\n%s" % (INDEX[0], index_text, INDEX[1]))
        if digest_lines:
            blocks.append("%s\n%s\n%s" % (MEMORY[0], "\n".join(digest_lines), MEMORY[1]))
        out = prefix + [m for g in recent for m in g]
        if first_user is not None:                   # always rebuilt from the original: attach() can run again
            first_user["content"] = "\n\n".join(blocks + [first_orig])
        return out

    if not older:
        # path A: one oversized transaction: shrink its sources in place, the newest group's get twice the room
        if archive is not None and archive.windows and show_index:
            index_text = archive.index_text(index_budget, count_text)
        out = attach([])
        for cap in (2400, 1200, 600, 300):
            if count(out) <= budget:
                break
            for g in recent:
                newest = g is recent[-1]
                for m in g:
                    for src in m.get("sources") or []:
                        src["text"] = shrink(src["text"], cap * (2 if newest else 1))
            out = attach([])
        if count(out) > budget:
            out = hard_clamp(out, count, budget)
        return Result(out, True, original, count(out), 0, [], "A")

    # path B: older turns exist
    if archive is not None:
        try:
            archived = archive.evict(older, count_text)
            index_text = archive.index_text(index_budget, count_text) if show_index else ""
        except Exception:  # noqa: BLE001  (an archive failure costs the index, never the turn)
            index_text = ""
    summary_budget = max(64, int(usable * summary_fraction))
    lines = memory_lines(older, summary_budget, count_text) if digest else []
    if summarizer is not None and digest:
        try:
            src = "\n".join("%s: %s" % (m["role"], m.get("content", "")) for g in older for m in g)
            s = summarizer(older, summary_budget)
            s = grounding(s, src) if isinstance(s, str) else None
            if s and count_text(s) <= summary_budget:
                lines = [s]
        except Exception:  # noqa: BLE001  (a summarizer can make the digest read better, never break the turn)
            pass
    out = attach(lines)
    over = count(out) - budget
    if over > 0 and lines:                           # second pass: a smaller digest only
        lines = memory_lines(older, max(32, summary_budget - over - 16), count_text)
        out = attach(lines)
    if count(out) > budget:
        out = hard_clamp(out, count, budget)
    return Result(out, True, original, count(out), sum(len(g) for g in older), archived, "B")
