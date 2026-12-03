"""certainty.py (2026-12-03): how sure Alta Chat can be of an answer, checked against the sources it was given.

Jordan: "The model needs to know if it's certain or uncertain with an answer; if the model needs context it should be
able to ask me to clarify." A 1.7B's own sense of certainty is not worth much, and jb_prefill sends token ids, not
probabilities. So the check is the one a reader would do: every specific the reply states (numbers, versions, names,
acronyms) should be in the sources. A reply whose specifics are not there was made up, at least in part (2026-12-02 PC
runs: "1.1 GB" for the 1.7B's memory, "Alta NLU agent", "approximately 50%").

A second check is whether the reply answers what was asked: a "how much / how big / how fast" question needs a
number that is not in the question, a "which / who" question a name. Measured on the saved PC runs (400 graded board
answers, test_certainty_eval.py): a reply with no specifics at all was never right ("The Alta Chat engine runs on CPU
cores."), while how much of the reply's wording the sources share told nothing, so that is not used.

check() -> dict(level, why, specifics, missing):
  sure       it gives what was asked, and every specific it states is in the sources
  unsure     a specific is not in the sources (missing), or it gives no number / name / specific at all
  dont_know  it says the sources don't answer and gives nothing from them
  unchecked  no sources (general knowledge, small talk, a rewrite): nothing to check against
"""
import re

# the reply saying the sources don't answer (the answer prompt ends with "If the notes do not answer the question,
# say so.")
DEFLECT = re.compile(r"\b(do(es)? not|don't|doesn't|did not|didn't|cannot|can't|could not|couldn't|unable to)\s+"
                     r"(\w+ly\s+)?(answer|provide|mention|contain|include|say|specify|state|find|have (any )?"
                     r"(real-time |current |specific )?(information|details|data|access|capabilit))|\bno (specific |"
                     r"direct |real-time )?(information|details|mention|data)\b|\bnot (\w+ly )?(mentioned|specified|"
                     r"stated|provided|included|available|given)\b|\bi'?m sorry\b", re.I)
# a reply that guesses ("it is likely that...")
HEDGE = re.compile(r"\b(likely|probably|possibly|perhaps|presumably|it seems|seems to|appears to|i think|i believe|"
                   r"not sure|unclear|it is possible|could be|might be|may be)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?![\w.]*\d)")
# identifiers: an underscore, or letters and digits mixed (JB_HEAD8, A73, Mali-G52, 0x7120); not plain hyphenated words
NAME = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b|\b(?=[\w-]*[A-Za-z])(?=[\w-]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b")
NUMBER_Q = re.compile(r"^\s*(how (much|many|big|large|fast|long|old|high|often|far|slow|small)\b|what('s| is| are)? "
                      r"(the )?(\w+ ){0,3}(size|speed|clock|frequency|rate|number|amount|percentage|latency|bandwidth|"
                      r"capacity|score|fps|tops)\b)", re.I)
NAME_Q = re.compile(r"^\s*(which|who|where|what (\w+ )?(gpu|cpu|cpus|model|driver|kernel|board|chip|soc|file|tool|"
                    r"library|version|revision|cores?)\b)", re.I)
# the unit a number question wants, from its words (2026-12-03: "How much free memory..." got "1.7 billion
# parameters", sure; a memory question wants bytes)
WANT_UNIT = [(re.compile(r"\b(memory|ram|size|big|large|small|storage|emmc|sram|disk|space|capacity|free)\b", re.I),
              re.compile(r"^\s?([kmgt]i?b|[kmgt]i?bytes?|bytes?)\b", re.I)),
             (re.compile(r"\b(clock|frequency)\b", re.I), re.compile(r"^\s?[kmg]hz\b", re.I)),
             (re.compile(r"\b(fast|speed|slow|throughput|bandwidth|rate|fps|frames?|tops|faster|speed-?up)\b", re.I),
              re.compile(r"^\s?([kmg]i?b/s|[kmg]bps|ms|s|seconds?|sec|tokens?/s|tok/s|fps|tops|x|×|times|%|percent|"
                         r"[kmg]hz)(\b|$|\s)", re.I)),
             (re.compile(r"\b(long|latency|time|take|takes)\b", re.I),
              re.compile(r"^\s?(ms|s|us|µs|seconds?|sec|minutes?|min|hours?|h)\b", re.I))]
# names too general to answer a "which ..." question ("Which CPU cores...?" -> "the NPU")
GENERIC = set("""npu cpu cpus gpu ram llm soc os api ai ml gtk sram dram ddr usb int8 int16 fp16 bf16 fp32 nn mesa linux
alta chat board engine model a311d amlogic""".split())
ACRONYM = re.compile(r"\b[A-Z]{2,6}s?\b")
PROPER = re.compile(r"(?<![.!?:]\s)(?<!^)\b[A-Z][a-z]{2,}\b")
# capitalised words that are not claims ("Based on the provided notes", "However", weekday names...)
COMMON = set("""based however therefore additionally also this that these those there the then when where which while
with without what your you yes not note notes sources source here please unfortunately overall finally first second
third summary answer question monday tuesday wednesday thursday friday saturday sunday january february march april may
june july august september october november december english i i'm it's let's""".split())
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its this that
these those there their they them he she his her we our you your i me my not no do does did can could should would will
than then so such into about over under also only very more most less some any each other which what when where who why
how all both just like using used use based provided notes information following because which while""".split())


# not claims: acronyms any tech answer uses, units, and capitalised ordinary words (the 1.7B spells out "Tera
# Operations Per Second"): an English word list's lowercase entries, so "Operations" is a word and "Laura" a name
TECH = set("cpu cpus gpu npu arm api ai ml gb mb kb tb gib mib kib ram os io usb llm sdk pc hw sw id ok faq url pdf "
           "fps tops ms hz mhz ghz tera giga mega kilo milli micro nano".split())


def _english():
    try:
        with open("/usr/share/dict/words", encoding="utf-8", errors="replace") as f:
            return {w.strip() for w in f if w.strip().islower()}
    except OSError:
        return set()


WORDS = _english()


def _low(texts):
    return re.sub(r"\s+", " ", " ".join(texts)).lower()


def _has_number(num, src):
    alts = {num, num.replace(",", ""), num.replace(",", ".")}
    return any(re.search(r"(?<![\d.])%s(?![\d])" % re.escape(a), src) for a in alts)


def _has_word(w, src):
    return re.search(r"(?<![a-z0-9_])%s(?![a-z0-9_])" % re.escape(w.lower()), src) is not None


def specifics(reply, question=""):
    """the reply's checkable claims not copied from the question: [(kind, text)]"""
    q = question.lower()
    out = []
    for m in NUMBER.finditer(reply):
        n = m.group(0).rstrip(".,")
        if len(n.replace(".", "").replace(",", "")) < 2 and n not in ("0",):   # 1-digit counts: "two", "8-bit"
            continue
        if not _has_number(n, q):
            out.append(("number", n))
    for m in NAME.finditer(reply):
        w = m.group(0)
        if w.lower() not in q and not NUMBER.fullmatch(w):
            out.append(("name", w))
    for m in ACRONYM.finditer(reply):
        w = m.group(0).rstrip("s") if m.group(0).endswith("s") and m.group(0)[:-1].isupper() else m.group(0)
        if w.lower() not in q and w.lower() not in COMMON and w.lower() not in TECH:
            out.append(("acronym", w))
    for m in PROPER.finditer(reply):
        w = m.group(0)
        if w.lower() not in q and w.lower() not in COMMON and w.lower() not in WORDS and w.lower() not in TECH:
            out.append(("proper", w))
    seen, uniq = set(), []
    for k, w in out:
        if w.lower() not in seen:
            seen.add(w.lower())
            uniq.append((k, w))
    return uniq


def wants(question):
    """what the question asks for: "number", "name" or "any" (an explanation)"""
    return "number" if NUMBER_Q.search(question) else "name" if NAME_Q.search(question) else "any"


def _unit_ok(reply, num, question):
    """does num carry the unit the question wants somewhere in the reply (True when the question names none)?"""
    want = next((u for qx, u in WANT_UNIT if qx.search(question)), None)
    if want is None:
        return True
    for m in re.finditer(r"(?<![\d.])%s(?![\d])" % re.escape(num), reply):
        if want.match(reply[m.end():m.end() + 12]):
            return True
    return False


def check(reply, sources, question=""):
    """sources: the texts the answer was given (source passages, a topic pack's text); [] = none"""
    texts = [s for s in sources if s and s.strip()]
    if not texts:
        return dict(level="unchecked", why="no sources: general knowledge", specifics=[], missing=[])
    src = _low(texts)
    sp = specifics(reply, question)
    missing = [w for k, w in sp if not (_has_number(w, src) if k == "number" else _has_word(w, src))]
    held = [(k, w) for k, w in sp if w not in missing]
    want = wants(question)
    if want == "number":
        answer = [w for k, w in held if k == "number" and _unit_ok(reply, w, question)]
    elif want == "name":
        answer = [w for k, w in held if k != "number" and w.lower() not in GENERIC and
                  not re.fullmatch(r"\d+-?bits?|int\d+|fp\d+|bf\d+|\d+-[a-z]+", w.lower())]   # "256-token"
    else:
        answer = [w for k, w in held]
    if DEFLECT.search(reply) and not answer:
        return dict(level="dont_know", why="the sources don't answer it", specifics=sp, missing=missing)
    if missing:
        return dict(level="unsure", why="not in the sources: " + ", ".join(missing[:4]), specifics=sp,
                    missing=missing)
    if not answer:
        what = {"number": "no number", "name": "no name"}.get(want, "nothing specific")
        return dict(level="unsure", why="it gives %s from the sources" % what, specifics=sp, missing=[])
    if DEFLECT.search(reply) or HEDGE.search(reply):
        return dict(level="unsure", why="it hedges: the sources may not say", specifics=sp, missing=[])
    return dict(level="sure", why="every specific is in the sources", specifics=sp, missing=[])


# ---------------------------------------------------------------- asking back
# Jordan 2026-12-03: "if the model needs context it should be able to ask me to clarify". Three cases, all decided
# without the model (a question back costs no generation, ~30-60 s on the board):
#  dangling()   the first message points at something with "it" / "that" and names nothing to search for
#  ambiguous()  "the ladder" / "the test" / "the patch": the sources hold several different ones (half ladder, pair
#               ladder, offset ladder...) and the question doesn't say which
#  check() -> dont_know: the reply says the sources don't answer: the agent asks for more context after it

# the pronoun is the subject: "why does it hang?", "how do I fix that?", "is this faster?"
POINTER = re.compile(r"\b(it|its|that|this|those|these|they|them|the other( one)?|the same( one)?)\b", re.I)
# words that carry no topic of their own
VAGUE = STOP | set("""why how what when where who which is are was were does do did can could should would will fix
fixed make made happen happened work works working worked mean means meant go going went get got take took say said
show showed shown wrong right better worse faster slower bigger smaller good bad fine again now still really ever one
thing things stuff way problem issue error something anything everything other same tell explain describe give list
please me""".split())
# "it" that points at nothing: the time, the weather, small talk
EXPLETIVE = re.compile(r"\b(what time is it|is it (going to |gonna )?(rain|snow|cold|hot|warm|sunny|windy|late|early)|"
                       r"it's (raining|snowing|cold|hot|late)|how('s| is) it going|that's (it|all)|is that all)\b", re.I)


def dangling(text, n_turns):
    """the first message of a chat refers to something it doesn't name: -> the word it points with, else None"""
    if n_turns:
        return None
    words = re.findall(r"[A-Za-z0-9_'.-]+", text)
    if not words or len(words) > 12:
        return None
    m = POINTER.search(text)
    if not m or EXPLETIVE.search(text):
        return None
    # what's left once the question words, the pointer and words with no topic of their own are gone: one word at
    # most ("Why does it hang?": hang) means the subject is the missing piece
    topic = [w for w in words if w.lower() not in VAGUE and not POINTER.fullmatch(w) and len(w) >= 3]
    return m.group(0) if len(topic) <= 1 else None


# kinds the user's projects have many of: "the ladder" alone can mean any of a dozen
KINDS = set("""ladder ladders test tests run runs patch patches script scripts build builds step steps fix bug hang
hangs incident incidents session sessions branch model version benchmark experiment crash dump log commit job jobs
probe trial rung""".split())
# a qualifier before the kind that already picks one ("the latest run", "the first test"): no need to ask
PICKS = set("""latest last newest recent first current previous next new old final this that same my your our""".split())
NOT_QUALIFIERS = VAGUE | PICKS | set("""a an the each every any some no all more most each another one two three
four five six seven eight nine ten eleven twelve dozen hundred its their his her our full whole single whose
several many few both either""".split())


CODE = re.compile(r"\.(c|h|cc|cpp|hpp|py|js|ts|rs|go|java|sh|mk|cmake|json|ya?ml|xml)(:\d+)?$", re.I)


def ambiguous(question, hits, min_kinds=2):
    """-> (kind, [qualifiers]) when the question says "the <kind>" without picking one and the hits hold at least
    min_kinds different "<qualifier> <kind>"s; else None. hits: the search results (dicts with text, path)"""
    q = question.lower()
    for m in re.finditer(r"\b(the|my|that|this|your)\s+([a-z][\w-]*)\b", q):
        kind = m.group(2)
        if kind not in KINDS:
            continue
        before = q[:m.start()].split()
        if before and before[-1] in PICKS:
            continue
        stem = kind.rstrip("s")
        found, docs = {}, {}
        for h in hits:
            if CODE.search(h.get("path") or h.get("title") or ""):
                continue                      # "void benchmark", "namespace benchmark": code, not the user's notes
            text = h.get("text") or ""
            for mm in re.finditer(r"\b([A-Za-z0-9][\w.+-]*)[ -](%ss?)\b" % re.escape(stem), text, re.I):
                w = mm.group(1).lower().strip(".-")
                if w in NOT_QUALIFIERS or w in q or len(w) < 2 or w.isdigit():
                    continue
                found[w] = found.get(w, 0) + 1
                docs.setdefault(w, set()).add(h.get("path") or h.get("title"))
        # an ordinary word ("fun benchmark") has to come up twice; a name (step6f, npupar, rfc) once is enough
        quals = sorted((w for w in found if found[w] >= 2 or w not in WORDS), key=lambda w: -found[w])
        if len(quals) >= min_kinds and len(set().union(*(docs[w] for w in quals))) >= 2:
            return kind, quals[:4]
    return None


def ask_text(kind, quals):
    """the question back for ambiguous()"""
    opts = ["the %s %s" % (w, kind) for w in quals]
    listed = ", ".join(opts[:-1]) + " or " + opts[-1] if len(opts) > 1 else opts[0]
    return "Which %s do you mean: %s? Or tell me a bit more about it." % (kind, listed)
