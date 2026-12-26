#!/usr/bin/env python3
"""agent.py (2026-11-26): Alta Chat's agent -- a tool planner, tools, and the answer, over a token-level LLM backend.

One turn:
  1. rules first: a readable path in the message -> read_file; a short greeting / thanks -> no tools;
  2. otherwise the PLANNER (the 1.7B's own function-calling format, in its own cache slot) picks tools:
     <tool_call>[{"name": ..., "arguments": {...}}]</tool_call>; any other reply = no tool (the model answers "The
     query cannot be ..." instead of an empty list);
  3. tools run: search_files (kb.py: keyword + meaning, reranked), web_search (ddgs -> fetch the top pages ->
     extract -> rerank their passages against the question), read_file (the deny list applies);
     fallbacks: no local result, or the question names something the index has never seen -> the web (if allowed);
     the web fails -> local files;
  4. the ANSWER (chat slot): the question + numbered sources, within the context budget; cite like [1].
Sources stay in the latest tool turn only; older turns keep a one-line note. Over budget: sources are stripped
first, then the oldest turns go (compaction will replace that).

Backends: JbBackend (jb_prefill --serve: the NPU engine, slots via SLOT k), LlamaServerBackend (llama-server HTTP:
development / tests on the x86 PC, or an API-like model later).
Planner test (x86 PC, SmolLM2-1.7B Q8_0, greedy): ~27/32 correct routing with these tool descriptions.
CLI test:  agent.py --llama http://127.0.0.1:18080 "question" ["follow-up" ...]
"""
import concurrent.futures as cf
from collections import Counter
import json
import os
import math
import re
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.expanduser("~/Documents/AI_Projects/.venv/lib/python3.12/site-packages"))
import kb  # noqa: E402
import compaction  # noqa: E402
import memory  # noqa: E402
import cag  # noqa: E402
import autotune
from reply_format import MARKDOWN
import certainty  # noqa: E402

IM_START, IM_END = 1, 2
AGENT_CONFIG = os.path.expanduser("~/.config/alta-chat/agent.json")
# the topic probe's feature log (2026-12-03): with an engine that logs (jb_prefill 52818d8e --probe-log, engine.PROBE_LOG;
# its READY info's "probe" has "log": 1) every SCOREd span's head input goes to the engine's file and the matching text
# here, one JSON line per SCORE tag, so the heads can be retrained on Jordan's own chats. Private: never in the repo
PROBE_LOG_TEXTS = os.path.expanduser("~/Documents/AI_Projects/alta-chat-data/probe-log/texts.jsonl")
DEFAULT_TOPICS = ("the Alta board (Amlogic A311D), its NPU (etnaviv driver, Mesa, Teflon), Alta Chat, the LLM engine, "
                  "the game upscaler, Steam and Portal on the board, root steps, ladders, incidents and run logs")
CHAT_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"   # the model's own default
PLANNER_SYSTEM = """You are an expert in composing functions. You are given a question and a set of possible functions.
Based on the question, you will need to make one or more function/tool calls to achieve the purpose.
If none of the functions can be used, point it out and refuse to answer.
If the given question lacks the parameters required by the function, also point it out.

You have access to the following tools:
<tools>{tools}</tools>

The output MUST strictly adhere to the following format, and NO other text MUST be included.
The example format is as follows. Please make sure the parameter type is correct. If no function call is needed, please make the tool calls an empty list '[]'.
<tool_call>[
{{"name": "func_name1", "arguments": {{"argument1": "value1", "argument2": "value2"}}}},
... (more tool calls as required)
]</tool_call>"""
UA = "Mozilla/5.0 (X11; Linux aarch64) AltaChat/0.2"
SMALLTALK = re.compile(r"^\s*(hi|hello|hey|yo|thanks?|thank you|thx|ok(ay)?|cool|great|nice|good (morning|night|"
                       r"evening|afternoon)|bye|goodbye|see you|lol|yes|no|sure)\b[\s!.,:)]*$", re.I)
WEB_CUES = re.compile(r"\b(latest|newest|news|today|tonight|tomorrow|yesterday|this week|current(ly)?|right now|"
                      r"prices?|costs?|weather|forecast|scores?|released?|release date|who won|stocks?|bitcoin|"
                      r"search the web|google|online|on the internet|population|capital of)\b", re.I)
LOCAL_CUES = re.compile(r"\b(my|our|we|mine|i|me|this board|the board|alta|npu|etnaviv|mesa|teflon|ladders?|root "
                        r"steps?|incidents?|upscaler|engine|jb_\w+|kernel|patch(es)?|notes?|logs?|runs?|progress|"
                        r"handoff)\b", re.I)
# this computer's own setup, for re-routing the planner's web searches (localize): LOCAL_CUES without the bare
# pronouns ("what should I ...") + the user's models by size / name + the board's parts and the project's own tools
# (2026-12-02, after the planner LoRA's misses: memwatch, "the SoC DMA engine") + code-file names (kb.py; not .cpp:
# llama.cpp is a public project) + identifiers with an underscore (JB_HEAD8) that are not a public API's
# (VK_KHR_dynamic_rendering is a Vulkan question for the web)
OWN_SETUP = re.compile(r"\b(this board|the board|alta|npu|etnaviv|mesa|teflon|ladders?|root steps?|incidents?|"
                       r"upscaler|a311d|jb_\w+|kernel|patch(es)?|notes?|logs?|(the|my|this|that|last|latest) runs?|"
                       r"progress|handoff|"
                       r"\d+(\.\d+)?[mb]|smollm\w*|alta chat|my (model|chat|setup|board|computer|system|files?)|"
                       r"soc|dma|sram|cma|emmc|mali|panfrost|panvk|memwatch|knowledge base|npu-run|npu-attempt)\b",
                       re.I)
CODE_FILE = re.compile(r"\b[\w-]+\.(py|c|h|sh|md|ya?ml|json|toml|service|timer|conf|jba)\b", re.I)
UNDERSCORE_NAME = re.compile(r"\b[A-Za-z0-9]+_[A-Za-z0-9_]+\b")
PUBLIC_API = re.compile(r"(vk|gl|egl|glx|wgl|cl|spv|xr|va|vdp|dxgi|d3d\d*|sdl|cuda|cu|al|alc)_", re.I)


def own_setup(text):
    """does text ask about this computer's own setup (see OWN_SETUP)?"""
    return bool(OWN_SETUP.search(text) or CODE_FILE.search(text) or
                any(not PUBLIC_API.match(n) for n in UNDERSCORE_NAME.findall(text)))
QUESTION = re.compile(r"\?\s*$|^\s*(what|which|who|whom|whose|when|where|why|how|is|are|was|were|does|do|did|can|"
                      r"could|should|will|would|find|show|list|explain|summari[sz]e|tell me about)\b", re.I)
FOLLOWUP = re.compile(r"\b(it|its|that|this|those|these|they|them|their|there|he|she|him|her|more|else|also|same|"
                      r"why not|how come|instead|then)\b", re.I)
HANDOFF = re.compile(r"(?:nice job|great|thanks|thank you)?[\s,!.-]*i(?:['’]ll| will) "
                     r"(?:finish|take|handle) (?:it |this )?from here[.! ]*", re.I)
FUNCTION_EDIT = re.compile(r"\b(?:complete|finish|fix|update|extend|implement)\s+(?:(?:the|my|our|function)\s+)*"
                           r"(`?[A-Za-z_]\w*`?)\s*\(", re.I)
REMEMBER = re.compile(r"^\s*(please\s+)?(remember|note|keep in mind)( that|:)?\s+(.{6,})$", re.I | re.S)
BACKREF = re.compile(r"\b(you (said|say|told|tell|mentioned|mention|wrote|gave|answered|suggested|explained)|"
                     r"earlier|before|"
                     r"previously|again|last time|remind me)\b", re.I)
META = re.compile(r"\b(what (have|did) we (talk(ed)?|discuss(ed)?|cover(ed)?)( about)?|summari[sz]e (our|this|the) "
                  r"(conversation|chat|discussion)|what did i ask|what were we (talking|discussing))\b", re.I)
# the message carries the text to work on ("make this more formal: gonna be late"): no tools, and its "this" is that
# text, not the last turn (2026-11-29 NPU session: FOLLOWUP fed the planner the earlier topic -> 2 searches -> an
# apology about "technical issues")
TRANSFORM = re.compile(r"^\s*(please\s+)?((can|could|would) you\s+)?(make|rewrite|re-?phrase|reword|paraphrase|"
                       r"translate|fix|correct|proofread|polish|shorten|tighten|expand|simplify|summari[sz]e|turn|"
                       r"convert|format|edit|improve)\b[^\n:]{0,80}(:|\n)\s*\S", re.I)
SOURCE_ECHO = re.compile(r"^\s*(sources?:?\s*)?(\[\d+\][^\n]{0,4}(~|/|https?://)\S+(:\d+)?[^\n]*)\s*$|^\s*sources?:\s*$",
                         re.I | re.M)
PATH_RX = re.compile(r"(?<![\w/])((?:~|/)[\w.+@-]*(?:/[\w.+@-]+)+/?)")


def you_form(s):
    """a fact in the user's words, for a reply: "my board has 3.7 GB" -> "your board has 3.7 GB" """
    s = re.sub(r"\bI am\b", "you are", s, flags=re.I)
    s = re.sub(r"\bI was\b", "you were", s, flags=re.I)
    m = {"i'm": "you're", "i've": "you've", "i'll": "you'll", "i'd": "you'd", "i": "you", "me": "you", "my": "your",
         "mine": "yours", "myself": "yourself"}
    return re.sub(r"\b(i'm|i've|i'll|i'd|i|me|my|mine|myself)\b", lambda x: m[x.group(1).lower()], s, flags=re.I)


def tools_json(topics):
    return [
        {"type": "function", "function": {
            "name": "search_files",
            "description": "Search this computer's files: the user's notes, project logs, code and settings. The "
                           "user's projects include %s. Use it for anything about the user's own work, files or "
                           "setup." % topics,
            "parameters": {"type": "object", "properties": {"query": {"type": "string",
                                                                      "description": "what to look for"}},
                           "required": ["query"]}}},
        {"type": "function", "function": {
            "name": "web_search",
            "description": "Search the internet for public information: news, current events, prices, weather, "
                           "product and software releases, documentation, and facts about the world.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string",
                                                                      "description": "search terms"}},
                           "required": ["query"]}}},
        {"type": "function", "function": {
            "name": "read_file",
            "description": "Read one file on this computer when the user names its path.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "file path"}},
                           "required": ["path"]}}},
    ]


def load_settings():
    s = dict(tools=True, web="on", topics=DEFAULT_TOPICS, sources_tokens=None, k_files=4, k_web=4, fetch_pages=3,
             recent_policy="clean", release_search_models="auto", packs="on", kv_cache="on", pack_tokens=None,
             source_select="window", check="on", relevance="on", probe="on", drift_cut=0.1, unsupported_cut=0.2,
             drop_cut=0.05)
    try:
        s.update(json.load(open(AGENT_CONFIG)))
    except (OSError, ValueError):
        pass
    return s


# ---------------------------------------------------------------- backends
SOURCE_MARK = re.compile(r"^\[(\d+)\] \(from (.*)\)$", re.M)


def _sig(z):
    """a probe logit -> probability (None for "nan": a position without a state)"""
    return None if z != z else 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))


def _short(text, n=90):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


class SentenceProbe:
    """reply sentences as they stream, as token spans for the topic probe's SCORE. The split is the training's
    (probe_pc.sentences: after . ! ? + whitespace, or a line break; 3+ words)"""
    BREAK = re.compile(r"(?<=[.!?])\s+|\n+")

    def __init__(self, base):
        self.base = base                              # the position of reply token 0
        self.ends, self.st, self.done, self.sent, self.by_tag = [], 0, 0, [], {}

    def _span(self, a, b, text):
        ks = [k for k, e in enumerate(self.ends) if e > a and (k == 0 or self.ends[k - 1] < b)]
        if not ks or len(text.split()) < 3:
            return None
        x = dict(i=len(self.sent), tag="s%d" % len(self.sent), a=a, b=b, text=text.strip(), ta=self.base + ks[0],
                 tb=self.base + ks[-1] + 1, subject=None, support=None)
        self.sent.append(x)
        self.by_tag[x["tag"]] = x
        return x

    def feed(self, text):
        """the whole reply so far, after each token -> sentences that just ended"""
        self.ends.append(len(text))
        out = []
        for m in self.BREAK.finditer(text, self.done):
            seg = text[self.st:m.start()]
            if seg.strip():
                x = self._span(self.st, m.start(), seg)
                if x:
                    out.append(x)
            self.st = self.done = m.end()
        return out

    def finish(self, text):
        """after the reply: the last sentence, if it has 3+ words"""
        seg = text[self.st:]
        x = self._span(self.st, len(text), seg) if seg.strip() else None
        return [x] if x else []


class JbBackend:
    """the chat engine (jb_prefill --serve, engine.py Client); slot 0 = chat, slot 1 = planner"""

    def __init__(self, client):
        self.c = client
        self.slots = client.info.get("slots") or [client.info["ctx"]]
        self.cur = 0
        self.kv_files = bool(client.info.get("kv_files"))   # SAVE / LOAD (jb_prefill 18d24e48 --kv-dir)
        self.held = {}                                      # what each slot holds, as far as this client knows
        # jb_prefill 9e3f5d40 --lora FILE@SLOT (2026-12-02): {"slot": adapter name}; slot 1 = the planner LoRA
        self.lora = dict(client.info.get("lora") or {})
        # jb_prefill aaaf6fd4 --probe FILE (2026-12-03, PROBE-PLAN.md): {"name", "layer"}; {} = no probe
        self.probe = dict(client.info.get("probe") or {})
        # jb_prefill 1b4c3b81 JB_KVQ=1 (2026-12-09): the k6v4 cache; its saved prefixes get their own file names (an
        # fp16 file doesn't LOAD into it, and cag.py deletes a file that fails to load)
        self.kv_format = "k6v4" if client.info.get("kvq") else ""

    def score_send(self, tag, spans):
        """--probe: SCORE while a GEN streams (the answer comes as a SCORES event)"""
        self.c.score_send(tag, spans)

    def score(self, slot, tag, spans):
        """--probe, between GENs"""
        self._select(slot)
        return self.c.score(tag, spans)

    def ctx(self, slot):
        return self.slots[min(slot, len(self.slots) - 1)]

    def _select(self, slot):
        slot = min(slot, len(self.slots) - 1)
        if slot != self.cur:
            self.c.slot(slot)
            self.cur = slot
        return slot

    def holds(self, slot, prefix):
        h = self.held.get(min(slot, len(self.slots) - 1))
        return h is not None and len(h) >= len(prefix) and h[:len(prefix)] == list(prefix)

    def load(self, slot, name, prefix):
        slot = self._select(slot)
        self.held[slot] = None                       # unknown if it fails half-way (the engine then holds nothing)
        n, ms = self.c.load(name)
        self.held[slot] = list(prefix[:n])
        return n, ms

    def save(self, slot, n, name):
        self._select(slot)
        return self.c.save(n, name)

    def gen(self, slot, ids, max_new, temp=0.7, top_k=40, top_p=0.9, rep_pen=1.1, seed=0, on_event=None):
        """-> (token ids, info dict); on_event(kind, *args) for PREFILL / TOK"""
        slot = self._select(slot)
        toks, info = [], {}
        self.held[slot] = None
        for ev in self.c.gen(ids, max_new, temp, top_k, top_p, rep_pen, seed):
            if ev[0] == "TOK":
                toks.append(ev[1])
            elif ev[0] == "PREFILL":
                info["prefill"] = ev
            elif ev[0] == "END":
                info["end"] = ev
            if on_event:
                on_event(*ev)
        self.held[slot] = list(ids) + toks
        return toks, info

    def stop(self):
        self.c.stop()


class LlamaServerBackend:
    """llama-server /completion with token ids (development: the same model as a GGUF); slots = id_slot"""

    def __init__(self, url, ctx=1024, planner_ctx=768):
        self.url = url.rstrip("/")
        self.slots = [ctx, planner_ctx]
        self._stop = False

    def ctx(self, slot):
        return self.slots[min(slot, 1)]

    def gen(self, slot, ids, max_new, temp=0.7, top_k=40, top_p=0.9, rep_pen=1.1, seed=0, on_event=None):
        self._stop = False
        # sampled like jb_prefill's sample() (2026-12-02): the penalty over the last 256 ids (llama-server feeds the
        # prompt into that history too), then top-k, temperature, top-p; no min-p (llama-server's default is 0.05)
        body = dict(prompt=list(ids), n_predict=max_new, temperature=temp, top_k=top_k, top_p=top_p,
                    repeat_penalty=rep_pen, repeat_last_n=256, min_p=0.0,
                    samplers=["penalties", "top_k", "temperature", "top_p"], seed=seed or 1, cache_prompt=True,
                    id_slot=slot, stream=True, return_tokens=True, stop=["<|im_end|>"])
        why = "stop"
        r = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(),
                                   {"Content-Type": "application/json"})
        toks, info, t0 = [], {}, time.monotonic()
        first = None
        with urllib.request.urlopen(r, timeout=600) as resp:
            for raw in resp:
                ln = raw.decode().strip()
                if not ln.startswith("data:"):
                    continue
                d = json.loads(ln[5:])
                if first is None:
                    first = time.monotonic()
                    info["prefill"] = ("PREFILL", (first - t0) * 1e3, "llama-server", len(ids))
                    if on_event:
                        on_event(*info["prefill"])
                for t in d.get("tokens") or []:
                    toks.append(t)
                    if on_event:
                        on_event("TOK", t)
                if self._stop:
                    why = "user"
                    break
                if d.get("stop"):                    # the end reason as the engine words it
                    why = "length" if d.get("stop_type") == "limit" or d.get("stopped_limit") else "stop"
                    break
        n = max(len(toks), 1)
        info["end"] = ("END", why, len(toks), (time.monotonic() - (first or t0)) * 1e3 / n, 0.0)
        return toks, info

    def stop(self):
        self._stop = True


# ---------------------------------------------------------------- web
class Web:
    def __init__(self):
        # DuckDuckGo first (Jordan's choice), but it answers this board with its bot check (202); every engine is
        # flaky (2026-11-26: each one failed some queries), so the first that returns results wins
        self.backends = ["duckduckgo", "bing", "yahoo", "google", "yandex", "brave", "mojeek"]

    def search(self, query, n=5):
        from ddgs import DDGS
        last = None
        for be in self.backends:
            try:
                r = DDGS(timeout=10).text(query, max_results=n, backend=be)
                if r:
                    return [dict(title=x.get("title", ""), url=x.get("href", ""), snippet=x.get("body", ""),
                                 backend=be) for x in r]
            except Exception as e:  # noqa: BLE001
                last = e
        if last:
            raise RuntimeError("web search failed: %s" % last)
        return []

    def fetch(self, url, max_bytes=3_000_000):
        import httpx
        with httpx.Client(timeout=10, follow_redirects=True, headers={"User-Agent": UA}) as c:
            r = c.get(url)
            r.raise_for_status()
            ct = r.headers.get("content-type", "")
            data = r.content[:max_bytes]
        if "pdf" in ct or url.lower().endswith(".pdf"):
            with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
                f.write(data)
                f.flush()
                return kb.read_text(f.name, max_bytes) or ""
        text = data.decode(r.encoding or "utf-8", "replace")
        return kb.html_to_text(text) if "html" in ct or "<html" in text[:2000].lower() else text


# ---------------------------------------------------------------- the agent
class Agent:
    def __init__(self, backend, tok_path, settings=None, system=CHAT_SYSTEM, max_new=384, planner="model",
                 store=True):
        from tokenizers import Tokenizer
        self.be = backend
        self.tk = Tokenizer.from_file(tok_path)
        self.s = settings or load_settings()
        self.system = system
        self.max_new = max_new
        self.logical_ctx = 0  # Enabled by the model profile for rolling generation.
        self.cancelled = lambda: False
        self.turns = []                 # dict(user, sources, note, reply_ids)
        # SCORE tags are "<agent id>-<pass>.<span tag>": unique, so the engine's feature log and the texts join, and a
        # late SCORES from an earlier pass is ignored (jb_prefill takes tags of up to 31 characters)
        self._ptag, self._pn = os.urandom(3).hex(), 0
        self.searcher = None
        self.web = Web()
        self.ask_web = None             # callable(query) -> bool, when settings web == "ask"
        self.planner_prefix = None
        self.planner = planner          # "model" (the 1.7B's function calling) or "rules" (the 135M can't plan)
        self.tuner = None               # autotune.Tuner: Auto generation settings per turn; None = the caller's
        self.lock = threading.Lock()
        self.store = store              # False (tests): no chat files, nothing added to the knowledge base
        self.memory = memory.ChatMemory(self, store=store)
        # model-written notes: off. Test 2026-11-28 (scratch summary_eval.py / oneline_eval.py, PC, greedy): a rolling
        # summary by the 1.7B kept only the first topic (copied its earlier summary), the 135M lost facts and echoed
        # "User:" lines; one sentence per exchange kept ~9-10 of 14 facts with either model; the extractive notes
        # (question + the answer's first sentence) ~12 of 14, for free
        self.model_notes = False
        # cache-augmented answers (cag.py, 2026-11-29): topic packs + saved engine prefixes (planner, packs)
        self.cache = cag.PrefixCache(backend, os.path.basename(os.path.dirname(tok_path)) + getattr(backend, "kv_format", ""),
                                     cag.KVDIR)
        if self.s.get("kv_cache", "on") != "on":
            self.cache.ok = False
        self.packs = None
        self.cache_log, self._emit = [], None

    # ---- tokens
    def enc(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def dec(self, ids):
        return self.tk.decode([t for t in ids if t not in (0, IM_END)], skip_special_tokens=False)

    def ntok(self, text):
        return len(self.enc(text))

    def is_nl(self, t):
        """does token t hold a line break (autotune.LineLoop)"""
        nl = self.__dict__.setdefault("_nl", {})
        if t not in nl:
            nl[t] = "\n" in self.dec([t])
        return nl[t]

    def _msg(self, role, text):
        return [IM_START] + self.enc(role + "\n" + text) + [IM_END] + self.enc("\n")

    # ---- planning
    def _planner_ids(self, question):
        if self.planner_prefix is None:
            if getattr(self.be, "lora", {}).get("1"):
                # the engine runs the planner LoRA on slot 1 (~/alta-npu/lora/HANDOFF.md): it was trained to stand in
                # for PLANNER_SYSTEM (with the default topics) and sees no system message: ~520 tokens freed. The
                # empty prefix is below cag's MIN_PREFIX, so nothing is saved / loaded for it.
                self.planner_prefix = []
            else:
                sysp = PLANNER_SYSTEM.format(tools=json.dumps(tools_json(self.s["topics"])))
                self.planner_prefix = self._msg("system", sysp)
        return self.planner_prefix + [IM_START] + self.enc("user\n" + question) + [IM_END] + self.enc("\n") + \
            [IM_START] + self.enc("assistant\n")

    def plan(self, question):
        """-> (calls, raw text, seconds); calls = [] when no tool is needed"""
        t = time.monotonic()
        ids = self._planner_ids(question)
        over = len(ids) + 96 - self.be.ctx(1)
        if over > 0:                                 # a long message: its start is enough to pick a tool
            ids = self._planner_ids(self.dec(self.enc(question)[:max(16, len(self.enc(question)) - over)]))
        self.release_models()
        self._cache_event(1, *self.cache.prepare(1, self.planner_prefix))
        toks, _ = self.be.gen(1, ids, 96, temp=0, top_k=1, top_p=1, rep_pen=1)
        self._cache_event(1, "saved", self.cache.after(1))
        raw = self.dec(toks)
        m = re.search(r"<tool_call>(.*?)(?:</tool_call>|$)", raw, re.S)
        calls = []
        if m:
            try:
                v = json.loads(m.group(1).strip())
                calls = [c for c in (v if isinstance(v, list) else [v]) if isinstance(c, dict) and c.get("name")]
            except ValueError:
                calls = []
        return calls, raw, time.monotonic() - t

    def route_rules(self, text):
        """the planner without a model (135M): cue words -> web / files; other questions -> files (web fallback)"""
        web, local = bool(WEB_CUES.search(text)), bool(LOCAL_CUES.search(text))
        q = re.sub(r"^\s*(please\s+)?(can you|could you|tell me|do you know)\s+", "", text.strip(), flags=re.I)
        q = q.rstrip("?!. ")[:200]
        if web and not local:
            return [dict(name="web_search", arguments=dict(query=q))]
        if local or QUESTION.search(text):
            return [dict(name="search_files", arguments=dict(query=q))]
        return []

    def rules(self, text):
        """deterministic routing before the planner: (calls or None = ask the planner)"""
        for p in PATH_RX.findall(text):
            fp = os.path.expanduser(p.rstrip("/.,;:"))
            if os.path.isfile(fp):
                return [dict(name="read_file", arguments=dict(path=fp))]
        if SMALLTALK.match(text) or len(text.strip()) <= 2 or TRANSFORM.match(text):
            return []
        return None

    @staticmethod
    def localize(calls, text):
        """the planner's web_search -> search_files for a question about this computer's own setup with no web cue
        (2026-12-02, Jordan: fix 3 of the PC A/B: "How much free memory does the 1.7B model need?" went to the web and
        came back with other 1.7B models; one reply said 89 GB). run_tools still goes to the web when the files have
        nothing, the question names something never indexed, or the best local hits miss the query's words.
        When the planner asked for search_files too, its web searches are a comparison ("my NPU vs the RK3588's"):
        only a web search with the same query as a file search goes (2026-12-02: the planner LoRA's 79 questions,
        three such comparisons had lost their web half). On a follow-up, text = "Earlier question: ...\nQuestion:
        ...", so the earlier question's names count ("Why does that save memory?" after JB_HEAD8).
        -> (calls, changed)"""
        if WEB_CUES.search(text) or not own_setup(text):
            return calls, False
        local = {json.dumps(c.get("arguments"), sort_keys=True) for c in calls if c.get("name") == "search_files"}
        out, changed = [], False
        for c in calls:
            if c.get("name") == "web_search" and (not local or json.dumps(c.get("arguments"), sort_keys=True) in local):
                c, changed = dict(name="search_files", arguments=dict(c.get("arguments") or {})), True
            out.append(c)
        seen, uniq = set(), []                       # web + files for the same query: once
        for c in out:
            key = (c["name"], json.dumps(c.get("arguments"), sort_keys=True))
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        return uniq, changed

    @staticmethod
    def useful_call(c, ncalls):
        """False for a planner query that can't find anything: no content words ("Why", 2026-11-29 turn 2), or one
        plain word next to other calls ("NPU" beside "half ladder"); identifiers / paths / numbers stay"""
        if c.get("name") == "read_file":
            return True
        q = str((c.get("arguments") or {}).get("query", ""))
        words = [w for w in re.findall(r"[a-z0-9_]{3,}", q.lower()) if w not in kb.STOP]
        if not words:
            return False
        return not (ncalls > 1 and len(words) == 1 and not re.search(r"[_/0-9]", q))

    # ---- tools
    def _searcher(self):
        if self.searcher is None:
            self.searcher = kb.Searcher()
        return self.searcher

    def _unseen_names(self, query):
        """names in the question (capitalized past the first word, inner capitals, digits / _) that no indexed chunk
        contains: the files cannot answer it (SearXNG, Canada, ...)"""
        s = self._searcher()
        out = []
        for i, raw in enumerate(re.findall(r"[A-Za-z0-9_.-]{3,}", query)):
            name = bool(re.search(r"[_0-9]", raw)) or any(c.isupper() for c in raw[1:]) or (raw[0].isupper() and i > 0)
            if not name:
                continue
            for t in re.findall(r"[a-z0-9_]{3,}", raw.lower()):
                if t not in kb.STOP and not s.db.execute("SELECT 1 FROM fts_vocab WHERE term=?", (t,)).fetchone():
                    out.append(raw)
                    break
        return out

    # not knowledge, the model's own earlier answers: saved chats (chat://; an earlier test chat's wrong answer came
    # back as a source and the model repeated it, 2026-11-28; this chat's turns come back through recall instead) and
    # agent session logs (runs/chat-agent-*: 2026-12-01 PC A/B, "What does JB_HEAD8 do?" got 4 old session.json
    # files as its sources and the 1.7B repeated their wrong "chunk decoder" answer) and this app's own tests (they
    # hold the eval questions verbatim: after the nightly index took test_search.py in, it took 2 of the top 4 for
    # "What does ETNA_ML_KEEP_IMAGE_CACHE do?" and 1 for "What does JB_HEAD8 do?", 2026-12-01)
    SEARCH_EXCLUDE = ("chat://*", "*/runs/chat-agent-*/*", "*/alta-npu/chat/test_*.py")
    # run captures (env.txt, summary.json, meta.txt, stdout ...) rank below the notes, not out: an identifier query's
    # keyword slots went to files that merely set the variable (2026-12-01, ETNA_ML_KEEP_IMAGE_CACHE), but a question
    # only a run answers still gets its run
    # web pages kept from earlier web searches (web://) too, since 2026-12-02: after the planner LoRA's live session
    # stored gcc.gnu.org's GOMP_SPINCOUNT pages, they held the name like the user's own note and took "What does
    # GOMP_SPINCOUNT do in Alta Chat?" (rank 1 -> out of the top 4); search_files is for the user's own files
    # the planner LoRA's generated data, eval results and sessions too, since 2026-12-16 (npu-llm/lora: made from these
    # questions, they were all 4 sources for "ETNA_ML_KEEP_IMAGE_CACHE" and 7 of the 10 reranked chunks for
    # "JB_HEAD8"); demoted, not excluded: excluding them reshuffled the candidates and cost "CPU cores Alta Chat
    # engine" its answer (test_search_eval.py), demoting kept it and cleared them from both top 4s
    SEARCH_DEMOTE = ("*/runs/*", "web://*", "*/npu-llm/lora/*")

    def search_files(self, query, question):
        s = self._searcher()
        hits = s.search(query, k=self.s["k_files"], exclude=self.SEARCH_EXCLUDE, demote=self.SEARCH_DEMOTE)
        if hasattr(s, "relevance"):                   # h["relevant"]: run_tools keeps only those (2026-12-03)
            s.relevance(question or query, hits)
        return [dict(kind="file", title=h["path"].replace(kb.HOME, "~") + ":%d" % h["line"],
                     ref=h["path"], line=h["line"], text=h["text"], relevant=h.get("relevant", True),
                     strong=h.get("strong"), tier=h.get("tier"), rerank=h.get("rerank"),
                     coverage=h.get("coverage")) for h in hits]

    def web_search(self, query, question, emit):
        if kb.SECRET.search(query):
            raise RuntimeError("the web query looks like it holds a secret: not sent")
        if self.s["web"] == "off":
            raise RuntimeError("web search is off (settings)")
        if self.s["web"] == "ask" and not (self.ask_web and self.ask_web(query)):
            raise RuntimeError("web search declined")
        res = self.web.search(query, n=6)
        if not res:
            return []
        emit("status", "Reading %d pages..." % min(len(res), self.s["fetch_pages"]))
        pages = res[:self.s["fetch_pages"]]
        texts = {}
        # pages that don't arrive in 25 s are skipped, the snippets stay (2026-11-29 NPU session, board in swap: the
        # timeout escaped as "3 (of 3) futures unfinished", the turn got no sources and the 1.7B said it can't browse)
        ex = cf.ThreadPoolExecutor(len(pages))
        futs = {ex.submit(self.web.fetch, p["url"]): p["url"] for p in pages}
        try:
            for f in cf.as_completed(futs, timeout=25):
                try:
                    texts[futs[f]] = f.result()
                except Exception:  # noqa: BLE001
                    pass
        except cf.TimeoutError:
            emit("status", "%d of %d pages too slow: using the search snippets" % (len(pages) - len(texts),
                                                                                    len(pages)))
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        passages = []
        for p in res:                                # the engine's snippet always (query-specific, often the answer)
            if p["snippet"]:
                passages.append(dict(kind="web", title=p["title"], ref=p["url"], text=p["snippet"], pos=0))
            t = texts.get(p["url"])
            if t:
                for j, (_, head, body) in enumerate(kb.chunk(t, True)[:40]):
                    passages.append(dict(kind="web", title=p["title"], ref=p["url"], text=body, pos=j + 1))
        threading.Thread(target=self._keep_pages, args=(texts,), daemon=True).start()
        if len(passages) > 1:
            try:
                sc = kb.rerank(question, [p["text"] for p in passages])
            except Exception:  # noqa: BLE001  - no reranker: the search engine's order, snippets first
                return sorted(passages, key=lambda p: p.get("pos", 9))[:self.s["k_web"]]
            # a page's top beats its bottom (release notes, news: newest first; "Mesa 6.4.2" came from the bottom of
            # the release notes page on 2026-11-28); jina-tiny's scores are small (0.01-0.2), so the bonus is too
            sc = [x + max(0.0, 0.03 - 0.005 * passages[i].get("pos", 9)) for i, x in enumerate(sc)]
            order = sorted(range(len(passages)), key=lambda i: -sc[i])
            out, used = [], set()
            for rnd in (0, 1):                       # each page's best passage first, then second ones: one page
                seen = {}                            # with a misleading snippet can't crowd out the others
                for i in order:                      # (2026-11-28: "6.4.2 release notes" x2 hid "Current: 26.3.1")
                    p = passages[i]
                    if i in used or seen.get(p["ref"]):
                        continue
                    if rnd == 0 or sum(1 for j in used if passages[j]["ref"] == p["ref"]) < 2:
                        seen[p["ref"]] = 1
                        used.add(i)
                        out.append(p)
                    if len(out) >= self.s["k_web"]:
                        return out
            return out
        return passages

    def _keep_pages(self, texts):
        """fetched pages go into the knowledge base (web://url, embedded later)"""
        try:
            db = kb.connect()
            for url, t in texts.items():
                if t and len(t) > 200:
                    kb.add_text(db, "web://" + url, t, tier=0)
            db.commit()
            db.close()
        except Exception:  # noqa: BLE001
            pass

    def read_file(self, path, question):
        fp = os.path.abspath(os.path.expanduser(path))
        if kb.denied(fp):
            raise RuntimeError("%s is on the private list: not read" % fp)
        try:
            st = os.stat(fp)
        except OSError as e:
            raise RuntimeError("cannot read %s: %s" % (fp, e.strerror))
        t = kb.read_text(fp, 4_000_000)
        if t is None:
            raise RuntimeError("%s is not a text file" % fp)
        parts = kb.chunk(t, os.path.splitext(fp)[1].lower() in kb.DOC_EXT)
        if not parts:
            return []
        if len(parts) > 3:                           # long file: the parts that fit the question best, in file order
            sc = kb.rerank(question, [b for _, _, b in parts][:200])
            keep = sorted(sorted(range(len(sc)), key=lambda i: -sc[i])[:3])
            parts = [parts[i] for i in keep]
        name = fp.replace(kb.HOME, "~")
        return [dict(kind="file", title="%s:%d" % (name, ln) + (" (%d bytes)" % st.st_size if i == 0 else ""),
                     ref=fp, line=ln, text=body) for i, (ln, _, body) in enumerate(parts)]

    def run_tools(self, calls, question, emit):
        sources, notes, done = [], [], set()
        for c in calls[:3]:
            name, args = c.get("name"), c.get("arguments") or {}
            q = str(args.get("query") or args.get("path") or question)
            if (name, q.lower()) in done:
                continue
            done.add((name, q.lower()))
            emit("tool", name, q)
            t = time.monotonic()
            try:
                if name == "search_files":
                    unseen = self._unseen_names(question)
                    local_style = [u for u in unseen if "_" in u or "/" in u]   # JB_HEAD8, a path: the web won't know
                    got = [] if unseen and not local_style else self.search_files(q, question)
                    junk = [h for h in got if not h.get("relevant", True)] \
                        if self.s.get("relevance", "on") == "on" else []
                    if junk:
                        # adapt to what is relevant (2026-12-03, Jordan: "the knowledge base shouldn't be so
                        # limited just to this space"): hits that don't answer the question (timer.h for "systemd
                        # timer", Newton's Opticks for "photosynthesis") never reach the model; with none left the
                        # web is next, or the model's own knowledge
                        got = [h for h in got if h not in junk]
                        if not got:
                            emit("tool_done", name, 0, "nothing relevant in the files (best was %s)" %
                                 junk[0]["title"].rsplit("/", 1)[-1])
                            if own_setup(question) or local_style:
                                notes.append("files: nothing relevant found")
                            if local_style or self.s["web"] == "off":
                                continue
                    if not got and local_style:
                        emit("tool_done", name, 0, "nothing found locally (%s)" % ", ".join(local_style[:3]))
                        notes.append("files: nothing found for %s" % ", ".join(local_style[:3]))
                        continue
                    if not got and self.s["web"] != "off":
                        why = ("never seen here: %s" % ", ".join(unseen[:3])) if unseen else \
                            "nothing relevant locally" if junk else "nothing found locally"
                        if not junk:
                            emit("tool_done", name, 0, why)
                            notes.append("files: %s" % why)
                        name = "web_search"
                        done.add((name, q.lower()))
                        emit("tool", name, q)
                        got = self.web_search(q, question, emit)
                elif name == "web_search":
                    try:
                        got = self.web_search(q, question, emit)
                    except RuntimeError as e:
                        emit("tool_done", name, 0, str(e))
                        notes.append("web: %s" % e)
                        name = "search_files"
                        emit("tool", name, q)
                        got = [h for h in self.search_files(q, question)
                               if h.get("relevant", True) or self.s.get("relevance", "on") != "on"]
                elif name == "read_file":
                    got = self.read_file(q, question)
                else:
                    emit("tool_done", name, 0, "unknown tool")
                    continue
            except Exception as e:  # noqa: BLE001
                emit("tool_done", name, 0, str(e))
                notes.append("%s failed: %s" % (name, e))
                continue
            emit("tool_done", name, len(got), "%.1f s" % (time.monotonic() - t))
            sources += got
            checked = self.s.get("relevance", "on") == "on" and got and got[0].get("strong") is not None
            weak = not any(h.get("strong") for h in got) if checked else self._coverage(q, got[:2]) < 0.6
            if name == "search_files" and got and self.s["web"] != "off" and not self._own_turn and \
                    not any(c.get("name") == "web_search" for c in calls) and weak:
                # 2026-12-03: with kb.relevance() the test is "no hit is a strong match" (the reranker sure, or a
                # name from the question in it); before, the best two hits' share of the query's words
                # the best local hits lack some of the query's words: they mention it in passing at most (SearXNG
                # in my own notes): the web too, listed after the local sources. Not for an own-setup question
                # without a web cue (_own_turn, the questions localize keeps local): the planner LoRA's second
                # live session (2026-12-02) got "JB_HEAD8 function" -> John Beebe's 8-Function Model and "memwatch
                # report last night" -> the ANSI C memwatch library this way, the web results ahead of the notes
                emit("tool", "web_search", q)
                t = time.monotonic()
                try:
                    w = self.web_search(q, question, emit)
                    emit("tool_done", "web_search", len(w), "%.1f s" % (time.monotonic() - t))
                    sources = sources[:-len(got)] + w + got   # the weak local hits after the web's
                except Exception as e:  # noqa: BLE001
                    emit("tool_done", "web_search", 0, str(e))
        return sources, notes

    @staticmethod
    def _coverage(query, hits):
        """the share of the query's content words (>= 3 letters) found in the hits (stems: the first 4+ letters);
        as in kb.search, a query that names something doesn't count kb.FILLER ("JB_HEAD8 function": 1 of 2 before)"""
        filler = kb.FILLER if kb._names(query) else ()
        words = [w for w in re.findall(r"[a-z0-9_]{3,}", query.lower()) if w not in kb.STOP and w not in filler]
        if len(words) < 2:
            return 1.0
        toks = set(re.findall(r"[a-z0-9_]{3,}", " ".join(h["text"].lower() for h in hits)))
        found = sum(1 for w in words if w in toks or any(t.startswith(w[:max(4, len(w) - 2)]) for t in toks))
        return found / len(words)

    # ---- the answer's context
    _query_words = ()
    _own_turn = False
    _follow = True
    _pinned_now = None

    def _sources_block(self, sources, budget):
        """the numbered sources within budget tokens. source_select "window" (default): one stretch per source, cut
        around the first query word; "optimize" (2026-12-01, opt-in): the sentences chosen across all sources by
        compaction.select(). PC A/B 2026-12-01 (1.7B Q8_0 greedy, same sources both arms, 2 runs): a tie overall
        (answer in view 15 vs 14 of 18, right fact in the reply 8 vs 8 of 22), better on follow-ups, worse on some
        lists. Memoized: compaction renders the same turn many times."""
        mode = self.s.get("source_select", "window")
        key = (mode, budget, self._query_words, tuple((s.get("title"), s.get("text")) for s in sources))
        memo = self.__dict__.setdefault("_block_memo", {})
        if key not in memo:
            text = (self._sources_block_select if mode == "optimize" else self._sources_block_window)(sources, budget)
            if len(memo) >= 16:
                memo.pop(next(iter(memo)))
            memo[key] = (text, [s.get("n") for s in sources])
        text, nums = memo[key]
        for s, n in zip(sources, nums):
            if n is None:
                s.pop("n", None)
            else:
                s["n"] = n
        return text

    # source_select "optimize": units = sentences / lines (long ones split, tiny ones merged). Concepts, all scaled by
    # the source's rank prior (1, 0.74, 0.59, ...):
    #  - each query word, per source, with diminishing returns (1, 1/2, 1/4 ... for its 1st, 2nd, 3rd unit): the
    #    best passages of each source get the pull, a list repeating the word does not take the budget (first PC
    #    A/B 2026-12-01: 45 lines of "26.x.y release notes" pushed out "Current release: 26.3.1");
    #  - content words and literals (paths, identifiers, versions; bare numbers less), counted once across the block,
    #    weighted by how often they appear in units that hit the query (first A/B: JSON number lines of a run log
    #    won over the line that answered);
    # +0.5 for a source's first unit (its title / heading); neighbours kept together earn ADJ (fewer "..." gaps)
    UNIT_WORDS, UNIT_MIN_TOK, ADJ, Q_DECAY = 40, 6, 0.4, 0.5
    Q_WEIGHT, Q_IDENT_WEIGHT, LEAD_BONUS, WORD_WEIGHT, LITERAL_WEIGHT, NUMBER_WEIGHT = 2.0, 3.0, 0.5, 0.15, 0.6, 0.25

    def _units(self, body):
        """text -> [[text, ends_line]] in order"""
        raw = []
        for line in body.split("\n"):
            parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", line) if p.strip()]
            for j, p in enumerate(parts):
                ws = p.split(" ")
                pieces = [" ".join(ws[a:a + self.UNIT_WORDS]) for a in range(0, len(ws), self.UNIT_WORDS)]
                for k, piece in enumerate(pieces):
                    raw.append([piece, j == len(parts) - 1 and k == len(pieces) - 1])
        out = []
        for txt, eol in raw:                          # a tiny unit (a heading, a code line) joins the next one
            if out and self.ntok(out[-1][0]) < self.UNIT_MIN_TOK:
                out[-1][0] += ("\n" if out[-1][1] else " ") + txt
                out[-1][1] = eol
            else:
                out.append([txt, eol])
        return out

    def _sources_block_select(self, sources, budget):
        heads, bodies = [], []
        for i, s in enumerate(sources, 1):
            heads.append("[%d] (from %s)" % (i, s["title"]))
            bodies.append(re.sub(r"[ \t]+", " ", s["text"]).strip())
        whole = "\n\n".join(h + "\n" + b for h, b in zip(heads, bodies))
        if self.ntok(whole) <= budget:                # everything fits: nothing to choose
            for i, s in enumerate(sources, 1):
                s["n"] = i
            return whole
        qstem = [(w, w[:max(4, len(w) - 2)], self.Q_IDENT_WEIGHT if re.search(r"[_\d]", w) else self.Q_WEIGHT)
                 for w in self._query_words if len(w) >= 3]
        stop = kb.STOP | compaction.STOP
        units, texts, weights, decay = [], [], {}, {}
        for r, b in enumerate(bodies):
            prior = 1.0 / (1.0 + 0.35 * r)
            for pos, (txt, eol) in enumerate(self._units(b)):
                toks = set(re.findall(r"[a-z0-9_]{3,}", txt.lower()))
                qs = {"Q%d:%s" % (r, w): wq * prior for w, st, wq in qstem if any(t.startswith(st) for t in toks)}
                weights.update(qs)
                decay.update(dict.fromkeys(qs, self.Q_DECAY))
                lits = {"L:" + x.lower() for x in compaction.literals(txt)} | \
                       {"L:" + m.group(0).lower() for m in re.finditer(r"\b[A-Z][A-Z0-9_]{2,}\b|\b\w+_\w+\b", txt)}
                words = {"W:" + t for t in toks if t not in stop and not t.isdigit()}
                units.append(dict(cost=self.ntok(txt) + 1, group=r, pos=pos, prior=prior, hit=bool(qs),
                                  link=prior * bool(qs), concepts=set(qs) | lits | words,
                                  bonus=prior * (self.LEAD_BONUS if pos == 0 else 0) + 0.05))
                texts.append((txt, eol))
        seen, hits, top = Counter(), Counter(), {}
        for u in units:
            for c in u["concepts"]:
                if c[0] != "Q":
                    seen[c] += 1
                    hits[c] += u["hit"]
                    top[c] = max(top.get(c, 0.0), u["prior"])
        for c, n in seen.items():
            base = self.WORD_WEIGHT if c[0] == "W" else \
                self.NUMBER_WEIGHT if re.fullmatch(r"L:[\d.,:/%-]+", c) else self.LITERAL_WEIGHT
            weights[c] = base * top[c] * (0.25 + 0.75 * hits[c] / n)
        last = {}
        for u in units:
            last[u["group"]] = u["pos"]

        def render(picked):
            by = {}
            for i in picked:
                by.setdefault(units[i]["group"], []).append(i)
            out, k = [], 0
            for r, idx in sorted(by.items()):
                k += 1
                sources[r]["n"] = k
                parts = ["... "] if units[idx[0]]["pos"] > 0 else []
                for a, i in enumerate(idx):
                    if a:
                        p = idx[a - 1]
                        if units[i]["pos"] == units[p]["pos"] + 1:
                            parts.append("\n" if texts[p][1] else " ")
                        else:
                            parts.append("\n... " if texts[p][1] else " ... ")
                    parts.append(texts[i][0])
                if units[idx[-1]]["pos"] < last[r]:
                    parts.append(" ...")
                out.append("[%d] (from %s)\n%s" % (k, sources[r]["title"], "".join(parts)))
            for r, s in enumerate(sources):
                if r not in by:
                    s.pop("n", None)
            return "\n\n".join(out)

        groups = sorted(set(u["group"] for u in units))
        room, text = budget, ""
        for _ in range(6):
            fixed = sum(self.ntok(heads[r]) + 6 for r in groups)       # header, separators, "..." markers
            cand = [i for i, u in enumerate(units) if u["group"] in groups]
            sel = compaction.select([units[i] for i in cand], max(0, room - fixed), weights=weights,
                                    adjacency=self.ADJ, decay=decay)
            self._last_selection = sel
            picked = [cand[j] for j in sel.picked]
            got = {}
            for i in picked:
                got[units[i]["group"]] = got.get(units[i]["group"], 0) + units[i]["cost"]
            thin = [r for r in groups if got.get(r, 0) < 20]           # a source with a scrap: not worth its header
            if thin and len(thin) < len(groups):
                groups = [r for r in groups if r not in thin]
                continue
            text = render(picked)
            over = self.ntok(text) - budget
            if over <= 0:
                return text
            room -= over + 2
        return text or render(picked)

    def _sources_block_window(self, sources, budget):
        out, used = [], 0
        # ~4 sources share the budget; the best one (they come best-first) gets a double share: 2026-11-29 turn 4,
        # the right incident note was [1] but its ~100 tokens stopped before the analysis, and the 1.7B answered from
        # [3] (another incident) instead
        k = max(1, min(len(sources), 4))
        shares = [2 if j == 0 and k > 1 else 1 for j in range(k)]
        for i, s in enumerate(sources, 1):
            per = max(80, budget * (shares[i - 1] if i <= k else 1) // sum(shares))
            head = "[%d] (from %s)" % (i, s["title"])
            body = re.sub(r"[ \t]+", " ", s["text"]).strip()
            room = min(per, budget - used) - self.ntok(head) - 4
            if room < 40:
                break
            ids = self.enc(body)
            if len(ids) > room:                       # cut where the query's words are, not from the start
                # the densest stretch of the query's words (kb.window_start, 2026-12-02): the first hit of the first
                # word started "How much free memory does the 1.7B model need?" at the chunk's last line ("model")
                # and cut "The 1.7B needs about 2.5 GB of free memory" off; the 1.7B then said 1.1 GB
                at = kb.window_start(body, self._query_words, int(len(body) * room / len(ids)))
                start = len(self.enc(body[:at])) if at > 0 else 0
                body = ("... " if start else "") + self.dec(ids[start:start + room]) + " ..."
            piece = head + "\n" + body
            out.append(piece)
            used += self.ntok(piece) + 2
            s["n"] = i
        return "\n\n".join(out)

    def release_models(self):
        """stop the search models (embed + rerank, ~165 MB) before the engine generates, when memory is short: every
        1.7B token reads its ~1.5 GB of weights, so any of them in swap costs seconds per token (agent session
        2026-11-28: 1027 ms per token at 1.6 GB free). The next search starts them again (~1-2 s each)."""
        mode = self.s.get("release_search_models", "auto")
        if mode == "never":
            return
        if mode == "auto":
            avail = -1
            for ln in open("/proc/meminfo"):
                if ln.startswith("MemAvailable:"):
                    avail = int(ln.split()[1]) // 1024
            if avail >= 2600:
                return
        for kind in ("embed", "rerank"):
            kb.stop_server(kind)

    def reply_text(self, t):
        if "reply" in t:
            return t["reply"]
        return self.clean(self.dec(t["reply_ids"])) if t.get("reply_ids") else ""

    # ---- the view sent to the model (compaction.py; the transcript self.turns is never changed)
    def messages(self):
        """the transcript in compaction.py's shape"""
        last = len(self.turns) - 1
        pack = self._packs().get(self.turns[-1]["pack"]) if self.turns and self.turns[-1].get("pack") else None
        msgs = [dict(role="system", content=pack.system(self.system) if pack else self.system)]
        for i, t in enumerate(self.turns):
            msgs.append(dict(role="user", content=t["user"], sources=t["sources"],
                             notes=t["notes"] if i == last else [], turn=i, pack=t.get("pack"),
                             above=t.get("above"), prev_q=t.get("prev_q")))
            if t["reply_ids"] is not None:
                txt = self.reply_text(t)
                msgs.append(dict(role="assistant", content=txt, orig=txt, ids=t["reply_ids"], turn=i))
        return msgs

    def _render_user(self, m):
        if m.get("prev_q"):                          # a follow-up whose last exchange is out of view: what "that" is
            m = dict(m)
            own = self.turns[m["turn"]]["user"] if isinstance(m.get("turn"), int) else ""
            c = m["content"]
            pre = "(This follows my earlier question: %s)\n" % m["prev_q"]
            m["content"] = c[:len(c) - len(own)] + pre + own if own and c.endswith(own) else pre + c
        if m.get("pack") and not m.get("sources"):   # cag.py: the notes are in the system message
            return "%s\n\nAnswer in two or three sentences from the notes above. If they do not answer the question, " \
                   "say so." % m["content"]
        if m.get("above") and not m.get("sources"):  # a follow-up whose sources are the last turn's (in view)
            return "%s\n\nUse the notes above to answer in two or three sentences." % m["content"]
        if m.get("sources"):
            # format B of the answer test (scratch answer_eval.py, 1.7B greedy, real sources): question first, then
            # "use these notes ... two or three sentences"; A ("cite like [1]") made it list the sources one by one
            return ("%s\n\nUse these notes to answer in two or three sentences:\n\n%s\n\nIf the notes do not answer the "
                    "question, say so." % (m["content"], self._sources_block(m["sources"], self._src_budget)))
        if m.get("notes"):
            return "%s\n\n(%s)" % (m["content"], "; ".join(m["notes"]))
        return m["content"]

    @staticmethod
    def _sig(m):
        return (m.get("content"), m.get("pack"), m.get("above"), m.get("prev_q"), tuple(m.get("notes") or []),
                tuple((x.get("title"), x.get("text")) for x in m.get("sources") or []))

    def _probe_source_spans(self, t, ids):
        """the topic probe (2026-12-03): this turn's sources as token spans of ids (the answer prompt) -> (spans,
        indices into t["sources"]); ([], []) when the current message can't be found exactly"""
        r, text = t.get("_render_now"), t.get("_render_text")
        if not r or text is None or not t.get("sources"):
            return [], []
        r = r[1]
        start = len(ids) - len(self.enc("assistant\n")) - 1 - len(r)
        enc = self.tk.encode("user\n" + text, add_special_tokens=False)
        if start < 0 or ids[start:start + len(r)] != r or [IM_START] + enc.ids + [IM_END] + self.enc("\n") != r:
            return [], []
        sh = len("user\n")
        marks = [(m.group(2), m.start()) for m in SOURCE_MARK.finditer(text)]
        tail = text.find("\n\nIf the notes do not answer")
        free = {}                                     # the block numbers its picks afresh: map back by title
        for i, x in enumerate(t["sources"]):
            free.setdefault(x.get("title"), []).append(i)
        spans, which = [], []
        for j, (title, st) in enumerate(marks):
            end = marks[j + 1][1] if j + 1 < len(marks) else (tail if tail > st else len(text))
            end = st + len(text[st:end].rstrip())
            tk = [k for k, (x, y) in enumerate(enc.offsets) if x >= st + sh and y <= end + sh and y > x]
            if tk and free.get(title):
                spans.append((start + 1 + tk[0], start + 2 + tk[-1]))
                which.append(free[title].pop(0))
        return spans[:24], which[:24]

    def render(self, msgs):
        """earlier user messages are re-sent exactly as they were rendered when they were new (their source excerpts
        depend on that turn's query words): the engine's cached prefix then covers the whole earlier exchange
        (2026-11-29 NPU session, follow-up turn 2: 583 of 607 tokens recomputed). Changed by compaction -> rendered
        afresh."""
        ids = []
        cur = len(self.turns) - 1
        for m in msgs:
            if m["role"] == "system":
                ids += self._msg("system", m["content"])
            elif m["role"] == "user":
                i = m.get("turn")
                t = self.turns[i] if isinstance(i, int) and 0 <= i < len(self.turns) else None
                sig = self._sig(m)
                if t is not None and i != cur and t.get("rendered") and t["rendered"][0] == sig:
                    ids += t["rendered"][1]
                    continue
                txt = self._render_user(m)
                if t is not None and t.get("response_format"):
                    txt += "\n\n" + t["response_format"]
                r = self._msg("user", txt)
                if t is not None and i == cur:
                    t["_render_now"] = (sig, r)
                    t["_render_text"] = txt               # the topic probe maps its sources to token spans
                ids += r
            else:                                     # the reply's own tokens while untouched: the engine's cache
                r = [x for x in m["ids"] if x != IM_END] if m.get("ids") and m["content"] == m.get("orig") else \
                    self.enc(m["content"])
                # with its role header, as the model generated it after "<|im_start|>assistant\n" (missing until
                # 2026-11-29: every follow-up showed the earlier reply unlabelled, and the cached prefix broke there)
                ids += [IM_START] + self.enc("assistant\n") + r + [IM_END] + self.enc("\n")
        return ids

    def build(self, ctx):
        """the chat slot's ids for the latest turn, through compaction.compact(): reply_room tokens are kept for the
        answer. recent_policy "clean" (default): a new topic gets only its own question and sources, a follow-up the
        last turn too, and older turns stay archived but out of view (the 1.7B copies any earlier text it sees into
        unrelated answers); "framework": recent turns by budget + the digest + the window index in view"""
        reply_room = min(self.max_new, max(160, ctx // 4))
        self._src_budget = self.s["sources_tokens"] or max(240, min(700, (ctx - reply_room) * 2 // 3))
        clean = self.s.get("recent_policy", "clean") == "clean"
        res = compaction.compact(
            self.messages(), lambda ms: len(self.render(ms)) + 3, self.ntok, ctx, reply_room,
            preserve=self.memory.preserve_text(self.turns[-1]["user"] if self.turns else None),
            archive=self.memory.archive,
            max_recent=(2 if self._follow else 1) if clean else None, digest=not clean, show_index=not clean,
            # a follow-up keeps the last exchange even when it is big (a 550-token RAG turn missed the 55% window
            # and "How was it fixed?" got answered with nothing in view, 2026-11-29): shrunk / clamped if it must
            recent_fraction=0.85 if clean and self._follow else 0.55)
        if res.compacted and self.logical_ctx > ctx:
            ids = self.render(res.messages)
            budget = min(144, ctx - len(ids) - 128)
            question = self.turns[-1]["user"]
            recall = self._semantic_memory(question, [], [], budget, self.dec(ids))
            if recall:
                current = next(m for m in reversed(res.messages) if m["role"] == "user")
                current["content"] = ("Earlier excerpts (quoted):\n" + self.dec(recall) + "\n" + current["content"])
                res.model_tokens = len(self.render(res.messages)) + 3
        self.last_compaction = res
        return self.render(res.messages) + [IM_START] + self.enc("assistant\n"), res

    # ---- one turn
    def turn(self, text, emit=lambda *a: None, gen_args=None, *, filename=None, format_code=False, display_user=None,
             image=None):
        """runs the whole turn; emit(kind, ...) for the UI; returns the reply text. image: an attached picture,
        dict(name, path, text) with text = vision.note() (2026-12-25): it is the turn's only source, no tools"""
        self.memory.cancel_bg()                     # a summary in idle time yields to the user
        with self.lock:
            self._emit = emit                       # cache events (planner + answer) go to this turn's listener
            ga = dict(temp=0.7, top_k=40, top_p=0.9, rep_pen=1.1, seed=int(time.time() * 1000) & 0x7FFFFFFF)
            ga.update(gen_args or {})
            t = dict(user=text.strip(), sources=[], notes=[], reply_ids=None)
            if display_user is not None:
                t["display_user"] = display_user
            img_src = None
            if image:                               # what the image classifier saw (vision.py) is the source
                t["image"] = dict(name=image["name"], path=image["path"], labels=list(image.get("labels") or []))
                img_src = dict(kind="image", title="the attached picture %s" % image["name"], ref=image["path"],
                               text=image["text"])
            if filename:
                t["response_format"] = (
                    f"Write the complete text of {filename}. Output only the file contents. "
                    "If you use a code fence, wrap the entire file in one fence."
                )
            elif format_code:
                t["response_format"] = "Put any multi-line code in fenced Markdown blocks with a language name."
            if not filename and not image and HANDOFF.fullmatch(text.strip()):
                return self._fixed_reply(t, "Got it.", emit)
            function_context = "" if image else self._function_context(text)
            if function_context:
                t["response_format"] = (t.get("response_format", "") + "\n" + function_context).strip()
            last = self.turns[-1] if self.turns else None
            if not function_context and not image and last and last.get("clarify") and self.s.get("check", "on") == "on" and \
                    (not QUESTION.match(text) or len(text.split()) <= 4) and \
                    not SMALLTALK.match(text) and not re.match(r"\s*(never ?mind|nvm|forget it|no|nope)\b", text, re.I):
                # the answer to a question asked back (certainty.py, 2026-12-03): one question with it, e.g. "What
                # does the ladder do? (the half ladder)"
                t["clarified"] = text.strip().rstrip("?.!")
                text = "%s (%s)" % (last["user"].strip(), t["clarified"])
                t["user"] = text
            self._query_words = tuple(w for w in re.findall(r"[a-z0-9_]{3,}", text.lower()) if w not in kb.STOP)
            n = len(self.turns)
            meta = bool(n and META.search(text)) and not image
            back = bool(n and BACKREF.search(text)) and not image
            # a follow-up ("why does that...") keeps the last turn verbatim; a back-reference ("you said earlier")
            # and a question about the chat get the recalled turn / the notes as a source instead
            self._follow = bool(n and FOLLOWUP.search(text)) and not (meta or back or TRANSFORM.match(text) or
                                                                      t.get("clarified") or image)
            mrem = REMEMBER.match(text)               # a pinned fact: compaction's PRESERVED FACTS (tools on or off)
            self._pinned_now = mrem.group(4).strip().rstrip(".") if mrem else None
            if self._pinned_now:
                self.memory.pin(self._pinned_now)
            calls = self.rules(text) if self.s["tools"] and not self._pinned_now and not image else []
            if function_context:
                calls = []
            if self._pinned_now:                      # "remember that ...": a fixed acknowledgement, no model call
                return self._fixed_reply(t, "Noted: %s. I'll keep that in mind." % you_form(self._pinned_now), emit)
            if meta and self.s.get("meta_answer", "list") == "list":
                # "what have we talked about?": the turns themselves, no model (2026-11-29 NPU session: the 1.7B's
                # summary of the notes was muddled and took 73 s)
                t["kind"] = "meta"
                emit("tool", "recall", "this chat so far")
                emit("tool_done", "recall", n, "the turns")
                return self._fixed_reply(t, self.overview(), emit)
            if meta:
                t["kind"] = "meta"
                t["sources"] = self.memory.notes_source()
                emit("tool", "recall", "this chat so far")
                emit("tool_done", "recall", len(t["sources"]), "the notes")
                calls = []
            elif back and calls is None:
                # two turns on one topic (a question + its follow-up) score alike, so the lead test refused both and
                # the question went to file search (2026-11-29 turn 8: 0.640 vs 0.618): then both come back
                rec = self.memory.recall(text, n, min_sim=0.5, lead=0.03) or \
                    self.memory.recall(text, n, k=2, min_sim=0.55, lead=0.0)
                if rec:
                    rec.sort(key=lambda r: int(r["ref"].rsplit("/", 1)[1]))   # in chat order: the question first
                    emit("tool", "recall", "earlier in this chat")
                    emit("tool_done", "recall", len(rec), ", ".join(r["title"].split("(")[-1].rstrip(")")
                                                                    for r in rec))
                    t["sources"], calls = rec, []
            pointer = certainty.dangling(text, n) if self.s.get("check", "on") == "on" and not self._pinned_now \
                and not image else None
            if pointer:
                # the first message points at something it doesn't name ("Why does it hang?"): ask, don't guess
                t["clarify"] = "dangling"
                emit("certainty", dict(level="ask", why='"%s" refers to nothing yet' % pointer.lower()))
                return self._fixed_reply(t, 'What does "%s" refer to? Tell me what you\'re asking about and I\'ll '
                                            'look it up.' % pointer.lower(), emit)
            pack = None
            self._own_turn = False                    # set below: an own-setup question without a web cue
            if calls is None and self.s.get("packs", "on") == "on":
                # cag.py: a question one topic pack clearly covers is answered from it (no planner, no search); a
                # follow-up stays with its turn's pack
                prev = self.turns[-1] if self.turns else None
                if self._follow and prev and prev.get("pack"):
                    pack, score = self._packs().get(prev["pack"]), 1.0
                    miss = pack.missing(text, names_only=True) if pack else []
                else:
                    pack, score = self._packs().match(text, prefer=prev.get("pack") if prev else None)
                    miss = pack.missing(text) if pack else []
                if pack and miss:
                    # the pack matched by topic but never mentions what is asked (2026-12-02 PC A/B: GOMP_SPINCOUNT,
                    # "which CPU cores" took the Alta Chat pack and every arm made an answer up): the normal tools
                    emit("tool", "notes", pack.title)
                    emit("tool_done", "notes", 0, "they don't mention %s: searching instead" % ", ".join(miss[:3]))
                    pack = None
                if pack:
                    t["pack"] = pack.id
                    emit("tool", "notes", pack.title)
                    emit("tool_done", "notes", 1, "topic notes, %d tokens (match %.2f)" % (pack.tokens, score))
                    calls = []
            if calls is None:
                emit("status", "Choosing tools...")
                q, follow = text, False
                if self._follow and len(text.split()) <= 12:   # "why does that ...?": give the planner the topic
                    q, follow = "Earlier question: %s\nQuestion: %s" % (self.turns[-1]["user"][:200], text), True
                if self.planner == "rules":
                    calls, raw, secs = self.route_rules(text), "(rules)", 0.0
                else:
                    calls, raw, secs = self.plan(q)
                seen, uniq = set(), []
                for c in calls:                       # duplicates, and a follow-up's literal text as a query
                    key = (c.get("name"), json.dumps(c.get("arguments"), sort_keys=True))
                    lit = follow and str((c.get("arguments") or {}).get("query", "")).strip().lower() == \
                        text.strip().lower()
                    if key not in seen and not (lit and len(calls) > 1) and self.useful_call(c, len(calls)):
                        seen.add(key)
                        uniq.append(c)
                calls = uniq
                if self.planner != "rules":
                    calls, moved = self.localize(calls, q)          # q: with the earlier question on a follow-up
                    self._own_turn = own_setup(q) and not WEB_CUES.search(q)
                    if moved:
                        raw += "  [own setup, no web cue: web_search -> search_files]"
                if t.get("clarified") and self.s["tools"]:
                    # the answer to a question asked back is about the user's own things: always look, and look
                    # for what it names (2026-12-03 NPU session: "What does the ladder do? (the step6f one)" ->
                    # the planner chose no tools, and the 1.7B explained "Step Six Forward" in Python)
                    extra = [w for w in re.findall(r"[\w.-]+", t["clarified"])
                             if w.lower() not in certainty.VAGUE and len(w) >= 2]
                    calls = [c for c in calls if c.get("name") != "web_search"] or \
                        [dict(name="search_files", arguments=dict(query=text))]
                    for c in calls:
                        a = c.get("arguments") or {}
                        if c.get("name") == "search_files":
                            miss = [w for w in extra if w.lower() not in str(a.get("query", "")).lower()]
                            a["query"] = " ".join(miss + [str(a.get("query", ""))]).strip()
                            c["arguments"] = a
                    raw += "  [answer to a question asked back: search files for %s]" % " ".join(extra)
                emit("plan", calls, raw, secs)
            if n and calls and not (meta or back) and not SMALLTALK.match(text):
                # a new question very close to an earlier turn: that turn as an extra source (strict: it bleeds)
                rec = self.memory.recall(text, n - 1 if self._follow else n, min_sim=0.75, lead=0.08)
                if rec:
                    emit("tool", "recall", "earlier in this chat")
                    emit("tool_done", "recall", len(rec), "turn %s" % ", ".join(r["title"].split()[-1].rstrip(")")
                                                                               for r in rec))
                    t["sources"] += rec
            if calls:
                qw = [w for c in calls for w in re.findall(r"[a-z0-9_]{3,}", str((c.get("arguments") or {}).get(
                    "query", "")).lower()) if w not in kb.STOP]
                self._query_words = tuple(dict.fromkeys(qw + list(self._query_words)))
                got, t["notes"] = self.run_tools(calls, text, emit)
                amb = certainty.ambiguous(text, [x for x in got if x.get("kind") != "web"]) \
                    if self.s.get("check", "on") == "on" and not self._follow and not t.get("clarified") else None
                if amb:
                    # "the ladder" and the files hold several (2026-12-03): ask which one before writing an answer
                    t["clarify"], t["sources"] = "ambiguous", t["sources"] + got
                    emit("sources", t["sources"])
                    t["certainty"] = "ask"
                    emit("certainty", dict(level="ask", why="several %ss match" % amb[0]))
                    return self._fixed_reply(t, certainty.ask_text(*amb), emit)
                if self._follow and self.turns and got:
                    # the same passages as the last turn's (in view above): not again; the cached prefix covers them
                    prev = {(x.get("ref"), x.get("line"), x.get("text")) for x in self.turns[-1]["sources"]}
                    keep = [x for x in got if (x.get("ref"), x.get("line"), x.get("text")) not in prev]
                    if len(keep) < len(got):
                        emit("tool_done", "dedupe", len(got) - len(keep), "already in view from the last turn")
                        t["above"] = not keep
                        t["_deduped"] = [x for x in got if x not in keep]
                        got = keep
                t["sources"] += got
            if img_src:
                t["sources"].insert(0, img_src)
            self.turns.append(t)
            ids, res = self.build(self.be.ctx(0))
            if self._follow and len(self.turns) >= 2 and not any(
                    m["role"] == "user" and m.get("turn") == len(self.turns) - 2 for m in res.messages):
                # the last exchange did not fit in view (a 600-token RAG turn + its reply, 1.7B 2026-11-29 turn 4:
                # "Why does that save memory?" drifted to thread pinning): its sources back in, and the question
                # this one follows named in it
                if t.get("_deduped"):
                    t["sources"] = t["_deduped"] + t["sources"]
                    t["above"] = False
                t["prev_q"] = re.sub(r"\s+", " ", self.turns[-2]["user"]).strip()[:200]
                ids, res = self.build(self.be.ctx(0))
            t.pop("_deduped", None)
            if res.compacted:
                emit("compaction", res)
            emit("sources", ([pack.source()] if pack else []) + t["sources"])
            auto = None
            if self.tuner is not None:
                # Auto settings (autotune.py, 2026-12-02): picked from what this turn turned out to be, after the
                # tools ran
                prev = self.turns[-2] if len(self.turns) >= 2 else None
                grounded = bool(t["sources"] or pack or t.get("above") or
                                (self._follow and prev and (prev.get("sources") or prev.get("pack"))))
                kind, picked, why = self.tuner.pick(text + (" code" if function_context else ""), grounded, self.be.ctx(0) - len(ids) - 1,
                                                    SMALLTALK.match(text), TRANSFORM.match(text))
                ga.update({k: v for k, v in picked.items() if not k.startswith("_")})
                auto = dict(kind=kind, picked=picked, why=why)
                t["auto"] = kind
                emit("autotune", kind, picked, why)
            # the topic probe (jb_prefill --probe, 2026-12-03): the sources scored after PREFILL, each reply sentence
            # when it ends; a sentence that leaves the question (subject < drift_cut, not the first) stops the reply.
            # Sources it reads as off the question (_probe_drops) stop the first pass a token in: the answer is
            # written again without them (the engine's cached prefix covers the prompt up to the first one dropped)
            probe = bool(getattr(self.be, "probe", None)) and self.s.get("probe", "on") == "on"
            # Sentence relevance can misread source code and open-ended answers as topic changes.
            dc = self.s.get("drift_cut", 0.1) if (t["sources"] or pack) and not autotune.CODE.search(text) else 0
            want_new, dropped = ga.pop("max_new", self.max_new), []
            for attempt in (0, 1):
                reply, cut, cutwhy, drop = [], [None], [None], []
                self._pn += 1
                P = "%s-%d." % (self._ptag, self._pn)
                sp = SentenceProbe(len(ids)) if probe else None
                src_spans, src_which = self._probe_source_spans(t, ids) if probe else ([], [])
                t["probe"] = dict(sources=len(src_spans), sentences=sp.sent) if probe else None
                toks, info = self._answer(t, ids, pack, ga, auto, emit, want_new, attempt, reply, cut, cutwhy, drop,
                                          sp, src_spans, src_which, P, dc)
                if toks is None:
                    return info
                if cutwhy[0] != "drop":
                    break
                dropped = [t["sources"][i] for i in drop]
                t["sources"] = [x for i, x in enumerate(t["sources"]) if i not in set(drop)]
                emit("tool", "probe", "Left out %d source%s the model read as off the question: %s" % (
                    len(dropped), "" if len(dropped) == 1 else "s", "; ".join(x.get("title", "?") for x in dropped)))
                ids, res = self.build(self.be.ctx(0))
                emit("sources", ([pack.source()] if pack else []) + t["sources"])
            if dropped:
                info["probe_dropped"] = [x.get("title") for x in dropped]
            if cut[0] is not None:
                k = cut[0]
                if cutwhy[0] == "loop" and k < len(toks) and self.dec([toks[k]]).strip() in (".", "!", "?", ".)", ".\""):
                    k += 1                            # the run started on the sentence's full stop: keep it
                toks = toks[:k]
                info["drift_cut" if cutwhy[0] == "drift" else "loop_cut"] = True
            if sp is not None:                        # the last sentence (no break after it yet), then only the kept
                rest = sp.finish(self.dec(toks)) if cut[0] is None else []
                if rest:
                    try:
                        self._plog_spans(P + "end", t, rest)
                        for x, tr in zip(rest, self.be.score(0, P + "end", [(x["ta"], x["tb"]) for x in rest])):
                            x["subject"], x["support"] = _sig(tr[1]), _sig(tr[2])
                    except Exception:  # noqa: BLE001
                        pass
                    for x in rest:                    # a last sentence that drifted: trimmed after the fact
                        if dc and x["i"] > 0 and x["subject"] is not None and x["subject"] < dc:
                            toks = toks[:sp.sent[x["i"] - 1]["tb"] - sp.base]
                            info["drift_cut"] = True
                            break
                kept = len(self.dec(toks))
                sp.sent[:] = [x for x in sp.sent if x["a"] < kept]
                info["probe"] = dict(sources=[t["sources"][i].get("probe") for i in src_which],
                                     sentences=[(x["subject"], x["support"]) for x in sp.sent], drift_cut=cutwhy[0] == "drift",
                                     dropped=info.get("probe_dropped", []))
                self._plog(dict(tag=P + "turn", kind="turn", q=t.get("user"), reply=self.clean(self.dec(toks)),
                                kept_sentences=len(sp.sent), drift_cut=bool(info.get("drift_cut")),
                                loop_cut=bool(info.get("loop_cut")), dropped=info.get("probe_dropped", [])))
            if self.logical_ctx > self.be.ctx(0) and not (cutwhy[0] or info.get("drift_cut")):
                budget = self.logical_ctx - len(ids) - 1
                if not auto:
                    budget = min(budget, want_new)
                toks, info = self._continue_answer(t, ids, ga, auto, emit, budget, toks, info)
                if toks is None:
                    return info
            if auto:
                end = info.get("end")
                self.tuner.observe(auto["kind"], len(toks), end[1] if end else "", cut[0] is not None,
                                   auto["picked"])
            t["reply_ids"] = toks
            if "_render_now" in t:
                t["rendered"] = t.pop("_render_now")
            if pack:
                self._cache_event(0, "saved", self.cache.after(0))
            emit("end", info, len(ids))
            raw_reply = self.dec(toks)
            if filename:
                emit("file_content", raw_reply)
                end = info.get("end")
                if end and end[1] == "stop" and not (info.get("loop_cut") or info.get("drift_cut")):
                    t["attachment"] = dict(name=filename, raw=raw_reply)
            if pack:
                t["pack_source"] = pack.source()
            reply_text = self.clean(raw_reply)
            note = self._check_reply(t, pack, reply_text, text, emit)
            self._save_turn(emit)
            if self.model_notes:
                self.memory.start_summary(ids, toks)  # waits for the lock: runs once this turn has returned
            return reply_text + ("\n\n" + note if note else "")

    def _function_context(self, question):
        match = FUNCTION_EDIT.search(question)
        if not match:
            return ""
        requested_language = re.search(r"\bin\s+(python|c\+\+|cpp|javascript|typescript|rust|java|go|bash)(?!\w)",
                                       question, re.I)
        aliases = {"c++": "cpp", "py": "python", "js": "javascript", "ts": "typescript", "sh": "bash"}
        symbol = match[1].strip("`")
        name = re.compile(r"\b" + re.escape(symbol) + r"\s*\(")
        for turn in reversed(self.turns[-4:]):
            if HANDOFF.fullmatch(turn["user"].strip()):
                continue
            parts = re.split(r"(?m)^\s*```", self.reply_text(turn))
            for block in parts[1::2]:
                language, _, code = block.partition("\n")
                if requested_language:
                    wanted = requested_language[1].lower()
                    lang = language.strip().lower()
                    if aliases.get(wanted, wanted) != aliases.get(lang, lang):
                        continue
                hit = name.search(code)
                if hit:
                    line = code.rfind("\n", 0, hit.start()) + 1
                    # Keep the function opening verbatim, plus nearby helper declarations.
                    declarations = [ln for ln in code[:line].splitlines()
                                    if re.match(r"^\w[^;{}]*\([^;{}]*\)\s*\{", ln)]
                    snippet = self.dec(self.enc("\n".join(declarations))[-64:]) + "\n" + self.dec(self.enc(code[line:])[:96])
                    return ("Continue the existing %s function in %s using the code below.\n```%s\n%s\n```"
                            % (symbol, language.strip() or "the same language", language.strip(), snippet.strip()))
        return ""

    def _semantic_memory(self, question, tail, earlier, budget, visible=""):
        """Reread bounded passages, including those sharing no words with the current question."""
        if budget < 24 or self.cancelled():
            return []
        width = min(80, budget - 12)
        remaining = self.logical_ctx
        passages = []
        seen = set()
        def collect(label, tokens, topic=""):
            nonlocal remaining
            if remaining <= 0:
                return
            tokens = tokens[-remaining:]
            remaining -= len(tokens)
            for start in range(0, len(tokens), width):
                span = tokens[start:start + width]
                body = self.dec(span).strip()
                if body and body not in seen and body not in visible:
                    seen.add(body)
                    passages.append((label, (topic + "\n" + body).strip(), span))

        collect("Earlier in this answer", earlier)
        # A long current message can itself be shortened by hard_clamp.
        collect("User", self.enc(question))
        for turn in reversed(self.turns[:-1]):
            if remaining <= 0:
                break
            collect("User", self.enc(turn["user"]))
            collect("Assistant", turn.get("reply_ids") or self.enc(self.reply_text(turn)), turn["user"][:100])
        if not passages:
            return []
        query = question if len(question) <= 270 else question[:100] + " ... " + question[-160:]
        if tail:
            query += "\n" + self.dec(tail[-32:])[-120:]
        scores = []
        try:
            for start in range(0, len(passages), 16):
                if self.cancelled():
                    return []
                scores.extend(kb.rerank(query, [body for _, body, _ in passages[start:start + 16]]))
        except (RuntimeError, OSError, ValueError):
            return []
        if not scores:
            return []
        # Short transcript answers score much lower than reference documents. Accept
        # a weaker hit only when it stands out against the rest of this transcript.
        baseline = sorted(scores)[(len(scores) - 1) // 2]
        cutoff = min(kb.RELEVANT, max(0.01, baseline + 0.01))
        out = []
        for idx in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
            if scores[idx] < cutoff:
                break
            label, _, span = passages[idx]
            entry = self.enc(label + ": ") + [x for x in span if x not in (IM_START, IM_END)] + self.enc("\n")
            if len(out) + len(entry) <= budget:
                out.extend(entry)
        return out

    def _recall_passage(self, earlier, tail, question, budget):
        """Return one exact transcript span matching the recent output or original request."""
        if budget < 8:
            return []
        recent = set(compaction.terms(self.dec(tail[-96:])))
        requested = set(compaction.terms(question))
        query = recent | requested
        if not query:
            return []
        passages = []
        frequency = {}
        def collect(tokens):
            # Overlap windows so declarations crossing a boundary can be recovered whole.
            for start in range(0, len(tokens), max(1, budget // 2)):
                span = tokens[start:start + budget]
                matches = query.intersection(compaction.terms(self.dec(span)))
                if matches:
                    passages.append((span, matches))
                    for word in matches:
                        frequency[word] = frequency.get(word, 0) + 1
                if start + budget >= len(tokens):
                    break

        collect(earlier)
        remaining = max(0, self.logical_ctx - len(earlier) - len(tail))
        for turn in reversed(self.turns[:-1]):
            if remaining <= 0 or not (self._follow or BACKREF.search(question) or FUNCTION_EDIT.search(question)):
                break
            for tokens in (turn.get("reply_ids") or [], self.enc(turn["user"])):
                count = min(remaining, len(tokens))
                if count:
                    collect(tokens[-count:])
                    remaining -= count
        if not passages:
            return []
        def score(item):
            span, matches = item
            weight = sum((2 if word in recent else 1) / frequency[word] for word in matches)
            return weight, len(span)
        return max(passages, key=score)[0]

    def _continue_answer(self, t, ids, ga, auto, emit, budget, toks, info):
        """Roll the assistant prefix while keeping the compacted input and full transcript."""
        end = info.get("end")
        room = self.be.ctx(0) - len(ids) - 1
        if not end or room < 2:
            return toks, info
        total_ms = end[2] * end[3]
        marker = self.enc("\n[...]\n")
        while end[1] in ("length", "context") and toks and len(toks) < budget:
            if self.cancelled():
                end = ("END", "user", *end[2:])
                break
            retain = room // 2
            prefix = toks
            if len(toks) > retain:
                head = retain // 4
                tail = retain - head - len(marker)
                if tail > 0:
                    earlier = toks[:-tail]
                    # A retrieved passage may come from a previous speaker. Delimit it from
                    # the live assistant tail and keep control tokens out of recalled content.
                    label = self.enc("\n[Transcript excerpt]\n")
                    passage = self._semantic_memory(t["user"], toks[-tail:], earlier, head - len(label), self.dec(ids))
                    if not passage:
                        passage = self._recall_passage(earlier, toks[-tail:], t["user"], head - len(label))
                    if passage:
                        prefix = label + [x for x in passage if x not in (IM_START, IM_END)] + marker + toks[-tail:]
                    else:
                        digest = compaction.salient_excerpt(self.dec(earlier), head * 4)
                        prefix = self.enc(digest)[:head] + marker + toks[-tail:]
                else:
                    prefix = toks[-retain:]
            prompt = ids + prefix
            remaining = min(budget - len(toks), room - len(prefix))
            before = len(toks)
            cut, why = [None], [None]
            chunk, result = self._answer(t, prompt, None, ga, auto, emit, remaining, 1, toks,
                                         cut, why, [], None, [], [], "", 0)
            if chunk is None:
                return None, result
            end = result["end"]
            total_ms += end[2] * end[3]
            if why[0] == "loop":
                toks = toks[:cut[0]]
                info["loop_cut"] = True
                break
            if len(toks) == before:
                break
        info["end"] = ("END", end[1], len(toks), total_ms / max(1, len(toks)), end[4])
        return toks, info

    def _probe_drops(self, t, which):
        """the topic probe's source head (2026-12-03): the file hits it scores off the question (p < drop_cut) while
        another of this turn's sources scores 0.5 or more. A hit the reranker is sure of (0.10+, the relevance gate's
        own mark) stays; web pages and recalled turns stay (the probe was trained on file hits). Out of fold on 629
        questions (PROBE-PLAN.md): of the 275 off-topic hits the relevance gate let through it leaves out 42, and 13
        of its 437 good ones (no reranker exemption: 58 and 23)"""
        dc = self.s.get("drop_cut", 0.05)
        ps = [(i, t["sources"][i].get("probe")) for i in which]
        if not dc or not ps or max(p or 0.0 for _, p in ps) < 0.5:
            return []
        return sorted(i for i, p in ps if p is not None and p < dc and t["sources"][i].get("kind") == "file"
                      and (t["sources"][i].get("rerank") or 0.0) < 0.10)

    def _plog(self, rec):
        """one line of the probe log's texts (only when the engine keeps the features: --probe-log)"""
        if not (getattr(self.be, "probe", None) or {}).get("log"):
            return
        try:
            os.makedirs(os.path.dirname(PROBE_LOG_TEXTS), mode=0o700, exist_ok=True)
            fd = os.open(PROBE_LOG_TEXTS, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a") as f:
                f.write(json.dumps(dict(rec, t=round(time.time(), 3)), ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _plog_spans(self, tag, t, xs):
        self._plog(dict(tag=tag, kind="sentence", q=t.get("user"), i=[x["i"] for x in xs],
                        spans=[(x["ta"], x["tb"]) for x in xs], texts=[x["text"] for x in xs]))

    def _answer(self, t, ids, pack, ga, auto, emit, want_new, attempt, reply, cut, cutwhy, drop, sp, src_spans,
                src_which, P, dc):
        """one generation pass of the answer -> (toks, info); (None, partial reply text) after an engine error.
        cut / cutwhy / drop are filled while it streams. SCORE tags start with P (this pass's)"""
        def probe_event(tag, triples):
            if sp is None or not tag.startswith(P):                 # an earlier pass's answer
                return
            tag = tag[len(P):]
            if tag == "src":
                for i, tr in zip(src_which, triples):
                    t["sources"][i]["probe"] = _sig(tr[0])
                if attempt == 0 and cut[0] is None:
                    drop[:] = self._probe_drops(t, src_which)
                    if drop:
                        cut[0], cutwhy[0] = 0, "drop"
                        try:
                            self.be.stop()
                        except Exception:  # noqa: BLE001
                            pass
                return
            x = sp.by_tag.get(tag)
            if x is None or not triples:
                return
            x["subject"], x["support"] = _sig(triples[0][1]), _sig(triples[0][2])
            if dc and x["i"] > 0 and x["subject"] is not None and x["subject"] < dc and cut[0] is None:
                # cut right after the last kept sentence: a list number between them ("2.") goes too (the
                # first live stop, 2026-12-03, ended the reply on a dangling "2.")
                cut[0], cutwhy[0] = sp.sent[x["i"] - 1]["tb"] - sp.base, "drift"
                try:
                    self.be.stop()
                except Exception:  # noqa: BLE001
                    pass

        lines = autotune.LineLoop(self.is_nl)         # near-copy line loops (2026-12-10)

        def on(kind, *a):
            if kind == "SCORES":
                probe_event(*a)
                return
            if kind == "TOK":
                reply.append(a[0])
                if sp is not None and cut[0] is None:
                    for x in sp.feed(self.dec(reply)):
                        self._plog_spans(P + x["tag"], t, [x])
                        try:
                            self.be.score_send(P + x["tag"], [(x["ta"], x["tb"])])
                        except Exception:  # noqa: BLE001
                            pass
                if auto and cut[0] is None:
                    k = autotune.find_loop(reply)
                    if k is None:
                        k = lines.feed(reply)
                    if k is not None:                 # a runaway loop: stop the engine, keep one copy
                        cut[0], cutwhy[0] = k, "loop"
                        try:
                            self.be.stop()
                        except Exception:  # noqa: BLE001
                            pass
                emit("token", self.clean(self.dec(reply if cut[0] is None else reply[:cut[0]])))
            elif kind == "PREFILL":
                emit("prefill", *a)
                if src_spans:
                    self._plog(dict(tag=P + "src", kind="source", q=t.get("user"), attempt=attempt, spans=src_spans,
                                    texts=[self.dec(ids[a:b]) for a, b in src_spans],
                                    titles=[t["sources"][i].get("title") for i in src_which],
                                    rerank=[t["sources"][i].get("rerank") for i in src_which]))
                    try:
                        self.be.score_send(P + "src", src_spans)
                    except Exception:  # noqa: BLE001
                        pass

        try:
            max_new = min(want_new, self.be.ctx(0) - len(ids) - 1)
            if attempt == 0:
                self.release_models()
                if pack:                              # the pack's system message: saved once, swapped back in
                    self._cache_event(0, *self.cache.prepare(0, self._msg("system", pack.system(self.system))))
            return self.be.gen(0, ids, max_new, on_event=on, **ga)
        except Exception as e:  # noqa: BLE001
            t["reply_ids"] = list(reply)
            t.pop("_render_now", None)
            emit("error", str(e))
            return None, self.dec(reply)

    def _check_reply(self, t, pack, reply, question, emit):
        """certainty.check() on the reply against what it was given (this turn's sources, the pack, and on a follow-up
        the last turn's): the level goes to the UI (emit "certainty"); a note for the reader when it is not sure. The
        note is shown, not kept in the reply's tokens: the 1.7B copies earlier replies' wording into new answers.
        When the sources don't hold the answer, the note asks for more context and the next short message is taken
        as that (t["clarify"])"""
        if self.s.get("check", "on") != "on" or not reply.strip():
            return ""
        if t.get("image"):
            return self._check_image_reply(t, reply, emit)
        texts = [x.get("text", "") for x in t["sources"]] + ([pack.text] if pack else [])
        last = self.turns[-2] if len(self.turns) >= 2 else None
        if self._follow and last:
            texts += [x.get("text", "") for x in last.get("sources") or []]
            lp = self._packs().get(last["pack"]) if last.get("pack") else None
            texts += [lp.text] if lp else []
        res = certainty.check(reply, texts, question)
        pr = t.get("probe")
        if pr and texts and res["level"] in ("sure", "unsure"):
            # the topic probe's support head (2026-12-03): sentences the notes don't back. It only lowers the level
            # (91% of the sentences it flags at p < 0.2 were unsupported for the judge; AUC per reply 0.88 vs 0.60)
            scored = [x for x in pr["sentences"] if x.get("support") is not None]
            low = [x for x in scored if x["support"] < self.s.get("unsupported_cut", 0.2)]
            res = dict(res, probe=dict(scored=len(scored), unsupported=[x["text"] for x in low]))
            if low:
                res.update(level="unsure", why="%d of %d sentences aren't backed by the sources" % (
                    len(low), len(scored)))
        if res["level"] == "unchecked" and own_setup(question) and not SMALLTALK.match(question):
            # about the user's own setup, and nothing from the notes: the model's general knowledge can't know it
            res = dict(res, level="unsure", why="about your setup, answered without your notes")
        t["certainty"] = res["level"]
        emit("certainty", res)
        if res["level"] == "dont_know":
            t["clarify"] = "context"
            note = "I couldn't find this in the sources. Can you tell me more: where it is, or what it's part of?"
        elif res["level"] == "unsure" and res["why"].startswith("about your setup"):
            t["clarify"] = "context"
            note = ("Not sure: I answered this without anything from your notes. Can you tell me more: where it is, "
                    "or what it's part of?")
        elif res["level"] == "unsure" and res["missing"]:
            note = "Not sure: the sources don't mention %s." % ", ".join(res["missing"][:3])
        elif res["level"] == "unsure" and res.get("probe", {}).get("unsupported"):
            u = res["probe"]["unsupported"]
            note = "Not sure: the sources don't back %s: \u201c%s\u201d" % (
                "this part" if len(u) == 1 else "these %d parts" % len(u), _short(u[0]))
        elif res["level"] == "unsure" and res["why"].startswith("it gives"):
            t["clarify"] = "context"
            what = {"number": "a number", "name": "a name"}.get(certainty.wants(question), "the specifics")
            note = ("Not sure: the sources I found don't give %s. If you can tell me more (where it is, or what it's "
                    "part of), I'll look again." % what)
        elif res["level"] == "unsure":
            note = "Not sure: this is partly a guess; the sources may not say."
        else:
            note = ""
        t["note"] = note
        return note

    def _check_image_reply(self, t, reply, emit):
        """a picture turn (vision.py): sure when the reply names one of the classifier's guesses (the whole label or
        its last word: "retriever"), else a note with the guesses. certainty.check() looks for names and numbers,
        which "a golden retriever" has none of, and its "tell me where it is" makes no sense for a picture"""
        labels = t["image"].get("labels") or []
        low = reply.lower()
        hit = [lab for lab in labels if lab.lower() in low or
               (len(lab.split()[-1]) >= 4 and re.search(r"\b%s" % re.escape(lab.split()[-1].lower()), low))]
        res = dict(level="sure" if hit else "unsure", specifics=[], missing=[],
                   why=("it names the classifier's \u201c%s\u201d" % hit[0]) if hit else
                   "it names none of the image classifier's guesses")
        t["certainty"] = res["level"]
        emit("certainty", res)
        t["note"] = "" if hit or not labels else "Not sure: the image classifier's guesses were %s." % ", ".join(labels)
        return t["note"]

    def _packs(self):
        if self.packs is None:
            ctx = self.be.ctx(0)
            reply_room = min(self.max_new, max(160, ctx // 4))
            budget = self.s.get("pack_tokens") or max(200, min(1200, (ctx - reply_room) // 2))
            self.packs = cag.Packs(self.ntok, budget)
        return self.packs

    def _cache_event(self, slot, status, info=None):
        if status and (status != "saved" or info):
            self.cache_log.append((slot, status, info))
            if self._emit:
                self._emit("cache", slot, status, info)

    def _fixed_reply(self, t, text, emit):
        """a reply written without the model (an acknowledgement, the chat overview)"""
        t["reply_ids"] = self.enc(text) + [IM_END]
        self.turns.append(t)
        emit("token", text)
        emit("end", {"end": ("END", "stop", 0, 0.0, 0.0)}, 0)
        self._save_turn(emit)
        return text

    def _save_turn(self, emit):
        if not self.memory.turn_done(len(self.turns) - 1):
            emit("history_error")

    def overview(self, limit=12):
        """one line per earlier turn: the question and the first sentence of the reply (what was said, right or not)"""
        lines = []
        for t in self.turns:
            u = re.sub(r"\s+", " ", t["user"]).strip()
            if t.get("kind") == "meta":
                continue
            m = REMEMBER.match(u)
            if m:
                lines.append("- You asked me to remember: %s." % you_form(m.group(4).strip().rstrip(".")))
                continue
            said = memory.first_sentence(self.reply_text(t), 160)
            lines.append("- You asked: %s%s" % (u[:140] + ("..." if len(u) > 140 else ""),
                                                ("\n  I said: " + said) if said else ""))
        if not lines:
            return "We haven't talked about anything yet in this chat."
        more = len(lines) - limit
        more_line = "- (%d earlier turn%s)\n" % (more, "" if more == 1 else "s") if more > 0 else ""
        return "Here's what we've covered so far:\n" + more_line + \
            "\n".join(lines[-limit:])

    @staticmethod
    def clean(text):
        """drop lines that only repeat a source's path / a "Sources:" list (the UI lists the sources itself)"""
        def clean_prose(prose):
            return re.sub(r"\n{3,}", "\n\n", SOURCE_ECHO.sub("", prose)).strip()

        if not re.search(r"(?m)^[ >\t]*(?:```|~~~)|^ {4}|^\t", text):
            return clean_prose(text)
        blocks = [token.map for token in MARKDOWN.parse(text) if token.type in ("fence", "code_block")]
        if not blocks:
            return clean_prose(text)
        lines = text.split("\n")
        parts, start = [], 0
        for first, end in blocks:
            parts.extend((clean_prose("\n".join(lines[start:first])), "\n".join(lines[first:end])))
            start = end
        parts.append(clean_prose("\n".join(lines[start:])))
        return "\n\n".join(part for part in parts if part)

    def resume(self, chat):
        """Rebuild context from transcript text using the currently loaded tokenizer."""
        turns = []
        for row in chat["turns"]:
            sources = row.get("sources", [])
            turns.append(dict(row, notes=[], reply_ids=self.enc(row["reply"]) + [IM_END],
                              saved_sources=sources,
                              sources=[source for source in sources if source.get("text")]))
        self.reset(chat["id"])
        self.turns = turns
        self.memory.restored_count = len(turns)
        self.memory.created = chat.get("created", self.memory.created)
        self.memory.model_summary = chat.get("summary", "")
        self.memory.model_upto = chat.get("summary_upto", 0)
        self.memory.pinned = list(chat.get("pinned", []))
        self.system = chat.get("system") or self.system

    def reset(self, chat_id=None):
        self.memory.cancel_bg()
        self.turns = []
        hook = self.memory.on_bg
        self.memory = memory.ChatMemory(self, chat_id=chat_id, store=self.store)
        self.memory.on_bg = hook


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="agent.py")
    ap.add_argument("--llama", default="http://127.0.0.1:18080", help="llama-server URL (development backend)")
    ap.add_argument("--tok", default=os.path.expanduser(
        "~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json"))
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--auto", metavar="MODEL", help="Auto generation settings (autotune.py) as for MODEL: 1p7b or 135M")
    ap.add_argument("--idle", action="store_true", help="let the background notes finish between messages")
    ap.add_argument("--policy", choices=["clean", "framework"], default="clean")
    ap.add_argument("messages", nargs="+")
    a = ap.parse_args(argv)
    ag = Agent(LlamaServerBackend(a.llama, a.ctx), a.tok, store=False)   # tests: nothing kept
    ag.s["recent_policy"] = a.policy
    if a.auto:
        ag.tuner, ag.max_new = autotune.Tuner(a.auto), 384
    for m in a.messages:
        print("\n>>> " + m)

        def emit(kind, *x):
            if kind == "token":
                return
            if kind == "sources":
                for s in x[0]:
                    print("    [%s] %s" % (s.get("n", "-"), s["title"][:100]))
                return
            if kind == "end":
                print("  .. prompt %d tokens" % x[1])
                return
            if kind == "compaction":
                r = x[0]
                print("  .. compaction: %d -> %d tokens (path %s, %d messages out of view, archived %s)" % (
                    r.original_tokens, r.model_tokens, r.path, r.summarized, r.archived or "-"))
                return
            print("  .. %s %s" % (kind, " | ".join(str(v)[:160] for v in x)))
        r = ag.turn(m, emit, dict(temp=0) if a.greedy else None)
        print("<<< " + r)
        if a.idle and ag.memory.job:
            t0 = time.monotonic()
            ag.memory.job.join()
            print("  .. notes (%.0f s): %s" % (time.monotonic() - t0, ag.memory.model_summary or "(none)"))


if __name__ == "__main__":
    main(sys.argv[1:])
