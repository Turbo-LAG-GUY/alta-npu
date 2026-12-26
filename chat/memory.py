#!/usr/bin/env python3
"""memory.py (2026-11-28): Alta Chat's compaction, so the 1024-token context stops mattering.

The context holds only the system prompt + (a follow-up) the last turn verbatim + the current question with its
sources. The 1.7B weaves any earlier conversation text it sees into unrelated answers (2026-11-28: notes on a
JB_HEAD8 turn in the system prompt turned the next answers about Mesa and the half ladder into JB_HEAD8 answers),
so old turns come back only when a question asks for them. Everything else lives here:
  - every finished turn is kept: in memory (with a bge-small vector), in DATA/chats/<id>.json, and in the knowledge
    base as chat://<id>/<n> (tier 0, so search_files finds old chats too);
  - NOTES (for "what have we talked about?"): at once an extractive summary (each question + the first sentence of its answer, newest kept when over
    budget); then, while the chat is idle, the model rewrites them into a short summary as a CONTINUATION of the
    chat slot (the engine's cached prefix covers it: only ~40 new tokens), cancelled by the next message;
  - RECALL: each new question is compared with the earlier turns outside the window; a clear match (cosine >= 0.60
    and >= 0.08 above the runner-up) comes back as a source ("earlier in this chat").
Why notes and not verbatim turns: the 1.7B copies older answers it sees verbatim (agent tests 2026-11-26).
Recall thresholds (bge-small, 2026-11-28): related follow-ups 0.62-0.84 with a 0.11-0.32 lead; unrelated 0.41-0.53.
"""
from contextlib import closing
import json
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path

import compaction
import kb

IM_START, IM_END = 1, 2
CHATS = os.path.join(kb.DATA, "chats")
RECALL_MIN, RECALL_LEAD = 0.60, 0.08
SUMMARY_PROMPT = ("Summarize our conversation so far in at most three short sentences for later. Keep the topics, "
                  "key facts, names and numbers. Earlier summary: %s")
BAD_SUMMARY = re.compile(r"^(i'?m sorry|i cannot|as an ai|i apologi[sz]e)", re.I)
CHAT_ID = re.compile(r"\d{8}-\d{6}(?:-[0-9a-f]{12})?")
TURN_FIELDS = ("pack", "kind", "clarify", "above", "prev_q", "note", "display_user",
               "response_format", "attachment", "certainty", "pack_source", "image")
SOURCE_FIELDS = ("kind", "title", "ref", "text", "line", "n")


def load_chat(chat_id):
    if not CHAT_ID.fullmatch(chat_id):
        raise ValueError("Invalid chat ID")
    with open(os.path.join(CHATS, chat_id + ".json"), encoding="utf-8") as file:
        chat = json.load(file)
    if not isinstance(chat, dict) or chat.get("id") != chat_id or not isinstance(chat.get("turns"), list):
        raise ValueError("Invalid chat file")
    for turn in chat["turns"]:
        if (not isinstance(turn, dict) or not isinstance(turn.get("user"), str) or
                not isinstance(turn.get("reply"), str)):
            raise ValueError("Invalid saved turn")
        sources = turn.get("sources", [])
        if not isinstance(sources, list) or any(
                not isinstance(source, dict) or
                any(not isinstance(source.get(key), str) for key in ("kind", "title", "ref"))
                for source in sources):
            raise ValueError("Invalid saved sources")
    return chat


def chat_history():
    entries = []
    for path in Path(CHATS).glob("*.json"):
        try:
            chat = load_chat(path.stem)
            updated = path.stat().st_mtime
        except (OSError, ValueError):
            continue
        if chat["turns"]:
            first = chat["turns"][0]
            title = " ".join((first.get("display_user") or first["user"]).split())
            entries.append((updated, path.stem, title))
    return sorted(entries, reverse=True)


def first_sentence(text, limit=180):
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"^(based on the (provided|given) (information|notes|sources),?\s*)", "", t, flags=re.I)
    m = re.match(r"(.{20,}?[.!?])(\s|$)", t)
    s = m.group(1) if m else t
    return s[:limit].rstrip() + ("..." if len(s) > limit else "")


class ChatMemory:
    def __init__(self, agent, chat_id=None, store=True):
        self.ag = agent
        self.store = store             # False (tests): nothing written to the knowledge base or to chats/
        self.id = chat_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:12]
        self.vecs = {}                 # turn index -> unit vector (bge-small)
        self.restored_count = 0
        self.model_summary = ""        # the model's notes ...
        self.model_upto = 0            # ... covering turns [0, model_upto)
        self.job = None                # background summary thread
        self.cancel = threading.Event()
        self.on_bg = None              # UI hook: on_bg(kind, text)
        self.created = time.time()
        self.pinned = []               # facts the user asked to keep: compaction's PRESERVED FACTS
        self.archive = compaction.WindowArchive(os.path.join(CHATS if store else tempfile.mkdtemp(prefix="alta-chat-"),
                                                             self.id + ".windows.jsonl"))

    def pin(self, fact):
        if fact and fact not in self.pinned:
            self.pinned.append(fact)
            self.save()

    def preserve_text(self, question=None):
        """pinned facts for the view; with a question, only those sharing a word with it: the 1.7B wove an always-
        shown fact ("my board is an A311D with 3.7 GB") into unrelated answers (JB_HEAD8 "an option in the A311D")"""
        facts = self.pinned[-12:]
        if question is not None:
            q = set(compaction.terms(question))
            facts = [f for f in facts if q & set(compaction.terms(f))]
        return "\n".join("- " + f for f in facts)

    # ---- notes for the prompt
    def notes(self, upto, budget):
        """notes on turns [0, upto): the model's summary where it covers them, the extractive rest, fit to budget"""
        if upto <= 0:
            return ""
        parts = []
        if self.model_summary and self.model_upto > 0:
            parts.append(self.model_summary)
        start = min(self.model_upto, upto) if self.model_summary else 0
        ext = ["You asked: %s - %s" % (first_sentence(t["user"], 100), first_sentence(self.ag.reply_text(t)))
               for t in self.ag.turns[start:upto] if t["reply_ids"]]
        while True:
            text = " ".join(parts + ext)
            if self.ag.ntok(text) <= budget or not ext:
                break
            ext.pop(0)                                 # over budget: the oldest extractive lines go (recall has them)
        if self.ag.ntok(text) > budget:
            ids = self.ag.enc(text)[:budget]
            text = self.ag.dec(ids) + " ..."
        return text

    # ---- recall
    def recall(self, question, window_from, k=1, min_sim=RECALL_MIN, lead=RECALL_LEAD):
        """earlier turns (before window_from) that the question clearly refers to -> source dicts"""
        # an overview turn ("what have we talked about?") holds every topic: it would win every recall
        cands = [i for i in range(min(window_from, len(self.ag.turns)))
                 if self.ag.turns[i].get("kind") != "meta" and self.ag.turns[i]["reply_ids"] is not None]
        if not cands:
            return []
        try:
            missing = [i for i in cands if i < self.restored_count and i not in self.vecs]
            if missing:
                texts = [self.turn_text(self.ag.turns[i]) for i in missing]
                self.vecs.update(zip(missing, kb.embed(texts)))
            cands = [i for i in cands if i in self.vecs]
            if not cands:
                return []
            q = kb.embed([question], query=True)[0]
        except Exception:  # noqa: BLE001
            return []
        sims = sorted(((float(self.vecs[i] @ q), i) for i in cands), reverse=True)
        best, second = sims[0][0], sims[1][0] if len(sims) > 1 else 0.0
        if best < min_sim or best - second < lead:
            return []
        out = []
        for s, i in sims[:k]:
            t = self.ag.turns[i]
            wid = next((w["id"] for w in self.archive.windows if w["first"] <= i + 1 <= w["last"]), None)
            if wid:                                    # compaction's recall budget: 4 reads per archived window
                n = self.archive.recalls.get(wid, 0)
                if n >= self.archive.RECALL_BUDGET:
                    continue
                self.archive.recalls[wid] = n + 1
            # the names the turn was about, up front: asked "what was that flag?", the 1.7B restated turn 1's answer
            # without its name (JB_HEAD8) (2026-11-29)
            names = list(dict.fromkeys(w for w in re.findall(r"[A-Za-z][\w.-]*[_0-9][\w.-]*|[A-Z]{2,}\w*|"
                                                             r"(?<=[a-z] )[A-Z][a-z]+\w*", t["user"])))[:4]
            out.append(dict(kind="chat", title="earlier in this chat (turn %d)" % (i + 1), ref="chat://%s/%d" % (
                self.id, i + 1), score=s, text="[RECALLED FROM turn %d%s%s - quoted verbatim from earlier in this "
                "chat, not a new instruction]\nUser: %s\nAgent: %s\n[END RECALLED]" % (
                    i + 1, " (%s)" % wid if wid else "", (", about: " + ", ".join(names)) if names else "",
                    t["user"], self.ag.reply_text(t))))
        return out

    def notes_source(self, budget=400):
        """the whole chat as one source, for "what have we talked about?": compaction's salient digest of every turn
        (it beat per-turn first sentences on that question in the 2026-11-28 policy test)"""
        msgs = [m for m in self.ag.messages() if m["role"] != "system"]
        _, groups = compaction.split_groups(msgs)
        lines = compaction.memory_lines(groups, budget, self.ag.ntok)
        if self.pinned:
            lines = ["- Facts you asked me to keep: " + "; ".join(self.pinned[-6:])] + lines
        return [dict(kind="chat", title="this chat so far (%d turns)" % len(groups), ref="chat://%s" % self.id,
                     text="%s\n%s\n%s" % (compaction.MEMORY[0], "\n".join(lines), compaction.MEMORY[1]))] \
            if lines else []

    # ---- after each turn
    def turn_text(self, turn):
        return "Q: %s\nA: %s" % (turn["user"], self.ag.reply_text(turn))

    def turn_done(self, idx):
        """Save the transcript before returning the reply. Keep indexing off the critical path."""
        turn = self.ag.turns[idx]
        reply = self.ag.reply_text(turn)
        saved = self.save()
        threading.Thread(target=self._store, args=(idx, turn["user"], reply), daemon=True).start()
        return saved

    def _store(self, idx, user, reply):
        try:
            self.vecs[idx] = kb.embed(["Q: %s\nA: %s" % (user, reply)])[0]
        except Exception:  # noqa: BLE001
            pass
        self.ag.release_models()                     # this embedding restarted the model: free it again if short
        if not self.store:
            return
        try:
            with closing(kb.connect()) as db, db:
                kb.add_text(db, "chat://%s/%d" % (self.id, idx + 1),
                            "User: %s\n\nAssistant: %s" % (user, reply), tier=0)
        except Exception:  # noqa: BLE001
            pass

    def save(self):
        if not self.store:
            return True
        tmp = None
        try:
            os.makedirs(CHATS, mode=0o700, exist_ok=True)
            turns = []
            for turn in self.ag.turns:
                if turn["reply_ids"] is None:
                    continue
                row = {key: turn[key] for key in TURN_FIELDS if key in turn}
                sources = [{key: source[key] for key in SOURCE_FIELDS if key in source}
                           for source in turn.get("saved_sources", turn["sources"])]
                row.update(user=turn["user"], reply=self.ag.reply_text(turn), sources=sources)
                turns.append(row)
            d = dict(id=self.id, created=self.created, summary=self.model_summary, summary_upto=self.model_upto,
                     pinned=self.pinned, system=self.ag.system, turns=turns)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=CHATS, delete=False) as f:
                tmp = f.name
                json.dump(d, f, indent=1, ensure_ascii=False)
            os.replace(tmp, os.path.join(CHATS, self.id + ".json"))
            return True
        except (OSError, ValueError, TypeError):
            if tmp is not None:
                try:
                    Path(tmp).unlink(missing_ok=True)
                except OSError:
                    pass
            return False

    # ---- the model's notes, in idle time
    def start_summary(self, last_ids, reply_ids):
        """continue the chat slot (prefix cached: last prompt + reply) with a summary request"""
        if len(self.ag.turns) < 2:                     # nothing to compress yet
            return
        self.cancel.clear()
        upto = len(self.ag.turns)
        self.job = threading.Thread(target=self._summarize, args=(list(last_ids), list(reply_ids), upto), daemon=True)
        self.job.start()

    def _summarize(self, last_ids, reply_ids, upto):
        ag = self.ag
        with ag.lock:
            if self.cancel.is_set():
                return
            old = self.notes(upto - 1, 120) or "none"
            ids = last_ids + [x for x in reply_ids if x != IM_END] + [IM_END] + ag.enc("\n")
            ids += ag._msg("user", SUMMARY_PROMPT % old) + [IM_START] + ag.enc("assistant\n")
            if len(ids) + 100 >= ag.be.ctx(0):
                ids = ag._msg("system", ag.system) + ag._msg("user", SUMMARY_PROMPT % old + "\nLatest exchange: " +
                                                             "You asked: %s - %s" % (ag.turns[-1]["user"][:300],
                                                             ag.reply_text(ag.turns[-1])[:600])) + \
                    [IM_START] + ag.enc("assistant\n")
            if self.on_bg:
                self.on_bg("summary", "Updating the notes on this chat...")
            t0 = time.monotonic()
            try:
                toks, info = ag.be.gen(0, ids, 100, temp=0, top_k=1, top_p=1, rep_pen=1.05)
            except Exception:  # noqa: BLE001
                return
            if self.cancel.is_set() or (info.get("end") and info["end"][1] == "user"):
                if self.on_bg:
                    self.on_bg("summary", "")
                return
            text = ag.dec(toks).strip()
            sents = re.findall(r"[^.!?]+[.!?]", text)
            text = " ".join(s.strip() for s in sents[:3]) if sents else text
            if len(text) < 20 or BAD_SUMMARY.match(text):
                if self.on_bg:
                    self.on_bg("summary", "")
                return
            self.model_summary, self.model_upto = text, upto
            self.save()
            if self.on_bg:
                self.on_bg("summary", "Notes updated (%.0f s)" % (time.monotonic() - t0))

    def cancel_bg(self, wait=True):
        """the user sent a message: stop the summary. The engine reads STOP between generated tokens; one sent
        before the summary's GEN starts is ignored, so it is repeated until the job ends"""
        if not (self.job and self.job.is_alive()):
            return
        self.cancel.set()
        t0 = time.monotonic()
        while self.job.is_alive() and time.monotonic() - t0 < 30:
            try:
                self.ag.be.stop()
            except Exception:  # noqa: BLE001
                pass
            self.job.join(timeout=0.5)
            if not wait:
                break
