#!/usr/bin/env python3
"""test_search.py (2026-12-01): what search_files may return and in which order.
SearchRanking: kb.Searcher.search on a small temporary index (keyword only, no servers, ~1 s): exclude drops a file
  everywhere; demote ranks run captures below a note that is a candidate, and keeps a run that alone holds the term.
SearchFilesLive: the agent's search_files on the REAL knowledge base (CPU only: kb.py's embed + rerank llama-servers,
  no NPU), skipped when the index or the servers are not there. Guards what the 2026-12-01 PC A/B found. The index
  changes nightly (alta-kb-index): a failure can also mean a note moved; check that before changing the ranking.
  llm/DESIGN.md's explanation of ETNA_ML_KEEP_IMAGE_CACHE was never a candidate (BM25 ranked its 1300-char chunk
  136th of 140 behind short scripts / run files) until tier-0 notes got small chunks (kb.SMALL_CHUNK, 2026-12-01):
  keyword rank ~30, meaning rank 8, top 2 overall. A note re-chunked but not yet re-embedded has no meaning-list
  entry: right after a re-chunk these tests can fail until `kb.py index --embed-only` has caught up.
Run: python3 -m unittest chat/test_search.py   (the first live query takes ~13 s: it starts the reranker)"""
import fnmatch
import hashlib
import os
import re
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent as A  # noqa: E402
import kb  # noqa: E402

TOK = os.path.expanduser("~/Documents/AI_Projects/npu-llm/models/SmolLM2-1.7B-Instruct/tokenizer.json")
DESIGN = os.path.join(kb.HOME, "alta-npu/llm/DESIGN.md")
EXCLUDE, DEMOTE = A.Agent.SEARCH_EXCLUDE, A.Agent.SEARCH_DEMOTE


class SearchRanking(unittest.TestCase):
    """the 2026-12-01 shape: one long note explains MY_FLAG; 30 short run captures and 6 scripts only set it; an old
    agent session log repeats a wrong answer about it"""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.saved = (kb.DATA, kb.DB, kb.VEC, kb.VEC_IDS, kb.denied)
        kb.DATA, kb.DB = cls.dir + "/data", cls.dir + "/data/kb.sqlite"
        kb.VEC, kb.VEC_IDS = cls.dir + "/data/none.npy", cls.dir + "/data/none_ids.npy"     # no vectors
        kb.denied = lambda p: False          # the system deny list may cover the temp folder
        cls.S = kb.Searcher()
        filler = " ".join("Paragraph %d of the design notes talks about tiles, superblocks and timings." % i
                          for i in range(12))
        cls.note = cls.add("notes/DESIGN.md", 0, "## Fix 1\n%s MY_FLAG=1 keeps the input image cache in the SRAM, so "
                                                 "the input is read from DDR once instead of once per superblock." % filler)
        for i in range(30):
            cls.add("runs/2026112%02d-K%d/env.txt" % (i, i), 1, "MY_FLAG=1\nOTHER=%d" % i)
        for i in range(6):
            cls.add("scripts/ladder%d.sh" % i, 1, "export MY_FLAG=1\nrun step %d" % i)
        cls.add("runs/chat-agent-20261129-0001/session.json", 1, '"reply": "MY_FLAG is a chunk decoder"')
        cls.add("runs/20261107-T9-GLMARK/stdout.txt", 1, "glmark2 SPECIAL_RUN_TERM score 530")
        # 2026-12-02 (coord): one long note holds every word of "onchip scratchpad capacity", 20 short files two each
        cls.sp_note = cls.add("notes/SCRATCH.md", 0, "%s The onchip scratchpad has a capacity of 1 MiB." % filler)
        for i in range(20):                  # each short file has two of the three words
            cls.add("misc/s%d.txt" % i, 1, ("onchip scratchpad %d" if i % 2 else "scratchpad capacity %d") % i)
        cls.S.db.commit()

    @classmethod
    def add(cls, rel, tier, text):
        p = os.path.join(cls.dir, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
        h = hashlib.sha1(text.encode()).hexdigest()
        db = cls.S.db
        db.execute("INSERT INTO files(path, mtime, size, hash, seen) VALUES (?,?,?,?,?)", (p, 0, len(text), h, 1))
        db.execute("INSERT INTO docs(hash, tier, nchunk) VALUES (?,?,1)", (h, tier))
        cid = db.execute("INSERT INTO chunks(hash, ord, line) VALUES (?,0,1)", (h,)).lastrowid
        db.execute("INSERT INTO fts(rowid, name, heading, body) VALUES (?,?,?,?)", (cid, os.path.basename(p), "", text))
        return p

    @classmethod
    def tearDownClass(cls):
        cls.S.db.close()
        kb.DATA, kb.DB, kb.VEC, kb.VEC_IDS, kb.denied = cls.saved
        shutil.rmtree(cls.dir, ignore_errors=True)

    def paths(self, q, **kw):
        return [h["path"] for h in self.S.search(q, k=4, use_rerank=False, n_cand=12, **kw)]

    def test_coord_puts_the_chunk_with_every_term_first(self):
        q = "onchip scratchpad capacity"
        self.assertNotEqual(self.paths(q, coord=False)[0], self.sp_note)          # BM25: the short files first
        self.assertEqual(self.paths(q, coord=True)[0], self.sp_note)

    def test_answer_excerpt_starts_where_the_terms_are(self):
        # 2026-12-02: the excerpt started at the first hit of the first query word ("model", in the chunk's last
        # line) and cut off the answer at the top
        ag = A.Agent(None, TOK, settings=dict(A.load_settings(), web="off"), store=False, planner="rules")
        ag._query_words = ("model", "free", "memory", "much")
        body = ("## Memory (1.7B) The 1.7B needs about 2.5 GB of free memory; below that the board swaps. " +
                "Other details about tiles and timings. " * 40 + "Measured on the float model's own hidden states.")
        block = ag._sources_block_window([dict(title="README.md:27", text=body)], 120)
        self.assertIn("2.5 GB of free memory", block)

    def test_names_first(self):
        self.assertEqual(kb._names("What does GOMP_SPINCOUNT do on the 1.7B, 3x3 and A73?"),
                         ["gomp_spincount", "1.7b", "3x3", "a73"])
        self.assertEqual(kb._names("Which kernel does the board run in 2026?"), [])
        self.assertTrue(kb._has_name("The 1.7B's memory", "1.7b"))
        self.assertFalse(kb._has_name("version 11.7b", "1.7b"))
        q = "tiles timings superblocks SPECIAL_RUN_TERM"
        self.assertEqual(self.paths(q, names_first=True)[0], os.path.join(self.dir,
                                                                          "runs/20261107-T9-GLMARK/stdout.txt"))

    def test_filler_words_leave_a_named_query(self):
        # 2026-12-02 live session: "JB_HEAD8 function" found the README line next to "function-calling format"
        for q, want in (("MY_FLAG function", "MY_FLAG"), ("What is the purpose of MY_FLAG?", "What is the of MY_FLAG?"),
                        ("function calling format", "function calling format"), ("function", "function")):
            d = {}
            self.S.search(q, k=4, use_rerank=False, n_cand=12, debug=d)
            self.assertEqual(d["query"], want, q)

    def test_window_prefers_the_rare_name_over_repeats(self):
        # 2026-12-02 PC run: "Alta Chat" five times early, GOMP_SPINCOUNT once later
        text = ("Alta Chat notes. Alta Chat uses the engine. Alta Chat saves prefixes. Alta Chat compacts. "
                "Alta Chat runs. " + "Filler about tiles and timings. " * 30 +
                "GOMP_SPINCOUNT=3e7 makes the workers spin ~42 ms before sleeping in NPU gaps.")
        w = kb._window(text, ["gomp_spincount", "alta", "chat"], 200)
        self.assertIn("before sleeping", w)

    def test_window_reads_where_the_terms_are(self):
        text = "Intro line.\n" + "Unrelated words here. " * 60 + "\nThe engine's threads are pinned to the four A73 " \
               "cores." + " Tail." * 20
        w = kb._window(text, ["a73", "cores", "engine"], 600)
        self.assertLessEqual(len(w), 600)
        self.assertIn("pinned to the four A73 cores", w)
        self.assertEqual(kb._window("short", ["x"], 600), "short")
        self.assertEqual(kb._window(text, ["absent"], 600), text[:600])

    def test_exclude_never_returns_session_logs(self):
        for kw in (dict(exclude=EXCLUDE), dict(exclude=EXCLUDE, demote=DEMOTE)):
            got = [h["path"] for h in self.S.search("MY_FLAG chunk decoder", k=40, use_rerank=False, n_cand=60,
                                                    **kw)]
            self.assertTrue(got, kw)
            self.assertFalse([p for p in got if fnmatch.fnmatch(p, "*/runs/chat-agent-*/*")], kw)

    def test_demote_puts_the_note_above_runs(self):
        # every chunk a candidate (n_cand 60): BM25 alone puts the 30 short run files first, the long note last
        plain = [h["path"] for h in self.S.search("MY_FLAG", k=40, use_rerank=False, n_cand=60, exclude=EXCLUDE)]
        self.assertIn("/runs/", plain[0])
        self.assertGreater(plain.index(self.note), 30)
        got = [h["path"] for h in self.S.search("MY_FLAG", k=40, use_rerank=False, n_cand=60, exclude=EXCLUDE,
                                                demote=DEMOTE)]
        runs = [i for i, p in enumerate(got) if "/runs/" in p]
        self.assertLess(got.index(self.note), runs[0], got[:8])
        self.assertEqual(len(runs), 30)                              # ranked lower, none removed

    def test_runs_still_answer_what_only_they_hold(self):
        got = self.paths("SPECIAL_RUN_TERM", exclude=EXCLUDE, demote=DEMOTE)
        self.assertTrue(got and got[0].endswith("T9-GLMARK/stdout.txt"), got)


class RerankBadScores(unittest.TestCase):
    """2026-12-16: the reranker sent null scores (NaN on the server) and every search crashed on -None. No servers:
    kb._post and kb.ensure_server are replaced."""

    def run_rerank(self, replies):
        calls = []

        def post(sock, path, body, timeout=600):
            calls.append(body)
            return replies[min(len(calls), len(replies)) - 1]
        old = kb._post, kb.ensure_server
        kb._post, kb.ensure_server = post, (lambda kind: "/nonexistent.sock")
        try:
            return kb.rerank("q", ["a", "b", "c"]), len(calls)
        finally:
            kb._post, kb.ensure_server = old

    def res(self, *scores):
        return {"results": [{"index": i, "relevance_score": v} for i, v in enumerate(scores) if v != "missing"]}

    def test_good_scores_unchanged(self):
        self.assertEqual(self.run_rerank([self.res(0.5, -0.2, 0.1)]), ([0.5, -0.2, 0.1], 1))

    def test_null_retried_then_ranked_last(self):
        s, n = self.run_rerank([self.res(0.5, None, 0.1), self.res(0.4, float("nan"), "missing")])
        self.assertEqual(n, 2)
        self.assertEqual(s[:1] + s[2:], [0.5, 0.1])       # the first reply had fewer bad scores: kept
        self.assertLess(s[1], 0.1)

    def test_retry_fixes_it(self):
        self.assertEqual(self.run_rerank([self.res(None, 0.2, 0.3), self.res(0.1, 0.2, 0.3)]), ([0.1, 0.2, 0.3], 2))

    def test_all_bad_gives_fused_order(self):
        self.assertEqual(self.run_rerank([self.res(None, None, "missing")])[0], [0.0, 0.0, 0.0])


class SmallChunks(unittest.TestCase):
    """kb.chunk(small=True), tier-0 documents since 2026-12-01"""
    NOTE = ("## Resume here\n" +
            "\n".join("- **Point %d:** %s" % (i, " ".join("word%d_%d" % (i, j) for j in range(40 + 9 * i)))
                      for i in range(8)) +
            "\n" + "One very long progress line. " * 60 + "\n- last item with JB_HEAD8 in it and some more words\n")

    def test_bounded_and_nothing_lost(self):
        cap = kb.SMALL_CHUNK[1]
        ch = kb.chunk(self.NOTE, True, small=True)
        self.assertTrue(all(len(body) <= cap for _, _, body in ch), [len(b) for _, _, b in ch])
        words = lambda t: re.findall(r"\S+", t)  # noqa: E731
        self.assertEqual(words(" ".join(b for _, _, b in ch)), words(self.NOTE))  # long line split, not cut off
        self.assertGreater(len(ch), len(kb.chunk(self.NOTE, True)))

    def test_bullets_are_boundaries(self):
        for _, _, body in kb.chunk(self.NOTE, True, small=True):
            first = body.splitlines()[0]
            items = [ln for ln in body.splitlines()[1:] if ln.startswith("- ")]
            if first.startswith("- **Point") and items:     # a chunk only takes a second item while under target
                self.assertLess(len(body) - len("\n".join(items)), kb.SMALL_CHUNK[0] + len(first) + 2)

    def test_headings_and_lines(self):
        ch = kb.chunk(self.NOTE, True, small=True)
        self.assertEqual({h for _, h, _ in ch}, {"Resume here"})
        self.assertEqual([ln for ln, _, b in ch if b.startswith("- **Point 3:**")], [5])   # its own line number
        self.assertIn("JB_HEAD8", ch[-1][2])

    def test_other_files_unchanged(self):
        long_line = "x " * 1000
        self.assertEqual(kb.chunk(long_line, True), [(1, "", long_line[:1300].strip())])   # cut, as before


class SearchFilesLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.exists(os.path.join(kb.DATA, "kb.sqlite")):
            raise unittest.SkipTest("no knowledge base at %s" % kb.DATA)
        cls.ag = A.Agent(None, TOK, settings=dict(A.load_settings(), web="off"), store=False, planner="rules")
        cls.cache = {}
        try:
            cls.refs("JB_HEAD8")
        except Exception as e:  # noqa: BLE001
            raise unittest.SkipTest("search servers not available: %s" % e)

    @classmethod
    def refs(cls, query):
        return [s["ref"] for s in cls.sources(query)]

    @classmethod
    def sources(cls, query):
        if query not in cls.cache:
            cls.cache[query] = cls.ag.search_files(query, query)
        return cls.cache[query]

    def test_own_answers_never_come_back(self):
        # these queries returned old session.json files (4 of 4 for "What does JB_HEAD8 do?") before 2026-12-01, and
        # this file itself (it holds the questions) once the nightly index took it in
        for q in ("JB_HEAD8", "What does JB_HEAD8 do?", "8-bit word table flag", "half ladder hang NPU",
                  "What does ETNA_ML_KEEP_IMAGE_CACHE do?"):
            for r in self.refs(q):
                self.assertFalse(r.startswith("chat://"), (q, r))
                self.assertFalse(fnmatch.fnmatch(r, "*/runs/chat-agent-*/*"), (q, r))
                self.assertFalse(fnmatch.fnmatch(r, "*/alta-npu/chat/test_*.py"), (q, r))

    def test_no_run_capture_leads_an_identifier_question(self):
        # before 2026-12-01 the top 3-4 sources here were env.txt / summary.json files that only set the variable
        for q in ("ETNA_ML_KEEP_IMAGE_CACHE", "What does ETNA_ML_KEEP_IMAGE_CACHE do?"):
            refs = self.refs(q)
            self.assertTrue(refs, q)
            self.assertNotIn("/runs/", refs[0], (q, refs))
            notes = [i for i, r in enumerate(refs) if "/runs/" not in r]
            runs = [i for i, r in enumerate(refs) if "/runs/" in r]
            if runs:
                self.assertLess(notes[0], runs[0], (q, refs))

    def test_explanation_found_for_jb_head8(self):
        # a note that explains it among the 4 sources: llm/DESIGN.md's "int8 head (JB_HEAD8=1, opt-in)" or
        # chat/README.md's "`JB_HEAD8=1` (1.7B only): an 8-bit copy of the word table" (since 2026-11-25), the
        # answer test_search_eval.py counts. Until 2026-12-16 this asked for DESIGN.md alone; by then 331 chunks
        # named JB_HEAD8 (most of them notes on how the agent answered this question) and DESIGN.md's was 11th
        # fused, one short of the rerank pool, while README's came in through kb's notes-that-set-it list (_sets)
        found = [s["ref"] for s in self.sources("JB_HEAD8")
                 if re.search(r"8-bit copy of the word table|int8 head|8-bit (word|head)", s["text"], re.I)]
        self.assertTrue(found, self.refs("JB_HEAD8"))

    def test_design_note_found_for_keep_image_cache(self):
        # an expected failure until the small tier-0 chunks (see the module docstring)
        for q in ("ETNA_ML_KEEP_IMAGE_CACHE", "What does ETNA_ML_KEEP_IMAGE_CACHE do?"):
            self.assertIn(DESIGN, self.refs(q), q)


class Localize(unittest.TestCase):
    """the planner's web_search -> search_files for the user's own setup (2026-12-02, fix 3 of the PC A/B)"""

    def route(self, text, calls=None):
        calls = calls or [dict(name="web_search", arguments=dict(query="q"))]
        return [c["name"] for c in A.Agent.localize(calls, text)[0]]

    def test_own_setup_goes_to_files(self):
        for q in ("How much free memory does the 1.7B model need?", "What does GOMP_SPINCOUNT do?",
                  "How much RAM does my board have?", "What does the 135M use in CPU mode?",
                  "Which kernel does the A311D run?"):
            self.assertEqual(self.route(q), ["search_files"], q)

    def test_web_questions_stay(self):
        for q in ("What's the latest Mesa release?", "What's the weather like today?", "What is the capital of "
                  "Australia?", "Who invented the jet engine?", "What should I eat for dinner?",
                  "What's the price of a Raspberry Pi 5?", "What's the newest kernel?"):
            self.assertEqual(self.route(q), ["web_search"], q)

    def test_duplicates_merge_and_other_calls_stay(self):
        calls = [dict(name="search_files", arguments=dict(query="1.7B memory")),
                 dict(name="web_search", arguments=dict(query="1.7B memory")),
                 dict(name="read_file", arguments=dict(path="/etc/fstab"))]
        self.assertEqual(self.route("How much memory does the 1.7B need?", calls), ["search_files", "read_file"])

    # 2026-12-02, the planner LoRA's 79 questions (npu-llm/lora/results/eng-qv-r8-v2-npu.json): adapter routes 65 ->
    # 72 right with localize, none made wrong
    def test_tools_parts_and_code_files_go_to_files(self):
        for q in ("What did memwatch report last night?", "what model does kb.py use for embeddings",
                  "How fast is the SoC DMA engine?", "What does npu-run do after a hang?",
                  "Which Mali driver does the board use?"):
            self.assertEqual(self.route(q), ["search_files"], q)

    def test_public_names_stay_on_the_web(self):
        for q in ("What does the Vulkan extension VK_KHR_dynamic_rendering do?", "What is GL_EXT_texture_norm16?",
                  "What's new in llama.cpp?"):
            self.assertEqual(self.route(q), ["web_search"], q)

    def test_follow_up_keeps_the_earlier_names(self):
        q = "Earlier question: What does JB_HEAD8 do?\nQuestion: Why does that save memory?"
        self.assertEqual(self.route(q), ["search_files"])
        q = "Earlier question: What's the latest Mesa release?\nQuestion: And what changed in it?"
        self.assertEqual(self.route(q), ["web_search"])

    def run_tools(self, own_turn, query="JB_HEAD8 function"):
        ag = A.Agent(None, TOK, settings=dict(A.load_settings(), web="on"), store=False, planner="rules")
        web = []
        ag.search_files = lambda q, question: [dict(title="notes.md:1", text="An unrelated line that mentions X.")]
        ag.web_search = lambda q, question, emit: web.append(q) or [dict(title="web://x", text="John Beebe")]
        ag._own_turn = own_turn
        got, _ = ag.run_tools([dict(name="search_files", arguments=dict(query=query))], "What does it do?",
                              lambda *x: None)
        return web, [g["title"] for g in got]

    def test_own_setup_turn_gets_no_web_fallback(self):
        # 2026-12-02, the planner LoRA's second live session: the coverage fallback re-added the web search localize
        # had removed, ahead of the notes ("JB_HEAD8 function" -> John Beebe's 8-Function Model)
        self.assertEqual(self.run_tools(True, "memwatch report last night"), ([], ["notes.md:1"]))
        web, got = self.run_tools(False, "searxng instance setup")       # the fallback itself still works
        self.assertEqual((web, got), (["searxng instance setup"], ["web://x", "notes.md:1"]))

    def test_coverage_ignores_filler_next_to_a_name(self):
        hits = [dict(text="JB_HEAD8=1 keeps an 8-bit copy of the word table")]
        self.assertEqual(A.Agent._coverage("JB_HEAD8 function", hits), 1.0)
        self.assertEqual(A.Agent._coverage("function calling format", [dict(text="the calling format")]), 2 / 3)

    def test_a_comparison_keeps_its_web_half(self):
        calls = [dict(name="search_files", arguments=dict(query="SmolLM engine speed")),
                 dict(name="web_search", arguments=dict(query="llama.cpp Raspberry Pi 5 speed"))]
        self.assertEqual(self.route("Is my SmolLM engine faster than llama.cpp on a Raspberry Pi 5?", calls),
                         ["search_files", "web_search"])


class RelevanceGate(unittest.TestCase):
    """run_tools keeps only the file hits kb.relevance() marks relevant; none left -> the web, or the model's own
    knowledge (2026-12-03, Jordan: "knowledge base shouldn't be so limited just to this space")"""

    def run_tools(self, hits, question, web="on", relevance="on"):
        ag = A.Agent(None, TOK, settings=dict(A.load_settings(), web=web, relevance=relevance), store=False,
                     planner="rules")
        web_q = []
        ag._unseen_names = lambda q: []
        ag.search_files = lambda q, question: [dict(h) for h in hits]
        ag.web_search = lambda q, question, emit: web_q.append(q) or [dict(title="web://x", text="from the web")]
        ag._own_turn = A.own_setup(question)                         # as turn() sets it
        got, notes = ag.run_tools([dict(name="search_files", arguments=dict(query=question))], question,
                                  lambda *x: None)
        return [g["title"] for g in got], web_q, notes

    JUNK = [dict(title="~/x/timer.h:1", text="struct timer {", relevant=False, strong=False),
            dict(title="~/x/make.sh:1", text="make all", relevant=False, strong=False)]
    GOOD = dict(title="~/n/notes.md:1", text="The 1.7B needs about 2.5 GB.", relevant=True, strong=True)
    WEAK = dict(title="~/n/cma.md:1", text="The TV display leaks CMA memory.", relevant=True, strong=False)

    def test_junk_never_reaches_the_model_and_the_web_is_next(self):
        got, web, notes = self.run_tools(self.JUNK, "How do I make a systemd timer run every hour?")
        self.assertEqual((got, web, notes), (["web://x"], ["How do I make a systemd timer run every hour?"], []))

    def test_web_off_leaves_the_models_own_knowledge(self):
        got, web, notes = self.run_tools(self.JUNK, "What is the difference between a process and a thread?",
                                         web="off")
        self.assertEqual((got, web, notes), ([], [], []))         # no "nothing found" note: the model just answers

    def test_own_setup_says_nothing_was_found(self):
        got, web, notes = self.run_tools(self.JUNK, "How big is the NPU's on-chip SRAM?", web="off")
        self.assertEqual((got, notes), ([], ["files: nothing relevant found"]))

    def test_relevant_hits_stay_and_junk_goes(self):
        got, web, _ = self.run_tools(self.JUNK + [self.GOOD], "How much free memory does the 1.7B model need?")
        self.assertEqual((got, web), (["~/n/notes.md:1"], []))

    def test_a_weak_match_gets_the_web_too_unless_own_setup(self):
        got, web, _ = self.run_tools([self.WEAK], "What does the Linux memory allocator do?")
        self.assertEqual(got, ["web://x", "~/n/cma.md:1"])           # the web first, the note after it
        got, web, _ = self.run_tools([self.WEAK], "What leaks CMA memory on the TV display?")
        self.assertEqual((got, web), (["~/n/cma.md:1"], []))         # own setup: the note alone

    def test_switch_off_keeps_everything(self):
        got, _, _ = self.run_tools(self.JUNK, "How do I make a systemd timer run every hour?", relevance="off")
        self.assertEqual(got[-2:], ["~/x/timer.h:1", "~/x/make.sh:1"])

    def test_run_as_a_verb_is_not_own_setup(self):
        self.assertFalse(A.own_setup("How do I make a systemd timer run every hour?"))
        self.assertTrue(A.own_setup("Why did the last run hang?"))


class RelevanceLive(unittest.TestCase):
    """kb.relevance() on the board's knowledge base: notes, man pages, and questions nothing on the board answers"""

    @classmethod
    def setUpClass(cls):
        cls.s = kb.Searcher()

    def kept(self, q):
        hits = self.s.relevance(q, self.s.search(q, k=4, exclude=A.Agent.SEARCH_EXCLUDE,
                                                 demote=A.Agent.SEARCH_DEMOTE))
        return [h["path"] for h in hits if h["relevant"]]

    def test_own_notes_stay(self):
        self.assertTrue(any("README" in p or "memory" in p for p in self.kept(
            "How much free memory does the 1.7B model need?")))
        self.assertTrue(self.kept("What does GOMP_SPINCOUNT do in Alta Chat?"))   # reranker 0.001, the name counts

    def test_man_pages_answer_general_questions(self):
        self.assertTrue(any(p.startswith("/usr/share/man/") for p in self.kept("What does rsync --delete do?")))

    def test_nothing_on_the_board_answers_these(self):
        for q in ("What is photosynthesis?", "Who wrote Pride and Prejudice?", "How do I bake sourdough bread?"):
            self.assertEqual(self.kept(q), [], q)

    def test_vendored_code_is_not_own_notes(self):
        p = kb.HOME + "/xash3d-fwgs/3rdparty/libbacktrace/libbacktrace/Isaac.Newton-Opticks.txt"
        if os.path.exists(p):
            self.assertEqual(kb.tier_of(p), 2)


if __name__ == "__main__":
    unittest.main()
