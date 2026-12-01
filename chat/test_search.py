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
        if query not in cls.cache:
            cls.cache[query] = [s["ref"] for s in cls.ag.search_files(query, query)]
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

    def test_design_note_found_for_jb_head8(self):
        self.assertIn(DESIGN, self.refs("JB_HEAD8"))

    def test_design_note_found_for_keep_image_cache(self):
        # an expected failure until the small tier-0 chunks (see the module docstring)
        for q in ("ETNA_ML_KEEP_IMAGE_CACHE", "What does ETNA_ML_KEEP_IMAGE_CACHE do?"):
            self.assertIn(DESIGN, self.refs(q), q)


if __name__ == "__main__":
    unittest.main()
