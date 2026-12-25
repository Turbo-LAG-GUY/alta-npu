# Alta Chat agent: plan and findings (started 2026-11-26)

Goal (Jordan, 2026-11-26): an agentic Alta Chat with web search, RAG, CAG and a reranker, plus AI-driven compaction
so the 1024-token context stops mattering; automation comes after that works. Maybe an API model later.

## Decisions (Jordan, 2026-11-26)
- Web search: DuckDuckGo via `ddgs`, no key. DuckDuckGo itself answers automated requests from this board with
  HTTP 202 (its bot check) and no results, so the search tries DuckDuckGo first, then Bing, both through `ddgs`.
- Languages: English only for now. No translator.
- RAG sources: anything on the system.
- Compute: the board only. The x86 PC was used only for the planner prompt test (development, not runtime).

## Model choice (measured on the A73s, llama-server Q8_0, 4 threads)
| model | speed | one query | peak RSS |
|---|---|---|---|
| bge-small-en-v1.5 (embedder, 384 dims) | ~200-300 tok/s | 74 ms | 75 MB |
| BGE-M3 Q8_0 | 29 tok/s | 1.0 s | 777 MB |
| BGE-M3 Q4_0 | 30 tok/s | 1.6 s | 574 MB |
| jina-reranker-v1-tiny-en (reranker) | 707 tok/s | ~2 s for 10 passages | 89 MB |

M3 fits in memory but is 7x slower, and English only makes its multilingual edge moot, so: bge-small + jina-tiny.
Models: `~/Documents/AI_Projects/npu-llm/models/rag/`. llama.cpp `llama-server` / `llama-embedding` built 2026-11-26.

## Knowledge base: `kb.py` (built, indexing)
- DB `~/Documents/AI_Projects/alta-chat-data/kb.sqlite` (mode 600; **outside this public repo**: it holds file text).
- The system holds about 281k text files / 5.3 GB, mostly upstream source trees. Dense embedding of all of it would
  take months on this CPU, so:
  - tier 1 (everything): keyword search (SQLite FTS5 / BM25), deduplicated by content hash (about 10 Mesa copies),
    build directories skipped;
  - tier 0 (your own notes and documents: doc files in your own git repos or in no repo): bge-small embeddings too,
    best first (alta-npu notes, handoffs, Claude memory notes, newest first).
- Search: identifier-like terms AND-ed (x2 weight) + each one alone + all terms OR-ed + dense top 40 -> reciprocal
  rank fusion -> at most 2 chunks per document -> jina rerank of the top 10, blended with the fused rank (the tiny
  reranker alone over-trusts surface words). About 2.2 s per search.
  Words count as identifiers by their form (_ or digits, ALLCAPS, CamelCase, file names), not by rarity: in this
  code-heavy index "much" is in 35 chunks, rarer than most identifiers.
- Secrets are never indexed: the path deny list (ssh / gpg keys, browser profiles, keyrings, credential files,
  ~/.claude except its memory notes, ~/.codex, gh tokens, shell history) plus a per-chunk regex scan.
- Embedding runs only while the chat engine is stopped and no NPU job holds the lock. The lock is checked read-only
  via /proc/locks; taking it, even briefly, could make a real npu-run refuse. Embedding uses its own llama-server at
  nice 19 (`alta-kb-embed-bg`), stopped after each pass. App queries use `alta-kb-embed` / `alta-kb-rerank`
  (nice 10, Unix sockets in $XDG_RUNTIME_DIR/alta-chat).
- First full run: `systemd-run --user --unit=alta-kb-index ... python3 chat/kb.py index` (started 2026-11-26 19:26;
  keyword pass ~33 files/s on one A53, about 2.5 h; then the tier-0 embedding, ~300 tok/s, about 2.5 h for
  ~/alta-npu's notes alone). CLI: `kb.py index | search QUERY | stats`.
- TODO: an hourly user timer for incremental runs (install.sh).

## Planner test (x86 PC, same llama.cpp + SmolLM2-1.7B Q8_0 GGUF, greedy)
SmolLM2-1.7B was trained on a fixed function-calling prompt (the model repo's instructions_function_calling.md).
It answers only `<tool_call>[...]</tool_call>`; for "no tool needed" it writes a refusal sentence instead of `[]`.
Script: scratch `planner_eval.py` (32 cases + 12 held out).
- With the topic-aware tool descriptions (`desc`: search_files names the projects, web_search lists the
  public-information kinds), and "no tool call" read as "no tool": about 27/32. The held-out set with the plain
  descriptions: about 10/12.
- Errors: unneeded searches ("make this more formal" -> search_files "late"), files and web swapped (SearXNG ->
  files), invented paths (/home/user/...).
- Fixes in the design: a relevance gate (rerank score) drops weak local hits; if local search finds nothing relevant
  it falls back to the web (every web query is shown in the chat; setting: on / ask / off); paths come from the
  user's message by regex, never from the model.
- Planner prompt = 532 tokens. It runs in its own cache slot, not the chat's 1024.

## The engine limit that drives the next step (jb_prefill.c chat_serve)
The NPU chunk always covers positions 0..256. Every token after that is a CPU decode step, about 250 ms per token on
the 1.7B (4 tok/s). For an agent that is the bottleneck: a 300-token tool result in the middle of a chat costs about
75 s, and re-reading a 1024-token context after a compaction costs about 3 min. Separately, the single prompt cache
means the planner prompt and the chat context would evict each other every message.

Engine changes (C, jb_prefill.c):
1. **Offset chunks:** a 256-token NPU chunk at any position p. The NPU jobs (linear layers) are position-free; the
   CPU side gets RoPE at p.., causal attention over cache[0, p) + the chunk, and the KV written at p. Expected: about
   100 tok/s prompt processing for the whole context (2.5 s per 256 tokens) instead of 4 tok/s after token 256.
2. **Cache slots:** `GEN` takes a slot id; slot 0 = chat (1024), slot 1 = planner (768, about 144 MB fp16 KV).
3. **CAG:** the planner slot's fixed prefix (system + tools, 532 tokens), and pinned facts at the head of the chat
   slot, stay resident. Option: save / load them to disk so a new engine start skips that work (KV = 192 KB per
   token).
4. Optional: next-token logprobs (`SCORE`) so the planner picks a tool in one forward pass instead of generating
   about 30 tokens (about 7 s).
Verify on the CPU (--ref) and with the fake NPU first. **NPU ladder only with Jordan's OK.**

## Compaction design (after offset chunks)
Budget for the 1024 chat slot: pinned head (system + facts, ~120) | running summary (~120) | recalled turns or
passages (~250) | recent turns verbatim (~350) | reply room (~180).
- Every finished turn goes into the knowledge base as `chat://<id>/<turn>` (tier 0), so nothing is lost.
- When recent turns overflow, the oldest are folded into the running summary by the 1.7B while the chat is idle, in
  big steps (to about 50% full), since each compaction re-reads the context (about 10 s with offset chunks).
- Each turn searches the chat's own turns and brings back the relevant old ones.
- Tool results never enter raw: chunk -> rerank against the question -> best passages within the budget, with
  [n] citations.

## Order of work
1. Knowledge base: built; full index running (user units alta-kb-index, alta-kb-embed-pass).
2. Engine: offset chunks + slots. **Done 2026-11-26: jb_prefill 5947e6ad, offset-ladder 7/7 PASS on the NPU
   (Jordan's OK; llm/DESIGN.md 2026-11-26 section); the app's NPU mode uses it.** 1.7B chat timings still to
   measure on a quiet board (the ladder ran in swap).
3. agent.py + app UI: **built 2026-11-26**, tested against llama-server on the x86 PC (same model, GGUF) and against
   jb_prefill --ref --serve (135M, slot plumbing). Not yet run on the NPU.
4. Compaction + chat memory: **v1 built 2026-11-28 (`memory.py`), tested on the PC dev backend; see below.**
5. CAG snapshots, logprob routing.
6. Automation.

## 2026-11-26 evening: offset chunks, agent.py, findings
- **Offset chunks (jb_prefill 5947e6ad):** `chunk(p0)`, `--slots`, `SLOT k`, `--offset-test P --tokens F`,
  `JB_SERVE_REF_CHUNK=1`. Checks on the CPU (135M, --ref = the packs' exact int8 arithmetic):
  - the default path is byte-identical to 4bfd0dc8 (`--all` logits);
  - offset chunk vs teacher-forced decode: p0 = 256: KL 0.0102, top-1 94.1%; p0 = 600: KL 0.0105, 93.4%. The p0 = 0
    chunk scores KL 0.026, 92.2%, so later positions do better (more context). With the fp16 cache: the same;
  - serving loop (slots 1024,600): greedy tokens equal decode-only's (7/12, 12/12, 11/11 including a shifted chunk at
    a slot's end); slot 0's prefix is reused after slot 1 was used.
  Attention cost grows with p0: 135M 115 ms (p0 = 0) -> 364 ms (256) -> 657 ms (600). On the 1.7B, expect about
  2 s at the end of a 1024 context, against 64 s of decode for the same 256 tokens. Possible later: attend straight
  from the fp16 cache instead of copying it to float per layer.
- **Knowledge base tiers:** 0 = your own documents (embedded), 1 = your other files, 2 = upstream trees and system
  files. A plain question searches tiers 0-1; tier 2 only when the question names an identifier (_ / digits /
  CamelCase / file name / path) or an exact file name. A document copied into an upstream tree takes the higher tier.
  A directory with a license + build file counts as an upstream project root even without .git. Run captures
  (`/runs/`, stdout / strace / *.log) are tier 1. Generated register headers (`asic_reg`, files that are >80%
  #define) are skipped. Walk order: ~/alta-npu, Claude's memory notes, ~/Documents/AI_Projects first.
  - Acronyms (NPU) don't count as identifiers: NPU is rare system-wide but in all of your notes, and as a key
    term it pulled in audit logs.
  - jina-tiny's scores are sigmoid-squashed and overlap between relevant and junk (0.04-0.10 vs 0.01-0.095), so they
    are used for ordering only, never as a threshold.
- **Web:** every engine in ddgs is flaky from this board (each failed some queries on 2026-11-26): the chain is
  duckduckgo, bing, yahoo, google, yandex, brave, mojeek; the first with results wins.
- **Answer format test** (scratch answer_eval.py, real sources, 1.7B greedy): B ("question, then 'use these notes to
  answer in two or three sentences'") beat A ("cite like [1]", which made it list the sources one by one) and C
  ("Context / Question", too terse).
- **The 1.7B copies earlier answers** from history (a new question got the previous answer again). So a new topic
  with sources gets no history, and a follow-up only the last turn. Compaction should hand older turns back as a
  short summary, not verbatim.
- **Per-turn cost on the board (estimate, 1.7B):** planner ~9 s (one offset chunk + ~30 tokens), tools 4-15 s,
  answer prompt ~5 s (2 chunks) + 100-300 tokens at ~4 tok/s.

## 2026-11-28: compaction v1 (`memory.py`)
**Finding that shaped it:** the 1.7B weaves any earlier conversation text in its context into unrelated answers. The
first attempt put extractive notes in the system prompt: after a JB_HEAD8 turn, the next answers about Mesa and the
half ladder became JB_HEAD8 answers. So the design is a CLEAN context plus recall on demand:
- **A new topic:** the system prompt + the question + its sources. No notes and no history. An earlier turn only as
  an extra source on a very strong match (cosine >= 0.75).
- **A follow-up** (it / that / this ..., no back-reference): the last turn verbatim + the planner told the earlier
  question.
- **A back-reference** ("you said / told / mentioned", "earlier", "before", "again", "remind me"): all earlier turns
  searched by meaning (bge-small, cosine >= 0.5 and >= 0.03 ahead of the next); a match becomes the source, no tools.
- **About the chat** ("what have we talked about", "summarize our chat"): the notes (turn n: question; the answer's
  first sentence) as the source.
- **Every finished turn:** a vector, `alta-chat-data/chats/<id>.json`, and `chat://<id>/<n>` in the knowledge base
  (tier 0: search_files finds old chats).
- **Calibration (bge-small):** related back-references 0.62-0.84, 0.11-0.32 ahead of the next turn; unrelated
  0.41-0.53.
- **Result (8-turn script, PC, 1.7B greedy):** prompts stayed at 154-581 tokens; no topic bled into another; "that
  8-bit word table flag you told me about earlier" recalled turn 1 (prompt 186 tokens, no tools) and answered right;
  "what have we talked about" gave a clean summary of the topics.

**Model-written notes are off.** Jordan asked: why not SmolLM2 135M for compaction, with the 1.7B as the chat model
and the NPU doing the reading? Tested first (scratch `summary_eval.py`, `oneline_eval.py`: PC, greedy, the same 4
real exchanges, key facts scored by keyword):
- **Rolling summary** (earlier summary + new exchange): the 1.7B kept the first topic and never added another
  (it copied its earlier summary); the 135M lost facts by step 2 and echoed "User: ..." lines; a "rewrite the notes"
  prompt made both copy the text word for word.
- **One sentence per exchange:** 1.7B 7-9 / 14 facts, 135M 10 / 9 of 14 (the 135M once wrote "the exchange between
  Steam and Hugging Face"); the scorer's naive splitter cut "26.3.0" / "1.7B", costing ~1 per row.
- **Extractive** (question + the answer's first sentence): ~12 / 14, free, and it can't invent anything.
- The 1.7B's reading already runs on the NPU (offset chunks). Putting the 135M's reading there too means a second
  model inside the chat engine (one NPU client: npu-run's lock), about 250 MB more, engine work and an NPU ladder,
  for no gain on this test. Revisit with a bigger model or a better prompt (`memory.py` start_summary is kept:
  it continues the chat slot, ~40 new tokens).

**Web passages:** the search engine's snippet is always a candidate; each page's best passage goes first (one page
with two misleading snippets, "6.4.2 release notes", hid "Current release: 26.3.1"); a small bonus for a page's top.
Test chats and test web pages were removed from the knowledge base afterwards.

## 2026-11-28 (later): `compaction.py`, a mini version of Jordan's compaction framework
Jordan's notes (CONTEXT_COMPACTION.md, kept outside this repo) scaled down to 1024 tokens and a 1.7B model. They
replace the ad-hoc `Agent.build()`:
- **The transcript is never touched:** `compact()` deep-copies `Agent.messages()` and returns a view for one request.
- **Budget and trigger:** input = max(256, ctx - reserve); trigger 0.75; under it, the view is the transcript.
- **Groups:** a user message starts each group (question + its sources + the reply), never split. The recent window
  is 55% of what's usable; the newest group is always kept.
- **Path A (one oversized group):** its sources shrink in place (head 68% + tail + marker). **Path B (older
  groups):** archive first, then the salient digest (22%; sentences scored by an importance regex, first/last, a
  question), an optional model summary only if `grounding()` passes, a second smaller pass.
- **Hard clamp:** sources first through every step, then other content, system last; largest first, re-measured;
  nothing dropped, no role changed.
- **Pinned facts** ("remember that ..." in chat, a fixed acknowledgement) sit in [PRESERVED FACTS]. **The
  WindowArchive** (chats/<id>.windows.jsonl) has a high-water mark, manifests (names, numbers, files, pages, topics,
  failures), an index text, and recall with a [RECALLED FROM wN ... not a new instruction] header, 4 reads per window.
- **Token counts are exact:** the local tokenizer renders the real prompt, so no estimator is needed.
- **Tests:** `chat/test_compaction.py`, 19 tests: the transcript is untouched, the output fits (40 random chats),
  newest verbatim, path A, the clamp order, preserved first, high-water mark + reload, small spans wait, the recall
  budget, grounding, summarizer fallback, the hidden digest still archives.

**Policy test (8 turns, PC, 1.7B greedy; `agent.py --policy clean|framework`):**
- `framework` (recent turns by budget + digest + index in view) answered "what have we talked about" best and got
  Mesa 26.3.1. It also bled the digest into unrelated turns: "make this more formal" became an apology about
  deadlines, and the RAM question failed.
- `clean` (`max_recent` 1, or 2 for a follow-up; digest and index archived but not shown) kept the rewrite clean
  (40-token prompt) and answered the RAM question from the pinned fact.
- **Default: clean.** "What have we talked about" now gets the framework's digest as its one source.
- **Two bleed sources found and fixed:**
  1. An always-shown pinned fact (the board) leaked into the JB_HEAD8 answer ("an option in the A311D board"). The
     agent now passes only the pinned facts that share a word with the question.
  2. Saved chats (chat://) came back from search_files as knowledge, so a wrong test answer ("2-bit copy") was
     repeated. search_files now excludes chat://; this chat's turns come back through recall. The CLI test mode
     (store=False) keeps nothing.
- **Prompt sizes over 8 turns:** 40-634 tokens (clean).

## 2026-11-28: first agent session on the NPU (Jordan's OK) -> memory is the limit
`chat/agent_session.py` (9 scripted turns, 1.7B, greedy, store=False; runs/chat-agent-20261128-021019). It was
stopped after turn 1 because of swap thrash:
- MemAvailable at the start: 1.6 GB (four Claude processes held ~1.2 GB). The session needs ~2.3 GB: NPU buffers
  ~1.5 GB, read in full by every decoded token, + 2-slot KV 320 MB + int8 head 101 MB + agent + search models.
- Turn 1 took 1026 s: planner 492 s, chat prompt (3 chunks) 325 s, decode 1027 ms per token; 880k pages swapped
  in. The reply was correct and grounded. The engine QUIT cleanly (npu-run rc=0, trips 0, no kernel warnings).
- **Next run:** close the other Claude sessions first (Jordan will).
- **Memory cut made:** `Agent.release_models()` stops the embed + rerank servers (~165 MB) before each engine
  generation when MemAvailable < 2.6 GB (setting release_search_models: auto / always / never). The next search
  restarts them.
- **Possible later cuts:** a smaller planner slot, an 8-bit KV cache (~160 MB; engine work + NPU check).
- **AXI SRAM** (Jordan asked: the indicator never shows it in use): correct. The engine runs without
  ETNA_ML_AXI_SRAM on purpose (axi-ladder 2026-11-22: the LLM's inputs no faster there than in DDR); the kit
  scripts, the demo and the upscaler's strips use it.

## 2026-11-29: the 9-turn agent session on the NPU completed (Jordan's go) + fixes from it
`chat/agent_session.py`, 1.7B on the NPU (jb_prefill 5947e6ad, slots 1024,640), greedy, store=False; boot 52a00d16
(cma=128M); runs/chat-agent-20261129-024231. All 9 turns ran; npu-run rc=0, STOP clear, trips 0, no kernel warnings.
- **Memory:** load 90 s with only 419 pages swapped in (the smaller CMA pool helped), but every turn swapped
  (35k-385k pages in; MemAvailable min 417-612 MB): three Claude sessions (~1.1 GB, one busy), gnome-shell and the
  engine itself (~100 MB of its own memory in swap) were the top page-faulters. Timings still NOT valid: decode
  290-420 ms per token (clean: 253), 1577 in one planner call; prompt chunks 11-22 s (clean ~2.1-2.6), the last
  turn's 2 chunks 5.7 s. When nothing was evicted the planner's cached prefix worked: 14-16 new tokens in 3.9-6.2 s.
- **Turns:** 1 2 3 7 right (JB_HEAD8, why it saves memory, Mesa 26.3.1 from the web, the pinned RAM fact); 6 = fixed
  acknowledgement (0 s). Wrong: 4 (the right incident note was hit [1], the 1.7B answered from [3], the swap-stall
  incident), 5 ("make this more formal: ..." -> FOLLOWUP matched "this", the planner got the earlier topic and
  searched "half ladder" + "NPU" -> an apology about technical issues), 8 (back-reference: recall refused because
  turns 1 and 2 scored alike, 0.640 vs 0.618, lead < 0.03 -> file search -> an m68k source file), 9 (the 1.7B's
  summary of the notes was muddled).
- **Fixes (agent.py / memory.py), checked against the PC's llama-server (same model, Q8_0, greedy):**
  - TRANSFORM rule: the message carries the text to work on ("make this more formal: ...", "translate ...:",
    "rewrite:\n...") -> no tools, not a follow-up. Turn 5: 40-token prompt, "I regret to inform you that I will be
    running late. My apologies for any inconvenience caused."
  - useful_call(): a planner query with no content words ("Why") or one plain word beside other calls ("NPU")
    is dropped (identifiers, paths, numbers stay).
  - Back-reference: when two turns tie, both come back (k=2, min 0.55), in chat order; recalled turns carry the
    names their question used ("about: JB_HEAD8"). Turn 8: "The 8-bit word table flag you mentioned earlier is
    JB_HEAD8."
  - "What have we talked about?" is answered from the turns themselves (question + the reply's first sentence),
    no model (setting meta_answer: list / model); overview turns are skipped by recall.
  - The pinned-fact acknowledgement says "your board", not "my board".
  - The best source gets a double share of the source budget. Turn 4 is still wrong on the PC (it mixes in the
    L3 k24 incident): the answer sits deep in a long note; a 1.7B limit for now.
- **Next for memory (not built):** mlock the engine's own memory (int8 head 101 MB + both KV slots 327 MB =
  428 MB, under this account's 470 MB RLIMIT_MEMLOCK) so the other programs swap instead of the engine; a new
  engine binary -> needs an NPU run (Jordan's OK) before the app uses it.

## 2026-11-29 (later): memory-locking engine proven on the NPU + the AXI SRAM pieces test (Jordan's OK)
- **jb_prefill 399c19dd** = 5947e6ad + `--serve` mlocks the int8 head, both slots' keys + values and the offset
  copies (445 MB for the 1.7B; this account's RLIMIT_MEMLOCK is 470 MiB; JB_MLOCK=0 turns it off; the ready line
  reports mlock_mb). 5947e6ad rebuilt from today's tree was byte-identical first; CPU check (135M --ref --serve, 3
  greedy turns): token ids identical to 5947e6ad, VmLck 66 MB. engine.py: ENGINE = 399c19dd, ENGINE_PROVEN =
  5947e6ad, both started with --slots; agent_session.py --trial-engine ran it before it was proven.
- **Session on the NPU (runs/chat-agent-20261129-032806, same board state: 3 Claude sessions open):** rc 0, trips
  0, no kernel lines, VmLck 434 MB -> 399c19dd is the app's NPU engine now. 1034 s for the 9 turns (1479 with
  5947e6ad): planner prompt 3 chunks in 11 s (was 189), cached planner turns 4-7 s, decode 264-367 ms per token
  (was 290-1577; clean 253). Still slow: the answer's chunks in turns 1/2/4 (130-179 s for 2-3 chunks): the chunk's
  work buffers (read-back buffers, glue scratch, attention's per-call mallocs) are not locked and the limit is used
  up. Real fix = free RAM (close other sessions); else a root step raising the memlock limit + persistent scratch.
- **Answers:** the fixes worked on the NPU (5: formal rewrite, no tools, 30 s; 8: "JB_HEAD8" from the recalled
  turns, 41 s; 9: overview, 1 s). New bug fixed: turn 3's page fetches timed out under swap and the timeout escaped,
  so the snippets were lost too and the 1.7B said it can't browse -> fetches that miss 25 s are skipped, snippets
  stay, reranker failure falls back to the search order (tested with hanging fetches: 4 sources in 35 s).
  Turn 4 (half-ladder hang) still mixes incidents.
- **AXI SRAM, pieces-ladder 6/6 PASS (runs/llm-pieces-ladder-20261129-034808):** ms per invoke W1-P0 (today's
  planar input) 4.49; W1-N1 (one transpose into DDR) 14.01; P4 copies in DDR 15.16 / in the AXI SRAM 16.35; P2
  14.54 / 15.44. The AXI SRAM is ~7% slower than DDR here and every transpose path ~3x the planar one: closed; the
  AXI SRAM stays out of the LLM engine.

## 2026-11-29 (evening): cache hot-swap + topic packs (CAG) + exact follow-up reuse (Jordan's OK, SD card)
- **Engine jb_prefill 9e792865** = 399c19dd + `--kv-dir DIR` with `SAVE n name` / `LOAD name`: a slot's first n
  positions (token ids + fp16 keys / values per layer and head) to a file and back; names are bare file names in DIR
  only; LOAD checks model fingerprint, shape, format and size; files 600 (engine.KVDIR =
  alta-chat-data/kvcache on the SD card). CPU test (135M --ref): greedy tokens identical after SAVE -> overwrite ->
  LOAD, in either slot; path, leading-dot, slash, missing, over-length, truncated and other-model files refused.
- **cag.py:** three topic packs from this repo's own write-ups (the Alta board: README "Hardware and software";
  the NPU freeze and its fix: README intro + "What went wrong"; Alta Chat: chat/README intro + "Memory"), each cut to
  a budget ((ctx - reply room) / 2: 384 tokens for the 1.7B, 832 for the 135M) with per-part shares. A question goes
  to a pack when bge-small similarity >= 0.62 with a 0.04 lead (calibrated: 12/15 in-topic questions, 0 to the
  wrong pack, 1 of 17 off-topic: "How do I run a job on the NPU safely?" -> the freeze pack); the last turn's pack
  wins at 0.56; follow-ups keep their pack. A pack turn skips planner + search; the pack sits in the system message,
  the question asks for two or three sentences from the notes above. PrefixCache: before a pack GEN (and every
  planner GEN) the slot's prefix is held / LOADed / marked new; new ones are SAVEd after the reply; 4 GB LRU cap.
- **Exact follow-up reuse:** earlier user messages are re-sent as rendered when they were new; a follow-up with the
  same sources as the last turn does not repeat them (undone if compaction put the last turn out of view); a
  follow-up gets 85% of the budget for the recent window; when the last exchange still does not fit, the follow-up
  names it ("This follows my earlier question: ..."). **Bug found by the tests:** earlier replies were re-sent without
  their "<|im_start|>assistant" header since 2026-11-26 (every follow-up saw them unlabelled): fixed.
- kb.py: one lock around starting / using / stopping the embed + rerank servers (a pack lookup raced the
  background turn store's model release and silently matched nothing for the rest of a chat).
- **Tests:** test_cag.py (9, fake engine: pack prefix saved / held / loaded, pack not rendered twice, packs off,
  follow-up reuses the whole last exchange, dedupe undone + earlier question named, 12-turn compaction keeps the pack
  prefix byte-identical within budget and archives, planner prefix reloaded after an engine restart, naming + LRU)
  + 2 new compaction tests (a system-message pack never changes; the follow-up window) = 30 pass.
- **135M CPU session (runs/chat-agent-20261129-050230):** LOAD 5 ms (page cache), 45 / 84 new tokens instead of 384;
  compaction from turn 3 (views 385-1631 tokens of up to 4756), recall from the archive right.
- **1.7B NPU session (runs/chat-agent-20261129-050840, 15 turns, rc 0, trips 0, 3 Claude sessions open):** pack
  prefixes 67-81 MB, planner 104 MB, saved in 0.2-1.8 s; held 5 times (37-46 new of 450-550 tokens); LOADed twice
  from the SD card in 1.7 / 1.5 s (~40 MB/s cold). Pack turns 34-55 s vs RAG / web turns 72-238 s. Answers right on
  7 of 11 model turns + the ack, overview and recall; wrong bits are the 1.7B's ("8 processing units", "has since
  been removed"). On a quiet board a LOAD (~1.7 s for a 340-token pack) + one chunk (~2.5 s) vs two chunks (~5 s)
  saves ~1 s; the bigger win is skipping planner + search and keeping the pack held across follow-ups.

## 2026-12-01: extractive selection as combinatorial optimization (Jordan: "build both and test on the PC")
- **`compaction.select()`**: budgeted maximum coverage (Hirao, Suzuki & Isozaki's "Automatic Summarization as a
  Combinatorial Optimization Problem"; McDonald 2007; Gillick & Favre 2009). Value = concept weights covered once
  (or w, w d, w d^2 ... with a decay d: saturating coverage, Lin & Bilmes 2011) + unit bonuses + adjacency x link
  for kept neighbours. Exact branch and bound (fractional-knapsack bound over standalone values), greedy + best
  single unit as the first incumbent, 20000-node cap (then best found, `exact` False). Matches brute force on
  random cases incl. decay and links (test_select.py, 10 tests; all 40 chat tests pass).
- **`salient_excerpt` (digest lines)** now uses it: each important term worth 3 once, not per match. Found on the
  way: **IMPORTANT matched every 3+ letter word** (its capitals branch ran under re.I), so the "salient" score was a
  word count; fixed with `(?-i:...)`. memory_lines re-picks sentences at a smaller line size instead of cutting.
  Offline, 38 real replies, distinct important terms kept at 220 chars: 78 as shipped -> 116 regex fix alone ->
  125 with select() (literals 23 -> 48 -> 48); at 74 chars 58 -> 64 -> 64. Only the `framework` policy and
  `notes_source` reach the digest, so the default `clean` chat does not see this.
- **Source block, `source_select: "optimize"` (opt-in, default stays `"window"`)**: sentences chosen across all
  sources; query words are per-source concepts with decay 0.5, content words / literals weighted by how often they
  sit in query-hit units, bare numbers less, adjacency only next to a query hit. Memoized per turn.
- **PC A/B** (1.7B Q8_0 llama-server, greedy; tool results of the window arm replayed in the other, so both answer
  from the same sources): 11 single questions with a gold fact + the 9-turn session, 2 runs. Run 1 (first
  objective): in view 7 vs 8 of 9, in the reply 4 vs 3 of 11; run 2 (objective above): in view 7 vs 7, reply 4 vs 5.
  **A tie.** Better: follow-ups (turns 2 / 8 "101 MB instead of 201 MB" both runs), "53 clean starts". Worse in
  run 1: the Mesa release list and JSON number lines took the budget (fixed by the decay / query weighting).
  The 1.7B misreads facts that are in view either way (L3 hang, Teflon cache). Selection 3-750 ms on the board
  (with the nightly index refresh running); about half the source blocks hit the node cap.
- **Session logs out of search_files (Jordan's yes, same day):** kb returned old `runs/chat-agent-*/session.json`
  files, so earlier model answers came back as sources (turn 1's wrong "chunk decoder" answer was copied from one),
  the same loop as chat://. `agent.SEARCH_EXCLUDE = ("chat://*", "*/runs/chat-agent-*/*")`, passed as
  `kb.Searcher.search(exclude=...)`; the kb.py CLI is unchanged (Claude's lookups still see them). The exclusion
  has to act BEFORE the candidate cut: 36 of the 74 chunks naming JB_HEAD8 are session logs, and filtering after
  the top 40 left llm/DESIGN.md (BM25 ranks 72-73) out; now 3x over-fetch, drop, cut. "JB_HEAD8" now finds
  chat/README.md, PROGRESS.md:2755 (101 vs 201 MB), llm/DESIGN.md:185 (int8 head); PC answers are grounded in them
  (8-bit word table, ~50% less memory) but the 1.7B still adds "32-bit floats" and "Mesa-LLM". Other queries same.
- **The two "misses", traced:** neither is ingestion. AXI SRAM CPU speed: the numbers (59 ns) live in PROGRESS.md,
  the alta_sram.c header and Claude's memory note npu-axi-sram.md (search hit 3 for the plain question); the README
  the search ranks first has no ns figures, and the planner's query missed the memory note. ETNA_ML_KEEP_IMAGE_CACHE:
  explained in llm/DESIGN.md:99-109, but an identifier query's keyword candidates (240) are filled by short run
  artifacts that merely set the variable (env.txt, summary.json, meta.txt, ladder scripts); no DESIGN.md chunk in
  the top 40. Ranking: /runs/ files (LOW_VALUE_DIRS) are keyword-only but not down-weighted.
- **Run captures ranked below the notes (Jordan's yes, same day):** `agent.SEARCH_DEMOTE = ("*/runs/*",)` ->
  `kb.Searcher.search(demote=...)`: a chunk whose every path is a run capture counts 0.5x in each candidate list
  (re-sorted before the cut) and in the final blend; ranked lower, never removed. Identifier questions no longer
  lead with env.txt / summary.json / meta.txt (ETNA_ML_KEEP_IMAGE_CACHE: incident README first, then the ladder
  scripts); the other 11 eval queries unchanged; no extra search time. **Gap left:** llm/DESIGN.md:99-109 (the
  real explanation) is never a candidate: BM25's length penalty ranks its long chunk 136th of 140 (127 of them
  tier-1 scripts / runs), last even among tier 0. Tried and dropped: a tier-0-only keyword list (DESIGN.md still
  last within tier 0, +0.5-4 s a search). Next idea if wanted: shorter note chunks or a per-term "defines it"
  signal; not built.
- **Tests:** chat/test_search.py: a temp index (exclude everywhere, demote = note above 30 runs without removing
  them, a run-only term still returns its run) + live search_files checks (no session logs, no run capture first
  for the identifier questions, DESIGN.md found for JB_HEAD8; the KEEP_IMAGE_CACHE gap is an expectedFailure that
  reports when fixed). 48 chat tests pass.
- Data (private, includes memory-file text): ~/Documents/AI_Projects/alta-chat-data/eval/select-ab-20261201/
  (ab_eval.py, excerpt_eval.py, ab1/ab2 json + logs, tool_rec.json to replay the same sources).
- **Small tier-0 chunks (Jordan: "let's try smaller chunks", then "go ahead" after the backup, same night):**
  `kb.SMALL_CHUNK = (400, 700)` (target, cap chars) for tier-0 documents only: a new chunk also starts at a top-level
  list item once past the target, and a line longer than the cap is split at ". " / "; " / a space (`split_long`)
  instead of cut. Tiers 1-2 keep 900/1300 and 1100/1400. Predicted first with a temp FTS5 copy (scratch
  chunk_sim.py): DESIGN.md's FIX 1 keyword rank 136 -> ~24. `kb.py rechunk [--dry-run]` (`rechunk_tier0`) re-chunks
  tier 0 from the files and is safe to rerun (matching chunks keep their vectors; changed files are left to the next
  index; chat:// / web:// keep theirs): 325 documents, 6486 -> 11822 chunks, 63 already small, 13 left, 63 s.
  Backup first: ~/Documents/AI_Projects/alta-chat-data/backup-20261201-before-rechunk/ (kb.sqlite + vecs.npy +
  vec_ids.npy, online backup API, 283 s). Re-embedding: user unit `alta-kb-embed-rechunk` (`kb.py index
  --embed-only`, nice 10), ~1.35 chunks/s, about 2 h; it stops if the chat engine or an NPU job starts, and the
  nightly alta-kb-index finishes what is left. Search reads vecs.npy, saved every 10 min, so a note embedded a
  moment ago is not in the meaning list yet.
- **Result:** "ETNA_ML_KEEP_IMAGE_CACHE" -> llm/DESIGN.md:114 (FIX 1) first; "What does ... do?" -> second (keyword
  rank ~30, meaning rank 8; never a candidate before). "JB_HEAD8" -> DESIGN.md:179 first (was 4th). The other 12
  eval queries keep their notes, except the ones whose best hit is a Claude memory note (Teflon disk cache, clock,
  freeze after power-up, AXI SRAM latency): those notes (prio 2.18) are embedded last, so until the pass ends they
  are keyword-only and drop out of the top 4. Embedding finished 05:32 (14171 vectors, 2.6 h at 1.52 chunks/s):
  the 16 queries then had their memory notes back (Teflon cache 1st, clock 2nd, conv 2nd, swap stall 1st, freeze
  notes in the top 4; the AXI SRAM latency answer is README.md:140's table), KEEP_IMAGE_CACHE 1st for both
  phrasings; 52 tests pass.
- **This app's own tests out of search_files:** the nightly index (03:48) took chat/test_search.py in, and it holds
  the eval questions verbatim (2 of the top 4 for the KEEP_IMAGE_CACHE question). SEARCH_EXCLUDE adds
  `*/alta-npu/chat/test_*.py`. test_search.py: the KEEP_IMAGE_CACHE check is a normal test now (both phrasings) and
  "own answers" also checks the test files. 52 chat tests pass.
- **Rollback:** `systemctl --user stop alta-kb-embed-rechunk`; restore the three backup files into alta-chat-data
  (delete kb.sqlite-wal / -shm first); in kb.py `add_text` pass `small=False` (or set SMALL_CHUNK to (900, 1300)).
  Files indexed since the backup are picked up again by the next index run.

## 2026-12-14: small model vs copying lines, again (Jordan: "Could alta chat be used to save tokens now?")
- **chat/excerpt.py** (new, CPU only): the lines of one big file that answer a question, within a token budget, by
  compaction.select (lexical relevance x coordination, the kb index's bge vectors as a once-per-chunk concept, novelty
  of words / literals). For Claude sessions: `excerpt.py FILE -q "..." -b 400` instead of reading the file.
- **Test** (private data + script: alta-chat-data/eval/summary-20261214/, REPORT.md; SmolLM2 Q8_0 on the PC, greedy).
  The 2026-11-28 exchanges were scratch and gone, so A uses 4 new real exchanges (17 facts):
  one sentence per exchange: 135M 3/17, 360M 9/17, 1.7B 12/17, extractive (question + first sentence) 5/17. These
  answers open with filler ("Sure, I'd be happy to explain!"), so the extractive notes lost this time.
  B, a question about the notes + a ~6000-char passage (7 questions, 23 facts): 135M 1/23, 360M 6/23, 1.7B 11/23,
  with wrong statements in 6/7, 7/7 and 3/7 answers (360M: SoC DMA "17-37x faster than the CPU"; 1.7B: k6v4 "3.05x
  larger", "TOPS (Transfer of Operations Per Second)"). excerpt.py on the passage: -b 150 13/23, -b 400 18/23; on the
  whole file: -b 400 16/23 (~465 tokens), -b 1000 18/23; never wrong. Model summaries for Claude: ruled out again.
- Possible follow-up for Alta Chat itself (not built): the 1.7B's one-line notes beat the extractive notes on A.
- **Same 7 questions through the WHOLE agent** (Jordan: "the full agent with all its tricks could probably do
  better"; agent_eval.py, 1.7B Q8_0 on the PC via LlamaServerBackend, ctx 2048, Auto, seed 1, web off; RAG +
  reranker + CAG packs + relevance gate + certainty on; no topic probe / planner LoRA = engine-only): 7/28 facts.
  Finding worked (right note in view 6/7: freeze via the CAG pack, the rest via search; kvq: no sources, "As an AI
  ..." labelled unsure). Reading did not: wrong statements in 4/7, ALL labelled sure (SoC DMA "17-37 times slower
  than the A73 DMA engine", step 5 "partially implemented" from yesterday's index, SRAM block sizes made up, "256
  chunks before and after"). Bare 1.7B with the passage handed to it: 11/23. So the tricks fix finding, not reading.
- **A bigger model on the PC's GPUs** (Jordan: "Use my GPUs and use a new model like qwen4"): Qwen4-35B-A3B (MoE,
  3B active; unsloth UD-IQ4_XS, 32 GB) in llama.cpp b13298 CUDA on the RTX 3080 Ti + 3060, ~10 GB each, ~84
  tokens/s, thinking off. qwen_eval.py, the same 7 questions, every specific claim checked against its source:
  passage (the same saved passages) 19/23 (complete lists 23/28), 0 wrong; excerpt.py -b 8000 on the whole file,
  then Qwen4 answers citing lines: 18/23 (23/28), 0 wrong, 5-8 s, ~80-300 tokens out. The whole agent, Qwen4 behind
  a backend that turns the SmolLM2 ChatML ids into chat messages (and Qwen4's `<function=...>` tool-call tags into
  this file's JSON `<tool_call>`, without which it never searched): app budgets (ctx 2048, sources <= 700 tokens)
  11/28, 1 wrong labelled sure (SRAM: read an old "not enforced yet" rule as enforced) + 1 hedged (step 5 "partial":
  the 700-token cut dropped "done"); wide (ctx 8192, sources 3000, k_files 6) 16/28, 0 wrong, 15-20 s. vs the 1.7B:
  11/23 with 3/7 wrong, and 7/28 with 4/7 wrong through the agent. The agent's facts are lower because its chunks
  are smaller than a passage or an 8k excerpt, not because the reading is off. So a big model fixes reading; for
  Claude sessions, excerpt -b 8000 -> Qwen4 gives the facts of a 1000-token excerpt in ~200 tokens, with line cites.
- **chat/ask_pc.py** (built 2026-12-15, Jordan: "build it"): `ask_pc.py FILE... -q "..." [--cited]` = excerpt.py
  -b 8000 on the board -> Qwen4 on the PC (the tested excerpt8k prompt and sampling) -> a 3-sentence answer citing
  (L123), ~5-7 s warm. Starts the server on demand through chat/pc/qwen4-ondemand.sh (pc/llm-ondemand.sh since 2026-12-16; sent over ssh each time, so
  the board holds the only copy): ~45 s from disk, ~6 s while the PC still caches the model; refuses while a PC GPU
  holds > 2000 MiB (a game) unless --force-start; a watchdog stops it after 30 min without a question (tested with
  1 min: stopped at 61 s, GPUs back to 15 / 171 MiB). PC off / busy / failing -> prints why + the excerpt at -fb
  1000. `--status`, `--stop` (also closes the tunnel). Checked: PROGRESS.md freeze question right with 3 correct
  cites (cold, 54 s); a question the file can't answer -> "the excerpt does not contain"; fallback with an
  unreachable host in 6 s.
- **Does ask_pc save Claude usage? Measured 2026-12-15** on all 62 Claude Code session logs (Nov 16 - Dec 15, 11,194
  API calls; script + output in alta-chat-data/eval/summary-20261214/usage_audit.py, usage-audit.txt): reads that
  ask_pc could have answered (notes / logs read without editing them, not handoffs or memory) = 0.3-0.5% of the
  context tokens; counting every mixed command whose file reads were all notes as fully replaceable, 0.6-1.3%.
  Where the tokens go: every call re-sends the conversation (median 204k tokens per call, 74% of all context tokens
  come from calls over 200k); the fixed start (system prompt, tools, memory, ~43k) is 18%; tool output ~30% (command
  output 16%, code reads 7%); the rest is the conversation itself. So ask_pc is a convenience, not a saver; the
  levers are shorter sessions / earlier fresh starts and shorter command output.
- **chat/pc_worker.py** (built 2026-12-16, Jordan: "make it generate code and look for files ... yes build it and
  test it"): Qwen4 on the PC does a whole small job and only its answer reaches Claude. `pc_worker.py find "..."`:
  read-only tools that run on the board (search_notes = kb.py search, grep, find_files, list_dir, read_file; key
  and credential paths refused; find_files stays on one filesystem: the xrdp thinclient FUSE drive hung it for 10
  min). `pc_worker.py script "..." -i FILE...`: the same read tools + run_python, which runs Qwen4's script ON THE
  PC in chat/pc/sandbox.py (Landlock: reads only system dirs + the venv, writes only its job folder; seccomp: no
  sockets, io_uring, ptrace; no network, no multiprocessing; numpy, tokenizers, yaml; inputs copied to inputs/;
  bwrap is not possible there, AppArmor blocks unprivileged user namespaces). Structured tool_calls from
  llama-server (falls back to Qwen's `<function=...>` tags), thinking off, ~2 s per step, <= 14 / 12 steps.
  Transcripts: alta-chat-data/pc-worker/. **Tested on 40 tasks** (alta-chat-data/eval/summary-20261214/worker-eval):
  20 find tasks = a random sample of 560 search episodes from the session logs, answers checked against today's
  files by hand: 19/20 twice (run 1 missed F06 because grep got Qwen's `(?i)` flag as text and reported no match,
  and kb.py search crashed in its reranker: both fixed, the grep tool now uses -P for Perl syntax and shows grep's
  errors, search_notes retries --no-rerank; run 2 gave an incomplete answer to F16, NPUS_NPU_PIPE instead of the
  "two frames in flight" NPUS_NPU_HIST). Median 17 s, mean ~30 s, max 126 s, ~5-6 tool calls. Claude-side tokens:
  61k in the original episodes vs ~7k for the worker's answers (F60 alone was 22k; without it 39k vs ~6.6k). 20
  script tasks: 11 replayed from past sessions (the original script, rerun now, is the reference) + 9 written in the
  same style on the same kinds of files: 19/20 (S02: count right, median 28 s vs 29 s, a different reboot edge
  case), mean 15 s, 1.8 runs per task (it fixes and reruns on errors). Replays: 32.9k Claude tokens originally
  (script + output) vs 7.6k (task text + answer). Ceiling, measured over all 62 logs (worker_share.py): search
  output is 5.4% of context tokens, throwaway scripts (code + output) 6.3% of context and 10.5% of the output tokens
  Claude writes; delegating ALL of them at the measured reductions would save ~9.6% of context tokens, the real share
  is lower (code Claude is about to edit has to be read by Claude itself). Context tokens are mostly cache reads.
- **ask_pc.py --whole + the 1M window on the SSD** (2026-12-15/16, Jordan: "Use the SSD and extend the window",
  "it has a window up to 1 million tokens"): Qwen4-35B-A3B's n_ctx_train is 1,048,576 and only 10 of its 40 layers
  keep a KV cache (the other 30 are recurrent): 20 KB/token f16. Two server profiles in pc/qwen4-ondemand.sh (now pc/llm-ondemand.sh): fast =
  64k window, all on the GPUs (~84 tok/s); long = 1,048,576 window, q8_0 KV (10.9 GB) + indexer, llama.cpp --fit
  puts most expert weights on the CPU: ~210-310 tokens/s reading, 15-27 tokens/s writing. `start any` keeps
  whatever runs (excerpt questions, the worker). --whole numbers every line and sends the whole file: <= 56k tokens
  -> fast, in one go (AGENT-PLAN.md, 15k tokens: 8.5 s, cites right); bigger -> long, and the first read runs on the
  PC as pc/prepare.py (detached; holds prepare.pid so the profile is kept; keeps the idle watchdog off), which saves
  the processed context to the SSD (llama-server slot save, ~17.6 KB/token, refused if < 10 GB would stay free);
  meanwhile --whole answers from the excerpt and says so. Later questions restore it (DESIGN.md, 67.6k tokens: read
  in 252 s, saved 1.19 GB; then restore < 1 s, 528 new tokens, 30 s per answer). Slots: `llm-ondemand.sh slots`,
  `rmslot NAME`; files in ~/Documents/AI_Projects/qwen-worker/slots on the PC's system SSD (28 GB free 2026-12-16).
  **Whole PROGRESS.md** (2026-12-16): 592,852 Qwen tokens read in 34.4 min (292 tokens/s, steady from 330 to 296 as
  the context grew), saved 8.36 GB (14.1 KB/token; / then 21 GB free). Questions after it: restore 16-23 s, answer
  53-105 s in all (writing is slow next to 593k tokens), ~500-770 new tokens read each (the lines appended since).
  6 answers, every cited line checked: all main facts right (installs of steps 110 / 250 / 304 with times and
  sha256s, the first entry of 2026-12-10, "no mention of k6v4" which is true, pointing at the llm-kvq-ladder that
  proved it), 1 wrong detail (step 250's boot id taken from lines later that day). Two server facts found on the
  way: (1) llama-server's --cache-idle-slots (on by default) empties every idle slot when another slot gets a task
  under a unified KV pool (it tries to stash it in the 8 GB RAM prompt cache; 8 GB does not fit, so it is dropped):
  the long profile runs with --no-cache-idle-slots, whole-file contexts live in slot 1 (marker docs/slot1.key on
  the PC; skipped restore when it is already there: 53-60 s per answer), excerpts and pc_worker use slot 0.
  (2) While a big file sits in the unified pool, every other request crawls (pc_worker steps 25-38 s instead of ~2
  s, an excerpt question 62 s instead of ~7): excerpt questions and pc_worker ask for the fast profile, which
  restarts the server (~10-45 s) unless a whole-file read is running.
- **The PC model is Inkling 2 Mini since 2026-12-16** (Jordan: "Switch the model from qwen4 to inkling 2 mini", "This
  model is a looped transformer model", "look stuff up"): Thinking Machines' looped MoE, 24 layers with 6-17 run 3
  times (48 per token, each pass with its own cache), 26.4B / 5.4B active, 1M window, 20 of 24 layers sliding-window
  (1024). ggml-org NVFP4 GGUF (17.6 GB, sha256-checked) in npu-llm/models/gguf/Inkling-2-Mini on the PC, launcher
  run-inkling2.sh beside run-qwen4.sh. pc/qwen4-ondemand.sh -> pc/llm-ondemand.sh with MODEL=inkling2|qwen4 (a server
  running the other model is restarted); ask_pc.py has a MODELS table and ASK_PC_MODEL (default inkling2), pc_worker
  uses it; the saved-context key includes the model. Qwen4's 2 saved contexts (9.1 GB) were deleted: a context only
  loads into the model that made it. Qwen4's GGUF (30.5 GB) is still on the PC.
  - llama.cpp b13298 unrolls the loop: n_layer_all = 48 virtual layers, and the GPU split goes by those, so the
    default put all 24 real layers (15.9 GB) on GPU 0 and the load failed. --tensor-split 13,36 with the 3080 Ti first
    (CUDA_VISIBLE_DEVICES=1,0) = real layers 0-12 on the 3080 Ti, 13-23 + output on the 3060. -sm tensor does not load
    this model; -fa on changed nothing.
  - Speed: fast (64k) 38 tokens/s out, ~480 in (Qwen4 ~84 out); long (1M; --fit puts most experts in system RAM) 10
    out, 98 in (Qwen4 ~20 / ~300). Others report 47-48 out on one RTX 3090. NVFP4 gives no speed before Blackwell;
    IQ4_NL (same size, KL 0.0095 vs 0.0029) not tried.
  - It reasons 80-290 tokens even at reasoning_effort "none" (the model card: the lowest effort is not off; nor is
    llama-server's top-level reasoning_effort; reasoning_budget_tokens 0 made it loop on empty thinking blocks), so
    ask_pc and pc_worker add 1000 tokens of room. Sampling temperature 1.0, top_p 1.0, top_k 0, min_p 0 (every guide).
  - The 40 worker tasks Qwen4 did (alta-chat-data/eval/summary-20261214/worker-eval, --tag=-inkling2): find 19/20
    (F59 named the functions that fill the PWL table, not split_pwl_lut; F25's expected line moved with the 2026-12-16
    kb.py edits, the answer was right), script 20/20 with a rounding rule (the +-0.011 scorer failed 2.7311 vs 2.7 and
    91.97 vs 92; Qwen4 is 19/20 under the same rule). But slower: find mean 65 s (Qwen4 29), script 53 s (15).
  - ask_pc: an excerpt answer with correct cites in 48 s cold; --whole AGENT-PLAN.md (17k tokens, fast) 50 s, then a
    second question reused the cache (515 new tokens, 14 s). Long profile, RESULTS.md (91k tokens): the background
    read took 19 min (81 tokens/s) and saved 1.79 GB (20.5 KB/token; prepare.py's disk check now assumes 21); then
    "context already loaded" 179 s per answer, and after a server restart "restored from the SSD in 5 s", 220 s in
    all (Qwen4: ~1 min per answer). Both answers right.
  - llama.cpp issue 32710 (output "GGGG" when the loop's experts are in system RAM, b12600-b12613) was not seen in the
    long profile at 27k tokens (b13298).
