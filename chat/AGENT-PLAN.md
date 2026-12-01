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
