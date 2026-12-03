# Planner LoRA (started 2026-12-02)

Jordan's idea: LoRAs for SmolLM2 that replace long system prompts (save context) and make the model better at
specific jobs, swapped in per job. Facts stay in RAG / topic packs (LoRAs are bad at storing facts); LoRAs carry
skills. First target = Alta Chat's tool planner: its system prompt is 524 tokens of the 640-token planner slot.
Jordan OK'd steps 1-3 (PC only: no engine change, no NPU). Steps 4 (adapter side path in jb_prefill, checked with
--ref) and 5 (NPU run) need his go.

## Layout
- Code (source of truth, board): ~/alta-npu/lora/ -> rsync to the PC, same path.
  - export_prompt.py (board): planner_prompt.json = agent.py's exact planner system prompt + pre-planner rules.
  - common.py: prompt ids exactly like agent.py `_planner_ids` (mode full = today, none = no system message),
    agent.py's parser, the training target format (one-line JSON, the base model's own form).
  - make_eval_real.py -> eval_real.jsonl: 79 hand-labeled planner questions (Jordan's own from saved sessions +
    more of the same kinds; follow-ups in agent.py's "Earlier question / Question" form).
  - gen_data.py (PC GPUs): Qwen3-8B writes questions of known kinds, labels them blind with the planner prompt +
    routing rules; kept only when label == kind. `gen_data.py all --scale 0.75`.
  - train_lora.py (PC GPU): PEFT LoRA, no system prompt, loss on the reply only.
  - eval_planner.py (PC GPU): fp32 greedy, scores tool-set accuracy; results/<name>.json (with reply ids).
  - sim_check.py (PC CPU): llm/ref simulator of today's 1.7B 8-bit layout (l2k "base") + the LoRA as a float side
    path (delta rotated like the weights); fp32 replies teacher-forced, sim takes over at the first difference.
- PC: venv ~/Documents/AI_Projects/.venv-lora (torch 2.15 cu132, transformers 5.25, peft 0.22); labeler
  ~/Documents/AI_Projects/npu-llm/models/Qwen3-8B (16 GB); work dir ~/Documents/AI_Projects/npu-llm/lora/
  {data,adapters,results,logs}. Launch long jobs with `ssh -f ... setsid nohup ... &` (x86-sim-box memory note).
- GPU memory: Qwen3-8B bf16 over both cards (9 GiB cap each); label batch 6 (16 OOMs). eval fp32 full prompt: bs 4.

## Results
- Baseline (fp32, full 524-token prompt, eval_real): 56/79. files 29/30, both 0/5, web 8/13, world facts 2/5,
  read 2/5, none 9/12. It sends almost everything to search_files (jokes, world facts, docs), invents paths
  (/home/user/poetry/winter_haiku.txt).
- Data (gen_data.py all --scale 0.75, 2026-12-02 06:14): 3295 unique questions -> 2682 kept (train 2468, val 214);
  dropped: label != kind 541, rules-first 31, near-copy of eval 25, bad read path 16. Weak spot: "both" (84 of 440
  kept, follow-both 0 of 30): the labeler picks one tool for vague comparisons.
- Baseline 8-bit sim (sim-base-full): 50/79 (fp32 56), same reply 47/79, tools changed on 10: in 8-bit the base
  model stops refusing; "none" questions get search_files / read_file or invented tools (calculate_percentage,
  write_haiku). ~30-90 s per question with the full prompt (8 threads, nice 10).
- Training (bs 16, 3 epochs, ~5 min on the 3080 Ti): qv-r8 (q,v rank 8, 1.6M params, lr 2e-4) val loss .80 -> .069;
  all-r16 (all linears rank 16, 18.1M params, lr 1e-4, bs 8: bs 16 OOMs on the 3060) .80 -> .058.
- fp32 scores, real 79 / val 214 (val = Qwen-labeled, same rules as training: favors the LoRAs; real = fair):
  base-full (524-token prompt) 56 / 138; base-none (no prompt, no LoRA) 13 / 40 (answers instead of calling tools);
  qv-r8 no prompt 65 / 205; all-r16 no prompt 68 / 212. LoRA misses: "both" (needs 2 calls) 0-2/5, a few
  docs how-to -> [] and own-board questions -> web. -> v2 data round: both 1500 + web-docs 400 + follow-both 100
  lines (gen_data.py --only ... --keep-val; v1 data backed up in data/v1/).
- 8-bit sim, first version (now --pessimistic; results renamed simP-*): reply tokens teacher-forced through the
  8-bit PREFILL too. base-full 50/79 (fp 56), qv-r8 59/79 (fp 65); qv-r8's losses: 9 replies flip at token 6 to
  "[]" (no tool). Not the engine's path (it decodes reply tokens on the CPU: int8 weights, int16 activations), so
  sim_check.py now does prompt = 8-bit prefill, reply = decode path; chain sim-chain.sh (PC work dir) reruns
  qv-r8, all-r16, base-full (~1.5 h, CPU).
- Engine-path sim (prompt 8-bit prefill, reply decode path): qv-r8 53/79 (fp 65; 12 replies flip at token 6 to "[]",
  5 at the tool name) = FRAGILE; all-r16 68/79 (fp 68, same reply 71, tools changed 4, net 0) = ROBUST.
  --fp32 check (no quantization, rotated model + rotated delta): qv-r8 30/30 same replies -> the side-path rotation
  in the sim is right. --w8only = int8 weights everywhere, no 8-bit activations (diagnosis, not run yet).
- v2 data: 5241 labeled -> 3170 kept (train 2917, val 253 = old 214 + 39 new); both 298, web-docs 272.
  data/val1.jsonl = the v1 val set (214) for comparable scores.
- base-full on the engine path: 46/79 (fp 56, same reply 51, tools changed 12): today's planner loses 10 in 8-bit.
- v2 adapters (fp32; real / val1 214 / val 253): qv-r8-v2 69 / 205 / 241; all-r16-v2 67 / 212 / 251. both 3/5 each
  (v1 0-2/5). all-r16-v2 regressed on own identifiers ("What does JB_HEAD8 do?", "what model does kb.py use",
  root step 304 -> web_search): the web-docs data ("what does <public flag> do" -> web) taught "what does X do" ->
  web. The model can't know which names are Jordan's; an agent.py rule could (identifier in kb.py's fts_vocab ->
  search_files), next to the existing _unseen_names (names the index never saw -> web).
- 1-3 point differences on 79 questions are noise; the LoRAs (65-69) vs base-full (56) is not.
- Engine-path sims of v2: qv-r8-v2 67/79 (fp 69, same reply 60); all-r16-v2 68/79 (fp 67, same reply 67).
- --w8only diagnosis (qv-r8 v1, int8 weights everywhere, float activations): 67/79 (fp 65, same reply 70) -> v1's
  fragility (53) came from the 8-bit ACTIVATIONS of the prompt prefill (NPU format), not the int8 weights.
- Table: `report.py` on the PC (results in WORK/results).

## State at the end of 2026-12-02 (steps 1-3 done)
Summary, real set (79), fp32 -> engine 8-bit sim: today's planner (524-token prompt) 56 -> 46; LoRAs with NO
system prompt: qv-r8 65 -> 53, all-r16 68 -> 68, qv-r8-v2 69 -> 67, all-r16-v2 67 -> 68.
Candidate for step 4: qv-r8-v2 (1.6M params = ~1.6M MACs per token on the CPU side path, ~11x cheaper than
all-r16; 3 MB fp16) or all-r16 (most robust, 36 MB). Same-config v1 was fragile, so check the engine's own --ref
arithmetic before trusting the sim margin.
Open: "both" (2 calls) only 3/5; own identifiers sent to the web by v2 (agent.py rule idea above); the planner's
prefix would become empty in agent.py (cache slot 1 holds no system message), saved prefixes need the adapter
in their key. Steps 4 (jb_prefill side path, --ref on CPU) and 5 (NPU) need Jordan's go.
PC disk: .venv-lora 5.6 GB, Qwen3-8B 16 GB (deletable when no more labeling), work dir 160 MB.

## Step 4 (Jordan's go 2026-12-02 "delete the qwen for me and let's move on"; CPU only, no NPU)
- Qwen3-8B deleted from the PC (+ its 12 KB HF cache stub), 2026-12-02.
- Adapter chosen: qv-r8-v2. Copied to the board: npu-llm/lora/adapters/qv-r8-v2 (+ PC results in npu-llm/lora/results).
- export_adapter.py (board venv, ~40 s): PEFT -> npu-llm/models/jb/lora/planner-qv-r8-v2.jba (6.9 MB): A' = Q.right(A
  * ln1), B' = s B (v: Rv.rows_t), checked against the sim's rotated full delta: max rel err 2.6e-7; rotation signs =
  the aux file's.
- jb_prefill (llm/l3/jb_prefill.c, glue/jb_glue.c; header "2026-12-02 ... LoRA SIDE PATH"): --lora FILE[@SLOT],
  --lora-check, JB_SERVE_REF_CHUNK=2 (always chunk). Side path added before RoPE in the chunk (jbg_qkv_rope_add; the old
  jbg_qkv_rope_x = it with NULL) and after the qkv GEMV in decode (position 0, replies). Per slot in --serve (slot's
  SAVE / LOAD fingerprint includes the adapter; info JSON "lora": {"1": name}). Not with a PROMPT file.
  Test build: npu-llm/bin/jb_prefill-lora-wip (not the app's). --lora-check: PASS, worst rel err 1.1e-6, 24 layers.
- Checks: llm/l3/lora-offline.sh (135M --ref, no adapter = the app's 20811b2f bit for bit: --all, offset test, serve
  single / pair); lora/engine-serve.sh + engine_check.py (1.7B --ref --serve, adapter on slot 1, the 79 questions,
  CHUNK=2: prompt = emulated NPU chunk, reply = decode; compared with fp32 and the sim);
  npu-llm/lora/planner-turns.i32 (332 tokens of planner turns) for --offset-test with / without the adapter.
- Results (2026-12-02, all CPU, no NPU):
  - lora-offline.sh (lora-wip build): no adapter = 20811b2f bit for bit (R1 --all, R2 offset test, R3 serve single +
    pair): PASS.
  - 1.7B engine run with the real adapter (engine-serve.sh): loaded fine (info "lora": {"1": "planner-qv-r8-v2"}), then
    the first question's emulated chunk thrashed the board (int8 weights 1.7 GB + 4 Claude sessions; swap 1.4 -> 1.9
    GB); the memwatch watchdog stopped it after 2 min, board back to ok. Not runnable next to the other sessions.
  - So the wiring was proven on the 135M with random test adapters (fake_adapter.py; export works with the 135M's
    dense rotation too) - lora-wiring-135m.sh: chunk vs decode with the adapter at the base noise level while the
    adapter moves the logits far more (strength sweep in the script's header; 0.5 x scrambles the model and leaves
    the 8-bit ranges); slot 0 bit-identical to a server without --lora; slot 1 changed; SAVE in slot 1 -> LOAD refused
    in slot 0, accepted in slot 1.
  - --lora-check: 1.7B planner adapter PASS (1.1e-6), 135M test adapters PASS; a 1.7B adapter on the 135M is refused.
  - Build named jb_prefill-9e3f5d40 (sources llm/l3/jb_prefill-9e3f5d40.c, glue/jb_glue-9e3f5d40.c). Alta Chat still
    runs 20811b2f; nothing in chat/ changed.
  - Final checks on 9e3f5d40: lora-offline.sh ALL PASS (runs/lora-off-9e3f5d40; the run dir lora-offline-9e3f5d40-*
    "FAIL R3" = its socket path was 113 bytes > 108, neither server started: the script now refuses long run dirs);
    lora-wiring-135m.sh PASS with the 0.1 x test adapter (numbers in llm/DESIGN.md 2026-12-02 LoRA section).
- 2026-12-02 evening, Jordan: "Do 1 2 and 3" (+ keep in touch with the Alta Chat session ai-projects-fa; it
  committed its chat work as 97d99d0 without my hunks). Jordan closed two idle Claude sessions for RAM.
  - Step 2 = NPU (lora/lora-npu-ladder.sh, unit alta-lora-ladder): L1 = pair-ladder Q1-Q6 on 9e3f5d40 without an
    adapter: ALL PASSED, every hash + served ids = the 20811b2f glue ladder (runs/llm-lora-ladder-20261202-164022);
    L2 = the 1.7B as the app starts it + --lora planner@1, engine_check.py: **65/79** (fp32 69, sim 67), server /
    client rc 0, no kernel warnings (runs/llm-lora-planner-20261202-164933, results eng-qv-r8-v2-npu.json). Only 20
    prompts took an NPU chunk (15 ok), 59 went to CPU decode (50 ok): short prompts + a slow first chunk under memory
    pressure -> the timing rule. Misses vs fp32 = borderline own-name questions to web_search (GOMP_SPINCOUNT, kb.py,
    memwatch, JB_HEAD8 follow-up); 2 flips the other way. ai-projects-fa: Agent.localize (97d99d0) rescues GOMP_SPINCOUNT
    and JB_HEAD8, not "memwatch report", "kb.py" or follow-ups (OWN_SETUP additions = Jordan's call).
  - Step 3: chat/agent.py (JbBackend.lora; _planner_ids: empty planner prefix when info "lora" has "1"; ids checked =
    the training format, 18 vs 547 tokens) + chat/engine.py (ENGINE = 9e3f5d40, PLANNER_LORA = True, 1.7B lora=...,
    start() adds --lora FILE@1; dry run OK). Uncommitted. Step back: ENGINE = 20811b2f + PLANNER_LORA = False.
  - Step 1 (1.7B CPU mode = the app's CPU backend: every prompt token through decode): attempt 1 thrashed with 4
    sessions (stopped by hand); attempt 2 hit a stale socket (engine-serve.sh now clears stale files); attempt 3 after
    the NPU ladder: **64/79** (fp32 69, NPU 65, sim 67), same reply as fp32 67/79, 21.5 min, no thrash
    (runs/lora-engine-qv-r8-v2-cpu-*, results eng-qv-r8-v2-cpu.json). Misses vs fp32: root step 304, kb.py, JB_HEAD8
    / DMA follow-ups -> web, keyboard -> [].
  - App session (Jordan "Start Alta Chat on the 1.7B and test the planner"; lora/planner_session.py = chat/agent_session.py
    with 11 planner turns, NPU, engine.start as the app): runs/chat-agent-20261202-222313, engine rc clean, no kernel
    warnings. Planner prompt 15-30 tokens (was 547); 6/8 planner calls right after localize (JB_HEAD8 web->files
    rescued; follow-up, web, both, no-tool OK); memwatch + kb.py -> web (as in the evals). Planner call ~16 s warm (same
    as the old prompt once its prefix was cached; the old first call per engine start was 123 s for 547 tokens, the
    LoRA's first call 33 s). Answer-side problems (not the adapter's routing): the adapter's query "JB_HEAD8 function"
    pulls chat/README.md:17 (Fallbacks bullet, names JB_HEAD8 next to "function-calling") to the top of search_files ->
    the 1.7B answered from it although engine.py:55 + PROGRESS were sources 2-3; turn 4 answer wrong (picked a version
    off a web "older-versions" page). NOT a problem (ai-projects-fa checked): search_files excludes runs/chat-agent-*
    (Agent.SEARCH_EXCLUDE), only the kb.py CLI shows those session logs. ai-projects-fa offers Jordan a filler-word fix.
  - Rerun after ai-projects-fa's localize + filler fix (Jordan's go; runs/chat-agent-20261202-230831, clean): kb.py ->
    files, right answer (bge-small); JB_HEAD8 + memwatch moved to files BUT run_tools' coverage fallback re-added the
    web and put it first (_coverage counts kb.FILLER words the search now drops: "JB_HEAD8 function" = 0.5 < 0.6) ->
    JB_HEAD8 answered "John Beebe's 8-function model". Passed to ai-projects-fa.
  - Third session after ai-projects-fa's coverage fix (Jordan's NPU OK; runs/chat-agent-20261202-235751, clean, no
    kernel warnings): JB_HEAD8, memwatch, kb.py -> search_files only (no web); JB_HEAD8 answer right in substance
    (8-bit word table, saves memory), kb.py right (bge-small), memwatch describes the tool (events.log not indexed);
    the follow-up's web pick moved to files via the earlier question; turn 4 kept its web fallback but still read
    "Mesa 6.4" off an older-versions page (answer side). Routing: every planner turn right.
  - STATE: steps 1-3 DONE. App switched (uncommitted engine.py + agent.py); next 1.7B Alta Chat session = first real
    use. Open: own-name routing (localize / OWN_SETUP additions, ai-projects-fa offered, Jordan's call), "both"
    questions 3/5, base planner never run through the engine itself (sim 46).
- Step 4 status (earlier): DONE on the CPU except the 1.7B planner run through the engine (memory). Open choices for Jordan:
  (a) that run with ~2 GB free (close other sessions; lora/engine-serve.sh BIN ADAPTER TAG), (b) step 5 = NPU run
  (needs OK): 9e3f5d40 no-adapter hashes = 20811b2f, then engine_check.py's 79 questions with the adapter on slot 1,
  (c) agent.py: planner prompt mode "none" when info["lora"] has slot 1 (and the planner prefix cache keyed by it).
