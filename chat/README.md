# Alta Chat

A GTK 4 / libadwaita chat window for the 8-bit LLM engine (SmolLM2 135M / 1.7B Instruct) on the A311D.

- **NPU mode:** the prompt runs as a 256-token chunk on the NPU. The reply is generated on the CPU, straight from the NPU's own coefficient buffers (mesa-llm `etna_ml_llm_coefs`). The engine starts through `scripts/npu-attempt` → `npu-run`, so it gets the NPU lock, the kernel-error watch, the STOP latch and a PROGRESS.md record. It ends itself after 3 h (`--max-s`), 30 min before npu-run's deadline.
- **CPU mode:** everything runs on the CPU (int16 decode, with no 8-bit activations). It needs no NPU.
- **Engine:** `npu-llm/bin/jb_prefill-<sha> --serve SOCKET` (llm/l3/jb_prefill.c). It runs as the systemd user unit `alta-chat-engine` on `$XDG_RUNTIME_DIR/alta-chat/engine.sock`, so the model stays loaded if the window closes. The protocol is described at the top of jb_prefill.c and above `chat_serve()`. Both modes use 9e792865 (2026-11-29: offset chunks + cache slots + memory lock + SAVE / LOAD), NPU-proven in a 15-turn agent session; the binaries before it (399c19dd, 5947e6ad) passed their own NPU sessions / ladders.
- **Context reuse:** each turn sends the whole conversation as token ids. The engine reuses its cached prefix and processes only the new tokens. From 5947e6ad on, every 256 new tokens can be an NPU chunk wherever they fall (offset chunks). Before that, only positions 0..256 could use the NPU, and everything after was CPU decode at ~250 ms per token on the 1.7B. The engine picks the chunk or decode steps by its running timings.
- **Saved prefixes (9e792865, 2026-11-29):** `--kv-dir` + `SAVE n name` / `LOAD name`: a slot's cached prefix to a file on the SD card (`alta-chat-data/kvcache`, private) and back. The agent saves the planner's tool list and each topic pack once and loads them back when the slot holds something else (exact: the engine reuses only rows whose token ids match). Memory lock (399c19dd): the engine mlocks its int8 head and both slots' keys / values (~445 MB for the 1.7B; `JB_MLOCK=0` off).
- **Topic packs (`cag.py`, cache-augmented answers):** fixed notes on the board, the NPU freeze and Alta Chat, built from this repo's write-ups. A question that clearly matches one is answered from it, with no planner or search; follow-ups stay with it. Settings: `packs` on / off, `kv_cache` on / off, `pack_tokens`.
- **Cache slots (5947e6ad):** `--slots 1024,640` and `SLOT k`. Slot 0 holds the chat and slot 1 holds the agent's tool planner, so the planner's fixed 532-token prompt stays cached.

## Agent (2026-11-26, `agent.py`, plan and findings in `AGENT-PLAN.md`)
- **Tools:** `search_files` (`kb.py`: keyword search over every text file on the board, plus meaning search over your own documents, reranked), `web_search` (`ddgs`: DuckDuckGo first, then Bing, Yahoo, Google, ...; fetches the top pages, extracts their text and reranks the passages against the question; fetched pages are kept in the knowledge base), and `read_file` (only for a path in your message; the private list applies).
- **Routing:** the 1.7B plans in its own function-calling format (about 27 of 32 test messages right). The 135M can't, so it uses cue words. Rules come first: a readable path in the message → read it; "thanks", "hi" → no tools.
- **Fallbacks:** if nothing turns up locally, or the question names something the index has never seen, it searches the web. Underscore names like JB_HEAD8 never go to the web. If the best local hits cover less than 60% of the query's words, the web results go first.
- **Answer:** the question, then "use these notes to answer in two or three sentences", with up to ~4 sources cut around the query's words. History: a follow-up ("why does that...") keeps the last turn; a new topic with sources keeps none, because the 1.7B copied older answers. Compaction will bring older turns back as a summary.
- **UI:** tool steps appear between the question and the answer; sources are listed under it and open on click. Settings: tools on / off, web search on / ask first / off.
- **Knowledge base:** `kb.py index | search | stats | retier`. The database is `~/Documents/AI_Projects/alta-chat-data/kb.sqlite`, outside this public repo. Secrets (keys, tokens, browser profiles, credential files, shell history) are never indexed.
- **Compaction (`compaction.py` + `memory.py`, 2026-11-28):** a mini version of Jordan's compaction framework: the transcript is never changed, each request gets a compacted view (budget, groups, recent window, archive + index, salient digest, pinned facts, a grounding check for model summaries, hard clamp; 19 unit tests in `test_compaction.py`). Default policy `clean`, because the 1.7B copies any old text it sees into unrelated answers. the context stays clean: a new topic gets only its question and sources; a follow-up gets the last turn; "you said / earlier" recalls the matching earlier turn by meaning; "what have we talked about" gets the notes. Every turn is kept in `alta-chat-data/chats/` and as `chat://` in the knowledge base. (The 1.7B weaves any old conversation text into unrelated answers, so old turns come back only when a question asks for them.)
- **Development backend:** `agent.py --llama URL "question" ...` runs the agent against a llama-server with the same model as a GGUF.
- **KV cache:** fp16 and head-major. The 135M's teacher-forced logits vs fp32: KL 5e-7.
- **NPU guard:** the window runs under `no-npu-guard.so` (see the launcher `alta-chat`), because panvk (Vulkan 1.3) probes every render node.

## Generation settings: Auto / Manual (2026-12-02, `autotune.py`)
- **Auto (default):** the settings are picked for each message once the agent knows what the turn is (after the tools ran). Answers from notes, a read file, a topic pack or recall: temperature 0.2 and **no repetition penalty**, because the engine's penalty covers the last 256 ids including the prompt (`jb_prefill.c` `sample()`). That's the question and the sources, so 1.1 pushes the model away from the words it should quote. Code: 0.15, no penalty. Rewrites ("make this formal: ..."): 0.3. Stories, poems, ideas: 0.85. Plain questions: 0.5 (down from 0.7, to stay on the question). The 135M runs a little cooler with a little more penalty.
- **Reply length:** no tight cap, so a slow-to-start answer isn't cut off. Each kind has a generous ceiling (smalltalk 160 … code 768; "briefly" halves it, "in detail" ×1.5), clamped to the room left in the context. A reply that still hits the ceiling raises it for that kind next time.
- **Loops:** a reply whose tail repeats one span (3 times, or 6 times for spans under 8 tokens) is stopped (`STOP`) and trimmed to one copy, and the meta line says "stopped a repeat loop". That kind's repetition penalty then goes up 0.05 (max +0.15) and comes back down 0.01 per clean reply. What it learned is kept per model.
- **Manual:** the spin buttons, used as set (no loop cut). In Auto they are greyed and show the last message's picks, with the reason above them.
- Development: `agent.py --auto 1p7b ...` runs the same picks against llama-server. Tests: `test_autotune.py`.
- **PC A/B (2026-12-02, `test_ab_autotune.py`, runs/chat-agent-autotune-ab-20261202-044644/REPORT.md):** the 1.7B as Q8_0 in llama-server, sampled like the engine. 30 questions × 5 seeds per arm, and every arm answered from the same planner calls and sources. The arms were old (0.7 / 1.1), Auto, and Auto with the old 1.1 penalty.

  | | old | Auto | Auto + 1.1 |
  |---|---|---|---|
  | 15 simple general questions (no tools): right | 75/75 | 75/75 | 74/75 |
  | the same: average reply | 47 tokens | **34** | 44 |
  | 10 questions about the board: right | 23/50 | 26/50 | 25/50 |
  | the same: right in the first sentence | 16/50 | 20/50 | 17/50 |
  | the same: average reply | 94 tokens | **65** | 77 |
  | all 150: right / loops / cut at the length limit | 114 / 0 / 0 | 117 / 0 / 0 | 118 / 0 / 0 |

  Auto is as accurate as the old settings and about 30% shorter. The differences in accuracy are within noise (5 seeds), and the penalty change on its own shows no clear effect. **Sampling isn't what makes simple questions fail:** the plain ones were right in every arm. On the board questions, 4 of 10 were wrong in every arm because the answer never reached the model:
  - The Alta Chat topic pack matched "GOMP_SPINCOUNT" and "which CPU cores" without holding either answer, so file search never ran.
  - The planner sent "the 1.7B model's memory" to the web.
  - File search found SRAM notes without the size.

  When the answer isn't in view, every arm invents one. **Weather:** web search returns no live conditions. "Weather today" found a children's book, and New York found old forecasts, so every arm either said it can't check or made the weather up. A real weather answer needs a weather tool.

## Theme
Menu → Appearance: Light, Dark, or Auto (dark from 19:00 to 07:00, local time). Auto re-checks every minute, so a clock correction (no RTC on the board) is followed within a minute. The hours are `dark_from` / `light_from` in the settings file.

Settings file: `~/.config/alta-chat/ui.json` (Auto / Manual mode, the Manual values, the theme and its hours, Auto's learned adjustments per model).

Install the menu entry and icon (~/.local/share only): `chat/install.sh`. Remove them: `chat/install.sh --remove`.

## Memory (1.7B)
The 1.7B needs about 2.5 GB of free memory; below that the board swaps and replies slow from ~0.3 s to ~3 s per token (CHAT-1p7b, 2026-11-24). The app warns once before loading, but doesn't refuse. Two settings cut what it needs:
- `ETNA_ML_SHARE_TENSORS=1` (mesa-llm): one set of NPU input and output buffers for all layers (llm/l3/share-ladder.sh).
- `JB_HEAD8=1` (1.7B only): an 8-bit copy of the word table. The bf16 table's pages are dropped, so each token reads 101 MB of memory instead of 201 MB of disk-backed pages. Measured on the float model's own hidden states: KL 5.6e-4 / 1.8e-3, perplexity 2.176 → 2.186.

The engine's threads are pinned to the four A73 cores (`GOMP_CPU_AFFINITY=2-5`).
