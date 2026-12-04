# Topic probe: a small net on the 1.7B's own states (started 2026-12-03)

Jordan: "build a small neural net to help the model stay on topic and use the NPU". Chosen design (of three offered):
a probe inside the engine. Facts that shaped it:
- One NPU job at a time (npu-run's lock), and the chat engine holds the NPU for a whole chat: a separate NPU net
  can't run during a chat.
- The engine already has what a probe needs. After the last layer of every prompt chunk, the whole residual stream
  `x` [T+1, D] (all positions, rotated by Q) is in a CPU buffer (jb_prefill.c, end of the chunk path, ~line 780:
  only the last `nl` rows go on to the final norm + head). Between layers too (`--dump` writes x.<l>.f32). In decode,
  `decode_step` has the same state per token (`d->x`). So the probe reads states the NPU prefill already computed:
  ~2048 multiply-adds per position, no extra NPU job.
- Rotation: x is in the Q-rotated basis. A linear probe on x / rms(x) works in that basis with pre-rotated
  weights (w_rot = Q w); rms is rotation-invariant.

## What it does
1. **Sources (prompt pass, on the NPU's output):** the question comes first in the answer prompt, then the sources,
   so each source's positions are conditioned on the question. Probe score per source span = is it about the
   question? Use: if every source is off-topic, stop after PREFILL and answer without them (or try the web);
   per-source scores feed the certainty label.
2. **Reply (decode, CPU):** a score at each sentence end: is the reply still answering the question? Off-topic ->
   stop there and trim (saves ~0.3 s per token of CPU decode too).

## Order of work (stop if a step shows no gain)
1. Data (PC + board CPU): questions (search-eval 36, reference 10, general 12, planner LoRA 79, A/B 30, more from the
   LoRA session's generated 3295), top-k hits from the board's file search, the agent's exact answer prompt.
2. Replies: the 1.7B on the PC (HF, GPU), sampled like the engine, 2-3 per prompt.
3. Labels (PC GPU): Qwen3-8B judges (question, source) relevant / not and each reply sentence on topic +
   supported / off topic / unsupported; bge-reranker-v2-m3 as a second opinion for sources.
4. Features + training (PC GPU): SmolLM2-1.7B-Instruct residual stream at layers 12 / 16 / 20 / 24, mean over each
   source span, state at each sentence end; logistic regression / 2-layer MLP; held out by question.
5. GATE: AUC vs what exists (kb.relevance rule, jina-tiny score, certainty.check). Only a clear gain goes on.
6. Board numerics (board CPU, no NPU): the engine's own states (`--dump`, CPU path) vs the PC's on the same prompts;
   probe score correlation. The LoRA session's sim_check.py (8-bit layout simulator) is the other check.
7. Engine (jb_prefill.c, shared with the LoRA session: coordinate first): `--probe FILE`, a protocol line for source
   spans before GEN and per-source scores after PREFILL, per-token scores in decode; CPU check; then NPU sessions
   with Jordan's OK (agent_session.py).

## Where the engine has the states (checked 2026-12-03, jb_prefill-9e3f5d40.c)
- Prefill: after every layer's down GEMM the residual x [T+1, D] is scattered back to the CPU and normed there for
  the next layer's input (~line 762-775, the `--dump` point). So the probe can read ANY layer during the NPU pass at
  the cost of its own dot products, not only the last one. Q-rotated basis: a first linear layer absorbs Q and the
  per-dimension scaling (W' = W diag(1/sd) Q^T); an autoencoder's target needs one FWHT per scored row.
- Decode: all CPU, d->x per token per layer.

## Labels (2026-12-03, after a 20-question trial)
- Sources: Qwen3-8B P(yes) "does this passage help answer the question" (bge-reranker-v2-m3 kept as a second view).
- Reply sentences, two labels, because one loose "on topic" question passed 124 of 128 trial sentences: SUBJECT
  (is it about the specific thing asked, or drifting to another tool / setting / the system in general) and SUPPORT
  (is everything it states in the notes). The trial's made-up JB_HEAD8 answers are on subject but unsupported
  (support 0.00-0.15); "the SRAM is approximately 2 MiB" support 0.00; "the notes do not say" support 0.90.

## Architectures to try (Jordan's neural_network_types.md, 2026-12-03)
The probe is an MLP / logistic layer (traditional FNN) on a decoder-only Transformer's states. From the list, two
are worth a test in step 4 next to it: a small **cross-attention** head (each source / sentence attends to the
question's tokens instead of an average: a few 2048 x 64 matrices, still cheap on the CPU), and an **autoencoder**
for drift as anomaly detection (learns on-topic reply states, flags sentences it can't reconstruct; needs no judge
labels, so it is checked against them). CNNs are the NPU's strong op, but the probe reads states the NPU already
made; RNN / GNN / generative / RL families don't fit this job.

## From the LoRA session (ai-projects-a9, 2026-12-03)
- Base engine: 851091b = jb_prefill 9e3f5d40 (snapshot llm/l3/jb_prefill-9e3f5d40.c). It won't touch jb_prefill.c
  while this is open without asking.
- Hooks it used for --lora: seg() case 0 (chunk) and decode_step after the qkv GEMV. In --pair mode two chunks
  interleave: read the residual per chunk (its own b->...), not a shared buffer.
- Pattern: opt-in flag, loaded after the aux and before the packs; refuse incompatible modes; the info JSON gains a
  key ("probe": {...}) so clients can detect it; existing protocol lines unchanged.
- Bit-identical proof of the flag-less path: llm/l3/lora-offline.sh OLD_BIN NEW_BIN RUN_DIR (logits --all,
  offset-test, serve single + pair; short RUN_DIR, socket path limit 108 bytes). NPU: lora/lora-npu-ladder.sh L1
  pattern (pair-ladder.sh with NEWSHA / REF; every hash + served id equal to the previous ladder). Jordan's OK.
- sim_check.py (PC): the 8-bit simulator of today's 1.7B layout (llm/ref, l2k "base"); its Prefill / Decode
  classes are where to read hidden states. Free to copy / import.

## Status
- 2026-12-03: plan written. Qwen3-8B judge re-downloaded to the PC (npu-llm/models/Qwen3-8B, 16 GB; delete when labeling is done). Groundwork before it (same night): kb.relevance() gate + reference docs
  (README "Beyond this project's notes", "Relevance check").
- 2026-12-03 03:50, first full run (629 questions from the board: 2440 sources; 1.7B bf16 on the PC, 2 replies each
  -> 5167 sentences; Qwen3-8B labels; PC states). AUC vs the judge, fair ties (average ranks; the first report ranked
  ties arbitrarily and made today's yes/no flag look like 0.36). Two splits: 5-fold by question, and the stricter
  "train on the 498 generated questions, test on the 131 hand-written ones":
  | what                   | today's signals together | probe (MLP, layer 16) | strict: today / probe |
  | source about question  | 0.768                    | 0.856                 | 0.820 / 0.841         |
  | sentence on subject    | 0.636                    | 0.777                 | 0.716 / 0.813         |
  | sentence supported     | 0.628                    | 0.858                 | 0.643 / 0.806         |
  Layer 16 of 24 is best everywhere; MLP > logistic by ~0.01-0.02; the autoencoder lost (0.64-0.77); mean over the
  sentence = state at its last token. Sources: small gain on the hand-written set (today's coverage is already 0.80);
  sentences: clear gain. Not yet compared: certainty.check (reply level, specifics) -> next, per reply. Files on the
  PC: npu-llm/probe/sources-20261203-021802{,-r,-l,-j}.jsonl, .npz, -train.txt (first, tie bug), -train2.txt.
- 2026-12-03 04:50, reply level vs certainty.check (the real baseline; board CPU, out-of-fold probe scores from the PC):
  1258 replies, 243 "mostly supported" (judge: >= half the sentences in the notes). AUC: certainty.check 0.603
  (dont_know counted as trusted 0.617), probe mean over the reply's sentences 0.883; hand-written questions only (262
  replies) 0.672 vs 0.889. Used as the "sure" label on the same 324 replies: 25% mostly supported with
  certainty.check, 54% with the probe. On subject (>= 3/4 sentences): certainty 0.493, probe 0.794. GATE PASSED for
  reply sentences (support + drift); sources: small gain only. Caveats: labels are Qwen3-8B's, not Jordan's; states
  are HF bf16 on the PC, not the board's 8-bit engine (step 6 next: sim_check.py on the PC first, then the board CPU).
- 2026-12-03 ~05:00-05:25, steps 6-7 (Jordan: "Continue and ... after the engine change you can run the NPU"; then
  "Use the real NPU it's a lot faster"):
  - 8-bit check on the PC (probe_sim.py: lora/sim_check.py's simulator; prompt through the 8-bit prefill, reply through
    the CPU decode path): trial correlation with the bf16 states 0.96-0.997.
  - Engine jb_prefill-aaaf6fd4 (source llm/l3/jb_prefill-aaaf6fd4.c) = 9e3f5d40 + --probe FILE / --probe-check / SCORE
    (header comment). Coordinated with the LoRA session (ai-projects-a9: no edits of its own in llm/). Probe file
    chat/probe_export.py -> npu-llm/models/jb/probe/topic-l16.jba (all data) and topic-l16-gen.jba (generated only).
    --probe-check PASS (C vs numpy 1.3e-6). lora-offline.sh 9e3f5d40 vs aaaf6fd4 without --probe: 4/4 PASS
    (runs/probe-offline-1: --all logits, offset-test, serve single + pair ids identical).
  - NPU (probe_serve_test.py --backend npu, 8 hand-written questions on the PC's exact ids, topic-l16-gen):
    clean, ~20 s per question; SCOREs while streaming PASS (tokens identical with and without them). Engine vs
    simulator correlation: source 0.994, subject 0.991, support 0.994; AUC vs the judge (held out): source 0.895,
    subject 0.890, support 0.762 (29-32 spans). The CPU --ref run was abandoned (8-bit chunks emulated on the CPU:
    > 7 min for the first prompt, board in swap).
  - App: engine.py PROBE (False by default) / PROBE_ENGINE / PROBE_FILE, Client.score / score_send, SCORES events;
    agent.py scores the sources after PREFILL and each reply sentence as it ends (SentenceProbe), stops a reply at a
    sentence with subject < drift_cut (0.1; not the first sentence), names sentences with support < unsupported_cut
    (0.2) in the "Not sure" note (only lowers the level); alta_chat.py meta "stopped: it drifted off the question";
    agent_session.py --probe --turns probe. test_probe.py 6 OK (+74 existing).
  - Live agent sessions on the NPU (agent_session.py --probe --turns probe, the app's settings, topic-l16.jba):
    runs/chat-agent-20261203-052331 (scores not logged: fixed) and runs/chat-agent-20261203-054322, 8 turns each,
    clean, ~1.5-3.5 min per turn as before. Unbacked sentences named in the note: "runs on four CPU cores", "The NPU
    executes nothing ...", memwatch as a Python tool (its sources scored 0.89 / 1.00 but every reply sentence 0.00:
    the model ignored them). The 2.5 GB sentence was backed (0.99). False flags too, e.g. the ETNA_ML_SHARE_TENSORS
    list line. The drift stop fired once (systemd timer how-to, turn 8) but left a dangling "2.": fixed after (cut
    right after the last kept sentence; a drifting last sentence is trimmed after generation). test_probe.py 8 OK.
  - Not built: dropping sources the source head scores low (conservative rule: removes 58 of 275 junk sources the
    relevance gate lets through, loses 23 good ones). App default: engine.PROBE = False until Jordan decides.
- 2026-12-03 ~06:10-06:40, Jordan: "Do 1 2 and 3" (app default on, leave out off-topic sources, commit + push):
  - engine.PROBE = True; settings switch "Topic check (NPU probe)".
  - Source drop (agent._probe_drops, drop_cut 0.05): file hits with p < 0.05 while another source has p >= 0.5;
    rerank >= 0.10 exempt (OOF: 42 of 275 junk out, 13 of 437 good lost; no exemption 58 / 23; "strong" exempt
    20 / 5). The first pass stops at the src SCORES (a few tokens in); the prompt is rebuilt without them and the
    answer generated again. test_probe.py 11 OK (92 chat tests).
  - Live, runs/chat-agent-20261203-060913 (8 turns, clean; board short of memory: MemAvailable 1767 MB at start
    vs 2323 MB the session before, swap-ins 1.5-3x, so every prompt pass was slower, drops or not): left out 2
    sources on turn 3 (CPU cores) and 1 on turn 6 (memwatch). Redo cost: 221 / 112 new tokens, 3.8 / 2.6 s
    prefill, plus the 3-5 tokens of the first pass. memwatch: before "a tool ... in Python applications" (memory
    leaks), after: monitors swap-in / refault / I/O wait, a daemon + memwatch.py (right; support head still 0.00-0.17,
    so the "not sure" note stayed). Drift stop (turn 8) now ends on the last full sentence.
- 2026-12-03: Qwen3-8B (16 GB) deleted from the PC with its HF cache stub (Jordan: "Delete it"); labels are in alta-chat-data/probe. More labelling = download it again.
- 2026-12-03 ~15:00: ai-projects-a3 re-downloaded Qwen3-8B to the PC (npu-llm/models/Qwen3-8B) for new probe labels (Jordan approved its plan). Its board-feature run: NPU check 16/16 PASS (scores equal on the same PREFILL paths), board vs PC states cosine 0.997-0.998, the gen heads on board states AUC 0.845 / 0.810 / 0.798 (PC states 0.840 / 0.811 / 0.804). Pushed a9388c0 (training/, jb_prefill-52818d8e.c; checked: no questions, note text or data files).
- 2026-12-03 ~18:40: agent side of the feature log built, OFF (engine.PROBE_LOG = False). Jordan's "learn from my
  chats" reached me only relayed by ai-projects-a3, so the switch waits for his word in this session (and a3's run
  to stop). engine.start: PROBE_LOG -> jb_prefill-52818d8e --probe-log alta-chat-data/probe-log/features.plog
  --probe-log-max-gb 16 (dry-checked); agent.py: SCORE tags "<agent id>-<pass>.<src|sN|end>" (stale ones ignored),
  texts.jsonl beside it (source / sentence / turn records, mode 600, dir 700) only when the engine's info says
  "log": 1. test_probe.py 13 OK (94 chat tests). To do on turning it on: one short NPU session, then plog.py info
  + join check (every record's tag in texts.jsonl).
- 2026-12-03 ~20:45 Jordan in this session: "yes, log my chats" -> engine.PROBE_LOG = True (after a3's
  alta-probe-learn finished: 629/629, board-state heads 0.8455 / 0.8055 / 0.8049 = PC-state heads on the same rows).
  NPU check runs/chat-agent-20261203-204201 (8 turns, clean, engine 52818d8e --probe-log; the session label said
  aaaf6fd4: fixed): features.plog 63 records, plog.py check PASS (7.6e-07), all 63 joined to texts.jsonl by tag +
  span (35 source, 28 sentence), no texts without features; 10 passes (2 source-drop redos), 8 turn records.
