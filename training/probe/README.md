# Phase A: Alta Chat's topic-probe heads trained on the board

Phase A of `~/Documents/AI_Projects/ALTA_NPU_TRAINING_COMPUTE_AND_SRAM.md` ("frozen NPU encoder + trained head"),
applied to the topic probe that Alta Chat already runs (`chat/PROBE-PLAN.md`, owned by the Alta Chat session): three
small MLP heads on the SmolLM2-1.7B's layer-16 states, scoring whether a source is about the question (source), and
whether a reply sentence stays on the subject (subject) and is backed by the notes (support). Until now they were
trained only on the x86 PC. Jordan's go: "Do 1 and 2" (2026-12-03).

## START HERE (keep this block current)

**2026-12-03 ~19:30: learning run DONE (629/629); board-state heads = PC-state heads on the same rows (RESULTS PROBE-LEARN); exported topic-l16-board-npu.jba. Chat logging ON in Alta Chat (ai-projects-59). New labelled data: read `NEXT-LABELS.md` first.**

**2026-12-03 16:30 (boot c27bdf87), session ai-projects-a3: THE BOARD NOW LEARNS FROM ITS OWN NPU STATES.**
Jordan: "keep going with writing the engine ... on the NPU you have my OK", labels "on the NPU or ... qwen3 on the
PC up to you", "keep the board learning for a little bit", "limit the learning file size data to 10~20GB".
- Engine **jb_prefill-52818d8e** (`llm/l3/jb_prefill-52818d8e.c`) = aaaf6fd4 + `--probe-log FILE` (each scored
  span's state, the heads' exact input, appended to a private file; cap `--probe-log-max-gb`, default 16 GB). Without
  the flag the same bits as aaaf6fd4 (lora-offline.sh 4/4 PASS); on the NPU the 16 GENs of the chat session's probe
  test give the same PREFILL paths and every score equal to the last digit, the streaming test PASS, the log's states
  reproduce the engine's logits in numpy (1.9e-6). Reader: `plog.py`.
- `probe_learn.py run` (unit alta-probe-learn, started 14:52): every labelled question (629: the PC's replies,
  Qwen3-8B's labels) through the 1.7B on the NPU's NN cores, ~24 s per question; retrains between engine sessions.
  First point (151 questions: the 131 hand-written + 20 generated): the board's states vs the PC's for the same spans
  cosine 0.997-0.998; the PC's heads keep their AUC on the board's states (0.845 / 0.810 / 0.798 vs 0.840 / 0.811 /
  0.804 on the PC's own). Board-trained heads come once >= 200 generated rows are in. Status: `probe_learn.py status`;
  results: `runs/probe-learn-20261203-145155/` (log.txt, curve.jsonl).
- Labels: Qwen3-8B downloaded again to the PC (npu-llm/models/Qwen3-8B) for new questions; the NPU's 1.7B would be
  ~50x slower and a far weaker judge (it would grade its own states).
- Alta Chat itself is unchanged (aaaf6fd4, no log): logging Jordan's everyday chats waits for his word to the Alta
  Chat session (ai-projects-59), which writes that side.

**2026-12-03 09:45 (boot c27bdf87), session ai-projects-a3: THE BOARD TRAINS THE PROBE AS WELL AS THE PC.**
CPU only, no NPU job. `probe_board.py both` (07:44-07:59, 884 s on 3 A73s; `runs/probe-board-20261203-074424`):
on the held-out hand-written questions the board's heads match the PC's (AUC -0.001 / -0.005 / +0.005, scores
r 0.96-0.98); the final all-data heads correlate 0.993-0.994 with the shipped ones. Exported as
`npu-llm/models/jb/probe/topic-l16-board.jba`; the engine's own `--probe-check` PASS (1.5e-6, no device open).
Alta Chat still loads the PC's `topic-l16.jba` (switching = Jordan's call, done by the Alta Chat session).
Seed noise (subject head, seeds 7-10: AUC 0.8061 0.8123 0.8059 0.8024, sd ~0.005; `runs/probe-board-seeds-
20261203-094147`): the PC's 0.8106 lies inside the board's spread, so board vs PC differ only by training noise.
Next for "learn without the PC" (Jordan's decision; the Alta Chat session agrees it is technically fine): features
(log the engine's own span vectors) and a label source; see "Next".

## Rules agreed with the Alta Chat session (ai-projects-59)

- The data comes from Jordan's own notes: features, labels, heads and texts stay in
  `~/Documents/AI_Projects/alta-chat-data/` (mode 700), never in this public repo; logs here hold numbers only.
- Never overwrite shipped files (`npu-llm/models/jb/probe/topic-l16.jba`, `probe-all.npz`, `alta-chat-data/probe/*`):
  new names only (`topic-l16-board.jba`, `probe-board-*.npz`).
- Switching Alta Chat to another head is Jordan's decision; the Alta Chat session changes `chat/engine.py`.
- Before any NPU step: Jordan's OK, `systemctl --user is-active alta-chat-engine` must not be active (it holds the
  NPU lock for hours and needs ~2.5 GB of RAM), message the other sessions. Engine work: base on
  `llm/l3/jb_prefill-aaaf6fd4.c` (the LoRA session ai-projects-a9 uses the same base).

## Data

- Features: the PC's `npu-llm/probe/sources-20261203-021802.npz` (sha256 a14182cd..., 321 MB: layers 4-24, HF bf16
  model, x / rms(x), mean over each span), layer 16 only, copied to
  `alta-chat-data/probe-board/l16-sources-20261203-021802.npz` (38 MB): src (2440, 2048) and sent_mean (5167, 2048)
  float16 + the meta rows (labels: `judge` = Qwen3-8B P(yes); for sentences also `support_judge`; `group` "gen-*" =
  generated questions, others hand-written).
- Labels came from Qwen3-8B on the PC, now deleted there (16 GB to download again): no new labels on the board yet.

## Recipe (= chat/probe_pc.py `_mlp_weights`)

Standardize per dimension (mean, unbiased sd + 1e-4) -> dropout 0.2 -> Linear(2048, 128) -> exact GELU -> dropout
0.2 -> Linear(128, 1); mean BCE with logits on the soft labels; AdamW lr 1e-3, betas 0.9 / 0.999, eps 1e-8, weight
decay 1e-2; 400 full-batch steps; torch's default init. `probe_board.py` does it in numpy (OpenBLAS): self-tests
first (erf within 2.8e-7 of math.erf; analytic gradients vs finite differences 3.9e-7). Another RNG than torch's, so
compare scores and AUC, not weights. One full-batch step on the 5167 sentence rows: 0.53 s on 3 A73s (~10 GFLOPS).

## Commands

    cd ~/alta-npu/training/probe
    OPENBLAS_NUM_THREADS=3 nice -n 19 taskset -c 2-5 ~/Documents/AI_Projects/.venv/bin/python probe_board.py time
    # the full run (detached, ~16 min on 3 A73s): strict split + final fit
    systemd-run --user --unit=alta-probe-board --collect -p Nice=19 -p CPUAffinity=2-5 -p UMask=0077 \
      -E OPENBLAS_NUM_THREADS=3 -p StandardOutput=file:OUT/log.txt -p StandardError=file:OUT/log.txt \
      ~/Documents/AI_Projects/.venv/bin/python ~/alta-npu/training/probe/probe_board.py both --out OUT
    # seed noise of one head on the strict split (same unit settings): probe_board.py seeds --head subject --seeds 8,9,10
    # the all-data heads as an engine file under a NEW name + the engine's CPU check (no NPU; refuses to overwrite)
    LOG_DIR=OUT ./export_check.sh ~/Documents/AI_Projects/alta-chat-data/probe-board/probe-board-all.npz NEW_NAME

Outputs: `alta-chat-data/probe-board/probe-board-all.npz` (final heads), `probe-board-gen-<head>.npz` (strict-split
heads), `OUT/summary.json` + `OUT/log.txt` (numbers only).

## Results (2026-12-03, `runs/probe-board-20261203-074424`)

Strict split (the PC's honest one): trained on the generated questions, scored on the hand-written ones. "PC" =
the PC's gen-only heads (`alta-chat-data/probe/probe-gen.npz`) on the same rows. Label = judge >= 0.5.

| head | train rows | held-out rows (yes) | AUC board | AUC PC | score r board vs PC | board time |
|---|---|---|---|---|---|---|
| source  | 1928 | 512 (222) | 0.8391 | 0.8399 | 0.985 | 67 s |
| subject | 4212 | 955 (623) | 0.8061 | 0.8106 | 0.963 | 165 s |
| support | 4212 | 955 (268) | 0.8085 | 0.8038 | 0.982 | 164 s |

Final heads on all rows (`probe-board-all.npz`, same keys as `probe-all.npz`): score correlation with the shipped
heads source 0.9938, subject 0.9931, support 0.9927 (in-sample AUC 0.999+ for both, which only says both fit).
Exported with chat/probe_export.py (which reproduces the shipped topic-l16.jba byte for byte from probe-all.npz) to
`topic-l16-board.jba`; `export_check.sh` ran jb_prefill-aaaf6fd4 `--probe-check`: PASS, worst rel error 1.53e-6,
strace: no `/dev/dri` open.

## The engine's feature log (jb_prefill-52818d8e `--probe-log`)

`--probe-log FILE [--probe-log-max-gb N]` (needs `--probe`): every span a SCORE answers with numbers appends a
record: 96-byte header (`struct probe_log_hdr`: "JBPL", version 1, D, layer, positions a..b-1, the span's index in
its SCORE line, a record counter, CLOCK_MONOTONIC ms, the three logits unrounded, `ndec` = how many of the span's
positions got their state from CPU decode steps instead of a chunk, the GEN count, the tag of at most 31 characters)
+ the span's mean state v (D float32, the model's basis: the heads' exact input). 8288 bytes per span on the 1.7B.
O_APPEND, mode 0600; logging stops (SCORES go on) at the size limit or on a failed write. Without the flag the engine
is bit-identical to aaaf6fd4. `plog.py check LOG PROBE.jba` re-runs the heads in numpy on every record.

    plog.py check ~/Documents/AI_Projects/alta-chat-data/probe-board/board-l16.plog \
       ~/Documents/AI_Projects/npu-llm/models/jb/probe/topic-l16-gen.jba

## Learning on the NPU (`probe_learn.py`)

    cd ~/alta-npu/training/probe
    ~/Documents/AI_Projects/.venv/bin/python probe_learn.py ids       # CPU, 20 s: token ids + spans (checked)
    # the NPU run (Jordan's OK per run; before it: message the other sessions, alta-chat-engine inactive, no Steam)
    OUT=~/alta-npu/runs/probe-learn-$(date +%Y%m%d-%H%M%S); mkdir -p $OUT
    systemd-run --user --unit=alta-probe-learn --collect -p Nice=10 -p CPUAffinity=2-5 -p UMask=0077 \
      -E OPENBLAS_NUM_THREADS=3 -E PROBE_LEARN_OUT=$OUT -E PYTHONUNBUFFERED=1 \
      -p StandardOutput=file:$OUT/stdout.txt -p StandardError=file:$OUT/stdout.txt \
      ~/Documents/AI_Projects/.venv/bin/python ~/alta-npu/training/probe/probe_learn.py run --minutes 210 --out $OUT
    ~/Documents/AI_Projects/.venv/bin/python probe_learn.py status
    systemctl --user stop alta-probe-learn                                # stop: the engine gets QUIT; resumes

Per engine session (at most 75 min, through `scripts/npu-attempt PROBE-LEARN` with Alta Chat's own settings:
slots 1024,640, `--readout zero --pair`, JB_HEAD8=1): once, the check (the chat session's `serve-npu-1.json`: its 8
rows in its flow, the same PREFILL path must give the same scores, then the streaming protocol test); then labelled
questions not done yet, hand-written first, then the generated ones in a fixed shuffle: GEN prompt + reply 0 (SCORE
each source, each sentence), GEN prompt + reply 1 (each sentence); one span per SCORE, tag `A<q>.s<source>` /
`A<q>.<reply>.<sentence>`. Between sessions, with the engine down (RAM), `train`: the strict split on the board's
states, a point in `curve.jsonl`. When every row is done: `train --final` (also heads on the PC's states of the same
rows, then all rows -> `probe-learn-all.npz`; export with `export_check.sh ... topic-l16-board-npu`).
Private files (alta-chat-data/probe-board, mode 700): learn-ids.json, board-l16.plog (the states), learn-state.json
(done rows, check result), learn-index.jsonl (every GEN's PREFILL line), probe-learn-*.npz. Data limit: 16 GB of
.plog in that folder (Jordan: 10-20 GB); one pass over the 629 questions is 7607 spans = 63 MB.

## Next

1. **Features from the board's own NPU, for free:** (2026-12-03: engine side DONE, jb_prefill-52818d8e) the engine already computes each head's exact input during
   every chat (`probe_score` in jb_prefill-aaaf6fd4.c: the span mean of layer 16's x / rms(x), rotated back to the
   model's basis). An opt-in flag that appends that vector (+ the SCORE tag) to a private file would collect
   training features from normal use, with no extra NPU job. Engine change = coordinate with the Alta Chat and
   LoRA sessions (shared base aaaf6fd4); the first NPU run of it needs Jordan's OK. The Alta Chat session's notes
   (2026-12-03): ~8 KB per span, ~100-200 KB per turn, default off, file mode 600 under alta-chat-data; the agent
   (agent.py, its side) must log the matching texts (tag -> source / sentence, question, turn); these would be the
   8-bit engine states the heads really see (the training set now is bf16 PC states); prove no-flag = same bits with
   llm/l3/lora-offline.sh before the NPU check.
2. **Labels:** the Qwen3-8B judge was deleted from the PC. Options: Jordan's own feedback in Alta Chat (e.g. a
   thumbs up / down per reply or source), or the judge downloaded again (16 GB on the PC). Jordan's call.
3. Training the heads on the NPU shader core instead of the CPU: possible with phase B's kernels plus GELU, dropout
   and AdamW kernels, but the two big GEMMs run at ~1 GFLOPS there against ~11 on 3 A73s: this run's 9.7 TFLOP
   would take ~2.7 hours instead of 15 minutes. Only as a demo.
4. Switching Alta Chat to `topic-l16-board.jba`: no gain expected (it is equivalent to the shipped head); worth
   it only once the heads learn from new data.
