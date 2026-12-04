# Pick up here: new labelled data for the topic probe (paused 2026-12-03 18:25)

Jordan (2026-12-03): "Fininsh the run then after learn from my chats. That new label data is going to have to wait
since I'm out of usage save the progress in a markdown file so that we can pick up later for the new labelled data".

## Where things stand
- Engine **jb_prefill-52818d8e** (`--probe-log FILE`, cap `--probe-log-max-gb`, default 16 GB; Jordan's limit is
  10-20 GB): bit-identical to aaaf6fd4 without the flag; the NPU check passed (README.md "START HERE").
- **probe_learn.py**: run 1 (14:52-18:22, `runs/probe-learn-20261203-145155`) did 490 / 629 labelled questions.
  Run 2 started 18:23 (`runs/probe-learn-20261203-182300`, budget 150 min) for the last 139 + `train --final`
  (heads on the board's states, PC-state heads on the same rows, all-rows fit -> `probe-learn-all.npz`).
  After it ends: `LOG_DIR=<run dir> ./export_check.sh ~/Documents/AI_Projects/alta-chat-data/probe-board/probe-learn-all.npz topic-l16-board-npu`
  (CPU only), then add the final numbers to RESULTS.md (PROBE-LEARN row) and commit + push.
- Learning curve so far (AUC on the hand-written questions' board states; PC heads on the same: 0.845 / 0.810 / 0.798):
  ~240 generated questions: board heads 0.822 / 0.779 / 0.781; ~360: 0.844 / 0.796 / 0.802.
- **Learning from Jordan's chats:** Jordan's go was given 2026-12-03 18:2x (quoted above). The Alta Chat session
  (ai-projects-59) owns that side: agent.py logs the texts per SCORE tag (unique tags per turn, e.g.
  `<turn>.s3`, max 31 characters) and the app switches to 52818d8e with `--probe-log` into alta-chat-data. Not
  before run 2 has stopped. Those logged states need LABELS before the heads can learn from them: that is this file's
  next step.
- **Qwen3-8B** is downloaded on the x86 PC again: `npu-llm/models/Qwen3-8B` (16 GB; `ssh jordan@192.168.1.172`).

## Next steps for new labelled data (none started)
1. New questions (board, CPU, ONLY while no 1.7B engine runs: RAM): `chat/probe_data.py --generated N` (the
   Alta Chat session's script; writes a new `alta-chat-data/probe/sources-<time>.jsonl`; the sample with seed 7
   starts with the 500 already used, so dedupe by question text against sources-20261203-021802-j.jsonl).
   For chat-log rows instead: the agent's text log gives question + sources + reply sentences per tag.
2. Copy to the PC (private: `chmod 600`), then on the PC in `npu-llm/probe/` (probe-chain.sh steps, NOT features):
   `probe_pc.py replies IN OUT-r` (only for new questions; chat rows already have replies),
   `probe_pc.py label OUT-r OUT-l`, `probe_pc.py judge OUT-l OUT-j` (Qwen3-8B; ~35 min per 629 questions).
3. Copy `*-j.jsonl` back to `alta-chat-data/probe/`; add it to `BATCHES` in probe_learn.py with the next letter
   ("B"), extend `cmd_ids` / `train` to read every batch (today they assume batch A matches the PC's npz rows:
   for new batches take labels from the -j.jsonl, not the npz), run `probe_learn.py ids`, then an NPU `run`
   (Jordan's OK) and `train --final`.
4. Compare on the same hand-written test rows; only then offer Alta Chat a new head (new file name; switching =
   Jordan via ai-projects-59). Delete Qwen3-8B from the PC when labelling is done (PROBE-PLAN.md).

## Rules that still hold
NPU only with Jordan's OK per step, via npu-attempt; message ai-projects-59 / a9 before and after; alta-chat-engine
must be inactive; no Steam; no probe data or texts in the public repo; never overwrite shipped heads.

## Chat logging (Alta Chat session's side, built 2026-12-03, OFF until Jordan tells ai-projects-59 directly)
- engine.PROBE_LOG = False; when True the app runs jb_prefill-52818d8e `--probe-log
  ~/Documents/AI_Projects/alta-chat-data/probe-log/features.plog --probe-log-max-gb 16` (one file across sessions).
- Tags: `<6-hex agent id>-<pass n>.<src|s0..sN|end>` (e.g. `3f9a1c-14.s2`); a source drop makes a new pass n.
- Texts: `alta-chat-data/probe-log/texts.jsonl`, one line per SCORE tag: {tag, kind "source", q, attempt, spans,
  texts, titles, rerank, t} or {tag, kind "sentence", q, i, spans, texts, t}; per pass {tag "<prefix>turn", kind
  "turn", q, reply, kept_sentences, drift_cut, loop_cut, dropped, t}. Join on tag + record span index = position in
  spans / texts. A drift stop trims the reply but earlier sentence records stay: use kept_sentences.
- To label these: build judge inputs (question, source texts, reply + sentence spans) from texts.jsonl for probe_pc.py
  judge, then train on the logged states (plog.read) joined by tag.
