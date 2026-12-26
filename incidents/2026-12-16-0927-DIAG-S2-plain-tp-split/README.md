# 2026-12-16 09:27 recovered NPU hang: DIAG-S2-plain (TP transposes split across 2 TP cores)

Boot 3dbc9db8, uptime 148509 s. Jordan's OK for the diagnostic ladder (research/tp-transpose/diag-ladder.sh).

What ran: npu-attempt DIAG-S2-plain = research/tp-transpose/diag.py, identity 1x1 conv 256->256 at 112x112
(models/id112x112x256_plain.tflite), 3 invokes (probe inputs c, h, w), library
~/Documents/AI_Projects/mesa-tpsplit/build/src/gallium/targets/teflon/libteflon.so (5dcfb1ed, experimental patch to
etnaviv_ml_tp.c), ETNA_ML_TP_SPLIT=2: TRANSPOSE split by row (z) and DETRANSPOSE split by channel over 2 TP
configs each (no_flush 1 on the first, PS_TP_INST_ADDR offset 0x1 on the first, as Mesa does for reshuffle).

What happened: invokes 1-2 returned (18.5, 40.8 ms) with wrong data; invoke 3 took 1102 ms. Kernel:
  etnaviv-gpu ff100000.npu: alta: hw_job_limit 4 -> 1 after a recovered hang (hw_job_auto, trip 1)
  etnaviv-gpu ff100000.npu: recover hung GPU!   offending task: python (diag.py)
No MMU fault line. npu-run rc 90, runs/STOP set. hw_job_limit now 1.

Files: devcoredump.bin (copy of incidents/devcoredumps/3dbc9db8-up148509-devcd1.bin), npu-run-capture (kmsg,
observe, steps), npu-run-record, DIAG-S2-plain.stdout/.npz (outputs of the 3 invokes), analysis.txt (whole diag
ladder so far), libteflon.sha256.

Context: the same split, transpose only (DIAG-S2-out, one rung earlier, no hang) wrote almost nothing: 13 ms instead
of 48, c-probe output 99.6% zeros (the fresh buffer), later probes show stale bytes from earlier invokes. The split
phase's first 2-core rung (runs/tpx-split-20261216-035740, plain conv model, 1 invoke) gave 99.7% wrong bytes, no
hang. The configs had passed an offline address-model check, so multi-config TRANSPOSE/DETRANSPOSE is not run by
the TP the way Mesa's reshuffle split is; the semantics are unknown (needs the vendor driver's descriptors).

State / next: npu-run refuses NPU jobs for the rest of this boot. Per the handoff: reboot, then Jordan clears
runs/STOP after review. Don't rerun ETNA_ML_TP_SPLIT > 1. ETNA_ML_TP_DETILE rungs never ran.
