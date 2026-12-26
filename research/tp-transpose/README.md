# Why Teflon's TP transposes are slow, and a faster CPU reorder (2026-12-16)

Jordan asked: make the planar reorder faster with NEON, and find out why tensors are so slow on the NPU's
transpose unit (TP). Background: RESULTS.md PLANAR3x1 (2026-11-13): 112x112x256, Teflon's TP transpose +
detranspose cost ~82 ms of a 99 ms one-layer invoke (~78 MB/s); the upscaler's 4-5 channel ones ran ~460 MB/s.

## Part 1: NEON reorder (done, CPU only)

`~/Documents/AI_Projects/npu-bench/neon/`: `transpose_neon.c` (16x16 byte blocks in registers, TRN1/TRN2 in
4 stages; bands of 64 source rows so each store run is one full 64-byte line; `DC ZVA` on whole aligned
destination lines so they are not read from DRAM first; software prefetch of the source rows; LD3/LD4 for
3-4 channel images), `build.sh`, `alta_transpose.py` (ctypes, 64-byte-aligned output), `check_bench.py`.
`npu_planar.py` uses it automatically when built (`NPU_PLANAR_NEON=0` = old numpy path; backup
`npu_planar.py.pre-neon`). Library sha256 d3382439 (BAND 64, PF_DIST 1024).

Checks: 61/61 shapes exact (odd sizes, 1-4 channels, int8, 1/2/4 threads, every flag combination);
`npu_planar.py` CPU self-check max difference 0 with NEON and with numpy (conv3x1, conv1x1).

Timings, ms, one A73 thread (taskset 2-5), median of 15; board load ~6 (xrdp, llama-server), +-20% noise:

| shape | direction | numpy plain | tiled numpy (old) | NEON | memcpy |
|---|---|---|---|---|---|
| 112x112x256 | NHWC->NCHW | 27.4 | 7.2-8.6 | 2.3-3.0 | 0.95 |
| 112x112x256 | NCHW->NHWC | 11.5 | 9.3-9.5 | 3.4-4.3 | 0.95 |
| 56x56x512 | NHWC->NCHW | 14.7 | 6.8-7.3 | 1.4 | 0.46 |
| 224x224x64 | NHWC->NCHW | 28.1 | 7.8 | 2.7-3.1 | 0.86 |
| 224x224x3 | NHWC->NCHW | 0.09 | 1.14 | 0.06 | 0.02 |
| 540x960x16 | NCHW->NHWC | 18.8 | 42.9 | 14-15 | 1.97 |

What limits it: memory stalls, not the core (2-4 threads gave no reliable gain). `DC ZVA` took the forward
direction from ~4.5 to ~2.9 ms (no read-for-ownership of destination lines). Known slow case: NCHW->NHWC with
few channels (R = 16 rows of 518400 bytes), ~1.1 GB/s; still 3x the old path; the upscaler doesn't use it
(its frames are already planar).

## Part 2: why the TP transpose is slow (analysis; NPU tests pending Jordan's OK)

Mesa source (kit tree = mesa-strips, same etnaviv_ml_tp.c): `create_transpose_config`,
`create_detranspose_config`, `etna_ml_compile_operation_tp`. Kit configs decoded offline (fake NPU,
research/port/tools/teflon_offline.sh + tp_decode.py) for 112x112x256:

- TRANSPOSE: in x = channels (256), y = 112, z = 112, stride 256; **tile 1 x 112**: each tile reads one byte
  from each of 112 pixels, 256 bytes apart, and writes them as one 112-byte run of a plane.
- DETRANSPOSE: in x = 112, y = 112 * 256; **tile 1 x 1** (every byte is its own tile); writes go out
  **one byte at a time, 256 bytes apart** (out_loop_0_inc = 256).
- Both run on **TP core 0 only** (`configs[0]`), although the chip has 4 TP cores (hwdb 0x8000/0x7120:
  TPEngine_CoreCount 4) and Mesa already splits reshuffle, pad, relu, abs and logistic across all 4.
- Both also pass every byte through the TP ALU's int->float->int path (alu_i2f / alu_f2i on) for a pure
  data move.

Memory bus figures from the same hwdb entry: AXI_BUS_WIDTH 16 B, MIN_AXI_BURST_SIZE 64 B, MAX_OT_NUMBER 32
(outstanding transactions), LATENCY_HIDING_AT_FULL_AXI_BW 128, MAX_TILE_X_SIZE 64, TP_REORDER_INIMAGE_SIZE 384.

Reading: with >= 64 channels every byte the TP reads (transpose) or writes (detranspose) sits in a different
64-byte line, so each byte costs one bus transaction carrying 1 useful byte of 64. 6.4 M bytes in 82 ms =
12.8 ns per byte, about 10 NPU cycles per transaction on one core. The CPU's idle DRAM latency is ~140 ns
(research/soc-dma), so one core keeps ~11 transactions in flight, a third of MAX_OT. With few channels the
same line serves several bytes (C = 5: ~13 per line), which fits the upscaler's ~6x better rate.

Hypotheses the ladder tests (ladder.sh, phase kit, no driver change):
1. Cost ~ bytes x min(1, C/64): 224x224x64 costs as much as 112x112x256 (same bytes, still 1 byte per line);
   448x448x16 about 4x less; 112x112x64 a quarter of 112x112x256.
2. Transpose vs detranspose share of the 82 ms: transpose = outplanar - planar, detranspose = plain - outplanar.

Layout bug found on the way (offline, 2026-12-16): a model with an explicit TRANSPOSE only at its input
(NCHW in, NHWC out) gets NO detranspose. etnaviv_ml.c lower_operations turns an explicit TRANSPOSE into a
bypass that marks its output NCHW as both actual and expected layout, the conv copies that, so the output
tensor never differs from its "expected" layout and the CPU gets NCHW bytes in an NHWC tensor, silently.
Both-sided planar models (npu_planar) and output-only ones are fine. So the inplanar layout can't isolate the
detranspose; one kit rung (TPX-K-112x256-inplanar-layout) checks the output against the NCHW-ordered bytes.

Fix 1 (built, offline-checked, FAILED on the NPU, see Results): `~/Documents/AI_Projects/mesa-tpsplit` (worktree of mesa-axi-sram at
c5423d3e2731 + the kit's uncommitted diff + its untracked etnaviv_ml_disk_cache.h + this patch to
etnaviv_ml_tp.c; libteflon.so 5dcfb1ed, log mesa-tpsplit-build.log). `ETNA_ML_TP_SPLIT=N` runs the
transpose on N TP cores (split by row, z) and the detranspose on N cores (split by channel, out_loop_3);
unset = upstream exactly. If each core has its own transaction budget, up to 4x; if the 32 outstanding
transactions are shared, no gain (phase split answers it).

Fix 1b (built, offline-checked): `ETNA_ML_TP_DETILE=N`: detranspose input tiles of N whole rows (x = full
width) instead of 1x1. Mesa's own PWL configs (64x16 tiles, loops 1/2 inside the tile, 3 = tiles in x,
4 = tiles in y) show the TP walks x, then y inside a tile, then tiles in x, then y; with full-width tiles every
element keeps its position in that order, so the output loops stay. Only the tile count drops (3.2 M -> 28672
or 256 for 112x112x256). Reads become whole-row runs; writes stay 1 byte each.

Offline check (offline_check.sh, fake NPU, 2026-12-16): PASS. Switches unset: every NN/TP config of all
12 model dumps field-identical to the kit's. SPLIT 2/4 (all four shapes, plain + outplanar), DETILE 1/112 and
SPLIT 4 + DETILE 1: the union of the cores' (input, output) byte address pairs equals the kit's exactly, every
output written once, no_flush 1 on all but the last core. The address model reproduces the kit's real
NHWC->NCHW / NCHW->NHWC mappings, so it is anchored to configs that work on the hardware.

Fix 2 (not started): wider transpose tiles, so one read burst carries 16-64 useful bytes. Changes the TP's
element order (x inside a tile first), so the writes would scatter across planes instead, unless the TP
buffers a tile's output; needs experiments, and a wrong loop setting can write outside the tensor.

## Files

- make_models.py: the 16 models (4 cases x 4 layouts) + CPU references (all variants identical on the CPU).
- verify_split.py: offline check of split TP configs: every core's config expanded to (input, output)
  address pairs; the union must equal the 1-core pairs exactly. The model reproduces the kit's real
  NHWC->NCHW / NCHW->NHWC mappings (checked).
- offline_check.sh: the fake-NPU checks above (CPU only).
- ladder.sh kit|split: NPU rungs via scripts/npu-attempt (needs Jordan's OK per phase; refuses while Steam
  runs, and stops if Steam starts mid-ladder). Jordan's OK 2026-12-16: "Run both phases".
- tpx_runner.sh: waits up to 3 h for Steam to close, then kit && split (unit alta-tpx-ladder,
  log runs/tpx-ladder-unit.log).
- offline/: fake-NPU dumps.

## Results on the NPU (2026-12-16)

Kit phase (runs/tpx-kit-20261216-035009, all PASS, max 1 level vs CPU), ms per invoke:

| case | C | plain | outplanar | planar | transpose | detranspose | ns/B tr / de |
|---|---|---|---|---|---|---|---|
| 112x112x256 | 256 | 111.2 | 63.7 | 23.7 | 40.0 | 47.5 | 12.5 / 14.8 |
| 224x224x64 | 64 | 119.5 | 66.7 | 22.7 | 44.0 | 52.9 | 13.7 / 16.5 |
| 448x448x16 | 16 | 51.2 | 36.7 | 22.0 | 14.6 | 14.5 | 4.6 / 4.5 |
| 112x112x64 | 64 | 31.1 | 15.6 | 5.7 | 9.9 | 15.5 | 12.3 / 19.2 |

Hypothesis 1 holds: same bytes at 64 or 256 channels cost the same (every byte its own 64-byte line), 16 channels
~3x cheaper per byte (4 bytes per line; predicted 4x). The 82 ms of PLANAR3x1 = ~40 transpose + ~47 detranspose.
Layout bug confirmed on the hardware (TPX-K-112x256-inplanar-layout matched the NCHW-ordered reference).

Split (runs/tpx-split-20261216-035740): switches unset = byte-identical to the kit (the patch changes nothing by
default). ETNA_ML_TP_SPLIT=2: 99.7% wrong bytes, no hang. Diagnostic (runs/tpx-diag-20261216-092613, identity
conv + c/h/w probes): kit 100% in place; SPLIT=2 transpose only wrote almost nothing (13 ms instead of 48, first
invoke 99.6% zeros, later invokes stale bytes); SPLIT=2 transpose + detranspose: wrong data, then a recovered NPU
hang on the 3rd invoke (incidents/2026-12-16-0927-DIAG-S2-plain-tp-split). So the TP does not run 2 configs of a
TRANSPOSE/DETRANSPOSE the way it runs Mesa's reshuffle/pad/PWL splits; the offline address model can't see that.
**Don't use ETNA_ML_TP_SPLIT > 1.** Getting it right needs the vendor driver's multi-core transpose descriptors
(the VeriSilicon SDK used for research/tp-evis is no longer on disk). ETNA_ML_TP_DETILE never ran (the ladders
stopped first); it is the remaining low-risk experiment (same element order as upstream, offline check PASS).
