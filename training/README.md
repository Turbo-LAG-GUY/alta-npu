# Training on the NPU (shader core first)

Work plan: `~/Documents/AI_Projects/ALTA_NPU_TRAINING_COMPUTE_AND_SRAM.md` (proposal prepared 2026-12-03 against
repo snapshot 6dad042). This folder is its phase B, "prove actual shader training": a small network's forward pass,
backward pass and SGD update all run on the NPU's programmable shader core, checked against a CPU reference.
Rules as always: NPU jobs only with Jordan's OK for that step, only through `scripts/npu-attempt`.

## START HERE (keep this block current)

**2026-12-03 07:50 (boot c27bdf87), session ai-projects-a3: TRAINING ON THE NPU WORKS, BIT FOR BIT.**
- TRN-LADDER (`ladder.sh`, 7/7 PASS, 07:01-07:04, `runs/trn-ladder-20261203-070137`): 2048 SGD steps on the shader
  core (14343 launches), test MSE 1.729351 -> 0.251833 on the device and the CPU mirror, equal to 6 digits.
- TRN2 (`ladder2.sh`, 2/2 PASS, 07:39-07:40, `runs/trn-ladder2-20261203-073952`, binary mlp_train-3222beca):
  - **Bit-identical:** with the mirror doing product, round, add, round (`--mirror unfused`), every tensor of the
    checked step is exact, and after each of the 256 submits of the 2048-step run every weight word equals the
    mirror's. The shader core's `mad` rounds the product (unfused, IEEE round to nearest); nothing else differs.
  - **Where the time goes** (`--bench`, 32 launches per submit): h and w1 0.53 ms each (~1 GFLOPS of 6.15) = 78% of
    the 1.43-1.49 ms step; a small grid ~11 us; a lone submit's round trip 0.06-1.5 ms (jitter). Pinning to an A73
    did not help: the step is NPU-bound.
- Speed vs the CPU (same C code, one core, taskset): A73 0.386 ms/step, A53 1.50. The shader core = about one A53.
- No NPU kernel lines, no STOP, canary intact in every rung of both ladders. RESULTS.md rows TRN-LADDER, TRN2.
- Phase A (`probe/README.md`): Alta Chat's topic-probe heads now train on the board (numpy, 3 A73s, 15 min) as
  well as on the PC: held-out AUC within +-0.005 of the PC's heads, all-data heads r 0.993 with the shipped ones;
  exported as `topic-l16-board.jba` (engine check PASS; not switched on: Jordan's call).
  Then (16:30) the board learns from its OWN NPU states: engine jb_prefill-52818d8e `--probe-log` (bit-identical
  without it), `probe/probe_learn.py` runs every labelled question through the 1.7B on the NPU's NN cores and retrains
  between engine sessions (`probe/README.md` START HERE).
- Next on this track (each NPU step needs Jordan's OK): a register-blocked GEMM (more outputs per thread, vec4 A
  loads) for h and w1, the only lever with a real payoff (bias folding would save ~1.5%).
- Before any NPU rung: message the other Claude sessions (ListAgents), check `systemctl --user is-active
  alta-chat-engine` (Alta Chat holds the NPU for hours), send "done" after; npu-run's lock refuses (rc 75) a second
  NPU job.

Earlier the same morning (CPU only): finite differences confirm the backward pass (3.3e-8 over 16 directions); float
mirror vs double 1.9e-7; offline on the fake NPU all 7 kernels compile (111-715 instructions, 5-7 temps), 469
launches in 11 submits, no `/dev/dri` open (`runs/cs-offline/training-20261203-065729`).

## Design

One kernel = one strided FP32 matrix multiply with an epilogue (`gemm_desc.h`):
`C(m,n) = epilogue(sum_k A(m,k) * B(k,n))`, A and B addressed through element strides, so a transpose is only
other strides. Epilogue flags: bias, subtract a target, scale (alpha), in-place update (`fma(beta, C_old, v)`),
ReLU, ReLU mask. Shapes are compile-time constants (one compiled kernel per use), so the 7 kernels of an SGD step
are 7 small programs; addresses, alpha and beta are kernel arguments.

| kernel | computes | shape (M x N, K) |
|---|---|---|
| h  | `H = relu(X @ W1 + b1)` | 32 x 64, 128 |
| d2 | `D2 = 2/(B*out) * (H @ W2 + b2 - T)` (dLoss/dY, mean squared error) | 32 x 8, 64 |
| d1 | `D1 = (D2 @ W2.T) * (H > 0)` (uses W2 before its update) | 32 x 64, 8 |
| w2 | `W2 -= lr * H.T @ D2` | 64 x 8, 32 |
| b2 | `b2 -= lr * colsum(D2)` | 1 x 8, 32 |
| w1 | `W1 -= lr * X.T @ D1` | 128 x 64, 32 |
| b1 | `b1 -= lr * colsum(D1)` | 1 x 64, 32 |

- No barriers, no shared memory: the core's barrier register limit (workgroups with barriers above 512 vec4
  registers hang it, compute-port HANDOFF) does not apply. Each thread computes 4 neighbouring outputs (vec4).
- Every grid ends with a shader L1 flush and an FE/PE stall (etnaviv_compute.c), so the 7 grids of a step, and
  several steps, can share one submit in order.
- One device buffer (the arena) holds the training set, weights and activations; every launch is proven in bounds
  on the CPU before the device opens, and a 4 KiB canary after the data must come back untouched.
- CPU mirror (`mlp_ref.c`): the same terms in the same order (fmaf per term), the same epilogue, so differences
  are the hardware's arithmetic only. The first checked step also tells whether the core's multiply-add is fused.

Checks (`mlp_train`):
- `--single NAME`: one kernel on step-0 inputs; its output is first filled with NaN (a kernel that writes nothing
  fails), in-place updates are judged on the update itself (new - old).
- `--check N`: N SGD steps, each from the device's own weights; H, D2, D1, the weights and the updates are compared
  with the CPU mirror (relative norm error <= 1e-5, updates <= 1e-4).
- `--steps S`: S steps on device and CPU mirror side by side from the same initial weights and batches; PASS needs
  the device to halve the test loss and to end within 2% of the CPU's.

## Files

- `gemm_desc.h` (plain C), `gemm_kernels.h` (NIR builder, needs Mesa), `mlp_ref.c/.h` (CPU reference, data,
  gradient check), `mlp_train.c` (modes `--cpu-only`, `--offline`, NPU; options `--mirror`, `--cpu`, `--bench`),
  `build.sh` (links the port tree's built static libraries read-only; binary + frozen copy
  `mlp_train-<sha8>` in `~/Documents/AI_Projects/npu-train/bin/`; ladders always name a frozen copy),
  `ladder.sh` (TRN-LADDER, binary 2dc267ed), `ladder2.sh` (TRN2, binary 3222beca).
- `probe/`: phase A, Alta Chat's topic-probe heads trained on the board (`probe/README.md`).
- Offline run: `cd DIR && NPU_SHIM_DUMP_DIR=DIR ETNA_MESA_DEBUG=shaderdb strace -f -o DIR/strace.txt -E
  LD_PRELOAD=/home/jordan/Documents/AI_Projects/npu-shader/shim/libnpu_etna_shim.so -e trace=openat,open,ioctl
  BIN --offline ...` (add `dump_shaders` for the shader and command-stream dumps).

## Limits learned so far

- One submit holds at most 8 steps: 8 x 7 grids = 51.5 KB of command stream, the buffer is 64 KB (more steps make
  the driver flush early; still ordered, but no longer one submit). Bytes per launch (offline): h 1929 (its 66 vec4
  uniforms), d2 1160, w2 / w1 776, d1 632, b2 / b1 584; at most 33 h launches fit in one submit.
- NIR unrolls the K loop completely (shapes are constants), so a kernel's immediates grow with K: K = 128 needs 66
  vec4 uniforms, at the largest set proven on this core (67, step 6d). For K > 128 keep a real loop.

## Speed (TRN-LADDER, 2026-12-03)

| | ms per launch / step | note |
|---|---|---|
| b1 alone (16 threads, 32 adds each) | 1.13 | ~ the fixed cost of one submit + fence wait |
| d1 alone (512 threads x 8 MADs) | 1.18 | |
| d2 alone (64 threads x 64 MADs) | 1.41 | same MAD count as d1, 8x fewer threads: latency-bound |
| w1 alone (2048 threads x 32 MADs) | 1.52 | +0.39 ms over b1 for 65536 vec4 MADs = 1.3 GFLOPS |
| h alone (512 threads x 128 MADs) | 1.77 | +0.64 ms for the same 65536 MADs = 0.8 GFLOPS |
| one SGD step, 8 steps per submit | 1.43 | 1.15 MFLOP per step = 0.8 GFLOPS (peak 6.15) |
| same step, C code on one A73 / one A53 | 0.386 / 1.50 | CPU-only, taskset |

- Instruction mix of the 7 kernels (offline dump): 263 `mad`, 624 `load`, 636 `mov` of 1814. Loads and the movs
  that feed their addresses outnumber the math about 5 to 1; the 6.15 GFLOPS peak assumed one vec4 MAD per clock.
- Few threads per grid leave load latency exposed: d2 fills 64 of the core's 256 thread slots; h runs 512 threads
  (two rounds) with 128 dependent MADs each, w1 2048 threads with 32 each, and w1 is 1.6x faster for the same work.
- The CPU mirror ran at 0.91 ms/step inside the NPU run (0.39 alone): the process sleeps on every fence and the
  scheduler then likely runs it on an A53 or a slowed A73. That only slows the CPU side: pinned to an A73 (TRN2)
  the device step was no faster (1.49 ms).

### Per kernel (TRN2-BENCH, 32 launches in one submit, 5 rounds, medians, pinned to an A73)

| kernel | threads x MADs each | ms per launch | GFLOPS | CPU build per launch |
|---|---|---|---|---|
| h  | 512 x 128 | 0.532 | 0.99 | 0.004 ms |
| w1 | 2048 x 32 | 0.534 | 0.98 | 0.002 ms |
| d1 | 512 x 8 (scalar strided B) | 0.128 | 0.26 | 0.001 ms |
| d2 | 64 x 64 | 0.072 | 0.46 | 0.003 ms |
| w2 | 128 x 32 | 0.071 | 0.47 | 0.002 ms |
| b2 | 2 x 32 adds | 0.011 | - | 0.001 ms |
| b1 | 16 x 32 adds | ~0.01 (noise: its one-launch submit took longer than the 32) | - | 0.002 ms |

Sum 1.36 ms + the submit round trip / 8 = the measured 1.43-1.49 ms per step. A lone submit's round trip varied
0.06-1.5 ms between kernels and rounds (fence wake-up jitter), so single-launch times (the TRN-LADDER table above)
are mostly that jitter. h and w1 each issue ~5 instructions (2 loads, ~2.4 movs) per vec4 MAD: ~1 GFLOPS is what
an issue-bound core gives at that mix.

## Next steps

1. Register-blocked GEMM for h and w1 (each thread a 4 x 4 or 2 x 4 output block: one vec4 A load and one vec4 B load
   per 4 MADs instead of 2 loads per MAD). Expected 2-3x on 78% of the step; at best the step reaches ~0.4-0.6 ms,
   about one A73. Folding the biases into the weights saves only ~1.5% (small grids cost ~11 us).
2. Momentum SGD, then a classification loss.
3. Baselines with the same network: OpenBLAS (numpy) and the Mali GL trainer (`npu-upscale/gpu-speed`).
4. Phase A: `probe/README.md` (topic-probe heads on the board's CPU; features from the board's own engine need NPU
   runs).

## Picking this up by hand or with another model

Everything needed is in files; no chat history is required.
- Read first: this README (START HERE), `~/alta-npu/CLAUDE.md` (the rules: NPU jobs only with Jordan's OK and only
  through `scripts/npu-attempt`; never rmmod / modprobe / reboot / touch /boot; builds at most -j2; log tests in
  RESULTS.md), `~/alta-npu/CAPABILITIES.md` (what each part of the chip can do and what hangs).
- Build: `bash ~/alta-npu/training/build.sh` (prints the frozen binary `npu-train/bin/mlp_train-<sha8>`).
- No NPU needed: `BIN --cpu-only --steps 2048 --log 256` (gradient check + CPU training);
  offline on the fake NPU: the "Offline run" line under Files (strace must show no `/dev/dri` open).
- On the NPU (after the checks in START HERE): write a ladder like `ladder2.sh` naming the frozen binary, then
  `systemd-run --user --unit=NAME --collect /home/jordan/alta-npu/training/LADDER.sh` (detached: it survives the
  terminal). Results land in `runs/<ladder>-<stamp>/` and PROGRESS.md; if `runs/STOP` appears, stop everything.
- Read results: `grep '"result"' runs/<ladder>-<stamp>/*.stdout`.

Even at peak the shader core (6.15 GFLOPS) can't beat the four A73s at FP32 math; its uses are taking work off the
CPU and working on data that is already on the NPU (NN-core outputs) without a CPU round trip.
