# Alta Chat vision (started 2026-12-25)

Jordan 2026-12-25: "is it possible to add vision to alta chat with mobilnet or a newer model, if possible find a newer
version of mobile net", then "you can start the vision work".

## What it does

A picture attached in Alta Chat (button, drag-and-drop, Ctrl+V) goes through an image classifier; its top 3 guesses
become the turn's only source, in plain words with the classifier's limits ("it cannot read text, count things or
describe the whole scene"). The language model answers from that. A follow-up question still sees it (the source stays
with its turn in the history). No tools run on a picture turn; the reply check asks whether the reply names one of the
guesses (`agent._check_image_reply`), because certainty.check() looks for names and numbers.

The classifier only labels the main subject from ImageNet's 1,000 categories. Real descriptions need a vision-language
model (see Next).

## Models

Newest MobileNet: **MobileNet-V5** (2025, Gemma 3n's ~300M-parameter image encoder): far too big for this NPU.
Newest that fits: **MobileNetV4 Conv-Medium** (2024, 9.7M parameters, timm `mobilenetv4_conv_medium.e500_r256_in1k`,
convolutions + ReLU only). The hybrid V4s use attention: skipped.

etnaviv runs a convolution on the NPU only with per-tensor weight quantization (`tensor_quantization_supported`);
standard int8 exports are per-channel and would run on the CPU. Per-tensor int8 alone cost V4 12 points; cross-layer
equalisation (Nagel et al. 2019, `vision/pc/mnv4.py --cle`, dead channels left alone) got nearly all of it back.

ImageNetV2 matched-frequency (9,500 pictures, the 500 calibration ones left out; ~10 points below ImageNet's own
validation set), x86 PC CPU:

| model | top-1 | top-5 | runs on the NPU |
|---|---|---|---|
| V4-M float (timm) | 69.3% | 88.8% | - |
| V4-M int8 per-channel | 67.3% | 87.5% | no (CPU fallback) |
| V4-M int8 per-tensor | 57.0% | 79.3% | yes |
| V4-M int8 per-tensor + equalised | 66.0% | 86.7% | yes |
| **V4-M int8 per-tensor + equalised + NPU head (the one used)** | **65.6%** | **86.6%** | yes, 102 of 103 layers |
| MobileNet V1 (the kit's, before) | 57.7% | 78.8% | yes |

NPU head: the global pool as an 8x8 average pool and the classifier as a 1x1 convolution (MEAN and FULLY_CONNECTED were
refused by the offline harness). The average pool still runs on the CPU, like V1's, so the model runs as: NPU (everything
before the pool), CPU (the pool), NPU (head conv + classifier).

On the board's CPU (4 A73, LiteRT), 1,000 of those pictures (one per class, none used for calibration):
V1 59.4% top-1 at 20.6 ms per picture, V4 66.3% at 30.0 ms. Each look costs ~0.6 s in all (worker start-up).

Model file: `~/Documents/AI_Projects/npu-vision/models/mobilenetv4_conv_medium-256-cle-npuhead-int8pt.tflite`
sha256 46635fa9e976d695... (PC: ~/alta-vision/out/mobilenetv4_conv_medium-256-cle-npuhead/int8_pertensor.tflite).

## Files

- `chat/vision.py`: look() / note() / labels() (standard library: Alta Chat runs on the system Python) + the worker
  (venv Python, LiteRT). Backends: cpu; npu (worker under scripts/npu-attempt; exit 75 = the NPU lock is held, e.g. by
  Alta Chat's own engine -> cpu); auto = npu only for models in `NPU_PROVEN` (empty until the ladder passes).
- `chat/agent.py` turn(image=...), `_check_image_reply`; `chat/alta_chat.py` attach button, picture chip, drop, paste,
  thumbnail in the bubble, "Looking at the picture" step, pictures copied to `alta-chat-data/pictures` (private);
  `chat/memory.py` saves the turn's `image`. Backups: `*.pre-vision`.
- `chat/test_vision.py` (9 tests, CPU), `vision/ui_smoke.py` (the real window on a private Broadway display, 8 checks),
  `vision/chat_e2e.py` (1.7B on the CPU backend, 3 turns: runs/chat-e2e-20261225-193449.json).
- `vision/pc/mnv4.py` + `setup.sh`: the PC conversion (copy in ~/alta-vision on the PC, own venv, CPU torch, run with
  nice -n 19: Klipper runs on that PC). Data: ImageNetV2 in ~/alta-vision/data (1.2 GB, deletable).
- `vision/make_ref.py` (CPU reference .npz for research/port/tools/teflon_offline.sh), `vision/npu_eval.py`,
  `vision/npu-ladder.sh` (run 1: see below), CPU references in npu-vision/cpu-ref/.

## Offline check (fake NPU, no OK needed)

`research/port/tools/teflon_offline.sh npu-vision/offline/v4 <kit libteflon.so> <model> npu-vision/offline/v4-ref.npz`:
102 of 103 nodes supported (AVGPOOL refused, as in V1), 3 submits.

## NPU ladder (needs Jordan's OK): vision/npu-ladder.sh

V1 MobileNet V1 on 1000 pictures; V2 MobileNetV4's first NPU run (one picture); V3 V4 on 1000 pictures + timing;
V4 vision.py's own NPU path. Pass: top-1 = CPU's on >= 95% and accuracy >= CPU - 1.5 points. After a pass: put the
models in `NPU_PROVEN`.

## NPU ladder run 1 (2026-12-25, Jordan's OK): npu-vision/runs/ladder-20261225-194051

- V1 MobileNet V1 (kit library): PASS. 1000 pictures, NPU top-1 = CPU's on 97.6%, accuracy 58.8% vs 59.4%, **7.65 ms**
  per picture on the NPU (CPU 20.6 ms).
- MobileNetV4 (kit library): **constant output** (the same raw logits for every picture, max 127), no kernel message.
  Cause: V4 is int8 and the kit tree lacks the V7 int8 fixes (upstream/etnaviv-ml-fixes 0004 "V7 wrote int8 weights
  unshifted next to a zero point shifted by 128: every int8 convolution wrong (identity conv gave all 127)", 0005-0007
  for additions). mesa-llm has all four (git apply --check -R); its isolation library 31950f1a encodes every one of the
  96 coefficient buffers differently (offline dumps npu-vision/offline/dump-kit vs dump-llm). vision.MODELS now gives V4
  that library (`teflon=TEFLON_INT8`).
- Its V2 rung passed falsely (its picture was class 0, the argmax of a constant output) and the V3 failure slipped through
  `tee`, so V4 ran too: fixed (PIPESTATUS, raw outputs within 12 levels, a class-207 picture). The run-1 script is kept
  as vision/npu-ladder.sh.run1.
- Speed seen: 66 ms per picture on the NPU (broken output, but the same jobs), i.e. slower than the CPU's 30 ms: the 10
  PAD layers (PyTorch's symmetric padding on stride-2 convolutions) run as transposes, which are slow on this NPU.
  Until a rerun measures it with correct output, pictures stay on the CPU.

Rerun (needs Jordan's OK): `RUNGS="V2 V3 V4" systemd-run --user --unit=npu-vision-ladder --collect vision/npu-ladder.sh`

## NPU ladder run 2 (2026-12-25, Jordan's OK): npu-vision/runs/ladder-20261225-195259

`RUNGS="V2 V3 V4"`, MobileNetV4 with mesa-llm's isolation library 31950f1a (the int8 fixes). V2 FAIL, stopped there:
NPU logits almost all -128 (3 distinct values), correlation with the CPU -0.03. No kernel warning, no hang.

Offline (CPU only), what it is not:
- **Not the int8 path.** The uint8 twin (vision/make_u8_twin.py: every int8 byte and zero point +128, CPU output within
  16 levels, legacy uint8 rounding) compiles with that library to exactly the same NPU jobs as the int8 model
  (research/port/tools/twin_compare.py: 127 configs + 96 weight buffers identical, streams word for word).
- **Not the library choice.** Kit vs mesa-llm on the twin: configs and streams identical; only the 18 ADD weight
  (bias) buffers differ, which is patch 0006 (the kit library's ADD bias read past the weights).
- So a Mesa bug in a uint8 path that MobileNet V1 never uses: V4 adds 5 TP PAD operations (PyTorch's symmetric padding
  before stride-2 convolutions), 18 residual ADDs, 5x5 depthwise convolutions (stride 1 and 2) and a second
  reshuffled stride-2 3x3 convolution. Mesa's own suite (upstream/etnaviv-ml-fixes/evidence/teflon-suite-20261115)
  also has whole models failing on this NPU while their single layers pass (efficientdet, inception, ssd v2/v3, yolox).

**Speed (CORRECTED later the same day):** this paragraph first said V4 streams 202 MB of weights per picture and so
could not beat the CPU. Wrong: 202 MB is the size of the weight buffers, which etnaviv allocates at a worst-case size
(calculate_weight_bo_size()), and the dumps saved whole buffers; the compressed weights the NPU reads are far smaller.
Measured with the fixed library: **18.7 ms** per picture on the NPU vs 30 ms on the CPU. Run 1's 66 ms was most likely
the kit library's int8 bug (zero weights written as -128 do not compress).

Finding the Mesa bug (for upstream, not for Alta Chat; needs Jordan's OK): one NPU job with
`ETNA_MESA_DEBUG=npu_no_batching,dump_shaders` on the model cut before the AVGPOOL (so the head partition does not
overwrite the dumps) writes every layer's output (mesa-output-NNN-000.bin); compare each with the CPU tensor
(experimental_preserve_all_tensors, byte = int8 + 128, NCHW or NHWC) to find the first wrong layer. That mode uses
RAM, not the AXI SRAM, so a correct result there would point at batching or the SRAM instead.

## Layer-by-layer probe (2026-12-25, Jordan's OK): /home/jordan/Documents/AI_Projects/npu-vision/runs/probe-20261225-201752

One NPU job (vision/layer-probe.sh): the model cut before the AVGPOOL, `ETNA_MESA_DEBUG=ml_msgs,npu_no_batching,dump_shaders`,
every operation its own submit with its output saved. No kernel warning. `vision/layer_probe.py cmp` (accumulated) and
`iso` (each layer on the CPU from the NPU's own input; compare.txt, isolated.txt in the run folder):

- 95 of 98 layers match the CPU within +-1 (PAD, ADD, reshuffled convolutions, 3x3 and 8x8 5x5 depthwise all exact).
- **3 wrong, all 5x5 depthwise on 16-wide output tiles:** TFLite ops 32 (16x16x640, s1 SAME), 51 (16x16x160, s1 SAME),
  54 (20x20 -> 8x8 x960, s2 VALID). The other 12 5x5 depthwise layers (8x8, or 36/68 wide) are right.
- **Cause (etnaviv, also upstream):** `calc_interleave_mode()` in etnaviv_ml_nn_v7.c returns 4 when kernel - 1 + tile
  width > 18 and the tile is 9-16 wide; the V8 version returns 2 there. The mode is not sent to the hardware; it only
  sets the tile height and kernels per core (accumulation depth x interleave / tile height). With 4 the three layers got
  16/10/15 kernels per core where 2-way interleave holds 8: the accumulation buffer overflows. Mode 4 needs a kernel
  wider than 3 on a 9-16-wide tile, so MobileNet V1 (3x3) and most of Mesa's suite never reach it.
- **Fix (one line):** `return MIN2(mode, 4)` -> `MIN2(mode, 2)` in that branch (vision/v7-interleave-fix.diff). Test
  library `npu-vision/lib/libteflon.so.cbba0ffb-v7il` = 31950f1a + that line, built without touching the Mesa trees
  (the V7 file compiled from a temp copy with the tree's compile command, its object swapped into a full copy of
  libetnaviv.a, libteflon relinked to a temp path; the same method with the original object reproduces 31950f1a byte
  for byte). Offline: only those 3 layers change (kernels per core 16->8, 10->7, 15->8, their weights); MobileNet V1
  compiles byte-identically.
- The batched run (with the AXI SRAM) was far worse (all -128) than this unbatched one (mean diff 1.15), so batching or
  the SRAM may add a second problem; the fix test below shows whether it does.

NPU test of the fix (needs Jordan's OK):
`RUNGS="V2 V3" DELEGATE_V4=$HOME/Documents/AI_Projects/npu-vision/lib/libteflon.so.cbba0ffb-v7il systemd-run --user --unit=npu-vision-ladder --collect vision/npu-ladder.sh`
If it passes, the patch belongs in upstream/etnaviv-ml-fixes (patch 13). (The "202 MB" note that stood here was
wrong: see the correction above.)

## Fix test (2026-12-25, Jordan's OK): runs/ladder-20261225-203135 (V2), runs/ladder-20261225-203312 (V3)

MobileNetV4 with the test library `npu-vision/lib/libteflon.so.cbba0ffb-v7il` (31950f1a + the interleave fix). No kernel
warning, no hang.

| | top-1 | top-5 | ms per picture |
|---|---|---|---|
| CPU, XNNPACK (cpu-ref/mobilenetv4-medium.json) | 66.3% | 86.7% | 30.1 |
| CPU, builtin kernels (cpu-ref/mobilenetv4-medium-builtin.json) | 66.4% | 86.8% | 42.6 |
| **NPU, fixed library** | **67.2%** | **87.0%** | **18.7** |

- V2 (one picture): same top class as the CPU, logits correlate 0.957; max 34 levels off XNNPACK, but only +1.8 on average
  off the builtin kernels (XNNPACK sits ~12.6 levels below them on every logit; XNNPACK vs builtin: max 28, corr 0.966).
  It failed the ladder's "within 12 levels" gate, which was tighter than the CPU's own spread; gate now: correlation
  >= 0.9 (passes this run, fails run 2's broken output at -0.03).
- V3 (1000 pictures): top-1 agrees with XNNPACK on 89.8%, with the builtin kernels on 89.3%; **the two CPU
  implementations agree with each other on only 88.1%**, so the NPU is as close to the CPU as the CPU is to itself. It
  failed the 95% gate (set from V1, whose rounding is far less sensitive); V4's gate is now 0.86 (passes this run, fails
  run 1). Both gate changes were made after seeing these results; the reasons are the CPU-vs-CPU numbers above.
- So the one-line fix makes V4 correct on the NPU, and V4 is 1.6x faster there than on the CPU.
- Not yet done: the V4 rung (vision.look on the NPU) with this library, and putting V4 in NPU_PROVEN, which also needs
  vision.MODELS to point V4 at the test library: Jordan's call. In Alta Chat the gain is small: ~11 ms per picture on a
  ~60 s turn, and the chat engine holds the NPU during a session, so pictures fall back to the CPU then anyway.

## Last rung (2026-12-25, Jordan: "point V4 at the patched library and run the last rung")

chat/vision.py: `TEFLON_INT8` = npu-vision/lib/libteflon.so.cbba0ffb-v7il (backup vision.py.pre-v7il). `RUNGS="V4"`:
vision.look(grace_hopper, "npu") through npu-attempt -> **PASS**, "military uniform" 82.9% (CPU: 57%), 20.2 ms of NPU
work, no kernel warning (runs/ladder-20261225-204041, PROGRESS VISION-mobilenetv4-medium 20:40:42 -> 20:41:08).

**But not switched on:** that one look took **26 s** wall time (npu-attempt's 5 s baseline + 10 s for late kernel
messages, ~8 s compiling the model in a fresh process, 20 ms of work) vs **0.64 s** on the CPU (worker 158 ms). Pictures
are one-off jobs, so the NPU's fixed costs dwarf the ~10 ms it saves; "npu when free" would slow every picture turn by
~25 s. NPU_PROVEN stays {"mobilenet-v1"} (V1 is not used by default; the same overhead applies to it).
What it would take for the NPU to win: a long-lived process keeping the compiled model loaded (but Alta Chat's engine
holds the NPU lock during a session), plus npu-run instead of npu-attempt and a compile cache. Not worth it for pictures
at ~0.6 s on the CPU; the fix's value is upstream (patch 13).

## Upstream (2026-12-25, Jordan: "add the fix to the upstream series as patch 13")

Patch 13 of upstream/etnaviv-ml-fixes = commit 037933ddcf45 (the branch dropped instead of 4 -> 2: same values; its clean
build cff882b0 compiles V4 exactly like the tested cbba0ffb). Evidence: upstream/etnaviv-ml-fixes/evidence/v7-interleave-20261225/.

## Next

1. The NPU while chatting: Alta Chat's engine holds npu-run's lock for its whole session, so a picture is looked at on
   the CPU then (30 ms, fine). Using the NPU too needs the vision worker inside the engine's NPU job (two NPU programs
   at once: an NPU test first).
2. Objects: SSDLite MobileDet (Teflon's tested detector) for "2 people, a dog on the left".
3. Real descriptions: SmolVLM-256M (SigLIP-B/16 93M + SmolLM2-135M, the same language-model shape as Alta Chat's 135M).
