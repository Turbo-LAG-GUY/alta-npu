# What each part of the Alta (Amlogic A311D) can do: capability matrix

Current state as of 2026-12-03 (boot c27bdf87), compiled from RESULTS.md, the run folders, the incident folders and
the design notes. Older handoffs mix "not run yet" with later results; where they disagree, this file and the
newer record win, and the board wins over both.

**Status words.** **Proven**: ran on this board's hardware with a recorded PASS. **Offline**: compiled, or run on the
fake NPU (`npu-shader/shim`) or a simulator only. **Simulated**: the numbers were checked in software only. **Not
available**: the hardware or driver lacks it. **Unknown**: not tested. **Hangs**: known to hang the NPU. Don't
repeat it without a diagnosed change.

## NPU: VeriSilicon GC8000 rev 0x7120, 800 MHz

The NPU has three kinds of execution unit. The NN cores (convolutions, int8/uint8), the TP cores (tensor layout
moves) and one programmable shader core (FP32 compute). They are separate paths with separate limits.

### NN cores

| Feature | Status | Numbers and evidence |
|---|---|---|
| uint8 per-tensor conv (1x1, 3x3, depthwise, stride 2), ADD | **Proven** | MobileNet v1 7.6-8.0 ms median over 2000 invokes (T4, 2026-11-08). 3x3 conv 1.73 TOPS, 1x1 conv 0.79 TOPS (CONV3x4 / CONV1x4, 2026-11-13). Width matters: 3x3 at 960x540, 8 channels 97 GOPS, 64 channels 603 GOPS (WIDTH ladder, 2026-11-21). |
| int8 per-tensor conv + NN ADD | **Proven, but only in the mesa-compute port tree and the upstream series** | Four driver bugs (weights unshifted, raw zero points, bias read past the tensor, ADD operand layouts) were fixed and proven in step 6i (runs/cs6i-ladder-20261114-150119). The kit and strips Teflon libraries don't have the fixes, so use uint8 models with them. |
| int8 per-channel conv (TFLite's default int8 scheme) | **Not available**: the driver refuses it and the op runs on the CPU | compute-port HANDOFF |
| INT16 | **Simulated** only: the hardware database lists it, Mesa doesn't drive it | 1.7B: 16-bit qkv + down closes ~75% of the 8-bit gap in simulation (llm/DESIGN.md) |
| FP16 / BF16 | **Not available** (hardware database: no float NN cores) | |
| Output precision | Requantized 8-bit only; a raw accumulator read-out is **unknown** | etnaviv_ml_nn.c |
| FULLY_CONNECTED | **Hangs**, also with unpatched Mesa main. Use a 1x1 conv. | incidents/2026-11-15-1502-FCB-ds_cnn-0014 |
| 1x1 conv with more than 21 kernels per core | **Hangs**; the mesa-llm driver clamps to 21 | incidents/2026-11-19-1106-LLM3-k24 |
| `nn_layer_flush = 0` | **Hangs** (MMU fault on every invoke) | incidents/2026-11-22-1526-LLMT-S2-noflush |
| 128-token LLM images (8x16 tile, whole 256 KiB image kept, partial kernel caching) | **Hangs** | incidents/2026-11-24-0407-LLMH-H2-half-128 |
| Column strips | The first form **hung** (2026-11-12). The fixed form (one NN job per output channel in the last layer) is **Proven** and on by default in mesa-strips. | incidents/2026-11-12-1003-STRIPS-C64; RESULTS 2026-11-22 |
| Weights in the 512 KiB VIP SRAM | A job whose compressed weights + 2 KiB don't fit runs 2-3x slower. The mesa-llm keep-image hook recovers most of it. | llm/DESIGN.md (2026-11-22) |

### TP cores

| Feature | Status | Numbers and evidence |
|---|---|---|
| Layout transposes (NHWC <-> channel planes) | **Proven** | ~41 ms each way at 112x112x256; the shader core does the same in 13-15 ms (step 6, 2026-11-13) |
| Lookup-table activations (PWL LUT: 1024 entries x 16, e.g. sigmoid/tanh) | **Unknown**: listed by the hardware database, never enabled | Mesa's TP code has the `alu_pwl_*` fields but always writes 0 (etnaviv_ml_tp.c). Hardware probe 2026-12-03. |
| LRN, ROI pooling, max pooling stride 1, real int16 (`TP_LRN`, `TP_ROI_POOLING`, `TP_MAX_POOLING_STRIDE1`, `TP_REAL_INT16`) | **Unknown**: listed by the hardware database, no driver uses them | Hardware probe 2026-12-03 |

### Shader core (one core, 256 threads, compute only)

| Feature | Status | Numbers and evidence |
|---|---|---|
| Compute dispatch | **Proven in the mesa-compute port only**; no deployed library has it | Port steps 2-6 (research/2026-11-13-compute-port-HANDOFF.md) |
| FP32 multiply-add throughput | **Proven** | 6.15 GFLOPS (about one vec4 FMA per clock), 0.108 ms per launch (runs/cs-193005) |
| FP32 multiply-add rounding | **Proven**: the `mad` instruction rounds the product first (unfused, round to nearest even) | 128-term MAD chains equal the unfused CPU arithmetic in 2048/2048 values, fused 1290 (TRN-CHECK3). A CPU reference doing product, round, add, round matches a whole 2048-step training run bit for bit (TRN2-EXACT, 2026-12-03). |
| Grid cost inside a batched submit | **Proven** | ~11 us for a tiny grid; a lone submit's round trip 0.06-1.5 ms (fence wake-up jitter) (TRN2-BENCH, 2026-12-03) |
| exp2, exp, reciprocal, divide | **Proven**, ~1 ulp | S6C-FOPS |
| Loops, branches | **Proven** | S6E-LOOP |
| Shared memory | **Proven**, but backed by DDR (one slice per workgroup), not on-chip | step 5 |
| Barriers | **Proven** up to 512 vec4 registers per workgroup (threads x temps). **576 hangs** (twice); the driver refuses bigger grids. | incidents/2026-11-13-2109-S6C-SM1001, 2026-11-13-2143-S6C-REGP6 |
| Teflon ops on the shader core (`ETNA_ML_SHADER=transpose,softmax,avgpool,mean,eltwise`) | **Proven** in the port tree | MobileNet in one submit 6.77 vs 7.54 ms; int8 layernorm exact but 5.4 ms vs CPU 0.9 ms |
| FP32 training (MLP forward + backward + SGD) | **Proven** 2026-12-03 (TRN-LADDER 7/7, TRN2 2/2) | MLP 128-64-8, 2048 SGD steps as 7 GEMM grids each, bit-identical to a CPU mirror with the core's rounding. 1.43-1.49 ms per step vs the same C code on one A73 0.39 ms, one A53 1.50 ms; the two big GEMMs run at ~1 GFLOPS (load-bound) (training/README.md) |
| Atomics, fp16 arithmetic | **Unknown** | |
| EVIS vision instructions (EVIS + `EVIS_VX2`): integer dot products (DP32), IADD, filter, box filter, abs-diff, bit-replace, CORDIC | **Unknown**: listed by the hardware database, never used | minor_features5 EVIS = 1, and none of the EVIS_NO_* bits in minor_features7/8 are set, so the full set is listed. Mesa only defines the bits (common.xml.h), and its compiler doesn't emit these instructions. The integer dot products could make int8 work on the shader core much faster than the FP32 path. Hardware probe 2026-12-03. |

### LLM engine (own job builder, NN cores + CPU)

| Feature | Status | Numbers and evidence |
|---|---|---|
| SmolLM2-1.7B prompt chunks on the NPU | **Proven** | 115 tok/s steady (14.7x llama.cpp's 7.8), logits bit-identical across runs (prefill4, 2026-11-24) |
| Decode on the CPU from the NPU's own weight buffers | **Proven** | 2.94 tok/s, no second weight copy (prefill5) |
| One token on the NPU vs the CPU | Closed: the memory bus is the limit (NPU + CPU together 7.1-7.4 GB/s vs CPU alone 6.7) | llm/DESIGN.md L3c |

### Other NPU hardware (hardware probe 2026-12-03, read-only, no NPU jobs)

| Item | Status | Numbers and evidence |
|---|---|---|
| Hidden blocks | **None found** in the device tree, interrupts, reserved memory or the hardware databases | One node `npu@ff100000` (128 KiB register window), one IRQ (SPI 147 = GIC 179), clocks core + bus at 800 MHz, one power domain, one reset. No disabled NPU-related node. 8 NN cores x 64 MAC, 4 TP cores, 1 shader core, 512 KiB VIP SRAM, 1 MiB AXI SRAM, all known. |
| Live feature registers | **Unknown** | The kernel takes this NPU's feature words from its hardware database (etnaviv_hwdb.c, customer 0x88), not from the chip. Comparing them with the real registers needs a root register read (needs Jordan's OK). |
| Undocumented registers in the 128 KiB window | **Unknown**, not scanned | Needs root and risks a bus hang |
| Performance counters (`REG_PerformanceCounters`, `OCB_COUNTER`) | **Unknown** for our work: Mesa has perfmon code, never used in our measurements | |
| NN power isolation, dynamic frequency scaling (`NN_POWER_ISOLATION`, `REG_DynamicFrequencyScaling`) | Listed; clock changes were left alone on purpose (see research/2026-11-08-npu-power-and-clock-options.md) | |

## On-chip memories

| Memory | Status | Numbers and evidence |
|---|---|---|
| VIP SRAM, 512 KiB | NPU-internal image and kernel cache, managed by the driver | see the NN table |
| AXI SRAM, 1 MiB at 0xff000000: NPU intermediates | **Proven**, default since 2026-11-08; automatic split with the CPU/GPU pool since 2026-11-30 | No idle speed change. ~5% median under GPU load (one run, 2026-11-11). |
| AXI SRAM: CPU access | **Proven** through module alta_sram v4 (/dev/alta-sram, loaded at every boot) | Cached load 59 ns idle / 92 ns with 3 DDR hogs, vs DDR 133-159 / 398-884 ns (AXI-MOD-BENCH 2026-11-30) |
| AXI SRAM: Mali access | **Proven** (dma-buf into panvk) | GPU read 9.0 / 7.8 GB/s vs DDR 2.2-5.9 (AXI-ALLOC-GPU 2026-11-30) |
| AXI SRAM: share for the CPU/GPU | At most the upper 512 KiB (floor `npu_kib=512`), less while the NPU holds a larger reservation | module v4 |
| AXI SRAM as a transparent cache level | **Not available**: there is no cache controller for it; only placement of chosen buffers is possible | |
| AXI SRAM: end-to-end gains found | Only MobileNet under GPU load (above), and CPU staging of a reused <= 512 KiB block while sibling A73s hog DRAM (1.7-1.8x). LLM conv inputs and token pieces gained nothing or lost 7%, upscaler GPU tiles gained nothing, Mali descriptors were closed, and the crypto DMA can't reach it. | research/axi-sram-consumers/HANDOFF.md |

## Other engines

| Engine | Status | Numbers and evidence |
|---|---|---|
| CPU: 4x Cortex-A73 2.2 GHz (1 MiB L2) + 2x Cortex-A53 1.8 GHz (256 KiB L2) | **Proven** | Memory read 7.5-8 GB/s; llama.cpp SmolLM2-1.7B Q8 7.8 tok/s prompt, 4.2 tok/s generation |
| Mali-G52 MC2: training | **Proven** | 8-channel upscaler net 54-57 ms per training step (OpenGL ES 3.1), gradients checked against C, vs 446 ms for PyTorch on 2 CPU threads (gpu-speed, 2026-11-10) |
| Mali-G52 MC2: Vulkan 1.3 | **Proven** (system driver = Mesa-main panvk + Jordan's fp16 branch) | root step 270 |
| Mali-G52 MC2: int8 dot product (IDP) | **Proven** in a patched Mesa worktree, not the system driver | 37-39 G int8 MAC/s vs 13.1 unpatched |
| SoC DMA (crypto block, plain copy) | **Proven** from Linux | ~147 MB/s (17-37x slower than an A73 memcpy); can't read the AXI SRAM |

## Training: where it runs today

| Where | Status |
|---|---|
| x86 PC (RTX 3060 + 3080 Ti) | LoRA adapters and the shipped topic-probe heads are trained there and run on the board |
| Board CPU (numpy + OpenBLAS, 3 A73s) | The topic-probe heads retrained on the board from the PC's features, same recipe, 2026-12-03 (training/probe/) |
| Mali | Upscaler networks are trained on the board (gpu-speed trainer) |
| NPU shader core, FP32 | **Proven** 2026-12-03 for a small MLP (forward, backward and SGD all on the NPU, training/); about as fast as one A53 core |
| NPU NN cores, int8 | Not attempted: outputs are requantized to 8 bits, and changing weights means repacking the driver's coefficient format |

## Which Mesa library has what

| Library | Used by | Has | Lacks |
|---|---|---|---|
| kit: mesa-axi-sram `libteflon.so` (e10bd44a-auto) | .alta-env, demo, Teflon scripts | uint8 NN, AXI SRAM with the automatic split, disk cache | int8 fixes, compute |
| strips: mesa-strips (63d07d5a-columns-auto; upscaler 231ab7b4-columns-auto-cached) | upscaler | + row and column strips | int8 fixes, compute |
| port: mesa-compute | npu-shader harnesses, training/ | compute dispatch, shader-core Teflon ops, fixes 6f / 6h / 6i | the AXI SRAM split (its copy predates it: keep the CPU/GPU pool empty while its Teflon runs) |
| mesa-llm (static, jb_prefill) | LLM engine, Alta Chat | read-out fixes, cached outputs, keep-image and tile hooks, exact BOs, cached coefficients | not used for Teflon models |
| upstream series: mesa-upstream-fixes | nothing deployed | 12 patches for Mesa main | not sent upstream yet |
