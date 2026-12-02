# AXI SRAM consumers: the LLM read-out ("option 1") + the Mali GPU drivers ("option 3") - HANDOFF

Started 2026-11-30. Jordan: "3 is also a great idea start it up and I'll move it into a new claude code session",
then "For clarity we are doing both option 1 and 3 and merging the two ideas together".
**A new session starts here**, then reads the last lines of `~/alta-npu/PROGRESS.md` and
`~/alta-npu/research/axi-sram-cpu/README.md` (the module, its API and every measurement so far). Keep this file
current as the work moves (the step in progress, not only finished ones).

## Goal
Give the CPU/GPU part of the A311D's 1 MiB AXI SRAM real users that need no work from the person running them, as
ONE project with two tracks that share one budget and one policy:
- **Track A (option 1): the LLM engine's NPU -> CPU read-out.** A1 (cached output buffers) turned out to be DONE
  already: mesa-llm 415be4bf (2026-11-20, upstream patch 0011) + bulk copy + fused conversion + zero-copy hook took a
  256-token 786 KB read-out from 22.5 to ~0.45-0.54 ms; ~0.4 ms of that is the kernel's cache maintenance (CPU_PREP
  invalidate + CPU_FINI clean). What the SRAM can still add (A2): outputs that fit the CPU/GPU part (<= 512 KiB)
  read with a user-space invalidate and no kernel clean, ~0.2 ms per 786 KB-equivalent (readout_bench: cached SRAM
  3.8 GB/s idle; 3.1 vs 1.6 GB/s (A73) and 1.57 vs 0.58 (A53) while other cores load DDR). Ceiling: ~3-6% of a 135M
  256-token chunk, ~0 on 1.7B (outputs too big). No module change needed: the NPU program allocates its own
  (cached) SRAM buffer and places the output tensor at that offset of the etnaviv SRAM BO.
- **Track B (option 3): Mesa's Mali drivers** (panvk = Vulkan, panfrost = OpenGL) put a few small, hot, CPU-written
  GPU buffers there, so every GPU program gains.
**Why one project:** both draw on the same <= 512 KiB (everything above the NPU floor, top-down, minus live NPU
reservations), both are Mesa changes behind the same allocator (`/dev/alta-sram`, `lib/altasram.h`), and both need
the same rules: fall back to DDR on EBUSY / ENOSPC / EDQUOT, never hold SRAM longer than the work that uses it,
stay small per process (`proc_max_kib`), and show up in the AXI SRAM Monitor.

## Shared policy to settle (design work, early)
- Budget: who gets what when the LLM engine and a game run at once (rare today; first come, first served with DDR
  fallback is the default). Per-process cap at boot (`proc_max_kib` in /etc/modprobe.d/alta-sram.conf)?
- Cached allocations need `allow_cached=1` (refused by default; root step 297 leaves it off). Track A2 needs it on;
  the module cleans + invalidates cached allocations when they are freed (T14), so it is safe to turn on at boot.
- Lifetime: allocate per job / per frame-set and free when done, or keep for the process's life (simplest, but holds
  SRAM the NPU could use). The monitor shows holders; the Events tab shows churn.
- One user-space helper both Mesa trees can include (lib/altasram.h is header-only, MIT/GPL-compatible?) - check the
  licence before copying it into Mesa (Mesa is MIT).

## What already exists and is proven (2026-11-29/30, both tracks)
- **Module alta_sram v4, loaded at every boot** (root step 297; source `research/axi-sram-cpu/module/alta_sram.c`, API
  `module/alta_sram_uapi.h`, helpers `lib/altasram.h`). `/dev/alta-sram` is jordan's (0600). One allocation per open
  file: ALLOC (top-down, never below the 512 KiB NPU floor, never inside an NPU reservation: so at most 512 KiB for
  all CPU/GPU users together), EXPORT -> dma-buf (one sg entry, `dma_map_resource`, no struct pages; CPU mmap
  write-combine). Errors to handle: EBUSY (NPU programs hold that space now), ENOSPC, EDQUOT (`proc_max_kib`).
  Who holds what: `/sys/class/misc/alta-sram/clients`; the AXI SRAM Monitor (`npu-status/sram_status.py`) shows it.
- **The Mali uses it:** panvk imports the dma-buf (`VK_EXT_external_memory_dma_buf` + `VK_KHR_external_memory_fd`),
  the panfrost kernel driver imports it with `drm_gem_shmem_prime_import_sg_table` and maps `sg_dma_address` (no
  IOMMU on this board). Working import code: `research/axi-sram-cpu/gpu/vk_sram_bench.c`.
- **Measured (root step 292, `vk_sram_bench`):** GPU latency SRAM 396 ns idle / 347 ns with 3 CPU threads saturating
  DDR, vs DDR 437-636 / 898-1258 ns; GPU read 9.0 / 7.8 GB/s vs 2.9-5.9 / 2.2-3.0; write 12.0 / 13.1 vs 1.7-7.4 /
  0.8-6.7. Mali devfreq (simple_ondemand 125-800 MHz) makes single readings swing: warm up and interleave.
- **The Mali is dma-coherent on this board** (`dma-coherent` in its device-tree node; found 2026-11-30): panfrost maps
  its BOs CPU-cached and the GPU snoops the CPU caches. An SRAM dma-buf is mapped write-combine on the CPU instead,
  so a driver pool moved there turns CPU writes into WC stores (fine, 7-8 GB/s) and any CPU READ of it into slow
  uncached reads (~1 GB/s): only move buffers the CPU writes and does not read back.
- **Negative result to respect (root step 294):** the upscaler's GPU network with its tile intermediates in the SRAM
  was no faster than in DDR (and tiling to fit 512 KiB cost +50%). Big streaming buffers are not the target; the GL
  hook's +68% slowdown under DDR load is NOT intermediate-layer traffic. The target is small data the GPU waits on.

## Track A: the LLM engine (mesa-llm etnaviv + llm/ runtime; AI may write this code)
- Owner check first: the LLM engine has its own sessions and `llm/DESIGN.md` "Resume here"; coordinate, don't fork.
- A1: DONE before this project (see the goal above); found 2026-11-30 when A1 was started.
- **A2 CLOSED 2026-11-30 (Jordan: "close A2 and do the zero-copy skip-clean fix"). Measured with a CPU-only model
  (`tools/readout_model.c`, runs/20261130-184633-READOUT-MODEL): NOT WORTH IT.**
  Read-out is ~10% of a chunk (135M 45 of 446 ms, 1.7B 221 of 2231). A2 only fits steps whose whole output is <= 512 KiB
  (135M qkv/o/down; 1.7B only o): saves ~11 ms (2.6%) / ~9.5 ms (0.4%), needs allow_cached (WC SRAM = no gain). Skipping
  the kernel clean pass (CPU_FINI) saves 3.5-3.9% on both, + zero-copy 4.9-5.3%, no SRAM (mesa-llm hooks exist,
  NPU-proven 11-20; jb_prefill uses the copy path). The clean pass is ~35-40% of every read-out; DC ops do not
  scale with threads. Recommendation: close A2; optional A3 = skip_fini + zero-copy in jb_prefill (Jordan decides).
- **A3 (2026-11-30, in progress): zero-copy read-out without the kernel clean pass in the LLM engine.** jb_prefill
  d56b97d3 `--readout zero` (default stays copy): the glue reads each step's outputs in the NPU's buffers (mesa-llm
  hook etna_ml_subgraph_map_output, skip_fini), the sign flip rides in the glue's 16x16 transposes (jb_glue `_x`
  entry points; old entry points unchanged for the Python tools). Offline PASS (runs/offline-zero-readout-20261130-
  230213/VERDICT.txt: submits byte-identical to 9e792865; with JB_OFFLINE_FILL=1 both read-outs = --ref bit for bit;
  glue/test_flip.c 16/16). **NPU PASS 9/9 2026-11-30** (runs/llm-zero-readout-ladder-20261130-231248): logits
  bit-identical; read-out 135M 39.2 -> 13.4 ms per chunk (wall 441.9 -> 397.2), 1.7B 248 -> 54 ms (first chunks; the
  1.7B rungs ran under swap pressure, copy timing invalid). NEXT (Jordan's call): app chat/engine.py ENGINE ->
  jb_prefill-d56b97d3 + `--readout zero`.
- A2: outputs that fit go to an alta_sram allocation the program owns (cached mapping, DC CIVAC before reading), the
  NPU writes them through the etnaviv SRAM BO at that offset. 135M: q/k/v 246 KB, o and down 147 KB fit; gateup 786 KB
  only if split. An NPU ladder with altasram_guard on the REST of the CPU/GPU part (the NPU must write only its own
  allocation) before anything becomes default.

## CPU-only use of the SRAM as a tier (2026-11-30, tools/sram_tier_bench.c, runs/20261130-232702-SRAM-TIER)
- Streaming big data (128 MiB) through the SRAM in 512 KiB blocks: slower idle (R = 1 pass per block 1.6-1.8x, 4-16
  passes 5-20%) and no gain with DRAM hogs on the A53s; 1.7-1.8x FASTER only when the OTHER A73s hog DRAM (they share
  the bench's 1 MiB L2 and evict the block) and the block is reused (16 passes; 4 passes 1.08-1.46x; 1 pass slower).
  WC mapping 7-25x slower. A transparent software tier (fault per page) costs 15 us per page = 21-34x slower.
- So a CPU user only pays off for a reused <= 512 KiB working set next to memory-heavy neighbours on the same cluster
  (cached mapping, allow_cached=1). No such program is known yet.

## 2026-12-01: the PS3 (Cell SPE) comparison, a hidden DMA engine, two chunks in flight (DEFERRED)
- Jordan: "this whole adventure reminds me of ... the ps3's weird architecture ... the SPEs". Cell's lessons line up
  with what we measured: an SPE's 256 KiB local store paid off because its own DMA engine (MFC) filled it in the
  background (double buffering); the PPE reading a local store through its mapping was slow (= our WC mapping); software
  caches were slow (= our 15 us/page). The NPU here is the SPE (SRAM + its own DMA); the A73s are the PPE.
- **The Cell trick we don't use: overlap.** jb_prefill runs NPU and CPU strictly in turns (1.7B chunk 2.0-2.1 s = NPU
  ~0.84 s, then CPU glue ~1.2 s). Design (b) (two 128-token halves, llm/DESIGN.md) hung the NPU on 11-24
  (incidents/2026-11-24-0407-LLMH-H2-half-128). Alternative on PROVEN shapes: **two 256-token chunks in flight**,
  chunk 2 one NPU step behind chunk 1 (its layer-L attention needs only chunk 1's layer-L K/V, already written). The
  NPU runs the same jobs, only interleaved; ETNA_ML_KEEP_IMAGE_CACHE is per job (etnaviv_ml_nn.c), so nothing carries
  between steps. Catch: the NPU reruns a step for chunk 2 while the CPU may still read chunk 1's output of that step,
  so those outputs need a second buffer (double buffering) or a copy. Model (not measured): 1.7B ~1.25-1.5 s per chunk
  (1.4-1.6x) for turns of >= 512 new tokens; 135M 10-20% (glue-bound); shared DDR lowers both. Short turns and decode
  unchanged. **Jordan 2026-12-01: "we could try it again but only after the compaction mechanism finishes"** (taken as
  the chat compaction / select work of the chat-select session). Build offline first (fake NPU, logits bit-identical
  to the serial engine), then a ladder with his OK.
  **Jordan later on 12-01: "Nice now let's get back to that NPU 128 CPU 128 PS3 split idea" -> STARTED.** Built as
  chunk_pair() in llm/l3/jb_prefill.c (256 + 256, the proven packs; each stream copies its outputs into its own buffer).
  Status, files and the offline results: llm/DESIGN.md, the "2026-12-01/02, STARTED" bullet. NPU ladder
  llm/l3/pair-ladder.sh waits for his OK.
- **DMA engine (Jordan: "this SOC should have a dma system").** Every bus master has its own DMA (NPU, Mali, video,
  eMMC, USB, audio), but Linux registers no general memory-to-memory channel (/sys/class/dma empty, CONFIG_DMA_ENGINE=y).
  Two candidates found:
  - **Crypto engine** crypto@3e000, "amlogic,g12a-crypto", status okay, driver amlogic-gxl-crypto.ko NOT loaded.
    Amlogic's vendor header (aml-crypto-dma.h) has `MODE_DMA 0x0` (plain copy) and `MODE_MEMSET 0x2` beside the AES/SHA
    modes; mainline only uses MODE_KEY + AES. Descriptor = 12 bytes: 17-bit length (< 128 KiB each), 32-bit src/dst
    (RAM here is 0..0xf4e5b000 and the AXI SRAM is at 0xff000000: both reachable), up to 341 descriptors per 4 KiB
    table, 2 flows in mainline. Speed unknown (crypto DMAs are often slow); would need a small kernel module
    (root step) to try, CPU domain only.
  - **GE2D 2D blitter** (ge2d.ko built, CONFIG_VIDEO_MESON_GE2D=m): mainline supports AXG only; our G12B device tree has
    no node. Would need a DT overlay (root step) and possibly canvas support. A V4L2 mem2mem copy, RGB surfaces only.
  - Uses if one is fast: copy NPU outputs off the CPU (the "catch" above), CPU-tier staging without CPU copies.
  - **Handed off to its own session 2026-12-01 (Jordan): research/soc-dma/HANDOFF.md** (more facts there: the DT
    node's address is suspect, likely 0xff63e000; no driver binds "amlogic,g12a-crypto").

## Track B: the Mali drivers
### The rule that shapes track B (read first)
Mesa's `AGENTS.md` and `docs/drivers/panfrost.rst` ("AI policy"): AI must not write changes in `src/panfrost`,
`src/gallium/drivers/panfrost` or `src/poly`. AI may analyse code, review patches, read test logs and sanity-check.
So the split of work is:
- **Claude:** analysis, measurement, benchmarks and tools OUTSIDE those directories (the alta_sram module, user-space
  helpers, Vulkan test programs, a Vulkan layer if useful), the design write-up, reviewing and testing Jordan's patches.
- **Jordan:** writes the driver code (as with his panvk commits bce5c9180c fp16 and 0a219dbe19 FTZ, both
  `Assisted-by: LLM`). Never create merge requests or comments upstream.

### Track B: candidate driver buffers (code reading, mesa-panvk-fp16 at bcecec8462a1, analysis only)
panvk, job-manager path used on Bifrost v7 (`src/panfrost/vulkan/`):
- device pools, 16 KiB slabs: `panvk_vX_device.c:83` `mempools.rw`, `:95` `rw_nc`, `:107` `exec` (shader binaries)
- per command buffer: `jm/panvk_vX_cmd_buffer.c:494` `desc_pool` (job / draw descriptors written by the CPU every
  draw), `:506` `tls_pool` (thread-local storage, can be big), `:518` `varying_pool` (big: per-vertex outputs)
- tiler heap: `panvk_vX_device.c:591` (device-wide, large), heap descriptor per batch `jm/panvk_vX_cmd_buffer.c:273`
- pool mechanics: `panvk_mempool.c` (`panvk_pool_alloc_backing`, BO reuse at `:45`, `:94`)
panfrost GL (`src/gallium/drivers/panfrost/`):
- per batch `pan_job.c:74` "Batch pool" (64 KiB slabs: descriptors, uniforms, job headers) and `:81` invisible pool
- per context `pan_context.c:1168` "Descriptors" (4 KiB slabs), `:1171` shaders (executable, 4 KiB)
- per screen `pan_screen.c:1150` bin (executable) and `:1152` desc (64 KiB)
First guess at the best fit (to be measured, not assumed): what the job manager and shader cores fetch at the start
of every draw/dispatch and the CPU rewrites each frame (job headers, draw descriptors, uniforms / push constants,
attribute/varying descriptors), and maybe hot shader binaries. Not the tiler heap, varyings or TLS (too big).

### Track B: how to find out before anyone writes driver code
1. **Where does the GPU wait?** Find Mali hardware counter access on this kernel (panfrost perfcnt: debugfs or the
   unstable ioctl; Mesa's perfetto `pps-producer` has a panfrost data source). Profile glmark2 (GL) and a Vulkan
   workload idle and with CPU DDR hogs (`research/axi-sram-cpu/axi_sram_probe ... --hog 2,3,4` style, or the
   hog threads in `gpu/vk_sram_bench.c`). Look at job-manager / tiler / L2 external-read stall counters.
2. **How big is the per-frame driver traffic?** `PANVK_DEBUG=trace` / `PAN_MESA_DEBUG=trace` (pandecode) dump job
   descriptors: sizes per frame of each pool. Does the hot part fit in, say, 64-256 KiB?
3. **Prototype the effect without touching the driver:** a Vulkan micro-benchmark that does what the driver does
   (many small draws reading descriptor/uniform data from a buffer) with that buffer imported from the SRAM vs normal
   memory, idle and under CPU DDR load. If even this shows nothing, stop here.
4. **Design** (`DESIGN.md` here) for Jordan: where the allocator hooks in (probably a pool backing that ALLOCs +
   EXPORTs from /dev/alta-sram and imports with `drmPrimeFDToHandle` / `pan_kmod_bo_import`, falling back to normal
   BOs on any error), policy (opt-in env first, e.g. `PAN_AXI_SRAM=1`; small per-process share; the NPU's automatic
   split means a GPU program holding SRAM shrinks what NPU programs get), CPU mapping is write-combine (fine for
   CPU-written descriptors: WC stores 7-8 GB/s), no extra cache maintenance.
5. Jordan writes the patch in a NEW worktree; Claude builds (-j2), tests and reviews.

## Safety and house rules
- The SYSTEM Vulkan driver is `/usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so` from
  `~/Documents/AI_Projects/mesa-panvk-fp16` (root step 270, Jordan's commits). Never replace it, the GL driver or
  the Steam/FEX copies without a root step and Jordan's OK. Test builds go through `PANVK13_ICD=... panvk13`
  (`~/Documents/AI_Projects/panvk13/`), see memory "panvk-vulkan13".
- Every Vulkan / GL test program runs under the NPU guard (panvk probes the NPU's render node, node numbers swap
  between boots): `LD_PRELOAD=~/Documents/AI_Projects/npu-upscale/gpu-speed/build/no-npu-guard.so
  PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1 VK_DRIVER_FILES=/usr/local/share/vulkan/icd.d/panfrost_icd.aarch64.json
  VK_LOADER_LAYERS_DISABLE='~all~' NODEVICE_SELECT=1`.
- No NPU jobs without Jordan's explicit OK (and then only via `scripts/npu-run`). Builds at -j2. Watch the kernel
  log for panfrost faults / timeouts after GPU tests.
- Log steps in `~/alta-npu/PROGRESS.md` (`scripts/progress`), results in `RESULTS.md`, system changes in
  `CHANGELOG.md`. Commit/push the repo only when Jordan asks.
- At natural break points, tell Jordan when it is a good moment to switch sessions.

## Status
- 2026-11-30: project set up (this file); track A's candidate measured on the CPU (readout_bench, research/axi-sram-cpu/
  README.md "First CPU-side candidate"). Nothing built yet. 2026-11-30 later: A1 found already done (mesa-llm 415be4bf);
  A2's ceiling is small (~3-6% of a 135M chunk). Next: Jordan decides A2 vs putting the effort into track B step 1.
- 2026-11-30 (track B step 1, DONE: runs/20261130-162705-MALI-COUNTERS): Mali counters measured; result below.
  - Kernel: panfrost perfcnt ioctls (PERFCNT_ENABLE / _DUMP), answered only while
    `/sys/module/panfrost/parameters/unstable_ioctls` = Y (boots N, root-only). One holder at a time (EBUSY), GPU kept
    powered while held, counters are GPU-wide (desktop compositing on the Mali counts too: measure idle next to runs).
  - **Root step 300** `root-steps/300-mali-counters-on.sh` RUN 2026-11-30 16:15 (boot cac6f2d6): Y until the next boot;
    taint U. After a reboot, run it again before using mali_prof.
  - **Tool** `gpu-counters/mali_prof` (`mali_prof.c`, `build.sh`): links the static libs of the mesa-panvk-fp16 build
    (Mesa's own G52 counter tables, libpanfrost_perf; nothing in Mesa changed or rebuilt), runs a command or N s,
    prints job-slot active / WAIT_READ (job descriptor reads) / ISSUE / DEPEND / FINISH / FLUSH, external read
    latency histogram (L2_EXT_RRESP buckets, ~mean in cycles and ns via devfreq trans_stat), bus MB + stalls, shader
    starvation, a RESULT line, CSV of all 256 counters; `-H 2,3,4` DDR hogs, `-S 2,3,4` busy loops WITHOUT memory
    traffic (control for the CPU-awake effect). Without 300 it exits 3 (tested).
  - **Run script** `gpu-counters/b1-counters.sh [DUR]` (+ `b1-summary.py`): idle + 7 vkmark scenes (panvk) + 10 glmark2
    scenes (panfrost GL, off-screen), each x {none, spin, hog}, benchmark pinned to cpu5, ~10 min, out
    `runs/<ts>-MALI-COUNTERS/`. Both benchmark command lines smoke-tested (vkmark clear 793 fps, glmark2 on
    "Mali-G52 (Panfrost)"), no new kernel lines.
  - What decides track B: JS0/JS1 WAIT_READ share of slot-active time and cycles per job, and how far they grow under
    hog vs spin. Large and growing -> descriptors in the SRAM are worth a prototype (step 3); tiny -> look at the
    shader-side reads (uniforms / attribute descriptors) or stop.
  - **RESULT (B1, 17 scenes x none/spin/hog, 8 s each, 800x600, no new kernel lines; `summary.txt`, `perframe.txt`
    from `b1-perframe.py`):**
    - **Job-descriptor reads are NOT where the Mali waits.** JS0+JS1 WAIT_READ = 0.13-0.4% of GPU active cycles per
      frame in 16 of 17 scenes, spin or hog. Only the draw-heavy glmark2 `ideas` (~300 jobs/frame) is visible: 3.6%
      (spin) -> 7.9% (hog). Per job the wait grows ~4-5x under the hogs (vertex slot 110-330 -> 520-1200 cycles), but
      jobs are few. Ceiling for "descriptors in the SRAM": ~0 for ordinary frames, <= ~6% of GPU time for draw-heavy
      frames under heavy CPU DDR load.
    - "Other" shader-core reads (descriptors, uniforms, instructions; BEATS_RD_OTHER, L2 side) are 4-20 KB/frame,
      ~220 KB in `ideas`, ~640 KB in `terrain`: small and mostly L2 hits.
    - **The DDR-load effect is huge, and it is bulk traffic.** hog vs spin: FPS 0.13-0.47x (vkmark 0.18-0.47, glmark2
      0.13-0.32); for the SAME work per frame (instructions and DDR bytes per frame within ~10%) the GPU needs 2-6x the
      cycles; L2 read-stall cycles x7-22, shader-engine starvation x3-9; DDR read beats answered in >= 384 GPU cycles
      13-40% -> 50-64%. The traffic that waits is 0.5-3.5 MB/frame (simple scenes) to 31-37 MB/frame (refract,
      terrain): textures, vertex data / varyings (LS), polygon lists (tiler + fragment front-end), framebuffer
      write-back. It doesn't fit 512 KiB, and placing it is not a "small hot buffer" driver change.
    - Mean-latency caveat: the histogram tops out at "384+", so `rd lat ns` in summary.txt is a lower bound under load.
    - Desktop alone (TV gnome-shell + xrdp Xorg on the Mali): ~115 fragment + ~700-800 vertex/compute jobs/s, 10-17%
      GPU busy; subtracted per frame in perframe.txt.
    - Side facts: with the benchmark pinned to cpu5, spin vs none is mixed (vkmark mostly slower, vertex 454 -> 351,
      clear 705 -> 577; glmark2 within about +-15% except refract / terrain +30%), so the hog-vs-spin comparison is the
      DDR effect; B1 has one run per cell (no repeats), but every hog cell moved the same way by 2-8x.
  - **Jordan 2026-11-30: "go with (a) and measure Portal's DDR use".** Track B's driver-buffer idea (descriptors /
    uniforms / job headers in the SRAM) is CLOSED: no step 3, no driver patch. Follow-up = how much DDR a real game's
    CPU side uses (below), since B1's hogs are a worst case.
  - Options that were offered: (a) close the descriptor idea, (b) a narrow step 3 for the draw-heavy case
    only (Source games issue 1000s of draws/frame): micro-benchmark with ~2000 small draws/frame, uniforms/descriptor
    data in an SRAM-imported buffer vs DDR, spin vs hog, (c) the system-level lever the data points at: how the DDR
    controller arbitrates CPU vs GPU (Amlogic DMC port QoS), read-only research first; and how much DDR a real game's
    CPU side (Portal on FEX) actually uses (meson_ddr_bw perf PMU), since the hogs (~5-6 GB/s) are a worst case.
- 2026-11-30 (track B follow-up, DONE): Portal's DDR use.
  - DRAM controller bandwidth monitor = perf PMU `meson_ddr_bw` (driver drivers/perf/amlogic, G12B): total + 4
    channels, each filtered to <= 3 AXI ports (arm, arm1 [g12b only, meaning unverified], gpu, nna, vpu_read1 =
    OSD/VPP scanout, ...). Counts 16-byte units, perf scales to MiB. System-wide perf needs perf_event_paranoid <= 0
    (boots 2): **root step 301** `root-steps/301-ddr-bandwidth-counters.sh` RUN 2026-11-30 17:20 (until reboot).
  - Recorder `ddr-use/ddr_rec.py` (perf stat -a -I; + CPU % per cluster, Mali devfreq, top processes; `--mali` runs
    mali_prof -i alongside; `--chan` sets the 4 filters; CSV + summary in runs/<ts>-DDR-<label>/).
  - Plan: (1) calibrate: idle, A73 hogs (= B1's hog), A53 hogs, glmark2, with --chan arm arm1 gpu vpu_read1+vpu_read2
    (which port is which CPU cluster); (2) Jordan launches and plays Portal ~5 min while ddr_rec runs (--mali);
    Claude does not launch Portal or touch its config (a killed scripted benchmark once left Portal unlaunchable,
    memory steam-games-on-llvmpipe); (3) compare Portal's CPU DDR MB/s with the hogs' and with B1's slowdown.
  - **Calibration** (runs/20261130-1800*-DDR-cal-*): `arm` = BOTH CPU clusters (A73 hogs 6.8 GB/s, A53 hogs 6.1 GB/s;
    `arm1` adds 0.1-0.5 GB/s, unknown source, count CPU = arm + arm1); ONE A73 streaming alone pulls 7.0 GB/s; DDR
    total tops out ~7.5-8 GB/s; glmark2 refract = GPU 3.5 GB/s; desktop with Steam open, xrdp quiet: CPU ~0.56 GB/s
    median (8 min, runs/20261130-180143-DDR-portal), GPU 24 MB/s; the `nna` port reads a constant ~1 MB/s when idle;
    `vpu_read1/2` read 0 (display port names unverified, TV likely in DPMS).
  - **Portal launched by Claude on Jordan's request ("I'm remote can you launch it and run a demo or something?")**:
    `ddr-use/portal_ddr_run.sh` (launch args only via the running Steam: -novid -condebug +exec alta_ddr_demo; a new
    cfg, deleted afterwards; npus.env / config.cfg / video settings not edited; the game itself rewrites config.cfg at
    startup, as always). Lessons: Steam's pressure-vessel container needs ~1.5-3 min; under FEX the game process is
    named `exe` (match "Portal/hl2_linux -game"); **`wait` does nothing in this Portal build** (77k waits in 20 s), so
    a console-scripted walk is impossible: the player stood (almost) still. A real moving demo needs a recorded .dem
    (Jordan: `record NAME` ... `stop` while playing; then `+playdemo NAME` / `+timedemo NAME` need no waits).
    v1 also logged "Changing resolutions from (1280, 720) -> (1368, 768)" (in-session; not seen in v2; where Portal
    keeps its video settings here wasn't found).
  - **RESULT, Portal in testchmb_a_01 (chamber 02), standing view, Mali via Jordan's i386 panfrost under FEX:**
    | run | total | GPU | CPU (arm+arm1) | NPU | Mali busy | DDR read beats >= 384 / >= 256 cy |
    |---|---|---|---|---|---|---|
    | v2, 180 s (runs/20261130-181813-DDR-portal-testchmb_a_01), xrdp quiet | 5.40 GB/s | 3.95 | 1.43 | 1 MB/s | 67% @ 794 MHz | 16.5% / 40% |
    | 60 s after v1 (runs/20261130-181456-DDR-portal-ingame-static), xrdp encoding ~80-95% CPU | 5.47 | 3.58 | 1.88 | 1 MB/s | 64% @ 777 MHz | 19% / 45% |
    (medians; game process `exe` ~67-70% of one core, steamwebhelper ~46-56%.) Mali: fragment-bound (JS0 waiting for
    free cores 98.7% of its active time), descriptor-read waits 0.01% (JS0) / 2.6% (JS1) of slot time (confirms (a)),
    external WRITE stall 37% of GPU active cycles (read stall 5.6%).
  - **Meaning:** Portal's own CPU side uses ~1.4 GB/s, about a fifth of B1's hogs (6.8 GB/s); the GPU is the biggest DDR
    user (3.6-4.0 GB/s, ~70% of all traffic), and total use is ~5.4 GB/s = ~70% of the ceiling. DDR read latency
    looks like B1's unloaded cases, not the hog cases. So the 2-8x DDR-contention slowdown doesn't come from the game
    itself; it would need a second heavy DDR user at the same time (the NPU upscaler's frames, LLM decode, a heavier
    x86 game under FEX, xrdp encoding). Not measured: FPS, real gameplay (moving view), that "second user" case.
