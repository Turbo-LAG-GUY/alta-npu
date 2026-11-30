# AXI SRAM consumers: the LLM read-out ("option 1") + the Mali GPU drivers ("option 3") - HANDOFF

Started 2026-11-30. Jordan: "3 is also a great idea start it up and I'll move it into a new claude code session",
then "For clarity we are doing both option 1 and 3 and merging the two ideas together".
**A new session starts here**, then reads the last lines of `~/alta-npu/PROGRESS.md` and
`~/alta-npu/research/axi-sram-cpu/README.md` (the module, its API and every measurement so far). Keep this file
current as the work moves (the step in progress, not only finished ones).

## Goal
Give the CPU/GPU part of the A311D's 1 MiB AXI SRAM real users that need no work from the person running them, as
ONE project with two tracks that share one budget and one policy:
- **Track A (option 1): the LLM engine's NPU -> CPU read-out.** The CPU copies NPU results out of write-combined DDR
  at ~0.75-0.9 GB/s: ~32 of every 138 ms per 256-token chunk on 135M, ~221 ms per 1.7B chunk (`llm/DESIGN.md`).
  A1: cached output buffers (no SRAM; `readout_bench`: ~2.2 GB/s, ~2.5x). A2: outputs <= the free CPU/GPU part go
  through the SRAM (cached SRAM 3.8 GB/s idle; 3.1 vs 1.6 GB/s (A73) and 1.57 vs 0.58 GB/s (A53) while other cores
  load DDR). No module change needed for A2: the NPU program allocates its own (cached) SRAM buffer and places the
  output tensor at that offset of the etnaviv SRAM BO (patch 0005 maps the whole 1 MiB into the NPU's MMU).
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
- A1: an `ETNA_ML_CACHED_OUTPUTS` path in mesa-llm `etnaviv_ml.c` next to `ETNA_ML_CACHED_COEFFS` (line ~226):
  output tensors in `DRM_ETNA_GEM_CACHE_CACHED` BOs, read after `etna_bo_cpu_prep(DRM_ETNA_PREP_READ)` (the kernel
  invalidates). Measure read-out ms per chunk (jb_run reports `readout_ms`); NPU runs need Jordan's OK (npu-run).
- A2: outputs that fit go to an alta_sram allocation the program owns (cached mapping, DC CIVAC before reading), the
  NPU writes them through the etnaviv SRAM BO at that offset. 135M: q/k/v 246 KB, o and down 147 KB fit; gateup 786 KB
  only if split. An NPU ladder with altasram_guard on the REST of the CPU/GPU part (the NPU must write only its own
  allocation) before anything becomes default.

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
  README.md "First CPU-side candidate"). Nothing built yet. Next: track A1 (cached outputs, after checking with the LLM
  engine's state) and track B step 1 (Mali counters) can go in parallel; settle the shared policy before A2 / B's patch.
