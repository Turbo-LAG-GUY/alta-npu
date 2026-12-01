# AXI SRAM for the whole system: can the CPU use it? (started 2026-11-29)

Jordan, 2026-11-29: "Since the AXI SRAM is mostly idle we need to find a way to use it to enhance the system overall
or use it for general compute." Follows the parked idea `../2026-11-22-axi-sram-cpu-mapping-IDEA.md`.

Status (2026-11-30): **automatic split (module v4) loaded at every boot + AXI SRAM monitor (see below); sharing made safe and proven on the NPU (part 1: root step 293 without the NPU, 295 on the
NPU, all PASS); the upscaler's GPU network does NOT get faster from the SRAM (part 2, measured).** Nothing installed:
the module is loaded only by the test root steps, and the split-aware Teflon libraries are NPU-proven but not the
defaults yet (switching them is Jordan's call; without the module they make the same plans as today's).

## Automatic split (module v4) + AXI SRAM monitor, root steps 296 + 297 (2026-11-30)
Jordan: "switch the defaults" (claim builds are the defaults now), "play around with dynamic SRAM allocation per
process", "make that automatic", and an AXI SRAM monitoring app.
- **Module v4** (`module/alta_sram.c`, pinned copy `alta_sram-v4-040359f3.ko`): one bitmap of 256 x 4 KiB. CPU/GPU
  allocations come from the TOP down, never below `npu_kib` (the NPU floor, 512) and never inside an NPU reservation.
  NPU programs reserve from the BOTTOM up (`ALTA_SRAM_IOC_NPU_RESERVE`: granted = min(want, lowest CPU/GPU
  allocation)); the NPU side's extent = the largest live reservation (NPU programs share it: one submit per invoke).
  v3's CLAIM still works (= reserving all 1 MiB while nothing else is allocated), so the claim builds behave as before.
- **Per process:** `/sys/class/misc/alta-sram/clients` lists every reservation / allocation with pid + name;
  `proc_max_kib` caps one process's CPU/GPU KiB (EDQUOT).
- **Teflon automatic builds** (kit `libteflon.so.e10bd44a-auto`, strips `libteflon.so.63d07d5a-columns-auto`; sources
  `teflon/*-etnaviv_ml.c.auto`, diff `teflon/*-claim-to-auto.diff`): reserve everything free, plan into it, trim to the
  plan, drop it when the plan fits the floor; v3 module -> claim; no module -> 1 MiB as before (fake-NPU submits
  byte-identical to the claim builds). **The defaults since 2026-11-30** after `auto-ladder.sh` 6/6 PASS on the NPU
  (runs/axi-auto-ladder-20261130-152431): MobileNet free 980 KiB 7.54 ms / 64 KiB held 784 of 960 8.28 ms; n16 strips
  17 x 57 15.16 ms, 19 x 51 14.65, 23 x 42 15.22, 29 x 34 15.68 ms (max 1 vs CPU); guards intact.
- **296 PASS** (no NPU): allocator 75/75 + cached 80/80 + limit 6/6, v3 test 50/50 on v4, claim builds unchanged;
  automatic plans: free 1024 -> 17 x 57 columns (trim 1016), 960 -> 19 x 51 (916), 768 -> 23 x 42 (764), 640 -> 29 x 34
  (628), 512 -> 36 x 27 (fits the floor: no reservation); MobileNet 980 / 784. While the Teflon process lived, a CPU/GPU
  allocation got exactly the rest above its trimmed reservation.
- **297 RUN** (at every boot): `/lib/modules/$(uname -r)/updates/alta/alta_sram.ko` (v4), `/etc/modules-load.d/alta-sram.conf`,
  `/etc/modprobe.d/alta-sram.conf` (npu_kib=512), `/etc/udev/rules.d/71-alta-sram.rules` (jordan 0600). etnaviv never
  requests the region, so load order doesn't matter.
- **Monitor** `~/Documents/AI_Projects/npu-status/sram_status.py` (copy in `indicator/`, tests `tests/test_sram_status.py`):
  top-bar icon (bar: green NPU side, yellow CPU/GPU; orange = warning) + window: the 1 MiB map by owner (hover = who),
  NPU side / CPU-GPU / free / NPU activity / average cards, Processes (with each NPU program's Teflon kind: automatic,
  claim, or IGNORES the split), History (up to 10 min, NPU busy strip, floor line), Events, Hardware & settings;
  `--watch`, `--once [--json]`; autostarts (`--install`); read only. Drawn with pycairo into images (no python3-gi-cairo).

## First CPU-side candidate (option 1), searched 2026-11-30
Jordan: "yes look for a good first candidate". Where the SRAM can win (290-296): data handed between devices, and
small hot data read while DDR is busy. CPU-only data under 1 MiB mostly sits in the A73s' 1 MiB L2 already; big
streams (frames 2-2.6 MB, LLM weights, KV cache at 23 KB/token for 135M) don't fit; the GL hook's weights are tiny.
**The biggest device -> CPU hand-off on the board is the LLM engine's read-out of NPU results.** CORRECTION
(2026-11-30, track A1 start): it is NOT write-combined any more. mesa-llm 415be4bf (2026-11-20, upstream patch 0011)
already keeps graph outputs in cached BOs, plus bulk copy (1c441f99), fused 64-bit conversion and a zero-copy hook:
a 256-token 786 KB output went 22.5 -> 0.54 ms (zero-copy ~0.45-0.5), of which ~0.4 ms is the kernel's cache
maintenance (CPU_PREP invalidate ~0.2 + CPU_FINI clean ~0.19; llm/DESIGN.md 2026-11-20). The "~0.75-0.9 GB/s"
below came from the pre-fix notes. `readout_bench.c` (CPU only, no NPU) models the copy-out, MB/s incl. the cache
invalidate a device result needs:
| reader, load | cached DDR | uncached SRAM | cached SRAM |
|---|---|---|---|
| A73 idle, 256 KiB | 2228 | 1163 | 3841 |
| A73, DDR load from the A53s | 1582 | 1198 | 3071 |
| A53, DDR load from the A73s | 584 | 295 | 1574 |
| A73, load on its own cluster | 371 | 732 | 429 |
(512 KiB runs noisier: idle 822 / 1167 / 807, A53 578 / 262 / 1461.) So: (1) cached output buffers = ALREADY DONE (above);
(2) what the SRAM can still add: outputs that fit the CPU/GPU part (<= 512 KiB: 135M q/k/v 246 KB, o and down 147 KB;
gateup 786 KB and most 1.7B outputs do not) read at ~3.8 GB/s with a user-space invalidate and no kernel clean pass:
~0.2 ms instead of ~0.45-0.5 per 786 KB-equivalent. Ceiling: a few ms of a ~138 ms 135M chunk (~3-6%), ~0 on 1.7B.
No module change needed: the NPU program allocates its own (cached) SRAM buffer and places the output tensor at that
offset of the etnaviv SRAM BO. Load on the reader's own cluster slows every path alike.
Not possible to model write-combined DDR without the NPU node: the Mali and the display are dma-coherent here, so
their buffers are mapped cached.

## Part 1: safe sharing with the NPU (module v3 + split-aware Teflon + npu-run), root steps 293 + 295 PASS
- **NPU claim** (module v3, `ALTA_SRAM_IOC_NPU_CLAIM`): an NPU program asks for the whole 1 MiB; granted only while
  the pool is empty, and the pool then refuses allocations (EBUSY) until the claim's file closes. So the NPU keeps all
  of the SRAM whenever nobody else uses the pool, and stays below `npu_kib` (512) when somebody does.
- **Teflon** (`etnaviv_ml.c` in mesa-axi-sram and mesa-strips, `axi_sram_capacity()`): no module -> 1 MiB as before;
  module loaded -> claim, else the share; `ETNA_ML_AXI_SRAM_KIB` only lowers; the claim is dropped when the subgraph
  needs no more than the share, at the latest when it's destroyed. Libraries: kit `libteflon.so.65725718-claim`,
  strips `libteflon.so.319b88c5-columns-claim`. The working `libteflon.so` in both trees was put back to the
  validated 1593e603 / 4ab532ed; note that a `ninja` rebuild in either tree now produces the claim version.
- Results (293, fake NPU + real module): pool empty -> claim granted, the same placements as today (kit 980 of
  1024 KiB; strips 17 x 57 columns); pool held -> 512 KiB share (strips 36 x 27 columns, a width the NPU has never
  run); claims back to 0. Allocator v3 50/50, cached 55/55.
- **Flush on free:** freeing a cached allocation cleans + invalidates its lines (DC CIVAC through a temporary
  `memremap` WB mapping), so no late write-back can land on NPU data (T14: unflushed cached writes reach the SRAM).
- **npu-run** records `alta_sram_before/after` in meta.txt and warns (no STOP) when a job's Teflon placed SRAM
  tensors without the "alta_sram loaded" line, i.e. a pre-2026-11-30 build that ignores the split.
- **On the NPU (root step 295, runs/20261130-143439-AXI-NPU-CLAIM, Jordan's OK):** 4 rungs via npu-attempt, 20 invokes
  each checked against the CPU, module v3 loaded. While a rung ran with the pool held, `lib/altasram_guard` (c809da15)
  held the WHOLE pool (512 KiB at +0x80000) filled with an offset-keyed pattern and read it back afterwards.
  | rung | plan | ms (median) | vs CPU (max / mean) | pool after |
  |---|---|---|---|---|
  | C1 kit, MobileNet (Mesa-docs 1ce11b7e), pool empty | claimed, 980 of 1024 KiB | 7.87 | 4 / 0.012 | - |
  | C2 same, pool held | share, 492 of 512 KiB | 7.86 | 4 / 0.012 | intact |
  | C3 strips, hist2_n16_planar 540p, pool empty | claimed, 17 x 57 columns, 1016 of 1024 KiB | 15.43 | 1 / 0.0 | - |
  | C4 same, pool held | share, 36 x 27 columns, 512 of 512 KiB | 15.21 | 1 / 0.0 | intact |
  No kernel line (only the module's load line), no STOP, trips 0, npu_claims back to 0, no npu-run split warning.
  Half the SRAM costs these two models nothing measurable. (11-22 references: MobileNet 8.1-8.2 ms, n16 columns
  14.32 ms; no same-session baseline of 1593e603 / 4ab532ed was run today.)
- Shares offline (strips plan for hist2_n16 / n8): 768 KiB -> 23 x 42 / 12 x 80 columns; 640 -> 29 x 34 (the old hang
  zone) / 14 x 69; 512 -> 36 x 27 / 17 x 57.

## Part 2: the upscaler's GPU network through the SRAM, root step 294: NEGATIVE
- The GL hook's network IS sensitive to DDR load (glmark2 bump, NPUS_NET_PROF, GPU only): n16 96.7 -> 162.9 ms per
  540p frame, n8 33.9 -> 67.4 with 3 CPU DDR hogs.
- `gpu/net/vk_net_tiles` (same network in Vulkan compute, conv.comp): A full frame, B 87x87 tiles with a 512 KiB DDR
  scratch, C the same tiles with the scratch in the SRAM. B and C bit-identical to A; A within 0.00006 of a CPU
  reference. Median ms idle A 237.9 / B 354.2 / **C 367.5**; with hogs A 321.7 / B 474.8 / **C 488.1**.
- So the SRAM scratch is no faster than a DDR scratch, and B and C slow down by the same amount under load: the
  network's sensitivity isn't its intermediate-layer traffic. Tiling through 512 KiB costs +50% (252 dispatches), and
  the GL fragment-shader version is 2.4x faster than this compute version anyway. Not pursued further.
- GPU bandwidth readings vary with the Mali's devfreq (simple_ondemand, 125-800 MHz): warm up and interleave.

## Allocator (module alta_sram v2, `module/alta_sram.c`, `module/alta_sram_uapi.h`, `lib/altasram.h`)
- `/dev/alta-sram`: one allocation per open file, from a pool above `npu_kib` (default 512 KiB kept for the NPU,
  never handed out), 4 KiB granularity (genalloc). mmap = write-combine, or cached with `ALTA_SRAM_CACHED`
  (needs `allow_cached=1`; DC CIVAC via `alta_sram_flush`). `ALTA_SRAM_IOC_EXPORT` -> dma-buf (Vulkan / DRM PRIME).
- Every mapping and every dma-buf holds a reference: space goes back to the pool only when nothing can still
  touch it. Usage in `/sys/module/alta_sram/parameters/pool_used_kib` and `pool_allocs`.
- `lib/altasram_test`: 39 checks (41 with cached) PASS on the board: argument limits, exact fill (128 x 4 KiB then
  ENOSPC), distinct offsets and no aliasing, NPU share never handed out, lifetime through mappings and dma-bufs.
- **Not enforced yet on the NPU side:** etnaviv 0005 + Teflon (ETNA_ML_AXI_SRAM) may still use all 1 MiB. While
  `pool_used_kib > 0`, no NPU job may run with the SRAM on.

## Result of root step 292: the Mali-G52 on the SRAM (`gpu/vk_sram_bench`, Vulkan / panvk, dma-buf import)
Correctness: the GPU's XOR of what the CPU wrote, the CPU's check of what the GPU wrote, and a pointer chase vs the
CPU's simulation are all exact. So the Mali reads and writes the same SRAM the CPU sees.

| GPU, 512 KiB SRAM vs DDR | SRAM idle | DDR 512 KiB / 64 MiB idle | SRAM, 3 CPU DDR hogs | DDR, hogs |
|---|---|---|---|---|
| latency (pointer chase) | **396 ns** | 437 / 636 ns | **347 ns** | 898 / 1258 ns |
| read | **9.0 GB/s** | 5.9 / 2.9 | **7.8 GB/s** | 3.0 / 2.2 |
| write | **12.0 GB/s** | 7.4 / 1.7 | **13.1 GB/s** | 6.7 / 0.8 |

The Mali's own load latency is high (~350 ns even to on-chip memory), so the idle latency gain is small. The point
is that SRAM traffic doesn't slow down when DDR is saturated: under the hogs the GPU reads 3.5x and writes up to
16x faster from the SRAM than from DDR. The 512 KiB DDR buffer's read figure varies a lot between runs (5.9, 7.5
and 16 GB/s in three runs; GPU L2 effects); the 64 MiB figure and the latencies are stable.

## Result of root step 291 (module alta_sram, write-combine and cached mappings)
- rw 0 bad on both; **cross test PASS**: written through the cached view + DC CIVAC -> read uncached: 0 bad; written
  uncached -> invalidate -> read cached: 0 bad. So user space can share data in the SRAM with the NPU (or any
  non-coherent master) using ordinary arm64 cache maintenance.
- Pointer-chase latency, cached SRAM vs cached DDR (1 MiB / 64 MiB buffers):

| core | SRAM idle | DDR idle | SRAM, 3 DDR hogs | DDR, 3 DDR hogs |
|---|---|---|---|---|
| A73 | **58.9 ns** | 132.6 / 159.1 | **92.2 ns** | 398.2 / 487.9 |
| A53 | **58.9 ns** | 140.6 / 137.2 | **102.7 ns** | 824.5 / 884.1 |

- Streaming through the cache: A53 read 3.9 GB/s idle (DDR 2.2), **2.1 GB/s under the hogs (DDR 0.3-0.47)**;
  A73 read 2.8 GB/s under the hogs (DDR 2.0-2.2).
- Write-combine stores merge: 7.1 GB/s (A73) and 8.2 GB/s (A53) from ONE core, about the whole DDR bus's rate,
  so the SRAM acts like a second, separate 1 MiB memory channel.
- Oddity: write-combine (Normal-NC) LOADS got slow under the hogs (A73 666 ns, A53 247 ns), while Device and
  cached accesses didn't. Unexplained, one run. Use the cached mapping for reads.
- Device-nGnRE = nGnRnE (56.5 ns): early write ack changes nothing.
- Cosmetic probe bug: the bench header prints `mode=/dev/mem` for every `--map` (the row names are right).

## Result of root step 290 (all stages)
rw: 0 bad words at 64/32/16/8-bit width; all 1 MiB is real (no aliasing); contents restored.

Pointer-chase latency, SRAM through /dev/mem (Device-nGnRnE, the slowest mapping) vs normal cached DDR:

| core | SRAM idle | DDR 64 MiB idle | SRAM, 3 DDR hogs | DDR 64 MiB, 3 DDR hogs |
|---|---|---|---|---|
| A73 (cpu5) | **54.0 ns** | 145.4 ns | **93.0 ns** | 455.9 ns |
| A53 (cpu1) | **51.6 ns** | 137.7 ns | **64.2 ns** | 637.9 ns |

(DDR 1 MiB cached for reference: A73 54.1 / 119.2 ns, A53 132.1 / 634.1 ns.) Even uncached, an SRAM load is ~2.7x
faster than a DDR miss when the bus is idle, and 5-10x faster when DDR is saturated. It also stays almost flat
under load, which is the "shield hot data from contention" property this project was after. SRAM bandwidth
through this mapping: A73 read 1761 / write 1140 MB/s, A53 318 / 3124 MB/s (uncached loads go one at a time;
291 measures write-combine and cached). One kernel line: a once-per-boot "hrtimer: interrupt took 14.9 ms" during
the A73 hog stage, also seen on earlier boots at unrelated times (5.6 / 7.2 / 40 ms): not SRAM-specific.

## Root step 291 (next)
`module/alta_sram.c` (sha256 e3207485..., built with the headers' gcc-14): /dev/alta-sram-nc (Normal non-cacheable),
-dev (Device-nGnRE), -wb (write-back cached, refused unless allow_cached=1). Probe v2 `axi_sram_probe` (843470c0...;
290 keeps the v1 binary `axi_sram_probe-v1`): `--map devmem|nc|dev|wb`, cleans + invalidates after cached use, new
stage `cross` (write cached -> DC CIVAC -> read uncached, and the reverse). 291: insmod -> nc rw + benches -> dev
bench -> wb rw + cross + benches -> rmmod. Risk: burst writes (nc) and cache line fills / write-backs (wb) are bus
transaction types 290 never sent. Offline: `--check` and `--dry-run` 12/12 PASS.

## Result of stage regs (runs/20261129-225519-AXI-CPU-PROBE, read only, no kernel lines)
| register | value | reading |
|---|---|---|
| HHI_MEM_PD_REG0 0xff63c100 | 0xfffc00f3 | [21:20] AXI SRAM = **3 (down)**; [19:18] GDC = 3 (unused, down); [15:8] HDMI = 0 (on, display running): encoding as the datasheet says |
| HHI_NANOQ_MEM_PD_REG0/1 | 0 / 0 | all NNA memories on (keep_powered) |
| HHI_NNA_CLK_CNTL | 0x07000700 | NNA core + AXI clock gates on |
| HHI 0x6b nic/cci/axi_sram | 0x89000100 | select B, gate on, fclk_div3 (666 MHz), div 0 |

So the 1 MiB the NPU has used at 0xff000000 since 2026-11-08 (correct results every time) can't depend on
[21:20]. Most likely it's powered as one of the NNA's own memories (NANOQ_MEM_PD), and the "AXI_SRAM" bits in the
S922X sheet are stale or belong to something else. Unknown: whether a CPU access to 0xff000000 reaches that same
memory, a powered-down macro (garbage, harmless), or nothing (external abort).

## Why it's idle today
Only NPU programs can reach it (etnaviv patch 0005 maps it into the NPU MMU only, and its CPU mmap/vmap return
-ENXIO). The upscaler and demo turn it on (`ETNA_ML_AXI_SRAM=all`, strips); the LLM engine, the NPU's main user now
(Alta Chat), leaves it off because it measured slower there (2026-11-22 conv inputs no faster; 2026-11-29 token
pieces ~7% slower). Even when used, its contents only live inside one NPU submit. So almost all of the time, 1 MiB
of on-chip memory sits unused.

## New facts (2026-11-29, S922X datasheet rev 0.2; S922X = the same G12B die as the A311D, NPU not documented)
- **Table 6-1, system memory map (the CPU's view):** `FF000000 - FF0FFFFF  AXI_SRAM`, listed beside `mali`
  (FFE40000), `ETH`, `USB0/1`, `CCI` (FF3E0000) and `DDR_CTRL` (FE000000). The NPU's registers (FF100000-FF130000)
  are an unnamed row. So it's a system SRAM on the bus, not memory buried inside the NPU, and the CPU very
  likely can address it. Not proven: security settings could still block non-secure CPU access.
- **Memory power:** `HHI_MEM_PD_REG0` (0xff63c100) bits [21:20] "Axi srame memory PD", default 0x3 (= powered
  down). Since NPU tests pass with tensors placed in it, firmware must clear these bits at boot. Upstream Linux's
  meson-ee-pwrc manages only bits [3:2] (ETH) and [15:8] (HDMI) of this register, so nothing in the kernel powers
  it down. It isn't in the NNA's power domain (the NNA's memories are HHI_NANOQ_MEM_PD_REG0/1).
- **Clock:** the clock table row `cts_cci_clk`, modules "nic/cci/axi_sram", HHI 0x6b (0xff63c1ac): the SRAM shares
  the CPU interconnect's clock, not the NPU's (vipnanoq 0x72).
- This kernel: `CONFIG_STRICT_DEVMEM` off (root can mmap /dev/mem anywhere), `CONFIG_SRAM=y` (generic mmio-sram
  driver, but it needs a DT node and DT changes are off-limits), `CONFIG_DMABUF_HEAPS` off.

## What the CPU gains if it can reach it: the DDR-contention baseline (offline run, 2026-11-29, boot 52a00d16)
Pointer-chase latency over 64 MiB, normal cached DDR. "hog" = 3 threads streaming write+read over 32 MiB each on
cpu2-4 (~5 GB/s of DDR traffic, about what LLM decode or a game puts on the bus):

| core | DDR idle | DDR with hogs | A73 read GB/s idle / hogs |
|---|---|---|---|
| A73 (cpu5) | 160 ns | **695 ns** | 7.7 / 2.2 |
| A53 (cpu1) | 160 ns | **823 ns** | |

When the bus is busy, every DDR miss costs 4-5x. The SRAM is a separate slave behind the interconnect. If its
latency stays near its idle value while DDR is saturated, then small hot data placed in it (NPU job descriptors /
results, ring buffers between CPU, NPU and GPU, lookup tables, the A53s' working sets: their L2 is only 256 KiB)
is shielded from contention. That's the whole-system benefit to look for. Open question: the hogs also load
the CCI, which SRAM traffic crosses too.

## The probe (`axi_sram_probe.c`, built here; root step 290 runs it)
Stages, each logged STARTING/DONE in PROGRESS.md, with the kernel log checked between them and the NPU lock held:
1. `regs`: read-only HHI registers above; stops if [21:20] isn't 0.
2. `read1`: **one** aligned 32-bit CPU read of 0xff0ffffc. The risky moment: an access the bus rejects is an
   external abort (panic / hung board, watchdog reset).
3. `rw`: 4 KiB at 64/32/16/8-bit width, then all 1 MiB with address patterns (catches missing or aliased
   memory), everything restored.
4. `bench`: latency + read/write bandwidth, SRAM vs DDR (1 MiB, 64 MiB), A73 and A53, idle and with the hogs.

/dev/mem can only map a non-RAM address as Device-nGnRnE on arm64 (no caching, no merging, in-order), so the
SRAM's **bandwidth** will look poor (~16 bytes per round trip). The **latency** numbers are the meaningful result:
they show what each access to the SRAM costs, idle and under DDR load.

Offline tests: `./axi_sram_probe --offline regs|read1|rw|bench` (plain buffers; `--fake-pd 0xfff000f0` checks
the refusal path, rc 3), and a scratch copy of root step 290 run end to end with `--offline` (all stages, progress
lines, restore checks: PASS).

## Next, depending on the result
- **No access** (abort): reboot, write it down. The SRAM stays NPU-only. Using it then means giving the NPU more
  work whose in-between tensors fit in 1 MiB (encoder models such as the knowledge-base embedder, image filters).
- **Access works, latency under load much lower than DDR's:** a small out-of-tree module `alta_sram` (successor
  to the 2026-11-22 idea): /dev/alta-sram with write-combine and cached mmap, plus a split so the NPU keeps its share
  (etnaviv patch 0005 hands out the full 1 MiB today; needs a size option, and Mesa's patch 0002 a matching one).
  Then measure a real user: first candidate is the LLM engine's per-token results and job handoff (CPU reads
  NPU output with no cache maintenance and no DDR round trip), with an A53-side buffer test next to it.
- **Access works but no better than DDR:** stop. The only gain left is the NPU-side one above.
