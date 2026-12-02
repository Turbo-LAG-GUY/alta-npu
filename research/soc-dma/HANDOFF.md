# SoC DMA: the A311D's crypto block as a general memory-copy engine - HANDOFF

Started 2026-12-01, split out of research/axi-sram-consumers (HANDOFF.md, section "2026-12-01"). Jordan: "this SOC
should have a dma system", then "Let's handoff that dma work to a fresh chat". Keep this file current.

## Goal
Find out whether the A311D has a memory-to-memory DMA engine we can use, and how fast it is. The idea is the PS3's
SPE lesson: a local store paid off because a DMA engine filled it in the background while the core computed. Here,
every copy so far has been done by the CPU itself. A background copy engine could:
1. Copy NPU outputs aside in the deferred "two 256-token chunks in flight" overlap (llm/DESIGN.md, 2026-11-30 section;
   axi-sram-consumers HANDOFF 2026-12-01). That plan waits for the chat compaction work (Jordan).
2. Stage CPU data through the AXI SRAM without the CPU doing the copy. sram_tier_bench (2026-11-30) lost mainly
   because the CPU did the copying.
Done = numbers: GB/s for 4 KiB .. 8 MiB copies DRAM -> DRAM (later DRAM <-> the SRAM's CPU/GPU part), latency per job
(kick -> done), CPU time used, bytes verified. Compare with memcpy on one A73.

## What is known (2026-12-01; read-only checks, nothing built or run)
- **No general DMA channel in Linux:** /sys/class/dma is empty although CONFIG_DMA_ENGINE=y. Every device (NPU, Mali,
  video, eMMC, USB, audio) has its own private DMA.
- **The crypto block is in the booted device tree**, which comes from the firmware (Libre Computer U-Boot via EFI +
  GRUB). ~/kernel-patch/lc-kernel-src's dts has no G12 crypto node.
  - The node: /soc/crypto@3e000, compatible "amlogic,g12a-crypto", reg <0 0x3e000 0 0x48>, one interrupt (GIC SPI 180 =
    0xb4, flags 1 = edge rising). No clocks, resets or status property (= okay).
  - Platform device 3e000.crypto exists with no driver bound. The mainline driver amlogic-gxl-crypto.ko (built =m for
    this kernel) only matches "amlogic,gxl-crypto" and wants a "blkmv" clock and 2 IRQs (MAXFLOW 2).
  - **CAUTION, address:** the node sits directly under /soc, whose ranges are empty (identity). As written it says
    physical 0x3e000, which is DRAM. The registers are most likely at **0xff63e000** (bus@ff600000 + 0x3e000). That is
    where Amlogic's vendor G12 trees put the crypto DMA, and its IRQ 180 matches. **Verify this before any access.**
  - A newer upstream kernel may already support "amlogic,g12a-crypto": an upstream series added more Amlogic SoC
    families to this driver. Check that before writing anything from scratch.
- **Hardware interface** (Amlogic's vendor header drivers/amlogic/crypto/aml-crypto-dma.h, plus the mainline
  drivers/crypto/amlogic/amlogic-gxl*.c in ~/kernel-patch/lc-kernel-src):
  - A descriptor is 12 bytes: `dsc_cfg` = length:17, irq:1, eoc:1, loop:1, mode:4, begin:1, end:1, op_mode:2,
    enc_sha_only:1, block:1, error:1, owner:1; then `src_addr` (32 bits) and `tgt_addr` (32 bits). Max length per
    descriptor = 128 KiB - 1.
  - **Modes:** `MODE_DMA 0x0` = plain copy; `MODE_KEY 0x1`; `MODE_MEMSET 0x2`; SHA1 5, SHA256 6, SHA224 7; AES128/192/256
    8/9/a; DES c; TDES e/f. Mainline only uses KEY + AES.
  - **Registers (GXL layout, 32-bit words):**
    - Thread kick T0..T3 at word `flow`: mainline writes `desc_table_phys | 2`.
    - Status STS0..STS3 at word `4 + flow`: write 0xF to clear.
    - CFG at word 0x08.
  - Mainline uses 2 flows of up to 64 descriptors. The vendor code allows up to 341 descriptors per 4 KiB table.
  - The vendor code has a TXLX "SEC" register and "may occupy" flags. **Check that the secure world (BL31 / OP-TEE)
    doesn't use the engine** before sharing it.
  - **Addresses are 32-bit.** RAM here is 0 .. 0xf4e5b000 (DT memory@0) and the AXI SRAM is at 0xff000000, so both are
    reachable.
  - **No IOMMU in front of it:** a wrong descriptor writes anywhere in physical memory.
- **GE2D 2D blitter, the second candidate:**
  - ge2d.ko is built (CONFIG_VIDEO_MESON_GE2D=m), but mainline supports AXG only. The AXG node sits at 0xff940000 with
    IRQ 150, clock VAPB and reset GE2D.
  - Our G12B tree has no node, so it needs a DT overlay (root step) and possibly canvas support.
  - It's a V4L2 mem2mem device with RGB surfaces only. Only worth it if Jordan wants it.
- **Other copy-capable engines** (the NPU's TP / shader core, the Mali's compute) are the very processors we want kept
  busy.

## Plan (stop for Jordan's OK where marked)
1. **Offline / read-only.**
   - Confirm the base address and register layout for G12B: vendor G12 device trees (the "aml_dma" node), the
     S922X/A311D datasheet's DMA chapter if available, newer upstream drivers, U-Boot's hw_aes.h.
   - Check that the secure world doesn't use the block (dmesg for optee/tee, the firmware's logs).
   - A register peek (devmem, /dev/mem; mind CONFIG_STRICT_DEVMEM) needs root, so it is a root step: **Jordan's OK**.
2. **Write a bench-only out-of-tree module `alta_dma`.** Template: research/axi-sram-cpu/module/ (Kbuild, built with
   the headers' gcc-14, like alta_sram).
   - Allocate src/dst with dma_alloc_coherent, and also with kmalloc + dma_map_single (the cache maintenance cost
     counts).
   - Point descriptors only at its own buffers, kick one flow, wait on STS or IRQ 180, and verify every byte.
   - Time 4 KiB .. 8 MiB copies in MODE_DMA and MODE_MEMSET. Report through dmesg or debugfs, then rmmod.
   - Guard rails:
     - Refuse any address it did not allocate.
     - Use a timeout plus a stop/reset path.
     - Never touch the NPU's part of the SRAM.
3. **Root step** (next free number; follow the style of root-steps/301-ddr-bandwidth-counters.sh: header with Why /
   What / Risk / Run / Revert / Verify, scripts/progress lines, the .ko pinned by sha256). It runs sync, insmod, the
   bench and rmmod. **Jordan's OK.**
4. **If it is fast:**
   - Try SRAM targets (allocations from alta_sram's CPU/GPU part).
   - Measure contention with NPU work later; NPU runs only with Jordan's OK and via scripts/npu-run.
   - Then a user-space interface (an async copy ioctl, on alta-sram allocations or dma-bufs) once a consumer wants it.
5. **If it is slow** (likely if under ~1 GB/s; memcpy on one A73 is several GB/s): record the numbers and close. Try GE2D
   only if Jordan asks.

## House rules
- **No NPU:** no NPU jobs without Jordan's explicit OK, and then only via scripts/npu-run or npu-attempt. This work
  needs no NPU.
- **Root:** every root step needs Jordan's OK.
  - Never write the sudo password to a file or to memory. If he gives it in the session, use it only via stdin
    (`sudo -S -p '' -v <<< '...'`) and run `sudo -k` afterwards.
  - Run `sync` before loading a module that drives a DMA engine.
- **Logs:** builds at -j2. Steps go in PROGRESS.md (scripts/progress), results in RESULTS.md, system changes in
  CHANGELOG.md.
- **Git:** commit or push only when Jordan asks. The repo is PUBLIC: scan for secrets and personal data first.
- **Time:** the board has no RTC. Time with CLOCK_MONOTONIC or uptime, not wall time.
- Tell Jordan at natural break points when it is a good moment to switch sessions.

## 2026-12-01, session 2: step 1 done offline, module + root step 302 ready (nothing loaded yet)
- **Address confirmed (as far as possible without a register read): 0xff63e000.**
  - Upstream: Alexey Romanov's series "Support more Amlogic SoC families in crypto driver" (v12, 2025-06-24, 22 patches;
    no reply or "applied" seen in the June 2025 archive, so probably not merged). Patch 21/22 adds `crypto: crypto@3e000`
    (reg <0 0x3e000 0 0x48>, GIC_SPI 180 edge rising, clocks CLKID_CLK81) as the last child of the bus right before
    `aobus: bus@ff800000`, i.e. inside `apb: bus@ff600000`. Our firmware's DT has the same node one level too high
    (directly under /soc, identity ranges), so its 0x3e000 means DRAM. Nothing binds it, so it's harmless as is.
  - Vendor G12A tree (mesong12a.dtsi at the nest-open-source commit in the sources): `aml_dma` with reg 0xff63e000 0x48,
    IRQ 180, compatible "amlogic,aml_txlx_dma" (this came from a model summary of that page, but it matches upstream).
- **Register layout for G12 = the vendor TXLX layout** (vendor aml-crypto-dma.h, `TXLX_DMA_*`): kick T0..T5 = words
  0..5, STS0..5 = words 8..13, CFG = word 0x10, SEC = word 0x11. That fills the 0x48 window exactly and matches
  upstream's g12a platform data (`descs_reg 0x0, status_reg 0x8, setup_desc_cnt 1, support_192bit_key false`). The
  GXL layout in the "known" list above (STS at word 4, CFG at 8) is **not** the G12 one.
  - Kick = write `table_phys | 2` to T0; done = STS0 != 0; clear = write 0xf to STS0 (mainline + upstream helpers
    meson_dma_start/meson_dma_ready). Mainline's comment: descriptor bit 17 (irq) "Ignored by hardware"; bit 18 (eoc)
    marks the last descriptor; the interrupt comes at the end of the chain. One IRQ on G12 -> one flow (T0) upstream.
  - The vendor driver and upstream both drive T0 from the normal world.
- **Clock:** the G12A clock driver has `g12a_dma` = HHI_GCLK_OTHER2 (0xff63c000 + 0x154) bit 0 as MESON_GATE_RO:
  the firmware owns it, Linux can't switch it on. The module reads it and refuses if it's off.
- **Secure world:** no OP-TEE on this boot (no tee/optee node or log line); only BL31 (meson-sm "secure-monitor
  enabled", used for efuse). No sign of runtime use of the engine, but only the peek can check that
  (T1..T5 / STS1..5 non-zero = someone else used it).
- **CMA:** CmaFree was 116 kB (of 128 MiB; the display holds it), so the module uses no CMA: 64 KiB page blocks with
  streaming DMA mappings, one descriptor per block (or 4 KiB descriptors to mimic scattered pages).
- **Built (no root needed so far):**
  - `module/alta_dma-v1.c` -> `module/alta_dma-v1-307a1430.ko` (headers' gcc-14, W=1 clean). One stage per load:
    peek | smoke | memset | bench | irq; verdict = insmod's exit code + "alta_dma: RESULT" line. Guard rails as in
    the plan: per-kick descriptor check (only its own blocks, owner bit, mode 0/2, length, EOC), identity mappings
    below 4 GiB, single-page tables (<= 256 descriptors), first copy 64 B into the middle of a 64 KiB block, timeouts,
    a stuck engine keeps its pages (leaked, never freed).
  - `module/test/shim_test.c`: user-space test of the descriptor builder + checker (11 layouts, 12 tampered
    descriptors rejected, ASan/UBSan). It found a real bug before any run: validate() indexed the table array before
    checking the table number. Fixed in v1.
  - `root-steps/302-soc-dma-bench.sh` (style of 291): --check and --dry-run pass. **Waits for Jordan's OK.**
- **Next:** Jordan runs `sudo bash ~/alta-npu/root-steps/302-soc-dma-bench.sh` (or `--until peek` first). Then read
  runs/<stamp>-SOC-DMA/summary.txt, fill in RESULTS.md, and decide: fast -> plan step 4 (SRAM targets, NPU contention,
  a user-space interface); slow -> step 5 (record + close).

## 2026-12-01, session 2 (cont.): root step 302 failed at peek; module v2 + root step 303 ready (not run)
- **What happened.** Jordan ran 302 twice.
  - Run 1, `--until peek` (runs/20261201-124106, boot cac6f2d6, up 37 h): the board hung. The journal ends at
    PROGRESS "soc-dma-peek STARTING"; not even the module's first line reached disk.
  - Run 2, full run after the reboot (runs/20261201-124521, boot 24cfaccc, up 167 s): kernel oops "synchronous
    external abort: 0000000096000210" at dump_regs+0x58 on CPU 1 (an A53); insmod died (rc 139) with the device
    lock held, alta_dma stuck half-loaded, taint D+M. 302 set runs/STOP. The board stayed up.
- **What the oops shows.** The faulting instruction is the load in dump_regs's loop with x3 = 4: word 0 (T0) of
  0xff63e000 read fine, word 1 (T1) aborted. So the address and the block are right, and the firmware blocks Linux
  from at least T1. HHI_GCLK_OTHER2 (0xff63c154; the offset is right, see clk/meson/g12a.h) read **0xdeadbeff**:
  a register hidden from Linux, its value means nothing (v1's gate check "passed" on it).
- **The mistake was v1's peek** reading all 18 words. The vendor driver only ever uses `.thread = TXLX_DMA_T0,
  .status = TXLX_DMA_STS0` (words 0 and 8), and upstream's G12 support uses one flow (T0). Likely the firmware keeps
  T1..T5 (and probably CFG/SEC) for the secure world.
- **The NPU was not involved.** No etnaviv messages either boot. The NPU tray says "NPU jobs blocked since a hang
  (runs/STOP)" for ANY runs/STOP, which read as an NPU crash. 303 writes "not an NPU hang" into the STOP line.
- **Not known:** whether run 1 died on the same T1 read (CPU unknown; a hang rather than an oops would fit an A73
  reporting the abort as an SError -> panic, unproven), whether STS0 is readable, whether T0 writes are accepted.
- **Built (offline, tested):** module v2 `module/alta_dma-v2-251b2c9e.ko` (source alta_dma-v2.c, sha256
  251b2c9ee60d9629e76a0025aa069919a88a20a5e8f5e3d226f60a0e952a2291):
  - every register access goes through rd()/wr(), which refuse anything but T0 (0x00) and STS0 (0x20);
  - no HHI read;
  - peek reads T0, then STS0, then both again;
  - before the first STS0 read and the first kick, a pr_crit "alta_dma: NEXT ..." line plus a 1.5 s pause
    (journald syncs crit lines to disk at once), so a hang leaves its cause in `journalctl -b -1 -k`;
  - shim test PASS; builds clean with W=1.
- Root step **303-soc-dma-bench-v2.sh**: 302's stages with v2. It runs peek/smoke/memset on CPU 1 (the A53 where the
  abort was survivable) and bench/irq on CPU 5. Its pre-flight also refuses on taint D/M (an oops this boot) and
  needs CPUs 1 and 5 online. bash -n, --check (refuses on this boot, as it should) and a dry run pass.
  **302 is retired** (exits at once).
- **Next:**
  1. Reboot to clear the stuck module and the taint; then `rm ~/alta-npu/runs/STOP`, since the latch was for the
     DMA run, not an NPU hang.
  2. With Jordan's OK: `sudo bash ~/alta-npu/root-steps/303-soc-dma-bench-v2.sh --until peek`.
  3. If STS0 reads: `--until smoke` (the first T0 write), then the rest.
  4. If STS0 aborts or hangs, or the first kick does: **close** (step 5). The engine is then unusable from Linux
     with this firmware.

## Status
- 2026-12-01 (session 2, end): **step 3 done: works, ~147 MB/s, IRQ works; slow -> step 5 recommended** (results
  section above). Jordan chose the SRAM test: v5 + root step 305 RUN -> the engine can't read the AXI SRAM
  (data mismatch on the first 64 B read). STOP cleared (Jordan). NOT closed: kept as a known engine for
  other uses (verdict section below).
- 2026-12-01: handoff written. Nothing built, loaded or run yet. The facts above come from the board's device tree and
  sysfs, the local kernel tree and the web.
- 2026-12-01 (session 2): offline work done (section above). Module v1 307a1430 + root step 302 ready, not run.
- 2026-12-01 (session 2, later): 302 run twice by Jordan: board hang, then an external abort reading word 1 (T1). T0
  read fine. 302 retired; v2 251b2c9e (T0 + STS0 only) + root step 303 ready, not run. Reboot + rm runs/STOP first.
- 2026-12-01 (boot aac91156): rebooted, STOP removed. 303 `--until peek` PASS (runs/20261201-133550-SOC-DMA): on
  CPU 1, T0 = 00000000, STS0 = 00000000 (first STS0 read ever, fine), again both 0. No kernel messages. STS0 is
  readable from Linux. Next: `--until smoke` (the first T0 write = first kick).
- 2026-12-01: 303 `--until smoke` PASS (runs/20261201-133655-SOC-DMA, CPU 1). **The engine copies.** All 6 copies
  byte-exact, guards intact, no kernel messages: 64 B 9.4 us, 4 KiB 34.5 us, 4 KiB as 2x2 KiB 34.5 us,
  128 KiB 0.90 ms (~146 MB/s), 192 KiB as 48x4 KiB 1.36 ms (~145 MB/s), unaligned 1000 B (src+3, dst+5) exact
  in 14 us. Length = bytes in mode 0. The engine writes descriptors back: OWN cleared, cfg keeps len + EOC.
  STS0 = 0x0000000c when done. T0 reads 03411001 afterwards (last table address | 1).
  Next: memset with module v3 (aafae7d2 = v2 + memset's first pass 64 B mid-block, since MEMSET's length unit is
  untested); 303 now pins v3. Then bench (CPU 5) and irq.
- 2026-12-01: 303 `--until memset` PASS with v3 (runs/20261201-134221-SOC-DMA, CPU 1; peek + smoke repeated, fine).
  **MEMSET (mode 2) fills dst with the descriptor's src WORD ITSELF as a 32-bit pattern**; it does not read memory
  at src. Pass 0 (src field 04210000): 64 B of `00 00 21 04` repeated; pass 1 (src 04210100): 4 KiB of
  `00 01 21 04`. Length = bytes (guards intact). Speed: 4 KiB in 11.9 us (~345 MB/s, write-only), 64 B in 1.1 us.
  For a real driver: memset's src is a fill value, not an address (zero-fill = src 0), so its check differs from
  copy mode's. Next: bench (CPU 5) + irq.
- 2026-12-01: full 303 run with v3 (runs/20261201-134645-SOC-DMA): peek/smoke/memset PASS again; **bench refused by
  its own validate()** at its 2nd kick (`descriptor 0 of table 0 failed the check: cfg 00040040`, i.e. OWN cleared by
  the engine's write-back; bench_one and stage_irq built the tables once per size). Nothing was kicked with a bad
  table, no STOP, kernel clean; irq didn't run. Fix = module v4 e9aaa6af (re-arm via build_copy every rep in bench
  and irq; shim test now covers write-back). 303 pins v4; --check OK. Next: full 303 run again.

## 2026-12-01 results: it works, at ~147 MB/s (runs/20261201-135053-SOC-DMA, module v4 e9aaa6af, all 5 stages PASS)
Engine time = kick (write T0) -> STS0 != 0, polled on CPU 5 (A73, schedutil at 2208 MHz); memcpy on the same CPU.

| size | descs | engine | memcpy (A73) | ratio | cache sync (pre + post) |
|---|---|---|---|---|---|
| 64 B | 1 | 3.4 us (18 MB/s) | 42 ns | 85x | 1.1 us |
| 4 KiB | 1 | 30.6 us (133 MB/s) | 0.42 us | 74x | 3.3 us |
| 64 KiB | 1 | 447 us (146 MB/s) | 12.3 us | 36x | 65 us |
| 1 MiB | 16 | 7.08 ms (148 MB/s) | 0.19 ms (5.6 GB/s, cache-hot) | 38x | 0.60 ms |
| 8 MiB | 128 | 56.7 ms (147 MB/s) | 3.28 / 1.83 ms (2.6 / 4.6 GB/s) | 17-32x | 4.85 ms |

- Fit: t = 2.99 us + 6.75 ns/B, i.e. ~3 us to start and 148 MB/s streaming. 4 KiB descriptors cost the same
  as 64 KiB ones (8 MiB as 2048 descriptors in 8 jobs: 144 MB/s).
- **Interrupt works.** GIC SPI 180 = Linux irq 42 reaches the kernel, one per job. Kick -> IRQ was 31.5 us at
  4 KiB (polling saw done at 30.6), and the waiting thread woke ~18 us later. In IRQ mode the CPU is free during
  the copy.
- **CPU cost on cached memory:** cleaning src and dst before, and invalidating dst after, takes ~0.6 ms per MiB.
  That is 1.5-3x what memcpy itself takes. So offloading a copy between ordinary cached buffers costs MORE CPU
  time than doing it.
- MEMSET (mode 2) fills with the descriptor's src word as a 32-bit pattern, at ~460 MB/s after the 3 us start.
  So the engine writes ~3x faster than it copies. Hypothesis (untested): copies are bound by read latency
  (one outstanding read; ~32 B per ~150 ns DRAM round trip ~ 210 MB/s of reads). If so, reading from the on-chip
  AXI SRAM could be faster.
- Verified: 325 MiB copied by the engine across bench + irq, every byte compared and every guard byte checked;
  no kernel messages.

**Verdict (step 3 done):** the crypto block's DMA is a working, interrupt-capable copy and fill engine for Linux.
It is driven through T0 + STS0 only; T1 and up are blocked by the firmware, and reading them aborts or hangs the
board. But at ~0.15 GB/s it is 17-37x slower than one A73's memcpy, and with cached buffers the cache maintenance
alone costs more CPU than memcpy. Per the plan, that is "slow" -> **step 5 (record + close)**.

The only case it could pay off: a background copy or fill of uncached/write-combined memory (no cache
maintenance), small enough that ~7 ms/MiB doesn't matter, while every CPU core is busy.

Optional, only if Jordan wants it: one SRAM-source test (copy from the 1 MiB AXI SRAM, to check the read-latency
hypothesis). It needs alta_sram coordination and no NPU jobs at the time.

## 2026-12-01: SRAM test (Jordan: "try the SRAM test"), built offline, not run yet
- **Module v5** `alta_dma-v5-4b25c28a.ko` (source alta_dma-v5.c). New stage `sram` with params sram_phys and
  sram_len. It only accepts a 256 KiB, 4 KiB-aligned window inside the SRAM's CPU/GPU part, 0xff080000..0xff100000
  (above alta_sram's npu_kib=512 floor). The window is mapped write-combine without request_mem_region, since
  alta_sram owns the region.
- **Checks.** validate() accepts the window as a source or destination only in that stage (in_sram; 0/0
  otherwise). One builder, build_x, now handles DRAM blocks and the SRAM window; build_copy goes through it.
  Shim test PASS: all old cases, plus SRAM builds, no window -> refused, edges/floor/past-end -> refused.
- **Stage order:**
  1. first engine READ of the SRAM: 64 B into the middle of a DRAM block (crumb first), then 4 KiB and 256 KiB;
  2. first WRITE: 64 B mid-window (crumb first), then 192 KiB with 32 KiB guards;
  3. SRAM->SRAM; MEMSET into the SRAM;
  4. bench: S2D / D2S / D2D / S2S / MEMSET>S / MEMSET>D at 4K / 64K / 192K (S2S up to 96K), 20 reps each, all
     verified (whole window + DRAM guards);
  5. memcpy_fromio / memcpy_toio by the CPU for comparison.
- **Holding the SRAM:** `tools/sram_hold.py` (run as jordan) allocates 256 KiB through /dev/alta-sram and holds it.
  Tested: it got offset 768 KiB (0xff0c0000), appeared as `pool <pid> python3 768 256 wc` in the clients list,
  and was released on exit.
- **Root step 305-soc-dma-sram.sh** pins both files. It checks the clients list, npu_kib=512, research=N, no
  claims, and 256 KiB free. It runs insmod stage=sram cpu=5, then rmmod, then releases the SRAM; if the engine
  got stuck it keeps the SRAM held. --check OK.
- **Result (runs/20261201-140633-SOC-DMA-SRAM): FAIL at the first transfer.** The engine's first SRAM read, 64 B
  from window+8K (0xff0c2000) into its own DRAM block, finished with no timeout. But the DRAM target did not hold
  the bytes the CPU had put in the SRAM: DATA MISMATCH at offset 0. **The crypto DMA did not deliver the SRAM's
  bytes from 0xff0c2000** (one 64 B read, one address; not proven for the SRAM as a whole). No engine write to
  the SRAM was tried; the stage stops before any. The only memory written was the module's own DRAM block, the
  sole write target, checked before the kick. Kernel clean, module unloaded, SRAM released. 305 set runs/STOP
  ("not an NPU hang"); no reboot is needed for safety.
- Not logged (v5 gap): what the engine put in the DRAM target, i.e. POISON = nothing, zeros/ones = bus error, our
  window pattern at another offset = the SRAM at another address in its view, other data = something else, plus
  STS0, the descriptor's ERR bit and the engine time. **Re-read 2026-12-01 (Jordan asked how sure this is): this gap
  DOES matter.** Explanations still open: (1) not routed; (2) the engine's path goes straight to the DRAM controller
  and 0xff0c2000 lands in real DRAM hidden behind the register window (memory@0 ends at 0xf4e5b000; a 4 GB board
  has ~177 MiB of DRAM above that the CPU can't see) -> a WRITE there would hit unchecked DRAM, so no engine writes
  near 0xf4e5b000..0xffffffff until this is settled; (3) the SRAM at another address in its view; (4) a test
  artifact (unlikely: wmb() before the kick, and the same dst handling verified 325 MiB of D2D). The NPU and the
  Mali both reach the SRAM at 0xff000000, so other masters can. Next if Jordan wants it: a read-only v6 diagnostic
  (same 64 B read plus a few window offsets; log bytes, STS0, descriptor cfg after write-back, engine time; search
  the window pattern). **Done: root step 306 (section below): zeros, fast -> not routed / blocked.**

## 2026-12-01: read-only SRAM diagnostic (Jordan: "yes build the read-only test"): RUN, the engine reads zeros
- **Module v6** `alta_dma-v6-fc273591.ko` (source alta_dma-v6.c). New stage `sramdiag`; other stages as in v5.
  Window: 256 or 512 KiB inside 0xff080000..0xff100000 and it must contain 0xff0c2000 (v5's read).
- The CPU fills the window with a self-naming pattern (every 8-byte word = its own physical address in the low
  half, 0xd1a6500<pass> in the high half) and reads it back. The engine then READS 64 B at 0xff0c2000, window
  start, window +1/4 (+0x880), window end, and 4 KiB mid-window, each into dst+16K of its own DRAM block; then
  all again with pass 2's pattern. DRAM -> DRAM control copies (64 B, 4 KiB, 3x) first, for timing.
- Per read it logs the bytes delivered (first 64), what the SRAM held, STS0, the descriptor after write-back
  (own/err), the time, and a class: MATCH / UNCHANGED (dst still POISON) / ZEROS / ONES / CONSTANT / WINDOW
  DATA from another address (tag decoded: from, pass, delta) / OTHER; in pass 2 whether the bytes changed with the
  SRAM. Then `DIAG SUMMARY`, `DIAG TIMES` and `DIAG VERDICT` lines.
- The engine never writes to the SRAM (every destination = its DRAM block, checked before each kick, guards
  checked after each read; validate() refuses the window as a destination in this stage); the CPU checks the
  window is unchanged after every read.
- Shim test PASS: classifier cases (match, poison, zeros, ones, constant, other address, stale pass, swapped
  halves, half right, other data, 4 KiB), the five reads build + validate for both window sizes, and with the
  read-only flag D2S, MEMSET and S2S into the window are refused.
- **Root step 306-soc-dma-sramdiag.sh**: pins v6 + sram_hold.py; holds 512 KiB if the pool is free (else 256);
  insmod stage=sramdiag cpu=5; rmmod; release. A data mismatch is the expected outcome, not a failure; STOP only
  for kernel errors, a timeout, a broken guard or a changed SRAM. --check OK (pool 512 KiB free).
- Reading the result: NOT ROUTED = a fixed answer in both passes; WINDOW DATA FROM OTHER ADDRESSES = the SRAM is
  reachable at an offset (then a write test becomes worth building); READS SOMETHING ELSE = stable data that
  ignores the SRAM, likely DRAM hidden behind the register window (then never let the engine write there).
- **Result (runs/20261201-233854-SOC-DMA-SRAMDIAG, boot c27bdf87, 512 KiB held = the whole CPU/GPU half
  0xff080000..0xff100000): every one of the 10 engine reads delivered ZEROS**, in both passes, at all five spots
  (0xff0c2000, window start, +1/4, end, 4 KiB mid-window). STS0 0x0c and descriptor write-back 0x00040040 /
  0x00041000 (OWN cleared, ERR clear) exactly as for good DRAM copies: the engine reports success. Guards intact,
  SRAM unchanged after every read, kernel clean, RESULT PASS (the diagnostic ran), no STOP.
- **Timing rules out hidden DRAM.** 4 KiB from the SRAM addresses: 17.3-17.7 us; the same-size DRAM -> DRAM control
  in the same run: 48.0-51.3 us (the board was busier than at 303: load 3.2; 303 measured 30.6 us). Reads that went
  to the DRAM controller would take as long as DRAM reads; these came back ~2.8x faster.
- **No window data anywhere** (no tagged word), so not the SRAM at another address inside the CPU/GPU half.
- Reading: a fast, fixed zero answer with no error = the interconnect's default response or a security filter in
  read-as-zero mode for this master. **The crypto DMA can't read the AXI SRAM from Linux.** Untested corner: an
  alias into the NPU's lower 512 KiB, which would also need that half to hold zeros at all five alias spots; ruling
  it out needs the CPU to fill (or read) the NPU half, which the rules here forbid without Jordan's OK. Not pursued.
- **Speed, explained by the same timing.** With 303's MEMSET 4 KiB (11.9 us, write-only) as the write cost, a read
  costs ~4.6 ns/B from idle DRAM (= ~146 ns per 32 B, the CPU's measured idle DDR latency is 137-145 ns), ~8.8 ns/B
  from today's busier DRAM, and ~1.3 ns/B from the fast zero responder. So the engine keeps one small read in
  flight and waits for it: its speed is DRAM latency. 147 MB/s is the idle best case; under DDR load it drops
  (85 MB/s here; the CPU saw DDR latency reach 455-638 ns under 3 DDR hogs). Nothing Linux can set changes that.
- Danger for any real use: a read from an address the engine can't reach silently yields zeros with "success".


## Verdict (2026-12-01): NOT closed. Kept as a known engine for other uses (Jordan)
Jordan, after the SRAM result: "I wouldn't close this just yet; it could be used elsewhere on the system for
something else, keep that in mind."

**What the engine is (measured):**
- A working DMA copy and fill engine for Linux, driven through T0 + STS0 only. T1 and up are firmware-blocked;
  reading them aborts or hangs the board.
- ~147 MB/s DRAM->DRAM (3 us start + 6.75 ns/B), any alignment, 4 KiB-64 KiB descriptors (up to 0x1ffff B each),
  chained up to 256 per table.
- MEMSET fills with the descriptor's src word (a 32-bit pattern) at ~460 MB/s.
- Its interrupt reaches Linux (irq 42), one per job; in IRQ mode the CPU sleeps during the copy.
- It clears OWN in descriptors it finishes, so they must be re-armed before reuse.

**Limits:**
- 32-bit addresses (below 4 GiB) and no IOMMU: every descriptor must be checked before every kick.
- It can't read the AXI SRAM: every read returns zeros quickly, with STS0 and the descriptor reporting success (306).
- It is 17-37x slower than one A73's memcpy, and cache maintenance costs ~0.6 ms/MiB on cached buffers.
- ~147 MB/s is the ceiling through what Linux can reach (T0 only): flat from 64 KiB to 8 MiB, the same with 4 KiB or
  64 KiB descriptors, IRQ timing = polling timing, fills 3x faster -> bound by the engine's own reads. Not tested
  because the firmware holds them: the engine's clock (no clocks in its DT node; clock gate reads 0xdeadbeff), the
  DRAM controller's port priority, a second thread (T1 aborts). 306's timing confirms the cause: one small read in
  flight, so the speed is DRAM latency (~146 ns per 32 B idle); a busier board drops it to ~85 MB/s.

**Where it could fit** (none tried; the pattern is work the CPU should not wait for, on memory that needs no
cache maintenance):
- Background zero/pattern fills of buffers the CPU won't read soon: freshly allocated GPU/NPU buffers,
  scratch, ring buffers.
- Copies between uncached / write-combined buffers. Device buffers (dma-buf, display, Mali or NPU BOs mapped WC)
  need no cache maintenance, and the CPU is slow at reading WC memory too.
- Copies that can trail behind: staging, double buffering, logging, snapshots of device output. Useful when
  every core is busy (LLM decode, games) and ~7 ms/MiB is fine.
- A second engine beside the CPU for bulk moves in a pipeline (e.g. prepare the next input while the NPU runs).

**What a reusable version needs** (not built):
- A real driver with one owner of T0/STS0, a job queue, IRQ completion and the per-kick descriptor check.
- An interface, e.g. a misc device taking dma-buf fds plus offsets, or an in-kernel API, so callers never pass
  raw physical addresses.
- Pass memset's src as a fill value, not an address.
- Allow DRAM addresses only: a read from an address the engine can't reach (the AXI SRAM, for one) silently
  delivers zeros while STS0 and the descriptor report success.

Files stay in research/soc-dma: modules v1-v6 frozen (v4 = the tested copy/fill/IRQ module, v5 adds the SRAM
stage, v6 the read-only SRAM diagnostic); root steps 302 (retired), 303 (bench), 305 (SRAM), 306 (SRAM
diagnostic). tools/sram_hold.py.
- Sources: [upstream v12 g12 dts patch](https://lists.infradead.org/pipermail/linux-amlogic/2025-June/024819.html),
  [v12 cover letter](https://lists.infradead.org/pipermail/linux-amlogic/2025-June/024798.html),
  [v12 G12 support patch](https://lists.infradead.org/pipermail/linux-amlogic/2025-June/024811.html),
  [vendor aml-dma.c](https://nest-open-source.googlesource.com/manifest_repos/kernel/+/4f18c0c0649c21299b096883d4328736d60f04cc/drivers/amlogic/crypto/aml-dma.c),
  [vendor mesong12a.dtsi](https://nest-open-source.googlesource.com/manifest_repos/kernel/+/4f18c0c0649c21299b096883d4328736d60f04cc/arch/arm64/boot/dts/amlogic/mesong12a.dtsi),
  [vendor aml-crypto-dma.h](https://nest-open-source.googlesource.com/manifest_repos/kernel/+/4f18c0c0649c21299b096883d4328736d60f04cc/drivers/amlogic/crypto/aml-crypto-dma.h),
  [mainline amlogic-gxl.h](https://lxr.missinglinkelectronics.com/linux/drivers/crypto/amlogic/amlogic-gxl.h),
  [GE2D series](https://lore.kernel.org/20201117084440.578540-1-narmstrong@baylibre.com/),
  [2021 Amlogic status (GE2D "must be adapted")](https://lists.infradead.org/pipermail/linux-amlogic/2021-April/009781.html).
