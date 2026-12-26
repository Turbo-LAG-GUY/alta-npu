# NPU SRAM isolation: the NPU may only touch its own reservation (design, 2026-12-24)

Jordan 2026-12-24: "tackle this next": the security prerequisite for putting page tables or code in the AXI SRAM
(research/axi-sram-pagetables/README.md). Nothing built yet.

## The hole
etnaviv patch 0005 (`patches/etnaviv-axi-sram/0005-*.patch`) makes an NPU buffer over the SRAM only if its size is
exactly 1 MiB (`size != ALTA_AXI_SRAM_SIZE -> EINVAL`), gated only by `/sys/module/etnaviv/parameters/axi_sram` (Y at
every boot, root step 160). Any process that can open the NPU render node (group render + seat ACL) can make the NPU
write anywhere in the SRAM, including the CPU/GPU share (file-cache banks today; page tables or code in a v3).
Today's harm is small: the file cache CRC-checks every hit (bad_crc counts it) and only uid 1000 reads are cached.
- mesa-axi-sram (kit) and mesa-strips: reserve first (`axi_sram_capacity`, alta_sram v4 NPU_RESERVE), and place
  tensors only below the grant, but create the 1 MiB buffer BEFORE trimming (`etnaviv_ml.c:1313` reserve, `:1316`
  `create_axi_sram_resource`, `:1350` trim). Honest, but nothing enforces it.
- **mesa-llm: uses the 1 MiB buffer with no reservation at all** (2 uses of DRM_ETNA_GEM_ALTA_AXI_SRAM, 0 of
  NPU_RESERVE). bad_crc = 0 so far suggests it stays low, but nothing stops it.

## Verified facts the fix builds on
- NPU reservations always start at SRAM offset 0 (`[0, granted)`), so a buffer covering exactly the reservation keeps
  every offset Teflon uses today.
- alta_sram already exports allocations as dma-bufs (one sg entry, `dma_map_resource`, no struct pages), and the
  Mali imports them (root step 292).
- etnaviv's normal PRIME import works with such a dma-buf: `etnaviv_gem_prime_import_sg_table` keeps the sgt, and
  `etnaviv_iommu_map` maps the NPU MMU from `sg_dma_address` only (`drm_prime_sg_to_page_array` fills a page array that
  is never dereferenced for an imported BO; same as the 0005 buffer's zeroed array). **No etnaviv code needed.**
- The allocator is built into the running kernel (v2 file-cache image, `module_blacklist=alta_sram`), and its
  symbols aren't exported, so etnaviv can't ask it anything: the change has to be in the allocator itself.

## Fix (recommended)
1. **Allocator (built-in, so a new trial kernel):** `ALTA_SRAM_IOC_EXPORT` on a file that holds an NPU reservation
   (or a v3 claim) returns a dma-buf of `[0, granted)` (claim: the whole 1 MiB, only while the pool is empty). The
   dma-buf pins that range: while it exists, a trim or drop on that file can't go below it, and closing the file
   keeps the range reserved until the dma-buf goes. Implementation: an `alta_buf` of a new kind (NPU, offset 0)
   counted in `npu_reserved_kib`, freed by `alta_buf_free` like every other buffer. QEMU tests in
   alta-filecache/kernel-v2/test style (export, pin, trim refused, close order both ways, CPU ALLOC never overlaps).
2. **Mesa (kit, strips, llm trees; etnaviv is not under the panfrost AI rule):** reserve (always, at least the floor:
   the floor is always grantable) -> place -> trim -> EXPORT -> `etna_bo_from_dmabuf()` (the BO is exactly the
   trimmed reservation). `create_axi_sram_resource` moves after the trim; the pipe_resource size becomes the grant.
   If EXPORT or import fails: no SRAM, tensors in DDR (correct results, as today's fallback). mesa-llm gets a
   reservation for the first time.
3. **Close the old path:** `axi_sram=N` for etnaviv (live: `echo N | sudo tee /sys/module/etnaviv/parameters/axi_sram`;
   at boot: drop root step 160's modprobe.d line), later drop the flag from patch 0005. Old Teflon builds then get
   ENODEV and fall back to DDR (correct, slower), never silently wrong.
4. **Tests:** offline/QEMU for the allocator; then an NPU ladder (needs Jordan's OK): kit MobileNet, strips n16
   column strips (both placed in SRAM, compare with CPU), LLM sram engine, each with `altasram_guard` holding the rest
   of the pool with a pattern (must stay intact) and the etnaviv full-SRAM path off.

Alternative without a kernel build: boot with `alta_sram.npu_kib=0` and let NPU programs use ALLOC + EXPORT like
the CPU/GPU. Loses the guaranteed 512 KiB NPU floor and the NPU's priority over CPU/GPU allocations; not recommended.

## Status (2026-12-24 evening)

Update 19:15: QEMU found a real bug in the first v5 (see "Bug found by QEMU"); fixed, rebuilt, QEMU PASS; root step
314 written (not run). Details at the end of this section.

- Allocator v5 written: `~/Documents/AI_Projects/alta-filecache/kernel-v2-npuiso/npu-export.patch` (on top of v2's
  allocator.patch): EXPORT on a reservation/claim file -> dma-buf of [0, npu_res), an `ALTA_BUF_NPU` buffer on its own
  list that counts toward npu_reserved_kib until freed; freed CPU/GPU space zeroed (ioremap_wc + memset_io); whenever
  the NPU side's extent shrinks, alta_npu_update zeroes [new extent, old extent) before lowering it (floor included); `npu_exports` parameter (also the v5 feature test);
  clients lists exports as `npu <pid> <comm> 0 <kib> export`. Compile-checked as a module with W=1 (clean).
- Kernel image build: `kernel-v2-npuiso/build.sh` (kept tree build-tree/ on the ~/Documents card), user unit
  npuiso-kbuild, log build.log. QEMU: `test/qemu-test.sh IMAGE` (npuiso_test + the v2 fctest suite); QEMU 8.2.2
  unpacked without root in alta-filecache/qemu-unpacked (QEMU=.../qemu-unpacked/root).
- Mesa: `apply_mesa.py` patched mesa-axi-sram, mesa-strips, mesa-llm (patches `*-npu-sram-isolation.patch` here,
  originals in mesa-backup/). Order is now place -> hold/trim a reservation of [0, top) -> EXPORT -> etna_bo_from_dmabuf;
  fallback to the legacy 1 MiB BO when EXPORT fails (v4 kernel). Syntax-checked with each tree's compile command.
  `build_mesa.sh` (unit npuiso-mesa, log build_mesa.log) builds all three after the kernel, keeps pinned
  libteflon.so.<sha8>-npuiso, restores each working libteflon.so (the kit loads that file directly).
- Not done (needs Jordan): install the image (root step, after QEMU PASS), NPU ladder (import check, kit MobileNet,
  strips n16 columns with altasram_guard, old lib falls back with axi_sram=N), then axi_sram=N at boot.

### Bug found by QEMU, and the fix (19:00)
- First v5 zeroed a freed NPU range only in the dma-buf's free, and only the part above every other holder, the
  program's own reservation included. Programs close the dma-buf while their reservation is still open, so nothing was
  zeroed; the reservation's own release zeroed nothing either. npuiso_test T5 (data left after the last holder) and
  T6 failed (test/results/2026-12-24-qemu-npuiso.log, image f8eb3f6e, deleted).
- Fix: zero in alta_npu_update, the one place the extent changes: [new top, old top) whenever it shrinks, before
  npu_reserved_kib is lowered (so no CPU/GPU allocation or file-cache fill can land there meanwhile). The floor is
  zeroed too: the next NPU program must not see the last one's data either. Safe for CPU/GPU memory: a reservation is
  granted only below the lowest live allocation and a claim only when nothing is allocated (fc_yield_below first).
- Second image (built on the PC, pc-build.sh, objects identical to a board build: kernel-v2-npuiso/pc-compare/):
  `alta-filecache-v2-npuiso-Image.gz` sha 755203ce. QEMU PASS: T1-T8 (T8 3308 ops), the v2 file-cache suite clean
  (stale 0 everywhere, scribble caught by the CRC), no kernel complaints (test/results/2026-12-24-qemu-npuiso-fix1-pc.log).
- build.sh: `strings | grep -q` under pipefail failed the PC build with SIGPIPE; now grep -qaF on vmlinux.
- Root step 314 (`~/alta-npu/root-steps/314-alta-sram-v5-npu-isolation.sh`): installs 755203ce over
  /boot/alta-filecache-v2-6.12.73-g6b2d05eda916.gz (the image entry 46 starts), backup .pre-v5 (v2 = 20a302d6),
  --revert puts it back; --check passes. The alta_try way back stays as it is. Not run.
- Mesa libraries: kit libteflon.so.45cefc27-npuiso, strips libteflon.so.0ca1ad78-npuiso (working libs e10bd44a /
  0ef17dbd restored), mesa-llm libteflon.so.31950f1a-npuiso (working f1ffdb85 restored); build_mesa.log EXIT=0.
- `npuiso_test zero` (binary 0bbd1193): with no SRAM user, reserves the whole SRAM, exports it and checks every byte is
  0. QEMU after the full test: PASS (test/results/2026-12-24-qemu-npuiso-zero.log). On the v4 kernel it says "not the
  v5 kernel". Needs no NPU, so it can run right after the reboot into v5 (as can the full npuiso_test, which only uses
  /dev/alta-sram: wants an idle SRAM, makes the file cache drop its banks).
- NPU ladder `npu-ladder.sh` (written, all pins checked, NOT run, needs Jordan's OK; unit npuiso-npu-ladder):
  I1/I2 kit npuiso MobileNet (nothing / 64 KiB held: own reservation 980 / 784 KiB), I3/I4 strips npuiso n16 auto
  (nothing / 256 KiB held), I5 today's kit e10bd44a unchanged on v5, Z zero check. Guards check the NPU never writes
  the CPU/GPU part; reservations and exports must go back to 0.


### 2026-12-25: v5 on the board, NPU ladder PASS, v5.1
- Jordan ran step 314 and rebooted (v5 755203ce running, boot 2f4ec74b). Then: "you can run the NPU ladder".
- First `npuiso_test zero` on the real SRAM: FAIL, 515,653 non-zero bytes from offset 0 (the floor), nothing reserved
  since the start: the SRAM keeps its contents across a reboot (or firmware writes it); v5 zeroes only freed space.
  The same check right after (its own release had zeroed everything): PASS twice. -> v5.1 below.
- npu-ladder.sh changes before the run: the v2 file cache now holds pool space (17 x 16 KiB at boot), so idle()
  ignores "alta-filecache" pool entries, and each guard rung first runs the zero check (the whole-SRAM reservation makes
  the file cache give way) and requires the guard at the very top.
- Ladder PASS (runs/npuiso-ladder-20261225-170621, log runs/npuiso-ladder-latest.log): I1 kit npuiso own 980 KiB
  dma-buf, match, 8.63 ms; I2 64 KiB held: own 784 KiB, match, 8.21 ms, guard intact; I3 strips own 1016 KiB, 17 x 57,
  match, 11.35 ms; I4 256 KiB held: own 764 KiB, 23 x 42, match, 11.86 ms, guard intact; I5 kit e10bd44a (legacy
  whole-SRAM BO) on v5: match, 7.49 ms (A1 2026-11-30: 7.54); zero checks before I2/I4 and at the end PASS; no kernel
  warnings; reservations/exports back to 0 every time.
- (settled below: no slowdown) kit npuiso 8.2-8.6 ms vs e10bd44a 7.5 ms. Could be order (I1 was the first NPU job after boot) or a real cost
  of the imported BO, or other changes in the mesa-axi-sram tree since e10bd44a. Settle with an interleaved A/B run
  (needs Jordan's OK) before making the npuiso libs defaults.
- v5.1 (alta_sram_init zeroes the whole SRAM after request_mem_region, before misc_register): image 9c410f0e
  (PC build). QEMU with the SRAM pre-filled with 0xa5 (QEMUEXTRA="-device loader,file=test/sram-pattern-a5.bin,
  addr=0xff000000,force-raw=on"): zero at boot PASS, T1-T8 PASS, zero after PASS (2026-12-25-qemu-v5.1-clear.log); v5
  control FAIL with all 1,048,576 bytes left (2026-12-25-qemu-v5-control.log); full suite 2026-12-25-qemu-v5.1-full.log.
  v5 image kept as kernel-v2-npuiso/alta-filecache-v2-npuiso-v5-755203ce-Image.gz. Root step 317 (written as 315, renamed: 315 = FPGA fuse step) installs 9c410f0e
  (backup .pre-v5-1, --revert). Jordan RAN it 2026-12-25 17:18 (logged as "315"): /boot image = 9c410f0e,
  starts at the next reboot.
- axi_sram=N (closes the hole) needs Jordan's decision: every pinned Teflon build without the isolation change keeps
  its tensors in RAM afterwards (kit e10bd44a, strips 0ef17dbd, upscaler 231ab7b4 / 4ab532ed / 485b4624 / 63d07d5a).
  Today the CPU/GPU part holds the file cache's copies of jordan's files (CRC-checked against overwrites, but readable
  through the NPU) and Alta Chat's read-out buffers: a program of another local user could read or overwrite them;
  programs running as jordan can read those anyway. It becomes a takeover path once page tables or code go into the
  SRAM (v3 ideas): axi_sram=N must come before that.
- 2026-12-25 v5.1 booted (step 317; "cleared at start" in the boot log): `npuiso_test zero` straight after the boot,
  before anything freed the floor: PASS (it failed on the first v5 boot).
- Timing A/B (timing-ab.sh, Jordan's OK; npuiso-timing-20261225-173425): warm-up + A B B A A B B A, MobileNet, 100 invokes each,
  all match the CPU, no warnings. A = e10bd44a (legacy whole-SRAM BO) mean 8.05 ms (8.03 7.89 8.04 8.25), B = 45cefc27 (own reservation, dma-buf) mean 8.10 ms (8.04-8.14). Difference 0.05 ms, inside the run-
  to-run spread: the isolation costs no measurable time. The ladder's 7.49 ms for A was a low reading.
- 2026-12-25 Jordan: "yes switch the kit and strips defaults": kit libteflon.so 45cefc27-npuiso, strips 0ca1ad78-npuiso
  (old: libteflon.so.e10bd44a-auto, libteflon.so.0ef17dbd-default). Each is the old default's source + only the
  isolation change (no other source file changed since each was built). CHANGELOG row + CAPABILITIES updated.
  Remaining to close the hole: the upscaler's pinned libs (231ab7b4 etc.) with the change, then axi_sram=N.
- 2026-12-25 upscaler: npu-upscale/ladder_npuiso.sh (Jordan's OK, with the scoring run) ALL PASS
  (npu-upscale/compare/ladder-npuiso-20261225-175130): OLD 231ab7b4 vs NEW 0ca1ad78 with ETNA_ML_AXI_SRAM=all: n16
  byte-identical, 17 x 57 columns, 13.01 / 12.03 ms; n32 byte-identical, 36 x 27, 22.58 / 21.83 ms; NEW with 256 KiB
  held: own 764 KiB, 23 x 42, guard intact; npunet_score NEW 43.71 / 37.58 dB (= 231ab7b4 on 12-02), NPU vs CPU worst
  2 over 11,520 frames. npunet_score.sh + test-720p-temporal.sh now use 0ca1ad78 (*.pre-npuiso).
- 2026-12-25 Alta Chat engines: npu-llm/bin/jb_prefill-sram-npuiso (49dde942) and jb_prefill-sram-1b4c3b81-npuiso
  (88a06086), built by npu-llm/build-prefill-sram.sh from the isolation mesa-llm tree (same engine sources). Before
  this they were the last SRAM users through etnaviv's whole-SRAM buffer (ETNA_ML_AXI_SRAM=auto, floor without a
  reservation). research/npu-sram-isolation/llm-logit-check.sh (Jordan's OK) ALL PASS (/home/jordan/Documents/AI_Projects/npu-llm/runs/npuiso-logits-20261225-181401): complete GPL prompt logits
  byte-identical old vs new for 135M (90ee1f51), 1.7B (65973a8d) and 1.7B with JB_KVQ=1 (65973a8d; k6v4 is the CPU
  decode cache, so the prompt path is the same); new engines map only their own reservation (144 / 384 / 512 KiB),
  0 kernel warnings. Alta Chat (chat/engine.py) still launches the old engines: switching is Jordan's call.
- 2026-12-25 Alta Chat switched (Jordan's OK): chat/engine.py launches the two -npuiso engines (engine.py.pre-npuiso).
  Left on etnaviv's whole-SRAM buffer: only old pinned test libraries and old engine binaries kept as records. Last
  step: etnaviv axi_sram=N now and at boot (a root step; those old files then keep their tensors in RAM).
