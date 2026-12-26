# Alta NPU

Getting the NPU in the **Libre Computer AML-A311D-CC "Alta"** (Amlogic A311D) to run TensorFlow Lite models reliably on
a fully open-source stack (the etnaviv kernel driver and Mesa's Teflon delegate), and finding and fixing the hard
lockups that got in the way.

| | |
|---|---|
| **Status** | Working. MobileNet V1 classifies an image on the NPU in **about 8 ms**, against about 39 ms on the CPU, with the same answer as the CPU every time. |
| **The bug** | The board froze solid at a program's first NPU job, in 3 of 15 program starts. |
| **The cause** | Linux switched the NPU's power off whenever it sat idle, and back on with no reset. |
| **The fix** | Keep the NPU powered, as Amlogic's own driver does, and reset it properly on any power-up ([patches/etnaviv-reset-keepon](patches/etnaviv-reset-keepon)). |
| **The evidence** | 0 freezes in 53 program starts plus a 2,000-job soak, against 3 in 15 before (Fisher's exact test, p = 0.009). |
| **Upstream** | An RFC patch for mainline Linux is drafted in [upstream/](upstream/etnaviv-reset-runtime-pm) and not sent yet. |

## Hardware and software

- **Board:** Libre Computer AML-A311D-CC "Alta": Amlogic A311D (4× Cortex-A73 at 2.2 GHz + 2× Cortex-A53 at 1.8 GHz),
  Mali-G52 MP4 GPU, 4 GB LPDDR4.
- **NPU:** VeriSilicon VIPNano-QI, which etnaviv reports as GC8000 revision 0x7120. It sits in its own power
  domain, NNA, and runs at 800 MHz (already its fastest clock source).
- **OS:** Ubuntu 24.04 with Libre Computer's 6.12.73 kernel (`6.12.73-g6b2d05eda916`) and a GNOME desktop. Since
  2026-12-26 the board starts a rebuild of that kernel, `6.12.73-alta-up1`, with the same NPU driver
  ([below](#cpu-clock-manager-and-a-rebuilt-kernel-december-2026)).
- **Inference stack:** etnaviv (kernel) → Mesa's Teflon TensorFlow Lite delegate (Mesa main at `c5423d3e273`,
  26.1.0-devel) → LiteRT (`ai_edge_litert`) in Python.
- **Test job:** quantized MobileNet V1 (224×224) classifying `grace_hopper.bmp`. The right answer is class 653,
  "military uniform".

## What went wrong

Earlier work in April 2026 got models running on the NPU, with a patched etnaviv that includes a clock-gating fix for
this core revision. But the board still hard-froze during NPU work. In November it was worked through methodically,
with a test kit that makes every NPU job crash-safe ([How the work was done](#how-the-work-was-done)).

1. **The freezes had a pattern.** There were three hard freezes ([T2b](incidents/2026-11-07-1405-T2b),
   [T3 run 11](incidents/2026-11-07-1812-T3-11), [WAKE-01](incidents/2026-11-07-2104-WAKE-01)). Each one came at a
   program's first NPU job, with the NPU powered down just before. There were none in about 2,000 jobs sent while
   it was already powered. Nothing ever reached the kernel log, and the board needed a reboot each time (by the
   hardware watchdog, once that was set up).
2. **The NPU really was being power-cycled.** etnaviv suspends the NPU 200 ms after its last job, and the power-domain
   driver then cuts the NNA domain (`pm_genpd_summary` showed `NNA off-0`).
3. **It came back up with no reset.** The NNA domain has no reset of its own, and etnaviv releases the NPU's reset
   line only once, at driver start-up. On the next job it just reprograms a few registers, so the NPU starts from
   whatever state its logic happened to power up in.
4. **Amlogic's own driver never does that.** Its galcore driver
   ([khadas/android_vendor_amlogic_npu](https://github.com/khadas/android_vendor_amlogic_npu)) never turns the NPU's
   power off in normal use. When its reset path does cycle the power, it holds the reset throughout, waits 10 ms after
   power-up, releases it, and waits another 20 ms.

The leading theory for why this hangs the whole chip: this NPU runs its MMU in secure mode, and etnaviv skips
loading the NPU's page tables if the MMU already reads as switched on. After a power-up with no reset, that reading
is down to chance, and a wrong one would send the NPU to garbage memory addresses. It is only a theory: the lockup
itself was never captured. Full analysis: [research/2026-11-07-first-job-freeze.md](research/2026-11-07-first-job-freeze.md).

## The fix

| | Stock etnaviv | Patched: default | Patched: power-down mode |
|---|---|---|---|
| **NPU idle for 200 ms** | Clocks off, power cut | Stays powered | Clocks off, **reset held**, power cut |
| **Next job** | Power on, clocks on, set up registers | Runs straight away | Power on (still in reset), clocks on, wait 10 ms, release the reset, wait 20 ms, **soft reset**, set up registers |
| **Cost** | | Nothing per job | About 33 ms per wake-up, 30 ms of it the reset waits |

The patched module is the April base plus four patches:

- **[patches/base-6.12.73-lc](patches/base-6.12.73-lc)**, from April 2026: the SH_EU clock-gating fix for revision
  0x7120, and a backport of mainline's optional reset support (6bde14ba5f7e).
- **[patches/etnaviv-reset-keepon](patches/etnaviv-reset-keepon)**, the fix:
  - `0001`: mainline c182a2ae1388. Power-register writes are read back, so each one lands before the next step.
  - `0002`: mainline 1006d1f7c03d. After a soft reset, check that every module is idle.
  - `0003`: mainline 4720915ab482. After a soft reset, check that the MMU is off.
  - `0004`: the Alta change. It adds the `keep_powered` option (on by default) and holds the reset across any
    power-down. On power-up it releases the reset with Amlogic's waits and soft-resets the NPU. It also prints a
    boot-log marker (`alta: reset on every power-up, ...`) that proves the right module is loaded.

[root-steps/110](root-steps/110-install-etnaviv-reset-keepon.sh) installs it under `/lib/modules/.../updates/alta/`
and leaves the previous module in place as a fallback. Build record and checksums:
[BUILDINFO.txt](build/etnaviv-6.12.73-g6b2d05eda916-20261107-230436-reset-keepon/BUILDINFO.txt).

## Results

In every test, each classification is checked against a CPU run: same top-1 class, and at least 4 of the top 5
shared. A test also requires no kernel messages, and a clean 5-minute watch afterwards. Every run is in
[RESULTS.md](RESULTS.md), with its log directory under [runs/](runs).

| Test | What it does | Old driver | Patched driver |
|---|---|---|---|
| **T3** | 20 separate program starts | FAIL: froze at run 11 | **PASS 20/20, twice**, plus 13/13 in a run cut short by a power cut |
| **T4** | 2,000 classifications in one program | PASS, 7.62 ms median | **PASS**, 8.02 ms median |
| **T5** | NPU jobs with the GNOME desktop up | not run | **PASS** (the desktop stayed responsive) |
| **WAKE** | 50 classifications, each after ≥ 10 s powered down | FAIL: froze at the first | **PASS 50/50** (power-down mode) |
| **T3, power-down mode** | 20 program starts, each from a powered-down NPU | not run | **PASS 20/20** |

- **The statistics:** the old driver froze in 3 of 15 program starts.
  - Kept powered, the patched driver has 53 clean starts: p = 0.009 (Fisher's exact test, one-sided).
  - In power-down mode, it has 70 clean power-ups: p = 0.005, or p = 0.064 counting only the 21 that were program
    starts.
- **Speed:** about 7-8 ms per classification on the NPU, against 39 ms on the CPU (XNNPACK, 2 threads), so about 5×
  faster. A program's first job also compiles the graph, which takes about 1.2 s.
- **The choice:** keep the NPU powered, as Amlogic does. Power-down mode works but is shelved, and the clock was left
  at 800 MHz. Both decisions, and how to bring power-down mode back, are in
  [research/2026-11-08-npu-power-and-clock-options.md](research/2026-11-08-npu-power-and-clock-options.md).

## AXI SRAM: each NPU program limited to its own share (December 2026)

The A311D's NPU has 1 MiB of on-chip SRAM (the AXI SRAM) that Teflon never used. Since November it holds NPU tensors
(etnaviv [patches/etnaviv-axi-sram](patches/etnaviv-axi-sram) plus Teflon changes). A small allocator built into the
kernel, `alta_sram` ([research/axi-sram-cpu](research/axi-sram-cpu)), shares the SRAM out. The NPU gets a guaranteed
512 KiB, and the CPU and the Mali GPU can use the rest through `/dev/alta-sram`. A kernel read cache keeps copies of
Jordan's files there, and Alta Chat keeps its read-out buffers there.

**The hole.** etnaviv's SRAM buffer always covered the whole 1 MiB. Teflon reserved its share first and kept its
tensors inside it, but nothing enforced that: the language model's Teflon build didn't reserve at all. Any program
that could open the NPU device could have the NPU read or overwrite the CPU and GPU share. Today that share holds
cached file data and Alta Chat's buffers. With page tables or code in the SRAM (an idea being explored), it would be
a way to take over the board.

**The fix** (2026-12-24 and 25, [research/npu-sram-isolation](research/npu-sram-isolation)):

- **The allocator (`alta_sram` v5):** a program that holds an NPU reservation can export exactly that range as a
  dma-buf. The range stays the NPU's while the dma-buf exists. Freed SRAM is zeroed before anyone else can get it,
  NPU space included, so one program's data never reaches the next. v5.1 also clears the whole SRAM at boot, because
  the SRAM keeps its contents across a reboot: the first v5 boot found 515,653 leftover bytes. Root steps
  [314](root-steps/314-alta-sram-v5-npu-isolation.sh) and [317](root-steps/317-alta-sram-v5-1-clear-at-start.sh)
  install the kernels.
- **Teflon:** it reserves, places its tensors, trims the reservation, exports it, and hands that buffer to etnaviv
  through the normal dma-buf import. The NPU's MMU then maps only the program's own share. etnaviv itself needed no
  change. The Mesa patches for the three Teflon trees are in the folder above.

**Tested:**

- **QEMU:** the allocator tests caught a real bug in the first v5 (freed ranges weren't zeroed) before it reached
  the board.
- **NPU ladder:** each program mapped only its own reservation and matched the CPU's results. A pattern held in the
  rest of the pool stayed intact. No kernel warnings.
- **No cost:** an interleaved timing run gave MobileNet V1 8.05 ms before and 8.10 ms after, inside the run-to-run
  spread.
- **Same results:** the game upscaler's output stayed byte-identical, and so did Alta Chat's prompt logits for all
  three model setups (135M, 1.7B, and 1.7B with the compressed cache).

The kit and upscaler libraries and Alta Chat's engines all use the isolated builds now. **Closed on 2026-12-26:**
etnaviv used to offer its old whole-SRAM buffer (`axi_sram=Y`) to old pinned builds that asked for it. Root step
[319](root-steps/319-npu-legacy-sram-path-off.sh) turns that off now and at every boot (`axi_sram=N`), so those old
builds keep their tensors in RAM.

## Pictures in Alta Chat (December 2026)

Alta Chat ([chat/](chat)) is a chat window on the board for a small language model (SmolLM2) whose prompts run on the
NPU. Since 2026-12-25 it takes pictures too ([chat/vision.py](chat/vision.py)). An image classifier names the
picture's main subject, and its top 3 guesses become the source the language model answers from. It labels the main
subject from ImageNet's 1,000 categories only: it can't read text, count things or describe a whole scene. Full notes:
[vision/VISION.md](vision/VISION.md).

**The model.** MobileNet-V5 (2025) is far too big for this NPU, so the classifier is **MobileNetV4 Conv-Medium**
(2024, 9.7M parameters, convolutions only). etnaviv runs a convolution on the NPU only if its weights use one scale
per tensor, and that alone cost MobileNetV4 12 points of accuracy. Cross-layer equalisation (Nagel et al., 2019) won
almost all of it back. [vision/pc/mnv4.py](vision/pc/mnv4.py) does the conversion. Accuracy on ImageNetV2's 9,500
pictures that weren't used for calibration:

| Model | Top-1 | Top-5 | On the NPU |
|---|---|---|---|
| MobileNetV4-M, float | 69.3% | 88.8% | no |
| MobileNetV4-M, int8, one scale per channel | 67.3% | 87.5% | no (falls back to the CPU) |
| MobileNetV4-M, int8, one scale per tensor | 57.0% | 79.3% | yes |
| **MobileNetV4-M, one scale per tensor + equalised (the one used)** | **65.6%** | **86.6%** | yes, 102 of 103 layers |
| MobileNet V1 (the test kit's model) | 57.7% | 78.8% | yes |

**A Mesa bug, found and fixed.** MobileNetV4's first NPU runs gave wrong answers. One NPU job with each layer
submitted separately and its output dumped ([vision/layer-probe.sh](vision/layer-probe.sh),
[vision/layer_probe.py](vision/layer_probe.py)) showed 95 of 98 layers matching the CPU. The 3 wrong ones were all
5×5 depthwise convolutions on 16-pixel-wide tiles. There, etnaviv's V7 code planned a 4-way interleave
(`calc_interleave_mode()`), packing more kernels into each core than its accumulation buffer holds. A one-line change
([vision/v7-interleave-fix.diff](vision/v7-interleave-fix.diff)) fixed it, and it is now patch 13 of the Mesa
series in [upstream/etnaviv-ml-fixes](upstream/etnaviv-ml-fixes). Networks built from 3×3 convolutions, like MobileNet
V1, never reach that case. On 1,000 pictures (one per class) on the board, no hangs and no kernel messages:

| | Top-1 | Top-5 | Per picture |
|---|---|---|---|
| MobileNetV4, CPU (XNNPACK, 4 threads on the A73 cores) | 66.3% | 86.7% | 30.1 ms |
| **MobileNetV4, NPU, with the fix** | **67.2%** | **87.0%** | **18.7 ms** |
| MobileNet V1, CPU (same; the 39 ms above used 2 threads) | 59.4% | | 20.6 ms |
| MobileNet V1, NPU | 58.8% | | 7.65 ms |

**Pictures still run on the CPU.** The NPU is 1.6× faster per picture, but a single look through the guarded NPU
path took 26 s: the test kit's waits before and after the job, and about 8 s compiling the model in a fresh process.
On the CPU the whole look takes 0.64 s. Alta Chat's language model also holds the NPU for its whole session. So
`auto` uses the NPU only for models proven there (MobileNet V1), and MobileNetV4 runs on the CPU. The fix's real value
is upstream.

## CPU clock manager and a rebuilt kernel (December 2026)

The board's small, regular jobs, like the four tray indicators, wake up on a slow CPU clock. The schedutil governor
raises the clock only after it sees the load, and on this SoC a clock change costs about 1 ms of spinning in the clock
driver. A short wake-up on a 250 ms timer took 8.3 ms on an A73 at the clock the governor left it, and about half that
at the top clock. Putting the code in the AXI SRAM, an earlier idea, saved only 1-5%.

**The clock manager** ([research/clock-manager](research/clock-manager), `clockmgr.c`):

- It watches chosen programs through perf context-switch events, which needs no root for one's own processes.
- It learns each program's rhythm. It raises the minimum clock of the cluster the program runs on 2 ms before the
  next predicted wake-up, or at the wake-up when it can't predict. When the wake-up ends (30 ms at most) it drops
  the minimum again.
- Root steps [318](root-steps/318-cpu-min-clock-for-jordan.sh) and [320](root-steps/320-cpu-min-clock-every-boot.sh)
  let the user write the two minimum-clock files at every boot. Nothing else needs root.

Trial on 2026-12-25 (median time per wake-up):

| target | clock left to the governor | with the manager |
|---|---|---|
| wake test, 250 ms timer, on an A73 | 8.33 ms | 4.26 ms (1.96× faster) |
| wake test, 250 ms timer, on an A53 | 14.42 ms | 8.74 ms (1.65×) |
| `npu_status.py` (1 s timer) | 5.7 / 4.7 ms | 3.0 / 2.9 ms (~1.8×) |
| `sram_status.py` | 46.1 / 46.0 ms | 30.9 / 31.8 ms (~1.47×) |

Predictions hit 169 of 173 wake-ups on the A73 and 145 of 153 on the A53. The A73 cluster spent about 4% more of its
time at the top clock. Since 2026-12-26 the manager runs as the user service `alta-clockmgr` on the four tray scripts.
The board has no power sensor, so there is no energy figure yet.

**Where a clock change's millisecond goes** ([clkcost](research/clock-manager/clkcost)): one change costs 1.51 ms
on the A73s and 0.86 ms on the A53s. The governor makes about 100 changes a second on each cluster, so that is about
9% of one core per cluster, all the time. Much of it is fixed 100 µs waits in the clock driver.

**The rebuilt kernel, `6.12.73-alta-up1`.** It is the same Libre Computer 6.12.73 with the same patched etnaviv, now
built in the kernel tree. It adds:

- uclamp, per-task clock hints;
- `g12a.cpu_clk_settle_us`, which makes the clock driver's 100 µs waits adjustable;
- its own device tree, with counting-only CPU performance counters and an estimated energy model.

Root step [321](root-steps/321-full-upgrade-kernel-trial.sh) installed it beside the old kernel for a single trial
start. It passed all 23 checks, and step [323](root-steps/323-up1-default-kernel.sh) made it the default. A timer
re-arms it 3 minutes after each good start: the file cache is working, the kernel log has no oops and the desktop is
up. A start that hangs falls back to the old kernel on the next power-on. The build script, the settle patch
([clk-g12a-settle.patch](kernel/kernel-v3-upgrade/clk-g12a-settle.patch)) and the other patches it applies are in
[kernel/](kernel).

**Comparisons on the new kernel** ([ab-up1](research/clock-manager/ab-up1)):

| change | result | decision |
|---|---|---|
| clock settle wait 100 → 20 µs | A clock change takes 1.54 → 1.07 ms (A73) and 0.82 → 0.40 ms (A53). In a 10-minute and a one-hour soak, all six cores computed checked results while the clock changed under them: about 560,000 clock changes and 12.7 million checked results, 0 wrong, 0 kernel errors, and the FPGA hang recorder saw nothing | default since root step [324](root-steps/324-up1-settle-20-at-boot.sh) |
| clock settle wait 5 µs | 1.00 / 0.32 ms: little more than 20 µs | not used |
| energy-aware scheduling on | Estimated desktop power 141 → 110 mW, but light work moves to the A53s and wake-ups get up to 3× slower (wake test 7.6 → 23.3 ms) | stays off |
| uclamp.min 1024 on a program | Wake test 7.9 → 4.6 ms on its own, 3.9 ms with the manager. The manager's new `--uclamp-min` option removes the wake test's 8-9 ms slow tail (wake-ups that land on an A53), but makes less than 1% difference to the tray scripts | on in the clock manager service since 2026-12-26 |

The power figures are estimates from the energy model. An inline USB-C power meter would give real watts.

## How the work was done

A board with 4 GB of RAM and a habit of locking up calls for care, so all of this followed a rulebook,
[ALTA_NPU_HANDOFF.md](ALTA_NPU_HANDOFF.md) (rules R1-R12, test protocol T0-T5):

- **One guarded NPU job at a time.** Every NPU job runs through [scripts/npu-run](scripts/npu-run): a global lock, a
  hard deadline and a kernel-log check afterwards. Any error sets a STOP latch that refuses further NPU work until
  a person has looked.
- **Evidence that survives a freeze.** [scripts/npu-attempt](scripts/npu-attempt) logs a STARTING line to
  [PROGRESS.md](PROGRESS.md) and forces it to disk. It also keeps a live copy of the kernel log
  ([kmsg-catch](scripts/kmsg-catch)) and samples the NPU every second ([npu-observe](scripts/npu-observe)).
- **Long tests run detached**, as systemd user units ([npu-detached](scripts/npu-detached)), so they can't die with the
  terminal session that started them.
- **A hardware watchdog** ([root step 090](root-steps/090-hardware-watchdog.sh)) reboots the board about a minute
  after a total freeze.
- **No direct root changes.** Each one is a script in [root-steps/](root-steps), saying what it does, why, and how to
  verify and revert it. Jordan reviewed each one and ran it with sudo.
- **Guard rails for the AI assistant.** It may not reboot, load or unload modules, or replay udev events. A hook,
  [.claude/hooks/alta-guard.sh](.claude/hooks/alta-guard.sh), blocks the worst of these.
- **Everything is written down.** System changes go in [CHANGELOG.md](CHANGELOG.md), tests in
  [RESULTS.md](RESULTS.md), and every step in [PROGRESS.md](PROGRESS.md). Freezes get their own notes in
  [incidents/](incidents).

## Repository layout

| Path | What it is |
|---|---|
| [ALTA_NPU_HANDOFF.md](ALTA_NPU_HANDOFF.md) | The rulebook: rules, procedures, test protocol, and the original kit in Appendix A |
| [Alta-NPU-findings-summary.md](Alta-NPU-findings-summary.md) | The short version of the handoff |
| [research/](research) | Root-cause analysis; power and clock options |
| [patches/](patches) | Kernel patches (base and fix), plus a one-line Mesa change ([patches/mesa](patches/mesa)) |
| [upstream/](upstream) | The RFC patch for mainline Linux ([etnaviv-reset-runtime-pm](upstream/etnaviv-reset-runtime-pm)) and the Mesa etnaviv ML series ([etnaviv-ml-fixes](upstream/etnaviv-ml-fixes)), and how to send them |
| [scripts/](scripts) | The test kit: npu-run, npu-attempt, the T3/T4/WAKE test drivers, audit, out-of-tree build, progress log |
| [root-steps/](root-steps) | Every root change, as a reviewed script |
| [system/](system) | Config files the root steps install (udev rule, modprobe options, watchdog, service) |
| [runs/](runs), [results/](results) | Per-job records (command, output, kernel log, step markers, samples) and JSON results |
| [incidents/](incidents) | The five incidents, with notes and captures |
| [build/](build) | The record of the installed build, and its combined diff |
| [indicator/](indicator) | `npu_status.py`: a GNOME top-bar indicator and terminal view of what the NPU is doing; `npu_control.py`: the NPU job-queue window (limit, priority by name, what to do after a hang); `gpu_status.py`: the same kind of indicator for the Mali GPU |
| [demo/](demo) | `classify.py`: the first standalone NPU demo |
| [research/axi-sram-cpu](research/axi-sram-cpu), [research/npu-sram-isolation](research/npu-sram-isolation) | The AXI SRAM allocator (`alta_sram`, `/dev/alta-sram`) and the fix that limits each NPU program to its own share: design, Mesa patches, ladders and timing runs |
| [kernel/](kernel) | The board's kernel builds: 6.12.73-alta-up1 (build scripts, the clock settle patch, device tree, config) and the AXI SRAM file cache and NPU-isolation patches it applies |
| [research/clock-manager](research/clock-manager) | The CPU clock manager (`clockmgr.c`) and its service, the clock-change cost study ([clkcost](research/clock-manager/clkcost)), and the comparisons and soaks on the rebuilt kernel ([ab-up1](research/clock-manager/ab-up1)) |
| [vision/](vision), [chat/vision.py](chat/vision.py) | Pictures in Alta Chat: the classifier worker, the PC conversion of MobileNetV4 ([vision/pc](vision/pc)), the NPU test ladder, the layer-by-layer probe and the interleave fix ([vision/VISION.md](vision/VISION.md)) |
| [fpga/](fpga) | The Tang Nano 20K FPGA beside the board, over USB: `fpgarec.py`, the hang recorder's daemon (heartbeat and telemetry into a ring on the FPGA's TF card, which survives a board freeze); the stage-1 hang predictor that runs on the FPGA ([fpga/nn](fpga/nn)); a branch-predictor study for its RISC-V core ([fpga/bpred](fpga/bpred)); `fpgafs.py`, the FPGA as a folder in Files plus a 64 GB file store on its TF card. Set up by root steps [311](root-steps/311-tang-nano-20k-udev.sh), [312](root-steps/312-fpga-recorder-at-boot.sh) and [315](root-steps/315-fuse-user-allow-other.sh) |
| [CLAUDE.md](CLAUDE.md), [.claude/](.claude) | Claude Code's project instructions, permissions and guard hook |
| [PROGRESS.md](PROGRESS.md), [RESULTS.md](RESULTS.md), [CHANGELOG.md](CHANGELOG.md), [templates/](templates) | The records |

## Using it on your own Alta

The kit was written for one board: Libre Computer's `6.12.73-g6b2d05eda916` kernel, with a few paths under
`/home/jordan` (`.alta-env`, `scripts/npu-detached`, `scripts/npu-t3-detached`). Read the rulebook and each script
before running it. The root steps change the system.

1. **Kernel module.** Take Libre Computer's kernel source at `6b2d05eda916`
   ([libretech-linux](https://github.com/libre-computer-project/libretech-linux)) and apply
   `patches/base-6.12.73-lc`. Then build etnaviv out of tree with the fix:
   `scripts/build-etnaviv-oot.sh <source tree> patches/etnaviv-reset-keepon/*.patch`. This needs GCC 14, to match
   the kernel, and builds at `-j2`. The script installs nothing.
   - **Install** with `sudo bash root-steps/060-install-etnaviv-oot.sh build/<build dir>`, then reboot.
     [root-steps/110](root-steps/110-install-etnaviv-reset-keepon.sh) is the same install, pinned to this board's
     build and checksum.
   - **Check** that the boot log says `alta: reset on every power-up, kept powered (keep_powered=1)`.
2. **Teflon.** Build Mesa with etnaviv and Teflon as in
   [Mesa's Teflon docs](https://docs.mesa3d.org/teflon.html), and don't install it over the system Mesa. Point
   `TEFLON` in `.alta-env` at `build/src/gallium/targets/teflon/libteflon.so`.
3. **Python.** Make a venv with `ai_edge_litert`, `numpy` and `pillow`, and point `PY` in `.alta-env` at it.
4. **Test assets** in `models/` (not included; see the table below).
5. **First NPU run:**
   ```bash
   . ./.alta-env && scripts/npu-run -t 120 -n T2 -- "$PY" scripts/npu-classify.py \
       -m models/mobilenet_v1_mesa.tflite -i "$I" -l "$L" -e "$TEFLON" -n 5
   ```
   After that come the test drivers: `scripts/npu-t3` (20 program starts), `scripts/npu-t4` (soak) and
   `scripts/npu-wake` (wake-ups).

| Test asset | sha256 | Where from |
|---|---|---|
| `models/mobilenet_v1_mesa.tflite` | `1ce11b7e1895e31bf14ba33f57845d16e169277058eaa85c99edecaea418666a` | The MobileNet V1 Jordan used with Mesa's `classification.py` in April; where it was downloaded from wasn't recorded. Every test from T1b on uses it. The TensorFlow archive linked from Mesa's docs contains a different build (`ecc3a67c47c5…`), untested here. |
| `models/mobilenet_v1_1.0_224_quant.tflite` | `2d0ebfa2e75ae93c709e9ecc27570c9c0e49b7780733a840f82589fc1272fc3d` | [google-coral/test_data](https://github.com/google-coral/test_data). With this Teflon build it MMU-faults the NPU ([incident T2](incidents/2026-11-07-1201-T2)), so don't use it. |
| `models/grace_hopper.bmp` | `c43444bf3b1b1e3080551ca194bd231da4b67f20fc91454502915a6b806b614f` | google-coral/test_data |
| `models/imagenet_labels.txt` | `b8aaeb5630c62626a7d124a05c0e14230a7ffdd2136a31d0190a4fb71c1d82f1` | google-coral/test_data |

## Upstream

- **The fix:** [upstream/etnaviv-reset-runtime-pm](upstream/etnaviv-reset-runtime-pm) is an RFC patch,
  "drm/etnaviv: keep the core in reset across runtime power-down", against v7.4-rc1. Mainline has the same gap on
  every A311D board. It is drafted but not sent: I will review it, sign it off and send it soon.
- **Already in mainline:** patches 0001-0003 and the optional reset support.
- **Not submitted:** the SH_EU clock-gating fix for revision 0x7120.
- **Mesa:** [upstream/etnaviv-ml-fixes](upstream/etnaviv-ml-fixes) is a series of 13 fixes for etnaviv's ML code on
  this NPU (int8, additions, layouts, tiling and faster read-back). Patch 13 is the interleave fix from the picture
  work. On the NPU, Mesa's `test_teflon` suite gives 1,499 passed and 38 failed with all 13, and no hangs. The four
  failures that weren't there in November happen with 12 patches too (details in the series README). It is not sent
  yet: Mesa wants commit messages in the sender's own words, so they will be rewritten first.

## What's not in this repo

- **`models/`:** third-party files. The sources and checksums are in the table above.
- **The kernel images:** the build scripts and patches are in [kernel/](kernel), but the built images and modules
  are not. The root steps that installed them (314, 317, 321) record their checksums.
- **The picture models and test pictures:** the converted MobileNetV4 (`vision/pc/mnv4.py` rebuilds it from timm's
  `mobilenetv4_conv_medium.e500_r256_in1k` weights) and the ImageNetV2 pictures (1.2 GB).
- **`audit/`:** full machine inventories from `scripts/alta-audit.sh`.
- **Whole-boot logs:** kernel logs and journals from the incidents. Each incident keeps its notes, summaries and
  per-job captures.
- **Large or generated files:** tray-indicator recordings (`*indicator-watch.txt`), build outputs (`etnaviv.ko`,
  object files) and the copied kernel sources.
- **The Mesa checkout** (Mesa main at `c5423d3e273`, plus the one-line change in [patches/mesa](patches/mesa)) and the
  Python venv.
- **Copies, not originals:** the files in `indicator/` and `demo/classify.py` are copies. The copies that actually
  run live in `~/Documents/AI_Projects`.

## Credits

- **etnaviv:** Lucas Stach, Christian Gmeiner, Russell King and the other etnaviv developers. Tomeu Vizoso brought up
  this NPU in etnaviv and wrote Teflon. Philippe Lecointre wrote the optional reset support, and Randolph Sapp the
  power-register fix.
- **Amlogic's galcore driver** was the reference for the reset sequence.
- **This work:** Jordan ([Turbo-LAG-GUY](https://github.com/Turbo-LAG-GUY)) with Claude Code (Anthropic's Claude Opus
  5.5) running on the board. Code was generated with AI for certain documents, including the analysis, the patches,
  the scripts and the notes, and the test ran. I still approved every NPU test, ran every root step
  and made the calls and wrote the frame of code/project and conducted most of the research.

## License

This repository is under the MIT license ([LICENSE](LICENSE)), with these exceptions:

- The kernel patches (`patches/base-6.12.73-lc`, `patches/etnaviv-reset-keepon`, `patches/etnaviv-axi-sram`,
  `upstream/`, and the `ALTA-etnaviv_gpu.diff` build records under `build/`) modify the Linux kernel and are
  GPL-2.0, like the code they change.
- The Mesa patches (`patches/mesa/`, `research/port/*.diff`) change Mesa, which is itself MIT-licensed. The copies of
  Mesa source files in `research/port/base-step6c/` and the Collabora branch diffs (`research/port/branch-*.diff`)
  keep their original authors' copyright under Mesa's MIT license.
