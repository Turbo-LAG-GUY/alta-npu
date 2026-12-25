# Branch prediction for the Tang Nano 20K's VexRiscv: trace study (2026-12-24)

Question (Jordan's idea, item 2 of the shared FPGA work): would a perceptron or TAGE branch predictor in the
recorder's VexRiscv pay off? This study answers it offline, from branch traces of the real firmware binaries.
No board time was used and nothing was flashed.

## Method

- `rvtrace.c`: an RV32IM emulator, plus the nncfu v1 custom-0 ops. It runs the real `recorder.elf` (FPGA
  session, v4 / TP01) and fakes the parts of the SoC the firmware touches:
  - the UART;
  - the timer0 uptime counter (the virtual clock jumps by each record's real spacing);
  - an SD card that never answers, so the firmware runs without a card.

  It feeds lines the way the daemon does (stop-and-wait) and logs every control transfer made while a line is
  being handled. Boot is not traced. `--bench` runs `nncfu/fw/bench.elf` from `_start`.
- Validation:
  - The emulated firmware answers all 3,398 `nn/testvec-v1.vec` vectors exactly, and all 4,000 records with
    OK.
  - The emulated bench gets the right checksum for every kernel.
- `mkfeeds.py`: builds the input feeds:
  - `records`: 4,000 real R records from the ring dump, with a `!status` every 10;
  - `eval`: the test vectors, sent the way `fpgarec.py nn check` sends them;
  - `read`: the ring read back in 4 KiB `!read` chunks.
- `bpsim.c`: the predictors, priced in VexRiscv pipeline cycles. The costs come from VexRiscv's
  Fetcher.scala / BranchPlugin.scala and GenCoreDefault (the "standard" core: `prediction = STATIC`,
  `earlyBranch = false`, cached I-bus with `twoCycleCache`):
  - **dp = 2**: a taken B or JAL that decode predicts. Every taken branch pays this, even when predicted
    right.
  - **mp = 4**: a wrong prediction or any jalr, both resolved in the memory stage. It is 3 with earlyBranch
    (the full+cfu core).
  - **btb = 1**: a correct taken prediction from a BTB hit in fetch.

  The board's int8 software loop agrees with dp = 2: 7 instructions per MAC take 12.1 cycles per MAC on the
  board, which is 7 + 2 (taken back-edge) + ~3 (load-use and mul→add stalls).
- `prof.py`: instructions per function, from rvtrace's `PROFILE=` dump.
- bpsim counts branch cycles only. Three other kinds of stall are not modelled:
  - load-use;
  - mul→use;
  - CFU after a load or store: per the FPGA session, CfuPlugin holds a CFU op out of execute while a
    HAS_SIDE_EFFECT instruction is in memory or writeback, and every load and store sets that flag. So
    `lw, lw, cfu` costs about 2 extra cycles per op, which is why the v2 kernels load a whole block first.

Run (the traces are big, so keep them out of the repo):

```
gcc -O2 -o rvtrace rvtrace.c && gcc -O2 -o bpsim bpsim.c
python3 mkfeeds.py records RING.txt 4000 rec.feed
./rvtrace recorder.elf rec.feed rec.tr rec.tx            # prints traced_insn
./bpsim rec.tr <traced_insn> --syms recorder.nm --top static
```

## Results

Branch cycles lost per instruction, and the upper-bound speedup if everything else ran at 1 instruction per
cycle. Real gains are smaller, because loads, mul and cache misses add their own stalls.

| configuration | record handling (79.5 M insns) | nn eval (55.4 M) | dot-product kernels (1.6 M) |
|---|---|---|---|
| **static (today)**: 19.4% / 16.2% / 0.25% cond mispredicts | 0.411 | 0.387 | 0.207 |
| vex `dynamic` (2-bit × 1024, decode) | 0.341 (1.05x) | 0.340 (1.04x) | 0.207 (1.00x) |
| **vex `dynamic_target` (BTB 1024, fetch)**: no new code, regenerate the core | **0.202 (1.17x)** | **0.216 (1.14x)** | **0.104 (1.09x)** |
| vex `dynamic_target`, 256 lines | 0.209 (1.17x) | 0.229 (1.13x) | 0.104 (1.09x) |
| gshare 4K h12 (decode) | 0.322 (1.07x) | 0.310 (1.06x) | 0.207 |
| perceptron 64 × h16 (decode) | 0.320 (1.07x) | 0.314 (1.06x) | 0.207 |
| TAGE 4×256, L = 4/8/16/32 (decode) | 0.305 (1.08x) | 0.292 (1.07x) | 0.207 |
| perceptron 64 × h16 + BTB 256 + RAS 8 (fetch) | 0.165 (1.21x) | 0.172 (1.18x) | 0.104 (1.09x) |
| TAGE + BTB 256 + RAS 8 (fetch) | 0.148 (1.23x) | 0.148 (1.21x) | 0.104 (1.09x) |
| perfect direction, decode / + BTB | 0.271 / 0.135 | 0.268 / 0.134 | 0.206 / 0.103 |

Conditional mispredict rates on record handling:
- static 19.4%;
- vex dynamic 7.0%;
- gshare 4.4%;
- perceptron 3.9% (2.6% at 128 × h32);
- TAGE 1.2%.

The TAGE perceptron idea works: TAGE predicts 16x better than today's rule. But accuracy is not where this
core loses its cycles.

### What the numbers say

1. **Taken-branch bubbles cost more than mispredicts.** On the STATIC core every taken branch costs 2 cycles,
   and every jalr (each function return) costs 4. Even a perfect direction predictor in decode removes only
   about a third of the loss. A BTB in fetch is what removes the bubbles.
2. **The cheap win is VexRiscv's own `--prediction dynamic_target`.** It needs no new RTL and halves the branch
   cycles on all three workloads. Cost:
   - about 3 BSRAM at 1,024 lines, or about 2 at 256 lines, which does almost as well;
   - BSRAM is the recorder's tight resource (38/46 used).
3. **A perceptron or TAGE on top of the BTB, plus a small return stack, adds about 4–6% more.** This is a
   custom BranchPlugin/Fetcher job.
   - TAGE: about 5 BSRAM, too many next to the BTB on this chip.
   - Perceptron (64 × 17 int8 weights): fits in LUT-RAM. The 17-input sum needs to be split across the fetch
     stages at 60 MHz.

   Much of the gain is the return stack: Vex's BTB mispredicts 38–77% of jalr, because one return has many
   call sites.
4. **The recorder doesn't need any of it.** It runs about 18,000 instructions per record, one record a
   second, at 60 MHz: the CPU is about 0.03% busy. A faster CPU only matters if the soft CPU gets real work
   (side-processor jobs, CFU kernels).
5. **Software fixes are cheaper than any of the hardware:**
   - **Loops:** unrolling a kernel loop removes most taken-branch bubbles and loop overhead. That beats any
     predictor on the dot-product kernels, where all branches are loop back-edges that STATIC already gets
     right.
   - **Copies:** the recorder spends 29% of its instructions in memcpy, memmove and strlen:
     - LiteX libbase's memcpy is a byte loop;
     - `t_printable` calls `t_bytes` → memcpy once per character, and every return costs 4 cycles.

     A word-copy memcpy and an inlined single-byte append would cut instructions per record by about a third.
     Not worth a flash on its own; fold it into the next firmware update.

Top functions by lost cycles on record handling (static): memcpy, tp_step, t_printable, strlen, main
(handle_line), memmove, store_at. Run `bpsim ... --syms recorder.nm --top <config>` for the full list.

## Next, if wanted

- (b) **Hardware data point:** regenerate VexRiscv with `--prediction dynamic_target`. A 256-line BTB needs
  a one-line `historyRamSizeLog2` change in GenCoreDefault. Then build and time it from SRAM:
  - check BSRAM and timing;
  - compare the bench's sw8 cycles per MAC: model 12.1 → ~11.1.

  sbt is not installed on the Alta, and a JVM on 3.7 GB of RAM is slow. The x86 PC (31 GB) is the better
  place to run sbt and copy back the `.v`.

  **Done 2026-12-24 (Jordan OK'd sbt on the PC):** on the x86 PC, Temurin JDK 11.0.33.1 and sbt 1.9.7 sit
  user-local in `~/tools` (`. ~/tools/vex-env.sh`; no sudo, nothing system-wide). The build directory is
  `~/tools/vexbuild`: LiteX's pythondata-cpu-vexriscv `verilog/` (build.sbt: SpinalHDL 1.9.4, Scala 2.11.12)
  plus `ext/VexRiscv` cloned at the pinned submodule commit b6118e5c. First run about 30 s:

      sbt -batch compile "runMain vexriscv.GenCoreDefault" \
          "runMain vexriscv.GenCoreDefault --prediction dynamic_target --outputFile VexRiscv_DT"

  Control: the regenerated stock `VexRiscv.v` (the recorder's "standard" core) matches the shipped file except
  for the one `// Git hash` comment line, so the toolchain reproduces the recorder's CPU exactly.
  `VexRiscv_DT.v` adds the fetch-stage BTB: `IBusCachedPlugin_predictor_history`, 1024 x 54 bits, marked
  `ram_style = "block"`. Next step (FPGA session: gateware): build the recorder SoC with it, check BSRAM and
  timing, load it to SRAM, and time the bench.
- (c) A custom perceptron + RAS, only if the soft CPU gets compute-heavy work.

## Firmware v5 (2026-12-24): the copy fix, measured

Firmware v5 has inline word copies and one-byte appends in place of libbase's byte-loop memcpy/memmove/strlen on
the per-record path. It was measured with the same feeds:
- replies, ring text (stamps aside) and all 3,398 test-vector results are identical to v4;
- the eval replies are byte-identical.

| workload | v4 instructions | v5 instructions | change |
|---|---|---|---|
| 4,000 records + 400 status | 79.46 M (18,058 per line) | 60.36 M (13,718 per line) | −24% |
| nn eval, 3,398 vectors | 55.38 M | 48.46 M | −12.5% |
| ring read, 58 × 4 KiB | 5.15 M | 5.12 M | −1% |

Estimated cycles per line, instructions plus static-rule branch losses: 25.5 k → 18.9 k (−26%). Branch losses
per instruction went from 0.411 to 0.375, because fewer calls and returns are made.

Remaining per line on v5:
- main (handle_line, copies inlined): 5.3 k
- tp_step: 4.1 k
- store_at: 1.2 k
- save_state: 0.9 k
- strlen: 0.7 k (t_str / reply)

## Board test of `dynamic_target` (2026-12-24, Jordan: "go ahead and test the branch predictor core on the FPGA")

The FPGA session built the recorder's serial-boot SoC twice: the stock "standard" core, then `VexRiscv_DT.v`,
with nothing else changed. DT synthesis used 41 of 46 BSRAM (stock 38). Both run from SRAM, with no flash.
Benchmark: `FPGAs/bpred-hw/fw/bench_bp.elf` (sha256 73bd8006...), one binary for both cores, timed with the
60 MHz uptime counter. Sections:
- eval: the 3,399-line `!nn eval` feed through the recorder's own `handle_line`, with replies CRC-checked;
- sw8, sw4, sww4a8: the plain-C dot products, 8 x 1,024;
- crc32: 8 x 7,264 bytes.

The first build was wrong. GCC's IPA found the noinline dot products pure and turned each 8-call timed loop
into one call times 8 (`slli 3`). The emulator showed it as 0.75 instructions per MAC, and the fix is
`noipa` plus a barrier.

Blind predictions, posted before the board run. rvtrace gained `MARKS=` (instructions, trace records and
stalls at every timer latch), so each timed window gets its own numbers. bpsim gained `--win A-B`: every
record trains the predictor, but only the window is priced. rvtrace also gained an operand-wait model of the
stock core: decode-stage reads; ALU results bypass from E, shifts from M, loads and mul from W only; div ~33.

| section (per unit) | insns | stalls | branch static | branch DT | **stock** | **DT** | **saving** | speedup |
|---|---|---|---|---|---|---|---|---|
| eval (line) | 13,706 | 3,943 | 5,236 | 2,892 | 22,884 | 20,540 | 2,344 | 1.114x |
| sw8 (MAC) | 7.01 | 2.00 | 2.01 | 1.01 | 11.03 | 10.02 | 1.00 | 1.100x |
| sw4 (MAC) | 8.01 | 1.50 | 1.01 | 0.50 | 10.52 | 10.02 | 0.50 | 1.050x |
| sww4a8 (MAC) | 7.01 | 1.50 | 1.01 | 0.51 | 9.52 | 9.02 | 0.51 | 1.056x |
| crc32 (byte) | 10.00 | 3.00 | 2.00 | 1.00 | 15.00 | 14.00 | 1.00 | 1.071x |

How to read the table:
- The saving column is the real test, because cache misses cancel between the two cores. Absolute eval is a
  lower bound: cache misses to SDRAM aren't modelled.
- If a correctly BTB-predicted taken branch costs 0 cycles instead of 1, the savings double: eval 4,235,
  sw8 2.01, sw4 1.00, sww4a8 1.00, crc32 2.00.

Board results, 20:37 (FPGA session; log `FPGAs/bpred-hw/board-run-1.log`). DT build: 70.20 MHz post-route
(stock serial-boot 60.20, with seed luck included), LUT4 10,162 (stock 10,100), DFF 5,744 (5,606), BSRAM 41/46
(38). All checks were ok on both cores.

| section (per unit) | board stock | board DT | **board saving** | predicted saving | board speedup |
|---|---|---|---|---|---|
| eval (line) | 42,080.00 | 40,812.22 | **1,267.78** | 2,344 | 1.031x |
| sw8 (MAC) | 10.03 | 9.03 | **1.00** | 1.00 | 1.111x |
| sw4 (MAC) | 10.03 | 9.53 | **0.50** | 0.50 | 1.052x |
| sww4a8 (MAC) | 9.03 | 8.53 | **0.50** | 0.51 | 1.059x |
| crc32 (byte) | 17.26 | 16.26 | **1.00** | 1.00 | 1.062x |

What the board showed:
1. **The branch model is exact on the kernels.** All four savings match to 0.01, and a correctly
   BTB-predicted taken branch costs 1 cycle (not 0).
2. **The stall model was one cycle too pessimistic on mul.** A mul result is ready for the next instruction
   after one wait, not two. With that fixed (rvtrace `hazard()`), absolute stock matches the board:
   - sw8 10.02 vs 10.03, sw4 10.02 vs 10.03, sww4a8 9.02 vs 9.03;
   - crc32 15.00 vs 17.26. The 2.26 cycles per byte left over are D-cache refills: 227 lines per pass of a
     7,264-byte buffer, about 72 cycles per 32-byte line.
3. **eval is cache-bound.** The model accounts for 22,873 cycles of the board's 42,080 per line; the other
   19,207 are I- and D-cache refills not modelled yet. The DT saving there is 54% of the prediction
   (1,268 vs 2,344). Likely reason: wrong-path fetches. A DT mispredict fetches at the predicted target,
   often a cold line, while static's wrong path runs sequentially. Each refill costs about 72 cycles and
   can't be cancelled. To test this next, rvtrace needs a cache model with wrong-path fetches.

What explains the eval gap (rvtrace now models caches; MARKS lines carry the counts):
- **Wrong-path I-fetch: rejected.** I and D are modelled as 4 KB, direct-mapped, 32-byte lines, D write-through
  with no write-allocate, and one I-cache per core with that core's own wrong-path fetches (WD/WM/WB). Per eval
  line: I-refills stock 171.9, DT 162.7; D-misses 92.4; stores 1,023. Static's sequential wrong path
  prefetches useful lines, so DT refills *less*.
- **The DT fetch hazard: real, but small.** In Fetcher.scala (b6118e5c), the history line read in fetch is
  ignored when the same line was written the cycle before. A branch that comes back exactly 5 cycles after its
  BTB write (e.g. `lbu; addi; bnez` with one load stall) gets no prediction and no update. Modelled (`HZD=5`):
  115 per line, costing about 120 cycles (saving 2,345 → 2,224).
- **Bubble hiding: leading hypothesis.** VexRiscv lets invalid stages advance while a valid stage ahead is
  stuck. Taken-branch bubbles then collapse behind memory-stage waits, from about 1,023 write-through stores
  and about 265 refills per line. That shrinks the difference between the cores. The kernels have neither, which
  is why they matched exactly.
- **Test requested from the FPGA session** (SRAM only), on both cores:
  - K1 store cost and K3 I-refill cost;
  - K2, an ALU control loop;
  - K4 (store right before a taken branch) and K5 (load miss right before one). The additive model predicts a
    saving of 1.00 per iteration; with hiding it is about 0.

### Microbenchmarks K1-K9 (board, 20:46 and 20:50; FPGA session's `bpred-hw/fw/mb.S`, logs `board-run-mb1/mb2.log`)

Per iteration, call overhead subtracted (stock / DT). Model = rvtrace with the rules below.

| kernel | board | model | what it pins down |
|---|---|---|---|
| K2 8 addi + addi + bnez | 11.02 / 10.04 | 10.99 / 9.99 | taken backward branch: static (decode) 1, BTB hit 0 |
| K4 sw; addi; bnez | 4.01 / 3.01 | 4.01 / 3.01 | an isolated write-through store costs 0 extra; no bubble hiding |
| K1 8 sw + addi + bnez | 17.02 / 16.03 | 11.02 / 10.04 | back-to-back stores ~0.75 extra each (not modelled); saving still 0.99 |
| K3 per 32 B I-line | 68.94 / 68.98 | 69.32 / 69.33 | I-refill ~61 cycles, the same on both |
| K5 lw miss; 2 addi; bnez | 65.44 / 64.68 | 66.01 / 65.00 | D-refill ~61; 0.24 of a bubble hides behind a load miss |
| K6 forward always-taken | 7.00 / 6.00 | 7.01 / 6.00 | static mispredict 3 |
| K7 forward alternating | 7.00 / 9.01 | 7.01 / 9.00 | DT mispredict 3; **DT slower** |
| K8 call/ret, one site | 9.00 / 10.00 | 9.00 / 9.99 | static jal 1, jalr 3; DT's unpredicted jal costs 3; **DT slower** |
| K9 lw; add (use); bnez | 6.00 / 5.01 | 6.01 / 5.01 | the 5-cycle-hazard idea is dead: no hazard on this shape |

Corrected pipeline facts (rvtrace defaults now):
- **Branch costs:** dp=1 (not 2), BTB hit 0 (not 1), mispredict 3 on both cores (not 4), static jalr 3. Every
  saving is unchanged by the dp/hit change, which is why the first kernel predictions were exact anyway.
- **Stalls:** load and mul wait 2 then 1, shift waits 1. My "mul waits 1" fix was compensating for dp=2.
- **Memory:** refill ~61 cycles, the same for I and D.
- **DT fetch shadow** (fitted to K6/K7/K8, consistent with K1-K5/K9): after any redirect, the instruction at
  target+4 gets no BTB prediction; after a BTB redirect, the instruction at the target gets none either.
  Neither writes the history RAM. Fetcher.scala's `pcCorrected` and BranchPlugin's
  `TARGET_MISSMATCH := decode.input(PC) =/= BRANCH_CALC` are where this comes from. The exact mechanism isn't
  traced, so the rule is empirical.

The model with all of this, per eval line:
- stock 36,033 (85.6% of the board's 42,080; the kernels and crc32 are within 0.05);
- DT saving **1,885**, against the board's 1,268 (the first prediction was 2,344);
- 423 control transfers per line land in a shadow.

The remaining ~620 cycles per line sit with the 14% of stock time not modelled yet. Candidates: back-to-back
store costs, partial bubble hiding near misses, and possibly a correctly predicted branch counted wrong when
decode holds a bubble (an I-miss at the target).

What-if: a static fallback in decode for unpredicted transfers (not a VexRiscv option) doesn't help in this
model, 1,831 vs 1,885. Its wrong guesses on unpredicted backward branches cost as much as it saves on jal.

**Conclusion.** `dynamic_target` costs 3 BSRAM and about 60 LUTs and passes timing. It gives about 1.10x on
tight loops (sw8 1.11x, crc32 1.06x) but only 1.03x on the recorder's own code. That code has short blocks and
calls, so it hits the fetch shadow (calls/returns are slower than static, K8) and it is cache-bound. Worth having
in a compute-oriented SoC whose hot code is loops; no reason to flash it into the recorder, whose CPU is about
0.03% busy. A custom predictor (perceptron/TAGE + RAS) would first need the fetch shadow and the jal cost fixed
in Fetcher to pay off.

### Round 3: K10-K12 (board 21:06, Jordan: "go ahead with the microbenchmarks"; log `board-run-mb3.log`)

Model numbers posted before the run (mb_bp.elf b6515411). Per iteration, stock / DT:

| kernel | board | model | finding |
|---|---|---|---|
| K10a beq at target+8 | 8.01 / 7.00 | 8.00 / 6.99 | the beq is predicted; the loop bnez at the target of the beq's BTB redirect is blinded (the shadow rule) |
| K10b beq at target+12 | 9.00 / 7.99 | 9.00 / 7.99 | the same |
| K11 BTB target is a taken branch | 7.00 / 6.00 | 7.01 / 5.99 | steady state: the bnez is shadowed (3), the beq after its execute redirect is predicted (0) |
| K12 - K12e per chain line | 130.95 / 129.60, saving **+1.35** | without the rule: saving +4.63; **with the rule: +1.43** | a right BTB prediction whose target line misses costs DT 3, as if mispredicted |

The K12 rule (rvtrace `COLDMIS=1`) treats such a prediction as wrong: 3 cycles, the wrong-prediction wish
update, and a branch-stage redirect. The likely cause: BranchPlugin compares `decode.input(PC)` with the
target while decode still holds the refill bubble. The chain/evict subtraction isn't clean (the chain evicts
64 of evict's lines), so compare the savings, not the absolutes.

With every rule in, the model reproduces all kernels' stock-vs-DT savings to within about 0.03 (K12 within
0.09). The two exceptions are known: K5's partial hiding, and K1's back-to-back stores in the absolutes.

eval per line now:
- stock 36,033, 85.6% of the board;
- DT 34,220, 83.8% of the board;
- predicted saving **1,813** against the board's 1,268 (first prediction 2,344, then 1,885).
- In the DT model, 421 transfers per line are shadowed and 17 hit the cold-target rule.

The remaining ~545 cycles per line sit with the ~15% of stock time not modelled. Back-to-back stores and
partial hiding next to refills are the known parts; the rest would need cycle-accurate simulation of the
Verilog (e.g. Verilator on the PC) rather than more microbenchmarks. Stopping here: the mechanisms that make
`dynamic_target` weak on recorder-style code are identified and each one is confirmed by its own kernel.

## Cycle-exact comparison (2026-12-25): the 128-byte L2, the real fetch shadow, and a fix

The FPGA session built a Verilator model of the recorder SoC (`~/tools/vsim-fpga` on the x86 PC). It matches the
board cycle for cycle: stock eval 143,029,938 and DT 138,720,740, as on the board, and the same for C8 later. It
writes a retire trace (`cycle pc insn` per retired instruction). `rvtrace PERINSN=file` writes rvtrace's expected
cost per instruction (own cost, plus the branch and wrong-path cycles that delay the next retirement; `PERCORE=1`
for DT). `tracecmp.c` walks both in lockstep: 46,585,465 eval instructions, no pc mismatch.

**Stock: where the 6,047 unmodelled cycles per line go.** 97% of instructions cost exactly what the model says.
The rest is the memory system, mainly the SoC's L2, which the Tang Nano 20K target fixes at 128 bytes
(`l2_cache_size = 128`: 8 direct-mapped 16-byte lines, write-back, write-allocate). rvtrace now models it (`L2=`).

| part | cycles per line | mechanism |
|---|---|---|
| refills that evict a dirty L2 line | ~2,800 | +~20 per line written back: an I refill costs 69 clean, 89 with one write-back, 108 with two |
| stores | ~2,390 | a store retires at once, but its bus write is posted and the next store or refill waits for it: +12 after an L2 miss with a clean victim, +24 with a dirty one |
| clean refills | ~670 | ~65 cycles, not 61 |
| branches | ~364 | +0.14 each |

L2 misses per line by L2 size (rvtrace, same instruction stream): I refill / D refill / store, and write-backs.
128 B: 293 / 175 / 166, wb 170. 4 KB: 287 / 160 / 71, wb 81. 16 KB: 87 / 129 / 41, wb 47. The code working set
is over 8 KB. The FPGA session's model sweep (eval per line):

| L1 | L2 128 B | 1 KB | 4 KB | 16 KB |
|---|---|---|---|---|
| 4K/4K | 42,080 (board) | 39,860 | 38,682 | 32,101 |
| 8K/8K | 37,222 (board) | 35,193 | 33,729 | 29,342 |
| 16K/16K | 30,714 | 28,603 | 26,989 | 26,540 |

Bigger L1 wins per BSRAM, because an L2 hit still costs an L1 refill; C16 + L2 4K = -35.9%. The slim BIOS frees
the BSRAM for it (23/46 used at 4K/4K).

**DT: the ~545 gap was the wrong shadow rule.** The DT trace shows about 7 more instruction refills per line
than the model predicts, plus about 106 branches per line that the model calls mispredicted and the hardware
predicts. Both go away with `SHMODE=3`: after ANY redirect the target itself gets no prediction, and target+4
does. The round-1 rule (target+4 after any redirect, the target after a BTB redirect: `SHMODE=5`) gives the
same numbers on every kernel K1–K12. Only real code tells the two apart. `SHMODE=3` is also what the RTL does.
With `predictionBuffer = true` (IBusCachedPlugin's default), the BTB is read one instruction early (at PC-4,
`historyWriteDelayPatched.address - 1`), and after a redirect there was no read for the target, so
`buffer.pcCorrected` marks it as a hazard. `SHMODE=3` is now the default; the model's DT saving on eval becomes
1,650 (board 1,268).

**Item 4, the fix: `predictionBuffer = false`.** It's a configuration flag, not a logic change. My copy of
GenCoreDefault on the PC gained `--predictionBuffer` (default true; the default build is byte-identical to the
old VexRiscv_DT.v). `--prediction dynamic_target --predictionBuffer false` -> `VexRiscv_DTnb.v`. In the cycle-exact
model, same binaries:

| | stock (board) | DT (board) | DTnb (model) |
|---|---|---|---|
| eval per line | 42,080 | 40,812 | **40,264** (1.045x stock) |
| K6 / K8 / K10b / K11 per iteration | 7.00 / 9.00 / 9.00 / 7.00 | 6.00 / 10.00 / 7.99 / 6.00 | 3.03 / 6.28 / 5.03 / 3.03 |
| sw8 / crc32 | 10.03 / 17.26 | 9.03 / 16.26 | 9.03 / 16.26 |

rvtrace reproduces DTnb on every kernel with `SHADOW=0 HZD=4`. With no early read left, VexRiscv's write-to-read
hazard check remains: a branch whose BTB entry was written 4 cycles before gets no prediction. That covers K8
and K10a; the model's eval saving is 350, the trace's 548. DTnb's Fmax on the GW2AR is still to be measured (DT
with the buffer: 70.2 MHz). Combined in the model (FPGA session, 2026-12-25), eval per line: C16 + DTnb at L2 128 B 28,961; DTnb + L2 4K 36,779 (stock L1 + L2 4K 38,682); **C16 + DTnb + L2 4K 25,091, -40.4% against the board's stock 42,080 (1.68x)**, sw8 9.03, crc32 13.58 (core sha c6720b29, my GenCoreDefault `--iCacheSize 16384 --dCacheSize 16384 --prediction dynamic_target --predictionBuffer false`). Its Fmax is in the FPGA session's build queue. As first built it needed 52/46 BSRAM, because LiteX's default `l2_cache_full_memory_we=True` splits the L2 data into 16 byte-wide memories, one SPX9 each. Unsplit, Yosys (synth_gowin, the same Yosys) puts it in 36-bit blocks with byte enables: 4 KB or 8 KB = 4 SPX9, 16 KB = 8 (split 4 KB = 16). That's a netlist-only change; cycles are the same (model: L2 4K byte-enabled = 25,090.55, identical). **C16 + DTnb + L2 8K: 24,661 per line in the model, -41.4% (1.71x)**, crc32 13.59. Set with `L2_FULL_WE=0` in the FPGA session's soc_cache.py; first build 2026-12-25 (slim BIOS, serial boot): **on the board it equals the model**, eval 83,822,869 and every check= ok; mb_bp is the same apart from DRAM-refresh jitter. So the byte-enabled L2 works on the chip. It ran at 60 MHz, against an STA of 55.78. The failing path runs from any bus master's address into LiteSPI's mmap burst compare, and these benchmarks never use mapped flash. The FPGA session's fix is a registered Wishbone stage in front of the SPI flash (cache-hw/wb_slice.py, SPIFLASH_SLICE=1). With 16 KB L1s the L2 helps stores, not refills: 77 of 81 refills per line miss it at any size up to 16 KB. SDRAM reads caused by stores fall 156 / 39 / 24 / 23 per line for L2 128 B / 4K / 8K / 16K. Narrower L2 lines double the SDRAM reads per refill (`L2LINE=8`: 155 -> 310). A decode-stage fallback for unpredicted `jal` is not worth a Scala change: -30 cycles
per line in the model, because most jumps are already in the BTB.

