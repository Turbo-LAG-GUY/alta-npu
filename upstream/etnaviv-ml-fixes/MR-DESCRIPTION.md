etnaviv/ml: V7 int8, addition, layout and tiling fixes, faster output read-back

Thirteen changes for the etnaviv NPU driver, found on a VIPNano-QI.7120 (Amlogic A311D, Libre Computer Alta) while
running small synthetic models through Teflon and comparing every output with the CPU interpreter.

1. **Detranspose outputs with a single row or column.** `is_3d()` skipped `[1,1,W,C]` and `[1,H,1,C]` graph
   outputs (the shape a `[1,T,C]` transformer tensor has), which stayed in NCHW order.
2. **Don't use a tile wider than the image on V7.** With H > W and W < 64 the NN job never completed
   (kernel hang report, FE past the NN trigger, core busy).
3. **Pad the kernels of the last NN core on V7.** Out-of-bounds read of the weight and bias tensors when the
   output channels don't divide evenly between the cores.
4. **Shift signed weights in the V7 coefficient stream.** int8 weights were encoded unshifted next to the
   shifted zero point; every int8 convolution was wrong on V7.
5. **Use the shifted zero points for the bias of V7 additions.**
6. **Don't read past the weights of an addition on V7.** The bias correction read 2 * 2 * input_channels bytes
   of the 8-byte addition kernel; the bias depended on heap contents, for uint8 too.
7. **Bring the operands of an addition to the same layout.** NHWC graph input + NCHW convolution output were
   added byte by byte, and the output wasn't detransposed.
8. **Don't accept subtractions on V7.** Only V8 can lower SUBTRACT; on V7 it hit the assertion in
   `etna_ml_lower_add_v7()` (six `test_teflon` cases abort).
9. **Keep the size of the first operand of an addition.** The input upload copied both operands' size from
   the caller's buffer (AddressSanitizer report in `test_teflon`), which could also overwrite the second operand.
10. **Read outputs with one bulk copy.** Signed outputs were converted byte by byte straight from the
   write-combined tensor buffer, one uncached load per byte; reading back a 786 KB int8 output took 22.5 ms on a
   Cortex-A73 (2.5 ms now), a 3 KB one 0.36 ms on a Cortex-A53 (0.03 ms now).
11. **Keep graph outputs in cached memory.** Graph outputs (and buffers they alias) are allocated cached on arm64
   through `ETNA_RESOURCE_FLAG_CPU_READ`, as CPU-read textures already are; the kernel's CPU_PREP / CPU_FINI do the
   cache maintenance. Reading back the 786 KB output: 2.6 -> 1.5 ms.
12. **Convert signed tensors eight bytes at a time.** The +-128 conversion of signed inputs and outputs ran one
   byte at a time; flipping the top bit with 64-bit XORs reads the 786 KB output back in 0.54 ms (was 1.5) and
   writes a 147 KB input in 0.10 ms (was 0.26).
13. **Don't plan a 4-way interleave for wide input tiles on V7.** For an input tile (kernel height - 1 + tile width)
   wider than (64 + 8) / 4 on a 9-16-wide tile, V7's `calc_interleave_mode()` returned 4 where the V8 version returns
   2. The mode only sets the tile height and the kernels per core, which then overflowed the accumulation buffer:
   5x5 kernels on 16-wide tiles gave wrong results. 3x3 networks never reach that case.

### Testing

Hardware: VIPNano-QI.7120, kernel 6.12 with etnaviv. Tested on hardware with this branch (main 8a9009e0482 plus
the seven commits) and, before that, with the same changes in a tree based on main from April 2026; both give
byte-identical outputs:

- int8 1x1, 1x1 + RELU, 3x3, strided 3x3 and depthwise convolutions, and uint8/int8 `ADD(x, conv(x))`:
  within 1 level of the CPU; each int8 output is bit-identical to the output of the equivalent uint8 model
  (all values and zero points shifted by 128) minus 128.
- 1x1 convolutions on `[1,1,64,384]`, `[1,64,1,384]` and `[1,64,8,64]`: within 1 level of the CPU (before:
  the first was left in NCHW order and the second hung; the third was only run with the fix).
- MobileNetV1 (uint8) and 15 other uint8 models: configurations and coefficient buffers unchanged.

This branch (main + the seven commits) builds, and with a DRM shim that records submits instead of running
them it produces exactly the NN/TP configurations, coefficient buffers and command streams of the tree that
was tested on hardware, for 20 models. `test_teflon` on the VIPNano-QI.7120 with all nine commits: 1503 passed, 34 failed, with the 32 tests of
etnaviv-vipnano-skips.txt and the two ds_cnn tests with a FULLY_CONNECTED left out (teflon/ds_cnn.0014 hangs the
NPU, with and without the series). 8 of the failures are in etnaviv-vipnano-fails.txt; the other 26 fail without the series as well.
Without the series micronet_vww.whole hung the NPU; with it the test passes. I have no V8 hardware; patches 1 and 7 touch the layout pass that V8 shares.

Patch 10 was tested on hardware in a tree with the first nine patches plus test-only hooks that are inactive
by default: outputs unchanged, a one-token 576 -> 3072 convolution through Teflon 0.85 -> 0.63 ms per invoke,
a 256-token one 29.5 -> 7.2 ms; the submitted jobs are byte-identical with and without it. `test_teflon` with
all ten commits gives the same 1503 passed / 34 failed, with the same failed tests. Patch 11 was tested the same way
(write-combined vs cached, back to back): a 256-token Teflon invoke 7.19 -> 6.29 ms, small ones unchanged; two
alternating inputs over 2800 checked invokes gave no stale output, and `test_teflon` with all eleven commits gives
the same 1503 passed / 34 failed with the same failed tests. Patch 12, tested the same way: a 256-token Teflon
invoke 6.28 -> 4.04 ms (29.5 ms before patches 10-12), outputs unchanged over 3600 checked invokes;
`test_teflon` with all twelve commits: the same 1503 passed / 34 failed, the same failed tests.

Patch 13 was found with MobileNetV4-Conv-Medium (int8, 256x256): dumping every layer's output on the NPU and running
each layer on the CPU from the NPU's own input, 95 of 98 layers were within 1 level and three 5x5 depthwise layers on
16-wide tiles were wrong, so the network's output did not correlate with the CPU's. Tested on hardware as a one-line
change in a tree with the first twelve patches: ImageNetV2 top-1 on 1000 images 67.2% on the NPU against 66.3% on the
CPU. The commit removes the redundant branch instead, which returns the same mode for every input; this branch
compiles MobileNetV4 to exactly the configurations, weights and command streams of the tested library, and MobileNetV1
to the same ones as without the patch. With a DRM shim, all 1568 `test_teflon` cases submit byte-identical jobs with
and without patch 13. On hardware with all thirteen commits: 1499 passed, 38 failed, no hang. The four new failures
are movenet_lightning/thunder .0093 and .0098, single int32 RESHAPEs that do not depend on this series: the delegate
returns only the low byte of each element (also with the DRM shim, so on the CPU side, with twelve commits too), and
the CPU reference's upper bytes change from run to run because the test leaves part of the int32 input
uninitialized; they passed in earlier runs by chance, and with twelve commits they fail on hardware the same day
too.

Not addressed: per-axis quantized convolutions are still rejected.

The code was generated with an LLM (see the `Generated-by: LLM` trailers); I have reviewed the patches.

<!-- Jordan: Mesa requires merge request text in your own words. Rewrite this file before pasting it. -->
