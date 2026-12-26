# Patch 13 evidence (2026-12-25): V7 interleave mode for wide input tiles

Commit 037933ddcf45 on alta-etnaviv-ml-fixes. Found with MobileNetV4-Conv-Medium (int8, 256x256) in Alta Chat's vision
work (~/alta-npu/vision/VISION.md has the whole story).

- `layers-isolated.txt`: each layer run on the CPU from the NPU's own dumped input, compared with the NPU's output
  (vision/layer_probe.py iso; one NPU job, ETNA_MESA_DEBUG=npu_no_batching,dump_shaders, library 31950f1a = mesa-llm with
  patches 1-12). 95 of 98 layers within 1; the 3 wrong ones are 5x5 depthwise on 16-wide tiles.
  `layers-accumulated.txt`: the same dumps against the CPU's own tensors (errors pile up after layer 35).
- Tested library: cbba0ffb = 31950f1a + the one-line change (return MIN2(mode, 2)), built from temp copies.
  `v4-configs-31950f1a-vs-patched.txt`: only those 3 layers change (kernels per core 16/10/15 -> 8/7/8);
  `v1-configs-31950f1a-vs-patched.txt`: MobileNetV1 identical.
- NPU results with cbba0ffb: `ladder-one-picture-summary.txt` (same top class, logits correlate 0.957),
  `ladder-1000-pictures-summary.txt` and `imagenetv2-1000-summaries.json`: top-1 67.2% NPU, 66.3% CPU XNNPACK, 66.4% CPU
  builtin kernels; NPU agrees with them on 89.8% / 89.3% of pictures, and the two CPU implementations agree with each
  other on 88.1%. Both ladder gates printed FAIL as first written (12 levels / 95%); they were recalibrated afterwards
  from the CPU-vs-CPU numbers (VISION.md). Before the fix: logits correlation -0.03, 0.1% top-1.
- The commit removes the branch instead (both branches then return MIN2(mode, 2): the same values for every input).
  Clean build of 037933ddcf45 in a fresh worktree (same meson options as the series build): library cff882b0,
  `clean-build-warnings.txt` = the 2 isaspec warnings only. `offline-config-compare.txt`: cff882b0 compiles V4 exactly
  like the tested cbba0ffb (configs, weights, streams), 12 -> 13 changes only the 3 layers, V1 identical.
- `test_teflon-offline-{12,13}patches.tsv`: all 1568 test_teflon cases against the fake NPU with 623a3f1e (12 patches)
  and cff882b0 (13): the 779 cases that submit jobs submit byte-identical streams and buffers, the other 789 submit
  none in both. So the hardware suite result of patches 1-12 (1503 passed / 34 failed) is unaffected; test_teflon was
  not rerun on the NPU with patch 13.
- **test_teflon on the NPU with 13 patches (2026-12-25, Jordan's OK):** ~/alta-npu/runs/teflon-suite-20261225-210619
  (research/port/teflon-suite-ladder.sh with TFS_LIB = libteflon.so.cff882b0-13patches; same exclusions as before):
  **1499 passed / 38 failed**, no hang, no kernel warning (`test_teflon-npu-13patches-families.tsv`, `-failed.txt`).
  The same 34 failures as with 9-12 patches plus 4: movenet_lightning/thunder .0093 and .0098, each a single int32
  RESHAPE (`[1]` output). Not from patch 13: offline those tests submit identical jobs with 12 and 13 patches and fail
  the same way with both (the delegate returns only the low byte, `000000dd`, even from the fake NPU, so it is a CPU-side
  copy), and the CPU's own expected value changes from run to run (`8bb80add`, `80aa0add`, `90dc0add`... always
  `..0add`: test_teflon leaves the upper bytes of these int32 inputs uninitialized). Whether the two match depends on
  leftover memory: they did in all four November hardware runs, not today. Two separate problems, neither in this
  series: the delegate's int32 RESHAPE path copies one byte per element, and test_teflon's int32 inputs are partly
  uninitialized.
- **Control on the NPU, same day (Jordan's OK):** movenet_lightning + movenet_thunder with the 12-patch library
  623a3f1e (~/alta-npu/runs/teflon-suite-20261225-211845): 149 passed / 6 failed each, the same failure list as with
  13 patches (`test_teflon-npu-12patches-movenet-failed-20261225.txt`), .0093/.0098 returning `000000dd` as well. So
  the 4 extra failures happen without patch 13 today; in November the same library passed them.

