# Alta TP and EVIS probes

The [VeriSilicon A311D SDK](https://github.com/VeriSilicon/TIM-VX/blob/main/cmake/A311D.cmake) archive used here has SHA-256 `a93eb14a410123f30124ba661f40bb7556fca8d8c6508025301b78044a2e14ab`. The SDK was unpacked into a temporary directory. The probes use the existing etnaviv module.

| Capability | Evidence |
|---|---|
| TP int16 | The SDK's `getTPDataFormat` returns 4 for `VX_TYPE_INT16` and 0 for `VX_TYPE_UINT8`. The packer places the formats in word 12, bits 18–20 and 21–23. The guarded signed int16 transpose passed 128 elements including both signed endpoints, and left the remaining output bytes intact. [Run](../../runs/20261205-210044-TP-INT16-TRANSPOSE) |
| TP max pool, stride 1 | In `vxnneCommandBuffer_GenerateCommands`, case 3 dispatches to `_fill_TP_MAX_POOLING_Command`. Its stride-one path uses horizontal and vertical mode 1 with tap count minus one. The standalone probe and two Teflon cases passed. The tested Mesa path takes batch-1, single-channel uint8 input with matched input/output quantization, 2×2 VALID pooling and no fused activation. [Raw run](../../runs/20261205-210313-TP-MAXPOOL-STRIDE1), [Teflon edge case](../../runs/20261205-210550-MESA-TP-POOL-EDGE) |
| TP LRN | Case 5 invokes `_fill_TP_LRN_Command`. The guarded 4×4 uint8 same-map jobs matched the CPU for identity and ×0.5 constant LUTs, 16/16 each. The nonzero-alpha 3×3 job copied the input and matched 1/16 values. All guards were intact. [Identity](../../runs/20261205-215519-TP-LRN-IDENTITY), [×0.5](../../runs/20261205-215614-TP-LRN-HALF), [Nonzero alpha](../../runs/20261205-223738-TP-LRN-NORMALIZE) |
| TP ROI pooling | Cases 7, 30 and 31 invoke `_fill_TP_ROI_POOLING_Command`. The SDK ROI-list entry contains the byte-sized x/y origin, batch-end flag and two little-endian Q8 steps. Both 2×2 hardware tests missed all four values and left the output guards intact. The 4×4 case returned the input-padding value, 60. The 8×8 interior case returned zeros. [Origin](../../runs/20261205-214007-TP-ROI-POOL), [Interior](../../runs/20261205-215057-TP-ROI-POOL-INTERIOR) |
| EVIS DP32 | The SDK header declares signed and unsigned packed DP32 forms with a modifier and a 512-bit uniform. In `libVSC.so`, `_DumpOpcode` selects its EVIS table for primary opcode `0x45`, and the table entry at index `0x12` is `vx_dp32x1`. The SDK decoder independently returned `0x45/0x12` for an opcode-only instruction. A board test needs a verified instruction with operands and the matching uniform payload. [EVIS instruction guide](https://www.nxp.com/docs/en/user-guide/UG10159.pdf#page=76) |

The local Mesa branch delegates signed int16 NHWC-to-NCHW transposes with 16-bit tensor sizes, native signed transfers and TP format 4. The [forward case](../../runs/20261205-211445-MESA-TP-INT16-TRANSPOSE) matched 128/128 CPU values. The [reverse case](../../runs/20261205-211450-MESA-TP-INT16-REVERSE-FALLBACK) exercised CPU fallback.

## Reproduce the probes

Build the local probe against the project's existing Mesa etnaviv static libraries.

```bash
mesa="$HOME/Documents/AI_Projects/mesa-axi-sram"
build="$mesa/build"
cc -O2 -std=gnu11 -Wall -Wextra -Werror -Wno-unused-parameter \
   -I"$mesa/src" -I"$mesa/src/etnaviv" -I"$mesa/include" -I"$build/src" -I"$mesa/src/util" \
   $(pkg-config --cflags libdrm) research/tp-evis/tp-capability-probe.c -o /tmp/alta-tp-capability-probe \
   "$build/src/etnaviv/drm/libetnaviv_drm.a" "$build/src/etnaviv/hwdb/libetnaviv_hwdb.a" \
   "$build/src/util/libmesa_util.a" "$build/src/c11/impl/libmesa_util_c11.a" \
   "$build/src/util/libmesa_util_simd.a" "$build/src/util/blake3/libblake3.a" \
   $(pkg-config --libs libdrm) -lm -lpthread -lz -lzstd -ldl
/tmp/alta-tp-capability-probe --dry-run int16
scripts/npu-run -t 15 -n TP-INT16-TRANSPOSE -- /tmp/alta-tp-capability-probe int16
scripts/npu-run -t 15 -n TP-MAXPOOL-STRIDE1 -- /tmp/alta-tp-capability-probe maxpool
```

`tp-pack-probe.c` calls the SDK's in-memory descriptor serializer with the feature queries stubbed. Use the verified SDK `libGAL.so` only. The expected SHA-256 is `ddfa405fd6bcd4a038507b0351a37fe81b03d84b664e972b601d0e7c3100f1ca`.

```bash
cc -O2 -Wall -Wextra -Werror -rdynamic research/tp-evis/tp-pack-probe.c -o /tmp/alta-tp-pack-probe -ldl
LD_LIBRARY_PATH="$sdk/lib" /tmp/alta-tp-pack-probe "$sdk/lib/libGAL.so" 1
LD_LIBRARY_PATH="$sdk/lib" python3 research/tp-evis/maxpool-template.py "$sdk/lib/libOpenVX.so"
"$HOME/Documents/AI_Projects/.venv/bin/python" research/tp-evis/build_pool_cases.py /tmp/alta-pool-cases
```

Generate the int16 models and the LRN LUT candidate as follows. The LUT has SHA-256 `378bf7e3877fd7ee9ee0201ff2aba91f10061ceeeaf7f82eafaf6e37134bac98`. It has 1,024 entries and two trailing words.

```bash
"$HOME/Documents/AI_Projects/.venv/bin/python" research/tp-evis/build_int16_transpose.py /tmp/alta-int16-cases
LD_LIBRARY_PATH="$sdk/lib" python3 research/tp-evis/lrn_lut_probe.py "$sdk/lib/libOpenVX.so" /tmp/alta-lrn-lut.bin
```

The ROI and DP32 software probes use the same extracted SDK. They check the ROI-list serializer and the instruction selector independently of the GPU.

```bash
cc -O2 -Wall -Wextra -Werror -rdynamic research/tp-evis/roi-list-probe.c -o /tmp/alta-roi-list-probe -ldl
LD_LIBRARY_PATH="$sdk/lib" /tmp/alta-roi-list-probe "$sdk/lib/libOpenVX.so"
LD_LIBRARY_PATH="$sdk/lib" python3 research/tp-evis/dp32_decode_probe.py "$sdk/lib/libVSC.so"
```

Build either board probe using the same compiler command above, substituting
`tp-roi-probe.c` or `tp-lrn-probe.c` and the corresponding output filename.
The LRN LUT generator accepts a third argument for the additional SDK tables.
The nonzero-alpha reference uses a zero-padded 3×3 window, alpha 1/32, beta
1/2, bias 1, and scale 1. [OpenVX normalization equation](https://registry.khronos.org/OpenVX/extensions/vx_khr_nn/1.2.1/vx_khr_nn_1_2_1.html)

```bash
LD_LIBRARY_PATH="$sdk/lib" python3 research/tp-evis/lrn_lut_probe.py "$sdk/lib/libOpenVX.so" /tmp/alta-lrn-lut.bin /tmp/alta-lrn
scripts/npu-run -t 15 -n TP-LRN-IDENTITY -- /tmp/alta-tp-lrn-probe
scripts/npu-run -t 15 -n TP-LRN-HALF -- /tmp/alta-tp-lrn-probe half /tmp/alta-lrn/lrn-half.bin
scripts/npu-run -t 15 -n TP-LRN-NORMALIZE -- /tmp/alta-tp-lrn-probe normalize /tmp/alta-lrn/lrn-normalize.bin
scripts/npu-run -t 15 -n TP-ROI-POOL -- /tmp/alta-tp-roi-probe origin
scripts/npu-run -t 15 -n TP-ROI-POOL-INTERIOR -- /tmp/alta-tp-roi-probe interior
```
