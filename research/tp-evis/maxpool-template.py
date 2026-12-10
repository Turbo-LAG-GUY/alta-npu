"""Inspect the A311D SDK's single-core stride-one pooling geometry offline."""
import ctypes as C
import sys

lib = C.CDLL(sys.argv[1])
fill = lib._fill_TP_MAX_POOLING_Command
fill.argtypes = [C.c_void_p] * 5 + [C.c_uint32] * 2 + [C.c_void_p] * 3
fill.restype = None
words = C.c_uint32 * 128
src, dst, operation, extras, slices, offsets, plan = [words() for _ in range(7)]
W, H, K = 8, 4, 2
# Tensor descriptors read by the SDK. Put a distinct sentinel at each address.
for tensor, width, height, addr in [(src, W, H, 0x11223000), (dst, W-K+1, H-K+1, 0x55667000)]:
    tensor[0] = addr
    tensor[2:7] = [width, height, 1, width, width * height]
    tensor[0x38 // 4] = 3  # VX_TYPE_UINT8
operation[1:4] = [K, K, 1]
slices[0] = 1
fill(None, src, dst, operation, extras, 0, 1, slices, offsets, plan)
for n in range(0xbc // 4):
    print(f"{n * 4:02x}: {plan[n]:08x}")
