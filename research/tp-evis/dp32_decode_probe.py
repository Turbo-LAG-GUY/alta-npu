"""Confirm the EVIS DP32 opcode against the A311D SDK decoder offline."""
import ctypes as c
import sys

lib = c.CDLL(sys.argv[1])
begin = lib.vscMC_BeginCodec
begin.argtypes = [c.c_void_p, c.c_void_p, c.c_uint32, c.c_uint32, c.c_uint32]
begin.restype = None
# libVSC.so from the A311D 6.4.8 archive. Symbol offsets checked with nm.
base = c.cast(begin, c.c_void_p).value - 0xf9af0
decoder = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.c_void_p)(base + 0xfa640)
caps = (c.c_uint64 * 64)()
codec = (c.c_uint64 * 8)()
out = (c.c_uint32 * 64)()
begin(codec, caps, 0, 0, 0)
for sub in (0x8, 0x12, 0x13):
    # This exercises opcode recognition only. Operand bits are cleared.
    words = (c.c_uint32 * 4)(
        0x05 | ((sub & 7) << 13) | ((sub & 8) << 28),
        (sub >> 4) & 3,
        1 << 16,
        0,
    )
    success = decoder(codec, words, out)
    print(f"{success=} encoded={[hex(word) for word in words]} decoded={out[0]:#x}/{out[1]:#x}")
    assert success and (out[0], out[1]) == (0x45, sub)
