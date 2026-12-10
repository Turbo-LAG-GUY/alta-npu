"""Extract a deterministic LRN LUT candidate with the A311D SDK, without a device."""
import ctypes as c
import hashlib
from pathlib import Path
import struct
import sys

lib = c.CDLL(sys.argv[1])
fill = lib.fillBF16LRNLUT
fill.argtypes = [c.c_void_p, c.c_uint32, c.c_void_p, c.c_uint32,
                 c.c_uint32, c.c_uint32, c.c_float]
fill.restype = None

def lut(alpha):
    # The SDK reads alpha, beta, bias, and the size divisor at offsets 0, 4, 8 and 16.
    params = c.create_string_buffer(struct.pack("<fffII", alpha, 0.5, 1.0, 3, 3))
    packed = (c.c_uint32 * 1026)()
    fill(packed, 5, params, 256, 0, 3, 0.125)
    return packed

identity = lut(0.0)
lrn = lut(1.0)
assert bytes(lrn) == bytes(lut(1.0))
assert len(set(lrn[:1024])) > 1
assert bytes(identity) != bytes(lrn)
Path(sys.argv[2]).write_bytes(bytes(lrn))
print("identity", sorted(set(identity[:1024])))
print("LRN", len(set(lrn[:1024])), "distinct entries, trailer", lrn[1024:])
print("sha256", hashlib.sha256(bytes(lrn)).hexdigest())

if len(sys.argv) == 4:
    output = Path(sys.argv[3])
    output.mkdir(parents=True, exist_ok=True)
    for mode, alpha, bias in (("half", 0.0, 4.0), ("normalize", 0.03125, 1.0)):
        params = c.create_string_buffer(struct.pack("<fffII", alpha, 0.5, bias, 3, 9))
        packed = (c.c_uint32 * 1026)()
        fill(packed, 5, params, 256, 0, 3, 1.0)
        data = bytes(packed)
        (output / f"lrn-{mode}.bin").write_bytes(data)
        print(mode, "sha256", hashlib.sha256(data).hexdigest())
