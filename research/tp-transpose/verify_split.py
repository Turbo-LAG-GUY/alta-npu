#!/usr/bin/env python3
"""Offline check of split TRANSPOSE / DETRANSPOSE TP configs (dumped by teflon_offline.sh). CPU only.

For each TP operation, every core's config is expanded into (input address, output address) pairs:
  input:  tiles in x, then y, then z order; inside a tile x first, then y (in_tile_sequence 0);
          address = in_image_base + x + y * in_image_stride + z * in_image_slice
  output: out_loop_0 fastest ... out_loop_6; address = out_image_base + sum(index_k * out_loop_k_inc)
This model reproduces Mesa's upstream (1-core) transpose/detranspose, which work on the hardware. The split is only
accepted if, under the same model, the union of all cores' pairs equals the 1-core pairs exactly (every byte moved
once, to the same place) and every core's element counts agree between input and output.

usage: verify_split.py ONE_CORE_DIR SPLIT_DIR [SPLIT_DIR...]
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, "/home/jordan/alta-npu/research/port/tools")
import tp_decode as D  # noqa: E402


def in_addrs(d):
    xs, ys = d["in_window_x_end"] + 1 - d["in_window_x_start"], d["in_window_y_end"] + 1 - d["in_window_y_start"]
    tx, ty = d["in_tile_x_size"], d["in_tile_y_size"]
    assert d["in_tile_x_inc"] == tx and d["in_tile_y_inc"] == ty, "overlapping tiles not modelled"
    assert d["in_window_x_start"] == 0 and d["in_window_y_start"] == 0 and d["in_tile_sequence"] == 0
    assert xs % tx == 0 and ys % ty == 0, "partial tiles not modelled"
    z = np.arange(d["in_image_z_size"], dtype=np.int64)
    tyi, txi = np.arange(ys // ty, dtype=np.int64), np.arange(xs // tx, dtype=np.int64)
    yi, xi = np.arange(ty, dtype=np.int64), np.arange(tx, dtype=np.int64)
    # order: z, tile-y, tile-x, y in tile, x in tile (last fastest)
    x = (txi[None, None, :, None, None] * tx + xi[None, None, None, None, :])
    y = (tyi[None, :, None, None, None] * ty + yi[None, None, None, :, None])
    a = d["in_image_base_address"] + x + y * d["in_image_stride"] + z[:, None, None, None, None] * d["in_image_slice"]
    return a.reshape(-1)


def out_addrs(d, n):
    counts = [d["out_loop_%d_count" % k] if k < 6 else None for k in range(7)]
    incs = [d["out_loop_%d_inc" % k] for k in range(7)]
    a = np.zeros(1, np.int64)
    total = 1
    for k in range(6):
        c = max(counts[k], 1)
        a = (np.arange(c, dtype=np.int64)[:, None] * incs[k] + a[None, :]).reshape(-1)
        total *= c
    # loop 6 has no count field: it repeats over whatever is left
    reps = n // total
    assert reps * total == n, f"output loops cover {total} elements, input {n}"
    a = (np.arange(reps, dtype=np.int64)[:, None] * incs[6] + a[None, :]).reshape(-1)
    return d["out_image_base_address"] + a


def pairs(cfgs):
    ins, outs = [], []
    for d in cfgs:
        i = in_addrs(d)
        o = out_addrs(d, len(i))
        ins.append(i)
        outs.append(o)
    i, o = np.concatenate(ins), np.concatenate(outs)
    i -= min(d["in_image_base_address"] for d in cfgs)
    o -= min(d["out_image_base_address"] for d in cfgs)
    order = np.lexsort((o, i))
    return i[order], o[order]


def tp_ops(dirname):
    ops = {}
    for f in sorted(glob.glob(os.path.join(dirname, "mesa-tp-*.bin"))):
        op, core = os.path.basename(f)[8:-4].split("-")
        ops.setdefault(int(op), []).append((int(core), D.decode(f)))
    return {k: [d for _, d in sorted(v)] for k, v in ops.items()}


def main():
    ref = tp_ops(sys.argv[1])
    ok = True
    for sd in sys.argv[2:]:
        got = tp_ops(sd)
        if sorted(got) != sorted(ref):
            print(f"{sd}: TP operations {sorted(got)} vs {sorted(ref)}")
            ok = False
            continue
        for op in sorted(ref):
            r_in, r_out = pairs(ref[op])
            g_in, g_out = pairs(got[op])
            same = len(r_in) == len(g_in) and np.array_equal(r_in, g_in) and np.array_equal(r_out, g_out)
            span_o = (int(g_out.min()), int(g_out.max()))
            uniq = len(np.unique(g_out)) == len(g_out)
            flush = [d["no_flush"] for d in got[op]]
            print(f"{os.path.basename(sd)} op {op}: cores {len(got[op])}, elements {len(g_in)}, "
                  f"same pairs as 1-core {same}, outputs unique {uniq}, out span {span_o}, no_flush {flush}")
            ok &= same and uniq and flush[-1] == 0 and all(f == 1 for f in flush[:-1])
    print("VERIFY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
