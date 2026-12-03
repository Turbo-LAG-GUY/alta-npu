#!/usr/bin/env bash
# build.sh: builds mlp_train against the compute port tree ~/Documents/AI_Projects/mesa-compute: its compile flags
# (npu-shader/cs_compile_flags.txt, as cs_run/cs_compile) and its already-built static libraries, read-only. Never
# runs meson or ninja in that tree. CPU only, one compiler at a time.
# Output: ~/Documents/AI_Projects/npu-train/bin/mlp_train plus a frozen copy mlp_train-<sha256 prefix>; NPU runs use
# the frozen copy, so a later rebuild can't change what a recorded run ran.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
S=/home/jordan/Documents/AI_Projects/mesa-compute
B=$S/build
FLAGS=/home/jordan/Documents/AI_Projects/npu-shader/cs_compile_flags.txt
OUT=/home/jordan/Documents/AI_Projects/npu-train/bin
OBJ=/home/jordan/Documents/AI_Projects/npu-train/obj
mkdir -p "$OUT" "$OBJ"

# CPU reference: plain C, only the explicit fmaf() calls fuse
gcc -O3 -g -std=c11 -D_GNU_SOURCE -ffp-contract=off -Wall -c "$here/mlp_ref.c" -o "$OBJ/mlp_ref.o"

# device harness: Mesa's flags (they include -std=c11 -O2 -D_GNU_SOURCE)
eval "gcc -g $(cat "$FLAGS") -ffp-contract=off -Wno-missing-prototypes -I$here -I$S/src/gallium/winsys \
  -c $here/mlp_train.c -o $OBJ/mlp_train.o"

LIBS=$(find "$B/src" -name "*.a" -not -path "*.p/*" | sort | tr '\n' ' ')
gcc -o "$OUT/mlp_train" "$OBJ/mlp_train.o" "$OBJ/mlp_ref.o" -Wl,--start-group $LIBS -Wl,--end-group \
  $(pkg-config --libs libdrm) -lstdc++ -lm -lpthread -lz -lzstd -lexpat -ldl
sha=$(sha256sum "$OUT/mlp_train" | cut -c1-8)
cp -f "$OUT/mlp_train" "$OUT/mlp_train-$sha"
echo "built $OUT/mlp_train (= mlp_train-$sha)"
