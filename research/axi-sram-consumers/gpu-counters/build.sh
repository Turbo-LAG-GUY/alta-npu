#!/usr/bin/env bash
# Build mali_prof against the static libraries of an existing Mesa build (default: the system Vulkan driver's tree,
# mesa-panvk-fp16). Nothing in the Mesa tree is changed or rebuilt; only its built .a files and headers are used.
# Usage: ./build.sh [MESA_TREE]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
M="${1:-$HOME/Documents/AI_Projects/mesa-panvk-fp16}"
B="$M/build"
[ -f "$B/src/panfrost/perf/libpanfrost_perf.a" ] || { echo "no libpanfrost_perf.a in $B" >&2; exit 1; }

inc=(-I"$B/src/panfrost/perf" -I"$M/src/panfrost/perf" -I"$B/include" -I"$M/include" -I"$B/src" -I"$M/src"
     -I"$B/src/panfrost" -I"$M/src/panfrost" -I"$M/src/panfrost/shared" -I"$B/src/panfrost/lib" -I"$M/src/panfrost/lib"
     -I"$B/src/panfrost/model" -I"$M/src/panfrost/model" -I"$B/src/panfrost/genxml" -I"$M/src/panfrost/genxml"
     -I"$B/src/compiler" -I"$M/src/compiler" -I"$B/src/util" -I"$M/src/util" -I/usr/include/libdrm)
defs=(-D_GNU_SOURCE -DNDEBUG -DHAVE_LIBDRM -DMESA_DEBUG=0 -DHAVE_PTHREAD -DHAVE_ENDIAN_H -DHAVE_SYS_SHM_H
      -DHAVE_STRUCT_TIMESPEC -DMAJOR_IN_SYSMACROS -DUSE_GCC_ATOMIC_BUILTINS -DHAVE___BUILTIN_CLZ
      -DHAVE___BUILTIN_CLZLL -DHAVE___BUILTIN_CTZ -DHAVE___BUILTIN_FFS -DHAVE___BUILTIN_FFSLL
      -DHAVE___BUILTIN_POPCOUNT -DHAVE___BUILTIN_POPCOUNTLL -DHAVE___BUILTIN_UNREACHABLE -DHAVE___BUILTIN_EXPECT
      -DHAVE_FUNC_ATTRIBUTE_CONST -DHAVE_FUNC_ATTRIBUTE_PURE -DHAVE_FUNC_ATTRIBUTE_UNUSED
      -DHAVE_FUNC_ATTRIBUTE_FORMAT -DHAVE_FUNC_ATTRIBUTE_PACKED -DHAVE_FUNC_ATTRIBUTE_NORETURN
      -DHAVE_FUNC_ATTRIBUTE_WARN_UNUSED_RESULT -DHAVE_FUNC_ATTRIBUTE_MALLOC -DHAVE_FUNC_ATTRIBUTE_RETURNS_NONNULL)

# the same static archives Mesa links its own counter tool (panquick) with
libs=()
for a in panfrost/lib/libpanfrost_lib.a util/libmesa_util.a util/libmesa_util_simd.a util/blake3/libblake3.a \
         c11/impl/libmesa_util_c11.a panfrost/model/libpanfrost_model_lib.a compiler/nir/libnir.a \
         compiler/libcompiler.a panfrost/lib/kmod/libpankmod_lib.a panfrost/genxml/libpanfrost_decode.a \
         panfrost/perf/libpanfrost_perf.a; do
  libs+=("$B/src/$a")
done
for v in 4 5 6 7 9 10 11 12 13 14; do
  for k in panfrost/lib/libpan-format-v$v.a panfrost/lib/libpan-arch-v$v.a panfrost/genxml/libpandecode-arch-v$v.a; do
    [ -f "$B/src/$k" ] && libs+=("$B/src/$k")
  done
done

cc -std=c11 -O2 -Wall -Wno-unused-function -pthread "${defs[@]}" "${inc[@]}" -c "$here/mali_prof.c" -o "$here/mali_prof.o"
c++ -o "$here/mali_prof" "$here/mali_prof.o" -Wl,--as-needed -Wl,--start-group "${libs[@]}" -ldrm -lz -lzstd -lm \
    -pthread -Wl,--end-group
rm -f "$here/mali_prof.o"
echo "built $here/mali_prof against $(git -C "$M" rev-parse --short HEAD 2>/dev/null || echo "$M")"
sha256sum "$here/mali_prof"
