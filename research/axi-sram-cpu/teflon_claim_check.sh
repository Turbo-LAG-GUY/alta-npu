#!/bin/bash
# teflon_claim_check.sh OUTDIR LABEL LIBRARY MODEL EXPECT... -- [ENV=VALUE ...]
# Runs one Teflon invoke against the FAKE NPU (no NPU: bubblewrap with an empty /dev + the npu-shader shim, as
# research/sram-limits/offline_check.sh), but with the real /dev/alta-sram inside the sandbox when it exists, so the
# library's NPU claim talks to the loaded alta_sram module. Then checks that every EXPECT string is in the output.
# Prints "RESULT teflon <label> ok|MISSING <string>"; exit 0 only if the invoke worked and every string was found.
set -u
AI=/home/jordan/Documents/AI_Projects
out=$1/$2; label=$2; lib=$3; model=$4; shift 4
expects=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do expects+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
mkdir -p "$out/cache"
cd "$out"
DEVSRAM=()
[ -c /dev/alta-sram ] && DEVSRAM=(--dev-bind /dev/alta-sram /dev/alta-sram)
bwrap --dev-bind / / --dev /dev "${DEVSRAM[@]}" --chdir "$out" \
  env -u ETNA_ML_AXI_SRAM -u ETNA_MESA_DEBUG -u ETNA_ML_STRIPS -u ETNA_ML_STRIPS_COLUMNS -u ETNA_ML_AXI_SRAM_KIB -u LD_PRELOAD \
  LD_PRELOAD=$AI/npu-shader/shim/libnpu_etna_shim.so NPU_SHIM_DUMP_DIR="$out" ETNA_ML_DISK_CACHE_DIR="$out/cache" \
  "$@" $AI/.venv/bin/python -I -c '
import os, sys
assert not os.path.exists("/dev/dri"), "real DRM device visible"
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate
model, lib = sys.argv[1:]
it = Interpreter(model_path=model, experimental_delegates=[load_delegate(lib)])
it.allocate_tensors()
i = it.get_input_details()[0]
it.set_tensor(i["index"], np.zeros(i["shape"], i["dtype"]))
it.invoke()
print("invoke OK", [o["name"] for o in it.get_output_details()])
' "$model" "$lib" > stdout.txt 2>&1
rc=$?
grep -E "AXI SRAM|strips:|invoke OK|shim: fake" stdout.txt | grep -v "strips: strip "
ok=1
[ $rc -eq 0 ] && grep -q "invoke OK" stdout.txt || { echo "RESULT teflon $label invoke FAILED rc=$rc"; ok=0; }
for e in "${expects[@]}"; do
  grep -qF -- "$e" stdout.txt || { echo "RESULT teflon $label MISSING: $e"; ok=0; }
done
[ $ok = 1 ] && echo "RESULT teflon $label ok"
[ $ok = 1 ]
