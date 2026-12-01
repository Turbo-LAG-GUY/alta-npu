#!/usr/bin/env bash
# zero-readout-ladder.sh (2026-11-30, AXI SRAM consumers track A "A3", needs Jordan's OK for the NPU): jb_prefill
# --readout zero on the NPU. The glue reads each step's outputs where the NPU wrote them (mesa-llm hook
# etna_ml_subgraph_map_output, skip_fini: CPU_PREP only, no copy, no kernel clean pass), flipping signed bytes while it
# transposes (glue/test_flip.c: bit-identical). Offline (runs/offline-zero-readout-*): fake-NPU submits byte-identical
# to the app's 9e792865, and with JB_OFFLINE_FILL=1 both read-outs give the --ref logits bit for bit.
#   Z1 app binary 9e792865, 135M --all --repeat 2           (baseline logits, same session + env)
#   Z2 new, --readout copy, 135M --all --repeat 2             logits must equal Z1
#   Z3 new, --readout zero, 135M --all --repeat 2             logits must equal Z1
#   Z4 / Z5 new copy / zero, 135M --repeat 5                  steady-state timing
#   Z6 / Z7 new copy / zero, 1.7B --all                       Z7 logits must equal Z6
#   Z8 / Z9 new copy / zero, 1.7B --repeat 3                  steady-state timing
# Env = the app's NPU_ENV + CPU_ENV (chat/engine.py), OMP_WAIT_POLICY=active as in the earlier timing ladders. Every
# repeat's logits must equal the first's (jb_prefill checks: same_as_rep0). Stops at a failure, a logits mismatch,
# STOP or a kernel WARNING. ~15 min. Usage: systemd-run --user --unit=alta-llm-zero --collect llm/l3/zero-readout-ladder.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
OLD=$AI/npu-llm/bin/jb_prefill-9e792865
NEWSHA=d56b97d3
NEW=$AI/npu-llm/bin/jb_prefill-$NEWSHA
J=$AI/npu-llm/models/jb
RD=$K/runs/llm-zero-readout-ladder-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"
cd "$K" || exit 1
if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running: close it first (it can land on the NPU)"; exit 1; fi
if pgrep -f 'jb_prefill.*--serve' > /dev/null; then echo "the chat engine is running: stop it first"; exit 1; fi
[ "$(sha256sum "$OLD" | cut -c1-8)" = 9e792865 ] || { echo "$OLD is not 9e792865"; exit 1; }
[ "$(sha256sum "$NEW" | cut -c1-8)" = "$NEWSHA" ] || { echo "$NEW is not $NEWSHA"; exit 1; }
[ -z "${LD_PRELOAD:-}" ] || { echo "LD_PRELOAD is set"; exit 1; }
CLEAN=(env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_CS_BARRIER_REG_BUDGET -u ETNA_ML_AXI_SRAM
       -u ETNA_ML_V7_KPC_CAP -u ETNA_ML_V7_TILE_H -u ETNA_ML_SHARE_INPUT_TRANSPOSE -u ETNA_ML_V7_TILE_FIT_MAX_IC
       -u ETNA_ML_V7_TILE_FIT_ALWAYS -u ETNA_ML_NO_FLUSH_INDEPENDENT -u JB_DECODE_Q16 -u JB_DECODE_COEF -u JB_KV16
       -u JB_HEAD8 -u JB_SERVE_REF_CHUNK -u JB_OFFLINE_FILL
       ETNA_ML_KEEP_IMAGE_CACHE=1 ETNA_ML_V7_TILE_FIT=262144 ETNA_ML_EXACT_BO=1 ETNA_ML_CACHED_COEFFS=1
       ETNA_ML_SHARE_TENSORS=1 OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5 OMP_WAIT_POLICY=active)
A135=("$J/real-135m" "$J/aux-135m/model.jba" "$J/aux-135m/gpl3.jbp0")
A17=("$J/real-1p7b-split4" "$J/aux-1p7b/model.jba" "$J/aux-1p7b/gpl3.jbp0")
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')

fail() { # LABEL WHY
   echo "STOPPED at $1: $2 (see $RD and PROGRESS.md)"
   scripts/progress llm-zero-readout-ladder FAILED "stopped at $1: $2; $RD"
   exit 1
}

check() { # LABEL RC
   local w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
   echo "== $1 rc=$2 kernel_warnings=$w"
   if [ "$2" -ne 0 ] || [ -e runs/STOP ] || [ "$w" -ne 0 ]; then
      fail "$1" "rc=$2 kernel_warnings=$w"
   fi
   if grep -q '"same_as_rep0": false' "$RD/$1.stdout"; then fail "$1" "a repeat's logits differ from the first's"; fi
}

run() { # LABEL DEADLINE BIN ARGS...
   local label=$1 dl=$2 bin=$3; shift 3
   echo "== $label: MemAvailable $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB"
   "${CLEAN[@]}" NPU_DEADLINE=$dl scripts/npu-attempt "$label" -- "$bin" --npu "$@" > "$RD/$label.stdout" 2>&1
   check "$label" $?
   grep -E '^loaded|^chunk' "$RD/$label.stdout" | cut -c1-260
}

same() { # LABEL A B
   cmp -s "$2" "$3" || fail "$1" "logits $(basename "$2") differ from $(basename "$3")"
   echo "== $1: logits $(basename "$2") bit-identical to $(basename "$3")"
}

scripts/progress llm-zero-readout-ladder STARTING "llm/l3/zero-readout-ladder.sh (jb_prefill $NEWSHA --readout zero): $RD"
run Z1-135m-old-all 240 "$OLD" --all --repeat 2 --out "$RD/z1.f32" "${A135[@]}"
run Z2-135m-copy-all 240 "$NEW" --readout copy --all --repeat 2 --out "$RD/z2.f32" "${A135[@]}"
same Z2-135m-copy-all "$RD/z2.f32" "$RD/z1.f32"
run Z3-135m-zero-all 240 "$NEW" --readout zero --all --repeat 2 --out "$RD/z3.f32" "${A135[@]}"
same Z3-135m-zero-all "$RD/z3.f32" "$RD/z1.f32"
run Z4-135m-copy-time 240 "$NEW" --readout copy --repeat 5 "${A135[@]}"
run Z5-135m-zero-time 240 "$NEW" --readout zero --repeat 5 "${A135[@]}"
run Z6-1p7b-copy-all 1500 "$NEW" --readout copy --all --out "$RD/z6.f32" "${A17[@]}"
run Z7-1p7b-zero-all 1500 "$NEW" --readout zero --all --out "$RD/z7.f32" "${A17[@]}"
same Z7-1p7b-zero-all "$RD/z7.f32" "$RD/z6.f32"
run Z8-1p7b-copy-time 1500 "$NEW" --readout copy --repeat 3 "${A17[@]}"
run Z9-1p7b-zero-time 1500 "$NEW" --readout zero --repeat 3 "${A17[@]}"
# steady state = every repeat after the first: median wall / steps / read-out / glue per chunk
python3 - "$RD" > "$RD/timing.txt" <<'PY'
import json, statistics as st, sys, os
rd = sys.argv[1]
for lab in ["Z4-135m-copy-time", "Z5-135m-zero-time", "Z8-1p7b-copy-time", "Z9-1p7b-zero-time"]:
    reps = [json.loads(l) for l in open(os.path.join(rd, lab + ".stdout")) if l.startswith('{"rep"')][1:]
    m = {k: st.median(r[k] for r in reps) for k in ("wall_ms", "steps_ms", "readout_ms", "glue_ms")}
    print(f"{lab:20s} wall {m['wall_ms']:7.1f}  steps {m['steps_ms']:6.1f}  readout {m['readout_ms']:6.1f}  "
          f"glue {m['glue_ms']:7.1f} ms  ({len(reps)} repeats)")
PY
cat "$RD/timing.txt"
scripts/progress llm-zero-readout-ladder DONE "all rungs passed: $RD; $(tr '\n' ';' < "$RD/timing.txt" | tr -s ' ')"
echo "ALL PASSED: $RD"
