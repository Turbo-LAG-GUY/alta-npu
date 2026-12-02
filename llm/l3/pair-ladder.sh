#!/usr/bin/env bash
# pair-ladder.sh (2026-12-01, NEEDS Jordan's OK for the NPU): jb_prefill paired chunks on the NPU (chunk_pair: two
# 256-token chunks interleaved step by step, the CPU glue of one while the NPU runs the other's step; the PS3 / Cell
# double-buffering idea). Offline (runs/offline-pair-135m-*): pair = serial bit for bit on the CPU reference and the
# fake NPU (P = 0 and 300, all logits rows, cache rows poisoned first); the fake NPU gets the serial run's 120 command
# streams, each twice in a row (A_i, B_i), nothing else; the serving loop with --pair = without (greedy ids).
# What is new for the NPU: the same job twice back to back (other input data). Shapes, packs, env: as the app's.
#   Q1 135M --pair-test 0 --all             pair = serial (every logits row + cache rows)
#   Q2 135M --pair-test 300 --all           offset pair = serial
#   Q3 135M --pair-test 0 --repeat 5        timing (last-token logits + cache rows checked every repeat)
#   Q4 1.7B --pair-test 0 --repeat 3        pair = serial + timing
#   Q5 1.7B --pair-test 300                 offset pair = serial
#   Q6 135M --serve with / without --pair + offset_serve_test.py: generated ids identical, pairs used
# Env = the app's: NPU_ENV + CPU_ENV (chat/engine.py; no OMP_WAIT_POLICY=active, so the timing is what the chat would
# see), the fp16 cache (JB_KV16=1) and decode from the NPU's weight buffers (JB_DECODE_COEF=1) as its --serve engines,
# JB_HEAD8=1 for the 1.7B as engine.py. Stops at a failure, a mismatch, STOP or a kernel WARNING. ~25 min. Usage:
#   systemd-run --user --unit=alta-llm-pair --collect llm/l3/pair-ladder.sh
# 2026-12-02, for a build whose changes keep every bit (the glue speed-ups): NEWSHA=<build>, REF=<an earlier ladder run>
# (each rung's hashes and Q6's ids must equal that run's), OLDSHA=<its build> (adds Q7: old and new build back to
# back, 135M --pair-test 300, the app's spin count and GOMP_SPINCOUNT=3e7: same hashes, timing). See glue-ladder.sh.
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
NEWSHA=${NEWSHA:-1bbe0063}                        # source llm/l3/jb_prefill-1bbe0063.c (offline 16/16 PASS)
NEW=$AI/npu-llm/bin/jb_prefill-$NEWSHA
REF=${REF:-}                                      # an earlier ladder run whose hashes this one must reproduce
OLDSHA=${OLDSHA:-}                                # with REF: Q7 times jb_prefill-$OLDSHA against the new build
NAME=${NAME:-llm-pair-ladder}
J=$AI/npu-llm/models/jb
TOK=$J/aux-135m/gpl3-1400.i32
RD=$K/runs/$NAME-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"
cd "$K" || exit 1
if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running: close it first (it can land on the NPU)"; exit 1; fi
if pgrep -f 'jb_prefill.*--serve' > /dev/null; then echo "the chat engine is running: stop it first"; exit 1; fi
[ "$(sha256sum "$NEW" | cut -c1-8)" = "$NEWSHA" ] || { echo "$NEW is not $NEWSHA"; exit 1; }
if [ -n "$REF" ]; then
   [ -d "$K/$REF" ] || [ -d "$REF" ] || { echo "REF $REF not found"; exit 1; }
   [ -d "$REF" ] || REF=$K/$REF
fi
if [ -n "$OLDSHA" ]; then
   OLD=$AI/npu-llm/bin/jb_prefill-$OLDSHA
   [ "$(sha256sum "$OLD" | cut -c1-8)" = "$OLDSHA" ] || { echo "$OLD is not $OLDSHA"; exit 1; }
fi
[ -z "${LD_PRELOAD:-}" ] || { echo "LD_PRELOAD is set"; exit 1; }
CLEAN=(env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_CS_BARRIER_REG_BUDGET -u ETNA_ML_AXI_SRAM
       -u ETNA_ML_V7_KPC_CAP -u ETNA_ML_V7_TILE_H -u ETNA_ML_SHARE_INPUT_TRANSPOSE -u ETNA_ML_V7_TILE_FIT_MAX_IC
       -u ETNA_ML_V7_TILE_FIT_ALWAYS -u ETNA_ML_NO_FLUSH_INDEPENDENT -u JB_DECODE_Q16 -u JB_KV16
       -u JB_HEAD8 -u JB_SERVE_REF_CHUNK -u JB_OFFLINE_FILL -u OMP_WAIT_POLICY -u JB_DECODE_COEF
       ETNA_ML_KEEP_IMAGE_CACHE=1 ETNA_ML_V7_TILE_FIT=262144 ETNA_ML_EXACT_BO=1 ETNA_ML_CACHED_COEFFS=1
       ETNA_ML_SHARE_TENSORS=1 OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5 JB_DECODE_COEF=1 JB_KV16=1)
A135=("$J/real-135m" "$J/aux-135m/model.jba")
A17=("$J/real-1p7b-split4" "$J/aux-1p7b/model.jba")
H8=(JB_HEAD8=1)                                    # the 1.7B's int8 head, as chat/engine.py
XENV=()                                            # extra env (Q7: the spin count)
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')

hashes() { # FILE: rep, logits_a, logits_b, cache of every repeat
   python3 -c 'import sys, json
for l in open(sys.argv[1]):
    if l.startswith("{\"rep\""):
        d = json.loads(l); print(d["rep"], d["logits_a"], d["logits_b"], d["cache"])' "$1"
}

fail() { # LABEL WHY
   echo "STOPPED at $1: $2 (see $RD and PROGRESS.md)"
   scripts/progress llm-pair-ladder FAILED "stopped at $1: $2; $RD"
   exit 1
}

check() { # LABEL RC
   local w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
   echo "== $1 rc=$2 kernel_warnings=$w"
   if [ "$2" -ne 0 ] || [ -e runs/STOP ] || [ "$w" -ne 0 ]; then
      fail "$1" "rc=$2 kernel_warnings=$w"
   fi
   if grep -q '"identical": false' "$RD/$1.stdout"; then fail "$1" "the pair's logits / cache rows differ from serial"; fi
   grep -q '"identical": true' "$RD/$1.stdout" || fail "$1" "no pair result"
   if [ -n "$REF" ] && [ -e "$REF/$1.stdout" ]; then
      if [ "$(hashes "$RD/$1.stdout")" = "$(hashes "$REF/$1.stdout")" ]; then
         echo "== $1: every hash = $(basename "$REF")"
      else
         fail "$1" "hashes differ from $(basename "$REF")"
      fi
   fi
}

run() { # LABEL DEADLINE ARGS...
   local label=$1 dl=$2; shift 2
   local e=(); case $label in *1p7b*) e=("${H8[@]}") ;; esac
   echo "== $label: MemAvailable $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB"
   "${CLEAN[@]}" "${e[@]}" "${XENV[@]}" NPU_DEADLINE=$dl scripts/npu-attempt "$label" -- "${BINX:-$NEW}" --npu "$@" \
      > "$RD/$label.stdout" 2>&1
   check "$label" $?
   grep -E '^pair ' "$RD/$label.stdout" | cut -c1-230
}

scripts/progress llm-pair-ladder STARTING "llm/l3/pair-ladder.sh (jb_prefill $NEWSHA chunk_pair): $RD"
run Q1-135m-pair0-all 300 --pair-test 0 --tokens "$TOK" --all "${A135[@]}"
run Q2-135m-pair300-all 300 --pair-test 300 --tokens "$TOK" --all "${A135[@]}"
run Q3-135m-pair0-time 400 --pair-test 0 --tokens "$TOK" --repeat 5 "${A135[@]}"
# the 1.7B needs ~2.5 GB: in swap pressure its timing is meaningless (11-30) and a swap stall can freeze the board
python3 memwatch/memwatch.py preflight --need-mb 2500 > "$RD/preflight-1p7b.txt" 2>&1
pf=$?
cat "$RD/preflight-1p7b.txt"
[ $pf -le 1 ] || fail Q4 "memwatch: not now (danger / thrashing): close Ghidra, browsers, builds, other sessions"
[ $pf = 0 ] || echo "== WARNING: memory is TIGHT (memwatch rc 1): the 1.7B timing may be swap-bound"
run Q4-1p7b-pair0-time 1800 --pair-test 0 --tokens "$TOK" --repeat 3 "${A17[@]}"
run Q5-1p7b-pair300 1800 --pair-test 300 --tokens "$TOK" "${A17[@]}"

# Q6: the serving loop on the NPU, without and with --pair (the app's 135M engine: --readout zero, kv16, decode coef)
for mode in single pair; do
   label=Q6-135m-serve-$mode
   SK=$RD/$label.sock
   extra=(); [ $mode = pair ] && extra=(--pair)
   echo "== $label: MemAvailable $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB"
   "${CLEAN[@]}" NPU_DEADLINE=600 scripts/npu-attempt "$label" -- "$NEW" --npu --readout zero --serve "$SK" \
      --slots 1024,600 --max-s 600 "${extra[@]}" "${A135[@]}" > "$RD/$label.stdout" 2>&1 &
   SPID=$!
   for _ in $(seq 1 240); do [ -S "$SK" ] && grep -q '^ready' "$SK.status" 2>/dev/null && break; sleep 0.5; done
   timeout 400 python3 llm/l3/offset_serve_test.py "$SK" "$TOK" > "$RD/$label-client.txt" 2>&1
   CRC=$?
   wait $SPID
   SRC=$?
   w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
   echo "== $label server rc=$SRC client rc=$CRC kernel_warnings=$w"
   { [ $SRC -eq 0 ] && [ $CRC -eq 0 ] && [ "$w" -eq 0 ] && [ ! -e runs/STOP ]; } || fail "$label" "server rc=$SRC client rc=$CRC warnings=$w"
done
a=$(grep '^RESULT' "$RD/Q6-135m-serve-single-client.txt"); b=$(grep '^RESULT' "$RD/Q6-135m-serve-pair-client.txt")
np=$(grep -c 'chunk pair at' "$RD/Q6-135m-serve-pair.stdout")
{ [ -n "$a" ] && [ "$a" = "$b" ] && [ "$np" -ge 2 ]; } || fail Q6 "serve --pair: ids differ or no pairs ($np)"
echo "== Q6: generated ids identical with --pair ($np pairs)"
grep -h 'chunk pair at' "$RD/Q6-135m-serve-pair.stdout" | cut -c1-200
if [ -n "$REF" ]; then
   r=$(grep '^RESULT' "$REF/Q6-135m-serve-pair-client.txt")
   [ "$b" = "$r" ] || fail Q6 "generated ids differ from $(basename "$REF")"
   echo "== Q6: generated ids = $(basename "$REF")"
fi

# Q7: the old and the new build back to back (same chunk, same env), with the app's spin count and with 3e7
if [ -n "$OLDSHA" ]; then
   for sc in app 3e7; do
      XENV=(); [ $sc = 3e7 ] && XENV=(GOMP_SPINCOUNT=30000000)
      for v in old new; do
         BINX=$NEW; [ $v = old ] && BINX=$OLD
         run Q7-135m-p300-$v-spin$sc 400 --pair-test 300 --tokens "$TOK" --repeat 5 "${A135[@]}"
      done
      [ "$(hashes "$RD/Q7-135m-p300-old-spin$sc.stdout")" = "$(hashes "$RD/Q7-135m-p300-new-spin$sc.stdout")" ] ||
         fail Q7 "old and new build differ (spin $sc)"
      echo "== Q7 spin $sc: old and new build: every hash identical"
   done
   XENV=(); BINX=
fi

python3 - "$RD" > "$RD/timing.txt" <<'PY'
import json, statistics as st, sys, os
rd = sys.argv[1]
labs = ["Q3-135m-pair0-time", "Q4-1p7b-pair0-time"] + sorted(
    f[:-7] for f in os.listdir(rd) if f.startswith("Q7-") and f.endswith(".stdout"))
for lab in labs:
    reps = [json.loads(l) for l in open(os.path.join(rd, lab + ".stdout")) if l.startswith('{"rep"')]
    reps = reps[1:] if len(reps) > 1 else reps       # steady state: after the first repeat
    m = {k: st.median(r[k] for r in reps) for k in ("serial_ms", "pair_ms", "wait_ms", "readout_ms", "submit_ms")}
    print(f"{lab:26s} two chunks: serial {m['serial_ms']:7.1f}  paired {m['pair_ms']:7.1f} ms = "
          f"{m['serial_ms'] / m['pair_ms']:.2f}x  (NPU wait {m['wait_ms']:.1f}, read-out {m['readout_ms']:.1f}, "
          f"submit {m['submit_ms']:.1f} ms; {len(reps)} repeats)")
PY
cat "$RD/timing.txt"
scripts/progress llm-pair-ladder DONE "all rungs passed: $RD; $(tr '\n' ';' < "$RD/timing.txt" | tr -s ' ')"
echo "ALL PASSED: $RD"
