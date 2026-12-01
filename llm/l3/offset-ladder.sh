#!/usr/bin/env bash
# offset-ladder.sh (2026-11-26, LLM engine for the Alta Chat agent): OFFSET CHUNKS + CACHE SLOTS on the NPU.
# RAN 2026-11-26 with Jordan's OK: 7/7 PASS (runs/llm-offset-ladder-20261126-214130). The 1.7B rungs' timings are
# not valid (the board was in swap); their logits checks are.
# jb_prefill 5947e6ad = 4bfd0dc8 + chunk(p0): a 256-token chunk at any position (RoPE from p0+1, attention over the
# cache's 0..p0 + its own rows, K / V stored at p0+1..), --serve runs every 256 new tokens as an NPU chunk wherever
# they fall (was: positions 0..256 only, the rest CPU decode at ~250 ms per token on the 1.7B), --slots N0,N1,.. +
# "SLOT k". The NPU jobs are the SAME as the proven chunk path (same packs, same input shapes): only CPU glue changed.
# CPU checks before (scratchpad offt/): --ref --all logits byte-identical to 4bfd0dc8; --ref --offset-test (135M):
# p0=256 KL 0.010 / top-1 94.1%, p0=600 KL 0.011 / 93.4% vs p0=0 KL 0.026 / 92.2% (fp16 cache the same); serve loop
# (--ref, JB_SERVE_REF_CHUNK=1, slots 1024,600): greedy tokens = decode-only's (7 of 12 / 12 of 12 / 11 of 11 incl.
# the shifted chunk near a slot's end), slot 0's prefix kept while slot 1 is used.
#   O1 135M --all: logits must equal share-ladder S1's (default path unchanged on the NPU)
#   O2 135M --offset-test 256   O3 135M --offset-test 600: chunk vs decode KL <= max(2 x p0=0's, 0.05), top-1 >= 85%
#   O4 135M --serve --slots 1024,600 + offset_serve_test.py: chunks used (step 1 >= 2, step 3 = 1 shifted), slot 0's
#      prefix reused after slot 1 (step 4: 40 new tokens)
#   O5 1.7B --all: logits must equal share-ladder S3's
#   O6 1.7B --offset-test 256   O7 1.7B --offset-test 700 (as O2 / O3)
# Stops at a failure, a mismatch, STOP or a kernel WARNING.
# Usage: systemd-run --user --unit=alta-llm-offset --collect llm/l3/offset-ladder.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
JP=$AI/npu-llm/bin/jb_prefill-5947e6ad
J=$AI/npu-llm/models/jb
TOK=$J/aux-135m/gpl3-1400.i32                    # SmolLM2 tokenizer (all sizes): <|im_start|> + "user\n" + GPL-3
SH=$K/runs/llm-share-ladder-20261125-034154
RD=$K/runs/llm-offset-ladder-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"
cd "$K" || exit 1
if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running: close it first (it can land on the NPU)"; exit 1; fi
[ "$(sha256sum "$JP" | cut -c1-8)" = 5947e6ad ] || { echo "jb_prefill is not 5947e6ad"; exit 1; }
[ -z "${LD_PRELOAD:-}" ] || { echo "LD_PRELOAD is set"; exit 1; }
for f in s1-logits.f32 s3-logits.f32; do [ -s "$SH/$f" ] || { echo "missing $SH/$f"; exit 1; }; done
[ -s "$TOK" ] || { echo "missing $TOK"; exit 1; }
CLEAN=(env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_CS_BARRIER_REG_BUDGET -u ETNA_ML_AXI_SRAM
       -u ETNA_ML_V7_KPC_CAP -u ETNA_ML_V7_TILE_H -u ETNA_ML_SHARE_INPUT_TRANSPOSE -u ETNA_ML_V7_TILE_FIT_MAX_IC
       -u ETNA_ML_V7_TILE_FIT_ALWAYS -u ETNA_ML_NO_FLUSH_INDEPENDENT -u JB_DECODE_Q16 -u JB_DECODE_COEF -u JB_KV16
       -u JB_HEAD8 -u JB_SERVE_REF_CHUNK
       ETNA_ML_KEEP_IMAGE_CACHE=1 ETNA_ML_V7_TILE_FIT=262144 ETNA_ML_EXACT_BO=1 ETNA_ML_CACHED_COEFFS=1
       ETNA_ML_SHARE_TENSORS=1 OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5)
DEC135=(JB_DECODE_COEF=1 JB_KV16=1)               # as the app's 135M engine
DEC17=(JB_DECODE_COEF=1 JB_KV16=1 JB_HEAD8=1)     # as the app's 1.7B engine
A135=("$J/real-135m" "$J/aux-135m/model.jba")
A17=("$J/real-1p7b-split4" "$J/aux-1p7b/model.jba")
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')

fail() { # LABEL WHY
   echo "STOPPED at $1: $2 (see $RD and PROGRESS.md)"
   scripts/progress llm-offset-ladder FAILED "stopped at $1: $2; $RD"
   exit 1
}

check() { # LABEL RC
   local w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
   echo "== $1 rc=$2 kernel_warnings=$w"
   if [ "$2" -ne 0 ] || [ -e runs/STOP ] || [ "$w" -ne 0 ]; then
      fail "$1" "rc=$2 kernel_warnings=$w"
   fi
}

run() { # LABEL DEADLINE [VAR=VALUE ...] -- ARGS...
   local label=$1 dl=$2 extra=(); shift 2
   while [ "$1" != -- ]; do extra+=("$1"); shift; done
   shift
   echo "== $label: MemAvailable $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB"
   "${CLEAN[@]}" "${extra[@]}" NPU_DEADLINE=$dl scripts/npu-attempt "$label" -- "$JP" --npu "$@" > "$RD/$label.stdout" 2>&1
   check "$label" $?
   grep -E '^loaded|^chunk|^offset-test' "$RD/$label.stdout" | cut -c1-300
}

same() { # LABEL A B
   cmp -s "$2" "$3" || fail "$1" "logits differ from $(basename "$3")"
   echo "== $1: logits bit-identical to share-ladder $(basename "$3")"
}

offset_ok() { # LABEL P: the offset chunk's KL <= max(2 x p0=0's, 0.05) and top-1 >= 85%
   python3 - "$RD/$1.stdout" "$2" <<'PY' || fail "$1" "offset chunk outside the bounds (see $1.stdout)"
import json, sys
r = {d["test"]: d for d in (json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"test"'))}
o, z = r.get("chunk p0=%s" % sys.argv[2]), r.get("chunk p0=0")
ok = bool(o and z) and o["kl_mean"] <= max(2 * z["kl_mean"], 0.05) and o["top1"] >= 0.85
print("== offset p0=%s: KL %.4g top-1 %.3f (p0=0: KL %.4g top-1 %.3f) -> %s" % (sys.argv[2], o["kl_mean"], o["top1"],
      z["kl_mean"], z["top1"], "PASS" if ok else "FAIL") if o and z else "== missing results")
sys.exit(0 if ok else 1)
PY
}

scripts/progress llm-offset-ladder STARTING "llm/l3/offset-ladder.sh: $RD"
run LLMO-O1-135m-all 240 -- --all --out "$RD/o1-logits.f32" "${A135[@]}" "$J/aux-135m/gpl3.jbp0"
same LLMO-O1-135m-all "$RD/o1-logits.f32" "$SH/s1-logits.f32"
run LLMO-O2-135m-off256 300 "${DEC135[@]}" -- --offset-test 256 --tokens "$TOK" "${A135[@]}"
offset_ok LLMO-O2-135m-off256 256
run LLMO-O3-135m-off600 300 "${DEC135[@]}" -- --offset-test 600 --tokens "$TOK" "${A135[@]}"
offset_ok LLMO-O3-135m-off600 600

# O4: the serving loop on the NPU (engine via npu-attempt in the background, the test client, QUIT ends it)
SK=${XDG_RUNTIME_DIR:-/tmp}/alta-chat/offset-ladder.sock
mkdir -p "$(dirname "$SK")"
rm -f "$SK"
echo "== LLMO-O4-135m-serve: MemAvailable $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB"
"${CLEAN[@]}" "${DEC135[@]}" NPU_DEADLINE=600 scripts/npu-attempt LLMO-O4-135m-serve -- "$JP" --npu --serve "$SK" \
   --slots 1024,600 --max-s 480 "${A135[@]}" > "$RD/LLMO-O4-135m-serve.stdout" 2>&1 &
EP=$!
for i in $(seq 240); do [ -S "$SK" ] && break; sleep 0.5; done
timeout 400 python3 llm/l3/offset_serve_test.py "$SK" "$TOK" > "$RD/o4-client.txt" 2>&1
CRC=$?
wait $EP
check LLMO-O4-135m-serve $?
[ $CRC -eq 0 ] || fail LLMO-O4-135m-serve "client rc=$CRC"
grep -E '^\{"step"' "$RD/o4-client.txt" | cut -c1-200
python3 - "$RD/o4-client.txt" <<'PY' || fail LLMO-O4-135m-serve "the serving loop did not use offset chunks / slots as expected"
import json, sys
st = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"step"')]
ok = len(st) == 4 and int(st[0]["prefill"][3]) >= 2 and st[0]["prefill"][1].startswith("npu-chunk") \
     and int(st[2]["prefill"][3]) == 1 and int(st[3]["prefill"][2]) == 40
print("== O4 serving loop:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

run LLMO-O5-1p7b-all 1500 -- --all --out "$RD/o5-logits.f32" "${A17[@]}" "$J/aux-1p7b/gpl3.jbp0"
same LLMO-O5-1p7b-all "$RD/o5-logits.f32" "$SH/s3-logits.f32"
run LLMO-O6-1p7b-off256 1800 "${DEC17[@]}" -- --offset-test 256 --tokens "$TOK" "${A17[@]}"
offset_ok LLMO-O6-1p7b-off256 256
run LLMO-O7-1p7b-off700 2400 "${DEC17[@]}" -- --offset-test 700 --tokens "$TOK" "${A17[@]}"
offset_ok LLMO-O7-1p7b-off700 700
scripts/progress llm-offset-ladder DONE "all rungs passed: $RD"
echo "ALL PASSED: $RD"
