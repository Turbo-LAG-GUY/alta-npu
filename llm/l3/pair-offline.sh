#!/usr/bin/env bash
# pair-offline.sh (2026-12-01, CPU + fake NPU only, no OK needed): offline checks of jb_prefill's paired chunks
# (chunk_pair: two 256-token chunks interleaved so the CPU glue of one overlaps the NPU step of the other).
#   S1 --ref --all on the gpl3 prompt: logits = d56b97d3's ref.f32 (the serial chunk() refactor changes nothing)
#   S2 fake NPU, JB_OFFLINE_FILL=1, --readout copy / zero: = ref.f32 (the read-out paths unchanged)
#   S3 fake NPU, no fill, --readout copy: logits = d56b97d3's new-copy.f32 and every fake submit byte-identical to
#      the app's d56b97d3 run the same way (same env): the NPU is asked exactly the same work
#   P1 --ref --pair-test 0 --all --repeat 2: pair = serial (logits hashes + cache rows)
#   P2 fake NPU + fill --pair-test 0 --all: pair = serial, and the same hashes as P1
#   P3 / P4 the same at P = 300 (offset pair: prefix from decode)
#   P5 / P6 the app's settings: fp16 cache (JB_KV16=1), and on the fake NPU --readout zero (the serial chunks read the
#      NPU's buffers in place, the pair copies them out: both read-outs in one process), P = 300
# Usage: llm/l3/pair-offline.sh BIN [MODEL=135m|1p7b]
set -u
BIN=$(realpath "$1"); MODEL=${2:-135m}
K=/home/jordan/alta-npu
J=/home/jordan/Documents/AI_Projects/npu-llm/models/jb
OLD=$K/runs/offline-zero-readout-20261130-230213
APP=/home/jordan/Documents/AI_Projects/npu-llm/bin/jb_prefill-d56b97d3   # the Alta Chat engine
TOK=$J/aux-135m/gpl3-1400.i32                    # SmolLM2 135M and 1.7B share the tokenizer
if [ "$MODEL" = 135m ]; then A=("$J/real-135m" "$J/aux-135m/model.jba"); PR=$J/aux-135m/gpl3.jbp0
else A=("$J/real-1p7b-split4" "$J/aux-1p7b/model.jba"); PR=$J/aux-1p7b/gpl3.jbp0; fi
RD=$K/runs/offline-pair-$MODEL-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"; cd "$RD" || exit 1
echo "bin $(sha256sum "$BIN" | cut -c1-8) model $MODEL" > meta.txt
OFF=$K/llm/l3/jb_prefill_offline.sh
export ETNA_ML_KEEP_IMAGE_CACHE=1 ETNA_ML_V7_TILE_FIT=262144 ETNA_ML_EXACT_BO=1 ETNA_ML_CACHED_COEFFS=1 \
       ETNA_ML_SHARE_TENSORS=1 OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5
fail=0
ok() { echo "PASS $1"; echo "PASS $1" >> VERDICT.txt; }
bad() { echo "FAIL $1"; echo "FAIL $1" >> VERDICT.txt; fail=1; }
same() { [ "$(sha256sum < "$2" | cut -c1-64)" = "$(sha256sum < "$3" | cut -c1-64)" ] && ok "$1" || bad "$1 ($2 vs $3)"; }
pairok() { # LABEL STDOUT: every repeat identical
   if grep -q '"identical": true' "$2" && ! grep -q '"identical": false' "$2"; then ok "$1"; else bad "$1"; fi; }
hashes() { grep -h '^{"rep"' "$1" | head -1 | python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d["logits_a"], d["logits_b"], d["cache"])'; }

if [ "$MODEL" = 135m ]; then
  "$BIN" --ref --all --out s1-ref.f32 "${A[@]}" "$PR" > s1-ref.stdout 2>&1
  same "S1 ref = d56b97d3 ref" s1-ref.f32 "$OLD/ref.f32"
  JB_OFFLINE_FILL=1 "$OFF" "$RD/s2-fill-copy" "$BIN" "${A[@]}" "$PR" --all --readout copy --out "$RD/s2-fill-copy.f32" > /dev/null
  same "S2 fill copy = ref" s2-fill-copy.f32 "$OLD/ref.f32"
  JB_OFFLINE_FILL=1 "$OFF" "$RD/s2-fill-zero" "$BIN" "${A[@]}" "$PR" --all --readout zero --out "$RD/s2-fill-zero.f32" > /dev/null
  same "S2 fill zero = ref" s2-fill-zero.f32 "$OLD/ref.f32"
  "$OFF" "$RD/s3-copy" "$BIN" "${A[@]}" "$PR" --all --readout copy --out "$RD/s3-copy.f32" > /dev/null
  same "S3 fake copy = d56b97d3 new-copy" s3-copy.f32 "$OLD/new-copy.f32"
  # the app's engine under the SAME environment (the 11-30 run's dumps were made with other ETNA_ML_* settings, so their
  # buffer addresses differ in 6 bytes per submit; 2026-12-01 first run)
  "$OFF" "$RD/s3-d56b97d3" "$APP" "${A[@]}" "$PR" --all --readout copy --out "$RD/s3-d56b97d3.f32" > /dev/null
  n=0; d=0
  for f in s3-d56b97d3/shim_submit_*.stream; do
    n=$((n + 1)); cmp -s "$f" "s3-copy/$(basename "$f")" || d=$((d + 1))
  done
  [ "$n" -gt 0 ] && [ "$d" = 0 ] && [ "$(ls s3-copy/shim_submit_*.stream | wc -l)" = "$n" ] && ok "S3 $n fake submits byte-identical to d56b97d3" \
    || bad "S3 submits: $d of $n differ from d56b97d3"
fi
"$BIN" --ref --pair-test 0 --tokens "$TOK" --all --repeat 2 "${A[@]}" > p1-ref.stdout 2>&1
pairok "P1 ref pair P=0 = serial" p1-ref.stdout
JB_OFFLINE_FILL=1 "$OFF" "$RD/p2-fill" "$BIN" "${A[@]}" --pair-test 0 --tokens "$TOK" --all > /dev/null
pairok "P2 fake NPU + fill pair P=0 = serial" p2-fill/stdout.txt
[ "$(hashes p1-ref.stdout)" = "$(hashes p2-fill/stdout.txt)" ] && ok "P2 hashes = P1 (fake NPU path = CPU reference)" || bad "P2 hashes vs P1"
"$BIN" --ref --pair-test 300 --tokens "$TOK" --all "${A[@]}" > p3-ref.stdout 2>&1
pairok "P3 ref pair P=300 = serial" p3-ref.stdout
JB_OFFLINE_FILL=1 "$OFF" "$RD/p4-fill" "$BIN" "${A[@]}" --pair-test 300 --tokens "$TOK" --all > /dev/null
pairok "P4 fake NPU + fill pair P=300 = serial" p4-fill/stdout.txt
[ "$(hashes p3-ref.stdout)" = "$(hashes p4-fill/stdout.txt)" ] && ok "P4 hashes = P3" || bad "P4 hashes vs P3"
JB_KV16=1 "$BIN" --ref --pair-test 300 --tokens "$TOK" --all "${A[@]}" > p5-ref-kv16.stdout 2>&1
pairok "P5 ref pair P=300 kv16 = serial" p5-ref-kv16.stdout
JB_KV16=1 JB_OFFLINE_FILL=1 "$OFF" "$RD/p6-fill-kv16-zero" "$BIN" "${A[@]}" --readout zero --pair-test 300 --tokens "$TOK" \
   --all > /dev/null
pairok "P6 fake NPU + fill, kv16, --readout zero, pair P=300 = serial" p6-fill-kv16-zero/stdout.txt
[ "$(hashes p5-ref-kv16.stdout)" = "$(hashes p6-fill-kv16-zero/stdout.txt)" ] && ok "P6 hashes = P5" || bad "P6 hashes vs P5"
grep -h '^pair ' p1-ref.stdout p2-fill/stdout.txt p3-ref.stdout p4-fill/stdout.txt p5-ref-kv16.stdout \
   p6-fill-kv16-zero/stdout.txt | cut -c1-220
[ "$fail" = 0 ] && echo "ALL PASS: $RD" || echo "FAILURES: $RD"
exit $fail
