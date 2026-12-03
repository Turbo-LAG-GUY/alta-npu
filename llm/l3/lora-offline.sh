#!/usr/bin/env bash
# lora-offline.sh (2026-12-02, planner LoRA step 4; CPU only, no NPU, no OK needed): the LoRA side-path build NEW
# without an adapter must give the same bits as OLD (the app's engine), on the 135M CPU reference:
#   R1 --all logits of the gpl3 prompt chunk (byte compare)
#   R2 --offset-test 300 (decode 0..556, chunks at p0 300 and 0 vs decode): the KL / top-1 lines
#   R3 --serve with and without --pair (serve-pair-offline.sh's client: 2 slots, pairs, a shifted chunk, greedy):
#      the RESULT line of NEW = OLD's
# Usage: llm/l3/lora-offline.sh OLD_BIN NEW_BIN RUN_DIR
set -u
OLD=$(realpath "$1"); NEW=$(realpath "$2"); RD=$3
K=/home/jordan/alta-npu
J=/home/jordan/Documents/AI_Projects/npu-llm/models/jb
# serve-pair-offline.sh puts its sockets in RUN_DIR/serve-*/: a Unix socket path must stay under 108 bytes
[ $(realpath -m "$RD" | wc -c) -le 75 ] || { echo "RUN_DIR path too long for the serve sockets (keep it <= 75)"; exit 2; }
mkdir -p "$RD"
export OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5 JB_MLOCK=0
fail=0
v() { echo "$1" | tee -a "$RD/VERDICT.txt"; case $1 in FAIL*) fail=1 ;; esac; }
for w in old new; do
  B=$OLD; [ $w = new ] && B=$NEW
  "$B" --ref --all --out "$RD/all-$w.f32" "$J/real-135m" "$J/aux-135m/model.jba" "$J/aux-135m/gpl3.jbp0" \
     > "$RD/all-$w.stdout" 2>&1
  "$B" --ref --offset-test 300 --tokens "$J/aux-135m/gpl3-1400.i32" "$J/real-135m" "$J/aux-135m/model.jba" \
     > "$RD/offset-$w.stdout" 2>&1
  "$K/llm/l3/serve-pair-offline.sh" "$B" "$RD/serve-$w" > "$RD/serve-$w.log" 2>&1
done
cmp -s "$RD/all-old.f32" "$RD/all-new.f32" && [ -s "$RD/all-new.f32" ] && v "PASS R1 --all logits identical" \
  || v "FAIL R1 --all logits differ"
a=$(grep -E 'KL|top-1' "$RD/offset-old.stdout"); b=$(grep -E 'KL|top-1' "$RD/offset-new.stdout")
[ -n "$a" ] && [ "$a" = "$b" ] && v "PASS R2 offset-test lines identical" || v "FAIL R2 offset-test differs"
for m in single pair; do
  a=$(grep '^RESULT' "$RD/serve-old/client-$m.txt"); b=$(grep '^RESULT' "$RD/serve-new/client-$m.txt")
  [ -n "$a" ] && [ "$a" = "$b" ] && v "PASS R3 serve $m: generated ids identical" || v "FAIL R3 serve $m differs"
done
grep -h 'PASS\|FAIL' "$RD/serve-new/VERDICT.txt" | sed 's/^/  new: /'
exit $fail
