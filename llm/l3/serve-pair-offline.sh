#!/usr/bin/env bash
# serve-pair-offline.sh (2026-12-01, CPU only, no OK needed): jb_prefill --serve with and without --pair on the CPU
# reference (--ref, JB_SERVE_REF_CHUNK=1: chunks too), driven by offset_serve_test.py (slot 0: 600 tokens = a pair at
# p0 0 / 256; slot 1: 400 tokens = a pair at 0 / 256; slot 1 + 190: a shifted single chunk; slot 0 continued).
# Greedy decoding: the generated ids must be identical, and the --pair server must log chunk pairs.
# Usage: llm/l3/serve-pair-offline.sh BIN RUN_DIR
set -u
BIN=$(realpath "$1"); RD=$2
K=/home/jordan/alta-npu
J=/home/jordan/Documents/AI_Projects/npu-llm/models/jb
TOK=$J/aux-135m/gpl3-1400.i32
mkdir -p "$RD"
export OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5 JB_SERVE_REF_CHUNK=1 JB_MLOCK=0
for mode in single pair; do
  SK=$RD/serve-$mode.sock
  extra=(); [ $mode = pair ] && extra=(--pair)
  "$BIN" --ref --serve "$SK" --slots 1024,600 --max-s 600 "${extra[@]}" "$J/real-135m" "$J/aux-135m/model.jba" \
     > "$RD/serve-$mode.stdout" 2>&1 &
  pid=$!
  for _ in $(seq 1 240); do [ -S "$SK" ] && grep -q '^ready' "$SK.status" 2>/dev/null && break; sleep 0.5; done
  timeout 900 python3 "$K/llm/l3/offset_serve_test.py" "$SK" "$TOK" > "$RD/client-$mode.txt" 2>&1
  echo "client $mode rc=$?"
  sleep 1; kill $pid 2>/dev/null; wait $pid 2>/dev/null
done
a=$(grep '^RESULT' "$RD/client-single.txt"); b=$(grep '^RESULT' "$RD/client-pair.txt")
np=$(grep -c 'chunk pair at' "$RD/serve-pair.stdout"); ns=$(grep -c 'chunk pair at' "$RD/serve-single.stdout")
echo "pairs logged: single $ns, pair $np"
grep -h '^{"step"' "$RD/client-pair.txt" | cut -c1-160
if [ -n "$a" ] && [ "$a" = "$b" ] && [ "$np" -ge 2 ] && [ "$ns" = 0 ]; then
  echo "PASS serve --pair: generated ids identical to the single-chunk server, $np pairs used"
  echo "PASS serve --pair = single ($np pairs)" >> "$RD/VERDICT.txt"; exit 0
fi
echo "FAIL serve --pair (single: ${a:0:80} / pair: ${b:0:80})"
echo "FAIL serve --pair" >> "$RD/VERDICT.txt"; exit 1
