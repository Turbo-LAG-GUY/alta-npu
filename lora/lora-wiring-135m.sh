#!/usr/bin/env bash
# lora-wiring-135m.sh (2026-12-02, planner LoRA step 4; CPU only, no NPU, no OK needed): the engine's LoRA side path
# wired right? On the 135M (the 1.7B CPU reference needs ~2 GB: it thrashed next to the other sessions) with a random
# q / v test adapter (fake_adapter.py --ratio 0.1: delta ~0.1 x the weights' output; AD=FILE for another), --ref = the
# NPU's arithmetic on the CPU.
#   W1 --offset-test 64 on planner turns, with and without the adapter (--out): with it, chunk vs decode must agree
#      about as well as without (both paths add the side path), and far better than a chunk without the adapter.
#      (Strength sweep 2026-12-02: up to 0.25 x chunk vs decode stays at the base noise while the adapter moves the
#      logits 60-100x more; a 0.5 x random adapter scrambles the model (top-1 vs base 16%) and its activations leave
#      the 8-bit steps' calibrated ranges: chunk vs decode KL 0.09. Not a wiring effect.)
#   W2 --serve, adapter on slot 1 (JB_SERVE_REF_CHUNK=2: prompts as chunks): slot 0's greedy ids = a server without
#      --lora (nothing leaks), slot 1's differ; SAVE in slot 1 -> LOAD refused in slot 0, accepted in slot 1
#   W3 the same server with CHUNK=0 (prompts through decode): slot 1's ids vs W2's (chunk vs decode prefill)
# Usage: lora/lora-wiring-135m.sh BIN RUN_DIR
set -u
B=$(realpath "$1"); RD=$2
AI=/home/jordan/Documents/AI_Projects; PY=$AI/.venv/bin/python; L=/home/jordan/alta-npu/lora
J=$AI/npu-llm/models/jb; AD=${AD:-$J/lora/test-fake-135m-0.1.jba}; TOK=$AI/npu-llm/lora/planner-turns.i32
mkdir -p "$RD/kv"; chmod 700 "$RD/kv"
export OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5 JB_MLOCK=0
for w in none lora; do
  extra=(); [ $w = lora ] && extra=(--lora "$AD")
  "$B" --ref --offset-test 64 --tokens "$TOK" --out "$RD/off-$w" "${extra[@]}" "$J/real-135m" "$J/aux-135m/model.jba" \
     > "$RD/off-$w.stdout" 2>&1 || echo "offset-test $w failed rc=$?"
done
serve() {  # name, chunk mode, extra args
  local SK=${XDG_RUNTIME_DIR:-/tmp}/lora-wiring-$1.sock
  JB_SERVE_REF_CHUNK=$2 "$B" --ref --serve "$SK" --slots 1024,600 --kv-dir "$RD/kv" --max-s 900 "${@:3}" \
     "$J/real-135m" "$J/aux-135m/model.jba" > "$RD/serve-$1.stdout" 2>&1 &
  local pid=$!
  for _ in $(seq 1 240); do [ -S "$SK" ] && grep -q '^ready' "$SK.status" 2>/dev/null && break; sleep 0.5; done
  timeout 1200 $PY "$L/slot_test.py" "$SK" "$RD/serve-$1.json" --kv > "$RD/client-$1.txt" 2>&1 || echo "client $1 rc=$?"
  sleep 1; kill $pid 2>/dev/null; wait $pid 2>/dev/null
}
serve plain 2
serve lora 2 --lora "$AD@1"
serve lora-dec 0 --lora "$AD@1"
$PY - "$RD" <<'PY'
import json, sys
import numpy as np
rd = sys.argv[1]
T, V = 256, 49152
def lg(n):                                       # memory-mapped: the board is short of RAM
    return np.memmap("%s/off-%s.f32" % (rd, n), np.float32, "r", shape=(T, V))
def lsm(x):
    x = x.astype(np.float64)
    x -= x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))
def kl(p_lg, q_lg):
    k = a1 = 0.0
    for i in range(0, T, 16):                     # 16 rows at a time
        lp, lq = lsm(p_lg[i:i + 16]), lsm(q_lg[i:i + 16])
        k += float((np.exp(lp) * (lp - lq)).sum())
        a1 += float((lp.argmax(1) == lq.argmax(1)).sum())
    return k / T, a1 / T
out, ok = [], True
for p0 in ("p64", "p0"):
    dl, cl, dn, cn = (lg("%s.%s-%s" % (w, s, p0)) for w, s in (("lora", "decode"), ("lora", "chunk"),
                                                             ("none", "decode"), ("none", "chunk")))
    a, b, c, d = kl(dl, cl), kl(dn, cn), kl(dl, dn), kl(dl, cn)
    out.append("W1 %s: chunk vs decode KL %.4f / top-1 %.1f%% with the adapter, %.4f / %.1f%% without; the adapter "
               "moves decode by KL %.3f (top-1 %.1f%%); a chunk without it vs decode with it: KL %.3f" % (
                   p0, a[0], 100 * a[1], b[0], 100 * b[1], c[0], 100 * c[1], d[0]))
    ok &= a[0] < 3 * b[0] + 0.005 and d[0] > 5 * a[0]
r = {n: json.load(open("%s/serve-%s.json" % (rd, n))) for n in ("plain", "lora", "lora-dec")}
s0 = r["plain"]["ids"]["0"] == r["lora"]["ids"]["0"]
s1 = sum(x != y for x, y in zip(r["plain"]["ids"]["1"], r["lora"]["ids"]["1"]))
cd = sum(x == y for x, y in zip(r["lora"]["ids"]["1"], r["lora-dec"]["ids"]["1"]))
n = len(r["lora"]["ids"]["1"])
paths = set(r["lora"]["paths"]["1"]) | set(r["lora"]["paths"]["0"])
sl = r["lora"].get("saveload", {})
okc = sl.get("save1", "").startswith("OK") and sl.get("load_into_0", "").startswith("ERR") and \
      sl.get("load_into_1", "").startswith("OK")
pl = r["plain"].get("saveload", {})
out.append("W2 slot 0 ids with an adapter on slot 1 = the plain server's: %s; slot 1 differs from plain in %d / %d; "
           "prompt paths %s; info lora %s" % (s0, s1, n, sorted(paths), r["lora"]["info"].get("lora")))
out.append("W2 SAVE / LOAD: %s (plain server: load into 0 %s)" % (sl, pl.get("load_into_0")))
out.append("W3 slot 1 greedy ids, chunk prefill = decode prefill: %d / %d" % (cd, n))
ok &= s0 and s1 >= n - 1 and okc and pl.get("load_into_0", "").startswith("OK") and all(p.startswith("cpu-chunk") for p in paths)
out.append("%s lora wiring 135M" % ("PASS" if ok else "FAIL"))
print("\n".join(out))
open(rd + "/VERDICT.txt", "a").write("\n".join(out) + "\n")
PY
