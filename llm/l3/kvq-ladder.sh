#!/usr/bin/env bash
# kvq-ladder.sh (2026-12-09): Alta Chat's compressed-cache context modes (k6v4, JB_KVQ=1) on the NPU.
# RAN 2026-12-10 with Jordan's OK ("Yes, run the NPU ladder", "resume the ladder"): 5/5 PASS, kernel warnings 0
# (runs/llm-kvq-ladder-20261210-050223, 05:02-06:03): K2 bit-identical; K3 decode KL 0.00455 / top-1 96.5%, chunk
# 0.1167 vs half 0.1115; K4 chunk p3800 KL 0.0147 / 94.1% (24.2 s, attention 17.0 s; decode 323 ms per token);
# K5 9 turns, largest prompt 1374 tokens (runs/chat-agent-20261210-054855).
# jb_prefill-sram-1b4c3b81 = build-prefill-sram.sh with JB_SRC=llm/l3/jb_prefill-1b4c3b81.c (52818d8e + the k6v4 cache,
# ~/alta-npu/llm/DESIGN.md "TurboQuant-style KV cache, step 2"). The NPU jobs are the same as the app's engine's: only
# CPU glue changed (the cache store / the attention reads). CPU checks before (all --ref under the NPU guard):
# without JB_KVQ every logit = 52818d8e (offset-test 600, 4 files); with it 1.7B decode KL vs an fp32 cache 4.5e-3 at
# p700, 1.2e-3 at 3800-4056 (vs the half cache), chunk p3800 KL 0.0156 (half 0.0138); --pair-test bit-identical;
# serve / SAVE / LOAD / slots; chat/kvq_chat_check.py: the app's own 4096 command line + classes.
#   K1 1.7B jb_prefill-sram (today's app engine) --offset-test 700 --out: the reference logits
#   K2 1.7B jb_prefill-sram-1b4c3b81, no JB_KVQ, the same: all 4 logit files bit-identical to K1
#   K3 the same with JB_KVQ=1: chunk vs decode within offset-ladder's bounds, and vs K1: decode KL <= 0.01, top-1 >=
#      93%; chunk p700 KL <= 1.5 x K1's + 0.005
#   K4 JB_KVQ=1 --offset-test 3800 (the readme tokens, ~30 min of CPU decode with the NPU lock held): chunks at p0 =
#      3800 (> 1024: never run on the NPU before) and 0 within offset-ladder's bounds
#   K5 the app itself: chat/agent_session.py --backend npu --ctx 4096 --trial-kvq --no-probe-log (the agent session
#      through engine.start -> npu-attempt; the probe runs, its feature log stays off): rc 0, every turn answered
# Stops at a failure, a mismatch, STOP or a kernel WARNING. Then: engine.KVQ_NPU_PROVEN = True (Jordan's call).
# Usage: systemd-run --user --unit=alta-llm-kvq --collect llm/l3/kvq-ladder.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
OLD=$AI/npu-llm/bin/jb_prefill-sram
NEW=$AI/npu-llm/bin/jb_prefill-sram-1b4c3b81
J=$AI/npu-llm/models/jb
TOK=$J/aux-135m/gpl3-1400.i32                    # SmolLM2 tokenizer (all sizes): <|im_start|> + "user\n" + GPL-3
LONG=$AI/npu-llm/runs/kvq-20261209/engine/readme-4400.i32
PY=$AI/.venv/bin/python                          # numpy (system python3 has none)
RD=$K/runs/llm-kvq-ladder-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"
cd "$K" || exit 1
if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running: close it first (it can land on the NPU)"; exit 1; fi
if systemctl --user is-active -q alta-chat-engine; then echo "Alta Chat's engine is running: stop it first"; exit 1; fi
[ "$(sha256sum "$OLD" | cut -c1-8)" = cd7c5b59 ] || { echo "jb_prefill-sram is not cd7c5b59 (52818d8e)"; exit 1; }
[ "$(sha256sum "$NEW" | cut -c1-8)" = 0feec8a7 ] || { echo "jb_prefill-sram-1b4c3b81 is not 0feec8a7"; exit 1; }
[ -z "${LD_PRELOAD:-}" ] || { echo "LD_PRELOAD is set"; exit 1; }
for f in "$TOK" "$LONG" "$PY"; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
CLEAN=(env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_CS_BARRIER_REG_BUDGET -u ETNA_ML_AXI_SRAM
       -u ETNA_ML_V7_KPC_CAP -u ETNA_ML_V7_TILE_H -u ETNA_ML_SHARE_INPUT_TRANSPOSE -u ETNA_ML_V7_TILE_FIT_MAX_IC
       -u ETNA_ML_V7_TILE_FIT_ALWAYS -u ETNA_ML_NO_FLUSH_INDEPENDENT -u JB_DECODE_Q16 -u JB_DECODE_COEF -u JB_KV16
       -u JB_HEAD8 -u JB_SERVE_REF_CHUNK -u JB_KVQ -u JB_KVQ_W
       ETNA_ML_KEEP_IMAGE_CACHE=1 ETNA_ML_V7_TILE_FIT=262144 ETNA_ML_EXACT_BO=1 ETNA_ML_CACHED_COEFFS=1
       ETNA_ML_SHARE_TENSORS=1 OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5 GOMP_SPINCOUNT=30000000)
DEC17=(JB_DECODE_COEF=1 JB_KV16=1 JB_HEAD8=1)     # as the app's 1.7B engine (serve defaults + JB_HEAD8)
A17=("$J/real-1p7b-split4" "$J/aux-1p7b/model.jba")
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')

fail() { # LABEL WHY
   echo "STOPPED at $1: $2 (see $RD and PROGRESS.md)"
   scripts/progress llm-kvq-ladder FAILED "stopped at $1: $2; $RD"
   exit 1
}

check() { # LABEL RC
   local w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
   echo "== $1 rc=$2 kernel_warnings=$w"
   if [ "$2" -ne 0 ] || [ -e runs/STOP ] || [ "$w" -ne 0 ]; then
      fail "$1" "rc=$2 kernel_warnings=$w"
   fi
}

run() { # LABEL DEADLINE BINARY [VAR=VALUE ...] -- ARGS...
   local label=$1 dl=$2 bin=$3 extra=(); shift 3
   while [ "$1" != -- ]; do extra+=("$1"); shift; done
   shift
   echo "== $label: MemAvailable $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB"
   "${CLEAN[@]}" "${extra[@]}" NPU_DEADLINE=$dl scripts/npu-attempt "$label" -- "$bin" --npu "$@" > "$RD/$label.stdout" 2>&1
   check "$label" $?
   grep -E '^loaded|^chunk|^offset-test|^k6v4' "$RD/$label.stdout" | cut -c1-300
}

offset_ok() { # LABEL P: the offset chunk's KL <= max(2 x p0=0's, 0.05) and top-1 >= 85% (offset-ladder.sh)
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

scripts/progress llm-kvq-ladder STARTING "llm/l3/kvq-ladder.sh: $RD"
run LLMQ-K1-1p7b-off700 2400 "$OLD" "${DEC17[@]}" -- --offset-test 700 --tokens "$TOK" --out "$RD/k1" "${A17[@]}"
offset_ok LLMQ-K1-1p7b-off700 700
run LLMQ-K2-1p7b-off700-new 2400 "$NEW" "${DEC17[@]}" -- --offset-test 700 --tokens "$TOK" --out "$RD/k2" "${A17[@]}"
for s in decode-p700 chunk-p700 decode-p0 chunk-p0; do
   cmp -s "$RD/k1.$s.f32" "$RD/k2.$s.f32" || fail LLMQ-K2-1p7b-off700-new "$s logits differ from K1"
done
echo "== K2: all 4 logit files bit-identical to K1"
run LLMQ-K3-1p7b-off700-kvq 2400 "$NEW" "${DEC17[@]}" JB_KVQ=1 -- --offset-test 700 --tokens "$TOK" --out "$RD/k3" \
   "${A17[@]}"
offset_ok LLMQ-K3-1p7b-off700-kvq 700
"$PY" - "$RD" <<'PY' || fail LLMQ-K3-1p7b-off700-kvq "k6v4 vs the half cache outside the bounds"
import sys, numpy as np
rd = sys.argv[1]
V = 49152
def lp(f):
    z = np.fromfile(f, np.float32).reshape(-1, V).astype(np.float64)
    z -= z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))
def kl(a, b):
    p, q = lp(a), lp(b)
    return (np.exp(p) * (p - q)).sum(1).mean(), (p.argmax(1) == q.argmax(1)).mean()
d_kl, d_t1 = kl(rd + "/k1.decode-p700.f32", rd + "/k3.decode-p700.f32")
c1, _ = kl(rd + "/k1.decode-p700.f32", rd + "/k1.chunk-p700.f32")
c3, _ = kl(rd + "/k3.decode-p700.f32", rd + "/k3.chunk-p700.f32")
ok = d_kl <= 0.01 and d_t1 >= 0.93 and c3 <= 1.5 * c1 + 0.005
print("== K3 vs K1: decode KL %.3g top-1 %.3f; chunk-vs-decode KL k6v4 %.4g, half %.4g -> %s"
      % (d_kl, d_t1, c3, c1, "PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PY
run LLMQ-K4-1p7b-off3800-kvq 5400 "$NEW" "${DEC17[@]}" JB_KVQ=1 -- --offset-test 3800 --tokens "$LONG" \
   --out "$RD/k4" "${A17[@]}"
offset_ok LLMQ-K4-1p7b-off3800-kvq 3800

# K5: the app's own engine command line (engine.start -> npu-attempt CHAT-1p7b) with the 4096-token mode
echo "== LLMQ-K5-chat-4096: MemAvailable $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB"
python3 chat/agent_session.py --backend npu --ctx 4096 --trial-kvq --no-probe-log --turns agent \
   > "$RD/k5-session.txt" 2>&1
SRC=$?
check LLMQ-K5-chat-4096 $SRC
grep -q "reply: (failed" "$RD/k5-session.txt" && fail LLMQ-K5-chat-4096 "a turn failed (see k5-session.txt)"
grep -q "engine slot 0: prompt" "$RD/k5-session.txt" || fail LLMQ-K5-chat-4096 "no turn reached the engine"
grep -E "^.{9}== turn|engine slot 0|done:" "$RD/k5-session.txt" | cut -c1-200
scripts/progress llm-kvq-ladder DONE "all rungs passed: $RD"
echo "ALL PASSED: $RD"
