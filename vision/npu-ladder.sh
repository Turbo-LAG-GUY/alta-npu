#!/usr/bin/env bash
# vision/npu-ladder.sh (2026-12-25): Alta Chat's vision models on the NPU, compared with their CPU references.
# NOT RUN without Jordan's OK for this ladder. Every rung is one NPU job through scripts/npu-attempt (lock, deadline,
# kernel-log check, PROGRESS record); stops at the first failure, kernel WARNING, STOP latch or SRAM left held.
#   V1  MobileNet V1 (the demo's model, NPU-proven there): 1000 ImageNetV2 pictures + 20 timed invokes
#   V2  MobileNetV4 Conv-Medium (per-tensor int8, equalised, 46635fa9): its first NPU run, ONE picture
#   V3  MobileNetV4: the 1000 pictures + 20 timed invokes
#   V4  chat/vision.py --backend npu on the demo photo: Alta Chat's own path (npu-attempt from vision.look)
# Pass: NPU top-1 equals the CPU's on >= 95% of pictures and NPU top-1 accuracy >= CPU's - 1.5 points; V2: the same
# top-1 class as the CPU and raw int8 outputs correlating >= 0.9 with the CPU's (was: within 12 levels, see compare()),
# on a picture that is not class 0 (run 1,
# 2026-12-25: a constant output picks class 0, and V2's picture was class 0, so it passed falsely).
# Libraries: each model's own (vision.MODELS teflon): V1 the kit's, V4 mesa-llm's isolation build 31950f1a (the
# V7 int8 fixes 0004-0007; the kit library gave V4 a constant output in run 1). RUNGS="V2 V3 V4" reruns some.
# Run 1 (kit library for both): runs/ladder-20261225-194051, V1 PASS, V4 constant output; the script then (fixed
# here) let V3's failure through tee and ran V4 too.
# CPU references: npu-vision/cpu-ref/*.json (vision/npu_eval.py without --delegate).
# Usage: systemd-run --user --unit=npu-vision-ladder --collect ~/alta-npu/vision/npu-ladder.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
NV=$AI/npu-vision
PY=$AI/.venv/bin/python
MP=/sys/module/alta_sram/parameters
RD=$NV/runs/ladder-$(date +%Y%m%d-%H%M%S)
cd "$K" || exit 1
s8() { sha256sum < "$1" | cut -c1-8; }
[ -e runs/STOP ] && { echo "runs/STOP is set"; exit 1; }
[ "$(pgrep -c -i steam)" != 0 ] && { echo "Steam is running: close it first"; exit 1; }
pgrep -f jb_prefill > /dev/null && { echo "Alta Chat's engine is running: unload it first"; exit 1; }
[ "$(s8 $NV/models/mobilenetv4_conv_medium-256-cle-npuhead-int8pt.tflite)" = 46635fa9 ] || { echo "V4 model is not 46635fa9"; exit 1; }
[ -s $NV/cpu-ref/mobilenet-v1.json ] && [ -s $NV/cpu-ref/mobilenetv4-medium.json ] || { echo "CPU references missing"; exit 1; }
npu_idle() { [ "$(cat $MP/npu_reservations)" = 0 ] && [ "$(cat $MP/npu_exports)" = 0 ]; }
npu_idle || { echo "an NPU program holds SRAM: $(cat /sys/class/misc/alta-sram/clients)"; exit 1; }
mkdir -p "$RD"
sed -n 208p $NV/imagenetv2-1k.list > "$RD/one.list"          # class 207 (golden retriever), not class 0
RUNGS=${RUNGS:-V1 V2 V3 V4}
DELEGATE_V4=${DELEGATE_V4:-model}     # a libteflon.so path to try for MobileNetV4 in V2/V3 (V4 uses vision.MODELS)
want() { [[ " $RUNGS " == *" $1 "* ]]; }
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')
fail() { echo "STOPPED: $1 ($RD)" | tee -a "$RD/summary.txt"; scripts/progress npu-vision-ladder FAILED "$1; $RD"; exit 1; }

after() { # LABEL RC
  local w
  w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
  for i in $(seq 30); do npu_idle && break; sleep 0.1; done
  [ "$2" = 0 ] || fail "$1 rc=$2 ($(tail -n 2 "$RD/$1.stdout" | tr '\n' ' '))"
  [ "$w" = 0 ] || fail "$1: kernel WARNING"
  [ -e runs/STOP ] && fail "$1: STOP latch set"
  npu_idle || fail "$1: SRAM still held after the job"
  return 0
}
compare() { # LABEL CPU_JSON NPU_JSON N_MIN [AGREE_MIN] (the python exit code, not tee's: run 1 let a FAIL through)
  "$PY" - "$2" "$3" "$4" "${5:-0.95}" <<'PYEOF' | tee -a "$RD/summary.txt"; return "${PIPESTATUS[0]}"
import json, sys
c, n, nmin = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), int(sys.argv[3])
cr = {r["path"]: r for r in c["results"]}
pairs = [(cr[r["path"]], r) for r in n["results"] if r["path"] in cr]
agree = sum(a["top5"][0] == b["top5"][0] for a, b in pairs) / len(pairs)
acc_c = sum(a["top5"][0] == a["cls"] for a, _ in pairs) / len(pairs)
acc_n = sum(b["top5"][0] == b["cls"] for _, b in pairs) / len(pairs)
s = n["summary"]
raw = corr = None
if len(pairs) == 1:                        # one picture: also the raw outputs (both files' first picture is it)
    # Gate (changed 2026-12-25 after the fix test's V2, runs/ladder-20261225-203135): the raw outputs must correlate
    # >= 0.9 with the CPU's. Was "within 12 levels", but this deep int8 model's CPU implementations disagree by more:
    # XNNPACK vs TFLite's builtin kernels max 28, mean 12.7, corr 0.966 on this picture (XNNPACK sits ~12.6 lower);
    # a broken library gives corr ~0 (run 2: -0.03).
    import numpy as np
    if c["results"][0]["path"] == n["results"][0]["path"]:
        a, b = np.array(c["summary"]["first_raw"], float), np.array(n["summary"]["first_raw"], float)
        raw, corr = int(np.abs(a - b).max()), float(np.corrcoef(a, b)[0, 1])
    else:                                  # the CPU reference starts with another picture
        raw, corr = 999, 0.0
agree_min = float(sys.argv[4])
ok = len(pairs) >= nmin and (agree >= agree_min if len(pairs) > 1 else agree == 1.0 and corr >= 0.9) and \
    acc_n >= acc_c - 0.015
print("%s pictures=%d top1-agree=%.3f acc cpu=%.3f npu=%.3f%s npu invoke %.2f ms (bench %s ms) load %.2f s -> %s" % (
    s["model"], len(pairs), agree, acc_c, acc_n, "" if raw is None else " raw max diff %d corr %.3f" % (raw, corr),
    s["invoke_ms_median"], s["bench_ms_median"], s["load_s"], "PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PYEOF
}
job() { # LABEL MODEL LIST N
  local rc dl=model
  [ "$2" = mobilenetv4-medium ] && dl=$DELEGATE_V4
  NPU_DEADLINE=600 scripts/npu-attempt "NPUVIS-$1" -- "$PY" "$K/vision/npu_eval.py" --model "$2" --list "$3" \
    --delegate "$dl" --out "$RD/$1.json" -n "$4" > "$RD/$1.stdout" 2>&1
  rc=$?
  after "$1" "$rc"
  grep -E 'AXI SRAM' "$RD/$1.stdout" | sort | uniq -c | head -3 >> "$RD/summary.txt"
}

scripts/progress npu-vision-ladder STARTING "vision/npu-ladder.sh ($RUNGS, V4 library $DELEGATE_V4): $RD"
if want V1; then
  job V1-mobilenet-v1 mobilenet-v1 $NV/imagenetv2-1k.list 20
  compare V1 $NV/cpu-ref/mobilenet-v1.json "$RD/V1-mobilenet-v1.json" 1000 || fail "V1 differs from the CPU"
fi
if want V2; then
  "$PY" "$K/vision/npu_eval.py" --model mobilenetv4-medium --list "$RD/one.list" --out "$RD/V2-cpu.json" > /dev/null 2>&1 ||
    fail "V2 CPU reference"
  job V2-mnv4-one mobilenetv4-medium "$RD/one.list" 0
  compare V2 "$RD/V2-cpu.json" "$RD/V2-mnv4-one.json" 1 || fail "V2 differs from the CPU"
fi
if want V3; then
  job V3-mnv4-1000 mobilenetv4-medium $NV/imagenetv2-1k.list 20
  # agreement gate 0.86, not 0.95: V4's two CPU implementations agree on only 88.1% of these pictures (XNNPACK vs
  # builtin kernels, cpu-ref/mobilenetv4-medium-builtin.json); V1's rounding is far less sensitive (97.6% vs the NPU).
  # Changed 2026-12-25 after the fix test (runs/ladder-20261225-203312: agree 0.898, NPU 67.2% vs CPU 66.3%).
  compare V3 $NV/cpu-ref/mobilenetv4-medium.json "$RD/V3-mnv4-1000.json" 1000 0.86 || fail "V3 differs from the CPU"
fi
want V4 || { scripts/progress npu-vision-ladder DONE "$RUNGS PASS: $RD"; echo "ALL PASS ($RUNGS)" | tee -a "$RD/summary.txt"; exit 0; }
python3 - > "$RD/V4-vision-npu.stdout" 2>&1 <<'PYEOF'
import sys; sys.path.insert(0, "/home/jordan/alta-npu/chat")
import json, vision
res = vision.look("/home/jordan/Documents/AI_Projects/npu-demo/models/grace_hopper.bmp", "npu", "mobilenetv4-medium")
print(json.dumps(res))
sys.exit(0 if res["backend"] == "npu" and res["top"][0][0] == "military uniform" else 1)
PYEOF
after V4-vision-npu $?
echo "V4 vision.py on the NPU: $(tail -n 1 "$RD/V4-vision-npu.stdout")" | tee -a "$RD/summary.txt"
scripts/progress npu-vision-ladder DONE "$RUNGS PASS: $RD"
echo "ALL PASS" | tee -a "$RD/summary.txt"
