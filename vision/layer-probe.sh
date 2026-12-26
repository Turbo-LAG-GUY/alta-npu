#!/bin/bash
# layer-probe.sh (2026-12-25, Jordan: "yes run the layer-by-layer NPU check"): ONE NPU job. MobileNetV4 (int8, cut
# before the AVGPOOL: npu-vision/probe/mnv4-cut99.tflite) through mesa-llm's isolation library 31950f1a with
# ETNA_MESA_DEBUG=ml_msgs,npu_no_batching,dump_shaders: every operation is its own submit and etnaviv saves each one's
# output (mesa-output-NNN-000.bin; RAM only, no AXI SRAM in this mode). Then, on the CPU, vision/layer_probe.py cmp finds
# the first operation whose output differs from the CPU's. Run it detached (systemd-run --user).
set -u
K=$HOME/alta-npu; AI=$HOME/Documents/AI_Projects; NV=$AI/npu-vision; PY=$AI/.venv/bin/python
LIB=$AI/mesa-llm/build/src/gallium/targets/teflon/libteflon.so.31950f1a-npuiso
RD=$NV/runs/probe-$(date +%Y%m%d-%H%M%S); mkdir -p "$RD"; cd "$K" || exit 1
fail() { echo "STOPPED: $*" | tee -a "$RD/summary.txt"; scripts/progress npu-vision-probe FAILED "$* ($RD)"; exit 1; }
[ -e runs/STOP ] && fail "runs/STOP is set"
[ "$(pgrep -c -i steam)" = 0 ] || fail "Steam is running"
pgrep -f jb_prefill > /dev/null && fail "an Alta Chat engine is running"
[ "$(cat /sys/module/alta_sram/parameters/npu_reservations)" = 0 ] || fail "NPU SRAM reservations open"
[ "$(sha256sum < $LIB | cut -c1-8)" = 31950f1a ] || fail "library changed"
cp $NV/probe/cpu-ref.npz "$RD/cpu-ref.npz"
W0=$(journalctl -k -b --no-pager | grep -c WARNING)
scripts/progress npu-vision-probe STARTING "vision/layer-probe.sh: $RD"
NPU_DEADLINE=600 ETNA_MESA_DEBUG=ml_msgs,npu_no_batching,dump_shaders scripts/npu-attempt NPUVIS-probe -- \
  "$PY" "$K/vision/layer_probe.py" npu $NV/probe/mnv4-cut99.tflite "$RD/npu-out.npz" $LIB > "$RD/attempt.txt" 2>&1
RC=$?
REC=$(grep -o 'record=[^ ]*' "$RD/attempt.txt" | tail -1 | cut -d= -f2)
[ -n "$REC" ] && cat "$REC/stdout.txt" "$REC/stderr.txt" > "$RD/stdout.txt" 2>/dev/null
W1=$(journalctl -k -b --no-pager | grep -c WARNING)
echo "npu job rc=$RC, kernel warnings $W0 -> $W1, record $REC" | tee -a "$RD/summary.txt"
grep -E 'NPU output|AXI SRAM' "$RD/stdout.txt" | sort | uniq -c | tee -a "$RD/summary.txt"
[ "$W1" = "$W0" ] || fail "kernel warning during the job"
[ -e runs/STOP ] && fail "runs/STOP set during the job"
[ "$RC" = 0 ] || fail "npu job rc=$RC"
"$PY" "$K/vision/layer_probe.py" cmp "$RD" "$RD/cpu-ref.npz" > "$RD/compare.txt" 2>&1
grep -E 'uploaded|first wrong' "$RD/compare.txt" | tee -a "$RD/summary.txt"
rm -f "$RD"/mesa-compressed-*.bin                     # ~200 MB of weights; the offline harness rebuilds them
scripts/progress npu-vision-probe DONE "$(grep -E 'first wrong operation' "$RD/compare.txt") ($RD)"
