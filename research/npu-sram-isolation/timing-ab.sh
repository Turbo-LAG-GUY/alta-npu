#!/usr/bin/env bash
# timing-ab.sh (2026-12-25): is the NPU-isolation kit library slower than today's? (Jordan's OK 2026-12-25: "you can
# run the timing run now".) In the ladder (runs/npuiso-ladder-20261225-170621) kit npuiso 45cefc27 took 8.63 / 8.21 ms
# per MobileNet invoke and kit e10bd44a 7.49 ms (7.54 on 2026-11-30), but the npuiso rungs ran first after the boot.
# Here: one warm-up job (discarded), then A B B A A B B A (A = e10bd44a, legacy whole-SRAM BO; B = 45cefc27, its own
# reservation as a dma-buf), MobileNet (Mesa-docs 1ce11b7e), 100 invokes each, checked against the CPU via npu-attempt,
# same settings as the ladder (ETNA_ML_AXI_SRAM=all, disk cache off). Stops at the first failure, STOP or kernel WARNING.
# Usage: systemd-run --user --unit=npuiso-timing --collect ~/alta-npu/research/npu-sram-isolation/timing-ab.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
PY=$AI/.venv/bin/python
CHK=$AI/npu-shader/teflon_check.py
TL=src/gallium/targets/teflon
B=$AI/mesa-axi-sram/build/$TL/libteflon.so.45cefc27-npuiso
A=$AI/mesa-axi-sram/build/$TL/libteflon.so.e10bd44a-auto
MB=$AI/mesa-axi-sram/mobilenet_v1_1.0_224_quant.tflite
MBREF=$K/research/sram-limits/mobilenet_reference_grace_hopper.npz
MP=/sys/module/alta_sram/parameters
RD=$K/runs/npuiso-timing-$(date +%Y%m%d-%H%M%S)
cd "$K" || exit 1
pin() { [ -f "$1" ] && [ "$(sha256sum < "$1" | cut -c1-8)" = "$2" ] || { echo "$1 is not $2"; exit 1; }; }
[ -e runs/STOP ] && { echo "runs/STOP is set"; exit 1; }
[ "$(pgrep -c -i steam)" != 0 ] && { echo "Steam is running: close it first"; exit 1; }
pin "$A" e10bd44a; pin "$B" 45cefc27; pin "$MB" 1ce11b7e
[ -r $MP/npu_exports ] || { echo "not the alta_sram v5 kernel"; exit 1; }
[ "$(cat /sys/module/etnaviv/parameters/axi_sram)" = Y ] || { echo "etnaviv axi_sram is off: A needs it"; exit 1; }
npu_idle() { [ "$(cat $MP/npu_reservations)" = 0 ] && [ "$(cat $MP/npu_exports)" = 0 ]; }
npu_idle || { echo "an NPU program holds SRAM: $(cat /sys/class/misc/alta-sram/clients)"; exit 1; }
mkdir -p "$RD"
CLEAN=(env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_ML_AXI_SRAM -u ETNA_ML_AXI_SRAM_KIB -u ETNA_ML_STRIPS
       -u ETNA_ML_STRIPS_COLUMNS -u ETNA_ML_DISK_CACHE)
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')
fail() { echo "STOPPED: $1 ($RD)"; scripts/progress npuiso-timing FAILED "$1; $RD"; exit 1; }

job() { # LABEL LIBRARY
  local label=NPUISO-T$1 rc w m ms
  "${CLEAN[@]}" ETNA_ML_AXI_SRAM=all ETNA_ML_DISK_CACHE=0 scripts/npu-attempt "$label" -- \
     "$PY" -I "$CHK" -m "$MB" -r "$MBREF" -e "$2" -n 100 > "$RD/$label.stdout" 2>&1
  rc=$?
  w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
  m=$(grep -oE '"match": (true|false)' "$RD/$label.stdout" | grep -oE '(true|false)$')
  ms=$(grep -oE '"invoke_ms_median_after_first": [0-9.]+' "$RD/$label.stdout" | grep -oE '[0-9.]+$')
  for i in $(seq 20); do npu_idle && break; sleep 0.1; done
  printf '%-22s %s ms  match=%s rc=%s warnings=%s  %s\n' "$label" "${ms:-?}" "${m:-?}" "$rc" "$w" \
    "$(grep -oE 'the NPU maps [^,]+|trimmed to [0-9]+ KiB' "$RD/$label.stdout" | tr '\n' ' ')" | tee -a "$RD/summary.txt"
  if [ "$rc" -ne 0 ] || [ "${m:-}" != true ] || [ -e runs/STOP ] || [ "$w" -ne 0 ] || ! npu_idle; then
    fail "stopped at $label rc=$rc match=${m:-?} warnings=$w"
  fi
}

scripts/progress npuiso-timing STARTING "research/npu-sram-isolation/timing-ab.sh: $RD"
job 0-warmup-B "$B"
n=1
for lib in A B B A A B B A; do
  if [ $lib = A ]; then job "$n-A-e10bd44a" "$A"; else job "$n-B-45cefc27" "$B"; fi
  n=$((n + 1))
done
for lib in A B; do
  awk -v l="-$lib-" 'index($1, l) { s += $2; n++; v[n] = $2 } END { printf "%s: mean %.2f ms over %d jobs (", l, s / n, n;
    for (i = 1; i <= n; i++) printf "%s%s", v[i], (i < n ? " " : ")\n") }' "$RD/summary.txt" | tee -a "$RD/summary.txt"
done
scripts/progress npuiso-timing DONE "$(grep -E '^-[AB]-' "$RD/summary.txt" | tr '\n' ' ')$RD"
