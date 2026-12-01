#!/bin/bash
# gl_ddr_sensitivity.sh [SECONDS_PER_SCENE] - track B step 1 (2026-11-30): which OpenGL workloads slow down when the
# CPU loads DDR? glmark2 --off-screen 960x540 on the Mali, one scene at a time, interleaved over three conditions:
#   idle | spin (3 A73s busy in registers: the "CPU awake" effect alone) | ddr (3 A73s streaming DDR, ~5-6 GB/s).
# DDR effect = ddr vs spin. Records the GPU's devfreq time per frequency for each condition. No NPU, no root.
set -u
K=/home/jordan/alta-npu
T=$K/research/axi-sram-consumers/tools
DUR=${1:-5}
OUT=$K/runs/$(date +%Y%m%d-%H%M%S)-GPU-DDR-SENS
mkdir -p "$OUT"
GUARD=/home/jordan/Documents/AI_Projects/npu-upscale/gpu-speed/build/no-npu-guard.so
TS=/sys/class/devfreq/ffe40000.gpu/trans_stat
SCENES=(build:use-vbo=true texture:texture-filter=linear shading:shading=phong bump:bump-render=normals
  effect2d:kernel=0,1,0\;1,-4,1\;0,1,0\; pulsar:quads=5:texture=false desktop:blur-radius=5:effect=blur:passes=1:windows=4
  buffer:update-method=map ideas:speed=duration jellyfish terrain shadow refract conditionals:fragment-steps=5
  function:fragment-steps=5 loop:fragment-steps=5)
[ -e "$K/runs/STOP" ] && { echo "runs/STOP is set"; exit 1; }
pgrep -x steam > /dev/null && { echo "Steam is running: close it first"; exit 1; }
"$K/scripts/progress" gpu-ddr-sens STARTING "research/axi-sram-consumers/tools/gl_ddr_sensitivity.sh $DUR s/scene x ${#SCENES[@]} scenes x 3 conditions; out $OUT"
freqs() { sed -n '3,9p' "$TS" | awk '{print $1, $NF}'; }
declare -A HP
for cond in idle spin ddr; do : > "$OUT/freq-$cond.txt"; done
for sc in "${SCENES[@]}"; do
  for cond in idle spin ddr; do
    HPID=""
    [ $cond != idle ] && { "$T/ddr_hog" $cond 2,3,4 > "$OUT/hog-tmp.txt" & HPID=$!; sleep 0.5; }
    f0=$(freqs)
    fps=$(LD_PRELOAD=$GUARD timeout 60 glmark2 --off-screen -s 960x540 -b "$sc:duration=$DUR" 2>&1 | tee -a "$OUT/glmark2-$cond.log" | grep -oE 'FPS: [0-9]+' | grep -oE '[0-9]+' | tail -1)
    f1=$(freqs)
    paste <(echo "$f0") <(echo "$f1") | awk '{print $1, $4 - $2}' >> "$OUT/freq-$cond.txt"
    [ -n "$HPID" ] && { kill -TERM $HPID; wait $HPID; cat "$OUT/hog-tmp.txt" >> "$OUT/hogs.txt"; }
    echo "$sc $cond ${fps:-FAIL}" | tee -a "$OUT/fps.txt"
  done
done
rm -f "$OUT/hog-tmp.txt"
for cond in idle spin ddr; do
  awk -v c=$cond '{t[$1]+=$2} END {tot=0; for (f in t) tot+=t[f]; printf "%s GPU time by MHz:", c; for (f in t) if (t[f] > 0) printf " %d:%.0f%%", f/1e6, 100*t[f]/tot; print ""}' "$OUT/freq-$cond.txt"
done | tee "$OUT/freq-summary.txt"
journalctl -k --since "-20 min" --no-pager -q | grep -iE "panfrost|gpu sched|mmu" | grep -viE "shrinker|purging" > "$OUT/kernel.txt"
"$K/scripts/progress" gpu-ddr-sens DONE "$OUT ($(wc -l < "$OUT/fps.txt") runs, kernel lines $(wc -l < "$OUT/kernel.txt"))"
echo "$OUT"
