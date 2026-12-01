#!/usr/bin/env bash
# B1 (AXI SRAM consumers, track B step 1): where does the Mali wait? Mali hardware counters (mali_prof) around
# idle, vkmark scenes (panvk = system Vulkan driver) and glmark2 scenes (panfrost GL = system Mesa), each under
# three CPU conditions on cpus 2,3,4 while the benchmark is pinned to cpu5:
#   none  - nothing extra
#   spin  - busy loops WITHOUT memory traffic (control: keeps cores awake, the glmark2 "CPU awake" effect)
#   hog   - DDR hogs (32 MiB write+read streams, as in axi_sram_probe / vk_sram_bench)
# spin vs hog = the effect of DDR load. Needs root step 300 (counter ioctls). No NPU (the guard blocks its nodes).
# Usage: b1-counters.sh [DUR_SECONDS]      env: VK_SCENES / GL_SCENES to override the lists, CONDS="none spin hog"
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
R="$HOME/alta-npu"
P="$R/scripts/progress"
MP="$here/mali_prof"
DUR="${1:-8}"
out="$R/runs/$(date +%Y%m%d-%H%M%S)-MALI-COUNTERS"
mkdir -p "$out"
csv="$out/counters.csv"
res="$out/results.txt"
GUARD=/home/jordan/Documents/AI_Projects/npu-upscale/gpu-speed/build/no-npu-guard.so
PANVK13=/home/jordan/Documents/AI_Projects/panvk13/panvk13
CONDS="${CONDS:-none spin hog}"
VK_SCENES="${VK_SCENES:-vertex texture shading:shading=phong cube desktop effect2d:kernel=blur clear}"
GL_SCENES="${GL_SCENES:-build:use-vbo=true buffer:update-method=map texture shading:shading=phong bump:bump-render=normals desktop jellyfish refract terrain ideas}"

[ -x "$MP" ] || { echo "build mali_prof first (./build.sh)" >&2; exit 2; }
[ -f "$GUARD" ] || { echo "NPU guard $GUARD missing" >&2; exit 2; }
[ -n "${DISPLAY:-}" ] || { echo "no DISPLAY (vkmark / glmark2 need the X session, e.g. :10)" >&2; exit 2; }
"$MP" -t 0.3 -l probe > "$out/probe.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  cat "$out/probe.log" >&2
  echo "mali_prof cannot read the counters (rc $rc): run root step 300 first" >&2
  exit 3
fi

klog() { journalctl -k -b -o short-monotonic --no-pager 2>/dev/null | grep -ciE "panfrost|etnaviv|mali|gpu fault|timeout"; }
k0=$(klog)
journalctl -k -b -o short-monotonic --no-pager 2>/dev/null | tail -5 > "$out/kernel-before.txt"
{
  echo "boot $(cut -c1-8 /proc/sys/kernel/random/boot_id), $(date -Is), DUR=$DUR, DISPLAY=$DISPLAY"
  echo "mali_prof $(sha256sum "$MP" | cut -c1-16), panvk $(sha256sum /usr/local/lib/aarch64-linux-gnu/libvulkan_panfrost.so | cut -c1-16)"
  echo "devfreq $(cat /sys/class/devfreq/ffe40000.gpu/governor) $(cat /sys/class/devfreq/ffe40000.gpu/min_freq)-$(cat /sys/class/devfreq/ffe40000.gpu/max_freq)"
  uptime
} > "$out/env.txt"
"$P" mali-counters STARTING "B1 Mali counters: idle + vkmark (${VK_SCENES// /,}) + glmark2 (${GL_SCENES// /,}) x {$CONDS}, ${DUR}s each, bench on cpu5; out $out"

flag() { case "$1" in spin) echo "-S 2,3,4";; hog) echo "-H 2,3,4";; *) echo "";; esac; }
fps() { grep -oE "FPS: [0-9.]+" "$1" | tail -1 | awk '{print $2}'; }

run() { # name cond cmd...
  local name="$1" cond="$2"; shift 2
  local log="$out/${name//[:=\/]/_}-$cond.log"
  # shellcheck disable=SC2046
  "$MP" -l "$name|$cond" -c "$csv" $(flag "$cond") -- "$@" > "$log" 2>&1
  local rc=$? f
  f=$(fps "$log")
  local r
  r=$(grep "^RESULT mali_prof" "$log" | tail -1)
  echo "$r fps=${f:-NA} rc=$rc" >> "$res"
  echo "$name $cond rc=$rc fps=${f:-NA}"
}

for cond in $CONDS; do
  run idle "$cond" sleep "$DUR"
done
for s in $VK_SCENES; do
  for cond in $CONDS; do
    run "vk:$s" "$cond" env VK_LOADER_LAYERS_DISABLE='~all~' NODEVICE_SELECT=1 \
      taskset -c 5 "$PANVK13" vkmark -s 800x600 -b "$s:duration=$DUR"
  done
done
for s in $GL_SCENES; do
  for cond in $CONDS; do
    run "gl:$s" "$cond" env LD_PRELOAD="$GUARD" taskset -c 5 glmark2 --off-screen -s 800x600 -b "$s:duration=$DUR"
  done
done

k1=$(klog)
journalctl -k -b -o short-monotonic --no-pager 2>/dev/null | tail -20 > "$out/kernel-after.txt"
python3 -I "$here/b1-summary.py" "$res" > "$out/summary.txt" 2>&1
cat "$out/summary.txt"
if [ "$k1" -ne "$k0" ]; then
  echo "NEW kernel lines mentioning the GPU/NPU: $((k1 - k0)), see $out/kernel-after.txt"
  "$P" mali-counters DONE "B1 finished, $((k1 - k0)) new GPU/NPU kernel lines (check); summary $out/summary.txt"
else
  "$P" mali-counters DONE "B1 finished, no new GPU/NPU kernel lines; summary $out/summary.txt"
fi
