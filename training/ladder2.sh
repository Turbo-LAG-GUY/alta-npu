#!/usr/bin/env bash
# training/ladder2.sh - TRN2, the second NPU ladder for training on the shader core (training/README.md).
# Written 2026-12-03 (CPU only); Jordan's OK for it: "Do 1 and 2" (1 = this ladder as described: the 2048-step run
# with the CPU mirror switched to the NPU's rounding, pinned to an A73, and each kernel timed many times in one
# submit). Binary mlp_train-3222beca = mlp_train-2dc267ed + --mirror / --cpu / --bench (no kernel changed: the same
# 7 kernels, the same launches as TRN-LADDER's TRAIN rung).
#   1 TRN2-EXACT  the TRN-TRAIN run again (1 lockstep step, then 2048 steps, 8 per submit) with the CPU mirror
#                 doing product-then-add like the core's `mad`; all weights compared word by word after every
#                 submit. Expect every tensor exact and bit_identical true. Pinned to CPU 2 (an A73).
#   2 TRN2-BENCH  each of the 7 kernels: 1 launch, then 32 launches in one submit, 5 rounds (1162 launches in all,
#                 all smaller than the 2048-step run). 32, not 48: 48 h launches overflow the 64 KB command buffer
#                 (offline: 63648 + 28944 bytes), 32 = 61720 bytes = one submit. Pinned to CPU 2.
# Offline (fake NPU) runs of exactly these commands: runs/cs-offline/training2-20261203-073833 (exact, bench32).
# Every rung is one scripts/npu-attempt job; the ladder stops at the first rung that fails or sets runs/STOP.
# Usage (detached): systemd-run --user --unit=alta-trn-ladder2 --collect /home/jordan/alta-npu/training/ladder2.sh
set -u
K=/home/jordan/alta-npu
BIN=${BIN:-/home/jordan/Documents/AI_Projects/npu-train/bin/mlp_train-3222beca}
RD=$K/runs/trn-ladder2-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"
cd "$K" || exit 1

if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running: close it first (it can land on the NPU)"; exit 1; fi
if [ "$(systemctl is-active alta-devcd-watch)" != active ]; then echo "alta-devcd-watch is not active"; exit 1; fi
if [ "$(systemctl --user is-active alta-chat-engine)" = active ]; then echo "Alta Chat's engine is running: not now"; exit 1; fi
[ -x "$BIN" ] || { echo "missing $BIN"; exit 1; }
sha256sum "$BIN" > "$RD/binary.sha256"

rung() { # LABEL DEADLINE -- ARGS...
   local label=$1 dl=$2; shift 3
   env -u ETNA_MESA_DEBUG -u ETNA_CS_BARRIER_REG_BUDGET -u LD_PRELOAD NPU_DEADLINE="$dl" \
      scripts/npu-attempt "$label" -- "$BIN" "$@" > "$RD/$label.stdout" 2>&1
   local rc=$?
   echo "== $label rc=$rc"
   grep -E '"result"|"fma_probe"|"train-summary"|"phase": "bench"' "$RD/$label.stdout" | head -12
   if [ $rc -ne 0 ] || [ -e runs/STOP ]; then
      echo "STOPPED at $label (see $RD/$label.stdout and PROGRESS.md)"
      scripts/progress training-ladder2 FAILED "stopped at $label rc=$rc; $RD"
      exit 1
   fi
}

scripts/progress training-ladder2 STARTING "training/ladder2.sh ($(cut -c1-8 "$RD/binary.sha256")): $RD"
rung TRN2-EXACT 600 -- --cpu 2 --mirror unfused --check 1 --steps 2048 --per-submit 8 --log 256
rung TRN2-BENCH 120 -- --cpu 2 --bench all --reps 32
scripts/progress training-ladder2 DONE "all rungs passed: $RD; $(grep -h '"result"' "$RD/TRN2-EXACT.stdout" | head -1 | cut -c1-300)"
echo "all rungs passed: $RD"
