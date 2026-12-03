#!/usr/bin/env bash
# training/ladder.sh - first NPU ladder for training on the shader core (training/README.md, phase B of
# ALTA_NPU_TRAINING_COMPUTE_AND_SRAM.md): a 128 -> 64 (ReLU) -> 8 MLP, forward + backward + SGD update as 7 FP32
# matrix-multiply kernels (gemm_desc.h). Written 2026-12-03 (CPU only). Needs Jordan's OK before it runs.
#
# Every rung is one scripts/npu-attempt job (STARTING/DONE in PROGRESS.md, kernel-log capture, npu-run checks);
# the ladder stops at the first rung that fails or sets runs/STOP. The kernels have no barriers and no shared
# memory, so the register limit of barrier workgroups (512-576 vec4 registers) does not apply. Every launch is
# bounds-checked on the CPU before the device opens; a 4 KiB canary after the data must come back untouched.
# Offline (fake NPU) runs of exactly these commands passed: runs/cs-offline/training-20261203-065729.
#   1 TRN-S-B1    kernel b1 alone: column sum of D1 (A = ones), in-place update, 111 instructions, 5 temps
#   2 TRN-S-D1    kernel d1 alone: D2 @ W2.T (scalar loads, strided B), ReLU mask, 142 instructions, 7 temps
#   3 TRN-S-W1    kernel w1 alone: X.T @ D1, 128 rows, in-place update, 185 instructions, 6 temps
#   4 TRN-S-D2    kernel d2 alone: H @ W2 + b2 - T, scaled, 365 instructions, 6 temps
#   5 TRN-S-H     kernel h alone: relu(X @ W1 + b1), K = 128, the largest (715 instructions, 66 vec4 uniforms;
#                 the step 6d ladder ran 1883 / 67)
#   6 TRN-CHECK3  3 SGD steps (all 7 kernels, one submit each), every tensor and update vs the CPU mirror
#   7 TRN-TRAIN   2048 SGD steps (16 epochs) in submits of 8 steps (56 grids), device and CPU mirror side by side
# Usage: training/ladder.sh   (run detached: systemd-run --user --unit=alta-trn-ladder --collect training/ladder.sh)
set -u
K=/home/jordan/alta-npu
BIN=${BIN:-/home/jordan/Documents/AI_Projects/npu-train/bin/mlp_train-2dc267ed}
RD=$K/runs/trn-ladder-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"
cd "$K" || exit 1

if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running: close it first (it can land on the NPU)"; exit 1; fi
if [ "$(systemctl is-active alta-devcd-watch)" != active ]; then echo "alta-devcd-watch is not active"; exit 1; fi
[ -x "$BIN" ] || { echo "missing $BIN"; exit 1; }
sha256sum "$BIN" > "$RD/binary.sha256"

rung() { # LABEL DEADLINE -- ARGS...
   local label=$1 dl=$2; shift 3
   env -u ETNA_MESA_DEBUG -u ETNA_CS_BARRIER_REG_BUDGET -u LD_PRELOAD NPU_DEADLINE="$dl" \
      scripts/npu-attempt "$label" -- "$BIN" "$@" > "$RD/$label.stdout" 2>&1
   local rc=$?
   echo "== $label rc=$rc"
   grep -E '"result"|"fma_probe"|"train-summary"' "$RD/$label.stdout" | head -4
   if [ $rc -ne 0 ] || [ -e runs/STOP ]; then
      echo "STOPPED at $label (see $RD/$label.stdout and PROGRESS.md)"
      scripts/progress training-ladder FAILED "stopped at $label rc=$rc; $RD"
      exit 1
   fi
}

scripts/progress training-ladder STARTING "training/ladder.sh ($(cut -c1-8 "$RD/binary.sha256")): $RD"
rung TRN-S-B1 60 -- --single b1
rung TRN-S-D1 60 -- --single d1
rung TRN-S-W1 60 -- --single w1
rung TRN-S-D2 60 -- --single d2
rung TRN-S-H 60 -- --single h
rung TRN-CHECK3 120 -- --check 3
rung TRN-TRAIN 600 -- --check 1 --steps 2048 --per-submit 8 --log 256
scripts/progress training-ladder DONE "all rungs passed: $RD; $(grep -h '"result"' "$RD/TRN-TRAIN.stdout" | head -1)"
echo "all rungs passed: $RD"
