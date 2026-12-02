#!/usr/bin/env bash
# glue-ladder.sh (2026-12-02, NEEDS Jordan's OK for the NPU): the pair ladder (pair-ladder.sh Q1-Q6) on jb_prefill
# 20811b2f (the glue speed-ups: attention in blocks of 8 queries, the cache read inside the attention, the cache store
# on 4 cores; offline every bit = 1bbe0063, runs/offline-pair-135m-20261202-021605), each rung's hashes and the served
# ids = the 1bbe0063 ladder's (runs/llm-pair-ladder-20261202-004358), then Q7: 1bbe0063 and 20811b2f back to back
# (135M, chunk pair at P = 300, the app's spin count and GOMP_SPINCOUNT=3e7). The NPU jobs are the same as 1bbe0063's.
# ~30 min. Usage (from ~/alta-npu):
#   systemd-run --user --unit=alta-llm-glue --collect --working-directory=$HOME/alta-npu $HOME/alta-npu/llm/l3/glue-ladder.sh
export NEWSHA=20811b2f OLDSHA=1bbe0063 REF=runs/llm-pair-ladder-20261202-004358 NAME=llm-glue-ladder
exec /home/jordan/alta-npu/llm/l3/pair-ladder.sh
