#!/bin/sh
# probe-chain.sh IN.jsonl (2026-12-03): PROBE-PLAN.md steps 2-5 on the x86 PC, in npu-llm/probe/. Run detached:
#   setsid nohup ./probe-chain.sh sources-X.jsonl > chain.log 2>&1 < /dev/null &
set -e
cd "$(dirname "$0")"
P=~/Documents/AI_Projects/.venv-lora/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error PYTHONUNBUFFERED=1
b=${1%.jsonl}
echo "== replies $(date +%T)"; CUDA_VISIBLE_DEVICES=1 $P probe_pc.py replies "$1" "$b-r.jsonl"
echo "== reranker labels $(date +%T)"; CUDA_VISIBLE_DEVICES=1 $P probe_pc.py label "$b-r.jsonl" "$b-l.jsonl"
echo "== judge $(date +%T)"; $P probe_pc.py judge "$b-l.jsonl" "$b-j.jsonl"
echo "== features $(date +%T)"; CUDA_VISIBLE_DEVICES=1 $P probe_pc.py features "$b-j.jsonl" "$b.npz"
echo "== train $(date +%T)"; CUDA_VISIBLE_DEVICES=1 $P probe_pc.py train "$b.npz" > "$b-train.txt"
cat "$b-train.txt"
chmod 600 "$b"*
echo "== done $(date +%T)"
