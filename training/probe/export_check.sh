#!/usr/bin/env bash
# training/probe/export_check.sh NPZ NAME - the board-trained probe heads (probe_board.py fit -> NPZ, same keys as the
# shipped probe-all.npz) as an engine file npu-llm/models/jb/probe/NAME.jba (chat/probe_export.py), then the engine's
# own math check on the CPU: jb_prefill-aaaf6fd4 --probe FILE --probe-check returns before the device is opened
# (jb_prefill-aaaf6fd4.c: probe_check ~line 2189, open_etnaviv ~line 2253); strace confirms no /dev/dri open.
# CPU only, no NPU job. Refuses to overwrite an existing file (the shipped heads are never replaced).
# Example: export_check.sh ~/Documents/AI_Projects/alta-chat-data/probe-board/probe-board-all.npz topic-l16-board
set -euo pipefail
AI=/home/jordan/Documents/AI_Projects
NPZ=$1
OUT=$AI/npu-llm/models/jb/probe/$2.jba
ENGINE=$AI/npu-llm/bin/jb_prefill-aaaf6fd4
PACKS=$AI/npu-llm/models/jb/real-1p7b-split4
AUX=$AI/npu-llm/models/jb/aux-1p7b/model.jba
LOG=${LOG_DIR:-$(mktemp -d)}
[ -e "$OUT" ] && { echo "$OUT exists: pick a new name (shipped heads are never overwritten)"; exit 1; }
"$AI/.venv/bin/python" /home/jordan/alta-npu/chat/probe_export.py "$NPZ" "$OUT"
strace -f -e trace=openat,open -o "$LOG/strace-probe-check.txt" \
   "$ENGINE" --ref --probe "$OUT" --probe-check "$PACKS" "$AUX" | tee "$LOG/probe-check.txt"
n=$(grep -c '/dev/dri' "$LOG/strace-probe-check.txt" || true)
echo "device opens during the check: $n (must be 0); log $LOG"
[ "$n" = 0 ] && grep -q 'probe-check .*: PASS' "$LOG/probe-check.txt"
