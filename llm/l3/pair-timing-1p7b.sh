#!/usr/bin/env bash
# pair-timing-1p7b.sh (2026-12-02, NPU, Jordan's OK "Closed Ghidra, run the clean 1.7B timing"): clean timing of
# jb_prefill 1bbe0063's paired chunks on the 1.7B. pair-ladder.sh (runs/llm-pair-ladder-20261202-004358) proved
# pair = serial bit for bit; only one of its 1.7B repeats was free of swap (1.38x), Q5 (P = 300) ran while thrashing.
#   T1 1.7B --pair-test 0   --repeat 4
#   T2 1.7B --pair-test 300 --repeat 4
# Afterwards each repeat (placed by npu-run's start + its own total_ms) is checked against memwatchd's per-second
# samples (memwatch-data/*.csv): CLEAN only if its serial and paired parts both saw <= 30 swap-ins/s and <= 1 s with a
# process blocked on I/O. Medians over the clean repeats. Same env, checks and stops as
# pair-ladder.sh. ~8 min. Usage: systemd-run --user --unit=alta-llm-pair-timing --collect llm/l3/pair-timing-1p7b.sh
set -u
K=/home/jordan/alta-npu
AI=/home/jordan/Documents/AI_Projects
NEWSHA=1bbe0063
NEW=$AI/npu-llm/bin/jb_prefill-$NEWSHA
J=$AI/npu-llm/models/jb
TOK=$J/aux-135m/gpl3-1400.i32
RD=$K/runs/llm-pair-timing-1p7b-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RD"
cd "$K" || exit 1
if [ -e runs/STOP ]; then echo "runs/STOP is set: clear it (after review) first"; exit 1; fi
if [ "$(pgrep -c -i steam)" != 0 ]; then echo "Steam is running: close it first (it can land on the NPU)"; exit 1; fi
if [ "$(pgrep -c jb_prefill)" != 0 ]; then echo "an engine (the chat?) is running: stop it first"; exit 1; fi
[ "$(sha256sum "$NEW" | cut -c1-8)" = "$NEWSHA" ] || { echo "$NEW is not $NEWSHA"; exit 1; }
[ -z "${LD_PRELOAD:-}" ] || { echo "LD_PRELOAD is set"; exit 1; }
CLEAN=(env -u ETNA_MESA_DEBUG -u ETNA_ML_SHADER -u ETNA_CS_BARRIER_REG_BUDGET -u ETNA_ML_AXI_SRAM
       -u ETNA_ML_V7_KPC_CAP -u ETNA_ML_V7_TILE_H -u ETNA_ML_SHARE_INPUT_TRANSPOSE -u ETNA_ML_V7_TILE_FIT_MAX_IC
       -u ETNA_ML_V7_TILE_FIT_ALWAYS -u ETNA_ML_NO_FLUSH_INDEPENDENT -u JB_DECODE_Q16 -u JB_KV16
       -u JB_HEAD8 -u JB_SERVE_REF_CHUNK -u JB_OFFLINE_FILL -u OMP_WAIT_POLICY -u JB_DECODE_COEF
       ETNA_ML_KEEP_IMAGE_CACHE=1 ETNA_ML_V7_TILE_FIT=262144 ETNA_ML_EXACT_BO=1 ETNA_ML_CACHED_COEFFS=1
       ETNA_ML_SHARE_TENSORS=1 OMP_NUM_THREADS=4 GOMP_CPU_AFFINITY=2-5 JB_DECODE_COEF=1 JB_KV16=1 JB_HEAD8=1)
A17=("$J/real-1p7b-split4" "$J/aux-1p7b/model.jba")
W0=$(journalctl -k -b --no-pager | grep -c 'WARNING')

fail() { # LABEL WHY
   echo "STOPPED at $1: $2 (see $RD and PROGRESS.md)"
   scripts/progress llm-pair-timing FAILED "stopped at $1: $2; $RD"
   exit 1
}

run() { # LABEL ARGS...
   local label=$1; shift
   python3 memwatch/memwatch.py preflight --need-mb 2500 > "$RD/$label-preflight.txt" 2>&1
   local pf=$?
   tail -2 "$RD/$label-preflight.txt"
   [ $pf -le 1 ] || fail "$label" "memwatch: not now (danger / thrashing)"
   echo "== $label: MemAvailable $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB"
   "${CLEAN[@]}" NPU_DEADLINE=1800 scripts/npu-attempt "$label" -- "$NEW" --npu "$@" 2>&1 |
      while IFS= read -r l; do printf '%s %s\n' "$(cut -d' ' -f1 /proc/uptime)" "$l"; done > "$RD/$label.stdout"
   local rc=${PIPESTATUS[0]}
   local w=$(( $(journalctl -k -b --no-pager | grep -c 'WARNING') - W0 ))
   echo "== $label rc=$rc kernel_warnings=$w"
   if [ "$rc" -ne 0 ] || [ -e runs/STOP ] || [ "$w" -ne 0 ]; then fail "$label" "rc=$rc kernel_warnings=$w"; fi
   if grep -q '"identical": false' "$RD/$label.stdout"; then fail "$label" "pair differs from serial"; fi
   grep -q '"identical": true' "$RD/$label.stdout" || fail "$label" "no pair result"
   grep -E '^[0-9.]+ pair ' "$RD/$label.stdout" | cut -d' ' -f2- | cut -c1-200
}

scripts/progress llm-pair-timing STARTING "llm/l3/pair-timing-1p7b.sh (jb_prefill $NEWSHA, 1.7B P 0 / 300 x4): $RD"
run T1-1p7b-pair0 --pair-test 0 --tokens "$TOK" --repeat 4 "${A17[@]}"
run T2-1p7b-pair300 --pair-test 300 --tokens "$TOK" --repeat 4 "${A17[@]}"

python3 - "$RD" "$AI/memwatch-data" > "$RD/timing.txt" <<'PY'
# Each repeat is placed by npu-run's start time (runs/*-LABEL/meta.txt) + the repeat's own total_ms (the uptime stamps
# on the lines are useless: npu-run passes the output on only at exit; fixed 2026-12-02), then its serial and paired
# parts are checked against memwatchd's per-second samples. CLEAN = <= 30 swap-ins/s and <= 1 s with a process blocked,
# in both parts.
import csv, datetime, glob, json, os, statistics as st, sys
rd, md = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(md, "memwatch-*.csv")), key=os.path.getmtime)[-2:]:
    rows += [r for r in csv.DictReader(l for l in open(f) if not l.startswith("#"))]
S = sorted((float(r["up"]), int(r["pswpin"]), int(r["procs_blocked"]), float(r["wall"])) for r in rows)
off = S[-1][3] - S[-1][0]                       # epoch - uptime (this boot's samples)


def win(t0, t1):
    w = [s for s in S if t0 <= s[0] <= t1]
    if len(w) < 2:
        return float("nan"), 99
    return (w[-1][1] - w[0][1]) / max(w[-1][0] - w[0][0], 1), sum(1 for s in w if s[2] > 0)


start = os.path.basename(rd).rsplit("-", 2)[-2:]          # llm-pair-timing-1p7b-YYYYMMDD-HHMMSS: this run's records
for lab in ["T1-1p7b-pair0", "T2-1p7b-pair300"]:
    recs = sorted(d for d in glob.glob(os.path.join(os.path.dirname(rd), "2*-" + lab))
                  if os.path.isdir(d) and os.path.basename(d)[:15] >= "-".join(start))
    if not recs:
        print(f"{lab}: no npu-run record")
        continue
    t0 = datetime.datetime.fromisoformat([l.split(": ", 1)[1].strip() for l in open(os.path.join(recs[0], "meta.txt"))
                                          if l.startswith("start:")][0]).timestamp() - off
    clean = []
    for l in open(os.path.join(recs[0], "stdout.txt")):
        if not l.startswith('{"rep"'):
            continue
        r = json.loads(l)
        t = t0 + r["total_ms"] / 1000
        p_si, p_b = win(t - r["pair_ms"] / 1000, t)
        s_si, s_b = win(t - (r["pair_ms"] + r["serial_ms"]) / 1000 - 0.4, t - r["pair_ms"] / 1000 - 0.2)
        ok = s_si <= 30 and p_si <= 30 and s_b <= 1 and p_b <= 1
        print(f"{lab} rep {r['rep']}: serial {r['serial_ms']:8.1f} (swap-in {s_si:.0f}/s, blocked {s_b} s)  paired "
              f"{r['pair_ms']:8.1f} (swap-in {p_si:.0f}/s, blocked {p_b} s) = {r['serial_ms'] / r['pair_ms']:.2f}x"
              f" -> {'CLEAN' if ok else 'swap-bound'}")
        if ok:
            clean.append(r)
    if clean:
        m = {k: st.median(r[k] for r in clean) for k in ("serial_ms", "pair_ms", "glue_serial_ms", "glue_pair_ms",
                                                         "wait_ms", "readout_ms", "submit_ms")}
        print(f"{lab} CLEAN MEDIAN ({len(clean)} repeats): two chunks serial {m['serial_ms']:.1f} -> paired "
              f"{m['pair_ms']:.1f} ms = {m['serial_ms'] / m['pair_ms']:.2f}x (glue {m['glue_serial_ms']:.0f} -> "
              f"{m['glue_pair_ms']:.0f}, NPU wait {m['wait_ms']:.0f}, read-out {m['readout_ms']:.0f}, submit "
              f"{m['submit_ms']:.0f} ms)")
    else:
        print(f"{lab}: NO clean repeat (all swap-bound)")
PY
cat "$RD/timing.txt"
scripts/progress llm-pair-timing DONE "$RD; $(grep 'CLEAN MEDIAN\|NO clean' "$RD/timing.txt" | tr '\n' ';' | tr -s ' ')"
echo "ALL DONE: $RD"
