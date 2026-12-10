#!/usr/bin/env bash
# Offline tests for memwatch (no root; the real model.txt, state and data are never touched).
# Run: bash ~/alta-npu/memwatch/test.sh
set -u
H=$(cd "$(dirname "$0")" && pwd); D=$H/bin/memwatchd; PY=${PY:-$HOME/Documents/AI_Projects/.venv/bin/python}
T=$(mktemp -d "${TMPDIR:-/tmp}/memwatch-test.XXXXXX"); trap 'rm -rf "$T"' EXIT
pass=0; failed=0
check() { local d=$1; shift; if "$@"; then pass=$((pass + 1)); echo "  ok   $d"; else failed=$((failed + 1)); echo "  FAIL $d"; fi; }
near() { awk -v a="$1" -v b="$2" -v e="${3:-0.001}" 'BEGIN { exit !((a - b < e) && (b - a < e)) }'; }
col() { awk -F, -v n="$2" '/^#/ { next } !h { h = 1; for (i = 1; i <= NF; i++) if ($i == n) c = i; next } { v = $c } END { print v }' "$1"; }

echo "1. features from a hand-made raw file (replay)"
"$PY" - "$T/raw1.csv" <<'EOF'
import sys
cols = "up,wall,late_ms,probe_ms,probe_age_ms,memtotal,memavail,memfree,cached,anon,shmem,unevict,mlocked,swaptotal,swapfree,zswap,cmafree,pswpin,pswpout,pgmajfault,wsr_anon,wsr_file,allocstall,pgscan_direct,pgsteal_direct,compact_stall,zswpin,zswpout,zswpwb,procs_running,procs_blocked,cpu_total,cpu_iowait".split(",")
with open(sys.argv[1], "w") as f:
    f.write("# synthetic\n" + ",".join(cols) + "\n")
    for i in range(40):
        r = dict.fromkeys(cols, 0)
        r.update(up=1000 + i, memtotal=3856428, memavail=1048576 - i * 1000, cmafree=102400,
                 unevict=200000 + i * 500, pswpin=i * 1000, pswpout=i * 200, pgmajfault=i * 100, wsr_anon=i * 30,
                 wsr_file=i * 70, allocstall=i * 2, procs_blocked=5, cpu_total=i * 100, cpu_iowait=i * 50,
                 probe_ms=(3 if i % 5 == 0 else -1), probe_age_ms=(2500 if i == 37 else 0))
        f.write(",".join(str(r[c]) for c in cols) + "\n")
EOF
printf 'name test\nbias -2\nw lswapin5 0.5\nwatch 0.3\ndanger 0.7\n' > "$T/m1.txt"
"$D" --replay "$T/raw1.csv" --model "$T/m1.txt" > "$T/f1.csv"
check "one output row per input row" [ "$(($(wc -l < "$T/f1.csv") - 1))" = 40 ]
check "avail_nc = (memavail - cmafree) / memtotal" near "$(col "$T/f1.csv" avail_nc)" "$(awk 'BEGIN{print (1048576-39000-102400)/3856428}')" 1e-5
check "drop30 = 30 s of 1000 kB/s, as a fraction of RAM" near "$(col "$T/f1.csv" drop30)" "$(awk 'BEGIN{print 30000/3856428}')" 1e-5
check "lswapin5 = log1p(1000 pages/s)" near "$(col "$T/f1.csv" lswapin5)" 6.90875 1e-4
check "lmajflt5 = log1p(100/s)" near "$(col "$T/f1.csv" lmajflt5)" 4.61512 1e-4
check "lrefault5 = log1p(30 + 70 /s)" near "$(col "$T/f1.csv" lrefault5)" 4.61512 1e-4
check "blocked5 = 5" near "$(col "$T/f1.csv" blocked5)" 5
check "iowait5 = 0.5" near "$(col "$T/f1.csv" iowait5)" 0.5
check "lprobe30 sees the 2500 ms pending probe" near "$(col "$T/f1.csv" lprobe30)" 7.82445 1e-3
check "thrash_now = 1 (5 blocked tasks, 1000 swap-ins/s)" [ "$(col "$T/f1.csv" thrash_now)" = 1 ]
check "risk = sigmoid(-2 + 0.5 * lswapin5)" near "$(col "$T/f1.csv" risk)" "$(awk 'BEGIN{print 1/(1+exp(2-0.5*6.90875))}')" 1e-4

echo "2. live sampling from a fake /proc"
P=$T/proc; mkdir -p "$P/sys/kernel/random"
echo 0123456789abcdef > "$P/sys/kernel/random/boot_id"
printf 'MemTotal:        3856428 kB\nMemFree:           50000 kB\nMemAvailable:     900000 kB\nCached:  1000 kB\nAnonPages: 2000 kB\nShmem: 30 kB\nUnevictable: 230000 kB\nMlocked: 14000 kB\nSwapTotal: 4000000 kB\nSwapFree: 3000000 kB\nZswap: 7000 kB\nCmaFree: 100000 kB\n' > "$P/meminfo"
printf 'pswpin 10\npswpout 20\npgmajfault 30\nworkingset_refault_anon 40\nworkingset_refault_file 50\nallocstall_dma 1\nallocstall_normal 2\nallocstall_movable 3\npgscan_direct 60\npgscan_direct_throttle 999\npgsteal_direct 70\ncompact_stall 80\nzswpin 90\nzswpout 100\nzswpwb 110\n' > "$P/vmstat"
printf 'cpu  1 2 3 4 5 6 7 8 9 10\ncpu0 1 1 1 1 1 1 1 1 1 1\nprocs_running 3\nprocs_blocked 2\n' > "$P/stat"
"$D" --proc "$P" --data "$T/data" --state "$T/state" --model "$T/m1.txt" --interval-ms 200 --ticks 4 2> "$T/live.err"
f=$(ls "$T"/data/memwatch-*-01234567.csv 2>/dev/null | head -1)
check "data file named with the boot id" [ -n "$f" ]
check "4 rows" [ "$(grep -vc '^#' "$f")" = 5 ]
check "meminfo parsed (memavail 900000, cmafree 100000)" [ "$(col "$f" memavail)" = 900000 ] && [ "$(col "$f" cmafree)" = 100000 ]
check "allocstall = sum of allocstall_* (6)" [ "$(col "$f" allocstall)" = 6 ]
check "pgscan_direct ignores pgscan_direct_throttle" [ "$(col "$f" pgscan_direct)" = 60 ]
check "cpu_total = first 8 fields (36), iowait 5" [ "$(col "$f" cpu_total)" = 36 ] && [ "$(col "$f" cpu_iowait)" = 5 ]
check "procs_blocked 2" [ "$(col "$f" procs_blocked)" = 2 ]
check "state.json is valid JSON with level ok" "$PY" -c "import json,sys; s=json.load(open('$T/state/state.json')); sys.exit(s['level']!='ok' or s['avail_nocma_mb']!=781)"
check "level file says ok" [ "$(cat "$T/state/level")" = ok ]
check "mlockall worked (no warning)" bash -c "! grep -q mlockall '$T/live.err'"

echo "3. hook: pause on danger, resume on ok and stop, never the chat engine"
B=$T/bin; mkdir -p "$B"
printf '#!/bin/bash\necho "systemctl $*" >> %s/calls\ncase "$*" in *is-active*alta-chat-engine*) exit 0;; *is-active*alta-kb-embed-bg*) exit 3;; esac\nexit 0\n' "$T" > "$B/systemctl"
printf '#!/bin/bash\necho "notify-send $*" >> %s/calls\n' "$T" > "$B/notify-send"
printf '#!/bin/bash\necho "systemd-run $*" >> %s/calls\n' "$T" > "$B/systemd-run"
chmod +x "$B"/*
mkdir -p "$T/hs"; cp "$T/state/state.json" "$T/hs/state.json"
printf 'PAUSE_UNITS="alta-kb-index.service alta-kb-embed-bg.service"\nNOTIFY_HOLD_S=1\n' > "$T/conf"
echo danger > "$T/hs/level"                       # still in danger when the hold ends
hook() { XDG_CONFIG_HOME=$T/config PATH=$B:$PATH MEMWATCH_CONF=$T/conf MEMWATCH_DATA=$T/hd bash "$H/on-level" "$@"; }
hook danger watch 0.9 "$T/hs/state.json"; sleep 1.6
check "froze the running kb indexer" grep -q 'systemctl --user freeze alta-kb-index.service' "$T/calls"
check "skipped the stopped embedder" bash -c "! grep -q 'freeze alta-kb-embed-bg' '$T/calls'"
check "never touched the chat engine" bash -c "! grep -q 'alta-chat-engine' '$T/calls'"
check "safety resume timer set (15 min)" grep -q 'systemd-run --user --collect --quiet --on-active=15m .* systemctl --user thaw alta-kb-index.service' "$T/calls"
check "critical notification sent" grep -q 'notify-send -u critical' "$T/calls"
check "paused list kept" grep -qx 'alta-kb-index.service' "$T/hs/paused"
echo thrashing > "$T/hs/level"; hook thrashing danger 0.95 "$T/hs/state.json"; sleep 1.6
check "no second freeze, no second notification within NOTIFY_GAP_S" [ "$(grep -c 'freeze' "$T/calls")" = 1 ] && [ "$(grep -c notify-send "$T/calls")" = 1 ]
hook ok thrashing 0.1 "$T/hs/state.json"
check "resumed on ok" grep -q 'systemctl --user thaw alta-kb-index.service' "$T/calls" && [ ! -e "$T/hs/paused" ]
echo alta-kb-index.service > "$T/hs/paused"; : > "$T/calls"
hook stop danger 0 "$T/hs/state.json"
check "resumed on stop" grep -q 'thaw alta-kb-index.service' "$T/calls"
check "events.log written" [ "$(grep -c . "$T/hd/events.log")" -ge 3 ]
rm -f "$T/hs/last_notify"; : > "$T/calls"; echo watch > "$T/hs/level"   # a blip: over before the hold ends
hook danger watch 0.9 "$T/hs/state.json"; sleep 1.6
check "no notification for a blip shorter than NOTIFY_HOLD_S" bash -c "! grep -q notify-send '$T/calls'"
check "the blip still paused the helpers" grep -q 'freeze alta-kb-index.service' "$T/calls"

echo danger > "$T/hs/level"; : > "$T/calls"
hook danger watch 0.9 "$T/hs/state.json"
mkdir -p "$T/config/alta-memwatch"
touch "$T/config/alta-memwatch/notifications-muted"; sleep 1.6
check "mute suppresses a pending popup" bash -c "! grep -q notify-send '$T/calls'"
check "mute preserves notification cooldown" test ! -e "$T/hs/last_notify"
rm "$T/config/alta-memwatch/notifications-muted"
hook danger watch 0.9 "$T/hs/state.json"; sleep 1.6
check "unmute restores popups" grep -q notify-send "$T/calls"

echo "4. status and preflight"
UP=$(cut -d' ' -f1 /proc/uptime)
mkst() { printf '{"up":%s,"wall":0,"level":"%s","risk":%s,"thrash_now":false,"level_since_up":%s,"memtotal_mb":3766,"memavail_mb":%s,"avail_nocma_mb":%s,"cmafree_mb":0,"unevictable_mb":0,"swapfree_mb":2000,"swapin_pages_s":0,"majflt_s":0,"blocked":0.0,"probe_ms":3,"late_ms":0,"model":"t","watch":0.30,"danger":0.80}\n' "$UP" "$1" "$2" "$UP" "$3" "$4" > "$T/st/state.json"; }
mkdir -p "$T/st"; cp "$H/model.txt" "$T/model.txt"
mw() { MEMWATCH_STATE=$T/st MEMWATCH_MODEL=$T/model.txt "$PY" "$H/memwatch.py" "$@" > "$T/out" 2>&1; echo $?; }
mkst ok 0.02 2400 2300
check "status ok -> exit 0" [ "$(mw status)" = 0 ]
check "preflight 500 MB ordinary fits -> 0" [ "$(mw preflight --need-mb 500)" = 0 ]
check "preflight 1800 MB pinned with 2300 outside the pool -> tight 1" [ "$(mw preflight --need-mb 1800 --pinned)" = 1 ]
mkst danger 0.85 700 600
check "status danger -> exit 2" [ "$(mw status)" = 2 ]
check "preflight while in danger -> 2" [ "$(mw preflight --need-mb 100)" = 2 ]
printf '{"up":1,"level":"ok"}\n' > "$T/st/state.json"
check "stale state -> status 4 (daemon not running)" [ "$(mw status)" = 4 ]

echo "5. trainer on synthetic boots with thrash events"
"$PY" - "$T/train" <<'EOF'
import os, sys, random
out = sys.argv[1]; os.makedirs(out)
cols = "up,wall,late_ms,probe_ms,probe_age_ms,memtotal,memavail,memfree,cached,anon,shmem,unevict,mlocked,swaptotal,swapfree,zswap,cmafree,pswpin,pswpout,pgmajfault,wsr_anon,wsr_file,allocstall,pgscan_direct,pgsteal_direct,compact_stall,zswpin,zswpout,zswpwb,procs_running,procs_blocked,cpu_total,cpu_iowait".split(",")
def boot(name, events, dips, seed, n=2400):
    rnd = random.Random(seed); acc = dict.fromkeys(cols, 0.0)
    with open(os.path.join(out, name), "w") as f:
        f.write("# synthetic\n" + ",".join(cols) + "\n")
        for i in range(n):
            avail, swin, mf, blk, probe = 2000000 + rnd.uniform(-5e4, 5e4), rnd.uniform(0, 20), rnd.uniform(0, 30), 0, 3
            for e in events:
                if e - 150 <= i < e:                     # run-up: memory falls, swap-in starts
                    k = (i - (e - 150)) / 150; avail = 2000000 - k * 1700000; swin = 20 + k * 300; mf = 30 + k * 200
                elif e <= i < e + 60:                    # thrash
                    avail, swin, mf, blk, probe = 250000, 2500, 1500, 9, 3000
            for d in dips:                               # memory dip without swapping (a calm big job)
                if d <= i < d + 120: avail = 900000
            acc["pswpin"] += swin; acc["pgmajfault"] += mf; acc["cpu_total"] += 600; acc["cpu_iowait"] += 300 if blk else 5
            r = dict(acc); r.update(up=1000 + i, memtotal=3856428, memavail=avail, cmafree=20000, unevict=230000,
                                    procs_blocked=blk, probe_ms=probe if i % 5 == 0 else -1,
                                    probe_age_ms=probe if blk else 0)
            f.write(",".join("%.1f" % r[c] for c in cols) + "\n")
boot("memwatch-20261201-000000-aaaaaaaa.csv", [700, 1700], [], 1)
boot("memwatch-20261202-000000-bbbbbbbb.csv", [1200], [400], 2)
boot("memwatch-20261203-000000-cccccccc.csv", [900], [1500], 3)
boot("memwatch-20261204-000000-dddddddd.csv", [], [600, 1600], 4)
EOF
MEMWATCH_DATA=$T/train MEMWATCH_MODEL=$T/model.txt "$PY" "$H/memwatch.py" train > "$T/train.out" 2>&1; rc=$?
check "train ran (rc 0)" [ "$rc" = 0 ]
check "found 4 thrash events in 3 files" grep -q '4 thrash events in 3 files' "$T/train.out"
check "held-out AUC of the new model > 0.9" "$PY" -c "import re,sys; m=re.search(r'new ([0-9.]+)', open('$T/train.out').read()); sys.exit(not (m and float(m.group(1)) > 0.9))"
check "new model written (trained-...)" grep -q '^name trained-' "$T/model.txt"
check "old model kept as a backup" [ "$(ls "$T"/model.txt.* 2>/dev/null | wc -l)" -ge 1 ]
check "learned: less memory -> more risk, more swap-in -> more risk" "$PY" -c "
w={l.split()[1]:float(l.split()[2]) for l in open('$T/model.txt') if l.startswith('w ')}
import sys; sys.exit(not (w['avail_nc'] < 0 and w['lswapin30'] > 0))"
MEMWATCH_DATA=$T/train MEMWATCH_MODEL=$T/model.txt "$PY" "$H/memwatch.py" report > "$T/report.out" 2>&1
check "report lists the events" grep -q 'events at uptime' "$T/report.out"
rm -f "$T"/train/memwatch-2026120[234]*.csv
MEMWATCH_DATA=$T/train MEMWATCH_MODEL=$T/model.txt "$PY" "$H/memwatch.py" train > "$T/train2.out" 2>&1
check "with 2 events in 1 file it refuses to train" grep -q 'not enough thrash events' "$T/train2.out"

echo "6. shutdown churn: an event in the 2 minutes before a clean-stop marker is not a thrash event"
echo "# stop up=2750.0" >> "$T"/train/memwatch-20261201-000000-aaaaaaaa.csv     # its events start at up 1700 and 2700
MEMWATCH_DATA=$T/train MEMWATCH_MODEL=$T/model.txt "$PY" "$H/memwatch.py" report > "$T/report2.out" 2>&1
check "the event at 1700 still counts" grep -q 'events at uptime 1700$' "$T/report2.out"
check "the event at 2700 (50 s before the stop) is ignored" bash -c "! grep -q '2700' '$T/report2.out'"
"$D" --proc "$P" --data "$T/data6" --state "$T/state6" --interval-ms 100 --ticks 3 2>/dev/null
check "memwatchd writes a stop marker on a clean exit" grep -q '^# stop up=' "$T"/data6/memwatch-*.csv

echo "$pass passed, $failed failed"
[ "$failed" = 0 ]
