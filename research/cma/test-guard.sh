#!/usr/bin/env bash
# Offline tests for system/display-wake-guard (v2). No root, nothing real is touched: fake /sys, /proc and /run
# trees plus fake loginctl / systemctl / logger / runuser / notify-send on PATH. Each scenario's hook is sourced
# by the guard once per tick (uptime advances 2 s per tick) and changes the fake pool or sessions.
# Run: bash ~/alta-npu/research/cma/test-guard.sh
set -u
here=$(cd "$(dirname "$0")" && pwd)
G=$here/../../system/display-wake-guard
pass=0; failed=0
ok()  { pass=$((pass + 1)); echo "  ok   $1"; }
bad() { failed=$((failed + 1)); echo "  FAIL $1"; }
check() { local d=$1; shift; if "$@"; then ok "$d"; else bad "$d"; fi; }
n() { grep -c -- "$2" "$1" 2>/dev/null || true; }

setup() {   # pool_pages used maxchunk
  T=$(mktemp -d "$here/guardtest.XXXXXX")
  local c=$T/sys/kernel/mm/cma/reserved d=$T/sys/kernel/debug/cma/reserved
  mkdir -p "$c" "$d" "$T/sys/class/drm/card0-HDMI-A-1" "$T/proc/sys/vm" "$T/bin" "$T/state/sess" "$T/run/user/1000"
  echo 0 > "$c/alloc_pages_fail"; echo "$1" > "$d/count"; echo "$2" > "$d/used"; echo "$3" > "$d/maxchunk"
  echo On > "$T/sys/class/drm/card0-HDMI-A-1/dpms"; echo enabled > "$T/sys/class/drm/card0-HDMI-A-1/enabled"
  printf 'MemFree: 900000 kB\nSwapFree: 8000000 kB\nCmaTotal: %d kB\nCmaFree: 1000 kB\n' $(( $1 * 4 )) > "$T/proc/meminfo"
  echo "1000.00 0" > "$T/proc/uptime"
  : > "$T/state/calls"; : > "$T/conf"; : > "$T/hook"
  cat > "$T/bin/loginctl" <<'EOF'
#!/bin/bash
st=$FAKE/state
case $1 in
  show-seat) case $4 in ActiveSession) cat "$st/active";; Sessions) cat "$st/sessions";; esac ;;
  show-session) cat "$st/sess/$2/$4" 2>/dev/null ;;
  terminate-session) echo "terminate $2" >> "$st/calls"; [ -x "$st/on_terminate" ] && "$st/on_terminate" "$2" ;;
esac
exit 0
EOF
  for b in systemctl logger runuser; do printf '#!/bin/bash\necho "%s $*" >> "$FAKE/state/calls"\n' "$b" > "$T/bin/$b"; done
  printf '#!/bin/bash\nexit 0\n' > "$T/bin/notify-send"; printf '#!/bin/bash\nexit 0\n' > "$T/bin/sync"
  chmod +x "$T/bin/"*
}
sess() {    # id class name uid  (adds it to seat0 and makes it active)
  mkdir -p "$T/state/sess/$1"; echo "$2" > "$T/state/sess/$1/Class"; echo "$3" > "$T/state/sess/$1/Name"; echo "$4" > "$T/state/sess/$1/User"
  echo "$1" > "$T/state/sessions"; echo "$1" > "$T/state/active"
}
hook() { printf 'echo "$((1000 + tick * 2)).00 0" > "$FAKE/proc/uptime"\n%s\n' "$1" > "$T/hook"; }
on_terminate() { printf '#!/bin/bash\nT=%s\n%s\n' "$T" "$1" > "$T/state/on_terminate"; chmod +x "$T/state/on_terminate"; }
run() {
  FAKE=$T GUARD_SYS=$T/sys GUARD_PROC=$T/proc GUARD_RUN=$T/run GUARD_LOG=$T/log GUARD_CONF=$T/conf \
  GUARD_TICK=0 GUARD_WAIT=0 GUARD_MAX_TICKS=$1 GUARD_NO_UEVENTS=1 GUARD_HOOK=$T/hook PATH=$T/bin:$PATH \
    timeout 120 bash "$G"; echo $? > "$T/rc"
}
done_() { [ "$failed" -gt 0 ] && { echo "  (kept $T)"; return; }; rm -rf "$T"; }
CMA=sys/kernel/debug/cma/reserved
NEWG='mkdir -p $T/state/sess/c2; echo greeter > $T/state/sess/c2/Class; echo gdm > $T/state/sess/c2/Name; echo 128 > $T/state/sess/c2/User; echo c2 > $T/state/sessions; echo c2 > $T/state/active'

echo "1. login screen leaks two sets on a 128 MiB pool -> restart it once, no cache drop"
setup 32768 12561 20207; sess c1 greeter gdm 128
hook "case \$tick in 50) echo 20853 > \$FAKE/$CMA/used;; 70) echo 29145 > \$FAKE/$CMA/used;; esac"
on_terminate "$NEWG; echo 12561 > \$T/$CMA/used"
run 120
check "guard ran to the end (rc 0)" [ "$(cat "$T/rc")" = 0 ]
check "start line says v2" grep -q ' start up=1000 .* v2 area=reserved pool_pages=32768' "$T/log"
check "two STEP lines (+32 MiB each) and one back down" [ "$(n "$T/log" ' STEP ')" = 3 ]
check "LEAK-SEEN once with 2 sets above a 49 MiB start level" grep -q 'LEAK-SEEN .*sets=2 above=64MiB start_level=49MiB' "$T/log"
check "login screen session c1 ended exactly once" [ "$(n "$T/state/calls" 'terminate c1')" = 1 ]
check "restart reported 64 MiB freed, new session c2" grep -q 'GREETER-RESTARTED .*new_session=c2 freed=64MiB useless_restarts=0' "$T/log"
check "no display-manager restart" [ "$(n "$T/state/calls" 'systemctl')" = 0 ]
check "no cache drop, no compaction" [ ! -e "$T/proc/sys/vm/drop_caches" ] && [ ! -e "$T/proc/sys/vm/compact_memory" ]
check "acted only after PERSIST_S (LEAK-SEEN at up=1140, restart at up=1170)" grep -q 'RESTART-GREETER up=1170 ' "$T/log"
done_

echo "2. screen-buffer allocation fails while drivers hold the pool -> restart at once, no cache drop"
setup 32768 31000 900; sess c1 greeter gdm 128
hook "[ \$tick = 12 ] && echo 2073 > \$FAKE/sys/kernel/mm/cma/reserved/alloc_pages_fail"
on_terminate "$NEWG; echo 12561 > \$T/$CMA/used; echo 20000 > \$T/$CMA/maxchunk"
run 40
check "failure logged as drivers-hold-pool" grep -q 'ALLOC-FAIL(+2073 pages) up=1024 .*cause=drivers-hold-pool held=121MiB of 128MiB' "$T/log"
check "login screen ended once" [ "$(n "$T/state/calls" 'terminate c1')" = 1 ]
check "no cache drop, no compaction" [ ! -e "$T/proc/sys/vm/drop_caches" ] && [ ! -e "$T/proc/sys/vm/compact_memory" ]
done_

echo "3. your own TV session leaks -> one notification, never restarted"
setup 32768 12561 20207; sess 2 user jordan 1000; touch "$T/run/user/1000/bus"
hook "[ \$tick = 50 ] && echo 29145 > \$FAKE/$CMA/used"
run 200
check "LEAK-USER logged once" [ "$(n "$T/log" 'LEAK-USER')" = 1 ]
check "notification sent once as jordan" [ "$(n "$T/state/calls" 'runuser -u jordan -- env DBUS_SESSION_BUS_ADDRESS=unix:path=.*/run/user/1000/bus notify-send')" = 1 ]
check "no session ended" [ "$(n "$T/state/calls" 'terminate')" = 0 ]
done_

echo "4. failure with plenty of free blocks (lent program pages) -> compact; drop caches at most once per 10 min"
setup 32768 12561 20207; sess c1 greeter gdm 128
hook "case \$tick in 10) echo 2073 > \$FAKE/sys/kernel/mm/cma/reserved/alloc_pages_fail;; 20) echo 4146 > \$FAKE/sys/kernel/mm/cma/reserved/alloc_pages_fail;; esac"
run 30
check "both failures logged as lent-pages" [ "$(n "$T/log" 'cause=lent-pages')" = 2 ]
check "caches dropped once" [ "$(n "$T/log" 'compacted and dropped caches')" = 1 ]
check "second one compacted only" grep -q 'compacted (cache drop skipped: last one 20 s ago)' "$T/log"
check "drop_caches got 3, compact_memory got 1" [ "$(cat "$T/proc/sys/vm/drop_caches")" = 3 ] && [ "$(cat "$T/proc/sys/vm/compact_memory")" = 1 ]
check "no session ended" [ "$(n "$T/state/calls" 'terminate')" = 0 ]
done_

echo "5. guard starts while the login screen already holds 478 MiB of a 512 MiB pool -> restart"
setup 131072 122573 1006; sess c1 greeter gdm 128; hook ":"
on_terminate "$NEWG; echo 12561 > \$T/$CMA/used"
run 60
check "start level capped at 64 MiB" grep -q 'LEAK-SEEN .*sets=12 above=414MiB start_level=64MiB' "$T/log"
check "login screen ended once" [ "$(n "$T/state/calls" 'terminate c1')" = 1 ]
check "freed 429 MiB" grep -q "GREETER-RESTARTED .*freed=429MiB" "$T/log"
done_

echo "6. restarts that free nothing -> stop after two"
setup 32768 40000 5000; sess c1 greeter gdm 128; hook ":"
printf 'RESTART_GAP_S=20\nPERSIST_S=0\n' > "$T/conf"
on_terminate 'i=$(( $(cat $T/state/n 2>/dev/null || echo 1) + 1 )); echo $i > $T/state/n; s=c$i; mkdir -p $T/state/sess/$s; echo greeter > $T/state/sess/$s/Class; echo gdm > $T/state/sess/$s/Name; echo $s > $T/state/sessions; echo $s > $T/state/active'
run 300
check "exactly two restarts" [ "$(n "$T/state/calls" 'terminate')" = 2 ]
check "second one counted as useless #2" grep -q 'GREETER-RESTARTED .*useless_restarts=2' "$T/log"
check "then restarts off, logged once" [ "$(n "$T/log" 'restarts off: 2 restarts freed nothing')" = 1 ]
done_

echo "7. no debugfs numbers -> still runs; failures get compaction"
setup 32768 12561 20207; sess c1 greeter gdm 128; rm -rf "$T/sys/kernel/debug"
hook "[ \$tick = 10 ] && echo 2073 > \$FAKE/sys/kernel/mm/cma/reserved/alloc_pages_fail"
run 30
check "guard ran to the end (rc 0)" [ "$(cat "$T/rc")" = 0 ]
check "NOTE about missing debugfs" grep -q 'NOTE .*leak detection off' "$T/log"
check "failure handled as lent-pages, largest block unknown" grep -q 'cause=lent-pages largest_free_block=unknown' "$T/log"
check "no session ended" [ "$(n "$T/state/calls" 'terminate')" = 0 ]
done_

echo "8. no login screen comes back -> restart the display manager"
setup 32768 12561 20207; sess c1 greeter gdm 128
hook "[ \$tick = 50 ] && echo 29145 > \$FAKE/$CMA/used"
on_terminate ': > $T/state/sessions; : > $T/state/active'
run 120
check "GREETER-MISSING logged" grep -q 'GREETER-MISSING' "$T/log"
check "systemctl restart display-manager called once" [ "$(n "$T/state/calls" 'systemctl restart display-manager')" = 1 ]
done_

echo "9. TV power state change is logged; RESTART_GREETER=0 only logs"
setup 32768 12561 20207; sess c1 greeter gdm 128; echo RESTART_GREETER=0 > "$T/conf"
hook "case \$tick in 20) echo Off > \$FAKE/sys/class/drm/card0-HDMI-A-1/dpms; echo disabled > \$FAKE/sys/class/drm/card0-HDMI-A-1/enabled;; 50) echo 29145 > \$FAKE/$CMA/used;; esac"
run 120
check "DPMS change logged" grep -q 'DPMS up=1040 On/enabled -> Off/disabled' "$T/log"
check "leak logged once as log-only" [ "$(n "$T/log" 'RESTART_GREETER=0: log only')" = 1 ]
check "no session ended" [ "$(n "$T/state/calls" 'terminate')" = 0 ]
done_

echo "bash -n: $(bash -n "$G" && echo ok)"
echo "$pass passed, $failed failed"
[ "$failed" = 0 ]
