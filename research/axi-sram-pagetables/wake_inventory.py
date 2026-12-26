#!/usr/bin/env python3
"""Which threads wake up repeatedly, and how much CPU does each wake-up cost? Read-only /proc sampling, no root.
Usage: wake_inventory.py [seconds=30]  -> top threads by wake-ups/s with CPU per wake-up and the core type they ran on."""
import os, sys, time
CLK = os.sysconf('SC_CLK_TCK')
A53 = {0, 1}

def snap():
    out = {}
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            for tid in os.listdir(f'/proc/{pid}/task'):
                b = f'/proc/{pid}/task/{tid}'
                st = open(f'{b}/stat').read()
                comm = st[st.index('(') + 1:st.rindex(')')]
                f = st[st.rindex(')') + 2:].split()
                cpu = (int(f[11]) + int(f[12])) / CLK
                core = int(f[36])
                sw = {}
                for line in open(f'{b}/status'):
                    if line.startswith(('voluntary_ctxt', 'nonvoluntary_ctxt')):
                        k, v = line.split(':'); sw[k] = int(v)
                pcomm = open(f'/proc/{pid}/comm').read().strip()
                out[int(tid)] = (pcomm, comm, cpu, sw.get('voluntary_ctxt_switches', 0) + sw.get('nonvoluntary_ctxt_switches', 0), core)
        except (FileNotFoundError, ProcessLookupError, ValueError, PermissionError):
            pass
    return out

secs = float(sys.argv[1]) if len(sys.argv) > 1 else 30
t0, a = time.monotonic(), snap()
cores = {}
end = t0 + secs
while time.monotonic() < end:          # sample the core each thread last ran on, once a second
    time.sleep(1)
    for tid, v in snap().items():
        cores.setdefault(tid, []).append(v[4])
b, dt = snap(), time.monotonic() - t0
rows = []
for tid, (pc, c, cpu, sw, _) in b.items():
    if tid not in a:
        continue
    w = (sw - a[tid][3]) / dt
    cu = (cpu - a[tid][2]) / dt
    if w < 0.5:
        continue
    cs = cores.get(tid, [])
    little = sum(x in A53 for x in cs) / len(cs) if cs else 0
    rows.append((w, cu, pc, c, tid, little))
rows.sort(reverse=True)
tw = sum(r[0] for r in rows); tc = sum(r[1] for r in rows)
print(f"{secs:.0f} s, {len(rows)} threads waking >= 0.5/s, total {tw:.0f} wake-ups/s, {100*tc:.1f}% of one core")
print(f"{'wakes/s':>8} {'cpu%':>6} {'us/wake':>8} {'on A53':>6}  process / thread")
for w, cu, pc, c, tid, little in rows[:30]:
    print(f"{w:8.1f} {100*cu:6.2f} {1e6*cu/w:8.0f} {100*little:5.0f}%  {pc} / {c} ({tid})")
