#!/usr/bin/env python3
"""Upper bounds for the AXI SRAM v3 ideas on real programs (needs the CPU PMU: root step 313). No root.
Attaches perf stat (user-space events of each process, all threads) for SECS seconds, all targets at once, plus
wake-ups from /proc. Idea 1 bound: every page walk starts with an L1 TLB refill, so walks <= l1d+l1i TLB refills;
time <= refills x cold-walk cost (ptwalk_bench, idle A53 78 / A73 151 ns; 3 DRAM hogs 688 / ~1000 ns).
Idea 3 bound: if every L2 refill (a DRAM read) were served from the SRAM instead, saved <= refills x (DRAM - SRAM)
latency, serial (no overlap): idle ~150 -> 59 ns, under DRAM load ~600 -> ~100 ns (root step 291).
Usage: measure_programs.py [secs=20] PID[:label] ...
"""
import os, subprocess, sys, time
PERF = '/usr/lib/linux-tools-6.8.0-149/perf'
EV = ['task-clock', 'cycles:u', 'instructions:u', 'armv8_pmuv3/l1d_tlb_refill/', 'armv8_pmuv3/l1i_tlb_refill/',
      'armv8_pmuv3/l2d_cache_refill/', 'armv8_pmuv3/l2d_cache/']

def wakes(pid):
    n = 0
    for t in os.listdir(f'/proc/{pid}/task'):
        try:
            for l in open(f'/proc/{pid}/task/{t}/status'):
                if 'ctxt_switches' in l:
                    n += int(l.split(':')[1])
        except FileNotFoundError:
            pass
    return n

secs = float(sys.argv[1]); targets = []
for a in sys.argv[2:]:
    pid, _, label = a.partition(':')
    targets.append((int(pid), label or open(f'/proc/{pid}/comm').read().strip()))
w0 = {p: wakes(p) for p, _ in targets}
procs = {p: subprocess.Popen([PERF, 'stat', '-x,', '-p', str(p), '-e', ','.join(EV), '--', 'sleep', str(secs)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) for p, _ in targets}
out = {p: pr.communicate()[1] for p, pr in procs.items()}
raw = os.environ.get('RAW')
if raw:
    open(raw, 'w').write(''.join(f'## {p}\n{o}' for p, o in out.items()))
w1 = {p: wakes(p) for p, _ in targets}
print(f"{secs:.0f} s per process, user-space counts. Bounds are upper limits (every TLB refill a cold walk, every L2 refill serial).")
print(f"{'process':<16}{'cpu%':>6}{'wake/s':>8}{'IPC':>6}{'TLBref/kI':>10}{'L2ref/wake':>11}{'L2miss%':>8}"
      f"{'idea1 idle/load':>17}{'idea3 idle/load':>17}")
for p, label in targets:
    v = {}
    for line in out[p].splitlines():
        f = line.split(',')
        if len(f) > 2 and f[0].replace('.', '', 1).isdigit():
            v[f[2].replace(':u', '').replace('/u', '/')] = float(f[0])
    tc = v.get('task-clock', 0) / 1e3            # ms -> s of CPU time
    cyc, ins = v.get('cycles', 0), v.get('instructions', 1)
    tlb = v.get('armv8_pmuv3/l1d_tlb_refill/', 0) + v.get('armv8_pmuv3/l1i_tlb_refill/', 0)
    l2r, l2 = v.get('armv8_pmuv3/l2d_cache_refill/', 0), v.get('armv8_pmuv3/l2d_cache/', 1)
    wk = max(1, w1[p] - w0[p])
    if tc <= 0:
        print(f"{label:<16} no counts: {out[p].strip()[:120]}"); continue
    i1 = (tlb * 115e-9 / tc * 100, tlb * 850e-9 / tc * 100)      # walk cost: mid of A53/A73, idle / loaded
    i3 = (l2r * 91e-9 / tc * 100, l2r * 500e-9 / tc * 100)       # DRAM-SRAM: idle 150-59, loaded ~600-100
    print(f"{label:<16}{100*tc/secs:6.1f}{wk/secs:8.0f}{ins/max(cyc,1):6.2f}{1000*tlb/ins:10.2f}{l2r/wk:11.0f}"
          f"{100*l2r/l2:8.1f}{i1[0]:8.1f}%/{i1[1]:5.0f}%{i3[0]:8.1f}%/{i3[1]:5.0f}%")
