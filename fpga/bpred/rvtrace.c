// rvtrace - RV32IM emulator for the Tang Nano 20K's LiteX/VexRiscv firmware, made to collect branch traces.
//
// It loads the firmware ELF into main RAM, fakes the CSRs the firmware touches (UART, timer0 uptime, SD card
// that never answers), feeds it the lines of a FEED file through the UART one at a time (the next line once the
// firmware is back polling an empty UART, like the daemon's stop-and-wait), and writes one 8-byte record per
// control transfer executed while a line is being handled (boot is not traced):
//   word 0: pc | kind      kind 0 = conditional branch, 1 = jal (not a call), 2 = call (rd = ra/t0), 3 = other jalr
//   word 1: target | bit0 taken | bit1 (kind 2: indirect call, kind 3: return = jalr x0, 0(ra))
// FEED: one line per input line, "<delta_ms> <line>": the virtual clock jumps by delta_ms before the line arrives.
// Everything the firmware transmits goes to TXLOG. custom-0 instructions follow the nncfu v1 C model; --bench
// stops when the program prints "BENCH DONE".
//
// usage: rvtrace FIRMWARE.elf FEED TRACE TXLOG [maxinsn]      (TRACE_FROM_LINE=k: trace from the k-th fed line;
//                                                               PROFILE=file: per-pc counts, 4 bytes per word from RAM base)
//    or: rvtrace --bench BENCH.elf TRACE TXLOG [maxinsn]   (run from _start, trace everything, no UART input)

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RAM_BASE 0x40000000u
#define RAM_SIZE (8u << 20)
#define SRAM_BASE 0x10000000u
#define SRAM_SIZE 0x2000u
#define CSR_BASE 0xf0000000u
#define HZ 60000000ull

static uint8_t *ram, sram[SRAM_SIZE];
static uint32_t x[32], pc;
static uint64_t insn, insn_busy, skip_cycles, latched;
static uint64_t hz_clock, hz_stalls, hz_ready[32];   // hazard(): operand-wait model
static uint64_t c_imiss[2], c_iwp[2], c_dmiss, c_stores, c_io;   // cache model (below rec)
static uint64_t st_pen, dt_pen, c_dthz, c_dtsh, c_dtcold;   // c_dtcold: right BTB-taken whose target line missed
static int dt_pred_taken, dt_lastw_ok, COLDMIS = 1, COLDSH = 0;
static uint32_t dt_pred_idx; static uint8_t dt_saved_wish;   // COLDMIS: the right-predicted transfer awaiting its target fetch
static FILE *feed, *trace, *txlog, *marks;
static uint8_t line[8192];
static uint32_t line_n, line_pos;
static int busy, polls_empty, feed_done, bench, stop;
static uint64_t lines_fed, nrec, kinds[4], taken_b, trace_from = 1;
static uint32_t *prof;                             // PROFILE=file: per-instruction execution counts (traced part)
// PERINSN=file (--bench): between the 1st and 2nd uptime latch (the eval window), one 8-byte record per instruction,
// for comparing with a cycle-exact retire trace: pc, own = 1 + operand stall + 61 x (I miss + D miss) of this
// instruction, after = stock branch cycles + 61 x wrong-path misses it causes (they delay the NEXT retirement),
// flags: 1 I miss, 2 D miss, 4 store, 8 wrong-path miss, 16 branch/jump, 32 load, 64 I/O access.
// PERCORE=1: the same for the DT core (its I-cache, wrong paths and DT branch cycles; the L2 then follows core 1).
static FILE *perinsn; static int nlatch, PK;
// l2m / l2w: misses / dirty write-backs in the stock core's L2 (below) caused by this instruction, own and after.
struct perinsn_rec { uint32_t pc; uint16_t own; uint8_t after, flags, l2m, l2w; uint16_t pad; };

static uint64_t vclock(void) { return insn + skip_cycles; }

static int next_line(void)
{
    static char buf[8192];
    while (fgets(buf, sizeof buf, feed)) {
        char *sp = strchr(buf, ' ');
        if (!sp) continue;
        double dms = atof(buf);
        skip_cycles += (uint64_t)(dms * (HZ / 1000));
        size_t n = strlen(sp + 1);
        memcpy(line, sp + 1, n);
        if (n == 0 || line[n - 1] != '\n') line[n++] = '\n';
        line_n = (uint32_t)n;
        line_pos = 0;
        lines_fed++;
        return 1;
    }
    return 0;
}

static uint32_t csr_read(uint32_t a)
{
    switch (a - CSR_BASE) {
    case 0x5008:                                   // uart rxempty
        if (line_pos < line_n) return 0;
        if (bench) return 1;
        busy = 0;
        if (++polls_empty < 2) return 1;           // the startup drain, then the main loop's first poll
        if (feed_done || !next_line()) { feed_done = 1; stop = 1; return 1; }
        busy = lines_fed >= trace_from;
        return 0;
    case 0x5000: return line_pos < line_n ? line[line_pos++] : 0;   // uart rxtx
    case 0x5004: return 0;                         // txfull
    case 0x5018: return 1;                         // txempty
    case 0x4824: return (uint32_t)(latched >> 32); // timer0 uptime_cycles, high word first
    case 0x4828: return (uint32_t)latched;
    case 0x4810: return 0;                         // timer0 value: busy_wait_us returns at once
    case 0x283c: case 0x2840: return 0x5;          // sdcard cmd/data event: done + timeout -> no card
    case 0x2800: return 0;                         // card detect
    default: return 0;
    }
}

static void csr_write(uint32_t a, uint32_t v)
{
    switch (a - CSR_BASE) {
    case 0x4820: latched = vclock(); nlatch++;     // uptime latch; MARKS=file: '<insn> <trace records>' per latch
        if (marks) fprintf(marks, "%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n", (unsigned long long)insn,
                           (unsigned long long)nrec, (unsigned long long)hz_stalls, (unsigned long long)c_imiss[0],
                           (unsigned long long)c_imiss[1], (unsigned long long)c_iwp[0], (unsigned long long)c_iwp[1],
                           (unsigned long long)c_dmiss, (unsigned long long)c_stores, (unsigned long long)c_io);
        if (marks) fprintf(marks, "  %llu %llu %llu %llu\n", (unsigned long long)st_pen, (unsigned long long)dt_pen,
                           (unsigned long long)c_dthz, (unsigned long long)c_dtcold);
        break;
    case 0x5000: {
        static const char done[] = "BENCH DONE";
        static unsigned m;
        fputc((int)(v & 0xff), txlog);
        m = ((char)v == done[m]) ? m + 1 : ((char)v == done[0]);
        if (m == sizeof done - 1) stop = 1;
        break;
    }
    default: break;
    }
}

static uint8_t *ptr(uint32_t a, uint32_t n)
{
    if (a - RAM_BASE <= RAM_SIZE - n) return ram + (a - RAM_BASE);
    if (a - SRAM_BASE <= SRAM_SIZE - n) return sram + (a - SRAM_BASE);
    return NULL;
}

static uint32_t load(uint32_t a, int n)
{
    uint8_t *p = ptr(a, (uint32_t)n);
    if (p) {
        uint32_t v = 0;
        memcpy(&v, p, (size_t)n);
        return v;
    }
    if (a - CSR_BASE < 0x10000) return csr_read(a & ~3u);
    if (a >= 0x00800000u && a < 0x01000000u) return n == 4 ? 0xffffffffu : n == 2 ? 0xffff : 0xff;   // spiflash
    fprintf(stderr, "load from %08x at pc %08x\n", a, pc);
    stop = 2;
    return 0;
}

static void store(uint32_t a, uint32_t v, int n)
{
    uint8_t *p = ptr(a, (uint32_t)n);
    if (p) { memcpy(p, &v, (size_t)n); return; }
    if (a - CSR_BASE < 0x10000) { csr_write(a & ~3u, v); return; }
    fprintf(stderr, "store to %08x at pc %08x\n", a, pc);
    stop = 2;
}


// Cache model of the recorder SoC (both cores): I and D 4 KiB direct-mapped, 32-byte lines; D write-through, no
// write-allocate. The I-cache exists once per core (0 = stock STATIC, 1 = DYNAMIC_TARGET 1024), because each
// core fetches its own wrong paths: WD instructions after a decode redirect (stock), WM after a memory-stage
// redirect, WB in the bubble of a BTB-predicted taken branch (DT). A wrong-path miss still refills (VexRiscv
// can't cancel a refill) and installs the line. Counts go into MARKS lines.
// ICACHE=bytes / DCACHE=bytes (default 4096 each, direct-mapped, 32-byte lines, up to 128 KiB) for the cache-size runs.
#define CMAX 4096
static uint32_t IMASK = 127, DMASK = 127;
static uint32_t ic_tag[2][CMAX], dc_tag[CMAX];
static uint8_t ic_ok[2][CMAX], dc_ok[CMAX];
static int WMD = 3;   // WMD: DT wrong-path length after a branch-stage redirect (default = WM)
static int WD = 1, WM = 3, WB = 0, HZD = 0, RMISS = 61, DP = 1, MP = 3, MP_DT = 3, BTBP = 0;   // board K1-K9   // board-measured: dp 1, hit 0, refill ~61
static uint64_t dt_lastw[1024];
static uint32_t sh_target = 1; static int sh_btb, SHADOW = 1, FALLBACK = 0, SHMODE = 3;   // DT fetch shadow (see wp_transfer)
static struct { uint32_t tag, target; uint8_t valid, wish; } dt_btb[1024];
// The SoC's L2 between the CPU bus and LiteDRAM (litex wishbone.Cache): L2=bytes (default 128, the Tang Nano 20K
// target's l2_cache_size), 16-byte lines (l2_cache_min_data_width 128), direct-mapped, write-back, write-allocate.
// Fed by the stock core only: I and D refills (two 16-byte lines per 32-byte refill) and every store (write-through).
#define L2MAX 65536
static uint32_t L2MASK = 7, L2SH = 4, l2_tag[L2MAX]; static uint8_t l2_v[L2MAX], l2_d[L2MAX];   // L2LINE=bytes (default 16)
static uint64_t c_l2miss, c_l2wb;
static void l2_access(uint32_t a, int write)
{
    uint32_t l = a >> L2SH, s = l & L2MASK;
    if (l2_v[s] && l2_tag[s] == l) { l2_d[s] |= (uint8_t)write; return; }
    c_l2miss++;
    if (l2_v[s] && l2_d[s]) c_l2wb++;
    l2_v[s] = 1; l2_tag[s] = l; l2_d[s] = (uint8_t)write;
}
static int DBGSET = -1; static uint64_t dbg_n;   // DBGSET=n: log core-1 accesses to I-cache set n in the eval window
static int ic_access(int k, uint32_t a)
{
    uint32_t l = a >> 5, s = l & IMASK;
    if (k == 1 && (int)s == DBGSET && nlatch == 1 && dbg_n < 60 && !(ic_ok[k][s] && ic_tag[k][s] == l)) { dbg_n++;
        fprintf(stderr, "set %x: insn %llu pc %08x access %08x %s (had %08x)\n", s, (unsigned long long)insn, pc, a,
                (ic_ok[k][s] && ic_tag[k][s] == l) ? "hit" : "MISS", ic_tag[k][s] << 5); }
    if (ic_ok[k][s] && ic_tag[k][s] == l) return 0;
    ic_ok[k][s] = 1; ic_tag[k][s] = l;
    if (k == PK) for (uint32_t o = 0; o < 32; o += 1u << L2SH) l2_access((l << 5) + o, 0);
    return 1;
}
static void wrong_path(int k, uint32_t start, int n)
{
    for (int j = 0; j < n; j++)
        if (ic_access(k, start + 4u * (uint32_t)j)) c_iwp[k]++;
}
static void dc_load(uint32_t a)
{
    if (a >= 0x80000000u) { c_io++; return; }
    uint32_t l = a >> 5, s = l & DMASK;
    if (dc_ok[s] && dc_tag[s] == l) return;
    dc_ok[s] = 1; dc_tag[s] = l; c_dmiss++;
    for (uint32_t o = 0; o < 32; o += 1u << L2SH) l2_access((l << 5) + o, 0);
}
static void dc_store(uint32_t a) { if (a >= 0x80000000u) c_io++; else { c_stores++; l2_access(a, 1); } }
static void wp_transfer(uint32_t from, uint32_t kind, uint32_t target, uint32_t bits)
{
    int taken = (int)(bits & 1), indirect = kind == 3 || (kind == 2 && (bits & 2));
    // stock: STATIC in decode (backward B and every jal predicted taken), jalr resolved in memory
    if (kind == 0) {
        int pred = target < from;
        if (pred && taken) wrong_path(0, from + 4, WD);
        else if (pred && !taken) { wrong_path(0, from + 4, WD); wrong_path(0, target, WM); }
        else if (!pred && taken) wrong_path(0, from + 4, WM);
    } else if (!indirect) wrong_path(0, from + 4, WD);
    else wrong_path(0, from + 4, WM);
    // stock branch cycles (STATIC: dp in decode, mp in memory), the same rules as bpsim's "static"
    if (kind == 0) st_pen += (uint64_t)(((target < from) == taken) ? (taken ? DP : 0) : MP);
    else st_pen += (uint64_t)(indirect ? MP : DP);
    // DT: VexRiscv DYNAMIC_TARGET (Fetcher.scala at b6118e5c). The line read in fetch is ignored ("hazard") when
    // the same line was written the cycle before, i.e. when this branch reaches the branch stage exactly HZD
    // cycles after the last write; then no prediction is made and no write happens. The clock is the
    // operand-wait clock plus DT's own branch cycles plus RMISS per refill.
    uint64_t now = hz_clock + dt_pen + (uint64_t)RMISS * (c_imiss[1] + c_iwp[1] + c_dmiss);
    uint32_t i = (from >> 2) & 1023;
    int hzd = HZD > 0 && dt_lastw[i] && now - dt_lastw[i] == (uint64_t)HZD;
    // fetch shadow, fitted to board kernels K1-K9: after any redirect the instruction at target+4 gets no
    // prediction; after a BTB redirect the instruction at the target gets none either (and no history write)
    // SHMODE (bits; default 3 since 2026-12-25: the Verilator DT trace rules out 5, the old kernel fit): 1 = target after
    // a BTB redirect, 2 = target after a branch-stage
    // redirect, 4 = target+4 after any redirect, 8 = target+4 only after a branch-stage redirect
    if (SHADOW && (((SHMODE & 4) && from == sh_target + 4) || ((SHMODE & 8) && !sh_btb && from == sh_target + 4) ||
                   ((SHMODE & 1) && sh_btb && from == sh_target) || ((SHMODE & 2) && !sh_btb && from == sh_target))) { hzd = 1; c_dtsh++; }
    int hit = dt_btb[i].valid && dt_btb[i].tag == (from >> 12);
    int had = hit && !hzd && (dt_btb[i].wish & 2);
    int right = had == taken && (!taken || dt_btb[i].target == target);
    if (hzd) c_dthz++;
    if (right && taken) { sh_target = target; sh_btb = 1; }          // fetch followed the BTB to the target
    else if (!right) { sh_target = taken ? target : from + 4; sh_btb = 0; }   // branch-stage redirect
    if (right && FALLBACK == 1 && !had && kind == 0 && target < from && !taken) dt_pen += (uint64_t)MP_DT;   // fallback guessed taken
    if (right) {
        if (taken) { wrong_path(1, from + 4, WB); dt_pen += (uint64_t)BTBP; dt_pred_taken = 1; dt_pred_idx = i; dt_lastw_ok = hit && !hzd;
                     if (COLDMIS && dt_lastw_ok) { dt_saved_wish = dt_btb[i].wish; } }
        if (hit && !hzd) { dt_btb[i].wish = (uint8_t)(dt_btb[i].wish + (dt_btb[i].wish == 2) - (dt_btb[i].wish == 1)); dt_lastw[i] = now; }
    } else {
        wrong_path(1, had ? dt_btb[i].target : from + 4, WMD);
        // FALLBACK=1 (what-if, not VexRiscv): with no BTB prediction, decode applies the STATIC rule
        // FALLBACK=2: decode redirects only direct jumps (jal) that the BTB didn't predict
        int fb_pred = FALLBACK == 2 ? (kind != 0 && !indirect) : kind == 0 ? target < from : !indirect;
        if (FALLBACK && !had && fb_pred && taken) dt_pen += (uint64_t)DP;
        else dt_pen += (uint64_t)MP_DT;
        if (!hzd) {
            if (hit) dt_btb[i].wish = (uint8_t)(dt_btb[i].wish - ((dt_btb[i].wish >> 1) & 1) + !((dt_btb[i].wish >> 1) & 1));
            else { dt_btb[i].valid = 1; dt_btb[i].tag = from >> 12; dt_btb[i].wish = 2; }
            dt_btb[i].target = target;
            dt_lastw[i] = now;
        }
    }
}
static void rec(uint32_t from, uint32_t kind, uint32_t target, uint32_t bits)
{
    if (!busy && !bench) return;
    wp_transfer(from, kind, target, bits);
    uint32_t w[2] = { from | kind, target | bits };
    fwrite(w, 4, 2, trace);
    nrec++;
    kinds[kind]++;
    if (kind == 0 && (bits & 1)) taken_b++;
}

static int load_elf(const char *path, uint32_t *entry)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 0; }
    uint8_t eh[52];
    if (fread(eh, 1, 52, f) != 52 || memcmp(eh, "\177ELF\1\1", 6)) { fprintf(stderr, "not ELF32 LE\n"); return 0; }
    uint32_t phoff, e;
    uint16_t phnum, phentsize;
    memcpy(&e, eh + 24, 4); memcpy(&phoff, eh + 28, 4); memcpy(&phentsize, eh + 42, 2); memcpy(&phnum, eh + 44, 2);
    *entry = e;
    for (int i = 0; i < phnum; i++) {
        uint32_t ph[8];
        fseek(f, (long)(phoff + (uint32_t)i * phentsize), SEEK_SET);
        if (fread(ph, 4, 8, f) != 8) return 0;
        if (ph[0] != 1) continue;                  // PT_LOAD
        uint8_t *p = ptr(ph[3], ph[5]);
        if (!p) { fprintf(stderr, "segment at %08x outside RAM\n", ph[3]); return 0; }
        memset(p, 0, ph[5]);
        fseek(f, (long)ph[1], SEEK_SET);
        if (fread(p, 1, ph[4], f) != ph[4]) return 0;
    }
    fclose(f);
    return 1;
}

// nncfu v1 (FPGAs/nncfu/fw/bench.c model): f3 0 dot8, 1 dot4, 2 dotw4, 3 setacc, 4 getacc; f7 bit0 fresh, bit1 hi
static uint32_t cfu_acc;
static int32_t s8(uint32_t w, int k) { return (int8_t)(w >> (8 * k)); }
static int32_t s4(uint32_t w, int k) { int32_t v = (int32_t)((w >> (4 * k)) & 15); return v >= 8 ? v - 16 : v; }
static uint32_t cfu(uint32_t f3, uint32_t f7, uint32_t a, uint32_t b)
{
    uint32_t base = (f7 & 1) ? 0 : cfu_acc;
    int32_t d = 0;
    switch (f3) {
    case 0: for (int k = 0; k < 4; k++) d += s8(a, k) * s8(b, k); break;
    case 1: for (int k = 0; k < 8; k++) d += s4(a, k) * s4(b, k); break;
    case 2: { uint32_t h = (f7 & 2) ? b >> 16 : b & 0xffff; for (int k = 0; k < 4; k++) d += s8(a, k) * s4(h, k); break; }
    case 3: cfu_acc = a; return a;
    case 4: return cfu_acc;
    default: return 0;
    }
    cfu_acc = base + (uint32_t)d;
    return cfu_acc;
}

static inline int32_t sext(uint32_t v, int bits) { return (int32_t)(v << (32 - bits)) >> (32 - bits); }

// Operand-wait model of the recorder's VexRiscv "standard" core (GenCoreDefault defaults): registers are read and
// hazards resolved in decode; ALU results bypass from execute, shifts (FullBarrelShifter) from memory (a use right
// after waits 1), loads and mul only from writeback (waits 2, then 1); fits the board's sw8/sw4/sww4a8 exactly
// once branches cost dp=1 / BTB hit 0 (board K2, 2026-12-24); div/rem (DivPlugin, iterative) holds the pipe ~33 cycles. Branch costs are bpsim's job.
// MARKS lines carry the running stall count, so a window's stalls = the difference.
static void hazard(uint32_t op, uint32_t rd, uint32_t f3, uint32_t f7, uint32_t rs1, uint32_t rs2)
{
    int u1 = op == 0x67 || op == 0x63 || op == 0x03 || op == 0x23 || op == 0x13 || op == 0x33 || op == 0x0b ||
             (op == 0x73 && (f3 & 3) && !(f3 & 4));
    int u2 = op == 0x63 || op == 0x23 || op == 0x33 || op == 0x0b;
    uint64_t t = hz_clock + 1;
    if (u1 && rs1 && hz_ready[rs1] > t) t = hz_ready[rs1];
    if (u2 && rs2 && hz_ready[rs2] > t) t = hz_ready[rs2];
    hz_stalls += t - (hz_clock + 1);
    hz_clock = t;
    int lat = 1;
    if (op == 0x03) lat = 3;
    else if (op == 0x33 && f7 == 1) { lat = 3; if (f3 >= 4) { hz_clock += 33; hz_stalls += 33; } }
    else if ((op == 0x13 || op == 0x33) && (f3 == 1 || f3 == 5)) lat = 2;
    if (rd && op != 0x63 && op != 0x23) hz_ready[rd] = hz_clock + (uint64_t)lat;
}

static void run(uint64_t maxinsn)
{
    while (!stop && insn < maxinsn) {
        uint8_t *ip = ptr(pc, 4);
        if (!ip || (pc & 3)) { fprintf(stderr, "fetch fault at %08x\n", pc); stop = 2; break; }
        uint32_t i;
        memcpy(&i, ip, 4);
        uint32_t op = i & 0x7f, rd = (i >> 7) & 31, f3 = (i >> 12) & 7, rs1 = (i >> 15) & 31, rs2 = (i >> 20) & 31;
        uint32_t f7 = i >> 25, a = x[rs1], b = x[rs2], npc = pc + 4, r = 0;
        int wr = 1;
        insn++;
        uint64_t p_hz = hz_stalls, p_im = c_imiss[PK], p_dm = c_dmiss, p_pen = PK ? dt_pen : st_pen, p_wp = c_iwp[PK], p_io = c_io;
        uint64_t p_l2m = c_l2miss, p_l2w = c_l2wb;
        uint32_t p_pc = pc;
        hazard(op, rd, f3, f7, rs1, rs2);
        if (busy || bench) for (int k = 0; k < 2; k++) if (ic_access(k, pc)) {
            c_imiss[k]++;
            if (k == 1 && dt_pred_taken) {   // board K12: a right BTB prediction whose target line misses counts as wrong
                c_dtcold++;
                if (COLDMIS) {
                    dt_pen += (uint64_t)MP_DT;
                    uint32_t j = dt_pred_idx;
                    if (dt_lastw_ok) {                    // undo the right-update, apply the wrong-update
                        uint8_t w = dt_saved_wish;
                        dt_btb[j].wish = (uint8_t)(w - ((w >> 1) & 1) + !((w >> 1) & 1));
                    }
                    sh_target = pc; sh_btb = COLDSH;     // the branch stage redirects to the target; COLDSH=1: the
                                                         // target stays blind too (Verilator DT trace, 2026-12-25)
                }
            }
        }
        dt_pred_taken = 0;
        if (busy || bench) { insn_busy++; if (prof && pc - RAM_BASE < (1u << 20)) prof[(pc - RAM_BASE) >> 2]++; }
        switch (op) {
        case 0x37: r = i & 0xfffff000u; break;                                   // lui
        case 0x17: r = pc + (i & 0xfffff000u); break;                            // auipc
        case 0x6f: {                                                             // jal
            uint32_t imm = ((i >> 31) << 20) | (((i >> 12) & 0xff) << 12) | (((i >> 20) & 1) << 11) | (((i >> 21) & 0x3ff) << 1);
            npc = pc + (uint32_t)sext(imm, 21);
            r = pc + 4;
            rec(pc, (rd == 1 || rd == 5) ? 2 : 1, npc, 1);
            break;
        }
        case 0x67:                                                               // jalr
            npc = (a + (uint32_t)sext(i >> 20, 12)) & ~1u;
            r = pc + 4;
            if (rd == 1 || rd == 5) rec(pc, 2, npc, 1 | 2);
            else rec(pc, 3, npc, 1 | ((rd == 0 && rs1 == 1) ? 2 : 0));
            break;
        case 0x63: {                                                             // branches
            uint32_t imm = ((i >> 31) << 12) | (((i >> 7) & 1) << 11) | (((i >> 25) & 0x3f) << 5) | (((i >> 8) & 0xf) << 1);
            int t;
            switch (f3) {
            case 0: t = a == b; break;
            case 1: t = a != b; break;
            case 4: t = (int32_t)a < (int32_t)b; break;
            case 5: t = (int32_t)a >= (int32_t)b; break;
            case 6: t = a < b; break;
            case 7: t = a >= b; break;
            default: fprintf(stderr, "bad branch at %08x\n", pc); stop = 2; t = 0;
            }
            uint32_t tgt = pc + (uint32_t)sext(imm, 13);
            rec(pc, 0, tgt, (uint32_t)t);
            if (t) npc = tgt;
            wr = 0;
            break;
        }
        case 0x03: {                                                             // loads
            uint32_t ad = a + (uint32_t)sext(i >> 20, 12);
            if (busy || bench) dc_load(ad);
            switch (f3) {
            case 0: r = (uint32_t)(int8_t)load(ad, 1); break;
            case 1: r = (uint32_t)(int16_t)load(ad, 2); break;
            case 2: r = load(ad, 4); break;
            case 4: r = load(ad, 1); break;
            case 5: r = load(ad, 2); break;
            default: stop = 2;
            }
            break;
        }
        case 0x23: {                                                             // stores
            uint32_t ad = a + (uint32_t)sext(((i >> 25) << 5) | ((i >> 7) & 31), 12);
            if (busy || bench) dc_store(ad);
            store(ad, b, f3 == 0 ? 1 : f3 == 1 ? 2 : 4);
            wr = 0;
            break;
        }
        case 0x13: {                                                             // op-imm
            uint32_t imm = (uint32_t)sext(i >> 20, 12), sh = rs2;
            switch (f3) {
            case 0: r = a + imm; break;
            case 1: r = a << sh; break;
            case 2: r = (int32_t)a < (int32_t)imm; break;
            case 3: r = a < imm; break;
            case 4: r = a ^ imm; break;
            case 5: r = (f7 & 0x20) ? (uint32_t)((int32_t)a >> sh) : a >> sh; break;
            case 6: r = a | imm; break;
            case 7: r = a & imm; break;
            }
            break;
        }
        case 0x33:                                                               // op, M extension
            if (f7 == 1) {
                switch (f3) {
                case 0: r = a * b; break;
                case 1: r = (uint32_t)(((int64_t)(int32_t)a * (int64_t)(int32_t)b) >> 32); break;
                case 2: r = (uint32_t)(((int64_t)(int32_t)a * (int64_t)(uint64_t)b) >> 32); break;
                case 3: r = (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32); break;
                case 4: r = b == 0 ? 0xffffffffu : (a == 0x80000000u && b == 0xffffffffu) ? a : (uint32_t)((int32_t)a / (int32_t)b); break;
                case 5: r = b == 0 ? 0xffffffffu : a / b; break;
                case 6: r = b == 0 ? a : (a == 0x80000000u && b == 0xffffffffu) ? 0 : (uint32_t)((int32_t)a % (int32_t)b); break;
                case 7: r = b == 0 ? a : a % b; break;
                }
            } else {
                switch (f3) {
                case 0: r = (f7 & 0x20) ? a - b : a + b; break;
                case 1: r = a << (b & 31); break;
                case 2: r = (int32_t)a < (int32_t)b; break;
                case 3: r = a < b; break;
                case 4: r = a ^ b; break;
                case 5: r = (f7 & 0x20) ? (uint32_t)((int32_t)a >> (b & 31)) : a >> (b & 31); break;
                case 6: r = a | b; break;
                case 7: r = a & b; break;
                }
            }
            break;
        case 0x0f: wr = 0; break;                                                // fence, fence.i
        case 0x73:                                                               // csr*: reads give 0, writes ignored
            if (f3 == 0) {
                if (i == 0x10500073u) { wr = 0; break; }                         // wfi
                fprintf(stderr, "system insn %08x at %08x\n", i, pc); stop = 2; wr = 0; break;
            }
            r = 0;
            break;
        case 0x0b:                                                               // custom-0: nncfu v1 ops
            r = cfu(f3, f7, a, b);
            break;
        default:
            fprintf(stderr, "illegal insn %08x at %08x\n", i, pc);
            stop = 2; wr = 0;
        }
        if (wr && rd) x[rd] = r;
        pc = npc;
        if (perinsn && nlatch == 1) {
            uint64_t own = 1 + (hz_stalls - p_hz) + (uint64_t)RMISS * ((c_imiss[PK] - p_im) + (c_dmiss - p_dm));
            uint64_t aft = ((PK ? dt_pen : st_pen) - p_pen) + (uint64_t)RMISS * (c_iwp[PK] - p_wp);
            struct perinsn_rec q = { p_pc, (uint16_t)(own > 65535 ? 65535 : own), (uint8_t)(aft > 255 ? 255 : aft),
                (uint8_t)((c_imiss[PK] != p_im) | (c_dmiss != p_dm) << 1 | (op == 0x23) << 2 | (c_iwp[PK] != p_wp) << 3 |
                          (op == 0x63 || op == 0x6f || op == 0x67) << 4 | (op == 0x03) << 5 | (c_io != p_io) << 6),
                (uint8_t)(c_l2miss - p_l2m), (uint8_t)(c_l2wb - p_l2w), 0 };
            fwrite(&q, sizeof q, 1, perinsn);
        }
    }
}

int main(int argc, char **argv)
{
    int ai = 1;
    if (argc > 1 && !strcmp(argv[1], "--bench")) { bench = 1; ai = 2; }
    if (argc < ai + (bench ? 3 : 4)) {
        fprintf(stderr, "usage: rvtrace FIRMWARE.elf FEED TRACE TXLOG [maxinsn] | --bench ELF TRACE TXLOG [maxinsn]\n");
        return 2;
    }
    ram = calloc(1, RAM_SIZE);
    uint32_t entry;
    if (!load_elf(argv[ai], &entry)) return 1;
    if (!bench && !(feed = fopen(argv[ai + 1], "r"))) { perror(argv[ai + 1]); return 1; }
    int o = bench ? ai + 1 : ai + 2;
    if (!(trace = fopen(argv[o], "wb"))) { perror(argv[o]); return 1; }
    if (!(txlog = fopen(argv[o + 1], "wb"))) { perror(argv[o + 1]); return 1; }
    uint64_t maxinsn = argc > o + 2 ? strtoull(argv[o + 2], NULL, 0) : 20000000000ull;
    if (getenv("WD")) WD = atoi(getenv("WD"));
    if (getenv("WM")) WM = atoi(getenv("WM"));
    if (getenv("WB")) WB = atoi(getenv("WB"));
    WMD = getenv("WMD") ? atoi(getenv("WMD")) : WM;
    if (getenv("HZD")) HZD = atoi(getenv("HZD"));
    if (getenv("SHADOW")) SHADOW = atoi(getenv("SHADOW"));
    if (getenv("SHMODE")) SHMODE = atoi(getenv("SHMODE"));
    if (getenv("FALLBACK")) FALLBACK = atoi(getenv("FALLBACK"));
    if (getenv("COLDMIS")) COLDMIS = atoi(getenv("COLDMIS"));
    if (getenv("COLDSH")) COLDSH = atoi(getenv("COLDSH"));
    if (getenv("DBGSET")) DBGSET = (int)strtol(getenv("DBGSET"), NULL, 0);
    if (getenv("PERCORE")) PK = atoi(getenv("PERCORE")) ? 1 : 0;
    if (getenv("L2")) { unsigned long b = strtoul(getenv("L2"), NULL, 0);
        if (b < 16 || b > 16ul * L2MAX || (b & (b - 1))) { fprintf(stderr, "L2 must be a power of two, 16..%lu bytes\n", 16ul * L2MAX); return 2; }
        unsigned long ln = getenv("L2LINE") ? strtoul(getenv("L2LINE"), NULL, 0) : 16;
        if (ln < 4 || ln > 32 || (ln & (ln - 1)) || b / ln > L2MAX || b < ln) { fprintf(stderr, "L2LINE must be 4..32, a power of two\n"); return 2; }
        L2SH = (uint32_t)__builtin_ctzl(ln); L2MASK = (uint32_t)(b / ln - 1); }
    if (getenv("PERINSN") && !(perinsn = fopen(getenv("PERINSN"), "wb"))) { perror(getenv("PERINSN")); return 1; }
    for (int k = 0; k < 2; k++) {
        const char *e = getenv(k ? "DCACHE" : "ICACHE"); if (!e) continue;
        unsigned long b = strtoul(e, NULL, 0);
        if (b < 64 || b > 32ul * CMAX || (b & (b - 1))) { fprintf(stderr, "%s must be a power of two, 64..%u bytes\n", k ? "DCACHE" : "ICACHE", 32 * CMAX); return 2; }
        *(k ? &DMASK : &IMASK) = (uint32_t)(b / 32 - 1);
    }
    if (getenv("RMISS")) RMISS = atoi(getenv("RMISS"));
    if (getenv("DP")) DP = atoi(getenv("DP"));
    if (getenv("MP")) MP = atoi(getenv("MP"));
    if (getenv("MP_DT")) MP_DT = atoi(getenv("MP_DT"));
    if (getenv("BTBP")) BTBP = atoi(getenv("BTBP"));
    if (getenv("PROFILE")) prof = calloc(1u << 18, 4);
    if (getenv("MARKS") && !(marks = fopen(getenv("MARKS"), "w"))) { perror("MARKS"); return 1; }
    if (getenv("TRACE_FROM_LINE")) trace_from = strtoull(getenv("TRACE_FROM_LINE"), NULL, 0);
    pc = entry;
    run(maxinsn);
    fclose(trace);
    if (perinsn) fclose(perinsn);
    fclose(txlog);
    if (prof) {
        FILE *pf = fopen(getenv("PROFILE"), "wb");
        if (pf) { fwrite(prof, 4, 1u << 18, pf); fclose(pf); }
    }
    uint64_t traced = bench ? insn : insn_busy;
    fprintf(stderr, "%s: stop=%d pc=%08x insn=%llu traced_insn=%llu lines=%llu records=%llu "
            "(branch %llu, %.1f%% taken; jal %llu; call %llu; jalr %llu)\n",
            argv[ai], stop, pc, (unsigned long long)insn, (unsigned long long)traced, (unsigned long long)lines_fed,
            (unsigned long long)nrec, (unsigned long long)kinds[0], kinds[0] ? 100.0 * taken_b / kinds[0] : 0.0,
            (unsigned long long)kinds[1], (unsigned long long)kinds[2], (unsigned long long)kinds[3]);
    return stop == 2;
}
