// tracecmp: where does a cycle-exact retire trace spend the cycles rvtrace's model doesn't explain?
//
//   zstdcat eval-stock.trace.zst | tracecmp PERINSN.bin [start_pc hex] [units]
//
// stdin: the FPGA session's Verilator retire trace, one line per retired instruction, "<cycle hex> <pc hex> <insn hex>".
// PERINSN.bin: rvtrace's PERINSN=file records for the same program (struct below). Both streams are skipped to the
// first start_pc (default 0x40006f38 = run_eval, the timed pass) and then walked in lockstep until the shorter one
// ends; a pc mismatch stops the walk and is reported. For each instruction: real = its cycle minus the previous
// retirement's, expected = own + the previous instruction's after (branch cycles and wrong-path refills delay the
// next retirement), residual = real - expected. Prints totals per unit (default 3399 = eval's lines), residual by
// instruction kind and context, and the pcs with the largest residual sums.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct perinsn_rec { uint32_t pc; uint16_t own; uint8_t after, flags, l2m, l2w; uint16_t pad; };
#define BASE 0x40000000u
#define WORDS (1u << 20)
static int64_t res_pc[WORDS], real_pc[WORDS], exp_pc[WORDS];
static uint64_t cnt_pc[WORDS];
static uint32_t insn_pc[WORDS];
static uint32_t un_cnt[WORDS], un_prev[WORDS], mm_cnt[WORDS];   // refill disagreements by pc (and the insn before)

enum { K_PLAIN, K_LOAD, K_LOAD_DMISS, K_STORE, K_STORE_AFTER_STORE, K_BRANCH, K_IMISS, K_AFTER_BRANCH_PEN,
       K_AFTER_IMISS, K_IO, K_N };
static const char *kname[K_N] = { "other", "load (D hit)", "load (D miss)", "store, previous not a store",
    "store right after a store", "branch/jump (no I miss)", "I miss on this insn", "first insn after a branch penalty",
    "insn right after an I miss", "I/O access" };
static int64_t k_res[K_N], k_real[K_N], k_exp[K_N]; static uint64_t k_cnt[K_N];
// by L2 events: [type: 0 I miss, 1 D miss (load), 2 store][l2 misses 0..3][write-backs 0..3]
static int64_t l_real[3][4][4], l_exp[3][4][4]; static uint64_t l_cnt[3][4][4];
// stores by real cycles since the previous store retired: 1,2,..,8, 9-16, 17-64, 65+; [l2 miss of this store 0/1]
static int64_t s_res[11][2]; static uint64_t s_cnt[11][2];
// stores by what the previous bus user was (within 40 cycles): 0 none, 1 store, 2 I refill, 3 D refill
static int64_t b_res[4]; static uint64_t b_cnt[4];
// branches/jumps (no I miss on the next insn): model penalty (after: 0,1,2,3,4+) x real extra on the next insn
// (real - own of the next insn: <0, 0, 1, 2, 3, 4, 5+)
static uint64_t bp_cnt[5][7];
static int64_t bpc_res[WORDS]; static uint64_t bpc_cnt[WORDS];   // per branch pc: next-insn residual
static int cmp_bres(const void *a, const void *b)
{
    int64_t x = bpc_res[*(const uint32_t *)a], y = bpc_res[*(const uint32_t *)b];
    return x < y ? 1 : x > y ? -1 : 0;
}

static int cmp_res(const void *a, const void *b)
{
    int64_t x = res_pc[*(const uint32_t *)a], y = res_pc[*(const uint32_t *)b];
    return x < y ? 1 : x > y ? -1 : 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: zstdcat T.zst | tracecmp PERINSN.bin [start_pc] [units]\n"); return 2; }
    FILE *m = fopen(argv[1], "rb");
    if (!m) { perror(argv[1]); return 1; }
    uint32_t start = argc > 2 ? (uint32_t)strtoul(argv[2], NULL, 16) : 0x40006f38u;
    double units = argc > 3 ? atof(argv[3]) : 3399;
    struct perinsn_rec q, prevq = { 0, 0, 0, 0, 0, 0, 0 };
    char line[256];
    uint64_t cyc = 0, prevcyc = 0, n = 0, skipped_m = 0, skipped_t = 0;
    uint32_t pc = 0, iw = 0;
    while (fread(&q, sizeof q, 1, m) == 1 && q.pc != start) skipped_m++;
    if (q.pc != start) { fprintf(stderr, "start pc %08x not in %s\n", start, argv[1]); return 1; }
    for (;;) {
        if (!fgets(line, sizeof line, stdin)) { fprintf(stderr, "start pc %08x not in the trace\n", start); return 1; }
        unsigned long long c; unsigned p, w;
        if (sscanf(line, "%llx %x %x", &c, &p, &w) == 3 && p == start) { cyc = c; pc = p; iw = w; break; }
        skipped_t++;
    }
    int64_t sum_real = 0, sum_exp = 0, hist[130] = { 0 };
    uint64_t last_store = 0, last_bus = 0; int last_bus_kind = 0;
    uint64_t un_n = 0, mm_n = 0; int64_t un_r = 0, mm_r = 0;   // refill disagreements (real >= 40 vs exp < 30, and back)
    int first = 1, mismatch = 0;
    for (;;) {
        if (q.pc != pc) {
            fprintf(stderr, "pc mismatch after %llu instructions: model %08x, trace %08x (cycle %llx)\n",
                    (unsigned long long)n, q.pc, pc, (unsigned long long)cyc);
            mismatch = 1;
            break;
        }
        if (!first) {
            int64_t real = (int64_t)(cyc - prevcyc), exp = (int64_t)q.own + prevq.after, r = real - exp;
            sum_real += real; sum_exp += exp;
            uint32_t k = (pc - BASE) >> 2;
            if (k < WORDS) { res_pc[k] += r; real_pc[k] += real; exp_pc[k] += exp; cnt_pc[k]++; insn_pc[k] = iw; }
            int kind;
            if (q.flags & 64) kind = K_IO;
            else if (q.flags & 1) kind = K_IMISS;
            else if (prevq.flags & 1) kind = K_AFTER_IMISS;
            else if (q.flags & 32) kind = (q.flags & 2) ? K_LOAD_DMISS : K_LOAD;
            else if (q.flags & 4) kind = (prevq.flags & 4) ? K_STORE_AFTER_STORE : K_STORE;
            else if (q.flags & 16) kind = K_BRANCH;
            else if (prevq.after) kind = K_AFTER_BRANCH_PEN;
            else kind = K_PLAIN;
            k_res[kind] += r; k_real[kind] += real; k_exp[kind] += exp; k_cnt[kind]++;
            hist[r < -10 ? 0 : r > 118 ? 129 : r + 11]++;
            if (real >= 40 && exp < 30 && !(q.flags & 4)) { un_n++; un_r += r; if (k < WORDS) { un_cnt[k]++; un_prev[k] = prevq.pc; } }
            if (exp >= 40 && real < 30) { mm_n++; mm_r += r; if (k < WORDS) mm_cnt[k]++; }
            int t = (q.flags & 64) ? -1 : (q.flags & 1) ? 0 : (q.flags & 2) ? 1 : (q.flags & 4) ? 2 : -1;
            if (t == 2) {
                uint64_t g = last_store ? cyc - last_store : 1000;
                int gb = g <= 8 ? (int)g - 1 : g <= 16 ? 8 : g <= 64 ? 9 : 10;
                if (gb < 0) gb = 0;
                s_res[gb][q.l2m ? 1 : 0] += r; s_cnt[gb][q.l2m ? 1 : 0]++;
                int bk = (last_bus && cyc - last_bus <= 40) ? last_bus_kind : 0;
                if (!q.l2m) { b_res[bk] += r; b_cnt[bk]++; }
            }
            if ((prevq.flags & 16) && !(q.flags & 1) && !(prevq.flags & 8)) {
                int a = prevq.after > 4 ? 4 : prevq.after;
                int64_t ex = real - (int64_t)q.own;
                int e = ex < 0 ? 0 : ex >= 5 ? 6 : (int)ex + 1;
                bp_cnt[a][e]++;
                uint32_t kb = (prevq.pc - BASE) >> 2;
                if (kb < WORDS) { bpc_res[kb] += r; bpc_cnt[kb]++; }
            }
            if (q.flags & 4) { last_store = cyc; last_bus = cyc; last_bus_kind = 1; }
            else if (q.flags & 1) { last_bus = cyc; last_bus_kind = 2; }
            else if (q.flags & 2) { last_bus = cyc; last_bus_kind = 3; }
            if (t >= 0) { int a = q.l2m > 3 ? 3 : q.l2m, b = q.l2w > 3 ? 3 : q.l2w;
                l_real[t][a][b] += real; l_exp[t][a][b] += exp; l_cnt[t][a][b]++; }
        }
        first = 0; n++;
        prevq = q; prevcyc = cyc;
        if (fread(&q, sizeof q, 1, m) != 1) break;
        for (;;) {
            if (!fgets(line, sizeof line, stdin)) goto done;
            unsigned long long c; unsigned p, w;
            if (sscanf(line, "%llx %x %x", &c, &p, &w) == 3) { cyc = c; pc = p; iw = w; break; }
        }
    }
done:
    printf("walked %llu instructions in lockstep%s (skipped %llu model records, %llu trace lines before start)\n",
           (unsigned long long)n, mismatch ? " UNTIL A MISMATCH" : "", (unsigned long long)skipped_m,
           (unsigned long long)skipped_t);
    printf("per unit (/%g): real %.1f  expected %.1f  residual %.1f  instructions %.1f\n\n", units, sum_real / units,
           sum_exp / units, (sum_real - sum_exp) / units, n / units);
    printf("refill disagreements per unit: real refill the model lacks %.1f (resid %.1f) | model refill that didn't happen %.1f (resid %.1f)\n\n",
           un_n / units, un_r / units, mm_n / units, mm_r / units);
    printf("%-36s %12s %10s %10s %10s %8s\n", "kind", "count/unit", "real/unit", "exp/unit", "resid/unit", "res/insn");
    for (int k = 0; k < K_N; k++)
        if (k_cnt[k])
            printf("%-36s %12.1f %10.1f %10.1f %10.1f %8.3f\n", kname[k], k_cnt[k] / units, k_real[k] / units,
                   k_exp[k] / units, k_res[k] / units, (double)k_res[k] / (double)k_cnt[k]);
    static const char *tn[3] = { "I miss", "D miss (load)", "store" };
    printf("\nby L2 events (this insn's own refill or store, plus any wrong-path refills it caused):\n");
    printf("%-14s %5s %5s %12s %10s %10s %10s\n", "type", "L2miss", "L2wb", "count/unit", "real/insn", "exp/insn", "resid/unit");
    for (int t = 0; t < 3; t++) for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) if (l_cnt[t][a][b])
        printf("%-14s %5d %5d %12.1f %10.2f %10.2f %10.1f\n", tn[t], a, b, l_cnt[t][a][b] / units,
               (double)l_real[t][a][b] / (double)l_cnt[t][a][b], (double)l_exp[t][a][b] / (double)l_cnt[t][a][b],
               (l_real[t][a][b] - l_exp[t][a][b]) / units);
    static const char *gn[11] = { "1", "2", "3", "4", "5", "6", "7", "8", "9-16", "17-64", "65+" };
    printf("\nstores by real cycles since the previous store (L2 hit | L2 miss): count/unit resid/insn\n");
    for (int g = 0; g < 11; g++)
        printf("  %-6s %9.1f %8.2f | %9.1f %8.2f\n", gn[g], s_cnt[g][0] / units,
               s_cnt[g][0] ? (double)s_res[g][0] / (double)s_cnt[g][0] : 0.0, s_cnt[g][1] / units,
               s_cnt[g][1] ? (double)s_res[g][1] / (double)s_cnt[g][1] : 0.0);
    static const char *bn[4] = { "no bus user within 40", "after a store", "after an I refill", "after a D refill" };
    printf("L2-hit stores by the previous bus user (retired within 40 cycles): count/unit resid/insn resid/unit\n");
    for (int k = 0; k < 4; k++)
        printf("  %-24s %9.1f %8.2f %9.1f\n", bn[k], b_cnt[k] / units, b_cnt[k] ? (double)b_res[k] / (double)b_cnt[k] : 0.0,
               b_res[k] / units);
    printf("\nbranches/jumps (next insn without an I miss, no wrong-path refill): count/unit\n");
    printf("  model after \\ real extra on next:   <0      0      1      2      3      4     5+\n");
    for (int a = 0; a < 5; a++) {
        printf("  %-31s", a == 4 ? "4+" : (const char *[]){ "0", "1", "2", "3" }[a]);
        for (int e = 0; e < 7; e++) printf(" %6.1f", bp_cnt[a][e] / units);
        printf("\n");
    }
    {   static uint32_t bi[WORDS]; uint32_t nb = 0;
        for (uint32_t k = 0; k < WORDS; k++) if (bpc_cnt[k]) bi[nb++] = k;
        qsort(bi, nb, sizeof bi[0], cmp_bres);
        printf("branch pcs whose next insn has the most residual (per unit): pc insn count resid\n");
        for (uint32_t j = 0; j < nb && j < 25; j++)
            printf("  %08x %08x %9.1f %9.1f\n", BASE + 4 * bi[j], insn_pc[bi[j]], bpc_cnt[bi[j]] / units, bpc_res[bi[j]] / units);
    }
    {   uint32_t best[20] = { 0 }, bn = 0;
        for (int pass = 0; pass < 2; pass++) {
            uint32_t *c = pass ? mm_cnt : un_cnt; bn = 0; memset(best, 0, sizeof best);
            for (uint32_t k = 0; k < WORDS; k++) if (c[k]) {
                uint32_t j = bn < 20 ? bn++ : 19;
                if (bn == 20 && c[k] <= c[best[19]]) continue;
                best[j] = k;
                for (; j > 0 && c[best[j]] > c[best[j - 1]]; j--) { uint32_t t = best[j]; best[j] = best[j - 1]; best[j - 1] = t; }
            }
            printf("\n%s (per unit): pc insn count%s\n", pass ? "model refills that didn't happen" : "real refills the model lacks", pass ? "" : " prev_pc");
            for (uint32_t j = 0; j < bn; j++)
                if (pass) printf("  %08x %08x %7.2f\n", BASE + 4 * best[j], insn_pc[best[j]], c[best[j]] / units);
                else printf("  %08x %08x %7.2f  after %08x\n", BASE + 4 * best[j], insn_pc[best[j]], c[best[j]] / units, un_prev[best[j]]);
        }
    }
    printf("\nresidual histogram (cycles: count/unit), nonzero buckets:\n");
    for (int i = 0; i < 130; i++)
        if (hist[i] && hist[i] / units >= 0.5)
            printf("  %s%4d: %10.1f\n", i == 0 ? "<=" : i == 129 ? ">=" : "  ", i == 0 ? -11 : i == 129 ? 118 : i - 11,
                   hist[i] / units);
    static uint32_t idx[WORDS]; uint32_t ni = 0;
    for (uint32_t k = 0; k < WORDS; k++) if (cnt_pc[k]) idx[ni++] = k;
    qsort(idx, ni, sizeof idx[0], cmp_res);
    printf("\ntop pcs by residual (per unit): pc insn count real exp resid\n");
    for (uint32_t j = 0; j < ni && j < 60; j++) {
        uint32_t k = idx[j];
        printf("  %08x %08x %9.1f %9.1f %9.1f %9.1f\n", BASE + 4 * k, insn_pc[k], cnt_pc[k] / units,
               real_pc[k] / units, exp_pc[k] / units, res_pc[k] / units);
    }
    printf("\nmost negative (model too high):\n");
    for (uint32_t j = ni > 15 ? ni - 15 : 0; j < ni; j++) {
        uint32_t k = idx[j];
        printf("  %08x %08x %9.1f %9.1f %9.1f %9.1f\n", BASE + 4 * k, insn_pc[k], cnt_pc[k] / units,
               real_pc[k] / units, exp_pc[k] / units, res_pc[k] / units);
    }
    return mismatch;
}
