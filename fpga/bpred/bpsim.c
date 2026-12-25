// bpsim - branch predictors on rvtrace traces, priced in VexRiscv pipeline cycles.
//
// usage: bpsim TRACE INSNS [--dp N] [--mp N] [--btbp N] [--syms NM_FILE] [--top CONFIG] [--range LO-HI]
//   INSNS    instructions executed while the trace was recorded (rvtrace's traced_insn)
//   --dp     cycles lost when the decode stage redirects fetch (static/dynamic prediction of a taken B or a JAL): 1
//            (measured on the board 2026-12-24; the earlier study used 2, which shifts absolute numbers, not savings)
//   --mp     cycles lost when the branch stage corrects a wrong prediction or resolves a jalr: 4 (memory stage,
//            earlyBranch = false: the recorder's core); 3 with earlyBranch (the CFU core)
//   --btbp   cycles lost on a correct taken prediction made in fetch from a BTB hit: 0 (board; the study used 1)
//   --range  only the transfers whose pc is in [LO, HI) (hex); give INSNS for that range (prof.py)
//   --win    A-B (decimal record indices, rvtrace MARKS=): every record trains the predictors, but only records
//            A..B-1 are priced, so a timed section starts with the state its warm-up left; INSNS = the window's
//   --syms   'nm -n' output of the firmware: prints the functions that lose the most cycles for --top CONFIG
//
// Each configuration = a direction predictor for conditional branches + a front end:
//   decode: targets of B/JAL computed in decode (taken prediction costs dp), every jalr costs mp, optional RAS
//           (a return predicted in decode costs dp)
//   fetch:  a BTB read in fetch (correct taken hit costs btbp); BTB miss falls back to decode as above
// "vex-*" mirror VexRiscv's own STATIC / DYNAMIC / DYNAMIC_TARGET (Fetcher.scala, historyRamSizeLog2 = 10).

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t w0, w1; } Rec;
static Rec *tr;
static size_t ntr;
static int DP = 1, MP = 4, BTBP = 0;   // board 2026-12-24 (K2): dp 1, BTB hit 0; mp not yet measured
static size_t wlo = 0, whi = (size_t)-1;

// ------------------------------------------------------------------ direction predictors
enum { P_STATIC, P_BIMODAL, P_GSHARE, P_PERCEPTRON, P_TAGE, P_PERFECT };

typedef struct {
    int kind;
    // bimodal / gshare
    int log2n, hlen;
    uint8_t *ctr;
    // perceptron
    int rows, h, theta;
    int8_t *w;
    // tage
    int nt, log2t, tagbits, L[8];
    uint16_t *tag[8];
    int8_t *tc[8];
    uint8_t *tu[8];
    int use_alt;
    uint64_t tick;
    // state
    uint64_t ghist;
    // last prediction's context (for update)
    int last_y, prov, alt_pred, prov_pred, idx[8];
    uint16_t tg[8];
} Dir;

static uint32_t fold(uint64_t h, int len, int bits)
{
    if (len < 64) h &= (1ull << len) - 1;
    uint32_t r = 0;
    for (int i = 0; i < len; i += bits) r ^= (uint32_t)(h >> i);
    return r & ((1u << bits) - 1);
}

static void dir_init(Dir *d)
{
    if (d->kind == P_BIMODAL || d->kind == P_GSHARE) {
        d->ctr = malloc((size_t)1 << d->log2n);
        memset(d->ctr, 1, (size_t)1 << d->log2n);              // weakly not taken (VexRiscv: history 0)
    } else if (d->kind == P_PERCEPTRON) {
        d->w = calloc((size_t)d->rows * (size_t)(d->h + 1), 1);
        d->theta = (int)(1.93 * d->h + 14);
    } else if (d->kind == P_TAGE) {
        d->ctr = malloc((size_t)1 << d->log2n);
        memset(d->ctr, 1, (size_t)1 << d->log2n);
        for (int t = 0; t < d->nt; t++) {
            d->tag[t] = calloc((size_t)1 << d->log2t, 2);
            d->tc[t] = calloc((size_t)1 << d->log2t, 1);
            d->tu[t] = calloc((size_t)1 << d->log2t, 1);
        }
    }
}

static int dir_predict(Dir *d, uint32_t pc, uint32_t tgt, int taken)
{
    uint32_t p = pc >> 2;
    switch (d->kind) {
    case P_STATIC: return tgt < pc;
    case P_PERFECT: return taken;
    case P_BIMODAL: return d->ctr[p & ((1u << d->log2n) - 1)] >= 2;
    case P_GSHARE: return d->ctr[(p ^ fold(d->ghist, d->hlen, d->log2n)) & ((1u << d->log2n) - 1)] >= 2;
    case P_PERCEPTRON: {
        int8_t *w = d->w + (size_t)(p % (uint32_t)d->rows) * (size_t)(d->h + 1);
        int y = w[0];
        for (int i = 0; i < d->h; i++) y += ((d->ghist >> i) & 1) ? w[i + 1] : -w[i + 1];
        d->last_y = y;
        return y >= 0;
    }
    case P_TAGE: {
        int mask = (1 << d->log2t) - 1;
        d->prov = -1;
        int alt = -1;
        for (int t = 0; t < d->nt; t++) {
            d->idx[t] = (int)((p ^ (p >> d->log2t) ^ fold(d->ghist, d->L[t], d->log2t)) & (uint32_t)mask);
            d->tg[t] = (uint16_t)((p ^ fold(d->ghist, d->L[t], d->tagbits) ^ (fold(d->ghist, d->L[t], d->tagbits - 1) << 1))
                                  & ((1u << d->tagbits) - 1));
        }
        for (int t = d->nt - 1; t >= 0; t--)
            if (d->tag[t][d->idx[t]] == d->tg[t]) {
                if (d->prov < 0) d->prov = t;
                else if (alt < 0) { alt = t; break; }
            }
        int base = d->ctr[p & ((1u << d->log2n) - 1)] >= 2;
        d->alt_pred = alt >= 0 ? d->tc[alt][d->idx[alt]] >= 0 : base;
        if (d->prov < 0) { d->prov_pred = base; return base; }
        int c = d->tc[d->prov][d->idx[d->prov]];
        d->prov_pred = c >= 0;
        int weak = (c == 0 || c == -1) && d->tu[d->prov][d->idx[d->prov]] == 0;
        return (weak && d->use_alt >= 0) ? d->alt_pred : d->prov_pred;
    }
    }
    return 0;
}

static void sat_ctr(uint8_t *c, int taken) { if (taken) { if (*c < 3) (*c)++; } else if (*c > 0) (*c)--; }

static void dir_update(Dir *d, uint32_t pc, int taken, int pred)
{
    uint32_t p = pc >> 2;
    switch (d->kind) {
    case P_BIMODAL: sat_ctr(&d->ctr[p & ((1u << d->log2n) - 1)], taken); break;
    case P_GSHARE: sat_ctr(&d->ctr[(p ^ fold(d->ghist, d->hlen, d->log2n)) & ((1u << d->log2n) - 1)], taken); break;
    case P_PERCEPTRON: {
        int y = d->last_y;
        if (pred != taken || abs(y) <= d->theta) {
            int8_t *w = d->w + (size_t)(p % (uint32_t)d->rows) * (size_t)(d->h + 1);
            int t = taken ? 1 : -1;
            for (int i = 0; i <= d->h; i++) {
                int x = i == 0 ? 1 : (((d->ghist >> (i - 1)) & 1) ? 1 : -1);
                int v = w[i] + t * x;
                w[i] = (int8_t)(v > 127 ? 127 : v < -128 ? -128 : v);
            }
        }
        break;
    }
    case P_TAGE: {
        int pv = d->prov;
        if (pv >= 0) {
            int8_t *c = &d->tc[pv][d->idx[pv]];
            int weak = (*c == 0 || *c == -1) && d->tu[pv][d->idx[pv]] == 0;
            if (weak && d->prov_pred != d->alt_pred) {
                if (d->alt_pred == taken) { if (d->use_alt < 7) d->use_alt++; }
                else if (d->use_alt > -8) d->use_alt--;
            }
            if (taken) { if (*c < 3) (*c)++; } else if (*c > -4) (*c)--;
            if (d->prov_pred != d->alt_pred) {
                uint8_t *u = &d->tu[pv][d->idx[pv]];
                if (d->prov_pred == taken) { if (*u < 3) (*u)++; } else if (*u > 0) (*u)--;
            }
        } else {
            sat_ctr(&d->ctr[p & ((1u << d->log2n) - 1)], taken);
        }
        if (pred != taken && pv < d->nt - 1) {                 // allocate in a longer table
            int done = 0;
            for (int t = pv + 1; t < d->nt; t++)
                if (d->tu[t][d->idx[t]] == 0) {
                    d->tag[t][d->idx[t]] = d->tg[t];
                    d->tc[t][d->idx[t]] = taken ? 0 : -1;
                    done = 1;
                    break;
                }
            if (!done)
                for (int t = pv + 1; t < d->nt; t++)
                    if (d->tu[t][d->idx[t]]) d->tu[t][d->idx[t]]--;
        }
        if ((++d->tick & ((1u << 18) - 1)) == 0)              // graceful aging of the useful bits
            for (int t = 0; t < d->nt; t++)
                for (int i = 0; i < (1 << d->log2t); i++) d->tu[t][i] >>= 1;
        break;
    }
    }
    d->ghist = (d->ghist << 1) | (uint64_t)taken;
}

// ------------------------------------------------------------------ front ends

typedef struct { uint32_t tag, target; uint8_t wish, valid; } BtbLine;

typedef struct {
    const char *name;
    Dir d;
    int fetch;            // 0 decode, 1 BTB in fetch, 2 = VexRiscv DYNAMIC_TARGET (its own rules, no direction predictor)
    int log2btb, ras_n;
    BtbLine *btb;
    uint32_t ras[64];
    int ras_top;
    // results
    uint64_t lost, cond, cond_wrong, jalr, jalr_wrong, taken_bubbles;
    uint64_t *fn_lost;
} Cfg;

static uint32_t *sym_addr;
static char **sym_name;
static int nsym;

static int sym_of(uint32_t pc)
{
    int lo = 0, hi = nsym - 1, r = -1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        if (sym_addr[m] <= pc) { r = m; lo = m + 1; } else hi = m - 1;
    }
    return r;
}

static void ras_push(Cfg *c, uint32_t a) { if (c->ras_n) { c->ras[c->ras_top % c->ras_n] = a; c->ras_top++; } }
static int ras_pop(Cfg *c, uint32_t *a)
{
    if (!c->ras_n || c->ras_top == 0) return 0;
    c->ras_top--;
    *a = c->ras[c->ras_top % c->ras_n];
    return 1;
}

static void run_cfg(Cfg *c)
{
    dir_init(&c->d);
    if (c->fetch) c->btb = calloc((size_t)1 << c->log2btb, sizeof(BtbLine));
    if (nsym) c->fn_lost = calloc((size_t)nsym + 1, sizeof(uint64_t));
    uint32_t bmask = (1u << c->log2btb) - 1;
    for (size_t k = 0; k < ntr; k++) {
        uint32_t pc = tr[k].w0 & ~3u, kind = tr[k].w0 & 3, tgt = tr[k].w1 & ~3u;
        int taken = (int)(tr[k].w1 & 1), flag = (int)((tr[k].w1 >> 1) & 1);
        int ret = kind == 3 && flag, icall = kind == 2 && flag, indirect = ret || icall || kind == 3;
        uint64_t before = c->lost;
        uint64_t cw = c->cond_wrong, cc = c->cond, jw = c->jalr_wrong, jj = c->jalr;

        if (c->fetch == 2) {                                   // VexRiscv DYNAMIC_TARGET
            BtbLine *l = &c->btb[(pc >> 2) & bmask];
            int hit = l->valid && l->tag == (pc >> (2 + c->log2btb));
            int had = hit && (l->wish & 2);
            int right = had == taken && (!taken || l->target == tgt);
            if (kind == 0) { c->cond++; if (had != taken) c->cond_wrong++; }
            if (indirect) { c->jalr++; if (!right) c->jalr_wrong++; }
            if (right) {
                if (taken) { c->lost += (uint64_t)BTBP; c->taken_bubbles++; }
                if (hit) l->wish = (uint8_t)(l->wish + (l->wish == 2) - (l->wish == 1));
            } else {
                c->lost += (uint64_t)MP;
                if (hit) l->wish = (uint8_t)(l->wish - ((l->wish >> 1) & 1) + !((l->wish >> 1) & 1));
                else { l->valid = 1; l->tag = pc >> (2 + c->log2btb); l->wish = 2; }
                l->target = tgt;
            }
        } else if (kind == 0) {                                // conditional branch
            int pred = dir_predict(&c->d, pc, tgt, taken);
            c->cond++;
            if (pred != taken) { c->cond_wrong++; c->lost += (uint64_t)MP; }
            else if (taken) {
                int hit = 0;
                if (c->fetch) { BtbLine *l = &c->btb[(pc >> 2) & bmask]; hit = l->valid && l->tag == pc && l->target == tgt; }
                c->lost += (uint64_t)(hit ? BTBP : DP);
                c->taken_bubbles++;
            }
            dir_update(&c->d, pc, taken, pred);
        } else {                                               // jal / call / jalr: always taken
            uint32_t rp = 0;
            int ok, cost;
            int hit = 0;
            if (c->fetch) { BtbLine *l = &c->btb[(pc >> 2) & bmask]; hit = l->valid && l->tag == pc && l->target == tgt; }
            if (!indirect) { ok = 1; cost = hit ? BTBP : DP; }
            else if (ret && ras_pop(c, &rp)) { ok = rp == tgt; cost = ok ? (c->fetch ? BTBP : DP) : MP; }
            else { ok = hit; cost = hit ? BTBP : MP; }
            if (indirect) { c->jalr++; if (!ok) c->jalr_wrong++; }
            c->lost += (uint64_t)cost;
            if (ok) c->taken_bubbles++;
            if (kind == 2) ras_push(c, pc + 4);
        }
        if (c->fetch == 1 && taken) {                          // a plain BTB: remember every taken transfer
            BtbLine *l = &c->btb[(pc >> 2) & bmask];
            l->valid = 1; l->tag = pc; l->target = tgt;
        }
        if (k < wlo || k >= whi) {                             // --win: trained, not priced
            c->lost = before; c->cond_wrong = cw; c->cond = cc; c->jalr_wrong = jw; c->jalr = jj;
        }
        if (c->fn_lost) c->fn_lost[sym_of(pc) + 1] += c->lost - before;
    }
}

static int load_syms(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return 0; }
    char buf[512], name[400], t;
    uint32_t a;
    int cap = 4096;
    sym_addr = malloc(sizeof(uint32_t) * (size_t)cap);
    sym_name = malloc(sizeof(char *) * (size_t)cap);
    while (fgets(buf, sizeof buf, f))
        if (sscanf(buf, "%x %c %399s", &a, &t, name) == 3 && (t == 't' || t == 'T') && nsym < cap) {
            sym_addr[nsym] = a;
            sym_name[nsym++] = strdup(name);
        }
    fclose(f);
    return 1;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: bpsim TRACE INSNS [--dp N] [--mp N] [--btbp N] [--syms NM] [--top CFG]\n"); return 2; }
    const char *top = "static";
    uint32_t rlo = 0, rhi = 0xffffffffu;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--dp")) DP = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--mp")) MP = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--btbp")) BTBP = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--syms")) { if (!load_syms(argv[i + 1])) return 1; }
        else if (!strcmp(argv[i], "--top")) top = argv[i + 1];
        else if (!strcmp(argv[i], "--range")) { sscanf(argv[i + 1], "%x-%x", &rlo, &rhi); }
        else if (!strcmp(argv[i], "--win")) { unsigned long long a, b; sscanf(argv[i + 1], "%llu-%llu", &a, &b); wlo = (size_t)a; whi = (size_t)b; }
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    ntr = (size_t)ftell(f) / sizeof(Rec);
    fseek(f, 0, SEEK_SET);
    tr = malloc(ntr * sizeof(Rec));
    if (fread(tr, sizeof(Rec), ntr, f) != ntr) return 1;
    fclose(f);
    size_t keep = 0;                                           // --range LO-HI (hex): only transfers from there
    for (size_t k = 0; k < ntr; k++)
        if ((tr[k].w0 & ~3u) >= rlo && (tr[k].w0 & ~3u) < rhi) tr[keep++] = tr[k];
    ntr = keep;
    double insns = atof(argv[2]);

    Cfg cfgs[] = {
        { .name = "static",            .d = { .kind = P_STATIC } },
        { .name = "vex-dynamic",       .d = { .kind = P_BIMODAL, .log2n = 10 } },
        { .name = "vex-dynamic-target", .fetch = 2, .log2btb = 10 },
        { .name = "vex-dyn-target-256", .fetch = 2, .log2btb = 8 },
        { .name = "gshare-4k-h12",     .d = { .kind = P_GSHARE, .log2n = 12, .hlen = 12 } },
        { .name = "perceptron-64-h16", .d = { .kind = P_PERCEPTRON, .rows = 64, .h = 16 } },
        { .name = "perceptron-128-h32", .d = { .kind = P_PERCEPTRON, .rows = 128, .h = 32 } },
        { .name = "tage-4x256",        .d = { .kind = P_TAGE, .log2n = 10, .nt = 4, .log2t = 8, .tagbits = 8, .L = { 4, 8, 16, 32 } } },
        { .name = "tage+ras8",         .d = { .kind = P_TAGE, .log2n = 10, .nt = 4, .log2t = 8, .tagbits = 8, .L = { 4, 8, 16, 32 } }, .ras_n = 8 },
        { .name = "static+btb256+ras8", .d = { .kind = P_STATIC }, .fetch = 1, .log2btb = 8, .ras_n = 8 },
        { .name = "bimodal+btb256+ras8", .d = { .kind = P_BIMODAL, .log2n = 10 }, .fetch = 1, .log2btb = 8, .ras_n = 8 },
        { .name = "perc64+btb256+ras8", .d = { .kind = P_PERCEPTRON, .rows = 64, .h = 16 }, .fetch = 1, .log2btb = 8, .ras_n = 8 },
        { .name = "tage+btb256+ras8",  .d = { .kind = P_TAGE, .log2n = 10, .nt = 4, .log2t = 8, .tagbits = 8, .L = { 4, 8, 16, 32 } }, .fetch = 1, .log2btb = 8, .ras_n = 8 },
        { .name = "perfect-decode",    .d = { .kind = P_PERFECT }, .ras_n = 64 },
        { .name = "perfect+btb",       .d = { .kind = P_PERFECT }, .fetch = 1, .log2btb = 16, .ras_n = 64 },
    };
    int nc = (int)(sizeof cfgs / sizeof cfgs[0]);
    printf("%zu control transfers, %.0f instructions; penalties dp=%d mp=%d btb=%d\n", ntr, insns, DP, MP, BTBP);
    printf("%-21s %8s %7s %8s %9s %10s %9s\n", "config", "cond-mis", "MPKI", "jalr-mis", "lost/insn", "vs static", "bound");
    double lost_static = 0;
    for (int i = 0; i < nc; i++) {
        run_cfg(&cfgs[i]);
        Cfg *c = &cfgs[i];
        if (i == 0) lost_static = (double)c->lost;
        printf("%-21s %7.2f%% %7.2f %7.1f%% %9.3f %9.1f%% %8.3fx\n", c->name,
               c->cond ? 100.0 * (double)c->cond_wrong / (double)c->cond : 0.0,
               1000.0 * (double)(c->cond_wrong + c->jalr_wrong) / insns,
               c->jalr ? 100.0 * (double)c->jalr_wrong / (double)c->jalr : 0.0,
               (double)c->lost / insns, 100.0 * ((double)c->lost - lost_static) / lost_static,
               (insns + lost_static) / (insns + (double)c->lost));
    }
    if (nsym)
        for (int i = 0; i < nc; i++) {
            if (strcmp(cfgs[i].name, top)) continue;
            printf("\nfunctions losing the most cycles under %s (vs static):\n", top);
            for (int r = 0; r < 14; r++) {
                int best = -1;
                for (int s = 0; s <= nsym; s++)
                    if (cfgs[i].fn_lost[s] && (best < 0 || cfgs[i].fn_lost[s] > cfgs[i].fn_lost[best])) best = s;
                if (best < 0) break;
                printf("  %-28s %10llu  (static %10llu)\n", best ? sym_name[best - 1] : "?",
                       (unsigned long long)cfgs[i].fn_lost[best], (unsigned long long)cfgs[0].fn_lost[best]);
                cfgs[i].fn_lost[best] = 0;
            }
        }
    return 0;
}
