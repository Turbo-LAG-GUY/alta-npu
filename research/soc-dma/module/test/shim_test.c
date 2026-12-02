/* user-space test of alta_dma's descriptor builder + checker (shimmed kernel types) */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdbool.h>
typedef uint32_t u32; typedef uint64_t u64; typedef uint8_t u8; typedef uint64_t dma_addr_t; typedef u32 __le32;
#define BIT(n) (1u << (n))
#define PAGE_SIZE 4096UL
#define BLK_ORDER 4
#define BLK_SIZE (PAGE_SIZE << BLK_ORDER)
#define D_LEN_MAX 0x1ffffU
#define D_EOC BIT(18)
#define D_MODE(m) ((u32)(m) << 20)
#define D_MODE_OF(v) (((v) >> 20) & 0xf)
#define D_ERR BIT(30)
#define D_OWN BIT(31)
#define MODE_DMA 0
#define MODE_MEMSET 2
#define NTBL 16
#define DPT 256
#define MAXJOBS NTBL
#define cpu_to_le32(x) (x)
#define le32_to_cpu(x) (x)
#define min(a,b) ((a)<(b)?(a):(b))
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
#define LOG(fmt, ...) printf("  LOG: " fmt "\n", ##__VA_ARGS__)
#define POISON 0x5a
struct desc { __le32 cfg, src, dst; };
struct buf { unsigned int nblk; void **pg; dma_addr_t *da; int dir; };
struct job { unsigned int t, nd; };
struct ctx { struct desc *tbl[NTBL]; unsigned int ntbl; struct buf src, dst; u32 sram_pa, sram_sz; bool sram_ro; };
static inline struct desc *tdesc(struct ctx *c, unsigned int t) { return c->tbl[t]; }
#include "extracted.inc"
#include "extracted_diag.inc"
static int fails;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); fails++; } } while (0)
static void mkbuf(struct buf *b, unsigned n, u64 base, u64 stride) {
  b->nblk = n; b->da = calloc(n, sizeof(dma_addr_t));
  for (unsigned i = 0; i < n; i++) b->da[i] = base + i * stride;   /* scattered blocks */
}
/* every descriptor must lie inside one block of the right buffer, chunks contiguous and in order */
static void check_cover(struct ctx *c, struct job *jobs, unsigned nj, size_t so, size_t dof, size_t len, size_t chunk) {
  size_t got = 0;
  for (unsigned j = 0; j < nj; j++) {
    CHECK(validate(c, &jobs[j]) == 0, "validate rejected a built job");
    struct desc *d = tdesc(c, jobs[j].t);
    for (unsigned i = 0; i < jobs[j].nd; i++) {
      u32 n = d[i].cfg & D_LEN_MAX;
      CHECK(n <= chunk && n > 0, "chunk size");
      CHECK(d[i].src == (u32)bda(&c->src, so + got), "src address order");
      CHECK(d[i].dst == (u32)bda(&c->dst, dof + got), "dst address order");
      CHECK(!!(d[i].cfg & D_EOC) == (i == jobs[j].nd - 1), "EOC placement");
      got += n;
    }
  }
  CHECK(got == len, "total length");
}
int main(void) {
  struct ctx c = {0};
  for (int i = 0; i < NTBL; i++) c.tbl[i] = calloc(1, PAGE_SIZE);
  c.ntbl = NTBL;
  mkbuf(&c.src, 257, 0x10000000, 0x30000);   /* src blocks 192 KiB apart */
  mkbuf(&c.dst, 257, 0x20000000, 0x50000);
  struct job jobs[MAXJOBS]; unsigned nj;
  size_t cases[][4] = { /* so, dof, len, chunk */
    {8192,16384,64,65536},{0,16384,4096,65536},{4096,40960,4096,2048},{65536,65536,131072,65536},
    {0,0,196608,4096},{3,16389,1000,65536},{0,0,8<<20,65536},{0,0,8<<20,4096},{0,0,1<<20,4096},{100,7,3000000,65536},
    {0,0,8<<20,131071}};
  for (unsigned k = 0; k < sizeof cases / sizeof cases[0]; k++) {
    memset(jobs, 0, sizeof jobs);
    for (int i = 0; i < NTBL; i++) memset(c.tbl[i], 0, PAGE_SIZE);
    int r = build_copy(&c, cases[k][0], cases[k][1], cases[k][2], cases[k][3], MODE_DMA, jobs, &nj);
    printf("case so=%zu dof=%zu len=%zu chunk=%zu -> rc %d, %u jobs, first job %u descs\n",
           cases[k][0], cases[k][1], cases[k][2], cases[k][3], r, nj, r ? 0 : jobs[0].nd);
    CHECK(r == 0, "build failed");
    if (!r) check_cover(&c, jobs, nj, cases[k][0], cases[k][1], cases[k][2], cases[k][3]);
  }
  /* out of range builds must fail */
  CHECK(build_copy(&c, 0, 0, 257 * BLK_SIZE + 1, 65536, 0, jobs, &nj) != 0, "oversize accepted");
  CHECK(build_copy(&c, 0, 0, 16 << 20, 4096, 0, jobs, &nj) == 0, "16 MiB in 4 KiB descs (16 tables) should fit");
  CHECK(build_copy(&c, 0, 0, (16 << 20) + 4096, 4096, 0, jobs, &nj) != 0, "more than 16 tables accepted");
  CHECK(build_copy(&c, 0, 0, 4096, 0x20000, 0, jobs, &nj) != 0, "chunk > 0x1ffff accepted");
  /* validate must reject tampered descriptors */
  build_copy(&c, 0, 16384, 4096, 65536, 0, jobs, &nj);
  struct desc *d = tdesc(&c, 0), save = d[0];
  struct { const char *what; u32 cfg, src, dst; } bad[] = {
    {"dst outside any block", save.cfg, save.src, 0x30000000},
    {"src in dst buffer", save.cfg, save.dst, save.dst},
    {"dst straddles block end", (save.cfg & ~D_LEN_MAX) | 0x1000, save.src, (u32)(c.dst.da[0] + BLK_SIZE - 0x800)},
    {"len 0", save.cfg & ~D_LEN_MAX, save.src, save.dst},
    {"no OWN", save.cfg & ~D_OWN, save.src, save.dst},
    {"mode AES", save.cfg | D_MODE(8), save.src, save.dst},
    {"mode KEY", save.cfg | D_MODE(1), save.src, save.dst},
    {"stray bit 26", save.cfg | BIT(26), save.src, save.dst},
    {"irq bit 17", save.cfg | BIT(17), save.src, save.dst},
    {"no EOC on last", save.cfg & ~D_EOC, save.src, save.dst},
    {"len 0x1ffff past block", (save.cfg & ~D_LEN_MAX) | 0x1ffff, save.src, save.dst},
    {"addr wraps 4G", save.cfg, 0xfffff000, save.dst},
  };
  for (unsigned k = 0; k < sizeof bad / sizeof bad[0]; k++) {
    d[0].cfg = bad[k].cfg; d[0].src = bad[k].src; d[0].dst = bad[k].dst;
    int r = validate(&c, &jobs[0]);
    printf("tamper '%s' -> %d\n", bad[k].what, r);
    CHECK(r != 0, bad[k].what);
  }
  d[0] = save;
  CHECK(validate(&c, &jobs[0]) == 0, "restored desc rejected");
  struct job j0 = { 0, 0 }; CHECK(validate(&c, &j0) != 0, "empty job accepted");
  struct job j1 = { 0, 257 }; CHECK(validate(&c, &j1) != 0, "257 descs accepted");
  struct job j2 = { 16, 1 }; CHECK(validate(&c, &j2) != 0, "table 16 accepted");
  /* hardware write-back (seen in smoke): the engine clears OWN in every descriptor it finished. A reused table
   * must be refused, and rebuilding it (what bench/irq do each rep since v4) must make it valid again. */
  {
    unsigned nj2, j, i;
    CHECK(build_copy(&c, 0, 0, 1 << 20, 4096, 0, jobs, &nj2) == 0, "wb: build");
    for (j = 0; j < nj2; j++) {
      struct desc *d = tdesc(&c, jobs[j].t);
      for (i = 0; i < jobs[j].nd; i++) d[i].cfg &= ~D_OWN;
      CHECK(validate(&c, &jobs[j]) != 0, "wb: finished (OWN cleared) table accepted for a re-kick");
    }
    CHECK(build_copy(&c, 0, 0, 1 << 20, 4096, 0, jobs, &nj2) == 0, "wb: rebuild");
    for (j = 0; j < nj2; j++) CHECK(validate(&c, &jobs[j]) == 0, "wb: rebuilt table rejected");
    printf("write-back: %u tables refused after OWN cleared, accepted after rebuild\n", nj2);
  }
  /* v5: the SRAM window. Without one (stage != sram) nothing there builds or validates. */
  {
    unsigned n2, j, i; int r;
    CHECK(build_x(&c, NULL, 0, &c.dst, 0, 64, 65536, MODE_DMA, jobs, &n2) != 0, "sram: built with no window");
    c.sram_pa = 0xff0c0000; c.sram_sz = 256 << 10;
    r = build_x(&c, NULL, 0, &c.dst, 0, 256 << 10, 65536, MODE_DMA, jobs, &n2);      /* S2D whole window */
    CHECK(r == 0 && n2 == 1 && jobs[0].nd == 4, "sram: S2D 256 KiB = 4 descs");
    for (j = 0; !r && j < n2; j++) CHECK(validate(&c, &jobs[j]) == 0, "sram: S2D rejected");
    CHECK(tdesc(&c, 0)[0].src == 0xff0c0000 && tdesc(&c, 0)[3].src == 0xff0f0000, "sram: S2D src addresses");
    r = build_x(&c, &c.src, 0, NULL, 32 << 10, 192 << 10, 65536, MODE_DMA, jobs, &n2); /* D2S 192 KiB at +32K */
    CHECK(r == 0 && validate(&c, &jobs[0]) == 0, "sram: D2S rejected");
    CHECK(tdesc(&c, 0)[0].dst == 0xff0c8000, "sram: D2S dst address");
    r = build_x(&c, NULL, 0, NULL, 128 << 10, 96 << 10, 65536, MODE_DMA, jobs, &n2);   /* S2S */
    CHECK(r == 0 && validate(&c, &jobs[0]) == 0, "sram: S2S rejected");
    r = build_x(&c, &c.src, 0, NULL, 64 << 10, 65536, 65536, MODE_MEMSET, jobs, &n2);  /* MEMSET into SRAM */
    CHECK(r == 0 && n2 == 1 && jobs[0].nd == 1 && validate(&c, &jobs[0]) == 0, "sram: MEMSET 64 KiB one desc");
    CHECK(build_x(&c, NULL, 200 << 10, &c.dst, 0, 64 << 10, 65536, MODE_DMA, jobs, &n2) != 0, "sram: past window end built");
    /* tampered addresses next to the window */
    r = build_x(&c, NULL, 0, &c.dst, 0, 64, 65536, MODE_DMA, jobs, &n2);
    struct desc *d = tdesc(&c, 0);
    u32 keep = d[0].src;
    d[0].src = 0xff0bffc0; CHECK(validate(&c, &jobs[0]) != 0, "sram: src below window accepted");
    d[0].src = 0xff0fffe0; CHECK(validate(&c, &jobs[0]) != 0, "sram: src crossing window end accepted");
    d[0].src = 0xff000000; CHECK(validate(&c, &jobs[0]) != 0, "sram: NPU floor accepted");
    d[0].src = keep; d[0].dst = 0xff0c0000; CHECK(validate(&c, &jobs[0]) == 0, "sram: dst in window rejected");
    d[0].dst = 0xff100000; CHECK(validate(&c, &jobs[0]) != 0, "sram: dst past SRAM accepted");
    c.sram_pa = 0; c.sram_sz = 0; d[0].dst = 0xff0c0000;
    CHECK(validate(&c, &jobs[0]) != 0, "sram: window address accepted with no window");
    (void)i;
    printf("sram window: builds + checks done\n");
  }
  /* v6: sramdiag's self-naming pattern and classifier */
  {
    static u8 want[4096], got[4096];
    struct dres r;
    const u32 pa = 0xff0c2000;
    dfill(want, 64, pa, 1);
    const u8 w0[8] = { 0x00, 0x20, 0x0c, 0xff, 0x01, 0x50, 0xa6, 0xd1 };
    CHECK(!memcmp(want, w0, 8), "diag: word layout (address low, tag|pass high, little-endian)");
    CHECK(g32(want + 8) == pa + 8, "diag: next word names its own address");
    memcpy(got, want, 64); dclass(got, want, 64, &r); CHECK(r.kind == DK_MATCH, "diag: match");
    memset(got, 0x5a, 64); dclass(got, want, 64, &r); CHECK(r.kind == DK_POISON, "diag: poison");
    memset(got, 0, 64); dclass(got, want, 64, &r); CHECK(r.kind == DK_ZERO, "diag: zeros");
    memset(got, 0xff, 64); dclass(got, want, 64, &r); CHECK(r.kind == DK_ONES, "diag: ones");
    for (int i = 0; i < 64; i += 4) { got[i] = 0xef; got[i+1] = 0xbe; got[i+2] = 0xad; got[i+3] = 0xde; }
    dclass(got, want, 64, &r); CHECK(r.kind == DK_CONST && r.word == 0xdeadbeef, "diag: constant");
    dfill(got, 64, pa - 0x40000, 1); dclass(got, want, 64, &r);
    CHECK(r.kind == DK_TAGGED && r.from == pa - 0x40000 && r.pass == 1 && r.ntag == 8 && r.nagree == 8, "diag: other address");
    dfill(got, 64, pa, 2); dclass(got, want, 64, &r);
    CHECK(r.kind == DK_TAGGED && r.from == pa && r.pass == 2, "diag: same address, stale pass");
    dfill(got, 64, pa + 0x100, 1);
    for (int i = 0; i < 64; i += 8) { u8 t[4]; memcpy(t, got + i, 4); memcpy(got + i, got + i + 4, 4); memcpy(got + i + 4, t, 4); }
    dclass(got, want, 64, &r); CHECK(r.kind == DK_TAGGED && r.nswap == 8 && r.ntag == 0 && r.from == pa + 0x100, "diag: swapped halves");
    memcpy(got, want, 32); memset(got + 32, 0, 32); dclass(got, want, 64, &r);
    CHECK(r.kind == DK_TAGGED && r.from == pa && r.ntag == 4 && r.nagree == 4, "diag: half right, half zeros");
    for (int i = 0; i < 64; i++) got[i] = (u8)(i * 37 + 11);
    dclass(got, want, 64, &r); CHECK(r.kind == DK_OTHER, "diag: other data");
    dfill(want, 4096, 0xff0c0000, 2); memcpy(got, want, 4096); dclass(got, want, 4096, &r); CHECK(r.kind == DK_MATCH, "diag: 4 KiB match");
    got[4095] ^= 1; dclass(got, want, 4096, &r); CHECK(r.kind == DK_TAGGED && r.from == 0xff0c0000 && r.nagree == 511, "diag: 4 KiB one byte off");
    /* the reads sramdiag makes, with a 512 KiB window (0xff080000) and a 256 KiB one (0xff0c0000) */
    u32 wins[2][2] = { { 0xff080000, 512 << 10 }, { 0xff0c0000, 256 << 10 } };
    for (int w = 0; w < 2; w++) {
      unsigned n2; u32 base = wins[w][0], W = wins[w][1];
      u32 rpa[5] = { DIAG_V5_ADDR, base, base + W / 4 + 0x880, base + W - 64, base + W / 2 }, rl[5] = { 64, 64, 64, 64, 4096 };
      c.sram_pa = base; c.sram_sz = W;
      for (int i = 0; i < 5; i++) {
        int rr = build_x(&c, NULL, rpa[i] - base, &c.dst, DIAG_DOF, rl[i], 65536, MODE_DMA, jobs, &n2);
        CHECK(rr == 0 && n2 == 1 && jobs[0].nd == 1 && validate(&c, &jobs[0]) == 0, "diag: read rejected");
        CHECK(tdesc(&c, 0)[0].src == rpa[i] && tdesc(&c, 0)[0].dst == (u32)bda(&c.dst, DIAG_DOF), "diag: read addresses");
      }
    }
    /* sram_ro (sramdiag): reads from the window still pass, the window as a destination is refused */
    c.sram_pa = 0xff080000; c.sram_sz = 512 << 10; c.sram_ro = true;
    { unsigned n3; int rr = build_x(&c, NULL, 0x42000, &c.dst, DIAG_DOF, 64, 65536, MODE_DMA, jobs, &n3);
      CHECK(rr == 0 && validate(&c, &jobs[0]) == 0, "ro: read from window rejected");
      rr = build_x(&c, &c.src, 0, NULL, 0x42000, 64, 65536, MODE_DMA, jobs, &n3);
      CHECK(rr == 0 && validate(&c, &jobs[0]) != 0, "ro: D2S accepted with sram_ro");
      rr = build_x(&c, &c.src, 0, NULL, 0x42000, 64, 65536, MODE_MEMSET, jobs, &n3);
      CHECK(rr == 0 && validate(&c, &jobs[0]) != 0, "ro: MEMSET into window accepted with sram_ro");
      rr = build_x(&c, NULL, 0, NULL, 0x42000, 64, 65536, MODE_DMA, jobs, &n3);
      CHECK(rr == 0 && validate(&c, &jobs[0]) != 0, "ro: S2S accepted with sram_ro");
      c.sram_ro = false;
      CHECK(validate(&c, &jobs[0]) == 0, "ro off: S2S rejected (stage sram must still allow it)"); }
    c.sram_pa = 0; c.sram_sz = 0;
    printf("sramdiag classifier + reads + read-only window: done\n");
  }
  printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
  return fails != 0;
}
