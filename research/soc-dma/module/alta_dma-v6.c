// SPDX-License-Identifier: GPL-2.0
/*
 * alta_dma - BENCH-ONLY research module: the A311D (G12B) crypto block's DMA engine used as a plain memory-copy
 * engine (descriptor mode 0 = MODE_DMA). Part of ~/alta-npu/research/soc-dma (see HANDOFF.md there).
 *
 * Device: binds the booted DT node "amlogic,g12a-crypto" (/soc/crypto@3e000) only to get its IRQ (GIC SPI 180) and
 * a struct device for the DMA API. That node's reg (0x3e000) is wrong (it sits directly under /soc, so it says DRAM),
 * so the registers are mapped at 0xff63e000 = bus@ff600000 + 0x3e000, where upstream's v12 dts (inside the apb bus)
 * and Amlogic's vendor G12A tree (aml_dma, reg 0xff63e000 0x48, IRQ 180) put them.
 * Register layout (32-bit words): the vendor "TXLX" layout, which the vendor G12A tree uses ("amlogic,aml_txlx_dma")
 * and which matches upstream's g12a pdata (status_reg = 8): T0..T5 kick at words 0..5, STS0..5 at words 8..13,
 * CFG at word 0x10, SEC at word 0x11. Kick = write (table phys | 2) to T0; done = STS0 != 0; clear = write 0xf.
 * Descriptor (12 bytes): cfg = len:17 irq:1 eoc:1 loop:1 mode:4 begin:1 end:1 op_mode:2 enc:1 block:1 err:1 own:1,
 * then 32-bit src and dst physical addresses.
 *
 * One stage per load, module parameter stage=peek|smoke|memset|bench|irq|sram|sramdiag. Results go to the kernel log as
 * "alta_dma: ..." lines, ending with "alta_dma: RESULT stage=<s> PASS|FAIL ..."; module init fails when the stage
 * fails, so insmod's exit code is the verdict. The root step rmmods it after a PASS.
 *
 * Guard rails:
 *  - only T0 (word 0) and STS0 (word 8) are ever read or written (rd()/wr() refuse every other offset; v2);
 *  - every descriptor is checked before every kick: owner bit, mode 0 or 2, length 1..0x1ffff, src inside one of
 *    this module's source blocks, dst inside one of its destination blocks, EOC exactly on the last one;
 *  - buffers are 64 KiB page blocks mapped with the streaming DMA API, and the mapping must be the identity
 *    (dma address == physical address, below 4 GiB): no swiotlb bounce, no address the engine can't express;
 *  - descriptor tables are single pages (never cross 4 KiB; at most 256 descriptors);
 *  - every job has a timeout; after a timeout the engine counts as stuck: nothing is freed or unmapped (the
 *    engine may still write into those pages), every later job is refused, and the stage FAILs;
 *  - only thread T0 is used (the thread both the vendor driver and upstream use for the normal world).
 * No CMA: dma_alloc_coherent is not used for data (CmaFree is usually near 0 on this board).
 *
 * v2 (2026-12-01): v1's peek read all 18 words. Word 0 (T0) read fine, word 1 (T1) gave a synchronous external
 * abort (run 20261201-124521, CPU 1, oops in dump_regs); an earlier v1 peek hung the board with nothing logged.
 * So T1..T5, CFG and SEC count as secure-only. v2 touches ONLY word 0 (T0) and word 8 (STS0), the two registers
 * the vendor driver uses (meson_txlx_data: .thread = TXLX_DMA_T0, .status = TXLX_DMA_STS0); every access goes
 * through rd()/wr(), which refuse any other offset. The HHI_GCLK_OTHER2 read is gone: it read 0xdeadbeff, a value
 * the firmware returns for a register it hides from Linux, so it told nothing. Before the first STS0 read and the
 * first kick a crit-level line is logged (journald writes crit lines to disk at once) followed by a pause, so a
 * hang leaves the access that caused it in the journal. The root step runs peek/smoke/memset on CPU 1 (an A53, the
 * core where the abort was survivable) and bench/irq on CPU 5.
 *
 * v3 (2026-12-01, after v2's peek + smoke passed): memset's first pass is 64 B mid-block instead of 4 KiB (MEMSET's
 * length unit was untested; smoke showed mode 0 counts bytes). Nothing else changed.
 *
 * v4 (2026-12-01): bench and irq rebuild their descriptor tables before every rep. The engine clears OWN in each
 * descriptor it finishes, so v3's bench (tables built once per size) was refused by validate() at its second kick
 * (runs/20261201-134645, no harm done). Nothing else changed.
 *
 * v5 (2026-12-01, after v4's full run PASSED: ~147 MB/s DRAM -> DRAM): stage sram. The engine reads and writes a
 * 256 KiB window of the AXI SRAM (module params sram_phys / sram_len) that the root step holds through
 * /dev/alta-sram; validate() accepts that window as a source or destination only in this stage. One builder
 * (build_x) now serves DRAM blocks and the SRAM window; build_copy is DRAM -> DRAM through it. Earlier stages
 * behave as in v4.
 *
 * v6 (2026-12-01, after v5's first SRAM read delivered wrong data and Jordan asked how sure "can't reach the SRAM"
 * is): stage sramdiag, READ-ONLY for the SRAM. The CPU fills the held window (256 or 512 KiB) with a pattern whose
 * every 8-byte word names its own address, then the engine reads 64 B at v5's address (0xff0c2000) and at three
 * other window spots, plus 4 KiB, into this module's DRAM block; twice, with a different pattern each pass. Each
 * read logs the bytes delivered, STS0, the descriptor after write-back and the time, and is classified (the SRAM's
 * bytes / dst untouched / zeros / ones / constant / window data from another address / other data, and whether it
 * changed with the SRAM). DRAM -> DRAM control copies of the same sizes first. No engine write ever targets the
 * SRAM (validate() refuses the window as a destination in this stage); the CPU checks after every read that the
 * window is unchanged. Other stages behave as in v5.
 */
#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/of.h>
#include <linux/io.h>
#include <linux/ioport.h>
#include <linux/dma-mapping.h>
#include <linux/delay.h>
#include <linux/ktime.h>
#include <linux/sort.h>
#include <linux/interrupt.h>
#include <linux/completion.h>
#include <linux/workqueue.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/gfp.h>
#include <linux/mm.h>
#include <linux/cpu.h>
#include <linux/atomic.h>
#include <linux/sizes.h>

#define ADMA_VERSION "6"

#define ADMA_BASE	0xff63e000UL
#define ADMA_SIZE	0x48

/* the only two registers this module may touch (see v2 above) */
#define REG_T0		0x00	/* word 0 */
#define REG_STS0	0x20	/* word 8 */

#define D_LEN_MAX	0x1ffffU
#define D_EOC		BIT(18)
#define D_MODE(m)	((u32)(m) << 20)
#define D_MODE_OF(v)	(((v) >> 20) & 0xf)
#define D_ERR		BIT(30)
#define D_OWN		BIT(31)
#define MODE_DMA	0x0
#define MODE_MEMSET	0x2

#define BLK_ORDER	4
#define BLK_SIZE	(PAGE_SIZE << BLK_ORDER)	/* 64 KiB */
#define NTBL		16
#define DPT		256				/* descriptors per table (one page holds 341) */
#define POISON		0x5a
#define MAXJOBS		NTBL

static char *stage = "peek";
module_param(stage, charp, 0444);
MODULE_PARM_DESC(stage, "peek | smoke | memset | bench | irq | sram | sramdiag");
static int cpu = 5;
module_param(cpu, int, 0444);
MODULE_PARM_DESC(cpu, "CPU the stage runs on, peek included (default 5, an A73; 0-1 are A53s)");
static unsigned int maxkib = 8192;
module_param(maxkib, uint, 0444);
MODULE_PARM_DESC(maxkib, "largest bench copy in KiB (default 8192, max 16384)");
/* v5, stage sram: a 256 KiB window of the AXI SRAM that the root step holds through /dev/alta-sram */
static ulong sram_phys;
module_param(sram_phys, ulong, 0444);
MODULE_PARM_DESC(sram_phys, "stage sram/sramdiag: physical start of the held AXI SRAM window (inside 0xff080000..0xff100000)");
static uint sram_len;
module_param(sram_len, uint, 0444);
MODULE_PARM_DESC(sram_len, "stage sram: window size, must be 262144 (sramdiag: 262144 or 524288)");
#define SRAM_POOL_PA	0xff080000UL	/* AXI SRAM 0xff000000 + alta_sram's npu_kib (512): the CPU/GPU part starts here */
#define SRAM_END_PA	0xff100000UL
#define SRAM_WIN	SZ_256K

struct desc {
	__le32 cfg;
	__le32 src;
	__le32 dst;
};

struct buf {
	unsigned int nblk;
	struct page **pg;
	dma_addr_t *da;
	enum dma_data_direction dir;
};

struct job {
	unsigned int t, nd;
};

struct ctx {
	struct device *dev;
	void __iomem *regs;
	int irq;
	bool stuck;
	bool use_irq;
	struct page *tblpg[NTBL];
	dma_addr_t tblda[NTBL];
	unsigned int ntbl;
	struct buf src, dst;
	struct completion done;
	u32 irq_sts;
	u64 t_irq;
	u64 t_kick;
	atomic_t nirq;
	u32 first_sts, other_sts;
	unsigned int nsts_other;
	u32 sram_pa, sram_sz;		/* v5: held SRAM window (0/0 outside stage sram: nothing in SRAM passes validate) */
	void __iomem *sram;		/* its write-combine mapping */
	bool sram_ro;			/* v6 sramdiag: validate() refuses the window as a destination */
	u32 last_sts;			/* v6: STS0 of the last finished job */
	u64 last_ns;			/* v6: time of the last run_jobs() */
};

static int stage_result = -ENODEV;

#define LOG(fmt, ...) pr_info("alta_dma: " fmt "\n", ##__VA_ARGS__)

/* register access: T0 and STS0 only; anything else is a bug in this module and is refused */
static u32 rd(struct ctx *c, unsigned int off)
{
	if (WARN_ON_ONCE(off != REG_T0 && off != REG_STS0))
		return 0;
	return readl(c->regs + off);
}

static void wr(struct ctx *c, unsigned int off, u32 v)
{
	if (WARN_ON_ONCE(off != REG_T0 && off != REG_STS0))
		return;
	writel(v, c->regs + off);
}

/* a crit-level line (journald syncs it to disk at once), then a pause so it lands before a risky first access */
static void crumb(const char *what)
{
	pr_crit("alta_dma: NEXT %s on cpu %d (if the board hangs now, this access did it)\n", what,
		raw_smp_processor_id());
	msleep(1500);
}

/* ---------------- buffers ---------------- */

static inline u8 *bva(struct buf *b, size_t off)
{
	return (u8 *)page_address(b->pg[off / BLK_SIZE]) + off % BLK_SIZE;
}

static inline dma_addr_t bda(struct buf *b, size_t off)
{
	return b->da[off / BLK_SIZE] + off % BLK_SIZE;
}

static bool identity_ok(struct page *p, dma_addr_t da, size_t len)
{
	return da == page_to_phys(p) && (u64)da + len <= 0x100000000ULL;
}

static int buf_alloc(struct ctx *c, struct buf *b, unsigned int nblk, enum dma_data_direction dir)
{
	unsigned int i;

	memset(b, 0, sizeof(*b));
	b->dir = dir;
	b->pg = kcalloc(nblk, sizeof(*b->pg), GFP_KERNEL);
	b->da = kcalloc(nblk, sizeof(*b->da), GFP_KERNEL);
	if (!b->pg || !b->da)
		return -ENOMEM;
	for (i = 0; i < nblk; i++) {
		struct page *p = alloc_pages(GFP_KERNEL | __GFP_NOWARN, BLK_ORDER);
		dma_addr_t da;

		if (!p)
			return -ENOMEM;
		memset(page_address(p), POISON, BLK_SIZE);
		da = dma_map_page(c->dev, p, 0, BLK_SIZE, dir);
		if (dma_mapping_error(c->dev, da)) {
			__free_pages(p, BLK_ORDER);
			return -ENOMEM;
		}
		if (!identity_ok(p, da, BLK_SIZE)) {
			LOG("REFUSED: block mapping is not the identity below 4 GiB (phys %pa dma %pad)",
			    &(phys_addr_t){page_to_phys(p)}, &da);
			dma_unmap_page(c->dev, da, BLK_SIZE, dir);
			__free_pages(p, BLK_ORDER);
			return -EFAULT;
		}
		b->pg[i] = p;
		b->da[i] = da;
		b->nblk = i + 1;
	}
	return 0;
}

static void buf_free(struct ctx *c, struct buf *b)
{
	unsigned int i;

	if (c->stuck)
		return;		/* leaked on purpose: the engine may still write into these pages */
	for (i = 0; i < b->nblk; i++) {
		dma_unmap_page(c->dev, b->da[i], BLK_SIZE, b->dir);
		__free_pages(b->pg[i], BLK_ORDER);
	}
	kfree(b->pg);
	kfree(b->da);
	memset(b, 0, sizeof(*b));
}

static int tbl_alloc(struct ctx *c)
{
	unsigned int i;

	for (i = 0; i < NTBL; i++) {
		struct page *p = alloc_page(GFP_KERNEL | __GFP_ZERO);
		dma_addr_t da;

		if (!p)
			return -ENOMEM;
		da = dma_map_page(c->dev, p, 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
		if (dma_mapping_error(c->dev, da)) {
			__free_page(p);
			return -ENOMEM;
		}
		if (!identity_ok(p, da, PAGE_SIZE)) {
			LOG("REFUSED: table mapping is not the identity below 4 GiB");
			dma_unmap_page(c->dev, da, PAGE_SIZE, DMA_BIDIRECTIONAL);
			__free_page(p);
			return -EFAULT;
		}
		c->tblpg[i] = p;
		c->tblda[i] = da;
		c->ntbl = i + 1;
	}
	return 0;
}

static void tbl_free(struct ctx *c)
{
	unsigned int i;

	if (c->stuck)
		return;
	for (i = 0; i < c->ntbl; i++) {
		dma_unmap_page(c->dev, c->tblda[i], PAGE_SIZE, DMA_BIDIRECTIONAL);
		__free_page(c->tblpg[i]);
	}
	c->ntbl = 0;
}

static inline struct desc *tdesc(struct ctx *c, unsigned int t)
{
	return page_address(c->tblpg[t]);
}

/* sync [off, off+len) of a buffer, block by block */
static void bsync(struct ctx *c, struct buf *b, size_t off, size_t len, bool for_cpu)
{
	while (len) {
		size_t o = off % BLK_SIZE, n = min_t(size_t, len, BLK_SIZE - o);
		dma_addr_t base = b->da[off / BLK_SIZE];

		if (for_cpu)
			dma_sync_single_range_for_cpu(c->dev, base, o, n, b->dir);
		else
			dma_sync_single_range_for_device(c->dev, base, o, n, b->dir);
		off += n;
		len -= n;
	}
}

static size_t btotal(struct buf *b)
{
	return (size_t)b->nblk * BLK_SIZE;
}

/* first offset in [off, off+len) whose byte is not v, or -1 */
static long bcheck(struct buf *b, size_t off, size_t len, u8 v)
{
	while (len) {
		size_t o = off % BLK_SIZE, n = min_t(size_t, len, BLK_SIZE - o);
		u8 *p = bva(b, off), *bad = memchr_inv(p, v, n);

		if (bad)
			return off + (bad - p);
		off += n;
		len -= n;
	}
	return -1;
}

/* first offset (relative) where dst[doff..] differs from src[soff..], or -1 */
static long bdiff(struct buf *s, size_t soff, struct buf *d, size_t doff, size_t len)
{
	size_t done = 0;

	while (done < len) {
		size_t n = len - done;
		u8 *a = bva(s, soff + done), *b = bva(d, doff + done);
		size_t i;

		n = min_t(size_t, n, BLK_SIZE - (soff + done) % BLK_SIZE);
		n = min_t(size_t, n, BLK_SIZE - (doff + done) % BLK_SIZE);
		if (memcmp(a, b, n)) {
			for (i = 0; i < n; i++)
				if (a[i] != b[i])
					return done + i;
		}
		done += n;
	}
	return -1;
}

static void bfill(struct buf *b, size_t off, size_t len, u64 seed)
{
	while (len) {
		size_t o = off % BLK_SIZE, n = min_t(size_t, len, BLK_SIZE - o);
		u8 *p = bva(b, off);
		size_t i;

		for (i = 0; i + 8 <= n; i += 8) {
			u64 x = seed + off + i;

			x ^= x >> 31;
			x *= 0x9e3779b97f4a7c15ULL;
			x ^= x >> 29;
			memcpy(p + i, &x, 8);
		}
		for (; i < n; i++)
			p[i] = (u8)(seed * 31 + off + i);
		off += n;
		len -= n;
	}
}

/* ---------------- descriptors + jobs ---------------- */

static bool in_buf(struct buf *b, u32 a, u32 len)
{
	unsigned int i;

	for (i = 0; i < b->nblk; i++)
		if ((u64)a >= b->da[i] && (u64)a + len <= (u64)b->da[i] + BLK_SIZE)
			return true;
	return false;
}

/* v5: the held SRAM window (empty outside stage sram) */
static bool in_sram(struct ctx *c, u32 a, u32 len)
{
	return c->sram_sz && (u64)a >= c->sram_pa && (u64)a + len <= (u64)c->sram_pa + c->sram_sz;
}

/* An endpoint is a DRAM buffer (64 KiB blocks, not contiguous) or, with b == NULL, the SRAM window (contiguous). */
static u32 ep_addr(struct ctx *c, struct buf *b, size_t off)
{
	return b ? (u32)bda(b, off) : c->sram_pa + (u32)off;
}

static size_t ep_room(struct buf *b, size_t off)	/* bytes before the next block edge */
{
	return b ? BLK_SIZE - off % BLK_SIZE : D_LEN_MAX;
}

static size_t ep_total(struct ctx *c, struct buf *b)
{
	return b ? btotal(b) : c->sram_sz;
}

/* Build a transfer [so, so+len) of sb -> [dof, dof+len) of db into tables 0.., split at chunk and block edges. */
static int build_x(struct ctx *c, struct buf *sb, size_t so, struct buf *db, size_t dof, size_t len, size_t chunk,
		   u32 mode, struct job *jobs, unsigned int *njobs)
{
	unsigned int t = 0, nd = 0, j = 0;

	if (!len || chunk == 0 || chunk > D_LEN_MAX)
		return -EINVAL;
	if (so + len > ep_total(c, sb) || dof + len > ep_total(c, db))
		return -EINVAL;
	while (len) {
		size_t n = min(len, chunk);
		struct desc *d;

		n = min_t(size_t, n, ep_room(sb, so));
		n = min_t(size_t, n, ep_room(db, dof));
		if (nd == DPT) {
			jobs[j++] = (struct job){ t, nd };
			t++;
			nd = 0;
			if (t >= c->ntbl || j >= MAXJOBS)
				return -E2BIG;
		}
		d = tdesc(c, t) + nd;
		d->cfg = cpu_to_le32(D_OWN | D_MODE(mode) | (u32)n);
		d->src = cpu_to_le32(ep_addr(c, sb, so));
		d->dst = cpu_to_le32(ep_addr(c, db, dof));
		so += n;
		dof += n;
		len -= n;
		nd++;
	}
	jobs[j++] = (struct job){ t, nd };
	for (t = 0; t < j; t++) {
		struct desc *d = tdesc(c, jobs[t].t) + jobs[t].nd - 1;

		d->cfg = cpu_to_le32(le32_to_cpu(d->cfg) | D_EOC);
	}
	*njobs = j;
	return 0;
}

/* DRAM src buffer -> DRAM dst buffer (every stage before v5) */
static int build_copy(struct ctx *c, size_t so, size_t dof, size_t len, size_t chunk, u32 mode,
		      struct job *jobs, unsigned int *njobs)
{
	return build_x(c, &c->src, so, &c->dst, dof, len, chunk, mode, jobs, njobs);
}

static int validate(struct ctx *c, struct job *jb)
{
	struct desc *d;
	unsigned int i;

	if (jb->t >= c->ntbl || jb->nd == 0 || jb->nd > DPT)
		return -EINVAL;
	d = tdesc(c, jb->t);
	for (i = 0; i < jb->nd; i++) {
		u32 v = le32_to_cpu(d[i].cfg), len = v & D_LEN_MAX, m = D_MODE_OF(v);
		u32 s = le32_to_cpu(d[i].src), t = le32_to_cpu(d[i].dst);
		bool last = i == jb->nd - 1;

		if (!(v & D_OWN) || (m != MODE_DMA && m != MODE_MEMSET) || len == 0 ||
		    !!(v & D_EOC) != last || (v & ~(D_OWN | D_EOC | D_MODE(0xf) | D_LEN_MAX)) ||
		    !(in_buf(&c->src, s, len) || in_sram(c, s, len)) ||
		    !(in_buf(&c->dst, t, len) || (!c->sram_ro && in_sram(c, t, len)))) {
			LOG("REFUSED: descriptor %u of table %u failed the check: cfg %08x src %08x dst %08x",
			    i, jb->t, v, s, t);
			return -EFAULT;
		}
	}
	return 0;
}

static irqreturn_t adma_irq(int irq, void *data)
{
	struct ctx *c = data;
	u32 s = rd(c, REG_STS0);

	if (!s)
		return IRQ_NONE;
	c->t_irq = ktime_get_ns();
	wr(c, REG_STS0, 0xf);
	c->irq_sts = s;
	atomic_inc(&c->nirq);
	complete(&c->done);
	return IRQ_HANDLED;
}

static void note_sts(struct ctx *c, u32 s)
{
	c->last_sts = s;
	if (!c->first_sts)
		c->first_sts = s;
	else if (s != c->first_sts) {
		c->other_sts = s;
		c->nsts_other++;
	}
}

/*
 * Kick one job on T0 and wait. Poll mode: spin on STS0 (sleep-poll after 50 ms). IRQ mode: wait for the handler.
 * Returns 0, -ETIMEDOUT (engine stuck: everything leaked), or -EPROTO (IRQ mode: job done but no IRQ).
 */
static int run_job(struct ctx *c, struct job *jb, u64 timeout_ns, u64 *ns)
{
	u64 t0, now;
	u32 s;
	int ret;

	if (c->stuck)
		return -EIO;
	ret = validate(c, jb);
	if (ret)
		return ret;
	dma_sync_single_for_device(c->dev, c->tblda[jb->t], PAGE_SIZE, DMA_BIDIRECTIONAL);
	s = rd(c, REG_STS0);
	if (s) {
		LOG("STS0 was %08x before a kick, clearing", s);
		wr(c, REG_STS0, 0xf);
		if (rd(c, REG_STS0)) {
			LOG("REFUSED: STS0 does not clear");
			return -EBUSY;
		}
	}
	if (c->use_irq) {
		unsigned long left;

		reinit_completion(&c->done);
		t0 = ktime_get_ns();
		c->t_kick = t0;
		wr(c, REG_T0, (u32)c->tblda[jb->t] | 2);
		left = wait_for_completion_timeout(&c->done, nsecs_to_jiffies(timeout_ns));
		now = ktime_get_ns();
		if (!left) {
			s = rd(c, REG_STS0);
			if (s) {
				wr(c, REG_STS0, 0xf);
				LOG("IRQ mode: job finished (STS0 %08x) but no interrupt arrived", s);
				return -EPROTO;
			}
			c->stuck = true;
			LOG("TIMEOUT (irq mode) after %llu ns: engine counts as stuck, buffers leaked", now - t0);
			return -ETIMEDOUT;
		}
		note_sts(c, c->irq_sts);
		*ns = now - t0;
	} else {
		t0 = ktime_get_ns();
		wr(c, REG_T0, (u32)c->tblda[jb->t] | 2);
		for (;;) {
			s = rd(c, REG_STS0);
			if (s)
				break;
			now = ktime_get_ns();
			if (now - t0 > timeout_ns) {
				c->stuck = true;
				LOG("TIMEOUT after %llu ns: STS0 %08x, T0 %08x: engine counts as stuck, buffers leaked",
				    now - t0, rd(c, REG_STS0), rd(c, REG_T0));
				return -ETIMEDOUT;
			}
			if (now - t0 > 50 * NSEC_PER_MSEC)
				usleep_range(20, 50);
			else
				cpu_relax();
		}
		now = ktime_get_ns();
		wr(c, REG_STS0, 0xf);
		note_sts(c, s);
		*ns = now - t0;
	}
	dma_sync_single_for_cpu(c->dev, c->tblda[jb->t], PAGE_SIZE, DMA_BIDIRECTIONAL);
	return 0;
}

/* descriptors the hardware wrote back: how many still have OWN, how many have ERR */
static void desc_wb(struct ctx *c, struct job *jb, unsigned int *own, unsigned int *err, u32 *cfg0)
{
	struct desc *d = tdesc(c, jb->t);
	unsigned int i;

	*own = *err = 0;
	*cfg0 = le32_to_cpu(d[0].cfg);
	for (i = 0; i < jb->nd; i++) {
		u32 v = le32_to_cpu(d[i].cfg);

		*own += !!(v & D_OWN);
		*err += !!(v & D_ERR);
	}
}

static int run_jobs(struct ctx *c, struct job *jobs, unsigned int nj, u64 timeout_ns, u64 *wall_ns)
{
	u64 t0 = ktime_get_ns(), ns;
	unsigned int i;
	int ret;

	for (i = 0; i < nj; i++) {
		ret = run_job(c, &jobs[i], timeout_ns, &ns);
		if (ret)
			return ret;
	}
	*wall_ns = ktime_get_ns() - t0;
	c->last_ns = *wall_ns;
	return 0;
}

/* ---------------- register access ---------------- */

static void dump_regs(struct ctx *c, const char *tag)
{
	u32 t0 = rd(c, REG_T0);

	LOG("%s regs: T0 %08x STS0 %08x", tag, t0, rd(c, REG_STS0));
}

/* ---------------- stages ---------------- */

static int setup_bufs(struct ctx *c, unsigned int nblk)
{
	int ret = tbl_alloc(c);

	if (!ret)
		ret = buf_alloc(c, &c->src, nblk, DMA_TO_DEVICE);
	if (!ret)
		ret = buf_alloc(c, &c->dst, nblk, DMA_FROM_DEVICE);
	if (ret)
		LOG("buffer setup failed: %d", ret);
	return ret;
}

/*
 * One verified copy: fill src [so, so+len) with a fresh pattern, sync, run, invalidate the WHOLE dst buffer,
 * compare, and check that every dst byte outside [dof, dof+len) still holds POISON.
 */
static int checked_copy(struct ctx *c, const char *name, size_t so, size_t dof, size_t len, size_t chunk,
			u64 seed)
{
	struct job jobs[MAXJOBS];
	unsigned int nj, own, err;
	u64 ns;
	long bad;
	u32 cfg0;
	int ret;

	bfill(&c->src, so, len, seed);
	bsync(c, &c->src, so, len, false);
	bsync(c, &c->dst, 0, btotal(&c->dst), false);
	ret = build_copy(c, so, dof, len, chunk, MODE_DMA, jobs, &nj);
	if (ret)
		return ret;
	ret = run_jobs(c, jobs, nj, 200 * NSEC_PER_MSEC, &ns);
	if (ret) {
		LOG("%s: job failed %d", name, ret);
		return ret;
	}
	bsync(c, &c->dst, 0, btotal(&c->dst), true);
	desc_wb(c, &jobs[0], &own, &err, &cfg0);
	bad = bdiff(&c->src, so, &c->dst, dof, len);
	if (bad >= 0) {
		u8 *p = bva(&c->dst, dof + bad);

		LOG("%s: DATA MISMATCH at +%ld (dst byte %02x, want %02x), %ld bytes copied right before it",
		    name, bad, *p, *bva(&c->src, so + bad), bad);
		return -EILSEQ;
	}
	bad = bcheck(&c->dst, 0, dof, POISON);
	if (bad < 0)
		bad = bcheck(&c->dst, dof + len, btotal(&c->dst) - dof - len, POISON);
	if (bad >= 0) {
		LOG("%s: GUARD BROKEN: dst byte at offset %ld changed (copy was %zu..%zu)", name, bad, dof, dof + len);
		return -EILSEQ;
	}
	LOG("%s: ok, %zu bytes in %u job(s), %llu ns, STS %08x%s desc[0] after %08x (own %u/%u, err %u)",
	    name, len, nj, ns, c->first_sts, c->nsts_other ? " (+other values)" : "", cfg0, own, jobs[0].nd, err);
	/* restore the poison where the copy landed */
	{
		size_t o = dof, l = len;

		while (l) {
			size_t n = min_t(size_t, l, BLK_SIZE - o % BLK_SIZE);

			memset(bva(&c->dst, o), POISON, n);
			o += n;
			l -= n;
		}
	}
	bsync(c, &c->dst, dof, len, false);
	return 0;
}

static int stage_smoke(struct ctx *c)
{
	int ret = setup_bufs(c, 4);

	if (ret)
		return ret;
	dump_regs(c, "smoke-before");
	crumb("first kick: write T0 (word 0), then poll STS0 and write 0xf to it");
	/*
	 * First copy: 64 B into the middle of a 64 KiB block, so even a length unit up to 768x bigger than assumed
	 * would stay inside this module's own block (and the guard check would show it).
	 */
	ret = checked_copy(c, "smoke 64 B, dst+16K", 8192, 16384, 64, 65536, 3);
	if (!ret)
		ret = checked_copy(c, "smoke 4 KiB, 1 desc, dst+16K", 0, 16384, 4096, 65536, 1);
	if (!ret)
		ret = checked_copy(c, "smoke 4 KiB as 2x2 KiB descs, dst+40K", 4096, 40960, 4096, 2048, 2);
	if (!ret)
		ret = checked_copy(c, "smoke 128 KiB, 2x64 KiB descs, blocks 1-2", 65536, 65536, 131072, 65536, 4);
	if (!ret)
		ret = checked_copy(c, "smoke 192 KiB in 48x4 KiB descs", 0, 0, 196608, 4096, 5);
	if (!ret) {
		int r2 = checked_copy(c, "smoke unaligned 1000 B src+3 dst+16K+5", 3, 16389, 1000, 65536, 6);

		if (r2 == -EILSEQ && !c->stuck)
			LOG("smoke: unaligned copy is not exact (noted, not fatal unless a guard broke - see above)");
		else
			ret = r2;
		/* a broken guard is fatal: re-check the whole dst buffer */
		if (!ret && !c->stuck) {
			long bad;

			bsync(c, &c->dst, 0, btotal(&c->dst), true);
			memset(bva(&c->dst, 16384), POISON, 4096);
			bsync(c, &c->dst, 16384, 4096, false);
			bsync(c, &c->dst, 16384, 4096, true);
			bad = bcheck(&c->dst, 0, btotal(&c->dst), POISON);
			if (bad >= 0) {
				LOG("smoke: GUARD BROKEN after the unaligned test at dst offset %ld", bad);
				ret = -EILSEQ;
			}
		}
	}
	dump_regs(c, "smoke-after");
	return ret;
}

static int stage_memset(struct ctx *c)
{
	struct job jb = { 0, 1 };
	struct desc *d;
	u32 *w;
	unsigned int i, pass;
	u64 ns;
	int ret = setup_bufs(c, 2);

	if (ret)
		return ret;
	/*
	 * v3: pass 0 is 64 B in the middle of a 64 KiB block (like smoke's first copy), so even a MEMSET length unit up
	 * to 768x bigger than mode 0's bytes stays inside this module's block; pass 1 (4 KiB) runs only after pass 0
	 * wrote exactly its 64 bytes (the guard check below ends the loop otherwise).
	 */
	for (pass = 0; pass < 2 && !ret; pass++) {
		size_t soff = pass ? 256 : 0, dof = 16384, len = pass ? 4096 : 64;
		u32 sa = (u32)bda(&c->src, soff);
		long bad;
		u8 *o;

		w = (u32 *)bva(&c->src, 0);
		for (i = 0; i < 1024; i++)
			w[i] = 0xa0000000u | (i << 8) | (pass + 1);
		bsync(c, &c->src, 0, 4096, false);
		bsync(c, &c->dst, 0, btotal(&c->dst), false);
		d = tdesc(c, 0);
		memset(d, 0, PAGE_SIZE);
		d->cfg = cpu_to_le32(D_OWN | D_EOC | D_MODE(MODE_MEMSET) | (u32)len);
		d->src = cpu_to_le32(sa);
		d->dst = cpu_to_le32((u32)bda(&c->dst, dof));
		ret = run_job(c, &jb, 200 * NSEC_PER_MSEC, &ns);
		if (ret)
			break;
		bsync(c, &c->dst, 0, btotal(&c->dst), true);
		o = bva(&c->dst, dof);
		LOG("memset pass %u (src %08x, words there %08x %08x %08x %08x): %llu ns, STS %08x, dst first 32 B: %*ph",
		    pass, sa, w[soff / 4], w[soff / 4 + 1], w[soff / 4 + 2], w[soff / 4 + 3], ns, c->first_sts, 32, o);
		/* classify */
		if (!memchr_inv(o, o[0], len))
			LOG("memset pass %u: all %zu bytes = %02x", pass, len, o[0]);
		else {
			bool rep4 = true, rep8 = true, rep16 = true, copy = !memcmp(o, bva(&c->src, soff), len);

			for (i = 4; i < len; i++) {
				rep4 &= o[i] == o[i % 4];
				rep8 &= o[i] == o[i % 8];
				rep16 &= o[i] == o[i % 16];
			}
			LOG("memset pass %u: repeats every 4 B: %d, 8 B: %d, 16 B: %d, equals a plain copy of src: %d",
			    pass, rep4, rep8, rep16, copy);
		}
		bad = bcheck(&c->dst, 0, dof, POISON);
		if (bad < 0)
			bad = bcheck(&c->dst, dof + len, btotal(&c->dst) - dof - len, POISON);
		if (bad >= 0) {
			LOG("memset: GUARD BROKEN at dst offset %ld", bad);
			ret = -EILSEQ;
			break;
		}
		memset(o, POISON, len);
		bsync(c, &c->dst, dof, len, false);
	}
	return ret;
}

static int cmp_u64(const void *a, const void *b)
{
	u64 x = *(const u64 *)a, y = *(const u64 *)b;

	return x < y ? -1 : x > y;
}

static u64 med(u64 *v, int n)
{
	sort(v, n, sizeof(*v), cmp_u64, NULL);
	return v[n / 2];
}

static u64 mbps(size_t len, u64 ns)
{
	return ns ? div64_u64((u64)len * 1000, ns) : 0;
}

/*
 * Bench one size: engine (kick -> last done, all jobs), the cache maintenance a real user pays for the touched
 * range (clean src + clean dst before, invalidate dst after), and memcpy of the same bytes on this CPU.
 * Every engine rep uses a fresh pattern and is verified in full, guards included.
 */
static int bench_one(struct ctx *c, size_t len, size_t chunk, int reps, u64 timeout_ns, u64 *eng_med_out)
{
	struct job jobs[MAXJOBS];
	unsigned int nj, nd = 0, i;
	u64 *eng, *pre, *post, *cpy, t, ns, e_min = U64_MAX;
	size_t total = btotal(&c->dst);
	int r, ret;
	static u64 seed = 1000;

	eng = kcalloc(reps * 4, sizeof(u64), GFP_KERNEL);
	if (!eng)
		return -ENOMEM;
	pre = eng + reps;
	post = pre + reps;
	cpy = post + reps;
	ret = build_copy(c, 0, 0, len, chunk, MODE_DMA, jobs, &nj);
	if (ret)
		goto out;
	for (i = 0; i < nj; i++)
		nd += jobs[i].nd;
	for (r = -1; r < reps; r++) {
		long bad;

		cond_resched();
		/* v4: the engine clears OWN in every descriptor it finishes (write-back), so re-arm the tables each rep */
		ret = build_copy(c, 0, 0, len, chunk, MODE_DMA, jobs, &nj);
		if (ret)
			goto out;
		bfill(&c->src, 0, len, seed++);
		t = ktime_get_ns();
		bsync(c, &c->src, 0, len, false);
		bsync(c, &c->dst, 0, len, false);
		ns = ktime_get_ns() - t;
		if (r >= 0)
			pre[r] = ns;
		ret = run_jobs(c, jobs, nj, timeout_ns, &ns);
		if (ret)
			goto out;
		if (r >= 0) {
			eng[r] = ns;
			e_min = min(e_min, ns);
		}
		t = ktime_get_ns();
		bsync(c, &c->dst, 0, len, true);
		ns = ktime_get_ns() - t;
		if (r >= 0)
			post[r] = ns;
		/* untimed: make stray engine writes anywhere in dst visible, then check everything */
		bsync(c, &c->dst, len, total - len, true);
		bad = bdiff(&c->src, 0, &c->dst, 0, len);
		if (bad >= 0) {
			LOG("bench %zu B: DATA MISMATCH at +%ld in rep %d", len, bad, r);
			ret = -EILSEQ;
			goto out;
		}
		bad = bcheck(&c->dst, len, total - len, POISON);
		if (bad >= 0) {
			LOG("bench %zu B: GUARD BROKEN at dst offset %ld in rep %d", len, bad, r);
			ret = -EILSEQ;
			goto out;
		}
	}
	/* memcpy on this CPU, same blocks, cached */
	for (r = -1; r < reps; r++) {
		size_t off = 0;

		cond_resched();
		t = ktime_get_ns();
		while (off < len) {
			size_t n = min_t(size_t, len - off, BLK_SIZE);

			memcpy(bva(&c->dst, off), bva(&c->src, off), n);
			off += n;
		}
		ns = ktime_get_ns() - t;
		if (r >= 0)
			cpy[r] = ns;
	}
	{
		u64 em = med(eng, reps), pm = med(pre, reps), qm = med(post, reps), cm = med(cpy, reps);

		LOG("BENCH chunk=%zu size=%zu descs=%u jobs=%u reps=%d engine_med_ns=%llu engine_min_ns=%llu engine_MBps=%llu sync_pre_med_ns=%llu sync_post_med_ns=%llu end2end_MBps=%llu memcpy_med_ns=%llu memcpy_MBps=%llu cpu=%d verify=ok",
		    chunk, len, nd, nj, reps, em, e_min, mbps(len, em), pm, qm, mbps(len, em + pm + qm), cm,
		    mbps(len, cm), raw_smp_processor_id());
		*eng_med_out = em;
	}
	/* put the poison back over what memcpy wrote */
	{
		size_t off = 0;

		while (off < len) {
			size_t n = min_t(size_t, len - off, BLK_SIZE);

			memset(bva(&c->dst, off), POISON, n);
			off += n;
		}
		bsync(c, &c->dst, 0, len, false);
	}
out:
	kfree(eng);
	return ret;
}

static int stage_bench(struct ctx *c)
{
	static const size_t sizes[] = { 64, 4096, 16384, 65536, 262144, 1 << 20, 4 << 20, 8 << 20, 16 << 20 };
	static const size_t big4k[] = { 65536, 1 << 20, 8 << 20 };
	size_t maxb = (size_t)min(maxkib, 16384u) * 1024;
	unsigned int nblk = DIV_ROUND_UP(maxb, BLK_SIZE) + 1;	/* +1 guard block */
	u64 rate = 0, em, timeout;
	int ret, i;

	ret = setup_bufs(c, nblk);
	if (ret)
		return ret;
	for (i = 0; i < ARRAY_SIZE(sizes); i++) {
		size_t len = sizes[i];
		int reps = len <= 65536 ? 50 : len <= (1 << 20) ? 20 : 10;

		if (len > maxb)
			break;
		/* timeout: 20x the time the rate measured so far predicts, at least 200 ms, at most 2 s */
		timeout = rate ? div64_u64((u64)len * 1000 * 20, rate) : 200 * NSEC_PER_MSEC;
		timeout = clamp_t(u64, timeout, 200 * NSEC_PER_MSEC, 2000 * NSEC_PER_MSEC);
		if (rate && div64_u64((u64)len * 1000, rate) > 300 * NSEC_PER_MSEC) {
			LOG("bench: skipping %zu B and up (rate %llu MB/s would take > 300 ms per copy)", len, rate);
			break;
		}
		ret = bench_one(c, len, 65536, reps, timeout, &em);
		if (ret)
			return ret;
		if (len >= 65536)
			rate = mbps(len, em);
	}
	for (i = 0; i < ARRAY_SIZE(big4k); i++) {
		size_t len = big4k[i];

		if (len > maxb || (rate && div64_u64((u64)len * 1000, rate) > 300 * NSEC_PER_MSEC))
			break;
		timeout = clamp_t(u64, rate ? div64_u64((u64)len * 1000 * 20, rate) : 200 * NSEC_PER_MSEC,
				  200 * NSEC_PER_MSEC, 2000 * NSEC_PER_MSEC);
		ret = bench_one(c, len, 4096, len <= 65536 ? 50 : 10, timeout, &em);
		if (ret)
			return ret;
	}
	if (c->nsts_other)
		LOG("bench: STS0 values seen: %08x and %u other (last %08x)", c->first_sts, c->nsts_other,
		    c->other_sts);
	return 0;
}

static int stage_irq(struct ctx *c)
{
	static const size_t sizes[] = { 4096, 1 << 20, 8 << 20 };
	static const int nreps[] = { 50, 20, 5 };
	struct job jobs[MAXJOBS];
	unsigned int nj, i;
	u64 *lat, *ilat, ns;
	int ret, r;

	ret = setup_bufs(c, (8 << 20) / BLK_SIZE + 1);
	if (ret)
		return ret;
	lat = kcalloc(2 * 50, sizeof(u64), GFP_KERNEL);
	if (!lat)
		return -ENOMEM;
	ilat = lat + 50;
	wr(c, REG_STS0, 0xf);
	init_completion(&c->done);
	ret = request_irq(c->irq, adma_irq, 0, "alta_dma", c);
	if (ret) {
		LOG("request_irq(%d) failed: %d", c->irq, ret);
		kfree(lat);
		return ret;
	}
	c->use_irq = true;
	for (i = 0; i < ARRAY_SIZE(sizes) && !ret; i++) {
		size_t len = sizes[i];
		long bad;

		ret = build_copy(c, 0, 0, len, 65536, MODE_DMA, jobs, &nj);
		if (ret)
			break;
		if (nj != 1) {
			ret = -EINVAL;
			break;
		}
		for (r = 0; r < nreps[i]; r++) {
			cond_resched();
			/* v4: re-arm the descriptors (the engine cleared OWN in the last rep) */
			ret = build_copy(c, 0, 0, len, 65536, MODE_DMA, jobs, &nj);
			if (!ret && nj != 1)
				ret = -EINVAL;
			if (ret)
				break;
			bfill(&c->src, 0, len, 5000 + i * 100 + r);
			bsync(c, &c->src, 0, len, false);
			bsync(c, &c->dst, 0, len, false);
			ret = run_job(c, &jobs[0], 2000 * NSEC_PER_MSEC, &ns);
			if (ret)
				break;
			lat[r] = ns;
			ilat[r] = c->t_irq - c->t_kick;
			bsync(c, &c->dst, 0, btotal(&c->dst), true);
			bad = bdiff(&c->src, 0, &c->dst, 0, len);
			if (bad < 0)
				bad = bcheck(&c->dst, len, btotal(&c->dst) - len, POISON) >= 0 ? 0 : -1;
			if (bad >= 0) {
				LOG("irq %zu B: data or guard check failed in rep %d", len, r);
				ret = -EILSEQ;
				break;
			}
		}
		if (ret)
			break;
		LOG("IRQ size=%zu reps=%d kick_to_irq_med_ns=%llu kick_to_wake_med_ns=%llu MBps_wake=%llu irqs=%d verify=ok",
		    len, nreps[i], med(ilat, nreps[i]), med(lat, nreps[i]), mbps(len, med(lat, nreps[i])),
		    atomic_read(&c->nirq));
	}
	c->use_irq = false;
	free_irq(c->irq, c);
	kfree(lat);
	if (ret == -EPROTO)
		LOG("irq stage: the engine works but its interrupt does not reach Linux (secure group?): poll only");
	return ret;
}

/* ---------------- stage sram (v5): the engine and the AXI SRAM ---------------- */
/*
 * Window = [sram_phys, +256 KiB): an allocation the root step holds through /dev/alta-sram (it checks the driver's
 * clients list), so no NPU program, CPU or GPU user is handed it meanwhile. The CPU reaches it through a
 * write-combine mapping (no cache maintenance on the SRAM side). Every transfer is verified in full: the target
 * bytes, and every other byte of the window (POISON) or of the DRAM dst buffer.
 */
enum xk { S2D, D2S, S2S, MSS, D2D, MSD };
static const char *const xk_name[] = { "S2D", "D2S", "S2S", "MEMSET>S", "D2D", "MEMSET>D" };

static void mfill(u8 *p, size_t len, u64 seed)
{
	size_t i;

	for (i = 0; i + 8 <= len; i += 8) {
		u64 x = seed + i;

		x ^= x >> 31;
		x *= 0x9e3779b97f4a7c15ULL;
		x ^= x >> 29;
		memcpy(p + i, &x, 8);
	}
	for (; i < len; i++)
		p[i] = (u8)(seed * 31 + i);
}

/* first offset (relative) where DRAM buffer d at doff differs from ref[0..len), or -1 */
static long bdiff_mem(struct buf *d, size_t doff, const u8 *ref, size_t len)
{
	size_t done = 0, i;

	while (done < len) {
		size_t n = min_t(size_t, len - done, BLK_SIZE - (doff + done) % BLK_SIZE);
		const u8 *p = bva(d, doff + done);

		if (memcmp(p, ref + done, n))
			for (i = 0; i < n; i++)
				if (p[i] != ref[done + i])
					return done + i;
		done += n;
	}
	return -1;
}

/* first offset (relative) in a fill of len bytes that isn't the 32-bit pattern w (little-endian), or -1 */
static long pat_bad(const u8 *p, size_t len, u32 w, size_t phase)
{
	const u8 *wb = (const u8 *)&w;
	size_t i;

	for (i = 0; i < len; i++)
		if (p[i] != wb[(phase + i) % 4])
			return i;
	return -1;
}

static long bpat_bad(struct buf *b, size_t off, size_t len, u32 w)
{
	size_t done = 0;

	while (done < len) {
		size_t n = min_t(size_t, len - done, BLK_SIZE - (off + done) % BLK_SIZE);
		long r = pat_bad(bva(b, off + done), n, w, done);

		if (r >= 0)
			return done + r;
		done += n;
	}
	return -1;
}

/* first byte of rb in [from, to) that isn't POISON, or -1 */
static long win_guard(const u8 *rb, size_t from, size_t to)
{
	const u8 *bad = to > from ? memchr_inv(rb + from, POISON, to - from) : NULL;

	return bad ? bad - rb : -1;
}

/*
 * One kind of transfer, reps times, each verified. so / dof: offsets in the source / destination (DRAM buffer or
 * SRAM window). scr, rb: two window-sized scratch buffers. Logs one line; *med_ns = median engine time.
 */
static int sram_xfer(struct ctx *c, enum xk k, size_t so, size_t dof, size_t len, int reps, u8 *scr, u8 *rb,
		     u64 *med_ns)
{
	struct job jobs[MAXJOBS];
	unsigned int nj = 0, nd = 0, i;
	size_t W = c->sram_sz, dtot = btotal(&c->dst);
	u32 pw = (u32)bda(&c->src, 0);		/* MEMSET's fill value = the descriptor's src word */
	u64 *ns, t, emin = U64_MAX;
	static u64 seed = 77000;
	long bad = -1;
	const char *what = "";
	int r, ret = 0;

	ns = kcalloc(reps, sizeof(u64), GFP_KERNEL);
	if (!ns)
		return -ENOMEM;
	for (r = 0; r < reps; r++) {
		u64 sd = seed++;

		cond_resched();
		switch (k) {
		case S2D:
			mfill(scr, W, sd);
			memcpy_toio(c->sram, scr, W);
			bsync(c, &c->dst, 0, dtot, false);
			ret = build_x(c, NULL, so, &c->dst, dof, len, 65536, MODE_DMA, jobs, &nj);
			break;
		case D2S:
			bfill(&c->src, so, len, sd);
			bsync(c, &c->src, so, len, false);
			memset_io(c->sram, POISON, W);
			ret = build_x(c, &c->src, so, NULL, dof, len, 65536, MODE_DMA, jobs, &nj);
			break;
		case S2S:
			memset(scr, POISON, W);
			mfill(scr + so, len, sd);
			memcpy_toio(c->sram, scr, W);
			ret = build_x(c, NULL, so, NULL, dof, len, 65536, MODE_DMA, jobs, &nj);
			break;
		case MSS:
			memset_io(c->sram, POISON, W);
			ret = build_x(c, &c->src, 0, NULL, dof, len, 65536, MODE_MEMSET, jobs, &nj);
			break;
		case D2D:
			bfill(&c->src, so, len, sd);
			bsync(c, &c->src, so, len, false);
			bsync(c, &c->dst, 0, dtot, false);
			ret = build_x(c, &c->src, so, &c->dst, dof, len, 65536, MODE_DMA, jobs, &nj);
			break;
		case MSD:
			bsync(c, &c->dst, 0, dtot, false);
			ret = build_x(c, &c->src, 0, &c->dst, dof, len, 65536, MODE_MEMSET, jobs, &nj);
			break;
		}
		if (!ret && (k == MSS || k == MSD) && (nj != 1 || jobs[0].nd != 1 || tdesc(c, 0)[0].src != cpu_to_le32(pw) ||
						     !(le32_to_cpu(tdesc(c, 0)[0].cfg) & D_EOC)))
			ret = -EINVAL;	/* one descriptor only, so the whole fill uses the one value pw */
		if (ret)
			break;
		for (i = 0, nd = 0; i < nj; i++)
			nd += jobs[i].nd;
		wmb();	/* the CPU's write-combined SRAM stores land before the kick */
		ret = run_jobs(c, jobs, nj, 200 * NSEC_PER_MSEC, &t);
		if (ret) {
			LOG("sram %s %zu B: job failed %d", xk_name[k], len, ret);
			break;
		}
		ns[r] = t;
		emin = min(emin, t);
		switch (k) {
		case S2D:
		case D2D:
		case MSD:
			bsync(c, &c->dst, 0, dtot, true);
			what = "data";
			bad = k == S2D ? bdiff_mem(&c->dst, dof, scr + so, len) :
			      k == D2D ? bdiff(&c->src, so, &c->dst, dof, len) : bpat_bad(&c->dst, dof, len, pw);
			if (bad < 0) {
				what = "guard";
				bad = bcheck(&c->dst, 0, dof, POISON);
				if (bad < 0)
					bad = bcheck(&c->dst, dof + len, dtot - dof - len, POISON);
			}
			{
				size_t o = dof, l = len;

				while (l) {
					size_t n = min_t(size_t, l, BLK_SIZE - o % BLK_SIZE);

					memset(bva(&c->dst, o), POISON, n);
					o += n;
					l -= n;
				}
			}
			break;
		case D2S:
		case S2S:
		case MSS:
			memcpy_fromio(rb, c->sram, W);
			what = "data";
			if (k == D2S)
				bad = bdiff_mem(&c->src, so, rb + dof, len);
			else if (k == MSS)
				bad = pat_bad(rb + dof, len, pw, 0);
			else
				bad = memcmp(rb + dof, scr + so, len) ? 0 : (memcmp(rb + so, scr + so, len) ? 1 : -1);
			if (bad < 0) {
				what = "guard";
				if (k == S2S) {	/* so < dof: [0,so) [so+len,dof) [dof+len,W) must still be POISON */
					bad = win_guard(rb, 0, so);
					if (bad < 0)
						bad = win_guard(rb, so + len, dof);
				} else {
					bad = win_guard(rb, 0, dof);
				}
				if (bad < 0)
					bad = win_guard(rb, dof + len, W);
			}
			break;
		}
		if (bad >= 0) {
			LOG("sram %s %zu B (src+%zu -> dst+%zu): %s at offset %ld in rep %d",
			    xk_name[k], len, so, dof, !strcmp(what, "data") ? "DATA MISMATCH" : "GUARD BROKEN", bad, r);
			ret = -EILSEQ;
			break;
		}
	}
	if (!ret) {
		*med_ns = med(ns, reps);
		LOG("SRAM kind=%s size=%zu descs=%u reps=%d engine_med_ns=%llu engine_min_ns=%llu engine_MBps=%llu src+%zu dst+%zu cpu=%d verify=ok",
		    xk_name[k], len, nd, reps, *med_ns, emin, mbps(len, *med_ns), so, dof, raw_smp_processor_id());
	}
	kfree(ns);
	return ret;
}

/* the CPU doing the same: memcpy_fromio (SRAM -> cached DRAM) and memcpy_toio (cached DRAM -> SRAM) */
static void sram_cpu(struct ctx *c, size_t len, int reps)
{
	u64 *ns = kcalloc(2 * reps, sizeof(u64), GFP_KERNEL), t;
	int r, dir;

	if (!ns)
		return;
	for (dir = 0; dir < 2; dir++) {
		for (r = 0; r < reps; r++) {
			size_t off = 0;

			cond_resched();
			t = ktime_get_ns();
			while (off < len) {
				size_t n = min_t(size_t, len - off, BLK_SIZE);

				if (dir == 0)
					memcpy_fromio(bva(&c->dst, off), c->sram + off, n);
				else
					memcpy_toio(c->sram + off, bva(&c->src, off), n);
				off += n;
			}
			wmb();
			ns[dir * reps + r] = ktime_get_ns() - t;
		}
		t = med(ns + dir * reps, reps);
		LOG("SRAMCPU op=%s size=%zu reps=%d med_ns=%llu MBps=%llu cpu=%d", dir ? "memcpy_toio" : "memcpy_fromio",
		    len, reps, t, mbps(len, t), raw_smp_processor_id());
	}
	/* memcpy_fromio wrote dst: put the poison back (later stages are not run in this load, but keep it clean) */
	{
		size_t off = 0;

		while (off < len) {
			memset(bva(&c->dst, off), POISON, min_t(size_t, len - off, BLK_SIZE));
			off += BLK_SIZE;
		}
	}
	kfree(ns);
}

static int stage_sram(struct ctx *c)
{
	static const size_t sz[] = { 4096, 65536, 196608 };
	size_t W = c->sram_sz;
	u8 *scr;
	u64 m;
	int ret, i;

	ret = setup_bufs(c, 5);		/* 4 x 64 KiB + 1: a whole window plus a guard block */
	if (ret)
		return ret;
	scr = kvmalloc(2 * W, GFP_KERNEL);
	if (!scr)
		return -ENOMEM;
	LOG("sram: window %08x..%08x (%u KiB), CPU mapping write-combine, MEMSET value %08x", c->sram_pa,
	    c->sram_pa + c->sram_sz, c->sram_sz >> 10, (u32)bda(&c->src, 0));
	/* 1. first engine READ of the SRAM: 64 B into the middle of a DRAM block (guards everywhere else) */
	crumb("first engine READ of the AXI SRAM: 64 B, window+8K -> DRAM dst+16K");
	ret = sram_xfer(c, S2D, 8192, 16384, 64, 1, scr, scr + W, &m);
	if (!ret)
		ret = sram_xfer(c, S2D, 0, 16384, 4096, 1, scr, scr + W, &m);
	if (!ret)
		ret = sram_xfer(c, S2D, 0, 0, W, 1, scr, scr + W, &m);
	/* 2. first engine WRITE to the SRAM: 64 B into the middle of the window */
	if (!ret) {
		crumb("first engine WRITE to the AXI SRAM: 64 B, DRAM src+8K -> window+128K");
		ret = sram_xfer(c, D2S, 8192, W / 2, 64, 1, scr, scr + W, &m);
	}
	if (!ret)
		ret = sram_xfer(c, D2S, 0, W / 8, W - W / 4, 1, scr, scr + W, &m);	/* 192 KiB, 32 KiB guards */
	if (!ret)
		ret = sram_xfer(c, S2S, 0, W / 2, 64, 1, scr, scr + W, &m);
	if (!ret)
		ret = sram_xfer(c, S2S, 0, W / 2, 3 * W / 8, 1, scr, scr + W, &m);	/* 96 KiB */
	if (!ret)
		ret = sram_xfer(c, MSS, 0, W / 2, 64, 1, scr, scr + W, &m);
	if (!ret)
		ret = sram_xfer(c, MSS, 0, W / 4, 65536, 1, scr, scr + W, &m);
	if (ret)
		goto out;
	LOG("sram: first transfers in every direction verified; bench next (20 reps each, all verified)");
	/* 3. bench, every rep verified; D2D and MEMSET>D measured alongside for reference */
	for (i = 0; i < ARRAY_SIZE(sz) && !ret; i++) {
		size_t n = sz[i];

		ret = sram_xfer(c, S2D, 0, 0, n, 20, scr, scr + W, &m);
		if (!ret)
			ret = sram_xfer(c, D2S, 0, W / 8, n, 20, scr, scr + W, &m);
		if (!ret)
			ret = sram_xfer(c, D2D, 0, 0, n, 20, scr, scr + W, &m);
		if (!ret && n <= 3 * W / 8)
			ret = sram_xfer(c, S2S, 0, W / 2, n, 20, scr, scr + W, &m);
		if (!ret && n <= 65536) {
			ret = sram_xfer(c, MSS, 0, W / 4, n, 20, scr, scr + W, &m);
			if (!ret)
				ret = sram_xfer(c, MSD, 0, 0, n, 20, scr, scr + W, &m);
		}
	}
	if (!ret)
		ret = sram_xfer(c, S2S, 0, W / 2, 3 * W / 8, 20, scr, scr + W, &m);
	if (!ret) {
		sram_cpu(c, 65536, 20);
		sram_cpu(c, 196608, 20);
	}
out:
	kvfree(scr);
	return ret;
}

/* ---------------- stage sramdiag (v6): what does the engine deliver when it reads SRAM addresses? ---------------- */
/*
 * Read-only for the SRAM: the engine only READS addresses inside the held window and only WRITES into this module's
 * own DRAM dst block (validate() as before). The CPU fills the window with a pattern that names itself: every
 * 8-byte word = (DIAG_TAG | pass) << 32 | its own physical address, so any window data the engine delivers says
 * where it came from. Two passes with different tags: data that follows the SRAM changes between them.
 */
#define DIAG_TAG	0xd1a65000U
#define DIAG_V5_ADDR	0xff0c2000U	/* v5's failing read (runs/20261201-140633-SOC-DMA-SRAM) */
#define DIAG_NREAD	5
#define DIAG_DOF	16384		/* dst offset of every engine read (mid-block, guards on both sides) */

enum dk { DK_MATCH, DK_POISON, DK_ZERO, DK_ONES, DK_CONST, DK_TAGGED, DK_OTHER };
static const char *const dk_name[] = {
	"MATCH: the SRAM's own bytes", "UNCHANGED: the engine wrote nothing (dst still POISON)", "ZEROS", "ONES (all ff)",
	"CONSTANT 32-bit word", "WINDOW DATA, tagged (see from/pass)", "OTHER DATA: not the SRAM's",
};

struct dres {
	enum dk kind;
	unsigned int ntag, nswap, nagree;	/* tagged 8-byte words (halves in order / swapped); how many agree */
	u32 from;				/* start address the first tagged word implies */
	unsigned int pass;			/* that word's pass */
	u32 word;				/* DK_CONST: the repeated word */
};

static u32 g32(const u8 *p)
{
	return p[0] | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24;
}

static bool all_bytes(const u8 *p, size_t len, u8 v)
{
	size_t i;

	for (i = 0; i < len; i++)
		if (p[i] != v)
			return false;
	return true;
}

/* the self-naming pattern for [pa, pa+len) in pass p (little-endian bytes, len a multiple of 8) */
static void dfill(u8 *p, size_t len, u32 pa, unsigned int pass)
{
	size_t i;
	int b;

	for (i = 0; i + 8 <= len; i += 8) {
		u64 x = (u64)(DIAG_TAG | (pass & 0xf)) << 32 | (u32)(pa + i);

		for (b = 0; b < 8; b++)
			p[i + b] = (u8)(x >> (8 * b));
	}
}

/* got = what the engine delivered for a read of len bytes; want = what the SRAM held there (the CPU's view) */
static void dclass(const u8 *got, const u8 *want, size_t len, struct dres *r)
{
	size_t i;

	memset(r, 0, sizeof(*r));
	if (!memcmp(got, want, len)) {
		r->kind = DK_MATCH;
		return;
	}
	if (all_bytes(got, len, POISON)) {
		r->kind = DK_POISON;
		return;
	}
	if (all_bytes(got, len, 0)) {
		r->kind = DK_ZERO;
		return;
	}
	if (all_bytes(got, len, 0xff)) {
		r->kind = DK_ONES;
		return;
	}
	for (i = 0; i + 8 <= len; i += 8) {
		u32 lo = g32(got + i), hi = g32(got + i + 4), from;
		unsigned int pass;

		if ((hi & 0xfffffff0U) == DIAG_TAG) {
			r->ntag++;
			from = lo - (u32)i;
			pass = hi & 0xf;
		} else if ((lo & 0xfffffff0U) == DIAG_TAG) {
			r->nswap++;
			from = hi - (u32)i;
			pass = lo & 0xf;
		} else {
			continue;
		}
		if (r->ntag + r->nswap == 1) {
			r->from = from;
			r->pass = pass;
		}
		if (from == r->from && pass == r->pass)
			r->nagree++;
	}
	if (r->ntag + r->nswap) {
		r->kind = DK_TAGGED;
		return;
	}
	if (len >= 8 && len % 4 == 0) {
		u32 w = g32(got);

		for (i = 4; i < len; i += 4)
			if (g32(got + i) != w)
				break;
		if (i >= len) {
			r->kind = DK_CONST;
			r->word = w;
			return;
		}
	}
	r->kind = DK_OTHER;
}

/* CPU: write the pass pattern into the whole window and read it back (rules out CPU stores that never landed) */
static int diag_fill_window(struct ctx *c, unsigned int pass, u8 *scr, u8 *rb)
{
	size_t W = c->sram_sz;
	long bad;

	dfill(scr, W, c->sram_pa, pass);
	memcpy_toio(c->sram, scr, W);
	wmb();
	memcpy_fromio(rb, c->sram, W);
	bad = memcmp(rb, scr, W) ? 0 : -1;
	if (bad >= 0) {
		size_t i;

		for (i = 0; i < W && rb[i] == scr[i]; i++)
			;
		LOG("DIAG REFUSED: CPU readback of the window differs at +%zu in pass %u (CPU writes did not land)", i, pass);
		return -EIO;
	}
	return 0;
}

static int stage_sramdiag(struct ctx *c)
{
	const u32 W = c->sram_sz, base = c->sram_pa;
	const u32 rpa[DIAG_NREAD] = { DIAG_V5_ADDR, base, base + W / 4 + 0x880, base + W - 64, base + W / 2 };
	const u32 rlen[DIAG_NREAD] = { 64, 64, 64, 64, 4096 };
	static const char *const rname[DIAG_NREAD] = { "v5's address", "window start", "window +1/4 (+0x880)",
						       "window end", "4 KiB, window middle" };
	struct dres res[2][DIAG_NREAD];
	u64 tns[2][DIAG_NREAD], ctl64 = U64_MAX, ctl4k = U64_MAX, s64 = U64_MAX, s4k = U64_MAX;
	bool same[DIAG_NREAD];
	unsigned int n[7] = { 0 }, nsame = 0, pass, i, k;
	u8 *scr, *rb, *keep;
	int ret;

	ret = setup_bufs(c, 1);		/* 64 KiB src + 64 KiB dst */
	if (ret)
		return ret;
	scr = kvmalloc(2 * (size_t)W, GFP_KERNEL);
	keep = kmalloc(DIAG_NREAD * 4096, GFP_KERNEL);
	if (!scr || !keep) {
		ret = -ENOMEM;
		goto out;
	}
	rb = scr + W;
	for (i = 0; i < DIAG_NREAD; i++)
		if (!in_sram(c, rpa[i], rlen[i]) || rlen[i] > 4096 || rpa[i] % 8) {
			LOG("DIAG REFUSED: read %u (%08x + %u) is not inside the window", i, rpa[i], rlen[i]);
			ret = -EINVAL;
			goto out;
		}
	LOG("DIAG: window %08x..%08x (%u KiB), CPU mapping write-combine. SRAM pattern: each 8-byte word = its own "
	    "address (low word) + %08x|pass (high word). Engine reads only; it writes only this module's DRAM block.",
	    base, base + W, W >> 10, DIAG_TAG);
	/* 0. control: DRAM -> DRAM still works this boot, and its time for the same sizes */
	for (k = 0; k < 3 && !ret; k++) {
		ret = checked_copy(c, "DIAG control D2D 64 B", 8192, DIAG_DOF, 64, 65536, 91000 + k);
		ctl64 = min(ctl64, c->last_ns);
		if (!ret)
			ret = checked_copy(c, "DIAG control D2D 4 KiB", 0, DIAG_DOF, 4096, 65536, 92000 + k);
		ctl4k = min(ctl4k, c->last_ns);
	}
	if (ret) {
		LOG("DIAG: the DRAM control copy failed (%d): engine not usable this boot, no SRAM read tried", ret);
		goto out;
	}
	for (pass = 1; pass <= 2 && !ret; pass++) {
		ret = diag_fill_window(c, pass, scr, rb);
		if (ret)
			break;
		LOG("DIAG pass %u: window filled and read back by the CPU (word at %08x = %08x %08x)", pass, rpa[0],
		    g32(scr + (rpa[0] - base)), g32(scr + (rpa[0] - base) + 4));
		for (i = 0; i < DIAG_NREAD && !ret; i++) {
			struct job jobs[MAXJOBS];
			unsigned int nj, own, err;
			struct dres *r = &res[pass - 1][i];
			const u8 *got = bva(&c->dst, DIAG_DOF), *want = scr + (rpa[i] - base);
			size_t dtot = btotal(&c->dst);
			u32 cfg0;
			long bad;

			cond_resched();
			bsync(c, &c->dst, 0, dtot, false);
			ret = build_x(c, NULL, rpa[i] - base, &c->dst, DIAG_DOF, rlen[i], 65536, MODE_DMA, jobs, &nj);
			if (!ret && (nj != 1 || jobs[0].nd != 1))
				ret = -EINVAL;
			if (ret) {
				LOG("DIAG: build failed %d", ret);
				break;
			}
			if (pass == 1 && i == 0)
				crumb("engine READ of AXI SRAM addresses (diagnostic, as v5's first read)");
			ret = run_jobs(c, jobs, nj, 200 * NSEC_PER_MSEC, &tns[pass - 1][i]);
			if (ret) {
				LOG("DIAG pass %u read %u: job failed %d", pass, i, ret);
				break;
			}
			bsync(c, &c->dst, 0, dtot, true);
			desc_wb(c, &jobs[0], &own, &err, &cfg0);
			/* the engine must not have written outside its target */
			bad = bcheck(&c->dst, 0, DIAG_DOF, POISON);
			if (bad < 0)
				bad = bcheck(&c->dst, DIAG_DOF + rlen[i], dtot - DIAG_DOF - rlen[i], POISON);
			if (bad >= 0) {
				LOG("DIAG pass %u read %u: GUARD BROKEN at dst+%ld", pass, i, bad);
				ret = -EILSEQ;
				break;
			}
			dclass(got, want, rlen[i], r);
			if (pass == 1) {
				memcpy(keep + i * 4096, got, rlen[i]);
			} else {
				same[i] = !memcmp(keep + i * 4096, got, rlen[i]);
				nsame += same[i];
			}
			LOG("DIAG pass %u read %u (%s): %u B from %08x: %llu ns, STS0 %08x, desc after %08x (own %u, err %u) -> %s",
			    pass, i, rname[i], rlen[i], rpa[i], tns[pass - 1][i], c->last_sts, cfg0, own, err,
			    dk_name[r->kind]);
			if (r->kind == DK_TAGGED)
				LOG("DIAG   tagged words %u (+%u halves swapped), %u agree: data of %08x (pass %u), asked %08x, delta %+lld",
				    r->ntag, r->nswap, r->nagree, r->from, r->pass, rpa[i], (long long)r->from - rpa[i]);
			if (r->kind == DK_CONST)
				LOG("DIAG   constant word %08x", r->word);
			if (pass == 2)
				LOG("DIAG   same bytes as pass 1: %s", same[i] ? "YES (does not follow the SRAM's contents)" :
				    "NO (changed with the SRAM's contents)");
			LOG("DIAG   got  %*ph", (int)min_t(u32, rlen[i], 64), got);
			LOG("DIAG   want %*ph", (int)min_t(u32, rlen[i], 32), want);
			if (rlen[i] > 64)
				LOG("DIAG   got+%u %*ph", rlen[i] - 64, 64, got + rlen[i] - 64);
			/* a READ must leave the SRAM as the CPU wrote it */
			memcpy_fromio(rb, c->sram, W);
			if (memcmp(rb, scr, W)) {
				LOG("DIAG pass %u read %u: SRAM CHANGED after an engine read", pass, i);
				ret = -EILSEQ;
				break;
			}
			memset(bva(&c->dst, DIAG_DOF), POISON, rlen[i]);
			if (rlen[i] == 64)
				s64 = min(s64, tns[pass - 1][i]);
			else
				s4k = min(s4k, tns[pass - 1][i]);
		}
	}
	if (ret)
		goto out;
	for (pass = 0; pass < 2; pass++)
		for (i = 0; i < DIAG_NREAD; i++)
			n[res[pass][i].kind]++;
	LOG("DIAG SUMMARY reads=%u match=%u tagged=%u unchanged=%u zeros=%u ones=%u const=%u other=%u same_in_both_passes=%u/%u",
	    2 * DIAG_NREAD, n[DK_MATCH], n[DK_TAGGED], n[DK_POISON], n[DK_ZERO], n[DK_ONES], n[DK_CONST], n[DK_OTHER],
	    nsame, DIAG_NREAD);
	LOG("DIAG TIMES (min) 64 B: DRAM %llu ns, SRAM address %llu ns; 4 KiB: DRAM %llu ns, SRAM address %llu ns",
	    ctl64, s64, ctl4k, s4k);
	k = n[DK_ZERO] + n[DK_ONES] + n[DK_CONST];
	if (n[DK_MATCH] == 2 * DIAG_NREAD)
		LOG("DIAG VERDICT: READS THE SRAM: every read delivered the SRAM's bytes (v5's mismatch was not the bus)");
	else if (n[DK_MATCH])
		LOG("DIAG VERDICT: MIXED: %u of %u reads delivered the SRAM's bytes", n[DK_MATCH], 2 * DIAG_NREAD);
	else if (n[DK_TAGGED])
		LOG("DIAG VERDICT: SEES WINDOW DATA FROM OTHER ADDRESSES (%u reads; see the tagged lines)", n[DK_TAGGED]);
	else if (n[DK_POISON] == 2 * DIAG_NREAD)
		LOG("DIAG VERDICT: WROTE NOTHING: the jobs finished but no byte reached DRAM (see STS0 / desc err)");
	else if (k == 2 * DIAG_NREAD && nsame == DIAG_NREAD)
		LOG("DIAG VERDICT: NOT ROUTED (most likely): a fixed answer whatever the SRAM holds (zeros may also be zeroed hidden DRAM: compare the times)");
	else if (k + n[DK_OTHER] == 2 * DIAG_NREAD && nsame == DIAG_NREAD)
		LOG("DIAG VERDICT: READS SOMETHING ELSE: stable data that does not follow the SRAM (likely DRAM hidden behind the register window)");
	else if (nsame < DIAG_NREAD)
		LOG("DIAG VERDICT: UNSTABLE: the data changed between passes but is not the SRAM's");
	else
		LOG("DIAG VERDICT: MIXED: see the DIAG lines");
out:
	kfree(keep);
	kvfree(scr);
	return ret;
}

struct run_arg {
	struct ctx *c;
};

/* peek: T0 (v1 read it fine), then STS0 (never read before v2), then both again. No writes. */
static int stage_peek(struct ctx *c)
{
	u32 t0 = rd(c, REG_T0);

	LOG("peek: T0 (word 0) = %08x on cpu %d", t0, raw_smp_processor_id());
	crumb("first read of STS0 (word 8)");
	LOG("peek: STS0 (word 8) = %08x", rd(c, REG_STS0));
	dump_regs(c, "peek-again");
	return 0;
}

static long stage_fn(void *p)
{
	struct ctx *c = ((struct run_arg *)p)->c;
	int ret;

	if (!strcmp(stage, "peek"))
		ret = stage_peek(c);
	else if (!strcmp(stage, "smoke"))
		ret = stage_smoke(c);
	else if (!strcmp(stage, "memset"))
		ret = stage_memset(c);
	else if (!strcmp(stage, "bench"))
		ret = stage_bench(c);
	else if (!strcmp(stage, "irq"))
		ret = stage_irq(c);
	else if (!strcmp(stage, "sram"))
		ret = stage_sram(c);
	else if (!strcmp(stage, "sramdiag"))
		ret = stage_sramdiag(c);
	else
		ret = -EINVAL;
	buf_free(c, &c->src);
	buf_free(c, &c->dst);
	tbl_free(c);
	return ret;
}

static int adma_probe(struct platform_device *pdev)
{
	struct ctx *c;
	struct run_arg a;
	int ret;

	LOG("v%s stage=%s cpu=%d device %s; registers used: T0 (word 0) and STS0 (word 8) only", ADMA_VERSION, stage,
	    cpu, dev_name(&pdev->dev));
	c = devm_kzalloc(&pdev->dev, sizeof(*c), GFP_KERNEL);
	if (!c) {
		stage_result = -ENOMEM;
		return 0;
	}
	c->dev = &pdev->dev;
	if (!devm_request_mem_region(&pdev->dev, ADMA_BASE, ADMA_SIZE, "alta-dma")) {
		LOG("REFUSED: 0x%lx is already claimed by another driver", ADMA_BASE);
		stage_result = -EBUSY;
		return 0;
	}
	c->regs = devm_ioremap(&pdev->dev, ADMA_BASE, ADMA_SIZE);
	if (!c->regs) {
		stage_result = -ENOMEM;
		return 0;
	}
	c->irq = platform_get_irq_optional(pdev, 0);
	LOG("registers at 0x%lx (DT says reg 0x3e000, ignored), DT irq -> Linux irq %d", ADMA_BASE, c->irq);
	ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
	if (ret) {
		stage_result = ret;
		return 0;
	}
	if (cpu < 0 || cpu >= nr_cpu_ids || !cpu_online(cpu)) {
		LOG("REFUSED: cpu %d is not online", cpu);
		stage_result = -EINVAL;
		return 0;
	}
	if (!strcmp(stage, "irq") && c->irq < 0) {
		LOG("REFUSED: no IRQ in the DT node");
		stage_result = -ENXIO;
		return 0;
	}
	if (!strcmp(stage, "sram") || !strcmp(stage, "sramdiag")) {
		bool diag = !strcmp(stage, "sramdiag");

		/* only a window inside the CPU/GPU part of the SRAM, held by the root step via /dev/alta-sram:
		 * stage sram 256 KiB; sramdiag 256 or 512 KiB and it must contain v5's read (0xff0c2000 + 64) */
		if ((diag ? (sram_len != SRAM_WIN && sram_len != 2 * SRAM_WIN) : sram_len != SRAM_WIN) ||
		    sram_phys % SZ_4K || sram_phys < SRAM_POOL_PA || sram_phys + sram_len > SRAM_END_PA ||
		    (diag && (DIAG_V5_ADDR < sram_phys || DIAG_V5_ADDR + 64 > sram_phys + sram_len))) {
			LOG("REFUSED: sram window 0x%lx + 0x%x: must be 256 KiB (sramdiag: or 512 KiB, holding 0x%x), 4 KiB aligned, inside 0x%lx..0x%lx",
			    sram_phys, sram_len, DIAG_V5_ADDR, SRAM_POOL_PA, SRAM_END_PA);
			stage_result = -EINVAL;
			return 0;
		}
		/* alta_sram owns the region (request_mem_region), so map without requesting it */
		c->sram = devm_ioremap_wc(&pdev->dev, sram_phys, sram_len);
		if (!c->sram) {
			stage_result = -ENOMEM;
			return 0;
		}
		c->sram_pa = sram_phys;
		c->sram_sz = sram_len;
		c->sram_ro = diag;	/* sramdiag: the engine may read the window, never write it */
	}
	a.c = c;
	stage_result = work_on_cpu(cpu, stage_fn, &a);
	if (c->stuck)
		LOG("engine STUCK: buffers and tables stay allocated until reboot; do not load this module again this boot");
	return 0;
}

static void adma_remove(struct platform_device *pdev)
{
}

static const struct of_device_id adma_of_match[] = {
	{ .compatible = "amlogic,g12a-crypto" },
	{}
};
MODULE_DEVICE_TABLE(of, adma_of_match);

static struct platform_driver adma_driver = {
	.probe = adma_probe,
	.remove = adma_remove,
	.driver = {
		.name = "alta_dma",
		.of_match_table = adma_of_match,
		.probe_type = PROBE_FORCE_SYNCHRONOUS,
	},
};

static int __init adma_init(void)
{
	int ret;

	if (strcmp(stage, "peek") && strcmp(stage, "smoke") && strcmp(stage, "memset") && strcmp(stage, "bench") &&
	    strcmp(stage, "irq") && strcmp(stage, "sram") && strcmp(stage, "sramdiag")) {
		pr_err("alta_dma: unknown stage '%s'\n", stage);
		return -EINVAL;
	}
	ret = platform_driver_register(&adma_driver);
	if (ret)
		return ret;
	LOG("RESULT stage=%s %s rc=%d", stage, stage_result ? "FAIL" : "PASS", stage_result);
	if (stage_result) {
		platform_driver_unregister(&adma_driver);
		return stage_result > 0 ? -EIO : stage_result;
	}
	return 0;
}

static void __exit adma_exit(void)
{
	platform_driver_unregister(&adma_driver);
	LOG("unloaded");
}

module_init(adma_init);
module_exit(adma_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("alta_dma: bench-only test of the A311D crypto DMA engine as a memory-copy engine");
