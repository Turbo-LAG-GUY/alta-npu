static inline dma_addr_t bda(struct buf *b, size_t off)
{
	return b->da[off / BLK_SIZE] + off % BLK_SIZE;
}

static size_t btotal(struct buf *b)
{
	return (size_t)b->nblk * BLK_SIZE;
}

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
