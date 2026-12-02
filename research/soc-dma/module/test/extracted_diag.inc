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

