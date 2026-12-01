// test_flip.c (2026-11-30, zero-copy read-out): the glue reading the NPU's output bytes as written (signed tensors
// offset by 128, flip 0x80) must give the same bits as reading the copied int8 levels. Compares, for qkv_rope,
// scatter_jobs (a partition, accumulate, and an overlapping split) and ffn_fused: OLD library (int8 levels) vs NEW
// library (int8 levels, flip 0) vs NEW _x (raw bytes, flip 0x80). CPU only.
// Build: gcc -O2 -Wall -o test_flip test_flip.c -ldl    Run: ./test_flip OLD.so NEW.so
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*qkv_t)(int, const int8_t *const *, const long *, const long *, const int *, const int32_t *const *,
                      const float *, const int *, int, int, int, int, int, const double *, int, float *, float *, float *);
typedef void (*qkvx_t)(int, const int8_t *const *, const long *, const long *, const int *, const int32_t *const *,
                       const float *, const int *, int, int, int, int, int, const double *, int, float *, float *, float *,
                       int);
typedef void (*sc_t)(int, const int8_t *const *, const long *, const long *, const int *, const int32_t *const *,
                     const float *, const int *, float *, int, int, int);
typedef void (*scx_t)(int, const int8_t *const *, const long *, const long *, const int *, const int32_t *const *,
                      const float *, const int *, float *, int, int, int, int);
typedef void (*ffn_t)(int, const int8_t *const *, const long *, const long *, const int *, const int32_t *const *,
                      const float *, const int *, int, int, const float *, int, float, int, int8_t *);
typedef void (*ffnx_t)(int, const int8_t *const *, const long *, const long *, const int *, const int32_t *const *,
                       const float *, const int *, int, int, const float *, int, float, int, int8_t *, int);

static uint32_t rs = 12345;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static void *sym(void *h, const char *n) { void *p = dlsym(h, n); if (!p) { fprintf(stderr, "missing %s\n", n); exit(2); } return p; }

struct jobs { int nj, n[8]; long ts[8], js[8]; int32_t *rows[8]; float s[8]; int zp[8]; int8_t *lv[8], *raw[8]; };

/* nj planar jobs [n_j, T]; rows = a permutation of 0..oc-1 split into the jobs (or, split = 1, each job all oc rows) */
static void make(struct jobs *J, int nj, const int *n, int oc, int T, int split) {
	J->nj = nj;
	int32_t *perm = malloc(oc * sizeof(int32_t));
	for (int i = 0; i < oc; i++) perm[i] = i;
	for (int i = oc - 1; i > 0; i--) { int k = rnd() % (i + 1), t = perm[i]; perm[i] = perm[k]; perm[k] = t; }
	int at = 0;
	for (int j = 0; j < nj; j++) {
		J->n[j] = n[j]; J->ts[j] = 1; J->js[j] = T;
		J->rows[j] = malloc(n[j] * sizeof(int32_t));
		for (int k = 0; k < n[j]; k++) J->rows[j][k] = split ? perm[k] : perm[at + k];
		at += split ? 0 : n[j];
		J->s[j] = 0.001f * (1 + rnd() % 50); J->zp[j] = (int)(rnd() % 21) - 10;
		J->lv[j] = malloc((size_t)n[j] * T); J->raw[j] = malloc((size_t)n[j] * T);
		for (size_t i = 0; i < (size_t)n[j] * T; i++) {
			J->lv[j][i] = (int8_t)(rnd() & 0xff);
			J->raw[j][i] = (int8_t)((uint8_t)J->lv[j][i] ^ 0x80);
		}
	}
	if (!split && at != oc) { fprintf(stderr, "bad partition\n"); exit(2); }
	free(perm);
}

static int fails;
static void check(const char *what, const void *a, const void *b, size_t bytes) {
	int ok = !memcmp(a, b, bytes);
	printf("%s %s\n", ok ? "PASS" : "FAIL", what);
	fails += !ok;
}

int main(int argc, char **argv) {
	if (argc != 3) { fprintf(stderr, "usage: test_flip OLD.so NEW.so\n"); return 2; }
	void *ho = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), *hn = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
	if (!ho || !hn) { fprintf(stderr, "%s\n", dlerror()); return 2; }
	qkv_t qo = sym(ho, "jbg_qkv_rope"), qn = sym(hn, "jbg_qkv_rope"); qkvx_t qx = sym(hn, "jbg_qkv_rope_x");
	sc_t so = sym(ho, "jbg_scatter_jobs"), sn = sym(hn, "jbg_scatter_jobs"); scx_t sx = sym(hn, "jbg_scatter_jobs_x");
	ffn_t fo = sym(ho, "jbg_ffn_fused"), fn = sym(hn, "jbg_ffn_fused"); ffnx_t fx = sym(hn, "jbg_ffn_fused_x");

	for (int Ti = 0; Ti < 2; Ti++) {
		int T = Ti ? 200 : 256;                     /* 256 = every chunk; 200 = a partial last 16-token block */
		char tag[64];
		/* qkv: H 3, KV 1, hd 64 -> oc 320, jobs 150 + 170 (not multiples of 16), RoPE on */
		{
			int H = 3, KV = 1, hd = 64, oc = (H + 2 * KV) * hd, n[2] = {150, 170};
			struct jobs J; make(&J, 2, n, oc, T, 0);
			double inv[32]; for (int f = 0; f < 32; f++) inv[f] = 1.0 / (f + 1);
			size_t qb = (size_t)(T + 1) * H * hd, kb = (size_t)(T + 1) * KV * hd;
			float *q[3], *k[3], *v[3];
			for (int i = 0; i < 3; i++) { q[i] = calloc(qb, 4); k[i] = calloc(kb, 4); v[i] = calloc(kb, 4); }
			qo(2, (const int8_t *const *)J.lv, J.ts, J.js, J.n, (const int32_t *const *)J.rows, J.s, J.zp, T, H, KV, hd, 7, inv, 1, q[0], k[0], v[0]);
			qn(2, (const int8_t *const *)J.lv, J.ts, J.js, J.n, (const int32_t *const *)J.rows, J.s, J.zp, T, H, KV, hd, 7, inv, 1, q[1], k[1], v[1]);
			qx(2, (const int8_t *const *)J.raw, J.ts, J.js, J.n, (const int32_t *const *)J.rows, J.s, J.zp, T, H, KV, hd, 7, inv, 1, q[2], k[2], v[2], 0x80);
			for (int i = 1; i < 3; i++) {
				snprintf(tag, sizeof tag, "qkv_rope T=%d %s", T, i == 1 ? "new" : "new zero-copy");
				float *a = malloc((qb + 2 * kb) * 4), *b = malloc((qb + 2 * kb) * 4);
				memcpy(a, q[0], qb * 4); memcpy(a + qb, k[0], kb * 4); memcpy(a + qb + kb, v[0], kb * 4);
				memcpy(b, q[i], qb * 4); memcpy(b + qb, k[i], kb * 4); memcpy(b + qb + kb, v[i], kb * 4);
				check(tag, a, b, (qb + 2 * kb) * 4);
				free(a); free(b);
			}
		}
		/* scatter: D 333 as a partition (jobs 100 / 37 / 196) with accumulate, and a 3-piece split (each all rows) */
		for (int split = 0; split < 2; split++) {
			int D = 333, n0[3] = {100, 37, 196}, n1[3] = {333, 333, 333};
			struct jobs J; make(&J, 3, split ? n1 : n0, D, T, split);
			size_t yb = (size_t)T * D;
			float *y[3];
			for (int i = 0; i < 3; i++) { y[i] = malloc(yb * 4); for (size_t e = 0; e < yb; e++) y[i][e] = (float)(e % 97) * 0.25f; }
			so(3, (const int8_t *const *)J.lv, J.ts, J.js, J.n, (const int32_t *const *)J.rows, J.s, J.zp, y[0], T, D, 1);
			sn(3, (const int8_t *const *)J.lv, J.ts, J.js, J.n, (const int32_t *const *)J.rows, J.s, J.zp, y[1], T, D, 1);
			sx(3, (const int8_t *const *)J.raw, J.ts, J.js, J.n, (const int32_t *const *)J.rows, J.s, J.zp, y[2], T, D, 1, 0x80);
			for (int i = 1; i < 3; i++) {
				snprintf(tag, sizeof tag, "scatter_jobs %s T=%d %s", split ? "split" : "partition", T, i == 1 ? "new" : "new zero-copy");
				check(tag, y[0], y[i], yb * 4);
			}
		}
		/* ffn: I 128 -> gateup 256 rows in jobs 64 + 120 + 72, FWHT blocks of 64 */
		{
			int I = 128, n[3] = {64, 120, 72};
			struct jobs J; make(&J, 3, n, 2 * I, T, 0);
			float signs[128]; for (int i = 0; i < I; i++) signs[i] = (rnd() & 1) ? 1.f : -1.f;
			int8_t *o[3];
			for (int i = 0; i < 3; i++) o[i] = calloc((size_t)I * T, 1);
			fo(3, (const int8_t *const *)J.lv, J.ts, J.js, J.n, (const int32_t *const *)J.rows, J.s, J.zp, T, I, signs, 64, 0.02f, 3, o[0]);
			fn(3, (const int8_t *const *)J.lv, J.ts, J.js, J.n, (const int32_t *const *)J.rows, J.s, J.zp, T, I, signs, 64, 0.02f, 3, o[1]);
			fx(3, (const int8_t *const *)J.raw, J.ts, J.js, J.n, (const int32_t *const *)J.rows, J.s, J.zp, T, I, signs, 64, 0.02f, 3, o[2], 0x80);
			for (int i = 1; i < 3; i++) {
				snprintf(tag, sizeof tag, "ffn_fused T=%d %s", T, i == 1 ? "new" : "new zero-copy");
				check(tag, o[0], o[i], (size_t)I * T);
			}
		}
	}
	printf("%s: %d failures\n", fails ? "FAIL" : "PASS", fails);
	return fails ? 1 : 0;
}
