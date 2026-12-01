// readout_model - CPU-only model of the LLM engine's NPU -> CPU read-out (track A, 2026-11-30). No NPU, no etnaviv.
// The NPU's output lands in memory the CPU has not cached; each case first evicts the source (DC CIVAC, the same
// cost as the kernel's invalidate in CPU_PREP), then:
//   copy        what jb_prefill does today (ml_subgraph_read_output): copy with the sign flip (8 bytes at a time) into
//               the engine's buffer, then DC CVAC over the source (= the kernel's clean pass in CPU_FINI)
//   copy-nofini the same without the clean pass
//   zero        zero-copy: the consumer reads the output where the NPU wrote it (one pass, xor + sum), clean pass after
//   zero-nofini the same without the clean pass
//   zero-4t     zero, split over the four A73s (cpu2-5), as the engine's glue threads would read it
//   sram-wc / sram-cached   the zero case from an alta_sram allocation (A2): no kernel, CIVAC only for cached
// Sizes are the steps' whole outputs (all jobs of a step are one submit, so they are needed at once).
// Usage: readout_model [--cpu C] [--sizes k1,k2,...]   Build: gcc -O3 -Wall -pthread -o readout_model readout_model.c
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../../axi-sram-cpu/lib/altasram.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s); }
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }

static uintptr_t line_size(void) { uint64_t c; asm volatile("mrs %0, ctr_el0" : "=r"(c)); return 4UL << ((c >> 16) & 0xf); }
static void civac(const void *p, size_t n) {
	uintptr_t l = line_size();
	for (uintptr_t a = (uintptr_t)p & ~(l - 1); a < (uintptr_t)p + n; a += l) asm volatile("dc civac, %0" :: "r"(a) : "memory");
	asm volatile("dsb sy" ::: "memory");
}
static void cvac(const void *p, size_t n) {
	uintptr_t l = line_size();
	for (uintptr_t a = (uintptr_t)p & ~(l - 1); a < (uintptr_t)p + n; a += l) asm volatile("dc cvac, %0" :: "r"(a) : "memory");
	asm volatile("dsb sy" ::: "memory");
}
static void copy_flip(uint8_t *d, const uint8_t *s, size_t n) {
	const uint64_t m = 0x8080808080808080ULL;
	for (size_t i = 0; i < n; i += 8) { uint64_t v; memcpy(&v, s + i, 8); v ^= m; memcpy(d + i, &v, 8); }
	asm volatile("" ::: "memory");
}
static volatile uint64_t sink;
static void consume(const uint8_t *s, size_t n) {  /* one read pass over every value at load speed (the glue's next step) */
	const uint64_t m = 0x8080808080808080ULL, *w = (const uint64_t *)s;
	uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
	for (size_t i = 0; i + 4 <= n / 8; i += 4) { a0 += w[i] ^ m; a1 += w[i + 1] ^ m; a2 += w[i + 2] ^ m; a3 += w[i + 3] ^ m; }
	uint64_t acc = a0 + a1 + a2 + a3;
	asm volatile("" : "+r"(acc));
	sink += acc;
}

/* three A73 workers (cpu2-4) + the main thread (cpu5) take a quarter each; workers spin (no wake-up latency) */
static const uint8_t *w_src; static size_t w_n; static int w_fini;
static atomic_int w_go, w_done; static int w_gen;
static void *worker(void *arg) {
	int id = (int)(intptr_t)arg, gen = 0;
	pin(2 + id);
	for (;;) {
		while (atomic_load(&w_go) == gen) ;
		gen = atomic_load(&w_go);
		if (gen < 0) return NULL;
		size_t q = (w_n / 4) & ~(size_t)63, a = id * q, b = id == 3 ? w_n : a + q;
		civac(w_src + a, b - a); consume(w_src + a, b - a); if (w_fini) cvac(w_src + a, b - a);
		atomic_fetch_add(&w_done, 1);
	}
}
static void run4(const uint8_t *s, size_t n, int fini) {
	w_src = s; w_n = n; w_fini = fini; atomic_store(&w_done, 0);
	atomic_store(&w_go, ++w_gen);
	size_t a = 3 * ((n / 4) & ~(size_t)63);
	civac(s + a, n - a); consume(s + a, n - a); if (fini) cvac(s + a, n - a);
	while (atomic_load(&w_done) < 3) ;
}

enum { COPY, COPY_NOFINI, ZERO, ZERO_NOFINI, ZERO_4T, SRAM };
static double bench(int kind, uint8_t *src, uint8_t *dst, size_t n, int cached) {
	double t[18];
	for (int r = 0; r < 18; r++) {
		memset(src, r, n);                              /* "the NPU wrote it": then out of the CPU's caches */
		if (kind != SRAM || cached) civac(src, n);
		double t0 = now();
		switch (kind) {
		case COPY: civac(src, n); copy_flip(dst, src, n); cvac(src, n); break;
		case COPY_NOFINI: civac(src, n); copy_flip(dst, src, n); break;
		case ZERO: civac(src, n); consume(src, n); cvac(src, n); break;
		case ZERO_NOFINI: civac(src, n); consume(src, n); break;
		case ZERO_4T: run4(src, n, 1); break;
		case SRAM: if (cached) civac(src, n); consume(src, n); break;
		}
		t[r] = now() - t0;
	}
	qsort(t + 3, 15, sizeof(double), cmp);
	return t[3 + 7] * 1e3;
}

int main(int argc, char **argv) {
	int cpu = 5;   /* zero-4t needs the main thread on cpu5 */
	char sizes[256] = "144,240,512,768,1536,2048,4096";
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--sizes") && i + 1 < argc) snprintf(sizes, sizeof sizes, "%s", argv[++i]);
		else { fprintf(stderr, "usage: readout_model [--cpu C] [--sizes k1,k2,...]\n"); return 2; }
	}
	pthread_t th[4];
	for (int i = 0; i < 3; i++) pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i);
	pin(cpu);
	const size_t maxn = 4096UL << 10;
	uint8_t *src = aligned_alloc(4096, maxn), *dst = aligned_alloc(4096, maxn);
	memset(dst, 0, maxn);
	printf("# ms per read-out, median of 15; cpu %d\n", cpu);
	for (char *p = strtok(sizes, ","); p; p = strtok(NULL, ",")) {
		size_t n = strtoul(p, NULL, 10) << 10;
		if (n > maxn) continue;
		double v[6];
		v[0] = bench(COPY, src, dst, n, 0); v[1] = bench(COPY_NOFINI, src, dst, n, 0);
		v[2] = bench(ZERO, src, dst, n, 0); v[3] = bench(ZERO_NOFINI, src, dst, n, 0); v[4] = bench(ZERO_4T, src, dst, n, 0);
		printf("RESULT kib=%zu copy=%.3f copy-nofini=%.3f zero=%.3f zero-nofini=%.3f zero-4t=%.3f", n >> 10, v[0], v[1], v[2], v[3], v[4]);
		struct alta_sram s;
		if (n <= (512UL << 10) && !alta_sram_alloc(&s, n, 0)) {
			printf(" sram-wc=%.3f", bench(SRAM, s.ptr, dst, n, 0)); alta_sram_free(&s);
		}
		if (n <= (512UL << 10) && !alta_sram_alloc(&s, n, ALTA_SRAM_CACHED)) {
			printf(" sram-cached=%.3f", bench(SRAM, s.ptr, dst, n, 1)); alta_sram_free(&s);
		}
		printf("\n");
		fflush(stdout);
	}
	atomic_store(&w_go, -1);
	for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
	return 0;
}
