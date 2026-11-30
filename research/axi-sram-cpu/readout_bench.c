// readout_bench - how fast can the CPU copy a device's result out of memory? Models the LLM engine's read-out of NPU
// outputs (today: write-combined DDR, ~0.75 GB/s in llm/DESIGN.md), without touching the NPU (2026-11-30).
//
//   (write-combined DDR, what etnaviv's NPU tensors are, can't be made here without the NPU's node: the Mali and the
//    display are dma-coherent on this board, so their buffers are mapped cached. llm/DESIGN.md measured ~0.75-0.9 GB/s.)
//   cached-ddr   malloc'd memory; each round first cleans+invalidates the buffer (DC CIVAC), as a cached BO's
//                cpu_prep must before the CPU reads what a device wrote
//   wc-sram      an alta_sram allocation mapped write-combine
//   cached-sram  an alta_sram allocation mapped cached, invalidated the same way (needs allow_cached=1)
// Each case: memcpy of the whole buffer into a cached destination, median of 15 rounds after 3 warm-ups, on one CPU,
// idle and with DDR hog threads on other CPUs.
// Usage: readout_bench [--kib N] [--cpu C] [--hog a,b,c]     Build: gcc -O2 -Wall -pthread -o readout_bench readout_bench.c
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "lib/altasram.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s); }
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }

static void civac(void *p, size_t n) {
	uint64_t ctr;
	asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
	uintptr_t line = 4UL << ((ctr >> 16) & 0xf);
	for (uintptr_t a = (uintptr_t)p & ~(line - 1); a < (uintptr_t)p + n; a += line)
		asm volatile("dc civac, %0" :: "r"(a) : "memory");
	asm volatile("dsb sy" ::: "memory");
}

static volatile int hog_stop;
static double hog_bytes[8];
struct hog { int cpu, idx; };
static void *hog_main(void *arg) {
	struct hog *h = arg;
	pin(h->cpu);
	const size_t L = 32UL << 20;
	uint64_t *b = aligned_alloc(1 << 21, L);
	memset(b, 1, L);
	double n = 0;
	uint64_t s = 0;
	while (!hog_stop) {
		for (size_t i = 0; i < L / 8; i++) b[i] = i;
		for (size_t i = 0; i < L / 8; i++) s += b[i];
		n += 2.0 * L;
	}
	hog_bytes[h->idx] = n + (s & 0);
	free(b);
	return NULL;
}

/* MB/s of memcpy(dst, src, n), median of 15; inval = clean+invalidate src first (counted in the time) */
static double bench(void *src, void *dst, size_t n, int inval) {
	double t[18];
	for (int r = 0; r < 18; r++) {
		double t0 = now();
		if (inval) civac(src, n);
		memcpy(dst, src, n);
		asm volatile("" ::: "memory");
		t[r] = now() - t0;
	}
	qsort(t + 3, 15, sizeof(double), cmp);
	return n / t[3 + 7] / 1e6;
}

int main(int argc, char **argv) {
	size_t kib = 256;
	int cpu = 5, nh = 0, hc[8];
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--kib") && i + 1 < argc) kib = strtoul(argv[++i], NULL, 10);
		else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--hog") && i + 1 < argc) {
			for (char *p = strtok(argv[++i], ","); p && nh < 8; p = strtok(NULL, ",")) hc[nh++] = atoi(p);
		} else { fprintf(stderr, "usage: readout_bench [--kib N] [--cpu C] [--hog a,b,c]\n"); return 2; }
	}
	size_t n = kib << 10;
	pin(cpu);
	uint8_t *dst = aligned_alloc(4096, n);
	memset(dst, 0, n);

	uint8_t *cdb = aligned_alloc(4096, n);
	memset(cdb, 3, n);

	pthread_t th[8];
	struct hog hg[8];
	for (int i = 0; i < nh; i++) { hg[i] = (struct hog){ hc[i], i }; pthread_create(&th[i], NULL, hog_main, &hg[i]); }
	double t0 = now();
	if (nh) { struct timespec d = { 0, 300000000 }; nanosleep(&d, NULL); }
#define OUT(name, mbs) printf("RESULT readout kib=%zu cpu=%d load=%s mem=%s mbs=%.0f\n", kib, cpu, nh ? "hogs" : "idle", name, mbs)
	OUT("cached-ddr", bench(cdb, dst, n, 1));
	struct alta_sram ws;
	if (!alta_sram_alloc(&ws, n, 0)) { memset(ws.ptr, 3, n); OUT("wc-sram", bench(ws.ptr, dst, n, 0)); alta_sram_free(&ws); }
	else fprintf(stderr, "readout_bench: no write-combine SRAM allocation\n");
	int rc = alta_sram_alloc(&ws, n, ALTA_SRAM_CACHED);
	if (!rc) { memset(ws.ptr, 3, n); civac(ws.ptr, n); OUT("cached-sram", bench(ws.ptr, dst, n, 1)); alta_sram_free(&ws); }
	else fprintf(stderr, "readout_bench: no cached SRAM allocation: %s\n", strerror(-rc));
	if (nh) {
		hog_stop = 1;
		double tot = 0;
		for (int i = 0; i < nh; i++) { pthread_join(th[i], NULL); tot += hog_bytes[i]; }
		printf("RESULT hogs mbs=%.0f\n", tot / (now() - t0) / 1e6);
	}
	return 0;
}
