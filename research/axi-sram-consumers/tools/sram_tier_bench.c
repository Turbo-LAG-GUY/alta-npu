// sram_tier_bench - can a CPU program use the 1 MiB AXI SRAM as a "tier" for big data (2026-11-30, Jordan: "could you
// write a cpu program to handle 128 MiB chunks to a size that the AXI could handle or would that slow the CPU down")?
// CPU only, no NPU. Two designs:
//  STAGED  128 MiB of floats processed block by block (x = x * a + b, R passes per block = data reuse):
//            direct       each block in place in DRAM (the L2 cache keeps the block between passes)
//            sram-cached  block copied into a cached alta_sram allocation, R passes there, copied back
//            sram-wc      the same through the write-combined mapping
//          idle, with DRAM hogs on the A53s (cpu0,1: DRAM traffic only) or on the other A73s (cpu2-4: DRAM traffic +
//          they share the bench's L2). Results must be bit-identical across variants (same arithmetic).
//  PAGED   the floor of a transparent software tier: every 4 KiB page of a 32 MiB region is brought in on first touch
//          by a SIGSEGV handler (mprotect + 4 KiB copy), vs reading the same bytes straight from DRAM. A real tier would
//          also evict (another fault + copy) for each page past 1 MiB.
// Needs alta_sram allow_cached=1 for sram-cached (skipped otherwise).
// Usage: sram_tier_bench [--mib N] [--block KIB] [--reps 1,4,16] [--cpu C]
// Build: gcc -O3 -mcpu=cortex-a73 -Wall -pthread -o sram_tier_bench sram_tier_bench.c
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "../../axi-sram-cpu/lib/altasram.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); sched_setaffinity(0, sizeof s, &s); }

/* ---- DRAM hogs: write + read 32 MiB each, loops kept by compiler barriers ---- */
static atomic_int hog_stop;
static void *hog(void *arg) {
	pin((int)(intptr_t)arg);
	const size_t L = 32UL << 20;
	uint64_t *b = aligned_alloc(1 << 21, L), s = 0;
	memset(b, 1, L);
	asm volatile("" :: "r"(b) : "memory");
	while (!atomic_load(&hog_stop)) {
		for (size_t i = 0; i < L / 8; i++) b[i] = i + s;
		asm volatile("" :: "r"(b) : "memory");
		for (size_t i = 0; i < L / 8; i++) s += b[i];
		asm volatile("" : "+r"(s));
	}
	free(b);
	return (void *)(uintptr_t)s;
}
static pthread_t hogs[4]; static int nhogs;
static void hogs_start(const int *cpus, int n) {
	atomic_store(&hog_stop, 0); nhogs = n;
	for (int i = 0; i < n; i++) pthread_create(&hogs[i], NULL, hog, (void *)(intptr_t)cpus[i]);
	struct timespec d = { 0, 300000000 }; nanosleep(&d, NULL);
}
static void hogs_stop(void) { atomic_store(&hog_stop, 1); for (int i = 0; i < nhogs; i++) pthread_join(hogs[i], NULL); nhogs = 0; }

/* ---- STAGED ---- */
static void passes(float *x, size_t n, int reps) {
	for (int r = 0; r < reps; r++) {
		for (size_t i = 0; i < n; i++) x[i] = x[i] * 0.999f + 0.001f;
		asm volatile("" :: "r"(x) : "memory");
	}
}
static void init(float *x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = (float)(i % 1000) * 0.01f; }
static uint64_t fnv(const void *p, size_t n) {
	const uint8_t *b = p; uint64_t h = 1469598103934665603ULL;
	for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ULL;
	return h;
}
/* ms for the whole array; stage = NULL: direct */
static double staged(float *x, size_t n, size_t blk, int reps, float *stage) {
	double t0 = now();
	for (size_t o = 0; o < n; o += blk) {
		size_t m = n - o < blk ? n - o : blk;
		if (stage) {
			memcpy(stage, x + o, m * 4);
			passes(stage, m, reps);
			memcpy(x + o, stage, m * 4);
		} else
			passes(x + o, m, reps);
	}
	return (now() - t0) * 1e3;
}

/* ---- PAGED ---- */
static uint8_t *pg_region, *pg_backing; static size_t pg_len;
static void on_segv(int sig, siginfo_t *si, void *uc) {
	uint8_t *a = (uint8_t *)((uintptr_t)si->si_addr & ~4095UL);
	if (a < pg_region || a >= pg_region + pg_len) { signal(SIGSEGV, SIG_DFL); return; }
	mprotect(a, 4096, PROT_READ | PROT_WRITE);
	memcpy(a, pg_backing + (a - pg_region), 4096);
	(void)sig; (void)uc;
}
static uint64_t sum64(const uint8_t *p, size_t n) {
	const uint64_t *w = (const uint64_t *)p; uint64_t a = 0, b = 0;
	for (size_t i = 0; i + 2 <= n / 8; i += 2) { a += w[i]; b += w[i + 1]; }
	asm volatile("" : "+r"(a), "+r"(b));
	return a + b;
}

int main(int argc, char **argv) {
	size_t mib = 128, blk_kib = 512;
	int cpu = 5, nreps = 0, reps[8];
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--mib") && i + 1 < argc) mib = strtoul(argv[++i], NULL, 10);
		else if (!strcmp(argv[i], "--block") && i + 1 < argc) blk_kib = strtoul(argv[++i], NULL, 10);
		else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--reps") && i + 1 < argc)
			for (char *p = strtok(argv[++i], ","); p && nreps < 8; p = strtok(NULL, ",")) reps[nreps++] = atoi(p);
		else { fprintf(stderr, "usage: sram_tier_bench [--mib N] [--block KIB] [--reps 1,4,16] [--cpu C]\n"); return 2; }
	}
	if (!nreps) { reps[0] = 1; reps[1] = 4; reps[2] = 16; nreps = 3; }
	pin(cpu);
	size_t n = (mib << 20) / 4, blk = (blk_kib << 10) / 4;
	float *x = aligned_alloc(1 << 21, n * 4);
	/* one SRAM buffer at a time (the CPU/GPU part is at most 512 KiB): taken before and freed after each run */
	struct alta_sram sb;
	int have_c = !alta_sram_alloc(&sb, blk_kib << 10, ALTA_SRAM_CACHED);
	if (have_c) alta_sram_free(&sb);
	int have_w = !alta_sram_alloc(&sb, blk_kib << 10, 0);
	if (have_w) alta_sram_free(&sb);
	printf("# STAGED %zu MiB floats, blocks of %zu KiB, x = x * a + b per pass; ms per whole array (GB/s of passes); "
	       "cpu %d; cached SRAM %s, WC SRAM %s\n", mib, blk_kib, cpu, have_c ? "yes" : "NO (allow_cached=0?)",
	       have_w ? "yes" : "NO");
	const char *loads[3] = { "idle", "hogs-a53", "hogs-a73" };
	const int a53[2] = { 0, 1 }, a73[3] = { 2, 3, 4 };
	for (int L = 0; L < 3; L++) {
		if (L == 1) hogs_start(a53, 2);
		if (L == 2) hogs_start(a73, 3);
		for (int ri = 0; ri < nreps; ri++) {
			int R = reps[ri];
			double best[3] = { 1e30, 1e30, 1e30 };
			uint64_t h[3] = { 0, 0, 0 };
			for (int rep = 0; rep < 3; rep++)        /* interleaved, best of 3 */
				for (int v = 0; v < 3; v++) {
					if ((v == 1 && !have_c) || (v == 2 && !have_w)) continue;
					if (v == 2 && R > 4) continue;   /* WC reads are ~1 GB/s: only the short cases */
					float *st = NULL;
					if (v) {
						if (alta_sram_alloc(&sb, blk_kib << 10, v == 1 ? ALTA_SRAM_CACHED : 0)) {
							fprintf(stderr, "sram_tier_bench: SRAM allocation failed\n");
							return 3;
						}
						st = sb.ptr;
					}
					init(x, n);
					double ms = staged(x, n, blk, R, st);
					if (v) alta_sram_free(&sb);
					if (ms < best[v]) best[v] = ms;
					h[v] = fnv(x, n * 4);
				}
			double gbs = (double)n * 4 * R / 1e9;
			printf("RESULT staged load=%s reps=%d direct=%.0f(%.2f)", loads[L], R, best[0], gbs / (best[0] / 1e3));
			for (int v = 1; v < 3; v++)
				if (best[v] < 1e29) printf(" %s=%.0f(%.2f)%s", v == 1 ? "sram-cached" : "sram-wc", best[v],
				                           gbs / (best[v] / 1e3), h[v] == h[0] ? "" : " RESULT-DIFFERS");
			printf("\n");
			fflush(stdout);
		}
		hogs_stop();
	}

	/* PAGED: 32 MiB (fewer VMAs; the per-page cost is what matters) */
	pg_len = 32UL << 20;
	pg_backing = aligned_alloc(4096, pg_len);
	memset(pg_backing, 7, pg_len);
	struct sigaction sa = {0};
	sa.sa_sigaction = on_segv; sa.sa_flags = SA_SIGINFO;
	sigaction(SIGSEGV, &sa, NULL);
	double fault = 1e30, direct = 1e30;
	uint64_t s1 = 0, s2 = 0;
	for (int rep = 0; rep < 3; rep++) {
		pg_region = mmap(NULL, pg_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		double t0 = now();
		s1 = sum64(pg_region, pg_len);
		double t = now() - t0;
		if (t < fault) fault = t;
		munmap(pg_region, pg_len);
		/* the same bytes read straight from DRAM (out of the caches first: 64 MiB of other traffic) */
		uint8_t *flush = malloc(64UL << 20); memset(flush, rep, 64UL << 20); free(flush);
		t0 = now();
		s2 = sum64(pg_backing, pg_len);
		t = now() - t0;
		if (t < direct) direct = t;
	}
	size_t pages = pg_len / 4096;
	printf("# PAGED 32 MiB, every page brought in on first touch by a SIGSEGV handler (mprotect + 4 KiB copy)\n");
	printf("RESULT paged us_per_page=%.2f direct_us_per_page=%.3f slowdown=%.0fx%s\n", fault / pages * 1e6,
	       direct / pages * 1e6, fault / direct, s1 == s2 ? "" : " SUM-DIFFERS");
	return 0;
}
