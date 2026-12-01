// ddr_hog MODE CPUS - background load for GPU DDR-sensitivity tests (track B, 2026-11-30).
//   MODE spin: busy CPUs that stay in registers (no DDR traffic): separates "CPU awake" effects from DDR load.
//   MODE ddr:  each thread streams 32 MiB write + read, saturating DDR.
// CPUS = comma list (e.g. 2,3,4). Runs until SIGTERM / SIGINT, then prints "RESULT hog mode=... mbs=...".
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static volatile sig_atomic_t stop_flag;
static int ddr;
static double bytes[16];
static volatile uint64_t sink;
struct th { int cpu, idx; };
static void on_sig(int s) { (void)s; stop_flag = 1; }
static void *run(void *a) {
	struct th *t = a;
	cpu_set_t s; CPU_ZERO(&s); CPU_SET(t->cpu, &s); sched_setaffinity(0, sizeof s, &s);
	if (!ddr) { volatile uint64_t x = 1; while (!stop_flag) for (int i = 0; i < 1000000; i++) x = x * 6364136223846793005ULL + 1; return NULL; }
	const size_t L = 32UL << 20;
	uint64_t *b = aligned_alloc(1 << 21, L), sum = 0;
	/* The barriers keep the stores and loads: without them GCC -O2 removed both loops and the memset (nothing reads
	 * the buffer), so the first version (2026-11-30 run 20261130-161449-GPU-DDR-SENS) loaded no DDR at all. */
	memset(b, 1, L);
	asm volatile("" :: "r"(b) : "memory");
	while (!stop_flag) {
		for (size_t i = 0; i < L / 8; i++) b[i] = i;
		asm volatile("" :: "r"(b) : "memory");
		for (size_t i = 0; i < L / 8; i++) sum += b[i];
		asm volatile("" : "+r"(sum));
		bytes[t->idx] += 2.0 * L;
	}
	sink += sum;
	free(b);
	return NULL;
}
int main(int argc, char **argv) {
	if (argc < 3) { fprintf(stderr, "usage: ddr_hog spin|ddr CPUS\n"); return 2; }
	ddr = !strcmp(argv[1], "ddr");
	signal(SIGTERM, on_sig); signal(SIGINT, on_sig);
	pthread_t p[16]; struct th t[16]; int n = 0;
	for (char *c = strtok(argv[2], ","); c && n < 16; c = strtok(NULL, ",")) { t[n] = (struct th){ atoi(c), n }; pthread_create(&p[n], NULL, run, &t[n]); n++; }
	struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
	while (!stop_flag) pause();
	double tot = 0;
	for (int i = 0; i < n; i++) { pthread_join(p[i], NULL); tot += bytes[i]; }
	clock_gettime(CLOCK_MONOTONIC, &b);
	printf("RESULT hog mode=%s threads=%d mbs=%.0f\n", argv[1], n, tot / ((b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9) / 1e6);
	return 0;
}
