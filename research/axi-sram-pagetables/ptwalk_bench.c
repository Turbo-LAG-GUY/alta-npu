// ptwalk_bench: how much do page-table walks cost on this board? (CPU only: no root, no NPU, no SRAM)
//
// 2 MiB huge pages are not available here (memory too fragmented: no free order >= 8 blocks, MADV_COLLAPSE ENOMEM),
// so the walk cost is measured with three dependent pointer chases through ONE region of 4 KiB pages:
//   X: each access goes to a new random page: TLB miss + walk whose PTE line is usually cold + data read from DRAM
//   N: pairs of neighbour pages (2k, 2k+1) in random order: the 2nd access misses the TLB but its PTE is in the
//      cache line the 1st walk just brought in (8 PTEs per 64-byte line)
//   S: pairs of lines in the same page: the 2nd access hits the TLB (may also hit an open DRAM row: biased low)
// Per access: x = D + W + C, 2n = 2D + 2W + C, so C = 2(x - n) = the cold PTE fetch, the part that page tables in
// the AXI SRAM would shorten (DRAM latency -> SRAM latency). W ~ 2(n - s) = a walk with its PTE line cached (upper
// bound). Each chase uses its own line offsets in the same pages. Rounds rotate the order of X, N, S.
// Pages are faulted in random order (physically scattered neighbours).
// Settings: CPU 0 (A53) and 4 (A73), idle and with 3 DRAM hog threads on other cores.
// Build: gcc -O2 -pthread -o ptwalk_bench ptwalk_bench.c
// Run:   ./ptwalk_bench [size_mib=512] [steps=1000000] [rounds=3]
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#define PG 4096UL

static double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);	/* monotonic: the board's wall clock can jump */
	return t.tv_sec + t.tv_nsec * 1e-9;
}

static void pin(int cpu)
{
	cpu_set_t s;
	CPU_ZERO(&s);
	CPU_SET(cpu, &s);
	if (sched_setaffinity(0, sizeof(s), &s)) { perror("sched_setaffinity"); exit(1); }
}

/* ---- DRAM hogs: stream reads + writes over a private 32 MiB buffer ---- */
static atomic_int hog_run, hog_quit;
struct hog { int cpu; pthread_t t; };
static void *hog_main(void *arg)
{
	struct hog *h = arg;
	size_t n = 32UL << 20;
	uint64_t *b = malloc(n), sink = 0;
	pin(h->cpu);
	memset(b, 1, n);
	while (!atomic_load(&hog_quit)) {
		if (!atomic_load(&hog_run)) { usleep(1000); continue; }
		for (size_t i = 0; i < n / 8; i += 8) { sink += b[i]; b[i + 4] = sink; }
	}
	free(b);
	return (void *)(uintptr_t)sink;
}

static char *region(size_t size)
{
	char *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED) { perror("mmap"); exit(1); }
	madvise(p, size, MADV_NOHUGEPAGE);
	/* Fault the pages in random order, so neighbouring virtual pages get unrelated physical pages (no shared DRAM
	 * row between pages 2k and 2k+1, which would make the N chase's 2nd read cheaper and inflate C). */
	size_t n = size / PG;
	uint32_t *o = malloc(n * sizeof(*o));
	for (size_t i = 0; i < n; i++) o[i] = i;
	for (size_t i = n - 1; i > 0; i--) { size_t j = (size_t)rand() % (i + 1), t = o[i]; o[i] = o[j]; o[j] = t; }
	for (size_t i = 0; i < n; i++) p[(size_t)o[i] * PG] = 1;
	free(o);
	return p;
}

/* link the chase through addr[0..n-1] (closed loop); returns the start */
static char *link_chase(char **addr, size_t n)
{
	for (size_t i = 0; i < n; i++) *(char **)addr[i] = addr[(i + 1) % n];
	return addr[0];
}

static void shuffle(uint32_t *a, size_t n)
{
	for (size_t i = 0; i < n; i++) a[i] = i;
	for (size_t i = n - 1; i > 0; i--) { size_t j = (size_t)rand() % (i + 1), t = a[i]; a[i] = a[j]; a[j] = t; }
}

static double chase(char *start, long steps)
{
	char **p = (char **)start;
	for (long i = 0; i < 200000; i++) p = (char **)*p;
	double t = now();
	for (long i = 0; i < steps; i++) p = (char **)*p;
	t = now() - t;
	if (!p) puts("");
	return t * 1e9 / steps;
}

static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv)
{
	size_t mib = argc > 1 ? atol(argv[1]) : 512;
	long steps = argc > 2 ? atol(argv[2]) : 1000000;
	int rounds = argc > 3 ? atoi(argv[3]) : 3;
	size_t size = mib << 20, n = size / PG;
	struct { int cpu; int hogs[3]; const char *name; } set[] = {
		{ 0, { 2, 3, 4 }, "A53 cpu0" },	/* hogs on the A73s */
		{ 4, { 1, 2, 3 }, "A73 cpu4" },	/* hogs on cpu1 (A53) + cpu2,3 (A73, share cpu4's L2) */
	};
	srand(12345);
	char *base = region(size);
	uint32_t *ord = malloc(n * sizeof(*ord));
	char **addr = malloc(n * sizeof(*addr));
#define LINE(lo, hi) ((lo) + rand() % ((hi) - (lo) + 1))
	/* X: lines 0-20 */
	shuffle(ord, n);
	for (size_t i = 0; i < n; i++) addr[i] = base + ord[i] * PG + LINE(0, 20) * 64;
	char *sx = link_chase(addr, n);
	/* N: neighbour-page pairs (2k, 2k+1), lines 21-41 */
	shuffle(ord, n / 2);
	for (size_t i = 0; i < n / 2; i++) {
		addr[2 * i] = base + (2 * ord[i]) * PG + LINE(21, 41) * 64;
		addr[2 * i + 1] = base + (2 * ord[i] + 1) * PG + LINE(21, 41) * 64;
	}
	char *sn = link_chase(addr, n);
	/* S: same-page pairs, lines 42-52 then 53-63, pages in random order */
	shuffle(ord, n);
	for (size_t i = 0; i < n / 2; i++) {
		addr[2 * i] = base + ord[i] * PG + LINE(42, 52) * 64;
		addr[2 * i + 1] = base + ord[i] * PG + LINE(53, 63) * 64;
	}
	char *ss = link_chase(addr, n);
	free(addr);
	free(ord);
	struct rusage ru0, ru1;
	getrusage(RUSAGE_SELF, &ru0);
	printf("region %zu MiB, %zu pages (last-level page tables %zu KiB), %ld steps, %d rounds, medians in ns per access\n",
	       mib, n, n * 8 / 1024, steps, rounds);

	for (size_t st = 0; st < sizeof(set) / sizeof(set[0]); st++) {
		struct hog hog[3];
		atomic_store(&hog_quit, 0);
		atomic_store(&hog_run, 0);
		for (int k = 0; k < 3; k++) { hog[k].cpu = set[st].hogs[k]; pthread_create(&hog[k].t, NULL, hog_main, &hog[k]); }
		pin(set[st].cpu);
		usleep(300000);
		for (int load = 0; load < 2; load++) {
			double v[3][16];
			char *start[3] = { sx, sn, ss };
			atomic_store(&hog_run, load);
			usleep(100000);
			for (int r = 0; r < rounds; r++)
				for (int k = 0; k < 3; k++) { int w = (k + r) % 3; v[w][r] = chase(start[w], steps); }
			double m[3];
			for (int w = 0; w < 3; w++) { qsort(v[w], rounds, sizeof(double), cmp); m[w] = v[w][rounds / 2]; }
			double C = 2 * (m[0] - m[1]), W = 2 * (m[1] - m[2]);
			printf("%s hogs %d  x %6.1f  n %6.1f  s %6.1f | cold PTE fetch C %6.1f ns (%4.1f%% of x)  cached-PTE walk W <= %5.1f  [x %.0f-%.0f n %.0f-%.0f s %.0f-%.0f]\n",
			       set[st].name, load ? 3 : 0, m[0], m[1], m[2], C, 100 * C / m[0], W,
			       v[0][0], v[0][rounds - 1], v[1][0], v[1][rounds - 1], v[2][0], v[2][rounds - 1]);
			fflush(stdout);
		}
		atomic_store(&hog_quit, 1);
		for (int k = 0; k < 3; k++) pthread_join(hog[k].t, NULL);
	}
	getrusage(RUSAGE_SELF, &ru1);
	printf("major faults during the measurements: %ld (must be 0, else swap disturbed the timings)\n", ru1.ru_majflt - ru0.ru_majflt);
	return 0;
}
