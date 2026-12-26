// canary: the first instruction fetch from the AXI SRAM on this board (idea 3 prototype, 2026-12-25).
// Allocates one cached 4 KiB page from /dev/alta-sram (needs alta_sram allow_cached=1), writes 512 tiny functions
// into it ("mov w0, #k; ret"), pushes them out to the SRAM itself (DC CIVAC) and checks them there, then maps the
// page read + exec at a second address and calls every function. A fetch the interconnect refuses would arrive as
// SIGBUS / SIGSEGV / SIGILL: caught and reported, exit 2.
// Build: gcc -O2 -Wall -o canary canary.c        Run: taskset -c 0 ./canary; taskset -c 4 ./canary
#define _GNU_SOURCE
#include <fcntl.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "alta_sram_uapi.h"

#define NFUNC 512

static sigjmp_buf jb;
static volatile sig_atomic_t got_sig;
static volatile void *got_addr;

static void on_sig(int s, siginfo_t *si, void *u)
{
	(void)u;
	got_sig = s;
	got_addr = si->si_addr;
	siglongjmp(jb, 1);
}

static void dc_civac(const void *p, size_t n)
{
	for (uintptr_t a = (uintptr_t)p & ~63UL; a < (uintptr_t)p + n; a += 64)
		__asm__ volatile("dc civac, %0" ::"r"(a) : "memory");
	__asm__ volatile("dsb sy" ::: "memory");
}

static double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(void)
{
	int cpu = sched_getcpu();
	int fd = open("/dev/alta-sram", O_RDWR | O_CLOEXEC);
	if (fd < 0) { perror("open /dev/alta-sram"); return 1; }
	struct alta_sram_alloc a = { .size = 4096, .flags = ALTA_SRAM_CACHED };
	if (ioctl(fd, ALTA_SRAM_IOC_ALLOC, &a)) { perror("ALTA_SRAM_IOC_ALLOC"); return 1; }
	uint32_t *w = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (w == MAP_FAILED) { perror("mmap rw (allow_cached?)"); return 1; }

	for (int k = 0; k < NFUNC; k++) {
		w[2 * k] = 0x52800000u | ((uint32_t)k << 5);	/* movz w0, #k */
		w[2 * k + 1] = 0xd65f03c0u;			/* ret */
	}
	__builtin___clear_cache((char *)w, (char *)w + 4096);	/* DC CVAU + IC IVAU */
	dc_civac(w, 4096);	/* clean to the SRAM and drop the lines: the next reads come from the SRAM */
	for (int k = 0; k < NFUNC; k++)
		if (w[2 * k] != (0x52800000u | ((uint32_t)k << 5)) || w[2 * k + 1] != 0xd65f03c0u) {
			fprintf(stderr, "SRAM read-back mismatch at function %d\n", k);
			return 1;
		}

	char *x = mmap(NULL, 4096, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
	if (x == MAP_FAILED) { perror("mmap read+exec"); return 1; }
	__builtin___clear_cache(x, x + 4096);

	struct sigaction sa = { 0 };
	sa.sa_sigaction = on_sig;
	sa.sa_flags = SA_SIGINFO;
	sigaction(SIGBUS, &sa, NULL);
	sigaction(SIGSEGV, &sa, NULL);
	sigaction(SIGILL, &sa, NULL);

	printf("cpu %d: SRAM page at offset %llu KiB, data view %p, exec view %p\n", cpu,
	       (unsigned long long)(a.offset >> 10), (void *)w, (void *)x);
	fflush(stdout);
	if (sigsetjmp(jb, 1)) {
		printf("FETCH FAILED: signal %d at %p\n", (int)got_sig, (void *)got_addr);
		return 2;
	}
	int bad = 0;
	for (int k = 0; k < NFUNC; k++) {
		int (*f)(void) = (int (*)(void))(x + 8 * k);
		if (f() != k)
			bad++;
	}
	if (bad) { printf("FAIL: %d of %d functions returned the wrong value\n", bad, NFUNC); return 3; }

	/* Stay a while: 2 million calls spread over the page. */
	double t0 = now();
	long sum = 0;
	for (long i = 0; i < 2000000; i++) {
		int (*f)(void) = (int (*)(void))(x + 8 * (i & (NFUNC - 1)));
		sum += f();
	}
	double dt = now() - t0;
	printf("PASS: %d functions fetched from the SRAM and right; 2M calls in %.1f ms (sum %ld)\n", NFUNC, dt * 1e3, sum);
	return 0;
}
