// altasram_guard KIB SECONDS - hold one alta_sram pool allocation (write-combine), fill it with a pattern that depends
// on the SRAM offset, wait until SIGTERM / SIGINT or SECONDS, then read it all back. Used around an NPU job that must
// stay in its share (claim ladder, 2026-11-30): any byte the NPU wrote into the pool shows up as a mismatch.
// Prints "altasram_guard: ready ..." after the fill and "RESULT guard ok|CHANGED ..." at the end.
// Exit 0 = pattern intact, 4 = pattern changed, 3 = no allocation.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include "altasram.h"

static uint64_t pat(uint64_t off) { return 0x5A5A000000000000ull ^ (off * 0x9E3779B97F4A7C15ull); }

int main(int argc, char **argv) {
	if (argc < 3) { fprintf(stderr, "usage: altasram_guard KIB SECONDS\n"); return 2; }
	sigset_t set;
	sigemptyset(&set);
	sigaddset(&set, SIGTERM); sigaddset(&set, SIGINT); sigaddset(&set, SIGALRM);
	sigprocmask(SIG_BLOCK, &set, NULL);

	struct alta_sram s;
	int r = alta_sram_alloc(&s, strtoul(argv[1], NULL, 10) << 10, 0);
	if (r) { fprintf(stderr, "altasram_guard: %s\n", strerror(-r)); printf("RESULT guard NOALLOC\n"); return 3; }
	volatile uint64_t *w = s.ptr;
	size_t n = s.size / 8;
	for (size_t i = 0; i < n; i++) w[i] = pat(s.offset + i * 8);
	alta_sram_wmb();
	size_t bad0 = 0;                        // read back once before the job: the fill itself must be right
	for (size_t i = 0; i < n; i++) bad0 += w[i] != pat(s.offset + i * 8);
	printf("altasram_guard: ready, %zu KiB at +0x%llx..+0x%llx filled (readback mismatches %zu), waiting up to %s s\n",
	       s.size >> 10, (unsigned long long)s.offset, (unsigned long long)(s.offset + s.size), bad0, argv[2]);
	fflush(stdout);
	if (bad0) { printf("RESULT guard FILLFAIL %zu\n", bad0); return 4; }

	alarm(atoi(argv[2]));
	int sig = 0;
	sigwait(&set, &sig);

	size_t bad = 0;
	uint64_t first = 0, last = 0;
	for (size_t i = 0; i < n; i++)
		if (w[i] != pat(s.offset + i * 8)) {
			if (!bad) first = s.offset + i * 8;
			last = s.offset + i * 8;
			bad++;
		}
	if (bad)
		printf("RESULT guard CHANGED words=%zu of %zu first=+0x%llx last=+0x%llx (signal %d)\n", bad, n,
		       (unsigned long long)first, (unsigned long long)last, sig);
	else
		printf("RESULT guard ok %zu KiB at +0x%llx unchanged (signal %d)\n", s.size >> 10,
		       (unsigned long long)s.offset, sig);
	alta_sram_free(&s);
	return bad ? 4 : 0;
}
