// dramhog: keep DRAM busy, like ptwalk_bench.c's hogs (idea 3 prototype, 2026-12-25).
// One thread per listed CPU streams reads + writes over its own 32 MiB, for SECONDS or until killed.
// Build: gcc -O2 -Wall -pthread -o dramhog dramhog.c        Run: ./dramhog 60 1 2 3
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void *hog(void *arg)
{
	int cpu = (int)(intptr_t)arg;
	cpu_set_t s;
	CPU_ZERO(&s);
	CPU_SET(cpu, &s);
	sched_setaffinity(0, sizeof s, &s);
	size_t n = 32UL << 20;
	uint64_t *b = malloc(n), sink = 0;
	memset(b, 1, n);
	for (;;)
		for (size_t i = 0; i < n / 8; i += 8) { sink += b[i]; b[i + 4] = sink; }
	return NULL;
}

int main(int argc, char **argv)
{
	if (argc < 3) { fprintf(stderr, "usage: %s SECONDS CPU...\n", argv[0]); return 1; }
	for (int i = 2; i < argc; i++) {
		pthread_t t;
		pthread_create(&t, NULL, hog, (void *)(intptr_t)atoi(argv[i]));
	}
	sleep(atoi(argv[1]));
	return 0;
}
