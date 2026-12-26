// sramtext: run a process's hot code pages from copies (LD_PRELOAD). Idea 3 prototype, 2026-12-25.
//
// Env: SRAMTEXT_MODE = off | dram | sram (default off), SRAMTEXT_PAGES = a file of "<path> <hex file offset>" lines
// (page-aligned, from hotpages.py), SRAMTEXT_VERBOSE = 1 for a summary on stderr.
// Every listed page that the process maps executable at start-up is copied into a backing store, and the copy is
// mapped over the original at the same address (read + exec, MAP_FIXED). Backing store: dram = a memfd (the control:
// the same mapping shape, the copy in ordinary RAM), sram = one cached /dev/alta-sram allocation (needs alta_sram
// allow_cached=1). Before switching anything it checks that every copy reads back right from the backing store itself
// (SRAM: after DC CIVAC) and that the store accepts an exec mapping; any failure leaves the process untouched.
// The copies hold the same bytes as the originals and are made coherent for instruction fetch first (DC CVAU +
// IC IVAU), so code that is running while its page is switched (this constructor's own libc calls) is unaffected.
//
// Build: gcc -O2 -Wall -shared -fPIC -o libsramtext.so sramtext.c
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "alta_sram_uapi.h"

#define PG 4096UL
#define MAXP 4096
#define MAXROWS 4096

struct want { char path[512]; unsigned long off; };
struct row { unsigned long s, e, off; char path[512]; };

static struct want wants[MAXP];
static struct row rows[MAXROWS];
static unsigned long vas[MAXP];
static int keep_fd = -1;

static void say(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("sramtext: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

static int cmp_ul(const void *a, const void *b)
{
	unsigned long x = *(const unsigned long *)a, y = *(const unsigned long *)b;
	return x < y ? -1 : x > y;
}

static void dc_civac(const void *p, size_t n)
{
	for (uintptr_t a = (uintptr_t)p & ~63UL; a < (uintptr_t)p + n; a += 64)
		__asm__ volatile("dc civac, %0" ::"r"(a) : "memory");
	__asm__ volatile("dsb sy" ::: "memory");
}

__attribute__((constructor)) static void sramtext_init(void)
{
	const char *mode = getenv("SRAMTEXT_MODE");
	int verbose = getenv("SRAMTEXT_VERBOSE") != NULL;
	if (!mode || !strcmp(mode, "off")) {
		if (verbose)
			say("mode off");
		return;
	}
	int sram = !strcmp(mode, "sram");
	if (!sram && strcmp(mode, "dram")) { say("unknown SRAMTEXT_MODE '%s', doing nothing", mode); return; }
	const char *list = getenv("SRAMTEXT_PAGES");
	FILE *f = list ? fopen(list, "r") : NULL;
	if (!f) { say("can't read SRAMTEXT_PAGES, doing nothing"); return; }
	int nw = 0;
	while (nw < MAXP && fscanf(f, "%511s %lx", wants[nw].path, &wants[nw].off) == 2)
		if (wants[nw].off % PG == 0)
			nw++;
	fclose(f);

	FILE *m = fopen("/proc/self/maps", "r");
	if (!m) { say("can't read /proc/self/maps"); return; }
	char line[1024];
	int nr = 0;
	while (nr < MAXROWS && fgets(line, sizeof line, m)) {
		unsigned long s, e, off, ino;
		char perms[8], dev[16], path[512] = "";
		if (sscanf(line, "%lx-%lx %7s %lx %15s %lu %511s", &s, &e, perms, &off, dev, &ino, path) < 7)
			continue;
		if (perms[2] != 'x' || path[0] != '/')
			continue;
		rows[nr].s = s; rows[nr].e = e; rows[nr].off = off;
		snprintf(rows[nr].path, sizeof rows[nr].path, "%s", path);
		nr++;
	}
	fclose(m);

	int n = 0;
	for (int i = 0; i < nw; i++)
		for (int r = 0; r < nr; r++)
			if (!strcmp(wants[i].path, rows[r].path) && wants[i].off >= rows[r].off &&
			    wants[i].off < rows[r].off + (rows[r].e - rows[r].s)) {
				vas[n++] = rows[r].s + (wants[i].off - rows[r].off);
				break;
			}
	qsort(vas, n, sizeof vas[0], cmp_ul);
	int u = 0;
	for (int i = 0; i < n; i++)
		if (!u || vas[i] != vas[u - 1])
			vas[u++] = vas[i];
	n = u;
	if (!n) { say("none of the %d listed pages is mapped here, doing nothing", nw); return; }
	size_t size = (size_t)n * PG;

	int fd;
	unsigned long long sram_off = 0;
	if (sram) {
		fd = open("/dev/alta-sram", O_RDWR | O_CLOEXEC);
		if (fd < 0) { say("open /dev/alta-sram: %s", strerror(errno)); return; }
		struct alta_sram_alloc a = { .size = size, .flags = ALTA_SRAM_CACHED };
		if (ioctl(fd, ALTA_SRAM_IOC_ALLOC, &a)) {
			say("ALLOC %zu KiB: %s, doing nothing", size >> 10, strerror(errno));
			close(fd);
			return;
		}
		sram_off = a.offset;
	} else {
		fd = memfd_create("sramtext", MFD_CLOEXEC);
		if (fd < 0 || ftruncate(fd, size)) { say("memfd: %s", strerror(errno)); return; }
	}
	char *tmp = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (tmp == MAP_FAILED) { say("mmap rw: %s, doing nothing", strerror(errno)); close(fd); return; }
	for (int i = 0; i < n; i++)
		memcpy(tmp + (size_t)i * PG, (const void *)vas[i], PG);
	__builtin___clear_cache(tmp, tmp + size);
	if (sram)
		dc_civac(tmp, size);	/* the read-back below then comes from the SRAM itself */
	for (int i = 0; i < n; i++)
		if (memcmp(tmp + (size_t)i * PG, (const void *)vas[i], PG)) {
			say("read-back mismatch at page %d, doing nothing", i);
			munmap(tmp, size);
			close(fd);
			return;
		}
	void *probe = mmap(NULL, PG, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
	if (probe == MAP_FAILED) { say("store refuses an exec mapping: %s, doing nothing", strerror(errno)); munmap(tmp, size); close(fd); return; }
	munmap(probe, PG);

	int runs = 0;
	for (int i = 0; i < n;) {
		int j = i + 1;
		while (j < n && vas[j] == vas[j - 1] + PG)
			j++;
		size_t len = (size_t)(j - i) * PG;
		void *p = mmap((void *)vas[i], len, PROT_READ | PROT_EXEC, MAP_SHARED | MAP_FIXED, fd, (off_t)i * PG);
		if (p != (void *)vas[i]) {
			say("FATAL: MAP_FIXED at %#lx failed (%s); that code may be gone", vas[i], strerror(errno));
			abort();
		}
		__builtin___clear_cache((char *)vas[i], (char *)vas[i] + len);
		runs++;
		i = j;
	}
	munmap(tmp, size);
	keep_fd = fd;
	if (verbose) {
		if (sram)
			say("mode sram: %d of %d listed pages (%zu KiB) in %d runs, SRAM offset %llu KiB", n, nw, size >> 10,
			    runs, sram_off >> 10);
		else
			say("mode dram: %d of %d listed pages (%zu KiB) in %d runs, memfd copy", n, nw, size >> 10, runs);
	}
}
