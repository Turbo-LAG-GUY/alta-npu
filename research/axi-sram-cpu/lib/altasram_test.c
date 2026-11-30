// altasram_test - checks the alta_sram v4 allocator (v2 checks + NPU claim + flush on free + v4 automatic split, T15-T21) (/dev/alta-sram) against what the module promises.
// Usage: altasram_test NPU_KIB [cached|limit]   (NPU_KIB = the module's npu_kib; "cached" = module has allow_cached=1;
//        "limit" = only T22, the per-process cap, with the module's proc_max_kib set to 128)
// Prints one line per check and "RESULT altasram pass=N fail=M"; exit 0 only if every check passed.
// Build: gcc -O2 -Wall -Wextra -o altasram_test altasram_test.c
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include "altasram.h"

#define SRAM (1u << 20)
static int pass, fail;
#define CHECK(cond, ...) do { if (cond) { pass++; printf("PASS "); } else { fail++; printf("FAIL "); } printf(__VA_ARGS__); printf("\n"); } while (0)

static long sysfs(const char *name) {
	char p[128], b[32] = "";
	snprintf(p, sizeof p, "/sys/module/alta_sram/parameters/%s", name);
	FILE *f = fopen(p, "r");
	if (!f) return -1;
	if (!fgets(b, sizeof b, f)) b[0] = 0;
	fclose(f);
	return strtol(b, NULL, 10);
}

static int raw_alloc(int fd, uint64_t size, uint32_t flags, uint64_t *off) {
	struct alta_sram_alloc a = { .size = size, .flags = flags };
	int r = ioctl(fd, ALTA_SRAM_IOC_ALLOC, &a) ? -errno : 0;
	if (off) *off = a.offset;
	return r;
}

static long reserve(int fd, uint64_t want, uint64_t *granted) {
	struct alta_sram_npu_reserve r = { .want = want };
	long ret = ioctl(fd, ALTA_SRAM_IOC_NPU_RESERVE, &r) ? -errno : 0;
	if (granted) *granted = ret ? 0 : r.granted;
	return ret;
}
static int dev(void) { return open(ALTA_SRAM_DEV, O_RDWR | O_CLOEXEC); }
#define K(x) ((uint64_t)(x) << 10)

static uint64_t pat(uint64_t off, uint64_t salt) { return (0xff000000ULL + off) * 0x9e3779b97f4a7c15ULL ^ salt; }

int main(int argc, char **argv) {
	if (argc < 2) { fprintf(stderr, "usage: altasram_test NPU_KIB [cached]\n"); return 2; }
	const uint64_t npu = strtoull(argv[1], NULL, 10) << 10, pool = SRAM - npu;
	const int cached = argc > 2 && !strcmp(argv[2], "cached");
	struct alta_sram_info in;

	/* T22 per-process cap (module v4 proc_max_kib = 128): this process may hold 128 KiB, another one its own 128 */
	if (argc > 2 && !strcmp(argv[2], "limit")) {
		int a = dev(), b = dev(), c = dev();
		CHECK(sysfs("proc_max_kib") == 128, "T22 proc_max_kib is 128 (%ld)", sysfs("proc_max_kib"));
		CHECK(raw_alloc(a, K(64), 0, NULL) == 0 && raw_alloc(b, K(64), 0, NULL) == 0, "T22 two 64 KiB allocations fit the cap");
		CHECK(raw_alloc(c, 4096, 0, NULL) == -EDQUOT, "T22 one more 4 KiB -> EDQUOT");
		pid_t pid = fork();
		if (pid == 0) {
			int d = dev();
			_exit(raw_alloc(d, K(128), 0, NULL) == 0 ? 0 : 1);
		}
		int st = 1;
		waitpid(pid, &st, 0);
		CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0, "T22 another process gets its own 128 KiB");
		close(b);
		CHECK(raw_alloc(c, 4096, 0, NULL) == 0, "T22 after freeing 64 KiB, 4 KiB fits again");
		close(a); close(c);
		CHECK(sysfs("pool_used_kib") == 0, "T22 all released (%ld)", sysfs("pool_used_kib"));
		goto out;
	}

	/* T1 info on a fresh file */
	int fd = open(ALTA_SRAM_DEV, O_RDWR | O_CLOEXEC);
	CHECK(fd >= 0, "T1 open %s (%s)", ALTA_SRAM_DEV, fd < 0 ? strerror(errno) : "ok");
	if (fd < 0) goto out;
	CHECK(alta_sram_info(fd, &in) == 0 && in.phys == 0xff000000ULL && in.sram_size == SRAM, "T1 info phys 0x%llx size %llu",
	      (unsigned long long)in.phys, (unsigned long long)in.sram_size);
	CHECK(in.pool_offset == npu && in.pool_size == pool && in.pool_free == pool && in.alloc_size == 0,
	      "T1 pool offset %llu size %llu free %llu (expect %llu/%llu/%llu)", (unsigned long long)in.pool_offset,
	      (unsigned long long)in.pool_size, (unsigned long long)in.pool_free, (unsigned long long)npu,
	      (unsigned long long)pool, (unsigned long long)pool);
	CHECK(sysfs("pool_used_kib") == 0 && sysfs("pool_allocs") == 0, "T1 sysfs pool_used_kib=%ld pool_allocs=%ld", sysfs("pool_used_kib"), sysfs("pool_allocs"));

	/* T4 bad arguments */
	void *m = mmap(NULL, 4096, PROT_READ, MAP_SHARED, fd, 0);
	CHECK(m == MAP_FAILED && errno == ENOENT, "T4 mmap before alloc -> ENOENT");
	CHECK(raw_alloc(fd, 0, 0, NULL) == -EINVAL, "T4 size 0 -> EINVAL");
	CHECK(raw_alloc(fd, SRAM + 4096, 0, NULL) == -EINVAL, "T4 size > 1 MiB -> EINVAL");
	CHECK(raw_alloc(fd, 4096, 0x2, NULL) == -EINVAL, "T4 unknown flag -> EINVAL");
	CHECK(raw_alloc(fd, pool + 4096, 0, NULL) == -ENOSPC, "T4 more than the pool -> ENOSPC");
	CHECK(cached || raw_alloc(fd, 4096, ALTA_SRAM_CACHED, NULL) == -EPERM, "T5 cached while allow_cached=0 -> EPERM%s", cached ? " (skipped: cached run)" : "");
	struct alta_sram_export ex = { .flags = O_RDWR };
	CHECK(ioctl(fd, ALTA_SRAM_IOC_EXPORT, &ex) && errno == ENOENT, "T4 export before alloc -> ENOENT");

	/* T2 one small allocation */
	uint64_t off = 0;
	CHECK(raw_alloc(fd, 100, 0, &off) == 0, "T2 alloc 100 bytes");
	CHECK(alta_sram_info(fd, &in) == 0 && in.alloc_size == 4096 && in.alloc_offset == off, "T2 rounded to 4096 at +0x%llx", (unsigned long long)off);
	CHECK(off >= npu && off + 4096 <= SRAM && off % 4096 == 0, "T2 offset inside the pool, never in the NPU share");
	CHECK(raw_alloc(fd, 4096, 0, NULL) == -EBUSY, "T3 second alloc on the same file -> EBUSY");
	CHECK(sysfs("pool_used_kib") == 4 && sysfs("pool_allocs") == 1, "T2 sysfs used 4 KiB, 1 alloc");
	m = mmap(NULL, 8192, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	CHECK(m == MAP_FAILED && errno == EINVAL, "T4 mmap longer than the allocation -> EINVAL");
	m = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 4096);
	CHECK(m == MAP_FAILED && errno == EINVAL, "T4 mmap at page offset 1 of a 1-page allocation -> EINVAL");
	volatile uint64_t *q = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	CHECK(q != MAP_FAILED, "T2 mmap 4096");
	if (q != MAP_FAILED) {
		size_t bad = 0;
		for (int i = 0; i < 512; i++) q[i] = pat(off + 8 * i, 1);
		alta_sram_wmb();
		for (int i = 0; i < 512; i++) bad += q[i] != pat(off + 8 * i, 1);
		volatile uint8_t *b = (volatile uint8_t *)q;
		for (int i = 0; i < 64; i++) b[i] = (uint8_t)(i * 7 + 3);
		alta_sram_wmb();
		for (int i = 0; i < 64; i++) bad += b[i] != (uint8_t)(i * 7 + 3);
		CHECK(bad == 0, "T2 write/read 64-bit + 8-bit: %zu bad", bad);
		munmap((void *)q, 4096);
	}
	close(fd);
	CHECK(sysfs("pool_used_kib") == 0 && sysfs("pool_allocs") == 0, "T2 close frees it (used %ld)", sysfs("pool_used_kib"));

	/* T6 fill the pool with 4 KiB allocations: count, distinct offsets, no aliasing */
	{
		int n = pool / 4096, got = 0;
		int *fds = calloc(n + 1, sizeof(int));
		uint64_t *offs = calloc(n + 1, sizeof(uint64_t));
		volatile uint64_t **maps = calloc(n + 1, sizeof(void *));
		for (int i = 0; i <= n; i++) {
			fds[i] = open(ALTA_SRAM_DEV, O_RDWR | O_CLOEXEC);
			if (raw_alloc(fds[i], 4096, 0, &offs[i])) { close(fds[i]); fds[i] = -1; break; }
			got++;
		}
		CHECK(got == n, "T6 pool holds exactly %d x 4 KiB (got %d, then ENOSPC)", n, got);
		int dup_or_out = 0;
		for (int i = 0; i < got; i++) {
			if (offs[i] < npu || offs[i] + 4096 > SRAM) dup_or_out++;
			for (int j = i + 1; j < got; j++) dup_or_out += offs[i] == offs[j];
		}
		CHECK(dup_or_out == 0, "T6 offsets distinct and inside the pool (%d problems)", dup_or_out);
		for (int i = 0; i < got; i++) {
			maps[i] = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fds[i], 0);
			if (maps[i] == MAP_FAILED) { maps[i] = NULL; continue; }
			for (int k = 0; k < 512; k++) maps[i][k] = pat(offs[i] + 8 * k, 6);
		}
		alta_sram_wmb();
		size_t bad = 0;
		for (int i = 0; i < got; i++)
			for (int k = 0; maps[i] && k < 512; k++) bad += maps[i][k] != pat(offs[i] + 8 * k, 6);
		CHECK(bad == 0, "T6 every allocation keeps its own data: %zu bad words", bad);
		CHECK(sysfs("pool_used_kib") == (long)(pool >> 10), "T6 sysfs used %ld KiB = whole pool", sysfs("pool_used_kib"));
		for (int i = 0; i < got; i++) { if (maps[i]) munmap((void *)maps[i], 4096); close(fds[i]); }
		CHECK(sysfs("pool_used_kib") == 0 && sysfs("pool_allocs") == 0, "T6 all freed after close");
		free(fds); free(offs); free(maps);
	}

	/* T9 one allocation of the whole pool */
	{
		struct alta_sram s;
		int r = alta_sram_alloc(&s, pool, 0);
		CHECK(r == 0 && s.size == pool && s.offset == npu, "T9 whole pool in one allocation (%s)", r ? strerror(-r) : "ok");
		int fd2 = open(ALTA_SRAM_DEV, O_RDWR | O_CLOEXEC);
		CHECK(raw_alloc(fd2, 4096, 0, NULL) == -ENOSPC, "T9 then 4 KiB more -> ENOSPC");
		close(fd2);
		if (!r) alta_sram_free(&s);
		CHECK(sysfs("pool_used_kib") == 0, "T9 freed");
	}

	/* T7 a mapping keeps the allocation alive after close */
	{
		struct alta_sram s;
		int r = alta_sram_alloc(&s, 64 << 10, 0);
		CHECK(r == 0, "T7 alloc 64 KiB");
		if (!r) {
			volatile uint64_t *p = s.ptr;
			close(s.fd);
			s.fd = -1;
			CHECK(sysfs("pool_used_kib") == 64, "T7 still held by its mapping after close (used %ld)", sysfs("pool_used_kib"));
			for (int i = 0; i < 8192; i++) p[i] = pat(s.offset + 8 * i, 7);
			alta_sram_wmb();
			size_t bad = 0;
			for (int i = 0; i < 8192; i++) bad += p[i] != pat(s.offset + 8 * i, 7);
			CHECK(bad == 0, "T7 mapping still works after close: %zu bad", bad);
			alta_sram_free(&s);
			CHECK(sysfs("pool_used_kib") == 0, "T7 munmap frees it");
		}
	}

	/* T8 dma-buf export */
	{
		struct alta_sram s;
		int r = alta_sram_alloc(&s, 64 << 10, 0);
		int db = r ? -1 : alta_sram_export(&s);
		CHECK(db >= 0, "T8 export -> dma-buf fd %d", db);
		if (db >= 0) {
			CHECK(lseek(db, 0, SEEK_END) == (off_t)(64 << 10), "T8 dma-buf size %lld", (long long)lseek(db, 0, SEEK_END));
			volatile uint64_t *d = mmap(NULL, 64 << 10, PROT_READ | PROT_WRITE, MAP_SHARED, db, 0);
			CHECK(d != MAP_FAILED, "T8 mmap the dma-buf");
			if (d != MAP_FAILED) {
				volatile uint64_t *p = s.ptr;
				for (int i = 0; i < 8192; i++) p[i] = pat(s.offset + 8 * i, 8);
				alta_sram_wmb();
				size_t bad = 0;
				for (int i = 0; i < 8192; i++) bad += d[i] != pat(s.offset + 8 * i, 8);
				CHECK(bad == 0, "T8 dma-buf mapping sees the same memory: %zu bad", bad);
				alta_sram_free(&s);
				CHECK(sysfs("pool_used_kib") == 64, "T8 dma-buf keeps it alive after free (used %ld)", sysfs("pool_used_kib"));
				munmap((void *)d, 64 << 10);
			}
			close(db);
			CHECK(sysfs("pool_used_kib") == 0 && sysfs("pool_allocs") == 0, "T8 closing the dma-buf frees it");
		} else if (!r) alta_sram_free(&s);
	}

	/* T10 cached allocation (only with allow_cached=1) */
	if (cached) {
		struct alta_sram s;
		int r = alta_sram_alloc(&s, 64 << 10, ALTA_SRAM_CACHED);
		CHECK(r == 0, "T10 cached alloc 64 KiB (%s)", r ? strerror(-r) : "ok");
		if (!r) {
			volatile uint64_t *p = s.ptr;
			for (int i = 0; i < 8192; i++) p[i] = pat(s.offset + 8 * i, 10);
			alta_sram_flush(s.ptr, s.size);
			size_t bad = 0;
			for (int i = 0; i < 8192; i++) bad += p[i] != pat(s.offset + 8 * i, 10);
			alta_sram_flush(s.ptr, s.size);
			CHECK(bad == 0, "T10 cached write + flush + read: %zu bad", bad);
			alta_sram_free(&s);
		}
	}
	/* T11-T13 NPU claim (module v3) */
	{
		int a = open(ALTA_SRAM_DEV, O_RDWR | O_CLOEXEC), b = open(ALTA_SRAM_DEV, O_RDWR | O_CLOEXEC), c = open(ALTA_SRAM_DEV, O_RDWR | O_CLOEXEC);
		CHECK(ioctl(a, ALTA_SRAM_IOC_NPU_CLAIM) == 0 && sysfs("npu_claims") == 1, "T11 claim with the pool empty -> granted (npu_claims %ld)", sysfs("npu_claims"));
		CHECK(raw_alloc(b, 4096, 0, NULL) == -EBUSY, "T11 ALLOC while claimed -> EBUSY");
		CHECK(raw_alloc(a, 4096, 0, NULL) == -EBUSY, "T11 ALLOC on the claiming file -> EBUSY");
		CHECK(ioctl(c, ALTA_SRAM_IOC_NPU_CLAIM) == 0 && sysfs("npu_claims") == 2, "T11 second NPU program claims too (npu_claims %ld)", sysfs("npu_claims"));
		CHECK(ioctl(a, ALTA_SRAM_IOC_NPU_CLAIM) && errno == EBUSY, "T11 the same file can't claim twice -> EBUSY");
		close(a); close(c);
		CHECK(sysfs("npu_claims") == 0, "T11 closing releases the claims");
		uint64_t o;
		CHECK(raw_alloc(b, 4096, 0, &o) == 0, "T12 ALLOC works again after the claims are gone");
		int d = open(ALTA_SRAM_DEV, O_RDWR | O_CLOEXEC);
		CHECK(ioctl(d, ALTA_SRAM_IOC_NPU_CLAIM) && errno == EBUSY && sysfs("npu_claims") == 0, "T12 claim while the pool holds an allocation -> EBUSY");
		CHECK(ioctl(b, ALTA_SRAM_IOC_NPU_CLAIM) && errno == EBUSY, "T13 claim on a file that has an allocation -> EBUSY");
		close(b);
		CHECK(ioctl(d, ALTA_SRAM_IOC_NPU_CLAIM) == 0, "T12 granted once the allocation is freed");
		close(d);
		CHECK(sysfs("npu_claims") == 0 && sysfs("pool_used_kib") == 0, "T12 all released");
	}

	/* T14 freeing a cached allocation writes its dirty lines back (module v3 flush on free) */
	if (cached) {
		struct alta_sram s, w;
		int r = alta_sram_alloc(&s, 64 << 10, ALTA_SRAM_CACHED);
		CHECK(r == 0, "T14 cached alloc 64 KiB");
		if (!r) {
			uint64_t off = s.offset;
			volatile uint64_t *p = s.ptr;
			for (int i = 0; i < 8192; i++) p[i] = pat(off + 8 * i, 14);   /* no flush: dirty in the CPU cache */
			alta_sram_free(&s);                                          /* the module must clean them out now */
			r = alta_sram_alloc(&w, 64 << 10, 0);                        /* first fit: the same place, uncached */
			CHECK(r == 0 && w.offset == off, "T14 same space again, write-combine (+0x%llx)", (unsigned long long)(r ? 0 : w.offset));
			if (!r) {
				size_t bad = 0;
				volatile uint64_t *q = w.ptr;
				for (int i = 0; i < 8192; i++) bad += q[i] != pat(off + 8 * i, 14);
				CHECK(bad == 0, "T14 the unflushed cached writes reached the SRAM: %zu bad", bad);
				alta_sram_free(&w);
			}
		}
	}
	/* T15-T21 module v4: the automatic split */
	if (sysfs("npu_reserved_kib") >= 0) {
		uint64_t o, g, g2;
		CHECK(sysfs("pool_used_kib") == 0 && sysfs("npu_reserved_kib") == 0, "T15 start clean (used %ld, npu %ld)", sysfs("pool_used_kib"), sysfs("npu_reserved_kib"));
		int a = dev();
		CHECK(raw_alloc(a, K(64), 0, &o) == 0 && o == SRAM - K(64), "T15 CPU/GPU allocations come from the top (+%llu KiB)", (unsigned long long)o >> 10);
		int b = dev();
		CHECK(raw_alloc(b, K(8), 0, &o) == 0 && o == SRAM - K(72), "T15 the next one right below it (+%llu KiB)", (unsigned long long)o >> 10);
		close(a); close(b);

		/* T16 reserve with nothing allocated: all of it; trim; the rest goes to the CPU/GPU side */
		int r1 = dev(), p1 = dev(), p2 = dev();
		CHECK(reserve(r1, SRAM, &g) == 0 && g == SRAM && sysfs("npu_reserved_kib") == 1024 && sysfs("npu_reservations") == 1,
		      "T16 reserve 1 MiB with the pool empty -> %llu KiB", (unsigned long long)g >> 10);
		CHECK(raw_alloc(p1, 4096, 0, NULL) == -EBUSY, "T16 ALLOC while the NPU reserves everything -> EBUSY");
		CHECK(reserve(r1, K(600), &g) == 0 && g == K(600) && sysfs("npu_reserved_kib") == 600, "T16 trim to 600 KiB");
		CHECK(raw_alloc(p1, K(400), 0, &o) == 0 && o == K(624), "T16 400 KiB now fits above it (+%llu KiB)", (unsigned long long)o >> 10);
		CHECK(raw_alloc(p2, K(64), 0, NULL) == -EBUSY, "T16 64 KiB more only fits inside the reservation -> EBUSY");
		CHECK(raw_alloc(r1, 4096, 0, NULL) == -EBUSY, "T16 ALLOC on a reserving file -> EBUSY");

		/* T17 a second NPU program asks for everything while 400 KiB are allocated at the top */
		int r2 = dev();
		CHECK(reserve(r2, SRAM, &g) == 0 && g == K(624) && sysfs("npu_reserved_kib") == 624 && sysfs("npu_reservations") == 2,
		      "T17 reserve 1 MiB under a 400 KiB allocation -> %llu KiB (up to the allocation)", (unsigned long long)g >> 10);
		close(r1);
		CHECK(sysfs("npu_reserved_kib") == 624 && sysfs("npu_reservations") == 1, "T17 the NPU side is the largest live reservation");
		close(r2);
		CHECK(sysfs("npu_reserved_kib") == 0 && sysfs("npu_reservations") == 0, "T17 closing drops reservations");

		/* T18 grow an existing reservation; want 0 drops it */
		int r3 = dev();
		CHECK(reserve(r3, K(100), &g) == 0 && g == K(100) && reserve(r3, SRAM, &g2) == 0 && g2 == K(624), "T18 grow 100 -> %llu KiB", (unsigned long long)g2 >> 10);
		CHECK(reserve(r3, 0, &g) == 0 && g == 0 && sysfs("npu_reserved_kib") == 0, "T18 want 0 drops it");
		CHECK(reserve(r3, 1, &g) == 0 && g == 4096 && reserve(r3, 0, NULL) == 0, "T18 rounded up to 4 KiB");
		close(r3); close(p1); close(p2);

		/* T19 the floor: even with the whole pool allocated, the NPU gets npu_kib; the CPU/GPU never go below it */
		int f1 = dev(), f2 = dev(), f3 = dev();
		CHECK(raw_alloc(f1, pool, 0, &o) == 0 && o == npu, "T19 whole space above the floor in one allocation (+%llu KiB)", (unsigned long long)o >> 10);
		CHECK(reserve(f2, SRAM, &g) == 0 && g == npu, "T19 reserve 1 MiB then -> the floor, %llu KiB", (unsigned long long)g >> 10);
		close(f1);
		CHECK(raw_alloc(f3, pool + 4096, 0, NULL) == -ENOSPC, "T19 more than 1 MiB minus the floor -> ENOSPC");
		close(f2); close(f3);

		/* T20 the v3 claim on a v4 module */
		int c1 = dev(), c2 = dev();
		CHECK(ioctl(c1, ALTA_SRAM_IOC_NPU_CLAIM) == 0 && sysfs("npu_reserved_kib") == 1024 && sysfs("npu_claims") == 1, "T20 claim = reservation of 1 MiB");
		CHECK(reserve(c1, K(4), NULL) == -EBUSY, "T20 RESERVE on a claiming file -> EBUSY");
		CHECK(raw_alloc(c2, 4096, 0, NULL) == -EBUSY, "T20 ALLOC while claimed -> EBUSY");
		close(c1);
		CHECK(sysfs("npu_reserved_kib") == 0 && sysfs("npu_claims") == 0, "T20 released");
		int c3 = dev();
		CHECK(reserve(c3, K(64), NULL) == 0 && ioctl(c3, ALTA_SRAM_IOC_NPU_CLAIM) && errno == EBUSY, "T20 CLAIM on a reserving file -> EBUSY");
		close(c2); close(c3);

		/* T21 /sys/class/misc/alta-sram/clients lists both kinds with this process */
		int l1 = dev(), l2 = dev();
		raw_alloc(l1, K(8), 0, NULL);
		reserve(l2, K(100), NULL);
		char want_pool[96], want_npu[96], buf[4096] = "", comm[32] = "";
		FILE *cm = fopen("/proc/self/comm", "r");
		if (cm) { if (fgets(comm, sizeof comm, cm)) comm[strcspn(comm, "\n")] = 0; fclose(cm); }
		snprintf(want_pool, sizeof want_pool, "pool %d %s %u 8 wc", getpid(), comm, (unsigned)((SRAM - K(8)) >> 10));
		snprintf(want_npu, sizeof want_npu, "npu %d %s 0 100 reserve", getpid(), comm);
		FILE *cf = fopen("/sys/class/misc/alta-sram/clients", "r");
		size_t nr = cf ? fread(buf, 1, sizeof buf - 1, cf) : 0;
		buf[nr] = 0;
		if (cf) fclose(cf);
		CHECK(strstr(buf, want_pool) && strstr(buf, want_npu) && strstr(buf, "npu_reserved_kib=100 pool_used_kib=8"),
		      "T21 clients lists \"%s\" and \"%s\"", want_pool, want_npu);
		if (!(strstr(buf, want_pool) && strstr(buf, want_npu))) printf("T21 clients was:\n%s", buf);
		close(l1); close(l2);
		CHECK(sysfs("pool_used_kib") == 0 && sysfs("npu_reserved_kib") == 0 && sysfs("pool_allocs") == 0, "T21 all released");
	}
out:
	printf("RESULT altasram pass=%d fail=%d\n", pass, fail);
	return fail ? 4 : 0;
}
