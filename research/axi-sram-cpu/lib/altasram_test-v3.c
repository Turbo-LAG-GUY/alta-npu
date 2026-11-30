// altasram_test - checks the alta_sram v3 allocator (v2 checks + NPU claim + flush on free) (/dev/alta-sram) against what the module promises.
// Usage: altasram_test NPU_KIB [cached]   (NPU_KIB = the module's npu_kib; "cached" = module has allow_cached=1)
// Prints one line per check and "RESULT altasram pass=N fail=M"; exit 0 only if every check passed.
// Build: gcc -O2 -Wall -Wextra -o altasram_test altasram_test.c
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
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

static uint64_t pat(uint64_t off, uint64_t salt) { return (0xff000000ULL + off) * 0x9e3779b97f4a7c15ULL ^ salt; }

int main(int argc, char **argv) {
	if (argc < 2) { fprintf(stderr, "usage: altasram_test NPU_KIB [cached]\n"); return 2; }
	const uint64_t npu = strtoull(argv[1], NULL, 10) << 10, pool = SRAM - npu;
	const int cached = argc > 2 && !strcmp(argv[2], "cached");
	struct alta_sram_info in;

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
out:
	printf("RESULT altasram pass=%d fail=%d\n", pass, fail);
	return fail ? 4 : 0;
}
