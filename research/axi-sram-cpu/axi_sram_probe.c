// axi_sram_probe - first CPU access to the A311D's 1 MiB AXI SRAM (physical 0xff000000), through /dev/mem.
//
// Why: the S922X datasheet (rev 0.2, Table 6-1, the same G12B die as the A311D) lists FF000000-FF0FFFFF "AXI_SRAM" in
// the system memory map next to mali, USB and ETH, with its own memory power-down bits (HHI_MEM_PD_REG0[21:20],
// "Axi srame memory PD") and the nic/cci clock (HHI 0x6b). So the CPU may be able to use it. Nobody has tried: until
// now only the NPU touched it (etnaviv patch 0005 maps it into the NPU MMU only). If the interconnect rejects a CPU
// access, the result is an external abort (SError): kernel panic or a hung board.
//
// Stages (root-steps/290 runs them one at a time, holds the NPU lock and checks the kernel log between them):
//   regs   read HHI_MEM_PD_REG0, the nic/cci/axi_sram clock register and the NNA power/clock registers (always-on
//          clock block, read only). Exit 3 if the SRAM's memory power-down bits are not 0.
//   read1  one aligned 32-bit read of the SRAM's last word.
//   rw     top 4 KiB: save, write + read back at 64/32/16/8-bit width, restore. Then all 1 MiB with an address
//          pattern and its inverse (finds missing or aliased memory), restore. Exit 4 on any mismatch.
//   bench  pointer-chase latency and read/write bandwidth: SRAM (Device-nGnRnE: the only mapping /dev/mem gives a
//          non-RAM address on arm64, so this is the slowest the SRAM can look) against DDR (normal cached memory) at
//          1 MiB and 64 MiB. --hog CPUS adds DDR hog threads (stream write+read over 32 MiB each) to show whether
//          SRAM access stays fast while DDR is saturated. Contents are restored afterwards.
//
//   cross  (needs --map wb, module alta_sram with allow_cached=1) write all 1 MiB through the cached mapping, clean
//          it out (DC CIVAC), read it through the non-cacheable one; then the reverse (write via nc, invalidate the
//          cached view, read through it). Proves cache maintenance works, which CPU/NPU sharing depends on.
//
// --map devmem|nc|dev|wb: where the SRAM mapping comes from: /dev/mem (default; Device-nGnRnE) or the research
// module alta_sram (/dev/alta-sram-nc = Normal non-cacheable, -dev = Device-nGnRE, -wb = Normal write-back cached).
// After any use of the cached mapping the probe cleans + invalidates the whole range before it exits.
//
// --offline: the SRAM and the clock block are plain buffers (no /dev/mem), to test this program without root or
// hardware. --fake-pd HEX sets the fake HHI_MEM_PD_REG0 (tests the refusal path).
//
// Every SRAM access is an explicit aligned load/store in inline asm (Device memory faults on unaligned accesses, so
// no memcpy/memset ever touches the mapping).
//
// Build: gcc -O2 -Wall -Wextra -pthread -o axi_sram_probe axi_sram_probe.c
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define SRAM_PHYS 0xff000000UL
#define SRAM_SIZE 0x100000UL
#define HHI_PHYS 0xff63c000UL
#define HHI_MEM_PD_REG0 (0x40 << 2)            /* [21:20] Axi srame memory PD (datasheet default 0x3 = down) */
#define HHI_NANOQ_MEM_PD_REG0 (0x43 << 2)      /* NNA memories (upstream meson-ee-pwrc) */
#define HHI_NANOQ_MEM_PD_REG1 (0x44 << 2)
#define HHI_AXI_SRAM_CLK (0x6b << 2)           /* nic/cci/axi_sram: [8] gate [6:0] div [11:9] mux, [24][22:16][27:25] */
#define HHI_NNA_CLK_CNTL (0x72 << 2)           /* vipnanoq core [8], axi [24] */

static int offline;
static const char *map_name = "devmem";
static uint32_t fake_pd = 0xffc000f0u & ~(3u << 20);

static void die(const char *m) { fprintf(stderr, "axi_sram_probe: %s: %s\n", m, strerror(errno)); exit(1); }

static double now(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC_RAW, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}

static void *map_phys(uint64_t phys, size_t len, int prot) {
	if (offline) {
		void *p = aligned_alloc(4096, len);
		if (!p) die("aligned_alloc");
		memset(p, 0, len);
		if (phys == HHI_PHYS) {
			((uint32_t *)p)[HHI_MEM_PD_REG0 / 4] = fake_pd;
			((uint32_t *)p)[HHI_AXI_SRAM_CLK / 4] = 0x81000100u | (2u << 25);
		}
		return p;
	}
	int fd = open("/dev/mem", ((prot & PROT_WRITE) ? O_RDWR : O_RDONLY) | O_SYNC);
	if (fd < 0) die("open /dev/mem");
	void *p = mmap(NULL, len, prot, MAP_SHARED, fd, (off_t)phys);
	if (p == MAP_FAILED) die("mmap /dev/mem");
	close(fd);
	return p;
}

static void *map_dev(const char *name, int prot) {
	char path[64];
	snprintf(path, sizeof path, "/dev/alta-sram-%s", name);
	int fd = open(path, O_RDWR);
	if (fd < 0) die(path);
	void *p = mmap(NULL, SRAM_SIZE, prot, MAP_SHARED, fd, 0);
	if (p == MAP_FAILED) die("mmap alta-sram");
	close(fd);
	return p;
}

static void *offline_sram;
static void *map_sram(int prot) {                      /* the SRAM through the mapping chosen by --map */
	if (offline) {                                     /* one shared buffer, so the cross stage works offline */
		if (!offline_sram) offline_sram = map_phys(SRAM_PHYS, SRAM_SIZE, prot);
		return offline_sram;
	}
	if (!strcmp(map_name, "devmem")) return map_phys(SRAM_PHYS, SRAM_SIZE, prot);
	return map_dev(map_name, prot);
}

static const char *map_label(void) {
	if (offline) return "sram(offline buffer)";
	if (!strcmp(map_name, "devmem")) return "sram (device-nGnRnE)";
	if (!strcmp(map_name, "nc")) return "sram (normal-nc)";
	if (!strcmp(map_name, "dev")) return "sram (device-nGnRE)";
	if (!strcmp(map_name, "wb")) return "sram (wb cached)";
	return "sram (?)";
}

static void cache_flush(const volatile void *p, size_t len) {   /* DC CIVAC by VA to the point of coherency */
	uint64_t ctr;
	__asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
	size_t line = 4UL << ((ctr >> 16) & 0xf);
	for (uintptr_t a = (uintptr_t)p & ~(line - 1), e = (uintptr_t)p + len; a < e; a += line)
		__asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
	__asm__ volatile("dsb sy" ::: "memory");
}

static void flush_if_cached(const volatile void *p, size_t len) { if (!strcmp(map_name, "wb") || offline) cache_flush(p, len); }

/* ---- explicit aligned accesses ---- */
static inline uint64_t rd64(const volatile void *p) { uint64_t v; __asm__ volatile("ldr %0, [%1]" : "=r"(v) : "r"(p) : "memory"); return v; }
static inline void wr64(volatile void *p, uint64_t v) { __asm__ volatile("str %0, [%1]" :: "r"(v), "r"(p) : "memory"); }
static inline uint32_t rd32(const volatile void *p) { uint32_t v; __asm__ volatile("ldr %w0, [%1]" : "=r"(v) : "r"(p) : "memory"); return v; }
static inline void wr32(volatile void *p, uint32_t v) { __asm__ volatile("str %w0, [%1]" :: "r"(v), "r"(p) : "memory"); }
static inline uint32_t rd16(const volatile void *p) { uint32_t v; __asm__ volatile("ldrh %w0, [%1]" : "=r"(v) : "r"(p) : "memory"); return v; }
static inline void wr16(volatile void *p, uint32_t v) { __asm__ volatile("strh %w0, [%1]" :: "r"(v), "r"(p) : "memory"); }
static inline uint32_t rd8(const volatile void *p) { uint32_t v; __asm__ volatile("ldrb %w0, [%1]" : "=r"(v) : "r"(p) : "memory"); return v; }
static inline void wr8(volatile void *p, uint32_t v) { __asm__ volatile("strb %w0, [%1]" :: "r"(v), "r"(p) : "memory"); }

static uint64_t read_pass(const volatile uint8_t *p, size_t len) {
	uint64_t acc = 0;
	for (const volatile uint8_t *e = p + len; p < e; p += 64) {
		uint64_t a, b, c, d, f, g, h, i;
		__asm__ volatile("ldp %0, %1, [%8]\n\tldp %2, %3, [%8, #16]\n\tldp %4, %5, [%8, #32]\n\tldp %6, %7, [%8, #48]"
		                 : "=&r"(a), "=&r"(b), "=&r"(c), "=&r"(d), "=&r"(f), "=&r"(g), "=&r"(h), "=&r"(i)
		                 : "r"(p) : "memory");
		acc += a ^ b ^ c ^ d ^ f ^ g ^ h ^ i;
	}
	return acc;
}

static void write_pass(volatile uint8_t *p, size_t len, uint64_t v) {
	for (volatile uint8_t *e = p + len; p < e; p += 64)
		__asm__ volatile("stp %0, %0, [%1]\n\tstp %0, %0, [%1, #16]\n\tstp %0, %0, [%1, #32]\n\tstp %0, %0, [%1, #48]"
		                 :: "r"(v), "r"(p) : "memory");
}

static void save(const volatile uint8_t *src, uint64_t *dst, size_t len) { for (size_t i = 0; i < len / 8; i++) dst[i] = rd64(src + 8 * i); }
static void restore(volatile uint8_t *dst, const uint64_t *src, size_t len) { for (size_t i = 0; i < len / 8; i++) wr64(dst + 8 * i, src[i]); }
static size_t compare(const volatile uint8_t *a, const uint64_t *b, size_t len) {
	size_t bad = 0;
	for (size_t i = 0; i < len / 8; i++) bad += rd64(a + 8 * i) != b[i];
	return bad;
}

static void pin(int cpu) {
	cpu_set_t s;
	CPU_ZERO(&s);
	CPU_SET(cpu, &s);
	if (sched_setaffinity(0, sizeof s, &s)) die("sched_setaffinity");
}

static const char *core_name(int cpu) {
	char path[96], buf[32] = "";
	snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", cpu);
	FILE *f = fopen(path, "r");
	if (f) { if (!fgets(buf, sizeof buf, f)) buf[0] = 0; fclose(f); }
	unsigned long midr = strtoul(buf, NULL, 16);
	switch ((midr >> 4) & 0xfff) { case 0xd03: return "A53"; case 0xd09: return "A73"; default: return "?"; }
}

/* ---- stages ---- */
static int stage_regs(void) {
	volatile uint8_t *h = map_phys(HHI_PHYS, 4096, PROT_READ);
	uint32_t pd = rd32(h + HHI_MEM_PD_REG0), ck = rd32(h + HHI_AXI_SRAM_CLK);
	uint32_t n0 = rd32(h + HHI_NANOQ_MEM_PD_REG0), n1 = rd32(h + HHI_NANOQ_MEM_PD_REG1), nc = rd32(h + HHI_NNA_CLK_CNTL);
	unsigned sram_pd = (pd >> 20) & 3;
	printf("HHI_MEM_PD_REG0       (0x%08lx) = 0x%08x  AXI SRAM memory PD [21:20] = %u -> %s\n",
	       HHI_PHYS + HHI_MEM_PD_REG0, pd, sram_pd, sram_pd ? "POWERED DOWN (or not what the datasheet says)" : "powered");
	printf("HHI 0x6b nic/cci/sram (0x%08lx) = 0x%08x  select %c; A: gate %u div %u mux %u; B: gate %u div %u mux %u\n",
	       HHI_PHYS + HHI_AXI_SRAM_CLK, ck, (ck >> 31) ? 'B' : 'A', (ck >> 8) & 1, ck & 0x7f, (ck >> 9) & 7,
	       (ck >> 24) & 1, (ck >> 16) & 0x7f, (ck >> 25) & 7);
	printf("  mux sources (datasheet): 0 xtal 1 gp0 2 hifi 3 fclk_div2p5 4 fclk_div3 5 fclk_div4 6 fclk_div5 7 fclk_div7\n");
	printf("HHI_NANOQ_MEM_PD_REG0 (0x%08lx) = 0x%08x  (NNA memories, 0 = on)\n", HHI_PHYS + HHI_NANOQ_MEM_PD_REG0, n0);
	printf("HHI_NANOQ_MEM_PD_REG1 (0x%08lx) = 0x%08x\n", HHI_PHYS + HHI_NANOQ_MEM_PD_REG1, n1);
	printf("HHI_NNA_CLK_CNTL      (0x%08lx) = 0x%08x  core gate %u, axi gate %u\n", HHI_PHYS + HHI_NNA_CLK_CNTL, nc,
	       (nc >> 8) & 1, (nc >> 24) & 1);
	printf("RESULT regs mem_pd=0x%08x sram_pd=%u clk=0x%08x nanoq_pd0=0x%08x nanoq_pd1=0x%08x nna_clk=0x%08x\n",
	       pd, sram_pd, ck, n0, n1, nc);
	return sram_pd ? 3 : 0;
}

static int stage_read1(void) {
	volatile uint8_t *s = map_sram(PROT_READ);
	printf("reading one 32-bit word at 0x%08lx ...\n", SRAM_PHYS + SRAM_SIZE - 4);
	fflush(stdout);
	uint32_t v = rd32(s + SRAM_SIZE - 4);
	printf("RESULT read1 value=0x%08x\n", v);
	return 0;
}

static uint64_t pat(uint64_t off) { return (SRAM_PHYS + off) * 0x9e3779b97f4a7c15ULL ^ 0x5a5a5a5aa5a5a5a5ULL; }

static int stage_rw(void) {
	volatile uint8_t *s = map_sram(PROT_READ | PROT_WRITE);
	const size_t W = 4096, base = SRAM_SIZE - W;
	volatile uint8_t *w = s + base;
	uint64_t keep[W / 8], exp[W / 8];
	size_t bad = 0, b;
	save(w, keep, W);

	for (int inv = 0; inv < 2; inv++) {                                   /* 64-bit */
		for (size_t i = 0; i < W / 8; i++) { exp[i] = inv ? ~pat(base + 8 * i) : pat(base + 8 * i); wr64(w + 8 * i, exp[i]); }
		b = compare(w, exp, W); bad += b;
		printf("rw 4K 64-bit %s: %zu bad words\n", inv ? "inverse" : "pattern", b);
	}
	for (size_t i = 0; i < W / 4; i++) wr32(w + 4 * i, (uint32_t)pat(base + 4 * i));   /* 32-bit */
	b = 0;
	for (size_t i = 0; i < W / 4; i++) b += rd32(w + 4 * i) != (uint32_t)pat(base + 4 * i);
	for (size_t i = 0; i < W / 8; i++) exp[i] = (uint64_t)(uint32_t)pat(base + 8 * i) | (uint64_t)(uint32_t)pat(base + 8 * i + 4) << 32;
	b += compare(w, exp, W); bad += b;
	printf("rw 4K 32-bit: %zu bad\n", b);
	for (size_t i = 0; i < W / 2; i++) wr16(w + 2 * i, (uint32_t)(pat(base + 2 * i) & 0xffff));   /* 16-bit */
	b = 0;
	for (size_t i = 0; i < W / 2; i++) b += rd16(w + 2 * i) != (pat(base + 2 * i) & 0xffff);
	bad += b;
	printf("rw 4K 16-bit: %zu bad\n", b);
	for (size_t i = 0; i < W / 8; i++) wr64(w + 8 * i, 0);                                         /* 8-bit lanes */
	for (size_t i = 0; i < W; i++) wr8(w + i, (uint32_t)((i * 37 + 11) & 0xff));
	b = 0;
	for (size_t i = 0; i < W; i++) b += rd8(w + i) != ((i * 37 + 11) & 0xff);
	for (size_t i = 0; i < W / 8; i++) {
		uint64_t e = 0;
		for (int k = 7; k >= 0; k--) e = (e << 8) | (((8 * i + k) * 37 + 11) & 0xff);
		exp[i] = e;
	}
	b += compare(w, exp, W); bad += b;
	printf("rw 4K 8-bit: %zu bad\n", b);
	restore(w, keep, W);
	flush_if_cached(s, SRAM_SIZE);
	b = compare(w, keep, W); bad += b;
	printf("rw 4K restore: %zu bad\n", b);
	if (bad) { printf("RESULT rw bad=%zu (stopped before the 1 MiB pass)\n", bad); return 4; }

	uint64_t *all = malloc(SRAM_SIZE), *e = malloc(SRAM_SIZE);       /* whole 1 MiB, aliasing check */
	if (!all || !e) die("malloc");
	save(s, all, SRAM_SIZE);
	double t0 = now();
	for (int inv = 0; inv < 2; inv++) {
		for (size_t i = 0; i < SRAM_SIZE / 8; i++) { e[i] = inv ? ~pat(8 * i) : pat(8 * i); wr64(s + 8 * i, e[i]); }
		b = compare(s, e, SRAM_SIZE); bad += b;
		size_t first = SRAM_SIZE;
		for (size_t i = 0; b && i < SRAM_SIZE / 8; i++) if (rd64(s + 8 * i) != e[i]) { first = 8 * i; break; }
		printf("rw 1M 64-bit %s: %zu bad words%s", inv ? "inverse" : "pattern", b, b ? "" : "\n");
		if (b) printf(", first at +0x%05zx\n", first);
	}
	restore(s, all, SRAM_SIZE);
	flush_if_cached(s, SRAM_SIZE);
	b = compare(s, all, SRAM_SIZE); bad += b;
	flush_if_cached(s, SRAM_SIZE);
	printf("rw 1M restore: %zu bad (%.1f ms for 2 write + 3 read passes)\n", b, (now() - t0) * 1e3);
	free(all); free(e);
	printf("RESULT rw bad=%zu\n", bad);
	return bad ? 4 : 0;
}

/* ---- bench ---- */
static volatile int hog_stop;
static double hog_bytes[8];
struct hog { int cpu, idx; };
static void *hog_main(void *arg) {
	struct hog *h = arg;
	pin(h->cpu);
	const size_t L = 32UL << 20;
	uint8_t *b = aligned_alloc(1 << 21, L);
	if (!b) die("hog alloc");
	madvise(b, L, MADV_HUGEPAGE);
	memset(b, 1, L);
	double n = 0;
	uint64_t sink = 0;
	while (!hog_stop) { write_pass(b, L, n); sink += read_pass(b, L); n += 2.0 * L; }
	hog_bytes[h->idx] = n + (sink & 0);
	free(b);
	return NULL;
}

static void shuffle(uint32_t *ord, size_t n) {                       /* Sattolo: one cycle through all slots */
	uint64_t x = 0x2545f4914f6cdd1dULL;
	for (size_t i = 0; i < n; i++) ord[i] = (uint32_t)i;
	for (size_t i = n - 1; i > 0; i--) {
		x ^= x << 13; x ^= x >> 7; x ^= x << 17;
		size_t j = x % i;
		uint32_t t = ord[i]; ord[i] = ord[j]; ord[j] = t;
	}
}

static double latency_ns(volatile uint8_t *b, size_t len, size_t steps) {
	size_t n = len / 64;
	uint32_t *ord = malloc(n * sizeof *ord);
	if (!ord) die("malloc");
	shuffle(ord, n);
	for (size_t i = 0; i < n; i++) wr64(b + 64 * (size_t)ord[i], 64 * (uint64_t)ord[(i + 1) % n]);
	free(ord);
	uint64_t off = 0;
	for (size_t i = 0; i < n; i++) off = rd64(b + off);                 /* warm (TLB, pages) */
	if (off != 0) { fprintf(stderr, "chase did not close its cycle (off 0x%lx)\n", (unsigned long)off); exit(5); }
	double t0 = now();
	for (size_t i = 0; i < steps; i++) off = rd64(b + off);
	double t = now() - t0;
	if (off >= len) exit(5);
	return t * 1e9 / steps;
}

static double bw_mbs(volatile uint8_t *b, size_t len, int write) {
	double t0 = now(), t;
	size_t passes = 0;
	uint64_t sink = 0;
	do {
		if (write) write_pass(b, len, passes * 0x0101010101010101ULL); else sink += read_pass(b, len);
		passes++;
		t = now() - t0;
	} while (t < 0.25);
	return (double)passes * len / t / 1e6 + (double)(sink & 0);
}

static void bench_one(const char *name, volatile uint8_t *b, size_t len, size_t steps) {
	double lat = latency_ns(b, len, steps);
	double rd = bw_mbs(b, len, 0), wr = bw_mbs(b, len, 1);
	printf("  %-22s latency %8.1f ns   read %8.0f MB/s   write %8.0f MB/s\n", name, lat, rd, wr);
	printf("RESULT bench mem=%s lat_ns=%.1f rd_mbs=%.0f wr_mbs=%.0f\n", name, lat, rd, wr);
}

static int stage_bench(int cpu, const char *hogs) {
	pin(cpu);
	struct hog hv[8];
	pthread_t th[8];
	int nh = 0;
	char list[64] = "none";
	if (hogs && *hogs) {
		snprintf(list, sizeof list, "%s", hogs);
		for (char *tok = strtok(list, ","); tok && nh < 8; tok = strtok(NULL, ",")) {
			hv[nh] = (struct hog){ atoi(tok), nh };
			if (hv[nh].cpu == cpu) { fprintf(stderr, "hog on the measured cpu\n"); return 2; }
			nh++;
		}
		snprintf(list, sizeof list, "%s", hogs);
	}
	printf("bench cpu=%d (%s) hogs=%s mode=%s\n", cpu, core_name(cpu), list, offline ? "OFFLINE (sram = plain buffer)" : "/dev/mem");

	volatile uint8_t *s = map_sram(PROT_READ | PROT_WRITE);
	uint64_t *keep = malloc(SRAM_SIZE);
	if (!keep) die("malloc");
	save(s, keep, SRAM_SIZE);

	size_t small = 1UL << 20, big = 64UL << 20;
	uint8_t *d1 = aligned_alloc(1 << 21, small), *d64 = aligned_alloc(1 << 21, big);
	if (!d1 || !d64) die("aligned_alloc");
	madvise(d64, big, MADV_HUGEPAGE);
	memset(d1, 0, small);
	memset(d64, 0, big);

	hog_stop = 0;
	for (int i = 0; i < nh; i++) if (pthread_create(&th[i], NULL, hog_main, &hv[i])) die("pthread_create");
	double th0 = now();
	if (nh) usleep(300000);

	bench_one(map_label(), s, SRAM_SIZE, 400000);
	bench_one("ddr 1 MiB (cached)", d1, small, 400000);
	bench_one("ddr 64 MiB (cached)", d64, big, 2000000);

	hog_stop = 1;
	double tht = now() - th0, tot = 0;
	for (int i = 0; i < nh; i++) { pthread_join(th[i], NULL); tot += hog_bytes[i]; }
	if (nh) printf("  hogs moved %.0f MB/s of DDR traffic in total (%d threads)\nRESULT hogs mbs=%.0f\n", tot / tht / 1e6, nh, tot / tht / 1e6);

	restore(s, keep, SRAM_SIZE);
	flush_if_cached(s, SRAM_SIZE);
	size_t b = compare(s, keep, SRAM_SIZE);
	flush_if_cached(s, SRAM_SIZE);
	printf("  sram restore: %zu bad\n", b);
	free(keep); free(d1); free(d64);
	return b ? 4 : 0;
}

static int stage_cross(void) {
	if (!offline && strcmp(map_name, "wb")) { fprintf(stderr, "cross needs --map wb\n"); return 2; }
	volatile uint8_t *wb = offline ? map_sram(PROT_READ | PROT_WRITE) : map_dev("wb", PROT_READ | PROT_WRITE);
	volatile uint8_t *nc = offline ? map_sram(PROT_READ | PROT_WRITE) : map_dev("nc", PROT_READ | PROT_WRITE);
	uint64_t *keep = malloc(SRAM_SIZE), *e = malloc(SRAM_SIZE);
	if (!keep || !e) die("malloc");
	cache_flush(wb, SRAM_SIZE);                          /* nothing stale in the cache before we start */
	save(nc, keep, SRAM_SIZE);
	for (size_t i = 0; i < SRAM_SIZE / 8; i++) { e[i] = pat(8 * i); wr64(wb + 8 * i, e[i]); }
	cache_flush(wb, SRAM_SIZE);                          /* clean: the data must now be in the SRAM itself */
	size_t b1 = compare(nc, e, SRAM_SIZE);
	printf("cross wb-write -> clean -> nc-read: %zu bad words\n", b1);
	for (size_t i = 0; i < SRAM_SIZE / 8; i++) { e[i] = ~pat(8 * i); wr64(nc + 8 * i, e[i]); }
	__asm__ volatile("dsb sy" ::: "memory");
	cache_flush(wb, SRAM_SIZE);                          /* invalidate whatever the cached view prefetched */
	size_t b2 = compare(wb, e, SRAM_SIZE);
	printf("cross nc-write -> invalidate -> wb-read: %zu bad words\n", b2);
	cache_flush(wb, SRAM_SIZE);
	restore(nc, keep, SRAM_SIZE);
	__asm__ volatile("dsb sy" ::: "memory");
	size_t b3 = compare(nc, keep, SRAM_SIZE);
	cache_flush(wb, SRAM_SIZE);
	printf("cross restore: %zu bad\nRESULT cross wb_to_nc_bad=%zu nc_to_wb_bad=%zu restore_bad=%zu\n", b3, b1, b2, b3);
	free(keep); free(e);
	return (b1 || b2 || b3) ? 4 : 0;
}

int main(int argc, char **argv) {
	int i = 1, cpu = 5;
	const char *hogs = NULL;
	for (; i < argc && argv[i][0] == '-'; i++) {
		if (!strcmp(argv[i], "--offline")) offline = 1;
		else if (!strcmp(argv[i], "--fake-pd") && i + 1 < argc) fake_pd = strtoul(argv[++i], NULL, 16);
		else if (!strcmp(argv[i], "--map") && i + 1 < argc) {
			map_name = argv[++i];
			if (strcmp(map_name, "devmem") && strcmp(map_name, "nc") && strcmp(map_name, "dev") && strcmp(map_name, "wb")) {
				fprintf(stderr, "--map devmem|nc|dev|wb\n"); return 2;
			}
		}
		else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
	}
	if (i >= argc) { fprintf(stderr, "usage: axi_sram_probe [--offline] [--map devmem|nc|dev|wb] regs|read1|rw|bench|cross [--cpu N] [--hog a,b,c]\n"); return 2; }
	const char *st = argv[i++];
	for (; i < argc; i++) {
		if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--hog") && i + 1 < argc) hogs = argv[++i];
		else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
	}
	if (!offline && geteuid()) { fprintf(stderr, "axi_sram_probe: needs root (or --offline)\n"); return 2; }
	setvbuf(stdout, NULL, _IOLBF, 0);
	if (!strcmp(st, "regs")) return stage_regs();
	if (!strcmp(st, "read1")) return stage_read1();
	if (!strcmp(st, "rw")) return stage_rw();
	if (!strcmp(st, "bench")) return stage_bench(cpu, hogs);
	if (!strcmp(st, "cross")) return stage_cross();
	fprintf(stderr, "unknown stage %s\n", st);
	return 2;
}
