/*
 * altasram.h - user-space helpers for the alta_sram v2 allocator (/dev/alta-sram). Header only.
 *
 *   struct alta_sram s;
 *   if (alta_sram_alloc(&s, 64 << 10, 0) == 0) {      // 0 = write-combine, ALTA_SRAM_CACHED = cached
 *       ... use s.ptr (s.size bytes) ...
 *       int dmabuf = alta_sram_export(&s);            // for Vulkan / DRM PRIME; close() it when done
 *       alta_sram_free(&s);
 *   }
 *
 * Cached allocations: call alta_sram_flush(ptr, len) after the CPU writes data a device will read, and before the
 * CPU reads data a device wrote (DC CIVAC = clean + invalidate to the point of coherency, then DSB).
 * Write-combine allocations: call alta_sram_wmb() before handing data to a device.
 */
#ifndef ALTASRAM_H
#define ALTASRAM_H
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "../module/alta_sram_uapi.h"

#define ALTA_SRAM_DEV "/dev/alta-sram"

struct alta_sram {
	int fd;
	void *ptr;
	size_t size;
	uint64_t offset;
	uint32_t flags;
};

static inline int alta_sram_alloc(struct alta_sram *s, size_t size, uint32_t flags)
{
	struct alta_sram_alloc a = { .size = size, .flags = flags };
	memset(s, 0, sizeof(*s));
	s->fd = open(ALTA_SRAM_DEV, O_RDWR | O_CLOEXEC);
	if (s->fd < 0)
		return -errno;
	if (ioctl(s->fd, ALTA_SRAM_IOC_ALLOC, &a)) {
		int e = -errno;
		close(s->fd);
		s->fd = -1;
		return e;
	}
	s->ptr = mmap(NULL, a.size, PROT_READ | PROT_WRITE, MAP_SHARED, s->fd, 0);
	if (s->ptr == MAP_FAILED) {
		int e = -errno;
		close(s->fd);
		s->fd = -1;
		s->ptr = NULL;
		return e;
	}
	s->size = a.size;
	s->offset = a.offset;
	s->flags = flags;
	return 0;
}

static inline void alta_sram_free(struct alta_sram *s)
{
	if (s->ptr)
		munmap(s->ptr, s->size);
	if (s->fd >= 0)
		close(s->fd);
	s->ptr = NULL;
	s->fd = -1;
}

static inline int alta_sram_export(const struct alta_sram *s)
{
	struct alta_sram_export e = { .flags = O_RDWR | O_CLOEXEC };
	return ioctl(s->fd, ALTA_SRAM_IOC_EXPORT, &e) ? -errno : e.fd;
}

static inline int alta_sram_info(int fd, struct alta_sram_info *in)
{
	return ioctl(fd, ALTA_SRAM_IOC_INFO, in) ? -errno : 0;
}

static inline void alta_sram_wmb(void) { __asm__ volatile("dsb sy" ::: "memory"); }

static inline void alta_sram_flush(const void *p, size_t len)
{
	uint64_t ctr;
	__asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
	size_t line = 4UL << ((ctr >> 16) & 0xf);
	for (uintptr_t a = (uintptr_t)p & ~(line - 1), e = (uintptr_t)p + len; a < e; a += line)
		__asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
	__asm__ volatile("dsb sy" ::: "memory");
}

#endif
