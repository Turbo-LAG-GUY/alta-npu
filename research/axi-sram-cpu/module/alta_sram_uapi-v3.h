/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/*
 * alta_sram user interface (module alta_sram v2, research). One allocation per open file of /dev/alta-sram:
 *
 *   int fd = open("/dev/alta-sram", O_RDWR | O_CLOEXEC);
 *   struct alta_sram_alloc a = { .size = 64 << 10, .flags = 0 };      // 0 = write-combine, ALTA_SRAM_CACHED = cached
 *   ioctl(fd, ALTA_SRAM_IOC_ALLOC, &a);                                 // a.offset = where it sits in the 1 MiB
 *   void *p = mmap(NULL, a.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
 *   struct alta_sram_export e = { .flags = O_RDWR | O_CLOEXEC };
 *   ioctl(fd, ALTA_SRAM_IOC_EXPORT, &e);                                // e.fd = dma-buf (Vulkan / DRM PRIME import)
 *
 * The allocation is freed when the file, every mapping of it and every dma-buf of it are gone.
 *
 * NPU claim (v3): ioctl(fd, ALTA_SRAM_IOC_NPU_CLAIM) on a file WITHOUT an allocation lets an NPU program use the whole
 * 1 MiB: it succeeds only while the pool holds no allocation, and until that file is closed every ALLOC fails with
 * EBUSY. Teflon (kit + strips builds of 2026-11-30) claims when it wants the SRAM; if the claim fails it keeps its
 * tensors below npu_kib.
 * Cached allocations (refused unless the module's allow_cached is 1): the CPU's caches are NOT kept coherent with
 * the GPU / NPU; clean + invalidate (arm64 DC CIVAC by address, then DSB) before another device reads what the CPU
 * wrote, and before the CPU reads what a device wrote.
 */
#ifndef ALTA_SRAM_UAPI_H
#define ALTA_SRAM_UAPI_H
#include <linux/ioctl.h>
#include <linux/types.h>

#define ALTA_SRAM_CACHED 0x1u

struct alta_sram_alloc {
	__u64 size;     /* in: bytes, rounded up to 4 KiB */
	__u32 flags;    /* in: 0 or ALTA_SRAM_CACHED */
	__u32 pad;
	__u64 offset;   /* out: offset from the SRAM's start (physical 0xff000000) */
};

struct alta_sram_export {
	__u32 flags;    /* in: O_RDWR and/or O_CLOEXEC */
	__s32 fd;       /* out: dma-buf file descriptor */
};

struct alta_sram_info {
	__u64 phys;          /* 0xff000000 */
	__u64 sram_size;     /* 1 MiB */
	__u64 pool_offset;   /* first byte the allocator may hand out (the NPU's share is below it) */
	__u64 pool_size;
	__u64 pool_free;
	__u64 alloc_offset;  /* this file's allocation, 0/0 if none */
	__u64 alloc_size;
	__u32 alloc_flags;
	__u32 pad;
};

#define ALTA_SRAM_IOC_ALLOC  _IOWR(0xA5, 0x01, struct alta_sram_alloc)
#define ALTA_SRAM_IOC_EXPORT _IOWR(0xA5, 0x02, struct alta_sram_export)
#define ALTA_SRAM_IOC_INFO   _IOR(0xA5, 0x03, struct alta_sram_info)
#define ALTA_SRAM_IOC_NPU_CLAIM _IO(0xA5, 0x04)

#endif
