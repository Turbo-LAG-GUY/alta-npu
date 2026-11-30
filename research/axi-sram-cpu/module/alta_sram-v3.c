// SPDX-License-Identifier: GPL-2.0
/*
 * alta_sram v3 - the A311D's 1 MiB AXI SRAM (physical 0xff000000) for the CPU and the Mali GPU (research).
 *
 * Measured (root steps 290 / 291, 2026-11-29/30): the CPU reaches all 1 MiB; a cached load that misses costs ~59 ns
 * (DDR 133-159 ns), and 92-103 ns while 3 threads saturate DDR (DDR 398-884 ns); DC CIVAC keeps a cached CPU view
 * consistent with an uncached one.
 *
 * 1. Allocator, /dev/alta-sram (user interface: alta_sram_uapi.h). One allocation per open file, from the pool
 *    [npu_kib, 1024) KiB, 4 KiB granularity (genalloc). mmap maps it write-combine, or cached for ALTA_SRAM_CACHED
 *    (refused unless allow_cached=1). EXPORT returns a dma-buf for the GPU (Vulkan VK_EXT_external_memory_dma_buf /
 *    DRM PRIME): one sg entry, dma_map_resource() for the importer (the Mali has no IOMMU here), no struct pages.
 *    Every mapping (vm_ops) and every dma-buf holds a reference: the space returns to the pool only when the file,
 *    all its mappings and all its dma-bufs are gone, so a stale mapping can never alias someone else's allocation.
 *    Usage: /sys/module/alta_sram/parameters/pool_used_kib, pool_allocs.
 * 2. Research nodes /dev/alta-sram-nc|dev|wb (whole 1 MiB, as in v1), only with research=1. They ignore the pool.
 *
 * 3. NPU claim (v3): ALTA_SRAM_IOC_NPU_CLAIM on a file without an allocation hands the WHOLE 1 MiB to an NPU program:
 *    granted only while the pool is empty, and every ALLOC fails with EBUSY until that file is closed (npu_claims).
 *    The split-aware Teflon builds (kit 2026-11-30, strips 2026-11-30) claim when they want the SRAM and otherwise
 *    keep their tensors below npu_kib, so the NPU keeps all of it whenever nobody else uses the pool.
 * 4. Freeing a cached allocation cleans + invalidates its lines (DC CIVAC through a temporary cacheable kernel
 *    mapping), so no late write-back can land on data an NPU program put there afterwards.
 *
 * Teflon builds older than 2026-11-30 (and etnaviv patch 0005 itself) know nothing of this: with one of them and
 * ETNA_ML_AXI_SRAM set, an NPU job can overwrite pool allocations. npu-run warns when that may have happened.
 */
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/genalloc.h>
#include <linux/io.h>
#include <linux/ioport.h>
#include <linux/kref.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/scatterlist.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include "alta_sram_uapi.h"

#define ALTA_SRAM_PHYS 0xff000000UL
#define ALTA_SRAM_SIZE SZ_1M

static bool allow_cached;
module_param(allow_cached, bool, 0644);
MODULE_PARM_DESC(allow_cached, "allow cached mappings (ALTA_SRAM_CACHED, /dev/alta-sram-wb) (default: off)");
static uint npu_kib = 512;
module_param(npu_kib, uint, 0444);
MODULE_PARM_DESC(npu_kib, "KiB at the bottom kept for the NPU, never handed out (default 512; multiple of 4, < 1024)");
static bool research;
module_param(research, bool, 0444);
MODULE_PARM_DESC(research, "also create the whole-SRAM research nodes /dev/alta-sram-nc|dev|wb (default: off)");
static uint pool_used_kib;
module_param(pool_used_kib, uint, 0444);
MODULE_PARM_DESC(pool_used_kib, "KiB of the pool in use now (read only)");
static uint pool_allocs;
module_param(pool_allocs, uint, 0444);
MODULE_PARM_DESC(pool_allocs, "allocations alive now (read only)");
static uint npu_claims;
module_param(npu_claims, uint, 0444);
MODULE_PARM_DESC(npu_claims, "NPU programs holding the whole SRAM now; ALLOC fails while > 0 (read only)");

static struct gen_pool *alta_pool;
static DEFINE_MUTEX(alta_stats_lock);	/* pool_used_kib, pool_allocs, npu_claims and the claim/alloc decisions */

struct alta_buf {
	struct kref ref;
	unsigned long phys;
	size_t size;
	u32 flags;
};

struct alta_file {
	struct mutex lock;
	struct alta_buf *buf;
	bool npu_claim;
};

/* Clean + invalidate a physical range from the CPU caches (PIPT data caches: any alias works). */
static void alta_flush_phys(unsigned long phys, size_t size)
{
	void *va = memremap(phys, size, MEMREMAP_WB);
	unsigned long a, line;
	u64 ctr;

	if (!va) {
		pr_warn("alta_sram: memremap for the cache flush failed\n");
		return;
	}
	asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
	line = 4UL << ((ctr >> 16) & 0xf);
	for (a = (unsigned long)va & ~(line - 1); a < (unsigned long)va + size; a += line)
		asm volatile("dc civac, %0" :: "r"(a) : "memory");
	asm volatile("dsb sy" ::: "memory");
	memunmap(va);
}

static void alta_buf_free(struct kref *ref)
{
	struct alta_buf *buf = container_of(ref, struct alta_buf, ref);

	if (buf->flags & ALTA_SRAM_CACHED)
		alta_flush_phys(buf->phys, buf->size);
	gen_pool_free(alta_pool, buf->phys, buf->size);
	mutex_lock(&alta_stats_lock);
	pool_used_kib -= buf->size >> 10;
	pool_allocs--;
	mutex_unlock(&alta_stats_lock);
	kfree(buf);
}

static void alta_buf_put(struct alta_buf *buf) { kref_put(&buf->ref, alta_buf_free); }

/* ---- mappings hold a reference ---- */
static void alta_vm_open(struct vm_area_struct *vma) { kref_get(&((struct alta_buf *)vma->vm_private_data)->ref); }
static void alta_vm_close(struct vm_area_struct *vma) { alta_buf_put(vma->vm_private_data); }
static const struct vm_operations_struct alta_vm_ops = { .open = alta_vm_open, .close = alta_vm_close };

static int alta_buf_mmap(struct alta_buf *buf, struct vm_area_struct *vma)
{
	unsigned long len = vma->vm_end - vma->vm_start;
	unsigned long pages = buf->size >> PAGE_SHIFT;
	int ret;

	if (vma->vm_pgoff >= pages || len > (pages - vma->vm_pgoff) << PAGE_SHIFT)
		return -EINVAL;
	if (buf->flags & ALTA_SRAM_CACHED) {
		if (!READ_ONCE(allow_cached))
			return -EPERM;
	} else {
		vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
	}
	ret = remap_pfn_range(vma, vma->vm_start, (buf->phys >> PAGE_SHIFT) + vma->vm_pgoff, len, vma->vm_page_prot);
	if (ret)
		return ret;
	vma->vm_private_data = buf;
	vma->vm_ops = &alta_vm_ops;
	kref_get(&buf->ref);
	return 0;
}

/* ---- dma-buf exporter ---- */
static struct sg_table *alta_dmabuf_map(struct dma_buf_attachment *at, enum dma_data_direction dir)
{
	struct alta_buf *buf = at->dmabuf->priv;
	struct sg_table *sgt;
	dma_addr_t addr;

	sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
	if (!sgt)
		return ERR_PTR(-ENOMEM);
	if (sg_alloc_table(sgt, 1, GFP_KERNEL)) {
		kfree(sgt);
		return ERR_PTR(-ENOMEM);
	}
	addr = dma_map_resource(at->dev, buf->phys, buf->size, dir, DMA_ATTR_SKIP_CPU_SYNC);
	if (dma_mapping_error(at->dev, addr)) {
		sg_free_table(sgt);
		kfree(sgt);
		return ERR_PTR(-ENOMEM);
	}
	sgt->sgl->length = buf->size;	/* no page behind it: importers must use the DMA address */
	sg_dma_address(sgt->sgl) = addr;
	sg_dma_len(sgt->sgl) = buf->size;
	return sgt;
}

static void alta_dmabuf_unmap(struct dma_buf_attachment *at, struct sg_table *sgt, enum dma_data_direction dir)
{
	dma_unmap_resource(at->dev, sg_dma_address(sgt->sgl), sg_dma_len(sgt->sgl), dir, DMA_ATTR_SKIP_CPU_SYNC);
	sg_free_table(sgt);
	kfree(sgt);
}

static void alta_dmabuf_release(struct dma_buf *db) { alta_buf_put(db->priv); }
static int alta_dmabuf_mmap(struct dma_buf *db, struct vm_area_struct *vma) { return alta_buf_mmap(db->priv, vma); }

static const struct dma_buf_ops alta_dmabuf_ops = {
	.map_dma_buf = alta_dmabuf_map,
	.unmap_dma_buf = alta_dmabuf_unmap,
	.release = alta_dmabuf_release,
	.mmap = alta_dmabuf_mmap,
};

/* ---- /dev/alta-sram ---- */
static int alta_open(struct inode *inode, struct file *f)
{
	struct alta_file *af = kzalloc(sizeof(*af), GFP_KERNEL);

	if (!af)
		return -ENOMEM;
	mutex_init(&af->lock);
	f->private_data = af;
	return 0;
}

static int alta_release(struct inode *inode, struct file *f)
{
	struct alta_file *af = f->private_data;

	if (af->buf)
		alta_buf_put(af->buf);
	if (af->npu_claim) {
		mutex_lock(&alta_stats_lock);
		npu_claims--;
		mutex_unlock(&alta_stats_lock);
	}
	kfree(af);
	return 0;
}

static long alta_ioc_alloc(struct alta_file *af, void __user *arg)
{
	struct alta_sram_alloc a;
	struct alta_buf *buf;
	size_t size;

	if (copy_from_user(&a, arg, sizeof(a)))
		return -EFAULT;
	if (a.flags & ~ALTA_SRAM_CACHED || a.pad || !a.size || a.size > ALTA_SRAM_SIZE)
		return -EINVAL;
	if ((a.flags & ALTA_SRAM_CACHED) && !READ_ONCE(allow_cached))
		return -EPERM;
	size = PAGE_ALIGN(a.size);
	if (af->buf || af->npu_claim)
		return -EBUSY;
	buf = kzalloc(sizeof(*buf), GFP_KERNEL);
	if (!buf)
		return -ENOMEM;
	mutex_lock(&alta_stats_lock);
	if (npu_claims) {	/* an NPU program holds the whole SRAM */
		mutex_unlock(&alta_stats_lock);
		kfree(buf);
		return -EBUSY;
	}
	buf->phys = gen_pool_alloc(alta_pool, size);
	if (!buf->phys) {
		mutex_unlock(&alta_stats_lock);
		kfree(buf);
		return -ENOSPC;
	}
	pool_used_kib += size >> 10;
	pool_allocs++;
	mutex_unlock(&alta_stats_lock);
	kref_init(&buf->ref);
	buf->size = size;
	buf->flags = a.flags;
	a.size = size;
	a.offset = buf->phys - ALTA_SRAM_PHYS;
	if (copy_to_user(arg, &a, sizeof(a))) {
		alta_buf_put(buf);
		return -EFAULT;
	}
	af->buf = buf;
	return 0;
}

static long alta_ioc_export(struct alta_file *af, void __user *arg)
{
	DEFINE_DMA_BUF_EXPORT_INFO(exp);
	struct alta_sram_export e;
	struct dma_buf *db;
	int fd;

	if (copy_from_user(&e, arg, sizeof(e)))
		return -EFAULT;
	if (e.flags & ~(O_RDWR | O_CLOEXEC))
		return -EINVAL;
	if (!af->buf)
		return -ENOENT;
	exp.ops = &alta_dmabuf_ops;
	exp.size = af->buf->size;
	exp.flags = O_RDWR;
	exp.priv = af->buf;
	kref_get(&af->buf->ref);
	db = dma_buf_export(&exp);
	if (IS_ERR(db)) {
		alta_buf_put(af->buf);
		return PTR_ERR(db);
	}
	fd = dma_buf_fd(db, e.flags & O_CLOEXEC);
	if (fd < 0) {
		dma_buf_put(db);	/* -> release -> drops our reference */
		return fd;
	}
	e.fd = fd;
	if (copy_to_user(arg, &e, sizeof(e)))
		return -EFAULT;	/* the fd stays open in the caller; closing it frees the reference */
	return 0;
}

static long alta_ioc_npu_claim(struct alta_file *af)
{
	long ret = 0;

	if (af->buf || af->npu_claim)
		return -EBUSY;
	mutex_lock(&alta_stats_lock);
	if (pool_allocs)
		ret = -EBUSY;	/* the pool is in use: the NPU program keeps to its npu_kib share */
	else
		npu_claims++;
	mutex_unlock(&alta_stats_lock);
	if (!ret)
		af->npu_claim = true;
	return ret;
}

static long alta_ioc_info(struct alta_file *af, void __user *arg)
{
	struct alta_sram_info in = {
		.phys = ALTA_SRAM_PHYS,
		.sram_size = ALTA_SRAM_SIZE,
		.pool_offset = (u64)npu_kib << 10,
		.pool_size = ALTA_SRAM_SIZE - ((u64)npu_kib << 10),
		.pool_free = gen_pool_avail(alta_pool),
	};

	if (af->buf) {
		in.alloc_offset = af->buf->phys - ALTA_SRAM_PHYS;
		in.alloc_size = af->buf->size;
		in.alloc_flags = af->buf->flags;
	}
	return copy_to_user(arg, &in, sizeof(in)) ? -EFAULT : 0;
}

static long alta_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct alta_file *af = f->private_data;
	long ret;

	mutex_lock(&af->lock);
	switch (cmd) {
	case ALTA_SRAM_IOC_ALLOC:
		ret = alta_ioc_alloc(af, (void __user *)arg);
		break;
	case ALTA_SRAM_IOC_EXPORT:
		ret = alta_ioc_export(af, (void __user *)arg);
		break;
	case ALTA_SRAM_IOC_INFO:
		ret = alta_ioc_info(af, (void __user *)arg);
		break;
	case ALTA_SRAM_IOC_NPU_CLAIM:
		ret = alta_ioc_npu_claim(af);
		break;
	default:
		ret = -ENOTTY;
	}
	mutex_unlock(&af->lock);
	return ret;
}

static int alta_mmap(struct file *f, struct vm_area_struct *vma)
{
	struct alta_file *af = f->private_data;
	int ret;

	mutex_lock(&af->lock);
	ret = af->buf ? alta_buf_mmap(af->buf, vma) : -ENOENT;
	mutex_unlock(&af->lock);
	return ret;
}

static const struct file_operations alta_fops = {
	.owner = THIS_MODULE,
	.open = alta_open,
	.release = alta_release,
	.unlocked_ioctl = alta_ioctl,
	.mmap = alta_mmap,
};

static struct miscdevice alta_misc = { .minor = MISC_DYNAMIC_MINOR, .name = "alta-sram", .fops = &alta_fops, .mode = 0600 };

/* ---- research nodes (v1 behaviour, whole SRAM) ---- */
enum alta_type { ALTA_NC, ALTA_DEV, ALTA_WB };

static int alta_research_map(struct vm_area_struct *vma, enum alta_type type)
{
	unsigned long len = vma->vm_end - vma->vm_start;
	unsigned long off = vma->vm_pgoff << PAGE_SHIFT;

	if (vma->vm_pgoff >= (ALTA_SRAM_SIZE >> PAGE_SHIFT) || len > ALTA_SRAM_SIZE - off)
		return -EINVAL;
	if (type == ALTA_NC)
		vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
	else if (type == ALTA_DEV)
		vma->vm_page_prot = pgprot_device(vma->vm_page_prot);
	else if (!READ_ONCE(allow_cached))
		return -EPERM;
	return remap_pfn_range(vma, vma->vm_start, (ALTA_SRAM_PHYS + off) >> PAGE_SHIFT, len, vma->vm_page_prot);
}
static int alta_mmap_nc(struct file *f, struct vm_area_struct *v) { return alta_research_map(v, ALTA_NC); }
static int alta_mmap_dev(struct file *f, struct vm_area_struct *v) { return alta_research_map(v, ALTA_DEV); }
static int alta_mmap_wb(struct file *f, struct vm_area_struct *v) { return alta_research_map(v, ALTA_WB); }
static const struct file_operations alta_fops_nc = { .owner = THIS_MODULE, .mmap = alta_mmap_nc };
static const struct file_operations alta_fops_dev = { .owner = THIS_MODULE, .mmap = alta_mmap_dev };
static const struct file_operations alta_fops_wb = { .owner = THIS_MODULE, .mmap = alta_mmap_wb };
static struct miscdevice alta_research_misc[] = {
	{ .minor = MISC_DYNAMIC_MINOR, .name = "alta-sram-nc", .fops = &alta_fops_nc, .mode = 0600 },
	{ .minor = MISC_DYNAMIC_MINOR, .name = "alta-sram-dev", .fops = &alta_fops_dev, .mode = 0600 },
	{ .minor = MISC_DYNAMIC_MINOR, .name = "alta-sram-wb", .fops = &alta_fops_wb, .mode = 0600 },
};
static int alta_research_n;

static int __init alta_sram_init(void)
{
	int ret, i;

	if (!of_machine_is_compatible("amlogic,a311d"))
		return -ENODEV;
	if (npu_kib % 4 || npu_kib >= ALTA_SRAM_SIZE >> 10)
		return -EINVAL;
	if (!request_mem_region(ALTA_SRAM_PHYS, ALTA_SRAM_SIZE, "alta-axi-sram"))
		return -EBUSY;
	alta_pool = gen_pool_create(PAGE_SHIFT, -1);
	ret = -ENOMEM;
	if (!alta_pool)
		goto err_region;
	ret = gen_pool_add(alta_pool, ALTA_SRAM_PHYS + ((unsigned long)npu_kib << 10),
			   ALTA_SRAM_SIZE - ((size_t)npu_kib << 10), -1);
	if (ret)
		goto err_pool;
	ret = misc_register(&alta_misc);
	if (ret)
		goto err_pool;
	if (research) {
		for (i = 0; i < ARRAY_SIZE(alta_research_misc); i++) {
			ret = misc_register(&alta_research_misc[i]);
			if (ret)
				goto err_research;
			alta_research_n++;
		}
	}
	pr_info("alta_sram: v3 pool %u KiB above an NPU share of %u KiB; cached %s; research nodes %s\n",
		(ALTA_SRAM_SIZE >> 10) - npu_kib, npu_kib, allow_cached ? "allowed" : "refused", research ? "on" : "off");
	return 0;

err_research:
	while (--alta_research_n >= 0)
		misc_deregister(&alta_research_misc[alta_research_n]);
	misc_deregister(&alta_misc);
err_pool:
	gen_pool_destroy(alta_pool);
err_region:
	release_mem_region(ALTA_SRAM_PHYS, ALTA_SRAM_SIZE);
	return ret;
}

static void __exit alta_sram_exit(void)
{
	while (--alta_research_n >= 0)
		misc_deregister(&alta_research_misc[alta_research_n]);
	misc_deregister(&alta_misc);
	/* Nothing can still be allocated here: an open file pins the module (fops owner), a mapping keeps its file
	 * (vm_file) open, and a dma-buf pins the module (export owner). gen_pool_destroy BUGs on live allocations. */
	gen_pool_destroy(alta_pool);
	release_mem_region(ALTA_SRAM_PHYS, ALTA_SRAM_SIZE);
}

module_init(alta_sram_init);
module_exit(alta_sram_exit);
MODULE_DESCRIPTION("alta: A311D AXI SRAM allocator + dma-buf exporter + NPU claim (research)");
MODULE_LICENSE("GPL");
MODULE_IMPORT_NS(DMA_BUF);
