// SPDX-License-Identifier: GPL-2.0
/*
 * alta_sram v4 - the A311D's 1 MiB AXI SRAM (physical 0xff000000) shared between NPU programs, the CPU and the Mali
 * GPU, split automatically (research).
 *
 * Measured (root steps 290-295, 2026-11-29/30): the CPU reaches all 1 MiB (cached miss ~59 ns vs DDR 133-159 ns; 92-103
 * vs 398-884 ns under DDR load); the Mali reaches it through a dma-buf; NPU programs keep to what they are given.
 *
 * The split (v4, automatic). The SRAM is 256 granules of 4 KiB:
 *  - CPU/GPU allocations (ALLOC) are placed from the TOP down, never below npu_kib (the NPU's floor, which nothing
 *    else ever uses) and never inside an NPU reservation.
 *  - NPU programs reserve from the BOTTOM up (ALTA_SRAM_IOC_NPU_RESERVE): a reservation of "want" bytes is granted
 *    min(want, start of the lowest CPU/GPU allocation), which is never less than npu_kib. A program asks for the whole
 *    SRAM, plans its tensors into what it got, then trims the reservation to what the plan uses, so the rest goes
 *    back to the CPU/GPU side. NPU programs share the reserved region (each invoke is one submit, and submits run one
 *    at a time), so the NPU side's extent is the largest reservation alive (npu_reserved_kib).
 *  - A reservation lives until its file is closed or it is changed (want = 0 drops it).
 *  So nobody sets a split: the NPU gets everything nobody else holds, the CPU/GPU get everything above what the
 *  NPU's live programs actually use, and the boundary follows the programs as they come and go.
 *  - v3's NPU_CLAIM still works (a reservation of all 1 MiB, granted only while no CPU/GPU allocation exists), so
 *    the claim-only Teflon builds keep working: claim, else stay below npu_kib.
 *
 * Per process: every allocation and reservation records the process (tgid + name) that made it, listed in
 * /sys/class/misc/alta-sram/clients. proc_max_kib (0 = no limit) caps the CPU/GPU KiB one process may hold (EDQUOT).
 *
 * Allocations: one per open file. mmap maps it write-combine, or cached for ALTA_SRAM_CACHED (refused unless
 * allow_cached=1); freeing a cached one cleans + invalidates its lines first (DC CIVAC via a temporary cacheable
 * mapping), so no late write-back lands on someone else's data. EXPORT returns a dma-buf (one sg entry,
 * dma_map_resource(), no struct pages; the Mali has no IOMMU here). Every mapping and dma-buf holds a reference, so
 * the space returns only when the file, all mappings and all dma-bufs are gone.
 * Research nodes /dev/alta-sram-nc|dev|wb (whole 1 MiB, as in v1) only with research=1; they ignore the split.
 *
 * Teflon builds older than 2026-11-30 (and etnaviv patch 0005 itself) know nothing of this: with one of them and
 * ETNA_ML_AXI_SRAM set, an NPU job can overwrite CPU/GPU allocations. npu-run warns when that may have happened.
 */
#include <linux/bitmap.h>
#include <linux/device.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/ioport.h>
#include <linux/kref.h>
#include <linux/list.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/sched.h>
#include <linux/scatterlist.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include "alta_sram_uapi.h"

#define ALTA_SRAM_PHYS 0xff000000UL
#define ALTA_SRAM_SIZE SZ_1M
#define ALTA_G SZ_4K
#define ALTA_NG (ALTA_SRAM_SIZE / ALTA_G)

static bool allow_cached;
module_param(allow_cached, bool, 0644);
MODULE_PARM_DESC(allow_cached, "allow cached mappings (ALTA_SRAM_CACHED, /dev/alta-sram-wb) (default: off)");
static uint npu_kib = 512;
module_param(npu_kib, uint, 0444);
MODULE_PARM_DESC(npu_kib, "KiB at the bottom only NPU programs use: their floor (default 512; multiple of 4, < 1024)");
static uint proc_max_kib;
module_param(proc_max_kib, uint, 0644);
MODULE_PARM_DESC(proc_max_kib, "most CPU/GPU KiB one process may hold (0 = no limit)");
static bool research;
module_param(research, bool, 0444);
MODULE_PARM_DESC(research, "also create the whole-SRAM research nodes /dev/alta-sram-nc|dev|wb (default: off)");
static uint pool_used_kib;
module_param(pool_used_kib, uint, 0444);
MODULE_PARM_DESC(pool_used_kib, "CPU/GPU KiB in use now (read only)");
static uint pool_allocs;
module_param(pool_allocs, uint, 0444);
MODULE_PARM_DESC(pool_allocs, "CPU/GPU allocations alive now (read only)");
static uint npu_claims;
module_param(npu_claims, uint, 0444);
MODULE_PARM_DESC(npu_claims, "NPU programs holding a v3 claim on the whole SRAM now (read only)");
static uint npu_reserved_kib;
module_param(npu_reserved_kib, uint, 0444);
MODULE_PARM_DESC(npu_reserved_kib, "the NPU side's extent now: the largest live reservation or claim, KiB (read only)");
static uint npu_reservations;
module_param(npu_reservations, uint, 0444);
MODULE_PARM_DESC(npu_reservations, "live NPU reservations and claims (read only)");

static DECLARE_BITMAP(alta_map, ALTA_NG);	/* CPU/GPU granules in use */
static LIST_HEAD(alta_files);			/* open files of /dev/alta-sram */
static LIST_HEAD(alta_bufs);			/* live CPU/GPU allocations */
static DEFINE_MUTEX(alta_lock);			/* all of the above + the counters */

struct alta_buf {
	struct kref ref;
	struct list_head link;
	unsigned long phys;
	size_t size;
	u32 flags;
	pid_t tgid;
	char comm[TASK_COMM_LEN];
};

struct alta_file {
	struct mutex lock;
	struct list_head link;
	struct alta_buf *buf;
	u64 npu_res;		/* bytes reserved from the bottom (claim: the whole SRAM) */
	bool npu_claim;
	pid_t tgid;
	char comm[TASK_COMM_LEN];
};

/* Under alta_lock: recompute the NPU side's extent after a reservation changed. */
static void alta_npu_update(void)
{
	struct alta_file *af;
	u64 top = 0;
	uint n = 0;

	list_for_each_entry(af, &alta_files, link) {
		if (af->npu_res) {
			top = max(top, af->npu_res);
			n++;
		}
	}
	npu_reserved_kib = top >> 10;
	npu_reservations = n;
}

/* Under alta_lock: the highest start s >= floor_g with granules [s, s + n) free, or -1. */
static long alta_fit_top(unsigned long n, unsigned long floor_g)
{
	long s;

	for (s = (long)ALTA_NG - (long)n; s >= (long)floor_g; s--) {
		unsigned long b = find_next_bit(alta_map, s + n, s);

		if (b >= s + n)
			return s;
		s = (long)b - (long)n + 1;	/* the loop's s-- then ends the next try just below the used granule */
	}
	return -1;
}

static unsigned long alta_lowest_used(void) { return find_first_bit(alta_map, ALTA_NG) * ALTA_G; }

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
	mutex_lock(&alta_lock);
	bitmap_clear(alta_map, (buf->phys - ALTA_SRAM_PHYS) / ALTA_G, buf->size / ALTA_G);
	list_del(&buf->link);
	pool_used_kib -= buf->size >> 10;
	pool_allocs--;
	mutex_unlock(&alta_lock);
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
	af->tgid = task_tgid_nr(current);
	get_task_comm(af->comm, current);
	mutex_lock(&alta_lock);
	list_add_tail(&af->link, &alta_files);
	mutex_unlock(&alta_lock);
	f->private_data = af;
	return 0;
}

static int alta_release(struct inode *inode, struct file *f)
{
	struct alta_file *af = f->private_data;

	if (af->buf)
		alta_buf_put(af->buf);
	mutex_lock(&alta_lock);
	list_del(&af->link);
	if (af->npu_claim)
		npu_claims--;
	if (af->npu_res)
		alta_npu_update();
	mutex_unlock(&alta_lock);
	kfree(af);
	return 0;
}

/* Under alta_lock: CPU/GPU bytes held by process tgid (allocations outlive their file through mappings/dma-bufs). */
static u64 alta_proc_bytes(pid_t tgid)
{
	struct alta_buf *b;
	u64 sum = 0;

	list_for_each_entry(b, &alta_bufs, link)
		if (b->tgid == tgid)
			sum += b->size;
	return sum;
}

static long alta_ioc_alloc(struct alta_file *af, void __user *arg)
{
	unsigned long floor_g, n;
	struct alta_sram_alloc a;
	struct alta_buf *buf;
	long s;
	uint limit;

	if (copy_from_user(&a, arg, sizeof(a)))
		return -EFAULT;
	if (a.flags & ~ALTA_SRAM_CACHED || a.pad || !a.size || a.size > ALTA_SRAM_SIZE)
		return -EINVAL;
	if ((a.flags & ALTA_SRAM_CACHED) && !READ_ONCE(allow_cached))
		return -EPERM;
	if (af->buf || af->npu_claim || af->npu_res)
		return -EBUSY;
	n = PAGE_ALIGN(a.size) / ALTA_G;
	buf = kzalloc(sizeof(*buf), GFP_KERNEL);
	if (!buf)
		return -ENOMEM;
	kref_init(&buf->ref);
	buf->size = n * ALTA_G;
	buf->flags = a.flags;
	buf->tgid = task_tgid_nr(current);	/* charged to whoever allocates, even through a passed-on fd */
	get_task_comm(buf->comm, current);

	mutex_lock(&alta_lock);
	limit = READ_ONCE(proc_max_kib);
	if (limit && alta_proc_bytes(buf->tgid) + buf->size > (u64)limit << 10) {
		mutex_unlock(&alta_lock);
		kfree(buf);
		return -EDQUOT;
	}
	floor_g = max_t(unsigned long, npu_kib, npu_reserved_kib) * SZ_1K / ALTA_G;
	s = alta_fit_top(n, floor_g);
	if (s < 0) {
		/* would it fit if the NPU programs' reservations were gone? then they hold it (EBUSY), else it's full */
		long ret = alta_fit_top(n, npu_kib * SZ_1K / ALTA_G) >= 0 ? -EBUSY : -ENOSPC;

		mutex_unlock(&alta_lock);
		kfree(buf);
		return ret;
	}
	bitmap_set(alta_map, s, n);
	buf->phys = ALTA_SRAM_PHYS + s * ALTA_G;
	list_add_tail(&buf->link, &alta_bufs);
	pool_used_kib += buf->size >> 10;
	pool_allocs++;
	mutex_unlock(&alta_lock);

	a.size = buf->size;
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

/* v3 compatibility: the whole SRAM, only while no CPU/GPU allocation exists. */
static long alta_ioc_npu_claim(struct alta_file *af)
{
	long ret = 0;

	if (af->buf || af->npu_claim || af->npu_res)
		return -EBUSY;
	mutex_lock(&alta_lock);
	if (!bitmap_empty(alta_map, ALTA_NG)) {
		ret = -EBUSY;	/* the CPU/GPU side holds some: the NPU program keeps to npu_kib */
	} else {
		npu_claims++;
		af->npu_claim = true;
		af->npu_res = ALTA_SRAM_SIZE;
		alta_npu_update();
	}
	mutex_unlock(&alta_lock);
	return ret;
}

static long alta_ioc_npu_reserve(struct alta_file *af, void __user *arg)
{
	struct alta_sram_npu_reserve r;
	u64 want, avail;

	if (copy_from_user(&r, arg, sizeof(r)))
		return -EFAULT;
	if (af->buf || af->npu_claim)
		return -EBUSY;
	want = min_t(u64, r.want, ALTA_SRAM_SIZE);
	want = ALIGN(want, ALTA_G);
	mutex_lock(&alta_lock);
	avail = alta_lowest_used();	/* never below npu_kib: ALLOC stays above it */
	af->npu_res = min(want, avail);
	alta_npu_update();
	r.granted = af->npu_res;
	r.floor = (u64)npu_kib << 10;
	r.avail = avail;
	mutex_unlock(&alta_lock);
	return copy_to_user(arg, &r, sizeof(r)) ? -EFAULT : 0;
}

static long alta_ioc_info(struct alta_file *af, void __user *arg)
{
	struct alta_sram_info in = {
		.phys = ALTA_SRAM_PHYS,
		.sram_size = ALTA_SRAM_SIZE,
		.pool_offset = (u64)npu_kib << 10,
		.pool_size = ALTA_SRAM_SIZE - ((u64)npu_kib << 10),
	};
	unsigned long g, floor_g;

	mutex_lock(&alta_lock);
	floor_g = max_t(unsigned long, npu_kib, npu_reserved_kib) * SZ_1K / ALTA_G;
	for (g = floor_g; g < ALTA_NG; g++)
		if (!test_bit(g, alta_map))
			in.pool_free += ALTA_G;
	mutex_unlock(&alta_lock);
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
	case ALTA_SRAM_IOC_NPU_RESERVE:
		ret = alta_ioc_npu_reserve(af, (void __user *)arg);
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

/* /sys/class/misc/alta-sram/clients: who holds what, one line each. */
static ssize_t clients_show(struct device *dev, struct device_attribute *attr, char *out)
{
	struct alta_file *af;
	struct alta_buf *b;
	unsigned long g, free_g = 0;
	unsigned int more = 0;
	int len;

	mutex_lock(&alta_lock);
	for (g = max_t(unsigned long, npu_kib, npu_reserved_kib) * SZ_1K / ALTA_G; g < ALTA_NG; g++)
		free_g += !test_bit(g, alta_map);
	len = sysfs_emit(out, "# npu_floor_kib=%u npu_reserved_kib=%u pool_used_kib=%u pool_free_kib=%lu proc_max_kib=%u\n"
			 "# kind pid comm offset_kib size_kib flags\n", npu_kib, npu_reserved_kib, pool_used_kib,
			 free_g * (ALTA_G >> 10), proc_max_kib);
	/* one sysfs page: stop with a marker well before it is full (sysfs_emit_at WARNs past PAGE_SIZE) */
	list_for_each_entry(af, &alta_files, link) {
		if (!af->npu_res)
			continue;
		if (len > PAGE_SIZE - 96) {
			more++;
			continue;
		}
		len += sysfs_emit_at(out, len, "npu %d %s 0 %llu %s\n", af->tgid, af->comm, af->npu_res >> 10,
				     af->npu_claim ? "claim" : "reserve");
	}
	list_for_each_entry(b, &alta_bufs, link) {
		if (len > PAGE_SIZE - 96) {
			more++;
			continue;
		}
		len += sysfs_emit_at(out, len, "pool %d %s %lu %zu %s\n", b->tgid, b->comm,
				     (b->phys - ALTA_SRAM_PHYS) >> 10, b->size >> 10,
				     b->flags & ALTA_SRAM_CACHED ? "cached" : "wc");
	}
	if (more)
		len += sysfs_emit_at(out, len, "# %u more not shown\n", more);
	mutex_unlock(&alta_lock);
	return len;
}
static DEVICE_ATTR_RO(clients);
static struct attribute *alta_attrs[] = { &dev_attr_clients.attr, NULL };
ATTRIBUTE_GROUPS(alta);

static struct miscdevice alta_misc = {
	.minor = MISC_DYNAMIC_MINOR, .name = "alta-sram", .fops = &alta_fops, .mode = 0600, .groups = alta_groups,
};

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
	ret = misc_register(&alta_misc);
	if (ret)
		goto err_region;
	if (research) {
		for (i = 0; i < ARRAY_SIZE(alta_research_misc); i++) {
			ret = misc_register(&alta_research_misc[i]);
			if (ret)
				goto err_research;
			alta_research_n++;
		}
	}
	pr_info("alta_sram: v4 automatic split: NPU floor %u KiB, NPU programs reserve from the bottom, CPU/GPU allocate "
		"from the top; cached %s; research nodes %s\n", npu_kib, allow_cached ? "allowed" : "refused",
		research ? "on" : "off");
	return 0;

err_research:
	while (--alta_research_n >= 0)
		misc_deregister(&alta_research_misc[alta_research_n]);
	misc_deregister(&alta_misc);
err_region:
	release_mem_region(ALTA_SRAM_PHYS, ALTA_SRAM_SIZE);
	return ret;
}

static void __exit alta_sram_exit(void)
{
	while (--alta_research_n >= 0)
		misc_deregister(&alta_research_misc[alta_research_n]);
	/* Nothing can still be allocated here: an open file pins the module (fops owner), a mapping keeps its file
	 * (vm_file) open, and a dma-buf pins the module (export owner). */
	misc_deregister(&alta_misc);
	release_mem_region(ALTA_SRAM_PHYS, ALTA_SRAM_SIZE);
}

module_init(alta_sram_init);
module_exit(alta_sram_exit);
MODULE_DESCRIPTION("alta: A311D AXI SRAM, split automatically between NPU programs and CPU/GPU allocations (research)");
MODULE_LICENSE("GPL");
MODULE_IMPORT_NS(DMA_BUF);
