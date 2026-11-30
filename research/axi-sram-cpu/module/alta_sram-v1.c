// SPDX-License-Identifier: GPL-2.0
/*
 * alta_sram - map the A311D's 1 MiB AXI SRAM (physical 0xff000000) into user space with a chosen memory type.
 *
 * Research module for root step 291 (loaded for a benchmark, unloaded after it). Not for permanent use yet:
 * nothing stops an NPU job (ETNA_ML_AXI_SRAM) from overwriting what the CPU keeps in the SRAM.
 *
 * Why: root step 290 (2026-11-29) showed the CPU can read and write all 1 MiB, and that even through /dev/mem's
 * Device-nGnRnE mapping a CPU load costs ~52-54 ns (DDR 138-145 ns), and 64-93 ns while 3 threads saturate DDR
 * (DDR 456-638 ns). /dev/mem can't give a non-RAM address any other memory type on arm64, so this module does.
 *
 * Devices (root only, mode 0600; mmap offset + length must stay inside the 1 MiB):
 *   /dev/alta-sram-nc   Normal non-cacheable (pgprot_writecombine): stores can merge, no cache
 *   /dev/alta-sram-dev  Device-nGnRE (pgprot_device), to compare with /dev/mem's nGnRnE
 *   /dev/alta-sram-wb   Normal write-back cacheable, refused unless allow_cached=1 (module parameter, default 0):
 *                       cache line fills / evictions send burst types the /dev/mem test never sent. Users must
 *                       clean + invalidate (DC CIVAC) the range before unmapping, or dirty lines could be written
 *                       back later, in the middle of an NPU job that uses the SRAM.
 *
 * Messages: one line at load, without the address (so the step's kernel-log check stays meaningful).
 */
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/ioport.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/of.h>
#include <linux/sizes.h>

#define ALTA_SRAM_PHYS 0xff000000UL
#define ALTA_SRAM_SIZE SZ_1M

static bool allow_cached;
module_param(allow_cached, bool, 0644);
MODULE_PARM_DESC(allow_cached, "allow the write-back cacheable mapping /dev/alta-sram-wb (default: off)");

enum alta_sram_type { ALTA_NC, ALTA_DEV, ALTA_WB };

static int alta_sram_map(struct vm_area_struct *vma, enum alta_sram_type type)
{
	unsigned long len = vma->vm_end - vma->vm_start;
	unsigned long off = vma->vm_pgoff << PAGE_SHIFT;

	if (vma->vm_pgoff >= (ALTA_SRAM_SIZE >> PAGE_SHIFT) || off >= ALTA_SRAM_SIZE ||
	    len > ALTA_SRAM_SIZE - off)
		return -EINVAL;
	switch (type) {
	case ALTA_NC:
		vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
		break;
	case ALTA_DEV:
		vma->vm_page_prot = pgprot_device(vma->vm_page_prot);
		break;
	case ALTA_WB:
		if (!READ_ONCE(allow_cached))
			return -EPERM;
		break;	/* keep the default user protection: Normal write-back */
	}
	/* remap_pfn_range sets VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP */
	return remap_pfn_range(vma, vma->vm_start, (ALTA_SRAM_PHYS + off) >> PAGE_SHIFT, len, vma->vm_page_prot);
}

static int alta_sram_mmap_nc(struct file *f, struct vm_area_struct *vma) { return alta_sram_map(vma, ALTA_NC); }
static int alta_sram_mmap_dev(struct file *f, struct vm_area_struct *vma) { return alta_sram_map(vma, ALTA_DEV); }
static int alta_sram_mmap_wb(struct file *f, struct vm_area_struct *vma) { return alta_sram_map(vma, ALTA_WB); }

static const struct file_operations alta_sram_fops_nc = { .owner = THIS_MODULE, .mmap = alta_sram_mmap_nc };
static const struct file_operations alta_sram_fops_dev = { .owner = THIS_MODULE, .mmap = alta_sram_mmap_dev };
static const struct file_operations alta_sram_fops_wb = { .owner = THIS_MODULE, .mmap = alta_sram_mmap_wb };

static struct miscdevice alta_sram_misc[] = {
	{ .minor = MISC_DYNAMIC_MINOR, .name = "alta-sram-nc", .fops = &alta_sram_fops_nc, .mode = 0600 },
	{ .minor = MISC_DYNAMIC_MINOR, .name = "alta-sram-dev", .fops = &alta_sram_fops_dev, .mode = 0600 },
	{ .minor = MISC_DYNAMIC_MINOR, .name = "alta-sram-wb", .fops = &alta_sram_fops_wb, .mode = 0600 },
};

static struct resource *alta_sram_res;

static int __init alta_sram_init(void)
{
	int i, ret;

	if (!of_machine_is_compatible("amlogic,a311d"))
		return -ENODEV;
	alta_sram_res = request_mem_region(ALTA_SRAM_PHYS, ALTA_SRAM_SIZE, "alta-axi-sram");
	if (!alta_sram_res)
		return -EBUSY;
	for (i = 0; i < ARRAY_SIZE(alta_sram_misc); i++) {
		ret = misc_register(&alta_sram_misc[i]);
		if (ret) {
			while (--i >= 0)
				misc_deregister(&alta_sram_misc[i]);
			release_mem_region(ALTA_SRAM_PHYS, ALTA_SRAM_SIZE);
			return ret;
		}
	}
	pr_info("alta_sram: AXI SRAM devices nc, dev, wb (wb %s)\n", allow_cached ? "allowed" : "refused until allow_cached=1");
	return 0;
}

static void __exit alta_sram_exit(void)
{
	int i;

	for (i = ARRAY_SIZE(alta_sram_misc) - 1; i >= 0; i--)
		misc_deregister(&alta_sram_misc[i]);
	release_mem_region(ALTA_SRAM_PHYS, ALTA_SRAM_SIZE);
}

module_init(alta_sram_init);
module_exit(alta_sram_exit);
MODULE_DESCRIPTION("alta: user-space mappings of the A311D AXI SRAM (research)");
MODULE_LICENSE("GPL");
