// SPDX-License-Identifier: GPL-2.0-only
/*
 * AXI SRAM copies of hot page-cache pages, v2. Compiled inside the v4 allocator, so it shares its bitmap.
 *
 * v1 proved every hit by comparing it with the DRAM page. v2 keeps the copies right by construction instead:
 *  - A copy belongs to a physical page (pfn) that filemap_read() has just looked up, not to an inode and offset.
 *  - Copies are made and used only while the folio is uptodate, clean, unlocked and not under writeback.
 *  - alta_filecache_changed() drops the copy on every clean -> dirty transition (write(), the write fault of a shared
 *    mapping, zeroing by the filesystem), on partial truncation, and when a folio enters or leaves the page cache.
 *  - Only ext4 and btrfs, whose paths were checked for this. Files with a writable shared mapping are skipped.
 *
 * Ordering. Writer: change the page, set PG_dirty (full barrier), clear the tag. Reader: read the flags, then the tag.
 * A reader that sees the folio clean again after a write therefore also sees the tag cleared. Filler: tag = FILLING,
 * full barrier, read the flags, copy, cmpxchg FILLING -> VALID. Either it sees PG_dirty or the writer sees FILLING.
 *
 * The SRAM is mapped cacheable. Fills are cleaned to the SRAM at once, and alta_buf_free() cleans and invalidates a
 * bank (ALTA_SRAM_CACHED) before anyone else can get it. Nothing is read from a bank before a whole page was written.
 *
 * filecache_verify: a CRC32C per 512 bytes catches SRAM contents overwritten by an NPU program that ignores the split.
 * filecache_check: also compare with the DRAM page and count real mismatches (filecache_stale): the proof mode.
 */
#include <linux/alta_filecache.h>
#include <linux/cacheflush.h>
#include <linux/crc32.h>
#include <linux/cred.h>
#include <linux/highmem.h>
#include <linux/magic.h>
#include <linux/pagemap.h>
#include <linux/percpu.h>
#include <linux/uio.h>
#include <linux/workqueue.h>

#define FC_BANKS 32
#define FC_PAGES 4
#define FC_SLOTS (FC_BANKS * FC_PAGES)
#define FC_SECTOR 512
#define FC_SCORE 3		/* touches in different jiffies before a resident page is replaced */

#define FC_FILLING 1ULL
#define FC_VALID 2ULL
#define FC_TAG(pfn, state) ((u64)(pfn) << 2 | (state))

struct fc_slot {
	atomic64_t tag;		/* FC_TAG() or 0; cleared without locks by alta_filecache_changed() */
	unsigned long cand;	/* pfn asking for the slot, with its score and last jiffy: hints, races are harmless */
	unsigned long cand_at;
	unsigned int score;
	u32 crc[PAGE_SIZE / FC_SECTOR];
};

struct fc_bank {
	rwlock_t lock;		/* read: copy out; write: fill, or take mem away. Process context only */
	void *mem;		/* cacheable mapping, NULL without SRAM */
	struct alta_buf *buf;	/* fc_lock */
	unsigned long last;
	bool wanted;
	struct fc_slot slot[FC_PAGES];
};
static struct fc_bank fc_banks[FC_BANKS] = {
	[0 ... FC_BANKS - 1] = { .lock = __RW_LOCK_UNLOCKED(fc_banks.lock) },
};

static DEFINE_MUTEX(fc_lock);	/* giving SRAM to banks and taking it back; outside alta_lock and bank->lock */
DEFINE_STATIC_KEY_FALSE(alta_filecache_active);

static bool filecache_enabled;
module_param(filecache_enabled, bool, 0644);
MODULE_PARM_DESC(filecache_enabled, "Use idle AXI SRAM for normal buffered file reads");
static unsigned int filecache_uid = 1000;
module_param(filecache_uid, uint, 0444);
MODULE_PARM_DESC(filecache_uid, "Initial-namespace fsuid eligible for buffered file reads");
static bool filecache_verify = true;
module_param(filecache_verify, bool, 0644);
MODULE_PARM_DESC(filecache_verify, "Check each hit's CRC32C (catches NPU programs that overwrite the SRAM)");
static bool filecache_check = true;
module_param(filecache_check, bool, 0644);
MODULE_PARM_DESC(filecache_check, "Proof mode: compare each hit with the DRAM page and count filecache_stale");
static unsigned int filecache_version = 2;
module_param(filecache_version, uint, 0444);

enum { FC_HITS, FC_SUBRANGE, FC_FILLS, FC_SKIPS, FC_DROPS, FC_BADCRC, FC_STALE, FC_NSTATS };
static DEFINE_PER_CPU(unsigned long [FC_NSTATS], fc_stats);
#define fc_count(what) this_cpu_inc(fc_stats[what])

static int fc_stat_get(char *buf, const struct kernel_param *kp)
{
	unsigned long sum = 0;
	int cpu;

	for_each_possible_cpu(cpu)
		sum += READ_ONCE(per_cpu(fc_stats, cpu)[(long)kp->arg]);
	return sysfs_emit(buf, "%lu\n", sum);
}
static const struct kernel_param_ops fc_stat_ops = { .get = fc_stat_get };
module_param_cb(filecache_hits, &fc_stat_ops, (void *)FC_HITS, 0444);
module_param_cb(filecache_subrange_hits, &fc_stat_ops, (void *)FC_SUBRANGE, 0444);
module_param_cb(filecache_fills, &fc_stat_ops, (void *)FC_FILLS, 0444);
module_param_cb(filecache_admission_skips, &fc_stat_ops, (void *)FC_SKIPS, 0444);
module_param_cb(filecache_invalidations, &fc_stat_ops, (void *)FC_DROPS, 0444);
module_param_cb(filecache_bad_crc, &fc_stat_ops, (void *)FC_BADCRC, 0444);
module_param_cb(filecache_stale, &fc_stat_ops, (void *)FC_STALE, 0444);

static struct fc_bank *fc_bank_of(unsigned long pfn) { return &fc_banks[pfn % FC_SLOTS / FC_PAGES]; }
static struct fc_slot *fc_slot_of(unsigned long pfn) { return &fc_bank_of(pfn)->slot[pfn % FC_PAGES]; }

static void fc_drop(struct fc_slot *s, unsigned long pfn, unsigned long nr)
{
	u64 old = atomic64_read(&s->tag);

	while (old && (old >> 2) - pfn < nr) {
		if (atomic64_try_cmpxchg(&s->tag, &old, 0)) {
			fc_count(FC_DROPS);
			return;
		}
	}
}

void __alta_filecache_changed(struct folio *folio)
{
	unsigned long pfn = folio_pfn(folio), nr = folio_nr_pages(folio), i;

	smp_mb();	/* the caller's change (data, PG_dirty) before the tag: pairs with fc_fill() and fc_hit() */
	if (nr < FC_SLOTS) {
		for (i = 0; i < nr; i++)
			fc_drop(fc_slot_of(pfn + i), pfn + i, 1);
	} else {
		for (i = 0; i < FC_SLOTS; i++)
			fc_drop(&fc_banks[i / FC_PAGES].slot[i % FC_PAGES], pfn, nr);
	}
}

/* One snapshot of the flags word: uptodate and none of dirty, writeback (and locked, unless the caller holds it). */
static bool fc_stable(struct folio *folio, bool locked_by_us)
{
	unsigned long bad = BIT(PG_dirty) | BIT(PG_writeback) | (locked_by_us ? 0 : BIT(PG_locked));
	unsigned long flags = READ_ONCE(folio->flags);

	smp_rmb();	/* flags before the tag and the data */
	return (flags & (bad | BIT(PG_uptodate))) == BIT(PG_uptodate);
}

/* Called with fc_lock held. */
static void fc_release(struct fc_bank *b)
{
	struct alta_buf *buf = b->buf;
	void *mem = b->mem;
	int i;

	write_lock(&b->lock);
	b->mem = NULL;
	for (i = 0; i < FC_PAGES; i++)
		atomic64_set(&b->slot[i].tag, 0);
	write_unlock(&b->lock);
	WRITE_ONCE(b->wanted, false);
	b->buf = NULL;
	if (buf) {
		memset(mem, 0, buf->size);
		memunmap(mem);
		alta_buf_put(buf);	/* cleans + invalidates the lines, then frees the space */
	}
}

/* Called with fc_lock held, before granting a foreground allocation/reservation. */
static void fc_yield_below(u64 end)
{
	int i;

	for (i = 0; i < FC_BANKS; i++) {
		struct fc_bank *b = &fc_banks[i];

		if (b->buf && b->buf->phys - ALTA_SRAM_PHYS < end)
			fc_release(b);
	}
}

/* Called with fc_lock held. */
static void fc_acquire(struct fc_bank *b)
{
	struct alta_buf *buf = kzalloc(sizeof(*buf), GFP_KERNEL);
	unsigned long floor;
	void *mem;
	long start;

	if (!buf)
		return;
	mutex_lock(&alta_lock);
	floor = max(npu_kib, npu_reserved_kib) * SZ_1K / ALTA_G;
	start = alta_fit_top(FC_PAGES, floor);
	if (start < 0) {
		mutex_unlock(&alta_lock);
		kfree(buf);
		return;
	}
	kref_init(&buf->ref);
	buf->phys = ALTA_SRAM_PHYS + start * ALTA_G;
	buf->size = FC_PAGES * ALTA_G;
	buf->flags = ALTA_SRAM_CACHED;
	strscpy(buf->comm, "alta-filecache", sizeof(buf->comm));
	bitmap_set(alta_map, start, FC_PAGES);
	list_add_tail(&buf->link, &alta_bufs);
	pool_used_kib += buf->size >> 10;
	pool_allocs++;
	mutex_unlock(&alta_lock);
	mem = memremap(buf->phys, buf->size, MEMREMAP_WB);
	if (!mem) {
		alta_buf_put(buf);
		return;
	}
	b->buf = buf;
	write_lock(&b->lock);
	b->mem = mem;
	write_unlock(&b->lock);
}

static void fc_maintain(struct work_struct *work);
static DECLARE_DELAYED_WORK(fc_work, fc_maintain);
static void fc_maintain(struct work_struct *work)
{
	int i;

	mutex_lock(&fc_lock);
	for (i = 0; i < FC_BANKS; i++) {
		struct fc_bank *b = &fc_banks[i];

		if (!READ_ONCE(b->wanted))
			continue;
		if (!READ_ONCE(filecache_enabled) || time_after_eq(jiffies, READ_ONCE(b->last) + 10 * HZ))
			fc_release(b);
		else if (!b->buf)
			fc_acquire(b);
	}
	mutex_unlock(&fc_lock);
	schedule_delayed_work(&fc_work, HZ);
}

static void fc_touch(struct fc_bank *b)
{
	if (READ_ONCE(b->last) != jiffies)
		WRITE_ONCE(b->last, jiffies);
}

/*
 * Should this page get the slot? It must come back in different jiffies: a page re-read within microseconds is in the
 * CPU caches anyway, and a program streaming a file in small reads touches each page many times at once.
 */
static bool fc_admit(struct fc_bank *b, struct fc_slot *s, unsigned long pfn)
{
	unsigned int score;

	if (READ_ONCE(s->cand) != pfn) {
		WRITE_ONCE(s->cand, pfn);
		WRITE_ONCE(s->cand_at, jiffies);
		WRITE_ONCE(s->score, 0);
		fc_count(FC_SKIPS);
		return false;
	}
	score = READ_ONCE(s->score);
	if (READ_ONCE(s->cand_at) != jiffies) {
		WRITE_ONCE(s->cand_at, jiffies);
		WRITE_ONCE(s->score, ++score);
	}
	if (!score)
		return false;
	fc_touch(b);
	if (!READ_ONCE(b->wanted))
		WRITE_ONCE(b->wanted, true);
	if (!READ_ONCE(b->mem))
		return false;
	if (atomic64_read(&s->tag) && score < FC_SCORE) {
		fc_count(FC_SKIPS);
		return false;
	}
	return true;
}

static void fc_fill(struct fc_bank *b, struct fc_slot *s, struct address_space *mapping, struct folio *folio,
		    unsigned long pfn, size_t page_off)
{
	u64 tag = FC_TAG(pfn, FC_FILLING);
	void *dst, *src;
	int i;

	if (!folio_trylock(folio))	/* keeps out write(), truncate, writeback start, removal and migration */
		return;
	if (folio->mapping != mapping || mapping_writably_mapped(mapping))
		goto unlock_folio;
	if (!write_trylock(&b->lock))
		goto unlock_folio;
	if (!b->mem)
		goto unlock_bank;
	atomic64_set(&s->tag, tag);
	smp_mb();	/* FILLING before the flags: pairs with __alta_filecache_changed() */
	if (!fc_stable(folio, true)) {
		atomic64_set(&s->tag, 0);
		goto unlock_bank;
	}
	dst = b->mem + pfn % FC_PAGES * PAGE_SIZE;
	src = kmap_local_folio(folio, page_off);
	memcpy(dst, src, PAGE_SIZE);
	kunmap_local(src);
	for (i = 0; i < ARRAY_SIZE(s->crc); i++)
		s->crc[i] = __crc32c_le(~0, dst + i * FC_SECTOR, FC_SECTOR);
	dcache_clean_poc((unsigned long)dst, (unsigned long)dst + PAGE_SIZE);
	/* fails if the page changed meanwhile: the tag is 0 then */
	if (atomic64_try_cmpxchg(&s->tag, &tag, FC_TAG(pfn, FC_VALID)))
		fc_count(FC_FILLS);
unlock_bank:
	write_unlock(&b->lock);
unlock_folio:
	folio_unlock(folio);
}

static bool fc_crc_ok(struct fc_slot *s, const void *page, unsigned int start, size_t len)
{
	unsigned int i;

	for (i = start / FC_SECTOR; i <= (start + len - 1) / FC_SECTOR; i++)
		if (__crc32c_le(~0, page + i * FC_SECTOR, FC_SECTOR) != s->crc[i])
			return false;
	return true;
}

/* Copies up to len bytes to the reader. Less (often 0): the caller does the rest from DRAM. */
static size_t fc_hit(struct fc_bank *b, struct fc_slot *s, struct folio *folio, unsigned long pfn, size_t off,
		     size_t len, struct iov_iter *iter)
{
	unsigned int start = offset_in_page(off);
	size_t copied = 0;
	void *page, *live;
	bool same;

	if (!read_trylock(&b->lock))
		return 0;
	/* Under the lock nobody refills the slot or takes the SRAM, so VALID means these bytes until we unlock. */
	if (!fc_stable(folio, false) || atomic64_read(&s->tag) != FC_TAG(pfn, FC_VALID))
		goto out;
	page = b->mem + pfn % FC_PAGES * PAGE_SIZE;
	if (READ_ONCE(filecache_verify) && !fc_crc_ok(s, page, start, len)) {
		fc_drop(s, pfn, 1);
		fc_count(FC_BADCRC);
		pr_warn_ratelimited("alta_sram: file cache: SRAM contents changed under us (an NPU program outside its share?)\n");
		goto out;
	}
	if (READ_ONCE(filecache_check)) {
		live = kmap_local_folio(folio, off);
		same = !memcmp(page + start, live, len);
		kunmap_local(live);
		if (!same) {
			smp_rmb();	/* the data before the second look at flags and tag */
			/* A write that began after the first look is no error: it shows in the flags or the tag. */
			if (fc_stable(folio, false) && atomic64_read(&s->tag) == FC_TAG(pfn, FC_VALID)) {
				fc_count(FC_STALE);
				pr_err_ratelimited("alta_sram: file cache: STALE copy of pfn %lx, please report\n", pfn);
			}
			fc_drop(s, pfn, 1);
			goto out;
		}
	}
	pagefault_disable();	/* we hold a spinning lock: an absent user page ends the copy early instead */
	copied = copy_to_iter(page + start, len, iter);
	pagefault_enable();
	if (copied) {
		fc_count(FC_HITS);
		if (len != PAGE_SIZE)
			fc_count(FC_SUBRANGE);
		fc_touch(b);
		if (READ_ONCE(s->cand))
			WRITE_ONCE(s->cand, 0);	/* the resident page is in use: the candidate starts over */
	}
out:
	read_unlock(&b->lock);
	return copied;
}

size_t alta_buffered_read(struct address_space *mapping, struct folio *folio, size_t off, size_t bytes,
			  struct iov_iter *iter)
{
	unsigned long magic = mapping->host->i_sb->s_magic;
	size_t done = 0;

	if (!READ_ONCE(filecache_enabled) || __kuid_val(current_fsuid()) != filecache_uid ||
	    (current->flags & PF_MEMALLOC) || (magic != EXT4_SUPER_MAGIC && magic != BTRFS_SUPER_MAGIC) ||
	    mapping_writably_mapped(mapping))
		return copy_folio_to_iter(folio, off, bytes, iter);

	while (done < bytes) {
		size_t len = min(bytes - done, PAGE_SIZE - offset_in_page(off));
		unsigned long pfn = folio_pfn(folio) + (off >> PAGE_SHIFT);
		struct fc_bank *b = fc_bank_of(pfn);
		struct fc_slot *s = fc_slot_of(pfn);
		size_t n = 0;

		if (fc_stable(folio, false)) {
			if (atomic64_read(&s->tag) == FC_TAG(pfn, FC_VALID))
				n = fc_hit(b, s, folio, pfn, off, len, iter);
			else if (fc_admit(b, s, pfn))
				fc_fill(b, s, mapping, folio, pfn, off & PAGE_MASK);
		}
		if (n < len)
			n += copy_folio_to_iter(folio, off + n, len - n, iter);
		done += n;
		if (n != len)
			break;
		off += n;
	}
	return done;
}
