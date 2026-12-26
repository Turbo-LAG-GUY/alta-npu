/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef _LINUX_ALTA_FILECACHE_H
#define _LINUX_ALTA_FILECACHE_H
#include <linux/jump_label.h>
struct address_space;
struct folio;
struct iov_iter;
DECLARE_STATIC_KEY_FALSE(alta_filecache_active);
size_t alta_buffered_read(struct address_space *mapping, struct folio *folio, size_t off, size_t bytes,
			  struct iov_iter *iter);
void __alta_filecache_changed(struct folio *folio);

/*
 * The page cache calls this whenever the bytes behind a folio's pages may stop matching an SRAM copy: the folio goes
 * from clean to dirty, is partly zeroed by truncate, or enters or leaves the page cache (removal, reuse, migration).
 * Lockless, any context.
 */
static inline void alta_filecache_changed(struct folio *folio)
{
	if (static_branch_unlikely(&alta_filecache_active))
		__alta_filecache_changed(folio);
}
#endif
