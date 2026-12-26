#!/usr/bin/env python3
"""Apply the NPU SRAM isolation change (alta_sram v5 export -> etnaviv import) to the three Teflon trees.
Run once; refuses if a tree is already patched. Backups: research/npu-sram-isolation/mesa-backup/*.orig"""
import sys
ROOT = '/home/jordan/Documents/AI_Projects/'
F = 'src/gallium/drivers/etnaviv/etnaviv_ml.c'

EXPORT_DEFS = '''
/* alta_sram v5 (NPU isolation): EXPORT on a reservation or claim file gives a dma-buf of [0, granted). */
struct alta_sram_export {
   uint32_t flags;
   int32_t fd;
};
#define ALTA_SRAM_IOC_EXPORT _IOWR(0xA5, 0x02, struct alta_sram_export)
'''
RESERVE_DEFS = '''
/* research/axi-sram-cpu/module/alta_sram_uapi.h */
struct alta_sram_npu_reserve {
   uint64_t want, granted, floor, avail;
};
#define ALTA_SRAM_IOC_NPU_RESERVE _IOWR(0xA5, 0x05, struct alta_sram_npu_reserve)
'''
NEW_CREATE = '''/*
 * alta: alta_sram v5 (NPU isolation, ~/alta-npu/research/npu-sram-isolation): the NPU maps only the reservation this
 * subgraph holds. Its file exports [0, granted) as a dma-buf, and the BO is that dma-buf, starting at SRAM offset 0,
 * so the planned tensor offsets stay as they are. The dma-buf keeps the range reserved for as long as the BO lives.
 * A v4 kernel can't export a reservation (ENOENT): then the old whole-SRAM BO (etnaviv axi_sram=1) is the fallback.
 */
static struct etna_bo *
axi_sram_import_reservation(struct etna_screen *screen, int fd, unsigned top)
{
   struct alta_sram_export e = { .flags = O_RDWR | O_CLOEXEC };

   if (fd < 0 || ioctl(fd, ALTA_SRAM_IOC_EXPORT, &e))
      return NULL;
   struct etna_bo *bo = etna_bo_from_dmabuf(screen->dev, e.fd);
   close(e.fd); /* the BO holds the dma-buf now */
   if (bo && etna_bo_size(bo) < top) {
      etna_bo_del(bo);
      bo = NULL;
   }
   return bo;
}

static struct pipe_resource *
create_axi_sram_resource(struct etna_ml_subgraph *subgraph, int fd, unsigned top)
{
   struct etna_screen *screen = subgraph->screen;
   const char *how = "its own reservation (dma-buf)";
   struct etna_bo *bo = axi_sram_import_reservation(screen, fd, top);

   if (!bo) {
      bo = etna_bo_new(screen->dev, AXI_SRAM_SIZE, DRM_ETNA_GEM_CACHE_WC | DRM_ETNA_GEM_ALTA_AXI_SRAM);
      how = "the whole SRAM (legacy etnaviv buffer)";
   }
   if (!bo)
      return NULL;

   unsigned size = etna_bo_size(bo);
   struct pipe_resource *res = pipe_buffer_create(&screen->base, 0, PIPE_USAGE_DEFAULT, size);
   if (!res) {
      etna_bo_del(bo);
      return NULL;
   }
   struct etna_buffer_resource *buffer = etna_buffer_resource(res);
   etna_bo_del(buffer->bo);
   buffer->bo = bo;
   fprintf(stderr, "etnaviv/ml: AXI SRAM: the NPU maps %s, %u KiB\\n", how, size / 1024);

   return res;
}
'''
HOLD = '''
/*
 * alta: before the buffer is made, hold a reservation of exactly [0, top): trim a bigger one, or take one (in the NPU
 * share, [0, floor) is always grantable). A v3 claim already covers the whole SRAM.
 */
static void
axi_sram_hold(struct etna_ml_subgraph *subgraph, unsigned top)
{
   if (subgraph->axi_sram_claim_fd1) {
      if (subgraph->axi_sram_reserved)
         axi_sram_trim_reservation(subgraph, top);
      return;
   }
   struct alta_sram_npu_reserve r = { .want = top };
   int fd = open("/dev/alta-sram", O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return;
   if (ioctl(fd, ALTA_SRAM_IOC_NPU_RESERVE, &r) == 0 && r.granted >= top) {
      subgraph->axi_sram_claim_fd1 = fd + 1;
      subgraph->axi_sram_reserved = true;
   } else {
      close(fd);
   }
}
'''
TOP_LOOP = '''   unsigned top = 0;

   for (unsigned k = 0; k < n; k++)
      if (items[k].offset >= 0)
         top = MAX2(top, items[k].offset + items[k].size);
'''

def old_create(s):
    a = s.index('static struct pipe_resource *\ncreate_axi_sram_resource(struct etna_ml_subgraph *subgraph)\n{')
    b = s.index('\n}\n', a) + 3
    return s[a:b]

def rep(s, old, new):
    if s.count(old) != 1:
        sys.exit(f'anchor found {s.count(old)} times: {old[:80]!r}')
    return s.replace(old, new)

ASSIGN_OLD = '''         struct etna_ml_tensor *tensor = tensors[item_tensor[k]];
         pipe_resource_reference(&tensor->resource, sram);
         tensor->offset = items[k].offset;
         top = MAX2(top, items[k].offset + items[k].size);
      }'''
ASSIGN_NEW = '''         struct etna_ml_tensor *tensor = tensors[item_tensor[k]];
         pipe_resource_reference(&tensor->resource, sram);
         tensor->offset = items[k].offset;
      }'''

def patch_teflon(tree, strips):
    p = ROOT + tree + '/' + F
    s = open(p).read()
    if 'axi_sram_import_reservation' in s:
        sys.exit(f'{tree}: already patched')
    s = rep(s, '#define ALTA_SRAM_IOC_NPU_RESERVE _IOWR(0xA5, 0x05, struct alta_sram_npu_reserve)\n',
            '#define ALTA_SRAM_IOC_NPU_RESERVE _IOWR(0xA5, 0x05, struct alta_sram_npu_reserve)\n' + EXPORT_DEFS)
    s = s.replace(old_create(s), NEW_CREATE + HOLD)
    cap = '   unsigned capacity = n ? axi_sram_capacity(subgraph) : 0;\n' if strips else '   unsigned capacity = axi_sram_capacity(subgraph);\n'
    s = rep(s, cap + '''   bool kept = false;
   unsigned placed = axi_sram_assign(items, n, capacity, max_placed);
   struct pipe_resource *sram = placed ? create_axi_sram_resource(subgraph) : NULL;

   if (sram) {
      unsigned top = 0;

''', cap + '''   bool kept = false;
   unsigned placed = axi_sram_assign(items, n, capacity, max_placed);
''' + TOP_LOOP + '''   if (placed)
      axi_sram_hold(subgraph, top);
   struct pipe_resource *sram =
      placed ? create_axi_sram_resource(subgraph, subgraph->axi_sram_claim_fd1 - 1, top) : NULL;

   if (sram) {
''')
    s = rep(s, ASSIGN_OLD, ASSIGN_NEW)
    if strips:
        a = s.index('      kept = top > subgraph->axi_sram_share;\n      if (axi_sram_floor_only()) {')
        b = s.index('      fprintf(stderr, "etnaviv/ml: AXI SRAM: placed %u of %u', a)
        s = s[:a] + '      /* floor-only: keep the reservation while the graph lives, as before (it reports the footprint) */\n' \
                    '      kept = top > subgraph->axi_sram_share || axi_sram_floor_only();\n' + s[b:]
        s = rep(s, '''      if (kept && !axi_sram_floor_only())
         axi_sram_trim_reservation(subgraph, top);
''', '')
    else:
        s = rep(s, '''      if (kept)
         axi_sram_trim_reservation(subgraph, top);
''', '')
    open(p, 'w').write(s)
    print(f'{tree}: patched')

def patch_llm():
    tree = 'mesa-llm'
    p = ROOT + tree + '/' + F
    s = open(p).read()
    if 'axi_sram_import_reservation' in s:
        sys.exit(f'{tree}: already patched')
    s = rep(s, '#include <unistd.h>\n', '#include <unistd.h>\n#include <fcntl.h>\n#include <sys/ioctl.h>\n')
    s = rep(s, '#define AXI_SRAM_BATCH_WORDS 64\n', '#define AXI_SRAM_BATCH_WORDS 64\n' + RESERVE_DEFS + EXPORT_DEFS)
    s = s.replace(old_create(s), NEW_CREATE)
    s = rep(s, '''   unsigned placed = axi_sram_assign(items, n, capacity, max_placed);
   struct pipe_resource *sram = placed ? create_axi_sram_resource(subgraph) : NULL;

   if (sram) {
      unsigned top = 0;

''', '''   unsigned placed = axi_sram_assign(items, n, capacity, max_placed);
''' + TOP_LOOP + '''   /* alta: reserve exactly [0, top) and let the NPU map only that (see create_axi_sram_resource). The BO's dma-buf
    * keeps the range reserved; the file can go right away. */
   int fd = placed ? open("/dev/alta-sram", O_RDWR | O_CLOEXEC) : -1;
   if (fd >= 0) {
      struct alta_sram_npu_reserve r = { .want = top };
      if (ioctl(fd, ALTA_SRAM_IOC_NPU_RESERVE, &r) || r.granted < top) {
         close(fd);
         fd = -1;
      }
   }
   struct pipe_resource *sram = placed ? create_axi_sram_resource(subgraph, fd, top) : NULL;
   if (fd >= 0)
      close(fd);

   if (sram) {
''')
    s = rep(s, ASSIGN_OLD, ASSIGN_NEW)
    open(p, 'w').write(s)
    print(f'{tree}: patched')

patch_teflon('mesa-axi-sram', strips=False)
patch_teflon('mesa-strips', strips=True)
patch_llm()
