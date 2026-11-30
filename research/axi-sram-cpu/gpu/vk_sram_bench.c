// vk_sram_bench - can the Mali-G52 use the AXI SRAM, and how fast is it there? (research, root step 292)
//
// The SRAM comes from the alta_sram v2 allocator (/dev/alta-sram, write-combine allocation), exported as a dma-buf
// and imported into Vulkan (VK_EXT_external_memory_dma_buf). It's compared with two ordinary host-visible DDR buffers:
// one the same size, one 64 MiB. The Mali's L2 is 128 KiB, so a 512 KiB chase mostly misses it either way.
//
// Checks (each must pass before anything is timed):
//   read   the CPU fills the SRAM with a pattern; the GPU XORs it; must equal the CPU's XOR (a GPU that reads
//          other memory, or zeros, fails)
//   write  the GPU writes a pattern; the CPU reads the SRAM through its own mapping and checks every word
//   chase  the GPU's pointer-chase result after N steps must equal the CPU's simulation
// Timing (no GPU timestamps on panvk v7): CPU wall time from vkQueueSubmit to the fence, minus an empty dispatch,
// median of 3; work sized to ~150 ms. Then the same with --hog CPUS: DDR hog threads on those cores.
//
// Usage: vk_sram_bench [--ddr-only] [--kib N] [--hog 2,3,4] [--spv DIR]
// Run under the NPU guard (no-npu-guard.so + the panvk ICD variables), as in npu-upscale/gpu-speed/run.sh.
// Build: gcc -O2 -Wall -Wextra -pthread -o vk_sram_bench vk_sram_bench.c -lvulkan
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include "../lib/altasram.h"

#define CK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, _r); exit(6); } } while (0)
#define WG 64            /* workgroups of 128 for read/write: 8192 invocations */
#define INV (WG * 128)
#define FENCE_NS 20000000000ULL

static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;
static VkCommandPool cpool;
static VkPipelineLayout playout;
static VkDescriptorSetLayout dslayout;
static VkDescriptorPool dpool;
static VkPipeline p_chase, p_read, p_write;
static VkPhysicalDeviceMemoryProperties mprops;

struct pc { uint32_t steps, n, seed, rounds; };
struct buf { const char *name; VkBuffer b; VkDeviceMemory m; void *cpu; size_t size; VkDescriptorSet ds; };

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static uint32_t pick_type(uint32_t bits, VkMemoryPropertyFlags want) {
	for (uint32_t i = 0; i < mprops.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (mprops.memoryTypes[i].propertyFlags & want) == want) return i;
	for (uint32_t i = 0; i < mprops.memoryTypeCount; i++) if (bits & (1u << i)) return i;
	fprintf(stderr, "no memory type in 0x%x\n", bits);
	exit(6);
}

static VkShaderModule load_spv(const char *dir, const char *name) {
	char path[512];
	snprintf(path, sizeof path, "%s/%s.spv", dir, name);
	FILE *f = fopen(path, "rb");
	if (!f) { perror(path); exit(6); }
	fseek(f, 0, SEEK_END);
	long n = ftell(f);
	rewind(f);
	uint32_t *code = malloc(n);
	if (fread(code, 1, n, f) != (size_t)n) { perror(path); exit(6); }
	fclose(f);
	VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, n, code };
	VkShaderModule m;
	CK(vkCreateShaderModule(dev, &ci, NULL, &m));
	free(code);
	return m;
}

static VkPipeline make_pipe(VkShaderModule m) {
	VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	ci.stage = (VkPipelineShaderStageCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0,
	                                              VK_SHADER_STAGE_COMPUTE_BIT, m, "main", NULL };
	ci.layout = playout;
	VkPipeline p;
	CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &p));
	return p;
}

static void make_host_buf(struct buf *b, const char *name, size_t size) {
	b->name = name;
	b->size = size;
	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL };
	CK(vkCreateBuffer(dev, &bi, NULL, &b->b));
	VkMemoryRequirements r;
	vkGetBufferMemoryRequirements(dev, b->b, &r);
	VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, r.size,
	                            pick_type(r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
	CK(vkAllocateMemory(dev, &ai, NULL, &b->m));
	CK(vkBindBufferMemory(dev, b->b, b->m, 0));
	CK(vkMapMemory(dev, b->m, 0, size, 0, &b->cpu));
}

static void make_import_buf(struct buf *b, const char *name, int dmabuf, size_t size, void *cpu) {
	b->name = name;
	b->size = size;
	b->cpu = cpu;
	VkExternalMemoryBufferCreateInfo eb = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb, 0, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL };
	CK(vkCreateBuffer(dev, &bi, NULL, &b->b));
	VkMemoryRequirements r;
	vkGetBufferMemoryRequirements(dev, b->b, &r);
	PFN_vkGetMemoryFdPropertiesKHR getprops = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");
	VkMemoryFdPropertiesKHR fp = { VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
	CK(getprops(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dmabuf, &fp));
	printf("import: buffer needs %llu bytes (types 0x%x), dma-buf types 0x%x\n", (unsigned long long)r.size, r.memoryTypeBits, fp.memoryTypeBits);
	if (r.size > size) { fprintf(stderr, "buffer needs more than the dma-buf holds\n"); exit(6); }
	int fd = dup(dmabuf);	/* Vulkan owns the fd it imports */
	VkImportMemoryFdInfoKHR imp = { VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd };
	VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, size, pick_type(r.memoryTypeBits & fp.memoryTypeBits, 0) };
	CK(vkAllocateMemory(dev, &ai, NULL, &b->m));
	CK(vkBindBufferMemory(dev, b->b, b->m, 0));
}

static struct buf outb;

static void make_set(struct buf *b) {
	VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dpool, 1, &dslayout };
	CK(vkAllocateDescriptorSets(dev, &ai, &b->ds));
	VkDescriptorBufferInfo bi[2] = { { b->b, 0, VK_WHOLE_SIZE }, { outb.b, 0, VK_WHOLE_SIZE } };
	VkWriteDescriptorSet w[2];
	for (int i = 0; i < 2; i++)
		w[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, b->ds, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[i], NULL };
	vkUpdateDescriptorSets(dev, 2, w, 0, NULL);
}

/* one dispatch, wall time in seconds */
static double run(VkPipeline p, struct buf *b, struct pc pc, uint32_t groups) {
	VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
	VkCommandBuffer cb;
	CK(vkAllocateCommandBuffers(dev, &ai, &cb));
	VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
	CK(vkBeginCommandBuffer(cb, &bi));
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &b->ds, 0, NULL);
	vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
	vkCmdDispatch(cb, groups, 1, 1);
	VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT };
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
	CK(vkEndCommandBuffer(cb));
	VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkFence f;
	CK(vkCreateFence(dev, &fi, NULL, &f));
	VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL };
	double t0 = now();
	CK(vkQueueSubmit(queue, 1, &si, f));
	VkResult r = vkWaitForFences(dev, 1, &f, VK_TRUE, FENCE_NS);
	double t = now() - t0;
	if (r != VK_SUCCESS) { fprintf(stderr, "GPU did not finish within %llu s (VkResult %d): stopping\n", FENCE_NS / 1000000000ULL, r); exit(7); }
	vkDestroyFence(dev, f, NULL);
	vkFreeCommandBuffers(dev, cpool, 1, &cb);
	return t;
}

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median3(VkPipeline p, struct buf *b, struct pc pc, uint32_t g) {
	double t[3];
	for (int i = 0; i < 3; i++) t[i] = run(p, b, pc, g);
	qsort(t, 3, sizeof *t, cmp_d);
	return t[1];
}

/* ---- correctness ---- */
static uint32_t mix(uint32_t i, uint32_t s) { uint32_t x = i * 0x9e3779b1u ^ s; x ^= x >> 15; return x * 0x85ebca6bu; }

static int check_read(struct buf *b) {
	volatile uint32_t *w = b->cpu;
	uint32_t n32 = b->size / 4, x = 0;
	for (uint32_t i = 0; i < n32; i++) { w[i] = mix(i, 0x1234); x ^= mix(i, 0x1234); }
	__asm__ volatile("dsb sy" ::: "memory");
	run(p_read, b, (struct pc){ 0, b->size / 16, 0, 1 }, WG);
	uint32_t g = 0;
	for (int i = 0; i < INV; i++) g ^= ((volatile uint32_t *)outb.cpu)[i];
	printf("  check read  %-12s GPU xor 0x%08x CPU xor 0x%08x %s\n", b->name, g, x, g == x ? "ok" : "MISMATCH");
	return g == x;
}

static int check_write(struct buf *b) {
	const uint32_t seed = 0xA5A5u;
	volatile uint32_t *w = b->cpu;
	for (uint32_t i = 0; i < b->size / 4; i++) w[i] = 0xdeadbeef;
	__asm__ volatile("dsb sy" ::: "memory");
	run(p_write, b, (struct pc){ 0, b->size / 16, seed, 1 }, WG);
	size_t bad = 0;
	for (uint32_t i = 0; i < b->size / 16; i++) {
		uint32_t e[4] = { i ^ seed, i + seed, ~i, seed * 2654435761u + i };
		for (int k = 0; k < 4; k++) bad += w[4 * i + k] != e[k];
	}
	printf("  check write %-12s %zu bad words of %zu\n", b->name, bad, b->size / 4);
	return bad == 0;
}

static uint32_t *chain_next;	/* slot -> next slot, for the CPU simulation */
static void write_chain(struct buf *b) {
	uint32_t slots = b->size / 64;
	uint32_t *ord = malloc(slots * 4);
	uint64_t x = 0x2545f4914f6cdd1dULL;
	for (uint32_t i = 0; i < slots; i++) ord[i] = i;
	for (uint32_t i = slots - 1; i > 0; i--) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; uint32_t j = x % i, t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
	free(chain_next);
	chain_next = malloc(slots * 4);
	volatile uint32_t *w = b->cpu;
	for (uint32_t i = 0; i < slots; i++) { chain_next[ord[i]] = ord[(i + 1) % slots]; w[16 * ord[i]] = 16 * ord[(i + 1) % slots]; }
	__asm__ volatile("dsb sy" ::: "memory");
	free(ord);
}

static int check_chase(struct buf *b, uint32_t steps) {
	write_chain(b);
	run(p_chase, b, (struct pc){ steps, 0, 0, 0 }, 1);
	uint32_t s = 0;
	for (uint32_t i = 0; i < steps; i++) s = chain_next[s];
	uint32_t g = ((volatile uint32_t *)outb.cpu)[0];
	printf("  check chase %-12s GPU %u CPU %u %s\n", b->name, g, 16 * s, g == 16 * s ? "ok" : "MISMATCH");
	return g == 16 * s;
}

/* ---- timing ---- */
static void bench(struct buf *b, const char *load) {
	double base = median3(p_chase, b, (struct pc){ 0, 0, 0, 0 }, 1);
	write_chain(b);
	double t1 = run(p_chase, b, (struct pc){ 20000, 0, 0, 0 }, 1) - base;
	uint32_t steps = t1 > 0 ? (uint32_t)(20000 * 0.15 / t1) : 200000;
	if (steps < 20000) steps = 20000;
	double lat = (median3(p_chase, b, (struct pc){ steps, 0, 0, 0 }, 1) - base) * 1e9 / steps;
	uint32_t n4 = b->size / 16;
	double r1 = run(p_read, b, (struct pc){ 0, n4, 0, 1 }, WG) - base;
	uint32_t rounds = r1 > 0 ? (uint32_t)(0.15 / r1) : 100;
	if (rounds < 1) rounds = 1;
	double rd = (double)b->size * rounds / (median3(p_read, b, (struct pc){ 0, n4, 0, rounds }, WG) - base) / 1e6;
	double wr = (double)b->size * rounds / (median3(p_write, b, (struct pc){ 0, n4, 7, rounds }, WG) - base) / 1e6;
	printf("  %-12s %-5s latency %7.1f ns   read %7.0f MB/s   write %7.0f MB/s   (chase %u steps, %u rounds, empty dispatch %.2f ms)\n",
	       b->name, load, lat, rd, wr, steps, rounds, base * 1e3);
	printf("RESULT gpu mem=%s load=%s lat_ns=%.1f rd_mbs=%.0f wr_mbs=%.0f\n", b->name, load, lat, rd, wr);
}

/* ---- CPU DDR hogs (as in axi_sram_probe) ---- */
static volatile int hog_stop;
static void *hog(void *arg) {
	cpu_set_t s;
	CPU_ZERO(&s);
	CPU_SET((int)(intptr_t)arg, &s);
	sched_setaffinity(0, sizeof s, &s);
	size_t L = 32UL << 20;
	uint64_t *b = aligned_alloc(1 << 21, L), sink = 0;
	madvise(b, L, MADV_HUGEPAGE);
	while (!hog_stop) {
		for (size_t i = 0; i < L / 8; i++) b[i] = i + sink;
		for (size_t i = 0; i < L / 8; i++) sink += b[i];
	}
	free(b);
	return (void *)(uintptr_t)sink;
}

int main(int argc, char **argv) {
	int ddr_only = 0;
	size_t kib = 512;
	const char *hogs = NULL, *spv = NULL;
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--ddr-only")) ddr_only = 1;
		else if (!strcmp(argv[i], "--kib") && i + 1 < argc) kib = strtoul(argv[++i], NULL, 10);
		else if (!strcmp(argv[i], "--hog") && i + 1 < argc) hogs = argv[++i];
		else if (!strcmp(argv[i], "--spv") && i + 1 < argc) spv = argv[++i];
		else { fprintf(stderr, "usage: vk_sram_bench [--ddr-only] [--kib N] [--hog 2,3,4] [--spv DIR]\n"); return 2; }
	}
	char dir[512];
	if (!spv) { snprintf(dir, sizeof dir, "%s", argv[0]); char *s = strrchr(dir, '/'); if (s) *s = 0; else strcpy(dir, "."); spv = dir; }
	setvbuf(stdout, NULL, _IOLBF, 0);

	struct alta_sram s = { .fd = -1 };
	int dmabuf = -1;
	if (!ddr_only) {
		int r = alta_sram_alloc(&s, kib << 10, 0);
		if (r) { fprintf(stderr, "alta_sram_alloc %zu KiB: %s\n", kib, strerror(-r)); return 3; }
		dmabuf = alta_sram_export(&s);
		if (dmabuf < 0) { fprintf(stderr, "alta_sram_export: %s\n", strerror(-dmabuf)); return 3; }
		printf("sram: %zu KiB at +0x%llx (physical 0x%llx), dma-buf fd %d\n", s.size >> 10, (unsigned long long)s.offset,
		       0xff000000ULL + s.offset, dmabuf);
	}

	VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "vk_sram_bench", 1, NULL, 0, VK_API_VERSION_1_1 };
	VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL };
	VkInstance inst;
	CK(vkCreateInstance(&ici, NULL, &inst));
	uint32_t np = 8;
	VkPhysicalDevice pds[8];
	CK(vkEnumeratePhysicalDevices(inst, &np, pds));
	VkPhysicalDeviceProperties pp;
	phys = VK_NULL_HANDLE;
	for (uint32_t i = 0; i < np; i++) { vkGetPhysicalDeviceProperties(pds[i], &pp); if (strstr(pp.deviceName, "Mali")) { phys = pds[i]; break; } }
	if (!phys) { fprintf(stderr, "no Mali device\n"); return 6; }
	printf("device: %s\n", pp.deviceName);
	vkGetPhysicalDeviceMemoryProperties(phys, &mprops);
	uint32_t nq = 8, qf = UINT32_MAX;
	VkQueueFamilyProperties qp[8];
	vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qp);
	for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
	float prio = 1;
	VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, qf, 1, &prio };
	const char *ext[] = { "VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf" };
	VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, NULL, 0, 1, &qci, 0, NULL, ddr_only ? 0 : 2, ext, NULL };
	CK(vkCreateDevice(phys, &dci, NULL, &dev));
	vkGetDeviceQueue(dev, qf, 0, &queue);
	VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qf };
	CK(vkCreateCommandPool(dev, &cpi, NULL, &cpool));
	VkDescriptorSetLayoutBinding lb[2] = { { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
	                                       { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL } };
	VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, lb };
	CK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dslayout));
	VkPushConstantRange pr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(struct pc) };
	VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dslayout, 1, &pr };
	CK(vkCreatePipelineLayout(dev, &pli, NULL, &playout));
	VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8 };
	VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 4, 1, &ps };
	CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dpool));
	p_chase = make_pipe(load_spv(spv, "chase"));
	p_read = make_pipe(load_spv(spv, "read"));
	p_write = make_pipe(load_spv(spv, "write"));

	make_host_buf(&outb, "out", INV * 4);
	struct buf bufs[3];
	int nb = 0;
	if (!ddr_only) { make_import_buf(&bufs[nb], "sram", dmabuf, s.size, s.ptr); nb++; }
	make_host_buf(&bufs[nb++], "ddr-same", kib << 10);
	make_host_buf(&bufs[nb++], "ddr-64MiB", 64UL << 20);
	for (int i = 0; i < nb; i++) make_set(&bufs[i]);

	int ok = 1;
	printf("correctness:\n");
	for (int i = 0; i < nb; i++) ok &= check_read(&bufs[i]) & check_write(&bufs[i]) & check_chase(&bufs[i], 100000);
	printf("RESULT gpu_checks %s\n", ok ? "pass" : "FAIL");
	if (!ok) return 4;

	printf("timing (idle):\n");
	for (int i = 0; i < nb; i++) bench(&bufs[i], "idle");
	if (hogs) {
		pthread_t th[8];
		int nh = 0;
		char list[64];
		snprintf(list, sizeof list, "%s", hogs);
		for (char *t = strtok(list, ","); t && nh < 8; t = strtok(NULL, ","))
			pthread_create(&th[nh++], NULL, hog, (void *)(intptr_t)atoi(t));
		usleep(300000);
		printf("timing (%d CPU DDR hog threads on %s):\n", nh, hogs);
		for (int i = 0; i < nb; i++) bench(&bufs[i], "hogs");
		hog_stop = 1;
		for (int i = 0; i < nh; i++) pthread_join(th[i], NULL);
	}

	vkDeviceWaitIdle(dev);
	for (int i = 0; i < nb; i++) { vkDestroyBuffer(dev, bufs[i].b, NULL); vkFreeMemory(dev, bufs[i].m, NULL); }
	vkDestroyBuffer(dev, outb.b, NULL);
	vkFreeMemory(dev, outb.m, NULL);
	vkDestroyDevice(dev, NULL);
	vkDestroyInstance(inst, NULL);
	if (dmabuf >= 0) close(dmabuf);
	alta_sram_free(&s);
	printf("RESULT gpu_bench done\n");
	return 0;
}
