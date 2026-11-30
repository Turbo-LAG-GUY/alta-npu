// vk_net_tiles - does the AXI SRAM speed up the upscaler's GPU network? (research, part 2 of Jordan's "1 & 2")
//
// The chooser network of glhook.c net mode (hist2_n16: 5 -> 16 -> 16 -> 4 channels, 3x3, fp16 storage) at 960x540 on the
// Mali in Vulkan compute (conv.comp), three ways with the SAME shader:
//   A  full frame, layer by layer, intermediates in DDR (what the GL hook does, as fragment shaders)
//   B  tiles: each tile's two intermediate layers in a small scratch buffer in DDR (KIB KiB)
//   C  the same tiles with the scratch in the AXI SRAM (alta_sram allocation, dma-buf import)
// B and C must be bit-identical to A; A is checked against a CPU reference (fp32 math, fp16 storage) on two crops.
// Timing: GPU warmed up first (Mali devfreq simple_ondemand, 125-800 MHz), then A/B/C interleaved RUNS times, medians;
// then again with CPU DDR hog threads (--hog). CPU wall time from submit to fence (panvk v7 has no timestamps).
//
// Usage: vk_net_tiles [--net FILE.bin] [--kib 512] [--hog 2,3,4] [--runs 5] [--ddr-only] [--spv DIR]
// Run under the NPU guard (no-npu-guard.so + panvk ICD variables), as npu-upscale/gpu-speed/run.sh.
// Build: gcc -O2 -Wall -Wextra -Wno-missing-field-initializers -pthread -o vk_net_tiles vk_net_tiles.c -lvulkan -lm
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include "../../lib/altasram.h"

#define CK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, _r); exit(6); } } while (0)
#define W 960
#define H 540
#define NL 3
static const int CIN[NL] = { 5, 16, 16 }, COUT[NL] = { 16, 16, 4 }, RELU[NL] = { 1, 1, 0 };
static int GI(int c) { return (c + 3) / 4; }

static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;
static VkCommandPool cpool;
static VkPipelineLayout playout;
static VkDescriptorSetLayout dslayout;
static VkDescriptorPool dpool;
static VkPipeline pipe_l[NL];
static VkPhysicalDeviceMemoryProperties mprops;

struct pc { int32_t out_org[2], out_size[2], in_org[2], in_pitch, in_base, dst_org[2], dst_pitch, dst_base, frame[2], wbase, pad; };
struct buf { VkBuffer b; VkDeviceMemory m; void *cpu; size_t size; };

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static long gpu_mhz(void) {
	FILE *f = fopen("/sys/class/devfreq/ffe40000.gpu/cur_freq", "r");
	long v = 0;
	if (f) { if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f); }
	return v / 1000000;
}

static uint32_t pick_type(uint32_t bits, VkMemoryPropertyFlags want) {
	for (uint32_t i = 0; i < mprops.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (mprops.memoryTypes[i].propertyFlags & want) == want) return i;
	for (uint32_t i = 0; i < mprops.memoryTypeCount; i++) if (bits & (1u << i)) return i;
	fprintf(stderr, "no memory type\n");
	exit(6);
}

static void host_buf(struct buf *b, size_t size) {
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

static void import_buf(struct buf *b, int dmabuf, size_t size) {
	b->size = size;
	b->cpu = NULL;
	VkExternalMemoryBufferCreateInfo eb = { VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT };
	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb, 0, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL };
	CK(vkCreateBuffer(dev, &bi, NULL, &b->b));
	VkMemoryRequirements r;
	vkGetBufferMemoryRequirements(dev, b->b, &r);
	PFN_vkGetMemoryFdPropertiesKHR gp = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdPropertiesKHR");
	VkMemoryFdPropertiesKHR fp = { VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
	CK(gp(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dmabuf, &fp));
	if (r.size > size) { fprintf(stderr, "scratch buffer needs more than the dma-buf\n"); exit(6); }
	VkImportMemoryFdInfoKHR imp = { VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dup(dmabuf) };
	VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, size, pick_type(r.memoryTypeBits & fp.memoryTypeBits, 0) };
	CK(vkAllocateMemory(dev, &ai, NULL, &b->m));
	CK(vkBindBufferMemory(dev, b->b, b->m, 0));
}

static VkDescriptorSet make_set(struct buf *src, struct buf *dst, struct buf *wt) {
	VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dpool, 1, &dslayout };
	VkDescriptorSet s;
	CK(vkAllocateDescriptorSets(dev, &ai, &s));
	VkDescriptorBufferInfo bi[3] = { { src->b, 0, VK_WHOLE_SIZE }, { dst->b, 0, VK_WHOLE_SIZE }, { wt->b, 0, VK_WHOLE_SIZE } };
	VkWriteDescriptorSet w[3];
	for (int i = 0; i < 3; i++)
		w[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, s, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[i], NULL };
	vkUpdateDescriptorSets(dev, 3, w, 0, NULL);
	return s;
}

static int wbase[NL];
static int ndispatch;
static void layer(VkCommandBuffer cb, int L, VkDescriptorSet set, int ox, int oy, int ow, int oh,
                  int ix, int iy, int ipitch, int ibase, int dx, int dy, int dpitch, int dbase) {
	int x0 = ox < 0 ? 0 : ox, y0 = oy < 0 ? 0 : oy, x1 = ox + ow > W ? W : ox + ow, y1 = oy + oh > H ? H : oy + oh;
	if (x1 <= x0 || y1 <= y0) return;
	struct pc pc = { { x0, y0 }, { x1 - x0, y1 - y0 }, { ix, iy }, ipitch, ibase, { dx, dy }, dpitch, dbase, { W, H }, wbase[L], 0 };
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_l[L]);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &set, 0, NULL);
	vkCmdPushConstants(cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
	vkCmdDispatch(cb, (x1 - x0 + 7) / 8, (y1 - y0 + 7) / 8, 1);
	VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
	vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
	ndispatch++;
}

static VkCommandBuffer begin(void) {
	VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
	VkCommandBuffer cb;
	CK(vkAllocateCommandBuffers(dev, &ai, &cb));
	VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL };
	CK(vkBeginCommandBuffer(cb, &bi));
	ndispatch = 0;
	return cb;
}

static double run(VkCommandBuffer cb) {
	VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkFence f;
	CK(vkCreateFence(dev, &fi, NULL, &f));
	VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cb, 0, NULL };
	double t0 = now();
	CK(vkQueueSubmit(queue, 1, &si, f));
	VkResult r = vkWaitForFences(dev, 1, &f, VK_TRUE, 20000000000ULL);
	double t = now() - t0;
	if (r != VK_SUCCESS) { fprintf(stderr, "GPU did not finish within 20 s (VkResult %d): stopping\n", r); exit(7); }
	vkDestroyFence(dev, f, NULL);
	return t;
}

/* ---- fp16 helpers and the CPU reference ---- */
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
static float *wpk;  /* packed weights, vec4 units as the shader sees them */

/* CPU reference for an output rectangle [x0,x0+n) x [y0,y0+n): layer by layer over the needed halo, fp32 math,
 * intermediates rounded to fp16 like the GPU's storage. in = channel c of pixel (x,y): in16[(y*W+x)*8+c]. */
static float cpu_out(const uint16_t *in16, int x0, int y0, int n, float *outbuf) {
	int hal = NL;
	int rx = x0 - hal, ry = y0 - hal, rn = n + 2 * hal;
	float *cur = calloc((size_t)rn * rn * 16, sizeof(float)), *nxt = calloc((size_t)rn * rn * 16, sizeof(float));
	for (int y = 0; y < rn; y++)
		for (int x = 0; x < rn; x++) {
			int fx = rx + x, fy = ry + y;
			for (int c = 0; c < 8; c++)
				cur[(y * rn + x) * 16 + c] = (fx >= 0 && fy >= 0 && fx < W && fy < H) ? h2f(in16[((size_t)fy * W + fx) * 8 + c]) : 0;
		}
	for (int L = 0; L < NL; L++) {
		int gi = GI(CIN[L]), m = L + 1;   /* valid region shrinks by one pixel per layer */
		for (int y = m; y < rn - m; y++)
			for (int x = m; x < rn - m; x++) {
				int fx = rx + x, fy = ry + y;
				for (int c = 0; c < COUT[L]; c++) {
					float a = wpk[(wbase[L] + COUT[L] * 9 * gi + c / 4) * 4 + c % 4];
					if (fx < 0 || fy < 0 || fx >= W || fy >= H) { nxt[(y * rn + x) * 16 + c] = 0; continue; }
					for (int t = 0; t < 9; t++) {
						int qx = fx + t % 3 - 1, qy = fy + t / 3 - 1;
						if (qx < 0 || qy < 0 || qx >= W || qy >= H) continue;
						for (int i = 0; i < 4 * gi; i++)
							a += wpk[(wbase[L] + (c * 9 + t) * gi + i / 4) * 4 + i % 4] * cur[((y + t / 3 - 1) * rn + x + t % 3 - 1) * 16 + i];
					}
					if (RELU[L] && a < 0) a = 0;
					nxt[(y * rn + x) * 16 + c] = h2f(f2h(a));
				}
				for (int c = COUT[L]; c < 16; c++) nxt[(y * rn + x) * 16 + c] = 0;
			}
		float *t = cur; cur = nxt; nxt = t;
	}
	for (int y = 0; y < n; y++)
		for (int x = 0; x < n; x++)
			for (int c = 0; c < 4; c++) outbuf[(y * n + x) * 4 + c] = cur[((y + hal) * rn + x + hal) * 16 + c];
	free(cur); free(nxt);
	return 0;
}

/* ---- CPU DDR hogs ---- */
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

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static void timing(const char *load, VkCommandBuffer *cbs, const char **names, int nv, int runs) {
	double t[3][32];
	for (int i = 0; i < 6; i++) run(cbs[0]);   /* warm-up: let devfreq climb */
	long f0 = gpu_mhz();
	for (int r = 0; r < runs; r++)
		for (int v = 0; v < nv; v++) t[v][r] = run(cbs[v]);
	long f1 = gpu_mhz();
	for (int v = 0; v < nv; v++) {
		qsort(t[v], runs, sizeof(double), cmp_d);
		printf("  %-5s %-22s median %7.2f ms   min %7.2f   max %7.2f\n", load, names[v], t[v][runs / 2] * 1e3, t[v][0] * 1e3, t[v][runs - 1] * 1e3);
		printf("RESULT net load=%s variant=%s median_ms=%.2f min_ms=%.2f max_ms=%.2f\n", load, names[v], t[v][runs / 2] * 1e3, t[v][0] * 1e3, t[v][runs - 1] * 1e3);
	}
	printf("  (GPU clock %ld MHz before, %ld MHz after)\n", f0, f1);
}

int main(int argc, char **argv) {
	const char *net = "/home/jordan/Documents/AI_Projects/npu-upscale/hist2_n16.bin", *hogs = NULL, *spv = NULL;
	size_t kib = 512;
	int runs = 5, ddr_only = 0;
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--net") && i + 1 < argc) net = argv[++i];
		else if (!strcmp(argv[i], "--kib") && i + 1 < argc) kib = strtoul(argv[++i], NULL, 10);
		else if (!strcmp(argv[i], "--hog") && i + 1 < argc) hogs = argv[++i];
		else if (!strcmp(argv[i], "--runs") && i + 1 < argc) runs = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--spv") && i + 1 < argc) spv = argv[++i];
		else if (!strcmp(argv[i], "--ddr-only")) ddr_only = 1;
		else { fprintf(stderr, "usage: vk_net_tiles [--net FILE.bin] [--kib 512] [--hog 2,3,4] [--runs 5] [--ddr-only] [--spv DIR]\n"); return 2; }
	}
	if (runs < 1 || runs > 32) runs = 5;
	char dir[512];
	if (!spv) { snprintf(dir, sizeof dir, "%s", argv[0]); char *s = strrchr(dir, '/'); if (s) *s = 0; else strcpy(dir, "."); spv = dir; }
	setvbuf(stdout, NULL, _IOLBF, 0);

	/* weights: file layout per layer (out, in=ic0 or n, ky, kx) floats then biases; layer 0 has ic0=8 inputs, 5 used */
	FILE *f = fopen(net, "rb");
	if (!f) { perror(net); return 2; }
	int nvec = 0;
	for (int L = 0; L < NL; L++) { wbase[L] = nvec; nvec += COUT[L] * 9 * GI(CIN[L]) + COUT[L] / 4; }
	wpk = calloc((size_t)nvec * 4, sizeof(float));
	for (int L = 0; L < NL; L++) {
		int cin_file = L ? 16 : 8, gi = GI(CIN[L]);
		float *w = malloc(sizeof(float) * COUT[L] * cin_file * 9), *b = malloc(sizeof(float) * COUT[L]);
		if (fread(w, sizeof(float), COUT[L] * cin_file * 9, f) != (size_t)(COUT[L] * cin_file * 9) || fread(b, sizeof(float), COUT[L], f) != (size_t)COUT[L]) {
			fprintf(stderr, "%s too short\n", net); return 2;
		}
		for (int o = 0; o < COUT[L]; o++)
			for (int t = 0; t < 9; t++)
				for (int i = 0; i < CIN[L]; i++) wpk[(wbase[L] + (o * 9 + t) * gi + i / 4) * 4 + i % 4] = w[(o * cin_file + i) * 9 + t];
		for (int o = 0; o < COUT[L]; o++) wpk[(wbase[L] + COUT[L] * 9 * gi + o / 4) * 4 + o % 4] = b[o];
		free(w); free(b);
	}
	if (fgetc(f) != EOF) { fprintf(stderr, "%s longer than a 5-16-16-4 network\n", net); return 2; }
	fclose(f);

	struct alta_sram s = { .fd = -1 };
	int dmabuf = -1;
	if (!ddr_only) {
		int r = alta_sram_alloc(&s, kib << 10, 0);
		if (r) { fprintf(stderr, "alta_sram_alloc %zu KiB: %s\n", kib, strerror(-r)); return 3; }
		dmabuf = alta_sram_export(&s);
		if (dmabuf < 0) { fprintf(stderr, "alta_sram_export: %s\n", strerror(-dmabuf)); return 3; }
		printf("sram scratch: %zu KiB at +0x%llx\n", s.size >> 10, (unsigned long long)s.offset);
	}

	VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "vk_net_tiles", 1, NULL, 0, VK_API_VERSION_1_1 };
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
	VkDescriptorSetLayoutBinding lb[3];
	for (int i = 0; i < 3; i++) lb[i] = (VkDescriptorSetLayoutBinding){ (uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
	VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, lb };
	CK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dslayout));
	VkPushConstantRange pr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(struct pc) };
	VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dslayout, 1, &pr };
	CK(vkCreatePipelineLayout(dev, &pli, NULL, &playout));
	VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 40 };
	VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 12, 1, &ps };
	CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dpool));

	char path[600];
	snprintf(path, sizeof path, "%s/conv.spv", spv);
	FILE *sf = fopen(path, "rb");
	if (!sf) { perror(path); return 6; }
	fseek(sf, 0, SEEK_END);
	long sn = ftell(sf);
	rewind(sf);
	uint32_t *code = malloc(sn);
	if (fread(code, 1, sn, sf) != (size_t)sn) return 6;
	fclose(sf);
	VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sn, code };
	VkShaderModule sm;
	CK(vkCreateShaderModule(dev, &smi, NULL, &sm));
	for (int L = 0; L < NL; L++) {
		int32_t sc[3] = { CIN[L], COUT[L], RELU[L] };
		VkSpecializationMapEntry me[3] = { { 0, 0, 4 }, { 1, 4, 4 }, { 2, 8, 4 } };
		VkSpecializationInfo si = { 3, me, sizeof sc, sc };
		VkComputePipelineCreateInfo ci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
		ci.stage = (VkPipelineShaderStageCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &si };
		ci.layout = playout;
		CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe_l[L]));
	}

	/* buffers */
	struct buf wt, in, f1, f2, outA, outB, outC, scrD, scrS;
	host_buf(&wt, (size_t)nvec * 16);
	memcpy(wt.cpu, wpk, (size_t)nvec * 16);
	host_buf(&in, (size_t)W * H * 16);
	host_buf(&f1, (size_t)W * H * 32);
	host_buf(&f2, (size_t)W * H * 32);
	host_buf(&outA, (size_t)W * H * 16);
	host_buf(&outB, (size_t)W * H * 16);
	host_buf(&outC, (size_t)W * H * 16);
	host_buf(&scrD, kib << 10);
	if (!ddr_only) import_buf(&scrS, dmabuf, s.size);
	uint16_t *in16 = malloc((size_t)W * H * 16);
	uint32_t x = 12345;
	for (size_t p = 0; p < (size_t)W * H; p++)
		for (int c = 0; c < 8; c++) { x = x * 1664525u + 1013904223u; in16[p * 8 + c] = c < 5 ? f2h(((x >> 8) & 0xffff) / 32768.0f - 1.0f) : 0; }
	memcpy(in.cpu, in16, (size_t)W * H * 16);

	/* tile size from the scratch: (T+4)^2 + (T+2)^2 pixels of 32 bytes */
	int T = 8;
	while (((size_t)(T + 5) * (T + 5) + (size_t)(T + 3) * (T + 3)) * 32 <= (kib << 10)) T++;
	int s2base = (T + 4) * (T + 4) * 2;   /* uvec4 offset of the second scratch layer */
	int tiles = ((W + T - 1) / T) * ((H + T - 1) / T);

	/* A: full frame */
	VkDescriptorSet a0 = make_set(&in, &f1, &wt), a1 = make_set(&f1, &f2, &wt), a2 = make_set(&f2, &outA, &wt);
	VkCommandBuffer cbA = begin();
	layer(cbA, 0, a0, 0, 0, W, H, 0, 0, W, 0, 0, 0, W, 0);
	layer(cbA, 1, a1, 0, 0, W, H, 0, 0, W, 0, 0, 0, W, 0);
	layer(cbA, 2, a2, 0, 0, W, H, 0, 0, W, 0, 0, 0, W, 0);
	CK(vkEndCommandBuffer(cbA));
	int ndA = ndispatch;
	/* B / C: tiles through a scratch buffer */
	VkCommandBuffer cbT[2];
	int ndT = 0;
	for (int v = 0; v < (ddr_only ? 1 : 2); v++) {
		struct buf *scr = v ? &scrS : &scrD, *out = v ? &outC : &outB;
		VkDescriptorSet t0 = make_set(&in, scr, &wt), t1 = make_set(scr, scr, &wt), t2 = make_set(scr, out, &wt);
		cbT[v] = begin();
		for (int ty = 0; ty < H; ty += T)
			for (int tx = 0; tx < W; tx += T) {
				layer(cbT[v], 0, t0, tx - 2, ty - 2, T + 4, T + 4, 0, 0, W, 0, tx - 2, ty - 2, T + 4, 0);
				layer(cbT[v], 1, t1, tx - 1, ty - 1, T + 2, T + 2, tx - 2, ty - 2, T + 4, 0, tx - 1, ty - 1, T + 2, s2base);
				layer(cbT[v], 2, t2, tx, ty, T, T, tx - 1, ty - 1, T + 2, s2base, 0, 0, W, 0);
			}
		CK(vkEndCommandBuffer(cbT[v]));
		ndT = ndispatch;
	}
	printf("network 5-16-16-4 at %dx%d; A: %d dispatches; tiles %dx%d (%d tiles, %d dispatches) in %zu KiB scratch\n",
	       W, H, ndA, T, T, tiles, ndT, kib);

	/* correctness */
	run(cbA);
	run(cbT[0]);
	if (!ddr_only) run(cbT[1]);
	int ok = 1;
	size_t nB = 0, nC = 0;
	for (size_t i = 0; i < (size_t)W * H * 4; i++) nB += ((uint32_t *)outB.cpu)[i] != ((uint32_t *)outA.cpu)[i];
	printf("  check tiles-DDR  vs full frame: %zu differing words %s\n", nB, nB ? "MISMATCH" : "bit-identical");
	ok &= nB == 0;
	if (!ddr_only) {
		for (size_t i = 0; i < (size_t)W * H * 4; i++) nC += ((uint32_t *)outC.cpu)[i] != ((uint32_t *)outA.cpu)[i];
		printf("  check tiles-SRAM vs full frame: %zu differing words %s\n", nC, nC ? "MISMATCH" : "bit-identical");
		ok &= nC == 0;
	}
	const int crops[2][2] = { { 0, 0 }, { 500, 300 } }, n = 24;
	float *ref = malloc(sizeof(float) * n * n * 4), maxd = 0, maxv = 0;
	for (int k = 0; k < 2; k++) {
		cpu_out(in16, crops[k][0], crops[k][1], n, ref);
		for (int y = 0; y < n; y++)
			for (int xx = 0; xx < n; xx++)
				for (int c = 0; c < 4; c++) {
					size_t p = (size_t)(crops[k][1] + y) * W + crops[k][0] + xx;
					float g = h2f(((uint16_t *)outA.cpu)[p * 8 + c]), r = ref[(y * n + xx) * 4 + c];
					maxd = fmaxf(maxd, fabsf(g - r));
					maxv = fmaxf(maxv, fabsf(r));
				}
	}
	int refok = maxd <= 0.01f * fmaxf(1.0f, maxv);
	printf("  check full frame vs CPU reference (2 crops of %dx%d): max |diff| %.5f (max |value| %.3f) %s\n", n, n, maxd, maxv, refok ? "ok" : "MISMATCH");
	ok &= refok;
	printf("RESULT net_checks %s\n", ok ? "pass" : "FAIL");
	if (!ok) return 4;

	VkCommandBuffer cbs[3] = { cbA, cbT[0], ddr_only ? VK_NULL_HANDLE : cbT[1] };
	const char *names[3] = { "A full-frame DDR", "B tiles DDR scratch", "C tiles SRAM scratch" };
	int nv = ddr_only ? 2 : 3;
	printf("timing (idle):\n");
	timing("idle", cbs, names, nv, runs);
	if (hogs) {
		pthread_t th[8];
		int nh = 0;
		char list[64];
		snprintf(list, sizeof list, "%s", hogs);
		for (char *t = strtok(list, ","); t && nh < 8; t = strtok(NULL, ","))
			pthread_create(&th[nh++], NULL, hog, (void *)(intptr_t)atoi(t));
		usleep(300000);
		printf("timing (%d CPU DDR hog threads on %s):\n", nh, hogs);
		timing("hogs", cbs, names, nv, runs);
		hog_stop = 1;
		for (int i = 0; i < nh; i++) pthread_join(th[i], NULL);
	}
	vkDeviceWaitIdle(dev);
	vkDestroyDevice(dev, NULL);
	vkDestroyInstance(inst, NULL);
	if (dmabuf >= 0) close(dmabuf);
	alta_sram_free(&s);
	printf("RESULT net_bench done\n");
	return 0;
}
