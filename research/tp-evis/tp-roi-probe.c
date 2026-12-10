/* Guarded Alta TP ROI max-pooling probe. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm/etnaviv_drmif.h"
#include "drm-uapi/etnaviv_drm.h"
#include "hw/cmdstream.xml.h"
#include "hw/state.xml.h"
#include "hw/state_3d.xml.h"

enum { PAGE = 4096, CONFIG_WORDS = 31, INPUT_ADDRESS = 10, OUTPUT_ADDRESS = 13 };

/* A single uint8 feature plane, one ROI and a 2x2 output. The geometry
 * comes from the A311D SDK's _fill_TP_ROI_POOLING_Command. */
static void make_roi_descriptor(uint32_t config[CONFIG_WORDS], unsigned side)
{
    config[0] = side;
    config[1] = side | (1 << 16);
    config[2] = side;
    config[3] = side * side;
    config[5] = side | ((side - 1) << 16);
    config[6] = 2 | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 29);
    config[8] = 2 | (2 << 16);
    config[9] = 1;
    config[12] = (1u << 1) | (1u << 31);
    config[14] = 2;
    config[15] = 1;
    config[16] = 2 | (2 << 16);
    config[17] = 4;
    config[18] = 1;
    config[19] = 1 | (1 << 16);
    config[20] = 4;
    config[22] = 1 | (1 << 16);
    config[23] = 4;
    config[24] = (1 << 1) | (1 << 3);
    config[26] = config[28] = UINT32_MAX >> 6;
}

static void emit_state(struct etna_cmd_stream *stream, unsigned reg, uint32_t value)
{
    etna_cmd_stream_emit(stream, VIV_FE_LOAD_STATE_HEADER_OP_LOAD_STATE |
                              VIV_FE_LOAD_STATE_HEADER_COUNT(1) |
                              VIV_FE_LOAD_STATE_HEADER_OFFSET(reg >> 2));
    etna_cmd_stream_emit(stream, value);
}

int main(int argc, char **argv)
{
    bool dry = argc == 3 && !strcmp(argv[1], "--dry-run");
    if (argc != 2 && !dry)
        return 2;
    const char *mode = argv[argc - 1];
    bool interior = !strcmp(mode, "interior");
    if (!interior && strcmp(mode, "origin"))
        return 2;
    const unsigned side = interior ? 8 : 4;
    const unsigned origin = interior ? 1 : 0;
    uint32_t descriptor[CONFIG_WORDS] = {0};
    make_roi_descriptor(descriptor, side);
    if (dry) {
        for (unsigned i = 0; i < CONFIG_WORDS; ++i)
            printf("%02u: %08x\n", i, descriptor[i]);
        return 0;
    }

    /* The Alta exposes etnaviv as renderD128 in the project audit. Verify the identity. */
    int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (fd < 0) { perror("opening Alta render node"); return 2; }
    drmVersionPtr version = drmGetVersion(fd);
    bool etnaviv = version && !strcmp(version->name, "etnaviv");
    drmFreeVersion(version);
    if (!etnaviv) { fprintf(stderr, "expected etnaviv\n"); return 2; }

    struct etna_device *dev = etna_device_new(fd);
    struct etna_gpu *gpu = dev ? etna_gpu_new(dev, 0) : NULL;
    uint64_t model = 0, revision = 0;
    if (!gpu || etna_gpu_get_param(gpu, ETNA_GPU_MODEL, &model) ||
        etna_gpu_get_param(gpu, ETNA_GPU_REVISION, &revision) ||
        model != 0x8000 || revision != 0x7120 || !etnaviv_device_softpin_capable(dev)) {
        fprintf(stderr, "expected GC8000 rev 0x7120 with softpin\n");
        return 2;
    }

    struct etna_pipe *pipe = etna_pipe_new(gpu, ETNA_PIPE_3D);
    struct etna_bo *config = etna_bo_new(dev, PAGE, DRM_ETNA_GEM_CACHE_WC);
    struct etna_bo *input = etna_bo_new(dev, PAGE, DRM_ETNA_GEM_CACHE_WC);
    struct etna_bo *output = etna_bo_new(dev, PAGE, DRM_ETNA_GEM_CACHE_WC);
    struct etna_bo *roi = etna_bo_new(dev, PAGE, DRM_ETNA_GEM_CACHE_WC);
    if (!pipe || !config || !input || !output || !roi) { fprintf(stderr, "allocation failed\n"); return 2; }
    uint8_t *in = etna_bo_map(input), *out = etna_bo_map(output);
    void *descriptor_map = etna_bo_map(config);
    uint8_t *roi_map = etna_bo_map(roi);
    if (!in || !out || !descriptor_map || !roi_map) { fprintf(stderr, "mapping failed\n"); return 2; }
    descriptor[INPUT_ADDRESS] = etna_bo_gpu_va(input);
    descriptor[OUTPUT_ADDRESS] = etna_bo_gpu_va(output);
    descriptor[7] = etna_bo_gpu_va(roi);
    if (etna_bo_cpu_prep(config, DRM_ETNA_PREP_WRITE) ||
        etna_bo_cpu_prep(input, DRM_ETNA_PREP_WRITE) ||
        etna_bo_cpu_prep(output, DRM_ETNA_PREP_WRITE) ||
        etna_bo_cpu_prep(roi, DRM_ETNA_PREP_WRITE)) {
        fprintf(stderr, "CPU prep failed\n"); return 2;
    }
    memset(descriptor_map, 0, PAGE);
    memcpy(descriptor_map, descriptor, sizeof(descriptor));
    memset(in, interior ? 0 : 0x3c, PAGE);
    memset(out, 0xa5, PAGE);
    for (unsigned i = 0; i < side * side; ++i)
        in[i] = 8 + i;
    memset(roi_map, 0, PAGE);
    /* X and Y origin, batch-end flag and two 2.0 Q8.8 steps. */
    const uint8_t region[] = {origin, origin, 1, 0, 0, 2, 0, 2};
    memcpy(roi_map, region, sizeof(region));
    etna_bo_cpu_fini(roi);
    etna_bo_cpu_fini(config);
    etna_bo_cpu_fini(input);
    etna_bo_cpu_fini(output);

    struct etna_cmd_stream *stream = etna_cmd_stream_new(pipe, 0x1000, NULL, NULL);
    if (!stream) { fprintf(stderr, "stream allocation failed\n"); return 2; }
    etna_cmd_stream_reserve(stream, 64);
    emit_state(stream, VIVS_PA_SYSTEM_MODE, VIVS_PA_SYSTEM_MODE_PROVOKING_VERTEX_LAST |
                                          VIVS_PA_SYSTEM_MODE_HALF_PIXEL_CENTER);
    emit_state(stream, VIVS_GL_API_MODE, VIVS_GL_API_MODE_OPENCL);
    emit_state(stream, VIVS_GL_OCB_REMAP_START, 0);
    emit_state(stream, VIVS_GL_OCB_REMAP_END, 0);
    emit_state(stream, VIVS_GL_TP_CONFIG, 0);
    emit_state(stream, VIVS_GL_UNK03950, 0);
    etna_cmd_stream_ref_bo(stream, input, ETNA_RELOC_READ);
    etna_cmd_stream_ref_bo(stream, roi, ETNA_RELOC_READ);
    etna_cmd_stream_ref_bo(stream, output, ETNA_RELOC_WRITE);
    etna_cmd_stream_emit(stream, VIV_FE_LOAD_STATE_HEADER_OP_LOAD_STATE |
                              VIV_FE_LOAD_STATE_HEADER_COUNT(1) |
                              VIV_FE_LOAD_STATE_HEADER_OFFSET(VIVS_PS_TP_INST_ADDR >> 2));
    etna_cmd_stream_reloc(stream, &(struct etna_reloc){ .bo = config, .flags = ETNA_RELOC_READ });
    emit_state(stream, VIVS_PS_UNK10A4, 0);
    const unsigned cache = VIVS_GL_FLUSH_CACHE_DEPTH | VIVS_GL_FLUSH_CACHE_COLOR |
                           VIVS_GL_FLUSH_CACHE_UNK10 | VIVS_GL_FLUSH_CACHE_UNK11 |
                           VIVS_GL_FLUSH_CACHE_SHADER_L1;
    emit_state(stream, VIVS_GL_FLUSH_CACHE, cache);
    emit_state(stream, VIVS_GL_FLUSH_CACHE, cache);
    etna_cmd_stream_flush(stream, -1, NULL, false);
    int wait = etna_pipe_wait_ns(pipe, etna_cmd_stream_timestamp(stream), 3000000000ull);
    if (wait || etna_bo_cpu_prep(output, DRM_ETNA_PREP_READ)) {
        fprintf(stderr, "TP fence/read failed: %d\n", wait);
        return 4;
    }

    unsigned mismatched = 0, tail_changed = 0;
    uint8_t expected[4];
    for (unsigned i = 0; i < sizeof(expected); ++i) {
        unsigned x = origin + 2 * (i % 2) + 1;
        unsigned y = origin + 2 * (i / 2) + 1;
        expected[i] = 8 + y * side + x;
    }
    for (unsigned i = 0; i < sizeof(expected); ++i) {
        if (out[i] != expected[i])
            ++mismatched;
        printf("output[%u]=%u expected=%u\n", i, out[i], expected[i]);
    }
    for (unsigned i = sizeof(expected); i < PAGE; ++i)
        tail_changed += out[i] != 0xa5;
    printf("mode=roi elements=4 mismatched=%u tail_changed=%u\n", mismatched, tail_changed);
    etna_bo_cpu_fini(output);
    etna_cmd_stream_del(stream);
    etna_bo_del(roi);
    etna_bo_del(output);
    etna_bo_del(input);
    etna_bo_del(config);
    etna_pipe_del(pipe);
    etna_gpu_del(gpu);
    etna_device_del(dev);
    close(fd);
    return mismatched || tail_changed ? 1 : 0;
}
