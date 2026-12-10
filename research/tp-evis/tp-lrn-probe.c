/* Guarded Alta TP local response normalization probe. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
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

enum { ELEMENTS = 16, PAGE = 4096, LUT_SIZE = 8192 };
enum { CONFIG_WORDS = 31, INPUT_ADDRESS = 10, LUT_ADDRESS = 11, OUTPUT_ADDRESS = 13 };

/* A 4x4, one-channel uint8 same-map LRN with a 3x3 window. The geometry
 * is from the SDK's _fill_TP_LRN_Command. Both quantizers use scale 1 and
 * zero point 0. Alpha 0 and bias 1 make the CPU reference an identity. */
static void make_lrn_descriptor(uint32_t config[CONFIG_WORDS])
{
    config[0] = 4;
    config[1] = 4 | (1 << 16);
    config[2] = 4;
    config[3] = 16;
    config[4] = UINT32_MAX; /* Signed window starts of -1 in both axes. */
    config[5] = 4 | (4 << 16);
    config[6] = (1u << 3) | (1u << 4) | (1u << 5) | (2u << 9) |
                (2u << 19) | (1u << 27) | (1u << 28) | (1u << 29) |
                (1u << 30) | (1u << 31);
    config[8] = 64 | (18 << 16);
    config[9] = 62 | (16 << 16);
    config[12] = (1u << 1) | (1u << 2) | (1u << 3) | (4u << 14) | (1u << 31);
    config[15] = 1;
    config[16] = 1;
    config[17] = 4;
    config[18] = 62;
    config[19] = 1 << 16;
    config[20] = 64;
    config[22] = 1 | (1 << 16);
    config[23] = 16;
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
    bool dry = argc == 2 && !strcmp(argv[1], "--dry-run");
    bool half = argc == 3 && !strcmp(argv[1], "half");
    bool normalize = argc == 3 && !strcmp(argv[1], "normalize");
    if (argc != 1 && !dry && !half && !normalize)
        return 2;
    uint32_t descriptor[CONFIG_WORDS] = {0};
    make_lrn_descriptor(descriptor);
    if (dry) {
        for (unsigned i = 0; i < CONFIG_WORDS; ++i)
            printf("%02u: %08x\n", i, descriptor[i]);
        return 0;
    }

    uint32_t lut_data[1026] = {0};
    if (half || normalize) {
        FILE *file = fopen(argv[2], "rb");
        if (!file) {
            perror("opening SDK LUT");
            return 2;
        }
        size_t read = fread(lut_data, 1, sizeof(lut_data), file);
        int extra = fgetc(file);
        bool valid = read == sizeof(lut_data) && extra == EOF && !ferror(file);
        fclose(file);
        if (!valid) {
            fprintf(stderr, "invalid SDK LUT size\n");
            return 2;
        }
    } else {
        for (unsigned i = 0; i < 1024; ++i)
            lut_data[i] = 0x78000;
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
    struct etna_bo *lut = etna_bo_new(dev, LUT_SIZE, DRM_ETNA_GEM_CACHE_WC);
    if (!pipe || !config || !input || !output || !lut) { fprintf(stderr, "allocation failed\n"); return 2; }
    uint8_t *in = etna_bo_map(input), *out = etna_bo_map(output);
    void *descriptor_map = etna_bo_map(config);
    uint32_t *lut_map = etna_bo_map(lut);
    if (!in || !out || !descriptor_map || !lut_map) { fprintf(stderr, "mapping failed\n"); return 2; }
    descriptor[INPUT_ADDRESS] = etna_bo_gpu_va(input);
    descriptor[OUTPUT_ADDRESS] = etna_bo_gpu_va(output);
    descriptor[LUT_ADDRESS] = etna_bo_gpu_va(lut);
    if (etna_bo_cpu_prep(config, DRM_ETNA_PREP_WRITE) ||
        etna_bo_cpu_prep(input, DRM_ETNA_PREP_WRITE) ||
        etna_bo_cpu_prep(output, DRM_ETNA_PREP_WRITE) ||
        etna_bo_cpu_prep(lut, DRM_ETNA_PREP_WRITE)) {
        fprintf(stderr, "CPU prep failed\n"); return 2;
    }
    memset(descriptor_map, 0, PAGE);
    memcpy(descriptor_map, descriptor, sizeof(descriptor));
    memset(in, 0, PAGE);
    memset(out, 0xa5, PAGE);
    const uint8_t identity_input[ELEMENTS] = {
        0, 1, 7, 15, 16, 31, 32, 63, 64, 95, 127, 128, 191, 223, 254, 255
    };
    const uint8_t normalize_input[ELEMENTS] = {
        0, 2, 4, 8, 10, 12, 16, 20, 22, 24, 28, 32, 36, 40, 48, 64
    };
    const uint8_t *values = (half || normalize) ? normalize_input : identity_input;
    uint8_t expected[ELEMENTS];
    for (int i = 0; i < ELEMENTS; ++i) {
        double value = half ? values[i] / 2.0 : values[i];
        if (normalize) {
            int sum = 0;
            for (int y = i / 4 - 1; y <= i / 4 + 1; ++y) {
                for (int x = i % 4 - 1; x <= i % 4 + 1; ++x) {
                    if (x >= 0 && x < 4 && y >= 0 && y < 4) {
                        int neighbor = values[y * 4 + x];
                        sum += neighbor * neighbor;
                    }
                }
            }
            value /= sqrt(1.0 + sum / (32.0 * 9.0));
        }
        expected[i] = (uint8_t)lrint(value);
    }
    memcpy(in, values, ELEMENTS);
    memset(lut_map, 0, LUT_SIZE);
    memcpy(lut_map, lut_data, sizeof(lut_data));
    etna_bo_cpu_fini(lut);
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
    etna_cmd_stream_ref_bo(stream, lut, ETNA_RELOC_READ);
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
    for (unsigned i = 0; i < sizeof(expected); ++i) {
        if (out[i] != expected[i])
            ++mismatched;
        printf("output[%u]=%u expected=%u\n", i, out[i], expected[i]);
    }
    for (unsigned i = sizeof(expected); i < PAGE; ++i)
        tail_changed += out[i] != 0xa5;
    printf("mode=lrn-%s elements=16 mismatched=%u tail_changed=%u\n",
           normalize ? "normalize" : half ? "half" : "identity", mismatched, tail_changed);
    etna_bo_cpu_fini(output);
    etna_cmd_stream_del(stream);
    etna_bo_del(lut);
    etna_bo_del(output);
    etna_bo_del(input);
    etna_bo_del(config);
    etna_pipe_del(pipe);
    etna_gpu_del(gpu);
    etna_device_del(dev);
    close(fd);
    return mismatched || tail_changed ? 1 : 0;
}
