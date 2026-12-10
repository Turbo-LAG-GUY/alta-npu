/* Small TP transpose and max pooling probes. Descriptor layout follows Mesa's etnaviv_ml_tp.c. */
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

enum { WIDTH = 8, HEIGHT = 4, CHANNELS = 4, ELEMENTS = WIDTH * HEIGHT * CHANNELS, PAGE = 4096 };
enum { TP_UINT8 = 0, TP_INT16 = 4 };
enum { CONFIG_WORDS = 31, INPUT_ADDRESS = 10, OUTPUT_ADDRESS = 13 };

static void make_descriptor(uint32_t config[CONFIG_WORDS], unsigned format)
{
    memset(config, 0, CONFIG_WORDS * sizeof(*config));
    config[0] = CHANNELS;
    config[1] = HEIGHT | (WIDTH << 16);
    config[2] = CHANNELS;
    config[3] = HEIGHT * CHANNELS;
    config[5] = (CHANNELS - 1) | ((HEIGHT - 1) << 16);
    /* Input in global memory, integer-to-float and float-to-integer enables. */
    config[6] = (1u << 3) | (1u << 4) | (1u << 29);
    config[8] = config[9] = 1 | (HEIGHT << 16);
    /* Output in global memory, input and output formats and last descriptor. */
    config[12] = (1u << 1) | (format << 18) | (format << 21) | (1u << 31);
    config[14] = 1;
    config[15] = WIDTH * HEIGHT;
    config[16] = HEIGHT | (CHANNELS << 16);
    config[17] = HEIGHT;
    config[19] = WIDTH | (1 << 16);
    config[22] = 1 | (1 << 16);
    config[24] = (1 << 1) | (1 << 3);
    config[26] = config[28] = UINT32_MAX >> 6;
}

/* Vendor single-plane 8x4 to 7x3, 2x2 VALID stride-one template. */
static void make_maxpool_descriptor(uint32_t config[CONFIG_WORDS])
{
    make_descriptor(config, TP_UINT8);
    config[0] = WIDTH;
    config[1] = HEIGHT | (1 << 16);
    config[2] = WIDTH;
    config[3] = WIDTH * HEIGHT;
    config[5] = (WIDTH - 1) | ((HEIGHT - 1) << 16);
    /* Horizontal/vertical max mode 1, with two taps (count encoded as taps - 1). */
    config[6] |= (1 << 6) | (1 << 9) | (1 << 16) | (1 << 19);
    config[8] = 64 | (17 << 16);
    config[9] = 63 | (16 << 16);
    config[12] |= (1 << 2) | (1 << 3);
    config[14] = 0;
    config[15] = 1;
    config[16] = 1;
    config[17] = WIDTH - 1;
    config[18] = 63;
    config[19] = 1 << 16;
    config[20] = 112;
    config[23] = (WIDTH - 1) * (HEIGHT - 1);
}

static void emit_state(struct etna_cmd_stream *stream, unsigned reg, uint32_t value)
{
    etna_cmd_stream_emit(stream, VIV_FE_LOAD_STATE_HEADER_OP_LOAD_STATE |
                              VIV_FE_LOAD_STATE_HEADER_COUNT(1) |
                              VIV_FE_LOAD_STATE_HEADER_OFFSET(reg >> 2));
    etna_cmd_stream_emit(stream, value);
}

static int16_t input_value(unsigned index)
{
    static const int16_t extremes[] = { INT16_MIN, INT16_MAX, -256, 256, -257, 257, 0, -1 };
    if (index < sizeof(extremes) / sizeof(extremes[0]))
        return extremes[index];
    return (int16_t)(index * 1201u + 811u);
}

int main(int argc, char **argv)
{
    bool dry = argc == 3 && !strcmp(argv[1], "--dry-run");
    const char *mode = dry ? argv[2] : argc == 2 ? argv[1] : "";
    bool pooling = !strcmp(mode, "maxpool");
    if (strcmp(mode, "uint8") && strcmp(mode, "int16") && !pooling) {
        fprintf(stderr, "usage: %s [--dry-run] uint8|int16|maxpool\n", argv[0]);
        return 2;
    }
    bool wide = !strcmp(mode, "int16");
    unsigned size = wide ? 2 : 1;
    uint32_t descriptor[CONFIG_WORDS];
    if (pooling)
        make_maxpool_descriptor(descriptor);
    else
        make_descriptor(descriptor, wide ? TP_INT16 : TP_UINT8);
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
    if (!pipe || !config || !input || !output) { fprintf(stderr, "allocation failed\n"); return 2; }
    uint8_t *in = etna_bo_map(input), *out = etna_bo_map(output);
    void *descriptor_map = etna_bo_map(config);
    if (!in || !out || !descriptor_map) { fprintf(stderr, "mapping failed\n"); return 2; }
    descriptor[INPUT_ADDRESS] = etna_bo_gpu_va(input);
    descriptor[OUTPUT_ADDRESS] = etna_bo_gpu_va(output);
    if (etna_bo_cpu_prep(config, DRM_ETNA_PREP_WRITE) ||
        etna_bo_cpu_prep(input, DRM_ETNA_PREP_WRITE) ||
        etna_bo_cpu_prep(output, DRM_ETNA_PREP_WRITE)) {
        fprintf(stderr, "CPU prep failed\n"); return 2;
    }
    memset(descriptor_map, 0, PAGE);
    memcpy(descriptor_map, descriptor, sizeof(descriptor));
    memset(in, 0x3c, PAGE);
    memset(out, 0xa5, PAGE);
    for (unsigned i = 0; i < ELEMENTS; ++i) {
        if (wide)
            ((int16_t *)in)[i] = input_value(i);
        else
            in[i] = (uint8_t)input_value(i + 8);
    }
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
    unsigned elements = pooling ? (WIDTH - 1) * (HEIGHT - 1) : ELEMENTS;
    if (pooling) {
        for (unsigned y = 0; y < HEIGHT - 1; ++y) {
            for (unsigned x = 0; x < WIDTH - 1; ++x) {
                uint8_t expected = 0;
                for (unsigned row = 0; row < 2; ++row)
                    for (unsigned col = 0; col < 2; ++col) {
                        uint8_t tap = (uint8_t)input_value((y + row) * WIDTH + x + col + 8);
                        if (tap > expected)
                            expected = tap;
                    }
                unsigned dst = y * (WIDTH - 1) + x;
                if (out[dst] != expected && mismatched++ < 8)
                    fprintf(stderr, "output[%u]: got %u, expected %u\n", dst, out[dst], expected);
            }
        }
    } else for (unsigned y = 0; y < HEIGHT; ++y) {
        for (unsigned x = 0; x < WIDTH; ++x) {
            for (unsigned c = 0; c < CHANNELS; ++c) {
                unsigned src = (x * HEIGHT + y) * CHANNELS + c;
                unsigned dst = (c * WIDTH + x) * HEIGHT + y;
                int expected = wide ? input_value(src) : (uint8_t)input_value(src + 8);
                int actual = wide ? ((const int16_t *)out)[dst] : out[dst];
                if (actual != expected && mismatched++ < 8)
                    fprintf(stderr, "output[%u]: got %d, expected %d\n", dst, actual, expected);
            }
        }
    }
    for (unsigned i = elements * size; i < PAGE; ++i)
        tail_changed += out[i] != 0xa5;
    printf("mode=%s elements=%u mismatched=%u tail_changed=%u\n", mode, elements, mismatched, tail_changed);
    etna_bo_cpu_fini(output);
    etna_cmd_stream_del(stream);
    etna_bo_del(output);
    etna_bo_del(input);
    etna_bo_del(config);
    etna_pipe_del(pipe);
    etna_gpu_del(gpu);
    etna_device_del(dev);
    close(fd);
    return mismatched || tail_changed ? 1 : 0;
}
