/* Reproduce one eight-byte ROI record with the vendor's CPU packer. */
#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const void *source_view;
static const void *output_view;
static float roi[] = {1, 1, 4, 4};
static uint8_t record[8];

int vxoTensor_GetTensorViewMemory(void *tensor, void **cpu, void *device)
{
    assert(cpu && !device);
    assert(tensor == source_view || tensor == output_view);
    *cpu = tensor == source_view ? (void *)roi : record;
    return 0;
}

float vxnneGetData(unsigned type, unsigned index, const float *data, int fractional)
{
    (void)type;
    (void)fractional;
    assert(index < sizeof(roi) / sizeof(roi[0]));
    return data[index];
}

float vxnneGetDataExt(unsigned type, unsigned stride, unsigned index,
                      const void *data, unsigned fractional, unsigned quantization, float scale)
{
    (void)type; (void)stride; (void)index; (void)data;
    (void)fractional; (void)quantization; (void)scale;
    return -1.0f;
}

static void u32(uint8_t *dst, unsigned offset, uint32_t value)
{
    memcpy(dst + offset, &value, sizeof(value));
}

static void ptr(uint8_t *dst, unsigned offset, void *value)
{
    memcpy(dst + offset, &value, sizeof(value));
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s /path/to/libOpenVX.so\n", argv[0]);
        return 2;
    }
    void *sdk = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!sdk) {
        fprintf(stderr, "%s\n", dlerror());
        return 2;
    }
    int (*pack)(void *) = dlsym(sdk, "vxnneExecuteSWROIRect2ROIList");
    assert(pack);

    uint8_t op[0x1f78] = {0};
    uint8_t input[0x188] = {0}, output[0x188] = {0}, batches[0x188] = {0};
    uint8_t input_storage[0x488] = {0}, batch_storage[0x488] = {0};
    uint8_t scale_arg[0xb8] = {0}, height_arg[0xb8] = {0}, width_arg[0xb8] = {0};
    float scale = 1.0f;
    uint32_t pooled_height = 2, pooled_width = 2;
    uint8_t staging[8] = {0};
    source_view = input;
    output_view = output;

    ptr(op, 0x1f40, input);
    ptr(op, 0x1f48, batches);
    ptr(op, 0x1f58, scale_arg);
    ptr(op, 0x1f60, height_arg);
    ptr(op, 0x1f68, width_arg);
    ptr(op, 0x1f70, output);
    ptr(scale_arg, 0xb0, &scale);
    ptr(height_arg, 0xb0, &pooled_height);
    ptr(width_arg, 0xb0, &pooled_width);
    ptr(input, 0xf0, input_storage);
    ptr(batches, 0xf0, batch_storage);
    ptr(input_storage, 0x480, staging);
    u32(input, 0xcc, 4); /* Four coordinates per rectangle. */
    u32(input, 0xd0, 1); /* One rectangle. */
    u32(input, 0x17c, sizeof(float));
    u32(output, 0xc4, sizeof(record));
    u32(output, 0x17c, 1);

    assert(pack(op) == 0);
    const uint8_t expected[] = {1, 1, 1, 0, 0, 2, 0, 2};
    for (size_t i = 0; i < sizeof(record); ++i)
        printf("%s%02x", i ? " " : "", record[i]);
    puts("");
    assert(!memcmp(record, expected, sizeof(record)));
    dlclose(sdk);
}
