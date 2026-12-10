#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PARAM_WORDS (0x200 / 4)
#define PACKED_WORDS 128

/* Enumerate both HAL feature bits without contacting a device. */
static int active_feature;
static unsigned feature_queries;
int gcoHAL_IsFeatureAvailable(void *hal, int feature)
{
    if (hal || (feature != 424 && feature != 435)) {
        fprintf(stderr, "unexpected HAL feature query %p %d\n", hal, feature);
        abort();
    }
    feature_queries++;
    return active_feature & (feature == 424 ? 1 : 2) ? 1 : 0;
}

typedef void (*tp_pack)(void *, const uint32_t *, uint32_t **);

static size_t pack(tp_pack encode, const uint32_t *parameters, uint32_t *output)
{
    uint32_t *end = output;
    encode(NULL, parameters, &end);
    assert(end >= output && end <= output + PACKED_WORDS);
    return end - output;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s libGAL.so 0|1|2|3\n", argv[0]);
        return 2;
    }
    assert(strlen(argv[2]) == 1 && argv[2][0] >= '0' && argv[2][0] <= '3');
    active_feature = argv[2][0] - '0';
    void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    Dl_info info;
    void *symbol = dlsym(handle, "gcoVX_TriggerAccelerator");
    assert(symbol && dladdr(symbol, &info));
    assert((uintptr_t)symbol - (uintptr_t)info.dli_fbase == 0x6db40);
    tp_pack encode = (tp_pack)((uintptr_t)info.dli_fbase + 0x1972e0);

    uint32_t parameters[PARAM_WORDS] = {0}, baseline[PACKED_WORDS];
    size_t count = pack(encode, parameters, baseline);
    assert(feature_queries >= 2 && feature_queries <= 3);
    printf("feature %d: %zu descriptor words\n", active_feature, count);
    for (size_t index = 0; index < PARAM_WORDS; ++index) {
        for (unsigned bit = 0; bit < 32; ++bit) {
            uint32_t data[PACKED_WORDS];
            parameters[index] = UINT32_C(1) << bit;
            size_t size = pack(encode, parameters, data);
            if (size != count)
                continue;
            for (size_t word = 0; word < count; ++word) {
                if (data[word] != baseline[word])
                    printf("offset 0x%03zx bit %2u -> word %2zu mask %08x\n",
                           index * 4, bit, word, data[word] ^ baseline[word]);
            }
        }
        parameters[index] = 0;
    }
    dlclose(handle);
}
