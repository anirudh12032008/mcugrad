/* FNV-1a 32-bit, shared by bench_main.c and tflm_main.cc so the device, QEMU and host builds
 * hash the output bytes with the same code (SPEC section 2, leg A: `out_hash`). */
#ifndef MCUGRAD_BENCH_HASH_H
#define MCUGRAD_BENCH_HASH_H

#include <stddef.h>
#include <stdint.h>

#define BENCH_FNV1A_INIT 2166136261u

static inline uint32_t bench_fnv1a(uint32_t h, const void *data, size_t n)
{
    const unsigned char *p = (const unsigned char *)data;
    while (n--) {
        h ^= *p++;
        h *= 16777619u;
    }
    return h;
}

#endif
