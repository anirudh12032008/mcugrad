/* The generated testset.c, unmodified, with the 784 KB image array moved to flash.
 * GCC merges the section attribute of this earlier declaration into testset.c's definition.
 * ESP8266 flash (irom) allows aligned 32-bit reads only, so bench_fetch_image() copies each
 * image out with memcpy_P. The 1 KB label array stays in DRAM (read byte by byte). */
#include <stdint.h>
#include "model.h"
#include "testset.h"

extern const int8_t testset_images[TESTSET_N][MODEL_INPUT_BYTES]
    __attribute__((section(".irom.text.mcugrad_testset"), aligned(4)));

#include "testset.c"
