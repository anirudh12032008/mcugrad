/* mcugrad generated test-set interface.
 *
 * The compiler emits:
 *   testset.h -- #define TESTSET_N <n>
 *   testset.c -- the two const arrays below (const -> stays in flash / XIP)
 *
 * Images are already quantised int8 NHWC, exactly what model_run() consumes.
 */
#ifndef MCUGRAD_TESTSET_API_H
#define MCUGRAD_TESTSET_API_H

#include <stdint.h>
#include "model_api.h"
#include "testset.h"

#ifndef TESTSET_N
#error "testset.h must define TESTSET_N"
#endif

extern const int8_t  testset_images[TESTSET_N][MODEL_INPUT_BYTES];
extern const uint8_t testset_labels[TESTSET_N];

#endif
