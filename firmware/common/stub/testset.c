/* Stub test set: label == argmax(first 10 bytes), so the stub model scores 4/4. */
#include <stdint.h>
#include "model.h"
#include "testset.h"

const int8_t testset_images[TESTSET_N][MODEL_INPUT_BYTES] = {
    { 9, 0, 0, 0, 0, 0, 0, 0, 0, 0,  1, 2, 3, 4, 5, 6 },
    { 0, 0, 0, 7, 0, 0, 0, 0, 0, 0,  1, 2, 3, 4, 5, 6 },
    { -5, -5, -5, -5, -5, -5, -5, -5, -5, -1,  1, 2, 3, 4, 5, 6 },
    { 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,  1, 2, 3, 4, 5, 6 },
};
const uint8_t testset_labels[TESTSET_N] = { 0, 3, 9, 0 };
