/* Stub: copies the first MODEL_OUTPUT_BYTES of the input to the output. */
#include "model.h"

static int8_t arena[MODEL_ARENA_BYTES];

void model_run(const int8_t *input, int8_t *output)
{
    int i;
    for (i = 0; i < MODEL_OUTPUT_BYTES; i++) arena[i] = input[i];
    for (i = 0; i < MODEL_OUTPUT_BYTES; i++) output[i] = arena[i];
}
