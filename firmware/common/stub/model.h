/* Stub model so the firmware builds before the compiler emits a real model.h/model.c. */
#ifndef MODEL_H
#define MODEL_H
#include <stdint.h>
#define MODEL_NAME         "stub"
#define MODEL_QUANT        "none"
#define MODEL_INPUT_BYTES  16
#define MODEL_OUTPUT_BYTES 10
#define MODEL_ARENA_BYTES  64
#define MODEL_INPUT_ZP     0
#define MODEL_INPUT_SCALE  1.0f
void model_run(const int8_t *input, int8_t *output);
#endif
