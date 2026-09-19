/* mcugrad generated-model interface.
 *
 * The compiler (mcugrad.codegen) emits two files that the firmware links:
 *   model.h  -- the macros below + the model_run() prototype
 *   model.c  -- weights (const -> flash), one static int8 arena, model_run()
 *
 * Contract (model.h MUST define all of these):
 *   MODEL_INPUT_BYTES   int   int8 NHWC input size in bytes (H*W*C)
 *   MODEL_OUTPUT_BYTES  int   int8 logits/probs size = number of classes
 *   MODEL_ARENA_BYTES   int   size of the single static scratch arena in model.c
 *   MODEL_INPUT_ZP      int   input zero point   (docs only, firmware never rescales)
 *   MODEL_INPUT_SCALE   float input scale        (docs only)
 * Optional:
 *   MODEL_NAME          "string"  echoed as MCUGRAD_RESULT model=...
 *   MODEL_QUANT         "string"  echoed as MCUGRAD_RESULT quant=... (e.g. "int8_pc")
 *
 * model_run(): fully synchronous, re-entrant only from one caller, no malloc,
 * no libm, no VLA. `input` is MODEL_INPUT_BYTES int8 (already quantised),
 * `output` receives MODEL_OUTPUT_BYTES int8; argmax(output) is the class.
 */
#ifndef MCUGRAD_MODEL_API_H
#define MCUGRAD_MODEL_API_H

#include <stdint.h>
#include "model.h"

#ifndef MODEL_INPUT_BYTES
#error "model.h must define MODEL_INPUT_BYTES"
#endif
#ifndef MODEL_OUTPUT_BYTES
#error "model.h must define MODEL_OUTPUT_BYTES"
#endif
#ifndef MODEL_ARENA_BYTES
#error "model.h must define MODEL_ARENA_BYTES"
#endif
#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif
#ifndef MODEL_QUANT
#define MODEL_QUANT "int8"
#endif

void model_run(const int8_t *input, int8_t *output);

#endif
