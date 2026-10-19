/* TFLite Micro baseline benchmark (M8).
 *
 * Drop-in replacement for firmware/common/bench_main.c: same loop, same
 * `MCUGRAD_RESULT key=value` lines (firmware/parse_uart.py parses both unchanged), same
 * board hooks from firmware/common/platform.h -- so firmware/common/host_main.c,
 * firmware/rp2040/main.c and firmware/esp32s3/main/main.c are reused as-is and only the
 * inference call differs. It also defines bench_stack_paint / bench_stack_untouched,
 * which normally live in bench_main.c (not linked here).
 *
 * The model comes from bench/export_tflite.py:
 *   -DTFLM_MODEL_H='"<model>_model.h"'    flatbuffer bytes + MODEL_* macros + TFLM_OPS list
 * The test set is firmware/generated/<model>/testset.{h,c} -- the SAME files the mcugrad
 * build compiles (put that directory on the include path).
 */
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

extern "C" {
#include "platform.h"
#include "bench_hash.h"
}

#ifndef TFLM_MODEL_H
#define TFLM_MODEL_H "mnist_cnn_model.h"
#endif
#include TFLM_MODEL_H
extern "C" {
#include "testset_api.h"   /* firmware/common; pulls firmware/generated/<model>/testset.h */
}

#define STACK_PATTERN 0xA5A5A5A5u
#define BENCH_HARNESS_VERSION 2 /* same as bench_main.c */
#ifndef TFLM_KERNELS_NAME /* set from TFLM_KERNELS by firmware/tflm/{rp2040,esp32s3}/CMakeLists.txt */
#define TFLM_KERNELS_NAME "unknown"
#endif
/* Same protocol as firmware/common/bench_main.c: the whole test set is timed BENCH_RUNS
 * times after one untimed warm-up; accuracy from run 0; the reported median is the median
 * over runs of each run's per-image median (results/schema.md). */
#ifndef BENCH_RUNS
#define BENCH_RUNS 5
#endif

namespace {

alignas(16) uint8_t g_arena[TFLM_ARENA_BYTES];
uint32_t g_cycles[TESTSET_N];
uint32_t g_us[TESTSET_N];
uint32_t g_run_med_cycles[BENCH_RUNS];
uint32_t g_run_med_us[BENCH_RUNS];

int cmp_u32(const void *a, const void *b) {
  uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return (x > y) - (x < y);
}

uint32_t median_sorted(const uint32_t *v, int n) {
  return (n & 1) ? v[n / 2] : (uint32_t)(((uint64_t)v[n / 2 - 1] + v[n / 2]) / 2);
}

/* Sorts v in place (order no longer needed) and returns its median. */
uint32_t sort_median(uint32_t *v, int n) {
  qsort(v, (size_t)n, sizeof v[0], cmp_u32);
  return median_sorted(v, n);
}

/* Byte-for-byte the same reduction/format as firmware/common/bench_main.c: per-image spread
 * within the last run (whose median completes run_med[]), then the median over runs. */
void stats(const char *key, uint32_t *last, int n, uint32_t *run_med, int runs) {
  uint64_t sum = 0;
  for (int i = 0; i < n; i++) sum += last[i];
  run_med[runs - 1] = sort_median(last, n);
  bench_print("MCUGRAD_RESULT %s_min=%lu\n", key, (unsigned long)last[0]);
  bench_print("MCUGRAD_RESULT %s_mean=%lu\n", key, (unsigned long)(sum / (uint64_t)n));
  bench_print("MCUGRAD_RESULT %s_max=%lu\n", key, (unsigned long)last[n - 1]);
  bench_print("MCUGRAD_RESULT %s_run_medians=", key);
  for (int i = 0; i < runs; i++) bench_print("%s%lu", i ? "," : "", (unsigned long)run_med[i]);
  bench_print("\n");
  bench_print("MCUGRAD_RESULT %s_median=%lu\n", key, (unsigned long)sort_median(run_med, runs));
}

int argmax8(const int8_t *v, int n) {
  int best = 0;
  for (int i = 1; i < n; i++)
    if (v[i] > v[best]) best = i;
  return best;
}

}  // namespace

extern "C" {

void bench_stack_paint(void *lo, void *hi) {
  uint32_t *p = (uint32_t *)lo;
  while ((char *)p + 4 <= (char *)hi) *p++ = STACK_PATTERN;
}

size_t bench_stack_untouched(const void *lo, const void *hi) {
  const uint32_t *p = (const uint32_t *)lo;
  while ((const char *)p + 4 <= (const char *)hi && *p == STACK_PATTERN) p++;
  return (size_t)((const char *)p - (const char *)lo);
}

void mcugrad_bench_run(void) {
  bench_print("MCUGRAD_BEGIN\n");
  bench_print("MCUGRAD_RESULT board=%s\n", BENCH_BOARD);
  bench_print("MCUGRAD_RESULT model=%s\n", MODEL_NAME);
  bench_print("MCUGRAD_RESULT quant=%s\n", MODEL_QUANT);
  bench_print("MCUGRAD_RESULT runtime=tflm\n");
  bench_print("MCUGRAD_RESULT clock_hz=%lu\n", (unsigned long)bench_clock_hz());

  const tflite::Model *model = tflite::GetModel(tflm_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    bench_print("MCUGRAD_ERROR schema_version=%lu expected=%lu\n",
                (unsigned long)model->version(), (unsigned long)TFLITE_SCHEMA_VERSION);
    return;
  }

  /* Exactly the builtins this model uses; the list is generated next to the flatbuffer
   * by bench/export_tflite.py, so the TFLM flash figure is not padded with dead kernels. */
  tflite::MicroMutableOpResolver<TFLM_N_OPS> resolver;
#define TFLM_ADD_OP(m)                                     \
  if (resolver.m() != kTfLiteOk) {                         \
    bench_print("MCUGRAD_ERROR resolver=%s\n", #m);        \
    return;                                                \
  }
  TFLM_OPS(TFLM_ADD_OP)
#undef TFLM_ADD_OP

  tflite::MicroInterpreter interpreter(model, resolver, g_arena, sizeof g_arena);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    bench_print("MCUGRAD_ERROR allocate_tensors_failed arena_capacity=%lu\n",
                (unsigned long)sizeof g_arena);
    return;
  }
  TfLiteTensor *in = interpreter.input(0);
  TfLiteTensor *out = interpreter.output(0);
  if (in->type != kTfLiteInt8 || out->type != kTfLiteInt8 ||
      in->bytes != (size_t)MODEL_INPUT_BYTES || out->bytes != (size_t)MODEL_OUTPUT_BYTES) {
    bench_print("MCUGRAD_ERROR io_mismatch in_type=%d in_bytes=%lu out_type=%d out_bytes=%lu\n",
                (int)in->type, (unsigned long)in->bytes, (int)out->type,
                (unsigned long)out->bytes);
    return;
  }

  bench_stack_repaint(); /* stack_infer_bytes covers warm-up + timed passes */
  for (int b = 0; b < MODEL_INPUT_BYTES; b++) in->data.int8[b] = testset_images[0][b];
  interpreter.Invoke(); /* warm-up (XIP cache), untimed */

  int correct = 0, hash_runs_equal = 1;
  uint32_t out_hash = 0;
  for (int r = 0; r < BENCH_RUNS; r++) {
  uint32_t h = BENCH_FNV1A_INIT;
  for (int i = 0; i < TESTSET_N; i++) {
    bench_mark(1);
    uint32_t c0 = bench_cycles();
    uint64_t t0 = bench_micros();
    /* the input copy is timed: both runtimes time flash input -> logits (SPEC section 3.4) */
    for (int b = 0; b < MODEL_INPUT_BYTES; b++) in->data.int8[b] = testset_images[i][b];
    interpreter.Invoke();
    uint64_t t1 = bench_micros();
    uint32_t c1 = bench_cycles();
    bench_mark(0);
    g_cycles[i] = c1 - c0; /* mod 2^32 on purpose */
    g_us[i] = (uint32_t)(t1 - t0);
    h = bench_fnv1a(h, out->data.int8, MODEL_OUTPUT_BYTES); /* outside the timer */
    if (r == 0 && argmax8(out->data.int8, MODEL_OUTPUT_BYTES) == (int)testset_labels[i]) correct++;
#ifdef TFLM_DUMP_ARGMAX
    if (r == 0) {
    /* per-image argmax + the raw int8 logits, so the host comparison against mcugrad's
     * generated C can distinguish "same class" from "bit-identical". */
    bench_print("MCUGRAD_ARGMAX %d %d %d", i, argmax8(out->data.int8, MODEL_OUTPUT_BYTES),
                (int)testset_labels[i]);
    for (int k = 0; k < MODEL_OUTPUT_BYTES; k++)
      bench_print(" %d", (int)out->data.int8[k]);
    bench_print("\n");
    }
#endif
  }
  if (r == 0)
    out_hash = h;
  else if (h != out_hash)
    hash_runs_equal = 0;
  if (r < BENCH_RUNS - 1) { /* last run's arrays stay unsorted for stats() */
    g_run_med_cycles[r] = sort_median(g_cycles, TESTSET_N);
    g_run_med_us[r] = sort_median(g_us, TESTSET_N);
  }
  }
  size_t stack_infer = bench_stack_infer_bytes(); /* before any print */
  bench_print("MCUGRAD_RESULT runs=%d\n", BENCH_RUNS);
  bench_print("MCUGRAD_RESULT n_images=%d\n", TESTSET_N);
  bench_print("MCUGRAD_RESULT correct=%d\n", correct);
  {
    unsigned long acc = (unsigned long)correct * 10000ul / (unsigned long)TESTSET_N;
    bench_print("MCUGRAD_RESULT accuracy=%lu.%04lu\n", acc / 10000, acc % 10000);
  }
  stats("cycles", g_cycles, TESTSET_N, g_run_med_cycles, BENCH_RUNS);
  stats("us", g_us, TESTSET_N, g_run_med_us, BENCH_RUNS);
  bench_print("MCUGRAD_RESULT arena_bytes=%lu\n",
              (unsigned long)interpreter.arena_used_bytes());
  bench_print("MCUGRAD_RESULT arena_capacity_bytes=%lu\n", (unsigned long)sizeof g_arena);
  bench_print("MCUGRAD_RESULT stack_high_water_bytes=%lu\n",
              (unsigned long)bench_stack_high_water_bytes());
  bench_print("MCUGRAD_RESULT static_ram_bytes=%lu\n", (unsigned long)bench_static_ram_bytes());
  {
    size_t fb = bench_flash_bytes();
    if (fb)
      bench_print("MCUGRAD_RESULT flash_bytes=%lu\n", (unsigned long)fb);
    else
      bench_print("MCUGRAD_RESULT flash_bytes=SEE_IDF_SIZE\n");
  }
  bench_print("MCUGRAD_RESULT harness_version=%d\n", BENCH_HARNESS_VERSION);
  bench_print("MCUGRAD_RESULT marker_pin=%s\n", bench_marker_pin());
  bench_print("MCUGRAD_RESULT clock_measured_khz=%lu\n", (unsigned long)bench_clock_measured_khz());
  bench_print("MCUGRAD_RESULT stack_infer_bytes=%lu\n", (unsigned long)stack_infer);
  bench_print("MCUGRAD_RESULT out_hash=%08lx\n", (unsigned long)out_hash);
  bench_print("MCUGRAD_RESULT out_hash_runs_equal=%d\n", hash_runs_equal);
  bench_print("MCUGRAD_RESULT tflm_kernels=%s\n", TFLM_KERNELS_NAME);
  bench_print("MCUGRAD_DONE\n");
}

}  // extern "C"
