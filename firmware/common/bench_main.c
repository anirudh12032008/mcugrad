/* Portable benchmark loop: runs the generated model over the flash-resident
 * test set and prints a machine-parseable summary (see firmware/parse_uart.py). */
#include <stdint.h>
#include <stdlib.h>
#include "platform.h"
#include "model_api.h"
#include "testset_api.h"
#include "bench_hash.h"

#define STACK_PATTERN 0xA5A5A5A5u
/* 2: bench_mark, out_hash, stack_infer_bytes, clock_measured_khz (fin-m2 harness freeze) */
#define BENCH_HARNESS_VERSION 2
/* MLPerf Tiny-style protocol: the whole test set is timed BENCH_RUNS times and the reported
 * median is the median over runs of each run's per-image median (see results/schema.md). */
#ifndef BENCH_RUNS
#define BENCH_RUNS 5
#endif

/* Boards whose test set is not byte-addressable (ESP8266: flash allows aligned 32-bit reads
 * only) define BENCH_FETCH_IMAGE: the board copies image i into bench_image_buf before the
 * timer starts. Everywhere else the model reads the test set in place. */
#ifdef BENCH_FETCH_IMAGE
extern int8_t bench_image_buf[MODEL_INPUT_BYTES];
void bench_fetch_image(int i);
#define BENCH_IMAGE(i) bench_image_buf
#else
#define BENCH_IMAGE(i) testset_images[i]
#endif

static uint32_t s_cycles[TESTSET_N];
static uint32_t s_us[TESTSET_N];
static int8_t   s_out[MODEL_OUTPUT_BYTES];
static uint32_t s_run_med_cycles[BENCH_RUNS];
static uint32_t s_run_med_us[BENCH_RUNS];

void bench_stack_paint(void *lo, void *hi)
{
    uint32_t *p = (uint32_t *)lo;
    while ((char *)p + 4 <= (char *)hi) *p++ = STACK_PATTERN;
}

size_t bench_stack_untouched(const void *lo, const void *hi)
{
    const uint32_t *p = (const uint32_t *)lo;
    while ((const char *)p + 4 <= (const char *)hi && *p == STACK_PATTERN) p++;
    return (size_t)((const char *)p - (const char *)lo);
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static uint32_t median_sorted(const uint32_t *v, int n)
{
    return (n & 1) ? v[n / 2] : (uint32_t)(((uint64_t)v[n / 2 - 1] + v[n / 2]) / 2);
}

/* Sorts v in place (order no longer needed) and returns its median. */
static uint32_t sort_median(uint32_t *v, int n)
{
    qsort(v, (size_t)n, sizeof v[0], cmp_u32);
    return median_sorted(v, n);
}

/* Per-image spread within the last run (whose median completes run_med[]), then the
 * median over runs of the per-run medians. Sorts last[] and run_med[] in place. */
static void stats(const char *key, uint32_t *last, int n, uint32_t *run_med, int runs)
{
    uint64_t sum = 0;
    int i;
    for (i = 0; i < n; i++) sum += last[i];
    run_med[runs - 1] = sort_median(last, n);
    bench_print("MCUGRAD_RESULT %s_min=%lu\n",  key, (unsigned long)last[0]);
    bench_print("MCUGRAD_RESULT %s_mean=%lu\n", key, (unsigned long)(sum / (uint64_t)n));
    bench_print("MCUGRAD_RESULT %s_max=%lu\n",  key, (unsigned long)last[n - 1]);
    bench_print("MCUGRAD_RESULT %s_run_medians=", key);
    for (i = 0; i < runs; i++) bench_print("%s%lu", i ? "," : "", (unsigned long)run_med[i]);
    bench_print("\n");
    bench_print("MCUGRAD_RESULT %s_median=%lu\n", key, (unsigned long)sort_median(run_med, runs));
}

static int argmax8(const int8_t *v, int n)
{
    int best = 0, i;
    for (i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

void mcugrad_bench_run(void)
{
    int i, r, correct = 0, hash_runs_equal = 1;
    uint32_t out_hash = 0;
    size_t stack_infer;

    bench_print("MCUGRAD_BEGIN\n");
    bench_print("MCUGRAD_RESULT board=%s\n", BENCH_BOARD);
    bench_print("MCUGRAD_RESULT model=%s\n", MODEL_NAME);
    bench_print("MCUGRAD_RESULT quant=%s\n", MODEL_QUANT);
    bench_print("MCUGRAD_RESULT clock_hz=%lu\n", (unsigned long)bench_clock_hz());

    bench_stack_repaint();                 /* stack_infer_bytes covers warm-up + timed passes */
#ifdef BENCH_FETCH_IMAGE
    bench_fetch_image(0);
#endif
    model_run(BENCH_IMAGE(0), s_out);      /* warm-up (XIP cache), untimed */

    for (r = 0; r < BENCH_RUNS; r++) {
        uint32_t h = BENCH_FNV1A_INIT;
        for (i = 0; i < TESTSET_N; i++) {
#ifdef BENCH_FETCH_IMAGE
            bench_fetch_image(i);                  /* untimed */
#endif
            bench_mark(1);
            uint32_t c0 = bench_cycles();
            uint64_t t0 = bench_micros();
            model_run(BENCH_IMAGE(i), s_out);
            uint64_t t1 = bench_micros();
            uint32_t c1 = bench_cycles();
            bench_mark(0);
            s_cycles[i] = c1 - c0;                 /* mod 2^32 on purpose */
            s_us[i]     = (uint32_t)(t1 - t0);
            h = bench_fnv1a(h, s_out, MODEL_OUTPUT_BYTES);   /* outside the timer */
            if (r == 0 && argmax8(s_out, MODEL_OUTPUT_BYTES) == (int)testset_labels[i]) correct++;
#ifdef BENCH_DUMP_ARGMAX
            /* per-image argmax + raw int8 logits (outside the timed region), the same line
             * tflm_main.cc prints under TFLM_DUMP_ARGMAX: bench/run_emulated.py compares
             * them image by image against the host build. Off by default. */
            if (r == 0) {
                int k;
                bench_print("MCUGRAD_ARGMAX %d %d %d", i, argmax8(s_out, MODEL_OUTPUT_BYTES),
                            (int)testset_labels[i]);
                for (k = 0; k < MODEL_OUTPUT_BYTES; k++) bench_print(" %d", (int)s_out[k]);
                bench_print("\n");
            }
#endif
        }
        if (r == 0) out_hash = h;
        else if (h != out_hash) hash_runs_equal = 0;
        if (r < BENCH_RUNS - 1) {                  /* last run's arrays stay unsorted for stats() */
            s_run_med_cycles[r] = sort_median(s_cycles, TESTSET_N);
            s_run_med_us[r]     = sort_median(s_us, TESTSET_N);
        }
    }
    stack_infer = bench_stack_infer_bytes();       /* before any print */
    bench_print("MCUGRAD_RESULT runs=%d\n", BENCH_RUNS);
    bench_print("MCUGRAD_RESULT n_images=%d\n", TESTSET_N);
    bench_print("MCUGRAD_RESULT correct=%d\n", correct);
    /* integer 4-decimal accuracy: avoids float printf on targets where it is stubbed */
    {
        unsigned long acc = (unsigned long)correct * 10000ul / (unsigned long)TESTSET_N;
        bench_print("MCUGRAD_RESULT accuracy=%lu.%04lu\n", acc / 10000, acc % 10000);
    }
    stats("cycles", s_cycles, TESTSET_N, s_run_med_cycles, BENCH_RUNS);
    stats("us", s_us, TESTSET_N, s_run_med_us, BENCH_RUNS);
    bench_print("MCUGRAD_RESULT arena_bytes=%d\n", MODEL_ARENA_BYTES);
    bench_print("MCUGRAD_RESULT stack_high_water_bytes=%lu\n", (unsigned long)bench_stack_high_water_bytes());
    bench_print("MCUGRAD_RESULT static_ram_bytes=%lu\n", (unsigned long)bench_static_ram_bytes());
    {
        size_t fb = bench_flash_bytes();
        if (fb) bench_print("MCUGRAD_RESULT flash_bytes=%lu\n", (unsigned long)fb);
        else    bench_print("MCUGRAD_RESULT flash_bytes=SEE_IDF_SIZE\n");
    }
    bench_print("MCUGRAD_RESULT harness_version=%d\n", BENCH_HARNESS_VERSION);
    bench_print("MCUGRAD_RESULT marker_pin=%s\n", bench_marker_pin());
    bench_print("MCUGRAD_RESULT clock_measured_khz=%lu\n", (unsigned long)bench_clock_measured_khz());
    bench_print("MCUGRAD_RESULT stack_infer_bytes=%lu\n", (unsigned long)stack_infer);
    bench_print("MCUGRAD_RESULT out_hash=%08lx\n", (unsigned long)out_hash);
    bench_print("MCUGRAD_RESULT out_hash_runs_equal=%d\n", hash_runs_equal);
    bench_print("MCUGRAD_DONE\n");
}
