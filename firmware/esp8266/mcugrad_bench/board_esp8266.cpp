/* ESP8266 (Arduino core 3.x) platform hooks for the mcugrad benchmark (firmware/common).
 * Built by bench/device_run_esp8266.py with firmware/common and the model dir on the -I path.
 * Plain .cpp, not the .ino: the .ino prototype generator mangles extern "C" blocks. */
#include <Arduino.h>
#include <stdarg.h>
#include <cont.h>
extern "C" {
#include "platform.h"
#include "model_api.h"
#include "testset_api.h"
}

extern "C" {
extern char _data_start, _data_end, _bss_start, _bss_end;   /* eagle.app.v6.common.ld.h */

int8_t bench_image_buf[MODEL_INPUT_BYTES] __attribute__((aligned(4)));

/* Called once per image before the timer: flash -> RAM copy (aligned word reads) and the
 * watchdog feed (5 x 1000 inferences with no yield would trip the ~3 s soft WDT). */
void bench_fetch_image(int i)
{
    memcpy_P(bench_image_buf, testset_images[i], MODEL_INPUT_BYTES);
    ESP.wdtFeed();
}

uint32_t bench_cycles(void)   { return ESP.getCycleCount(); }   /* Xtensa CCOUNT */
uint64_t bench_micros(void)   { return micros64(); }
uint32_t bench_clock_hz(void) { return (uint32_t)ESP.getCpuFreqMHz() * 1000000u; }

void bench_print(const char *fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n > 0) Serial.write(buf, n < (int)sizeof buf ? (size_t)n : sizeof buf - 1);
}

size_t bench_static_ram_bytes(void)
{
    return (size_t)(&_data_end - &_data_start) + (size_t)(&_bss_end - &_bss_start);
}

size_t bench_flash_bytes(void) { return ESP.getSketchSize(); }

/* setup()/loop() run on the core's 4 KB "cont" stack, painted with CONT_STACKGUARD at boot;
 * ESP.getFreeContStack() counts the untouched words from the bottom. */
static size_t stack_used(void) { return CONT_STACKSIZE - ESP.getFreeContStack(); }
static size_t s_boot_hw;   /* whole-boot high water, kept across the pre-warm-up repaint */

size_t bench_stack_high_water_bytes(void)
{
    size_t now = stack_used();
    return now > s_boot_hw ? now : s_boot_hw;
}
void bench_stack_repaint(void)
{
    s_boot_hw = stack_used();
    ESP.resetFreeContStack();   /* repaints below sp - 64 B */
}
size_t bench_stack_infer_bytes(void) { return stack_used(); }

void bench_mark(int level) { (void)level; }
const char *bench_marker_pin(void) { return "none"; }

/* CPU clock measured, not configured: CCOUNT ticks over >= 100 ms of micros64() (system timer
 * from the crystal, independent of the CPU PLL setting). */
static uint32_t s_clock_measured_khz;
uint32_t bench_clock_measured_khz(void) { return s_clock_measured_khz; }
}

static void measure_clock(void)
{
    uint32_t c0 = ESP.getCycleCount();
    uint64_t t0 = micros64(), t1;
    do {
        t1 = micros64();
    } while (t1 - t0 < 100000);
    uint32_t c1 = ESP.getCycleCount();
    s_clock_measured_khz = (uint32_t)((uint64_t)(c1 - c0) * 1000u / (t1 - t0));
}

void setup()
{
    Serial.begin(115200);
    delay(500);
    bench_print("\nMCUGRAD_RESULT heap_free_bytes=%lu\n", (unsigned long)ESP.getFreeHeap());
    measure_clock();
    mcugrad_bench_run();
    Serial.flush();
}

void loop() { delay(1000); }
