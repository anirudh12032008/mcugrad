/* RP2040 (Cortex-M0+) platform hooks for the mcugrad benchmark. */
#include <stdarg.h>
#include <stdio.h>
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "hardware/clocks.h"
#include "hardware/gpio.h"
#include "hardware/structs/sio.h"
#include "platform.h"

/* pico-sdk memmap_default.ld symbols */
extern char __data_start__, __bss_end__;             /* .data .. .bss end in RAM */
extern char __flash_binary_start, __flash_binary_end;
extern char __StackBottom, __StackTop;               /* core0 stack (SCRATCH_Y) */

#define STACK_PAINT_MARGIN 128   /* leave the live frames of main() alone */

/* M0+ has no DWT cycle counter: derive cycles from the 1 MHz timer * MHz. */
uint32_t bench_cycles(void)
{
    return (uint32_t)(time_us_64() * (clock_get_hz(clk_sys) / 1000000u));
}
uint64_t bench_micros(void)   { return time_us_64(); }
uint32_t bench_clock_hz(void) { return clock_get_hz(clk_sys); }

void bench_print(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}

size_t bench_static_ram_bytes(void) { return (size_t)(&__bss_end__ - &__data_start__); }
size_t bench_flash_bytes(void)      { return (size_t)(&__flash_binary_end - &__flash_binary_start); }

/* High water before the pre-warm-up repaint (which erases the paint below it): kept so that
 * stack_high_water_bytes stays whole-boot (stdio init, TFLM AllocateTensors), as in harness v1. */
static size_t s_boot_hw;

size_t bench_stack_high_water_bytes(void)
{
    size_t total = (size_t)(&__StackTop - &__StackBottom);
    size_t untouched = bench_stack_untouched(&__StackBottom, &__StackTop);
    if (untouched == 0) bench_print("MCUGRAD_WARN stack overflowed below __StackBottom\n");
    return total - untouched > s_boot_hw ? total - untouched : s_boot_hw;
}

static char *s_repaint_hi;   /* top of the last repaint: stack_infer_bytes counts up to here */

/* Called by the bench loop just before the warm-up: everything below this frame is dead. */
__attribute__((noinline)) void bench_stack_repaint(void)
{
    s_boot_hw = bench_stack_high_water_bytes();   /* before painting */
    s_repaint_hi = (char *)__builtin_frame_address(0) - STACK_PAINT_MARGIN;
    bench_stack_paint(&__StackBottom, s_repaint_hi);
}

/* From the deepest byte touched since the repaint up to __StackTop, the same reference point as
 * stack_high_water_bytes, so the two keys are comparable (infer <= high water). */
size_t bench_stack_infer_bytes(void)
{
    if (!s_repaint_hi) return 0;
    return (size_t)(&__StackTop - &__StackBottom) - bench_stack_untouched(&__StackBottom, s_repaint_hi);
}

/* Energy marker on GP15 (docs/DECISIONS.md 2026-10-10, item 5): two SIO register writes. */
#define MARK_PIN 15
void bench_mark(int level)
{
    if (level) sio_hw->gpio_set = 1u << MARK_PIN;
    else       sio_hw->gpio_clr = 1u << MARK_PIN;
}
const char *bench_marker_pin(void) { return "GP15"; }

/* clk_sys counted by the frequency counter against the 12 MHz crystal reference, independent of
 * the clock_get_hz() bookkeeping behind clock_hz. */
uint32_t bench_clock_measured_khz(void)
{
    return frequency_count_khz(CLOCKS_FC0_SRC_VALUE_CLK_SYS);
}

int main(void)
{
    /* Paint the unused stack first, while main()'s frame is the only live one. */
    bench_stack_paint(&__StackBottom, (char *)__builtin_frame_address(0) - STACK_PAINT_MARGIN);

    gpio_init(MARK_PIN);   /* marker low from boot */
    gpio_set_dir(MARK_PIN, GPIO_OUT);
    gpio_put(MARK_PIN, 0);

    set_sys_clock_khz(125000, true);
    stdio_init_all();
    sleep_ms(2000);   /* give the host a moment to open the USB CDC / UART port */

    mcugrad_bench_run();

    while (true) sleep_ms(1000);   /* keep the port open; results already printed */
}
