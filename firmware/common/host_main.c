/* Host build of the benchmark: `cc -std=c99 -Wall -Wextra -pedantic -I. -Istub \
 *   host_main.c bench_main.c stub/model.c stub/testset.c && ./a.out`
 * Lets the loop + parser be exercised without hardware. Cycles == micros here. */
#include <stdarg.h>
#include <stdio.h>
#include <time.h>
#include "platform.h"

static unsigned char s_fake_stack[4096];

uint64_t bench_micros(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}
uint32_t bench_cycles(void)   { return (uint32_t)bench_micros(); }
uint32_t bench_clock_hz(void) { return 1000000u; }
void bench_print(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}
size_t bench_static_ram_bytes(void) { return 0; }
size_t bench_flash_bytes(void)      { return 0; }
size_t bench_stack_high_water_bytes(void)
{
    return sizeof s_fake_stack - bench_stack_untouched(s_fake_stack, s_fake_stack + sizeof s_fake_stack);
}

/* No marker pin, no independent clock counter, no real stack on the host: fixed no-op values. */
void bench_mark(int level)               { (void)level; }
const char *bench_marker_pin(void)       { return "none"; }
uint32_t bench_clock_measured_khz(void)  { return 0; }
void bench_stack_repaint(void)           {}
size_t bench_stack_infer_bytes(void)     { return 0; }

int main(void)
{
    bench_stack_paint(s_fake_stack, s_fake_stack + sizeof s_fake_stack);
    s_fake_stack[100] = 0;   /* pretend 3996 bytes were used */
    mcugrad_bench_run();
    return 0;
}
