/* ESP32-S3 (ESP-IDF v5.x) platform hooks for the mcugrad benchmark. */
#include <stdarg.h>
#include <stdio.h>
#include "sdkconfig.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#include "esp_timer.h"
#include "esp_private/esp_clk.h"
#include "esp_ota_ops.h"
#include "esp_image_format.h"
#include "esp_heap_caps.h"
#include "platform.h"

/* ESP-IDF linker symbols (also referenced by components/esp_system/startup.c) */
extern char _data_start, _data_end, _bss_start, _bss_end;

uint32_t bench_cycles(void)   { return (uint32_t)esp_cpu_get_cycle_count(); }
uint64_t bench_micros(void)   { return (uint64_t)esp_timer_get_time(); }
uint32_t bench_clock_hz(void) { return (uint32_t)esp_clk_cpu_freq(); }

void bench_print(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}

size_t bench_static_ram_bytes(void)
{
    return (size_t)(&_data_end - &_data_start) + (size_t)(&_bss_end - &_bss_start);
}

size_t bench_flash_bytes(void)
{
    const esp_partition_t *part = esp_ota_get_running_partition();
    esp_image_metadata_t meta;
    esp_partition_pos_t pos;
    if (!part) return 0;
    pos.offset = part->address;
    pos.size   = part->size;
    if (esp_image_verify(ESP_IMAGE_VERIFY_SILENT, &pos, &meta) != ESP_OK) return 0;
    return (size_t)meta.image_len;
}

/* FreeRTOS pre-fills the task stack with 0xA5 and tracks the minimum free space;
 * on ESP-IDF's port uxTaskGetStackHighWaterMark() is in bytes. */
size_t bench_stack_high_water_bytes(void)
{
    return (size_t)CONFIG_ESP_MAIN_TASK_STACK_SIZE - (size_t)uxTaskGetStackHighWaterMark(NULL);
}

void app_main(void)
{
    vTaskDelay(pdMS_TO_TICKS(500));
    bench_print("MCUGRAD_RESULT heap_free_bytes=%lu\n",
                (unsigned long)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    mcugrad_bench_run();
    for (;;) vTaskDelay(pdMS_TO_TICKS(1000));
}
