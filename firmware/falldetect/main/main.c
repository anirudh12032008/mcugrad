/* Wearable fall detector: MPU6050 -> fall_cnn (mcugrad int8 C) -> buzzer/LED countdown ->
 * ntfy push notification. ESP-IDF v5.x, ESP32 or ESP32-S3. Wiring, build and test steps:
 * firmware/falldetect/README.md. Detection logic lives in fd_core.c (host-tested). */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "driver/gpio.h"
#include "driver/i2c_master.h"
#include "esp_crt_bundle.h"
#include "esp_event.h"
#include "esp_http_client.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#include "fd_core.h"
#include "model.h"

static const char *TAG = "falldetect";

/* ---- MPU6050 ------------------------------------------------------------------------- */
#define MPU_ADDR 0x68 /* AD0 low */
#define REG_SMPLRT_DIV 0x19
#define REG_CONFIG 0x1A
#define REG_ACCEL_CONFIG 0x1C
#define REG_FIFO_EN 0x23
#define REG_INT_STATUS 0x3A
#define REG_USER_CTRL 0x6A
#define REG_PWR_MGMT_1 0x6B
#define REG_FIFO_COUNT_H 0x72
#define REG_FIFO_R_W 0x74
#define REG_WHO_AM_I 0x75
#define FIFO_CHUNK 240 /* bytes per read, a multiple of 6 (one x/y/z sample) */

static i2c_master_dev_handle_t s_mpu;

static esp_err_t mpu_write(uint8_t reg, uint8_t val) {
    uint8_t b[2] = {reg, val};
    return i2c_master_transmit(s_mpu, b, 2, 100);
}

static esp_err_t mpu_read(uint8_t reg, uint8_t *buf, size_t len) {
    return i2c_master_transmit_receive(s_mpu, &reg, 1, buf, len, 100);
}

static void mpu_fifo_reset(void) {
    ESP_ERROR_CHECK(mpu_write(REG_USER_CTRL, 0x04)); /* FIFO_RESET */
    ESP_ERROR_CHECK(mpu_write(REG_USER_CTRL, 0x40)); /* FIFO_EN */
}

static void mpu_init(void) {
    i2c_master_bus_config_t bus_cfg = {
        .i2c_port = I2C_NUM_0,
        .sda_io_num = CONFIG_FD_I2C_SDA_GPIO,
        .scl_io_num = CONFIG_FD_I2C_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true, /* GY-521 boards also carry 4.7k pull-ups */
    };
    i2c_master_bus_handle_t bus;
    ESP_ERROR_CHECK(i2c_new_master_bus(&bus_cfg, &bus));
    i2c_device_config_t dev_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = MPU_ADDR,
        .scl_speed_hz = 400000,
    };
    ESP_ERROR_CHECK(i2c_master_bus_add_device(bus, &dev_cfg, &s_mpu));

    ESP_ERROR_CHECK(mpu_write(REG_PWR_MGMT_1, 0x80)); /* device reset */
    vTaskDelay(pdMS_TO_TICKS(100));
    ESP_ERROR_CHECK(mpu_write(REG_PWR_MGMT_1, 0x01)); /* wake, PLL on gyro X */
    uint8_t who = 0;
    ESP_ERROR_CHECK(mpu_read(REG_WHO_AM_I, &who, 1));
    if (who != 0x68)
        ESP_LOGW(TAG, "WHO_AM_I=0x%02x (MPU6050 is 0x68; clones differ, continuing)", who);
    ESP_ERROR_CHECK(mpu_write(REG_CONFIG, 0x02));       /* DLPF 94 Hz, 1 kHz internal rate */
    ESP_ERROR_CHECK(mpu_write(REG_SMPLRT_DIV, 4));      /* 1 kHz / (1 + 4) = 200 Hz */
    ESP_ERROR_CHECK(mpu_write(REG_ACCEL_CONFIG, 0x18)); /* +-16 g, 2048 LSB/g */
    ESP_ERROR_CHECK(mpu_write(REG_FIFO_EN, 0x08));      /* accelerometer x/y/z into FIFO */
    mpu_fifo_reset();
}

/* ---- buzzer, LED, button ------------------------------------------------------------- */
static void io_init(void) {
    gpio_config_t out = {
        .pin_bit_mask = (1ULL << CONFIG_FD_BUZZER_GPIO) | (1ULL << CONFIG_FD_LED_GPIO),
        .mode = GPIO_MODE_OUTPUT,
    };
    ESP_ERROR_CHECK(gpio_config(&out));
    gpio_config_t in = {
        .pin_bit_mask = 1ULL << CONFIG_FD_BUTTON_GPIO,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE, /* button to GND */
    };
    ESP_ERROR_CHECK(gpio_config(&in));
    gpio_set_level(CONFIG_FD_BUZZER_GPIO, 0);
    gpio_set_level(CONFIG_FD_LED_GPIO, 0);
}

static int button_down(void) {
    return gpio_get_level(CONFIG_FD_BUTTON_GPIO) == 0;
}

static void beep(int ms) {
    gpio_set_level(CONFIG_FD_BUZZER_GPIO, 1);
    vTaskDelay(pdMS_TO_TICKS(ms));
    gpio_set_level(CONFIG_FD_BUZZER_GPIO, 0);
}

/* ---- WiFi + ntfy --------------------------------------------------------------------- */
static volatile int s_wifi_up;
static QueueHandle_t s_alert_q;

static void wifi_event(void *arg, esp_event_base_t base, int32_t id, void *data) {
    (void)arg;
    (void)data;
    if (base == WIFI_EVENT && (id == WIFI_EVENT_STA_START || id == WIFI_EVENT_STA_DISCONNECTED)) {
        s_wifi_up = 0;
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        s_wifi_up = 1;
        ESP_LOGI(TAG, "WiFi connected");
    }
}

static void wifi_init(void) {
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event, NULL));
    wifi_config_t cfg = {0};
    strncpy((char *)cfg.sta.ssid, CONFIG_FD_WIFI_SSID, sizeof cfg.sta.ssid - 1);
    strncpy((char *)cfg.sta.password, CONFIG_FD_WIFI_PASSWORD, sizeof cfg.sta.password - 1);
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &cfg));
    ESP_ERROR_CHECK(esp_wifi_start());
}

typedef struct {
    char title[48];
    char body[128];
    const char *priority;
} alert_t;

static int ntfy_post(const alert_t *a) {
    char url[192];
    snprintf(url, sizeof url, "%s/%s", CONFIG_FD_NTFY_SERVER, CONFIG_FD_NTFY_TOPIC);
    esp_http_client_config_t cfg = {
        .url = url,
        .method = HTTP_METHOD_POST,
        .crt_bundle_attach = esp_crt_bundle_attach,
        .timeout_ms = 10000,
    };
    esp_http_client_handle_t c = esp_http_client_init(&cfg);
    esp_http_client_set_header(c, "Title", a->title);
    esp_http_client_set_header(c, "Priority", a->priority);
    esp_http_client_set_header(c, "Tags", "rotating_light");
    esp_http_client_set_post_field(c, a->body, (int)strlen(a->body));
    esp_err_t err = esp_http_client_perform(c);
    int status = err == ESP_OK ? esp_http_client_get_status_code(c) : -1;
    esp_http_client_cleanup(c);
    ESP_LOGI(TAG, "ntfy POST %s -> %s, HTTP %d", url, esp_err_to_name(err), status);
    return status == 200;
}

static void alert_task(void *arg) {
    (void)arg;
    alert_t a;
    for (;;) {
        if (xQueueReceive(s_alert_q, &a, portMAX_DELAY) != pdTRUE)
            continue;
        for (int attempt = 0; attempt < 5; attempt++) {
            if (s_wifi_up && ntfy_post(&a))
                break;
            vTaskDelay(pdMS_TO_TICKS(3000));
        }
    }
}

static void send_alert(const char *title, const char *body, const char *priority) {
    alert_t a = {.priority = priority};
    strncpy(a.title, title, sizeof a.title - 1);
    strncpy(a.body, body, sizeof a.body - 1);
    if (xQueueSend(s_alert_q, &a, 0) != pdTRUE)
        ESP_LOGW(TAG, "alert queue full, dropped: %s", title);
}

/* ---- detector + alarm state machine -------------------------------------------------- */
typedef enum { IDLE, COUNTDOWN, ALERTED } fd_mode;

#define POLL_MS 20
#define SOS_HOLD_MS 2000
#define STATS_EVERY_MS 60000

/* On-device measurement log (results/notes/falldetect_device.md): every STATS_EVERY_MS the
 * detector prints one line
 *   FD_STATS cpu_mhz=240 infer_n=120 infer_us_min=.. infer_us_mean=.. infer_us_max=..
 *            stack_free_min=.. heap_free=.. alarms=..
 * where infer_us is the wall time of fd_push() on samples that ran the model (window copy +
 * model_run), measured with esp_timer, and stack_free_min the detector task's stack high-water
 * mark in bytes. bench/parse_falldetect_log.py turns a captured log into the device CSV. */
typedef struct {
    uint32_t n, alarms;
    int64_t sum_us, min_us, max_us;
} fd_stats;

static void stats_reset(fd_stats *s) {
    s->n = 0;
    s->sum_us = 0;
    s->min_us = INT64_MAX;
    s->max_us = 0;
}

static void stats_print(const fd_stats *s) {
    if (s->n == 0)
        return;
    printf("FD_STATS cpu_mhz=%d infer_n=%" PRIu32 " infer_us_min=%" PRId64 " infer_us_mean=%"
           PRId64 " infer_us_max=%" PRId64 " stack_free_min=%u heap_free=%" PRIu32
           " alarms=%" PRIu32 "\n",
           CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, s->n, s->min_us, s->sum_us / s->n, s->max_us,
           (unsigned)uxTaskGetStackHighWaterMark(NULL) * (unsigned)sizeof(StackType_t),
           esp_get_free_heap_size(), s->alarms);
}

static void detector_task(void *arg) {
    (void)arg;
    static fd_state st;
    static uint8_t buf[FIFO_CHUNK];
    int32_t acc[3] = {0, 0, 0};
    int nacc = 0, press_ms = 0, was_down = 0, need_up = 0;
    fd_mode mode = IDLE;
    int64_t t_alarm = 0;
    fd_stats stats;
    int64_t t_stats = esp_timer_get_time() / 1000;
    fd_init(&st);
    stats_reset(&stats);
    stats.alarms = 0;
    TickType_t wake = xTaskGetTickCount();

    for (;;) {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(POLL_MS));
        int64_t now = esp_timer_get_time() / 1000;
        if (now - t_stats >= STATS_EVERY_MS) {
            stats_print(&stats);
            uint32_t alarms = stats.alarms;
            stats_reset(&stats);
            stats.alarms = alarms; /* cumulative since boot */
            t_stats = now;
        }

        /* sensor: drain the FIFO, average 4 readings -> one 50 Hz sample -> fd_push */
        uint8_t st_reg = 0, cnt[2];
        ESP_ERROR_CHECK(mpu_read(REG_INT_STATUS, &st_reg, 1));
        ESP_ERROR_CHECK(mpu_read(REG_FIFO_COUNT_H, cnt, 2));
        int count = (cnt[0] << 8) | cnt[1];
        if ((st_reg & 0x10) || count >= 1024) { /* FIFO overflow: samples lost, resync */
            ESP_LOGW(TAG, "FIFO overflow, restarting the window");
            mpu_fifo_reset();
            fd_init(&st);
            nacc = 0;
            acc[0] = acc[1] = acc[2] = 0;
            continue;
        }
        count -= count % 6;
        while (count > 0) {
            int len = count < FIFO_CHUNK ? count : FIFO_CHUNK;
            ESP_ERROR_CHECK(mpu_read(REG_FIFO_R_W, buf, (size_t)len));
            count -= len;
            for (int i = 0; i < len; i += 6) {
                for (int k = 0; k < 3; k++)
                    acc[k] += (int16_t)((buf[i + 2 * k] << 8) | buf[i + 2 * k + 1]);
                if (++nacc < 4)
                    continue;
                uint8_t u[3] = {fd_encode(acc[0]), fd_encode(acc[1]), fd_encode(acc[2])};
                nacc = 0;
                acc[0] = acc[1] = acc[2] = 0;
#if CONFIG_FD_PRINT_SAMPLES
                printf("S,%u,%u,%u\n", u[0], u[1], u[2]); /* recording mode, see README */
#endif
                int ran = 0;
                int64_t t0 = esp_timer_get_time();
                int alarm = fd_push(&st, u, &ran);
                int64_t dt = esp_timer_get_time() - t0;
                if (ran) {
                    stats.n++;
                    stats.sum_us += dt;
                    stats.min_us = dt < stats.min_us ? dt : stats.min_us;
                    stats.max_us = dt > stats.max_us ? dt : stats.max_us;
                    ESP_LOGD(TAG, "logits no_fall=%d fall=%d (%" PRId64 " us)", st.out[0],
                             st.out[1], dt);
                }
                stats.alarms += (uint32_t)alarm;
                if (alarm && mode == IDLE) {
                    ESP_LOGW(TAG, "FALL detected (logits %d %d), countdown %d s", st.out[0],
                             st.out[1], CONFIG_FD_COUNTDOWN_S);
                    mode = COUNTDOWN;
                    t_alarm = now;
                }
            }
        }

        /* button: short press = "I'm OK" / acknowledge; hold 2 s while idle = manual SOS.
         * A release only counts once the button has been seen up in the current mode, so the
         * release that ends an SOS hold does not also acknowledge the alert it raised. */
        int down = button_down();
        press_ms = down ? press_ms + POLL_MS : 0;
        int released = was_down && !down && !need_up;
        need_up = need_up && down;
        was_down = down;
        fd_mode before = mode;

        switch (mode) {
        case IDLE:
            gpio_set_level(CONFIG_FD_LED_GPIO, (now / 1000) % 5 == 0); /* brief blink = alive */
            if (press_ms == SOS_HOLD_MS) {
                ESP_LOGW(TAG, "manual SOS");
                send_alert("SOS button pressed", "The wearer held the SOS button.", "urgent");
                mode = ALERTED;
            }
            break;
        case COUNTDOWN: {
            int64_t ms = now - t_alarm;
            int on = (ms % 1000) < 300;
            gpio_set_level(CONFIG_FD_LED_GPIO, on);
            gpio_set_level(CONFIG_FD_BUZZER_GPIO, on);
            if (released) {
                gpio_set_level(CONFIG_FD_BUZZER_GPIO, 0);
                ESP_LOGI(TAG, "cancelled by wearer");
                beep(60);
                mode = IDLE;
            } else if (ms >= CONFIG_FD_COUNTDOWN_S * 1000) {
                char body[128];
                snprintf(body, sizeof body,
                         "Possible fall, no response for %d s. Please check on them.",
                         CONFIG_FD_COUNTDOWN_S);
                send_alert("Fall detected", body, "urgent");
                mode = ALERTED;
            }
            break;
        }
        case ALERTED: {
            int on = (now % 2000) < 150;
            gpio_set_level(CONFIG_FD_LED_GPIO, 1);
            gpio_set_level(CONFIG_FD_BUZZER_GPIO, on);
            if (released) {
                gpio_set_level(CONFIG_FD_BUZZER_GPIO, 0);
                gpio_set_level(CONFIG_FD_LED_GPIO, 0);
                send_alert("Wearer is OK", "The wearer pressed the button after the alert.",
                           "default");
                mode = IDLE;
            }
            break;
        }
        }
        if (mode != before)
            need_up = down;
    }
}

void app_main(void) {
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
    io_init();
    mpu_init();
    s_alert_q = xQueueCreate(4, sizeof(alert_t));
    wifi_init();
    xTaskCreate(alert_task, "alert", 6144, NULL, 4, NULL);
    beep(100);
    ESP_LOGI(TAG, "fall detector running: model %s, %d Hz, window %d, hop %d",
             MODEL_NAME, FD_RATE_HZ, FD_WINDOW, FD_HOP);
#if CONFIG_FD_NTFY_ON_BOOT
    send_alert("Fall detector online", "The fall detector has started.", "low");
#endif
    xTaskCreate(detector_task, "detector", 8192, NULL, 5, NULL);
}
