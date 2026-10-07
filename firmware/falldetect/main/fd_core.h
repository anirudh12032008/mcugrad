/* Fall detector core: sensor encoding, sliding window, alarm policy. Portable C99, no ESP-IDF,
 * so the same file is unit-tested on the host (tests/test_falldetect_fw.py) against
 * bench/eval_falls.py, which produced the accuracy numbers in results/falldetect.csv.
 *
 * Stream: 50 Hz samples, each the mean of 4 consecutive 200 Hz MPU6050 readings at +-16 g
 * (2048 LSB/g), coded as uint8 u = clamp(round_half_even(16 * g) + 128, 0, 255), the same
 * coding mcugrad/data/sisfall.py gives the training data. Every FD_HOP samples, once FD_WINDOW
 * samples exist, the model runs on the last FD_WINDOW samples; FD_K consecutive "fall" windows
 * raise an alarm, and no new alarm is raised for FD_LOCKOUT samples after one. */
#ifndef FD_CORE_H
#define FD_CORE_H

#include <stdint.h>

#define FD_RATE_HZ 50
#define FD_WINDOW 128            /* 2.56 s */
#define FD_HOP 25                /* 0.5 s between inferences */
#define FD_LOCKOUT (15 * FD_RATE_HZ)
#define FD_MPU_LSB_PER_G 2048    /* MPU6050 ACCEL_CONFIG AFS_SEL=3 (+-16 g) */

typedef struct {
    int8_t ring[FD_WINDOW * 3];  /* model inputs, circular in time, [t][x y z] */
    uint32_t n;                  /* 50 Hz samples pushed so far */
    int run;                     /* consecutive "fall" windows */
    uint32_t busy_until;         /* no alarm while the window end is <= this */
    int8_t out[2];               /* last logits: [no fall, fall] */
} fd_state;

void fd_init(fd_state *s);

/* Sum of 4 raw MPU6050 readings of one axis -> uint8 code (1/16 g, clipped to [-8, 7.9375] g). */
uint8_t fd_encode(int32_t sum4);

/* Push one 50 Hz sample (codes for x, y, z). Returns 1 if this sample raises an alarm.
 * *ran is set to 1 if the model ran on this sample (s->out then holds its logits). */
int fd_push(fd_state *s, const uint8_t u[3], int *ran);

#endif
