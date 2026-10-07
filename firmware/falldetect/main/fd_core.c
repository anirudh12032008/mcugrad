#include "fd_core.h"

#include <string.h>

#include "input_lut.h"
#include "model.h"

/* FD_K (consecutive "fall" windows per alarm) defaults to the value bench/eval_falls.py chose
 * on the val split; -DFD_K=n overrides it. */
#ifndef FD_K
#define FD_K FD_K_SELECTED
#endif

#if MODEL_INPUT_BYTES != FD_WINDOW * 3 || MODEL_OUTPUT_BYTES != 2
#error "fd_core expects fall_cnn: 128 x 3 int8 input, 2 int8 logits"
#endif

void fd_init(fd_state *s) {
    memset(s, 0, sizeof *s);
}

uint8_t fd_encode(int32_t sum4) {
    /* 16 * g = 16 * (sum4 / 4) / 2048 = sum4 / 512; round half to even like numpy.rint. */
    int32_t q = sum4 >= 0 ? sum4 / 512 : -((-sum4 + 511) / 512); /* floor */
    int32_t r = sum4 - q * 512;                                  /* 0..511 */
    if (r > 256 || (r == 256 && (q & 1)))
        q++;
    q += 128;
    return (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
}

int fd_push(fd_state *s, const uint8_t u[3], int *ran) {
    static int8_t window[FD_WINDOW * 3];
    uint32_t slot = s->n % FD_WINDOW, end, i;
    for (i = 0; i < 3; i++)
        s->ring[slot * 3 + i] = fd_input_lut[u[i]];
    s->n++;
    *ran = 0;
    if (s->n < FD_WINDOW || (s->n - FD_WINDOW) % FD_HOP != 0)
        return 0;
    /* oldest sample sits at slot n % WINDOW once the ring is full */
    slot = s->n % FD_WINDOW;
    memcpy(window, s->ring + slot * 3, (FD_WINDOW - slot) * 3);
    memcpy(window + (FD_WINDOW - slot) * 3, s->ring, slot * 3);
    model_run(window, s->out);
    *ran = 1;
    s->run = s->out[1] > s->out[0] ? s->run + 1 : 0;
    end = s->n;
    if (s->run >= FD_K && end > s->busy_until) {
        s->busy_until = end + FD_LOCKOUT;
        s->run = 0;
        return 1;
    }
    return 0;
}
