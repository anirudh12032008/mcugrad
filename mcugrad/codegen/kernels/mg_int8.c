/* mg_int8.c — see mg_int8.h for the exact rounding semantics. Plain loops, no SIMD. */
#include "mg_int8.h"

int32_t mg_requant_s32(int32_t acc, int32_t mult, int shift)
{
    return mg_requant(acc, mult, shift);
}

void mg_conv2d_nhwc_s8(const int8_t *x, int N, int H, int W, int C,
                       const int8_t *w, int O, int KH, int KW,
                       const int32_t *bias, int8_t *y,
                       int SH, int SW, int PH, int PW, int groups,
                       int32_t x_zp, int32_t y_zp,
                       const int32_t *out_mult, const int32_t *out_shift,
                       int32_t act_min, int32_t act_max)
{
    const int OH = (H + 2 * PH - KH) / SH + 1;
    const int OW = (W + 2 * PW - KW) / SW + 1;
    const int CG = C / groups;   /* input channels per group */
    const int OG = O / groups;   /* output channels per group */
    int n, oy, ox, o, ky, kx, ci;
    for (n = 0; n < N; n++) {
        for (oy = 0; oy < OH; oy++) {
            for (ox = 0; ox < OW; ox++) {
                for (o = 0; o < O; o++) {
                    const int g = o / OG;
                    const int8_t *wo = w + (size_t)o * KH * KW * CG;
                    int32_t acc = bias ? bias[o] : 0;
                    for (ky = 0; ky < KH; ky++) {
                        const int iy = oy * SH - PH + ky;
                        if (iy < 0 || iy >= H) continue; /* padded tap: (x_zp - x_zp)*w == 0 */
                        for (kx = 0; kx < KW; kx++) {
                            const int ix = ox * SW - PW + kx;
                            const int8_t *xp;
                            const int8_t *wp;
                            if (ix < 0 || ix >= W) continue;
                            xp = x + (((size_t)n * H + iy) * W + ix) * C + (size_t)g * CG;
                            wp = wo + ((size_t)ky * KW + kx) * CG;
                            for (ci = 0; ci < CG; ci++) {
                                acc += ((int32_t)xp[ci] - x_zp) * (int32_t)wp[ci];
                            }
                        }
                    }
                    y[(((size_t)n * OH + oy) * OW + ox) * O + o] =
                        mg_clamp_s8(mg_requant(acc, out_mult[o], (int)out_shift[o]) + y_zp,
                                    act_min, act_max);
                }
            }
        }
    }
}

void mg_fc_s8(const int8_t *x, int N, int K, const int8_t *w, int M,
              const int32_t *bias, int8_t *y, int32_t x_zp, int32_t y_zp,
              const int32_t *out_mult, const int32_t *out_shift,
              int32_t act_min, int32_t act_max)
{
    int n, m, k;
    for (n = 0; n < N; n++) {
        const int8_t *xn = x + (size_t)n * K;
        for (m = 0; m < M; m++) {
            const int8_t *wm = w + (size_t)m * K;
            int32_t acc = bias ? bias[m] : 0;
            for (k = 0; k < K; k++) {
                acc += ((int32_t)xn[k] - x_zp) * (int32_t)wm[k];
            }
            y[(size_t)n * M + m] =
                mg_clamp_s8(mg_requant(acc, out_mult[m], (int)out_shift[m]) + y_zp, act_min, act_max);
        }
    }
}

void mg_maxpool2d_nhwc_s8(const int8_t *x, int N, int H, int W, int C, int8_t *y,
                          int KH, int KW, int SH, int SW, int PH, int PW,
                          int32_t act_min, int32_t act_max)
{
    const int OH = (H + 2 * PH - KH) / SH + 1;
    const int OW = (W + 2 * PW - KW) / SW + 1;
    int n, oy, ox, c, ky, kx;
    for (n = 0; n < N; n++) {
        for (oy = 0; oy < OH; oy++) {
            for (ox = 0; ox < OW; ox++) {
                for (c = 0; c < C; c++) {
                    int32_t m = -128;
                    for (ky = 0; ky < KH; ky++) {
                        const int iy = oy * SH - PH + ky;
                        if (iy < 0 || iy >= H) continue;
                        for (kx = 0; kx < KW; kx++) {
                            const int ix = ox * SW - PW + kx;
                            int32_t v;
                            if (ix < 0 || ix >= W) continue;
                            v = x[(((size_t)n * H + iy) * W + ix) * C + c];
                            if (v > m) m = v;
                        }
                    }
                    y[(((size_t)n * OH + oy) * OW + ox) * C + c] = mg_clamp_s8(m, act_min, act_max);
                }
            }
        }
    }
}

void mg_avgpool2d_nhwc_s8(const int8_t *x, int N, int H, int W, int C, int8_t *y,
                          int KH, int KW, int SH, int SW, int PH, int PW,
                          int32_t act_min, int32_t act_max)
{
    const int OH = (H + 2 * PH - KH) / SH + 1;
    const int OW = (W + 2 * PW - KW) / SW + 1;
    int n, oy, ox, c, ky, kx;
    for (n = 0; n < N; n++) {
        for (oy = 0; oy < OH; oy++) {
            for (ox = 0; ox < OW; ox++) {
                for (c = 0; c < C; c++) {
                    int32_t acc = 0;
                    int32_t cnt = 0;
                    for (ky = 0; ky < KH; ky++) {
                        const int iy = oy * SH - PH + ky;
                        if (iy < 0 || iy >= H) continue;
                        for (kx = 0; kx < KW; kx++) {
                            const int ix = ox * SW - PW + kx;
                            if (ix < 0 || ix >= W) continue;
                            acc += x[(((size_t)n * H + iy) * W + ix) * C + c];
                            cnt++;
                        }
                    }
                    /* round half away from zero; cnt > 0 whenever the window touches the input */
                    acc = acc > 0 ? (acc + cnt / 2) / cnt : (acc - cnt / 2) / cnt;
                    y[(((size_t)n * OH + oy) * OW + ox) * C + c] = mg_clamp_s8(acc, act_min, act_max);
                }
            }
        }
    }
}

void mg_add_s8(int n, const int8_t *x1, int32_t x1_zp, int32_t x1_mult, int x1_shift,
               const int8_t *x2, int32_t x2_zp, int32_t x2_mult, int x2_shift,
               int8_t *y, int32_t y_zp, int32_t out_mult, int out_shift,
               int32_t act_min, int32_t act_max)
{
    int i;
    for (i = 0; i < n; i++) {
        const int32_t s1 = mg_requant(((int32_t)x1[i] - x1_zp) * (1 << 20), x1_mult, x1_shift);
        const int32_t s2 = mg_requant(((int32_t)x2[i] - x2_zp) * (1 << 20), x2_mult, x2_shift);
        y[i] = mg_clamp_s8(mg_requant(s1 + s2, out_mult, out_shift) + y_zp, act_min, act_max);
    }
}

void mg_affine_s8(const int8_t *x, int n, int C, const int32_t *bias, int8_t *y,
                  int32_t x_zp, int32_t y_zp,
                  const int32_t *out_mult, const int32_t *out_shift,
                  int32_t act_min, int32_t act_max)
{
    int i;
    int c = 0;
    for (i = 0; i < n; i++) {
        y[i] = mg_clamp_s8(mg_requant((int32_t)x[i] - x_zp, out_mult[c], (int)out_shift[c])
                               + bias[c] + y_zp,
                           act_min, act_max);
        if (++c == C) c = 0;
    }
}

void mg_softmax_s8(const int8_t *x, int N, int C, const int32_t *exp_lut, int8_t *y)
{
    int n, c;
    for (n = 0; n < N; n++) {
        const int8_t *xr = x + (size_t)n * C;
        int8_t *yr = y + (size_t)n * C;
        int32_t mx = -128;
        int64_t sum = 0;
        for (c = 0; c < C; c++) {
            if (xr[c] > mx) mx = xr[c];
        }
        for (c = 0; c < C; c++) {
            sum += exp_lut[mx - xr[c]];
        }
        for (c = 0; c < C; c++) {
            const int64_t q = (((int64_t)exp_lut[mx - xr[c]] << 8) + sum / 2) / sum;
            yr[c] = mg_clamp_s8((int32_t)q - 128, -128, 127);
        }
    }
}

void mg_pad_s8(const int8_t *x, int N, int H, int W, int C, int8_t *y,
               int PT, int PB, int PL, int PR, int32_t y_zp)
{
    const int OH = H + PT + PB;
    const int OW = W + PL + PR;
    int n, oy, ox, c;
    for (n = 0; n < N; n++) {
        for (oy = 0; oy < OH; oy++) {
            for (ox = 0; ox < OW; ox++) {
                const int iy = oy - PT;
                const int ix = ox - PL;
                int8_t *yp = y + (((size_t)n * OH + oy) * OW + ox) * C;
                if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
                    for (c = 0; c < C; c++) yp[c] = (int8_t)y_zp;
                } else {
                    const int8_t *xp = x + (((size_t)n * H + iy) * W + ix) * C;
                    for (c = 0; c < C; c++) yp[c] = xp[c];
                }
            }
        }
    }
}

void mg_transpose_nchw_to_nhwc_s8(const int8_t *x, int N, int C, int H, int W, int8_t *y)
{
    int n, c, h, w;
    for (n = 0; n < N; n++) {
        for (c = 0; c < C; c++) {
            for (h = 0; h < H; h++) {
                for (w = 0; w < W; w++) {
                    y[(((size_t)n * H + h) * W + w) * C + c] = x[(((size_t)n * C + c) * H + h) * W + w];
                }
            }
        }
    }
}
