/* mg_int8.c — see mg_int8.h for the exact rounding semantics. Plain loops, no SIMD. */
#include "mg_int8.h"

int32_t mg_requant_s32(int32_t acc, int32_t mult, int shift)
{
    return mg_requant(acc, mult, shift);
}

/* General conv, any groups. For output pixel (oy, ox) the taps ky in [ky0, ky1), kx in [kx0, kx1)
 * are in bounds; the rest are padding and contribute x_zp * w (bias is fbias, see mg_int8.h).
 * Ranges are computed once per pixel, so no tap is bounds-checked. An interior pixel of a
 * groups == 1 conv is KH contiguous row dot products, two output channels at a time. */
void mg_conv2d_nhwc_s8(const int8_t *x, int N, int H, int W, int C,
                       const int8_t *w, int O, int KH, int KW,
                       const int32_t *bias, int8_t *restrict y,
                       int SH, int SW, int PH, int PW, int groups,
                       int32_t x_zp, int32_t y_zp,
                       const int32_t *out_mult, const int32_t *out_shift,
                       int32_t act_min, int32_t act_max)
{
    const int OH = (H + 2 * PH - KH) / SH + 1;
    const int OW = (W + 2 * PW - KW) / SW + 1;
    const int CG = C / groups;   /* input channels per group */
    const int OG = O / groups;   /* output channels per group */
    const int KR = KW * CG;      /* one kernel row, contiguous in OHWI */
    const size_t KO = (size_t)KH * KR;
    const size_t XR = (size_t)W * C;
    int n, oy, ox, o, ky, kx;
    for (n = 0; n < N; n++) {
        for (oy = 0; oy < OH; oy++) {
            const int iy = oy * SH - PH;
            for (ox = 0; ox < OW; ox++) {
                const int ix = ox * SW - PW;
                int ky0 = iy < 0 ? -iy : 0, ky1 = H - iy < KH ? H - iy : KH;
                int kx0 = ix < 0 ? -ix : 0, kx1 = W - ix < KW ? W - ix : KW;
                const int8_t *xw = x;   /* first in-bounds tap of the window */
                int8_t *yp = y + (((size_t)n * OH + oy) * OW + ox) * O;
                if (ky1 <= ky0 || kx1 <= kx0) {
                    ky0 = ky1 = kx0 = kx1 = 0;   /* window entirely in padding */
                } else {
                    xw = x + (((size_t)n * H + (size_t)(iy + ky0)) * W + (size_t)(ix + kx0)) * C;
                }
                o = 0;
                if (groups == 1 && ky0 == 0 && ky1 == KH && kx0 == 0 && kx1 == KW) {
                    for (; o + 1 < O; o += 2) {  /* interior: no padded tap */
                        const int8_t *w0 = w + (size_t)o * KO;
                        int32_t a0 = bias[o], a1 = bias[o + 1];
                        for (ky = 0; ky < KH; ky++) {
                            mg_dot2_s8(xw + (size_t)ky * XR, w0 + ky * KR, w0 + KO + ky * KR, KR, &a0, &a1);
                        }
                        yp[o] = mg_out_s8(a0, out_mult[o], out_shift[o], y_zp, act_min, act_max);
                        yp[o + 1] = mg_out_s8(a1, out_mult[o + 1], out_shift[o + 1], y_zp, act_min, act_max);
                    }
                }
                for (; o < O; o++) {   /* border pixels, grouped convs, odd last channel */
                    const int8_t *wr = w + (size_t)o * KO;
                    const size_t xg = groups == 1 ? 0 : (size_t)(o / OG) * CG;
                    int32_t acc = bias[o];
                    int32_t pad = 0;    /* sum of w over padded taps */
                    for (ky = 0; ky < KH; ky++, wr += KR) {
                        const int8_t *xr;
                        if (ky < ky0 || ky >= ky1) {
                            pad += mg_sum_s8(wr, KR);
                            continue;
                        }
                        pad += mg_sum_s8(wr, kx0 * CG) + mg_sum_s8(wr + kx1 * CG, (KW - kx1) * CG);
                        xr = xw + (size_t)(ky - ky0) * XR + xg;
                        if (groups == 1) {  /* a row's in-bounds taps are contiguous in x and w */
                            acc += mg_dot_s8(xr, wr + kx0 * CG, (kx1 - kx0) * CG);
                        } else {
                            for (kx = kx0; kx < kx1; kx++) {
                                acc += mg_dot_s8(xr + (size_t)(kx - kx0) * C, wr + kx * CG, CG);
                            }
                        }
                    }
                    yp[o] = mg_out_s8(acc + x_zp * pad, out_mult[o], out_shift[o], y_zp, act_min, act_max);
                }
            }
        }
    }
}

/* Pointwise: dot products over channels, two output channels per pass over the pixel.
 * No padding, so no x_zp. */
void mg_conv1x1_nhwc_s8(const int8_t *x, int N, int H, int W, int C,
                        const int8_t *w, int O, const int32_t *bias, int8_t *restrict y,
                        int SH, int SW, int32_t y_zp,
                        const int32_t *out_mult, const int32_t *out_shift,
                        int32_t act_min, int32_t act_max)
{
    const int OH = (H - 1) / SH + 1;
    const int OW = (W - 1) / SW + 1;
    int n, oy, ox, o;
    for (n = 0; n < N; n++) {
        for (oy = 0; oy < OH; oy++) {
            for (ox = 0; ox < OW; ox++) {
                const int8_t *xp = x + (((size_t)n * H + (size_t)oy * SH) * W + (size_t)ox * SW) * C;
                int8_t *yp = y + (((size_t)n * OH + oy) * OW + ox) * O;
                for (o = 0; o + 1 < O; o += 2) {
                    const int8_t *w0 = w + (size_t)o * C;
                    int32_t a0 = bias[o], a1 = bias[o + 1];
                    mg_dot2_s8(xp, w0, w0 + C, C, &a0, &a1);
                    yp[o] = mg_out_s8(a0, out_mult[o], out_shift[o], y_zp, act_min, act_max);
                    yp[o + 1] = mg_out_s8(a1, out_mult[o + 1], out_shift[o + 1], y_zp, act_min, act_max);
                }
                if (o < O) {
                    yp[o] = mg_out_s8(bias[o] + mg_dot_s8(xp, w + (size_t)o * C, C), out_mult[o],
                                      out_shift[o], y_zp, act_min, act_max);
                }
            }
        }
    }
}

/* Depthwise, multiplier 1. Channel-outer so each channel's weights and requant parameters are
 * loaded once. Interior pixels run the full window with no checks (3x3 fully unrolled), border
 * pixels read x_zp for padded taps. */
void mg_dwconv2d_nhwc_s8(const int8_t *x, int N, int H, int W, int C,
                         const int8_t *w, int KH, int KW,
                         const int32_t *bias, int8_t *restrict y,
                         int SH, int SW, int PH, int PW,
                         int32_t x_zp, int32_t y_zp,
                         const int32_t *out_mult, const int32_t *out_shift,
                         int32_t act_min, int32_t act_max)
{
    const int OH = (H + 2 * PH - KH) / SH + 1;
    const int OW = (W + 2 * PW - KW) / SW + 1;
    const size_t XR = (size_t)W * C;
    const int k33 = KH == 3 && KW == 3;
    int n, c, oy, ox, ky, kx;
    for (c = 0; c < C; c++) {
        const int8_t *wc = w + (size_t)c * KH * KW;
        const int32_t b = bias[c], mult = out_mult[c], shift = out_shift[c];
        int32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0, w5 = 0, w6 = 0, w7 = 0, w8 = 0;
        if (k33) {
            w0 = wc[0]; w1 = wc[1]; w2 = wc[2];
            w3 = wc[3]; w4 = wc[4]; w5 = wc[5];
            w6 = wc[6]; w7 = wc[7]; w8 = wc[8];
        }
        for (n = 0; n < N; n++) {
            const int8_t *xc = x + (size_t)n * H * XR + c;
            int8_t *yc = y + (size_t)n * OH * OW * C + c;
            for (oy = 0; oy < OH; oy++) {
                const int iy = oy * SH - PH;
                const int ky0 = iy < 0 ? -iy : 0, ky1 = H - iy < KH ? H - iy : KH;
                for (ox = 0; ox < OW; ox++) {
                    const int ix = ox * SW - PW;
                    const int kx0 = ix < 0 ? -ix : 0, kx1 = W - ix < KW ? W - ix : KW;
                    int32_t acc = b;
                    if (ky0 == 0 && ky1 == KH && kx0 == 0 && kx1 == KW) {
                        const int8_t *xp = xc + (size_t)iy * XR + (size_t)ix * C;
                        if (k33) {
                            const int8_t *r1 = xp + XR, *r2 = xp + 2 * XR;
                            acc += xp[0] * w0 + xp[C] * w1 + xp[2 * C] * w2
                                 + r1[0] * w3 + r1[C] * w4 + r1[2 * C] * w5
                                 + r2[0] * w6 + r2[C] * w7 + r2[2 * C] * w8;
                        } else {
                            for (ky = 0; ky < KH; ky++) {
                                const int8_t *xr = xp + (size_t)ky * XR;
                                const int8_t *wr = wc + ky * KW;
                                for (kx = 0; kx < KW; kx++) acc += (int32_t)xr[(size_t)kx * C] * (int32_t)wr[kx];
                            }
                        }
                    } else {
                        for (ky = 0; ky < KH; ky++) {
                            for (kx = 0; kx < KW; kx++) {
                                const int32_t wv = wc[ky * KW + kx];
                                if (ky < ky0 || ky >= ky1 || kx < kx0 || kx >= kx1) {
                                    acc += x_zp * wv;
                                } else {
                                    acc += xc[(size_t)(iy + ky) * XR + (size_t)(ix + kx) * C] * wv;
                                }
                            }
                        }
                    }
                    yc[((size_t)oy * OW + ox) * C] = mg_out_s8(acc, mult, shift, y_zp, act_min, act_max);
                }
            }
        }
    }
}

void mg_fc_s8(const int8_t *x, int N, int K, const int8_t *w, int M,
              const int32_t *bias, int8_t *restrict y, int32_t y_zp,
              const int32_t *out_mult, const int32_t *out_shift,
              int32_t act_min, int32_t act_max)
{
    int n, m;
    for (n = 0; n < N; n++) {
        const int8_t *xn = x + (size_t)n * K;
        for (m = 0; m < M; m++) {
            y[(size_t)n * M + m] = mg_out_s8(bias[m] + mg_dot_s8(xn, w + (size_t)m * K, K), out_mult[m],
                                             out_shift[m], y_zp, act_min, act_max);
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
