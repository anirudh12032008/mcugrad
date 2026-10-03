/* mg_int8.c — see mg_int8.h for the exact rounding semantics. Plain loops, no SIMD. */
#include "mg_int8.h"

int32_t mg_requant_s32(int32_t acc, int32_t mult, int shift)
{
    return mg_requant(acc, mult, shift);
}

/* General conv, any groups. For output pixel (oy, ox) the taps ky in [ky0, ky1), kx in [kx0, kx1)
 * are in bounds; the rest are padding and contribute x_zp * w (bias is fbias, see mg_int8.h).
 * Ranges are computed once per pixel, so no tap is bounds-checked.
 * groups == 1: output channels in pairs, pair-outer, so each channel's bias and requant
 * parameters (mg_rq_make) are set up once per layer, not once per pixel. A pixel's in-bounds taps
 * in one kernel row are contiguous in both NHWC x and OHWI w, so every pixel, border or not, is
 * (ky1 - ky0) row dot products of length (kx1 - kx0) * C for both channels at once; a border pixel
 * adds x_zp times its padded-tap weight sum. An odd last channel runs as a pair with itself and
 * stores one byte. groups > 1: one channel at a time, pixel-outer. */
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
    if (groups == 1) {
        for (o = 0; o < O; o += 2) {
            const int pair = o + 1 < O, o1 = pair ? o + 1 : o;   /* odd last channel: pairs with itself */
            const int8_t *w0 = w + (size_t)o * KO, *w1 = w + (size_t)o1 * KO;
            const mg_rq_t q0 = mg_rq_make(out_mult[o], out_shift[o]);
            const mg_rq_t q1 = mg_rq_make(out_mult[o1], out_shift[o1]);
            const int32_t b0 = bias[o], b1 = bias[o1];
            int8_t *yp = y + o;
            for (n = 0; n < N; n++) {
                for (oy = 0; oy < OH; oy++) {
                    const int iy = oy * SH - PH;
                    const int ky0 = iy < 0 ? -iy : 0, ky1 = H - iy < KH ? H - iy : KH;
                    for (ox = 0; ox < OW; ox++, yp += O) {
                        const int ix = ox * SW - PW;
                        const int kx0 = ix < 0 ? -ix : 0, kx1 = W - ix < KW ? W - ix : KW;
                        int32_t a0 = b0, a1 = b1;
                        if (ky0 == 0 && ky1 == KH && kx0 == 0 && kx1 == KW) {   /* interior */
                            const int8_t *xr = x + (((size_t)n * H + (size_t)iy) * W + (size_t)ix) * C;
                            for (ky = 0; ky < KH; ky++, xr += XR) {
                                mg_dot2_s8(xr, w0 + ky * KR, w1 + ky * KR, KR, &a0, &a1);
                            }
                        } else if (ky1 > ky0 && kx1 > kx0) {   /* border */
                            const int8_t *xr = x + (((size_t)n * H + (size_t)(iy + ky0)) * W
                                                    + (size_t)(ix + kx0)) * C;
                            const int off = kx0 * C, len = (kx1 - kx0) * C;
                            for (ky = ky0; ky < ky1; ky++, xr += XR) {
                                mg_dot2_s8(xr, w0 + ky * KR + off, w1 + ky * KR + off, len, &a0, &a1);
                            }
                            a0 += x_zp * mg_padsum_s8(w0, KH, KW, C, ky0, ky1, kx0, kx1);
                            a1 += x_zp * mg_padsum_s8(w1, KH, KW, C, ky0, ky1, kx0, kx1);
                        } else {   /* window entirely in padding: every tap padded */
                            a0 += x_zp * mg_padsum_s8(w0, KH, KW, C, 0, 0, 0, 0);
                            a1 += x_zp * mg_padsum_s8(w1, KH, KW, C, 0, 0, 0, 0);
                        }
                        yp[0] = mg_rq_out_s8(a0, q0, y_zp, act_min, act_max);
                        if (pair) yp[1] = mg_rq_out_s8(a1, q1, y_zp, act_min, act_max);
                    }
                }
            }
        }
        return;
    }
    for (n = 0; n < N; n++) {
        for (oy = 0; oy < OH; oy++) {
            const int iy = oy * SH - PH;
            int ky0 = iy < 0 ? -iy : 0, ky1 = H - iy < KH ? H - iy : KH;
            for (ox = 0; ox < OW; ox++) {
                const int ix = ox * SW - PW;
                int kx0 = ix < 0 ? -ix : 0, kx1 = W - ix < KW ? W - ix : KW;
                int ky0p = ky0, ky1p = ky1;
                int8_t *yp = y + (((size_t)n * OH + oy) * OW + ox) * O;
                if (ky1p <= ky0p || kx1 <= kx0) {
                    ky0p = ky1p = kx0 = kx1 = 0;   /* window entirely in padding */
                }
                for (o = 0; o < O; o++) {
                    const int8_t *wo = w + (size_t)o * KO;
                    const size_t xg = (size_t)(o / OG) * CG;
                    int32_t acc = bias[o];
                    for (ky = ky0p; ky < ky1p; ky++) {
                        const int8_t *xr = x + (((size_t)n * H + (size_t)(iy + ky)) * W + (size_t)(ix + kx0)) * C + xg;
                        for (kx = kx0; kx < kx1; kx++) {
                            acc += mg_dot_s8(xr + (size_t)(kx - kx0) * C, wo + ky * KR + kx * CG, CG);
                        }
                    }
                    acc += x_zp * mg_padsum_s8(wo, KH, KW, CG, ky0p, ky1p, kx0, kx1);
                    yp[o] = mg_out_s8(acc, out_mult[o], out_shift[o], y_zp, act_min, act_max);
                }
            }
        }
    }
}

/* Pointwise: dot products over channels, output channels in pairs, pair-outer (requant parameters
 * once per channel), the input pointer bumped by SW * C per output pixel. No padding, so no x_zp.
 * An odd last channel runs as a pair with itself and stores one byte. */
void mg_conv1x1_nhwc_s8(const int8_t *x, int N, int H, int W, int C,
                        const int8_t *w, int O, const int32_t *bias, int8_t *restrict y,
                        int SH, int SW, int32_t y_zp,
                        const int32_t *out_mult, const int32_t *out_shift,
                        int32_t act_min, int32_t act_max)
{
    const int OH = (H - 1) / SH + 1;
    const int OW = (W - 1) / SW + 1;
    const size_t XS = (size_t)SW * C;
    int ox, o;
    for (o = 0; o < O; o += 2) {
        const int pair = o + 1 < O, o1 = pair ? o + 1 : o;   /* odd last channel: pairs with itself */
        const int8_t *w0 = w + (size_t)o * C, *w1 = w + (size_t)o1 * C;
        const mg_rq_t q0 = mg_rq_make(out_mult[o], out_shift[o]);
        const mg_rq_t q1 = mg_rq_make(out_mult[o1], out_shift[o1]);
        const int32_t b0 = bias[o], b1 = bias[o1];
        int8_t *yp = y + o;
        /* stride 1: the N*H*W input pixels are one contiguous run, one per output pixel */
        const int rows = SH == 1 && SW == 1 ? 1 : N * OH;
        const int cols = SH == 1 && SW == 1 ? N * OH * OW : OW;
        int r;
        for (r = 0; r < rows; r++) {
            const int8_t *xp = x + (size_t)(r / OH * H + r % OH * SH) * W * C;
            for (ox = 0; ox < cols; ox++, xp += XS, yp += O) {
                int32_t a0 = b0, a1 = b1;
                mg_dot2_s8(xp, w0, w1, C, &a0, &a1);
                yp[0] = mg_rq_out_s8(a0, q0, y_zp, act_min, act_max);
                if (pair) yp[1] = mg_rq_out_s8(a1, q1, y_zp, act_min, act_max);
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
        const int32_t b = bias[c];
        const mg_rq_t q = mg_rq_make(out_mult[c], out_shift[c]);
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
                    yc[((size_t)oy * OW + ox) * C] = mg_rq_out_s8(acc, q, y_zp, act_min, act_max);
                }
            }
        }
    }
}

/* Outputs in pairs, one x load feeding both (mg_dot2_s8), like the 1x1 kernel. */
void mg_fc_s8(const int8_t *x, int N, int K, const int8_t *w, int M,
              const int32_t *bias, int8_t *restrict y, int32_t y_zp,
              const int32_t *out_mult, const int32_t *out_shift,
              int32_t act_min, int32_t act_max)
{
    int n, m;
    for (n = 0; n < N; n++) {
        const int8_t *xn = x + (size_t)n * K;
        int8_t *yn = y + (size_t)n * M;
        for (m = 0; m + 1 < M; m += 2) {
            const int8_t *w0 = w + (size_t)m * K;
            int32_t a0 = bias[m], a1 = bias[m + 1];
            mg_dot2_s8(xn, w0, w0 + K, K, &a0, &a1);
            yn[m] = mg_out_s8(a0, out_mult[m], out_shift[m], y_zp, act_min, act_max);
            yn[m + 1] = mg_out_s8(a1, out_mult[m + 1], out_shift[m + 1], y_zp, act_min, act_max);
        }
        if (m < M) {
            yn[m] = mg_out_s8(bias[m] + mg_dot_s8(xn, w + (size_t)m * K, K), out_mult[m],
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

/* Channel-outer (stride C through the tensor), so each channel's requant parameters are set up once. */
void mg_affine_s8(const int8_t *x, int n, int C, const int32_t *bias, int8_t *y,
                  int32_t x_zp, int32_t y_zp,
                  const int32_t *out_mult, const int32_t *out_shift,
                  int32_t act_min, int32_t act_max)
{
    int i, c;
    for (c = 0; c < C; c++) {
        const mg_rq_t q = mg_rq_make(out_mult[c], out_shift[c]);
        const int32_t b = bias[c];
        for (i = c; i < n; i += C) {
            y[i] = mg_clamp_s8(mg_rq_apply((int32_t)x[i] - x_zp, q) + b + y_zp, act_min, act_max);
        }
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
