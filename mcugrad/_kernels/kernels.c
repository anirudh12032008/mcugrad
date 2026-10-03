/* mcugrad fp32 training kernels. C99, plain loops, no libm.
 * All buffers row-major contiguous. Layout is handled by passing strides to
 * one generic core per op family, so NCHW/NHWC share the same loop.
 */
/* Every multiply-accumulate is an explicit fmaf() and the library is built with
 * -ffp-contract=off, so results no longer depend on whether (or where) the compiler contracts
 * a*b+c. Before this, Apple clang on arm64 fused the scalar accumulates but emitted separate
 * fmul.4s/fadd.4s in the vectorised backward loops, and GCC on x86-64 fused nothing, so conv
 * results differed by compiler, ISA and even vector-vs-remainder iteration. Forward results
 * are bit-identical to the previous macOS build; backward (dx/dw) now always uses a single
 * rounding per multiply-accumulate, like the pure-Python reference. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ matmul */

void mg_matmul_f32(const float *A, const float *B, float *C,
                   int M, int K, int N, int transA, int transB, int accumulate)
{
    /* op(A) is [M,K]: A stored [M,K] or (transA) [K,M].
     * op(B) is [K,N]: B stored [K,N] or (transB) [N,K]. */
    int a_i = transA ? 1 : K, a_k = transA ? M : 1;
    int b_k = transB ? 1 : N, b_j = transB ? K : 1;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            const float *a = A + (long)i * a_i;
            const float *b = B + (long)j * b_j;
            for (int k = 0; k < K; k++)
                s = fmaf(a[(long)k * a_k], b[(long)k * b_k], s);
            if (accumulate) C[(long)i * N + j] += s;
            else            C[(long)i * N + j]  = s;
        }
    }
}

/* ------------------------------------------------------------------ conv2d */

/* Summation-order contract (what makes these bit-identical to the pure-Python ops and to the
 * previous single-loop kernel): every output element is a chain of fmaf() in a fixed order,
 *   y[n,o,oh,ow]   = bias, then taps in (cg, kh, kw) order
 *   dx[n,c,ih,iw]  = 0, then contributions in (o, oh, ow) order
 *   dw[o,cg,kh,kw] = 0, then contributions in (n, oh, ow) order
 * skipping out-of-bounds (padding) taps. The loops below only reorder *independent* chains so
 * the inner loop runs over a contiguous dimension (ow for NCHW, channels for NHWC) and
 * vectorises; no chain is ever split or reassociated. In dx, iterating kh/kw downwards visits
 * oh/ow upwards for a fixed input pixel, which is how the (oh, ow) order is kept. */

/* Output rows o in [*lo, *hi) whose tap k lands inside [0, In): 0 <= o*S - P + k < In. */
static void tap_range(int k, int P, int S, int In, int Out, int *lo, int *hi)
{
    int a = P - k, b = In - 1 + P - k;
    int l = a <= 0 ? 0 : (a + S - 1) / S;
    int h = b < 0 ? 0 : b / S + 1;
    if (h > Out) h = Out;
    *lo = l;
    *hi = h < l ? l : h;
}

#define OUT_HW int OH = (H + 2 * PH - KH) / SH + 1, OW = (W + 2 * PW - KW) / SW + 1

/* ---- NCHW (weights OIHW): inner loop over ow */
static void conv_nchw_fwd(const float *x, const float *w, const float *bias, float *y,
                          int N, int C, int H, int W, int O, int KH, int KW,
                          int SH, int SW, int PH, int PW, int groups, int relu)
{
    int Cg = C / groups, Og = O / groups;
    OUT_HW;
    for (int n = 0; n < N; n++)
    for (int o = 0; o < O; o++) {
        int g = o / Og;
        float *yp = y + ((long)n * O + o) * OH * OW;
        float b0 = bias ? bias[o] : 0.0f;
        for (long i = 0; i < (long)OH * OW; i++) yp[i] = b0;
        for (int cg = 0; cg < Cg; cg++) {
            const float *xp = x + ((long)n * C + g * Cg + cg) * H * W;
            for (int kh = 0; kh < KH; kh++) {
                int oh0, oh1;
                tap_range(kh, PH, SH, H, OH, &oh0, &oh1);
                for (int kw = 0; kw < KW; kw++) {
                    int ow0, ow1;
                    tap_range(kw, PW, SW, W, OW, &ow0, &ow1);
                    float wv = w[(((long)o * Cg + cg) * KH + kh) * KW + kw];
                    for (int oh = oh0; oh < oh1; oh++) {
                        const float *xr = xp + (long)(oh * SH - PH + kh) * W - PW + kw;
                        float *yr = yp + (long)oh * OW;
                        for (int ow = ow0; ow < ow1; ow++)
                            yr[ow] = fmaf(xr[(long)ow * SW], wv, yr[ow]);
                    }
                }
            }
        }
        if (relu)
            for (long i = 0; i < (long)OH * OW; i++) yp[i] = yp[i] < 0.0f ? 0.0f : yp[i];
    }
}

static void conv_nchw_dx(const float *dy, const float *w, float *dx,
                         int N, int C, int H, int W, int O, int KH, int KW,
                         int SH, int SW, int PH, int PW, int groups)
{
    int Cg = C / groups, Og = O / groups;
    OUT_HW;
    memset(dx, 0, sizeof(float) * (size_t)N * C * H * W);
    for (int n = 0; n < N; n++)
    for (int o = 0; o < O; o++) {
        int g = o / Og;
        const float *dyp = dy + ((long)n * O + o) * OH * OW;
        for (int cg = 0; cg < Cg; cg++) {
            float *dxp = dx + ((long)n * C + g * Cg + cg) * H * W;
            for (int kh = KH - 1; kh >= 0; kh--) {
                int oh0, oh1;
                tap_range(kh, PH, SH, H, OH, &oh0, &oh1);
                for (int kw = KW - 1; kw >= 0; kw--) {
                    int ow0, ow1;
                    tap_range(kw, PW, SW, W, OW, &ow0, &ow1);
                    float wv = w[(((long)o * Cg + cg) * KH + kh) * KW + kw];
                    for (int oh = oh0; oh < oh1; oh++) {
                        float *xr = dxp + (long)(oh * SH - PH + kh) * W - PW + kw;
                        const float *dr = dyp + (long)oh * OW;
                        for (int ow = ow0; ow < ow1; ow++)
                            xr[(long)ow * SW] = fmaf(dr[ow], wv, xr[(long)ow * SW]);
                    }
                }
            }
        }
    }
}

/* One (n, o, cg) plane of NCHW dw: KH*KW independent chains a[kh*KW+kw], each over (oh, ow) in
 * order. Interleaving them hides fmaf latency; with KH, KW constant (inlined 3x3 call below)
 * the accumulators stay in registers. */
static inline void dw_plane(const float *dyp, const float *xp, float *a, int H, int W,
                            int OH, int OW, int SH, int SW, int PH, int PW, int KH, int KW)
{
    for (int oh = 0; oh < OH; oh++)
    for (int ow = 0; ow < OW; ow++) {
        float d = dyp[(long)oh * OW + ow];
        for (int kh = 0; kh < KH; kh++) {
            int ih = oh * SH - PH + kh;
            if (ih < 0 || ih >= H) continue;
            const float *xr = xp + (long)ih * W;
            for (int kw = 0; kw < KW; kw++) {
                int iw = ow * SW - PW + kw;
                if (iw < 0 || iw >= W) continue;
                a[kh * KW + kw] = fmaf(d, xr[iw], a[kh * KW + kw]);
            }
        }
    }
}

static void conv_nchw_dw(const float *dy, const float *x, float *dw,
                         int N, int C, int H, int W, int O, int KH, int KW,
                         int SH, int SW, int PH, int PW, int groups)
{
    int Cg = C / groups, Og = O / groups;
    OUT_HW;
    memset(dw, 0, sizeof(float) * (size_t)O * Cg * KH * KW);
    for (int n = 0; n < N; n++)
    for (int o = 0; o < O; o++) {
        int g = o / Og;
        const float *dyp = dy + ((long)n * O + o) * OH * OW;
        for (int cg = 0; cg < Cg; cg++) {
            const float *xp = x + ((long)n * C + g * Cg + cg) * H * W;
            float *dp = dw + ((long)o * Cg + cg) * KH * KW;  /* chain order: n, then (oh, ow) */
            if (KH == 3 && KW == 3) {
                float a[9];
                memcpy(a, dp, sizeof a);
                dw_plane(dyp, xp, a, H, W, OH, OW, SH, SW, PH, PW, 3, 3);
                memcpy(dp, a, sizeof a);
            } else {
                dw_plane(dyp, xp, dp, H, W, OH, OW, SH, SW, PH, PW, KH, KW);
            }
        }
    }
}

/* ---- NHWC (weights OHWI): inner loop over channels.
 * wt is w transposed to [cg][kh][kw][o] so the per-tap weight row is contiguous in o. */
static float *nhwc_wt(const float *w, int O, int KH, int KW, int Cg)
{
    float *wt = malloc(sizeof(float) * (size_t)O * KH * KW * Cg);
    if (!wt) return 0;
    for (int o = 0; o < O; o++)
        for (int t = 0; t < KH * KW; t++)
            for (int cg = 0; cg < Cg; cg++)
                wt[((long)cg * KH * KW + t) * O + o] = w[((long)o * KH * KW + t) * Cg + cg];
    return wt;
}

/* acc[o] = fmaf(xp[channel of o for this cg], wr[o], acc[o]) for all o: the shared inner step
 * of forward (acc = y pixel, wr = weight row) and dw (acc = dw row, wr = dy pixel). */
static void nhwc_axpy(float *acc, const float *xp, const float *wr, int O, int Og, int Cg, int cg)
{
    if (Og == O) {                 /* groups == 1: one input channel feeds every o */
        float xv = xp[cg];
        for (int o = 0; o < O; o++) acc[o] = fmaf(xv, wr[o], acc[o]);
    } else if (Og == 1 && Cg == 1) {  /* depthwise: channel o feeds o */
        for (int o = 0; o < O; o++) acc[o] = fmaf(xp[o], wr[o], acc[o]);
    } else {
        for (int o = 0; o < O; o++) acc[o] = fmaf(xp[(o / Og) * Cg + cg], wr[o], acc[o]);
    }
}

static int conv_nhwc_fwd(const float *x, const float *w, const float *bias, float *y,
                         int N, int H, int W, int C, int O, int KH, int KW,
                         int SH, int SW, int PH, int PW, int groups, int relu)
{
    int Cg = C / groups, Og = O / groups;
    OUT_HW;
    float *wt = nhwc_wt(w, O, KH, KW, Cg);
    if (!wt) return -1;
    for (int n = 0; n < N; n++)
    for (int oh = 0; oh < OH; oh++)
    for (int ow = 0; ow < OW; ow++) {
        float *yp = y + (((long)n * OH + oh) * OW + ow) * O;
        for (int o = 0; o < O; o++) yp[o] = bias ? bias[o] : 0.0f;
        for (int cg = 0; cg < Cg; cg++)
        for (int kh = 0; kh < KH; kh++) {
            int ih = oh * SH - PH + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; kw++) {
                int iw = ow * SW - PW + kw;
                if (iw < 0 || iw >= W) continue;
                nhwc_axpy(yp, x + (((long)n * H + ih) * W + iw) * C,
                          wt + (((long)cg * KH + kh) * KW + kw) * O, O, Og, Cg, cg);
            }
        }
        if (relu)
            for (int o = 0; o < O; o++) yp[o] = yp[o] < 0.0f ? 0.0f : yp[o];
    }
    free(wt);
    return 0;
}

static int conv_nhwc_dx(const float *dy, const float *w, float *dx,
                        int N, int H, int W, int C, int O, int KH, int KW,
                        int SH, int SW, int PH, int PW, int groups)
{
    int Cg = C / groups, Og = O / groups;
    OUT_HW;
    float *wt = groups == 1 ? 0 : nhwc_wt(w, O, KH, KW, Cg);
    long *tap = malloc(sizeof(long) * 2 * (size_t)KH * KW);  /* (dy pixel, kh*KW+kw) pairs */
    if ((groups != 1 && !wt) || !tap) { free(wt); free(tap); return -1; }
    memset(dx, 0, sizeof(float) * (size_t)N * C * H * W);
    for (int n = 0; n < N; n++)
    for (int ih = 0; ih < H; ih++)
    for (int iw = 0; iw < W; iw++) {
        float *dxp = dx + (((long)n * H + ih) * W + iw) * C;
        int nt = 0;  /* taps hitting this input pixel, kh/kw descending = oh/ow ascending */
        for (int kh = KH - 1; kh >= 0; kh--) {
            int th = ih + PH - kh;
            if (th < 0 || th % SH || th / SH >= OH) continue;
            for (int kw = KW - 1; kw >= 0; kw--) {
                int tw = iw + PW - kw;
                if (tw < 0 || tw % SW || tw / SW >= OW) continue;
                tap[2 * nt] = (((long)n * OH + th / SH) * OW + tw / SW) * O;
                tap[2 * nt + 1] = (long)kh * KW + kw;
                nt++;
            }
        }
        for (int og = 0; og < Og; og++)
        for (int t = 0; t < nt; t++) {
            const float *dyp = dy + tap[2 * t];
            long k = tap[2 * t + 1];
            if (groups == 1) {
                float dv = dyp[og];
                const float *wr = w + ((long)og * KH * KW + k) * Cg;
                for (int c = 0; c < C; c++) dxp[c] = fmaf(dv, wr[c], dxp[c]);
            } else if (Cg == 1 && Og == 1) {
                const float *wr = wt + k * O;
                for (int c = 0; c < C; c++) dxp[c] = fmaf(dyp[c], wr[c], dxp[c]);
            } else {
                for (int c = 0; c < C; c++) {
                    int o = (c / Cg) * Og + og, cg = c % Cg;
                    dxp[c] = fmaf(dyp[o], wt[((long)cg * KH * KW + k) * O + o], dxp[c]);
                }
            }
        }
    }
    free(wt);
    free(tap);
    return 0;
}

static int conv_nhwc_dw(const float *dy, const float *x, float *dw,
                        int N, int H, int W, int C, int O, int KH, int KW,
                        int SH, int SW, int PH, int PW, int groups)
{
    int Cg = C / groups, Og = O / groups;
    OUT_HW;
    long nw = (long)O * KH * KW * Cg;
    float *acc = calloc((size_t)nw, sizeof(float));  /* [cg][kh][kw][o], like nhwc_wt */
    if (!acc) return -1;
    for (int n = 0; n < N; n++)
    for (int oh = 0; oh < OH; oh++)
    for (int ow = 0; ow < OW; ow++) {
        const float *dyp = dy + (((long)n * OH + oh) * OW + ow) * O;
        for (int cg = 0; cg < Cg; cg++)
        for (int kh = 0; kh < KH; kh++) {
            int ih = oh * SH - PH + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; kw++) {
                int iw = ow * SW - PW + kw;
                if (iw < 0 || iw >= W) continue;
                nhwc_axpy(acc + (((long)cg * KH + kh) * KW + kw) * O,
                          x + (((long)n * H + ih) * W + iw) * C, dyp, O, Og, Cg, cg);
            }
        }
    }
    for (int o = 0; o < O; o++)
        for (int t = 0; t < KH * KW; t++)
            for (int cg = 0; cg < Cg; cg++)
                dw[((long)o * KH * KW + t) * Cg + cg] = acc[((long)cg * KH * KW + t) * O + o];
    free(acc);
    return 0;
}

/* Exported ABI (unchanged). The NHWC ones malloc a weight-sized scratch buffer (<= O*KH*KW*Cg
 * floats) and leave the output unwritten if that fails. ponytail: host-only fp32 training lib;
 * the generated int8 C never mallocs. Add an error return to the ABI if this ever matters. */
#define CONV_ARGS N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups
#define CONV_ARGS_NHWC N, H, W, C, O, KH, KW, SH, SW, PH, PW, groups

void mg_conv2d_nchw_f32(const float *x, const float *w, float *y,
                        int N, int C, int H, int W, int O, int KH, int KW,
                        int SH, int SW, int PH, int PW, int groups)
{
    conv_nchw_fwd(x, w, 0, y, CONV_ARGS, 0);
}

void mg_conv2d_nchw_dx_f32(const float *dy, const float *w, float *dx,
                           int N, int C, int H, int W, int O, int KH, int KW,
                           int SH, int SW, int PH, int PW, int groups)
{
    conv_nchw_dx(dy, w, dx, CONV_ARGS);
}

void mg_conv2d_nchw_dw_f32(const float *dy, const float *x, float *dw,
                           int N, int C, int H, int W, int O, int KH, int KW,
                           int SH, int SW, int PH, int PW, int groups)
{
    conv_nchw_dw(dy, x, dw, CONV_ARGS);
}

void mg_conv2d_nhwc_f32(const float *x, const float *w, float *y,
                        int N, int H, int W, int C, int O, int KH, int KW,
                        int SH, int SW, int PH, int PW, int groups)
{
    (void)conv_nhwc_fwd(x, w, 0, y, CONV_ARGS_NHWC, 0);
}

void mg_conv2d_nhwc_dx_f32(const float *dy, const float *w, float *dx,
                           int N, int H, int W, int C, int O, int KH, int KW,
                           int SH, int SW, int PH, int PW, int groups)
{
    (void)conv_nhwc_dx(dy, w, dx, CONV_ARGS_NHWC);
}

void mg_conv2d_nhwc_dw_f32(const float *dy, const float *x, float *dw,
                           int N, int H, int W, int C, int O, int KH, int KW,
                           int SH, int SW, int PH, int PW, int groups)
{
    (void)conv_nhwc_dw(dy, x, dw, CONV_ARGS_NHWC);
}

/* conv + bias + optional relu, one pass. `b` has O entries and is never NULL here
 * (callers pass zeros when the graph has no bias). Matches mg_conv2d_*_f32 exactly
 * when b is all zeros and relu is 0. */
void mg_conv2d_nchw_fused_f32(const float *x, const float *w, const float *b, float *y,
                              int N, int C, int H, int W, int O, int KH, int KW,
                              int SH, int SW, int PH, int PW, int groups, int relu)
{
    conv_nchw_fwd(x, w, b, y, CONV_ARGS, relu);
}

void mg_conv2d_nhwc_fused_f32(const float *x, const float *w, const float *b, float *y,
                              int N, int H, int W, int C, int O, int KH, int KW,
                              int SH, int SW, int PH, int PW, int groups, int relu)
{
    (void)conv_nhwc_fwd(x, w, b, y, CONV_ARGS_NHWC, relu);
}

/* ------------------------------------------------------------------ pooling */

typedef struct { long n, c, h, w; } pst;

/* y and argmax may be NULL (avgpool has no argmax). mode 0 = max, 1 = avg. */
static void pool_core(int mode, const float *x, float *y, int *argmax,
                      int N, int C, int H, int W, int KH, int KW,
                      int SH, int SW, int PH, int PW, pst xs, pst ys)
{
    int OH = (H + 2 * PH - KH) / SH + 1, OW = (W + 2 * PW - KW) / SW + 1;
    float inv = 1.0f / (float)(KH * KW);
    for (int n = 0; n < N; n++)
    for (int c = 0; c < C; c++)
    for (int oh = 0; oh < OH; oh++)
    for (int ow = 0; ow < OW; ow++) {
        float best = -HUGE_VALF, sum = 0.0f;
        long best_i = -1;
        for (int kh = 0; kh < KH; kh++) {
            int ih = oh * SH - PH + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; kw++) {
                int iw = ow * SW - PW + kw;
                if (iw < 0 || iw >= W) continue;
                long xi = n * xs.n + c * xs.c + ih * xs.h + iw * xs.w;
                float v = x[xi];
                sum += v;
                if (best_i < 0 || v > best) { best = v; best_i = xi; }
            }
        }
        long yi = n * ys.n + c * ys.c + oh * ys.h + ow * ys.w;
        if (mode == 0) { y[yi] = best; argmax[yi] = (int)best_i; }
        else           { y[yi] = sum * inv; }
    }
}

/* avgpool backward: dx zeroed, then dx += dy / (KH*KW) over in-bounds taps. */
static void avgpool_bwd_core(const float *dy, float *dx,
                             int N, int C, int H, int W, int KH, int KW,
                             int SH, int SW, int PH, int PW, pst xs, pst ys)
{
    int OH = (H + 2 * PH - KH) / SH + 1, OW = (W + 2 * PW - KW) / SW + 1;
    float inv = 1.0f / (float)(KH * KW);
    memset(dx, 0, sizeof(float) * (size_t)N * C * H * W);
    for (int n = 0; n < N; n++)
    for (int c = 0; c < C; c++)
    for (int oh = 0; oh < OH; oh++)
    for (int ow = 0; ow < OW; ow++) {
        float g = dy[n * ys.n + c * ys.c + oh * ys.h + ow * ys.w] * inv;
        for (int kh = 0; kh < KH; kh++) {
            int ih = oh * SH - PH + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; kw++) {
                int iw = ow * SW - PW + kw;
                if (iw < 0 || iw >= W) continue;
                dx[n * xs.n + c * xs.c + ih * xs.h + iw * xs.w] += g;
            }
        }
    }
}

static void pool_strides(int nchw, int C, int H, int W, int OH, int OW, pst *xs, pst *ys)
{
    if (nchw) {
        *xs = (pst){ (long)C * H * W, (long)H * W, W, 1 };
        *ys = (pst){ (long)C * OH * OW, (long)OH * OW, OW, 1 };
    } else {
        *xs = (pst){ (long)H * W * C, 1, (long)W * C, C };
        *ys = (pst){ (long)OH * OW * C, 1, (long)OW * C, C };
    }
}

#define POOL_DIMS N, C, H, W, KH, KW, SH, SW, PH, PW
#define POOL_SETUP(nchw) \
    pst xs, ys; \
    pool_strides(nchw, C, H, W, (H + 2 * PH - KH) / SH + 1, (W + 2 * PW - KW) / SW + 1, &xs, &ys)

void mg_maxpool2d_nchw_f32(const float *x, float *y, int *argmax,
                           int N, int C, int H, int W, int KH, int KW,
                           int SH, int SW, int PH, int PW)
{
    POOL_SETUP(1);
    pool_core(0, x, y, argmax, POOL_DIMS, xs, ys);
}

void mg_maxpool2d_nhwc_f32(const float *x, float *y, int *argmax,
                           int N, int H, int W, int C, int KH, int KW,
                           int SH, int SW, int PH, int PW)
{
    POOL_SETUP(0);
    pool_core(0, x, y, argmax, POOL_DIMS, xs, ys);
}

/* Layout-agnostic: argmax holds flat indices into x. */
void mg_maxpool2d_bwd_f32(const float *dy, const int *argmax, float *dx,
                          int n_out, int n_in)
{
    memset(dx, 0, sizeof(float) * (size_t)n_in);
    for (int i = 0; i < n_out; i++)
        if (argmax[i] >= 0) dx[argmax[i]] += dy[i];
}

void mg_avgpool2d_nchw_f32(const float *x, float *y,
                           int N, int C, int H, int W, int KH, int KW,
                           int SH, int SW, int PH, int PW)
{
    POOL_SETUP(1);
    pool_core(1, x, y, 0, POOL_DIMS, xs, ys);
}

void mg_avgpool2d_nchw_bwd_f32(const float *dy, float *dx,
                               int N, int C, int H, int W, int KH, int KW,
                               int SH, int SW, int PH, int PW)
{
    POOL_SETUP(1);
    avgpool_bwd_core(dy, dx, POOL_DIMS, xs, ys);
}

void mg_avgpool2d_nhwc_f32(const float *x, float *y,
                           int N, int H, int W, int C, int KH, int KW,
                           int SH, int SW, int PH, int PW)
{
    POOL_SETUP(0);
    pool_core(1, x, y, 0, POOL_DIMS, xs, ys);
}

void mg_avgpool2d_nhwc_bwd_f32(const float *dy, float *dx,
                               int N, int H, int W, int C, int KH, int KW,
                               int SH, int SW, int PH, int PW)
{
    POOL_SETUP(0);
    avgpool_bwd_core(dy, dx, POOL_DIMS, xs, ys);
}

/* ------------------------------------------- Python-exact kernels (f64 math, f32 storage)
 * These replace per-element Python loops in ops/ and optim.py and give the *same bits* as the
 * Python code they replace: each value is computed in double with the operation order of the
 * Python expression, then rounded once to float on store (-ffp-contract=off: no a*b+c fusing).
 * Python's sum() over floats is Neumaier-compensated since CPython 3.12 (`neumaier` = 1) and
 * plain left-to-right before (`neumaier` = 0). */

typedef struct { double s, c; } pysum_t;

static void pysum_add(pysum_t *a, double x, int neumaier)
{
    double t = a->s + x;
    if (neumaier) {
        if (fabs(a->s) >= fabs(x)) a->c += (a->s - t) + x;
        else                       a->c += (x - t) + a->s;
    }
    a->s = t;
}

static double pysum_get(pysum_t a)
{
    return (a.c != 0.0 && isfinite(a.c)) ? a.s + a.c : a.s;
}

/* Visit every element once, channel c's elements in (n, h, w) order (the order of
 * ops/norm.py _positions); `i` is the flat index. Memory order for both layouts. */
#define BN_FOR(i, c, ...)                                                          \
    for (int n_ = 0; n_ < N; n_++) {                                               \
        if (nhwc) {                                                                \
            for (long hw_ = 0; hw_ < HW; hw_++)                                    \
                for (int c = 0; c < C; c++) { long i = (n_ * HW + hw_) * C + c; __VA_ARGS__ } \
        } else {                                                                   \
            for (int c = 0; c < C; c++)                                            \
                for (long hw_ = 0; hw_ < HW; hw_++) { long i = ((long)n_ * C + c) * HW + hw_; __VA_ARGS__ } \
        }                                                                          \
    }

/* ops/norm.py batchnorm2d_stats. work: 3*C doubles of scratch. */
void mg_bn_stats_f32(const float *x, float *mean, float *var, double *work,
                     int N, int C, int H, int W, int nhwc, int neumaier)
{
    long HW = (long)H * W;
    double m = (double)N * HW;
    double *mu = work;
    pysum_t *acc = (pysum_t *)(work + C);
    memset(acc, 0, sizeof(pysum_t) * (size_t)C);
    BN_FOR(i, c, pysum_add(&acc[c], (double)x[i], neumaier);)
    for (int c = 0; c < C; c++) {
        mu[c] = pysum_get(acc[c]) / m;
        mean[c] = (float)mu[c];
    }
    memset(acc, 0, sizeof(pysum_t) * (size_t)C);
    /* Python's d ** 2 is libm pow(d, 2.0), which on macOS differs from d*d for ~0.1% of
     * inputs; the volatile exponent stops the compiler rewriting pow(d, 2.0) as d*d.
     * Kept deliberately (2026-10): over 2e6 random d in [-3, 3], 0.13% differ, always by 1 ulp
     * and only where d*d's rounding error is >= 0.49 ulp, i.e. pow is near- but not correctly
     * rounded. A guard "use d*d when fma(d,d,-d*d) is small, else pow" is only exact under an
     * undocumented bound on Apple's pow error (needs < 1 - threshold ulp), so it is not
     * provable; and a provably-safe-looking threshold (0.25 ulp) still calls pow for half the
     * elements. No exactly-equivalent cheaper formulation, so pow stays. */
    volatile double two_v = 2.0;
    double two = two_v;
    BN_FOR(i, c, double d = (double)x[i] - mu[c]; pysum_add(&acc[c], pow(d, two), neumaier);)
    for (int c = 0; c < C; c++) var[c] = (float)(pysum_get(acc[c]) / m);
}

/* ops/norm.py batchnorm2d_forward: s = gamma/sqrt(var+eps), b = beta - mean*s, y = x*s + b. */
void mg_bn_fwd_f32(const float *x, const float *gamma, const float *beta, const float *mean,
                   const float *var, float *y, double *work, double eps,
                   int N, int C, int H, int W, int nhwc)
{
    long HW = (long)H * W;
    double *s = work, *b = work + C;
    for (int c = 0; c < C; c++) {
        s[c] = (double)gamma[c] / sqrt((double)var[c] + eps);
        b[c] = (double)beta[c] - (double)mean[c] * s[c];
    }
    BN_FOR(i, c, y[i] = (float)((double)x[i] * s[c] + b[c]);)
}

/* ops/norm.py batchnorm2d_backward -> dx, dgamma, dbeta. work: 6*C doubles of scratch. */
void mg_bn_bwd_f32(const float *dy, const float *x, const float *gamma, const float *mean,
                   const float *var, float *dx, float *dgamma, float *dbeta, double *work,
                   double eps, int N, int C, int H, int W, int nhwc, int training, int neumaier)
{
    long HW = (long)H * W;
    double m = (double)N * HW;
    double *rstd = work, *k = work + C;
    pysum_t *sg = (pysum_t *)(work + 2 * C), *sgx = sg + C;
    memset(sg, 0, sizeof(pysum_t) * 2 * (size_t)C);
    for (int c = 0; c < C; c++) {
        rstd[c] = 1.0 / sqrt((double)var[c] + eps);
        k[c] = (double)gamma[c] * rstd[c];
    }
    BN_FOR(i, c, {
        double g = (double)dy[i], xh = ((double)x[i] - (double)mean[c]) * rstd[c];
        pysum_add(&sg[c], g, neumaier);
        pysum_add(&sgx[c], g * xh, neumaier);
    })
    for (int c = 0; c < C; c++) {
        double a = pysum_get(sg[c]), b = pysum_get(sgx[c]);
        dbeta[c] = (float)a;
        dgamma[c] = (float)b;
        sg[c].s = a;      /* reuse as plain doubles: sg[c].s = sum(g), sgx[c].s = sum(g*xhat) */
        sgx[c].s = b;
    }
    if (training) {
        BN_FOR(i, c, {
            double xh = ((double)x[i] - (double)mean[c]) * rstd[c];
            dx[i] = (float)(k[c] * ((double)dy[i] - sg[c].s / m - xh * sgx[c].s / m));
        })
    } else {
        BN_FOR(i, c, dx[i] = (float)(k[c] * (double)dy[i]);)
    }
}

/* ops/elementwise.py relu forward/backward. Backward is g*1.0 or g*0.0 (keeps -0.0 / NaN
 * exactly as the Python lambda does). */
void mg_relu_f32(const float *x, float *y, int n)
{
    for (int i = 0; i < n; i++) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

void mg_relu_bwd_f32(const float *g, const float *x, float *dx, int n)
{
    for (int i = 0; i < n; i++) dx[i] = x[i] > 0.0f ? g[i] : g[i] * 0.0f;
}

/* y = a + b elementwise (same shape); a += b for gradient accumulation (y may alias a).
 * f32 add == f64 add rounded to f32, so this matches the Python loops bit for bit. */
void mg_add_f32(const float *a, const float *b, float *y, int n)
{
    for (int i = 0; i < n; i++) y[i] = a[i] + b[i];
}

/* optim.SGD.step for one parameter. first = no momentum buffer yet (buf := g). */
void mg_sgd_f32(float *p, const float *g, float *buf, int n, double lr, double momentum,
                double wd, int nesterov, int first)
{
    for (int i = 0; i < n; i++) {
        double gi = (double)g[i];
        if (wd != 0.0) gi = gi + wd * (double)p[i];
        if (momentum != 0.0) {
            buf[i] = first ? (float)gi : (float)(momentum * (double)buf[i] + gi);
            gi = nesterov ? gi + momentum * (double)buf[i] : (double)buf[i];
        }
        p[i] = (float)((double)p[i] - lr * gi);
    }
}

/* optim.Adam.step for one parameter, the Python expressions in the same order:
 * m = b1*m + (1-b1)*g;  v = b2*v + (1-b2)*g*g  (stored to f32 first, as m[:] / v[:] are);
 * p -= step_size*m / (sqrt(v)/sq_bc2 + eps). */
void mg_adam_f32(float *p, const float *g, float *m, float *v, int n, double step_size,
                 double b1, double b2, double eps, double sq_bc2, double wd)
{
    for (int i = 0; i < n; i++) {
        double gi = (double)g[i];
        if (wd != 0.0) gi = gi + wd * (double)p[i];
        m[i] = (float)(b1 * (double)m[i] + (1 - b1) * gi);
        v[i] = (float)(b2 * (double)v[i] + (1 - b2) * gi * gi);
        p[i] = (float)((double)p[i] - step_size * (double)m[i] / (sqrt((double)v[i]) / sq_bc2 + eps));
    }
}

/* ops/pool.py avgpool2d forward: f64 accumulator, left-to-right, times f64 1/(KH*KW). */
static void avgpool_f64(const float *x, float *y, int N, int C, int H, int W, int KH, int KW,
                        int SH, int SW, int PH, int PW, pst xs, pst ys)
{
    int OH = (H + 2 * PH - KH) / SH + 1, OW = (W + 2 * PW - KW) / SW + 1;
    double inv = 1.0 / (double)(KH * KW);
    for (int n = 0; n < N; n++)
    for (int c = 0; c < C; c++)
    for (int oh = 0; oh < OH; oh++)
    for (int ow = 0; ow < OW; ow++) {
        double acc = 0.0;
        for (int kh = 0; kh < KH; kh++) {
            int ih = oh * SH - PH + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; kw++) {
                int iw = ow * SW - PW + kw;
                if (iw < 0 || iw >= W) continue;
                acc += (double)x[n * xs.n + c * xs.c + ih * xs.h + iw * xs.w];
            }
        }
        y[n * ys.n + c * ys.c + oh * ys.h + ow * ys.w] = (float)(acc * inv);
    }
}

void mg_avgpool2d_nchw_f64acc_f32(const float *x, float *y,
                                  int N, int C, int H, int W, int KH, int KW,
                                  int SH, int SW, int PH, int PW)
{
    POOL_SETUP(1);
    avgpool_f64(x, y, POOL_DIMS, xs, ys);
}

void mg_avgpool2d_nhwc_f64acc_f32(const float *x, float *y,
                                  int N, int H, int W, int C, int KH, int KW,
                                  int SH, int SW, int PH, int PW)
{
    POOL_SETUP(0);
    avgpool_f64(x, y, POOL_DIMS, xs, ys);
}
