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
#include <math.h>   /* HUGE_VALF macro only; nothing here links libm */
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

typedef struct { long n, c, h, w; } st4;   /* strides of a 4-D tensor */

enum { CONV_FWD, CONV_DX, CONV_DW };

/* Core: one loop for forward (y += x*w), dx (dx += dy*w), dw (dw += dy*x).
 * Whichever buffer is the destination is zeroed by the caller.
 * bias (may be NULL) and relu apply to CONV_FWD only. */
static void conv_core(int mode, const float *x, const float *w, const float *y,
                      float *out, int N, int C, int H, int W, int O,
                      int KH, int KW, int SH, int SW, int PH, int PW, int groups,
                      st4 xs, st4 ws, st4 ys, const float *bias, int relu)
{
    int Cg = C / groups, Og = O / groups;
    int OH = (H + 2 * PH - KH) / SH + 1, OW = (W + 2 * PW - KW) / SW + 1;
    for (int n = 0; n < N; n++)
    for (int g = 0; g < groups; g++)
    for (int og = 0; og < Og; og++) {
        int o = g * Og + og;
        for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++) {
            long yi = n * ys.n + o * ys.c + oh * ys.h + ow * ys.w;
            float acc = (bias && mode == CONV_FWD) ? bias[o] : 0.0f;
            float dy = (mode == CONV_FWD) ? 0.0f : y[yi];
            for (int cg = 0; cg < Cg; cg++) {
                int c = g * Cg + cg;
                for (int kh = 0; kh < KH; kh++) {
                    int ih = oh * SH - PH + kh;
                    if (ih < 0 || ih >= H) continue;
                    for (int kw = 0; kw < KW; kw++) {
                        int iw = ow * SW - PW + kw;
                        if (iw < 0 || iw >= W) continue;
                        long xi = n * xs.n + c * xs.c + ih * xs.h + iw * xs.w;
                        long wi = o * ws.n + cg * ws.c + kh * ws.h + kw * ws.w;
                        switch (mode) {
                        case CONV_FWD: acc = fmaf(x[xi], w[wi], acc); break;
                        case CONV_DX:  out[xi] = fmaf(dy, w[wi], out[xi]); break;
                        default:       out[wi] = fmaf(dy, x[xi], out[wi]); break;
                        }
                    }
                }
            }
            if (mode == CONV_FWD) out[yi] = (relu && acc < 0.0f) ? 0.0f : acc;
        }
    }
}

static void conv_strides_nchw(int N, int C, int H, int W, int O, int KH, int KW,
                              int PH, int PW, int SH, int SW, int groups,
                              st4 *xs, st4 *ws, st4 *ys)
{
    int Cg = C / groups;
    int OH = (H + 2 * PH - KH) / SH + 1, OW = (W + 2 * PW - KW) / SW + 1;
    (void)N; (void)O;
    *xs = (st4){ (long)C * H * W, (long)H * W, W, 1 };
    *ws = (st4){ (long)Cg * KH * KW, (long)KH * KW, KW, 1 };
    *ys = (st4){ (long)O * OH * OW, (long)OH * OW, OW, 1 };
}

static void conv_strides_nhwc(int N, int C, int H, int W, int O, int KH, int KW,
                              int PH, int PW, int SH, int SW, int groups,
                              st4 *xs, st4 *ws, st4 *ys)
{
    int Cg = C / groups;
    int OH = (H + 2 * PH - KH) / SH + 1, OW = (W + 2 * PW - KW) / SW + 1;
    (void)N; (void)O;
    *xs = (st4){ (long)H * W * C, 1, (long)W * C, C };
    *ws = (st4){ (long)KH * KW * Cg, 1, (long)KW * Cg, Cg };
    *ys = (st4){ (long)OH * OW * O, 1, (long)OW * O, O };
}

#define CONV_DIMS N, C, H, W, O, KH, KW, SH, SW, PH, PW, groups
#define CONV_STRIDE_ARGS N, C, H, W, O, KH, KW, PH, PW, SH, SW, groups
#define OUT_ELEMS_Y ((long)N * O * ((H + 2 * PH - KH) / SH + 1) * ((W + 2 * PW - KW) / SW + 1))

void mg_conv2d_nchw_f32(const float *x, const float *w, float *y,
                        int N, int C, int H, int W, int O, int KH, int KW,
                        int SH, int SW, int PH, int PW, int groups)
{
    st4 xs, ws, ys;
    conv_strides_nchw(CONV_STRIDE_ARGS, &xs, &ws, &ys);
    conv_core(CONV_FWD, x, w, 0, y, CONV_DIMS, xs, ws, ys, 0, 0);
}

void mg_conv2d_nchw_dx_f32(const float *dy, const float *w, float *dx,
                           int N, int C, int H, int W, int O, int KH, int KW,
                           int SH, int SW, int PH, int PW, int groups)
{
    st4 xs, ws, ys;
    conv_strides_nchw(CONV_STRIDE_ARGS, &xs, &ws, &ys);
    memset(dx, 0, sizeof(float) * (size_t)N * C * H * W);
    conv_core(CONV_DX, 0, w, dy, dx, CONV_DIMS, xs, ws, ys, 0, 0);
}

void mg_conv2d_nchw_dw_f32(const float *dy, const float *x, float *dw,
                           int N, int C, int H, int W, int O, int KH, int KW,
                           int SH, int SW, int PH, int PW, int groups)
{
    st4 xs, ws, ys;
    conv_strides_nchw(CONV_STRIDE_ARGS, &xs, &ws, &ys);
    memset(dw, 0, sizeof(float) * (size_t)O * (C / groups) * KH * KW);
    conv_core(CONV_DW, x, 0, dy, dw, CONV_DIMS, xs, ws, ys, 0, 0);
}

void mg_conv2d_nhwc_f32(const float *x, const float *w, float *y,
                        int N, int H, int W, int C, int O, int KH, int KW,
                        int SH, int SW, int PH, int PW, int groups)
{
    st4 xs, ws, ys;
    conv_strides_nhwc(CONV_STRIDE_ARGS, &xs, &ws, &ys);
    conv_core(CONV_FWD, x, w, 0, y, CONV_DIMS, xs, ws, ys, 0, 0);
}

void mg_conv2d_nhwc_dx_f32(const float *dy, const float *w, float *dx,
                           int N, int H, int W, int C, int O, int KH, int KW,
                           int SH, int SW, int PH, int PW, int groups)
{
    st4 xs, ws, ys;
    conv_strides_nhwc(CONV_STRIDE_ARGS, &xs, &ws, &ys);
    memset(dx, 0, sizeof(float) * (size_t)N * C * H * W);
    conv_core(CONV_DX, 0, w, dy, dx, CONV_DIMS, xs, ws, ys, 0, 0);
}

void mg_conv2d_nhwc_dw_f32(const float *dy, const float *x, float *dw,
                           int N, int H, int W, int C, int O, int KH, int KW,
                           int SH, int SW, int PH, int PW, int groups)
{
    st4 xs, ws, ys;
    conv_strides_nhwc(CONV_STRIDE_ARGS, &xs, &ws, &ys);
    memset(dw, 0, sizeof(float) * (size_t)O * (C / groups) * KH * KW);
    conv_core(CONV_DW, x, 0, dy, dw, CONV_DIMS, xs, ws, ys, 0, 0);
}

/* conv + bias + optional relu, one pass. `b` has O entries and is never NULL here
 * (callers pass zeros when the graph has no bias). Matches mg_conv2d_*_f32 exactly
 * when b is all zeros and relu is 0. */
void mg_conv2d_nchw_fused_f32(const float *x, const float *w, const float *b, float *y,
                              int N, int C, int H, int W, int O, int KH, int KW,
                              int SH, int SW, int PH, int PW, int groups, int relu)
{
    st4 xs, ws, ys;
    conv_strides_nchw(CONV_STRIDE_ARGS, &xs, &ws, &ys);
    conv_core(CONV_FWD, x, w, 0, y, CONV_DIMS, xs, ws, ys, b, relu);
}

void mg_conv2d_nhwc_fused_f32(const float *x, const float *w, const float *b, float *y,
                              int N, int H, int W, int C, int O, int KH, int KW,
                              int SH, int SW, int PH, int PW, int groups, int relu)
{
    st4 xs, ws, ys;
    conv_strides_nhwc(CONV_STRIDE_ARGS, &xs, &ws, &ys);
    conv_core(CONV_FWD, x, w, 0, y, CONV_DIMS, xs, ws, ys, b, relu);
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
