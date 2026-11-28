/* mcugrad CUDA kernels. Pasted verbatim into every generated model.cu.
 *
 * One source, two targets (docs/gpu-backend.md, decision D1b):
 *   nvcc           -> real __global__ kernels, one thread per output element, 256 threads/block.
 *   c++ -x c++     -> the same bodies as plain functions; MG_FOR becomes a loop over the grid, so
 *                     the differential fuzz and the int8 bit-exactness tests run on a CPU-only host.
 * Every baseline kernel computes output i from inputs only (no shared memory, no cross-thread
 * communication), which is exactly what makes the loop form equivalent to the grid form.
 *
 * Plain-words explanation of every kernel: docs/DECISIONS.md, "GPU backend kernels".
 * Semantics: fp32 kernels follow mcugrad/ir/interp.py; int8 kernels follow
 * mcugrad/quant/int8ops.py (the unfolded reference formula), bit for bit.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define MG_G __global__
#define MG_D static __device__ __forceinline__
#define MG_BLOCK 256
/* thread i of the grid handles output i; threads past the end do nothing */
#define MG_FOR(i, n) const long i = (long)blockIdx.x * blockDim.x + threadIdx.x; if (i < (long)(n))
#define MG_GRID(n) ((unsigned)(((long)(n) + MG_BLOCK - 1) / MG_BLOCK))
#define MG_LAUNCH(k, n, ...) k<<<MG_GRID(n), MG_BLOCK, 0, mg_stream>>>(__VA_ARGS__)
#else
#include <stdlib.h>
#include <time.h>
#define MG_G static
#define MG_D static inline
#define MG_FOR(i, n) for (long i = 0; i < (long)(n); ++i)
#define MG_LAUNCH(k, n, ...) k(__VA_ARGS__)
#endif

/* ------------------------------------------------------------------ parameter blocks
 * Passed by value as kernel arguments (they land in the kernel parameter space, no copy). */
struct mg_conv_p { int N, H, W, C, O, KH, KW, SH, SW, PH, PW, G, OH, OW; };
struct mg_pool_p { int N, H, W, C, KH, KW, SH, SW, PH, PW, OH, OW; };
/* rank <= 4 index maps, left-padded with 1s: out shape, and per-input element strides
 * (0 on a broadcast dim, or the permuted stride for transpose, or the pad offset). */
struct mg_nd_p { long os[4]; long sa[4]; long sb[4]; long lo[4]; long is[4]; };
struct mg_rq_p { int x_zp, y_zp, act_min, act_max; };

/* out flat index -> 4 coordinates */
MG_D void mg_unravel(long i, const long *os, long *idx)
{
    for (int d = 3; d >= 0; --d) {
        idx[d] = i % os[d];
        i /= os[d];
    }
}

/* ================================================================== fp32 kernels */

/* conv2d, NHWC x [N,H,W,C], OHWI w [O,KH,KW,C/G], optional bias, optional relu.
 * Thread i -> output (n, oy, ox, o) with o fastest, so neighbouring threads read the same input
 * pixel (a broadcast) and neighbouring weight rows. Accumulation order: bias, then taps ky, kx,
 * ci ascending -- the order of ir/interp.py. Handles any groups; depthwise has its own kernel. */
MG_G void k_conv_f32(const float *x, const float *w, const float *b, float *y, mg_conv_p p, int relu)
{
    const long total = (long)p.N * p.OH * p.OW * p.O;
    MG_FOR(i, total) {
        const int o = (int)(i % p.O);
        long t = i / p.O;
        const int ox = (int)(t % p.OW); t /= p.OW;
        const int oy = (int)(t % p.OH);
        const int n = (int)(t / p.OH);
        const int cg = p.C / p.G, g = o / (p.O / p.G);
        float acc = b ? b[o] : 0.0f;
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.SH - p.PH + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.SW - p.PW + kx;
                if (ix < 0 || ix >= p.W) continue;
                const float *xp = x + (((long)n * p.H + iy) * p.W + ix) * p.C + g * cg;
                const float *wp = w + (((long)o * p.KH + ky) * p.KW + kx) * cg;
                for (int ci = 0; ci < cg; ++ci) acc += xp[ci] * wp[ci];
            }
        }
        y[i] = (relu && acc < 0.0f) ? 0.0f : acc;
    }
}

/* depthwise conv2d: groups == C, so each output channel o reads one input channel o / mult.
 * Same mapping as k_conv_f32, without the inner channel loop. */
MG_G void k_dwconv_f32(const float *x, const float *w, const float *b, float *y, mg_conv_p p, int relu)
{
    const long total = (long)p.N * p.OH * p.OW * p.O;
    const int mult = p.O / p.C;
    MG_FOR(i, total) {
        const int o = (int)(i % p.O);
        long t = i / p.O;
        const int ox = (int)(t % p.OW); t /= p.OW;
        const int oy = (int)(t % p.OH);
        const int n = (int)(t / p.OH);
        const int c = o / mult;
        float acc = b ? b[o] : 0.0f;
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.SH - p.PH + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.SW - p.PW + kx;
                if (ix < 0 || ix >= p.W) continue;
                acc += x[(((long)n * p.H + iy) * p.W + ix) * p.C + c] * w[((long)o * p.KH + ky) * p.KW + kx];
            }
        }
        y[i] = (relu && acc < 0.0f) ? 0.0f : acc;
    }
}

/* fully connected: x [N,K], w [K,M] (the IR layout, kept), y [N,M]. Thread i -> (n, m), m fastest,
 * so a warp reads 32 consecutive w[k, m..m+31] (coalesced) and broadcasts x[n, k]. Bias is added
 * after the sum, as in ir/interp.py. */
MG_G void k_fc_f32(const float *x, const float *w, const float *b, float *y, int N, int K, int M, int relu)
{
    MG_FOR(i, (long)N * M) {
        const int m = (int)(i % M), n = (int)(i / M);
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += x[(long)n * K + k] * w[(long)k * M + m];
        if (b) acc += b[m];
        y[i] = (relu && acc < 0.0f) ? 0.0f : acc;
    }
}

/* max / avg pool, NHWC. avg divides by KH*KW (count_include_pad, as ir/interp.py); max starts at
 * -inf and ignores padded taps. */
MG_G void k_pool_f32(const float *x, float *y, mg_pool_p p, int is_max)
{
    MG_FOR(i, (long)p.N * p.OH * p.OW * p.C) {
        const int c = (int)(i % p.C);
        long t = i / p.C;
        const int ox = (int)(t % p.OW); t /= p.OW;
        const int oy = (int)(t % p.OH);
        const int n = (int)(t / p.OH);
        float acc = is_max ? -INFINITY : 0.0f;
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.SH - p.PH + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.SW - p.PW + kx;
                if (ix < 0 || ix >= p.W) continue;
                const float v = x[(((long)n * p.H + iy) * p.W + ix) * p.C + c];
                acc = is_max ? (v > acc ? v : acc) : acc + v;
            }
        }
        y[i] = is_max ? acc : acc / (float)(p.KH * p.KW);
    }
}

/* per-channel affine on one axis: y = x * s[c] + t[c] with c = (i / inner) % C.
 * bias_add is s = NULL (y = x + t[c]); inference batchnorm is s = gamma/sqrt(var+eps) folded at
 * compile time and t = beta - mean*s, written as (x - mean)*s + beta to keep interp's order. */
MG_G void k_bias_add_f32(const float *x, const float *bias, float *y, long n, long inner, int C)
{
    MG_FOR(i, n) y[i] = x[i] + bias[(i / inner) % C];
}

MG_G void k_batchnorm_f32(const float *x, const float *mean, const float *scale, const float *beta,
                          float *y, long n, long inner, int C)
{
    MG_FOR(i, n) {
        const int c = (int)((i / inner) % C);
        y[i] = (x[i] - mean[c]) * scale[c] + beta[c];
    }
}

/* relu (hi < 0 means no upper clamp) and relu6 (hi = 6) */
MG_G void k_relu_f32(const float *x, float *y, long n, float hi)
{
    MG_FOR(i, n) {
        float v = x[i] > 0.0f ? x[i] : 0.0f;
        y[i] = (hi >= 0.0f && v > hi) ? hi : v;
    }
}

/* add / mul with numpy broadcasting over rank <= 4: thread i -> out coordinate, each input read
 * through its own strides (0 on broadcast dims). op 0 = add, 1 = mul. */
MG_G void k_binary_f32(const float *a, const float *b, float *y, mg_nd_p p, int op, int relu)
{
    MG_FOR(i, p.os[0] * p.os[1] * p.os[2] * p.os[3]) {
        long idx[4], ia = 0, ib = 0;
        mg_unravel(i, p.os, idx);
        for (int d = 0; d < 4; ++d) { ia += idx[d] * p.sa[d]; ib += idx[d] * p.sb[d]; }
        float v = op ? a[ia] * b[ib] : a[ia] + b[ib];
        y[i] = (relu && v < 0.0f) ? 0.0f : v;
    }
}

/* pad (any dims): out coordinate minus `before` (p.lo) is the input coordinate; outside the input
 * shape (p.is) the output is the constant `value`. Element-size generic via a byte copy. */
MG_G void k_pad(const void *x, void *y, mg_nd_p p, int esize, const void *value)
{
    MG_FOR(i, p.os[0] * p.os[1] * p.os[2] * p.os[3]) {
        long idx[4], src = 0;
        int inside = 1;
        mg_unravel(i, p.os, idx);
        for (int d = 0; d < 4; ++d) {
            const long c = idx[d] - p.lo[d];
            if (c < 0 || c >= p.is[d]) inside = 0;
            src += c * p.sa[d];
        }
        const unsigned char *s = inside ? (const unsigned char *)x + src * esize : (const unsigned char *)value;
        unsigned char *d = (unsigned char *)y + i * esize;
        for (int k = 0; k < esize; ++k) d[k] = s[k];
    }
}

/* transpose (any perm, rank <= 4): p.sa[d] is the input stride of the input dim that becomes out
 * dim d. Element-size generic. Reads are strided, writes are coalesced. */
MG_G void k_transpose(const void *x, void *y, mg_nd_p p, int esize)
{
    MG_FOR(i, p.os[0] * p.os[1] * p.os[2] * p.os[3]) {
        long idx[4], src = 0;
        mg_unravel(i, p.os, idx);
        for (int d = 0; d < 4; ++d) src += idx[d] * p.sa[d];
        const unsigned char *s = (const unsigned char *)x + src * esize;
        unsigned char *d = (unsigned char *)y + i * esize;
        for (int k = 0; k < esize; ++k) d[k] = s[k];
    }
}

/* softmax over one axis: thread i -> one (outer, inner) row of n values. max-subtracted exp, sum,
 * divide: the formula of ir/interp.py (which uses double exp; here expf). */
MG_G void k_softmax_f32(const float *x, float *y, long outer, int n, long inner)
{
    MG_FOR(r, outer * inner) {
        const long base = (r / inner) * n * inner + r % inner;
        float m = x[base], z = 0.0f;
        for (int k = 1; k < n; ++k) m = x[base + k * inner] > m ? x[base + k * inner] : m;
        for (int k = 0; k < n; ++k) z += expf(x[base + k * inner] - m);
        for (int k = 0; k < n; ++k) y[base + k * inner] = expf(x[base + k * inner] - m) / z;
    }
}

/* ================================================================== int8 kernels
 * Requantization, a line-for-line copy of codegen/kernels/mg_int8.h (see that file for the
 * rounding proofs): y = clamp(RDBPOT(SRDHM(acc << ls, mult), rs) + y_zp, act_min, act_max). */
MG_D int32_t mg_srdhm(int32_t a, int32_t b)
{
    if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
    return (int32_t)(((int64_t)a * (int64_t)b + ((int64_t)1 << 30)) >> 31);
}

MG_D int32_t mg_requant(int32_t acc, int32_t mult, int32_t shift)
{
    const int ls = shift > 0 ? (int)shift : 0, rs = shift > 0 ? 0 : (int)-shift;
    const int32_t x = mg_srdhm((int32_t)((uint32_t)acc << ls), mult);
    const int32_t mask = (int32_t)((1u << rs) - 1u), thr = mask >> 1;
    return (x >> rs) + ((x & mask) > thr + (x < 0 ? 1 : 0) ? 1 : 0);
}

MG_D int8_t mg_clamp8(int32_t v, int32_t lo, int32_t hi)
{
    return (int8_t)(v < lo ? lo : (v > hi ? hi : v));
}

/* int8 conv2d (any groups), unfolded reference formula of int8ops.conv2d_nhwc_s8:
 * acc = bias[o] + sum over in-bounds taps of (x - x_zp) * w; a padded tap contributes 0.
 * Integer sums are exact, so the tap order cannot change the result. */
MG_G void k_conv_s8(const int8_t *x, const int8_t *w, const int32_t *bias, int8_t *y, mg_conv_p p,
                    const int32_t *mult, const int32_t *shift, mg_rq_p q)
{
    const long total = (long)p.N * p.OH * p.OW * p.O;
    MG_FOR(i, total) {
        const int o = (int)(i % p.O);
        long t = i / p.O;
        const int ox = (int)(t % p.OW); t /= p.OW;
        const int oy = (int)(t % p.OH);
        const int n = (int)(t / p.OH);
        const int cg = p.C / p.G, g = o / (p.O / p.G);
        int32_t acc = bias[o];
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.SH - p.PH + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.SW - p.PW + kx;
                if (ix < 0 || ix >= p.W) continue;
                const int8_t *xp = x + (((long)n * p.H + iy) * p.W + ix) * p.C + g * cg;
                const int8_t *wp = w + (((long)o * p.KH + ky) * p.KW + kx) * cg;
                for (int ci = 0; ci < cg; ++ci) acc += ((int32_t)xp[ci] - q.x_zp) * wp[ci];
            }
        }
        y[i] = mg_clamp8(mg_requant(acc, mult[o], shift[o]) + q.y_zp, q.act_min, q.act_max);
    }
}

/* ================================================================== G6 optimised variants
 * int8 variants are byte-identical to the baseline (exact integer arithmetic). The fp32 variant
 * keeps each output's order of additions, but which multiply-adds the compiler contracts into
 * FMA may differ, so it is held to the fp32 tolerance, not to bits (tests/test_cuda_opts.py). */

/* 4-byte int8 dot product: __dp4a where the target has it, else the same sum in plain C.
 * `__CUDA_ARCH__ >= 610` is the guard: the minimum compute capability is not stated in the
 * CUDA Math API page (docs/references.md), so below 6.1 we never call the intrinsic. */
MG_D int32_t mg_dp4a(int32_t a, int32_t b, int32_t c)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    for (int k = 0; k < 4; ++k) c += (int32_t)(int8_t)(a >> (8 * k)) * (int32_t)(int8_t)(b >> (8 * k));
    return c;
#endif
}

MG_D int32_t mg_ld4(const int8_t *p)  /* p is 4-byte aligned (checked by the emitter) */
{
#ifdef __CUDACC__
    return *(const int32_t *)p;
#else
    int32_t v;
    memcpy(&v, p, 4);
    return v;
#endif
}

/* sum over ci < cg of (x[ci] - x_zp) * w[ci]; v4 = 1 uses packed 4-byte dot products:
 * sum (x - zp) w = dp4a(x, w) - zp * dp4a(0x01010101, w), exact in int32. */
MG_D int32_t mg_dot_s8(const int8_t *xp, const int8_t *wp, int cg, int x_zp, int v4)
{
    int32_t acc = 0;
    if (v4) {
        for (int ci = 0; ci < cg; ci += 4) {
            const int32_t wv = mg_ld4(wp + ci);
            acc = mg_dp4a(mg_ld4(xp + ci), wv, acc) - x_zp * mg_dp4a(0x01010101, wv, 0);
        }
    } else {
        for (int ci = 0; ci < cg; ++ci) acc += ((int32_t)xp[ci] - x_zp) * wp[ci];
    }
    return acc;
}

/* channel-blocked fp32 conv: thread i -> one output pixel and 4 consecutive output channels
 * (same group). Each input value is loaded once and used 4 times; each accumulator adds the
 * taps in the baseline's order (FMA contraction may differ: within tolerance, not bits). */
MG_G void k_conv_f32_c4(const float *x, const float *w, const float *b, float *y, mg_conv_p p, int relu)
{
    const int O4 = p.O / 4;
    MG_FOR(i, (long)p.N * p.OH * p.OW * O4) {
        const int o = (int)(i % O4) * 4;
        long t = i / O4;
        const int ox = (int)(t % p.OW); t /= p.OW;
        const int oy = (int)(t % p.OH);
        const int n = (int)(t / p.OH);
        const int cg = p.C / p.G, g = o / (p.O / p.G);
        const long wst = (long)p.KH * p.KW * cg;
        float a0 = b ? b[o] : 0.0f, a1 = b ? b[o + 1] : 0.0f, a2 = b ? b[o + 2] : 0.0f, a3 = b ? b[o + 3] : 0.0f;
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.SH - p.PH + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.SW - p.PW + kx;
                if (ix < 0 || ix >= p.W) continue;
                const float *xp = x + (((long)n * p.H + iy) * p.W + ix) * p.C + g * cg;
                const float *wp = w + (((long)o * p.KH + ky) * p.KW + kx) * cg;
                for (int ci = 0; ci < cg; ++ci) {
                    const float v = xp[ci];
                    a0 += v * wp[ci];
                    a1 += v * wp[wst + ci];
                    a2 += v * wp[2 * wst + ci];
                    a3 += v * wp[3 * wst + ci];
                }
            }
        }
        float *yp = y + (((long)n * p.OH + oy) * p.OW + ox) * p.O + o;
        yp[0] = (relu && a0 < 0.0f) ? 0.0f : a0;
        yp[1] = (relu && a1 < 0.0f) ? 0.0f : a1;
        yp[2] = (relu && a2 < 0.0f) ? 0.0f : a2;
        yp[3] = (relu && a3 < 0.0f) ? 0.0f : a3;
    }
}

/* channel-blocked int8 conv, same mapping as k_conv_f32_c4; v4 selects the dp4a inner loop */
MG_G void k_conv_s8_c4(const int8_t *x, const int8_t *w, const int32_t *bias, int8_t *y, mg_conv_p p,
                       const int32_t *mult, const int32_t *shift, mg_rq_p q, int v4)
{
    const int O4 = p.O / 4;
    MG_FOR(i, (long)p.N * p.OH * p.OW * O4) {
        const int o = (int)(i % O4) * 4;
        long t = i / O4;
        const int ox = (int)(t % p.OW); t /= p.OW;
        const int oy = (int)(t % p.OH);
        const int n = (int)(t / p.OH);
        const int cg = p.C / p.G, g = o / (p.O / p.G);
        const long wst = (long)p.KH * p.KW * cg;
        int32_t acc[4] = {bias[o], bias[o + 1], bias[o + 2], bias[o + 3]};
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.SH - p.PH + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.SW - p.PW + kx;
                if (ix < 0 || ix >= p.W) continue;
                const int8_t *xp = x + (((long)n * p.H + iy) * p.W + ix) * p.C + g * cg;
                const int8_t *wp = w + (((long)o * p.KH + ky) * p.KW + kx) * cg;
                for (int j = 0; j < 4; ++j) acc[j] += mg_dot_s8(xp, wp + j * wst, cg, q.x_zp, v4);
            }
        }
        int8_t *yp = y + (((long)n * p.OH + oy) * p.OW + ox) * p.O + o;
        for (int j = 0; j < 4; ++j)
            yp[j] = mg_clamp8(mg_requant(acc[j], mult[o + j], shift[o + j]) + q.y_zp, q.act_min, q.act_max);
    }
}

/* baseline int8 conv with the dp4a inner loop (v4 = 1) -- the "dp4a only" variant */
MG_G void k_conv_s8_v4(const int8_t *x, const int8_t *w, const int32_t *bias, int8_t *y, mg_conv_p p,
                       const int32_t *mult, const int32_t *shift, mg_rq_p q)
{
    MG_FOR(i, (long)p.N * p.OH * p.OW * p.O) {
        const int o = (int)(i % p.O);
        long t = i / p.O;
        const int ox = (int)(t % p.OW); t /= p.OW;
        const int oy = (int)(t % p.OH);
        const int n = (int)(t / p.OH);
        const int cg = p.C / p.G, g = o / (p.O / p.G);
        int32_t acc = bias[o];
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.SH - p.PH + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.SW - p.PW + kx;
                if (ix < 0 || ix >= p.W) continue;
                acc += mg_dot_s8(x + (((long)n * p.H + iy) * p.W + ix) * p.C + g * cg,
                                 w + (((long)o * p.KH + ky) * p.KW + kx) * cg, cg, q.x_zp, 1);
            }
        }
        y[i] = mg_clamp8(mg_requant(acc, mult[o], shift[o]) + q.y_zp, q.act_min, q.act_max);
    }
}

/* int8 depthwise conv (groups == C, multiplier O/C) */
MG_G void k_dwconv_s8(const int8_t *x, const int8_t *w, const int32_t *bias, int8_t *y, mg_conv_p p,
                      const int32_t *mult, const int32_t *shift, mg_rq_p q)
{
    const long total = (long)p.N * p.OH * p.OW * p.O;
    const int m = p.O / p.C;
    MG_FOR(i, total) {
        const int o = (int)(i % p.O);
        long t = i / p.O;
        const int ox = (int)(t % p.OW); t /= p.OW;
        const int oy = (int)(t % p.OH);
        const int n = (int)(t / p.OH);
        const int c = o / m;
        int32_t acc = bias[o];
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.SH - p.PH + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.SW - p.PW + kx;
                if (ix < 0 || ix >= p.W) continue;
                acc += ((int32_t)x[(((long)n * p.H + iy) * p.W + ix) * p.C + c] - q.x_zp)
                       * w[((long)o * p.KH + ky) * p.KW + kx];
            }
        }
        y[i] = mg_clamp8(mg_requant(acc, mult[o], shift[o]) + q.y_zp, q.act_min, q.act_max);
    }
}

/* int8 fully connected: x [N,K], w [K,M] (IR layout; int8ops transposes to [M,K], same values) */
MG_G void k_fc_s8(const int8_t *x, const int8_t *w, const int32_t *bias, int8_t *y, int N, int K, int M,
                  const int32_t *mult, const int32_t *shift, mg_rq_p q)
{
    MG_FOR(i, (long)N * M) {
        const int m = (int)(i % M), n = (int)(i / M);
        int32_t acc = bias[m];
        for (int k = 0; k < K; ++k) acc += ((int32_t)x[(long)n * K + k] - q.x_zp) * w[(long)k * M + m];
        y[i] = mg_clamp8(mg_requant(acc, mult[m], shift[m]) + q.y_zp, q.act_min, q.act_max);
    }
}

/* unfused bias_add / relu in int8: per-channel requant on the last axis (int8ops.affine_s8) */
MG_G void k_affine_s8(const int8_t *x, const int32_t *bias, int8_t *y, long n, int C,
                      const int32_t *mult, const int32_t *shift, mg_rq_p q)
{
    MG_FOR(i, n) {
        const int c = (int)(i % C);
        y[i] = mg_clamp8(mg_requant((int32_t)x[i] - q.x_zp, mult[c], shift[c]) + bias[c] + q.y_zp,
                         q.act_min, q.act_max);
    }
}

/* int8 max / avg pool over in-bounds taps only. avg rounds half away from zero via TFLite's
 * truncating (acc +- cnt/2) / cnt (int8ops._avg_round). The simulator clamps to [-128, 127]. */
MG_G void k_pool_s8(const int8_t *x, int8_t *y, mg_pool_p p, int is_max)
{
    MG_FOR(i, (long)p.N * p.OH * p.OW * p.C) {
        const int c = (int)(i % p.C);
        long t = i / p.C;
        const int ox = (int)(t % p.OW); t /= p.OW;
        const int oy = (int)(t % p.OH);
        const int n = (int)(t / p.OH);
        int32_t acc = is_max ? -129 : 0, cnt = 0;
        for (int ky = 0; ky < p.KH; ++ky) {
            const int iy = oy * p.SH - p.PH + ky;
            if (iy < 0 || iy >= p.H) continue;
            for (int kx = 0; kx < p.KW; ++kx) {
                const int ix = ox * p.SW - p.PW + kx;
                if (ix < 0 || ix >= p.W) continue;
                const int32_t v = x[(((long)n * p.H + iy) * p.W + ix) * p.C + c];
                acc = is_max ? (v > acc ? v : acc) : acc + v;
                ++cnt;
            }
        }
        if (!is_max) acc = acc > 0 ? (acc + cnt / 2) / cnt : (acc - cnt / 2) / cnt;
        y[i] = mg_clamp8(acc, -128, 127);
    }
}

/* int8 add, TFLite left_shift = 20 (int8ops.add_s8); equal shapes only */
MG_G void k_add_s8(const int8_t *a, const int8_t *b, int8_t *y, long n,
                   int a_zp, int32_t a_mult, int32_t a_shift, int b_zp, int32_t b_mult, int32_t b_shift,
                   int32_t out_mult, int32_t out_shift, mg_rq_p q)
{
    MG_FOR(i, n) {
        const int32_t s1 = mg_requant((int32_t)((uint32_t)((int32_t)a[i] - a_zp) << 20), a_mult, a_shift);
        const int32_t s2 = mg_requant((int32_t)((uint32_t)((int32_t)b[i] - b_zp) << 20), b_mult, b_shift);
        y[i] = mg_clamp8(mg_requant(s1 + s2, out_mult, out_shift) + q.y_zp, q.act_min, q.act_max);
    }
}

/* int8 LUT softmax on the last axis (int8ops.softmax_s8): thread r -> one row of C values */
MG_G void k_softmax_s8(const int8_t *x, const int32_t *lut, int8_t *y, long rows, int C)
{
    MG_FOR(r, rows) {
        const int8_t *xr = x + r * C;
        int32_t mx = xr[0];
        int64_t s = 0;
        for (int c = 1; c < C; ++c) mx = xr[c] > mx ? xr[c] : mx;
        for (int c = 0; c < C; ++c) s += lut[mx - xr[c]];
        for (int c = 0; c < C; ++c) {
            const int64_t e = lut[mx - xr[c]];
            y[r * C + c] = mg_clamp8((int32_t)((((e << 8) + s / 2) / s) - 128), -128, 127);
        }
    }
}

/* ================================================================== host runtime
 * Device memory, copies and timing. Under the host shim the "device" is ordinary memory. */
#ifdef __CUDACC__
static cudaStream_t mg_stream;
/* (int) so the same macro wraps CUDA calls (cudaError_t) and our own int-returning helpers */
#define MG_TRY(call) do { const int e_ = (int)(call); if (e_) return e_; } while (0)
static int mg_dev_alloc(void **p, size_t n) { MG_TRY(cudaMalloc(p, n ? n : 1)); return 0; }
static void mg_dev_free(void *p) { if (p) cudaFree(p); }
static int mg_h2d(void *d, const void *h, size_t n) { MG_TRY(cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, mg_stream)); return 0; }
static int mg_d2h(void *h, const void *d, size_t n) { MG_TRY(cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, mg_stream)); return 0; }
static int mg_sync(void) { MG_TRY(cudaStreamSynchronize(mg_stream)); return 0; }
static int mg_last_error(void) { return (int)cudaGetLastError(); }
static int mg_stream_init(void) { MG_TRY(cudaStreamCreate(&mg_stream)); return 0; }
static void mg_stream_free(void) { if (mg_stream) cudaStreamDestroy(mg_stream); mg_stream = 0; }
#else
#define MG_TRY(call) do { int e_ = (call); if (e_) return e_; } while (0)
static int mg_dev_alloc(void **p, size_t n) { *p = calloc(1, n ? n : 1); return *p ? 0 : 2; }
static void mg_dev_free(void *p) { free(p); }
static int mg_h2d(void *d, const void *h, size_t n) { memcpy(d, h, n); return 0; }
static int mg_d2h(void *h, const void *d, size_t n) { memcpy(h, d, n); return 0; }
static int mg_sync(void) { return 0; }
static int mg_last_error(void) { return 0; }
static int mg_stream_init(void) { return 0; }
static void mg_stream_free(void) {}
static double mg_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}
#endif
