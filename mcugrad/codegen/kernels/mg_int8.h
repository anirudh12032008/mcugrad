/* mg_int8.h — mcugrad int8 inference runtime kernels (C99, no libm, no malloc).
 *
 * Quantization scheme (fixed):
 *   weights      int8, per-output-channel symmetric (zero point 0)
 *   activations  int8, per-tensor asymmetric, zero point in [-128,127]
 *   accumulator  int32; bias int32 with scale = x_scale * w_scale[ch]
 *   requant      TFLite MultiplyByQuantizedMultiplier (gemmlowp semantics), see below.
 *
 * ---- Rounding formulas (the Python simulator mcugrad/quant/int8ops.py mirrors these bit-exactly) ----
 *
 * SRDHM(a, b)  (SaturatingRoundingDoublingHighMul):
 *     if a == b == INT32_MIN: INT32_MAX
 *     else: (a*b + nudge) / 2^31 with truncating (toward-zero) int64 division,
 *           nudge = 2^30 if a*b >= 0 else 1 - 2^30.
 *     Equivalent closed form: floor((a*b + 2^30) / 2^31)   (round half up, i.e. ties toward +inf).
 *
 * RDBPOT(x, e)  (RoundingDivideByPOT, 0 <= e <= 31):
 *     mask = 2^e - 1; rem = x & mask; thr = (mask >> 1) + (x < 0);
 *     (x >> e) + (rem > thr)              (arithmetic shift)
 *     Equivalent closed form: round-half-away-from-zero of x / 2^e.
 *
 * requant(acc, mult, shift):
 *     ls = max(shift, 0); rs = max(-shift, 0);
 *     a  = acc << ls  (32-bit two's-complement wrap, computed unsigned)
 *     RDBPOT(SRDHM(a, mult), rs)
 *
 * y = clamp(requant(acc, mult[ch], shift[ch]) + y_zp, act_min, act_max); relu is fused via act_min = y_zp.
 *
 * conv/fc: acc = bias[o] + sum (x - x_zp) * w  over all taps, a padded tap reading x = x_zp
 *          (so it contributes 0). The kernels compute the same integer through the exact identity
 *              acc = fbias[o] + sum x * w + x_zp * (sum of w over padded taps),
 *              fbias[o] = bias[o] - x_zp * sum_k w[o][k]
 *          where fbias is precomputed at codegen time (mcugrad.quant.int8ops.fold_bias, which
 *          rejects any layer whose partial sums could leave int32). Every kernel below that takes
 *          `bias` for conv/fc takes fbias. fc and the 1x1 kernel have no padding, so no x_zp.
 *          Kernel choice (codegen and int8ops.load_c use the same rule, int8ops.conv_kernel):
 *          groups==1, 1x1, no pad -> mg_conv1x1_nhwc_s8; groups==C==O -> mg_dwconv2d_nhwc_s8;
 *          else mg_conv2d_nhwc_s8. All three give the same bytes on any shape they accept.
 * avgpool: TFLite: count = number of in-bounds taps;
 *          y = acc > 0 ? (acc + count/2) / count : (acc - count/2) / count   (truncating '/'),
 *          i.e. round-half-away-from-zero of acc / count; then clamp.
 * maxpool: max over in-bounds taps, then clamp.
 * add:     TFLite int8 add with left_shift = 20:
 *          s1 = requant((x1 - x1_zp) << 20, x1_mult, x1_shift), s2 likewise,
 *          y = clamp(requant(s1 + s2, out_mult, out_shift) + y_zp, act_min, act_max).
 * affine:  per-channel requant of one tensor, c = i % C (C = last-axis size):
 *          y = clamp(requant(x - x_zp, mult[c], shift[c]) + bias[c] + y_zp, act_min, act_max).
 *          This is the unfused `bias_add` (bias[c] = round(b_c / y_scale), act_min = -128) and
 *          the unfused `relu` (bias[c] = 0, act_min = y_zp); see mcugrad/quant/QUANT.md.
 * softmax: integer-only LUT softmax; output has fixed scale 1/256, zero point -128 (as TFLite).
 *          d = max(row) - x_i in [0,255]; e_i = exp_lut[d] (exp_lut[d] = round(exp(-d*x_scale) * 2^B),
 *          exp_lut[0] > 0, built at compile time by int8ops.softmax_exp_lut);
 *          sum = sum_i e_i (int64); q = ((e_i << 8) + sum/2) / sum; y = clamp(q - 128, -128, 127).
 * pad:     fills with y_zp (spatial NHWC pad: top/bottom/left/right).
 */
#ifndef MG_INT8_H
#define MG_INT8_H

#include <stddef.h>
#include <stdint.h>

/* SRDHM via its closed form floor((a*b + 2^30) / 2^31), a == b == INT32_MIN excepted (above).
 * Proof that it equals the truncating-nudge form: if ab >= 0 the numerator ab + 2^30 is >= 0, so
 * truncation is floor. If ab < 0 then n = ab + 1 - 2^30 < 0 and trunc(n / 2^31) = ceil(n / 2^31)
 * = floor((n + 2^31 - 1) / 2^31) = floor((ab + 2^30) / 2^31). floor(p / 2^31) is the arithmetic
 * shift p >> 31 (assumed, as for int32 below), and the result fits int32 except at MIN*MIN.
 *
 * MG_SRDHM_SPLIT16 (default on ARMv6-M, which has no 32x32->64 multiply and would call
 * __aeabi_lmul, a full 64x64 product): the same floor from four 16x16 products in 32-bit
 * arithmetic. a = ah*2^16 + al, b = bh*2^16 + bl, al, bl in [0, 2^16), ah, bh in [-2^15, 2^15):
 *   ab + 2^30 = ah*bh*2^32 + (ah*bl + al*bh)*2^16 + al*bl + 2^30
 * Every product fits: al*bl <= (2^16-1)^2 < 2^32 (uint32), |ah*bl|, |al*bh| < 2^31,
 * |ah*bh| <= 2^30 (int32). Accumulate it as hi*2^32 + lo with lo in [0, 2^32): each m*2^16
 * term (m = ah*bl or al*bh) adds floor(m / 2^16) to hi and (m mod 2^16)*2^16 to lo, every lo
 * addition carrying into hi. Then floor((ab + 2^30) / 2^31) = 2*hi + (lo >> 31). hi itself is
 * floor((ab + 2^30) / 2^32), within int32 for every input, so no intermediate wraps beyond the
 * final mod-2^32 combine, which is exact because the result fits int32.
 * tests/test_int8_kernels.py builds this path on the host and checks it against the bigint
 * reference on the same cases as the default path. */
static inline int32_t mg_srdhm(int32_t a, int32_t b)
{
    if (a == INT32_MIN && b == INT32_MIN) {
        return INT32_MAX;
    }
#if defined(MG_SRDHM_SPLIT16) || (defined(__ARM_ARCH_6M__) && !defined(MG_SRDHM_NO_SPLIT16))
    {
        const uint32_t al = (uint32_t)a & 0xFFFFu, bl = (uint32_t)b & 0xFFFFu;
        const int32_t ah = a >> 16, bh = b >> 16;
        const int32_t m1 = ah * (int32_t)bl, m2 = (int32_t)al * bh;
        uint32_t lo = al * bl, t;
        uint32_t hi = (uint32_t)(ah * bh) + (uint32_t)(m1 >> 16) + (uint32_t)(m2 >> 16);
        t = lo + (1u << 30);             hi += t < lo; lo = t;
        t = lo + ((uint32_t)m1 << 16);   hi += t < lo; lo = t;
        t = lo + ((uint32_t)m2 << 16);   hi += t < lo; lo = t;
        return (int32_t)((hi << 1) | (lo >> 31));
    }
#else
    return (int32_t)(((int64_t)a * (int64_t)b + ((int64_t)1 << 30)) >> 31);
#endif
}

/* One output channel's requant parameters, everything that depends only on (mult, shift), so a
 * kernel computes them once per channel instead of once per output (mg_requant is make + apply).
 * ls = max(shift, 0), rs = max(-shift, 0), mask = 2^rs - 1 (<= INT32_MAX since rs <= 31),
 * thr = mask >> 1, the RDBPOT threshold before its sign term. */
typedef struct {
    int32_t mult;
    int ls, rs;
    int32_t mask, thr;
} mg_rq_t;

static inline mg_rq_t mg_rq_make(int32_t mult, int32_t shift)
{
    mg_rq_t q;
    q.mult = mult;
    q.ls = shift > 0 ? (int)shift : 0;
    q.rs = shift > 0 ? 0 : (int)-shift;
    q.mask = (int32_t)((1u << q.rs) - 1u);
    q.thr = q.mask >> 1;
    return q;
}

/* requant = RDBPOT(SRDHM(acc << ls, mult), rs); the RDBPOT line is the formula above with
 * mask and (mask >> 1) taken from q. Arithmetic right shift assumed for negative int32 (true for
 * gcc/clang/arm/xtensa). */
static inline int32_t mg_rq_apply(int32_t acc, mg_rq_t q)
{
    const int32_t x = mg_srdhm((int32_t)((uint32_t)acc << q.ls), q.mult);
    return (x >> q.rs) + ((x & q.mask) > q.thr + (x < 0 ? 1 : 0) ? 1 : 0);
}

static inline int32_t mg_requant(int32_t acc, int32_t mult, int shift)
{
    return mg_rq_apply(acc, mg_rq_make(mult, shift));
}

static inline int8_t mg_clamp_s8(int32_t v, int32_t lo, int32_t hi)
{
    return (int8_t)(v < lo ? lo : (v > hi ? hi : v));
}

/* sum a[i]*b[i] and sum a[i] over n contiguous int8s (plain loops; the compiler may vectorise). */
static inline int32_t mg_dot_s8(const int8_t *a, const int8_t *b, int n)
{
    int32_t acc = 0;
    int i;
    for (i = 0; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}

/* Two output channels at once: *a0 += x.w0, *a1 += x.w1 (one x load feeds two MACs). */
static inline void mg_dot2_s8(const int8_t *x, const int8_t *w0, const int8_t *w1, int n,
                              int32_t *a0, int32_t *a1)
{
    int32_t s0 = 0, s1 = 0;
    const int8_t *const end = x + n;
    for (; x != end; x++, w0++, w1++) {
        const int32_t v = *x;
        s0 += v * (int32_t)*w0;
        s1 += v * (int32_t)*w1;
    }
    *a0 += s0;
    *a1 += s1;
}

/* Output stage shared by conv/fc: requant, add the output zero point, clamp. */
static inline int8_t mg_out_s8(int32_t acc, int32_t mult, int32_t shift, int32_t y_zp,
                               int32_t act_min, int32_t act_max)
{
    return mg_clamp_s8(mg_requant(acc, mult, (int)shift) + y_zp, act_min, act_max);
}

/* The same output stage with the channel's requant parameters precomputed (mg_rq_make). */
static inline int8_t mg_rq_out_s8(int32_t acc, mg_rq_t q, int32_t y_zp, int32_t act_min, int32_t act_max)
{
    return mg_clamp_s8(mg_rq_apply(acc, q) + y_zp, act_min, act_max);
}

static inline int32_t mg_sum_s8(const int8_t *a, int n)
{
    int32_t s = 0;
    int i;
    for (i = 0; i < n; i++) s += a[i];
    return s;
}

/* Sum of one OHWI filter's weights over the taps outside rows [ky0, ky1) x columns [kx0, kx1):
 * the padded taps of a border pixel, each of which reads x_zp ("conv/fc" above).
 * Needs kx0 <= kx1 (callers pass all-zero ranges for a window entirely in padding). */
static inline int32_t mg_padsum_s8(const int8_t *wo, int KH, int KW, int CG, int ky0, int ky1, int kx0, int kx1)
{
    const int KR = KW * CG;
    int32_t pad = 0;
    int ky;
    for (ky = 0; ky < KH; ky++, wo += KR) {
        if (ky < ky0 || ky >= ky1) {
            pad += mg_sum_s8(wo, KR);
        } else {
            pad += mg_sum_s8(wo, kx0 * CG) + mg_sum_s8(wo + kx1 * CG, (KW - kx1) * CG);
        }
    }
    return pad;
}

/* Non-inline export of mg_requant for host testing via ctypes. */
int32_t mg_requant_s32(int32_t acc, int32_t mult, int shift);

/* x: NHWC [N,H,W,C]; w: OHWI [O,KH,KW,C/groups]; y: NHWC [N,OH,OW,O],
 * OH = (H + 2*PH - KH)/SH + 1, OW likewise. bias = fbias (folded, see above). Any groups. */
void mg_conv2d_nhwc_s8(const int8_t *x, int N, int H, int W, int C,
                       const int8_t *w, int O, int KH, int KW,
                       const int32_t *bias, int8_t *y,
                       int SH, int SW, int PH, int PW, int groups,
                       int32_t x_zp, int32_t y_zp,
                       const int32_t *out_mult, const int32_t *out_shift,
                       int32_t act_min, int32_t act_max);

/* Pointwise: KH = KW = 1, no padding, groups = 1, any stride; w: [O,C]. OH = (H-1)/SH + 1. */
void mg_conv1x1_nhwc_s8(const int8_t *x, int N, int H, int W, int C,
                        const int8_t *w, int O, const int32_t *bias, int8_t *y,
                        int SH, int SW, int32_t y_zp,
                        const int32_t *out_mult, const int32_t *out_shift,
                        int32_t act_min, int32_t act_max);

/* Depthwise, channel multiplier 1: groups = C = O; w: [C,KH,KW,1]. */
void mg_dwconv2d_nhwc_s8(const int8_t *x, int N, int H, int W, int C,
                         const int8_t *w, int KH, int KW,
                         const int32_t *bias, int8_t *y,
                         int SH, int SW, int PH, int PW,
                         int32_t x_zp, int32_t y_zp,
                         const int32_t *out_mult, const int32_t *out_shift,
                         int32_t act_min, int32_t act_max);

/* x: [N,K]; w: [M,K]; y: [N,M]; bias = fbias. */
void mg_fc_s8(const int8_t *x, int N, int K, const int8_t *w, int M,
              const int32_t *bias, int8_t *y, int32_t y_zp,
              const int32_t *out_mult, const int32_t *out_shift,
              int32_t act_min, int32_t act_max);

void mg_maxpool2d_nhwc_s8(const int8_t *x, int N, int H, int W, int C, int8_t *y,
                          int KH, int KW, int SH, int SW, int PH, int PW,
                          int32_t act_min, int32_t act_max);

void mg_avgpool2d_nhwc_s8(const int8_t *x, int N, int H, int W, int C, int8_t *y,
                          int KH, int KW, int SH, int SW, int PH, int PW,
                          int32_t act_min, int32_t act_max);

void mg_add_s8(int n, const int8_t *x1, int32_t x1_zp, int32_t x1_mult, int x1_shift,
               const int8_t *x2, int32_t x2_zp, int32_t x2_mult, int x2_shift,
               int8_t *y, int32_t y_zp, int32_t out_mult, int out_shift,
               int32_t act_min, int32_t act_max);

/* x, y: [n]; per-channel params indexed by i % C (C = size of the last axis). */
void mg_affine_s8(const int8_t *x, int n, int C, const int32_t *bias, int8_t *y,
                  int32_t x_zp, int32_t y_zp,
                  const int32_t *out_mult, const int32_t *out_shift,
                  int32_t act_min, int32_t act_max);

/* x, y: [N,C]; exp_lut: 256 entries. */
void mg_softmax_s8(const int8_t *x, int N, int C, const int32_t *exp_lut, int8_t *y);

/* y: [N, H+PT+PB, W+PL+PR, C]. */
void mg_pad_s8(const int8_t *x, int N, int H, int W, int C, int8_t *y,
               int PT, int PB, int PL, int PR, int32_t y_zp);

void mg_transpose_nchw_to_nhwc_s8(const int8_t *x, int N, int C, int H, int W, int8_t *y);

#endif /* MG_INT8_H */
