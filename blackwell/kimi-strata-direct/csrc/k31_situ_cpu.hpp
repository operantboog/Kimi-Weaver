#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

// Exact host reference (scalar + AVX2/FMA) and layout validator for Kimi K3.1 SiTU:
//   situ(g, u) = beta * tanh(g * (1 / beta)) * sigmoid(g) * lin(u)
//   lin(u)     = linear_beta * tanh(u * (1 / linear_beta))   if linear_beta > 0
//              = u                                           if linear_beta <= 0
// Matches llama.cpp kimi_k31_situ op order and ggml-cuda unary/scale semantics.
namespace k31_situ {

constexpr float DEFAULT_BETA        = 4.0f;
constexpr float DEFAULT_LINEAR_BETA = 25.0f;
constexpr int   DENSE_LEAD_N_FF     = 33792;
constexpr int   SHARED_FFN_N_FF     = 6144;
constexpr int   ROUTED_EXP_N_FF     = 3072;
constexpr int   MAX_DECODE_WIDTH    = 8;

struct Job {
    const float * gate;
    const float * up;
    float       * dst;
    int64_t       ne0;
    int64_t       ne1;
    int64_t       ne2;
    int64_t       ne3;
    int64_t       g_s1;
    int64_t       g_s2;
    int64_t       g_s3;
    int64_t       u_s1;
    int64_t       u_s2;
    int64_t       u_s3;
    size_t        gate_bytes;
    size_t        up_bytes;
    size_t        dst_bytes;
    float         beta;
    float         linear_beta;
};

inline int enabled(const char * s) {
    if (!s || !std::strcmp(s, "0")) {
        return 0;
    }
    return !std::strcmp(s, "1") ? 1 : -1;
}

inline Job make_contiguous_job(
        const float * gate, const float * up, float * dst,
        int64_t ne0, int64_t nrows,
        float beta = DEFAULT_BETA, float linear_beta = DEFAULT_LINEAR_BETA) {
    const size_t bytes = (ne0 > 0 && nrows > 0)
        ? static_cast<size_t>(ne0) * static_cast<size_t>(nrows) * sizeof(float)
        : 0u;
    Job j{};
    j.gate        = gate;
    j.up          = up;
    j.dst         = dst;
    j.ne0         = ne0;
    j.ne1         = nrows;
    j.ne2         = 1;
    j.ne3         = 1;
    j.g_s1        = ne0;
    j.g_s2        = ne0 * nrows;
    j.g_s3        = ne0 * nrows;
    j.u_s1        = ne0;
    j.u_s2        = ne0 * nrows;
    j.u_s3        = ne0 * nrows;
    j.gate_bytes  = bytes;
    j.up_bytes    = bytes;
    j.dst_bytes   = bytes;
    j.beta        = beta;
    j.linear_beta = linear_beta;
    return j;
}

inline bool is_contiguous(const Job & j) {
    if (j.ne0 <= 0 || j.ne1 <= 0 || j.ne2 <= 0 || j.ne3 <= 0) {
        return false;
    }
    const bool g_ok =
        (j.ne1 == 1 || j.g_s1 == j.ne0) &&
        (j.ne2 == 1 || j.g_s2 == j.ne0 * j.ne1) &&
        (j.ne3 == 1 || j.g_s3 == j.ne0 * j.ne1 * j.ne2);
    const bool u_ok =
        (j.ne1 == 1 || j.u_s1 == j.ne0) &&
        (j.ne2 == 1 || j.u_s2 == j.ne0 * j.ne1) &&
        (j.ne3 == 1 || j.u_s3 == j.ne0 * j.ne1 * j.ne2);
    return g_ok && u_ok;
}

namespace detail {

inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool add_u64_checked(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool strided_span_bytes(
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t s1, int64_t s2, int64_t s3, size_t & out_bytes) {
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0) {
        return false;
    }
    if ((ne1 > 1 && s1 < 0) || (ne2 > 1 && s2 < 0) || (ne3 > 1 && s3 < 0)) {
        return false;
    }
    uint64_t max_idx = static_cast<uint64_t>(ne0 - 1);
    uint64_t term = 0;
    if (ne1 > 1) {
        if (!mul_u64_checked(static_cast<uint64_t>(ne1 - 1), static_cast<uint64_t>(s1), term) ||
            !add_u64_checked(max_idx, term, max_idx)) {
            return false;
        }
    }
    if (ne2 > 1) {
        if (!mul_u64_checked(static_cast<uint64_t>(ne2 - 1), static_cast<uint64_t>(s2), term) ||
            !add_u64_checked(max_idx, term, max_idx)) {
            return false;
        }
    }
    if (ne3 > 1) {
        if (!mul_u64_checked(static_cast<uint64_t>(ne3 - 1), static_cast<uint64_t>(s3), term) ||
            !add_u64_checked(max_idx, term, max_idx)) {
            return false;
        }
    }
    uint64_t count = 0;
    uint64_t bytes = 0;
    if (!add_u64_checked(max_idx, 1u, count) ||
        !mul_u64_checked(count, sizeof(float), bytes) ||
        bytes > std::numeric_limits<size_t>::max()) {
        return false;
    }
    out_bytes = static_cast<size_t>(bytes);
    return true;
}

inline bool range_ok(const void * ptr, size_t cap, size_t needed, uintptr_t & lo, uintptr_t & hi) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (!addr || (addr % alignof(float)) != 0 || cap < needed ||
        addr > std::numeric_limits<uintptr_t>::max() - needed) {
        return false;
    }
    lo = addr;
    hi = addr + needed;
    return true;
}

inline bool ranges_overlap(uintptr_t lo_a, uintptr_t hi_a, uintptr_t lo_b, uintptr_t hi_b) {
    return lo_a < hi_b && lo_b < hi_a;
}

}  // namespace detail

// Reject invalid shapes, nonfinite parameters, insufficient buffer capacity, or dst aliasing.
// Read-only aliasing (gate == up) is allowed; dst must be disjoint from both gate and up.
inline bool valid(const Job & j) {
    if (j.ne0 <= 0 || j.ne1 <= 0 || j.ne2 <= 0 || j.ne3 <= 0) {
        return false;
    }
    if (!std::isfinite(j.beta) || j.beta <= 0.0f || !std::isfinite(j.linear_beta)) {
        return false;
    }
    const float inv_beta = 1.0f / j.beta;
    if (!std::isfinite(inv_beta)) {
        return false;
    }
    if (j.linear_beta > 0.0f && !std::isfinite(1.0f / j.linear_beta)) {
        return false;
    }

    uint64_t r12 = 0, nrows = 0, n_total = 0, dst_need_u64 = 0;
    if (!detail::mul_u64_checked(static_cast<uint64_t>(j.ne1), static_cast<uint64_t>(j.ne2), r12) ||
        !detail::mul_u64_checked(r12, static_cast<uint64_t>(j.ne3), nrows) ||
        !detail::mul_u64_checked(nrows, static_cast<uint64_t>(j.ne0), n_total) ||
        !detail::mul_u64_checked(n_total, sizeof(float), dst_need_u64) ||
        nrows > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        n_total > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        dst_need_u64 > std::numeric_limits<size_t>::max()) {
        return false;
    }

    size_t g_need = 0, u_need = 0;
    if (!detail::strided_span_bytes(j.ne0, j.ne1, j.ne2, j.ne3, j.g_s1, j.g_s2, j.g_s3, g_need) ||
        !detail::strided_span_bytes(j.ne0, j.ne1, j.ne2, j.ne3, j.u_s1, j.u_s2, j.u_s3, u_need)) {
        return false;
    }

    uintptr_t g_lo = 0, g_hi = 0, u_lo = 0, u_hi = 0, d_lo = 0, d_hi = 0;
    if (!detail::range_ok(j.gate, j.gate_bytes, g_need, g_lo, g_hi) ||
        !detail::range_ok(j.up,   j.up_bytes,   u_need, u_lo, u_hi) ||
        !detail::range_ok(j.dst,  j.dst_bytes,  static_cast<size_t>(dst_need_u64), d_lo, d_hi)) {
        return false;
    }
    if (detail::ranges_overlap(d_lo, d_hi, g_lo, g_hi) ||
        detail::ranges_overlap(d_lo, d_hi, u_lo, u_hi)) {
        return false;
    }
    return true;
}

inline float situ_scalar_elem(
        float g, float u,
        float beta, float inv_beta,
        float linear_beta, float inv_linear_beta) {
    const float act = beta * std::tanh(g * inv_beta);
    const float sig = 1.0f / (1.0f + std::exp(-g));
    const float a   = act * sig;
    const float lin = (linear_beta > 0.0f) ? (linear_beta * std::tanh(u * inv_linear_beta)) : u;
    return a * lin;
}

inline float situ_affine_scalar_elem(float g, float u, const float s[4], const float b[4]) {
    const float act = s[1] * std::tanh(s[0] * g + b[0]) + b[1];
    const float sig = 1.0f / (1.0f + std::exp(-g));
    const float lin = s[3] * std::tanh(s[2] * u + b[2]) + b[3];
    return (act * sig) * lin;
}

#if defined(__AVX2__) && defined(__FMA__)
namespace avx2 {

// Cody-Waite + degree-7 Taylor expf with split 2^(n/2) scaling for full normal+subnormal range.
// Saturates cleanly to +inf above 88.722839f, +0.0f below -103.972077f, and preserves NaN.
inline __m256 exp_ps(__m256 x) {
    const __m256 hi_lim  = _mm256_set1_ps(88.722839f);
    const __m256 lo_lim  = _mm256_set1_ps(-103.972077f);
    const __m256 log2e   = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi  = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo  = _mm256_set1_ps(1.428606765330187e-6f);

    const __m256 is_nan  = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 is_hi   = _mm256_cmp_ps(x, hi_lim, _CMP_GT_OQ);
    const __m256 is_lo   = _mm256_cmp_ps(x, lo_lim, _CMP_LT_OQ);

    const __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo_lim), hi_lim);
    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(xc, log2e),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, xc);
    r        = _mm256_fnmadd_ps(fx, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.984126984126984e-4f);  // 1/5040
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.388888888888889e-3f));  // 1/720
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333333333333333e-3f));  // 1/120
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166666666666667e-2f));  // 1/24
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.666666666666667e-1f));  // 1/6
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));                   // 1/2
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    const __m256i n    = _mm256_cvtps_epi32(fx);
    const __m256i n1   = _mm256_srai_epi32(n, 1);
    const __m256i n2   = _mm256_sub_epi32(n, n1);
    const __m256i bias = _mm256_set1_epi32(127);
    const __m256  s1   = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, bias), 23));
    const __m256  s2   = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, bias), 23));

    __m256 y = _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);
    y = _mm256_blendv_ps(y, _mm256_set1_ps(std::numeric_limits<float>::infinity()), is_hi);
    y = _mm256_blendv_ps(y, _mm256_setzero_ps(), is_lo);
    y = _mm256_blendv_ps(y, x, is_nan);
    return y;
}

// Hybrid tanhf: odd polynomial for |x| < 0.35 (preserves signed zero & subnormals),
// (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for 0.35 <= |x| < 9.5, and +-1 for |x| >= 9.5.
inline __m256 tanh_ps(__m256 x) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 sign      = _mm256_and_ps(x, sign_mask);
    const __m256 a         = _mm256_andnot_ps(sign_mask, x);
    const __m256 one       = _mm256_set1_ps(1.0f);

    const __m256 is_nan    = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 is_small  = _mm256_cmp_ps(a, _mm256_set1_ps(0.35f), _CMP_LT_OQ);
    const __m256 is_large  = _mm256_cmp_ps(a, _mm256_set1_ps(9.5f),  _CMP_GE_OQ);

    // Odd Taylor polynomial on [0, 0.35): a + a^3 * P(a^2)
    const __m256 a2 = _mm256_mul_ps(a, a);
    const __m256 a3 = _mm256_mul_ps(a2, a);
    __m256 ps = _mm256_set1_ps(3.592128036572481e-3f);               // +21844/6081075
    ps = _mm256_fmadd_ps(ps, a2, _mm256_set1_ps(-8.863235529902197e-3f));  // -1382/155925
    ps = _mm256_fmadd_ps(ps, a2, _mm256_set1_ps(2.186948853615520e-2f));   // +62/2835
    ps = _mm256_fmadd_ps(ps, a2, _mm256_set1_ps(-5.396825396825397e-2f));  // -17/315
    ps = _mm256_fmadd_ps(ps, a2, _mm256_set1_ps(1.333333333333333e-1f));   // +2/15
    ps = _mm256_fmadd_ps(ps, a2, _mm256_set1_ps(-3.333333333333333e-1f));  // -1/3
    const __m256 y_small = _mm256_fmadd_ps(a3, ps, a);

    // Mid branch: (1 - exp(-2a)) / (1 + exp(-2a))
    const __m256 a_clamped = _mm256_min_ps(a, _mm256_set1_ps(9.5f));
    const __m256 e         = exp_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0f), a_clamped));
    const __m256 y_mid     = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));

    __m256 mag = _mm256_blendv_ps(y_mid, y_small, is_small);
    mag        = _mm256_blendv_ps(mag, one, is_large);
    __m256 res = _mm256_or_ps(mag, sign);
    res        = _mm256_blendv_ps(res, x, is_nan);
    return res;
}

inline __m256 sigmoid_ps(__m256 g) {
    const __m256 one   = _mm256_set1_ps(1.0f);
    const __m256 neg_g = _mm256_xor_ps(g, _mm256_set1_ps(-0.0f));
    const __m256 e     = exp_ps(neg_g);
    return _mm256_div_ps(one, _mm256_add_ps(one, e));
}

inline __m256 situ_ps(
        __m256 g, __m256 u,
        __m256 vbeta, __m256 vinv_beta,
        bool has_linear_cap, __m256 vlin_beta, __m256 vinv_lin_beta) {
    const __m256 act = _mm256_mul_ps(vbeta, tanh_ps(_mm256_mul_ps(g, vinv_beta)));
    const __m256 sig = sigmoid_ps(g);
    const __m256 a   = _mm256_mul_ps(act, sig);
    const __m256 lin = has_linear_cap
        ? _mm256_mul_ps(vlin_beta, tanh_ps(_mm256_mul_ps(u, vinv_lin_beta)))
        : u;
    return _mm256_mul_ps(a, lin);
}

}  // namespace avx2
#endif

// Execute Kimi SiTU on host using either exact scalar or AVX2/FMA path.
// Returns false if job validation fails, or if reject_nonfinite is true and any
// input or output element is nonfinite.
template <bool USE_AVX2>
inline bool run_host(const Job & j, bool reject_nonfinite = false) {
    if (!valid(j)) {
        return false;
    }
    const float inv_beta       = 1.0f / j.beta;
    const bool  has_linear_cap = (j.linear_beta > 0.0f);
    const float inv_lin_beta   = has_linear_cap ? (1.0f / j.linear_beta) : 0.0f;
    const int64_t nrows        = j.ne1 * j.ne2 * j.ne3;

    if (reject_nonfinite) {
        for (int64_t row = 0; row < nrows; ++row) {
            const int64_t i1 = row % j.ne1;
            const int64_t i2 = (row / j.ne1) % j.ne2;
            const int64_t i3 = row / (j.ne1 * j.ne2);
            const float * gp = j.gate + i3 * j.g_s3 + i2 * j.g_s2 + i1 * j.g_s1;
            const float * up = j.up   + i3 * j.u_s3 + i2 * j.u_s2 + i1 * j.u_s1;
            for (int64_t i0 = 0; i0 < j.ne0; ++i0) {
                if (!std::isfinite(gp[i0]) || !std::isfinite(up[i0])) {
                    return false;
                }
            }
        }
    }

    auto process_span = [&](const float * gp, const float * up, float * dp, int64_t n) {
        int64_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
        if constexpr (USE_AVX2) {
            const __m256 vbeta     = _mm256_set1_ps(j.beta);
            const __m256 vinv_beta = _mm256_set1_ps(inv_beta);
            const __m256 vlin_beta = _mm256_set1_ps(j.linear_beta);
            const __m256 vinv_lin  = _mm256_set1_ps(inv_lin_beta);
            for (; i + 8 <= n; i += 8) {
                const __m256 gv = _mm256_loadu_ps(gp + i);
                const __m256 uv = _mm256_loadu_ps(up + i);
                const __m256 ov = avx2::situ_ps(gv, uv, vbeta, vinv_beta, has_linear_cap, vlin_beta, vinv_lin);
                _mm256_storeu_ps(dp + i, ov);
            }
        }
#endif
        for (; i < n; ++i) {
            dp[i] = situ_scalar_elem(gp[i], up[i], j.beta, inv_beta, j.linear_beta, inv_lin_beta);
        }
    };

    if (is_contiguous(j)) {
        process_span(j.gate, j.up, j.dst, j.ne0 * nrows);
    } else {
        for (int64_t row = 0; row < nrows; ++row) {
            const int64_t i1 = row % j.ne1;
            const int64_t i2 = (row / j.ne1) % j.ne2;
            const int64_t i3 = row / (j.ne1 * j.ne2);
            const float * gp = j.gate + i3 * j.g_s3 + i2 * j.g_s2 + i1 * j.g_s1;
            const float * up = j.up   + i3 * j.u_s3 + i2 * j.u_s2 + i1 * j.u_s1;
            float       * dp = j.dst  + row * j.ne0;
            process_span(gp, up, dp, j.ne0);
        }
    }

    if (reject_nonfinite) {
        const int64_t n_total = j.ne0 * nrows;
        for (int64_t i = 0; i < n_total; ++i) {
            if (!std::isfinite(j.dst[i])) {
                return false;
            }
        }
    }
    return true;
}

inline bool run_scalar(const Job & j, bool reject_nonfinite = false) {
    return run_host<false>(j, reject_nonfinite);
}

inline bool run_avx2(const Job & j, bool reject_nonfinite = false) {
    return run_host<true>(j, reject_nonfinite);
}

}  // namespace k31_situ
