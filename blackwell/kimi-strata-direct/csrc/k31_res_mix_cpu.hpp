#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if !defined(__CUDACC__) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

// Exact host reference and shared ABI for Kimi-K3.1 cross-layer residual attention
// (llama_model_kimi_k31::graph::res_mix).
//
// Mathematical definition per token t in [0, width):
//   - Raw checkpoint stack src[t, k, 0..cols-1] for k in [0, depth), plus current stream cur[t, 0..cols-1].
//   - Optional pre-normalized checkpoint stack src_norm[t, k, 0..cols-1] (matches LLAMA_KIMI_FAST_RES_NORM=1).
//   - Score logits over K + 1 streams using RMS-normalized activations and FP32 score_w[0..cols-1]:
//       score[k] = dot(src_norm[t, k], score_w)                             if src_norm != nullptr
//       score[k] = dot(src[t, k], score_w) * rsqrt(mean_sq(src[t, k])+eps)  if src_norm == nullptr
//       score[K] = dot(cur[t], score_w) * rsqrt(mean_sq(cur[t]) + eps)
//   - Numerically stable softmax over K + 1 logits (scale = 1.0f):
//       probs = softmax(score[0..K])
//   - Weighted sum over RAW unnormalized streams:
//       out[t, i] = sum_{k=0}^{K-1} probs[k] * src[t, k, i] + probs[K] * cur[t, i]
//
// Supported element types T:
//   - float    (FP32, matching current kimi-k31.cpp GGML_TYPE_F32 graph)
//   - uint16_t (BF16 bit pattern, with FP32 score_w and FP32 accumulation/softmax)
namespace k31_resmix {

constexpr int kDefaultEmbd  = 7168; // Kimi-K3.1-Pro n_embd
constexpr int kMaxEmbd      = 65536;
constexpr int kMaxDepth     = 16;   // Kimi-K3.1-Pro uses K=1..12 (93 layers, block_size=8)
constexpr int kMaxTokens    = 8;    // Decode / speculative verify widths W=1..8
constexpr int kBlockThreads = 256;
constexpr int kWarps        = kBlockThreads / 32;

inline int enabled(const char * s) {
    if (!s || !std::strcmp(s, "0")) {
        return 0;
    }
    return !std::strcmp(s, "1") ? 1 : -1;
}

template <typename T>
struct Plan {
    const T *     src;            // [cols, depth, width], raw checkpoints
    const T *     src_norm;       // optional [cols, depth, width], pre-normalized checkpoints
    const T *     cur;            // [cols, width], current residual stream
    const float * score_w;        // [cols], 1D FP32 score weight
    T *           out;            // [cols, width], mixed residual output
    uint32_t *    error;          // [width], per-token status flag (0 = ok, 1 = non-finite)
    size_t        src_bytes;
    size_t        src_norm_bytes;
    size_t        cur_bytes;
    size_t        score_w_bytes;
    size_t        out_bytes;
    size_t        error_bytes;
    size_t        src_s1;         // element stride between checkpoints (>= cols, multiple of 4)
    size_t        src_s2;         // element stride between tokens (>= depth * src_s1, multiple of 4)
    size_t        src_norm_s1;    // element stride between pre-normalized checkpoints
    size_t        src_norm_s2;    // element stride between pre-normalized tokens
    size_t        cur_s1;         // element stride between cur tokens (>= cols, multiple of 4)
    size_t        out_s1;         // element stride between out tokens (>= cols, multiple of 4)
    float         eps;            // RMSNorm epsilon (finite, >= 0.0f)
    int           cols;           // n_embd (4..kMaxEmbd, multiple of 4)
    int           depth;          // n_ckpt (1..kMaxDepth)
    int           width;          // n_tokens (1..kMaxTokens)
};

using PlanF32  = Plan<float>;
using PlanBF16 = Plan<uint16_t>;

namespace detail {

inline bool mul_overflow(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > (std::numeric_limits<size_t>::max)() / a) {
        return true;
    }
    out = a * b;
    return false;
}

inline bool add_overflow(size_t a, size_t b, size_t & out) {
    if (b > (std::numeric_limits<size_t>::max)() - a) {
        return true;
    }
    out = a + b;
    return false;
}

inline bool stack_span_bytes(size_t elem_size, int cols, int depth, int width,
                             size_t s1, size_t s2, size_t & bytes_out) {
    const size_t c = static_cast<size_t>(cols);
    const size_t k = static_cast<size_t>(depth);
    const size_t w = static_cast<size_t>(width);
    if (s1 < c || (s1 % 4u) != 0u || (s2 % 4u) != 0u) {
        return false;
    }
    size_t min_s2 = 0;
    if (mul_overflow(k, s1, min_s2) || s2 < min_s2) {
        return false;
    }
    size_t tok_off = 0;
    size_t ckpt_off = 0;
    size_t elems = 0;
    if (mul_overflow(w - 1u, s2, tok_off) ||
        mul_overflow(k - 1u, s1, ckpt_off) ||
        add_overflow(tok_off, ckpt_off, elems) ||
        add_overflow(elems, c, elems) ||
        mul_overflow(elems, elem_size, bytes_out)) {
        return false;
    }
    return true;
}

inline bool matrix_span_bytes(size_t elem_size, int cols, int width,
                              size_t s1, size_t & bytes_out) {
    const size_t c = static_cast<size_t>(cols);
    const size_t w = static_cast<size_t>(width);
    if (s1 < c || (s1 % 4u) != 0u) {
        return false;
    }
    size_t tok_off = 0;
    size_t elems = 0;
    if (mul_overflow(w - 1u, s1, tok_off) ||
        add_overflow(tok_off, c, elems) ||
        mul_overflow(elems, elem_size, bytes_out)) {
        return false;
    }
    return true;
}

struct Span {
    uintptr_t lo;
    uintptr_t hi;
    bool      writable;
};

inline bool spans_overlap(const Span & a, const Span & b) {
    return a.lo < b.hi && b.lo < a.hi;
}

inline bool push_span(Span * list, int & count, const void * ptr,
                      size_t cap, size_t need, size_t align, bool writable) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (!addr || (addr % align) != 0u || cap < need ||
        addr > (std::numeric_limits<uintptr_t>::max)() - need) {
        return false;
    }
    const Span cur{addr, addr + need, writable};
    for (int i = 0; i < count; ++i) {
        if ((cur.writable || list[i].writable) && spans_overlap(cur, list[i])) {
            return false;
        }
    }
    list[count++] = cur;
    return true;
}

} // namespace detail

// Validate dimensions, strides, alignment, capacities, and non-aliasing of outputs.
// Caller owns all buffers through stream completion.
template <typename T>
inline bool valid(const Plan<T> & p) {
    static_assert(std::is_same<T, float>::value || std::is_same<T, uint16_t>::value,
                  "k31_resmix::Plan<T> supports float (FP32) and uint16_t (BF16) only");

    if (p.cols < 4 || p.cols > kMaxEmbd || (p.cols % 4) != 0) {
        return false;
    }
    if (p.depth < 1 || p.depth > kMaxDepth) {
        return false;
    }
    if (p.width < 1 || p.width > kMaxTokens) {
        return false;
    }
    if (!std::isfinite(p.eps) || p.eps < 0.0f) {
        return false;
    }

    size_t need_src = 0;
    size_t need_src_norm = 0;
    size_t need_cur = 0;
    size_t need_out = 0;
    const size_t need_w   = static_cast<size_t>(p.cols) * sizeof(float);
    const size_t need_err = static_cast<size_t>(p.width) * sizeof(uint32_t);

    if (!detail::stack_span_bytes(sizeof(T), p.cols, p.depth, p.width,
                                  p.src_s1, p.src_s2, need_src)) {
        return false;
    }
    if (p.src_norm != nullptr) {
        if (!detail::stack_span_bytes(sizeof(T), p.cols, p.depth, p.width,
                                      p.src_norm_s1, p.src_norm_s2, need_src_norm)) {
            return false;
        }
    }
    if (!detail::matrix_span_bytes(sizeof(T), p.cols, p.width, p.cur_s1, need_cur) ||
        !detail::matrix_span_bytes(sizeof(T), p.cols, p.width, p.out_s1, need_out)) {
        return false;
    }

    const size_t vec_align = 4u * sizeof(T);
    detail::Span spans[6];
    int count = 0;
    if (!detail::push_span(spans, count, p.src, p.src_bytes, need_src, vec_align, false)) {
        return false;
    }
    if (p.src_norm != nullptr) {
        if (!detail::push_span(spans, count, p.src_norm, p.src_norm_bytes, need_src_norm,
                               vec_align, false)) {
            return false;
        }
    }
    if (!detail::push_span(spans, count, p.cur, p.cur_bytes, need_cur, vec_align, false) ||
        !detail::push_span(spans, count, p.score_w, p.score_w_bytes, need_w, 16u, false) ||
        !detail::push_span(spans, count, p.out, p.out_bytes, need_out, vec_align, true) ||
        !detail::push_span(spans, count, p.error, p.error_bytes, need_err, 4u, true)) {
        return false;
    }
    return true;
}

template <typename T>
inline Plan<T> make_contiguous_plan(const T * src, const T * src_norm, const T * cur,
                                    const float * score_w, T * out, uint32_t * error,
                                    int cols, int depth, int width, float eps) {
    Plan<T> p{};
    const size_t c = cols > 0 ? static_cast<size_t>(cols) : 0u;
    const size_t k = depth > 0 ? static_cast<size_t>(depth) : 0u;
    const size_t w = width > 0 ? static_cast<size_t>(width) : 0u;
    p.src            = src;
    p.src_norm       = src_norm;
    p.cur            = cur;
    p.score_w        = score_w;
    p.out            = out;
    p.error          = error;
    p.src_s1         = c;
    p.src_s2         = c * k;
    p.src_norm_s1    = src_norm ? c : 0u;
    p.src_norm_s2    = src_norm ? c * k : 0u;
    p.cur_s1         = c;
    p.out_s1         = c;
    p.src_bytes      = c * k * w * sizeof(T);
    p.src_norm_bytes = src_norm ? c * k * w * sizeof(T) : 0u;
    p.cur_bytes      = c * w * sizeof(T);
    p.score_w_bytes  = c * sizeof(float);
    p.out_bytes      = c * w * sizeof(T);
    p.error_bytes    = w * sizeof(uint32_t);
    p.eps            = eps;
    p.cols           = cols;
    p.depth          = depth;
    p.width          = width;
    return p;
}

#ifndef __CUDACC__

inline float bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// IEEE-754 round-to-nearest-even FP32 -> BF16 (matching __float2bfloat16_rn).
inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

namespace host_detail {

template <typename T>
inline float load_elem(const T * ptr, int idx);

template <>
inline float load_elem<float>(const float * ptr, int idx) {
    return ptr[idx];
}

template <>
inline float load_elem<uint16_t>(const uint16_t * ptr, int idx) {
    return bf16_to_f32(ptr[idx]);
}

template <typename T>
inline bool store_elem_checked(T * ptr, int idx, float val);

template <>
inline bool store_elem_checked<float>(float * ptr, int idx, float val) {
    if (!std::isfinite(val)) {
        return false;
    }
    ptr[idx] = val;
    return true;
}

template <>
inline bool store_elem_checked<uint16_t>(uint16_t * ptr, int idx, float val) {
    if (!std::isfinite(val)) {
        return false;
    }
    const uint16_t b = f32_to_bf16_rn(val);
    if ((b & 0x7fffu) >= 0x7f80u) {
        return false;
    }
    ptr[idx] = b;
    return true;
}

inline float reduce8(const float lane[8]) {
    const float s0 = lane[0] + lane[4];
    const float s1 = lane[1] + lane[5];
    const float s2 = lane[2] + lane[6];
    const float s3 = lane[3] + lane[7];
    return (s0 + s1) + (s2 + s3);
}

#if defined(__AVX2__) && defined(__FMA__)
inline __m256 load8_avx2(const float * ptr) {
    return _mm256_loadu_ps(ptr);
}

inline __m256 load8_avx2(const uint16_t * ptr) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ptr));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

inline bool all_finite_avx2(__m256 v) {
    const __m256i abs_u = _mm256_and_si256(_mm256_castps_si256(v), _mm256_set1_epi32(0x7fffffff));
    const __m256i bad   = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7f7fffff));
    return _mm256_testz_si256(bad, bad) != 0;
}

inline bool store8_avx2_checked(float * ptr, __m256 v) {
    if (!all_finite_avx2(v)) {
        return false;
    }
    _mm256_storeu_ps(ptr, v);
    return true;
}

inline bool store8_avx2_checked(uint16_t * ptr, __m256 v) {
    if (!all_finite_avx2(v)) {
        return false;
    }
    const __m256i u       = _mm256_castps_si256(v);
    const __m256i lsb     = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i bias    = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
    const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
    const __m256i abs16   = _mm256_and_si256(rounded, _mm256_set1_epi32(0x7fff));
    const __m256i bad     = _mm256_cmpgt_epi32(abs16, _mm256_set1_epi32(0x7f7f));
    if (_mm256_testz_si256(bad, bad) == 0) {
        return false;
    }
    const __m128i lo      = _mm256_castsi256_si128(rounded);
    const __m128i hi      = _mm256_extracti128_si256(rounded, 1);
    const __m128i packed  = _mm_packus_epi32(lo, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(ptr), packed);
    return true;
}
#endif

// Keep identical 8-lane FMA reduction order between scalar and AVX2/FMA paths so
// both implementations match bit-for-bit across all valid shapes and dtypes.
template <typename T, bool UseAvx2, bool NeedSsq>
inline bool dot_and_ssq(const T * x, const float * w, int cols, float & dot_out, float & ssq_out) {
    float dot_lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float ssq_lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int i = 0;

#if defined(__AVX2__) && defined(__FMA__)
    if constexpr (UseAvx2) {
        __m256 vdot = _mm256_setzero_ps();
        __m256 vssq = _mm256_setzero_ps();
        for (; i + 8 <= cols; i += 8) {
            const __m256 vx = load8_avx2(x + i);
            const __m256 vw = _mm256_loadu_ps(w + i);
            if (!all_finite_avx2(vx) || !all_finite_avx2(vw)) {
                return false;
            }
            vdot = _mm256_fmadd_ps(vx, vw, vdot);
            if constexpr (NeedSsq) {
                vssq = _mm256_fmadd_ps(vx, vx, vssq);
            }
        }
        _mm256_storeu_ps(dot_lane, vdot);
        if constexpr (NeedSsq) {
            _mm256_storeu_ps(ssq_lane, vssq);
        }
    } else
#endif
    {
        for (; i + 8 <= cols; i += 8) {
            for (int l = 0; l < 8; ++l) {
                const float xv = load_elem(x, i + l);
                const float wv = w[i + l];
                if (!std::isfinite(xv) || !std::isfinite(wv)) {
                    return false;
                }
                dot_lane[l] = std::fmaf(xv, wv, dot_lane[l]);
                if constexpr (NeedSsq) {
                    ssq_lane[l] = std::fmaf(xv, xv, ssq_lane[l]);
                }
            }
        }
    }

    // Tail of 4 elements when cols % 8 == 4 (cols is guaranteed multiple of 4).
    for (int l = 0; i + l < cols; ++l) {
        const float xv = load_elem(x, i + l);
        const float wv = w[i + l];
        if (!std::isfinite(xv) || !std::isfinite(wv)) {
            return false;
        }
        dot_lane[l] = std::fmaf(xv, wv, dot_lane[l]);
        if constexpr (NeedSsq) {
            ssq_lane[l] = std::fmaf(xv, xv, ssq_lane[l]);
        }
    }

    dot_out = reduce8(dot_lane);
    ssq_out = NeedSsq ? reduce8(ssq_lane) : 0.0f;
    return std::isfinite(dot_out) && (!NeedSsq || std::isfinite(ssq_out));
}

template <typename T, bool UseAvx2>
inline bool res_mix_impl(const Plan<T> & p) {
    if (!valid(p)) {
        return false;
    }

    const int D = p.cols;
    const int K = p.depth;
    const int W = p.width;
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool has_norm = (p.src_norm != nullptr);
    bool all_ok = true;

    for (int t = 0; t < W; ++t) {
        const T * src_tok      = p.src + static_cast<size_t>(t) * p.src_s2;
        const T * src_norm_tok = has_norm ? (p.src_norm + static_cast<size_t>(t) * p.src_norm_s2)
                                          : nullptr;
        const T * cur_tok      = p.cur + static_cast<size_t>(t) * p.cur_s1;
        T *       out_tok      = p.out + static_cast<size_t>(t) * p.out_s1;

        float scores[kMaxDepth + 1];
        bool tok_ok = true;

        for (int k = 0; k < K && tok_ok; ++k) {
            float dot = 0.0f;
            float ssq = 0.0f;
            if (has_norm) {
                const T * ckpt_n = src_norm_tok + static_cast<size_t>(k) * p.src_norm_s1;
                tok_ok = dot_and_ssq<T, UseAvx2, false>(ckpt_n, p.score_w, D, dot, ssq);
                scores[k] = dot;
            } else {
                const T * ckpt = src_tok + static_cast<size_t>(k) * p.src_s1;
                tok_ok = dot_and_ssq<T, UseAvx2, true>(ckpt, p.score_w, D, dot, ssq);
                const float mean_sq = std::fmaf(ssq, inv_d, p.eps);
                const float inv_rms = (mean_sq > 0.0f) ? (1.0f / std::sqrt(mean_sq)) : 0.0f;
                scores[k] = dot * inv_rms;
                tok_ok = tok_ok && std::isfinite(inv_rms) && std::isfinite(scores[k]);
            }
        }

        if (tok_ok) {
            float dot_cur = 0.0f;
            float ssq_cur = 0.0f;
            tok_ok = dot_and_ssq<T, UseAvx2, true>(cur_tok, p.score_w, D, dot_cur, ssq_cur);
            const float mean_sq = std::fmaf(ssq_cur, inv_d, p.eps);
            const float inv_rms = (mean_sq > 0.0f) ? (1.0f / std::sqrt(mean_sq)) : 0.0f;
            scores[K] = dot_cur * inv_rms;
            tok_ok = tok_ok && std::isfinite(inv_rms) && std::isfinite(scores[K]);
        }

        if (!tok_ok) {
            p.error[t] = 1u;
            all_ok = false;
            continue;
        }

        float max_s = scores[0];
        for (int r = 1; r <= K; ++r) {
            if (scores[r] > max_s) {
                max_s = scores[r];
            }
        }

        float probs[kMaxDepth + 1];
        float sum_e = 0.0f;
        for (int r = 0; r <= K; ++r) {
            const float e = std::exp(scores[r] - max_s);
            probs[r] = e;
            sum_e += e;
        }
        if (!std::isfinite(sum_e) || !(sum_e > 0.0f)) {
            p.error[t] = 1u;
            all_ok = false;
            continue;
        }
        const float inv_sum = 1.0f / sum_e;
        for (int r = 0; r <= K; ++r) {
            probs[r] *= inv_sum;
        }

        int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
        if constexpr (UseAvx2) {
            const __m256 vp_cur = _mm256_set1_ps(probs[K]);
            for (; i + 8 <= D; i += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int k = 0; k < K; ++k) {
                    const __m256 vx = load8_avx2(src_tok + static_cast<size_t>(k) * p.src_s1 + i);
                    if (!all_finite_avx2(vx)) {
                        tok_ok = false;
                    }
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(probs[k]), vx, acc);
                }
                const __m256 vc = load8_avx2(cur_tok + i);
                if (!all_finite_avx2(vc)) {
                    tok_ok = false;
                }
                acc = _mm256_fmadd_ps(vp_cur, vc, acc);
                if (!store8_avx2_checked(out_tok + i, acc)) {
                    tok_ok = false;
                }
            }
        } else
#endif
        {
            for (; i + 8 <= D; i += 8) {
                for (int l = 0; l < 8; ++l) {
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const float xv = load_elem(src_tok + static_cast<size_t>(k) * p.src_s1, i + l);
                        if (!std::isfinite(xv)) {
                            tok_ok = false;
                        }
                        acc = std::fmaf(probs[k], xv, acc);
                    }
                    const float cv = load_elem(cur_tok, i + l);
                    if (!std::isfinite(cv)) {
                        tok_ok = false;
                    }
                    acc = std::fmaf(probs[K], cv, acc);
                    if (!store_elem_checked(out_tok, i + l, acc)) {
                        tok_ok = false;
                    }
                }
            }
        }

        for (; i < D; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float xv = load_elem(src_tok + static_cast<size_t>(k) * p.src_s1, i);
                if (!std::isfinite(xv)) {
                    tok_ok = false;
                }
                acc = std::fmaf(probs[k], xv, acc);
            }
            const float cv = load_elem(cur_tok, i);
            if (!std::isfinite(cv)) {
                tok_ok = false;
            }
            acc = std::fmaf(probs[K], cv, acc);
            if (!store_elem_checked(out_tok, i, acc)) {
                tok_ok = false;
            }
        }

        p.error[t] = tok_ok ? 0u : 1u;
        if (!tok_ok) {
            all_ok = false;
        }
    }

    return all_ok;
}

} // namespace host_detail

template <typename T>
inline bool res_mix_scalar(const Plan<T> & p) {
    return host_detail::res_mix_impl<T, false>(p);
}

template <typename T>
inline bool res_mix_avx2(const Plan<T> & p) {
#if defined(__AVX2__) && defined(__FMA__)
    return host_detail::res_mix_impl<T, true>(p);
#else
    return host_detail::res_mix_impl<T, false>(p);
#endif
}

#endif // !__CUDACC__

} // namespace k31_resmix
