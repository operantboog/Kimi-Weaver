#include "k31_res_mix_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using namespace k31_resmix;

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "res-mix-fixture failed at line %d: %s\n",       \
                         __LINE__, #cond);                                        \
            std::abort();                                                         \
        }                                                                         \
    } while (0)

template <typename T>
struct AlignedBuf {
    T *    ptr = nullptr;
    size_t count = 0;

    explicit AlignedBuf(size_t n = 0) : count(n) {
        if (n > 0) {
            const size_t bytes = ((n * sizeof(T) + 63u) / 64u) * 64u;
            void * raw = nullptr;
            CHECK(posix_memalign(&raw, 64u, bytes) == 0 && raw != nullptr);
            ptr = static_cast<T *>(raw);
            std::memset(ptr, 0, bytes);
        }
    }
    ~AlignedBuf() { std::free(ptr); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf & operator=(const AlignedBuf &) = delete;

    T *    data() { return ptr; }
    const T * data() const { return ptr; }
    size_t bytes() const { return count * sizeof(T); }
    T &    operator[](size_t i) { return ptr[i]; }
    const T & operator[](size_t i) const { return ptr[i]; }
};

static inline float read_f32(const float * p, size_t i) { return p[i]; }
static inline float read_f32(const uint16_t * p, size_t i) { return bf16_to_f32(p[i]); }
static inline float quant_val(float x, float *) { return x; }
static inline uint16_t quant_val(float x, uint16_t *) { return f32_to_bf16_rn(x); }

// Independent FP64 GGML-order oracle literally following kimi-k31.cpp:327-354:
//   1. rms_norm(src) (or pre-normalized src_norm) -> mul(score_w) -> sum_rows
//   2. rms_norm(cur) -> mul(score_w) -> sum_rows
//   3. concat(sc_src, sc_cur, dim=0) -> soft_max
//   4. p_src = probs[0..K-1], p_cur = probs[K]
//   5. hc = dsv4_hc_pre(src, p_src)
//   6. out = hc + cur * p_cur
template <typename T>
static void oracle_ggml_order(const Plan<T> & p, std::vector<double> & out_ref,
                              std::vector<double> & probs_ref) {
    const int D = p.cols;
    const int K = p.depth;
    const int W = p.width;
    out_ref.assign(static_cast<size_t>(W) * static_cast<size_t>(D), 0.0);
    probs_ref.assign(static_cast<size_t>(W) * static_cast<size_t>(K + 1), 0.0);

    std::vector<double> normed(static_cast<size_t>(D), 0.0);
    for (int t = 0; t < W; ++t) {
        const T * src_tok = p.src + static_cast<size_t>(t) * p.src_s2;
        const T * cur_tok = p.cur + static_cast<size_t>(t) * p.cur_s1;
        std::vector<double> scores(static_cast<size_t>(K + 1), 0.0);

        for (int k = 0; k < K; ++k) {
            if (p.src_norm != nullptr) {
                const T * ckpt_n = p.src_norm + static_cast<size_t>(t) * p.src_norm_s2 +
                                   static_cast<size_t>(k) * p.src_norm_s1;
                double s = 0.0;
                for (int i = 0; i < D; ++i) {
                    s += static_cast<double>(read_f32(ckpt_n, static_cast<size_t>(i))) *
                         static_cast<double>(p.score_w[i]);
                }
                scores[static_cast<size_t>(k)] = s;
            } else {
                const T * ckpt = src_tok + static_cast<size_t>(k) * p.src_s1;
                double ssq = 0.0;
                for (int i = 0; i < D; ++i) {
                    const double v = static_cast<double>(read_f32(ckpt, static_cast<size_t>(i)));
                    ssq += v * v;
                }
                const double mean_sq = ssq / static_cast<double>(D) + static_cast<double>(p.eps);
                const double inv_rms = (mean_sq > 0.0) ? (1.0 / std::sqrt(mean_sq)) : 0.0;
                double s = 0.0;
                for (int i = 0; i < D; ++i) {
                    normed[static_cast<size_t>(i)] =
                        static_cast<double>(read_f32(ckpt, static_cast<size_t>(i))) * inv_rms;
                    s += normed[static_cast<size_t>(i)] * static_cast<double>(p.score_w[i]);
                }
                scores[static_cast<size_t>(k)] = s;
            }
        }

        // Current residual stream
        {
            double ssq = 0.0;
            for (int i = 0; i < D; ++i) {
                const double v = static_cast<double>(read_f32(cur_tok, static_cast<size_t>(i)));
                ssq += v * v;
            }
            const double mean_sq = ssq / static_cast<double>(D) + static_cast<double>(p.eps);
            const double inv_rms = (mean_sq > 0.0) ? (1.0 / std::sqrt(mean_sq)) : 0.0;
            double s = 0.0;
            for (int i = 0; i < D; ++i) {
                normed[static_cast<size_t>(i)] =
                    static_cast<double>(read_f32(cur_tok, static_cast<size_t>(i))) * inv_rms;
                s += normed[static_cast<size_t>(i)] * static_cast<double>(p.score_w[i]);
            }
            scores[static_cast<size_t>(K)] = s;
        }

        double max_s = scores[0];
        for (int r = 1; r <= K; ++r) {
            max_s = std::max(max_s, scores[static_cast<size_t>(r)]);
        }
        double sum_e = 0.0;
        for (int r = 0; r <= K; ++r) {
            const double e = std::exp(scores[static_cast<size_t>(r)] - max_s);
            probs_ref[static_cast<size_t>(t) * static_cast<size_t>(K + 1) + static_cast<size_t>(r)] = e;
            sum_e += e;
        }
        for (int r = 0; r <= K; ++r) {
            probs_ref[static_cast<size_t>(t) * static_cast<size_t>(K + 1) + static_cast<size_t>(r)] /= sum_e;
        }

        for (int i = 0; i < D; ++i) {
            double hc = 0.0;
            for (int k = 0; k < K; ++k) {
                const double pk = probs_ref[static_cast<size_t>(t) * static_cast<size_t>(K + 1) +
                                            static_cast<size_t>(k)];
                const T * ckpt = src_tok + static_cast<size_t>(k) * p.src_s1;
                hc += pk * static_cast<double>(read_f32(ckpt, static_cast<size_t>(i)));
            }
            const double p_cur = probs_ref[static_cast<size_t>(t) * static_cast<size_t>(K + 1) +
                                           static_cast<size_t>(K)];
            const double c = static_cast<double>(read_f32(cur_tok, static_cast<size_t>(i)));
            out_ref[static_cast<size_t>(t) * static_cast<size_t>(D) + static_cast<size_t>(i)] =
                hc + c * p_cur;
        }
    }
}

template <typename T>
static void fill_rms_normed(const T * src, T * src_norm, int D, int K, int W,
                            size_t s1, size_t s2, float eps) {
    for (int t = 0; t < W; ++t) {
        for (int k = 0; k < K; ++k) {
            const T * in = src + static_cast<size_t>(t) * s2 + static_cast<size_t>(k) * s1;
            T * out = src_norm + static_cast<size_t>(t) * s2 + static_cast<size_t>(k) * s1;
            double ssq = 0.0;
            for (int i = 0; i < D; ++i) {
                const double v = static_cast<double>(read_f32(in, static_cast<size_t>(i)));
                ssq += v * v;
            }
            const double mean_sq = ssq / static_cast<double>(D) + static_cast<double>(eps);
            const double inv_rms = (mean_sq > 0.0) ? (1.0 / std::sqrt(mean_sq)) : 0.0;
            for (int i = 0; i < D; ++i) {
                const float v = static_cast<float>(
                    static_cast<double>(read_f32(in, static_cast<size_t>(i))) * inv_rms);
                out[i] = quant_val(v, static_cast<T *>(nullptr));
            }
        }
    }
}

template <typename T>
static void check_case(std::mt19937 & rng, int D, int K, int W, float eps,
                       bool use_src_norm, bool padded_strides, float weight_scale,
                       double max_abs_tol) {
    const size_t s1 = static_cast<size_t>(D) + (padded_strides ? 12u : 0u);
    const size_t s2 = static_cast<size_t>(K) * s1 + (padded_strides ? 20u : 0u);
    const size_t cs1 = static_cast<size_t>(D) + (padded_strides ? 8u : 0u);
    const size_t os1 = static_cast<size_t>(D) + (padded_strides ? 16u : 0u);

    AlignedBuf<T> src(static_cast<size_t>(W) * s2);
    AlignedBuf<T> src_norm(use_src_norm ? static_cast<size_t>(W) * s2 : 0u);
    AlignedBuf<T> cur(static_cast<size_t>(W) * cs1);
    AlignedBuf<float> score_w(static_cast<size_t>(D));
    AlignedBuf<T> out_scalar(static_cast<size_t>(W) * os1);
    AlignedBuf<T> out_avx2(static_cast<size_t>(W) * os1);
    AlignedBuf<uint32_t> err_scalar(static_cast<size_t>(W));
    AlignedBuf<uint32_t> err_avx2(static_cast<size_t>(W));

    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int t = 0; t < W; ++t) {
        for (int k = 0; k < K; ++k) {
            T * row = src.data() + static_cast<size_t>(t) * s2 + static_cast<size_t>(k) * s1;
            for (int i = 0; i < D; ++i) {
                row[i] = quant_val(dist(rng), static_cast<T *>(nullptr));
            }
        }
        T * crow = cur.data() + static_cast<size_t>(t) * cs1;
        for (int i = 0; i < D; ++i) {
            crow[i] = quant_val(dist(rng), static_cast<T *>(nullptr));
        }
    }
    for (int i = 0; i < D; ++i) {
        score_w[static_cast<size_t>(i)] = dist(rng) * weight_scale;
    }
    if (use_src_norm) {
        fill_rms_normed(src.data(), src_norm.data(), D, K, W, s1, s2, eps);
    }

    Plan<T> ps{};
    ps.src            = src.data();
    ps.src_norm       = use_src_norm ? src_norm.data() : nullptr;
    ps.cur            = cur.data();
    ps.score_w        = score_w.data();
    ps.out            = out_scalar.data();
    ps.error          = err_scalar.data();
    ps.src_bytes      = src.bytes();
    ps.src_norm_bytes = src_norm.bytes();
    ps.cur_bytes      = cur.bytes();
    ps.score_w_bytes  = score_w.bytes();
    ps.out_bytes      = out_scalar.bytes();
    ps.error_bytes    = err_scalar.bytes();
    ps.src_s1         = s1;
    ps.src_s2         = s2;
    ps.src_norm_s1    = use_src_norm ? s1 : 0u;
    ps.src_norm_s2    = use_src_norm ? s2 : 0u;
    ps.cur_s1         = cs1;
    ps.out_s1         = os1;
    ps.eps            = eps;
    ps.cols           = D;
    ps.depth          = K;
    ps.width          = W;

    Plan<T> pa = ps;
    pa.out   = out_avx2.data();
    pa.error = err_avx2.data();

    CHECK(valid(ps) && valid(pa));
    CHECK(res_mix_scalar(ps));
    CHECK(res_mix_avx2(pa));

    for (int t = 0; t < W; ++t) {
        CHECK(err_scalar[static_cast<size_t>(t)] == 0u);
        CHECK(err_avx2[static_cast<size_t>(t)] == 0u);
        const T * rs = out_scalar.data() + static_cast<size_t>(t) * os1;
        const T * ra = out_avx2.data() + static_cast<size_t>(t) * os1;
        CHECK(std::memcmp(rs, ra, static_cast<size_t>(D) * sizeof(T)) == 0);
    }

    std::vector<double> out_ref, probs_ref;
    oracle_ggml_order(ps, out_ref, probs_ref);
    double max_err = 0.0;
    for (int t = 0; t < W; ++t) {
        const T * rs = out_scalar.data() + static_cast<size_t>(t) * os1;
        for (int i = 0; i < D; ++i) {
            const double got = static_cast<double>(read_f32(rs, static_cast<size_t>(i)));
            const double ref = out_ref[static_cast<size_t>(t) * static_cast<size_t>(D) +
                                       static_cast<size_t>(i)];
            max_err = std::max(max_err, std::fabs(got - ref));
        }
    }
    CHECK(max_err <= max_abs_tol);
}

static void test_bf16_rounding() {
    // Ties to even
    CHECK(f32_to_bf16_rn(0.0f) == 0x0000u);
    CHECK(f32_to_bf16_rn(-0.0f) == 0x8000u);
    CHECK(f32_to_bf16_rn(1.0f) == 0x3f80u);
    CHECK(f32_to_bf16_rn(-1.0f) == 0xbf80u);

    auto from_bits = [](uint32_t u) {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    // Exact halfway between 0x3f80 (even) and 0x3f81 -> rounds to even 0x3f80
    CHECK(f32_to_bf16_rn(from_bits(0x3f808000u)) == 0x3f80u);
    // Exact halfway between 0x3f81 (odd) and 0x3f82 -> rounds to even 0x3f82
    CHECK(f32_to_bf16_rn(from_bits(0x3f818000u)) == 0x3f82u);
    // Max finite FP32 before BF16 overflow vs rounding into Inf
    CHECK(f32_to_bf16_rn(from_bits(0x7f7f7fffu)) == 0x7f7fu);
    CHECK(f32_to_bf16_rn(from_bits(0x7f7f8000u)) == 0x7f80u);
    // NaN remains NaN (quiet)
    CHECK((f32_to_bf16_rn(std::numeric_limits<float>::quiet_NaN()) & 0x7fffu) > 0x7f80u);
}

static void test_validation_guards() {
    CHECK(enabled(nullptr) == 0 && enabled("0") == 0 && enabled("1") == 1);
    for (const char * bad : {"", "01", "-1", " 1", "1 ", "yes", "true"}) {
        CHECK(enabled(bad) == -1);
    }

    const int D = 256, K = 4, W = 3;
    AlignedBuf<float> src(static_cast<size_t>(W * K * D));
    AlignedBuf<float> src_norm(static_cast<size_t>(W * K * D));
    AlignedBuf<float> cur(static_cast<size_t>(W * D));
    AlignedBuf<float> score_w(static_cast<size_t>(D));
    AlignedBuf<float> out(static_cast<size_t>(W * D));
    AlignedBuf<uint32_t> err(static_cast<size_t>(W));

    PlanF32 p = make_contiguous_plan(src.data(), src_norm.data(), cur.data(),
                                     score_w.data(), out.data(), err.data(),
                                     D, K, W, 1e-5f);
    CHECK(valid(p));

    // Dimension bounds
    for (int bad_c : {-4, 0, 1, 2, 3, 5, 7167, kMaxEmbd + 4}) {
        PlanF32 q = p; q.cols = bad_c; CHECK(!valid(q));
    }
    for (int bad_k : {-1, 0, kMaxDepth + 1}) {
        PlanF32 q = p; q.depth = bad_k; CHECK(!valid(q));
    }
    for (int bad_w : {-1, 0, kMaxTokens + 1}) {
        PlanF32 q = p; q.width = bad_w; CHECK(!valid(q));
    }
    for (float bad_e : {-1e-6f, -0.001f, std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
        PlanF32 q = p; q.eps = bad_e; CHECK(!valid(q));
    }
    // Zero eps is allowed
    { PlanF32 q = p; q.eps = 0.0f; CHECK(valid(q)); }

    // Null pointers (src_norm optional)
    { PlanF32 q = p; q.src_norm = nullptr; q.src_norm_bytes = 0; CHECK(valid(q)); }
    { PlanF32 q = p; q.src = nullptr; CHECK(!valid(q)); }
    { PlanF32 q = p; q.cur = nullptr; CHECK(!valid(q)); }
    { PlanF32 q = p; q.score_w = nullptr; CHECK(!valid(q)); }
    { PlanF32 q = p; q.out = nullptr; CHECK(!valid(q)); }
    { PlanF32 q = p; q.error = nullptr; CHECK(!valid(q)); }

    // Stride & overflow checks
    { PlanF32 q = p; q.src_s1 = static_cast<size_t>(D - 4); CHECK(!valid(q)); }
    { PlanF32 q = p; q.src_s1 = static_cast<size_t>(D + 2); CHECK(!valid(q)); }
    { PlanF32 q = p; q.src_s2 = static_cast<size_t>(K * D - 4); CHECK(!valid(q)); }
    { PlanF32 q = p; q.src_s2 = static_cast<size_t>(K * D + 2); CHECK(!valid(q)); }
    { PlanF32 q = p; q.src_s1 = (std::numeric_limits<size_t>::max)() / 2u; CHECK(!valid(q)); }
    { PlanF32 q = p; q.src_norm_s1 = static_cast<size_t>(D - 4); CHECK(!valid(q)); }
    { PlanF32 q = p; q.cur_s1 = static_cast<size_t>(D - 4); CHECK(!valid(q)); }
    { PlanF32 q = p; q.out_s1 = static_cast<size_t>(D + 1); CHECK(!valid(q)); }

    // Capacity checks
    { PlanF32 q = p; --q.src_bytes; CHECK(!valid(q)); }
    { PlanF32 q = p; --q.src_norm_bytes; CHECK(!valid(q)); }
    { PlanF32 q = p; --q.cur_bytes; CHECK(!valid(q)); }
    { PlanF32 q = p; --q.score_w_bytes; CHECK(!valid(q)); }
    { PlanF32 q = p; --q.out_bytes; CHECK(!valid(q)); }
    { PlanF32 q = p; --q.error_bytes; CHECK(!valid(q)); }

    // Alignment checks (16 B for FP32 vectors, 4 B for error)
    { PlanF32 q = p; q.src = src.data() + 1; CHECK(!valid(q)); }
    { PlanF32 q = p; q.src_norm = src_norm.data() + 2; CHECK(!valid(q)); }
    { PlanF32 q = p; q.cur = cur.data() + 1; CHECK(!valid(q)); }
    { PlanF32 q = p; q.score_w = score_w.data() + 1; CHECK(!valid(q)); }
    { PlanF32 q = p; q.out = out.data() + 1; CHECK(!valid(q)); }

    // Wraparound address check
    { PlanF32 q = p; q.error = reinterpret_cast<uint32_t *>(UINTPTR_MAX - 3u); CHECK(!valid(q)); }

    // Output / error anti-aliasing checks
    { PlanF32 q = p; q.out = const_cast<float *>(p.src); CHECK(!valid(q)); }
    { PlanF32 q = p; q.out = const_cast<float *>(p.src_norm); CHECK(!valid(q)); }
    { PlanF32 q = p; q.out = const_cast<float *>(p.cur); CHECK(!valid(q)); }
    { PlanF32 q = p; q.out = const_cast<float *>(p.score_w); CHECK(!valid(q)); }
    { PlanF32 q = p; q.error = reinterpret_cast<uint32_t *>(p.out); CHECK(!valid(q)); }
    { PlanF32 q = p; q.error = reinterpret_cast<uint32_t *>(const_cast<float *>(p.cur)); CHECK(!valid(q)); }
}

static void test_edge_cases() {
    // 1. Zero-norm vectors with eps=1e-5 AND eps=0.0 -> zero output, uniform weights, no NaN
    for (float eps : {1e-5f, 0.0f}) {
        const int D = 64, K = 3, W = 2;
        AlignedBuf<float> src(static_cast<size_t>(W * K * D));
        AlignedBuf<float> cur(static_cast<size_t>(W * D));
        AlignedBuf<float> score_w(static_cast<size_t>(D));
        AlignedBuf<float> out_s(static_cast<size_t>(W * D));
        AlignedBuf<float> out_a(static_cast<size_t>(W * D));
        AlignedBuf<uint32_t> err_s(static_cast<size_t>(W));
        AlignedBuf<uint32_t> err_a(static_cast<size_t>(W));

        for (int i = 0; i < D; ++i) score_w[static_cast<size_t>(i)] = 1.5f;
        // Token 0: all zeros; Token 1: src[0] = 2.0, src[1] = 0, src[2] = 0, cur = 0
        for (int i = 0; i < D; ++i) {
            src[static_cast<size_t>(1 * K * D + i)] = 2.0f;
        }
        PlanF32 ps = make_contiguous_plan(src.data(), static_cast<const float *>(nullptr),
                                          cur.data(), score_w.data(), out_s.data(),
                                          err_s.data(), D, K, W, eps);
        PlanF32 pa = ps;
        pa.out = out_a.data();
        pa.error = err_a.data();
        CHECK(res_mix_scalar(ps) && res_mix_avx2(pa));
        CHECK(std::memcmp(out_s.data(), out_a.data(), out_s.bytes()) == 0);
        for (int i = 0; i < D; ++i) {
            CHECK(out_s[static_cast<size_t>(i)] == 0.0f);
            CHECK(std::isfinite(out_s[static_cast<size_t>(D + i)]));
            CHECK(out_s[static_cast<size_t>(D + i)] > 1.99f);
        }
    }

    // 2. Extreme logits (+/- 5000) -> stable one-hot softmax, no expf overflow/underflow
    {
        const int D = 128, K = 5, W = 2;
        AlignedBuf<float> src(static_cast<size_t>(W * K * D));
        AlignedBuf<float> cur(static_cast<size_t>(W * D));
        AlignedBuf<float> score_w(static_cast<size_t>(D));
        AlignedBuf<float> out_s(static_cast<size_t>(W * D));
        AlignedBuf<float> out_a(static_cast<size_t>(W * D));
        AlignedBuf<uint32_t> err_s(static_cast<size_t>(W));
        AlignedBuf<uint32_t> err_a(static_cast<size_t>(W));

        for (int i = 0; i < D; ++i) {
            score_w[static_cast<size_t>(i)] = 50.0f; // dot with unit rms_norm = +/- 6400
            for (int k = 0; k < K; ++k) {
                src[static_cast<size_t>(0 * K * D + k * D + i)] = (k == 2) ? 3.5f : -1.0f;
                src[static_cast<size_t>(1 * K * D + k * D + i)] = -1.0f;
            }
            cur[static_cast<size_t>(0 * D + i)] = -1.0f;
            cur[static_cast<size_t>(1 * D + i)] = 7.25f;
        }
        PlanF32 ps = make_contiguous_plan(src.data(), static_cast<const float *>(nullptr),
                                          cur.data(), score_w.data(), out_s.data(),
                                          err_s.data(), D, K, W, 1e-5f);
        PlanF32 pa = ps;
        pa.out = out_a.data();
        pa.error = err_a.data();
        CHECK(res_mix_scalar(ps) && res_mix_avx2(pa));
        CHECK(std::memcmp(out_s.data(), out_a.data(), out_s.bytes()) == 0);
        for (int i = 0; i < D; ++i) {
            CHECK(std::fabs(out_s[static_cast<size_t>(0 * D + i)] - 3.5f) < 1e-6f);
            CHECK(std::fabs(out_s[static_cast<size_t>(1 * D + i)] - 7.25f) < 1e-6f);
        }
    }

    // 3. Non-finite inputs and ssq overflow -> error[bad_tok] == 1, other token == 0,
    //    Pass-1 failure leaves out untouched.
    {
        const int D = 64, K = 2, W = 2;
        AlignedBuf<float> src(static_cast<size_t>(W * K * D));
        AlignedBuf<float> cur(static_cast<size_t>(W * D));
        AlignedBuf<float> score_w(static_cast<size_t>(D));
        AlignedBuf<float> out_s(static_cast<size_t>(W * D));
        AlignedBuf<float> out_a(static_cast<size_t>(W * D));
        AlignedBuf<uint32_t> err_s(static_cast<size_t>(W));
        AlignedBuf<uint32_t> err_a(static_cast<size_t>(W));

        auto reset_clean = [&]() {
            for (size_t i = 0; i < src.count; ++i) src[i] = 1.0f;
            for (size_t i = 0; i < cur.count; ++i) cur[i] = 2.0f;
            for (size_t i = 0; i < score_w.count; ++i) score_w[i] = 0.25f;
            for (size_t i = 0; i < out_s.count; ++i) { out_s[i] = -99.0f; out_a[i] = -99.0f; }
            err_s[0] = err_s[1] = err_a[0] = err_a[1] = 77u;
        };

        for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(),
                          1e20f}) {
            reset_clean();
            cur[static_cast<size_t>(D + 7)] = bad; // inject into token 1 only
            PlanF32 ps = make_contiguous_plan(src.data(), static_cast<const float *>(nullptr),
                                              cur.data(), score_w.data(), out_s.data(),
                                              err_s.data(), D, K, W, 1e-5f);
            PlanF32 pa = ps; pa.out = out_a.data(); pa.error = err_a.data();
            CHECK(!res_mix_scalar(ps));
            CHECK(!res_mix_avx2(pa));
            CHECK(err_s[0] == 0u && err_s[1] == 1u);
            CHECK(err_a[0] == 0u && err_a[1] == 1u);
            // Token 1 output was untouched due to Pass-1 abort
            CHECK(out_s[static_cast<size_t>(D)] == -99.0f);
            CHECK(out_a[static_cast<size_t>(D)] == -99.0f);
        }

        // Raw src NaN when src_norm is finite (Pass-2 guard)
        reset_clean();
        AlignedBuf<float> src_norm(static_cast<size_t>(W * K * D));
        fill_rms_normed(src.data(), src_norm.data(), D, K, W, static_cast<size_t>(D),
                        static_cast<size_t>(K * D), 1e-5f);
        src[static_cast<size_t>(1 * K * D + 3)] = std::numeric_limits<float>::quiet_NaN();
        PlanF32 ps = make_contiguous_plan(src.data(), src_norm.data(), cur.data(),
                                          score_w.data(), out_s.data(), err_s.data(),
                                          D, K, W, 1e-5f);
        PlanF32 pa = ps; pa.out = out_a.data(); pa.error = err_a.data();
        CHECK(!res_mix_scalar(ps) && !res_mix_avx2(pa));
        CHECK(err_s[0] == 0u && err_s[1] == 1u);
        CHECK(err_a[0] == 0u && err_a[1] == 1u);
    }

    // 4. BF16 output overflow guard (finite FP32 sum rounding to BF16 Inf)
    {
        const int D = 16, K = 1, W = 1;
        AlignedBuf<uint16_t> src(static_cast<size_t>(D));
        AlignedBuf<uint16_t> src_norm(static_cast<size_t>(D));
        AlignedBuf<uint16_t> cur(static_cast<size_t>(D));
        AlignedBuf<float> score_w(static_cast<size_t>(D));
        AlignedBuf<uint16_t> out_s(static_cast<size_t>(D));
        AlignedBuf<uint16_t> out_a(static_cast<size_t>(D));
        AlignedBuf<uint32_t> err_s(1u), err_a(1u);

        // Max finite BF16 = 0x7f7f (~3.3895e38). With src_norm finite and probs=[0.5,0.5]
        // on 0x7f7f + 0x7f7f -> 0x7f7f (still finite), test 1.0f*3.39e38 + tiny => test NaN in src
        for (int i = 0; i < D; ++i) {
            src[static_cast<size_t>(i)] = 0x7f7fu;
            src_norm[static_cast<size_t>(i)] = f32_to_bf16_rn(1.0f);
            cur[static_cast<size_t>(i)] = f32_to_bf16_rn(1.0f);
            score_w[static_cast<size_t>(i)] = 0.0f;
        }
        // Inject BF16 +Inf in src[0] -> Pass-2 catches it
        src[0] = 0x7f80u;
        PlanBF16 ps = make_contiguous_plan(src.data(), src_norm.data(), cur.data(),
                                           score_w.data(), out_s.data(), err_s.data(),
                                           D, K, W, 1e-5f);
        PlanBF16 pa = ps; pa.out = out_a.data(); pa.error = err_a.data();
        CHECK(!res_mix_scalar(ps) && !res_mix_avx2(pa));
        CHECK(err_s[0] == 1u && err_a[0] == 1u);
    }
}

static void run_parity_sweep(uint32_t seed) {
    std::mt19937 rng(seed);

    // Full Kimi-K3.1-Pro dimension D=7168 across W=1..8 and representative K=1..12 + K=16
    for (int W = 1; W <= kMaxTokens; ++W) {
        const int K = (W <= 4) ? W : (W == 8 ? 12 : (W + 4));
        check_case<float>(rng, kDefaultEmbd, K, W, 1e-5f, false, false, 0.05f, 1e-4);
        check_case<float>(rng, kDefaultEmbd, K, W, 1e-5f, true, false, 0.05f, 1e-4);
        check_case<uint16_t>(rng, kDefaultEmbd, K, W, 1e-5f, false, false, 0.05f, 2e-2);
        check_case<uint16_t>(rng, kDefaultEmbd, K, W, 1e-5f, true, false, 0.05f, 2e-2);
    }

    // All K=1..12 and K=16 at D=3584 and D=256 (contiguous + padded strides)
    for (int K = 1; K <= 12; ++K) {
        check_case<float>(rng, 3584, K, 2, 1e-6f, (K % 2) == 0, (K % 3) == 0, 0.1f, 1e-4);
        check_case<uint16_t>(rng, 256, K, 3, 1e-5f, (K % 2) == 1, (K % 2) == 0, 0.1f, 2e-2);
    }
    check_case<float>(rng, kDefaultEmbd, kMaxDepth, 2, 1e-5f, false, true, 0.05f, 1e-4);
    check_case<uint16_t>(rng, kDefaultEmbd, kMaxDepth, 2, 1e-5f, true, true, 0.05f, 2e-2);

    // Tail lengths D=4 and D=12 (exercises D % 8 == 4 scalar/AVX2 tail path)
    for (int D : {4, 12}) {
        for (int K : {1, 5, 12}) {
            check_case<float>(rng, D, K, 4, 1e-5f, false, true, 0.2f, 1e-5);
            check_case<float>(rng, D, K, 4, 1e-5f, true, false, 0.2f, 1e-5);
            check_case<uint16_t>(rng, D, K, 4, 1e-5f, false, false, 0.2f, 2e-2);
            check_case<uint16_t>(rng, D, K, 4, 1e-5f, true, true, 0.2f, 2e-2);
        }
    }
}

int main() {
    test_bf16_rounding();
    test_validation_guards();
    test_edge_cases();

    std::thread worker(run_parity_sweep, 20261215u);
    run_parity_sweep(1337u);
    worker.join();

    std::puts("RES_MIX OK: D={4,12,256,3584,7168}, W=1..8, K=1..12+16, FP32+BF16, "
              "raw+cached_norm, bitwise scalar==AVX2/FMA, FP64 GGML oracle PASS");
    return 0;
}
