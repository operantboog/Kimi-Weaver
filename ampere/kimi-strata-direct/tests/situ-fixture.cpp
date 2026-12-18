#include "k31_situ_cpu.hpp"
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

using namespace k31_situ;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

static uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static uint32_t f32_ulp_dist(float a, float b) {
    if (a == b) {
        return 0;  // treats +0.0f and -0.0f as 0 ULP apart
    }
    uint32_t ua = f32_bits(a);
    uint32_t ub = f32_bits(b);
    auto ordered = [](uint32_t u) -> uint32_t {
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };
    const uint32_t oa = ordered(ua);
    const uint32_t ob = ordered(ub);
    return oa > ob ? (oa - ob) : (ob - oa);
}

static void check_parity_elem(float ref, float got, uint32_t & max_ulp) {
    if (std::isnan(ref)) {
        CHECK(std::isnan(got));
        return;
    }
    if (std::isinf(ref)) {
        CHECK(std::isinf(got) && std::signbit(ref) == std::signbit(got));
        return;
    }
    CHECK(std::isfinite(got));
    const float abs_diff = std::fabs(ref - got);
    // Allow tiny subnormal flushing difference near 0 (<= 1e-37) or <= 8 ULP across normal floats.
    if (std::fabs(ref) < 1e-36f && std::fabs(got) < 1e-36f) {
        CHECK(abs_diff < 1e-36f);
        return;
    }
    const uint32_t ulp = f32_ulp_dist(ref, got);
    if (ulp > max_ulp) {
        max_ulp = ulp;
    }
    if (ulp > 8u) {
        std::fprintf(stderr, "parity mismatch: ref=%.9g (0x%08x) got=%.9g (0x%08x) ulp=%u\n",
                     ref, f32_bits(ref), got, f32_bits(got), ulp);
        std::abort();
    }
}

static void test_env_and_validation() {
    CHECK(enabled(nullptr) == 0);
    CHECK(enabled("0") == 0);
    CHECK(enabled("1") == 1);
    for (const char * bad : {"", "01", "-1", " 1", "1 ", "true", "yes", "2"}) {
        CHECK(enabled(bad) == -1);
    }

    std::vector<float> g(64, 0.5f), u(64, 0.25f), d(64, 0.0f);
    Job j = make_contiguous_job(g.data(), u.data(), d.data(), 16, 4);
    CHECK(valid(j));
    CHECK(is_contiguous(j));

    // Read-only aliasing gate == up is allowed.
    {
        Job alias_gu = make_contiguous_job(g.data(), g.data(), d.data(), 16, 4);
        CHECK(valid(alias_gu));
    }

    // Reject dst aliasing gate or up (exact or partial).
    {
        Job bad = make_contiguous_job(g.data(), u.data(), g.data(), 16, 4);
        CHECK(!valid(bad));
        Job partial = make_contiguous_job(g.data(), u.data(), g.data() + 8, 16, 2);
        CHECK(!valid(partial));
        Job partial_u = make_contiguous_job(g.data(), u.data(), u.data() + 1, 15, 2);
        CHECK(!valid(partial_u));
    }

    // Reject null, misaligned, non-positive dims, bad betas, short byte capacities, negative strides.
    {
        Job bad = j; bad.gate = nullptr; CHECK(!valid(bad));
        bad = j; bad.up = nullptr; CHECK(!valid(bad));
        bad = j; bad.dst = nullptr; CHECK(!valid(bad));
        bad = j; bad.ne0 = 0; CHECK(!valid(bad));
        bad = j; bad.ne1 = -1; CHECK(!valid(bad));
        bad = j; bad.beta = 0.0f; CHECK(!valid(bad));
        bad = j; bad.beta = -4.0f; CHECK(!valid(bad));
        bad = j; bad.beta = std::numeric_limits<float>::quiet_NaN(); CHECK(!valid(bad));
        bad = j; bad.beta = std::numeric_limits<float>::infinity(); CHECK(!valid(bad));
        bad = j; bad.beta = std::numeric_limits<float>::denorm_min(); CHECK(!valid(bad));
        bad = j; bad.linear_beta = std::numeric_limits<float>::quiet_NaN(); CHECK(!valid(bad));
        bad = j; bad.linear_beta = std::numeric_limits<float>::infinity(); CHECK(!valid(bad));
        bad = j; bad.linear_beta = std::numeric_limits<float>::denorm_min(); CHECK(!valid(bad));
        bad = j; bad.gate_bytes -= 1; CHECK(!valid(bad));
        bad = j; bad.up_bytes -= 4; CHECK(!valid(bad));
        bad = j; bad.dst_bytes -= 4; CHECK(!valid(bad));
        bad = j; bad.g_s1 = -16; CHECK(!valid(bad));

        // Misaligned pointer (1 byte offset).
        const char * raw_g = reinterpret_cast<const char *>(g.data()) + 1;
        bad = j;
        bad.gate = reinterpret_cast<const float *>(raw_g);
        bad.gate_bytes = j.gate_bytes;
        CHECK(!valid(bad));

        // linear_beta <= 0 is valid (disables up softcap).
        Job no_cap = j;
        no_cap.linear_beta = 0.0f;
        CHECK(valid(no_cap));
        no_cap.linear_beta = -5.0f;
        CHECK(valid(no_cap));
    }
}

static void test_analytical_identities() {
    const float inv_b = 1.0f / DEFAULT_BETA;
    const float inv_l = 1.0f / DEFAULT_LINEAR_BETA;

    // Exact zero gate -> 0.
    CHECK(situ_scalar_elem(0.0f, 10.0f, DEFAULT_BETA, inv_b, DEFAULT_LINEAR_BETA, inv_l) == 0.0f);
    CHECK(situ_scalar_elem(8.0f, 0.0f, DEFAULT_BETA, inv_b, DEFAULT_LINEAR_BETA, inv_l) == 0.0f);

    // Known saturation control point: SiTU(8, 50) = 4*tanh(2)*sigmoid(8) * 25*tanh(2) ~= 92.9035.
    const float v_8_50 = situ_scalar_elem(8.0f, 50.0f, DEFAULT_BETA, inv_b, DEFAULT_LINEAR_BETA, inv_l);
    CHECK(std::fabs(v_8_50 - 92.9035f) < 1e-3f);

    // Antisymmetry in up.
    const float v_8_m50 = situ_scalar_elem(8.0f, -50.0f, DEFAULT_BETA, inv_b, DEFAULT_LINEAR_BETA, inv_l);
    CHECK(v_8_m50 == -v_8_50);

    // Positive saturation ceiling = beta * linear_beta = 100.0f.
    const float v_sat = situ_scalar_elem(100.0f, 500.0f, DEFAULT_BETA, inv_b, DEFAULT_LINEAR_BETA, inv_l);
    CHECK(std::fabs(v_sat - 100.0f) < 1e-5f);

    // Large negative gate -> 0.0f.
    const float v_neg = situ_scalar_elem(-100.0f, 50.0f, DEFAULT_BETA, inv_b, DEFAULT_LINEAR_BETA, inv_l);
    CHECK(v_neg == 0.0f);

    // linear_beta <= 0 disables up-branch softcap.
    const float v_nocap = situ_scalar_elem(100.0f, 500.0f, DEFAULT_BETA, inv_b, 0.0f, 0.0f);
    CHECK(std::fabs(v_nocap - 2000.0f) < 1e-3f);
    const float v_nocap_neg = situ_scalar_elem(100.0f, 500.0f, DEFAULT_BETA, inv_b, -1.0f, 0.0f);
    CHECK(v_nocap_neg == v_nocap);

    // Generalized affine form matches Kimi scalar form bitwise when biases are 0.
    const float s[4] = { inv_b, DEFAULT_BETA, inv_l, DEFAULT_LINEAR_BETA };
    const float b[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (float g : { -50.0f, -3.5f, -0.1f, 0.0f, 0.25f, 4.0f, 8.0f, 100.0f }) {
        for (float u : { -200.0f, -12.5f, 0.0f, 1.5f, 50.0f, 500.0f }) {
            const float r0 = situ_scalar_elem(g, u, DEFAULT_BETA, inv_b, DEFAULT_LINEAR_BETA, inv_l);
            const float r1 = situ_affine_scalar_elem(g, u, s, b);
            CHECK(f32_bits(r0) == f32_bits(r1));
        }
    }
}

static void test_extremes_and_nan_inf(uint32_t & max_ulp) {
    const float denorm = std::numeric_limits<float>::denorm_min();
    const float fmin   = std::numeric_limits<float>::min();
    const float fmax   = std::numeric_limits<float>::max();
    const float inf    = std::numeric_limits<float>::infinity();
    const float nan    = std::numeric_limits<float>::quiet_NaN();

    const std::vector<float> finite_vals = {
        -fmax, -1e30f, -1e10f, -1000.0f, -104.0f, -103.972f, -88.73f, -88.7228f, -88.7f,
        -50.0f, -25.0f, -9.51f, -9.5f, -9.49f, -4.0f, -1.5f, -0.351f, -0.35f, -0.349f,
        -1e-3f, -1e-7f, -fmin, -denorm, -0.0f, +0.0f, denorm, fmin, 1e-7f, 1e-3f,
        0.349f, 0.35f, 0.351f, 1.5f, 4.0f, 9.49f, 9.5f, 9.51f, 25.0f, 50.0f,
        88.7f, 88.7228f, 88.73f, 103.972f, 104.0f, 1000.0f, 1e10f, 1e30f, fmax
    };

    // Build full Cartesian product of finite extreme values (size = 48*48 = 2304).
    const size_t m = finite_vals.size();
    const size_t n = m * m;
    std::vector<float> gate(n), up(n), ref(n), got(n);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < m; ++j) {
            gate[i * m + j] = finite_vals[i];
            up  [i * m + j] = finite_vals[j];
        }
    }

    // With linear_beta = 25.0f: every finite (g, u) produces a finite output in [-100, +100].
    {
        Job js = make_contiguous_job(gate.data(), up.data(), ref.data(), static_cast<int64_t>(n), 1);
        Job ja = make_contiguous_job(gate.data(), up.data(), got.data(), static_cast<int64_t>(n), 1);
        CHECK(run_scalar(js, /*reject_nonfinite=*/true));
        CHECK(run_avx2(ja,   /*reject_nonfinite=*/true));
        for (size_t i = 0; i < n; ++i) {
            CHECK(std::isfinite(ref[i]) && std::isfinite(got[i]));
            CHECK(std::fabs(ref[i]) <= 100.001f);
            check_parity_elem(ref[i], got[i], max_ulp);
        }
    }

    // With linear_beta = 0.0f: large finite u * 4 can overflow to Inf -> reject_nonfinite catches it!
    {
        std::vector<float> g_ov = { 100.0f, 1.0f, 0.0f, -100.0f, 2.0f, 3.0f, 4.0f, 5.0f };
        std::vector<float> u_ov = { fmax,   1.0f, 1.0f, 1.0f,    1.0f, 1.0f, 1.0f, 1.0f };
        std::vector<float> d_s(8), d_a(8);
        Job js = make_contiguous_job(g_ov.data(), u_ov.data(), d_s.data(), 8, 1, DEFAULT_BETA, 0.0f);
        Job ja = make_contiguous_job(g_ov.data(), u_ov.data(), d_a.data(), 8, 1, DEFAULT_BETA, 0.0f);
        CHECK(!run_scalar(js, /*reject_nonfinite=*/true));
        CHECK(!run_avx2(ja,   /*reject_nonfinite=*/true));
    }

    // Explicit NaN and Inf behavior (unchecked parity + checked rejection).
    const std::vector<float> g_nf = { nan, 1.0f,  inf, -inf,  inf, -inf,  inf, -inf,  0.0f,  nan };
    const std::vector<float> u_nf = { 1.0f, nan,  inf,  inf, -inf, -inf,  0.0f, 50.0f, inf,  nan };
    for (float lb : { DEFAULT_LINEAR_BETA, 0.0f }) {
        std::vector<float> d_s(g_nf.size(), 17.0f), d_a(g_nf.size(), 17.0f);
        Job js = make_contiguous_job(g_nf.data(), u_nf.data(), d_s.data(), static_cast<int64_t>(g_nf.size()), 1, DEFAULT_BETA, lb);
        Job ja = make_contiguous_job(g_nf.data(), u_nf.data(), d_a.data(), static_cast<int64_t>(g_nf.size()), 1, DEFAULT_BETA, lb);

        // Checked mode must reject nonfinite inputs without modifying dst.
        CHECK(!run_scalar(js, /*reject_nonfinite=*/true));
        CHECK(!run_avx2(ja,   /*reject_nonfinite=*/true));
        CHECK(d_s[0] == 17.0f && d_a[0] == 17.0f);

        // Unchecked mode must match IEEE-754 propagation between scalar and AVX2/FMA.
        CHECK(run_scalar(js, /*reject_nonfinite=*/false));
        CHECK(run_avx2(ja,   /*reject_nonfinite=*/false));
        for (size_t i = 0; i < g_nf.size(); ++i) {
            check_parity_elem(d_s[i], d_a[i], max_ulp);
        }
    }
}

static void test_widths_and_shapes(uint32_t & max_ulp) {
    std::mt19937 rng(20261216u);
    std::uniform_real_distribution<float> dist_mid(-20.0f, 20.0f);
    std::uniform_real_distribution<float> dist_wide(-120.0f, 120.0f);

    // Non-multiple-of-4/8 widths, per-GPU TP=4 widths (1536, 8448), and full Kimi widths (3072, 6144, 33792).
    const std::vector<int64_t> widths = {
        1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 127, 257, 1023,
        1536, ROUTED_EXP_N_FF, SHARED_FFN_N_FF, 8448, DENSE_LEAD_N_FF
    };

    for (int64_t ne0 : widths) {
        const int max_w = (ne0 >= 8448) ? 2 : MAX_DECODE_WIDTH;
        for (int w = 1; w <= max_w; ++w) {
            const size_t n = static_cast<size_t>(ne0) * static_cast<size_t>(w);
            std::vector<float> gate(n), up(n), ref(n), got(n);
            for (size_t i = 0; i < n; ++i) {
                gate[i] = (i % 5 == 0) ? dist_wide(rng) : dist_mid(rng);
                up[i]   = (i % 7 == 0) ? dist_wide(rng) : dist_mid(rng);
            }
            for (float lb : { DEFAULT_LINEAR_BETA, 0.0f }) {
                Job js = make_contiguous_job(gate.data(), up.data(), ref.data(), ne0, w, DEFAULT_BETA, lb);
                Job ja = make_contiguous_job(gate.data(), up.data(), got.data(), ne0, w, DEFAULT_BETA, lb);
                CHECK(run_scalar(js, true));
                CHECK(run_avx2(ja,   true));
                for (size_t i = 0; i < n; ++i) {
                    check_parity_elem(ref[i], got[i], max_ulp);
                }
            }
        }
    }

    // Explicitly verify all W = 1..8 at Kimi shared-FFN TP=4 width (1536) and full width (6144).
    for (int64_t ne0 : { int64_t(1536), int64_t(SHARED_FFN_N_FF) }) {
        for (int w = 1; w <= MAX_DECODE_WIDTH; ++w) {
            const size_t n = static_cast<size_t>(ne0) * static_cast<size_t>(w);
            std::vector<float> gate(n), up(n), ref(n), got(n);
            for (size_t i = 0; i < n; ++i) {
                gate[i] = dist_mid(rng);
                up[i]   = dist_wide(rng);
            }
            Job js = make_contiguous_job(gate.data(), up.data(), ref.data(), ne0, w);
            Job ja = make_contiguous_job(gate.data(), up.data(), got.data(), ne0, w);
            CHECK(run_scalar(js, true));
            CHECK(run_avx2(ja,   true));
            for (size_t i = 0; i < n; ++i) {
                check_parity_elem(ref[i], got[i], max_ulp);
            }
        }
    }

    // General 4D strided test (Inkling 2 merged gate_up half-view layout: stride = 2*ne0).
    {
        const int64_t ne0 = 37, ne1 = 3, ne2 = 2, ne3 = 2;
        const int64_t nrows = ne1 * ne2 * ne3;
        const int64_t row_stride = 2 * ne0;
        std::vector<float> merged(static_cast<size_t>(nrows * row_stride));
        for (float & v : merged) {
            v = dist_mid(rng);
        }
        std::vector<float> ref(static_cast<size_t>(nrows * ne0));
        std::vector<float> got(static_cast<size_t>(nrows * ne0));

        Job js{};
        js.gate        = merged.data();
        js.up          = merged.data() + ne0;
        js.dst         = ref.data();
        js.ne0         = ne0;
        js.ne1         = ne1;
        js.ne2         = ne2;
        js.ne3         = ne3;
        js.g_s1        = row_stride;
        js.g_s2        = row_stride * ne1;
        js.g_s3        = row_stride * ne1 * ne2;
        js.u_s1        = row_stride;
        js.u_s2        = row_stride * ne1;
        js.u_s3        = row_stride * ne1 * ne2;
        js.gate_bytes  = merged.size() * sizeof(float);
        js.up_bytes    = (merged.size() - static_cast<size_t>(ne0)) * sizeof(float);
        js.dst_bytes   = ref.size() * sizeof(float);
        js.beta        = DEFAULT_BETA;
        js.linear_beta = DEFAULT_LINEAR_BETA;

        Job ja = js;
        ja.dst = got.data();
        CHECK(valid(js) && !is_contiguous(js));
        CHECK(run_scalar(js, true));
        CHECK(run_avx2(ja,   true));
        for (size_t i = 0; i < ref.size(); ++i) {
            check_parity_elem(ref[i], got[i], max_ulp);
        }
    }
}

static void test_multithreaded() {
    constexpr int64_t ne0 = 1539;  // non-multiple of 4 and 8
    constexpr int W = MAX_DECODE_WIDTH;
    std::vector<float> gate(static_cast<size_t>(ne0 * W));
    std::vector<float> up(static_cast<size_t>(ne0 * W));
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-30.0f, 30.0f);
    for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = dist(rng);
        up[i]   = dist(rng);
    }

    std::vector<float> baseline(gate.size());
    CHECK(run_scalar(make_contiguous_job(gate.data(), up.data(), baseline.data(), ne0, W), true));

    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            uint32_t local_ulp = 0;
            std::vector<float> out(gate.size());
            for (int w = 1; w <= W; ++w) {
                Job j = make_contiguous_job(gate.data(), up.data(), out.data(), ne0, w);
                if (t % 2 == 0) {
                    CHECK(run_avx2(j, true));
                } else {
                    CHECK(run_scalar(j, true));
                }
                for (size_t i = 0; i < static_cast<size_t>(ne0 * w); ++i) {
                    check_parity_elem(baseline[i], out[i], local_ulp);
                }
            }
        });
    }
    for (auto & th : workers) {
        th.join();
    }
}

int main() {
    uint32_t max_ulp = 0;
    test_env_and_validation();
    test_analytical_identities();
    test_extremes_and_nan_inf(max_ulp);
    test_widths_and_shapes(max_ulp);
    test_multithreaded();
    std::printf("PASS situ-fixture (max_ulp=%u, avx2=%d)\n",
                max_ulp,
#if defined(__AVX2__) && defined(__FMA__)
                1
#else
                0
#endif
    );
    return 0;
}
