#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

// GGML little-endian Q4_K weights and MMVQ Q8_1 activations.
namespace k31_kda6 {
constexpr int K = 7168, blocks = K / 256, groups = K / 32;
enum Site { q, k, v, f_a, beta, g, sites };
constexpr int rows[] = {12288, 12288, 12288, 128, 96, 12288};
constexpr int total = 49376;
struct alignas(4) Q4 {
    uint16_t d, m;
    uint8_t scales[12], qs[128];
};
struct alignas(4) Q8 {
    uint16_t d, s;
    int8_t qs[32];
};
static_assert(sizeof(Q4) == 144 && sizeof(Q8) == 36);
static_assert(blocks * sizeof(Q4) * total == 199084032 && K % 256 == 0);

struct Matrix {
    const Q4 *w;
    float *y;
    size_t weight_bytes, output_bytes;
    int n;
};
struct Job {
    Matrix view[sites];
    const float *x;
    Q8 *scratch;
    unsigned *error;
    size_t input_bytes, scratch_bytes;
    int cols, width;
};

inline int enabled(const char *s) {
    if (!s || !std::strcmp(s, "0")) return 0;
    return !std::strcmp(s, "1") ? 1 : -1;
}

// Caller owns all buffers until stream completion. Reject any intersecting live ranges.
inline bool valid(const Job &j) {
    if (j.cols != K || j.width < 1 || j.width > 8) return false;
    struct Range { uintptr_t lo, hi; } spans[15];
    int count = 0;
    auto add = [&](const void *p, size_t cap, size_t bytes, size_t align) {
        const auto a = reinterpret_cast<uintptr_t>(p);
        if (!a || a % align || cap < bytes || a > UINTPTR_MAX - bytes) return false;
        for (int i = 0; i < count; ++i)
            if (a < spans[i].hi && a + bytes > spans[i].lo) return false;
        spans[count++] = {a, a + bytes};
        return true;
    };
    if (!add(j.x, j.input_bytes, j.width*K*sizeof(float), 16) ||
        !add(j.scratch, j.scratch_bytes, j.width*groups*sizeof(Q8), 4) ||
        !add(j.error, 4, sizeof(unsigned), 4)) return false;
    for (int i = 0; i < sites; ++i) {
        const auto &a = j.view[i];
        if (a.n != rows[i] || !add(a.w, a.weight_bytes, rows[i]*blocks*sizeof(Q4), 4) ||
            !add(a.y, a.output_bytes, rows[i]*j.width*sizeof(float), 4)) return false;
    }
    return true;
}

#ifdef __CUDACC__
#define KDA6_HD __host__ __device__
#else
#define KDA6_HD
#endif
KDA6_HD inline int split(int &r) {
    if (r < 3*12288) {
        const int i = r / 12288;
        r %= 12288;
        return i;
    }
    r -= 3*12288;
    if (r < 128) return f_a;
    r -= 128;
    if (r < 96) return beta;
    r -= 96;
    return g;
}
KDA6_HD inline int scale(const uint8_t *s, int i, int minimum) {
    const int a = s[(i & 3) + minimum*4];
    return i < 4 ? a & 63 : ((a >> 6) << 4) | ((s[i+4] >> (4*minimum)) & 15);
}
#undef KDA6_HD

#ifndef __CUDACC__
inline float fp(uint16_t h) { return _cvtsh_ss(h); }
inline uint16_t half_bits(float x) { return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT); }

inline bool quantize(const float *x, Q8 &out) {
    float a = 0;
    for (int i = 0; i < 32; ++i) {
        if (!std::isfinite(x[i])) return false;
        a = std::fmax(a, std::fabs(x[i]));
    }
    const float d = a / 127.f;
    if (a && !d) return false;
    int sum = 0;
    for (int i = 0; i < 32; ++i) {
        const float z = a ? std::round(x[i] / d) : 0;
        if (std::fabs(z) > 127) return false;
        out.qs[i] = int8_t(z);
        sum += out.qs[i];
    }
    out.d = half_bits(d);
    out.s = half_bits(d * sum);
    return std::isfinite(fp(out.d)) && std::isfinite(fp(out.s));
}

// One lane consumes two quartets spaced 16 apart, in both nibble planes.
// Keep the reduction tree and the rounding sites identical on all three paths.
template<bool avx>
inline bool dot(const Q4 *w, const Q8 *x, float &result) {
    float acc[32]{};
    for (int b = 0; b < blocks; ++b) {
        const auto &a = w[b];
        for (int l = 0; l < 16; ++l) {
            const int pos = 32*(l/4) + 4*(l%4);
            float d = 0, m = 0;
            for (int h = 0; h < 2; ++h) {
                const int i = 2*(l/4) + h;
                const auto &u = x[b*8+i];
                const auto *p = a.qs + pos;
                const auto *z = u.qs + 4*(l%4);
                int prod = 0, sum = 0;
                if constexpr (avx) {
                    auto load = [](const void *src) {
                        const auto *c = static_cast<const char *>(src);
                        return _mm_unpacklo_epi32(_mm_loadu_si32(c), _mm_loadu_si32(c+16));
                    };
                    const auto bytes = load(p);
                    const auto n = _mm_and_si128(h ? _mm_srli_epi16(bytes, 4) : bytes, _mm_set1_epi8(15));
                    const auto y = _mm256_cvtepi8_epi32(load(z));
                    const auto t = _mm256_mullo_epi32(_mm256_cvtepu8_epi32(n), y);
                    auto reduce = [](__m256i r) {
                        auto v = _mm_add_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1));
                        v = _mm_hadd_epi32(v, v);
                        return _mm_cvtsi128_si32(_mm_hadd_epi32(v, v));
                    };
                    prod = reduce(t);
                    sum = reduce(y);
                } else {
                    for (int j = 0; j < 8; ++j) {
                        const int t = (j & 3) + (j/4)*16;
                        prod += ((p[t] >> (4*h)) & 15) * z[t];
                        sum += z[t];
                    }
                }
                d = std::fma(fp(u.d), float(prod*scale(a.scales,i,0)), d);
                m = std::fma(fp(u.d), float(sum*scale(a.scales,i,1)), m);
            }
            acc[16*(b%2)+l] += std::fma(fp(a.d), d, -fp(a.m)*m);
        }
    }
    for (int n = 16; n; n /= 2)
        for (int i = 0; i < n; ++i) acc[i] += acc[i+n];
    if (!std::isfinite(acc[0])) return false;
    result = acc[0];
    return true;
}
#endif
} // namespace k31_kda6
