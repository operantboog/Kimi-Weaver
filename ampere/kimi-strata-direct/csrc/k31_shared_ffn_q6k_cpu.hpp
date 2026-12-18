#pragma once
#include "k31_latent_router_cpu.hpp"
#include "k31_situ_cpu.hpp"

namespace k31_shexp {
using k31_latent::Q6;
using k31_latent::Q8;
constexpr int K = 7168, N = 6144, threads = 128;
constexpr size_t weight_size = size_t(K/256)*N*sizeof(Q6);
static_assert(2*92*weight_size == 6647316480ULL);
static_assert(k31_situ::DEFAULT_BETA == 4.f && k31_situ::DEFAULT_LINEAR_BETA == 25.f);

struct Job {
    int width;
    const float *input;
    const Q6 *gate, *up;
    Q8 *pack;
    float *out;
    size_t input_bytes, gate_bytes, up_bytes, pack_bytes, out_bytes;
};

inline bool valid(const Job &j) {
    if (j.width < 1 || j.width > 8) return false;
    const void *ptr[] = {j.input,j.gate,j.up,j.pack,j.out};
    const size_t bytes[] = {j.input_bytes,j.gate_bytes,j.up_bytes,j.pack_bytes,j.out_bytes};
    const size_t need[] = {K*j.width*sizeof(float),weight_size,weight_size,
                           K/32*j.width*sizeof(Q8),N*j.width*sizeof(float)};
    for (int i = 0; i < 5; ++i) {
        const auto a = uintptr_t(ptr[i]);
        if (!a || a%16 || bytes[i] != need[i] || a+bytes[i] <= a) return false;
        for (int h = 0; h < i; ++h) {
            const auto b = uintptr_t(ptr[h]);
            if (a < b+bytes[h] && b < a+bytes[i]) return false;
        }
    }
    return true;
}

#ifndef __CUDACC__
// Evaluate eight independent rows. Use the same libm rounding for
// transcendental operations on both paths, with vector FP32 products.
template<bool Vec>
inline bool tile(const Q6 *gate, const Q6 *up, const Q8 *q, int width, float *out) {
    alignas(32) float g[8], u[8];
    for (int i = 0; i < 8; ++i) {
        g[i] = k31_latent::project_row<Vec>(gate+i*(K/256),q,K,width);
        u[i] = k31_latent::project_row<Vec>(up+i*(K/256),q,K,width);
        if (!std::isfinite(g[i]) || !std::isfinite(u[i])) return false;
    }
    if constexpr (Vec) {
        alignas(32) float a[8], b[8], e[8];
        auto beta = _mm256_set1_ps(4.f), linear = _mm256_set1_ps(25.f);
        _mm256_store_ps(a,_mm256_mul_ps(_mm256_load_ps(g),_mm256_set1_ps(0.25f)));
        _mm256_store_ps(b,_mm256_mul_ps(_mm256_load_ps(u),_mm256_set1_ps(1.f/25.f)));
        for (int i = 0; i < 8; ++i) {
            a[i] = std::tanh(a[i]);
            b[i] = std::tanh(b[i]);
            e[i] = std::exp(-g[i]);
        }
        auto one = _mm256_set1_ps(1.f);
        auto sig = _mm256_div_ps(one,_mm256_add_ps(one,_mm256_load_ps(e)));
        auto act = _mm256_mul_ps(_mm256_mul_ps(beta,_mm256_load_ps(a)),sig);
        _mm256_storeu_ps(out,_mm256_mul_ps(act,_mm256_mul_ps(linear,_mm256_load_ps(b))));
    } else {
        for (int i = 0; i < 8; ++i)
            out[i] = k31_situ::situ_scalar_elem(g[i],u[i],4.f,0.25f,25.f,1.f/25.f);
    }
    return true;
}

template<bool Vec> bool reference(const Job &j) {
    if (!valid(j)) return false;
    for (int w = 0; w < j.width; ++w) {
        Q8 *q = j.pack+w*(K/32);
        if (!k31_latent::pack(j.input+w*K,q)) return false;
        for (int r = 0; r < N; r += 8) {
            int off = r*(K/256);
            if (!tile<Vec>(j.gate+off,j.up+off,q,j.width,j.out+w*N+r)) return false;
        }
    }
    return true;
}
#endif
} // namespace k31_shexp
