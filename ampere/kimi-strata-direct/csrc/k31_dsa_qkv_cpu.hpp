#pragma once
#include "k31_latent_router_cpu.hpp"

namespace k31_dsa {
using k31_latent::Q6;
using k31_latent::Q8;
constexpr int K = 7168, threads = 256;
enum Site { Q, KV, Gate, Key, Score, Count };
constexpr int nq = 1536, nkv = 576, ng = 12288, nk = 128, ns = 32;
constexpr int rows[] = {nq, nkv, ng, nk, ns};
constexpr int quant_rows = rows[Q]+rows[KV]+rows[Gate];
constexpr int total = quant_rows+rows[Key]+rows[Score];
constexpr size_t row_bytes(int i) {
    return i < Key ? K/256*sizeof(Q6) : K*(i == Key ? 2 : 4);
}
static_assert(24ULL*(quant_rows*row_bytes(Q)+rows[Key]*row_bytes(Key)+rows[Score]*row_bytes(Score))
              == 2098188288ULL);

struct Job {
    int width;
    const float *x;
    Q8 *pack;
    const void *weight[Count];
    float *out[Count];
    size_t input_bytes, pack_bytes, weight_bytes[Count], output_bytes[Count];
};

inline bool valid(const Job &j) {
    if (j.width < 1 || j.width > 8) return false;
    struct Span { uintptr_t begin, end; } spans[2+2*Count];
    int n = 0;
    auto add = [&](const void *p, size_t size, size_t expected) {
        const uintptr_t a = uintptr_t(p);
        if (!a || a%16 || size != expected || a+size <= a) return false;
        for (int i = 0; i < n; ++i)
            if (a < spans[i].end && spans[i].begin < a+size) return false;
        spans[n++] = {a,a+size};
        return true;
    };
    if (!add(j.x,j.input_bytes,K*j.width*sizeof(float)) ||
        !add(j.pack,j.pack_bytes,K/32*j.width*sizeof(Q8))) return false;
    for (int i = 0; i < Count; ++i)
        if (!add(j.weight[i],j.weight_bytes[i],rows[i]*row_bytes(i)) ||
            !add(j.out[i],j.output_bytes[i],rows[i]*j.width*sizeof(float))) return false;
    return true;
}

#ifndef __CUDACC__
inline float widen(uint16_t v) {
    uint32_t bits = uint32_t(v)<<16;
    float f;
    memcpy(&f,&bits,4);
    return f;
}

// MMVF uses 256 threads, two adjacent FP32 FMAs per iteration.
template<bool Vec, class T>
inline float index_row(const T *w, const float *x) {
    float s[threads]{}, warps[32]{};
    for (int base = 0; base < K; base += 2*threads) {
        if constexpr (Vec) {
            const auto offset = _mm256_setr_epi32(0,2,4,6,8,10,12,14);
            for (int t = 0; t < threads; t += 8) {
                auto v = _mm256_loadu_ps(s+t);
                for (int i = base+2*t; i < base+2*t+2; ++i) {
                    __m256 a;
                    if constexpr (sizeof(T) == 2) {
                        auto pairs = _mm256_loadu_si256((const __m256i *)(w+i-(i&1)));
                        a = _mm256_castsi256_ps(i&1 ? _mm256_and_si256(pairs,_mm256_set1_epi32(-65536))
                                                    : _mm256_slli_epi32(pairs,16));
                    } else {
                        a = _mm256_i32gather_ps(w+i,offset,4);
                    }
                    v = _mm256_fmadd_ps(a,_mm256_i32gather_ps(x+i,offset,4),v);
                }
                _mm256_storeu_ps(s+t,v);
            }
        } else {
            for (int t = 0; t < threads; ++t)
                for (int i = base+2*t; i < base+2*t+2; ++i) {
                    float a;
                    if constexpr (sizeof(T) == 2) a = widen(w[i]);
                    else a = w[i];
                    s[t] = std::fma(a,x[i],s[t]);
                }
        }
    }
    for (int i = 0; i < 8; ++i) warps[i] = k31_latent::tree(s+32*i);
    return k31_latent::tree(warps);
}

template<bool Vec> bool reference(const Job &j) {
    if (!valid(j)) return false;
    for (int w = 0; w < j.width; ++w) {
        auto *x = j.x+w*K;
        auto *q = j.pack+w*(K/32);
        if (!k31_latent::pack(x,q)) return false;
        for (int i = 0; i < Count; ++i) {
            for (int r = 0; r < rows[i]; ++r) {
                auto *a = j.weight[i];
                float y = i == Key ? index_row<Vec>((const uint16_t *)a+r*K,x) :
                          i == Score ? index_row<Vec>((const float *)a+r*K,x) :
                          k31_latent::project_row<Vec>((const Q6 *)a+r*(K/256),q,K,j.width);
                if (!std::isfinite(y)) return false;
                j.out[i][w*rows[i]+r] = y;
            }
        }
    }
    return true;
}
#endif
} // namespace k31_dsa
