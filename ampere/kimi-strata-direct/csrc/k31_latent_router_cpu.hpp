#pragma once
#include "k31_kda_6proj_cpu.hpp"
#include <cstddef>

namespace k31_latent {
using k31_kda6::Q8;
constexpr int full = 7168, latent = 3584, experts = 616, threads = 256;
struct Q6 {
    uint8_t ql[128], qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(Q6) == 210 && offsetof(Q6,d) == 208);
constexpr size_t matrix_bytes = size_t(full)*latent/256*sizeof(Q6);
constexpr size_t router_bytes = size_t(full)*experts*sizeof(float);
static_assert((2*matrix_bytes + router_bytes)*92 == 5502500864ULL);

// Before MoE, aux is the FP32 router. After MoE, aux is RMS weight.
// Both directions use token-major activations and disjoint live spans.
struct Job {
    int width;
    bool post;
    const float *x;
    const Q6 *matrix;
    const float *aux;
    float *output, *logits;
    Q8 *pack;
    size_t x_bytes, weight_bytes, aux_bytes, output_bytes, logits_bytes, pack_bytes;
};

inline bool valid(const Job &j) {
    if (j.width < 1 || j.width > 8) return false;
    const size_t k = j.post ? latent : full, n = j.post ? full : latent;
    if (j.x_bytes != 4*k*j.width || j.weight_bytes != matrix_bytes ||
        j.aux_bytes != (j.post ? 4*latent : router_bytes) || j.output_bytes != 4*n*j.width ||
        j.logits_bytes != (j.post ? 0 : size_t(4*experts*j.width)) || (j.post && j.logits) ||
        j.pack_bytes != k/32*j.width*sizeof(Q8)) return false;
    const void *ptr[] = {j.x,j.matrix,j.aux,j.output,j.pack,j.logits};
    size_t len[] = {j.x_bytes,j.weight_bytes,j.aux_bytes,j.output_bytes,j.pack_bytes,j.logits_bytes};
    for (int i = 0; i < (j.post ? 5 : 6); ++i) {
        const auto a = uintptr_t(ptr[i]);
        if (!a || a%16 || a+len[i] <= a) return false;
        for (int h = 0; h < i; ++h) {
            const auto b = uintptr_t(ptr[h]);
            if (a < b+len[h] && b < a+len[i]) return false;
        }
    }
    return true;
}

// One MMVQ lane reads two little-endian words from each plane.
// This exact byte path also feeds the AVX2 oracle against scalar code().
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned packed4(const Q6 &v, int p, int h, int i) {
    unsigned lo, hi;
    memcpy(&lo,v.ql+p*8+i,4);
    memcpy(&hi,v.qh+(p/8)*32+(p%4)*8+i,4);
    lo = (lo >> (4*h)) & 0x0f0f0f0fu;
    hi = (hi >> ((p/4%2)*2+4*h)) & 0x03030303u;
    return lo | (hi<<4);
}

#ifndef __CUDACC__
using k31_kda6::fp;
inline float tree(float *s) {
    for (int d = 16; d; d /= 2)
        for (int i = 0; i < d; ++i) s[i] += s[i+d];
    return s[0];
}

inline float rms_inv(const float *x) {
    // norm.cu selects 1024 lanes, 896 active float4s.
    float warps[32]{};
    for (int w = 0; w < 28; ++w) {
        float s[32];
        for (float &v : s) {
            v = std::fma(x[0],x[0],x[1]*x[1]);
            v = std::fma(x[2],x[2],v);
            v = std::fma(x[3],x[3],v);
            x += 4;
        }
        warps[w] = tree(s);
    }
    return 1.f/std::sqrt(tree(warps)/latent+1.e-5f);
}

inline bool pack(const float *x, Q8 *out, const float *norm=nullptr) {
    const float inv = norm ? rms_inv(x) : 1.f;
    for (int i = 0; i < (norm ? latent : full); i += 32) {
        float row[32];
        for (int j = 0; j < 32; ++j)
            row[j] = norm ? (x[i+j]*inv)*norm[i+j] : x[i+j];
        if (!k31_kda6::quantize(row,out[i/32])) return false;
    }
    return true;
}

// Independent logical column decoder for GGML's two 128-column halves.
inline int code(const Q6 &b, int col) {
    int h = col/128, part = (col%128)/32, i = col%32;
    int lo = b.ql[64*h+32*(part%2)+i] >> (4*(part/2));
    int hi = b.qh[32*h+i] >> (2*part);
    return ((lo & 15) | ((hi & 3)<<4))-32;
}

template<bool Vec> inline int dot8(const Q6 &b, int col, const int8_t *x) {
    if constexpr (Vec) {
        int p = col/128*8 + col%64/8, h = col/64%2;
        unsigned v[2] = {packed4(b,p,h,0),packed4(b,p,h,4)};
        auto a = _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_loadu_si64(v)),_mm256_set1_epi32(32));
        auto u = _mm256_cvtepi8_epi32(_mm_loadu_si64(x));
        auto z = _mm256_mullo_epi32(a,u);
        auto t = _mm_add_epi32(_mm256_castsi256_si128(z),_mm256_extracti128_si256(z,1));
        t = _mm_hadd_epi32(t,t);
        return _mm_cvtsi128_si32(_mm_hadd_epi32(t,t));
    } else {
        int s = 0;
        for (int i = 0; i < 8; ++i) s += code(b,col+i)*x[i];
        return s;
    }
}

template<bool Vec> float project_row(const Q6 *row, const Q8 *x, int k, int width) {
    float lanes[128]{};
    int count = width <= 4 ? 128 : 64;
    for (int b = 0; b < k/256; ++b) {
        for (int p = 0; p < 16; ++p) {
            float s = 0;
            for (int h = 0; h < 2; ++h) {
                int c = p/8*128 + (p%8)*8 + h*64;
                const Q8 &q = x[b*8+c/32];
                int dot = dot8<Vec>(row[b],c,q.qs+c%32);
                s = std::fma(fp(q.d),float(dot*row[b].scales[c/16]),s);
            }
            float &v = lanes[(b*16+p)%count];
            v = std::fma(fp(row[b].d),s,v);
        }
    }
    for (int i = 32; i < count; ++i) lanes[i%32] += lanes[i];
    return tree(lanes);
}

template<bool Vec> float router_row(const float *row, const float *x) {
    float s[threads]{}, warps[32]{};
    for (int i = 0; i < full; i += 2*threads) {
        if constexpr (Vec) {
            const auto off = _mm256_setr_epi32(0,2,4,6,8,10,12,14);
            for (int t = 0; t < threads; t += 8) {
                auto v = _mm256_loadu_ps(s+t);
                for (int j = 0; j < 2; ++j) {
                    int b = i+2*t+j;
                    v = _mm256_fmadd_ps(_mm256_i32gather_ps(row+b,off,4),_mm256_i32gather_ps(x+b,off,4),v);
                }
                _mm256_storeu_ps(s+t,v);
            }
        } else {
            for (int t = 0; t < threads; ++t)
                for (int j = i+2*t; j < i+2*t+2; ++j) s[t] = std::fma(row[j],x[j],s[t]);
        }
    }
    for (int i = 0; i < 8; ++i) warps[i] = tree(s+32*i);
    return tree(warps);
}

template<bool Vec> bool reference(Job j) {
    if (!valid(j)) return false;
    const int k = j.post ? latent : full, n = j.post ? full : latent;
    for (int w = 0; w < j.width; ++w) {
        auto x = j.x+w*k;
        auto q = j.pack+w*k/32;
        if (!pack(x,q,j.post ? j.aux : nullptr)) return false;
        for (int i = 0; i < n; ++i) {
            float v = project_row<Vec>(j.matrix+i*(k/256),q,k,j.width);
            if (!std::isfinite(v)) return false;
            j.output[w*n+i] = v;
        }
        if (!j.post) for (int i = 0; i < experts; ++i) {
            float v = router_row<Vec>(j.aux+i*full,x);
            if (!std::isfinite(v)) return false;
            j.logits[w*experts+i] = v;
        }
    }
    return true;
}
#endif
} // namespace k31_latent
