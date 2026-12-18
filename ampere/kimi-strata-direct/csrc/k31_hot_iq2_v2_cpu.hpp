#pragma once
#include "iq2_xxs_tables.cuh"
#include "k31_exact_sum.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>
#ifndef __CUDACC__
#include <immintrin.h>
#endif

namespace k31_hot_v2 {
constexpr int dim = 3584, blocks = dim / 256, stripes = 12, inter = stripes * 256;
constexpr int payload = dim * 64, matrix = dim * 66, stripe = matrix * 3;
constexpr int expert = stripe * stripes, max_batch = 256;
static_assert(stripe == 709632 && expert == 8515584);

inline int parse(const char* s) {
    if (!s) return 0;
    return (*s == '0' || *s == '1') && !s[1] ? *s - '0' : -1;
}
inline int enabled() { return parse(std::getenv("K31_STRATA_HOT_IQ2_V2")); }

template<class T> struct View { T* p = nullptr; size_t n = 0; };
// Metadata is always on the host. Token indices address the original batch,
// which may be wider than a packed expert dispatch.
struct Metadata {
    int w, tokens, count, slots;
    float beta, linear;
    View<const int> slot_ids, tok_map, exp_stripes, token_stripes;
    View<const float> weights;
    View<const uint64_t> slot_byte_offsets;
};
struct Buffers {
    View<const uint8_t> arena;
    View<const int8_t> xq;
    View<const float> xd;
    View<int8_t> hq;
    View<float> hd, out;
    View<long long> fixed;
    View<unsigned> error;
};
struct Route {
    size_t offset;
    int limit;
    int8_t src[8], width[8];
    float weight[8];
};
struct Plan {
    Route routes[max_batch];
    float beta, linear;
    int w, tokens, count;
    const uint8_t* arena;
    const int8_t* xq;
    const float* xd;
    int8_t* hq;
    float *hd, *out;
    long long* fixed;
    unsigned* error;
};
// Compile for CUDA 12.1+ on Ampere. Passing a read-only grid parameter
// snapshots just the validated routes, without a metadata allocation.
static_assert(sizeof(Plan) < 32764);
struct Ranges {
    struct Range { uintptr_t lo, hi; } a[14];
    int used = 0;
    template<class T> bool add(View<T> v, size_t need, size_t align = alignof(T), bool optional = false) {
        if (!v.p) return optional && v.n == 0;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(v.p);
        if (!v.n || (v.n < need) || lo % align || v.n > (UINTPTR_MAX - lo) / sizeof(T) || used >= 14)
            return false;
        const uintptr_t hi = lo + sizeof(T)*v.n;
        for (int i=0; i<used; ++i) if (lo < a[i].hi && a[i].lo < hi) return false;
        a[used++] = {lo,hi};
        return true;
    }
};
inline bool prepare(const Metadata& m, const Buffers& b, Plan& p) {
    if (m.w < 1 || m.w > 8 || m.tokens < 1 || m.tokens > 8 ||
        m.count < 1 || m.count > max_batch || m.slots < 1 ||
        !std::isfinite(m.beta) || m.beta <= 0 || !std::isfinite(m.linear) || m.linear < 0)
        return false;
    const size_t n = m.count, et = n*m.w, cells = m.tokens*dim;
    Ranges r{};
    const bool exact = b.fixed.p != nullptr;
    if (!r.add(m.slot_ids,n) || !r.add(m.weights,et) || !r.add(m.tok_map,n*8,4,true) ||
        !r.add(m.exp_stripes,n,4,true) || !r.add(m.token_stripes,et,4,true) ||
        !r.add(m.slot_byte_offsets,m.slots,8,true) ||
        !r.add(b.arena,stripe,16) || !r.add(b.xq,cells,4) || !r.add(b.xd,m.tokens*blocks) ||
        !r.add(b.hq,et*inter,4) || !r.add(b.hd,et*stripes) || !r.add(b.error,1) ||
        (exact ? (b.out.p || b.out.n || !r.add(b.fixed,cells+1))
               : (b.fixed.n || !r.add(b.out,cells)))) return false;
    int terms[8]{};
    for (int e=0; e<m.count; ++e) {
        Route& x = p.routes[e];
        const int slot = m.slot_ids.p[e];
        if (slot < 0 || slot >= m.slots) return false;
        x.limit = m.exp_stripes.p ? m.exp_stripes.p[e] : stripes;
        if (x.limit < 1 || x.limit > stripes) return false;
        x.offset = m.slot_byte_offsets.p ? m.slot_byte_offsets.p[slot] : size_t(slot)*expert;
        const size_t len = size_t(x.limit)*stripe;
        if (x.offset%16 || x.offset > b.arena.n || len > b.arena.n-x.offset) return false;
        for (int j=0; j<e; ++j) {
            const Route& y = p.routes[j];
            if (x.offset < y.offset + y.limit*stripe && y.offset < x.offset + len) return false;
        }
        for (int t=0; t<m.w; ++t) {
            const int et_idx = e*m.w+t;
            const int src = m.tok_map.p ? m.tok_map.p[8*e+t] : t;
            const float weight = m.weights.p[et_idx];
            const int width = m.token_stripes.p ? m.token_stripes.p[et_idx] : x.limit;
            if (src < -1 || src >= m.tokens || !std::isfinite(weight) ||
                width < 0 || width > stripes || (!width && weight != 0 && src >= 0)) return false;
            const bool active = src >= 0 && weight != 0;
            if (active && ++terms[src] > k31_exact_sum::kMaxTermsWithoutOverflow) return false;
            x.src[t] = active ? src : -1;
            x.width[t] = active ? std::min(width,x.limit) : 0;
            x.weight[t] = weight;
        }
    }
    p.beta=m.beta; p.linear=m.linear; p.w=m.w; p.tokens=m.tokens; p.count=m.count;
    p.arena=b.arena.p; p.xq=b.xq.p; p.xd=b.xd.p; p.hq=b.hq.p; p.hd=b.hd.p;
    p.out=b.out.p; p.fixed=b.fixed.p; p.error=b.error.p;
    return true;
}

// Expand the low four sign bits into byte masks. The high nibble of an
// IQ2 sign code has its parity bit supplied by K31_KSIGNS_IQ2XS.
constexpr uint32_t mask4(unsigned nibble) {
    return ((nibble*0x00204081u)&0x01010101u)*255u;
}
struct Tables {
    uint32_t grid[2][256];
    uint32_t sign[2][128];
};
constexpr Tables tables() {
    Tables lut{};
    for (int h=0; h<2; ++h) {
        for (int i=0; i<256; ++i) lut.grid[h][i] = uint32_t(K31_IQ2XXS_GRID[i] >> (32*h));
        for (int i=0; i<128; ++i) lut.sign[h][i] = mask4((K31_KSIGNS_IQ2XS[i] >> (4*h))&15);
    }
    return lut;
}
#ifndef __CUDACC__
inline uint32_t word(const uint8_t* a) {
    uint32_t x;
    std::memcpy(&x,a,sizeof x);
    return x;
}
inline int scalar_dot(const uint8_t* a, const int8_t* q) {
    int total=0;
    for (int i=0; i<8; ++i) {
        const unsigned s=word(a+8*i+4);
        int dot=0;
        for (int j=0; j<4; ++j) {
            const uint64_t g=K31_IQ2XXS_GRID[a[i*8+j]];
            const int signs=K31_KSIGNS_IQ2XS[(s>>(7*j))&127];
            for (int k=0; k<8; ++k) {
                int mag=(g>>(8*k))&255;
                dot += ((signs>>k)&1 ? -mag : mag)*q[32*i+8*j+k];
            }
        }
        total += dot*int(2*(s>>28)+1);
    }
    return total;
}
inline int avx_dot(const uint8_t* a, const int8_t* q) {
    static constexpr Tables lut=tables();
    __m256i acc=_mm256_setzero_si256();
    for (int i=0; i<8; ++i) {
        const uint8_t* b=a+8*i;
        const unsigned s=word(b+4);
        auto lane = [&](int j) {
            const unsigned si=(s>>(7*j))&127;
            const uint64_t mask=lut.sign[0][si] | (uint64_t(lut.sign[1][si])<<32);
            return (K31_IQ2XXS_GRID[b[j]]^mask)+(mask&0x0101010101010101ULL);
        };
        const auto w=_mm256_set_epi64x(lane(3),lane(2),lane(1),lane(0));
        const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q+32*i));
        // Move the activation sign onto small weights, so -128 remains exact.
        const auto pairs=_mm256_maddubs_epi16(_mm256_abs_epi8(x),_mm256_sign_epi8(w,x));
        acc=_mm256_add_epi32(acc,_mm256_madd_epi16(pairs,_mm256_set1_epi16(2*(s>>28)+1)));
    }
    auto sum=_mm_add_epi32(_mm256_castsi256_si128(acc),_mm256_extracti128_si256(acc,1));
    sum=_mm_hadd_epi32(sum,sum);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(sum,sum));
}
template<bool AVX> inline float term(float acc, const uint8_t* mat, int i, const int8_t* q, float d) {
    uint16_t bits;
    std::memcpy(&bits,mat+payload+2*i,2);
    if (!bits) return acc;
    const float scale=(_cvtsh_ss(bits)*0.125f)*d;
    const int dot=AVX ? avx_dot(mat+64*i,q) : scalar_dot(mat+64*i,q);
    if constexpr (AVX)
        return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(scale),_mm_set_ss(float(dot)),_mm_set_ss(acc)));
    return std::fma(scale,float(dot),acc);
}
inline float fold(const float* a) { return (((0.f+a[0])+a[1])+a[2])+a[3]; }
inline bool quantize(const float* v, int8_t* q, float& d) {
    float m=0;
    for (int i=0;i<256;++i) {
        if (!std::isfinite(v[i])) return false;
        m=std::max(m,std::abs(v[i]));
    }
    d=m/127.f;
    const float inv=d>0 ? 1.f/d : 0.f;
    if (!std::isfinite(inv)) return false;
    for (int i=0;i<256;++i)
        q[i]=int8_t(std::clamp(std::nearbyint(v[i]*inv),-127.f,127.f));
    return true;
}
template<bool AVX> inline bool forward(const Metadata& m, const Buffers& b) {
    Plan p{};
    if (!prepare(m,b,p) || std::fegetround()!=FE_TONEAREST) return false;
    for (int i=0;i<m.tokens*blocks;++i) if (!std::isfinite(p.xd[i])) return false;
    const int cells=m.tokens*dim;
    std::vector<float> sums(cells);
    std::vector<long long> fixed(cells+1);
    for (int e=0;e<p.count;++e) {
        const Route& x=p.routes[e];
        const auto base=p.arena+x.offset;
        for (int mat=0;mat<x.limit*3;++mat)
            for (int i=0;i<dim;++i)
                if ((base[mat*matrix+payload+2*i+1]&0x7c)==0x7c) return false;
        for (int t=0;t<p.w;++t) {
            const int src=x.src[t], et=e*p.w+t;
            if (src<0) continue;
            auto q=p.hq+et*inter;
            auto d=p.hd+et*stripes;
            for (int s=0;s<x.width[t];++s) {
                const auto gmat=base+s*stripe;
                float v[256];
                for (int row=0;row<256;++row) {
                    float ga[4]{},ua[4]{};
                    for (int k=0;k<blocks;++k) {
                        const int j=src*blocks+k, i=row*blocks+k;
                        ga[k%4]=term<AVX>(ga[k%4],gmat,i,p.xq+j*256,p.xd[j]);
                        ua[k%4]=term<AVX>(ua[k%4],gmat+matrix,i,p.xq+j*256,p.xd[j]);
                    }
                    float g=fold(ga), u=fold(ua);
                    if (!std::isfinite(g) || !std::isfinite(u)) return false;
                    float a=p.beta*std::tanh(g/p.beta)*(1.f/(1.f+std::exp(-g)));
                    if (p.linear>0) u=p.linear*std::tanh(u/p.linear);
                    v[row]=x.weight[t]*a*u;
                }
                if (!quantize(v,q+256*s,d[s])) return false;
            }
            for (int row=0;row<dim;++row) {
                float a[4]{};
                for (int s=0;s<x.width[t];++s)
                    a[s%4]=term<AVX>(a[s%4],base+s*stripe+2*matrix,row,q+256*s,d[s]);
                const float v=fold(a);
                if (!std::isfinite(v)) return false;
                const int i=src*dim+row;
                if (p.fixed) {
                    auto z=k31_exact_sum::to_fixed(v);
                    fixed[0]+=z.clamped;
                    fixed[i+1]+=z.fixed;
                } else {
                    if (std::abs(v)>std::numeric_limits<float>::max()/16) return false;
                    sums[i]+=v;
                }
            }
        }
    }
    if (p.fixed) std::copy(fixed.begin(),fixed.end(),p.fixed);
    else std::copy(sums.begin(),sums.end(),p.out);
    *p.error=0;
    return true;
}
#endif
} // namespace k31_hot_v2
