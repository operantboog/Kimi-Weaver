#pragma once
#include "k31_mul1_expert.cuh"
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace k31_mul1_cpu {
using namespace k31_mul1;

// The two binary16 operands have an exactly representable binary32 product.
// Vectorise independent output channels only, keeping the scalar reduction order.
#ifdef __AVX2__
inline bool project(const Byte* p, Matrix m, unsigned rate, int rows, int k, int n,
                    const float* x, float* y) {
    static const auto lut = [] {
        std::vector<float> v(65536);
        for (Word i=0;i<v.size();++i) v[i] = weight(i);
        return v;
    }();
    std::vector<float> a(rows*k);
    for (int r=0;r<rows;++r) {
        float* row = a.data()+r*k;
        for (int i=0;i<k;++i) row[i] = x[r*k+i]*half_value(p+m.suh+2*i);
        for (int i=0;i<k;i+=B) fwht(row+i);
        for (int i=0;i<k;++i) {
            if (!(std::fabs(row[i]) < 65520.f)) return false;
            row[i] = rounded(row[i]);
        }
    }
    std::fill_n(y,rows*n,0.f);
    const auto* codes = p+m.codes;
    for (int tk=0;tk<k;tk+=16) for (int tn=0;tn<n;tn+=16,codes+=16*rate) {
        Word w[16];
        std::memcpy(w,codes,16*rate);
        alignas(32) float tile[256];
        for (unsigned t=0;t<32;++t) {
            unsigned end=(t+1)*4*rate, lo=(end-1)/32, hi=lo ? lo-1 : 4*rate-1;
            Word group=Word(((uint64_t(w[hi])<<32)|w[lo]) >> ((0u-end)&31));
            for (unsigned j=0;j<8;++j) {
                unsigned i=2*(t%4)+(j&1)+4*(j&2), c=t/4+2*(j&4);
                tile[16*i+c]=lut[state(group,rate,j)];
            }
        }
        for (int r=0;r<rows;++r) {
            auto* dst=y+r*n+tn;
            auto l=_mm256_loadu_ps(dst), h=_mm256_loadu_ps(dst+8);
            for (int i=0;i<16;++i) {
                auto b=_mm256_set1_ps(a[r*k+tk+i]);
                l=_mm256_add_ps(l,_mm256_mul_ps(b,_mm256_load_ps(tile+16*i)));
                h=_mm256_add_ps(h,_mm256_mul_ps(b,_mm256_load_ps(tile+16*i+8)));
            }
            _mm256_storeu_ps(dst,l);
            _mm256_storeu_ps(dst+8,h);
        }
    }
    for (int r=0;r<rows;++r) {
        float* row=y+r*n;
        for (int i=0;i<n;i+=B) fwht(row+i);
        for (int i=0;i<n;++i) {
            row[i]*=half_value(p+m.svh+2*i);
            if (!std::isfinite(row[i])) return false;
        }
    }
    return true;
}
#else
using k31_mul1::detail::project;
#endif

template<bool Exact>
inline bool forward(const Batch<Exact>& b, int rows, Rates r) {
    if (rows<1 || rows>8 || !b.config.allows(b.layer,r) ||
        b.x_count!=size_t(rows*H) || b.router_count!=size_t(rows) ||
        b.sum_count!=b.x_count+Exact || uintptr_t(b.sum)%sizeof(*b.sum)) return false;
    const Span spans[]={b.record,{b.x,b.x_count*4},{b.router,b.router_count*4},
                        {b.sum,b.sum_count*sizeof(*b.sum)}};
    const auto h=layout(r);
    if (!disjoint(spans,4) || !valid(b.record,h)) return false;
    for (int j=0;j<rows;++j) if (!std::isfinite(b.router[j])) return false;
    auto p=static_cast<const Byte*>(b.record.p);
    std::vector<float> g(rows*I),u(rows*I),y(rows*H);
    if (!project(p,h.gate,r.gate,rows,H,I,b.x,g.data()) ||
        !project(p,h.up,r.up,rows,H,I,b.x,u.data())) return false;
    for (int j=0;j<rows*I;++j) g[j]=situ(g[j],u[j],b.router[j/I]);
    if (!project(p,h.down,r.down,rows,I,H,g.data(),y.data())) return false;
    for (int j=0;j<rows*H;++j) accumulate<Exact>(b.sum,j,y[j]);
    return true;
}
} // namespace k31_mul1_cpu
