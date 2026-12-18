#pragma once
#include "k31_late_all3_expert.cuh"
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace k31_la {
// Keep lane order, FMA rounding and shuffle stages identical to the two grids.
// One decode per row shared across tokens. No shared writable state.
template<bool Fast,bool Q3>
inline void project(const Byte* row,const float* x,int k,int width,float* y) {
    alignas(32) float acc[8][32]{};
    for (int c=0;c<k;c+=32) {
        const auto b=row+(c/256)*(Q3?110:84);
        alignas(32) float v[32];
        for (int l=0;l<32;++l) v[l]=weight<Q3>(b,c%256+l);
        for (int t=0;t<width;++t) {
            auto input=x+k*t+c;
#if defined(__AVX2__) && defined(__FMA__)
            if constexpr (Fast) {
                for (int l=0;l<32;l+=8)
                    _mm256_store_ps(acc[t]+l,_mm256_fmadd_ps(_mm256_load_ps(v+l),
                        _mm256_loadu_ps(input+l),_mm256_load_ps(acc[t]+l)));
                continue;
            }
#endif
            for (int l=0;l<32;++l) acc[t][l]=std::fma(v[l],input[l],acc[t][l]);
        }
    }
    for (int t=0;t<width;++t) {
        for (int d=16;d;d>>=1) for (int l=0;l<d;++l) acc[t][l]+=acc[t][l+d];
        y[t]=acc[t][0];
    }
}
inline float mx_row(const Byte* row,const float* z) {
    using namespace k31_mxfp4_down;
    float a[32]{};
    for (int j=0;j<I;j+=8) {
        float v=0;
        for (int i=j;i<j+8;++i) {
            float w=e2m1_to_f32(row[i/2]>>(4*(i&1)));
            v=i==j ? w*z[i] : std::fma(w,z[i],v);
        }
        int l=(j/8)%32;
        a[l]=std::fma(v,ue8m0_to_f32(row[I/2+j/32]),a[l]);
    }
    for (int d=16;d;d>>=1) for (int i=0;i<d;++i) a[i]+=a[i+d];
    return a[0];
}
template<bool Fast=true,bool E>
bool forward(Profile p,const Batch<E>& b,Scratch* s) {
    if (!valid(p,b,s)) return false;
    for (int i=0;i<b.width;++i) if (!std::isfinite(b.router[i])) return false;
    for (int i=0;i<b.width*H;++i) if (!std::isfinite(b.x[i])) return false;
    for (int start=0;start<b.width;) {
        int w=(b.width-start-1)|1;
        float a[8],u[8];
        auto dot=p==q3_q3_q3 ? project<Fast,true> : project<Fast,false>;
        for (int r=0;r<I;++r) {
            auto gate=b.record+r*(gu(p)/I);
            dot(gate,b.x+start*H,H,w,a);
            dot(gate+gu(p),b.x+start*H,H,w,u);
            for (int t=0;t<w;++t)
                s->z[t*I+r]=k31_mul1::situ(a[t],u[t],b.router[t+start]);
        }
        auto down=b.record+2*gu(p);
        for (int r=0;r<H;++r) {
            if (p==q2_q2_mxfp4)
                for (int t=0;t<w;++t) a[t]=mx_row(down+r*1632,s->z+t*I);
            else project<Fast,true>(down+r*(I/256)*110,s->z,I,w,a);
            for (int t=0;t<w;++t) {
                int i=(start+t)*H+r;
                if constexpr (E) {
                    auto term=k31_exact_sum::to_fixed(a[t]);
                    b.sum[1+i]+=static_cast<unsigned long long>(term.fixed);
                    b.sum[0]+=term.clamped;
                } else {
                    b.sum[i]+=a[t];
                    if (!std::isfinite(b.sum[i])) return false;
                }
            }
        }
        start+=w;
    }
    return !E || b.sum[0]==0;
}
} // namespace k31_la
