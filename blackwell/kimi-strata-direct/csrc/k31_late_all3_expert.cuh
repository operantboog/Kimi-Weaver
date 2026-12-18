#pragma once
#include "k31_mul1_expert.cuh"
#include "k31_mxfp4_down.cuh"

namespace k31_la {
using Byte = unsigned char;
using Word = uint32_t;
constexpr int H=3584, I=3072, blocks=H*I/256;
enum Profile : unsigned { off, q2_q2_q3, q2_q2_mxfp4, q3_q3_q3 };
constexpr int gu(Profile p) { return blocks*(p==q3_q3_q3 ? 110 : 84); }
constexpr int bytes(Profile p) {
    return p>=q2_q2_q3 && p<=q3_q3_q3 ?
        2*gu(p)+blocks*(p==q2_q2_mxfp4 ? 136 : 110) : 0;
}
static_assert(blocks==43008 && bytes(q2_q2_q3)==11956224 &&
              bytes(q2_q2_mxfp4)==13074432 && bytes(q3_q3_q3)==14192640);
#ifdef __CUDACC__
#define LA_HD __host__ __device__ __forceinline__
#else
#define LA_HD inline
#endif
LA_HD float fp16(const Byte* p) {
#ifdef __CUDA_ARCH__
    return __half2float(__ushort_as_half(unsigned(p[0]) | (unsigned(p[1])<<8)));
#else
    return k31_mul1::half_value(p);
#endif
}
// Each warp lane reads the same column in eight successive 32-value groups.
template<bool Q3>
LA_HD float weight(const Byte* b, int i) {
    int group=i>>4, lane=i&31;
    int low=(b[(Q3?32:16)+(i>>7)*32+lane]>>(2*((i>>5)&3)))&3;
    if constexpr (Q3) {
        int s=(b[96+(group&7)]>>(4*(group>>3)))&15;
        s|=((b[104+(group&3)]>>(2*(group>>2)))&3)<<4;
        return fp16(b+108)*(s-32)*(low-((b[lane]&(1<<(i>>5)))?0:4));
    } else {
        int s=b[group];
        return fp16(b+80)*(s&15)*low-fp16(b+82)*(s>>4);
    }
}
#undef LA_HD

struct alignas(16) Scratch {
    float z[7*I];
    int slot, map[7];
};
template<bool Exact> using Cell=std::conditional_t<Exact,unsigned long long,float>;
template<bool Exact> struct Batch {
    const Byte* record;
    size_t length;
    const float *x, *router;
    Cell<Exact>* sum;
    int width, terms;
};
template<bool E> bool valid(Profile p,const Batch<E>& b,Scratch* scratch) {
    if (!bytes(p) || b.length!=size_t(bytes(p)) || b.width<1 || b.width>8 ||
        b.terms<1 || (E && b.terms>k31_exact_sum::kMaxTermsWithoutOverflow) ||
        uintptr_t(b.record)%16 || uintptr_t(scratch)%16 || uintptr_t(b.sum)%sizeof(Cell<E>)) return false;
    size_t n=b.width;
    k31_mul1::Span spans[]={{b.record,b.length},{b.x,n*H*4},{b.router,n*4},
                            {b.sum,(n*H+E)*sizeof(Cell<E>)},{scratch,sizeof(Scratch)}};
    return k31_mul1::disjoint(spans,5);
}

#ifdef __CUDACC__
__device__ __forceinline__ float tree(float v) {
#pragma unroll
    for (int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    return v;
}
template<int P,int W,bool Exact>
__global__ void fused_gu(const Byte* rec,const float* x,const float* wt,Scratch* s,int start) {
    constexpr bool q3=P==q3_q3_q3;
    constexpr int stride=q3?110:84;
    int lane=threadIdx.x%32, row=blockIdx.x*4+threadIdx.x/32;
    if (blockIdx.x==0 && threadIdx.x<W) {
        s->map[threadIdx.x]=start+threadIdx.x;
        if (!threadIdx.x) s->slot=0;
    }
    float g[W]={},u[W]={};
#pragma unroll 1
    for (int k=0;k<H;k+=256) {
        auto b=rec+(row*(H/256)+k/256)*stride;
#pragma unroll
        for (int j=0;j<256;j+=32) {
            float a=weight<q3>(b,j+lane), c=weight<q3>(b+blocks*stride,j+lane);
#pragma unroll
            for (int t=0;t<W;++t) {
                float v=x[(start+t)*H+k+j+lane];
                g[t]=fmaf(a,v,g[t]);
                u[t]=fmaf(c,v,u[t]);
            }
        }
    }
#pragma unroll
    for (int t=0;t<W;++t) {
        float a=tree(g[t]), b=tree(u[t]);
        if (!lane) s->z[t*I+row]=k31_mul1::situ(a,b,wt[start+t]);
    }
}
template<int P,int W,bool Exact>
__global__ void down_q3(const Byte* down,const float* z,Cell<Exact>* sum,int start) {
    int lane=threadIdx.x%32, row=blockIdx.x*4+threadIdx.x/32;
    float acc[W]={};
#pragma unroll 1
    for (int k=0;k<I;k+=256) {
        auto b=down+(row*(I/256)+k/256)*110;
#pragma unroll
        for (int j=0;j<256;j+=32) {
            float a=weight<true>(b,j+lane);
#pragma unroll
            for (int t=0;t<W;++t) acc[t]=fmaf(a,z[t*I+k+j+lane],acc[t]);
        }
    }
#pragma unroll
    for (int t=0;t<W;++t) {
        float v=tree(acc[t]);
        int i=(start+t)*H+row;
        if (!lane) {
            if constexpr (Exact) k31_exact_sum::add_term(sum,i,v);
            else atomicAdd(sum+i,v);
        }
    }
}
template<int P,int W,bool E>
inline cudaError_t part(const Batch<E>& b,Scratch* s,int start,cudaStream_t stream) {
    static_assert(P>=1 && P<=3 && W>=1 && W<=7 && W%2);
    fused_gu<P,W,E><<<I/4,128,0,stream>>>(b.record,b.x,b.router,s,start);
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
    constexpr int offset=2*gu(Profile(P));
    if constexpr (P==q2_q2_mxfp4) {
        float* out=nullptr;
        unsigned long long* fix=nullptr;
        if constexpr (E) fix=b.sum;
        else out=b.sum;
        k31_mxfp4_down::k31_mxfp4_down_gemv_kernel<W,E><<<H/4,128,0,stream>>>(
            b.record,b.length,offset,&s->slot,s->map,1,H,I,s->z,true,W,true,out,nullptr,nullptr,fix);
    } else {
        down_q3<P,W,E><<<H/4,128,0,stream>>>(b.record+offset,s->z,b.sum,start);
    }
    return cudaGetLastError();
}
template<int P,int W,bool E>
inline cudaError_t launch(const Batch<E>& b,Scratch* s,cudaStream_t stream) {
    static_assert(W>=1 && W<=8);
    if (b.width!=W || !valid(Profile(P),b,s)) return cudaErrorInvalidValue;
    constexpr int prefix=(W-1)|1;
    auto status=part<P,prefix,E>(b,s,0,stream);
    if (W==prefix || status!=cudaSuccess) return status;
    return part<P,1,E>(b,s,prefix,stream);
}
#endif
} // namespace k31_la
