#pragma once
#include "iq2_xxs_tables.cuh"
#include "k31_exact_sum.h"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

// SM86 microkernel for dense token prefixes. No backend registration.
// Four warps partition K exactly as matry_v1. Swizzle bits 3 and 4 so
// both the four-lane producer groups and the two-token consumer warps
// access distinct banks for each scalar partial instruction.
namespace k31_hot_v3 {
constexpr int dim=3584, blocks=14, stripes=12, inter=3072;
constexpr int payload=dim*64, matrix=dim*66, stripe=matrix*3;
static_assert(dim==blocks*256 && inter==stripes*256 && stripe==709632);
#ifdef __CUDACC__
#define HOT3_FN __host__ __device__ __forceinline__
#else
#define HOT3_FN inline
#endif

HOT3_FN int index(int row, int col) {
    return (16*col+row) ^ (8*(col>>1));
}
template<bool Gate>
HOT3_FN int weight_row(int row, int k) {
    return Gate ? (row&255)*blocks+k : row;
}
template<bool Gate>
HOT3_FN int matrix_offset(int row, int k) {
    return Gate ? (row>>8)*stripe : k*stripe+2*matrix;
}
HOT3_FN uint32_t decode(const uint32_t* grid, const uint32_t* signs,
                        unsigned gi, unsigned si, int half, int j) {
    const unsigned m=signs[2*((si>>(7*j))&127)+half];
    const unsigned a=grid[2*((gi>>(8*j))&255)+half];
    return (a^m)+(m&0x01010101u);
}
struct alignas(16) Tables {
    uint32_t grid[512], signs[256];
};
constexpr Tables make_tables() {
    Tables table{};
    for (int i=0;i<512;++i)
        table.grid[i]=uint32_t(K31_IQ2XXS_GRID[i/2]>>(32*(i%2)));
    for (int i=0;i<256;++i)
        for (int j=0;j<4;++j)
            if (K31_KSIGNS_IQ2XS[i/2] & (1u<<(4*(i%2)+j)))
                table.signs[i]|=255u<<(8*j);
    return table;
}
#undef HOT3_FN

#ifdef __CUDACC__

namespace detail {
static __device__ const Tables source=make_tables();
struct Args {
    const uint8_t* arena;
    const int* slots;
    const float* weights;
    const int8_t* xq;
    const float* xd;
    float* gate;
    int8_t* hq;
    float* hd;
    float* out;
    unsigned long long* fixed;
    unsigned* error;
    float beta, linear;
    int w, limit;
};

template<bool Single>
__device__ __forceinline__ void mma(const Tables& lut, uint32_t ga, uint32_t sa,
                                   uint32_t gb, uint32_t sb, int x, int y, int* sum) {
    const int h=threadIdx.x&1, j=(threadIdx.x>>1)&1;
    int a,b,c,d;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
        : "r"(decode(lut.grid,lut.signs,ga,sa,h,j)),
          "r"(decode(lut.grid,lut.signs,gb,sb,h,j)),
          "r"(decode(lut.grid,lut.signs,ga,sa,h,j+2)),
          "r"(decode(lut.grid,lut.signs,gb,sb,h,j+2)), "r"(x), "r"(y));
    const int u=2*(sa>>28)+1, v=2*(sb>>28)+1;
    sum[0]+=u*a;
    sum[2]+=v*c;
    if constexpr (!Single) {
        sum[1]+=u*b;
        sum[3]+=v*d;
    }
}

// Gate and Up share each B fragment. Down uses the same 16x8 mapping
// with a different stride and only one set of A fragments.
template<bool Gate, bool Single, bool Exact>
__global__ void __launch_bounds__(128,(Gate && !Single ? 6 : 8)) project(Args p) {
    __shared__ Tables lut;
    __shared__ float partial[Gate?2:1][4][128];
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const int g=lane>>2, q=lane&3, tile=blockIdx.x*16, e=blockIdx.y;
    // Exactly 128 threads. Fetch contiguous vectors through the read-only
    // data path instead of issuing lane-varying constant-cache requests.
    reinterpret_cast<uint4*>(lut.grid)[tid]=
        __ldg(reinterpret_cast<const uint4*>(source.grid)+tid);
    if (tid<64) reinterpret_cast<uint4*>(lut.signs)[tid]=
        __ldg(reinterpret_cast<const uint4*>(source.signs)+tid);
    __syncthreads();

    constexpr int projections=Gate?2:1, stride=Gate?blocks:1, nb=Gate?blocks:stripes;
    const auto* base=p.arena+size_t(p.slots[e])*stripes*stripe;
    const int first=Gate?0:e*p.w;
    // Replicate token zero in unused B columns. No divergent loads, no
    // extra allocation, and the epilogue never publishes padding.
    const int src=first+(Single || g>=p.w ? 0 : g);
    const int t0=first+(Single || 2*q>=p.w ? 0 : 2*q);
    const int t1=first+(Single || 2*q+1>=p.w ? 0 : 2*q+1);
    const auto* codes=Gate?p.xq:p.hq;
    const auto* scales=Gate?p.xd:p.hd;
    float acc[projections][4]={};
    #pragma unroll 1
    for (int k=warp;k<(Gate?blocks:p.limit);k+=4) {
        const int r=weight_row<Gate>(tile+g,k);
        const auto* mat=base+matrix_offset<Gate>(tile,k);
        const auto* x=reinterpret_cast<const int*>(codes)+(src*nb+k)*64+q;
        const float d0=scales[t0*nb+k], d1=Single?0.f:scales[t1*nb+k];
        int sum[projections][4]={};
        #pragma unroll (Gate && Single ? 1 : 2)
        for (int pair=0;pair<4;++pair) {
            const int a=__ldg(x+16*pair), b=__ldg(x+16*pair+4);
            const int c=__ldg(x+16*pair+8), d=__ldg(x+16*pair+12);
            #pragma unroll
            for (int m=0;m<projections;++m) {
                const auto* w=reinterpret_cast<const uint4*>(mat+m*matrix+64*r);
                const uint4 lo=__ldg(w+pair), hi=__ldg(w+32*stride+pair);
                mma<Single>(lut,lo.x,lo.y,hi.x,hi.y,a,b,sum[m]);
                mma<Single>(lut,lo.z,lo.w,hi.z,hi.w,c,d,sum[m]);
            }
        }
        #pragma unroll
        for (int m=0;m<projections;++m) {
            const auto* dt=reinterpret_cast<const __half*>(mat+m*matrix+payload);
            #pragma unroll
            for (int i=0;i<4;i+=(Single?2:1)) {
                const float f=__half2float(__ldg(dt+r+(i>>1)*8*stride))*0.125f;
                acc[m][i]=__fmaf_rn(f*((i&1)?d1:d0),float(sum[m][i]),acc[m][i]);
            }
        }
    }
    #pragma unroll
    for (int m=0;m<projections;++m) {
        #pragma unroll
        for (int i=0;i<4;i+=(Single?2:1))
            partial[m][warp][index(g+8*(i>>1),2*q+(i&1))]=acc[m][i];
    }
    __syncthreads();

    const int t=tid>>4, row=tid&15;
    if (t>=(Single?1:p.w)) return;
    float v[projections]={};
    #pragma unroll
    for (int m=0;m<projections;++m) {
        #pragma unroll
        for (int j=0;j<4;++j) v[m]=__fadd_rn(v[m],partial[m][j][index(row,t)]);
        if (!isfinite(v[m])) atomicOr(p.error,1u);
    }
    if constexpr (Gate) {
        const int et=e*p.w+t;
        float gval=v[0], u=v[1];
        float a=p.beta*tanhf(gval/p.beta)*(1.f/(1.f+__expf(-gval)));
        if (p.linear>0.f) u=p.linear*tanhf(u/p.linear);
        const float z=p.weights[et]*a*u;
        if (!isfinite(z)) atomicOr(p.error,2u);
        p.gate[et*inter+tile+row]=z;
    } else {
        const int cell=t*dim+tile+row;
        if constexpr (Exact) k31_exact_sum::add_term(p.fixed,cell,v[0]);
        else atomicAdd(p.out+cell,v[0]);
    }
}

__global__ void quantize(Args p) {
    const int et=blockIdx.y, j=et*stripes+blockIdx.x, i=j*256+threadIdx.x;
    const float z=p.gate[i];
    float m=fabsf(z);
    __shared__ float maxima[8];
    #pragma unroll
    for (int d=16;d;d>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
    if (!(threadIdx.x&31)) maxima[threadIdx.x>>5]=m;
    __syncthreads();
    m=maxima[threadIdx.x&7];
    #pragma unroll
    for (int d=4;d;d>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
    const float scale=m/127.f, inv=scale>0.f?1.f/scale:0.f;
    if (!threadIdx.x) {
        p.hd[j]=scale;
        if (!isfinite(inv)) atomicOr(p.error,4u);
    }
    p.hq[i]=int8_t(max(-127,min(127,__float2int_rn(z*inv))));
}
} // namespace detail

using detail::Args;
// Fixed 12-stripe slot pitch and uniform active prefix. Caller owns
// validated device spans, zeroing the accumulator and checking sticky flags.
inline cudaError_t enqueue(Args p, int count, cudaStream_t stream) {
    if (count<1 || count>16 || p.w<1 || p.w>8 ||
        (p.limit!=4 && p.limit!=8 && p.limit!=12) ||
        !p.arena || !p.slots || !p.weights || !p.xq || !p.xd || !p.gate ||
        !p.hq || !p.hd || !p.error || bool(p.fixed)==bool(p.out) ||
        !isfinite(p.beta) || !(p.beta>0) || !isfinite(p.linear) || p.linear<0)
        return cudaErrorInvalidValue;
    using namespace detail;
    const dim3 gu(16*p.limit,count), dn(dim/16,count);
    if (p.w==1) project<true,true,false><<<gu,128,0,stream>>>(p);
    else project<true,false,false><<<gu,128,0,stream>>>(p);
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
    quantize<<<dim3(p.limit,count*p.w),256,0,stream>>>(p);
    status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
    if (p.fixed) {
        if (p.w==1) project<false,true,true><<<dn,128,0,stream>>>(p);
        else project<false,false,true><<<dn,128,0,stream>>>(p);
    } else {
        if (p.w==1) project<false,true,false><<<dn,128,0,stream>>>(p);
        else project<false,false,false><<<dn,128,0,stream>>>(p);
    }
    return cudaGetLastError();
}
#endif
} // namespace k31_hot_v3
