#pragma once
#include "k31_hot_iq2_imma_v3.cuh"
#include "k31_hot_iq2_v2_cpu.hpp"

// Standalone SM86 decode probe. Consume a validated stitch::Rank::plan
// (or prepare for synthetic inputs). No slot lookup on the device.
namespace k31_hot_v4 {
using namespace k31_hot_v3;
struct Args {
    const uint8_t* arena;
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
    k31_hot_v2::Route routes[16];
};
static_assert(sizeof(Args)<=4096);

// Caller owns validated disjoint spans, including count*w*inter gate
// floats, zeroed accumulators, sticky error handling and rank replay.
inline bool pack(const k31_hot_v2::Plan& plan, float* gate, Args& p) {
    if (!gate || plan.count<1 || plan.count>16 || plan.w<1 || plan.w>8 ||
        plan.w!=plan.tokens || !plan.arena || !plan.xq || !plan.xd || !plan.hq ||
        !plan.hd || !plan.error || bool(plan.fixed)==bool(plan.out) ||
        !std::isfinite(plan.beta) || plan.beta<=0 ||
        !std::isfinite(plan.linear) || plan.linear<0) return false;
    p={plan.arena,plan.xq,plan.xd,gate,plan.hq,plan.hd,plan.out,
       reinterpret_cast<unsigned long long*>(plan.fixed),plan.error,
       plan.beta,plan.linear,plan.w,0,{}};
    for (int e=0;e<plan.count;++e) {
        const auto& r=plan.routes[e];
        if (r.offset%16 || r.limit<1 || r.limit>stripes) return false;
        for (int t=0;t<p.w;++t)
            if (!std::isfinite(r.weight[t]) || r.width[t]<0 || r.width[t]>r.limit ||
                (r.weight[t] ? r.src[t]!=t || !r.width[t] : r.width[t]!=0)) return false;
        p.routes[e]=r;
        p.limit=std::max(p.limit,r.limit);
    }
    return true;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline bool active(const k31_hot_v2::Route& r,int t,int s) {
    return s<r.width[t];
}

#ifdef __CUDACC__
namespace kernels {
using k31_hot_v3::detail::source;
using k31_hot_v3::detail::mma;

// Gate and Up share each B fragment. Down uses the same 16x8 mapping
// with a different stride and only one set of A fragments.
template<bool Gate, bool Single, bool Exact>
__global__ void __launch_bounds__(128,(Gate && !Single ? 6 : 8)) project(const __grid_constant__ Args p) {
    __shared__ Tables lut;
    __shared__ float partial[Gate?2:1][4][128];
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const int g=lane>>2, q=lane&3, tile=blockIdx.x*16, e=blockIdx.y;
    const auto& route=p.routes[e];
    if (Gate && tile>=route.limit*256) return; // uniform before any barrier
    // Exactly 128 threads. Fetch contiguous vectors through the read-only
    // data path instead of issuing lane-varying constant-cache requests.
    reinterpret_cast<uint4*>(lut.grid)[tid]=
        __ldg(reinterpret_cast<const uint4*>(source.grid)+tid);
    if (tid<64) reinterpret_cast<uint4*>(lut.signs)[tid]=
        __ldg(reinterpret_cast<const uint4*>(source.signs)+tid);
    __syncthreads();

    constexpr int projections=Gate?2:1, stride=Gate?blocks:1, nb=Gate?blocks:stripes;
    const auto* base=p.arena+route.offset;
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
    for (int k=warp;k<(Gate?blocks:route.limit);k+=4) {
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
        // Materialize positive zero up to the expert limit so that Q8
        // and Down never consume stale padding, even for a missing token.
        if (!active(route,t,tile>>8)) {
            p.gate[et*inter+tile+row]=0.f;
            return;
        }
        float gval=v[0], u=v[1];
        float a=p.beta*tanhf(gval/p.beta)*(1.f/(1.f+__expf(-gval)));
        if (p.linear>0.f) u=p.linear*tanhf(u/p.linear);
        const float z=route.weight[t]*a*u;
        if (!isfinite(z)) atomicOr(p.error,2u);
        p.gate[et*inter+tile+row]=z;
    } else {
        const int cell=t*dim+tile+row;
        if constexpr (Exact) k31_exact_sum::add_term(p.fixed,cell,v[0]);
        else atomicAdd(p.out+cell,v[0]);
    }
}

__global__ void quantize(const __grid_constant__ Args p) {
    const int et=blockIdx.y, j=et*stripes+blockIdx.x, i=j*256+threadIdx.x;
    if (int(blockIdx.x)>=p.routes[et/p.w].limit) return;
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
} // namespace kernels

inline cudaError_t enqueue(const k31_hot_v2::Plan& plan,float* gate,cudaStream_t stream) {
    Args p{};
    if (!pack(plan,gate,p)) return cudaErrorInvalidValue;
    const int count=plan.count;
    using namespace kernels;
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
} // namespace k31_hot_v4
