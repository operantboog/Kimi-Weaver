#pragma once
#include "k31_hot_iq2_v2_cpu.hpp"

namespace k31_hot_v2 {
// Shared by rank binding (including v3) and the standalone v2 entry.
inline bool supported_device(int major, int minor) {
    if (major == 8 && minor == 6) return true;
    if (major != 12 || minor != 0) return false;
    const char* flag = std::getenv("K31_HOT_IQ2_SM120");
    return !flag || parse(flag) == 1;
}
} // namespace k31_hot_v2

#ifdef __CUDACC__
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace k31_hot_v2 {
namespace device {
static __device__ const Tables source = tables();
__device__ __forceinline__ void stage(Tables& lut) {
    for (int i=threadIdx.x;i<256;i+=blockDim.x) {
        lut.grid[0][i]=source.grid[0][i];
        lut.grid[1][i]=source.grid[1][i];
    }
    if (threadIdx.x<128) {
        lut.sign[0][threadIdx.x]=source.sign[0][threadIdx.x];
        lut.sign[1][threadIdx.x]=source.sign[1][threadIdx.x];
    }
    __syncthreads();
}
__device__ __forceinline__ unsigned decode(const Tables& lut, unsigned g, unsigned s, int j) {
    const int h=threadIdx.x&1;
    unsigned m=lut.sign[h][(s>>(7*j))&127];
    return (lut.grid[h][(g>>(8*j))&255]^m)+(m&0x01010101u);
}
struct Four { float v[4]; };
// Each four-lane group owns rows r and r+8. Each lane supplies one
// 4-byte quarter of each K=16 half to the same warp-wide IMMA.
__device__ __forceinline__ void dot(const Tables& lut, const uint8_t* mat, int r, int stride,
                                   const int8_t* q, float d0, float d1, Four& partial) {
    const int quarter=threadIdx.x&3, j=quarter>>1;
    const int rb=r+8*stride;
    const auto* scales=reinterpret_cast<const __half*>(mat+payload);
    const float a=__half2float(scales[r])*0.125f, b=__half2float(scales[rb])*0.125f;
    int sum[4]={};
    #pragma unroll 1
    for (int pair=0;pair<4;++pair) {
        const uint4 x=__ldg(reinterpret_cast<const uint4*>(mat+64*r)+pair);
        const uint4 y=__ldg(reinterpret_cast<const uint4*>(mat+64*rb)+pair);
        #pragma unroll
        for (int i=0;i<2;++i) {
            const unsigned ga=i?x.z:x.x, sa=i?x.w:x.y, gb=i?y.z:y.x, sb=i?y.w:y.y;
            int v0=0,v1=0;
            if (q) {
                const int* xp=reinterpret_cast<const int*>(q)+16*pair+8*i+quarter;
                v0=__ldg(xp); v1=__ldg(xp+4);
            }
            int c0=0,c1=0,c2=0,c3=0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(decode(lut,ga,sa,j)), "r"(decode(lut,gb,sb,j)),
                  "r"(decode(lut,ga,sa,j+2)), "r"(decode(lut,gb,sb,j+2)), "r"(v0), "r"(v1));
            const int la=2*(sa>>28)+1, lb=2*(sb>>28)+1;
            sum[0]+=la*c0; sum[1]+=la*c1; sum[2]+=lb*c2; sum[3]+=lb*c3;
        }
    }
    partial.v[0]=__fmaf_rn(a*d0,float(sum[0]),partial.v[0]);
    partial.v[1]=__fmaf_rn(a*d1,float(sum[1]),partial.v[1]);
    partial.v[2]=__fmaf_rn(b*d0,float(sum[2]),partial.v[2]);
    partial.v[3]=__fmaf_rn(b*d1,float(sum[3]),partial.v[3]);
}
__device__ __forceinline__ void merge(Four& dst, const Four& x) {
    #pragma unroll
    for (int i=0;i<4;++i) dst.v[i]=__fadd_rn(dst.v[i],x.v[i]);
}
template<int W> __device__ __forceinline__ int token(const Route& x,int t,int s) {
    return t<W && s<x.width[t] ? int(x.src[t]) : -1;
}
template<int W>
__global__ void __launch_bounds__(512,2) gate(__grid_constant__ const Plan p) {
    __shared__ Tables lut;
    __shared__ float v[W][256];
    stage(lut);
    const int warp=threadIdx.x/32, lane=threadIdx.x%32;
    const int g=lane/4, t=2*(lane%4), row=16*warp+g;
    if (blockIdx.x==0 && threadIdx.x<p.tokens*blocks && !isfinite(p.xd[threadIdx.x]))
        atomicOr(p.error,1u);
    for (int job=blockIdx.x;job<p.count*stripes;job+=gridDim.x) {
        const int e=job/stripes, s=job%stripes;
        const Route& x=p.routes[e];
        if (s>=x.limit) continue;
        const uint8_t* mat=p.arena+x.offset+s*stripe;
        const int src=token<W>(x,g,s), i0=token<W>(x,t,s), i1=token<W>(x,t+1,s);
        // Finish one projection before the next to keep only one live partial.
        auto project=[&](const uint8_t* weights) {
            Four total{};
            #pragma unroll 1
            for (int bucket=0;bucket<4;++bucket) {
                Four part{};
                #pragma unroll 1
                for (int k=bucket;k<blocks;k+=4) {
                    const int8_t* q=src<0 ? nullptr : p.xq+src*dim+k*256;
                    float d0=i0<0 ? 0.f : p.xd[i0*blocks+k], d1=i1<0 ? 0.f : p.xd[i1*blocks+k];
                    dot(lut,weights,row*blocks+k,blocks,q,d0,d1,part);
                }
                merge(total,part);
            }
            return total;
        };
        const Four ga=project(mat), ua=project(mat+matrix);
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int col=t+(i&1);
            float gv=ga.v[i], uv=ua.v[i], z=0;
            if (!isfinite(gv) || !isfinite(uv)) atomicOr(p.error,2u);
            if (col<W) {
                if (s<x.width[col]) {
                    float a=p.beta*tanhf(gv/p.beta)*(1.f/(1.f+__expf(-gv)));
                    if (p.linear>0) uv=p.linear*tanhf(uv/p.linear);
                    z=x.weight[col]*a*uv;
                    if (!isfinite(z)) { atomicOr(p.error,4u); z=0; }
                }
                v[col][row+8*(i>>1)]=z;
            }
        }
        __syncthreads();
        // One whole warp per active column, eight consecutive 32-value runs.
        // The FP32 activation never leaves shared memory.
        if (warp<W && s<x.width[warp]) {
            float m=0;
            #pragma unroll
            for (int j=0;j<256;j+=32) m=fmaxf(m,fabsf(v[warp][lane+j]));
            #pragma unroll
            for (int off=16;off;off>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,off));
            const int idx=(e*W+warp)*stripes+s;
            const float d=m/127.f;
            float inv=d>0 ? 1.f/d : 0.f;
            if (!isfinite(inv)) { atomicOr(p.error,8u); inv=0; }
            if (!lane) p.hd[idx]=d;
            #pragma unroll
            for (int j=0;j<256;j+=32)
                p.hq[idx*256+j+lane]=int8_t(max(-127,min(127,__float2int_rn(v[warp][lane+j]*inv))));
        }
        __syncthreads();
    }
}

template<int W,bool Exact>
__global__ void down(__grid_constant__ const Plan p) {
    __shared__ Tables lut;
    stage(lut);
    const int lane=threadIdx.x%32, g=lane/4, t=2*(lane%4);
    constexpr int tiles=dim/64;
    for (int job=blockIdx.x;job<p.count*tiles;job+=gridDim.x) {
        const int e=job/tiles, row=(job%tiles)*64+16*(threadIdx.x/32)+g;
        const Route& x=p.routes[e];
        Four acc{};
        #pragma unroll 1
        for (int bucket=0;bucket<4;++bucket) {
            Four part{};
            #pragma unroll 1
            for (int s=bucket;s<x.limit;s+=4) {
                const auto* mat=p.arena+x.offset+s*stripe+2*matrix;
                const int j=e*W*stripes+s;
                const int8_t* q=token<W>(x,g,s)<0 ? nullptr : p.hq+(j+g*stripes)*256;
                float d0=token<W>(x,t,s)<0 ? 0.f : p.hd[j+t*stripes];
                float d1=token<W>(x,t+1,s)<0 ? 0.f : p.hd[j+(t+1)*stripes];
                dot(lut,mat,row,1,q,d0,d1,part);
            }
            merge(acc,part);
        }
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int col=t+(i&1);
            const float value=acc.v[i];
            if (!isfinite(value) || (!Exact && fabsf(value)>0x1.fffffep+123f)) {
                atomicOr(p.error,16u);
            } else if (col<W && x.src[col]>=0) {
                const int cell=int(x.src[col])*dim+row+8*(i>>1);
                if constexpr (Exact)
                    k31_exact_sum::add_term(reinterpret_cast<unsigned long long*>(p.fixed),cell,value);
                else atomicAdd(p.out+cell,value);
            }
        }
    }
}
template<int W> inline cudaError_t dispatch(const Plan& p, int sms, cudaStream_t stream) {
    gate<W><<<std::min(2*sms,p.count*stripes),512,0,stream>>>(p);
    cudaError_t status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
    const int grid=std::min(8*sms,p.count*(dim/64));
    if (p.fixed) down<W,true><<<grid,128,0,stream>>>(p);
    else down<W,false><<<grid,128,0,stream>>>(p);
    return cudaGetLastError();
}
template<class T> inline bool local(View<T> b, int id) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a,b.p)!=cudaSuccess || a.type!=cudaMemoryTypeDevice || a.device!=id)
        return false;
    CUdeviceptr start=0, addr=reinterpret_cast<CUdeviceptr>(b.p);
    size_t size=0;
    return cuMemGetAddressRange(&start,&size,addr)==CUDA_SUCCESS && addr>=start &&
           addr-start<size && b.n<=(size-(addr-start))/sizeof(T);
}
} // namespace device

// Private zero-based output per launch. The caller must check stream completion
// and the sticky device error word before publishing any results.
inline cudaError_t launch(const Metadata& m, const Buffers& b, cudaStream_t stream) {
    Plan p{};
    if (enabled()!=1 || !prepare(m,b,p)) return cudaErrorInvalidValue;
    int id, major, minor, sms;
    if (cudaGetDevice(&id)!=cudaSuccess ||
        cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,id)!=cudaSuccess ||
        cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,id)!=cudaSuccess ||
        cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,id)!=cudaSuccess ||
        !supported_device(major,minor) || sms<1) return cudaErrorInvalidDevice;
    using device::local;
    if (!local(b.arena,id) || !local(b.xq,id) || !local(b.xd,id) || !local(b.error,id) ||
        !local(b.hq,id) || !local(b.hd,id) || !(p.fixed ? local(b.fixed,id) : local(b.out,id)))
        return cudaErrorInvalidValue;
    cudaError_t status=cudaMemsetAsync(p.error,0,sizeof(unsigned),stream);
    if (status!=cudaSuccess) return status;
    const size_t cells=m.tokens*dim;
    status=p.fixed ? cudaMemsetAsync(p.fixed,0,(cells+1)*sizeof(long long),stream)
                   : cudaMemsetAsync(p.out,0,cells*sizeof(float),stream);
    if (status!=cudaSuccess) return status;
    switch (m.w) {
#define K31_V2_CASE(W) case W: return device::dispatch<W>(p,sms,stream)
        K31_V2_CASE(1); K31_V2_CASE(2); K31_V2_CASE(3); K31_V2_CASE(4);
        K31_V2_CASE(5); K31_V2_CASE(6); K31_V2_CASE(7); K31_V2_CASE(8);
#undef K31_V2_CASE
        default: return cudaErrorInvalidValue;
    }
}
} // namespace k31_hot_v2
#endif // __CUDACC__
