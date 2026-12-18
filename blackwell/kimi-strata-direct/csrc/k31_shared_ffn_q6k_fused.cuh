#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include "k31_shared_ffn_q6k_cpu.hpp"

namespace k31_shexp {
__device__ __forceinline__ float reduce(float s) {
    #pragma unroll
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(~0u,s,d);
    return s;
}

// Keep division expressions identical to quantize.cu under the same build flags.
__device__ __forceinline__ void encode(float x, Q8 &q) {
    float a = fabsf(x);
    #pragma unroll
    for (int d = 16; d; d /= 2) a = fmaxf(a,__shfl_xor_sync(~0u,a,d));
    const float scale = a/127.f;
    const float z = a == 0.f ? 0.f : roundf(x/scale);
    if (!isfinite(x) || !(fabsf(z) <= 127.f)) asm volatile("trap;");
    q.qs[threadIdx.x%32] = int8_t(z);
    int sum = __reduce_add_sync(~0u,int(z));
    if (!(threadIdx.x%32)) {
        q.d = __half_as_ushort(__float2half_rn(scale));
        q.s = __half_as_ushort(__float2half_rn(scale*sum));
        if ((q.d & 0x7c00) == 0x7c00 || (q.s & 0x7c00) == 0x7c00) asm volatile("trap;");
    }
}

__device__ __forceinline__ float situ(float g, float u) {
    const float act = __fmul_rn(4.f,tanhf(__fmul_rn(g,0.25f)));
    const float sig = __fdiv_rn(1.f,__fadd_rn(1.f,expf(-g)));
    const float lin = __fmul_rn(25.f,tanhf(__fmul_rn(u,1.f/25.f)));
    return __fmul_rn(__fmul_rn(act,sig),lin);
}

// Two Q6_K weights share each activation word and its signed -32 correction.
// Each warp group owns one row. No projected gate or up leaves this CTA.
template<int W> __global__ void fused(const __grid_constant__ Job j) {
    constexpr int group = W <= 4 ? 128 : 64, per = threads/group;
    __shared__ float2 partial[threads*W];
    int t = threadIdx.x, lane = t%group, p = lane%16;
    for (int i = blockIdx.x*threads+t; i < K*W; i += gridDim.x*threads)
        encode(j.input[i],j.pack[i/32]);
    cooperative_groups::this_grid().sync();
    for (int first = blockIdx.x*per; first < N; first += gridDim.x*per) {
        int row = first+t/group;
        float2 acc[W]{};
        #pragma unroll 1
        for (int b = lane/16; b < K/256; b += group/16) {
            const Q6 &g = j.gate[row*(K/256)+b], &u = j.up[row*(K/256)+b];
            float2 sum[W]{};
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int c = p/8*128 + p%8*8 + h*64;
                int gs = g.scales[c/16], us = u.scales[c/16];
                #pragma unroll
                for (int w = 0; w < W; ++w) {
                    const Q8 &q = j.pack[w*(K/32)+b*8+c/32];
                    int ga = 0, ua = 0, correction = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; i += 4) {
                        int x;
                        memcpy(&x,q.qs+c%32+i,4);
                        correction = __dp4a(int(0xe0e0e0e0u),x,correction);
                        ga = __dp4a(int(k31_latent::packed4(g,p,h,i)),x,ga);
                        ua = __dp4a(int(k31_latent::packed4(u,p,h,i)),x,ua);
                    }
                    float d = __half2float(__ushort_as_half(q.d));
                    sum[w].x = __fmaf_rn(d,float((ga+correction)*gs),sum[w].x);
                    sum[w].y = __fmaf_rn(d,float((ua+correction)*us),sum[w].y);
                }
            }
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                acc[w].x = __fmaf_rn(__half2float(__ushort_as_half(g.d)),sum[w].x,acc[w].x);
                acc[w].y = __fmaf_rn(__half2float(__ushort_as_half(u.d)),sum[w].y,acc[w].y);
            }
        }
        #pragma unroll
        for (int w = 0; w < W; ++w) partial[w*threads+t] = acc[w];
        __syncthreads();
        if (lane < 32) {
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                float2 v = acc[w];
                #pragma unroll
                for (int i = 32; i < group; i += 32) {
                    float2 a = partial[w*threads+t+i];
                    v.x += a.x;
                    v.y += a.y;
                }
                float g = reduce(v.x), u = reduce(v.y);
                if (!lane) {
                    if (!isfinite(g) || !isfinite(u)) asm volatile("trap;");
                    j.out[w*N+row] = situ(g,u);
                }
            }
        }
        __syncthreads();
    }
}

// Resolve once per device outside capture. Caller retains all storage through replay.
struct Grid {
    const void *fn[8] = {(const void *)fused<1>,(const void *)fused<2>,(const void *)fused<3>,
        (const void *)fused<4>,(const void *)fused<5>,(const void *)fused<6>,
        (const void *)fused<7>,(const void *)fused<8>};
    int blocks[8]{};
    cudaError_t prepare() {
        int device, coop, sms;
        auto e = cudaGetDevice(&device);
        if (e != cudaSuccess) return e;
        e = cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,device);
        if (e != cudaSuccess || !coop) return e == cudaSuccess ? cudaErrorNotSupported : e;
        e = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
        if (e != cudaSuccess) return e;
        for (int i = 0; i < 8; ++i) {
            int active;
            e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,fn[i],threads,0);
            if (e != cudaSuccess || !active) return e == cudaSuccess ? cudaErrorInvalidConfiguration : e;
            blocks[i] = active*sms;
        }
        return cudaSuccess;
    }
    cudaError_t submit(Job j, cudaStream_t stream) const {
        if (!valid(j) || !blocks[j.width-1]) return cudaErrorInvalidValue;
        void *args[] = {&j};
        return cudaLaunchCooperativeKernel(fn[j.width-1],blocks[j.width-1],threads,args,0,stream);
    }
};
} // namespace k31_shexp
