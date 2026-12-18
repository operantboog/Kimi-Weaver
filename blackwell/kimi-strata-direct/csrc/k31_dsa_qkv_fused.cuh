#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include "k31_dsa_qkv_cpu.hpp"

namespace k31_dsa {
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

template<int W>
__device__ __forceinline__ void quant(const Job &j, float *shared) {
    constexpr int group = W <= 4 ? 128 : 64, per = threads/group;
    const int t = threadIdx.x, tid = t%group, p = tid%16;
    for (int first = blockIdx.x*per; first < quant_rows; first += gridDim.x*per) {
        const int r = first+t/group;
        const int site = r < nq ? Q : r < nq+nkv ? KV : Gate;
        const int row = r - (site == Q ? 0 : site == KV ? nq : nq+nkv);
        const int stride = site == Q ? nq : site == KV ? nkv : ng;
        const Q6 *a = (const Q6 *)j.weight[site]+row*(K/256);
        float acc[W]{};
        #pragma unroll 1
        for (int b = tid/16; b < K/256; b += group/16) {
            const Q6 &v = a[b];
            float sum[W]{};
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int c = p/8*128 + p%8*8 + h*64;
                int sc = v.scales[c/16];
                #pragma unroll
                for (int w = 0; w < W; ++w) {
                    const Q8 &q = j.pack[w*(K/32)+b*8+c/32];
                    int dot = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; i += 4) {
                        int x;
                        memcpy(&x,q.qs+c%32+i,4);
                        dot = __dp4a(int(k31_latent::packed4(v,p,h,i)),x,dot);
                        dot = __dp4a(int(0xe0e0e0e0u),x,dot);
                    }
                    sum[w] = __fmaf_rn(__half2float(__ushort_as_half(q.d)),float(sc*dot),sum[w]);
                }
            }
            #pragma unroll
            for (int w = 0; w < W; ++w)
                acc[w] = __fmaf_rn(__half2float(__ushort_as_half(v.d)),sum[w],acc[w]);
        }
        #pragma unroll
        for (int w = 0; w < W; ++w) shared[w*threads+t] = acc[w];
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                float s = acc[w];
                #pragma unroll
                for (int u = 32; u < group; u += 32) s += shared[w*threads+t+u];
                s = reduce(s);
                if (!tid) {
                    if (!isfinite(s)) asm volatile("trap;");
                    j.out[site][w*stride+row] = s;
                }
            }
        }
        __syncthreads();
    }
}

template<int W>
__device__ __forceinline__ void indexer(const Job &j, float *shared) {
    int t = threadIdx.x;
    for (int r = blockIdx.x; r < nk+ns; r += gridDim.x) {
        int site = r < nk ? Key : Score;
        int row = site == Key ? r : r-nk;
        float acc[W]{};
        #pragma unroll 1
        for (int i = t*2; i < K; i += threads*2) {
            float2 a;
            if (site == Key) {
                const auto *p = (const uint16_t *)j.weight[Key]+row*K+i;
                a = make_float2(__uint_as_float(unsigned(p[0])<<16),__uint_as_float(unsigned(p[1])<<16));
            } else a = ((const float2 *)j.weight[Score])[(row*K+i)/2];
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                float2 x = ((const float2 *)j.x)[(w*K+i)/2];
                acc[w] = __fmaf_rn(a.y,x.y,__fmaf_rn(a.x,x.x,acc[w]));
            }
        }
        #pragma unroll
        for (int w = 0; w < W; ++w) {
            float s = reduce(acc[w]);
            if (!(t%32)) shared[8*w+t/32] = s;
        }
        __syncthreads();
        if (t < 32) {
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                float s = reduce(t < 8 ? shared[8*w+t] : 0.f);
                if (!t) {
                    if (!isfinite(s)) asm volatile("trap;");
                    j.out[site][w*(site == Key ? nk : ns)+row] = s;
                }
            }
        }
        __syncthreads();
    }
}

template<int W> __global__ void fused(const __grid_constant__ Job j) {
    __shared__ float shared[W*threads];
    for (int i = blockIdx.x*threads+threadIdx.x; i < W*K; i += gridDim.x*threads)
        encode(j.x[i],j.pack[i/32]);
    cooperative_groups::this_grid().sync();
    quant<W>(j,shared);
    indexer<W>(j,shared);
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
} // namespace k31_dsa
