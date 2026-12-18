#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include "k31_latent_router_cpu.hpp"

namespace k31_latent {
__device__ __forceinline__ float reduce(float v) {
    #pragma unroll
    for (int d = 16; d; d /= 2) v += __shfl_xor_sync(~0u,v,d);
    return v;
}

__device__ __forceinline__ void encode(float x, Q8 &q) {
    float a = fabsf(x);
    #pragma unroll
    for (int d = 16; d; d /= 2) a = fmaxf(a,__shfl_xor_sync(~0u,a,d));
    float scale = __fdiv_rn(a,127.f);
    float z = scale ? roundf(__fdiv_rn(x,scale)) : 0.f;
    if (!isfinite(x) || (a && !scale) || !(fabsf(z) <= 127.f)) asm volatile("trap;");
    const int lane = threadIdx.x%32;
    q.qs[lane] = int8_t(z);
    int sum = __reduce_add_sync(~0u,int(z));
    if (!lane) {
        q.d = __half_as_ushort(__float2half_rn(scale));
        q.s = __half_as_ushort(__float2half_rn(scale*sum));
        if ((q.d & 0x7c00) == 0x7c00 || (q.s & 0x7c00) == 0x7c00) asm volatile("trap;");
    }
}

// Eight physical warps emulate the 32-warp GGML RMS tree. Each token
// stays in one CTA until the normalized, weighted Q8_1 rows are ready.
template<bool Post>
__device__ __forceinline__ void stage(const Job &j, float *shared) {
    const int t = threadIdx.x;
    if constexpr (!Post) {
        for (int i = blockIdx.x*threads+t; i < full*j.width; i += gridDim.x*threads)
            encode(j.x[i],j.pack[i/32]);
    } else {
        for (int w = blockIdx.x; w < j.width; w += gridDim.x) {
            const float *x = j.x+w*latent;
            for (int i = t; i < 1024; i += threads) {
                float s = 0.f;
                if (i < latent/4) {
                    float4 a = reinterpret_cast<const float4 *>(x)[i];
                    s = a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
                }
                s = reduce(s);
                if (!(t%32)) shared[i/32] = s;
            }
            __syncthreads();
            const float inv = rsqrtf(reduce(shared[t%32])/latent + 1.e-5f);
            __syncthreads();
            for (int i = t; i < latent; i += threads)
                encode((x[i]*inv)*j.aux[i],j.pack[(w*latent+i)/32]);
        }
    }
}

__device__ __forceinline__ int word(const void *p) {
    int v;
    memcpy(&v,p,4);
    return v;
}

// Each thread owns two eight-column dots separated by 64 columns.
// ql and qh can be only two-byte aligned on odd 210-byte blocks.
template<int W, bool Post>
__device__ __forceinline__ void project(const Job &j, float *shared) {
    constexpr int k = Post ? latent : full, n = Post ? full : latent;
    constexpr int group = W <= 4 ? 128 : 64, per = threads/group;
    int t = threadIdx.x, tid = t%group, p = tid%16;
    const int base = (p/8)*4 + p/4%2, off = p%4*8;
    for (int first = blockIdx.x*per; first < n; first += gridDim.x*per) {
        int row = first + t/group;
        float acc[W]{};
        #pragma unroll 1
        for (int b = tid/16; b < k/256; b += group/16) {
            const Q6 &v = j.matrix[row*(k/256)+b];
            float sum[W]{};
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int sc = int(v.scales[base*2+off/16+4*h]);
                #pragma unroll
                for (int w = 0; w < W; ++w) {
                    const Q8 &q = j.pack[w*(k/32)+b*8+base+2*h];
                    int dot = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; i += 4) {
                        int x = word(q.qs+off+i);
                        dot = __dp4a(int(packed4(v,p,h,i)),x,dot);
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
                float v = acc[w];
                #pragma unroll
                for (int u = 32; u < group; u += 32) v += shared[w*threads+t+u];
                v = reduce(v);
                if (!tid) {
                    if (!isfinite(v)) asm volatile("trap;");
                    j.output[w*n+row] = v;
                }
            }
        }
        __syncthreads();
    }
}

template<int W>
__device__ __forceinline__ void route(const Job &j, float *shared) {
    int t = threadIdx.x;
    for (int row = blockIdx.x; row < experts; row += gridDim.x) {
        float acc[W]{};
        #pragma unroll 1
        for (int p = t; p < full/2; p += threads) {
            float2 a = reinterpret_cast<const float2 *>(j.aux+row*full)[p];
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                float2 x = reinterpret_cast<const float2 *>(j.x+w*full)[p];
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
                float v = reduce(t < 8 ? shared[8*w+t] : 0.f);
                if (!t) {
                    if (!isfinite(v)) asm volatile("trap;");
                    j.logits[w*experts+row] = v;
                }
            }
        }
        __syncthreads();
    }
}

template<int W, bool Post>
__global__ void bracket(const __grid_constant__ Job j) {
    __shared__ float shared[W*threads];
    stage<Post>(j,shared);
    cooperative_groups::this_grid().sync();
    project<W,Post>(j,shared);
    if constexpr (!Post) route<W>(j,shared);
}

// Resolve occupancy before capture. Reuse only on the original device.
struct Grid {
    const void *entry = nullptr;
    int blocks = 0, width = 0;
    bool post = false;

    cudaError_t prepare(int w, bool after) {
        entry = nullptr;
        const void *fn = nullptr;
        #define K31_LATENT_CASE(N) case N: fn = after ? (const void *)bracket<N,true> : (const void *)bracket<N,false>; break
        switch (w) {
            K31_LATENT_CASE(1); K31_LATENT_CASE(2); K31_LATENT_CASE(3); K31_LATENT_CASE(4);
            K31_LATENT_CASE(5); K31_LATENT_CASE(6); K31_LATENT_CASE(7); K31_LATENT_CASE(8);
            default: return cudaErrorInvalidValue;
        }
        #undef K31_LATENT_CASE
        int device, coop, sms, resident;
        auto err = cudaGetDevice(&device);
        if (err != cudaSuccess) return err;
        err = cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,device);
        if (err != cudaSuccess || !coop) return err == cudaSuccess ? cudaErrorNotSupported : err;
        err = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
        if (err != cudaSuccess) return err;
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,fn,threads,0);
        if (err != cudaSuccess || !resident) return err == cudaSuccess ? cudaErrorInvalidConfiguration : err;
        entry = fn;
        width = w;
        post = after;
        blocks = sms*resident;
        return cudaSuccess;
    }

    cudaError_t submit(Job j, cudaStream_t stream) const {
        if (!entry || blocks < 1 || j.width != width || j.post != post || !valid(j))
            return cudaErrorInvalidValue;
        void *args[] = {&j};
        return cudaLaunchCooperativeKernel(entry,blocks,threads,args,0,stream);
    }
};
} // namespace k31_latent
