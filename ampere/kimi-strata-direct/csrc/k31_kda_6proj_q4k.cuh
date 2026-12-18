#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
#include "k31_kda_6proj_cpu.hpp"

namespace k31_kda6 {
constexpr int threads = 256;

// Each CTA stages 8 groups. A single grid barrier publishes all Q8_1
// activations to every persistent warp, including the small projection tails.
__device__ inline void stage(const Job &j) {
    __shared__ float4 tile[threads/4];
    const int lane = threadIdx.x % 32;
    for (int base = blockIdx.x*8; base < groups*j.width; base += gridDim.x*8) {
        if (threadIdx.x < threads/4)
            tile[threadIdx.x] = reinterpret_cast<const float4 *>(j.x)[base*8 + threadIdx.x];
        __syncthreads();
        const float x = reinterpret_cast<const float *>(tile)[threadIdx.x];
        __syncthreads();
        Q8 &out = j.scratch[base + threadIdx.x/32];
        float a = fabsf(x);
        for (int i = 16; i; i >>= 1)
            a = fmaxf(a, __shfl_xor_sync(~0u, a, i));
        const float d = __fdiv_rn(a, 127.f);
        const float z = d ? roundf(__fdiv_rn(x, d)) : 0.f;
        const bool bad = __any_sync(~0u, !isfinite(x) || (a && !d) || !(fabsf(z) <= 127.f));
        const int code = bad ? 0 : int(z);
        out.qs[lane] = int8_t(code);
        const int sum = __reduce_add_sync(~0u, code);
        if (!lane) {
            out.s = __half_as_ushort(__float2half_rn(d * sum));
            const auto h = __float2half_rn(d);
            out.d = bad || out.s % 32768 >= 31744 || __hisinf(h) ? 0x7e00 : __half_as_ushort(h);
        }
    }
}
static_assert(groups % 8 == 0);

__device__ inline int word(const void *p) {
    int v;
    memcpy(&v, p, sizeof(v));
    return v;
}

template<int W>
__device__ __forceinline__ void project(const Job &j, int first) {
    const int lane = threadIdx.x % 32, pair = lane%16 / 4, offset = lane%4 * 4;
    for (int row = blockIdx.x*8 + threadIdx.x/32; row < total; row += gridDim.x*8) {
        int r = row;
        const Matrix &a = j.view[split(r)];
        float acc[W] = {};
        #pragma unroll 1
        for (int b = lane/16; b < blocks; b += 2) {
            const Q4 &block = a.w[r*blocks+b];
            const auto *p = block.qs + 32*pair + offset;
            const unsigned lo = word(p), hi = word(p+16);
            const float dw = __half2float(__ushort_as_half(block.d));
            const float mw = __half2float(__ushort_as_half(block.m));
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                float d = 0, m = 0;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int i = pair*2+h;
                    const Q8 &u = j.scratch[(first+w)*groups + b*8 + i];
                    const float dx = __half2float(__ushort_as_half(u.d));
                    const int x0 = word(u.qs+offset), x1 = word(u.qs+offset+16);
                    const int v0 = (lo >> (4*h)) & 0x0f0f0f0f;
                    const int v1 = (hi >> (4*h)) & 0x0f0f0f0f;
                    const int prod = __dp4a(v1,x1,__dp4a(v0,x0,0));
                    const int sum = __dp4a(0x01010101,x1,__dp4a(0x01010101,x0,0));
                    d = __fmaf_rn(dx, float(prod*scale(block.scales,i,0)), d);
                    m = __fmaf_rn(dx, float(sum*scale(block.scales,i,1)), m);
                }
                acc[w] += __fmaf_rn(dw,d,-__fmul_rn(mw,m));
            }
        }
        #pragma unroll
        for (int w = 0; w < W; ++w) {
            float y = acc[w];
            for (int i = 16; i; i >>= 1) y += __shfl_down_sync(~0u, y, i);
            if (!lane) {
                if (!isfinite(y)) atomicExch(j.error, 1u);
                else a.y[(first+w)*a.n+r] = y;
            }
        }
    }
}

template<int W>
__global__ void fused(const __grid_constant__ Job j) {
    if (!blockIdx.x && !threadIdx.x) *j.error = 0;
    stage(j);
    cooperative_groups::this_grid().sync();
    project<W>(j, 0);
    if (j.width > W) project<1>(j, W);
}

// Determine the resident grid outside capture. Unsupported cooperative
// launch or insufficient capacity is a hard error, never an ordinary launch.
template<int W>
inline cudaError_t dispatch(Job j, cudaStream_t stream) {
    int device, coop, sms, resident;
    auto err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    err = cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device);
    if (err != cudaSuccess || !coop) return err == cudaSuccess ? cudaErrorNotSupported : err;
    err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (err != cudaSuccess) return err;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, fused<W>, threads, 0);
    if (err != cudaSuccess || !resident) return err == cudaSuccess ? cudaErrorInvalidConfiguration : err;
    void *args[] = {&j};
    return cudaLaunchCooperativeKernel((void *)fused<W>, sms*resident, threads, args, 0, stream);
}

inline cudaError_t launch(const char *flag, Job j, cudaStream_t stream) {
    if (enabled(flag) != 1 || !valid(j)) return cudaErrorInvalidValue;
    switch ((j.width-1)/2) {
        case 0: return dispatch<1>(j, stream);
        case 1: return dispatch<3>(j, stream);
        case 2: return dispatch<5>(j, stream);
        default: return dispatch<7>(j, stream);
    }
}
} // namespace k31_kda6
