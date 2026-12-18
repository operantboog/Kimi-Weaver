#pragma once
#include <cuda_runtime.h>
#include "k31_kda_tail_cpu.hpp"

namespace k31_tail {
__device__ __forceinline__ float logistic(float x) {
    return 1.f / (1.f + expf(-x));
}

// A block owns one head and token. Never read another block's output.
__global__ void decay(Decay j) {
    const int r = blockIdx.x, h = r % heads, c = threadIdx.x;
    const int i = dim*r + c;
    const float z = (j.fb[i] + j.dt[dim*h+c]) * j.a[h];
    const float u = fmaf(-1.f,z,0.f);
    j.g1[i] = fmaf(bound,logistic(u),0.f);
    if (j.beta && c == 0) j.prob[r] = logistic(j.beta[r]);
}

__device__ __forceinline__ float4 load4(const float *p, int i) {
    return reinterpret_cast<const float4 *>(p)[i];
}

template<bool Gated> __global__ void normalize(Norm j) {
    const int lane = threadIdx.x, i = 32*blockIdx.x + lane;
    const float4 x = load4(j.x,i);
    // Match the vector path in norm.cu, including the compiler's contraction
    // order. The 128-column dispatch uses one warp and one float4 per lane.
    float s = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    #pragma unroll
    for (int d = 16; d; d /= 2) s += __shfl_xor_sync(0xffffffffu,s,d);
    const float inv = rsqrtf(s / dim + (Gated ? epsilon : epsilon/dim));
    float4 v = make_float4(inv*x.x, inv*x.y, inv*x.z, inv*x.w);
    if constexpr (Gated) {
        const float4 w = load4(j.weight,lane), g = load4(j.gate,i);
        v.x = (v.x*w.x)*logistic(g.x);
        v.y = (v.y*w.y)*logistic(g.y);
        v.z = (v.z*w.z)*logistic(g.z);
        v.w = (v.w*w.w)*logistic(g.w);
    } else {
        constexpr float scale = 0x1.6a09e6p-4f; // FP32 1/sqrtf(128)
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
    }
    reinterpret_cast<float4 *>(j.out)[i] = v;
}

inline cudaError_t launch(Decay j, cudaStream_t stream) {
    if (!valid(j)) return cudaErrorInvalidValue;
    decay<<<heads*j.width, dim, 0, stream>>>(j);
    return cudaGetLastError();
}
inline cudaError_t launch(Norm j, cudaStream_t stream) {
    if (!valid(j)) return cudaErrorInvalidValue;
    if (j.gate) normalize<true><<<heads*j.width, 32, 0, stream>>>(j);
    else normalize<false><<<heads*j.width, 32, 0, stream>>>(j);
    return cudaGetLastError();
}
} // namespace k31_tail
