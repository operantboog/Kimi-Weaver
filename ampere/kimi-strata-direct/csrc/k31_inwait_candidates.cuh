#pragma once

#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

// One projection at a time. No lifetime extension across the Q/K/V matmuls.
// F32, one sequence, rs_replay, one in-place [12288,11] history slice.
// Input, weights, indices, output and slice are mutually disjoint.
namespace k31_inwait {
constexpr int channels = 96 * 128;
constexpr int history = 3 + 8;
struct Job {
    float *cache;
    const int32_t *cols;  // device rs_rep_cols, three entries
    const float *x;       // [channels,W]
    const float *taps;    // [4,channels]
    float *y;             // [channels,W]
};

template<int W>
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
void channel(Job j, int i) {
    static_assert(W == 1 || W == 3 || W == 5 || W == 7);
    // The graph supplies n_rep + {0,1,2}. No lane reads another lane's
    // channel, even when the old and new windows overlap.
    float a = j.cache[j.cols[0]*channels+i];
    float b = j.cache[j.cols[1]*channels+i];
    float c = j.cache[j.cols[2]*channels+i];
    if constexpr (W > 1) {
        j.cache[i] = a;
        j.cache[channels+i] = b;
        j.cache[2*channels+i] = c;
    }
#ifdef __CUDA_ARCH__
    const float4 f = reinterpret_cast<const float4 *>(j.taps)[i];
    const float w0 = f.x, w1 = f.y, w2 = f.z, w3 = f.w;
#pragma unroll
#else
    const float *f = j.taps + 4*i;
    const float w0 = f[0], w1 = f[1], w2 = f[2], w3 = f[3];
#endif
    for (int t = 0; t < W; ++t) {
        const float d = j.x[t*channels+i];
        // Preserve ssm_conv_f32 tap order and the zero bias addition.
        float z = fmaf(a,w0,0.f);
        z = fmaf(b,w1,z);
        z = fmaf(c,w2,z);
        z = fmaf(d,w3,z) + 0.f;
        j.y[t*channels+i] = z / (1.f + expf(-z));
        if constexpr (W > 1) j.cache[(3+t)*channels+i] = d;
        a = b;
        b = c;
        c = d;
    }
    if constexpr (W == 1) {
        j.cache[i] = a;
        j.cache[channels+i] = b;
        j.cache[2*channels+i] = c;
    }
}

#ifdef __CUDACC__
template<int W> __global__ void replay_conv(Job j) {
    channel<W>(j, blockIdx.x*blockDim.x + threadIdx.x);
}

inline cudaError_t launch(Job j, int width, cudaStream_t stream) {
    if (!j.cache || !j.cols || !j.x || !j.taps || !j.y ||
        (reinterpret_cast<uintptr_t>(j.taps) & 15)) return cudaErrorInvalidValue;
    constexpr int block = 64;
    static_assert(channels % block == 0);
    switch (width) {
        case 1: replay_conv<1><<<channels/block,block,0,stream>>>(j); break;
        case 3: replay_conv<3><<<channels/block,block,0,stream>>>(j); break;
        case 5: replay_conv<5><<<channels/block,block,0,stream>>>(j); break;
        case 7: replay_conv<7><<<channels/block,block,0,stream>>>(j); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
#endif
} // namespace k31_inwait
