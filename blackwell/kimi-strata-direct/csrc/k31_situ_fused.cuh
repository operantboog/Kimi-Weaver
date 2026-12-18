#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "k31_situ_cpu.hpp"

// Standalone SM86 fused Kimi K3.1 SiTU CUDA kernels.
// Single kernel launch per SiTU block (0 B device scratch, 0 B shared memory,
// 0 B stack/spills on sm_86, CUDA-graph capture safe).
namespace k31_situ {

constexpr int BLOCK_THREADS = 256;
constexpr int MIN_BLOCKS_SM = 4;

template <bool HAS_LINEAR_CAP>
__device__ __forceinline__ float situ_elem_f32(
        float g, float u,
        float beta, float inv_beta,
        float linear_beta, float inv_linear_beta) {
    const float act = __fmul_rn(beta, tanhf(__fmul_rn(g, inv_beta)));
    const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
    const float a   = __fmul_rn(act, sig);
    float lin = u;
    if constexpr (HAS_LINEAR_CAP) {
        lin = __fmul_rn(linear_beta, tanhf(__fmul_rn(u, inv_linear_beta)));
    }
    return __fmul_rn(a, lin);
}

// Contiguous float4-vectorized + tail-safe Kimi SiTU kernel.
// When gate, up, and dst are 16-byte aligned, executes 128-bit LDG/STG across
// n_total / 4 quads and handles the remaining n_total % 4 tail elements in the
// same launch. Falls back cleanly to scalar grid-stride for 4-byte aligned pointers.
template <bool HAS_LINEAR_CAP>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_SM)
void k31_situ_contig_f32(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float       * __restrict__ dst,
        int64_t n_total,
        float beta,
        float inv_beta,
        float linear_beta,
        float inv_linear_beta) {
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    const uintptr_t align_bits =
        reinterpret_cast<uintptr_t>(gate) |
        reinterpret_cast<uintptr_t>(up) |
        reinterpret_cast<uintptr_t>(dst);

    if ((align_bits & 15u) == 0u) {
        const int64_t n_vec = n_total >> 2;
        const float4 * __restrict__ g4 = reinterpret_cast<const float4 *>(gate);
        const float4 * __restrict__ u4 = reinterpret_cast<const float4 *>(up);
        float4       * __restrict__ d4 = reinterpret_cast<float4 *>(dst);

        for (int64_t idx = tid; idx < n_vec; idx += stride) {
            const float4 gv = g4[idx];
            const float4 uv = u4[idx];
            float4 ov;
            ov.x = situ_elem_f32<HAS_LINEAR_CAP>(gv.x, uv.x, beta, inv_beta, linear_beta, inv_linear_beta);
            ov.y = situ_elem_f32<HAS_LINEAR_CAP>(gv.y, uv.y, beta, inv_beta, linear_beta, inv_linear_beta);
            ov.z = situ_elem_f32<HAS_LINEAR_CAP>(gv.z, uv.z, beta, inv_beta, linear_beta, inv_linear_beta);
            ov.w = situ_elem_f32<HAS_LINEAR_CAP>(gv.w, uv.w, beta, inv_beta, linear_beta, inv_linear_beta);
            d4[idx] = ov;
        }

        const int64_t tail_base = n_vec << 2;
        const int64_t tail_idx  = tail_base + tid;
        if (tail_idx < n_total) {
            dst[tail_idx] = situ_elem_f32<HAS_LINEAR_CAP>(
                gate[tail_idx], up[tail_idx], beta, inv_beta, linear_beta, inv_linear_beta);
        }
        return;
    }

    for (int64_t idx = tid; idx < n_total; idx += stride) {
        dst[idx] = situ_elem_f32<HAS_LINEAR_CAP>(
            gate[idx], up[idx], beta, inv_beta, linear_beta, inv_linear_beta);
    }
}

// General 4D strided + affine SiTU kernel matching ggml_cuda_op_situ semantics:
//   dst = ((s1*tanh(s0*g + b0) + b1) * sigmoid(g)) * (s3*tanh(s2*u + b2) + b3)
// Supports both Inkling 2 strided GGML_OP_VIEW halves and Kimi viewless tensors.
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_SM)
void k31_situ_strided_f32(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float       * __restrict__ dst,
        int ne0, int ne1, int ne2, int64_t nrows,
        int64_t g_s1, int64_t g_s2, int64_t g_s3,
        int64_t u_s1, int64_t u_s2, int64_t u_s3,
        float s0, float b0, float s1, float b1,
        float s2, float b2, float s3, float b3,
        bool has_linear_cap) {
    const int i0 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }

    const int64_t n12 = static_cast<int64_t>(ne1) * ne2;
    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / n12;

        const float g = gate[i3 * g_s3 + i2 * g_s2 + i1 * g_s1 + i0];
        const float u = up  [i3 * u_s3 + i2 * u_s2 + i1 * u_s1 + i0];

        const float act = __fadd_rn(__fmul_rn(s1, tanhf(__fadd_rn(__fmul_rn(s0, g), b0))), b1);
        const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
        const float lin = has_linear_cap
            ? __fadd_rn(__fmul_rn(s3, tanhf(__fadd_rn(__fmul_rn(s2, u), b2))), b3)
            : u;

        dst[row * ne0 + i0] = __fmul_rn(__fmul_rn(act, sig), lin);
    }
}

inline cudaError_t launch(const char * flag, const Job & j, cudaStream_t stream) {
    if (enabled(flag) != 1 || !valid(j)) {
        return cudaErrorInvalidValue;
    }

    const float inv_beta       = 1.0f / j.beta;
    const bool  has_linear_cap = (j.linear_beta > 0.0f);
    const float inv_lin_beta   = has_linear_cap ? (1.0f / j.linear_beta) : 0.0f;
    const int64_t nrows        = j.ne1 * j.ne2 * j.ne3;

    if (is_contiguous(j)) {
        const int64_t n_total = j.ne0 * nrows;
        const uintptr_t align_bits =
            reinterpret_cast<uintptr_t>(j.gate) |
            reinterpret_cast<uintptr_t>(j.up) |
            reinterpret_cast<uintptr_t>(j.dst);
        const int64_t work = ((align_bits & 15u) == 0u) ? ((n_total + 3) >> 2) : n_total;
        int64_t blocks = (work + BLOCK_THREADS - 1) / BLOCK_THREADS;
        if (blocks < 1) {
            blocks = 1;
        }
        if (blocks > 65535) {
            blocks = 65535;
        }
        if (has_linear_cap) {
            k31_situ_contig_f32<true><<<static_cast<unsigned>(blocks), BLOCK_THREADS, 0, stream>>>(
                j.gate, j.up, j.dst, n_total, j.beta, inv_beta, j.linear_beta, inv_lin_beta);
        } else {
            k31_situ_contig_f32<false><<<static_cast<unsigned>(blocks), BLOCK_THREADS, 0, stream>>>(
                j.gate, j.up, j.dst, n_total, j.beta, inv_beta, j.linear_beta, inv_lin_beta);
        }
        return cudaGetLastError();
    }

    if (j.ne0 > 0x7fffffffll || j.ne1 > 0x7fffffffll || j.ne2 > 0x7fffffffll) {
        return cudaErrorInvalidValue;
    }
    const unsigned gx = static_cast<unsigned>((j.ne0 + BLOCK_THREADS - 1) / BLOCK_THREADS);
    const unsigned gy = static_cast<unsigned>(nrows < 65535 ? nrows : 65535);
    const dim3 grid(gx, gy, 1);
    k31_situ_strided_f32<<<grid, BLOCK_THREADS, 0, stream>>>(
        j.gate, j.up, j.dst,
        static_cast<int>(j.ne0), static_cast<int>(j.ne1), static_cast<int>(j.ne2), nrows,
        j.g_s1, j.g_s2, j.g_s3, j.u_s1, j.u_s2, j.u_s3,
        inv_beta, 0.0f, j.beta, 0.0f,
        inv_lin_beta, 0.0f, j.linear_beta, 0.0f,
        has_linear_cap);
    return cudaGetLastError();
}

}  // namespace k31_situ
