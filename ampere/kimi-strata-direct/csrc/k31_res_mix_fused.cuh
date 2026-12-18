#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "k31_res_mix_cpu.hpp"

// Standalone SM86 single-kernel fused Kimi-K3.1 cross-layer residual attention
// (llama_model_kimi_k31::graph::res_mix).
//
// Collapses all 11 unfused GGML kernels per res_mix call (2,046 -> 186 launches/pass
// across 186 calls on Kimi-K3.1-Pro, saving 1,860 launches/pass) into one CTA-per-token
// launch with zero dynamic shared memory, zero global scratch, and full CUDA Graph
// capture compatibility.
//
// Kernel entries (all SM86, 0 B stack frame, 0 spill stores, 0 spill loads):
//   - res_mix_fused_kernel<float,    false> : FP32 raw checkpoint stack (computes RMSNorm)
//   - res_mix_fused_kernel<float,    true>  : FP32 with cached pre-normalized checkpoint stack
//   - res_mix_fused_kernel<uint16_t, false> : BF16 raw checkpoint stack (FP32 score_w/accum)
//   - res_mix_fused_kernel<uint16_t, true>  : BF16 with cached pre-normalized checkpoint stack
namespace k31_resmix {

namespace device_detail {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ bool finite4(const float4 v) {
    return isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
}

template <typename T>
__device__ __forceinline__ float4 load4(const T * ptr, int i4);

template <>
__device__ __forceinline__ float4 load4<float>(const float * ptr, int i4) {
    return reinterpret_cast<const float4 *>(ptr)[i4];
}

template <>
__device__ __forceinline__ float4 load4<uint16_t>(const uint16_t * ptr, int i4) {
    const uint2 raw = reinterpret_cast<const uint2 *>(ptr)[i4];
    __nv_bfloat162 lo_bf, hi_bf;
    memcpy(&lo_bf, &raw.x, sizeof(lo_bf));
    memcpy(&hi_bf, &raw.y, sizeof(hi_bf));
    const float2 lo = __bfloat1622float2(lo_bf);
    const float2 hi = __bfloat1622float2(hi_bf);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <typename T>
__device__ __forceinline__ bool store4_checked(T * ptr, int i4, const float4 v);

template <>
__device__ __forceinline__ bool store4_checked<float>(float * ptr, int i4, const float4 v) {
    if (!finite4(v)) {
        return false;
    }
    reinterpret_cast<float4 *>(ptr)[i4] = v;
    return true;
}

template <>
__device__ __forceinline__ bool store4_checked<uint16_t>(uint16_t * ptr, int i4, const float4 v) {
    if (!finite4(v)) {
        return false;
    }
    const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 raw;
    memcpy(&raw.x, &lo, sizeof(raw.x));
    memcpy(&raw.y, &hi, sizeof(raw.y));
    const uint32_t b0 = raw.x & 0x7fffu;
    const uint32_t b1 = (raw.x >> 16) & 0x7fffu;
    const uint32_t b2 = raw.y & 0x7fffu;
    const uint32_t b3 = (raw.y >> 16) & 0x7fffu;
    if (b0 >= 0x7f80u || b1 >= 0x7f80u || b2 >= 0x7f80u || b3 >= 0x7f80u) {
        return false;
    }
    reinterpret_cast<uint2 *>(ptr)[i4] = raw;
    return true;
}

} // namespace device_detail

template <typename T, bool HasSrcNorm>
__global__ __launch_bounds__(kBlockThreads, 6)
void res_mix_fused_kernel(const __grid_constant__ Plan<T> p) {
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (t >= p.width) {
        return;
    }

    const int n4 = p.cols >> 2;
    const int K  = p.depth;
    const float inv_d = 1.0f / static_cast<float>(p.cols);

    const T * src_tok      = p.src + static_cast<size_t>(t) * p.src_s2;
    const T * src_norm_tok = HasSrcNorm
        ? (p.src_norm + static_cast<size_t>(t) * p.src_norm_s2)
        : nullptr;
    const T * cur_tok      = p.cur + static_cast<size_t>(t) * p.cur_s1;
    T *       out_tok      = p.out + static_cast<size_t>(t) * p.out_s1;
    const float4 * w4      = reinterpret_cast<const float4 *>(p.score_w);

    __shared__ float    s_dot[kMaxDepth + 1][kWarps];
    __shared__ float    s_ssq[HasSrcNorm ? 1 : (kMaxDepth + 1)][kWarps];
    __shared__ float    s_prob[kMaxDepth + 1];
    __shared__ uint32_t s_soft_bad;

    uint32_t local_bad = 0u;

    // Pass 1a: score checkpoints k = 0 .. K-1 sequentially so score_w stays L1-resident
    // and only scalar accumulators live in registers (0 stack / 0 spills).
    for (int k = 0; k < K; ++k) {
        const T * ckpt_ptr = HasSrcNorm
            ? (src_norm_tok + static_cast<size_t>(k) * p.src_norm_s1)
            : (src_tok + static_cast<size_t>(k) * p.src_s1);
        float dot = 0.0f;
        float ssq = 0.0f;
        for (int i4 = tid; i4 < n4; i4 += kBlockThreads) {
            const float4 w = w4[i4];
            const float4 x = device_detail::load4<T>(ckpt_ptr, i4);
            if (!device_detail::finite4(w) || !device_detail::finite4(x)) {
                local_bad = 1u;
            }
            dot = fmaf(x.x, w.x, dot);
            dot = fmaf(x.y, w.y, dot);
            dot = fmaf(x.z, w.z, dot);
            dot = fmaf(x.w, w.w, dot);
            if constexpr (!HasSrcNorm) {
                ssq = fmaf(x.x, x.x, ssq);
                ssq = fmaf(x.y, x.y, ssq);
                ssq = fmaf(x.z, x.z, ssq);
                ssq = fmaf(x.w, x.w, ssq);
            }
        }
        dot = device_detail::warp_reduce_sum(dot);
        if (lane == 0) {
            s_dot[k][warp] = dot;
        }
        if constexpr (!HasSrcNorm) {
            ssq = device_detail::warp_reduce_sum(ssq);
            if (lane == 0) {
                s_ssq[k][warp] = ssq;
            }
        }
    }

    // Pass 1b: score current residual stream (slot K).
    {
        float dot = 0.0f;
        float ssq = 0.0f;
        for (int i4 = tid; i4 < n4; i4 += kBlockThreads) {
            const float4 w = w4[i4];
            const float4 x = device_detail::load4<T>(cur_tok, i4);
            if (!device_detail::finite4(w) || !device_detail::finite4(x)) {
                local_bad = 1u;
            }
            dot = fmaf(x.x, w.x, dot);
            dot = fmaf(x.y, w.y, dot);
            dot = fmaf(x.z, w.z, dot);
            dot = fmaf(x.w, w.w, dot);
            ssq = fmaf(x.x, x.x, ssq);
            ssq = fmaf(x.y, x.y, ssq);
            ssq = fmaf(x.z, x.z, ssq);
            ssq = fmaf(x.w, x.w, ssq);
        }
        dot = device_detail::warp_reduce_sum(dot);
        ssq = device_detail::warp_reduce_sum(ssq);
        if (lane == 0) {
            s_dot[K][warp] = dot;
            s_ssq[HasSrcNorm ? 0 : K][warp] = ssq;
        }
    }

    // Publish partial reductions and abort before writing out if any input was non-finite.
    if (__syncthreads_or(local_bad != 0u)) {
        if (tid == 0) {
            p.error[t] = 1u;
        }
        return;
    }

    // Warp 0 reduces all K + 1 slots in parallel (K + 1 <= 17 < 32) and computes softmax.
    if (warp == 0) {
        float score = 0.0f;
        bool lane_bad = false;
        if (lane <= K) {
            float dot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                dot += s_dot[lane][w];
            }
            if (!HasSrcNorm || lane == K) {
                const int ssq_row = HasSrcNorm ? 0 : lane;
                float ssq = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    ssq += s_ssq[ssq_row][w];
                }
                const float mean_sq = fmaf(ssq, inv_d, p.eps);
                const float inv_rms = (mean_sq > 0.0f) ? rsqrtf(mean_sq) : 0.0f;
                score = dot * inv_rms;
                lane_bad = !isfinite(ssq) || !isfinite(dot) || !isfinite(inv_rms) || !isfinite(score);
            } else {
                score = dot;
                lane_bad = !isfinite(score);
            }
        }

        const unsigned any_score_bad = __any_sync(0xffffffffu, lane_bad);
        const float max_s = device_detail::warp_reduce_max(lane <= K ? score : -INFINITY);
        const float exp_v = (lane <= K) ? expf(score - max_s) : 0.0f;
        const float sum_e = device_detail::warp_reduce_sum(exp_v);
        const bool bad_sum = !(sum_e > 0.0f) || !isfinite(sum_e);

        if (lane <= K) {
            s_prob[lane] = bad_sum ? 0.0f : (exp_v / sum_e);
        }
        if (lane == 0) {
            s_soft_bad = (any_score_bad || bad_sum) ? 1u : 0u;
        }
    }

    __syncthreads();

    if (s_soft_bad != 0u) {
        if (tid == 0) {
            p.error[t] = 1u;
        }
        return;
    }

    // Pass 2: weighted sum over RAW unnormalized checkpoint stack + RAW cur.
    uint32_t out_bad = 0u;
    const float p_cur = s_prob[K];
    for (int i4 = tid; i4 < n4; i4 += kBlockThreads) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < K; ++k) {
            const float pk = s_prob[k];
            const float4 v = device_detail::load4<T>(src_tok + static_cast<size_t>(k) * p.src_s1, i4);
            if (!device_detail::finite4(v)) {
                out_bad = 1u;
            }
            acc.x = fmaf(pk, v.x, acc.x);
            acc.y = fmaf(pk, v.y, acc.y);
            acc.z = fmaf(pk, v.z, acc.z);
            acc.w = fmaf(pk, v.w, acc.w);
        }
        const float4 vc = device_detail::load4<T>(cur_tok, i4);
        acc.x = fmaf(p_cur, vc.x, acc.x);
        acc.y = fmaf(p_cur, vc.y, acc.y);
        acc.z = fmaf(p_cur, vc.z, acc.z);
        acc.w = fmaf(p_cur, vc.w, acc.w);
        if (!device_detail::store4_checked<T>(out_tok, i4, acc)) {
            out_bad = 1u;
        }
    }

    const int any_out_bad = __syncthreads_or(out_bad != 0u);
    if (tid == 0) {
        p.error[t] = any_out_bad ? 1u : 0u;
    }
}

template <typename T>
inline cudaError_t launch(const char * flag, const Plan<T> & p, cudaStream_t stream) {
    if (enabled(flag) != 1 || !valid(p)) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(static_cast<unsigned>(p.width), 1u, 1u);
    const dim3 block(static_cast<unsigned>(kBlockThreads), 1u, 1u);
    if (p.src_norm != nullptr) {
        res_mix_fused_kernel<T, true><<<grid, block, 0, stream>>>(p);
    } else {
        res_mix_fused_kernel<T, false><<<grid, block, 0, stream>>>(p);
    }
    return cudaGetLastError();
}

} // namespace k31_resmix
