#pragma once
// Residual mix split over blocks. The single-kernel version runs one block per token, which leaves
// a 188-SM card almost idle. Here one block scores one (token, checkpoint) pair, and one block blends
// 1,024 columns of one token. Every thread visits the same elements in the same order as in
// res_mix_fused_kernel, and partial sums are folded in the same order, so the output is bit-identical.
#include "k31_res_mix_fused.cuh"
#ifndef K31_RMS_MUT
#define K31_RMS_MUT 0
#endif
namespace k31_resmix {
constexpr int kScoreStride = kMaxDepth + 1;

template <typename T, bool HasSrcNorm>
__global__ __launch_bounds__(kBlockThreads, 4)
void res_mix_score_kernel(const __grid_constant__ Plan<T> p, float * scores) {
    const int t = blockIdx.x, k = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n4 = p.cols >> 2;
    const bool is_cur = k == p.depth, norm = HasSrcNorm && !is_cur;
    const T * x_ptr = is_cur ? p.cur + size_t(t) * p.cur_s1
                    : norm   ? p.src_norm + size_t(t) * p.src_norm_s2 + size_t(k) * p.src_norm_s1
                             : p.src + size_t(t) * p.src_s2 + size_t(k) * p.src_s1;
    const float4 * w4 = reinterpret_cast<const float4 *>(p.score_w);
    __shared__ float s_dot[kWarps], s_ssq[kWarps];
    float dot = 0.0f, ssq = 0.0f;
    bool bad = false;
    for (int i4 = tid; i4 < n4; i4 += kBlockThreads) {
        const float4 w = w4[i4], x = device_detail::load4<T>(x_ptr, i4);
        bad |= !device_detail::finite4(w) || !device_detail::finite4(x);
        dot = fmaf(x.x, w.x, dot); dot = fmaf(x.y, w.y, dot); dot = fmaf(x.z, w.z, dot); dot = fmaf(x.w, w.w, dot);
        if (!norm) { ssq = fmaf(x.x, x.x, ssq); ssq = fmaf(x.y, x.y, ssq); ssq = fmaf(x.z, x.z, ssq); ssq = fmaf(x.w, x.w, ssq); }
    }
    dot = device_detail::warp_reduce_sum(dot);
    if (!norm) ssq = device_detail::warp_reduce_sum(ssq);
    if (lane == 0) { s_dot[warp] = dot; s_ssq[warp] = ssq; }
    bad = __syncthreads_or(bad);
    if (tid != 0) return;
    dot = 0.0f; ssq = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps - (K31_RMS_MUT == 1); ++w) { dot += s_dot[w]; ssq += s_ssq[w]; }
    float score = dot;
    if (!norm) {
        const float mean_sq = fmaf(ssq, 1.0f / float(p.cols), K31_RMS_MUT == 2 ? 0.01f : p.eps);
        const float inv_rms = mean_sq > 0.0f ? rsqrtf(mean_sq) : 0.0f;
        score = dot * inv_rms;
        bad |= !isfinite(ssq) || !isfinite(dot) || !isfinite(inv_rms);
    }
    if (k == 0) p.error[t] = 0u;   // runs before every blend block of this call
    scores[t * kScoreStride + k] = bad && K31_RMS_MUT != 3 ? NAN : score;
}

template <typename T>
__global__ __launch_bounds__(kBlockThreads, 4)
void res_mix_blend_kernel(const __grid_constant__ Plan<T> p, const float * scores) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, K = p.depth;
    __shared__ float s_prob[kScoreStride];
    __shared__ uint32_t s_bad;
    if (warp == 0) {
        const float score = lane <= K ? scores[t * kScoreStride + lane] : 0.0f;
        const unsigned any_bad = __any_sync(~0u, !isfinite(score));
        const float max_s = device_detail::warp_reduce_max(lane <= K ? score : -INFINITY);
        const float exp_v = lane <= K ? expf(score - max_s) : 0.0f;
        const float sum_e = device_detail::warp_reduce_sum(exp_v);
        const bool bad_sum = !(sum_e > 0.0f) || !isfinite(sum_e);
        if (lane <= K) s_prob[lane] = bad_sum ? 0.0f : exp_v / sum_e;
        if (lane == 0) s_bad = any_bad || bad_sum;
    }
    __syncthreads();
    if (s_bad) { if (tid == 0) p.error[t] = 1u; return; }
    const int i4 = blockIdx.y * kBlockThreads + tid;
    bool bad = false;
    if (i4 < (p.cols >> 2)) {
        const T * src = p.src + size_t(t) * p.src_s2;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = K31_RMS_MUT == 4 ? 1 : 0; k <= K; ++k) {
            const float pk = s_prob[k];
            const float4 v = device_detail::load4<T>(k < K ? src + size_t(k) * p.src_s1 : p.cur + size_t(t) * p.cur_s1, i4);
            bad |= k < K && !device_detail::finite4(v);
            acc.x = fmaf(pk, v.x, acc.x); acc.y = fmaf(pk, v.y, acc.y); acc.z = fmaf(pk, v.z, acc.z); acc.w = fmaf(pk, v.w, acc.w);
        }
        bad |= !device_detail::store4_checked<T>(p.out + size_t(t) * p.out_s1, i4 ^ (K31_RMS_MUT == 5), acc);
    }
    if (bad) p.error[t] = 1u;
}

// scores: kMaxTokens * kScoreStride floats of device scratch, live until the blend has run.
template <typename T>
inline cudaError_t launch_split(const Plan<T> & p, float * scores, cudaStream_t stream) {
    if (!valid(p) || !scores) return cudaErrorInvalidValue;
    const dim3 score_grid(p.width, p.depth + 1), blend_grid(p.width, ((p.cols >> 2) + kBlockThreads - 1) / kBlockThreads);
    if (p.src_norm) res_mix_score_kernel<T, true><<<score_grid, kBlockThreads, 0, stream>>>(p, scores);
    else            res_mix_score_kernel<T, false><<<score_grid, kBlockThreads, 0, stream>>>(p, scores);
    res_mix_blend_kernel<T><<<blend_grid, kBlockThreads, 0, stream>>>(p, scores);
    return cudaGetLastError();
}
} // namespace k31_resmix
