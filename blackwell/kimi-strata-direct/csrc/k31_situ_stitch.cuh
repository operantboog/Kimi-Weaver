#pragma once
#include <cstdlib>
#include "k31_situ_fused.cuh"
#include "k31_situ_plan.hpp"

// Default-off ggml-cuda stitch glue for merged SM86 Kimi K3.1 SiTU kernels.
// Included inside ggml/src/ggml-cuda/fusion.cu right before ggml_cuda_try_fuse_situ.
namespace k31_situ {

inline bool selected() {
    static const int flag = enabled(std::getenv("K31_SITU_FUSED"));
    GGML_ASSERT(flag >= 0);
    return flag == 1;
}

inline cudaError_t launch_plan(const Plan & plan, cudaStream_t stream) {
    if (plan.match.use_kimi_kernel) {
        return launch("1", plan.job, stream);
    }
    const Job & j = plan.job;
    if (!valid(j) || j.ne0 > 0x7fffffffll || j.ne1 > 0x7fffffffll || j.ne2 > 0x7fffffffll) {
        return cudaErrorInvalidValue;
    }
    const int64_t  nrows = j.ne1 * j.ne2 * j.ne3;
    const unsigned gx    = static_cast<unsigned>((j.ne0 + BLOCK_THREADS - 1) / BLOCK_THREADS);
    const unsigned gy    = static_cast<unsigned>(nrows < 65535 ? nrows : 65535);
    const dim3     grid(gx, gy, 1);
    k31_situ_strided_f32<<<grid, BLOCK_THREADS, 0, stream>>>(
        j.gate, j.up, j.dst,
        static_cast<int>(j.ne0), static_cast<int>(j.ne1), static_cast<int>(j.ne2), nrows,
        j.g_s1, j.g_s2, j.g_s3, j.u_s1, j.u_s2, j.u_s3,
        plan.match.s[0], plan.match.b[0], plan.match.s[1], plan.match.b[1],
        plan.match.s[2], plan.match.b[2], plan.match.s[3], plan.match.b[3],
        true);
    return cudaGetLastError();
}

inline int try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (!selected()) {
        return 0;
    }
    Plan plan{};
    if (!collect(plan, cgraph, i, "1")) {
        return 0;
    }
    if (!plan.match.gate->buffer || !plan.match.up->buffer || !plan.match.dst->buffer) {
        return 0;
    }
    const int out = i + plan.match.node_count - 1;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, plan.match.node_count, &out, 1)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(plan.match.gate, plan.match.dst) ||
        ggml_cuda_tensors_overlap(plan.match.up,   plan.match.dst)) {
        return 0;
    }
    CUDA_CHECK(launch_plan(plan, cuda_ctx->stream()));
    return plan.match.node_count - 1;
}

}  // namespace k31_situ
