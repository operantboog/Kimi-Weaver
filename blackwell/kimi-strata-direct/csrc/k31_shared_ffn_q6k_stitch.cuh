#pragma once
#include <atomic>
#include <cstdio>
#include "k31_shared_ffn_q6k_plan.hpp"
#include "k31_shared_ffn_q6k_fused.cuh"

namespace k31_shexp {
inline bool selected() {
    static const int flag = k31_kda6::enabled(std::getenv("K31_SHARED_FFN_Q6K_FUSED"));
    GGML_ASSERT(flag >= 0);
    return flag == 1;
}

struct Cache {
    Grid grid;
    bool ready = false;
};
inline Cache &cache(int device) {
    static thread_local Cache slots[GGML_CUDA_MAX_DEVICES];
    return slots[device];
}

inline void prepare(int device) {
    if (!selected() || ggml_cuda_fusion_disabled() || ggml_cuda_kda_6proj_probe_config().enabled ||
        ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_AMPERE_GA10X) return;
    auto &slot = cache(device);
    if (!slot.ready) slot.ready = slot.grid.prepare() == cudaSuccess;
}

inline bool visit(ggml_backend_cuda_context &ctx, const ggml_cgraph *g, int start) {
    if (!selected() || !cache(ctx.device).ready || ggml_cuda_fusion_disabled() ||
        ggml_cuda_kda_6proj_probe_config().enabled) return false;
    Job j{};
    if (!match(j,g,start,ggml_backend_cuda_buffer_type(ctx.device))) return false;
    ggml_cuda_pool_alloc<Q8> pack(ctx.pool(),j.pack_bytes/sizeof(Q8));
    j.pack = pack.get();
    if (!valid(j)) return false;
    CUDA_CHECK(cache(ctx.device).grid.submit(j,ctx.stream()));
    struct Counts {
        std::atomic<unsigned long long> hits{0};
        ~Counts() { std::fprintf(stderr,"K31_SHARED_FFN_Q6K_FUSED submissions=%llu\\n",hits.load()); }
    };
    static Counts stats;
    stats.hits.fetch_add(1,std::memory_order_relaxed);
    return true;
}
} // namespace k31_shexp
