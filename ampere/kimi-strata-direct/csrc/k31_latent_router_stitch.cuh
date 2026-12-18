#pragma once
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include "k31_latent_router_fused.cuh"
#include "k31_latent_router_plan.hpp"

// Default-off ggml-cuda stitch for merged Kimi-K3.1 fused latent MoE
// down-projection + FP32 router (Post=false) and post-MoE RMSNorm +
// up-projection (Post=true) in k31_latent_router_fused.cuh.
//
// Opt in with literal K31_LATENT_ROUTER_FUSED=1. Unset or 0 keeps the
// inherited graph, pool, and generic fusions untouched with zero scratch
// allocation and zero diagnostic output.
namespace k31_latent {

inline bool selected() {
    static const int flag = enabled(std::getenv("K31_LATENT_ROUTER_FUSED"));
    GGML_ASSERT(flag >= 0);
    return flag == 1;
}

struct DeviceGrids {
    std::once_flag once;
    std::atomic<bool> ok{false};
    Grid grid[2][8]{};
};

inline DeviceGrids & device_grids(int device) {
    static DeviceGrids table[GGML_CUDA_MAX_DEVICES];
    return table[device];
}

// Resolve cooperative launch occupancy once per device strictly outside
// CUDA graph capture. Zero per-step heap allocations.
inline bool prepare(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return false;
    DeviceGrids & dg = device_grids(device);
    std::call_once(dg.once, [&]() {
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess || cur != device) {
            dg.ok.store(false, std::memory_order_release);
            return;
        }
        bool all_ok = true;
        for (int post = 0; post < 2 && all_ok; ++post) {
            for (int w = 1; w <= 8; ++w) {
                if (dg.grid[post][w - 1].prepare(w, post != 0) != cudaSuccess) {
                    all_ok = false;
                    break;
                }
            }
        }
        dg.ok.store(all_ok, std::memory_order_release);
        if (!all_ok) {
            GGML_LOG_WARN(
                "[K31-LATENT-ROUTER-FUSED] cooperative grid prepare failed on device=%d; "
                "falling back to inherited path\n",
                device);
        }
    });
    return dg.ok.load(std::memory_order_acquire);
}

inline bool ready(int device) {
    if (!selected() || device < 0 || device >= GGML_CUDA_MAX_DEVICES) return false;
    return device_grids(device).ok.load(std::memory_order_acquire);
}

struct Stats {
    std::atomic<uint64_t> pre{0}, post{0}, fallback_pack{0};
    ~Stats() {
        std::fprintf(stderr,
            "K31_LATENT_ROUTER_FUSED submissions pre=%llu post=%llu fallback_pack=%llu\n",
            (unsigned long long) pre.load(std::memory_order_relaxed),
            (unsigned long long) post.load(std::memory_order_relaxed),
            (unsigned long long) fallback_pack.load(std::memory_order_relaxed));
    }
};

inline int visit(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    const auto type = ggml_backend_cuda_buffer_type(ctx.device);
    Match m;
    if (!Graph{graph, type, i}.match(m)) return 0;

    static Stats stats;
    const size_t n_blocks = pack_blocks(m.job.width, m.job.post);
    ggml_cuda_pool_alloc<Q8> pack(ctx.pool(), n_blocks);
    if (!m.bind(pack.get())) {
        stats.fallback_pack.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }

    const Grid & g = device_grids(ctx.device).grid[m.job.post ? 1 : 0][m.job.width - 1];
    CUDA_CHECK(g.submit(m.job, ctx.stream()));
    if (m.job.post) {
        stats.post.fetch_add(1, std::memory_order_relaxed);
    } else {
        stats.pre.fetch_add(1, std::memory_order_relaxed);
    }
    return m.skip;
}

} // namespace k31_latent
