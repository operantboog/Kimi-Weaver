#pragma once
#include <atomic>
#include <cstdio>
#include "k31_dsa_qkv_plan.hpp"
#include "k31_dsa_qkv_fused.cuh"

namespace k31_dsa {
inline bool selected() {
    static const int flag = k31_kda6::enabled(std::getenv("K31_DSA_QKV_FUSED"));
    GGML_ASSERT(flag >= 0);
    return flag == 1;
}

struct Stitch;
inline thread_local Stitch *current = nullptr;

// Reserve before capture and before nested KDA and residual pool allocations.
// Scope follows the synchronous host evaluator, never a replay or CUDA callback.
struct Stitch {
    Stitch *previous = current;
    ggml_cuda_pool_alloc<unsigned char> storage;
    Plan plan;
    const Grid *grid = nullptr;

    Stitch(ggml_backend_cuda_context &ctx, const ggml_cgraph *g, bool submit) {
        current = nullptr;
        if (!submit || !selected() || ggml_cuda_fusion_disabled() ||
            ggml_cuda_kda_6proj_probe_config().enabled || !ctx.stream_context().concurrent_events.empty() ||
            ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_AMPERE_GA10X) return;
        auto device = ggml_backend_cuda_buffer_type(ctx.device);
        Plan match;
        for (int i = 0; i < g->n_nodes; ++i) {
            if (g->nodes[i]->op != GGML_OP_MUL_MAT || !collect(match,g,i,device)) continue;
            static thread_local Grid grids[GGML_CUDA_MAX_DEVICES];
            static thread_local bool ready[GGML_CUDA_MAX_DEVICES]{};
            Grid &candidate = grids[ctx.device];
            if (!ready[ctx.device] && candidate.prepare() != cudaSuccess) return;
            ready[ctx.device] = true;
            grid = &candidate;
            storage.alloc(ctx.pool(),workspace);
            current = this;
            return;
        }
    }
    ~Stitch() {
        GGML_ASSERT(!plan.pending());
        current = previous;
    }

    bool visit(ggml_backend_cuda_context &ctx, const ggml_cgraph *g, int i) {
        if (plan.pending()) {
            GGML_ASSERT(i <= plan.index[plan.next]);
            if (i != plan.index[plan.next]) {
                // No generic fusion may skip a deferred projection.
                const bool ok = ggml_cuda_compute_forward(ctx,g->nodes[i]);
                GGML_ASSERT(ok);
            } else {
                int s = order[plan.next];
                CUDA_CHECK(cudaMemcpyAsync(g->nodes[i]->data,plan.job.out[s],plan.job.output_bytes[s],
                                           cudaMemcpyDeviceToDevice,ctx.stream()));
                ++plan.next;
            }
            return true;
        }
        Plan p;
        if (g->nodes[i]->op != GGML_OP_MUL_MAT ||
            !collect(p,g,i,ggml_backend_cuda_buffer_type(ctx.device)) || !p.bind(storage.get())) return false;
        CUDA_CHECK(grid->submit(p.job,ctx.stream()));
        struct Submissions {
            std::atomic<unsigned long long> count{0};
            ~Submissions() {
                std::fprintf(stderr,"K31_DSA_QKV_FUSED submissions=%llu\n",count.load());
            }
        };
        static Submissions stats;
        stats.count.fetch_add(1,std::memory_order_relaxed);
        plan = p;
        return true;
    }
};
} // namespace k31_dsa
