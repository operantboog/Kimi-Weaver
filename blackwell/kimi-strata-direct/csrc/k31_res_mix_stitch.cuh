#pragma once

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>

#include "k31_res_mix_fused.cuh"
#include "k31_res_mix_plan.hpp"

// Default-off ggml-cuda stitch for merged Kimi-K3.1 fused cross-layer residual attention
// (k31_res_mix_fused.cuh).
//
// Opt in with literal K31_RES_MIX_FUSED=1. Unset or 0 leaves the inherited graph, pool, and
// generic fusions untouched with zero scratch allocation and zero diagnostic output.
namespace k31_resmix {

// Device-side status check keeps the error dependency inside CUDA graphs.
// A non-finite input or output traps the stream before any consumer reads out.
__global__ void check_result(const uint32_t * error, int width) {
    for (int t = 0; t < width; ++t) {
        if (error[t] != 0u) {
            asm volatile("trap;");
        }
    }
}

inline bool selected() {
    static const int flag = enabled(std::getenv("K31_RES_MIX_FUSED"));
    GGML_ASSERT(flag >= 0);
    return flag == 1;
}

struct Counters {
    std::atomic<uint64_t> passes{0};
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> hits_cached{0};
    std::atomic<uint64_t> hits_uncached{0};
    std::atomic<uint64_t> hits_contig{0};
    std::atomic<uint64_t> hits_split{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> fb_shape{0};
    std::atomic<uint64_t> fb_type{0};
    std::atomic<uint64_t> fb_stride_align{0};
    std::atomic<uint64_t> fb_alias{0};
    std::atomic<uint64_t> fb_intervening{0};
    std::atomic<uint64_t> fb_external_use{0};
    std::atomic<uint64_t> fb_op_param{0};
    std::atomic<uint64_t> fb_probs_output{0};
    std::atomic<uint64_t> fb_other{0};
    std::atomic<bool>     init_logged{false};

    void record_fallback(FallbackReason r) {
        fallbacks.fetch_add(1, std::memory_order_relaxed);
        switch (r) {
            case FallbackReason::shape:
                fb_shape.fetch_add(1, std::memory_order_relaxed);
                break;
            case FallbackReason::type:
                fb_type.fetch_add(1, std::memory_order_relaxed);
                break;
            case FallbackReason::stride_align:
                fb_stride_align.fetch_add(1, std::memory_order_relaxed);
                break;
            case FallbackReason::alias:
                fb_alias.fetch_add(1, std::memory_order_relaxed);
                break;
            case FallbackReason::intervening_overlap:
                fb_intervening.fetch_add(1, std::memory_order_relaxed);
                break;
            case FallbackReason::external_use:
                fb_external_use.fetch_add(1, std::memory_order_relaxed);
                break;
            case FallbackReason::op_param:
                fb_op_param.fetch_add(1, std::memory_order_relaxed);
                break;
            case FallbackReason::probs_output:
                fb_probs_output.fetch_add(1, std::memory_order_relaxed);
                break;
            default:
                fb_other.fetch_add(1, std::memory_order_relaxed);
                break;
        }
    }

    ~Counters() {
        if (init_logged.load(std::memory_order_relaxed)) {
            std::fprintf(stderr,
                "[K31-RES-MIX-FUSED] summary passes=%" PRIu64
                " hits=%" PRIu64 " (cached=%" PRIu64 " uncached=%" PRIu64
                " contig=%" PRIu64 " split=%" PRIu64 ")"
                " fallbacks=%" PRIu64
                " (shape=%" PRIu64 " type=%" PRIu64 " stride_align=%" PRIu64
                " alias=%" PRIu64 " intervening=%" PRIu64 " ext_use=%" PRIu64
                " op_param=%" PRIu64 " probs_out=%" PRIu64 " other=%" PRIu64 ")\n",
                passes.load(std::memory_order_relaxed),
                hits.load(std::memory_order_relaxed),
                hits_cached.load(std::memory_order_relaxed),
                hits_uncached.load(std::memory_order_relaxed),
                hits_contig.load(std::memory_order_relaxed),
                hits_split.load(std::memory_order_relaxed),
                fallbacks.load(std::memory_order_relaxed),
                fb_shape.load(std::memory_order_relaxed),
                fb_type.load(std::memory_order_relaxed),
                fb_stride_align.load(std::memory_order_relaxed),
                fb_alias.load(std::memory_order_relaxed),
                fb_intervening.load(std::memory_order_relaxed),
                fb_external_use.load(std::memory_order_relaxed),
                fb_op_param.load(std::memory_order_relaxed),
                fb_probs_output.load(std::memory_order_relaxed),
                fb_other.load(std::memory_order_relaxed));
        }
    }
};

inline Counters & counters() {
    static Counters c;
    return c;
}

struct Stitch {
    static constexpr int kMaxPending = 32;

    struct Pending {
        int   tail_idx = -1;
        Match match{};
    };

    Pending                        pending[kMaxPending]{};
    int                            n_pending    = 0;
    bool                           enabled_pass = false;

    void begin(int device, int cc, bool fusion_disabled) {
        enabled_pass = false;
        n_pending    = 0;
        if (!selected() || fusion_disabled) {
            return;
        }
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
            return;
        }
        enabled_pass = true;
        Counters & c = counters();
        if (!c.init_logged.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[K31-RES-MIX-FUSED] enabled=1 device=%d cc=%d\n", device, cc);
        }
        c.passes.fetch_add(1, std::memory_order_relaxed);
    }

    bool active() const { return enabled_pass; }

    bool dispatch(ggml_backend_cuda_context & ctx, const Match & m) {
        // Scope transient error_buf strictly to dispatch() so it never crosses op boundaries
        // and stays strictly LIFO under ggml_cuda_pool_vmm alongside outer graph-scoped stitches.
        ggml_cuda_pool_alloc<uint32_t> error_buf(ctx.pool(), kMaxTokens);
        if (!error_buf.get()) {
            return false;
        }
        if (m.is_bf16) {
            PlanBF16 p{};
            if (!build_plan(m, error_buf.get(), p)) {
                return false;
            }
            CUDA_CHECK(launch("1", p, ctx.stream()));
            check_result<<<1, 1, 0, ctx.stream()>>>(error_buf.get(), p.width);
            CUDA_CHECK(cudaGetLastError());
        } else {
            PlanF32 p{};
            if (!build_plan(m, error_buf.get(), p)) {
                return false;
            }
            CUDA_CHECK(launch("1", p, ctx.stream()));
            check_result<<<1, 1, 0, ctx.stream()>>>(error_buf.get(), p.width);
            CUDA_CHECK(cudaGetLastError());
        }

        Counters & c = counters();
        c.hits.fetch_add(1, std::memory_order_relaxed);
        if (m.has_src_norm) {
            c.hits_cached.fetch_add(1, std::memory_order_relaxed);
        } else {
            c.hits_uncached.fetch_add(1, std::memory_order_relaxed);
        }
        if (m.is_split) {
            c.hits_split.fetch_add(1, std::memory_order_relaxed);
        } else {
            c.hits_contig.fetch_add(1, std::memory_order_relaxed);
        }
        return true;
    }

    // Returns >= 0 (nodes_to_skip) if handled, or -1 if not handled.
    int visit(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
        if (!enabled_pass) {
            return -1;
        }
        for (int p = 0; p < n_pending; ++p) {
            if (pending[p].tail_idx == i) {
                const Match m = pending[p].match;
                pending[p] = pending[--n_pending];
                GGML_ASSERT(dispatch(ctx, m));
                return 11;
            }
        }

        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL && node->op != GGML_OP_RMS_NORM) {
            return -1;
        }

        Match m{};
        FallbackReason reason = FallbackReason::not_candidate;
        if (!match_subgraph(cgraph, i, ggml_backend_cuda_buffer_type(ctx.device), m, reason)) {
            if (reason != FallbackReason::not_candidate) {
                counters().record_fallback(reason);
            }
            return -1;
        }

        if (!m.is_split) {
            GGML_ASSERT(dispatch(ctx, m));
            return m.prefix_len + 12 - 1;
        }

        if (n_pending >= kMaxPending) {
            counters().record_fallback(FallbackReason::pending_full);
            return -1;
        }
        pending[n_pending++] = Pending{m.tail_idx, m};
        return m.prefix_len - 1;
    }

    void finish() const {
        GGML_ASSERT(n_pending == 0);
    }
};

} // namespace k31_resmix
