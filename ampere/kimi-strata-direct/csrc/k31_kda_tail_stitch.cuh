#pragma once
#include "k31_kda_tail_fused.cuh"
#include "k31_kda_tail_plan.hpp"

namespace k31_tail {
inline bool selected() {
    static const int flag = enabled(std::getenv("K31_KDA_TAIL_FUSED"));
    GGML_ASSERT(flag >= 0);
    return flag == 1;
}

struct Stats {
    // alias counts matches the overlap fence reduced or dropped.
    std::atomic<uint64_t> decay{0}, beta{0}, l2{0}, tail{0}, staged_g{0}, alias{0};
    ~Stats() {
        std::fprintf(stderr, "K31_KDA_TAIL_FUSED submissions decay=%llu beta=%llu l2=%llu tail=%llu staged_g=%llu alias=%llu\n",
            (unsigned long long)decay.load(), (unsigned long long)beta.load(),
            (unsigned long long)l2.load(), (unsigned long long)tail.load(), (unsigned long long)staged_g.load(),
            (unsigned long long)alias.load());
    }
};

// Constructed on the first fusion or fence fallback, so the exit line
// appears only when the stitch saw a candidate.
inline Stats &stats() {
    static Stats s;
    return s;
}

inline int visit(ggml_backend_cuda_context &ctx, ggml_cgraph *graph, int i,
                 k31_kda6::Stitch *six, bool &protect) {
    auto *plan = six ? &six->plan : nullptr;
    const auto type = ggml_backend_cuda_buffer_type(ctx.device);
    Match m;
    // Keep a W=1 generic matmul+bias fusion from consuming the ADD.
    if (graph->nodes[i]->op == GGML_OP_MUL_MAT && i+1 < graph->n_nodes &&
        graph->nodes[i+1]->op == GGML_OP_ADD && graph->nodes[i+1]->src[0] == graph->nodes[i] &&
        Graph{graph,type,plan,i+1}.match(m)) {
        protect = true;
        return 0;
    }
    m = Match{};
    const bool matched = Graph{graph,type,plan,i}.match(m);
    if (m.alias) ++stats().alias;
    if (!matched) return 0;
    auto &stats = k31_tail::stats();
    if (m.project) {
        const bool ok = ggml_cuda_compute_forward(ctx,m.project);
        GGML_ASSERT(ok);
        CUDA_CHECK(cudaGetLastError());
    }
    if (m.decay_job.width) {
        CUDA_CHECK(launch(m.decay_job,ctx.stream()));
        ++stats.decay;
        if (m.consume) ++stats.beta;
    } else {
        CUDA_CHECK(launch(m.norm_job,ctx.stream()));
        if (m.norm_job.gate) ++stats.tail;
        else ++stats.l2;
        if (m.consume) ++stats.staged_g;
    }
    // A matched private projection was consumed directly on its owner
    // stream. Its original graph slot and only consumer are both skipped.
    if (m.consume) ++plan->next;
    return m.skip;
}
} // namespace k31_tail
