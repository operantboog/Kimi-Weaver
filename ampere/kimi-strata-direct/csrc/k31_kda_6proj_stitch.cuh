#pragma once
#include "k31_kda_6proj_q4k.cuh"
#include "k31_kda_6proj_plan.hpp"

namespace k31_kda6 {
// Device-side check keeps the dependency inside CUDA graphs. A poisoned
// launch must fail the stream before any consumer can see partial output.
__global__ void check_result(const unsigned *error) {
    if (*error) asm volatile("trap;");
}

struct Grid {
    const void *entry[4] = { (const void *)fused<1>, (const void *)fused<3>,
                             (const void *)fused<5>, (const void *)fused<7> };
    int blocks_per_grid[4]{};

    void prepare() {
        int device, coop, sms;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device));
        GGML_ASSERT(coop);
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        for (int i = 0; i < 4; ++i) {
            int resident;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, entry[i], threads, 0));
            GGML_ASSERT(resident > 0 && sms > 0);
            blocks_per_grid[i] = sms * resident;
        }
    }

    void submit(Job &j, cudaStream_t stream) const {
        const int i = (j.width - 1) / 2;
        void *args[] = {&j};
        CUDA_CHECK(cudaLaunchCooperativeKernel(entry[i], blocks_per_grid[i], threads, args, 0, stream));
        check_result<<<1, 1, 0, stream>>>(j.error);
        CUDA_CHECK(cudaGetLastError());
    }
};

inline bool selected() {
    static const int flag = enabled(std::getenv("K31_KDA_6PROJ_FUSED"));
    GGML_ASSERT(flag >= 0);
    return flag == 1;
}

struct Stitch {
    Plan plan;
    ggml_cuda_pool_alloc<unsigned char> storage;
    Grid grid;

    void reserve(ggml_backend_cuda_context &ctx, const ggml_cgraph *graph) {
        if (storage.get() || !graph) return;
        const auto device = ggml_backend_cuda_buffer_type(ctx.device);
        Plan match;
        for (int i = 0; i < graph->n_nodes; ++i) {
            if (graph->nodes[i]->op == GGML_OP_MUL_MAT && collect(match, graph, i, device)) {
                storage.alloc(ctx.pool(), workspace);
                return;
            }
        }
    }

    bool visit(ggml_backend_cuda_context &ctx, ggml_cgraph *graph, int i) {
        if (plan.pending()) {
            const int n = plan.next;
            GGML_ASSERT(i <= plan.index[n]);
            if (i != plan.index[n]) return false;
            const Matrix &m = plan.job.view[plan.site[n]];
            CUDA_CHECK(cudaMemcpyAsync(graph->nodes[i]->data, m.y, m.output_bytes,
                                       cudaMemcpyDeviceToDevice, ctx.stream()));
            ++plan.next;
            return true;
        }
        if (!storage.get()) return false;
        if (graph->nodes[i]->op != GGML_OP_MUL_MAT ||
            !collect(plan, graph, i, ggml_backend_cuda_buffer_type(ctx.device))) return false;
        GGML_ASSERT(plan.bind(storage.get()));
        grid.submit(plan.job, ctx.stream());
        return true;
    }
};
} // namespace k31_kda6
