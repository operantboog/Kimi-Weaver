// Device check for k31_exact_sum.h. Needs one CUDA device and no model files.
//
//   nvcc -O3 -std=c++17 -arch=sm_86 -Icsrc tests/exact-sum-cuda.cu -o /tmp/exact-sum-cuda && /tmp/exact-sum-cuda
//
// Two streams add the same terms into shared cells at the same time, as the hot and cold
// streams do in the backend. The fixed-point cells must equal the host reference in every
// round. The float cells are summed the old way and the program reports how often their
// bits moved between rounds.
#include "k31_exact_sum.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_OK(call)                                                                              \
    do {                                                                                           \
        const cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__));    \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

static constexpr int kCells = 3584;   // one output row
static constexpr int kExperts = 8;    // experts per launch; two launches share the cells
static constexpr int kRounds = 200;

// One block per (expert, 16-row tile), as in strata_multi_expert_imma_kernel.
__global__ void add_rows(const float* __restrict__ terms, int first_expert, int n_exp,
                         float* __restrict__ out, unsigned long long* __restrict__ out_fix) {
    const int expert = blockIdx.y;
    const int cell = blockIdx.x * 16 + threadIdx.x;
    if (expert >= n_exp || threadIdx.x >= 16) return;
    const float s = terms[(size_t)(first_expert + expert) * kCells + cell];
    atomicAdd(&out[cell], s);
    k31_exact_sum::add_term(out_fix, cell, s);
}

int main() {
    std::mt19937_64 rng(20261212);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::uniform_int_distribution<int> exponent(-10, 6);
    const int total_experts = 2 * kExperts;
    std::vector<float> terms((size_t)total_experts * kCells);
    for (float& term : terms) term = std::ldexp(normal(rng), exponent(rng));

    std::vector<long long> expected(kCells, 0);
    for (int e = 0; e < total_experts; ++e) {
        for (int c = 0; c < kCells; ++c) expected[c] += k31_exact_sum::to_fixed(terms[(size_t)e * kCells + c]).fixed;
    }

    const size_t fix_cells = k31_exact_sum::kHeaderCells + kCells;
    float *d_terms, *d_out;
    unsigned long long* d_fix;
    cudaStream_t hot, cold;
    CUDA_OK(cudaMalloc(&d_terms, terms.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out, kCells * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_fix, fix_cells * sizeof(unsigned long long)));
    CUDA_OK(cudaMemcpy(d_terms, terms.data(), terms.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaStreamCreate(&hot));
    CUDA_OK(cudaStreamCreate(&cold));

    std::vector<float> out(kCells), first_out(kCells);
    std::vector<long long> fix(fix_cells);
    int fixed_wrong = 0, float_rounds_changed = 0;
    size_t float_cells_changed = 0;
    for (int round = 0; round < kRounds; ++round) {
        CUDA_OK(cudaMemset(d_out, 0, kCells * sizeof(float)));
        CUDA_OK(cudaMemset(d_fix, 0, fix_cells * sizeof(unsigned long long)));
        // Alternate which stream is enqueued first so the interleaving varies.
        cudaStream_t a = round % 2 ? hot : cold, b = round % 2 ? cold : hot;
        add_rows<<<dim3(kCells / 16, kExperts), 128, 0, a>>>(d_terms, 0, kExperts, d_out, d_fix);
        add_rows<<<dim3(kCells / 16, kExperts), 128, 0, b>>>(d_terms, kExperts, kExperts, d_out, d_fix);
        CUDA_OK(cudaStreamSynchronize(a));
        CUDA_OK(cudaStreamSynchronize(b));
        CUDA_OK(cudaMemcpy(out.data(), d_out, kCells * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(fix.data(), d_fix, fix_cells * sizeof(long long), cudaMemcpyDeviceToHost));

        bool wrong = fix[0] != 0;
        for (int c = 0; c < kCells; ++c) wrong |= fix[k31_exact_sum::kHeaderCells + c] != expected[c];
        fixed_wrong += wrong;
        if (round == 0) {
            first_out = out;
        } else {
            size_t changed = 0;
            for (int c = 0; c < kCells; ++c) changed += std::memcmp(&out[c], &first_out[c], sizeof(float)) != 0;
            float_cells_changed += changed;
            float_rounds_changed += changed != 0;
        }
    }
    std::printf("fixed-point cells: %d of %d rounds differ from the host reference (must be 0)\n", fixed_wrong, kRounds);
    std::printf("float cells: %d of %d later rounds differ from round 0, %zu cell values in all\n",
                float_rounds_changed, kRounds - 1, float_cells_changed);
    return fixed_wrong ? 1 : 0;
}
