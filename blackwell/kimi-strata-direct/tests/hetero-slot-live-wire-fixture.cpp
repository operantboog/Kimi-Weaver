// check.py extracts the backend's host code into temporary includes. No CUDA runtime.
#include "k31_hetero_slot_override.hpp"
#include "k31_mixed_arena.h"
#include "constants.inc"
#include <cassert>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <string>
#include <utility>

namespace arena = k31_mixed_arena;
struct Rank {
    int dev_id = 0, n_cache_slots = 0;
    int layer_beg[K31_MAX_LAYERS]{}, layer_end[K31_MAX_LAYERS]{};
    std::vector<int> slot_widths, slot_seeds, slot_il, slot_exp;
    std::vector<uint64_t> slot_byte_offsets;
    size_t d_slot_byte_offsets = 0, d_arena = 0;
};

// Account for device allocations without reserving storage. The first reading includes the tail.
static int device;
static size_t available[4], queries[4];
static bool lose_floor;
#define K31_CUDA_CHECK(call) call
#define GGML_ASSERT(expr) assert(expr)
static void cudaSetDevice(int g) { device = g; }
static void cudaMemGetInfo(size_t* free_b, size_t* total) {
    *total = size_t(24) << 30;
    *free_b = available[device];
    if (++queries[device] == 2 && lose_floor && device == 3) *free_b = (512ULL << 20) - 1;
}
static void cudaMalloc(size_t* handle, size_t bytes) {
    assert(available[device] >= bytes);
    available[device] -= bytes;
    *handle = bytes;
}
constexpr int cudaMemcpyHostToDevice = 1;
static void cudaMemcpy(size_t handle, const void*, size_t bytes, int) { assert(handle == bytes); }
static int env_int(const char* key, int def, int lo, int hi) {
    const char* s = std::getenv(key);
    return s ? std::clamp(std::atoi(s), lo, hi) : def;
}

struct StragglerLayer {
    std::vector<arena::StragglerBlock> blocks;
    std::vector<arena::StragglerDemand> demands;
};
static std::vector<StragglerLayer> load_straggler_training() {
    std::vector<StragglerLayer> result(K31_MOE_LAYERS + 1);
    for (auto& layer : result) {
        // Disjoint experts and independent blocks, enough full-width demand to saturate all ranks.
        for (int g = 0; g < 4; ++g) {
            arena::StragglerBlock block;
            block.finish_ms[g] = 1000;
            layer.blocks.push_back(block);
            for (int i = 0; i < 20; ++i) layer.demands.push_back({size_t(g), g * 20 + i, g, 12, 1, 0});
        }
    }
    return result;
}

int main(int argc, char** argv) {
    static_assert(K31_STAGING_SLOTS == 32 && K31_EXP_BYTES == 8515584 && K31_MOE_LAYERS == 92);
    assert(argc == 6);
    const std::string mode = argv[1];
    int n_gpus_ = mode == "cpu" ? 0 : 4;
    const bool mixed_arena_ = mode != "uniform", fixed_arena_bytes_ = mode == "fixed";
    const bool straggler_pack_ = mode == "straggler", force_exact_decode_ = mode != "prefix";
    const bool matry_draft_only_ = false;
    const int matry_deep_min_il_ = 74, decode_top_k_ = 2, tier_b_stripes_ = 6;
    const int matry_sched_[] = {6, 6}, matry_deep_sched_[] = {12, 12};
    auto direct_full_seed_plan = [] { return false; };
    static uint32_t raw_decode_counts_[K31_MAX_LAYERS][616];
    for (auto& row : raw_decode_counts_) std::fill_n(row, 616, 1u);
    lose_floor = mode == "floor";
    std::vector<Rank> gpus_(n_gpus_);
    for (int g = 0; g < n_gpus_; ++g)
        available[g] = std::stoull(argv[2 + g]) + K31_STAGING_SLOTS * K31_EXP_BYTES;

#include "wire.inc"

    // Compare the complete off-path layout against the unmodified backend, including seed order.
    if (std::getenv("FIXTURE_DUMP")) {
        for (const auto& ctx : gpus_) {
            for (int il = 1; il <= K31_MOE_LAYERS; ++il)
                std::cout << ctx.layer_beg[il] << ' ' << ctx.layer_end[il] << '\n';
            for (int x : ctx.slot_seeds) std::cout << x << ' ';
            for (int x : ctx.slot_widths) std::cout << x << ' ';
            for (auto x : ctx.slot_byte_offsets) std::cout << x << ' ';
            std::cout << ctx.n_cache_slots << ' ' << ctx.d_arena << ' ' << queries[ctx.dev_id] << '\n';
        }
        return 0;
    }

    // Validate every logical slot, plus the byte ranges after physical tier reordering.
    for (int g = 0; g < n_gpus_; ++g) {
        const auto& ctx = gpus_[g];
        const bool off = k31_hetero_slot_override::is_off(std::getenv(k31_hetero_slot_override::kEnvName));
        assert(queries[g] == (off ? 1u : 2u));
        int cursor = 0;
        std::cout << full_slots_by_rank[g];
        for (int il = 1; il <= K31_MOE_LAYERS; ++il) {
            const int beg = ctx.layer_beg[il], end = ctx.layer_end[il];
            assert(beg == cursor && beg <= end && end <= ctx.n_cache_slots);
            const int stripes = std::accumulate(ctx.slot_widths.begin() + beg, ctx.slot_widths.begin() + end, 0);
            assert(stripes % 12 == 0);
            std::cout << ' ' << stripes / 12;
            cursor = end;
        }
        std::cout << '\n';
        assert(cursor == ctx.n_cache_slots && size_t(cursor) == ctx.slot_widths.size());
        assert(ctx.slot_byte_offsets.size() == size_t(cursor + K31_STAGING_SLOTS));
        std::vector<std::pair<size_t, size_t>> spans;
        for (size_t i = 0; i < ctx.slot_byte_offsets.size(); ++i) {
            const int width = i < size_t(cursor) ? ctx.slot_widths[i] : 12;
            assert(width == 6 || width == 12);
            spans.emplace_back(ctx.slot_byte_offsets[i], width * K31_STRIPE_BYTES);
        }
        std::sort(spans.begin(), spans.end());
        size_t next = 0;
        for (const auto& span : spans) {
            assert(span.first == next);
            next += span.second;
        }
        assert(next == ctx.d_arena && next == (full_slots_by_rank[g] + K31_STAGING_SLOTS) * K31_EXP_BYTES);
    }
}
