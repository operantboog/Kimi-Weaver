#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace k31_mixed_arena {

constexpr int full_width = 12;

inline int reusable_prefix(int layer, int deep_min, int resident, int requested) {
    if (layer < 1 || layer >= std::min(deep_min, 74) || requested > full_width) return 0;
    return (resident == 6 || resident == 8) && requested > resident ? resident : 0;
}

struct CopyRange {
    size_t offset;
    size_t length;
};

inline CopyRange intersect_copy_range(size_t offset, size_t length, size_t first, size_t last) {
    const size_t begin = std::max(offset, first);
    const size_t end = std::min(offset + length, last);
    return {begin, end > begin ? end - begin : 0};
}

struct Seed {
    int expert;
    int stripes;
};

inline bool covers(int resident, int requested) {
    return requested > 0 && requested <= resident;
}

inline int layer_budget(int full_slots, int layer, int rank, int layers) {
    return full_width * (full_slots / layers + ((layer - 1 + rank * 23) % layers < full_slots % layers));
}

struct Demand {
    int full = 0;
    int prefix = 0;
};

// V2 profiles hold per-expert counts, with no expert-by-rank histogram.
// Estimate each expert's requested-byte mix from the active ranks' widths.
inline Demand demand(const int* schedule, int ranks, int prefix, bool exact) {
    Demand result;
    for (int rank = 0; rank < ranks; ++rank) {
        const int stripes = exact ? full_width : schedule[rank];
        result.full += stripes;
        if (covers(prefix, stripes)) result.prefix += stripes;
    }
    return result;
}

// Optimize the whole layer across GPU budgets. For a fixed total number of
// full slots, only the split with the most prefix slots can save more bytes.
// The layer shares a width distribution, so the highest counts fill full
// slots first and then prefix slots.
inline std::vector<std::vector<Seed>> pack(const uint32_t* counts, int experts,
                                           const std::vector<int>& stripe_budgets,
                                           int prefix_width, Demand value) {
    const int ranks = int(stripe_budgets.size());
    int max_full = 0;
    for (int budget : stripe_budgets) max_full += budget / full_width;
    max_full = std::min(max_full, experts);

    std::vector<int> order(experts);
    for (int e = 0; e < experts; ++e) order[e] = e;
    std::sort(order.begin(), order.end(), [counts](int a, int b) {
        return counts[a] == counts[b] ? a < b : counts[a] > counts[b];
    });
    std::vector<uint64_t> sums(order.size() + 1);
    for (size_t i = 0; i < order.size(); ++i) sums[i + 1] = sums[i] + counts[order[i]];

    struct Choice {
        int prefixes = -1;
        int full_on_rank = 0;
    };
    std::vector<std::vector<Choice>> plan(ranks + 1, std::vector<Choice>(max_full + 1));
    plan[0][0].prefixes = 0;
    for (int rank = 0; rank < ranks; ++rank) {
        const int budget = stripe_budgets[rank];
        for (int total = 0; total <= max_full; ++total) {
            if (plan[rank][total].prefixes < 0) continue;
            for (int full = 0; full <= std::min(max_full - total, budget / full_width); ++full) {
                const int prefix = (budget - full * full_width) / prefix_width;
                const int prefixes = plan[rank][total].prefixes + prefix;
                auto& choice = plan[rank + 1][total + full];
                if (prefixes > choice.prefixes) choice = {prefixes, full};
            }
        }
    }

    int best_full = max_full, best_prefix = 0;
    uint64_t best = sums[best_full] * value.full;
    for (int full = max_full; full >= 0 && value.prefix; --full) {
        const int prefix = std::min(experts - full, plan[ranks][full].prefixes);
        const uint64_t saved = sums[full] * value.full + (sums[full + prefix] - sums[full]) * value.prefix;
        if (saved > best) {
            best = saved;
            best_full = full;
            best_prefix = prefix;
        }
    }
    std::vector<std::vector<Seed>> seeds(ranks);
    int remaining_full = best_full, remaining_prefix = best_prefix;
    for (int rank = ranks - 1; rank >= 0; --rank) {
        const int full = plan[rank + 1][remaining_full].full_on_rank;
        const int prefix = std::min(remaining_prefix, (stripe_budgets[rank] - full * full_width) / prefix_width);
        for (int i = 0; i < full; ++i) seeds[rank].push_back({order[--remaining_full], full_width});
        for (int i = 0; i < prefix; ++i) seeds[rank].push_back({order[best_full + --remaining_prefix], prefix_width});
    }
    return seeds;
}

constexpr int max_ranks = 8;

struct StragglerBlock {
    double cpu_ms = 0.0;
    std::array<double, max_ranks> finish_ms{};
    std::array<double, max_ranks> hidden_floor_ms{};
};

struct StragglerDemand {
    size_t block;
    int expert;
    int rank;
    int requested;
    double host_ms_per_stripe;
    double local_ms_per_stripe;
};

inline double staging_ms(const StragglerDemand& demand, int resident) {
    if (covers(resident, demand.requested)) return 0.0;
    return (demand.requested - resident) * demand.host_ms_per_stripe +
        resident * demand.local_ms_per_stripe;
}

// Every graph step joins its ranks and the CPU workers before advancing the layer.
// Hold unmeasured scheduling changes fixed and value only GPU work that shortened
// that join. Stop credit at the observed floor of the overlapped hot work.
inline std::vector<std::vector<Seed>> pack_stragglers(
    int experts, const std::vector<int>& stripe_budgets, bool allow_prefix,
    std::vector<StragglerBlock> blocks, const std::vector<StragglerDemand>& demands) {
    const int ranks = int(stripe_budgets.size());
    std::vector<std::vector<Seed>> result(ranks);
    if (demands.empty() || ranks == 0 || ranks > max_ranks) return result;

    std::vector<std::vector<const StragglerDemand*>> uses(size_t(experts) * ranks);
    for (const auto& demand : demands) {
        uses[size_t(demand.expert) * ranks + demand.rank].push_back(&demand);
    }
    std::vector<int> width(experts);
    std::vector<int> rank(experts, -1);
    std::vector<int> remaining = stripe_budgets;
    for (;;) {
        double best_ratio = 0.0;
        int best_expert = -1, best_rank = -1, best_width = 0;
        for (int e = 0; e < experts; ++e) {
            for (int g = 0; g < ranks; ++g) {
                if (rank[e] >= 0 && rank[e] != g) continue;
                const auto& samples = uses[size_t(e) * ranks + g];
                if (samples.empty()) continue;
                for (const int candidate : {6, 8, full_width}) {
                    const int cost = candidate - width[e];
                    if (cost <= 0 || cost > remaining[g] || (!allow_prefix && candidate != full_width)) continue;
                    double benefit = 0;
                    for (const auto* sample : samples) {
                        const auto& block = blocks[sample->block];
                        const double other_finish = std::max(block.cpu_ms, block.hidden_floor_ms[g]);
                        double critical_without = other_finish;
                        for (int peer = 0; peer < ranks; ++peer) {
                            if (peer != g) critical_without = std::max(critical_without, block.finish_ms[peer]);
                        }
                        const double removed = staging_ms(*sample, width[e]) - staging_ms(*sample, candidate);
                        const double candidate_finish = std::max(critical_without, block.finish_ms[g] - removed);
                        benefit += std::max(critical_without, block.finish_ms[g]) - candidate_finish;
                    }
                    // Stripe size is constant, so ms/stripe ranks candidates as ms/byte does.
                    const double ratio = benefit / cost;
                    if (ratio > best_ratio) {
                        best_ratio = ratio;
                        best_expert = e;
                        best_rank = g;
                        best_width = candidate;
                    }
                }
            }
        }
        if (best_expert < 0) break;
        for (const auto* sample : uses[size_t(best_expert) * ranks + best_rank]) {
            auto& block = blocks[sample->block];
            const double removed = staging_ms(*sample, width[best_expert]) - staging_ms(*sample, best_width);
            block.finish_ms[best_rank] = std::max(block.hidden_floor_ms[best_rank],
                                                 block.finish_ms[best_rank] - removed);
        }
        remaining[best_rank] -= best_width - width[best_expert];
        width[best_expert] = best_width;
        rank[best_expert] = best_rank;
    }
    for (int e = 0; e < experts; ++e) {
        if (rank[e] >= 0) result[rank[e]].push_back({e, width[e]});
    }
    return result;
}

struct Layout {
    std::vector<uint64_t> offsets;
    size_t hot_bytes = 0;
    size_t arena_bytes = 0;
};

// Keep physical tiers contiguous while retaining existing logical per-layer slot ranges.
inline Layout layout(const std::vector<int>& widths, size_t stripe_bytes, int staging_slots) {
    Layout result;
    result.offsets.resize(widths.size() + staging_slots);
    for (bool full : {true, false}) {
        for (size_t slot = 0; slot < widths.size(); ++slot) {
            if ((widths[slot] == full_width) != full) continue;
            result.offsets[slot] = result.hot_bytes;
            result.hot_bytes += widths[slot] * stripe_bytes;
        }
    }
    result.arena_bytes = result.hot_bytes;
    for (size_t slot = widths.size(); slot < result.offsets.size(); ++slot) {
        result.offsets[slot] = result.arena_bytes;
        result.arena_bytes += full_width * stripe_bytes;
    }
    return result;
}

}  // namespace k31_mixed_arena
