#include "k31_mixed_arena.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <set>

int main() {
    constexpr std::array<int, 4> full_slots{866, 1334, 1297, 623};
    uint32_t counts[616];
    for (unsigned e = 0; e < 616; ++e) counts[e] = 17 * (616 - e) + (e % 7);
    size_t slots = 0;
    for (int layer = 1; layer <= 92; ++layer) {
        std::vector<int> stripe_budget;
        for (int rank = 0; rank < 4; ++rank) {
            stripe_budget.push_back(k31_mixed_arena::layer_budget(full_slots[rank], layer, rank, 92));
        }
        const auto seeds = k31_mixed_arena::pack(counts, 616, stripe_budget, 8, {192, 0});
        std::set<int> seen;
        for (int rank = 0; rank < 4; ++rank) {
            size_t rank_stripes = 0;
            for (const auto& seed : seeds[rank]) {
                assert(seed.stripes == 12 && seen.insert(seed.expert).second);
                rank_stripes += seed.stripes;
            }
            assert(rank_stripes == size_t(stripe_budget[rank]));
            slots += seeds[rank].size();
        }
    }
    assert(slots == 4120);
    std::puts("Compact planning preserves every original per-rank byte budget with 4,120 unique per-layer seed placements.");
}
