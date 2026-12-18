#include "k31_strata_fable.hpp"
#include "strata-cost-draft.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <thread>

static void test_drafting() {
    ergo_draft_governor gov;
    gov.explore_every = 0;
    const std::array<float, 6> high{.99f,.99f,.99f,.99f,.99f,.99f};
    const std::array<float, 6> low{.01f,.01f,.01f,.01f,.01f,.01f};
    float invalid[] = {.8f, std::numeric_limits<float>::infinity()};

    assert(strata_cost_draft(gov, invalid, 2, 0) == -1);
    assert(strata_cost_draft(gov, high.data(), 0, 0) == -1);
    assert(strata_cost_draft(gov, high.data(), 2, 3) == -1);
    assert(strata_cost_draft(gov, high.data(), 6, 2) == 6);
    gov.commit_draft(4);
    gov.observe(3);
    assert(gov.n_observed == 1);
    assert(strata_cost_draft(gov, low.data(), 6, 0) == 0);
    assert(strata_cost_draft(gov, low.data(), 6, 2) == 2);
    assert(strata_cost_draft(gov, low.data(), 6, 3) == 4);

    gov = {};
    gov.explore_every = 2;
    assert(strata_cost_draft(gov, low.data(), 6, 2) == 2);
    assert(strata_cost_draft(gov, low.data(), 6, 2) == 4);
    assert(gov.k_last == 4);

    gov = {};
    gov.rho_config = 3.f;
    int64_t now = 0;
    gov.tick(now);
    for (int i = 0; i < 120; ++i) {
        const auto k = 2 + 2 * (i % 3);
        gov.k_last = k;
        now += (120 + 10 * k) * 1000;
        gov.tick(now);
    }
    assert(std::fabs(gov.rho() - 12.f) < 1e-3f);
    gov.reset_clock();
    const double samples = gov.fit_w;
    gov.tick(now + 10000000);
    assert(gov.fit_w == samples);
}

static void test_phase_memory_and_stage() {
    using namespace k31_strata_fable;
    const auto high = decode_phase("speed");
    const auto low = decode_phase("speed-low");
    const auto regular = decode_phase("regular");
    assert(high.prior == .085f && high.top_k == 12 && high.partial);
    assert(high.max_cold == 8 && high.max_cold_per_token == 3);
    assert(low.prior == .06f && low.early_stripes == high.early_stripes);
    assert(regular.prior == .07f && regular.top_k == 16 && !regular.partial);
    assert(regular.max_cold == 0 && regular.max_cold_per_token == 16);
    assert(regular.early_stripes != high.early_stripes);
    assert(decode_phase("none").name.empty());
    assert(route_prior(.12f, true) == .092f);
    assert(route_prior(.12f, false) == .12f);
    assert(route_prior(.06f, true) == .06f);
    assert(route_prior(std::numeric_limits<float>::quiet_NaN(), true) == 0.0f);
    for (int rank = 0; rank < 4; ++rank) {
        assert(minimum_free(rank, true, true) == 512 * mib);
        assert(minimum_free(rank, true, false) == 1312 * mib);
        assert(minimum_free(rank, false, true) == (rank == 0 ? 1800 : 512) * mib);
    }
    assert(max_cold_payload == (427ull << 30));
    TargetStages stages;
    stages.add(2, .5, 3, 1, .06f, .085f);
    stages.add(3, .5, 1, 1, .07f, .07f);
    stages.span_ms = 10;
    assert(stages.layers == 2 && stages.router_ms == 1 && stages.hot_ms == 3 && stages.cold_ms == 2);
    assert(stages.outside_routed_moe_ms() == 4 && stages.copy_overlap_ms == 2);
    assert(stages.min_prior == .06f && stages.max_prior == .085f);
}

static void test_host_waits() {
    using namespace k31_strata_fable;
    const bool all[4] = {true, true, true, true};

    // One card finishes alone at the end: the layer waited 2 ms for card 2 only.
    const double spread[4] = {1.0, 3.0, 5.0, 2.0};
    auto order = join_order(spread, all, 4);
    assert(order.active == 4 && order.last_card == 2 && order.held_ms == 2.0);
    assert(order.idle_card_ms == 4.0 + 2.0 + 0.0 + 3.0);

    // Two cards share the last reading: no card is named and nothing is charged to one.
    const double tied[4] = {1.0, 5.0, 5.0, 2.0};
    order = join_order(tied, all, 4);
    assert(order.active == 4 && order.last_card == -1 && order.held_ms == 0.0);
    assert(order.idle_card_ms == 4.0 + 3.0);

    // All four finished at the same reading.
    const double together[4] = {.5, .5, .5, .5};
    order = join_order(together, all, 4);
    assert(order.active == 4 && order.last_card == -1 && order.held_ms == 0.0 && order.idle_card_ms == 0.0);

    // Cards without work are left out, whatever their reading says.
    const bool two[4] = {false, true, false, true};
    const double stale[4] = {9.0, 1.0, 9.0, 4.0};
    order = join_order(stale, two, 4);
    assert(order.active == 2 && order.last_card == 3 && order.held_ms == 3.0 && order.idle_card_ms == 3.0);

    // One card with work has no other card to be compared with; no card has none at all.
    const bool one[4] = {false, false, true, false};
    order = join_order(stale, one, 4);
    assert(order.active == 1 && order.last_card == -1 && order.held_ms == 0.0 && order.idle_card_ms == 0.0);
    const bool none[4] = {};
    order = join_order(stale, none, 4);
    assert(order.active == 0 && order.last_card == -1 && order.idle_card_ms == 0.0);

    // Two layers. The parts are stretches of the host thread that do not overlap, so they add
    // up, and what is left of the span is the host's time outside the routed layers.
    // In the first layer the host spun 375 us for an input that took the card 125 us, so the
    // card had 250 us of dense work left. In the second the card had run dry: the spin is
    // shorter than the card's own time for the input, and no tail is counted.
    HostWaits waits;
    EntryWaits entry;
    entry.in_ready_us = 500;
    entry.in_spin_us = 375;
    entry.in_copy_gpu_us = 125;
    entry.out_consumed_us = 250;
    entry.out_blocked = 1;
    assert(entry.dense_tail_us() == 250);
    // The host saw the three cards it waited for 0.25 ms after their own timers said they had
    // finished, taken together.
    waits.add(entry, .125, 0, .25, 0, 1.5, .125, 3, join_order(spread, all, 4), true, .25);
    entry = {};
    entry.in_ready_us = 250;
    entry.in_spin_us = 125;
    entry.in_copy_gpu_us = 250;
    assert(entry.dense_tail_us() == 0);
    waits.add(entry, .125, .25, .25, .5, 0, .125, 0, join_order(stale, two, 4), false);
    // A tail at the floor is not counted as a busy card; one just above it is.
    HostWaits floor;
    entry = {};
    entry.in_spin_us = dense_tail_floor_us;
    floor.add(entry, 0, 0, 0, 0, 0, 0, 0, {}, false);
    assert(floor.dense_tail_layers == 0);
    entry.in_spin_us = dense_tail_floor_us + 1;
    floor.add(entry, 0, 0, 0, 0, 0, 0, 0, {}, false);
    assert(floor.dense_tail_layers == 1 && floor.layers == 2 && floor.card_layers == 0);

    assert(waits.layers == 2 && waits.card_layers == 6 && waits.join_blocked == 3);
    assert(waits.in_ready_ms == .75 && waits.out_consumed_ms == .25);
    assert(waits.in_copy_gpu_ms == .375 && waits.dense_tail_ms == .25);
    assert(waits.dense_tail_layers == 1 && waits.out_blocked == 1);
    assert(waits.held_ms[2] == 2.0 && waits.held_ms[3] == 3.0 && waits.held_ms[0] == 0.0);
    assert(waits.last_layers[2] == 1 && waits.last_layers[3] == 1 && waits.last_cold_layers == 1);
    assert(waits.idle_card_ms == 9.0 + 3.0 && waits.seen_late_ms == .25);
    assert(waits.inside_ms() == .75 + .25 + .25 + .25 + .5 + .5 + 1.5 + .25);
    assert(waits.outside_ms(10.0) == 10.0 - waits.inside_ms());
    // Two of the gaps between routed layers were at a change of card.
    assert(waits.cross_ms == 0.0 && waits.cross_layers == 0);
    waits.cross(.5);
    waits.cross(.25);
    assert(waits.cross_ms == .75 && waits.cross_layers == 2);
    assert(waits.outside_ms(10.0) == 10.0 - waits.inside_ms());
    assert(waits.outside_ms(1.0) == 0.0);
}

int main() {
    std::array<std::thread, 4> threads;
    for (auto & thread : threads) thread = std::thread([] {
        for (int i = 0; i < 50; ++i) {
            test_drafting();
            test_phase_memory_and_stage();
            test_host_waits();
        }
    });
    for (auto & thread : threads) thread.join();
    std::puts("PASS paired Fable draft decisions, warm phase policy, VRAM floors, stage ledger and host waits");
}
