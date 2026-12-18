#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string_view>

namespace k31_strata_fable {
inline constexpr float decode_prior_limit = .092f;
inline constexpr size_t mib = size_t{1} << 20;
inline constexpr size_t pte_reserve = 800 * mib;
// The most expert payload the cold store may hold in host memory under Fable K1: 427 GiB, the pin
// cap the runner states on the reference machine (418 GiB until 12 December 2026). With
// K31_STRATA_PAYLOAD_CAP_FROM_PIN=1 it is K31_STRATA_PIN_GIB GiB instead. Any other value but unset or
// 0, or a bad K31_STRATA_PIN_GIB with it, stops the process when the library loads (see below).
// In a constant expression the name is still the 427 GiB default, so compile-time users keep it.
inline constexpr size_t default_cold_payload = 427 * (size_t{1} << 30);
inline size_t cold_payload_cap_from_env();
struct cold_payload_cap_t {
    constexpr operator size_t() const {
        return __builtin_is_constant_evaluated() ? default_cold_payload : cold_payload_cap_from_env();
    }
};
inline constexpr cold_payload_cap_t max_cold_payload{};

inline float route_prior(float requested, bool enabled) {
    if (!enabled) return std::max(0.0f, requested);
    return std::isfinite(requested) ? std::clamp(requested, 0.0f, decode_prior_limit) : 0.0f;
}

// Card floor policy 1, the floor of the original port: rank 0 keeps 1,800 MiB unless the load is
// headless. Unchanged, so that earlier loads and their fixture reproduce exactly. It is what the
// engine calls.
inline constexpr size_t minimum_free(int rank, bool headless, bool registered) {
    const auto floor = (rank == 0 && !headless ? 1800u : 512u) * mib;
    return floor + (registered ? 0 : pte_reserve);
}

// Card floor policy 2 (card memory rule, docs/measurement.md): no rank is a display card. Its two
// parts are separate quantities and are named separately. The safety floor must stay free on every
// card while the load serves. The registration reserve is held on top of it only until the host
// store is registered. Policy 1 gives the same numbers only when the engine reads the load as
// headless, which needs K31_STRATA_FABLE_K1=1 as well as the headless marker. Without Fable mode
// policy 1 asks 2,600 MiB of rank 0 before registration and 1,800 MiB after, and that is what the
// engine applies. Nothing in the engine calls policy 2 yet.
inline constexpr size_t card_safety_floor = 512u * mib;
inline constexpr size_t registration_reserve = pte_reserve;
inline constexpr size_t minimum_free_v2(bool registered) {
    return card_safety_floor + (registered ? 0 : registration_reserve);
}

struct DecodePhase {
    std::string_view name;
    float prior;
    int top_k;
    int max_cold;
    int max_cold_per_token;
    bool partial;
    std::array<int,16> early_stripes;
};

inline constexpr auto phase_speed_stripes = std::array<int,16>{12,8,6,4,3,3,3,3,3,3,3,3,3,3,3,3};
inline constexpr auto phase_regular_stripes = std::array<int,16>{12,12,8,8,6,6,6,6,4,4,4,4,3,3,3,3};

inline constexpr DecodePhase decode_phase(std::string_view name) {
    if (name == "regular") return {"regular", .070f, 16, 0, 16, false, phase_regular_stripes};
    if (name == "speed") return {"speed", .085f, 12, 8, 3, true, phase_speed_stripes};
    if (name == "speed-low") return {"speed-low", .060f, 12, 8, 3, true, phase_speed_stripes};
    return {};
}

struct TargetStages {
    double router_ms = 0;
    double hot_ms = 0;
    double cold_ms = 0;
    double copy_overlap_ms = 0;
    double span_ms = 0;
    float min_prior = std::numeric_limits<float>::max();
    float max_prior = 0;
    int layers = 0;

    void add(double routed_ms, double routing_ms, double hot_gpu_ms, double copy_ms,
             float layer_min_prior, float layer_max_prior) {
        router_ms += routing_ms;
        const double hot = std::min(routed_ms, hot_gpu_ms);
        hot_ms += hot;
        cold_ms += routed_ms - hot;
        copy_overlap_ms += copy_ms;
        min_prior = std::min(min_prior, layer_min_prior);
        max_prior = std::max(max_prior, layer_max_prior);
        ++layers;
    }

    double outside_routed_moe_ms() const {
        return std::max(0.0, span_ms - (router_ms + hot_ms + cold_ms));
    }
};

// ---- K31_STRATA_WAIT_TRACE=1: where the host thread spent a decode pass ----

inline constexpr int max_cards = 8;

// A card counts as still busy with dense work when the host waited this much longer for the
// layer's input than the input's own kernel and copies took on the card.
inline constexpr double dense_tail_floor_us = 10.0;

// What the host did before a routed layer could start. Measured by the caller.
struct EntryWaits {
    double in_ready_us = 0;      // issuing the input's kernel and copies, then the spin for them
    double in_spin_us = 0;       // the spin alone
    double in_copy_gpu_us = 0;   // the card's own time for that kernel and those copies
    double out_consumed_us = 0;  // spin until the previous layer's output had reached every rank
    int out_blocked = 0;         // ranks whose upload was not finished at the first look
    int owner = -1;              // the card that holds the layer's input, when the caller says

    // How long the card went on with the dense work it had been given before the layer, after
    // the host had issued everything. Zero when the card had already run dry.
    double dense_tail_us() const { return std::max(0.0, in_spin_us - in_copy_gpu_us); }
};

// The order in which the cards of one routed layer finished, on the host's clock.
struct JoinOrder {
    double idle_card_ms = 0;  // over the cards with work: the last reading less the card's own
    double held_ms = 0;       // the last reading less the one before it
    int last_card = -1;       // the card that finished alone at the end, or -1
    int active = 0;           // cards with work in this layer
};

// done_ms[g] is when card g finished: the host's clock when it issued the card's first event,
// plus the card's own time from that event to its last. The host does not look at the cards
// for this, so the order in which it waits for them stays the engine's own. Two cards with
// the same reading name no card.
inline JoinOrder join_order(const double* done_ms, const bool* active, int cards) {
    JoinOrder order;
    double last = 0;
    for (int g = 0; g < cards; ++g) {
        if (!active[g]) continue;
        if (order.active == 0 || done_ms[g] > last) last = done_ms[g];
        ++order.active;
    }
    int at_last = 0;
    bool has_second = false;
    double second = 0;
    for (int g = 0; g < cards; ++g) {
        if (!active[g]) continue;
        order.idle_card_ms += last - done_ms[g];
        if (done_ms[g] == last) {
            ++at_last;
            order.last_card = g;
        } else if (!has_second || done_ms[g] > second) {
            has_second = true;
            second = done_ms[g];
        }
    }
    if (at_last == 1 && has_second) {
        order.held_ms = last - second;
    } else {
        order.last_card = -1;
    }
    return order;
}

struct HostWaits {
    // The eight parts below are stretches of the host thread that do not overlap, so they add
    // up to the time it spent on the routed layers and on waiting for their inputs. The last
    // two alternate: the host waits for a card, folds it, then waits for the next.
    double in_ready_ms = 0;      // the input's kernel and copies to the host, and the spin for them
    double out_consumed_ms = 0;  // spin: the previous layer's output going back to the cards
    double route_ms = 0;         // top-k, bias and the placement plan, on the CPU
    double pin_copy_ms = 0;      // host copies into pinned staging
    double enqueue_ms = 0;       // issuing the copies and kernels of every card
    double cpu_join_ms = 0;      // waiting for the CPU teams' experts
    double gpu_join_ms = 0;      // spin: for each card in rank order, until it had finished
    double fold_ms = 0;          // the rest of the join: adding each card's output on the host
                                 // as soon as it had finished, and the residency tables

    // Inside in_ready: what the card itself spent on the input's kernel and copies, and how
    // long it still had dense work to finish once the host had issued everything.
    double in_copy_gpu_ms = 0;
    double dense_tail_ms = 0;
    int dense_tail_layers = 0;   // layers where that tail was above dense_tail_floor_us
    int out_blocked = 0;         // rank uploads not finished at the first look
    int join_blocked = 0;        // cards not finished when their turn came, over all layers
    int card_layers = 0;         // cards with work, over all layers
    double idle_card_ms = 0;     // card time spent finished while another card still ran
    double seen_late_ms = 0;     // over the cards the host waited for: when it saw the card
                                 // finished, less done_ms. Near zero when the two clocks agree
    double cross_ms = 0;         // inside the host's time outside: the gaps between two routed
    int cross_layers = 0;        // layers whose inputs are on different cards, and their count
    std::array<double, max_cards> held_ms{};    // by card: time a layer waited for it alone
    std::array<int, max_cards> last_layers{};   // by card: layers it finished last, alone
    int last_cold_layers = 0;    // of those layers, the ones where that card had a cold upload
    int layers = 0;

    void add(const EntryWaits& entry, double route, double pin_copy, double enqueue, double cpu_join,
             double gpu_join, double fold, int blocked_cards, const JoinOrder& order, bool last_had_cold,
             double seen_late = 0) {
        in_ready_ms += entry.in_ready_us / 1000.0;
        in_copy_gpu_ms += entry.in_copy_gpu_us / 1000.0;
        dense_tail_ms += entry.dense_tail_us() / 1000.0;
        dense_tail_layers += entry.dense_tail_us() > dense_tail_floor_us;
        out_consumed_ms += entry.out_consumed_us / 1000.0;
        out_blocked += entry.out_blocked;
        route_ms += route;
        pin_copy_ms += pin_copy;
        enqueue_ms += enqueue;
        cpu_join_ms += cpu_join;
        gpu_join_ms += gpu_join;
        fold_ms += fold;
        join_blocked += blocked_cards;
        card_layers += order.active;
        idle_card_ms += order.idle_card_ms;
        seen_late_ms += seen_late;
        if (order.last_card >= 0 && order.last_card < max_cards) {
            held_ms[order.last_card] += order.held_ms;
            ++last_layers[order.last_card];
            last_cold_layers += last_had_cold;
        }
        ++layers;
    }

    // gap_ms is the host's time from the end of the routed layer before to this layer's entry,
    // for a layer whose input is on another card than the one before.
    void cross(double gap_ms) {
        cross_ms += gap_ms;
        ++cross_layers;
    }

    double inside_ms() const {
        return in_ready_ms + out_consumed_ms + route_ms + pin_copy_ms + enqueue_ms + cpu_join_ms +
               gpu_join_ms + fold_ms;
    }

    // Host time of the pass that lies outside the routed layers and their waits: the graph
    // walk that issues the dense kernels. The cards run while the host is here.
    double outside_ms(double span_ms) const { return std::max(0.0, span_ms - inside_ms()); }
};
}

#include <cstdio>
#include <cstdlib>
#include <string>

namespace k31_strata_fable {
inline constexpr size_t gib = size_t{1} << 30;
inline constexpr size_t max_pin_gib = 1024;

// The cold payload cap a switch and a pin value give, or 0 with the reason in *why. Unset, empty or
// "0" keeps 427 GiB whatever K31_STRATA_PIN_GIB says, so a load without the switch is unchanged.
// "1" takes K31_STRATA_PIN_GIB, which must then be a canonical decimal number of GiB in [1, 1024].
inline size_t cold_payload_cap(const char* from_pin, const char* pin_gib, std::string* why) {
    if (from_pin == nullptr || from_pin[0] == '\0' || (from_pin[0] == '0' && from_pin[1] == '\0'))
        return default_cold_payload;
    if (!(from_pin[0] == '1' && from_pin[1] == '\0')) {
        *why = "K31_STRATA_PAYLOAD_CAP_FROM_PIN must be unset, 0 or 1";
        return 0;
    }
    size_t v = 0;
    const char* p = pin_gib;
    if (p == nullptr || *p < '1' || *p > '9') {
        *why = "K31_STRATA_PAYLOAD_CAP_FROM_PIN=1 needs K31_STRATA_PIN_GIB, a canonical decimal number of GiB in [1, 1024]";
        return 0;
    }
    for (; *p >= '0' && *p <= '9' && v <= max_pin_gib; ++p) v = v * 10 + size_t(*p - '0');
    if (*p != '\0' || v > max_pin_gib) {
        *why = "K31_STRATA_PAYLOAD_CAP_FROM_PIN=1 needs K31_STRATA_PIN_GIB, a canonical decimal number of GiB in [1, 1024]";
        return 0;
    }
    return v * gib;
}

// Read once. The first read happens when the library loads (cold_payload_cap_read below), so a refused
// value stops the process before any model memory is touched, instead of loading under a cap the
// caller did not ask for.
inline size_t cold_payload_cap_from_env() {
    static const size_t cap = [] {
        std::string why;
        const size_t v = cold_payload_cap(std::getenv("K31_STRATA_PAYLOAD_CAP_FROM_PIN"), std::getenv("K31_STRATA_PIN_GIB"), &why);
        if (v == 0) {
            std::fprintf(stderr, "[K31-Strata FATAL] %s\n", why.c_str());
            std::abort();
        }
        return v;
    }();
    return cap;
}
inline const size_t cold_payload_cap_read = cold_payload_cap_from_env();
}
