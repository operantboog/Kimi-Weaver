// Kimi K3.1 cold-expert dispatch: 4-rank straggler balancing and the inverted Zen 3 CPU overflow.
//
// Header-only C++17, host only. NOTHING INCLUDES THIS FILE: it is default off by construction and
// changes no serving path. It is the scheduling half of roadmap Stage E in
// docs/DIRECT_READ_AND_DENSE_ROADMAP.md: the cold store is registered portable on every card, so any
// rank can read any cold record over its own PCIe link, and the CPU teams can compute a record from
// host memory with no link at all.
//
// One layer at a time, plan_layer() places each cold miss on a site (rank 0..3 or the CPU, site 4):
//   1. Misses the adaptive cache would admit (admissible: two or more verify positions chose the
//      expert, the k31_adaptive_cache_policy.hpp W-weighted rule) stay on their owner rank, because
//      the copy is also the owner's cache fill.
//   2. Every other miss is free. Free misses go longest first (bytes, then expert id) to the rank
//      whose finish time after taking it is least (ties: the lower rank), so the plan minimises
//      max_r(base_r + bytes_r / bw_r) greedily (LPT).
//   3. Inverted overflow (Mode::BalancedCpu): a free miss chosen by exactly one position may go to
//      the CPU instead, only when the CPU would finish it strictly earlier than the best rank and the
//      CPU holds fewer than cpu_max_items records this layer. Multi-position misses never leave the
//      GPUs.
// Mode::Owner is the engine's present rule (every miss on its owner rank) and is the baseline.
//
// Exactness: the plan moves where an expert is computed, never what is added. With the routed
// outputs accumulated through k31_exact_sum.h (64-bit fixed point, associative), the layer output
// has the same bits for every plan; tests/cold-dispatch-balancer-fixture.cpp checks this on every
// mode. Times are integer nanoseconds and every tie has a fixed rule, so the C++ and the Python twin
// (scripts/kimi-cold-balance-replay.py) produce the same plan byte for byte.
//
// Memory: no allocation anywhere; plan_layer() keeps under 1 KiB of locals (the review package
// checks every frame of this header below 4,096 B with -fstack-usage). Params is read-only, so any
// number of threads may plan different layers at once.
//
// Labels used by the review package:
//   (A) proposed synthetic model: the plans, the traces, every time and rate they report.
//   (B) installed engine arithmetic read from source text: 4 ranks, 92 layers, 616 or 896 experts,
//       12 stripes of 709,632 B (an 8,515,584 B record), the k31_exact_sum.h fixed point.
//   (C) cited, not re-measured here: 100.04 GB/s from four cards reading registered host memory and
//       130.23 GB/s with 24 Zen 3 cores reading as well (docs/BOTTLENECKS_AND_OPEN_PROBLEMS.md),
//       the source of the default 25.01 GB/s a link and 30.19 GB/s for the CPU teams.
#pragma once

#include <cstddef>
#include <cstdint>

namespace k31_cold_balance {

constexpr int kRanks = 4;                         // (B) cards
constexpr int kCpu = kRanks;                      // site index of the CPU teams
constexpr int kSites = kRanks + 1;
constexpr int kLayers = 92;                       // (B) routed layers, numbered 1..92
constexpr int kMaxExperts = 896;                  // (B)
constexpr int kMaxItems = 128;                    // misses a layer (16 experts x 8 positions)
constexpr int kStripes = 12;                      // (B) MATRY_12S stripes a record
constexpr uint64_t kStripeB = 709632;             // (B)
constexpr uint64_t kRecordB = kStripes * kStripeB; // (B) 8,515,584 B
constexpr uint64_t kDefaultLinkBps = 25010000000ull;   // (C) 100.04 GB/s over four links
constexpr uint64_t kDefaultCpuBps = 30190000000ull;    // (C) 130.23 - 100.04 GB/s
constexpr uint64_t kMaxBps = 1000000000000000ull;      // 10^6 GB/s
constexpr uint64_t kMaxBaseNs = 1000000000000ull;      // 1000 s
static_assert(kRecordB == 8515584ull, "record bytes");

enum class Mode : uint8_t { Owner = 0, Balanced = 1, BalancedCpu = 2 };

inline const char* mode_name(Mode m) {
    switch (m) {
    case Mode::Owner: return "owner";
    case Mode::Balanced: return "balanced";
    case Mode::BalancedCpu: return "cpu";
    }
    return "?";
}

inline uint64_t mix64(uint64_t x) {   // SplitMix64 finalizer, as in k31_mixed_scheduler.hpp
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// The owner rank of a record: the same hash as k31_adaptive_cache_policy.hpp's Owner::Hash.
inline int owner_of(int layer, int expert) {
    return int(mix64((uint64_t(uint32_t(layer)) << 32) | uint32_t(expert)) & 3u);
}

struct Miss {
    uint16_t expert = 0;
    uint8_t tokens = 1;          // verify positions that chose the expert, 1..8
    uint8_t stripes = kStripes;  // stripes that must be read, 1..12
    uint8_t owner = 0;           // rank 0..3
    bool admissible = false;     // the cache would keep it: stays on the owner rank
};

struct Params {
    Mode mode = Mode::Owner;
    uint64_t link_Bps[kRanks] = {kDefaultLinkBps, kDefaultLinkBps, kDefaultLinkBps, kDefaultLinkBps};
    uint64_t cpu_Bps = kDefaultCpuBps;
    uint64_t base_ns[kRanks] = {0, 0, 0, 0};   // work a rank has before its cold misses (hot experts)
    uint64_t cpu_base_ns = 0;
    uint64_t copy_overhead_ns = 0;             // fixed cost a record on a rank
    uint64_t cpu_overhead_ns = 0;              // fixed cost a record on the CPU
    int cpu_max_items = 24;                    // records the CPU teams take a layer, 0..128
};

struct Plan {
    int8_t site[kMaxItems];        // by input index
    uint64_t finish_ns[kSites];
    uint64_t bytes[kSites];
    uint16_t items[kSites];
    uint64_t makespan_ns = 0;
    int slowest = 0;               // site with the latest finish (ties: the lower index)
    uint16_t moved = 0;            // misses placed away from their owner rank
    uint64_t digest = 0;
};

// Refuses NaN, infinities and values outside 0.001..10^6 before any conversion.
inline bool gbps_to_Bps(double gbps, uint64_t* out) {
    if (!(gbps == gbps) || gbps < 0.001 || gbps > 1.0e6) return false;
    const double v = gbps * 1.0e9 + 0.5;
    *out = uint64_t(v);
    return true;
}

inline bool valid_params(const Params& p, const char** why) {
    if (int(p.mode) > 2) { *why = "unknown mode"; return false; }
    for (int r = 0; r < kRanks; ++r) {
        if (p.link_Bps[r] == 0 || p.link_Bps[r] > kMaxBps) { *why = "a link must move between 1 B/s and 10^15 B/s"; return false; }
        if (p.base_ns[r] > kMaxBaseNs) { *why = "a rank's base time is above 1000 s"; return false; }
    }
    if (p.cpu_Bps == 0 || p.cpu_Bps > kMaxBps) { *why = "the CPU must move between 1 B/s and 10^15 B/s"; return false; }
    if (p.cpu_base_ns > kMaxBaseNs || p.copy_overhead_ns > kMaxBaseNs || p.cpu_overhead_ns > kMaxBaseNs) { *why = "a fixed time is above 1000 s"; return false; }
    if (p.cpu_max_items < 0 || p.cpu_max_items > kMaxItems) { *why = "the CPU item cap must be between 0 and 128"; return false; }
    return true;
}

// ceil(bytes * 10^9 / Bps). plan_layer passes at most one record (8,515,584 B), so bytes * 10^9 + Bps
// stays far below 2^64.
inline uint64_t transfer_ns(uint64_t bytes, uint64_t Bps) {
    return (bytes * 1000000000ull + Bps - 1) / Bps;
}

inline bool plan_layer(const Params& p, int layer, const Miss* m, int n, Plan* out, const char** why) {
    if (!valid_params(p, why)) return false;
    if (out == nullptr) { *why = "no plan to write"; return false; }
    if (layer < 1 || layer > kLayers) { *why = "the layer is outside 1..92"; return false; }
    if (n < 0 || n > kMaxItems || (n > 0 && m == nullptr)) { *why = "a layer has between 0 and 128 misses"; return false; }
    for (int i = 0; i < n; ++i) {
        if (m[i].expert >= kMaxExperts) { *why = "an expert is out of range"; return false; }
        if (m[i].tokens < 1 || m[i].tokens > 8) { *why = "a miss needs between 1 and 8 positions"; return false; }
        if (m[i].stripes < 1 || m[i].stripes > kStripes) { *why = "a miss reads between 1 and 12 stripes"; return false; }
        if (m[i].owner >= kRanks) { *why = "no such owner rank"; return false; }
        for (int j = 0; j < i; ++j)
            if (m[j].expert == m[i].expert) { *why = "an expert is named twice"; return false; }
    }
    Plan& P = *out;
    for (int s = 0; s < kSites; ++s) { P.finish_ns[s] = 0; P.bytes[s] = 0; P.items[s] = 0; }
    for (int r = 0; r < kRanks; ++r) P.finish_ns[r] = p.base_ns[r];
    P.finish_ns[kCpu] = p.cpu_base_ns;
    P.moved = 0;
    for (int i = 0; i < kMaxItems; ++i) P.site[i] = -1;

    auto put = [&](int i, int site, uint64_t done) {
        P.site[i] = int8_t(site);
        P.finish_ns[site] = done;
        P.bytes[site] += uint64_t(m[i].stripes) * kStripeB;
        ++P.items[site];
        if (site != m[i].owner) ++P.moved;
    };
    auto rank_done = [&](int i, int r) {
        return P.finish_ns[r] + transfer_ns(uint64_t(m[i].stripes) * kStripeB, p.link_Bps[r]) + p.copy_overhead_ns;
    };

    // 1. pinned misses, in input order
    uint8_t free_idx[kMaxItems];
    int n_free = 0;
    for (int i = 0; i < n; ++i) {
        if (p.mode == Mode::Owner || m[i].admissible) put(i, m[i].owner, rank_done(i, m[i].owner));
        else free_idx[n_free++] = uint8_t(i);
    }
    // 2. free misses, longest first (stripes desc, then expert asc): insertion sort, n <= 128
    for (int a = 1; a < n_free; ++a) {
        const uint8_t v = free_idx[a];
        int b = a - 1;
        while (b >= 0 && (m[free_idx[b]].stripes < m[v].stripes ||
                          (m[free_idx[b]].stripes == m[v].stripes && m[free_idx[b]].expert > m[v].expert))) {
            free_idx[b + 1] = free_idx[b];
            --b;
        }
        free_idx[b + 1] = v;
    }
    for (int a = 0; a < n_free; ++a) {
        const int i = free_idx[a];
        int best = 0;
        uint64_t best_t = rank_done(i, 0);
        for (int r = 1; r < kRanks; ++r) {
            const uint64_t t = rank_done(i, r);
            if (t < best_t) { best = r; best_t = t; }
        }
        if (p.mode == Mode::BalancedCpu && m[i].tokens == 1 && int(P.items[kCpu]) < p.cpu_max_items) {
            const uint64_t t = P.finish_ns[kCpu] + transfer_ns(uint64_t(m[i].stripes) * kStripeB, p.cpu_Bps) + p.cpu_overhead_ns;
            if (t < best_t) { best = kCpu; best_t = t; }
        }
        put(i, best, best_t);
    }
    P.makespan_ns = 0;
    P.slowest = 0;
    for (int s = 0; s < kSites; ++s)
        if (P.finish_ns[s] > P.makespan_ns) { P.makespan_ns = P.finish_ns[s]; P.slowest = s; }
    uint64_t d = mix64(uint64_t(layer) ^ (uint64_t(p.mode) << 8) ^ (uint64_t(n) << 16));
    for (int i = 0; i < n; ++i) d = mix64(d ^ (uint64_t(m[i].expert) << 8) ^ uint64_t(uint8_t(P.site[i])));
    P.digest = d;
    return true;
}

} // namespace k31_cold_balance
