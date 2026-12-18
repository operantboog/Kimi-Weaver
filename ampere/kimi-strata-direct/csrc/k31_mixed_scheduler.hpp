// Kimi K3.1 mixed-format 4-rank critical-path and overlap scheduler.
//
// Standalone, header-only C++17, host only. NOTHING INCLUDES THIS FILE: it is default off by
// construction and changes no serving path. It is written for a later backend stitch and is
// exercised only by review/kimi-mixed-overlap-scheduler.
//
// What it holds:
//   1. strict canonical ASCII decimal parsers (no sign, no space, no exponent, no leading zero)
//   2. validation of costs and schedules, before anything is allocated or started
//   3. place():       variable-size hot records on four ranks with unequal budgets
//   4. plan_layer():  one routed layer -> an exact dispatch plan: rank or CPU for every active
//                     expert, queue positions, bytes, and a priced timeline with K staging slots
//   5. run_plan():    runs a plan with real threads on generated records (a stand-in for the
//                     engine's copies and kernels), counting what the workers really did
//   6. settle():      reconciles the plan with the workers' report by count AND by identity;
//                     a report that disagrees is refused and nothing it says enters a total
//
// All planning arithmetic is integer: bytes, bytes a second, nanoseconds, parts per million.
// There is no floating point in this file, so no NaN, infinity, subnormal or cast can occur.
//
// Labels used by the review package for everything derived from this file:
//   (A) proposed synthetic model. The prices are a model, not a timing of any kernel or link.
//   (B) installed engine arithmetic (unverified against installed binary): only the constants
//       below that repeat k31_strata_backend.cu (ranks, layers, top-k, staging slots).
//   (C) measured device evidence: none.
//
// Routing is never touched: placement decides where bytes live, not which experts are members
// of a layer's logical set. No function here reads or writes a membership mask.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace k31_mixed_sched {

constexpr int kRanks = 4;            // (B) cards
constexpr int kLayers = 92;          // (B) routed layers, numbered 1..92
constexpr int kTopK = 16;            // (B) experts a row
constexpr int kMaxWidth = 7;         // widest call: rows 1, 3, 5 or 7
constexpr int kMaxActive = kTopK * kMaxWidth;
constexpr int kCpu = kRanks;         // site index of the CPU teams
constexpr int kBands = 3;            // layers 1..30, 31..61, 62..92
constexpr int kMaxCpuTeams = 64;
constexpr int kMaxStageSlots = 32;   // (B) K31_STAGING_SLOTS
constexpr int kMaxExperts = 4096;
constexpr uint64_t kNsPerS = 1000000000ull;
constexpr uint64_t kPpm = 1000000ull;
constexpr uint64_t kMaxRecordBytes = 1ull << 32;   // keeps bytes * 1e9 inside 64 bits
constexpr uint64_t kMaxNs = 1ull << 50;             // about 13 days: a plan priced beyond it is refused
constexpr uint64_t kMaxPricedRecordBytes = (UINT64_MAX / 2) / kNsPerS / uint64_t(kMaxActive);   // 82,351,536 B

// ---------------------------------------------------------------------------------------------
// 1. Strict text. Canonical means: digits only, no sign, no space, no leading zero except the
//    single digit 0. A fixed-point value is digits, optionally a point and 1..frac digits.
inline bool parse_u64(std::string_view s, uint64_t* out) {
    if (s.empty() || s.size() > 20 || (s.size() > 1 && s[0] == '0')) return false;
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = uint64_t(c - '0');
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

// Value times 10^frac, exactly. "0.25" with frac 6 gives 250000. Refuses "1.", ".5", "1e3",
// more than `frac` decimals, and anything that does not fit.
inline bool parse_fixed(std::string_view s, int frac, uint64_t* out) {
    if (frac < 0 || frac > 18) return false;
    const size_t dot = s.find('.');
    const std::string_view whole = s.substr(0, dot);
    const std::string_view part = dot == std::string_view::npos ? std::string_view() : s.substr(dot + 1);
    uint64_t v = 0;
    if (!parse_u64(whole, &v)) return false;
    if (dot != std::string_view::npos && (part.empty() || part.size() > size_t(frac))) return false;
    for (int i = 0; i < frac; ++i) {
        uint64_t d = 0;
        if (size_t(i) < part.size()) {
            if (part[size_t(i)] < '0' || part[size_t(i)] > '9') return false;
            d = uint64_t(part[size_t(i)] - '0');
        }
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

inline bool mul_ok(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}
inline uint64_t ceil_div(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }   // b > 0, validated by the caller

// ---------------------------------------------------------------------------------------------
// 2. Schedules and costs.
struct Schedule {
    int experts = 0;                                // identities a layer
    uint64_t band_bytes[kBands] = {0, 0, 0};        // one record, by depth band
};
inline int band_of(int layer) { return layer <= 30 ? 0 : layer <= 61 ? 1 : 2; }   // layer in 1..92
inline uint64_t record_bytes(const Schedule& s, int layer) { return s.band_bytes[band_of(layer)]; }

inline bool valid_schedule(const Schedule& s, const char** why) {
    if (s.experts < kTopK || s.experts > kMaxExperts) { *why = "experts a layer must be between 16 and 4096"; return false; }
    for (uint64_t b : s.band_bytes)
        if (b == 0 || b > kMaxRecordBytes) { *why = "a record must have between 1 and 2^32 bytes"; return false; }
    return true;
}

enum class CpuPolicy : uint8_t { None = 0, RankBlind = 1, CriticalRank = 2 };

struct Costs {
    uint64_t link_Bps[kRanks] = {0, 0, 0, 0};       // host to card, each rank's own link
    uint64_t gamma_ppm = kPpm;                      // link rate kept while CPU teams read, 1..1e6
    uint64_t dev_row_ns[kBands] = {0, 0, 0};        // one expert for one row on a card
    uint64_t cpu_row_ns[kBands] = {0, 0, 0};        // the same on one CPU team; 0: this band never goes to the CPU
    int cpu_teams = 1;
    uint64_t ddr_Bps = 0;                           // record bytes a second all teams together may read
    uint64_t wait_ns_per_wave = 0;                  // ordered return: once a layer that used the CPU
    uint64_t fold_ns_per_row = 0;                   // ordered return: each CPU row
    int cpu_max_jobs = 0;                           // most CPU experts a layer, 0..112
    uint64_t eligible_ppm = kPpm;                   // share of one-row cold misses a team may take
    uint64_t eligible_seed = 0;                     // which ones: a fixed hash of (seed, layer, expert)
    int stage_slots = 1;                            // K staging slots a rank: 1 serial, 2 double buffer, up to 32
    CpuPolicy cpu = CpuPolicy::None;
};

inline bool valid_costs(const Costs& c, const char** why) {
    for (uint64_t r : c.link_Bps)
        if (r == 0 || r > (1ull << 40)) { *why = "link rates must be between 1 B/s and 2^40 B/s"; return false; }
    if (c.gamma_ppm == 0 || c.gamma_ppm > kPpm) { *why = "gamma must be between 1 and 1000000 ppm"; return false; }
    for (uint64_t r : c.link_Bps)
        if (r * c.gamma_ppm / kPpm == 0) { *why = "a link rate times gamma rounds to zero"; return false; }
    for (uint64_t t : c.dev_row_ns)
        if (t == 0 || t > kNsPerS) { *why = "card row times must be between 1 ns and 1 s"; return false; }
    for (uint64_t t : c.cpu_row_ns)
        if (t > kNsPerS) { *why = "CPU row times must be at most 1 s"; return false; }
    if (c.cpu_teams < 1 || c.cpu_teams > kMaxCpuTeams) { *why = "the CPU team count must be between 1 and 64"; return false; }
    if (c.ddr_Bps == 0 || c.ddr_Bps > (1ull << 40)) { *why = "the CPU read rate must be between 1 B/s and 2^40 B/s"; return false; }
    if (c.wait_ns_per_wave > kNsPerS || c.fold_ns_per_row > kNsPerS) { *why = "ordered-return charges must be at most 1 s"; return false; }
    if (c.cpu_max_jobs < 0 || c.cpu_max_jobs > kMaxActive) { *why = "cpu_max_jobs must be between 0 and 112"; return false; }
    if (c.eligible_ppm > kPpm) { *why = "the eligible share must be at most 1000000 ppm"; return false; }
    if (c.stage_slots < 1 || c.stage_slots > kMaxStageSlots) { *why = "staging slots must be between 1 and 32"; return false; }
    if (c.cpu != CpuPolicy::None && c.cpu != CpuPolicy::RankBlind && c.cpu != CpuPolicy::CriticalRank) { *why = "unknown CPU policy"; return false; }
    return true;
}

inline uint64_t mix64(uint64_t x) {   // SplitMix64 finalizer
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// ---------------------------------------------------------------------------------------------
// 3. Placement of hot records. owner[(layer-1)*experts + id] is the rank that holds the record,
//    or -1. A rank never holds more bytes than its budget. Nothing here names a logical set.
enum class PlacePolicy : uint8_t { EqualBytesPerLayer = 0, GlobalBalanced = 1 };

struct Placement {
    int experts = 0;
    std::vector<int8_t> owner;
    uint64_t used_bytes[kRanks] = {0, 0, 0, 0};
    uint32_t records[kRanks][kBands] = {};
    int owner_of(int layer, int id) const { return owner[size_t(layer - 1) * size_t(experts) + size_t(id)]; }
};

// counts[layer-1][id]: how often the profile saw that expert. Ties go to the lower layer, then
// the lower id, so the result is a function of the arguments only.
//   EqualBytesPerLayer  every rank gives each layer budget/92 bytes; a layer's most used experts
//                       are dealt to the ranks in turn while a rank still has room for that layer
//   GlobalBalanced      all (layer, expert) pairs by falling count a byte (the global order of use
//                       for the bytes spent), each to the rank that still fits it and holds the least
//                       profiled use OF THAT LAYER; ties go to the rank with more free bytes. A layer's
//                       hot work is spread over the ranks while every rank has room, the cramped rank
//                       fills with the densest records, and the roomy ranks take the wide tail.
//                       (Sending each pair to the rank with the most free bytes instead puts the most
//                       used experts of every layer on the two roomiest ranks, and their hot work
//                       becomes the critical path.)
inline bool place(const Schedule& s, const uint64_t budget[kRanks], const std::vector<std::vector<uint32_t>>& counts, PlacePolicy policy,
                  Placement* out, const char** why) {
    if (!valid_schedule(s, why)) return false;
    if (policy != PlacePolicy::EqualBytesPerLayer && policy != PlacePolicy::GlobalBalanced) { *why = "unknown placement policy"; return false; }
    if (counts.size() != size_t(kLayers)) { *why = "the profile must have 92 layers"; return false; }
    for (const auto& row : counts)
        if (row.size() != size_t(s.experts)) { *why = "a profile layer does not have one count for every expert"; return false; }
    for (int r = 0; r < kRanks; ++r)
        if (budget[r] > (1ull << 40)) { *why = "a rank budget is above 2^40 bytes"; return false; }
    Placement p;
    p.experts = s.experts;
    p.owner.assign(size_t(kLayers) * size_t(s.experts), int8_t(-1));
    auto put = [&](int layer, int id, int rank) {
        p.owner[size_t(layer - 1) * size_t(s.experts) + size_t(id)] = int8_t(rank);
        p.used_bytes[rank] += record_bytes(s, layer);
        ++p.records[rank][band_of(layer)];
    };
    if (policy == PlacePolicy::EqualBytesPerLayer) {
        std::vector<int> order(size_t(s.experts));
        for (int layer = 1; layer <= kLayers; ++layer) {
            const auto& c = counts[size_t(layer - 1)];
            for (int i = 0; i < s.experts; ++i) order[size_t(i)] = i;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[size_t(a)] > c[size_t(b)]; });
            uint64_t room[kRanks];
            for (int r = 0; r < kRanks; ++r) room[r] = (budget[r] / uint64_t(kLayers)) / record_bytes(s, layer);
            int rank = 0;
            for (int id : order) {
                int tried = 0;
                while (tried < kRanks && room[rank] == 0) { rank = (rank + 1) % kRanks; ++tried; }
                if (tried == kRanks) break;
                put(layer, id, rank);
                --room[rank];
                rank = (rank + 1) % kRanks;
            }
        }
    } else {
        struct Item { uint32_t count; int32_t layer, id; };
        std::vector<Item> items;
        items.reserve(size_t(kLayers) * size_t(s.experts));
        for (int layer = 1; layer <= kLayers; ++layer)
            for (int id = 0; id < s.experts; ++id) items.push_back(Item{counts[size_t(layer - 1)][size_t(id)], layer, id});
        // count a byte, exactly: a.count / bytes(a) > b.count / bytes(b). Both products stay below 2^59.
        std::stable_sort(items.begin(), items.end(), [&](const Item& a, const Item& b) {
            return uint64_t(a.count) * record_bytes(s, b.layer) > uint64_t(b.count) * record_bytes(s, a.layer);
        });
        uint64_t smallest = s.band_bytes[0];
        for (uint64_t b : s.band_bytes) smallest = std::min(smallest, b);
        std::vector<std::array<uint64_t, kRanks>> load(size_t(kLayers), std::array<uint64_t, kRanks>{0, 0, 0, 0});
        for (const Item& it : items) {
            const uint64_t need = record_bytes(s, it.layer);
            std::array<uint64_t, kRanks>& here = load[size_t(it.layer - 1)];
            int best = -1;
            uint64_t best_free = 0, most_free = 0;
            for (int r = 0; r < kRanks; ++r) {
                const uint64_t free_b = budget[r] - p.used_bytes[r];
                most_free = std::max(most_free, free_b);
                if (free_b < need) continue;
                if (best < 0 || here[size_t(r)] < here[size_t(best)] || (here[size_t(r)] == here[size_t(best)] && free_b > best_free)) { best = r; best_free = free_b; }
            }
            if (most_free < smallest) break;          // nothing fits any rank any more
            if (best >= 0) { put(it.layer, it.id, best); here[size_t(best)] += it.count; }
        }
    }
    *out = std::move(p);
    return true;
}

// ---------------------------------------------------------------------------------------------
// 4. One routed layer.
struct Active {
    int expert = 0;
    uint8_t rows = 0;       // bit j set: row j of the call uses this expert
};
struct LayerCall {
    int layer = 0;
    int width = 0;          // rows of the call: 1, 3, 5 or 7
    std::vector<Active> act;
};

inline int popcount8(uint8_t v) { int n = 0; for (; v; v = uint8_t(v & (v - 1))) ++n; return n; }

inline bool valid_call(const Schedule& s, const LayerCall& c, const char** why) {
    if (c.layer < 1 || c.layer > kLayers) { *why = "layer outside 1..92"; return false; }
    if (c.width != 1 && c.width != 3 && c.width != 5 && c.width != 7) { *why = "width must be 1, 3, 5 or 7"; return false; }
    if (c.act.empty() || c.act.size() > size_t(kTopK * c.width)) { *why = "active experts must number between 1 and 16 a row"; return false; }
    int per_row[kMaxWidth] = {0, 0, 0, 0, 0, 0, 0};
    std::vector<int> ids;
    ids.reserve(c.act.size());
    for (const Active& a : c.act) {
        if (a.expert < 0 || a.expert >= s.experts) { *why = "expert id outside the layer"; return false; }
        if (a.rows == 0 || (a.rows >> c.width) != 0) { *why = "row mask empty or wider than the call"; return false; }
        for (int j = 0; j < c.width; ++j) per_row[j] += (a.rows >> j) & 1;
        ids.push_back(a.expert);
    }
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) { *why = "an expert is listed twice"; return false; }
    for (int j = 0; j < c.width; ++j)
        if (per_row[j] > kTopK) { *why = "a row uses more than 16 experts"; return false; }
    return true;
}

struct Job {
    int8_t site = -1;        // 0..3 a rank, 4 the CPU teams
    bool hot = false;        // the bytes are already on that rank
    bool eligible = false;   // a one-row cold miss a CPU team may take
    int seq = -1;            // position in the site's queue
    uint64_t copy_bytes = 0; // rank site, cold: bytes the link moves
};

struct Move { int job = -1; int from_rank = -1; uint64_t before_ns = 0, after_ns = 0; };

struct LayerPlan {
    int layer = 0, width = 0, cpu_teams = 0, stage_slots = 0;
    uint64_t rec_bytes = 0;
    std::vector<Job> jobs;                              // jobs[i] belongs to call.act[i]
    std::vector<int> queue[kRanks + 1];                 // job indices in dispatch order; a rank: hot first, then cold
    uint64_t runs[kRanks + 1] = {0, 0, 0, 0, 0};
    uint64_t copies[kRanks] = {0, 0, 0, 0}, link_bytes[kRanks] = {0, 0, 0, 0}, cpu_bytes = 0;
    // prices, all (A):
    uint64_t hot_ns[kRanks] = {0, 0, 0, 0}, copy_ns[kRanks] = {0, 0, 0, 0}, overlapped_copy_ns[kRanks] = {0, 0, 0, 0};
    uint64_t finish_ns[kRanks + 1] = {0, 0, 0, 0, 0};
    uint64_t makespan_ns = 0;
    uint64_t idle_tail_ns = 0;                          // sum over ranks of makespan - finish
    int critical = 0;
    bool gamma_applied = false;
    std::vector<Move> moves;                            // CriticalRank: every accepted move, in order
    uint32_t eligible_cold = 0, cold = 0;
    const char* refused = nullptr;
};

struct RankLine { uint64_t finish = 0, copy_ns = 0, overlapped_ns = 0; };

// The timeline of one rank with K staging slots. The card first computes its hot experts, then
// its cold experts in queue order. The link copies cold records in the same order, one at a
// time. Copy g needs a free slot, which is the slot of record g-K once that one is computed:
//     copy_start[g]    = max(copy_end[g-1], g >= K ? compute_end[g-K] : 0)
//     compute_start[g] = max(copy_end[g], compute_end[g-1]),  compute_end[-1] = hot work
// K = 1 is one buffer, K = 2 is the double buffer of k31_mxfp4_down.cuh's OverlapStageRing.
// `times`, when given, receives copy_start, copy_end, compute_start, compute_end for every g.
inline RankLine rank_line(uint64_t hot_ns, const std::vector<uint64_t>& copy, const std::vector<uint64_t>& comp, int slots,
                          std::vector<std::array<uint64_t, 4>>* times = nullptr) {
    RankLine line;
    const size_t n = copy.size();
    std::vector<std::array<uint64_t, 4>> local;
    std::vector<std::array<uint64_t, 4>>& t = times ? *times : local;
    t.assign(n, std::array<uint64_t, 4>{0, 0, 0, 0});
    uint64_t copy_end = 0, comp_end = hot_ns;
    for (size_t g = 0; g < n; ++g) {
        const uint64_t slot_free = g >= size_t(slots) ? t[g - size_t(slots)][3] : 0;
        const uint64_t cs = std::max(copy_end, slot_free);
        copy_end = cs + copy[g];
        const uint64_t ks = std::max(copy_end, comp_end);
        comp_end = ks + comp[g];
        t[g] = {cs, copy_end, ks, comp_end};
        line.copy_ns += copy[g];
    }
    line.finish = comp_end;
    // Copy time that ran while this card computed: against [0, hot) and every [ks, ke).
    size_t k = 0;                                           // compute interval index: 0 is the hot work, g+1 is cold g
    auto busy = [&](size_t i, uint64_t* a, uint64_t* b) { if (i == 0) { *a = 0; *b = hot_ns; } else { *a = t[i - 1][2]; *b = t[i - 1][3]; } };
    for (size_t g = 0; g < n; ++g) {
        while (k <= n) {
            uint64_t a, b;
            busy(k, &a, &b);
            if (b <= t[g][0]) { ++k; continue; }             // this compute ended before the copy began
            if (a >= t[g][1]) break;                         // this compute begins after the copy ended
            line.overlapped_ns += std::min(b, t[g][1]) - std::max(a, t[g][0]);
            if (b <= t[g][1]) { ++k; continue; }
            break;
        }
    }
    return line;
}

inline bool cpu_eligible(const Costs& c, int layer, int expert) {
    if (c.eligible_ppm >= kPpm) return true;
    return mix64(c.eligible_seed ^ (uint64_t(layer) << 32) ^ uint64_t(expert)) % kPpm < c.eligible_ppm;
}

// CPU teams finish m one-row experts of `bytes` each: the teams work in parallel, the memory
// system limits what they read together, and the ordered return adds a wait and a fold a row.
inline uint64_t cpu_finish_ns(const Costs& c, int band, uint64_t m, uint64_t bytes) {
    if (m == 0) return 0;
    const uint64_t service = ceil_div(m, uint64_t(c.cpu_teams)) * c.cpu_row_ns[band];
    const uint64_t read = ceil_div(m * bytes * kNsPerS, c.ddr_Bps);          // plan_layer bounds bytes so that this product stays below 2^63
    return std::max(service, read) + c.wait_ns_per_wave + m * c.fold_ns_per_row;
}

inline uint64_t copy_ns_of(const Costs& c, int rank, uint64_t bytes, bool gamma) {
    const uint64_t rate = gamma ? c.link_Bps[rank] * c.gamma_ppm / kPpm : c.link_Bps[rank];
    return ceil_div(bytes * kNsPerS, rate);
}

// Plans one layer. Returns false and sets plan->refused when the arguments are not valid; the
// plan then names no job and must not be run.
//   1. Hot experts stay on their rank.
//   2. RankBlind takes eligible cold experts for the CPU in list order, up to the cap, without
//      looking at any clock.
//   3. The other cold experts go to ranks: most rows first, each to the rank where it would end
//      earliest, with the lower rank on a tie.
//   4. CriticalRank then moves an eligible expert from the rank that finishes last to the CPU,
//      and keeps the move only when the finish times of the five sites, latest first, fall in
//      dictionary order: the layer never ends later, and a move that only breaks a tie between
//      two late ranks is kept. It stops at the first move that is not kept. It never takes an
//      expert from a rank that is not the last to finish.
inline bool plan_layer(const Schedule& s, const Placement& p, const Costs& c, const LayerCall& call, LayerPlan* plan) {
    *plan = LayerPlan();
    const char* why = nullptr;
    if (!valid_schedule(s, &why) || !valid_costs(c, &why) || !valid_call(s, call, &why)) { plan->refused = why; return false; }
    if (p.experts != s.experts || p.owner.size() != size_t(kLayers) * size_t(s.experts)) { plan->refused = "the placement is not for this schedule"; return false; }
    const int band = band_of(call.layer);
    const uint64_t bytes = record_bytes(s, call.layer);
    // 112 * bytes * 1e9 must stay below 2^63, so that every price and every sum of prices fits.
    if (bytes > kMaxPricedRecordBytes) { plan->refused = "a record is too large to be priced"; return false; }
    plan->layer = call.layer; plan->width = call.width; plan->cpu_teams = c.cpu_teams; plan->stage_slots = c.stage_slots; plan->rec_bytes = bytes;
    const int n = int(call.act.size());
    plan->jobs.assign(size_t(n), Job());
    std::vector<int> cold, cpu_list, on_rank[kRanks];
    for (int i = 0; i < n; ++i) {
        const int owner = p.owner_of(call.layer, call.act[size_t(i)].expert);
        Job& j = plan->jobs[size_t(i)];
        if (owner >= 0 && owner < kRanks) {
            j.site = int8_t(owner); j.hot = true;
            plan->hot_ns[owner] += uint64_t(popcount8(call.act[size_t(i)].rows)) * c.dev_row_ns[band];
            plan->queue[owner].push_back(i);
        } else if (owner != -1) {
            *plan = LayerPlan(); plan->refused = "the placement names a rank that does not exist"; return false;
        } else {
            ++plan->cold;
            j.eligible = popcount8(call.act[size_t(i)].rows) == 1 && c.cpu_row_ns[band] != 0 && c.cpu != CpuPolicy::None &&
                         cpu_eligible(c, call.layer, call.act[size_t(i)].expert);
            plan->eligible_cold += j.eligible;
            cold.push_back(i);
        }
    }
    if (c.cpu == CpuPolicy::RankBlind) {
        std::vector<int> rest;
        for (int i : cold)
            if (plan->jobs[size_t(i)].eligible && int(cpu_list.size()) < c.cpu_max_jobs) cpu_list.push_back(i);
            else rest.push_back(i);
        cold.swap(rest);
    }
    bool gamma = !cpu_list.empty();
    auto comp_of = [&](int i) { return uint64_t(popcount8(call.act[size_t(i)].rows)) * c.dev_row_ns[band]; };
    std::stable_sort(cold.begin(), cold.end(), [&](int a, int b) { return popcount8(call.act[size_t(a)].rows) > popcount8(call.act[size_t(b)].rows); });
    auto line_of = [&](int r, bool g, std::vector<std::array<uint64_t, 4>>* times) {
        std::vector<uint64_t> cp, km;
        cp.reserve(on_rank[r].size()); km.reserve(on_rank[r].size());
        for (int i : on_rank[r]) { cp.push_back(copy_ns_of(c, r, bytes, g)); km.push_back(comp_of(i)); }
        return rank_line(plan->hot_ns[r], cp, km, c.stage_slots, times);
    };
    {   // earliest completion: keep each rank's timeline and try the next expert at its end
        std::vector<std::array<uint64_t, 4>> t[kRanks];
        for (int i : cold) {
            int best = 0;
            uint64_t best_end = 0;
            for (int r = 0; r < kRanks; ++r) {
                const size_t g = t[r].size();
                const uint64_t copy_end_prev = g ? t[r][g - 1][1] : 0, comp_end_prev = g ? t[r][g - 1][3] : plan->hot_ns[r];
                const uint64_t slot_free = g >= size_t(c.stage_slots) ? t[r][g - size_t(c.stage_slots)][3] : 0;
                const uint64_t ce = std::max(copy_end_prev, slot_free) + copy_ns_of(c, r, bytes, gamma);
                const uint64_t ke = std::max(ce, comp_end_prev) + comp_of(i);
                if (r == 0 || ke < best_end) { best = r; best_end = ke; }
            }
            const size_t g = t[best].size();
            const uint64_t copy_end_prev = g ? t[best][g - 1][1] : 0, comp_end_prev = g ? t[best][g - 1][3] : plan->hot_ns[best];
            const uint64_t slot_free = g >= size_t(c.stage_slots) ? t[best][g - size_t(c.stage_slots)][3] : 0;
            const uint64_t cs = std::max(copy_end_prev, slot_free), ce = cs + copy_ns_of(c, best, bytes, gamma), ks = std::max(ce, comp_end_prev);
            t[best].push_back({cs, ce, ks, ks + comp_of(i)});
            on_rank[best].push_back(i);
        }
    }
    auto price = [&](bool g, uint64_t cpu_jobs, uint64_t finish[kRanks + 1], int* critical) {
        uint64_t worst = 0;
        *critical = 0;
        for (int r = 0; r < kRanks; ++r) {
            finish[r] = line_of(r, g, nullptr).finish;
            if (finish[r] > worst) { worst = finish[r]; *critical = r; }
        }
        finish[kCpu] = cpu_finish_ns(c, band, cpu_jobs, bytes);
        if (finish[kCpu] > worst) { worst = finish[kCpu]; *critical = kCpu; }
        return worst;
    };
    uint64_t finish[kRanks + 1];
    int critical = 0;
    uint64_t makespan = price(gamma, cpu_list.size(), finish, &critical);
    if (c.cpu == CpuPolicy::CriticalRank) {
        while (int(cpu_list.size()) < c.cpu_max_jobs && critical != kCpu) {
            int at = -1;                                   // the last eligible expert in the critical rank's queue
            for (int k = int(on_rank[critical].size()) - 1; k >= 0; --k)
                if (plan->jobs[size_t(on_rank[critical][size_t(k)])].eligible) { at = k; break; }
            if (at < 0) break;
            const int job = on_rank[critical][size_t(at)], from = critical;
            on_rank[from].erase(on_rank[from].begin() + at);
            uint64_t trial[kRanks + 1];
            int trial_critical = 0;
            const uint64_t after = price(true, cpu_list.size() + 1, trial, &trial_critical);
            // Accepted only when the finish times, latest first, fall in dictionary order: the
            // makespan never rises, and a move that only breaks a tie between two late ranks is
            // not refused for leaving the makespan where it was.
            std::array<uint64_t, kRanks + 1> was, now;
            for (int r = 0; r <= kRanks; ++r) { was[size_t(r)] = finish[r]; now[size_t(r)] = trial[r]; }
            std::sort(was.begin(), was.end(), std::greater<uint64_t>());
            std::sort(now.begin(), now.end(), std::greater<uint64_t>());
            if (!(now < was)) { on_rank[from].insert(on_rank[from].begin() + at, job); break; }
            plan->moves.push_back(Move{job, from, makespan, after});
            cpu_list.push_back(job);
            gamma = true;
            makespan = after;
            critical = trial_critical;
            for (int r = 0; r <= kRanks; ++r) finish[r] = trial[r];
        }
    }
    plan->gamma_applied = gamma;
    for (int r = 0; r < kRanks; ++r) {
        const RankLine line = line_of(r, gamma, nullptr);
        plan->finish_ns[r] = line.finish; plan->copy_ns[r] = line.copy_ns; plan->overlapped_copy_ns[r] = line.overlapped_ns;
        if (line.finish > kMaxNs) { *plan = LayerPlan(); plan->refused = "a priced time is beyond the supported range"; return false; }
        for (int i : on_rank[r]) {
            Job& j = plan->jobs[size_t(i)];
            j.site = int8_t(r); j.copy_bytes = bytes;
            plan->queue[r].push_back(i);
            ++plan->copies[r]; plan->link_bytes[r] += bytes;
        }
        plan->runs[r] = plan->queue[r].size();
        for (size_t k = 0; k < plan->queue[r].size(); ++k) plan->jobs[size_t(plan->queue[r][k])].seq = int(k);
    }
    for (size_t k = 0; k < cpu_list.size(); ++k) {
        Job& j = plan->jobs[size_t(cpu_list[k])];
        j.site = int8_t(kCpu); j.seq = int(k);
        plan->queue[kCpu].push_back(cpu_list[k]);
    }
    plan->runs[kCpu] = cpu_list.size();
    plan->cpu_bytes = uint64_t(cpu_list.size()) * bytes;
    plan->finish_ns[kCpu] = cpu_finish_ns(c, band, cpu_list.size(), bytes);
    plan->makespan_ns = 0;
    for (int r = 0; r <= kRanks; ++r)
        if (plan->finish_ns[r] > plan->makespan_ns) { plan->makespan_ns = plan->finish_ns[r]; plan->critical = r; }
    if (plan->makespan_ns > kMaxNs) { *plan = LayerPlan(); plan->refused = "a priced time is beyond the supported range"; return false; }
    for (int r = 0; r < kRanks; ++r) plan->idle_tail_ns += plan->makespan_ns - plan->finish_ns[r];
    return true;
}

// ---------------------------------------------------------------------------------------------
// 5. Running a plan on generated records. This is a stand-in: "copy" writes a record's bytes
//    into a staging slot and "compute" folds them to one word a row. It exists so that the
//    queues, the K-slot ring, cancellation and the counters are exercised by real threads.
struct Bank {
    uint64_t seed = 0;
    void fill(const Schedule& s, int layer, int expert, uint8_t* dst) const {
        const uint64_t n = record_bytes(s, layer);
        uint64_t x = mix64(seed ^ (uint64_t(layer) << 40) ^ (uint64_t(expert) << 8));
        for (uint64_t i = 0; i < n; ++i) {
            if ((i & 7) == 0) x = mix64(x);
            dst[i] = uint8_t(x >> ((i & 7) * 8));
        }
    }
};

inline uint64_t row_result(const uint8_t* rec, uint64_t n, int layer, int expert, int row) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (uint64_t i = 0; i < n; ++i) h = (h ^ rec[i]) * 0x100000001B3ull;
    return mix64(h ^ (uint64_t(layer) << 48) ^ (uint64_t(expert) << 16) ^ uint64_t(row));
}

// The ordered return: results are folded by position in the call and by row, never by the
// order in which sites finished. The digest therefore cannot depend on placement or policy.
inline uint64_t ordered_digest(const LayerCall& call, const std::vector<uint64_t>& result) {
    uint64_t h = 0x6A09E667F3BCC908ull;
    for (size_t i = 0; i < call.act.size(); ++i)
        for (int j = 0; j < call.width; ++j)
            if ((call.act[i].rows >> j) & 1) h = mix64(h ^ result[i * size_t(kMaxWidth) + size_t(j)]);
    return h;
}

inline uint64_t reference_digest(const Schedule& s, const Bank& bank, const LayerCall& call) {
    std::vector<uint8_t> rec(size_t(record_bytes(s, call.layer)));
    std::vector<uint64_t> result(call.act.size() * size_t(kMaxWidth), 0);
    for (size_t i = 0; i < call.act.size(); ++i) {
        bank.fill(s, call.layer, call.act[i].expert, rec.data());
        for (int j = 0; j < call.width; ++j)
            if ((call.act[i].rows >> j) & 1) result[i * size_t(kMaxWidth) + size_t(j)] = row_result(rec.data(), rec.size(), call.layer, call.act[i].expert, j);
    }
    return ordered_digest(call, result);
}

// K staging slots of one rank. Record g uses slot g % K. A slot goes Free -> Copying -> Ready ->
// Computing -> Free, the same states and the same two rules as OverlapStageRing: a copy may not
// take a slot before the record that held it is computed, and a compute may not read a slot
// before its copy is committed.
class StageRing {
public:
    StageRing(int slots, size_t capacity) : slots_(slots), state_(size_t(slots), 0) {
        for (int i = 0; i < slots; ++i) buf_.emplace_back(capacity);
    }
    uint8_t* buffer(int g) { return buf_[size_t(g % slots_)].data(); }
    bool begin_copy(int g) {     // blocks until the slot is free; false after stop()
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stopped_ || state_[size_t(g % slots_)] == 0; });
        if (stopped_) return false;
        state_[size_t(g % slots_)] = 1;
        return true;
    }
    void commit_copy(int g) {
        std::lock_guard<std::mutex> lk(mu_);
        state_[size_t(g % slots_)] = 2;
        committed_ = g + 1;
        cv_.notify_all();
    }
    bool begin_compute(int g) {  // blocks until record g is committed; false when the producer ended before it
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return committed_ > g || producer_done_; });
        if (committed_ <= g) return false;
        state_[size_t(g % slots_)] = 3;
        return true;
    }
    void end_compute(int g) {
        std::lock_guard<std::mutex> lk(mu_);
        state_[size_t(g % slots_)] = 0;
        cv_.notify_all();
    }
    void stop() { std::lock_guard<std::mutex> lk(mu_); stopped_ = true; cv_.notify_all(); }
    void producer_done() { std::lock_guard<std::mutex> lk(mu_); producer_done_ = true; cv_.notify_all(); }

private:
    int slots_;
    std::vector<uint8_t> state_;
    std::vector<std::vector<uint8_t>> buf_;
    std::mutex mu_;
    std::condition_variable cv_;
    int committed_ = 0;
    bool stopped_ = false, producer_done_ = false;
};

// What the workers did, counted and named by the workers themselves.
struct ExecReport {
    uint64_t copies[kRanks] = {0, 0, 0, 0}, copied_bytes[kRanks] = {0, 0, 0, 0};
    uint64_t runs[kRanks + 1] = {0, 0, 0, 0, 0};
    uint64_t cpu_read_bytes = 0;
    std::vector<int> started[kRanks];          // job indices, in the order the rank started them
    std::vector<int> copied[kRanks];           // job indices, in the order the rank's link copied them
    std::vector<std::vector<int>> cpu_started; // one list a team
    int cpu_teams = 0, stage_slots = 0;
    const char* refused = nullptr;             // set when nothing ran
    std::vector<uint64_t> result;              // jobs * kMaxWidth
};

struct RunControl {
    std::atomic<bool>* cancel = nullptr;       // raised from outside: no expert and no copy starts after it is seen
    int64_t op_budget = -1;                    // at most this many experts start, over all sites; -1: no limit
};

// Runs `plan` with one thread a rank, one link thread for every rank that copies, and
// `cpu_teams` CPU threads. The team count must be the one the plan was priced with.
inline ExecReport run_plan(const Schedule& s, const Bank& bank, const LayerCall& call, const LayerPlan& plan, int cpu_teams, RunControl ctl = RunControl()) {
    ExecReport rep;
    rep.cpu_teams = cpu_teams;
    rep.stage_slots = plan.stage_slots;
    const char* why = nullptr;
    if (plan.refused) { rep.refused = "the plan was refused"; return rep; }
    if (!valid_schedule(s, &why) || !valid_call(s, call, &why)) { rep.refused = why; return rep; }
    if (cpu_teams != plan.cpu_teams || cpu_teams < 1 || cpu_teams > kMaxCpuTeams) { rep.refused = "the team count is not the one the plan was priced with"; return rep; }
    if (plan.layer != call.layer || plan.width != call.width || plan.jobs.size() != call.act.size() || plan.rec_bytes != record_bytes(s, call.layer) ||
        plan.stage_slots < 1 || plan.stage_slots > kMaxStageSlots) { rep.refused = "the plan is not for this call"; return rep; }
    {   // every job in exactly one queue, at its own position
        std::vector<uint8_t> seen(plan.jobs.size(), 0);
        size_t total = 0;
        for (int site = 0; site <= kRanks; ++site)
            for (size_t k = 0; k < plan.queue[site].size(); ++k, ++total) {
                const int i = plan.queue[site][k];
                if (i < 0 || size_t(i) >= plan.jobs.size() || seen[size_t(i)] || plan.jobs[size_t(i)].site != site || plan.jobs[size_t(i)].seq != int(k)) {
                    rep.refused = "the plan's queues do not name every expert once"; return rep;
                }
                seen[size_t(i)] = 1;
            }
        if (total != plan.jobs.size()) { rep.refused = "the plan's queues do not name every expert once"; return rep; }
    }
    rep.result.assign(call.act.size() * size_t(kMaxWidth), 0);
    rep.cpu_started.assign(size_t(cpu_teams), std::vector<int>());
    const size_t rec_bytes = size_t(plan.rec_bytes);
    std::atomic<bool> local_cancel{false};
    std::atomic<bool>& cancel = ctl.cancel ? *ctl.cancel : local_cancel;
    std::atomic<int64_t> budget{ctl.op_budget};
    const bool limited = ctl.op_budget >= 0;
    auto may_start = [&]() {
        if (cancel.load()) return false;
        if (limited && budget.fetch_sub(1) <= 0) { cancel.store(true); return false; }
        return true;
    };
    auto compute = [&](int i, const uint8_t* rec) {
        const Active& a = call.act[size_t(i)];
        for (int j = 0; j < call.width; ++j)
            if ((a.rows >> j) & 1) rep.result[size_t(i) * size_t(kMaxWidth) + size_t(j)] = row_result(rec, rec_bytes, call.layer, a.expert, j);
    };
    std::atomic<uint64_t> cpu_runs{0}, cpu_bytes{0};
    std::vector<std::thread> threads;
    for (int r = 0; r < kRanks; ++r)
        threads.emplace_back([&, r]() {
            std::vector<int> hot, cold;
            for (int i : plan.queue[r]) (plan.jobs[size_t(i)].hot ? hot : cold).push_back(i);
            StageRing ring(plan.stage_slots, rec_bytes);
            std::thread link;
            if (!cold.empty())
                link = std::thread([&]() {
                    for (size_t g = 0; g < cold.size(); ++g) {
                        if (cancel.load() || !ring.begin_copy(int(g))) break;
                        bank.fill(s, call.layer, call.act[size_t(cold[g])].expert, ring.buffer(int(g)));
                        rep.copied[r].push_back(cold[g]);
                        ++rep.copies[r];
                        rep.copied_bytes[r] += rec_bytes;
                        ring.commit_copy(int(g));
                    }
                    ring.producer_done();
                });
            std::vector<uint8_t> arena(rec_bytes);
            bool stopped = false;
            for (int i : hot) {
                if (!may_start()) { stopped = true; break; }
                rep.started[r].push_back(i);
                bank.fill(s, call.layer, call.act[size_t(i)].expert, arena.data());   // stands in for bytes already on the card
                compute(i, arena.data());
                ++rep.runs[r];
            }
            for (size_t g = 0; !stopped && g < cold.size(); ++g) {
                if (!ring.begin_compute(int(g))) break;
                if (!may_start()) break;   // the slot is NOT released: releasing it would let the link copy one record more than the slots allow
                rep.started[r].push_back(cold[g]);
                compute(cold[g], ring.buffer(int(g)));
                ++rep.runs[r];
                ring.end_compute(int(g));
            }
            ring.stop();
            if (link.joinable()) link.join();
        });
    for (int team = 0; team < cpu_teams; ++team)
        threads.emplace_back([&, team]() {
            std::vector<uint8_t> rec(rec_bytes);
            for (size_t k = size_t(team); k < plan.queue[kCpu].size(); k += size_t(cpu_teams)) {
                if (!may_start()) break;
                const int i = plan.queue[kCpu][k];
                rep.cpu_started[size_t(team)].push_back(i);
                bank.fill(s, call.layer, call.act[size_t(i)].expert, rec.data());      // a team reads the host record in place
                compute(i, rec.data());
                cpu_runs.fetch_add(1);
                cpu_bytes.fetch_add(rec_bytes);
            }
        });
    for (std::thread& t : threads) t.join();
    rep.runs[kCpu] = cpu_runs.load();
    rep.cpu_read_bytes = cpu_bytes.load();
    return rep;
}

// ---------------------------------------------------------------------------------------------
// 6. Settlement. Planned, executed, returned, discarded and actual stay separate:
//      planned_runs       == executed_runs + discarded_runs
//      executed_runs      == returned_runs + canceled_executed_runs
//      planned_copy_bytes == sum(link_bytes) + discarded_copy_bytes
//      planned_cpu_bytes  == cpu_bytes + canceled_cpu_bytes + discarded_cpu_bytes
//      canceled_bytes     <= sum(link_bytes)
//    link_bytes and cpu_bytes are ACTUAL: they come from the workers' report, record by record.
//    A dropped layer that is issued again is a reissued synthetic call. Nothing here is a
//    rollback of a token or of key-value state.
struct Stats {
    uint64_t layers = 0, committed_layers = 0, dropped_layers = 0, unreconciled_layers = 0;
    uint64_t planned_runs = 0, executed_runs = 0, returned_runs = 0, discarded_runs = 0, canceled_executed_runs = 0;
    uint64_t planned_copy_bytes = 0, discarded_copy_bytes = 0, canceled_bytes = 0;
    uint64_t link_bytes[kRanks] = {0, 0, 0, 0};
    uint64_t planned_cpu_bytes = 0, cpu_bytes = 0, canceled_cpu_bytes = 0, discarded_cpu_bytes = 0;
    uint64_t cpu_done = 0;
    uint64_t planned_ns = 0;      // (A) priced makespan of every layer that reached settle()
};

inline bool reconciled(const Stats& s) {
    const uint64_t links = s.link_bytes[0] + s.link_bytes[1] + s.link_bytes[2] + s.link_bytes[3];
    return s.planned_runs == s.executed_runs + s.discarded_runs && s.executed_runs == s.returned_runs + s.canceled_executed_runs &&
           s.planned_copy_bytes == links + s.discarded_copy_bytes && s.canceled_bytes <= links &&
           s.planned_cpu_bytes == s.cpu_bytes + s.canceled_cpu_bytes + s.discarded_cpu_bytes &&
           s.layers == s.committed_layers + s.dropped_layers + s.unreconciled_layers;
}

// commit = true: the layer ran to its end and its results are returned. Every planned expert
// and copy must be in the report, in queue order. commit = false: the layer was stopped and is
// dropped. The report may hold any prefix of each queue; a rank's link may be ahead of its
// card by at most the staging slots. Returns false when the report is refused.
inline bool settle(const LayerPlan& plan, const ExecReport& rep, bool commit, Stats* stats) {
    uint64_t planned = 0, planned_bytes = 0;
    for (int site = 0; site <= kRanks; ++site) planned += plan.runs[site];
    for (int r = 0; r < kRanks; ++r) planned_bytes += plan.link_bytes[r];
    ++stats->layers;
    stats->planned_runs += planned;
    stats->planned_copy_bytes += planned_bytes;
    stats->planned_cpu_bytes += plan.cpu_bytes;
    stats->planned_ns += plan.makespan_ns;
    bool ok = !plan.refused && !rep.refused && rep.cpu_teams == plan.cpu_teams && rep.stage_slots == plan.stage_slots &&
              rep.result.size() == plan.jobs.size() * size_t(kMaxWidth) && rep.cpu_started.size() == size_t(plan.cpu_teams);
    for (int r = 0; ok && r < kRanks; ++r) {
        const std::vector<int>& q = plan.queue[r];
        size_t hot = 0;
        while (hot < q.size() && plan.jobs[size_t(q[hot])].hot) ++hot;
        const size_t cold = q.size() - hot;
        const size_t started = rep.started[r].size(), copied = rep.copied[r].size();
        ok = started <= q.size() && copied <= cold && std::equal(rep.started[r].begin(), rep.started[r].end(), q.begin()) &&
             std::equal(rep.copied[r].begin(), rep.copied[r].end(), q.begin() + std::ptrdiff_t(hot)) &&
             rep.runs[r] == started && rep.copies[r] == copied && rep.copied_bytes[r] == uint64_t(copied) * plan.rec_bytes;
        if (!ok) break;
        const size_t started_cold = started > hot ? started - hot : 0;
        ok = copied >= started_cold && copied - started_cold <= size_t(plan.stage_slots);
        if (commit) ok = ok && started == q.size() && copied == cold;
    }
    uint64_t cpu_started = 0;
    for (int team = 0; ok && team < plan.cpu_teams; ++team) {
        const std::vector<int>& got = rep.cpu_started[size_t(team)];
        size_t k = size_t(team);
        for (size_t g = 0; ok && g < got.size(); ++g, k += size_t(plan.cpu_teams)) ok = k < plan.queue[kCpu].size() && got[g] == plan.queue[kCpu][k];
        if (commit) ok = ok && k >= plan.queue[kCpu].size();
        cpu_started += got.size();
    }
    ok = ok && rep.runs[kCpu] == cpu_started && rep.cpu_read_bytes == cpu_started * plan.rec_bytes;
    if (!ok) {   // the report is not believed: nothing it says is counted
        stats->discarded_runs += planned;
        stats->discarded_copy_bytes += planned_bytes;
        stats->discarded_cpu_bytes += plan.cpu_bytes;
        ++stats->unreconciled_layers;
        return false;
    }
    uint64_t ran = 0, moved = 0;
    for (int site = 0; site <= kRanks; ++site) ran += rep.runs[site];
    for (int r = 0; r < kRanks; ++r) { stats->link_bytes[r] += rep.copied_bytes[r]; moved += rep.copied_bytes[r]; }
    stats->executed_runs += ran;
    stats->discarded_runs += planned - ran;
    stats->discarded_copy_bytes += planned_bytes - moved;
    if (commit) {
        ++stats->committed_layers;
        stats->returned_runs += ran;
        stats->cpu_done += rep.runs[kCpu];
        stats->cpu_bytes += rep.cpu_read_bytes;
    } else {
        ++stats->dropped_layers;
        stats->canceled_executed_runs += ran;
        stats->canceled_bytes += moved;
        stats->canceled_cpu_bytes += rep.cpu_read_bytes;
        stats->discarded_cpu_bytes += plan.cpu_bytes - rep.cpu_read_bytes;
    }
    return true;
}

}  // namespace k31_mixed_sched
