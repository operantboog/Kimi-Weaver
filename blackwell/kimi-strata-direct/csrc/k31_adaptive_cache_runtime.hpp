// Kimi K3.1 adaptive expert cache and L -> L+1 prefetch: the runtime adapter around #180.
//
// Header-only C++17 (also C++20), host only. k31_strata_backend.cu includes it through the
// k31_adaptive_cache_wire block (review/kimi-adaptive-cache-backend-wire). It is default off.
// With K31_STRATA_ADAPTIVE_CACHE unset or "0", from_env() returns Status::kOff and the backend
// keeps its inherited promotion rule (decayed CRF with a margin, in promotion_slot()). Any value
// other than unset, "0" or "1" is refused (Status::kRefused, fail closed: the caller stops the
// launch).
//
//   K31_STRATA_ADAPTIVE_CACHE     unset | 0 | 1    1: the adapter picks every promotion victim
//   K31_STRATA_ADAPTIVE_PREFETCH  unset | 0 | 1    1: L -> L+1 prefetch from the previous step
//                                                  (needs K31_STRATA_ADAPTIVE_CACHE=1)
//   K31_STRATA_ADAPTIVE_POLICY    unset | lru | pacer | specmd | wreuse   (unset: wreuse)
//
// What it adds to k31_adaptive_cache_policy.hpp (#180), whose types and policies it reuses:
//   1. Slot ranges. Every (rank, layer) owns one slot range, either the engine's own
//      layer_beg/layer_end (make_ranges) or a certified #187 plan (from_plan, which reproduces
//      k31_hetero_slot_override::layer_slots()). A victim, an admission and a prefetch copy land
//      only inside the range of the record's layer. make_pool() gives every layer of a rank the
//      same range [0, slots): that is #180's per-rank pool, used for the parity replays.
//   2. Protection. A slot is never chosen when it (a) was read in the current layer (#180's pin),
//      (b) holds an expert that the current layer of the current step names in its demand, on any
//      rank (the backend's uniq_pos_of guard; Config::protect_demand), (c) is a frozen seed, i.e. a
//      record with no host copy (direct_fixed() in the backend; seed(..., frozen = true)), (d) holds
//      a prefetch copy that is still in flight (until copy_done()), or (e) is a protected prefetch
//      slot before its target layer, or younger than min_dwell layer epochs (#180's rules).
//   3. A two-phase call that fits the backend's promotion_slot(g) lambda: victim() only looks
//      (any number of ranks may be asked for the same miss), miss() commits on the rank that got
//      the record. hit(), begin_layer() and end_layer() keep the mirror of the arena in step.
//   4. A sticky fall-back. A call that is out of range, out of order, or that contradicts the
//      mirror (a hit on a record the adapter does not hold, a slot outside the layer's range)
//      changes nothing, marks that rank degraded and returns kInherit; from then on every call
//      for that rank returns kInherit and the backend runs its inherited rule. Other ranks go on.
//
// Parity: with make_pool(), Config::protect_demand = false and no frozen seeds, process_layer()
// makes the same decisions, counters, events and trajectory digests as #180's process_layer().
// review/kimi-adaptive-cache-runtime checks this on #187's fixture-6step.t and in-process.
//
// Wiring (k31_strata_backend.cu; decode and verify only, as #186; see k31_adaptive_cache_wire):
//
//   // once, after layer_beg/layer_end, full_slots_by_rank and the seeds are known
//   namespace acr = k31_adaptive_cache_runtime;
//   static acr::Runtime adaptive;                                  // 2,875,776 B, static storage
//   const auto sw = acr::from_env();
//   if (sw.status == acr::Status::kRefused) { fprintf(stderr, "[K31-Strata ADAPTIVE] %s\n", sw.why); std::abort(); }
//   if (sw.status == acr::Status::kOn) {
//       acr::Geometry geo; const int* beg[4]; const int* end[4]; uint32_t arena[4];
//       for (int g = 0; g < 4; ++g) { beg[g] = gpus_[g].layer_beg.data(); end[g] = gpus_[g].layer_end.data();
//                                     arena[g] = uint32_t(gpus_[g].n_cache_slots); }
//       if (!acr::make_ranges(beg, end, K31_MOE_LAYERS, arena, &geo, &why) || !adaptive.init(acr::config_for(sw), geo, &why)) abort();
//       for every seeded slot: adaptive.seed(g, slot, il, slot_exp[slot], direct_fixed(il, slot_exp[slot]), &why);
//   }
//   // per verify step and routed layer il (step += 1 when il == 1):
//   adaptive.begin_layer(g, step, il, demand, n, &why)               // each rank g, demand of the whole layer
//   adaptive.hit(g, il, e, tokens)                                   // each hot hit, on its rank
//   promotion_slot(g):  if (adaptive.on()) { const int v = adaptive.victim(g, il, e, tokens);
//                                            if (v != acr::kInherit) return v; }   // else: inherited code
//   after placement:    adaptive.miss(g, il, e, tokens, promote_slot)              // kBypass when not promoted
//   after the layer:    n_copy = adaptive.end_layer(g, nullptr, 0, copies, acr::kMaxPrefetch);  // enqueue copies
//   copy event done:    adaptive.copy_done(g, slot)
//   engine re-seeds il: adaptive.clear_layer(g, il, &why), then adaptive.resync(g, slot, il, e, fixed, &why)
//                       for every record the arena now holds in il's range (between layers)
//
// With the switch on, the wire also drops the inherited CRF floor and the one-promotion cap for
// layers the adapter handles; with it off, none of the lines above runs.
//
// Memory and threads: nothing here allocates, throws or locks. A Runtime is 2,875,776 B (x86-64); put it in
// static storage. Per-rank state is written only by calls for that rank. The key table (where a
// record lives, its reuse score, its last eviction) is shared: calls for different ranks may run on
// different threads only when they never name the same (layer, expert), as under #180's owner rule;
// the backend's planning loop calls from one thread. The only cross-thread writes are relaxed totals.
//
// Labels used by the review package:
//   (A) proposed synthetic model: the policies, the replays and every rate they report.
//   (B) installed engine arithmetic read from source text: 92 routed layers, 616 or 896 experts,
//       4 ranks, the 8,515,584 B record, per-layer slot ranges, frozen full-width seeds, the
//       inherited promotion rule.
//   (C) measured device evidence: none.
#pragma once

#include "k31_adaptive_cache_policy.hpp"
#include "k31_hetero_slot_override.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace k31_adaptive_cache_runtime {

namespace aci = k31_adaptive_cache;
namespace hso = k31_hetero_slot_override;

using aci::Counters;
using aci::Demand;
using aci::Event;
using aci::EventSink;
using aci::LayerResult;
using aci::Outcome;
using aci::Owner;
using aci::Policy;
using aci::Prefetch;

constexpr int kRanks = aci::kRanks;
constexpr int kLayers = aci::kLayers;
constexpr int kMaxExperts = aci::kMaxExperts;
constexpr int kMaxDemand = aci::kMaxDemand;
constexpr int kMaxSlots = aci::kMaxSlots;
constexpr int kMaxPrefetch = aci::kMaxPrefetch;
constexpr int kMaxWidth = aci::kMaxWidth;
constexpr uint32_t kKeys = aci::kKeys;
constexpr uint32_t kMaxStep = aci::kMaxStep;
constexpr int kExpertWords = kMaxExperts / 64;
constexpr int kBypass = -1;                       // no slot: the record streams once from the host
constexpr int kInherit = -2;                      // the adapter is off or degraded: use the inherited rule
constexpr const char* kEnvCache = "K31_STRATA_ADAPTIVE_CACHE";
constexpr const char* kEnvPrefetch = "K31_STRATA_ADAPTIVE_PREFETCH";
constexpr const char* kEnvPolicy = "K31_STRATA_ADAPTIVE_POLICY";
static_assert(kMaxExperts % 64 == 0, "expert bit words");
static_assert(uint32_t(kMaxSlots) == hso::kMaxRankSlots, "policy and override slot limits must agree");
static_assert(kMaxSlots <= UINT16_MAX, "exclusive slot endpoints must fit in uint16_t");
static_assert(kRanks - 1 <= (INT32_MAX >> 16), "packed locations must leave the sign bit clear");

// ---------------------------------------------------------------------------------------------
// 1. Switches.
enum class Status : uint8_t { kOff = 0, kOn = 1, kRefused = 2 };

struct Switches {
    Status status = Status::kOff;
    bool cache = false;
    bool prefetch = false;
    Policy policy = Policy::WReuse;
    const char* why = "off";                      // a fixed string
};

namespace detail {

inline bool same(const char* a, const char* b) noexcept {
    for (; *a && *a == *b; ++a, ++b) {}
    return *a == *b;
}

// Unset is 0. Only the exact bytes "0" and "1" are values; anything else (empty, spaces, "01",
// "true") is refused.
inline bool switch_value(const char* v, bool* out) noexcept {
    if (v == nullptr) { *out = false; return true; }
    if (same(v, "0")) { *out = false; return true; }
    if (same(v, "1")) { *out = true; return true; }
    return false;
}

inline Switches refused(const char* why) noexcept {
    Switches s;
    s.status = Status::kRefused;
    s.why = why;
    return s;
}

}  // namespace detail

inline Switches parse_switches(const char* cache, const char* prefetch, const char* policy) noexcept {
    bool c = false, p = false;
    if (!detail::switch_value(cache, &c)) return detail::refused("K31_STRATA_ADAPTIVE_CACHE must be unset, 0 or 1");
    if (!detail::switch_value(prefetch, &p)) return detail::refused("K31_STRATA_ADAPTIVE_PREFETCH must be unset, 0 or 1");
    Policy pol = Policy::WReuse;
    if (policy != nullptr) {
        if (detail::same(policy, "lru")) pol = Policy::Lru;
        else if (detail::same(policy, "pacer")) pol = Policy::Pacer;
        else if (detail::same(policy, "specmd")) pol = Policy::SpecMd;
        else if (detail::same(policy, "wreuse")) pol = Policy::WReuse;
        else return detail::refused("K31_STRATA_ADAPTIVE_POLICY must be unset, lru, pacer, specmd or wreuse");
    }
    if (p && !c) return detail::refused("K31_STRATA_ADAPTIVE_PREFETCH=1 needs K31_STRATA_ADAPTIVE_CACHE=1");
    Switches s;
    s.policy = pol;
    if (!c) return s;                             // off; a valid policy alone changes nothing
    s.status = Status::kOn;
    s.cache = true;
    s.prefetch = p;
    s.why = "ok";
    return s;
}

inline Switches from_env() noexcept {
    return parse_switches(std::getenv(kEnvCache), std::getenv(kEnvPrefetch), std::getenv(kEnvPolicy));
}

// ---------------------------------------------------------------------------------------------
// 2. Slot geometry: one range a rank and a layer.
struct Geometry {
    int layers = 0;                               // routed layers, 1..92
    bool pooled = false;                          // every layer of a rank shares [0, arena)
    uint32_t arena[kRanks] = {0, 0, 0, 0};        // slots of a rank's arena; every range ends at or below it
    uint16_t beg[kRanks][kLayers + 1] = {};       // by layer, from 1
    uint16_t end[kRanks][kLayers + 1] = {};
};

// #180's per-rank pool: every layer of rank r uses slots [0, slots[r]).
inline bool make_pool(const uint32_t slots[kRanks], int layers, Geometry* g, const char** why) noexcept {
    *g = Geometry{};
    if (layers < 1 || layers > kLayers) { *why = "layers must be between 1 and 92"; return false; }
    for (int r = 0; r < kRanks; ++r)
        if (slots[r] > uint32_t(kMaxSlots)) { *why = "a rank asks for more than 16384 slots"; return false; }
    g->layers = layers;
    g->pooled = true;
    for (int r = 0; r < kRanks; ++r) {
        g->arena[r] = slots[r];
        for (int il = 1; il <= layers; ++il) { g->beg[r][il] = 0; g->end[r][il] = uint16_t(slots[r]); }
    }
    return true;
}

// The engine's own ranges: beg[r][il], end[r][il] for il in 1..layers (index 0 is not read), as
// gpus_[r].layer_beg / layer_end. Ranges of one rank must not overlap and must fit its arena.
inline bool make_ranges(const int* const beg[kRanks], const int* const end[kRanks], int layers, const uint32_t arena[kRanks],
                        Geometry* g, const char** why) noexcept {
    *g = Geometry{};
    if (layers < 1 || layers > kLayers) { *why = "layers must be between 1 and 92"; return false; }
    for (int r = 0; r < kRanks; ++r) {
        if (beg[r] == nullptr || end[r] == nullptr) { *why = "a rank has no range table"; return false; }
        if (arena[r] > uint32_t(kMaxSlots)) { *why = "a rank's arena has more than 16384 slots"; return false; }
        for (int il = 1; il <= layers; ++il) {
            const int b = beg[r][il], e = end[r][il];
            if (b < 0 || e < b || uint32_t(e) > arena[r]) { *why = "a layer's range is not inside its rank's arena"; return false; }
        }
        for (int a = 1; a <= layers; ++a) {
            if (beg[r][a] == end[r][a]) continue;
            for (int c = a + 1; c <= layers; ++c) {
                if (beg[r][c] == end[r][c]) continue;
                if (beg[r][a] < end[r][c] && beg[r][c] < end[r][a]) { *why = "two layers of a rank share a slot"; return false; }
            }
        }
    }
    g->layers = layers;
    for (int r = 0; r < kRanks; ++r) {
        g->arena[r] = arena[r];
        for (int il = 1; il <= layers; ++il) { g->beg[r][il] = uint16_t(beg[r][il]); g->end[r][il] = uint16_t(end[r][il]); }
    }
    return true;
}

// A certified #187 plan: each rank's layers in order, each layer_slots() wide, from slot 0.
inline bool from_plan(const hso::Plan& p, Geometry* g, const char** why) noexcept {
    *g = Geometry{};
    if (!p.on) { *why = "the plan is off"; return false; }
    if (p.ranks != kRanks) { *why = "the plan does not have 4 ranks"; return false; }
    if (p.layers < 1 || p.layers > kLayers) { *why = "the plan's layers are outside 1..92"; return false; }
    g->layers = p.layers;
    for (int r = 0; r < kRanks; ++r) {
        uint32_t at = 0;
        for (int il = 1; il <= p.layers; ++il) {
            const int n = hso::layer_slots(p, r, il);
            if (n < 0 || at + uint32_t(n) > uint32_t(kMaxSlots)) { *g = Geometry{}; *why = "the plan's layer slots do not fit 16384"; return false; }
            g->beg[r][il] = uint16_t(at);
            at += uint32_t(n);
            g->end[r][il] = uint16_t(at);
        }
        if (at != p.rank_total[r]) { *g = Geometry{}; *why = "the plan's layer slots do not add up to its rank total"; return false; }
        g->arena[r] = at;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// 3. Configuration. The fields and ranges of #180's Config, without the capacity fields (the
//    geometry carries the slots; #187's admit() guards the card), plus protect_demand.
struct Config {
    Policy policy = Policy::WReuse;
    Prefetch prefetch = Prefetch::Off;
    int experts = 616;                            // experts a layer, 16..896
    int prefetch_cap = 16;                        // predicted experts a rank and layer, 1..64
    int gate_pct = 70;                            // shadow precision needed to issue copies, 0..100
    uint32_t gate_warmup = 64;                    // predictions scored before the gate applies
    bool protect_prefetch = true;                 // a copy is held until its target layer (Pacer: always)
    bool protect_demand = true;                   // never evict an expert the current layer names
    uint32_t min_dwell = 0;                       // layer epochs a new slot is held, 0..1,000,000
    int pacer_window = 32;                        // steps, 1..64
    int wreuse_half_life = 8;                     // steps, 1..64
    int wreuse_min_tokens = 2;                    // tokens that make a miss always admissible, 1..8
    uint64_t record_B = aci::kRecordB;            // bytes counted a miss or a copy
    Owner owner = Owner::Hash;                    // process_layer() only: which rank reads an expert
};

inline Config config_for(const Switches& s) noexcept {
    Config c;
    c.policy = s.policy;
    c.prefetch = s.prefetch ? Prefetch::Prev : Prefetch::Off;
    return c;
}

inline bool valid_config(const Config& c, const char** why) noexcept {
    if (int(c.policy) > 3) { *why = "unknown policy"; return false; }
    if (int(c.prefetch) > 2) { *why = "unknown prefetch mode"; return false; }
    if (int(c.owner) > 1) { *why = "unknown owner rule"; return false; }
    if (c.experts < aci::kTopK || c.experts > kMaxExperts) { *why = "experts a layer must be between 16 and 896"; return false; }
    if (c.record_B == 0 || c.record_B > (uint64_t(1) << 32)) { *why = "the record must have between 1 and 2^32 bytes"; return false; }
    if (c.prefetch_cap < 1 || c.prefetch_cap > kMaxPrefetch) { *why = "the prefetch cap must be between 1 and 64"; return false; }
    if (c.gate_pct < 0 || c.gate_pct > 100) { *why = "the gate must be between 0 and 100 percent"; return false; }
    if (c.gate_warmup > 1000000u) { *why = "the gate warm-up is above 1,000,000 predictions"; return false; }
    if (c.min_dwell > 1000000u) { *why = "the dwell is above 1,000,000 layer epochs"; return false; }
    if (c.pacer_window < 1 || c.pacer_window > 64) { *why = "the Pacer window must be between 1 and 64 steps"; return false; }
    if (c.wreuse_half_life < 1 || c.wreuse_half_life > 64) { *why = "the reuse half-life must be between 1 and 64 steps"; return false; }
    if (c.wreuse_min_tokens < 1 || c.wreuse_min_tokens > kMaxWidth) { *why = "the reuse token threshold must be between 1 and 8"; return false; }
    return true;
}

inline bool valid_geometry(const Geometry& g, const char** why) noexcept {
    if (g.layers < 1 || g.layers > kLayers) { *why = "the geometry has no layers"; return false; }
    for (int r = 0; r < kRanks; ++r) {
        if (g.arena[r] > uint32_t(kMaxSlots)) { *why = "a rank's arena has more than 16384 slots"; return false; }
        for (int il = 1; il <= g.layers; ++il)
            if (g.beg[r][il] > g.end[r][il] || g.end[r][il] > g.arena[r]) { *why = "a layer's range is not inside its rank's arena"; return false; }
        if (g.pooled) continue;
        for (int a = 1; a <= g.layers; ++a) {
            if (g.beg[r][a] == g.end[r][a]) continue;
            for (int c = a + 1; c <= g.layers; ++c)
                if (g.beg[r][c] != g.end[r][c] && g.beg[r][a] < g.end[r][c] && g.beg[r][c] < g.end[r][a]) {
                    *why = "two layers of a rank share a slot";
                    return false;
                }
        }
    }
    return true;
}

// #180's owner rule, for process_layer() and the replays.
inline int owner_of(Owner o, int layer, int expert) noexcept {
    if (o == Owner::Modulo) return expert % kRanks;
    return int(aci::mix64((uint64_t(uint32_t(layer)) << 32) | uint32_t(expert)) & 3u);
}

struct Copy {
    int slot = -1;                                // where the record goes
    int layer = 0;                                // the record's layer (the next layer)
    int expert = 0;
};

// ---------------------------------------------------------------------------------------------
// 4. A rank's state. Every array is fixed size.
struct alignas(64) RankState {
    // slot table
    int32_t key[kMaxSlots];
    uint32_t born[kMaxSlots];
    uint32_t used_epoch[kMaxSlots];
    uint32_t used_step[kMaxSlots];
    uint32_t protect_until[kMaxSlots];
    uint32_t win_step[kMaxSlots];
    uint64_t win[kMaxSlots];
    uint64_t clock[kMaxSlots];
    uint8_t prefetched[kMaxSlots];
    uint8_t frozen[kMaxSlots];
    uint8_t inflight[kMaxSlots];
    // previous step's own reads of each layer, for Prefetch::Prev
    uint16_t prev_e[kLayers][kMaxDemand];
    uint8_t prev_tok[kLayers][kMaxDemand];
    uint8_t prev_n[kLayers];
    // predictions waiting for their target layer
    int32_t pend_key[kMaxPrefetch];
    int16_t pend_slot[kMaxPrefetch];
    int pend_n;
    uint32_t pend_epoch;
    uint32_t gate_pred, gate_correct;
    // the open layer
    uint64_t demanded[kExpertWords];              // experts the layer's demand names, on any rank
    uint16_t own_e[kMaxDemand];                   // this rank's reads in the layer
    uint8_t own_tok[kMaxDemand];
    int own_n;
    uint32_t layer_hits, layer_misses;
    bool layer_open;
    // position
    uint32_t cur_step;
    int cur_layer;
    uint32_t epoch;
    bool started;
    uint64_t tick;
    // fall-back
    bool degraded;
    const char* degraded_why;
    uint64_t fallbacks;                           // calls answered with kInherit / false after degrading
    Counters n;
};

struct Runtime {
    Config cfg;
    Geometry geo;
    bool ready = false;
    EventSink sink = nullptr;
    void* sink_ctx = nullptr;
    RankState rank[kRanks];
    // key table, shared by the ranks: (rank << 16 | slot) or -1, and #180's per-record WReuse
    // score and last eviction
    int32_t where[kKeys];
    uint32_t score[kKeys];
    uint32_t score_period[kKeys];
    uint32_t evicted_at[kKeys];
    std::atomic<uint64_t> total_misses{0};        // shared, relaxed
    std::atomic<uint64_t> total_accesses{0};

    // Refuses a bad configuration or geometry and leaves the runtime off.
    bool init(const Config& c, const Geometry& g, const char** why) noexcept {
        ready = false;
        if (!valid_config(c, why) || !valid_geometry(g, why)) return false;
        cfg = c;
        geo = g;
        if (cfg.policy == Policy::Pacer) cfg.protect_prefetch = true;
        for (uint32_t k = 0; k < kKeys; ++k) { where[k] = -1; score[k] = 0; score_period[k] = 0; evicted_at[k] = 0; }
        for (int r = 0; r < kRanks; ++r) reset_rank(r);
        total_misses.store(0, std::memory_order_relaxed);
        total_accesses.store(0, std::memory_order_relaxed);
        ready = true;
        return true;
    }

    bool on() const noexcept { return ready; }
    bool degraded(int r) const noexcept { return r >= 0 && r < kRanks && rank[r].degraded; }
    const char* degraded_why(int r) const noexcept { return degraded(r) ? rank[r].degraded_why : "ok"; }
    uint64_t fallbacks(int r) const noexcept { return r >= 0 && r < kRanks ? rank[r].fallbacks : 0; }
    const Counters& counters(int r) const noexcept { return rank[r].n; }
    void set_sink(EventSink s, void* ctx) noexcept { sink = s; sink_ctx = ctx; }

    // Locations use the low 16 bits for a rank-local slot. Absent records stay -1.
    static constexpr int32_t pack_location(int r, int slot) noexcept {
        return r < 0 || slot < 0 ? -1 : (int32_t(r) << 16) | slot;
    }
    static constexpr int location_rank(int32_t w) noexcept { return w < 0 ? -1 : w >> 16; }
    static constexpr int location_slot(int32_t w) noexcept { return w < 0 ? -1 : w & 0xFFFF; }

    static uint32_t epoch_of(uint32_t step, int layer) noexcept { return step * uint32_t(kLayers) + uint32_t(layer); }
    static int32_t key_of(int layer, int expert) noexcept { return int32_t((layer - 1) * kMaxExperts + expert); }
    static int layer_of_key(int32_t key) noexcept { return int(key / kMaxExperts) + 1; }
    int range_beg(int r, int layer) const noexcept { return geo.beg[r][layer]; }
    int range_end(int r, int layer) const noexcept { return geo.end[r][layer]; }

    // Before the first layer: a record the engine already holds in `slot`. A frozen seed has no
    // host copy and is never evicted.
    bool seed(int r, int slot, int layer, int expert, bool frozen_seed, const char** why) noexcept {
        if (!ready) { *why = "the runtime is off"; return false; }
        if (r < 0 || r >= kRanks) { *why = "no such rank"; return false; }
        RankState& s = rank[r];
        if (s.degraded) { *why = s.degraded_why; return false; }
        if (s.started) return degrade(s, why, "seeds must come before the first layer");
        return enter(s, r, slot, layer, expert, frozen_seed, why);
    }

    // The engine re-seeded or invalidated `layer` behind the adapter: forgets every record rank r
    // holds in the layer's range, copies in flight included (the engine settles them first), and
    // the slots its pending predictions named there. resync() then enters what the arena holds
    // now. Needs no open layer on the rank. A degraded rank is cleared too and stays degraded.
    bool clear_layer(int r, int layer, const char** why) noexcept {
        if (!ready) { *why = "the runtime is off"; return false; }
        if (r < 0 || r >= kRanks) { *why = "no such rank"; return false; }
        RankState& s = rank[r];
        if (layer < 1 || layer > geo.layers) return degrade(s, why, "a cleared layer is out of range");
        if (s.layer_open) return degrade(s, why, "a layer was cleared while one was open");
        const int lo = range_beg(r, layer), hi = range_end(r, layer);
        for (int i = lo; i < hi; ++i) {
            const int32_t k = s.key[i];
            if (k >= 0 && where[k] == pack_location(r, i)) where[k] = -1;
            s.key[i] = -1; s.born[i] = 0; s.used_epoch[i] = 0; s.used_step[i] = 0; s.protect_until[i] = 0;
            s.win_step[i] = 0; s.win[i] = 0; s.clock[i] = 0; s.prefetched[i] = 0; s.frozen[i] = 0; s.inflight[i] = 0;
        }
        for (int i = 0; i < s.pend_n; ++i)
            if (s.pend_slot[i] >= lo && s.pend_slot[i] < hi) s.pend_slot[i] = -1;
        return true;
    }

    // After clear_layer(): a record the engine now holds in `slot`, entered as seed() enters one,
    // between layers. Born at the rank's current epoch, so the dwell floor applies as to a seed.
    bool resync(int r, int slot, int layer, int expert, bool frozen_seed, const char** why) noexcept {
        if (!ready) { *why = "the runtime is off"; return false; }
        if (r < 0 || r >= kRanks) { *why = "no such rank"; return false; }
        RankState& s = rank[r];
        if (s.degraded) { *why = s.degraded_why; return false; }
        if (s.layer_open) return degrade(s, why, "a record was re-synced while a layer was open");
        if (!enter(s, r, slot, layer, expert, frozen_seed, why)) return false;
        s.born[slot] = s.epoch;
        return true;
    }

    // Opens rank r's part of one layer. `d` is the whole layer's demand (every rank), strictly
    // ascending by expert, as #180's Demand.
    bool begin_layer(int r, uint32_t step, int layer, const Demand* d, int n, const char** why) noexcept {
        if (!ready) { *why = "the runtime is off"; return false; }
        if (r < 0 || r >= kRanks) { *why = "no such rank"; return false; }
        RankState& s = rank[r];
        if (s.degraded) { ++s.fallbacks; *why = s.degraded_why; return false; }
        if (s.layer_open) return degrade(s, why, "a layer was opened before the last one was closed");
        if (step >= kMaxStep) return degrade(s, why, "the step is at or above 2^24");
        if (layer < 1 || layer > geo.layers) return degrade(s, why, "the layer is outside 1..layers");
        if (s.started && (step < s.cur_step || (step == s.cur_step && layer <= s.cur_layer)))
            return degrade(s, why, "layers must come in order, step by step");
        if (n < 0 || n > kMaxDemand || (n > 0 && d == nullptr)) return degrade(s, why, "a layer names between 0 and 128 experts");
        for (int i = 0; i < n; ++i) {
            if (int(d[i].expert) >= cfg.experts) return degrade(s, why, "an expert is out of range");
            if (d[i].mask == 0) return degrade(s, why, "an expert has no verify position");
            if (i && d[i].expert <= d[i - 1].expert) return degrade(s, why, "experts must be strictly ascending");
        }
        s.started = true;
        s.cur_step = step;
        s.cur_layer = layer;
        s.epoch = epoch_of(step, layer);
        for (int w = 0; w < kExpertWords; ++w) s.demanded[w] = 0;
        for (int i = 0; i < n; ++i) s.demanded[d[i].expert >> 6] |= uint64_t(1) << (d[i].expert & 63);
        s.own_n = 0;
        s.layer_hits = s.layer_misses = 0;
        s.layer_open = true;
        return true;
    }

    // A hot hit on rank r: returns the record's slot, or kInherit when the adapter is off or
    // degraded, or when it does not hold the record on that rank (then it degrades).
    int hit(int r, int layer, int expert, int tokens) noexcept {
        RankState* sp = rank_for_call(r, layer, expert, tokens);
        if (!sp) return kInherit;
        RankState& s = *sp;
        const int32_t k = key_of(layer, expert);
        const int32_t w = where[k];
        if (location_rank(w) != r) { const char* why; degrade(s, &why, "a hit names a record the adapter does not hold on that rank"); return kInherit; }
        const int slot = location_slot(w);
        ++s.n.accesses;
        add_score(k, s.cur_step, tokens);
        ++s.n.hits; ++s.layer_hits;
        Outcome o = Outcome::Hit;
        if (s.prefetched[slot]) { s.prefetched[slot] = 0; ++s.n.pf_useful; o = Outcome::PrefetchHit; }
        mark_read(s, slot, s.cur_step, s.epoch);
        note(s, (uint64_t(uint32_t(k)) << 24) | (uint64_t(o) << 16) | uint64_t(slot));
        emit(s.cur_step, layer, r, expert, o, slot, -1);
        push_own(s, expert, tokens);
        return slot;
    }

    // Where a miss of (layer, expert) read by `tokens` positions would go on rank r: a slot of the
    // layer's range, kBypass (stream once, keep the cache), or kInherit. Changes nothing (except
    // that a bad call degrades the rank). The record must not be resident anywhere.
    int victim(int r, int layer, int expert, int tokens) noexcept {
        RankState* sp = rank_for_call(r, layer, expert, tokens);
        if (!sp) return kInherit;
        RankState& s = *sp;
        const int32_t k = key_of(layer, expert);
        if (where[k] >= 0) { const char* why; degrade(s, &why, "a miss names a resident record"); return kInherit; }
        uint32_t vscore = 0;
        const int v = choose_victim(s, s.cur_step, s.cur_layer, s.epoch, layer, r, &vscore);
        if (v < 0) return kBypass;
        if (cfg.policy == Policy::WReuse && s.key[v] >= 0 && tokens < cfg.wreuse_min_tokens) {
            const uint32_t now = decayed_score(k, s.cur_step);
            const uint32_t after = now > 0xFFFFFFFFu - uint32_t(tokens) ? 0xFFFFFFFFu : now + uint32_t(tokens);
            if (!(after > vscore)) return kBypass;
        }
        return v;
    }

    // Commits a miss on rank r: `slot` is a victim() answer for this rank (or kBypass when the
    // record was not promoted). A slot outside the layer's range, a protected slot or a resident
    // record changes nothing and degrades the rank.
    bool miss(int r, int layer, int expert, int tokens, int slot) noexcept {
        RankState* sp = rank_for_call(r, layer, expert, tokens);
        if (!sp) return false;
        RankState& s = *sp;
        const char* why;
        const int32_t k = key_of(layer, expert);
        if (where[k] >= 0) return degrade(s, &why, "a miss names a resident record");
        if (slot != kBypass) {
            if (slot < range_beg(r, layer) || slot >= range_end(r, layer)) return degrade(s, &why, "a promotion slot is outside its layer's range");
            if (s.key[slot] >= 0 && !evictable(s, slot, s.epoch)) return degrade(s, &why, "a promotion slot is protected");
        }
        ++s.n.accesses;
        add_score(k, s.cur_step, tokens);
        ++s.n.misses; ++s.layer_misses;
        s.n.miss_B += cfg.record_B;
        if (tokens >= cfg.wreuse_min_tokens) ++s.n.multi_misses; else ++s.n.single_misses;
        if (evicted_at[k] != 0 && s.epoch + 1 - evicted_at[k] <= 2u * uint32_t(kLayers)) ++s.n.thrash;
        if (slot == kBypass) {
            ++s.n.bypass;
            note(s, (uint64_t(uint32_t(k)) << 24) | (uint64_t(Outcome::Bypass) << 16) | 0xFFFFull);
            emit(s.cur_step, layer, r, expert, Outcome::Bypass, -1, -1);
        } else {
            const int32_t old = s.key[slot];
            evict(s, slot, s.epoch);
            install(s, r, slot, k, s.cur_step, s.epoch);
            ++s.n.admitted;
            note(s, (uint64_t(uint32_t(k)) << 24) | (uint64_t(Outcome::Admit) << 16) | uint64_t(slot));
            note(s, uint64_t(uint32_t(old)) | (uint64_t(1) << 40));
            emit(s.cur_step, layer, r, expert, Outcome::Admit, slot, old);
        }
        push_own(s, expert, tokens);
        return true;
    }

    // Closes rank r's layer: scores the predictions made for it, then (prefetch on) predicts the
    // rank's experts of the next layer and claims slots of the next layer's range for them. Writes
    // the copies to `out` (when not null; max_out must then be at least prefetch_cap) and returns
    // their number, or -1 (kInherit) when the adapter is off or degraded or the call is bad.
    int end_layer(int r, const uint16_t* hint, int n_hint, Copy* out, int max_out) noexcept {
        if (!ready || r < 0 || r >= kRanks) return -1;
        RankState& s = rank[r];
        const char* why;
        if (s.degraded) { ++s.fallbacks; return -1; }
        if (!s.layer_open) { degrade(s, &why, "end_layer without an open layer"); return -1; }
        if (!valid_hint(hint, n_hint)) { degrade(s, &why, "a hint names between 0 and 128 experts in range"); return -1; }
        if (out != nullptr && max_out < cfg.prefetch_cap) { degrade(s, &why, "the copy list is shorter than the prefetch cap"); return -1; }
        // own reads ascending by expert, whatever order the engine reported them in
        for (int i = 1; i < s.own_n; ++i) {
            const uint16_t e = s.own_e[i];
            const uint8_t t = s.own_tok[i];
            int j = i;
            for (; j > 0 && s.own_e[j - 1] > e; --j) { s.own_e[j] = s.own_e[j - 1]; s.own_tok[j] = s.own_tok[j - 1]; }
            s.own_e[j] = e; s.own_tok[j] = t;
        }
        const int layer = s.cur_layer;
        settle_predictions(s, s.epoch, layer, s.own_e, s.own_n);
        int copies = 0;
        if (cfg.prefetch != Prefetch::Off && layer < geo.layers)
            copies = predict_next(s, r, s.cur_step, layer, s.epoch, hint, n_hint, out);
        s.prev_n[layer - 1] = uint8_t(s.own_n);
        for (int i = 0; i < s.own_n; ++i) { s.prev_e[layer - 1][i] = s.own_e[i]; s.prev_tok[layer - 1][i] = s.own_tok[i]; }
        total_misses.fetch_add(s.layer_misses, std::memory_order_relaxed);
        total_accesses.fetch_add(uint64_t(s.layer_misses) + s.layer_hits, std::memory_order_relaxed);
        s.layer_open = false;
        return copies;
    }

    // A prefetch copy into `slot` has landed: the slot may be evicted again (subject to the other
    // rules). Unknown slots are ignored.
    void copy_done(int r, int slot) noexcept {
        if (!ready || r < 0 || r >= kRanks || slot < 0 || slot >= kMaxSlots) return;
        rank[r].inflight[slot] = 0;
    }

    // The engine could not issue copy `c` (an end_layer() answer for rank r): takes the copy's
    // record out again and puts back `old_expert` of c.layer, the record the copy displaced (or
    // nothing when -1), so the mirror matches the arena again. The restored record has the oldest
    // clock and no window, reads or protection: it is the policy's first victim, as when it was
    // chosen. The counters read as if the prediction had been dropped (pf_issued, pf_B and, when
    // a record comes back, evictions go down; pf_dropped goes up); the trajectory digest keeps
    // the issue. Returns false, changing nothing, when the runtime is off or the rank degraded;
    // a call that names no copy in flight on this rank degrades it.
    bool cancel_copy(int r, const Copy& c, int old_expert) noexcept {
        if (!ready || r < 0 || r >= kRanks) return false;
        RankState& s = rank[r];
        const char* why;
        if (s.degraded) { ++s.fallbacks; return false; }
        if (c.layer < 1 || c.layer > geo.layers || c.expert < 0 || c.expert >= cfg.experts ||
            old_expert < -1 || old_expert >= cfg.experts || old_expert == c.expert)
            return degrade(s, &why, "a cancel is out of range");
        if (c.slot < range_beg(r, c.layer) || c.slot >= range_end(r, c.layer))
            return degrade(s, &why, "a cancel names a slot outside its layer's range");
        const int32_t k = key_of(c.layer, c.expert);
        const int slot = c.slot;
        if (s.key[slot] != k || s.inflight[slot] == 0 || s.prefetched[slot] == 0)
            return degrade(s, &why, "a cancel names no copy in flight on that rank");
        const int32_t o = old_expert < 0 ? -1 : key_of(c.layer, old_expert);
        if (o >= 0 && where[o] >= 0) return degrade(s, &why, "the displaced record is resident again");
        where[k] = -1;
        s.key[slot] = o;
        s.born[slot] = 0; s.used_epoch[slot] = 0; s.used_step[slot] = 0; s.protect_until[slot] = 0;
        s.win_step[slot] = 0; s.win[slot] = 0; s.clock[slot] = 0;
        s.prefetched[slot] = 0; s.frozen[slot] = 0; s.inflight[slot] = 0;
        if (o >= 0) {
            where[o] = pack_location(r, slot);
            evicted_at[o] = 0;
            --s.n.evictions;
        }
        for (int i = 0; i < s.pend_n; ++i)
            if (s.pend_slot[i] == slot && s.pend_key[i] == k) s.pend_slot[i] = -1;
        --s.n.pf_issued;
        s.n.pf_B -= cfg.record_B;
        ++s.n.pf_dropped;
        return true;
    }

    // Rank r's predictions that never get a target layer (end of the trace) are settled here.
    void finish(int r) noexcept {
        if (!ready || r < 0 || r >= kRanks) return;
        RankState& s = rank[r];
        settle_predictions(s, s.pend_epoch, 0, nullptr, 0);
    }

    // The reference composition, in #180's order: rank r's reads of the layer (the experts its
    // owner rule gives it), then its prediction for the next layer; copies issued at the layer
    // before are taken as landed. Returns false (and degrades) on a bad call.
    bool process_layer(int r, uint32_t step, int layer, const Demand* d, int n, const uint16_t* hint, int n_hint,
                       LayerResult* out, const char** why) noexcept {
        if (!ready) { *why = "the runtime is off"; return false; }
        if (r < 0 || r >= kRanks) { *why = "no such rank"; return false; }
        RankState& s = rank[r];
        if (!s.degraded && !valid_hint(hint, n_hint)) return degrade(s, why, "a hint names between 0 and 128 experts in range");
        for (int i = 0; i < s.pend_n; ++i)
            if (s.pend_slot[i] >= 0) copy_done(r, s.pend_slot[i]);
        if (!begin_layer(r, step, layer, d, n, why)) return false;
        for (int i = 0; i < n; ++i) {
            if (owner_of(cfg.owner, layer, d[i].expert) != r) continue;
            const int tokens = aci::popcount64(d[i].mask);
            const int32_t k = key_of(layer, d[i].expert);
            if (where[k] >= 0) {
                if (hit(r, layer, d[i].expert, tokens) < 0) { *why = s.degraded_why; return false; }
            } else {
                const int v = victim(r, layer, d[i].expert, tokens);
                if (v == kInherit || !miss(r, layer, d[i].expert, tokens, v)) { *why = s.degraded_why; return false; }
            }
        }
        const uint32_t hits = s.layer_hits, misses = s.layer_misses;
        if (end_layer(r, hint, n_hint, nullptr, 0) < 0) { *why = s.degraded_why; return false; }
        if (out) { out->hits = hits; out->misses = misses; }
        return true;
    }

private:
    bool enter(RankState& s, int r, int slot, int layer, int expert, bool frozen_seed, const char** why) noexcept {
        if (layer < 1 || layer > geo.layers || expert < 0 || expert >= cfg.experts) return degrade(s, why, "a seed is out of range");
        if (slot < range_beg(r, layer) || slot >= range_end(r, layer)) return degrade(s, why, "a seed is outside its layer's range");
        const int32_t k = key_of(layer, expert);
        if (s.key[slot] >= 0 || where[k] >= 0) return degrade(s, why, "a seed's slot or record is taken");
        s.key[slot] = k;
        where[k] = pack_location(r, slot);
        s.born[slot] = 0; s.used_epoch[slot] = 0; s.used_step[slot] = 0; s.protect_until[slot] = 0;
        s.win_step[slot] = 0; s.win[slot] = 0; s.clock[slot] = ++s.tick;
        s.prefetched[slot] = 0; s.inflight[slot] = 0; s.frozen[slot] = frozen_seed ? 1 : 0;
        return true;
    }

    void reset_rank(int r) noexcept {
        RankState& s = rank[r];
        for (int i = 0; i < kMaxSlots; ++i) {
            s.key[i] = -1; s.born[i] = 0; s.used_epoch[i] = 0; s.used_step[i] = 0; s.protect_until[i] = 0;
            s.win_step[i] = 0; s.win[i] = 0; s.clock[i] = 0; s.prefetched[i] = 0; s.frozen[i] = 0; s.inflight[i] = 0;
        }
        for (int l = 0; l < kLayers; ++l) s.prev_n[l] = 0;
        s.pend_n = 0; s.pend_epoch = 0; s.gate_pred = 0; s.gate_correct = 0;
        for (int w = 0; w < kExpertWords; ++w) s.demanded[w] = 0;
        s.own_n = 0; s.layer_hits = 0; s.layer_misses = 0; s.layer_open = false;
        s.cur_step = 0; s.cur_layer = 0; s.epoch = 0; s.started = false; s.tick = 0;
        s.degraded = false; s.degraded_why = "ok"; s.fallbacks = 0;
        s.n = Counters();
    }

    static bool degrade(RankState& s, const char** why, const char* reason) noexcept {
        if (!s.degraded) { s.degraded = true; s.degraded_why = reason; }
        s.layer_open = false;
        ++s.fallbacks;
        *why = reason;
        return false;
    }

    // The checks every per-read call shares. nullptr: answer kInherit (off, degraded or bad call).
    RankState* rank_for_call(int r, int layer, int expert, int tokens) noexcept {
        if (!ready || r < 0 || r >= kRanks) return nullptr;
        RankState& s = rank[r];
        const char* why;
        if (s.degraded) { ++s.fallbacks; return nullptr; }
        if (!s.layer_open || layer != s.cur_layer) { degrade(s, &why, "a read names a layer that is not open"); return nullptr; }
        if (expert < 0 || expert >= cfg.experts) { degrade(s, &why, "an expert is out of range"); return nullptr; }
        if (tokens < 1 || tokens > kMaxWidth) { degrade(s, &why, "a read has between 1 and 8 tokens"); return nullptr; }
        if (s.own_n >= kMaxDemand) { degrade(s, &why, "a layer reads more than 128 experts on one rank"); return nullptr; }
        return &s;
    }

    bool valid_hint(const uint16_t* hint, int n_hint) const noexcept {
        if (n_hint < 0 || n_hint > kMaxDemand || (n_hint > 0 && hint == nullptr)) return false;
        for (int i = 0; i < n_hint; ++i)
            if (int(hint[i]) >= cfg.experts) return false;
        return true;
    }

    static void push_own(RankState& s, int expert, int tokens) noexcept {
        s.own_e[s.own_n] = uint16_t(expert);
        s.own_tok[s.own_n] = uint8_t(tokens);
        ++s.own_n;
    }

    static void note(RankState& s, uint64_t item) noexcept { s.n.digest = aci::mix64(s.n.digest ^ item); }

    void emit(uint32_t step, int layer, int r, int expert, Outcome o, int slot, int32_t victim_key) const {
        if (!sink) return;
        Event e;
        e.step = step; e.layer = layer; e.rank = r; e.expert = expert; e.outcome = o; e.slot = slot; e.victim_key = victim_key;
        sink(sink_ctx, e);
    }

    uint32_t decayed_score(int32_t k, uint32_t step) const noexcept {
        const uint32_t period = step / uint32_t(cfg.wreuse_half_life);
        const uint32_t gap = period - score_period[k];
        return gap >= 32 ? 0u : (score[k] >> gap);
    }
    void add_score(int32_t k, uint32_t step, int tokens) noexcept {
        const uint32_t v = decayed_score(k, step);
        score[k] = v > 0xFFFFFFFFu - uint32_t(tokens) ? 0xFFFFFFFFu : v + uint32_t(tokens);
        score_period[k] = step / uint32_t(cfg.wreuse_half_life);
    }
    uint64_t window_bits(const RankState& s, int slot, uint32_t step) const noexcept {
        const uint32_t delta = step - s.win_step[slot];
        if (delta >= uint32_t(cfg.pacer_window)) return 0;
        const uint64_t keep = cfg.pacer_window == 64 ? ~0ull : ((1ull << cfg.pacer_window) - 1);
        return (s.win[slot] << delta) & keep;
    }
    void mark_read(RankState& s, int slot, uint32_t step, uint32_t epoch) const noexcept {
        s.win[slot] = window_bits(s, slot, step) | 1ull;
        s.win_step[slot] = step;
        s.used_epoch[slot] = epoch;
        s.used_step[slot] = step;
        s.clock[slot] = ++s.tick;
    }

    bool evictable(const RankState& s, int slot, uint32_t epoch) const noexcept {
        if (s.frozen[slot]) return false;                                    // frozen seed: no host copy
        if (s.inflight[slot]) return false;                                  // a copy is still landing
        if (s.used_epoch[slot] == epoch) return false;                       // pinned: read in this layer
        if (s.protect_until[slot] >= epoch) return false;                    // protected prefetch
        if (epoch - s.born[slot] < cfg.min_dwell) return false;              // dwell floor
        if (cfg.protect_demand && layer_of_key(s.key[slot]) == s.cur_layer) {
            const int e = s.key[slot] % kMaxExperts;
            if ((s.demanded[e >> 6] >> (e & 63)) & 1u) return false;         // named by the open layer
        }
        return true;
    }

    // #180's victim order over the range of `target` layer. Smaller tuple = evicted first; the
    // first empty slot wins at once. Returns -1 when nothing may go.
    int choose_victim(const RankState& s, uint32_t step, int layer, uint32_t epoch, int target, int r, uint32_t* victim_rank) const noexcept {
        int best = -1;
        uint64_t b0 = 0, b1 = 0, b2 = 0;
        const int lo = range_beg(r, target), hi = range_end(r, target);
        for (int i = lo; i < hi; ++i) {
            if (s.key[i] < 0) { *victim_rank = 0; return i; }
            if (!evictable(s, i, epoch)) continue;
            uint64_t k0 = 0, k1 = 0;
            const uint64_t k2 = s.clock[i];
            switch (cfg.policy) {
            case Policy::Lru: break;
            case Policy::Pacer: k0 = uint64_t(aci::popcount64(window_bits(s, i, step))); break;
            case Policy::SpecMd: {
                const int kl = layer_of_key(s.key[i]);
                k0 = s.used_step[i] < step ? 0 : (kl < layer ? 1 : 2);
                k1 = uint64_t(kl);
                break;
            }
            case Policy::WReuse: k0 = decayed_score(s.key[i], step); break;
            }
            if (best < 0 || k0 < b0 || (k0 == b0 && (k1 < b1 || (k1 == b1 && k2 < b2)))) { best = i; b0 = k0; b1 = k1; b2 = k2; }
        }
        *victim_rank = uint32_t(b0 > 0xFFFFFFFFull ? 0xFFFFFFFFull : b0);
        return best;
    }

    void evict(RankState& s, int slot, uint32_t epoch) noexcept {
        const int32_t old = s.key[slot];
        if (old < 0) return;
        if (s.prefetched[slot]) { ++s.n.pf_pollution; s.prefetched[slot] = 0; }
        where[old] = -1;
        evicted_at[old] = epoch + 1;
        ++s.n.evictions;
    }

    void install(RankState& s, int r, int slot, int32_t k, uint32_t step, uint32_t epoch) noexcept {
        s.key[slot] = k;
        where[k] = pack_location(r, slot);
        s.born[slot] = epoch;
        s.protect_until[slot] = 0;
        s.prefetched[slot] = 0;
        s.frozen[slot] = 0;
        s.inflight[slot] = 0;
        s.win[slot] = 0;
        s.win_step[slot] = step;
        mark_read(s, slot, step, epoch);
    }

    static bool demanded_by(const uint16_t* own_e, int own_n, int expert) noexcept {
        int lo = 0, hi = own_n;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (int(own_e[mid]) < expert) lo = mid + 1; else hi = mid;
        }
        return lo < own_n && int(own_e[lo]) == expert;
    }

    void settle_predictions(RankState& s, uint32_t epoch, int layer, const uint16_t* own_e, int own_n) noexcept {
        if (s.pend_n == 0) return;
        const bool on_target = layer > 0 && s.pend_epoch == epoch;
        for (int i = 0; i < s.pend_n; ++i) {
            const int32_t k = s.pend_key[i];
            const bool good = on_target && demanded_by(own_e, own_n, k % kMaxExperts);
            ++s.n.pf_predicted; ++s.gate_pred;
            if (good) { ++s.n.pf_correct; ++s.gate_correct; }
            const int slot = s.pend_slot[i];
            if (slot >= 0 && s.key[slot] == k && s.prefetched[slot]) { s.prefetched[slot] = 0; ++s.n.pf_pollution; }
        }
        if (s.gate_pred >= aci::kGateHalveAt) { s.gate_pred >>= 1; s.gate_correct >>= 1; }
        s.pend_n = 0;
    }

    bool gate_open(const RankState& s) const noexcept {
        if (s.n.pf_predicted < cfg.gate_warmup) return true;
        return uint64_t(s.gate_correct) * 100u >= uint64_t(cfg.gate_pct) * uint64_t(s.gate_pred);
    }

    int predict_next(RankState& s, int r, uint32_t step, int layer, uint32_t epoch, const uint16_t* hint, int n_hint, Copy* out) noexcept {
        const int next = layer + 1;
        int32_t pred[kMaxPrefetch];
        int np = 0;
        if (cfg.prefetch == Prefetch::Hint) {
            for (int i = 0; i < n_hint && np < cfg.prefetch_cap; ++i) {
                if (owner_of(cfg.owner, next, hint[i]) != r) continue;
                const int32_t k = key_of(next, hint[i]);
                bool dup = false;
                for (int j = 0; j < np; ++j) dup = dup || pred[j] == k;
                if (!dup) pred[np++] = k;
            }
        } else {
            const int m = s.prev_n[next - 1];
            bool taken[kMaxDemand];
            for (int i = 0; i < m; ++i) taken[i] = false;
            while (np < cfg.prefetch_cap) {
                int pick = -1;
                for (int i = 0; i < m; ++i)
                    if (!taken[i] && (pick < 0 || s.prev_tok[next - 1][i] > s.prev_tok[next - 1][pick])) pick = i;
                if (pick < 0) break;
                taken[pick] = true;
                pred[np++] = key_of(next, s.prev_e[next - 1][pick]);
            }
        }
        const bool open = gate_open(s);
        s.pend_epoch = epoch_of(step, next);
        s.pend_n = 0;
        int copies = 0;
        for (int i = 0; i < np; ++i) {
            const int32_t k = pred[i];
            const int expert = k % kMaxExperts;
            s.pend_key[s.pend_n] = k;
            s.pend_slot[s.pend_n] = -1;
            ++s.pend_n;
            const int32_t w = where[k];
            if (w >= 0) {
                const int slot = location_slot(w);
                // resident on another rank: no copy, nothing to protect here
                if (location_rank(w) == r && cfg.protect_prefetch && s.protect_until[slot] < s.pend_epoch) s.protect_until[slot] = s.pend_epoch;
                ++s.n.pf_already;
                note(s, (uint64_t(uint32_t(k)) << 24) | (uint64_t(Outcome::PrefetchAlready) << 16) | uint64_t(slot));
                emit(step, layer, r, expert, Outcome::PrefetchAlready, slot, -1);
                continue;
            }
            if (!open) {
                ++s.n.pf_gated;
                note(s, (uint64_t(uint32_t(k)) << 24) | (uint64_t(Outcome::PrefetchGated) << 16) | 0xFFFFull);
                emit(step, layer, r, expert, Outcome::PrefetchGated, -1, -1);
                continue;
            }
            uint32_t vscore = 0;
            const int victim_slot = choose_victim(s, step, layer, epoch, next, r, &vscore);
            if (victim_slot < 0) {
                ++s.n.pf_dropped;
                note(s, (uint64_t(uint32_t(k)) << 24) | (uint64_t(Outcome::PrefetchDrop) << 16) | 0xFFFFull);
                emit(step, layer, r, expert, Outcome::PrefetchDrop, -1, -1);
                continue;
            }
            const int32_t old = s.key[victim_slot];
            evict(s, victim_slot, epoch);
            install(s, r, victim_slot, k, step, epoch);
            s.win[victim_slot] = 0;                 // a copy is not a read
            s.prefetched[victim_slot] = 1;
            s.inflight[victim_slot] = 1;            // held until copy_done()
            if (cfg.protect_prefetch) s.protect_until[victim_slot] = s.pend_epoch;
            s.pend_slot[s.pend_n - 1] = int16_t(victim_slot);
            ++s.n.pf_issued;
            s.n.pf_B += cfg.record_B;
            note(s, (uint64_t(uint32_t(k)) << 24) | (uint64_t(Outcome::PrefetchIssue) << 16) | uint64_t(victim_slot));
            note(s, uint64_t(uint32_t(old)) | (uint64_t(1) << 40));
            emit(step, layer, r, expert, Outcome::PrefetchIssue, victim_slot, old);
            if (out) { out[copies].slot = victim_slot; out[copies].layer = next; out[copies].expert = expert; }
            ++copies;
        }
        return copies;
    }
};

}  // namespace k31_adaptive_cache_runtime
