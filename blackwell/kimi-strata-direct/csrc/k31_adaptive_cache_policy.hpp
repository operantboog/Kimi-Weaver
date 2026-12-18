// Kimi K3.1 adaptive VRAM expert cache and L -> L+1 prefetch policy engine.
//
// Header-only C++17, host only. NOTHING INCLUDES THIS FILE: it is default off by construction and
// changes no serving path. It is the policy half of roadmap Stage B (uncapped adaptive VRAM cache)
// and Stage F (next-layer prefetch into protected slots) in docs/DIRECT_READ_AND_DENSE_ROADMAP.md,
// written so that an engine can call it from each rank's own thread and an offline replay can run
// the same decisions on a K31_STRATA_DEMAND_TRACE stream.
//
// What it holds:
//   1. Config and capacity(): a slot budget a rank, clamped so that every card keeps at least the
//      512 MiB floor free after its dynamic slots (one slot holds one 8,515,584 B record).
//   2. Four victim and admission policies on the same slot table:
//        Lru     evicts the slot read longest ago; admits every miss.
//        Pacer   evicts the slot read in the fewest of the last `pacer_window` steps (ties: least
//                recent); prefetched slots are protected until their target layer has been read.
//        SpecMd  "Least-Stale": evicts experts last read in an earlier step first, then experts of
//                layers left of the current one, by layer position and then by recency; never an
//                expert of the current or a later layer of this step.
//        WReuse  W-weighted multi-token reuse: every read adds its token count (1..W) to a score
//                that halves every `wreuse_half_life` steps; evicts the lowest score; a miss hit by
//                `wreuse_min_tokens` or more tokens of the verify step is always admitted, a
//                single-token miss only when its score beats the victim's (else it streams once
//                from the host and leaves the cache as it was).
//   3. Anti-thrashing for every policy: a slot read in the current layer is pinned, a protected
//      prefetch slot is held until its target layer, and a slot younger than `min_dwell` layer
//      epochs is not evicted. A miss with no evictable slot bypasses the cache. Re-misses on a
//      record evicted within two steps are counted as thrash.
//   4. L -> L+1 prefetch: after layer L's reads a rank predicts its own experts of layer L+1
//      (engine hints, or the experts it read at L+1 one step earlier), keeps a shadow precision of
//      every prediction, and issues copies only while that precision is at least `gate_pct`
//      percent (the roadmap's 70% rule). Unused prefetches at the end of the target layer count
//      as pollution.
//
// Concurrency: one RankState a rank, written only by that rank's thread. No locks; the only shared
// writes are relaxed std::atomic totals. Results do not depend on thread timing.
// Memory: nothing here allocates. An AdaptiveCache is about 6.1 MB (6,104,064 B); put it in static storage or
// allocate it once outside the hot path. The deepest call uses well under 1 KiB of stack.
//
// Labels used by the review package:
//   (A) proposed synthetic model: the policies, the traces they run on, every rate they report.
//   (B) installed engine arithmetic read from source text: 92 routed layers, 616 or 896 experts,
//       top-16 routing, 4 ranks, the 8,515,584 B record, the 512 MiB card floor, the D line.
//   (C) measured device evidence: none.
#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace k31_adaptive_cache {

constexpr int kLayers = 92;                         // (B) routed layers, numbered 1..92
constexpr int kRanks = 4;                           // (B) cards
constexpr int kTopK = 16;                           // (B) experts a token
constexpr int kMaxExperts = 896;                    // (B) 616E and 896E builds
constexpr int kMaxWidth = 8;                        // verify positions a step (W in {1,3,5,7})
constexpr int kMaxDemand = kTopK * kMaxWidth;       // distinct experts a layer can name: 128
constexpr int kMaxSlots = 16384;                    // dynamic slots a rank
constexpr int kMaxPrefetch = 64;                    // predicted experts a rank and layer
constexpr uint64_t kRecordB = 8515584;              // (B) K31_EXP_BYTES, a full MATRY_12S record
constexpr int64_t kFloorB = int64_t(512) << 20;     // (B) card free floor
constexpr uint32_t kKeys = uint32_t(kLayers) * uint32_t(kMaxExperts);
constexpr uint32_t kMaxStep = 1u << 24;             // keeps every layer epoch below 2^31
constexpr uint32_t kGateHalveAt = 1024;             // shadow precision window
static_assert(kMaxSlots - 1 <= INT16_MAX, "rank-local slots and -1 must fit in int16_t");
static_assert(kRecordB == 3 * 2838528ull && kRecordB == 12 * 709632ull, "record bytes");
static_assert(kMaxDemand == 128 && kKeys == 82432, "table sizes");

enum class Policy : uint8_t { Lru = 0, Pacer = 1, SpecMd = 2, WReuse = 3 };
enum class Prefetch : uint8_t { Off = 0, Prev = 1, Hint = 2 };
enum class Owner : uint8_t { Hash = 0, Modulo = 1 };

inline const char* policy_name(Policy p) {
    switch (p) {
    case Policy::Lru: return "lru";
    case Policy::Pacer: return "pacer";
    case Policy::SpecMd: return "specmd";
    case Policy::WReuse: return "wreuse";
    }
    return "?";
}
inline const char* prefetch_name(Prefetch p) {
    switch (p) {
    case Prefetch::Off: return "off";
    case Prefetch::Prev: return "prev";
    case Prefetch::Hint: return "hint";
    }
    return "?";
}

inline uint64_t mix64(uint64_t x) {   // SplitMix64 finalizer, as in k31_mixed_scheduler.hpp
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline int popcount64(uint64_t x) {
    int n = 0;
    while (x) { x &= x - 1; ++n; }
    return n;
}

// Gigabytes a second (decimal) to bytes a second. Refuses NaN, infinities, values below 0.001 and
// values above 10^6 before any conversion, so the cast cannot overflow.
inline bool gbps_to_Bps(double gbps, uint64_t* out) {
    if (!(gbps == gbps) || !std::isfinite(gbps) || gbps < 0.001 || gbps > 1.0e6) return false;
    *out = uint64_t(std::llround(gbps * 1.0e9));
    return true;
}

// ---------------------------------------------------------------------------------------------
// 1. Configuration and capacity.
struct Config {
    Policy policy = Policy::Lru;
    int experts = 616;                       // experts a layer, 16..896
    int layers = kLayers;                    // routed layers in the trace, 1..92
    uint32_t slots[kRanks] = {512, 512, 512, 512};                 // requested dynamic slots
    int64_t vram_free_B[kRanks] = {int64_t(24) << 30, int64_t(24) << 30, int64_t(24) << 30, int64_t(24) << 30};
    uint64_t record_B = kRecordB;
    int64_t floor_B = kFloorB;
    Prefetch prefetch = Prefetch::Off;
    int prefetch_cap = 16;                   // predicted experts a rank and layer, 1..64
    int gate_pct = 70;                       // shadow precision needed to issue copies, 0..100
    uint32_t gate_warmup = 64;               // predictions scored before the gate applies
    bool protect_prefetch = false;           // Pacer protects whatever this says
    uint32_t min_dwell = 0;                  // layer epochs a new slot is held, 0..1,000,000 (see the review README)
    int pacer_window = 32;                   // steps, 1..64
    int wreuse_half_life = 8;                // steps, 1..64
    int wreuse_min_tokens = 2;               // tokens that make a miss always admissible, 1..8
    Owner owner = Owner::Hash;
};

struct Capacity {
    uint32_t slots[kRanks] = {0, 0, 0, 0};
    int64_t free_after_B[kRanks] = {0, 0, 0, 0};   // card bytes left after the slots; >= floor or untouched
    bool clamped[kRanks] = {false, false, false, false};
};

inline bool valid_config(const Config& c, const char** why) {
    if (int(c.policy) > 3) { *why = "unknown policy"; return false; }
    if (int(c.prefetch) > 2) { *why = "unknown prefetch mode"; return false; }
    if (int(c.owner) > 1) { *why = "unknown owner rule"; return false; }
    if (c.experts < kTopK || c.experts > kMaxExperts) { *why = "experts a layer must be between 16 and 896"; return false; }
    if (c.layers < 1 || c.layers > kLayers) { *why = "layers must be between 1 and 92"; return false; }
    if (c.record_B == 0 || c.record_B > (uint64_t(1) << 32)) { *why = "the record must have between 1 and 2^32 bytes"; return false; }
    if (c.floor_B < 0 || c.floor_B > (int64_t(1) << 40)) { *why = "the card floor is outside 0..2^40 bytes"; return false; }
    for (int r = 0; r < kRanks; ++r) {
        if (c.slots[r] > uint32_t(kMaxSlots)) { *why = "a rank asks for more than 16384 slots"; return false; }
        if (c.vram_free_B[r] < 0 || c.vram_free_B[r] > (int64_t(1) << 40)) { *why = "a card's free bytes are outside 0..2^40"; return false; }
    }
    if (c.prefetch_cap < 1 || c.prefetch_cap > kMaxPrefetch) { *why = "the prefetch cap must be between 1 and 64"; return false; }
    if (c.gate_pct < 0 || c.gate_pct > 100) { *why = "the gate must be between 0 and 100 percent"; return false; }
    if (c.gate_warmup > 1000000u) { *why = "the gate warm-up is above 1,000,000 predictions"; return false; }
    if (c.min_dwell > 1000000u) { *why = "the dwell is above 1,000,000 layer epochs"; return false; }
    if (c.pacer_window < 1 || c.pacer_window > 64) { *why = "the Pacer window must be between 1 and 64 steps"; return false; }
    if (c.wreuse_half_life < 1 || c.wreuse_half_life > 64) { *why = "the reuse half-life must be between 1 and 64 steps"; return false; }
    if (c.wreuse_min_tokens < 1 || c.wreuse_min_tokens > kMaxWidth) { *why = "the reuse token threshold must be between 1 and 8"; return false; }
    return true;
}

// Slots a rank may hold: the request, cut so that free_after_B stays at or above the floor. A card
// already below its floor gets none.
inline Capacity capacity(const Config& c) {
    Capacity cap;
    for (int r = 0; r < kRanks; ++r) {
        const int64_t spare = c.vram_free_B[r] - c.floor_B;
        const uint64_t fit = spare > 0 ? uint64_t(spare) / c.record_B : 0;
        cap.slots[r] = fit < uint64_t(c.slots[r]) ? uint32_t(fit) : c.slots[r];
        cap.clamped[r] = cap.slots[r] < c.slots[r];
        cap.free_after_B[r] = c.vram_free_B[r] - int64_t(uint64_t(cap.slots[r]) * c.record_B);
    }
    return cap;
}

inline int owner_of(const Config& c, int layer, int expert) {
    if (c.owner == Owner::Modulo) return expert % kRanks;
    return int(mix64((uint64_t(uint32_t(layer)) << 32) | uint32_t(expert)) & 3u);
}

// ---------------------------------------------------------------------------------------------
// 2. One layer's demand: an expert and the verify positions (bit j = position j) that chose it.
struct Demand {
    uint16_t expert = 0;
    uint8_t mask = 0;
};

enum class Outcome : uint8_t { Hit = 0, PrefetchHit = 1, Admit = 2, Bypass = 3, PrefetchIssue = 4, PrefetchAlready = 5, PrefetchDrop = 6, PrefetchGated = 7 };

struct Event {
    uint32_t step = 0;
    int layer = 0;
    int rank = 0;
    int expert = 0;
    Outcome outcome = Outcome::Hit;
    int slot = -1;
    int32_t victim_key = -1;     // (layer-1)*896 + expert of the record evicted, or -1
};
typedef void (*EventSink)(void* ctx, const Event& e);

struct Counters {
    uint64_t accesses = 0, hits = 0, misses = 0, admitted = 0, bypass = 0, evictions = 0, thrash = 0;
    uint64_t single_misses = 0, multi_misses = 0;         // misses with tokens < wreuse_min_tokens vs >=
    uint64_t pf_issued = 0, pf_useful = 0, pf_pollution = 0, pf_dropped = 0, pf_gated = 0, pf_already = 0;
    uint64_t pf_predicted = 0, pf_correct = 0;            // shadow precision over the whole run
    uint64_t miss_B = 0, pf_B = 0;
    uint64_t digest = 0x6b33315f63616368ull;              // trajectory digest
};

struct LayerResult {
    uint32_t misses = 0;
    uint32_t hits = 0;
};

// ---------------------------------------------------------------------------------------------
// 3. A rank's state. Every array is fixed size.
struct alignas(64) RankState {
    // slot table
    int32_t key[kMaxSlots];
    uint32_t born[kMaxSlots];          // epoch the record came in
    uint32_t used_epoch[kMaxSlots];    // epoch of the last read (or of the prefetch)
    uint32_t used_step[kMaxSlots];     // step of the last read (or of the prefetch)
    uint32_t protect_until[kMaxSlots]; // held while epoch <= this
    uint32_t win_step[kMaxSlots];      // step bit 0 of win refers to
    uint64_t win[kMaxSlots];           // Pacer: bit d set = read d steps before win_step
    uint64_t clock[kMaxSlots];         // read order, for recency ties
    uint8_t prefetched[kMaxSlots];     // prefetched and not yet read
    // by key
    int16_t where[kKeys];              // slot or -1
    uint32_t score[kKeys];             // WReuse token score
    uint32_t score_period[kKeys];      // step / half-life when score was last written
    uint32_t evicted_at[kKeys];        // epoch + 1 of the last eviction, 0 = never
    // previous step's own demand of each layer, for Prefetch::Prev
    uint16_t prev_e[kLayers][kMaxDemand];
    uint8_t prev_tok[kLayers][kMaxDemand];
    uint8_t prev_n[kLayers];
    // predictions waiting for their target layer
    int32_t pend_key[kMaxPrefetch];
    int16_t pend_slot[kMaxPrefetch];   // slot of an issued copy, -1 when not issued
    int pend_n;
    uint32_t pend_epoch;
    uint32_t gate_pred, gate_correct;  // decayed shadow precision
    // position
    uint32_t cap;
    uint32_t cur_step;
    int cur_layer;
    bool started;
    uint64_t tick;
    Counters n;
};

struct AdaptiveCache {
    Config cfg;
    Capacity capv;
    bool ready = false;
    RankState rank[kRanks];
    std::atomic<uint64_t> total_misses{0};     // shared, relaxed
    std::atomic<uint64_t> total_accesses{0};

    bool init(const Config& c, const char** why) {
        ready = false;
        if (!valid_config(c, why)) return false;
        cfg = c;
        if (cfg.policy == Policy::Pacer) cfg.protect_prefetch = true;
        capv = capacity(cfg);
        for (int r = 0; r < kRanks; ++r) reset_rank(r);
        total_misses.store(0, std::memory_order_relaxed);
        total_accesses.store(0, std::memory_order_relaxed);
        ready = true;
        return true;
    }

    static uint32_t epoch_of(uint32_t step, int layer) { return step * uint32_t(kLayers) + uint32_t(layer); }
    static int32_t key_of(int layer, int expert) { return int32_t((layer - 1) * kMaxExperts + expert); }
    static int layer_of_key(int32_t key) { return int(key / kMaxExperts) + 1; }

    // Checks a layer call without changing anything.
    bool valid_call(int r, uint32_t step, int layer, const Demand* d, int n, const uint16_t* hint, int n_hint, const char** why) const {
        if (!ready) { *why = "the cache is not initialised"; return false; }
        if (r < 0 || r >= kRanks) { *why = "no such rank"; return false; }
        if (step >= kMaxStep) { *why = "the step is at or above 2^24"; return false; }
        if (layer < 1 || layer > cfg.layers) { *why = "the layer is outside 1..layers"; return false; }
        const RankState& s = rank[r];
        if (s.started && (step < s.cur_step || (step == s.cur_step && layer <= s.cur_layer))) { *why = "layers must come in order, step by step"; return false; }
        if (n < 0 || n > kMaxDemand || (n > 0 && d == nullptr)) { *why = "a layer names between 0 and 128 experts"; return false; }
        for (int i = 0; i < n; ++i) {
            if (int(d[i].expert) >= cfg.experts) { *why = "an expert is out of range"; return false; }
            if (d[i].mask == 0) { *why = "an expert has no verify position"; return false; }
            if (i && d[i].expert <= d[i - 1].expert) { *why = "experts must be strictly ascending"; return false; }
        }
        if (n_hint < 0 || n_hint > kMaxDemand || (n_hint > 0 && hint == nullptr)) { *why = "a hint names between 0 and 128 experts"; return false; }
        for (int i = 0; i < n_hint; ++i)
            if (int(hint[i]) >= cfg.experts) { *why = "a hinted expert is out of range"; return false; }
        return true;
    }

    // Runs rank r's part of one layer: its reads, then its prediction for layer + 1. `hint` is the
    // engine's predicted expert list for layer + 1 (used when prefetch == Hint). Returns false with
    // a reason and no change when the call is invalid.
    bool process_layer(int r, uint32_t step, int layer, const Demand* d, int n, const uint16_t* hint, int n_hint,
                       LayerResult* out, const char** why, EventSink sink = nullptr, void* sink_ctx = nullptr) {
        if (!valid_call(r, step, layer, d, n, hint, n_hint, why)) return false;
        RankState& s = rank[r];
        s.started = true;
        s.cur_step = step;
        s.cur_layer = layer;
        const uint32_t epoch = epoch_of(step, layer);
        LayerResult res;
        uint16_t own_e[kMaxDemand];
        uint8_t own_tok[kMaxDemand];
        int own_n = 0;
        for (int i = 0; i < n; ++i) {
            if (owner_of(cfg, layer, d[i].expert) != r) continue;
            const int tokens = popcount64(d[i].mask);
            own_e[own_n] = d[i].expert;
            own_tok[own_n] = uint8_t(tokens);
            ++own_n;
            read_one(s, r, step, layer, epoch, d[i].expert, tokens, &res, sink, sink_ctx);
        }
        settle_predictions(s, epoch, layer, own_e, own_n);
        if (cfg.prefetch != Prefetch::Off && layer < cfg.layers)
            predict_next(s, r, step, layer, epoch, hint, n_hint, sink, sink_ctx);
        s.prev_n[layer - 1] = uint8_t(own_n);
        for (int i = 0; i < own_n; ++i) { s.prev_e[layer - 1][i] = own_e[i]; s.prev_tok[layer - 1][i] = own_tok[i]; }
        total_misses.fetch_add(res.misses, std::memory_order_relaxed);
        total_accesses.fetch_add(uint64_t(res.misses) + res.hits, std::memory_order_relaxed);
        if (out) *out = res;
        return true;
    }

    // Rank r's prefetches that never get a target layer (end of the trace) are settled here.
    void finish(int r) {
        if (r < 0 || r >= kRanks) return;
        RankState& s = rank[r];
        settle_predictions(s, s.pend_epoch, 0, nullptr, 0);
    }

    const Counters& counters(int r) const { return rank[r].n; }

private:
    void reset_rank(int r) {
        RankState& s = rank[r];
        for (int i = 0; i < kMaxSlots; ++i) {
            s.key[i] = -1; s.born[i] = 0; s.used_epoch[i] = 0; s.used_step[i] = 0; s.protect_until[i] = 0;
            s.win_step[i] = 0; s.win[i] = 0; s.clock[i] = 0; s.prefetched[i] = 0;
        }
        for (uint32_t k = 0; k < kKeys; ++k) { s.where[k] = -1; s.score[k] = 0; s.score_period[k] = 0; s.evicted_at[k] = 0; }
        for (int l = 0; l < kLayers; ++l) s.prev_n[l] = 0;
        s.pend_n = 0; s.pend_epoch = 0; s.gate_pred = 0; s.gate_correct = 0;
        s.cap = capv.slots[r];
        s.cur_step = 0; s.cur_layer = 0; s.started = false; s.tick = 0;
        s.n = Counters();
    }

    static void note(RankState& s, uint64_t item) { s.n.digest = mix64(s.n.digest ^ item); }

    static void emit(EventSink sink, void* ctx, uint32_t step, int layer, int r, int expert, Outcome o, int slot, int32_t victim) {
        if (!sink) return;
        Event e;
        e.step = step; e.layer = layer; e.rank = r; e.expert = expert; e.outcome = o; e.slot = slot; e.victim_key = victim;
        sink(ctx, e);
    }

    uint32_t decayed_score(const RankState& s, int32_t key, uint32_t step) const {
        const uint32_t period = step / uint32_t(cfg.wreuse_half_life);
        const uint32_t gap = period - s.score_period[key];
        return gap >= 32 ? 0u : (s.score[key] >> gap);
    }
    void add_score(RankState& s, int32_t key, uint32_t step, int tokens) const {
        const uint32_t v = decayed_score(s, key, step);
        s.score[key] = v > 0xFFFFFFFFu - uint32_t(tokens) ? 0xFFFFFFFFu : v + uint32_t(tokens);
        s.score_period[key] = step / uint32_t(cfg.wreuse_half_life);
    }
    uint64_t window_bits(const RankState& s, int slot, uint32_t step) const {
        const uint32_t delta = step - s.win_step[slot];
        if (delta >= uint32_t(cfg.pacer_window)) return 0;
        const uint64_t keep = cfg.pacer_window == 64 ? ~0ull : ((1ull << cfg.pacer_window) - 1);
        return (s.win[slot] << delta) & keep;
    }
    void mark_read(RankState& s, int slot, uint32_t step, uint32_t epoch) const {
        s.win[slot] = window_bits(s, slot, step) | 1ull;
        s.win_step[slot] = step;
        s.used_epoch[slot] = epoch;
        s.used_step[slot] = step;
        s.clock[slot] = ++s.tick;
    }

    bool evictable(const RankState& s, int slot, uint32_t epoch) const {
        if (s.used_epoch[slot] == epoch) return false;                       // pinned: read in this layer
        if (s.protect_until[slot] >= epoch) return false;                    // protected prefetch
        if (epoch - s.born[slot] < cfg.min_dwell) return false;              // dwell floor
        return true;
    }

    // Smaller tuple = evicted first. Returns the victim slot, or -1 when nothing may go.
    int choose_victim(const RankState& s, uint32_t step, int layer, uint32_t epoch, uint32_t* victim_rank) const {
        int best = -1;
        uint64_t b0 = 0, b1 = 0, b2 = 0;
        for (uint32_t i = 0; i < s.cap; ++i) {
            if (s.key[i] < 0) { *victim_rank = 0; return int(i); }
            if (!evictable(s, int(i), epoch)) continue;
            uint64_t k0 = 0, k1 = 0, k2 = s.clock[i];
            switch (cfg.policy) {
            case Policy::Lru: break;
            case Policy::Pacer: k0 = uint64_t(popcount64(window_bits(s, int(i), step))); break;
            case Policy::SpecMd: {
                const int kl = layer_of_key(s.key[i]);
                k0 = s.used_step[i] < step ? 0 : (kl < layer ? 1 : 2);
                k1 = uint64_t(kl);
                break;
            }
            case Policy::WReuse: k0 = decayed_score(s, s.key[i], step); break;
            }
            if (best < 0 || k0 < b0 || (k0 == b0 && (k1 < b1 || (k1 == b1 && k2 < b2)))) { best = int(i); b0 = k0; b1 = k1; b2 = k2; }
        }
        *victim_rank = uint32_t(b0 > 0xFFFFFFFFull ? 0xFFFFFFFFull : b0);
        return best;
    }

    void evict(RankState& s, int slot, uint32_t epoch) {
        const int32_t old = s.key[slot];
        if (old < 0) return;
        if (s.prefetched[slot]) { ++s.n.pf_pollution; s.prefetched[slot] = 0; }
        s.where[old] = -1;
        s.evicted_at[old] = epoch + 1;
        ++s.n.evictions;
    }

    void install(RankState& s, int slot, int32_t key, uint32_t step, uint32_t epoch) {
        s.key[slot] = key;
        s.where[key] = int16_t(slot);
        s.born[slot] = epoch;
        s.protect_until[slot] = 0;
        s.prefetched[slot] = 0;
        s.win[slot] = 0;
        s.win_step[slot] = step;
        mark_read(s, slot, step, epoch);
    }

    void read_one(RankState& s, int r, uint32_t step, int layer, uint32_t epoch, int expert, int tokens,
                  LayerResult* res, EventSink sink, void* ctx) {
        const int32_t key = key_of(layer, expert);
        ++s.n.accesses;
        add_score(s, key, step, tokens);
        const int slot = s.where[key];
        if (slot >= 0) {
            ++s.n.hits; ++res->hits;
            Outcome o = Outcome::Hit;
            if (s.prefetched[slot]) { s.prefetched[slot] = 0; ++s.n.pf_useful; o = Outcome::PrefetchHit; }
            mark_read(s, slot, step, epoch);
            note(s, (uint64_t(uint32_t(key)) << 24) | (uint64_t(o) << 16) | uint64_t(slot));
            emit(sink, ctx, step, layer, r, expert, o, slot, -1);
            return;
        }
        ++s.n.misses; ++res->misses;
        s.n.miss_B += cfg.record_B;
        if (tokens >= cfg.wreuse_min_tokens) ++s.n.multi_misses; else ++s.n.single_misses;
        if (s.evicted_at[key] != 0 && epoch + 1 - s.evicted_at[key] <= 2u * uint32_t(kLayers)) ++s.n.thrash;
        uint32_t vscore = 0;
        const int victim = choose_victim(s, step, layer, epoch, &vscore);
        bool admit = victim >= 0;
        if (admit && cfg.policy == Policy::WReuse && s.key[victim] >= 0 && tokens < cfg.wreuse_min_tokens)
            admit = decayed_score(s, key, step) > vscore;
        if (!admit) {
            ++s.n.bypass;
            note(s, (uint64_t(uint32_t(key)) << 24) | (uint64_t(Outcome::Bypass) << 16) | 0xFFFFull);
            emit(sink, ctx, step, layer, r, expert, Outcome::Bypass, -1, -1);
            return;
        }
        const int32_t old = s.key[victim];
        evict(s, victim, epoch);
        install(s, victim, key, step, epoch);
        ++s.n.admitted;
        note(s, (uint64_t(uint32_t(key)) << 24) | (uint64_t(Outcome::Admit) << 16) | uint64_t(victim));
        note(s, uint64_t(uint32_t(old)) | (uint64_t(1) << 40));
        emit(sink, ctx, step, layer, r, expert, Outcome::Admit, victim, old);
    }

    static bool demanded(const uint16_t* own_e, int own_n, int expert) {
        int lo = 0, hi = own_n;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (int(own_e[mid]) < expert) lo = mid + 1; else hi = mid;
        }
        return lo < own_n && int(own_e[lo]) == expert;
    }

    // Scores the predictions made for this layer and releases their copies. `layer` 0 settles
    // without a target (nothing was demanded).
    void settle_predictions(RankState& s, uint32_t epoch, int layer, const uint16_t* own_e, int own_n) {
        if (s.pend_n == 0) return;
        const bool on_target = layer > 0 && s.pend_epoch == epoch;
        for (int i = 0; i < s.pend_n; ++i) {
            const int32_t key = s.pend_key[i];
            const bool hit = on_target && demanded(own_e, own_n, key % kMaxExperts);
            ++s.n.pf_predicted; ++s.gate_pred;
            if (hit) { ++s.n.pf_correct; ++s.gate_correct; }
            const int slot = s.pend_slot[i];
            if (slot >= 0 && s.key[slot] == key && s.prefetched[slot]) { s.prefetched[slot] = 0; ++s.n.pf_pollution; }
        }
        if (s.gate_pred >= kGateHalveAt) { s.gate_pred >>= 1; s.gate_correct >>= 1; }
        s.pend_n = 0;
    }

    bool gate_open(const RankState& s) const {
        if (s.n.pf_predicted < cfg.gate_warmup) return true;
        return uint64_t(s.gate_correct) * 100u >= uint64_t(cfg.gate_pct) * uint64_t(s.gate_pred);
    }

    void predict_next(RankState& s, int r, uint32_t step, int layer, uint32_t epoch, const uint16_t* hint, int n_hint,
                      EventSink sink, void* ctx) {
        const int next = layer + 1;
        int32_t pred[kMaxPrefetch];
        int np = 0;
        if (cfg.prefetch == Prefetch::Hint) {
            for (int i = 0; i < n_hint && np < cfg.prefetch_cap; ++i) {
                if (owner_of(cfg, next, hint[i]) != r) continue;
                const int32_t key = key_of(next, hint[i]);
                bool dup = false;
                for (int j = 0; j < np; ++j) dup = dup || pred[j] == key;
                if (!dup) pred[np++] = key;
            }
        } else {
            // the experts this rank read at layer + 1 one step ago, most tokens first, then by id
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
        for (int i = 0; i < np; ++i) {
            const int32_t key = pred[i];
            const int expert = key % kMaxExperts;
            s.pend_key[s.pend_n] = key;
            s.pend_slot[s.pend_n] = -1;
            ++s.pend_n;
            const int slot = s.where[key];
            if (slot >= 0) {
                if (cfg.protect_prefetch && s.protect_until[slot] < s.pend_epoch) s.protect_until[slot] = s.pend_epoch;
                ++s.n.pf_already;
                note(s, (uint64_t(uint32_t(key)) << 24) | (uint64_t(Outcome::PrefetchAlready) << 16) | uint64_t(slot));
                emit(sink, ctx, step, layer, r, expert, Outcome::PrefetchAlready, slot, -1);
                continue;
            }
            if (!open) {
                ++s.n.pf_gated;
                note(s, (uint64_t(uint32_t(key)) << 24) | (uint64_t(Outcome::PrefetchGated) << 16) | 0xFFFFull);
                emit(sink, ctx, step, layer, r, expert, Outcome::PrefetchGated, -1, -1);
                continue;
            }
            uint32_t vscore = 0;
            const int victim = choose_victim(s, step, layer, epoch, &vscore);
            if (victim < 0) {
                ++s.n.pf_dropped;
                note(s, (uint64_t(uint32_t(key)) << 24) | (uint64_t(Outcome::PrefetchDrop) << 16) | 0xFFFFull);
                emit(sink, ctx, step, layer, r, expert, Outcome::PrefetchDrop, -1, -1);
                continue;
            }
            const int32_t old = s.key[victim];
            evict(s, victim, epoch);
            install(s, victim, key, step, epoch);
            s.win[victim] = 0;                      // a copy is not a read
            s.prefetched[victim] = 1;
            if (cfg.protect_prefetch) s.protect_until[victim] = s.pend_epoch;
            s.pend_slot[s.pend_n - 1] = int16_t(victim);
            ++s.n.pf_issued;
            s.n.pf_B += cfg.record_B;
            note(s, (uint64_t(uint32_t(key)) << 24) | (uint64_t(Outcome::PrefetchIssue) << 16) | uint64_t(victim));
            note(s, uint64_t(uint32_t(old)) | (uint64_t(1) << 40));
            emit(sink, ctx, step, layer, r, expert, Outcome::PrefetchIssue, victim, old);
        }
    }
};

} // namespace k31_adaptive_cache
