// Kimi K3.1 heterogeneous hot-slot override: a certified per-rank, per-depth-band slot plan, read
// from one environment variable and checked before the hot arena is sized.
//
// Header-only C++17 (also C++20), host only. NOTHING INCLUDES THIS FILE YET: it changes no serving
// path. It is default off: with K31_STRATA_HETERO_SLOT_PLAN unset, empty, "0" or "off", parse()
// returns Status::kOff and the caller keeps its own measured slot counts.
//
// The plan text (one line, at most 512 bytes, fields in this order, nothing else):
//
//   k31hso1:layers=92:bands=30,31,31:slots=444,438,444/457,446,457/429,422,411/280,241,200:
//     reserve_mib=1460,1496,2688,4739:fnv=<16 lowercase hex digits>
//
//   layers       the routed layers the plan covers; it must equal the caller's count.
//   bands        1 to 4 depth bands, as layer counts from layer 1 upward; they must add up to layers.
//   slots        one group a rank, separated by '/', one count a band, separated by ','. A count is
//                full 8,515,584 B records. A rank holds at most 8,192 slots in all.
//   reserve_mib  one value a rank: the MiB the card must still have free after its planned slots,
//                at the moment the arena is sized. It is at least 512 (the card floor), and the
//                planner adds what the card is measured to allocate after the arena.
//   fnv          FNV-1a 64 of every byte before ":fnv=". A plan edited by hand without the
//                planner is refused.
//
// Numbers are canonical decimals: no sign, no leading zero, no space. Any other byte, field, order,
// count or value is refused with a fixed reason, and a refused plan is never partly applied (the
// output Plan stays off). The caller must stop the launch on Status::kRefused: fail closed.
//
// At arena time, admit() checks one rank: planned slots x record bytes + reserve must fit the
// card's free bytes. It refuses instead of clamping, so a box that has less free memory than the
// plan was certified on stops at launch rather than running out of memory under load.
//
// layer_slots() spreads a rank's band total over the band's layers with the rotation of
// k31_mixed_arena::layer_budget() (rank * 23), so a plan of one band reproduces the engine's present
// even spread exactly. A band's layers add up to its total.
//
// Wiring (k31_strata_backend.cu, after the measured full_slots_by_rank[g] and free_b are known):
//
//   k31_hetero_slot_override::Plan hso;
//   const auto hp = k31_hetero_slot_override::from_env(n_gpus_, K31_MOE_LAYERS, hso);
//   if (hp.status == k31_hetero_slot_override::Status::kRefused) { fprintf(stderr, "...%s\n", hp.why); std::abort(); }
//   ... for each g:
//   if (hso.on) {
//       const auto a = k31_hetero_slot_override::admit(hso, g, free_b, K31_EXP_BYTES);
//       if (!a.ok) { fprintf(stderr, "...CUDA%d %s\n", g, a.why); std::abort(); }
//       full_slots_by_rank[g] = int(a.slots);
//   }
//   ... in the layer loop:
//   budgets[r] = hso.on ? k31_mixed_arena::full_width * k31_hetero_slot_override::layer_slots(hso, g, il)
//                       : k31_mixed_arena::layer_budget(full_slots_by_rank[g], il, g, K31_MOE_LAYERS);
//
// Memory and threads: no allocation, no exception, no lock, no global state. parse() writes only
// its output Plan; admit(), band_of() and layer_slots() read a const Plan, so any number of threads
// may call them at once.
//
// Labels used by the review package (review/kimi-live-hetero-profile):
//   (A) proposed synthetic model: the slot plans and every replay that prices them.
//   (B) installed engine arithmetic read from source text: the 8,515,584 B record, 92 routed
//       layers, 4 ranks, the 512 MiB floor, the layer_budget() rotation.
//   (C) measured device evidence: the free-memory snapshots the certified plans were sized on.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace k31_hetero_slot_override {

constexpr int kMaxRanks = 8;
constexpr int kMaxBands = 4;
constexpr int kMaxLayers = 128;
constexpr uint32_t kMaxRankSlots = 16384;
constexpr uint32_t kFloorMiB = 512;               // (B) the card floor
constexpr uint32_t kMaxReserveMiB = 1u << 20;     // 1 TiB
constexpr uint64_t kMaxRecordB = 1ull << 32;
constexpr std::size_t kMaxText = 512;
constexpr int kRankRotation = 23;                 // (B) k31_mixed_arena::layer_budget()
constexpr const char* kEnvName = "K31_STRATA_HETERO_SLOT_PLAN";
constexpr const char* kMagic = "k31hso1";

enum class Status : uint8_t { kOff = 0, kOk = 1, kRefused = 2 };

struct Plan {
    bool on = false;
    int layers = 0;
    int bands = 0;
    int ranks = 0;
    int band_len[kMaxBands] = {};
    int band_first[kMaxBands] = {};               // first layer of each band, from 1
    uint32_t slots[kMaxRanks][kMaxBands] = {};
    uint32_t rank_total[kMaxRanks] = {};
    uint32_t reserve_mib[kMaxRanks] = {};
    uint64_t fnv = 0;
};

struct Parsed {
    Status status;
    const char* why;                              // a fixed string; "ok" or "off" when not refused
};

struct Admission {
    bool ok;
    uint32_t slots;                               // the rank's planned slots (0 when refused)
    uint64_t need_B;                              // slots x record + reserve
    uint64_t free_after_B;                        // free bytes left after the slots (0 when refused)
    const char* why;
};

inline uint64_t fnv1a64(const char* p, std::size_t n) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (std::size_t i = 0; i < n; ++i) {
        h ^= uint8_t(p[i]);
        h *= 0x100000001b3ull;
    }
    return h;
}

namespace detail {

struct Cursor {
    const char* p;
    const char* end;
};

inline bool lit(Cursor& c, const char* s) noexcept {
    for (; *s; ++s, ++c.p) {
        if (c.p == c.end || *c.p != *s) return false;
    }
    return true;
}

inline bool at(const Cursor& c, char ch) noexcept { return c.p != c.end && *c.p == ch; }

inline bool digit(char ch) noexcept { return ch >= '0' && ch <= '9'; }

// A canonical decimal in [lo, hi]: no sign, no leading zero, at most 10 digits.
inline bool num(Cursor& c, uint32_t lo, uint32_t hi, uint32_t* out) noexcept {
    if (c.p == c.end || !digit(*c.p)) return false;
    if (*c.p == '0' && c.p + 1 != c.end && digit(c.p[1])) return false;
    uint64_t v = 0;
    int n = 0;
    while (c.p != c.end && digit(*c.p)) {
        if (++n > 10) return false;
        v = v * 10 + uint64_t(*c.p - '0');
        ++c.p;
    }
    if (v < lo || v > hi) return false;
    *out = uint32_t(v);
    return true;
}

inline int hexval(char ch) noexcept {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    return -1;
}

inline bool same(const char* a, const char* b) noexcept {
    for (; *a && *a == *b; ++a, ++b) {}
    return *a == *b;
}

inline Parsed refuse(const char* why) noexcept { return {Status::kRefused, why}; }

}  // namespace detail

inline bool is_off(const char* text) noexcept {
    return text == nullptr || text[0] == '\0' || detail::same(text, "0") || detail::same(text, "off");
}

// Parses a plan for a box of expected_ranks ranks and expected_layers routed layers. On kOk, out
// holds the plan with out.on set. On kOff or kRefused, out is a default (off) Plan.
inline Parsed parse(const char* text, int expected_ranks, int expected_layers, Plan& out) noexcept {
    using namespace detail;
    out = Plan{};
    if (is_off(text)) return {Status::kOff, "off"};
    if (expected_ranks < 1 || expected_ranks > kMaxRanks || expected_layers < 1 || expected_layers > kMaxLayers) {
        return refuse("the caller's ranks or layers are out of range");
    }
    std::size_t n = 0;
    while (n <= kMaxText && text[n] != '\0') ++n;
    if (n > kMaxText) return refuse("the plan is longer than 512 bytes");
    Cursor c{text, text + n};
    Plan p;
    uint32_t v = 0;
    if (!lit(c, kMagic) || !lit(c, ":layers=")) return refuse("the plan does not start with k31hso1:layers=");
    if (!num(c, 1, kMaxLayers, &v)) return refuse("layers is not a canonical number in 1..128");
    if (int(v) != expected_layers) return refuse("layers is not the engine's layer count");
    p.layers = int(v);
    if (!lit(c, ":bands=")) return refuse("bands is missing");
    int first = 1;
    for (;;) {
        if (p.bands == kMaxBands) return refuse("more than 4 bands");
        if (!num(c, 1, kMaxLayers, &v)) return refuse("a band is not a canonical number in 1..128");
        p.band_first[p.bands] = first;
        p.band_len[p.bands] = int(v);
        first += int(v);
        ++p.bands;
        if (!at(c, ',')) break;
        ++c.p;
    }
    if (first - 1 != p.layers) return refuse("the bands do not add up to layers");
    if (!lit(c, ":slots=")) return refuse("slots is missing");
    for (;;) {
        if (p.ranks == kMaxRanks) return refuse("more than 8 ranks");
        uint64_t total = 0;
        for (int b = 0; b < p.bands; ++b) {
            if (b > 0 && !lit(c, ",")) return refuse("a rank does not have one slot count a band");
            if (!num(c, 0, kMaxRankSlots, &v)) return refuse("a slot count is not a canonical number in 0..16384");
            p.slots[p.ranks][b] = v;
            total += v;
        }
        if (total > kMaxRankSlots) return refuse("a rank has more than 16384 slots");
        p.rank_total[p.ranks] = uint32_t(total);
        ++p.ranks;
        if (!at(c, '/')) break;
        ++c.p;
    }
    if (p.ranks != expected_ranks) return refuse("the plan's rank count is not the engine's");
    if (!lit(c, ":reserve_mib=")) return refuse("reserve_mib is missing");
    for (int r = 0; r < p.ranks; ++r) {
        if (r > 0 && !lit(c, ",")) return refuse("reserve_mib does not have one value a rank");
        if (!num(c, kFloorMiB, kMaxReserveMiB, &v)) return refuse("a reserve is not a canonical number in 512..1048576");
        p.reserve_mib[r] = v;
    }
    const std::size_t body = std::size_t(c.p - text);
    if (!lit(c, ":fnv=")) return refuse("fnv is missing or a field has extra values");
    uint64_t h = 0;
    for (int i = 0; i < 16; ++i) {
        const int x = c.p == c.end ? -1 : hexval(*c.p);
        if (x < 0) return refuse("fnv is not 16 lowercase hex digits");
        h = (h << 4) | uint64_t(x);
        ++c.p;
    }
    if (c.p != c.end) return refuse("bytes follow the fnv field");
    if (h != fnv1a64(text, body)) return refuse("fnv does not match the plan");
    p.fnv = h;
    p.on = true;
    out = p;
    return {Status::kOk, "ok"};
}

inline Parsed from_env(int expected_ranks, int expected_layers, Plan& out) noexcept {
    return parse(std::getenv(kEnvName), expected_ranks, expected_layers, out);
}

// The band that holds a layer (from 1), or -1.
inline int band_of(const Plan& p, int layer) noexcept {
    if (!p.on || layer < 1 || layer > p.layers) return -1;
    for (int b = 0; b < p.bands; ++b) {
        if (layer < p.band_first[b] + p.band_len[b]) return b;
    }
    return -1;
}

// Full-record slots for one rank and one layer, or -1 when the plan is off or the input is out of
// range. Within a band the counts add up to the band's total.
inline int layer_slots(const Plan& p, int rank, int layer) noexcept {
    const int b = band_of(p, layer);
    if (b < 0 || rank < 0 || rank >= p.ranks) return -1;
    const int n = p.band_len[b];
    const int s = int(p.slots[rank][b]);
    const int idx = layer - p.band_first[b];
    return s / n + ((idx + rank * kRankRotation) % n < s % n ? 1 : 0);
}

// Checks one rank at arena time: free_B is the card's free bytes then (after the staging tail),
// record_B the bytes of one slot.
inline Admission admit(const Plan& p, int rank, uint64_t free_B, uint64_t record_B) noexcept {
    if (!p.on) return {false, 0, 0, 0, "the plan is off"};
    if (rank < 0 || rank >= p.ranks) return {false, 0, 0, 0, "the rank is not in the plan"};
    if (record_B == 0 || record_B > kMaxRecordB) return {false, 0, 0, 0, "the record size is outside 1..2^32 bytes"};
    const uint64_t slots_B = uint64_t(p.rank_total[rank]) * record_B;      // <= 2^45
    const uint64_t need = slots_B + (uint64_t(p.reserve_mib[rank]) << 20);   // <= 2^45 + 2^40
    if (need > free_B) return {false, 0, need, 0, "the planned slots and reserve do not fit the card's free memory"};
    return {true, p.rank_total[rank], need, free_B - slots_B, "ok"};
}

}  // namespace k31_hetero_slot_override
