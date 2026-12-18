// Kimi K3.1 heterogeneous runtime orchestrator: three precision tiers at once (early KMUL, mid
// IQ2 with optional MACaQ-R patch, late All-3 or mixed MXFP4 Down) over the merged mixed
// scheduler (#145), heterogeneous cold store (#148) and mixed VRAM arena (#148).
//
// Header-only C++17, host only. NOTHING INCLUDES THIS FILE: it is default off by construction and
// changes no serving path. It is exercised only by kimi-strata-direct/tests/hetero-runtime-fixture.cpp
// and review/kimi-heterogeneous-runtime. It includes, read-only, k31_mixed_scheduler.hpp,
// k31_mixed_vram_arena.hpp and k31_heterogeneous_store.hpp, and edits none of them. It opens no
// card and makes no CUDA call; its "arena" is offset tables.
//
// What it holds:
//   1. env_switch():   K31_STRATA_HETERO_RUNTIME, unset or "0" off, "1" on, anything else refused
//   2. parse_profile(): a strict key=value profile. Every key once, canonical decimals only (no
//                      sign, no space, no leading zero), so a negative or overflowing budget cannot
//                      be written. The four layer bands (KMUL, MQR, mixed Down, Late-All3) are
//                      checked against each other and against the engine contracts of K31MUL01
//                      (l1_30), K31MQR01, K31MXD01 and K31LA301.
//   3. plan():         the admission solver. Tier and record bytes of every layer; frozen placement
//                      on the #148 arena (byte-weighted global p*, variable strides); the layout and
//                      signed card_free_after of every card against its floor (>= 512 MiB); the
//                      cold store layer by layer (#148 plan_store() bound and compared byte for byte
//                      when the tiers fill the engine's three bands); MemAvailable after >= the
//                      host floor (>= 19 GiB), the pin cap, and zero swap through #148 admit().
//   4. Runtime:        the deterministic state machine. One epoch a decode step, starting at 1.
//                      A layer: membership check, in-use pins, lookahead protection, uses, the
//                      #145 plan with true per-layer bytes, then copy-on-miss admission into
//                      same-band dynamic slots with tickets (commit, or O(1) rollback). Exact
//                      per-layer and per-rank accounting; reset() returns to the frozen state.
//   5. Closes the three notes on #148 in this wrapper, without editing the merged headers:
//        (a) a warm restart over an already resident mapping subtracts only the pending bytes from
//            MemAvailable while the pin cap is still checked on the whole mapping;
//        (b) begin_admit() is never reached with epoch 0;
//        (c) the logical mask is checked before begin_admit(), so a non-member never enters a slot.
//
// The tiers need not meet the engine's 30/61 band edges: the arena's band pools then take the
// largest record of their band as stride, and the padding this costs is counted exactly. The
// scheduler always prices the true record bytes of each layer (a per-layer view of its schedule).
//
// Labels used by the review package for everything derived from this file:
//   (A) proposed synthetic model: prices, traces, admission on stated inputs.
//   (B) installed engine arithmetic (unverified against installed binary): record bytes of the
//       sidecar formats, the 256 B slot grid, 32 staging slots, the 2 MiB region grid, the 427 GiB
//       pin cap, all read from source text.
//   (C) measured device evidence: none.
#pragma once

#include "k31_heterogeneous_store.hpp"
#include "k31_mixed_scheduler.hpp"
#include "k31_mixed_vram_arena.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace k31_hetero_rt {

namespace sched = k31_mixed_sched;
namespace vram = k31_mixed_vram;
namespace store = k31_hetero_store;

constexpr int kLayers = 92;                                   // (B) routed layers 1..92
constexpr int kRanks = 4;                                     // (B) cards
constexpr int kBands = 3;                                     // (B) arena and store bands 1..30, 31..61, 62..92
constexpr int kExperts = 616;                                 // (B) k31_late_all3_loader.hpp: the stitched bank is 616 wide
constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
constexpr uint64_t kIq2SlabB = 2838528;                       // (B) one IQ2_XXS matrix
constexpr uint64_t kIq2RecordB = 3 * kIq2SlabB;               // (B) 8,515,584 B, K31_EXP_BYTES
constexpr uint64_t kKmul223B = 4856960;                       // (B) k31_mul1_expert.cuh layout({2,2,3})
constexpr uint64_t kMxfp4DownB = 5849088;                     // (B) k31_mxfp4_down kDownMxfp4Bytes
constexpr uint64_t kMixedDownB = 2 * kIq2SlabB + kMxfp4DownB; // (B) 11,526,144 B: IQ2 Gate and Up, MXFP4 Down
constexpr uint64_t kAll3B[3] = {11956224, 13074432, 14192640}; // (B) k31_late_all3_expert.cuh q2_q2_q3, q2_q2_mxfp4, q3_q3_q3
constexpr int kKmulLastLayer = 30;                            // (B) K31MUL01 l1_30 mode
constexpr int kLateFirstLayer = 62;                           // (B) K31LA301 and K31MXD01: first >= 62
constexpr int64_t kCardFloorMinB = 512ll << 20;               // brief: >= 512 MiB free on every card
constexpr uint64_t kHostFloorMinB = 19 * kGiB;                // brief: >= 19 GiB MemAvailable after the load
constexpr uint64_t kPinCapMaxB = store::kPinCapB;             // (B) 427 GiB
constexpr uint64_t kMaxBytes = 1ull << 50;
constexpr uint64_t kMaxPoolB = 1ull << 40;
constexpr uint32_t kMaxDynamic = 1u << 20;
constexpr uint32_t kMaxPrefetch = 4096;
// 1 MiB/s: below it a full layer (112 records of 14.2 MB) could be priced beyond sched::kMaxNs.
constexpr uint64_t kMinLinkBps = 1ull << 20;
static_assert(112ull * 14192640ull * 1000000000ull / kMinLinkBps + 112ull * 7ull * 1000000000ull < sched::kMaxNs, "a layer is always priceable");
static_assert(kMixedDownB == 11526144 && kIq2RecordB == 8515584, "record bytes");

enum class Tier : uint8_t { Kmul = 0, Mid = 1, Late = 2 };
enum class Late : uint8_t { None = 0, MixedDown = 1, Q2Q2Q3 = 2, Q2Q2Mxfp4 = 3, Q3Q3Q3 = 4 };

inline const char* late_name(Late f) {
    switch (f) {
        case Late::MixedDown: return "mixed_down";
        case Late::Q2Q2Q3: return "q2_q2_q3";
        case Late::Q2Q2Mxfp4: return "q2_q2_mxfp4";
        case Late::Q3Q3Q3: return "q3_q3_q3";
        default: return "none";
    }
}
inline uint64_t late_bytes(Late f) {
    switch (f) {
        case Late::MixedDown: return kMixedDownB;
        case Late::Q2Q2Q3: return kAll3B[0];
        case Late::Q2Q2Mxfp4: return kAll3B[1];
        case Late::Q3Q3Q3: return kAll3B[2];
        default: return kIq2RecordB;
    }
}

// ---------------------------------------------------------------------------------------------
// 1. The switch. Unset and "0" are off; "1" is on; anything else is refused, never read as off.
inline bool env_switch(const char* value, bool* on, const char** why) {
    *on = false;
    if (value == nullptr || std::string_view(value) == "0") return true;
    if (std::string_view(value) == "1") { *on = true; return true; }
    *why = "K31_STRATA_HETERO_RUNTIME must be unset, 0 or 1";
    return false;
}

// ---------------------------------------------------------------------------------------------
// 2. The profile.
struct Profile {
    int experts = 0;
    int kmul_end = 0;                       // 0: no KMUL tier; else layers 1..kmul_end (<= 30)
    bool mqr = false;                       // K31MQR01 patch on the mid tier
    int mqr_first = 0, mqr_last = 0;        // its layers, inside the mid tier
    bool matryoshka_12s = false;            // K31_STRATA_MATRYOSHKA_12S, required by MQR
    int mxdown_start = 0;                   // 0: off; else mixed MXFP4 Down from this layer (62..92)
    Late all3 = Late::None;                 // Late-All3 profile, or None
    int all3_start = 0;                     // 0: off; else 62..92
    uint64_t card_pool_B[kRanks] = {0, 0, 0, 0};   // bytes for hot records above the floor, before staging growth
    uint64_t card_floor_B = 0;              // free bytes every card keeps, >= 512 MiB
    uint64_t mem_available_B = 0, swap_total_B = 0, swap_free_B = 0;   // the host, read before the load
    uint64_t other_pending_B = 0;           // what the rest of the load still takes from MemAvailable
    uint64_t resident_already_B = 0;        // warm restart: bytes of the mapping already resident (2 MiB grid)
    uint64_t host_floor_B = 0;              // MemAvailable after the load, >= 19 GiB
    uint64_t pin_cap_B = 0;                 // <= 427 GiB
    uint32_t dynamic[kRanks][kBands] = {};  // dynamic slots of each pool
    int stage_slots = 0;                    // K staging slots in the scheduler's timeline, 1..32
    uint64_t link_Bps[kRanks] = {0, 0, 0, 0};
    uint64_t row_ns[3] = {0, 0, 0};         // one expert, one row, on a card: KMUL, mid, late tier (A)
    uint64_t window_uses = 0;               // ageing window of the dynamic cache; 0: the arena's default
    uint32_t prefetch_cap = 0;              // lookahead protections a step may place

    int late_start() const { return all3 != Late::None ? all3_start : mxdown_start != 0 ? mxdown_start : kLayers + 1; }
    Late late_format() const { return all3 != Late::None ? all3 : mxdown_start != 0 ? Late::MixedDown : Late::None; }
    Tier tier_of(int layer) const { return layer <= kmul_end ? Tier::Kmul : layer >= late_start() ? Tier::Late : Tier::Mid; }
    uint64_t record_B(int layer) const {
        const Tier t = tier_of(layer);
        return t == Tier::Kmul ? kKmul223B : t == Tier::Late ? late_bytes(late_format()) : kIq2RecordB;
    }
    // Base pack bytes of one expert of this layer that no step reads: replaced by a sidecar.
    uint64_t replaced_base_B(int layer) const {
        const Tier t = tier_of(layer);
        if (t == Tier::Kmul) return kIq2RecordB;
        if (t == Tier::Late) return late_format() == Late::MixedDown ? kIq2SlabB : kIq2RecordB;
        return 0;
    }
    // Bytes of one expert of this layer read from each source: base pack, early sidecar, late sidecar.
    void source_B(int layer, uint64_t out[3]) const {
        out[0] = out[1] = out[2] = 0;
        const Tier t = tier_of(layer);
        if (t == Tier::Kmul) out[1] = kKmul223B;
        else if (t == Tier::Mid) out[0] = kIq2RecordB;
        else if (late_format() == Late::MixedDown) { out[0] = 2 * kIq2SlabB; out[2] = kMxfp4DownB; }
        else out[2] = late_bytes(late_format());
    }
    // True when every engine band holds one tier, so #148's plan_store() can be bound as is.
    bool band_aligned() const {
        return (kmul_end == 0 || kmul_end == 30) && (late_start() == 62 || late_start() == kLayers + 1);
    }
};

namespace detail {
inline bool parse_int(std::string_view s, uint64_t lo, uint64_t hi, uint64_t* out) {
    uint64_t v = 0;
    if (!sched::parse_u64(s, &v) || v < lo || v > hi) return false;
    *out = v;
    return true;
}
inline bool parse_list(std::string_view s, size_t n, uint64_t lo, uint64_t hi, uint64_t* out) {
    for (size_t i = 0; i < n; ++i) {
        const size_t comma = s.find(',');
        const bool last = i + 1 == n;
        if (last != (comma == std::string_view::npos)) return false;
        if (!parse_int(last ? s : s.substr(0, comma), lo, hi, &out[i])) return false;
        if (!last) s.remove_prefix(comma + 1);
    }
    return true;
}
inline bool parse_off_or(std::string_view s, uint64_t lo, uint64_t hi, uint64_t* out) {
    if (s == "off") { *out = 0; return true; }
    return parse_int(s, lo, hi, out);
}
}  // namespace detail

constexpr const char* kKeys[] = {"experts", "kmul_end", "mqr", "matryoshka_12s", "mxdown_start", "all3_profile", "all3_start", "card_pool_B",
                                 "card_floor_B", "mem_available_B", "swap_total_B", "swap_free_B", "other_pending_B", "resident_already_B",
                                 "host_floor_B", "pin_cap_B", "dynamic", "stage_slots", "link_Bps", "row_ns", "window_uses", "prefetch_cap"};
constexpr int kKeyCount = int(sizeof kKeys / sizeof kKeys[0]);

// Lines are "key=value", '#' starts a comment line, blank lines are skipped, nothing else is
// allowed: no space around '=', no trailing space, every key exactly once.
inline bool parse_profile(std::string_view text, Profile* out, const char** why) {
    *out = Profile();
    Profile p;
    int seen[kKeyCount] = {};
    uint64_t v = 0, list[12] = {};
    while (!text.empty()) {
        const size_t nl = text.find('\n');
        std::string_view line = text.substr(0, nl);
        text = nl == std::string_view::npos ? std::string_view() : text.substr(nl + 1);
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos || eq == 0) { *why = "a profile line is not key=value"; return false; }
        const std::string_view key = line.substr(0, eq), val = line.substr(eq + 1);
        int k = -1;
        for (int i = 0; i < kKeyCount; ++i)
            if (key == kKeys[i]) k = i;
        if (k < 0) { *why = "unknown profile key"; return false; }
        if (seen[k]++) { *why = "a profile key is given twice"; return false; }
        bool ok = true;
        switch (k) {
            case 0: ok = detail::parse_int(val, 1, 4096, &v); p.experts = int(v); break;
            case 1: ok = detail::parse_off_or(val, 1, 92, &v); p.kmul_end = int(v); break;
            case 2:
                if (val == "off") { p.mqr = false; break; }
                {
                    const size_t dash = val.find('-');
                    uint64_t a = 0, b = 0;
                    ok = dash != std::string_view::npos && detail::parse_int(val.substr(0, dash), 1, 92, &a) && detail::parse_int(val.substr(dash + 1), 1, 92, &b);
                    p.mqr = true; p.mqr_first = int(a); p.mqr_last = int(b);
                }
                break;
            case 3: ok = detail::parse_int(val, 0, 1, &v); p.matryoshka_12s = v == 1; break;
            case 4: ok = detail::parse_off_or(val, 1, 92, &v); p.mxdown_start = int(v); break;
            case 5:
                if (val == "off") p.all3 = Late::None;
                else if (val == "q2_q2_q3") p.all3 = Late::Q2Q2Q3;
                else if (val == "q2_q2_mxfp4") p.all3 = Late::Q2Q2Mxfp4;
                else if (val == "q3_q3_q3") p.all3 = Late::Q3Q3Q3;
                else ok = false;
                break;
            case 6: ok = detail::parse_off_or(val, 1, 92, &v); p.all3_start = int(v); break;
            case 7: ok = detail::parse_list(val, 4, 0, kMaxPoolB, p.card_pool_B); break;
            case 8: ok = detail::parse_int(val, 0, kMaxPoolB, &p.card_floor_B); break;
            case 9: ok = detail::parse_int(val, 0, kMaxBytes, &p.mem_available_B); break;
            case 10: ok = detail::parse_int(val, 0, kMaxBytes, &p.swap_total_B); break;
            case 11: ok = detail::parse_int(val, 0, kMaxBytes, &p.swap_free_B); break;
            case 12: ok = detail::parse_int(val, 0, kMaxBytes, &p.other_pending_B); break;
            case 13: ok = detail::parse_int(val, 0, kMaxBytes, &p.resident_already_B); break;
            case 14: ok = detail::parse_int(val, 0, kMaxBytes, &p.host_floor_B); break;
            case 15: ok = detail::parse_int(val, 0, kMaxBytes, &p.pin_cap_B); break;
            case 16:
                ok = detail::parse_list(val, 12, 0, kMaxDynamic, list);
                for (int i = 0; ok && i < 12; ++i) p.dynamic[i / kBands][i % kBands] = uint32_t(list[i]);
                break;
            case 17: ok = detail::parse_int(val, 1, uint64_t(sched::kMaxStageSlots), &v); p.stage_slots = int(v); break;
            case 18: ok = detail::parse_list(val, 4, kMinLinkBps, 1ull << 40, p.link_Bps); break;
            case 19: ok = detail::parse_list(val, 3, 1, sched::kNsPerS, p.row_ns); break;
            case 20: ok = detail::parse_int(val, 0, 1ull << 40, &p.window_uses); break;
            default: ok = detail::parse_int(val, 0, kMaxPrefetch, &v); p.prefetch_cap = uint32_t(v); break;
        }
        if (!ok) { *why = "a profile value is not a canonical decimal in its range"; return false; }
    }
    for (int i = 0; i < kKeyCount; ++i)
        if (!seen[i]) { *why = "a profile key is missing"; return false; }
    // The bands, against each other and against the engine's own contracts.
    if (p.experts != kExperts) { *why = "the stitched bank is 616 experts wide"; return false; }
    if (p.kmul_end > kKmulLastLayer) { *why = "the KMUL band must end at layer 30 or before (K31MUL01 l1_30)"; return false; }
    if ((p.all3 == Late::None) != (p.all3_start == 0)) { *why = "Late-All3 needs both a profile and a start layer"; return false; }
    if (p.all3_start != 0 && p.all3_start < kLateFirstLayer) { *why = "the Late-All3 band must start at layer 62 or later (K31LA301)"; return false; }
    if (p.mxdown_start != 0 && p.mxdown_start < kLateFirstLayer) { *why = "the mixed-Down band must start at layer 62 or later (K31MXD01)"; return false; }
    if (p.mxdown_start != 0 && p.all3_start != 0) { *why = "the mixed-Down and Late-All3 bands overlap"; return false; }
    if (p.mqr) {
        if (p.mqr_first > p.mqr_last) { *why = "the MQR band is empty"; return false; }
        if (p.mqr_first <= p.kmul_end) { *why = "the MQR band overlaps the KMUL band"; return false; }
        if (p.mqr_last >= p.late_start()) { *why = "the MQR band overlaps the late band"; return false; }
        if (!p.matryoshka_12s) { *why = "MQR requires MATRYOSHKA_12S=1"; return false; }
    }
    if (p.card_floor_B < uint64_t(kCardFloorMinB)) { *why = "the card floor is below 512 MiB"; return false; }
    if (p.host_floor_B < kHostFloorMinB) { *why = "the host floor is below 19 GiB"; return false; }
    if (p.pin_cap_B == 0 || p.pin_cap_B > kPinCapMaxB) { *why = "the pin cap must be between 1 B and 427 GiB"; return false; }
    if (p.swap_free_B > p.swap_total_B) { *why = "SwapFree is above SwapTotal"; return false; }
    if (p.resident_already_B % store::kRegionAlign != 0) { *why = "resident bytes of a warm restart are not on the 2 MiB grid"; return false; }
    if (p.window_uses != 0 && p.window_uses < uint64_t(kLayers) * uint64_t(p.experts)) { *why = "the ageing window is shorter than the tables it ages"; return false; }
    *out = p;
    return true;
}

// ---------------------------------------------------------------------------------------------
// 3. The plan.
using Counts = std::vector<std::vector<uint32_t>>;   // [layer-1][expert]: how often a profile saw it

struct LayerAccount {
    Tier tier = Tier::Mid;
    uint64_t record_B = 0, stride_B = 0;   // the true record and the slot it takes in its band's pool
    uint32_t frozen[kRanks] = {0, 0, 0, 0};
    uint32_t cold = 0;
    uint64_t region_B = 0, payload_B = 0;  // its cold region (2 MiB grid) and the bytes in it
};

struct Admission {
    bool ok = false;
    int64_t pin_margin_B = 0;              // pin_cap - mapping - h_raw_pinned_delta: the WHOLE mapping
    int64_t mem_available_after_B = 0;     // MemAvailable - pending - h_raw_pinned_delta - other_pending
    int64_t desktop_margin_B = 0;          // mem_available_after - host_floor
    uint64_t pending_B = 0;                // mapping - resident_already
    uint64_t swap_used_B = 0;
    int64_t cold_path_desktop_margin_B = 0;   // what #148 admit() gives when the whole mapping is subtracted
    const char* refused = nullptr;
};

struct Plan {
    Profile profile;
    sched::Schedule arena_schedule;        // band strides' records: the largest record of each engine band
    uint64_t max_record_B = 0;
    std::array<LayerAccount, kLayers + 1> layer{};    // [1..92]
    sched::Placement placement;            // frozen records
    vram::ArenaLayout layout;
    vram::CardBudget card;
    uint64_t tier_padding_B[kRanks] = {0, 0, 0, 0};   // frozen slot bytes above the true record: misaligned tiers
    uint32_t frozen[kRanks][kBands] = {};
    uint64_t frozen_records = 0, cold_records = 0;
    uint64_t mapping_B = 0, payload_B = 0;
    uint64_t read_B[3] = {0, 0, 0};        // base pack, early sidecar, late sidecar
    uint64_t never_read_base_B = 0;
    uint64_t h_raw_pinned_delta_B = 0, h_raw_pinned_total_B = 0;
    bool store_bound = false;              // #148 plan_store() was run on this plan and agreed
    Admission host;
    int64_t min_card_free_B = 0;
    bool laid_out = false;                 // build_layout() was reached: `layout` holds the cards, else `card` does
    bool ok = false;
    const char* refused = nullptr;
};

inline vram::CardSpec card_spec(const Profile& p) {
    vram::CardSpec c;
    for (int r = 0; r < kRanks; ++r) c.headroom_B[r] = int64_t(p.card_pool_B[r] + p.card_floor_B);
    c.base_stage_record_B = kIq2RecordB;
    c.stage_slots = vram::kEngineStagingSlots;
    c.floor_B = int64_t(p.card_floor_B);
    return c;
}

// #148's store schedule for a band-aligned profile.
inline store::Schedule store_schedule(const Profile& p) {
    using store::Source;
    const store::BandFormat early = p.kmul_end == 30 ? store::whole_record_band(Source::EarlySidecar, kKmul223B, kIq2RecordB) : store::iq2_prefix_band(12);
    const Late f = p.late_format();
    const store::BandFormat late = f == Late::None ? store::iq2_prefix_band(12) : f == Late::MixedDown ? store::late_mxfp4_down_band()
                                                                                    : store::whole_record_band(Source::LateSidecar, late_bytes(f), kIq2RecordB);
    return store::schedule_of(p.experts, early, store::iq2_prefix_band(12), late);
}

// The warm-restart wrapper of #148 admit() (note a). With resident_already 0 it is admit() itself.
inline Admission admit_host(const Profile& p, uint64_t mapping_B, uint64_t h_raw_delta_B) {
    Admission a;
    if (p.resident_already_B > mapping_B) { a.refused = "more bytes are said to be resident than the mapping has"; return a; }
    store::AdmissionInput whole;
    whole.cold_pinned_B = mapping_B; whole.h_raw_pinned_delta_B = h_raw_delta_B; whole.other_pending_B = p.other_pending_B;
    whole.host.mem_available_B = p.mem_available_B; whole.host.swap_total_B = p.swap_total_B; whole.host.swap_free_B = p.swap_free_B;
    whole.pin_cap_B = p.pin_cap_B; whole.floor_B = p.host_floor_B;
    store::AdmissionInput pending = whole;
    pending.cold_pinned_B = mapping_B - p.resident_already_B;
    const store::Admission w = store::admit(whole), q = store::admit(pending);
    a.pin_margin_B = w.pin_margin_B;
    a.cold_path_desktop_margin_B = w.desktop_margin_B;
    a.mem_available_after_B = q.mem_available_after_B;
    a.desktop_margin_B = q.desktop_margin_B;
    a.pending_B = pending.cold_pinned_B;
    a.swap_used_B = q.swap_used_B;
    if (mapping_B % store::kRegionAlign != 0) a.refused = "the cold store is not a whole number of 2 MiB pages";
    else if (a.pin_margin_B < 0) a.refused = "cold_pinned + h_raw_pinned_delta is above the pin cap";
    else if (a.desktop_margin_B < 0) a.refused = "MemAvailable after the load would be below the host floor";
    else if (a.swap_used_B != 0) a.refused = "swap is in use";
    a.ok = a.refused == nullptr;
    return a;
}

inline bool fail(Plan* out, const char* why) { out->ok = false; out->refused = why; return false; }

// Returns false with plan->refused set on the FIRST gate that fails. The arithmetic that was
// reached stays filled, so a report shows the breach as a signed number.
// `members` is the logical mask the runtime will be started with (nullptr: every expert). A
// record that is not a member is never frozen on a card: it stays in the cold store only.
inline bool plan(const Profile& p, const Counts& counts, Plan* out, const vram::LogicalMask* members = nullptr) {
    *out = Plan();
    out->profile = p;
    if (p.experts != kExperts) return fail(out, "the stitched bank is 616 experts wide");
    if (members && (members->experts != p.experts || members->bits.size() != vram::logical_mask_bytes(p.experts))) return fail(out, "the logical mask is not for this profile");
    if (counts.size() != size_t(kLayers)) return fail(out, "the profile counts must have 92 layers");
    for (const auto& row : counts)
        if (row.size() != size_t(p.experts)) return fail(out, "a layer of the profile counts does not have one count for every expert");
    // Tiers and the arena schedule: each engine band's pool strides at its largest record.
    sched::Schedule sa;
    sa.experts = p.experts;
    for (int layer = 1; layer <= kLayers; ++layer) {
        LayerAccount& a = out->layer[size_t(layer)];
        a.tier = p.tier_of(layer);
        a.record_B = p.record_B(layer);
        const int b = sched::band_of(layer);
        sa.band_bytes[b] = std::max(sa.band_bytes[b], a.record_B);
    }
    for (uint64_t b : sa.band_bytes) out->max_record_B = std::max(out->max_record_B, b);
    for (int layer = 1; layer <= kLayers; ++layer) out->layer[size_t(layer)].stride_B = vram::stride_of(sa.band_bytes[sched::band_of(layer)]);
    out->arena_schedule = sa;
    // Cards.
    const vram::CardSpec card = card_spec(p);
    out->card = vram::card_budget(card, out->max_record_B);
    for (int r = 0; r < kRanks; ++r) {
        uint64_t dyn = 0;
        for (int b = 0; b < kBands; ++b) dyn += uint64_t(p.dynamic[r][b]) * vram::stride_of(sa.band_bytes[b]);
        if (out->card.refused == nullptr && int64_t(dyn) > out->card.hot_B[r]) out->card.refused = "the dynamic slots alone do not fit the rank";
    }
    if (out->card.refused) {
        out->min_card_free_B = out->card.card_free_after_B[0];
        for (int r = 1; r < kRanks; ++r) out->min_card_free_B = std::min(out->min_card_free_B, out->card.card_free_after_B[r]);
        return fail(out, out->card.refused);
    }
    // Frozen placement: global p*, byte weighted, on the arena's slot strides (#148 place_frozen).
    vram::Profile weighted;
    const char* why = nullptr;
    if (!vram::byte_weighted(sa, counts, &weighted, &why)) return fail(out, why);
    if (!vram::place_frozen(sa, out->max_record_B, card, p.dynamic, weighted, sched::PlacePolicy::GlobalBalanced, false, &out->placement, &why)) return fail(out, why);
    if (members)
        for (int key = 0; key < kLayers * p.experts; ++key) {
            const int r = out->placement.owner[size_t(key)];
            if (r < 0 || members->test_key(key)) continue;
            const int b = sched::band_of(key / p.experts + 1);
            out->placement.owner[size_t(key)] = int8_t(-1);
            out->placement.used_bytes[r] -= vram::stride_of(sa.band_bytes[b]);
            --out->placement.records[r][b];
        }
    for (int r = 0; r < kRanks; ++r)
        for (int b = 0; b < kBands; ++b) out->frozen[r][b] = out->placement.records[r][b];
    out->laid_out = true;
    if (!vram::build_layout(sa, out->max_record_B, out->frozen, p.dynamic, card, &out->layout)) {
        out->min_card_free_B = out->layout.rank[0].card_free_after_B;
        for (int r = 1; r < kRanks; ++r) out->min_card_free_B = std::min(out->min_card_free_B, out->layout.rank[r].card_free_after_B);
        return fail(out, out->layout.refused);
    }
    out->min_card_free_B = out->layout.rank[0].card_free_after_B;
    for (int r = 1; r < kRanks; ++r) out->min_card_free_B = std::min(out->min_card_free_B, out->layout.rank[r].card_free_after_B);
    // The cold store, layer by layer: every record not frozen on a card, at its true size.
    store::ResidentMask resident(p.experts);
    for (int layer = 1; layer <= kLayers; ++layer) {
        LayerAccount& a = out->layer[size_t(layer)];
        uint64_t src[3];
        p.source_B(layer, src);
        for (int e = 0; e < p.experts; ++e) {
            const int r = out->placement.owner_of(layer, e);
            if (r >= 0) {
                ++a.frozen[r];
                out->tier_padding_B[r] += a.stride_B - a.record_B;
                resident.set(layer, e, true);
                ++out->frozen_records;
            } else {
                ++a.cold;
            }
        }
        a.payload_B = uint64_t(a.cold) * a.record_B;
        uint64_t rounded = 0;
        if (!store::align_up_ok(a.payload_B, store::kRegionAlign, &rounded)) return fail(out, "a cold region overflows");
        a.region_B = rounded;
        out->mapping_B += a.region_B;
        out->payload_B += a.payload_B;
        out->cold_records += a.cold;
        for (int k = 0; k < 3; ++k) out->read_B[k] += uint64_t(a.cold) * src[k];
        out->never_read_base_B += uint64_t(p.experts) * p.replaced_base_B(layer);
    }
    // #148's store planner, bound as is when every engine band holds one tier: it must agree.
    if (p.band_aligned()) {
        store::StorePlan sp;
        if (!store::plan_store(store_schedule(p), resident, store::kRegionAlign, &sp)) return fail(out, sp.refused);
        uint64_t never = 0;
        for (uint64_t b : sp.never_read_base_B) never += b;
        if (sp.mapping_B != out->mapping_B || sp.payload_B != out->payload_B || sp.cold_records != out->cold_records || never != out->never_read_base_B ||
            sp.read_B[0] != out->read_B[0] || sp.read_B[1] != out->read_B[1] || sp.read_B[2] != out->read_B[2] || sp.resident_records != out->frozen_records)
            return fail(out, "the runtime's cold plan differs from the store's");
        out->store_bound = true;
    }
    out->h_raw_pinned_delta_B = store::h_raw_pinned_delta_B(out->max_record_B);
    out->h_raw_pinned_total_B = store::h_raw_pinned_total_B(out->max_record_B);
    out->host = admit_host(p, out->mapping_B, out->h_raw_pinned_delta_B);
    if (!out->host.ok) return fail(out, out->host.refused);
    out->ok = true;
    return true;
}

// ---------------------------------------------------------------------------------------------
// 4. The runtime.
enum Reason : int {   // why a copy-on-miss admission did not begin; the order is the event log's
    kAdmitted = 0, kNotMember = 1, kEpochZero = 2, kAlreadyResident = 3, kNoDynamicSlot = 4, kAllHeld = 5, kNotHotter = 6, kOther = 7, kReasons = 8
};
inline int reason_of(std::string_view why) {
    if (why == "the record is already resident" || why == "the record is already being loaded") return kAlreadyResident;
    if (why == "the rank has no dynamic slot in this band") return kNoDynamicSlot;
    if (why == "every slot in the window is pinned, protected or loading") return kAllHeld;
    if (why == "the record is not used more than the slot it would take") return kNotHotter;
    return kOther;
}

struct LayerReport {
    int layer = 0, critical = 0;
    uint64_t makespan_ns = 0;
    uint64_t finish_ns[kRanks] = {0, 0, 0, 0}, copies[kRanks] = {0, 0, 0, 0}, link_B[kRanks] = {0, 0, 0, 0};
    uint32_t hot = 0, cold = 0;
};
struct Event {   // one copy-on-miss admission, in the order it was tried
    int layer = 0, expert = 0, rank = 0;
    int reason = kAdmitted;
    uint32_t slot = 0;
    int32_t evicted_key = -1;     // the record it displaced, or -1 for an empty slot
    bool rolled_back = false;
};
struct StepReport {
    uint32_t epoch = 0;
    std::vector<LayerReport> layers;
    std::vector<Event> events;
    uint64_t step_ns = 0;          // sum over layers of the makespan: layers run in order
    uint64_t rank_ns[kRanks] = {0, 0, 0, 0}, rank_link_B[kRanks] = {0, 0, 0, 0};
    uint32_t critical_layers[kRanks] = {0, 0, 0, 0};   // layers whose slowest rank was this one
    uint64_t hits = 0, misses = 0, protected_n = 0;
    uint64_t begun = 0, committed = 0, rolled_back = 0, evicted = 0, refused[kReasons] = {};
    const char* refused_step = nullptr;
};
struct StepInput {
    std::vector<sched::LayerCall> calls;                         // 92, layer 1 first
    std::vector<std::vector<int>> lookahead;                     // 92 or empty: experts the next step will use, by layer
    uint64_t fail_seed = 0;                                      // with fail_ppm: which copies fail and roll back (A)
    uint32_t fail_ppm = 0;
    // Optional hooks for a test that runs the plans: on_plan sees every layer's plan before any
    // admission of that layer (false stops the step: it is refused and the runtime must be reset);
    // on_write is called for a committed admission after mark_written() and before commit_admit().
    std::function<bool(const sched::LayerCall&, const sched::LayerPlan&)> on_plan;
    std::function<void(int rank, uint32_t slot, int layer, int expert)> on_write;
};

class Runtime {
public:
    bool init(const Plan& plan, const vram::LogicalMask& members, const char** why) {
        *this = Runtime();
        if (!plan.ok) { *why = "the plan was refused"; return false; }
        if (members.experts != plan.profile.experts) { *why = "the logical mask is not for this plan"; return false; }
        if (!cache_.init(plan.layout, plan.placement, members, why, plan.profile.window_uses)) return false;
        plan_ = &plan;
        members_ = members;
        sealed_ = members;
        cur_.experts = plan.profile.experts;
        cur_.owner = plan.placement.owner;
        ready_ = true;
        return true;
    }
    // Back to the frozen state of the plan: every dynamic slot empty, every count zero.
    bool reset(const char** why) {
        if (!ready_) { *why = "the runtime is not initialised"; return false; }
        const Plan* p = plan_;
        const vram::LogicalMask m = members_;
        return init(*p, m, why);
    }

    // The note (b) and (c) wrapper of begin_admit(). Membership first, then epoch >= 1.
    bool begin_admit(int rank, int layer, int expert, uint32_t epoch, vram::Ticket* t, int* reason) {
        *t = vram::Ticket();
        if (layer < 1 || layer > kLayers || expert < 0 || expert >= members_.experts || !members_.test(layer, expert)) { *reason = kNotMember; return false; }
        if (epoch == 0) { *reason = kEpochZero; return false; }
        const char* why = nullptr;
        if (!cache_.begin_admit(rank, layer, expert, epoch, t, &why)) { *reason = reason_of(why); return false; }
        *reason = kAdmitted;
        return true;
    }

    // One decode step. Everything is checked before the first change; a refused step changes nothing.
    bool step(const StepInput& in, StepReport* rep) {
        *rep = StepReport();
        if (!ready_) { rep->refused_step = "the runtime is not initialised"; return false; }
        if (broken_) { rep->refused_step = "a step stopped half way: reset() first"; return false; }
        const Profile& p = plan_->profile;
        if (in.calls.size() != size_t(kLayers)) { rep->refused_step = "a step needs one call for each of the 92 layers"; return false; }
        if (!in.lookahead.empty() && in.lookahead.size() != size_t(kLayers)) { rep->refused_step = "the lookahead must be empty or name 92 layers"; return false; }
        if (in.fail_ppm > sched::kPpm) { rep->refused_step = "the failure share must be at most 1000000 ppm"; return false; }
        if (epoch_ == UINT32_MAX) { rep->refused_step = "the epoch counter is exhausted"; return false; }
        for (int layer = 1; layer <= kLayers; ++layer) {
            const sched::LayerCall& c = in.calls[size_t(layer - 1)];
            const char* why = nullptr;
            if (c.layer != layer || !sched::valid_call(view(layer), c, &why)) { rep->refused_step = why ? why : "a call is not for its layer"; return false; }
            for (const sched::Active& a : c.act)
                if (!members_.test(layer, a.expert)) { rep->refused_step = "a call names an expert that is not a member of its layer"; return false; }
            if (!in.lookahead.empty())
                for (int e : in.lookahead[size_t(layer - 1)])
                    if (e < 0 || e >= p.experts) { rep->refused_step = "the lookahead names an expert outside the layer"; return false; }
        }
        const uint32_t epoch = ++epoch_;
        rep->epoch = epoch;
        uint32_t protections = 0;
        for (int layer = 1; layer <= kLayers; ++layer) {
            const sched::LayerCall& call = in.calls[size_t(layer - 1)];
            // In-use pins: a record this call computes from cannot be the victim of its own misses.
            std::vector<vram::SlotRef> pinned;
            for (const sched::Active& a : call.act) {
                vram::SlotRef ref;
                if (cache_.find(layer, a.expert, &ref) && cache_.pin(ref)) pinned.push_back(ref);
            }
            // Lookahead protection: resident records the next step names stay through this epoch.
            if (!in.lookahead.empty())
                for (int e : in.lookahead[size_t(layer - 1)])
                    if (protections < p.prefetch_cap && cache_.protect(layer, e, epoch)) { ++protections; ++rep->protected_n; }
            // Uses, then the plan on what is resident now.
            for (const sched::Active& a : call.act) {
                vram::SlotRef ref;
                if (cache_.touch(layer, a.expert, &ref)) ++rep->hits; else ++rep->misses;
            }
            sched::LayerPlan lp;
            if (!sched::plan_layer(view(layer), cur_, costs(layer), call, &lp)) {   // unreachable with a parsed profile; fail closed all the same
                rep->refused_step = lp.refused; release(pinned); broken_ = true; return false;
            }
            LayerReport lr;
            lr.layer = layer; lr.critical = lp.critical; lr.makespan_ns = lp.makespan_ns;
            for (int r = 0; r < kRanks; ++r) {
                lr.finish_ns[r] = lp.finish_ns[r]; lr.copies[r] = lp.copies[r]; lr.link_B[r] = lp.link_bytes[r];
                rep->rank_ns[r] += lp.finish_ns[r]; rep->rank_link_B[r] += lp.link_bytes[r];
            }
            lr.cold = lp.cold; lr.hot = uint32_t(call.act.size()) - lp.cold;
            rep->step_ns += lp.makespan_ns;
            if (lp.critical >= 0 && lp.critical < kRanks) ++rep->critical_layers[lp.critical];
            rep->layers.push_back(lr);
            if (in.on_plan && !in.on_plan(call, lp)) { rep->refused_step = "the plan's run was refused"; release(pinned); broken_ = true; return false; }
            // Copy-on-miss: each copied record asks for a dynamic slot of its band on the rank it went to.
            std::vector<std::pair<vram::Ticket, size_t>> live;
            for (int r = 0; r < kRanks; ++r)
                for (int i : lp.queue[r]) {
                    if (lp.jobs[size_t(i)].hot) continue;
                    Event ev;
                    ev.layer = layer; ev.expert = call.act[size_t(i)].expert; ev.rank = r;
                    vram::Ticket t;
                    if (begin_admit(r, layer, ev.expert, epoch, &t, &ev.reason)) {
                        ++rep->begun;
                        ev.slot = t.slot; ev.evicted_key = t.old_key;
                        live.emplace_back(t, rep->events.size());
                    } else {
                        ++rep->refused[ev.reason];
                    }
                    rep->events.push_back(ev);
                }
            // The copies land at the end of the layer: commit, or roll back a failed one in O(1).
            for (auto& [t, at] : live) {
                Event& ev = rep->events[at];
                const bool failed = in.fail_ppm != 0 && sched::mix64(in.fail_seed ^ (uint64_t(epoch) << 40) ^ (uint64_t(layer) << 20) ^ uint64_t(ev.expert)) % sched::kPpm < in.fail_ppm;
                if (failed) {
                    cache_.cancel_admit(&t);
                    ev.rolled_back = true;
                    ++rep->rolled_back;
                    continue;
                }
                cache_.mark_written(&t);
                if (in.on_write) in.on_write(ev.rank, t.slot, layer, ev.expert);
                cache_.commit_admit(&t);
                ++rep->committed;
                const int key = (layer - 1) * p.experts + ev.expert;
                cur_.owner[size_t(key)] = int8_t(ev.rank);
                if (ev.evicted_key >= 0) { cur_.owner[size_t(ev.evicted_key)] = int8_t(-1); ++rep->evicted; }
            }
            release(pinned);
        }
        return true;
    }

    // Everything that must hold between steps: the arena's own invariants, the plan's view of
    // residency equal to the arena's, and the logical mask untouched by any slot change.
    bool check(const char** why) const {
        if (!ready_) { *why = "the runtime is not initialised"; return false; }
        if (!cache_.check_invariants(why)) return false;
        if (cache_.loading() != 0) { *why = "a ticket is still open between steps"; return false; }
        if (cache_.to_placement().owner != cur_.owner) { *why = "the plan's residency differs from the arena's"; return false; }
        const vram::MaskCheck m = vram::check_mask_decoupled(sealed_, members_, cache_);
        if (!m.ok) { *why = "the logical mask changed or a resident record is not a member"; return false; }
        return true;
    }

    // The scheduler's per-layer view: every band at this layer's true record bytes and row time.
    sched::Schedule view(int layer) const {
        sched::Schedule s;
        s.experts = plan_->profile.experts;
        const uint64_t b = plan_->profile.record_B(layer);
        s.band_bytes[0] = s.band_bytes[1] = s.band_bytes[2] = b;
        return s;
    }
    sched::Costs costs(int layer) const {
        const Profile& p = plan_->profile;
        sched::Costs c;
        for (int r = 0; r < kRanks; ++r) c.link_Bps[r] = p.link_Bps[r];
        const uint64_t t = p.row_ns[int(p.tier_of(layer))];
        c.dev_row_ns[0] = c.dev_row_ns[1] = c.dev_row_ns[2] = t;
        c.ddr_Bps = 1;   // unused: no CPU policy
        c.stage_slots = p.stage_slots;
        c.cpu = sched::CpuPolicy::None;
        return c;
    }

    const vram::SameBandCache& cache() const { return cache_; }
    vram::SameBandCache& cache_for_test() { return cache_; }
    const sched::Placement& residency() const { return cur_; }
    uint32_t epoch() const { return epoch_; }

private:
    void release(const std::vector<vram::SlotRef>& pinned) {
        for (const vram::SlotRef& ref : pinned) cache_.unpin(ref);
    }
    const Plan* plan_ = nullptr;
    vram::SameBandCache cache_;
    vram::LogicalMask members_, sealed_;
    sched::Placement cur_;
    uint32_t epoch_ = 0;
    bool ready_ = false, broken_ = false;
};

// ---------------------------------------------------------------------------------------------
// The event log: one canonical text the Python replay must reproduce byte for byte.
inline std::string plan_line(const Plan& p) {
    std::string s = "P ok=" + std::to_string(int(p.ok)) + " refused=" + std::string(p.refused ? "1" : "0");
    s += " max_record_B=" + std::to_string(p.max_record_B);
    for (int b = 0; b < kBands; ++b) s += " band" + std::to_string(b) + "_B=" + std::to_string(p.arena_schedule.band_bytes[b]);
    for (int r = 0; r < kRanks; ++r) {
        s += " r" + std::to_string(r) + "=";
        for (int b = 0; b < kBands; ++b) s += std::to_string(p.frozen[r][b]) + (b + 1 < kBands ? "/" : "");
        // Refused before the layout: the card budget's signed free bytes, so the breach shows (the replay does the same).
        const int64_t free_B = p.laid_out ? p.layout.rank[r].card_free_after_B : p.card.card_free_after_B[r];
        s += ":" + std::to_string(p.layout.rank[r].hot_B) + ":" + std::to_string(free_B) + ":" + std::to_string(p.tier_padding_B[r]);
    }
    s += " frozen=" + std::to_string(p.frozen_records) + " cold=" + std::to_string(p.cold_records) + " mapping_B=" + std::to_string(p.mapping_B) +
         " payload_B=" + std::to_string(p.payload_B) + " read_B=" + std::to_string(p.read_B[0]) + "/" + std::to_string(p.read_B[1]) + "/" + std::to_string(p.read_B[2]) +
         " never_read_B=" + std::to_string(p.never_read_base_B) + " h_raw_delta_B=" + std::to_string(p.h_raw_pinned_delta_B) +
         " pin_margin_B=" + std::to_string(p.host.pin_margin_B) + " desktop_margin_B=" + std::to_string(p.host.desktop_margin_B) +
         " cold_path_margin_B=" + std::to_string(p.host.cold_path_desktop_margin_B) + " store_bound=" + std::to_string(int(p.store_bound));
    return s;
}
inline std::string step_lines(const StepReport& r) {
    std::string s;
    for (const LayerReport& l : r.layers) {
        s += "L " + std::to_string(r.epoch) + " " + std::to_string(l.layer) + " " + std::to_string(l.critical) + " " + std::to_string(l.makespan_ns);
        for (int k = 0; k < kRanks; ++k) s += " " + std::to_string(l.finish_ns[k]) + ":" + std::to_string(l.copies[k]);
        s += " " + std::to_string(l.hot) + "/" + std::to_string(l.cold) + "\n";
    }
    for (const Event& e : r.events) {
        s += "A " + std::to_string(r.epoch) + " " + std::to_string(e.layer) + " " + std::to_string(e.expert) + " " + std::to_string(e.rank) + " ";
        if (e.reason != kAdmitted) s += "refused:" + std::to_string(e.reason) + "\n";
        else s += std::to_string(e.slot) + " " + std::to_string(e.evicted_key) + (e.rolled_back ? " rollback\n" : " commit\n");
    }
    s += "S " + std::to_string(r.epoch) + " ns=" + std::to_string(r.step_ns) + " hits=" + std::to_string(r.hits) + " misses=" + std::to_string(r.misses) +
         " protected=" + std::to_string(r.protected_n) + " begun=" + std::to_string(r.begun) + " committed=" + std::to_string(r.committed) +
         " rolled_back=" + std::to_string(r.rolled_back) + " evicted=" + std::to_string(r.evicted);
    for (int k = 0; k < kRanks; ++k) s += " r" + std::to_string(k) + "=" + std::to_string(r.rank_ns[k]) + ":" + std::to_string(r.rank_link_B[k]) + ":" + std::to_string(r.critical_layers[k]);
    s += " refused=";
    for (int k = 1; k < kReasons; ++k) s += std::to_string(r.refused[k]) + (k + 1 < kReasons ? "/" : "");
    return s + "\n";
}

}  // namespace k31_hetero_rt
