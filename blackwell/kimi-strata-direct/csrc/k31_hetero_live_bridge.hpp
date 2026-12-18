// Kimi K3.1 live heterogeneous planner: a live K31_STRATA_DEMAND_TRACE=1 capture and the live
// 131,072-cell pools of the four cards in, certified depth-band and residency profiles out.
//
// Header-only C++17, host only. NOTHING INCLUDES THIS FILE: it is default off by construction and
// changes no serving path. It is exercised only by kimi-strata-direct/tests/hetero-live-bridge-fixture.cpp
// and review/kimi-hetero-live-planner. It includes k31_heterogeneous_runtime.hpp (#154, which
// composes #145 and #148) read-only and edits nothing. It opens no card and makes no CUDA call.
//
// What it holds:
//   1. parse_demand():  the engine's own trace lines, strictly. D lines have the 14 tab-separated
//                       fields trace_demand() prints; R, B and O lines are checked for shape and
//                       skipped. A step is one (prompt, block) of the chosen phase; a layer's experts
//                       are the union of its D lines; rows are dealt round robin to the narrowest
//                       width that holds them, exactly as kimi-hetero-replay.py `demand` does.
//   2. parse_pools():   a strict key=value snapshot of the live box at 131,072 cells: every card's
//                       total, free and hot-pool bytes, the floor (>= 512 MiB, held NOW on all four
//                       cards), host MemAvailable now (>= the 19 GiB floor) and before the load, 0 B
//                       swap in use, link and read rates. A card's pool for hot records is
//                       hot + free - floor - reserve.
//   3. parse_sidecars(): which sidecars exist and the layers each holds. An engine sidecar fixes
//                       its band: KMUL ends where the K31MUL01 file ends (l1_30), mixed Down and
//                       Late-All3 start where K31MXD01 / K31LA301 start (the engine refuses any
//                       other start). MQR needs the K31MQR01 patch, its digest and a 12S pack.
//   4. candidates():    every launchable profile: early {IQ2, KMUL}, mid {IQ2, MQR}, late {none,
//                       mixed Down, each Late-All3 profile}, and the dynamic cache split {2, 4 a
//                       pool, or 12 a rank dealt to the bands by the trace's own demand}.
//   5. tune():          each candidate is a #154 profile; #154 plan() is its gate (card floor
//                       after the arena, host floor, pin cap, swap) and #154 Runtime replays the
//                       live steps through it. Candidates run on worker threads; results go by
//                       index, so the text does not depend on the thread count.
//   6. The frontier:    not dominated on (replayed expert ns, precision record bytes, MQR, host
//                       headroom: the lesser of the pin and desktop margins). Each member is certified: plan admitted, every step replayed
//                       and Runtime::check() clean, all floors held, its profile text re-parsed to
//                       the same profile, and its env profile accepted by the engine's own parsing
//                       rules. Each gets a ready-to-launch env profile.
//
// The text tune() returns is canonical: scripts/kimi-hetero-tune.py must print it byte for byte.
//
// Labels for everything derived from this file:
//   (A) proposed synthetic model: every price, replay and admission is #154 arithmetic on the
//       live trace and pools it is given; row reuse inside a layer is dealt, not read.
//   (B) installed engine arithmetic (unverified against installed binary): the D line fields,
//       record bytes, band contracts and env rules, read from source text.
//   (C) measured device evidence: none here. The trace and pools a box hands this file are.
#pragma once

#include "k31_heterogeneous_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace k31_hetero_live {

namespace rt = k31_hetero_rt;
namespace sched = k31_mixed_sched;
namespace vram = k31_mixed_vram;

constexpr uint64_t kCtxCells = 131072;        // brief: the 128K serving context
constexpr int kDFields = 14;                  // (B) trace_demand(): D and 13 values
constexpr int kMaxPrompt = 128;
constexpr uint32_t kPrefetchCap = 256;        // as #154's recipes
constexpr int kStageSlots = 2;                // as #154's recipes
constexpr uint32_t kSplitTotal = 12;          // dynamic slots a rank in the demand split: 3 bands x 4
constexpr int kMaxCalls = 112;                // 16 experts x 7 rows

// ---------------------------------------------------------------------------------------------
// Small strict readers, shared by every parser here.
namespace detail {
inline std::vector<std::string_view> split(std::string_view s, char sep) {
    std::vector<std::string_view> out;
    while (true) {
        const size_t at = s.find(sep);
        out.push_back(s.substr(0, at));
        if (at == std::string_view::npos) return out;
        s.remove_prefix(at + 1);
    }
}
inline bool u64(std::string_view s, uint64_t lo, uint64_t hi, uint64_t* out) {
    uint64_t v = 0;
    if (!sched::parse_u64(s, &v) || v < lo || v > hi) return false;
    *out = v;
    return true;
}
inline bool card(std::string_view s) {   // "-1" or 0..3
    uint64_t v = 0;
    return s == "-1" || u64(s, 0, 3, &v);
}
inline bool printable(std::string_view s, size_t max) {
    if (s.empty() || s.size() > max) return false;
    for (char c : s)
        if (c < 0x21 || c > 0x7e) return false;
    return true;
}
inline bool fixed_point(std::string_view s) {   // %.6f / %.9f of a non-negative value
    const size_t dot = s.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 == s.size()) return false;
    for (size_t i = 0; i < s.size(); ++i)
        if (i != dot && (s[i] < '0' || s[i] > '9')) return false;
    return true;
}
inline bool path(std::string_view s) {   // absolute, one word, safe in an env file
    if (s.size() < 2 || s[0] != '/' || !printable(s, 4096)) return false;
    for (char c : s)
        if (c == '"' || c == '\'' || c == '\\' || c == '$' || c == '`') return false;
    return true;
}
inline bool hex64(std::string_view s) {
    if (s.size() != 64) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}
inline std::string list(const uint64_t* v, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
}
// key=value lines as #154's profile: '#' comment lines and blank lines skipped, every key once.
template <class Set>
inline bool key_values(std::string_view text, const char* const* keys, int n, bool all_required, Set set, const char** why) {
    std::vector<int> seen(size_t(n), 0);
    while (!text.empty()) {
        const size_t nl = text.find('\n');
        const std::string_view line = text.substr(0, nl);
        text = nl == std::string_view::npos ? std::string_view() : text.substr(nl + 1);
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos || eq == 0) { *why = "a line is not key=value"; return false; }
        const std::string_view key = line.substr(0, eq), val = line.substr(eq + 1);
        int k = -1;
        for (int i = 0; i < n; ++i)
            if (key == keys[i]) k = i;
        if (k < 0) { *why = "unknown key"; return false; }
        if (seen[size_t(k)]++) { *why = "a key is given twice"; return false; }
        if (!set(k, val)) { *why = "a value is not canonical or not in its range"; return false; }
    }
    if (all_required)
        for (int i = 0; i < n; ++i)
            if (!seen[size_t(i)]) { *why = "a key is missing"; return false; }
    return true;
}
}  // namespace detail

// ---------------------------------------------------------------------------------------------
// 1. The live demand trace.
struct Demand {
    std::string phase;
    uint64_t d_lines = 0, used_lines = 0, other_phase = 0, late_steps = 0, other_lines = 0;
    std::vector<std::vector<sched::LayerCall>> steps;   // [step][layer-1]
    rt::Counts counts;                                  // [layer-1][expert]: uses in the kept steps
    uint64_t widths[4] = {0, 0, 0, 0};                  // layer calls of width 1, 3, 5, 7
    uint64_t band_uses[3] = {0, 0, 0};                  // active experts summed over steps, by engine band
};

inline bool parse_demand(std::string_view text, std::string_view phase, uint64_t max_steps, Demand* out, const char** why) {
    *out = Demand();
    if (phase != "prefill" && phase != "verify") { *why = "the phase must be prefill or verify"; return false; }
    if (!text.empty() && text.back() != '\n') { *why = "the demand trace ends inside a line"; return false; }
    Demand d;
    d.phase = std::string(phase);
    std::map<std::pair<std::string, uint64_t>, size_t> index;
    std::vector<std::vector<std::vector<int>>> sets;   // [step][layer-1] experts, in arrival order
    while (!text.empty()) {
        const size_t nl = text.find('\n');
        const std::string_view line = text.substr(0, nl);
        text.remove_prefix(nl + 1);
        if (line.empty()) { *why = "an empty line in the demand trace"; return false; }
        const std::vector<std::string_view> f = detail::split(line, '\t');
        uint64_t v = 0, block = 0, layer = 0, expert = 0;
        if (f[0] == "D") {
            if (f.size() != size_t(kDFields)) { *why = "a D line does not have 14 fields"; return false; }
            if (!detail::printable(f[1], kMaxPrompt) || (f[2] != "prefill" && f[2] != "verify") || !detail::u64(f[3], 0, UINT64_MAX, &block) ||
                !detail::u64(f[4], 1, uint64_t(rt::kLayers), &layer) || !detail::u64(f[5], 0, uint64_t(rt::kExperts - 1), &expert) ||
                !detail::card(f[6]) || !detail::card(f[7]) || !detail::u64(f[8], 0, 255, &v) || !detail::u64(f[9], 0, 255, &v) ||
                !detail::u64(f[10], 0, UINT64_MAX, &v) || !detail::u64(f[11], 0, UINT64_MAX, &v) || f[12] != "0" || !detail::u64(f[13], 0, 255, &v)) {
                *why = "a D line has a field out of its form";
                return false;
            }
            ++d.d_lines;
            if (f[2] != phase) { ++d.other_phase; continue; }
            const auto key = std::make_pair(std::string(f[1]), block);
            auto it = index.find(key);
            if (it == index.end()) {
                if (max_steps != 0 && sets.size() >= max_steps) { ++d.late_steps; continue; }
                it = index.emplace(key, sets.size()).first;
                sets.emplace_back(size_t(rt::kLayers));
            }
            std::vector<int>& row = sets[it->second][size_t(layer - 1)];
            if (std::find(row.begin(), row.end(), int(expert)) == row.end()) row.push_back(int(expert));
            ++d.used_lines;
        } else if (f[0] == "R") {
            if (f.size() != 3 || !detail::u64(f[1], 0, 3, &v) || !detail::fixed_point(f[2])) { *why = "an R line is out of its form"; return false; }
            ++d.other_lines;
        } else if (f[0] == "B") {
            if (f.size() < 11 || f.size() > 20 || (f.size() - 8) % 3 != 0 || (f[2] != "prefill" && f[2] != "verify") ||
                !detail::u64(f[4], 1, uint64_t(rt::kLayers), &layer)) { *why = "a B line is out of its form"; return false; }
            ++d.other_lines;
        } else if (f[0] == "O") {
            if (f.size() != 7 || (f[2] != "prefill" && f[2] != "verify")) { *why = "an O line is out of its form"; return false; }
            ++d.other_lines;
        } else {
            *why = "an unknown line in the demand trace";
            return false;
        }
    }
    if (sets.empty()) { *why = "no D line of the chosen phase"; return false; }
    d.counts.assign(size_t(rt::kLayers), std::vector<uint32_t>(size_t(rt::kExperts), 0));
    for (auto& step : sets) {
        std::vector<sched::LayerCall> calls;
        for (int layer = 1; layer <= rt::kLayers; ++layer) {
            std::vector<int>& es = step[size_t(layer - 1)];
            if (es.empty()) { *why = "a step of the demand trace has a layer with no expert"; return false; }
            if (es.size() > size_t(kMaxCalls)) { *why = "a layer of the demand trace has more than 112 experts"; return false; }
            std::sort(es.begin(), es.end());
            int width = 7, wi = 3;
            for (int k = 0; k < 4; ++k)
                if (16 * (2 * k + 1) >= int(es.size())) { width = 2 * k + 1; wi = k; break; }
            sched::LayerCall call;
            call.layer = layer;
            call.width = width;
            for (size_t i = 0; i < es.size(); ++i) {
                call.act.push_back(sched::Active{es[i], uint8_t(1u << (i % size_t(width)))});
                ++d.counts[size_t(layer - 1)][size_t(es[i])];
            }
            ++d.widths[wi];
            d.band_uses[sched::band_of(layer)] += es.size();
            calls.push_back(std::move(call));
        }
        d.steps.push_back(std::move(calls));
    }
    *out = std::move(d);
    return true;
}

// The #154 trace text of a demand: what kimi-hetero-replay.py `demand` prints for the same steps.
inline std::string trace_text(const Demand& d) {
    std::string s = "# (A) from a demand trace: rows dealt round robin\n";
    for (int layer = 1; layer <= rt::kLayers; ++layer) {
        s += "K " + std::to_string(layer) + " ";
        for (int e = 0; e < rt::kExperts; ++e) s += (e ? "," : "") + std::to_string(d.counts[size_t(layer - 1)][size_t(e)]);
        s += "\n";
    }
    for (size_t st = 0; st < d.steps.size(); ++st)
        for (const sched::LayerCall& c : d.steps[st]) {
            s += "T " + std::to_string(st + 1) + " " + std::to_string(c.layer) + " " + std::to_string(c.width);
            for (const sched::Active& a : c.act) s += " " + std::to_string(a.expert) + ":" + std::to_string(unsigned(a.rows));
            s += "\n";
        }
    return s;
}

// ---------------------------------------------------------------------------------------------
// 2. The live pools.
struct Pools {
    uint64_t ctx_cells = 0;
    bool matryoshka_12s = false;            // the pack's own layout: the launcher refuses a mismatch
    uint64_t card_total_B[4] = {}, card_free_B[4] = {}, card_hot_B[4] = {}, card_reserve_B[4] = {};
    uint64_t card_floor_B = 0;
    uint64_t mem_available_B = 0, other_pending_B = 0;   // before the load, as #154's profile
    uint64_t live_mem_available_B = 0;      // now, with the server up
    uint64_t swap_total_B = 0, swap_free_B = 0;
    uint64_t host_floor_B = 0, pin_cap_B = 0, resident_already_B = 0;
    uint64_t link_Bps[4] = {}, device_read_Bps = 0;
    uint64_t pool_B[4] = {};                // hot + free - floor - reserve
};

constexpr const char* kPoolKeys[] = {"ctx_cells", "matryoshka_12s", "card_total_B", "card_free_B", "card_hot_B", "card_reserve_B", "card_floor_B",
                                     "mem_available_B", "other_pending_B", "live_mem_available_B", "swap_total_B", "swap_free_B", "host_floor_B",
                                     "pin_cap_B", "resident_already_B", "link_Bps", "device_read_Bps"};
constexpr int kPoolKeyCount = int(sizeof kPoolKeys / sizeof kPoolKeys[0]);

inline bool parse_pools(std::string_view text, Pools* out, const char** why) {
    *out = Pools();
    Pools p;
    uint64_t v = 0;
    auto set = [&](int k, std::string_view val) {
        switch (k) {
            case 0: return detail::u64(val, 1, 1ull << 32, &p.ctx_cells);
            case 1: if (!detail::u64(val, 0, 1, &v)) return false; p.matryoshka_12s = v == 1; return true;
            case 2: return rt::detail::parse_list(val, 4, 1, rt::kMaxPoolB, p.card_total_B);
            case 3: return rt::detail::parse_list(val, 4, 0, rt::kMaxPoolB, p.card_free_B);
            case 4: return rt::detail::parse_list(val, 4, 0, rt::kMaxPoolB, p.card_hot_B);
            case 5: return rt::detail::parse_list(val, 4, 0, rt::kMaxPoolB, p.card_reserve_B);
            case 6: return detail::u64(val, 0, rt::kMaxPoolB, &p.card_floor_B);
            case 7: return detail::u64(val, 0, rt::kMaxBytes, &p.mem_available_B);
            case 8: return detail::u64(val, 0, rt::kMaxBytes, &p.other_pending_B);
            case 9: return detail::u64(val, 0, rt::kMaxBytes, &p.live_mem_available_B);
            case 10: return detail::u64(val, 0, rt::kMaxBytes, &p.swap_total_B);
            case 11: return detail::u64(val, 0, rt::kMaxBytes, &p.swap_free_B);
            case 12: return detail::u64(val, 0, rt::kMaxBytes, &p.host_floor_B);
            case 13: return detail::u64(val, 0, rt::kMaxBytes, &p.pin_cap_B);
            case 14: return detail::u64(val, 0, rt::kMaxBytes, &p.resident_already_B);
            case 15: return rt::detail::parse_list(val, 4, rt::kMinLinkBps, 1ull << 40, p.link_Bps);
            default: return detail::u64(val, 1, rt::kMaxBytes, &p.device_read_Bps);
        }
    };
    if (!detail::key_values(text, kPoolKeys, kPoolKeyCount, true, set, why)) return false;
    if (p.ctx_cells != kCtxCells) { *why = "the pools were not taken at 131,072 cells"; return false; }
    if (p.card_floor_B < uint64_t(rt::kCardFloorMinB)) { *why = "the card floor is below 512 MiB"; return false; }
    for (int r = 0; r < 4; ++r) {
        if (p.card_free_B[r] > p.card_total_B[r] || p.card_hot_B[r] > p.card_total_B[r] - p.card_free_B[r]) { *why = "a card's free and hot bytes exceed its total"; return false; }
        if (p.card_free_B[r] < p.card_floor_B) { *why = "a card has less free memory than the floor now"; return false; }
        if (p.card_hot_B[r] + p.card_free_B[r] < p.card_floor_B + p.card_reserve_B[r]) { *why = "a card's pool is negative after the floor and reserve"; return false; }
        p.pool_B[r] = p.card_hot_B[r] + p.card_free_B[r] - p.card_floor_B - p.card_reserve_B[r];
    }
    if (p.host_floor_B < rt::kHostFloorMinB) { *why = "the host floor is below 19 GiB"; return false; }
    if (p.live_mem_available_B < p.host_floor_B) { *why = "host MemAvailable is below the floor now"; return false; }
    if (p.swap_free_B > p.swap_total_B) { *why = "SwapFree is above SwapTotal"; return false; }
    if (p.swap_free_B != p.swap_total_B) { *why = "swap is in use"; return false; }
    if (p.pin_cap_B == 0 || p.pin_cap_B > rt::kPinCapMaxB) { *why = "the pin cap must be between 1 B and 427 GiB"; return false; }
    if (p.resident_already_B % k31_hetero_store::kRegionAlign != 0) { *why = "resident bytes of a warm restart are not on the 2 MiB grid"; return false; }
    *out = p;
    return true;
}

// ---------------------------------------------------------------------------------------------
// 3. The sidecars on the box. Every key is optional; a band with no sidecar is not offered.
struct Sidecars {
    int mul1_last = 0;                      // 0: none; else the K31MUL01 file holds layers 1..mul1_last
    int mxdown_first = 0;                   // 0: none; else the K31MXD01 file holds mxdown_first..92
    int all3_first[3] = {0, 0, 0};          // q2_q2_q3, q2_q2_mxfp4, q3_q3_q3: first..92
    std::string mul1_path, mxdown_path, all3_path[3], mqr_patch, mqr_sha256;
};

constexpr const char* kSidecarKeys[] = {"mul1", "mxdown", "all3_q2_q2_q3", "all3_q2_q2_mxfp4", "all3_q3_q3_q3", "mqr_patch", "mqr_sha256"};
constexpr const char* kAll3Names[] = {"q2_q2_q3", "q2_q2_mxfp4", "q3_q3_q3"};
constexpr rt::Late kAll3Late[] = {rt::Late::Q2Q2Q3, rt::Late::Q2Q2Mxfp4, rt::Late::Q3Q3Q3};

namespace detail {
// "A-B:/path": the layers the file holds, then where it is.
inline bool ranged(std::string_view val, uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi, uint64_t* a, uint64_t* b, std::string* path_out) {
    const size_t dash = val.find('-'), colon = val.find(':');
    if (dash == std::string_view::npos || colon == std::string_view::npos || colon < dash) return false;
    if (!u64(val.substr(0, dash), a_lo, a_hi, a) || !u64(val.substr(dash + 1, colon - dash - 1), b_lo, b_hi, b)) return false;
    if (!path(val.substr(colon + 1))) return false;
    *path_out = std::string(val.substr(colon + 1));
    return true;
}
}  // namespace detail

inline bool parse_sidecars(std::string_view text, Sidecars* out, const char** why) {
    *out = Sidecars();
    Sidecars s;
    uint64_t a = 0, b = 0;
    auto set = [&](int k, std::string_view val) {
        switch (k) {
            case 0: if (!detail::ranged(val, 1, 1, 1, uint64_t(rt::kKmulLastLayer), &a, &b, &s.mul1_path)) return false; s.mul1_last = int(b); return true;
            case 1: if (!detail::ranged(val, uint64_t(rt::kLateFirstLayer), 92, 92, 92, &a, &b, &s.mxdown_path)) return false; s.mxdown_first = int(a); return true;
            case 2: case 3: case 4:
                if (!detail::ranged(val, uint64_t(rt::kLateFirstLayer), 92, 92, 92, &a, &b, &s.all3_path[k - 2])) return false;
                s.all3_first[k - 2] = int(a);
                return true;
            case 5: if (!detail::path(val)) return false; s.mqr_patch = std::string(val); return true;
            default: if (!detail::hex64(val)) return false; s.mqr_sha256 = std::string(val); return true;
        }
    };
    if (!detail::key_values(text, kSidecarKeys, int(sizeof kSidecarKeys / sizeof kSidecarKeys[0]), false, set, why)) return false;
    if (s.mqr_patch.empty() != s.mqr_sha256.empty()) { *why = "mqr_patch and mqr_sha256 go together"; return false; }
    *out = s;
    return true;
}

// ---------------------------------------------------------------------------------------------
// 4. The candidates.
enum Dyn : int { kD2 = 0, kD4 = 1, kDemand = 2 };
struct Candidate {
    std::string id;
    int kmul_end = 0;
    bool mqr = false;
    int late = 0;                           // 0 none, 1 mixed Down, 2..4 Late-All3 q2_q2_q3, q2_q2_mxfp4, q3_q3_q3
    int late_start = 0;
    int dyn = kD2;
    uint32_t dynamic[4][3] = {};
};

// The demand split: kSplitTotal slots a rank, one a band first, the rest by each band's share of
// the trace's active experts, largest remainder first (ties to the lower band).
inline void demand_split(const Demand& d, uint32_t out[3]) {
    const uint64_t total = d.band_uses[0] + d.band_uses[1] + d.band_uses[2];
    const uint64_t extra = kSplitTotal - 3;
    uint64_t rem[3], given = 0;
    for (int b = 0; b < 3; ++b) {
        out[b] = uint32_t(1 + extra * d.band_uses[b] / total);
        rem[b] = extra * d.band_uses[b] % total;
        given += extra * d.band_uses[b] / total;
    }
    int order[3] = {0, 1, 2};
    std::stable_sort(order, order + 3, [&](int x, int y) { return rem[x] > rem[y]; });
    for (uint64_t k = 0; k < extra - given; ++k) ++out[order[k]];
}

inline std::vector<Candidate> candidates(const Demand& d, const Pools& pools, const Sidecars& s) {
    std::vector<int> early = {0};
    if (s.mul1_last) early.push_back(s.mul1_last);
    std::vector<bool> mids = {false};
    if (pools.matryoshka_12s && !s.mqr_patch.empty()) mids.push_back(true);
    std::vector<std::pair<int, int>> lates = {{0, 0}};
    if (s.mxdown_first) lates.push_back({1, s.mxdown_first});
    for (int i = 0; i < 3; ++i)
        if (s.all3_first[i]) lates.push_back({2 + i, s.all3_first[i]});
    uint32_t split[3];
    demand_split(d, split);
    static const char* const late_tag[] = {"none", "mxdown", "all3q2q3", "all3q2mx", "all3q3"};
    static const char* const dyn_tag[] = {"d2", "d4", "dm"};
    std::vector<Candidate> out;
    for (int k : early)
        for (bool m : mids)
            for (const auto& [late, start] : lates)
                for (int dy = 0; dy < 3; ++dy) {
                    Candidate c;
                    c.kmul_end = k;
                    c.mqr = m;
                    c.late = late;
                    c.late_start = start;
                    c.dyn = dy;
                    for (int r = 0; r < 4; ++r)
                        for (int b = 0; b < 3; ++b) c.dynamic[r][b] = dy == kD2 ? 2 : dy == kD4 ? 4 : split[b];
                    c.id = (k ? "kmul" + std::to_string(k) : std::string("iq2")) + (m ? "-mqr-" : "-iq2-") + late_tag[late] +
                           (late ? "from" + std::to_string(start) : std::string()) + "-" + dyn_tag[dy];
                    out.push_back(std::move(c));
                }
    return out;
}

inline uint64_t ceil_div(uint64_t a, uint64_t b) { return a / b + (a % b != 0); }

// The #154 profile of a candidate on the live pools: the keys of #154's recipe text, in its order.
inline std::string profile_text(const Candidate& c, const Pools& p) {
    const uint64_t late_B = c.late == 0 ? rt::kIq2RecordB : c.late == 1 ? rt::kMixedDownB : rt::kAll3B[c.late - 2];
    const uint64_t rows[3] = {c.kmul_end ? rt::kKmul223B : rt::kIq2RecordB, rt::kIq2RecordB, late_B};
    uint64_t row_ns[3], dyn[12];
    for (int t = 0; t < 3; ++t) row_ns[t] = ceil_div(rows[t] * sched::kNsPerS, p.device_read_Bps);
    for (int i = 0; i < 12; ++i) dyn[i] = c.dynamic[i / 3][i % 3];
    const int late_start = c.late ? c.late_start : rt::kLayers + 1;
    std::string s = "# (A) live tuner candidate " + c.id + " on the live pools at 131,072 cells; record bytes (B)\n";
    s += "experts=" + std::to_string(rt::kExperts) + "\n";
    s += "kmul_end=" + (c.kmul_end ? std::to_string(c.kmul_end) : std::string("off")) + "\n";
    s += "mqr=" + (c.mqr ? std::to_string(c.kmul_end + 1) + "-" + std::to_string(late_start - 1) : std::string("off")) + "\n";
    s += "matryoshka_12s=" + std::to_string(int(p.matryoshka_12s)) + "\n";
    s += "mxdown_start=" + (c.late == 1 ? std::to_string(c.late_start) : std::string("off")) + "\n";
    s += "all3_profile=" + std::string(c.late >= 2 ? kAll3Names[c.late - 2] : "off") + "\n";
    s += "all3_start=" + (c.late >= 2 ? std::to_string(c.late_start) : std::string("off")) + "\n";
    s += "card_pool_B=" + detail::list(p.pool_B, 4) + "\n";
    s += "card_floor_B=" + std::to_string(p.card_floor_B) + "\n";
    s += "mem_available_B=" + std::to_string(p.mem_available_B) + "\n";
    s += "swap_total_B=" + std::to_string(p.swap_total_B) + "\n";
    s += "swap_free_B=" + std::to_string(p.swap_free_B) + "\n";
    s += "other_pending_B=" + std::to_string(p.other_pending_B) + "\n";
    s += "resident_already_B=" + std::to_string(p.resident_already_B) + "\n";
    s += "host_floor_B=" + std::to_string(p.host_floor_B) + "\n";
    s += "pin_cap_B=" + std::to_string(p.pin_cap_B) + "\n";
    s += "dynamic=" + detail::list(dyn, 12) + "\n";
    s += "stage_slots=" + std::to_string(kStageSlots) + "\n";
    s += "link_Bps=" + detail::list(p.link_Bps, 4) + "\n";
    s += "row_ns=" + detail::list(row_ns, 3) + "\n";
    s += "window_uses=0\n";
    s += "prefetch_cap=" + std::to_string(kPrefetchCap) + "\n";
    return s;
}

// The env profile the launcher is started with. Every band switch is written, on or off, in the
// form the engine's own parser takes (k31_mul1_sidecar options(), k31_mxfp4_sidecar
// parse_backend_stitch_env(), k31_late_all3_loader parse()); MATRYOSHKA_12S is the pack's own.
inline std::string env_text(const Candidate& c, const Pools& p, const Sidecars& s) {
    std::string e = "K31_STRATA_MATRYOSHKA_12S=" + std::to_string(int(p.matryoshka_12s)) + "\n";
    if (c.kmul_end)
        e += "K31_STRATA_MUL1_COMPACT_MODE=l1_30\nK31_STRATA_MUL1_END_LAYER=" + std::to_string(c.kmul_end) + "\nK31_STRATA_MUL1_SIDECAR=" + s.mul1_path + "\n";
    else
        e += "K31_STRATA_MUL1_COMPACT_MODE=off\n";
    if (c.mqr)
        e += "K31_STRATA_MQR=1\nK31_STRATA_MQR_PATCH=" + s.mqr_patch + "\nK31_STRATA_MQR_SHA256=" + s.mqr_sha256 + "\n";
    else
        e += "K31_STRATA_MQR=0\n";
    if (c.late == 1)
        e += "K31_STRATA_MIXED_DOWN_FORMAT=mxfp4\nK31_STRATA_MIXED_DOWN_START_LAYER=" + std::to_string(c.late_start) + "\nK31_STRATA_MXFP4_DOWN_SIDECAR=" + s.mxdown_path + "\n";
    else
        e += "K31_STRATA_MIXED_DOWN_FORMAT=off\n";
    if (c.late >= 2)
        e += "K31_STRATA_LATE_ALL3=1\nK31_STRATA_LATE_ALL3_PROFILE=" + std::string(kAll3Names[c.late - 2]) + "\nK31_STRATA_LATE_ALL3_START_LAYER=" +
             std::to_string(c.late_start) + "\nK31_STRATA_LATE_ALL3_SIDECAR=" + s.all3_path[c.late - 2] + "\n";
    else
        e += "K31_STRATA_LATE_ALL3=0\n";
    return e;
}

// The engine's rules for those switches, applied to an env text: nullptr when it would start.
inline const char* env_refusal(std::string_view env) {
    std::map<std::string, std::string> v;
    for (std::string_view line : detail::split(env, '\n')) {
        if (line.empty()) continue;
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos || !v.emplace(std::string(line.substr(0, eq)), std::string(line.substr(eq + 1))).second) return "an env line is not one new NAME=value";
    }
    auto has = [&](const char* k) { return v.count(k) != 0; };
    auto get = [&](const char* k) { return has(k) ? v[k] : std::string(); };
    auto layer = [&](const char* k, int lo, int hi) {
        uint64_t x = 0;
        return has(k) && detail::u64(get(k), uint64_t(lo), uint64_t(hi), &x) ? int(x) : -1;
    };
    if (get("K31_STRATA_MATRYOSHKA_12S") != "0" && get("K31_STRATA_MATRYOSHKA_12S") != "1") return "MATRYOSHKA_12S must be 0 or 1";
    int kmul = 0;
    const std::string mode = get("K31_STRATA_MUL1_COMPACT_MODE");
    if (mode == "off") {
        if (has("K31_STRATA_MUL1_END_LAYER") || has("K31_STRATA_MUL1_SIDECAR")) return "MUL1 is off but has an end layer or sidecar";
    } else if (mode == "l1_30") {
        kmul = layer("K31_STRATA_MUL1_END_LAYER", 1, rt::kKmulLastLayer);
        if (kmul < 0 || !detail::path(get("K31_STRATA_MUL1_SIDECAR"))) return "MUL1 l1_30 needs an end layer 1..30 and a sidecar";
    } else {
        return "MUL1_COMPACT_MODE must be off or l1_30";
    }
    int mx = 0;
    const std::string fmt = get("K31_STRATA_MIXED_DOWN_FORMAT");
    if (fmt == "off") {
        if (has("K31_STRATA_MIXED_DOWN_START_LAYER") || has("K31_STRATA_MXFP4_DOWN_SIDECAR")) return "mixed Down is off but has a start layer or sidecar";
    } else if (fmt == "mxfp4") {
        mx = layer("K31_STRATA_MIXED_DOWN_START_LAYER", rt::kLateFirstLayer, rt::kLayers);
        if (mx < 0 || !detail::path(get("K31_STRATA_MXFP4_DOWN_SIDECAR"))) return "mixed Down needs a start layer 62..92 and a sidecar";
    } else {
        return "MIXED_DOWN_FORMAT must be off or mxfp4";
    }
    const std::string late = get("K31_STRATA_LATE_ALL3");
    if (late == "1") {
        const std::string prof = get("K31_STRATA_LATE_ALL3_PROFILE");
        const int first = layer("K31_STRATA_LATE_ALL3_START_LAYER", rt::kLateFirstLayer, rt::kLayers);
        if ((prof != "q2_q2_q3" && prof != "q2_q2_mxfp4" && prof != "q3_q3_q3") || first < 0 || !detail::path(get("K31_STRATA_LATE_ALL3_SIDECAR")))
            return "Late-All3 needs a profile, a start layer 62..92 and a sidecar";
        if (first <= kmul || mx != 0) return "invalid or overlapping late-all3 settings";
    } else if (late == "0") {
        if (has("K31_STRATA_LATE_ALL3_PROFILE") || has("K31_STRATA_LATE_ALL3_START_LAYER") || has("K31_STRATA_LATE_ALL3_SIDECAR")) return "Late-All3 is off but has settings";
    } else {
        return "LATE_ALL3 must be 0 or 1";
    }
    const std::string mqr = get("K31_STRATA_MQR");
    if (mqr == "1") {
        if (!detail::path(get("K31_STRATA_MQR_PATCH")) || get("K31_STRATA_MATRYOSHKA_12S") != "1" || !detail::hex64(get("K31_STRATA_MQR_SHA256")))
            return "MQR requires a patch and MATRYOSHKA_12S=1";
    } else if (mqr == "0") {
        if (has("K31_STRATA_MQR_PATCH") || has("K31_STRATA_MQR_SHA256")) return "MQR is off but has a patch";
    } else {
        return "MQR must be 0 or 1";
    }
    return nullptr;
}

// ---------------------------------------------------------------------------------------------
// 5. Evaluation.
struct Result {
    bool ok = false;
    std::string stage, refused;             // where and why it stopped
    uint64_t steps = 0, step_ns = 0, hits = 0, misses = 0, link_B = 0, record_sum_B = 0;
    int64_t min_card_free_B = 0, pin_margin_B = 0, desktop_margin_B = 0, margin_B = 0;
    bool checked = false;                   // Runtime::check() after every step
};

inline Result evaluate(const Candidate& c, const Demand& d, const Pools& pools) {
    Result res;
    rt::Profile p;
    const char* why = nullptr;
    if (!rt::parse_profile(profile_text(c, pools), &p, &why)) { res.stage = "profile"; res.refused = why; return res; }
    for (int layer = 1; layer <= rt::kLayers; ++layer) res.record_sum_B += p.record_B(layer);
    rt::Plan plan;
    const vram::LogicalMask members(p.experts, true);
    rt::plan(p, d.counts, &plan, &members);
    res.min_card_free_B = INT64_MAX;
    for (int r = 0; r < rt::kRanks; ++r)
        res.min_card_free_B = std::min(res.min_card_free_B, plan.laid_out ? plan.layout.rank[r].card_free_after_B : plan.card.card_free_after_B[r]);
    res.pin_margin_B = plan.host.pin_margin_B;
    res.desktop_margin_B = plan.host.desktop_margin_B;
    // The arena fills every card down to its floor by design (#148), so the card margin is a gate,
    // not an axis: the margin axis is the host's headroom, the lesser of the pin and desktop margins.
    res.margin_B = std::min(res.pin_margin_B, res.desktop_margin_B);
    if (!plan.ok) { res.stage = "plan"; res.refused = plan.refused; return res; }
    rt::Runtime run;
    if (!run.init(plan, members, &why)) { res.stage = "init"; res.refused = why; return res; }
    res.checked = true;
    for (size_t s = 0; s < d.steps.size(); ++s) {
        rt::StepInput in;
        in.calls = d.steps[s];
        if (s + 1 < d.steps.size()) {
            in.lookahead.assign(size_t(rt::kLayers), std::vector<int>());
            for (int layer = 1; layer <= rt::kLayers; ++layer)
                for (const sched::Active& a : d.steps[s + 1][size_t(layer - 1)].act) in.lookahead[size_t(layer - 1)].push_back(a.expert);
        }
        rt::StepReport rep;
        if (!run.step(in, &rep)) { res.stage = "step"; res.refused = rep.refused_step; return res; }
        if (!run.check(&why)) { res.checked = false; res.stage = "check"; res.refused = why; return res; }
        ++res.steps;
        res.step_ns += rep.step_ns;
        res.hits += rep.hits;
        res.misses += rep.misses;
        for (int r = 0; r < rt::kRanks; ++r) res.link_B += rep.rank_link_B[r];
    }
    res.ok = true;
    res.stage = "done";
    return res;
}

// a is at least as good as b everywhere and better somewhere.
inline bool dominates(const Result& a, bool a_mqr, const Result& b, bool b_mqr) {
    const bool ge = a.step_ns <= b.step_ns && a.record_sum_B >= b.record_sum_B && a_mqr >= b_mqr && a.margin_B >= b.margin_B;
    const bool gt = a.step_ns < b.step_ns || a.record_sum_B > b.record_sum_B || a_mqr > b_mqr || a.margin_B > b.margin_B;
    return ge && gt;
}

// ---------------------------------------------------------------------------------------------
// 6. The tuner.
struct Tuning {
    std::vector<Candidate> cands;
    std::vector<Result> results;
    std::vector<size_t> frontier;           // indices, in frontier order
    std::vector<std::string> certified;     // why a frontier member failed certification, "" when it passed
    std::string text;
};

inline void tune(const Demand& d, const Pools& pools, const Sidecars& s, unsigned threads, Tuning* out) {
    Tuning t;
    t.cands = candidates(d, pools, s);
    t.results.assign(t.cands.size(), Result());
    // MQR changes no record byte and no plan input (#154 plan() never reads it), so a candidate with
    // MQR shares the replay of the same candidate without it; its own profile is still parsed.
    std::vector<size_t> base(t.cands.size());
    for (size_t i = 0; i < t.cands.size(); ++i) {
        base[i] = i;
        if (t.cands[i].mqr)
            for (size_t j = 0; j < i; ++j)
                if (!t.cands[j].mqr && t.cands[j].kmul_end == t.cands[i].kmul_end && t.cands[j].late == t.cands[i].late && t.cands[j].dyn == t.cands[i].dyn) base[i] = j;
    }
    std::vector<size_t> work;
    for (size_t i = 0; i < t.cands.size(); ++i)
        if (base[i] == i) work.push_back(i);
    std::atomic<size_t> next{0};
    auto worker = [&]() {
        for (size_t k = next.fetch_add(1); k < work.size(); k = next.fetch_add(1)) t.results[work[k]] = evaluate(t.cands[work[k]], d, pools);
    };
    const unsigned n = std::max(1u, std::min(threads, unsigned(work.size())));
    std::vector<std::thread> pool;
    for (unsigned w = 1; w < n; ++w) pool.emplace_back(worker);
    worker();
    for (std::thread& th : pool) th.join();
    for (size_t i = 0; i < t.cands.size(); ++i) {
        if (base[i] == i) continue;
        t.results[i] = t.results[base[i]];
        rt::Profile p;
        const char* why = nullptr;
        if (!rt::parse_profile(profile_text(t.cands[i], pools), &p, &why)) {
            t.results[i] = Result();
            t.results[i].stage = "profile";
            t.results[i].refused = why;
        }
    }
    for (size_t i = 0; i < t.cands.size(); ++i) {
        if (!t.results[i].ok) continue;
        bool dominated = false;
        for (size_t j = 0; j < t.cands.size() && !dominated; ++j)
            dominated = j != i && t.results[j].ok && dominates(t.results[j], t.cands[j].mqr, t.results[i], t.cands[i].mqr);
        if (!dominated) t.frontier.push_back(i);
    }
    std::stable_sort(t.frontier.begin(), t.frontier.end(), [&](size_t a, size_t b) {
        const Result &x = t.results[a], &y = t.results[b];
        if (x.step_ns != y.step_ns) return x.step_ns < y.step_ns;
        if (x.record_sum_B != y.record_sum_B) return x.record_sum_B > y.record_sum_B;
        if (t.cands[a].mqr != t.cands[b].mqr) return t.cands[a].mqr;
        if (x.margin_B != y.margin_B) return x.margin_B > y.margin_B;
        return t.cands[a].id < t.cands[b].id;
    });
    // Certification of each frontier member.
    for (size_t i : t.frontier) {
        const Result& r = t.results[i];
        const Candidate& c = t.cands[i];
        std::string why;
        rt::Profile p;
        const char* w = nullptr;
        const std::string ptext = profile_text(c, pools);
        if (!r.ok || !r.checked || r.steps != d.steps.size()) why = "the replay did not finish clean";
        else if (r.min_card_free_B < int64_t(pools.card_floor_B) || r.pin_margin_B < 0 || r.desktop_margin_B < 0) why = "a floor or cap is breached";
        else if (!rt::parse_profile(ptext, &p, &w) || profile_text(c, pools) != ptext) why = "the profile does not re-parse";
        else if (const char* e = env_refusal(env_text(c, pools, s))) why = e;
        t.certified.push_back(why);
    }
    // The text.
    std::string& o = t.text;
    o = "# k31 hetero live tuner v1: (A) #154 arithmetic on the live trace and pools given; (B) record bytes and env rules; (C) none here\n";
    o += "I demand phase=" + d.phase + " steps=" + std::to_string(d.steps.size()) + " d_lines=" + std::to_string(d.d_lines) + " used=" +
         std::to_string(d.used_lines) + " other_phase=" + std::to_string(d.other_phase) + " late_steps=" + std::to_string(d.late_steps) +
         " other_lines=" + std::to_string(d.other_lines) + " widths=" + std::to_string(d.widths[0]) + "/" + std::to_string(d.widths[1]) + "/" +
         std::to_string(d.widths[2]) + "/" + std::to_string(d.widths[3]) + " band_uses=" + std::to_string(d.band_uses[0]) + "/" +
         std::to_string(d.band_uses[1]) + "/" + std::to_string(d.band_uses[2]) + "\n";
    uint64_t min_free = pools.card_free_B[0];
    for (int r = 1; r < 4; ++r) min_free = std::min(min_free, pools.card_free_B[r]);
    o += "I pools pool_B=" + detail::list(pools.pool_B, 4) + " min_free_now_B=" + std::to_string(min_free) + " floor_B=" + std::to_string(pools.card_floor_B) +
         " live_mem_available_B=" + std::to_string(pools.live_mem_available_B) + " host_floor_B=" + std::to_string(pools.host_floor_B) +
         " swap_used_B=0 matryoshka_12s=" + std::to_string(int(pools.matryoshka_12s)) + "\n";
    size_t ok = 0;
    for (size_t i = 0; i < t.cands.size(); ++i) {
        const Result& r = t.results[i];
        ok += r.ok;
        o += "C " + t.cands[i].id + " ok=" + std::to_string(int(r.ok)) + " stage=" + r.stage + " steps=" + std::to_string(r.steps) +
             " step_ns=" + std::to_string(r.step_ns) + " hits=" + std::to_string(r.hits) + " misses=" + std::to_string(r.misses) +
             " link_B=" + std::to_string(r.link_B) + " min_card_free_B=" + std::to_string(r.min_card_free_B) + " pin_margin_B=" +
             std::to_string(r.pin_margin_B) + " desktop_margin_B=" + std::to_string(r.desktop_margin_B) + " margin_B=" + std::to_string(r.margin_B) +
             " record_sum_B=" + std::to_string(r.record_sum_B) + " mqr=" + std::to_string(int(t.cands[i].mqr)) +
             " refused=" + (r.refused.empty() ? std::string("-") : r.refused) + "\n";
    }
    size_t certified = 0;
    for (size_t k = 0; k < t.frontier.size(); ++k) {
        const size_t i = t.frontier[k];
        const Result& r = t.results[i];
        const bool pass = t.certified[k].empty();
        certified += pass;
        o += "F " + std::to_string(k + 1) + " " + t.cands[i].id + " mean_step_ns=" + std::to_string(r.step_ns / r.steps) + " record_sum_B=" +
             std::to_string(r.record_sum_B) + " mqr=" + std::to_string(int(t.cands[i].mqr)) + " margin_B=" + std::to_string(r.margin_B) +
             " certified=" + (pass ? std::string("1") : "0 " + t.certified[k]) + "\n";
    }
    for (size_t k = 0; k < t.frontier.size(); ++k) {
        if (!t.certified[k].empty()) continue;
        const size_t i = t.frontier[k];
        o += "E " + t.cands[i].id + "\n" + env_text(t.cands[i], pools, s) + "E end\n";
    }
    o += "T candidates=" + std::to_string(t.cands.size()) + " replayed=" + std::to_string(work.size()) + " ok=" + std::to_string(ok) +
         " frontier=" + std::to_string(t.frontier.size()) + " certified=" + std::to_string(certified) + "\n";
    *out = std::move(t);
}

}  // namespace k31_hetero_live
