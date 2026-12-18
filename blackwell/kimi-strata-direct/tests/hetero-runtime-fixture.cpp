// Host fixture for k31_heterogeneous_runtime.hpp. No GPU, no model file, no network.
//
//   hetero-runtime-fixture                       unit checks; the last line is "N checks, M failed"
//   hetero-runtime-fixture --replay PROFILE TRACE the event log of a replay (plan line, then every
//                                                layer, admission and step line), which
//                                                scripts/kimi-hetero-replay.py must reproduce byte
//                                                for byte
//
// Trace text (written by kimi-hetero-replay.py):
//   K <layer> <c0>,<c1>,...      profile counts of a layer, 92 lines
//   X <layer> <expert>           that expert is NOT a member of the layer's logical set
//   F <seed> <ppm>               copies that fail and roll back (A), at most one line
//   T <step> <layer> <width> <expert>:<rows> ...   one call; steps 1.., layers 1..92 in order
// The lookahead of step s is the experts of step s+1, layer by layer; the last step has none.
//
// Labels: everything here is (A) proposed synthetic model on a host. The record bytes, slot grid
// and ring it composes are (B) installed engine arithmetic (unverified against installed binary).
// Nothing is (C) measured device evidence.
#include "k31_heterogeneous_runtime.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace rt = k31_hetero_rt;
namespace sched = k31_mixed_sched;
namespace vram = k31_mixed_vram;
namespace store = k31_hetero_store;

static int g_checks = 0, g_failed = 0;
#define CHECK(cond)                                                                              \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) { ++g_failed; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

// ---------------------------------------------------------------------------------------------
// Input text.
struct Trace {
    rt::Counts counts;
    std::vector<std::pair<int, int>> excluded;
    uint64_t fail_seed = 0;
    uint32_t fail_ppm = 0;
    std::vector<std::vector<sched::LayerCall>> steps;   // [step][layer-1]
};

static bool read_file(const char* path, std::string* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    *out = ss.str();
    return true;
}

static bool num(const std::string& s, uint64_t* v) { return sched::parse_u64(s, v); }

static bool parse_trace(const std::string& text, int experts, Trace* t, const char** why) {
    *t = Trace();
    t->counts.assign(rt::kLayers, std::vector<uint32_t>());
    std::istringstream in(text);
    std::string line;
    bool fail_seen = false;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        std::vector<std::string> f;
        for (std::string w; ls >> w;) f.push_back(w);
        uint64_t a = 0, b = 0, c = 0, d = 0;
        if (tag == "K") {
            if (f.size() != 2 || !num(f[0], &a) || a < 1 || a > uint64_t(rt::kLayers) || !t->counts[a - 1].empty()) { *why = "bad K line"; return false; }
            std::string list = f[1];
            size_t at = 0;
            while (true) {
                const size_t comma = list.find(',', at);
                if (!num(list.substr(at, comma == std::string::npos ? std::string::npos : comma - at), &b) || b > UINT32_MAX) { *why = "bad count"; return false; }
                t->counts[a - 1].push_back(uint32_t(b));
                if (comma == std::string::npos) break;
                at = comma + 1;
            }
            if (t->counts[a - 1].size() != size_t(experts)) { *why = "a K line does not have one count an expert"; return false; }
        } else if (tag == "X") {
            if (f.size() != 2 || !num(f[0], &a) || !num(f[1], &b) || a < 1 || a > uint64_t(rt::kLayers) || b >= uint64_t(experts)) { *why = "bad X line"; return false; }
            t->excluded.emplace_back(int(a), int(b));
        } else if (tag == "F") {
            if (fail_seen || f.size() != 2 || !num(f[0], &a) || !num(f[1], &b) || b > sched::kPpm) { *why = "bad F line"; return false; }
            t->fail_seed = a; t->fail_ppm = uint32_t(b); fail_seen = true;
        } else if (tag == "T") {
            if (f.size() < 4 || !num(f[0], &a) || !num(f[1], &b) || !num(f[2], &c)) { *why = "bad T line"; return false; }
            if (b == 1) {
                if (a != t->steps.size() + 1) { *why = "steps out of order"; return false; }
                t->steps.emplace_back();
            }
            if (t->steps.empty() || a != t->steps.size() || b != t->steps.back().size() + 1) { *why = "layers out of order"; return false; }
            sched::LayerCall call;
            call.layer = int(b);
            call.width = int(c);
            for (size_t i = 3; i < f.size(); ++i) {
                const size_t colon = f[i].find(':');
                if (colon == std::string::npos || !num(f[i].substr(0, colon), &a) || !num(f[i].substr(colon + 1), &d) || a >= uint64_t(experts) || d > 255) { *why = "bad active expert"; return false; }
                call.act.push_back(sched::Active{int(a), uint8_t(d)});
            }
            t->steps.back().push_back(call);
        } else {
            *why = "unknown trace line";
            return false;
        }
    }
    for (const auto& row : t->counts)
        if (row.empty()) { *why = "the trace does not give counts for every layer"; return false; }
    for (const auto& s : t->steps)
        if (s.size() != size_t(rt::kLayers)) { *why = "a step does not have 92 layers"; return false; }
    return true;
}

static vram::LogicalMask members_of(const Trace& t, int experts) {
    vram::LogicalMask m(experts, true);
    for (const auto& [layer, e] : t.excluded) m.set(layer, e, false);
    return m;
}

static rt::StepInput input_of(const Trace& t, size_t s, bool lookahead) {
    rt::StepInput in;
    in.calls = t.steps[s];
    in.fail_seed = t.fail_seed;
    in.fail_ppm = t.fail_ppm;
    if (lookahead && s + 1 < t.steps.size()) {
        in.lookahead.assign(rt::kLayers, std::vector<int>());
        for (int layer = 1; layer <= rt::kLayers; ++layer)
            for (const sched::Active& a : t.steps[s + 1][size_t(layer - 1)].act) in.lookahead[size_t(layer - 1)].push_back(a.expert);
    }
    return in;
}

// The replay the Python twin must reproduce. Returns the process exit code.
static int replay(const char* profile_path, const char* trace_path) {
    std::string ptext, ttext;
    if (!read_file(profile_path, &ptext) || !read_file(trace_path, &ttext)) { std::fprintf(stderr, "cannot read the inputs\n"); return 2; }
    rt::Profile p;
    const char* why = nullptr;
    if (!rt::parse_profile(ptext, &p, &why)) { std::printf("R profile %s\n", why); return 3; }
    Trace t;
    if (!parse_trace(ttext, p.experts, &t, &why)) { std::fprintf(stderr, "trace: %s\n", why); return 2; }
    rt::Plan plan;
    const vram::LogicalMask members = members_of(t, p.experts);
    rt::plan(p, t.counts, &plan, &members);
    std::printf("%s\n", rt::plan_line(plan).c_str());
    if (!plan.ok) { std::printf("R plan %s\n", plan.refused); return 4; }
    rt::Runtime run;
    if (!run.init(plan, members, &why)) { std::printf("R init %s\n", why); return 5; }
    for (size_t s = 0; s < t.steps.size(); ++s) {
        rt::StepReport rep;
        if (!run.step(input_of(t, s, p.prefetch_cap != 0), &rep)) { std::printf("R step %s\n", rep.refused_step); return 6; }
        std::fputs(rt::step_lines(rep).c_str(), stdout);
        if (!run.check(&why)) { std::printf("R check %s\n", why); return 7; }
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Unit checks.
static const char* const kBase =
    "# (A) a recipe on the Policy 2 pools at 139,264 cells; (B) record bytes\n"
    "experts=616\n"
    "kmul_end=30\n"
    "mqr=31-61\n"
    "matryoshka_12s=1\n"
    "mxdown_start=off\n"
    "all3_profile=q2_q2_q3\n"
    "all3_start=62\n"
    "card_pool_B=9961472000,10252976128,9177137152,4199546880\n"
    "card_floor_B=536870912\n"
    "mem_available_B=520239550464\n"
    "swap_total_B=0\n"
    "swap_free_B=0\n"
    "other_pending_B=22396248064\n"
    "resident_already_B=0\n"
    "host_floor_B=20401094656\n"
    "pin_cap_B=458487758848\n"
    "dynamic=4,4,4,4,4,4,4,4,4,2,2,2\n"
    "stage_slots=2\n"
    "link_Bps=23592960000,23592960000,23592960000,23592960000\n"
    "row_ns=5397,9462,13285\n"
    "window_uses=0\n"
    "prefetch_cap=256\n";

static std::string with(const std::string& key, const std::string& value) {
    std::string s(kBase);
    const size_t at = s.find("\n" + key + "=");
    if (at == std::string::npos) return s;
    const size_t end = s.find('\n', at + 1);
    return s.substr(0, at + 1) + key + "=" + value + s.substr(end);
}
static std::string without(const std::string& key) {
    std::string s(kBase);
    const size_t at = s.find("\n" + key + "=");
    const size_t end = s.find('\n', at + 1);
    return s.substr(0, at) + s.substr(end);
}
static bool parses(const std::string& text, rt::Profile* p = nullptr) {
    rt::Profile q;
    const char* why = nullptr;
    const bool ok = rt::parse_profile(text, &q, &why);
    if (p) *p = q;
    return ok;
}
static std::string refusal(const std::string& text) {
    rt::Profile q;
    const char* why = nullptr;
    return rt::parse_profile(text, &q, &why) ? std::string() : std::string(why);
}

static rt::Counts zipf_counts(int experts, uint64_t seed) {
    rt::Counts c(rt::kLayers, std::vector<uint32_t>(size_t(experts), 0));
    for (int layer = 1; layer <= rt::kLayers; ++layer) {
        std::vector<int> perm(static_cast<size_t>(experts));
        for (int i = 0; i < experts; ++i) perm[size_t(i)] = i;
        uint64_t x = seed ^ uint64_t(layer);
        for (int i = experts - 1; i > 0; --i) { x = sched::mix64(x); std::swap(perm[size_t(i)], perm[size_t(x % uint64_t(i + 1))]); }
        for (int k = 0; k < experts; ++k) c[size_t(layer - 1)][size_t(perm[size_t(k)])] = uint32_t(50000 / (k + 1));
    }
    return c;
}

// A step of synthetic calls: each row takes 16 distinct experts, the lower popularity ranks more often.
static std::vector<sched::LayerCall> synthetic_step(int experts, int width, uint64_t seed) {
    std::vector<sched::LayerCall> calls;
    for (int layer = 1; layer <= rt::kLayers; ++layer) {
        sched::LayerCall call;
        call.layer = layer; call.width = width;
        std::map<int, uint8_t> rows;
        uint64_t x = sched::mix64(seed ^ (uint64_t(layer) << 32));
        for (int j = 0; j < width; ++j) {
            int taken = 0;
            std::vector<uint8_t> used(size_t(experts), 0);
            while (taken < 16) {
                x = sched::mix64(x);
                const int e = int((x % 64) * (x % 64) % uint64_t(experts));
                if (used[size_t(e)]) continue;
                used[size_t(e)] = 1; ++taken;
                rows[e] = uint8_t(rows[e] | (1u << j));
            }
        }
        for (const auto& [e, m] : rows) call.act.push_back(sched::Active{e, m});
        calls.push_back(call);
    }
    return calls;
}

static void check_switch() {
    bool on = true;
    const char* why = nullptr;
    CHECK(rt::env_switch(nullptr, &on, &why) && !on);
    CHECK(rt::env_switch("0", &on, &why) && !on);
    CHECK(rt::env_switch("1", &on, &why) && on);
    for (const char* bad : {"", "2", "01", " 1", "1 ", "true", "on", "-1"}) {
        on = true;
        CHECK(!rt::env_switch(bad, &on, &why) && !on);
    }
}

static void check_parser() {
    rt::Profile p;
    CHECK(parses(kBase, &p));
    CHECK(p.kmul_end == 30 && p.late_start() == 62 && p.late_format() == rt::Late::Q2Q2Q3 && p.mqr && p.mqr_first == 31 && p.mqr_last == 61);
    CHECK(p.tier_of(1) == rt::Tier::Kmul && p.tier_of(30) == rt::Tier::Kmul && p.tier_of(31) == rt::Tier::Mid && p.tier_of(61) == rt::Tier::Mid && p.tier_of(62) == rt::Tier::Late && p.tier_of(92) == rt::Tier::Late);
    CHECK(p.record_B(1) == 4856960 && p.record_B(31) == 8515584 && p.record_B(92) == 11956224);
    CHECK(p.band_aligned());
    // Every key is required, once, and nothing else is accepted.
    for (int k = 0; k < rt::kKeyCount; ++k) CHECK(refusal(without(rt::kKeys[k])) == "a profile key is missing");
    CHECK(refusal(std::string(kBase) + "stage_slots=2\n") == "a profile key is given twice");
    CHECK(refusal(std::string(kBase) + "stage_slot=2\n") == "unknown profile key");
    CHECK(refusal(std::string(kBase) + "stage_slots\n") == "a profile line is not key=value");
    CHECK(refusal(std::string(kBase) + "=2\n") == "a profile line is not key=value");
    // Canonical decimals only: no sign, space, leading zero, overflow or out-of-range value.
    const std::string bad_value = "a profile value is not a canonical decimal in its range";
    for (const char* v : {"-1", "02", " 2", "2 ", "+2", "0x2", "2.0", "", "33"}) CHECK(refusal(with("stage_slots", v)) == bad_value);
    CHECK(refusal(with("mem_available_B", "18446744073709551616")) == bad_value);
    CHECK(refusal(with("mem_available_B", "1125899906842625")) == bad_value);              // 2^50 + 1
    CHECK(refusal(with("card_pool_B", "9961472000,10252976128,9177137152")) == bad_value);
    CHECK(refusal(with("card_pool_B", "9961472000,10252976128,9177137152,4199546880,1")) == bad_value);
    CHECK(refusal(with("card_pool_B", "9961472000,-1,9177137152,4199546880")) == bad_value);
    CHECK(refusal(with("card_pool_B", "9961472000,,9177137152,4199546880")) == bad_value);
    CHECK(refusal(with("dynamic", "4,4,4,4,4,4,4,4,4,2,2,1048577")) == bad_value);
    CHECK(refusal(with("link_Bps", "23592960000,1048575,23592960000,23592960000")) == bad_value);
    CHECK(refusal(with("row_ns", "5397,0,13285")) == bad_value);
    CHECK(refusal(with("all3_profile", "q2_q2_q4")) == bad_value);
    CHECK(refusal(with("mqr", "31")) == bad_value);
    CHECK(refusal(with("mqr", "31-")) == bad_value);
    // The bands, against each other and the engine contracts.
    CHECK(refusal(with("experts", "896")) == "the stitched bank is 616 experts wide");
    CHECK(refusal(with("kmul_end", "31")) == "the KMUL band must end at layer 30 or before (K31MUL01 l1_30)");
    CHECK(refusal(with("all3_start", "61")) == "the Late-All3 band must start at layer 62 or later (K31LA301)");
    CHECK(refusal(with("all3_start", "off")) == "Late-All3 needs both a profile and a start layer");
    CHECK(refusal(with("all3_profile", "off")) == "Late-All3 needs both a profile and a start layer");
    CHECK(refusal(with("mxdown_start", "62")) == "the mixed-Down and Late-All3 bands overlap");
    {
        std::string s = with("all3_profile", "off");
        s.replace(s.find("all3_start=62"), 13, "all3_start=off");
        rt::Profile q;
        CHECK(parses(s, &q) && q.late_format() == rt::Late::None && q.late_start() == 93 && q.tier_of(92) == rt::Tier::Mid);
        std::string m = s;
        m.replace(m.find("mxdown_start=off"), 16, "mxdown_start=61");
        CHECK(refusal(m) == "the mixed-Down band must start at layer 62 or later (K31MXD01)");
        m = s;
        m.replace(m.find("mxdown_start=off"), 16, "mxdown_start=70");
        CHECK(parses(m, &q) && q.late_format() == rt::Late::MixedDown && q.late_start() == 70 && q.record_B(70) == 11526144 && q.record_B(69) == 8515584 && !q.band_aligned());
    }
    CHECK(refusal(with("mqr", "30-61")) == "the MQR band overlaps the KMUL band");
    CHECK(refusal(with("mqr", "31-62")) == "the MQR band overlaps the late band");
    CHECK(refusal(with("mqr", "40-39")) == "the MQR band is empty");
    CHECK(refusal(with("matryoshka_12s", "0")) == "MQR requires MATRYOSHKA_12S=1");
    CHECK(parses(with("mqr", "off")));
    CHECK(parses(with("matryoshka_12s", "0").replace(std::string(kBase).find("mqr=31-61"), 9, "mqr=off")));
    // Floors and host facts.
    CHECK(refusal(with("card_floor_B", "536870911")) == "the card floor is below 512 MiB");
    CHECK(parses(with("card_floor_B", "536870912")));
    CHECK(refusal(with("host_floor_B", "20401094655")) == "the host floor is below 19 GiB");
    CHECK(refusal(with("pin_cap_B", "458487758849")) == "the pin cap must be between 1 B and 427 GiB");
    CHECK(refusal(with("pin_cap_B", "0")) == "the pin cap must be between 1 B and 427 GiB");
    CHECK(refusal(with("swap_free_B", "1")) == "SwapFree is above SwapTotal");
    CHECK(refusal(with("resident_already_B", "1048576")) == "resident bytes of a warm restart are not on the 2 MiB grid");
    CHECK(refusal(with("window_uses", "56671")) == "the ageing window is shorter than the tables it ages");
    CHECK(parses(with("window_uses", "56672")));
    CHECK(parses(with("kmul_end", "off")));
}

static rt::Profile base_profile() {
    rt::Profile p;
    const char* why = nullptr;
    rt::parse_profile(kBase, &p, &why);
    return p;
}

static void check_plan() {
    const rt::Counts counts = zipf_counts(616, 7);
    rt::Plan pl;
    rt::Profile p = base_profile();
    CHECK(rt::plan(p, counts, &pl) && pl.ok && pl.store_bound);
    // Every frozen record is on a card, every other one in the cold store; nothing twice.
    CHECK(pl.frozen_records + pl.cold_records == 92ull * 616);
    uint64_t frozen = 0;
    for (int r = 0; r < 4; ++r)
        for (int b = 0; b < 3; ++b) frozen += pl.frozen[r][b];
    CHECK(frozen == pl.frozen_records);
    for (int r = 0; r < 4; ++r) CHECK(pl.layout.rank[r].card_free_after_B >= int64_t(p.card_floor_B));
    CHECK(pl.min_card_free_B >= int64_t(p.card_floor_B));
    CHECK(pl.mapping_B % (2u << 20) == 0 && pl.mapping_B >= pl.payload_B && pl.mapping_B - pl.payload_B < 92ull * (2u << 20));
    CHECK(pl.h_raw_pinned_delta_B == 128ull * (11956224 - 8515584));
    CHECK(pl.host.ok && pl.host.pin_margin_B >= 0 && pl.host.desktop_margin_B >= 0 && pl.host.cold_path_desktop_margin_B == pl.host.desktop_margin_B);
    // Sources: KMUL from the early sidecar, IQ2 from the base pack, All-3 from the late sidecar.
    uint64_t want[3] = {0, 0, 0};
    for (int layer = 1; layer <= 92; ++layer) {
        uint64_t s[3];
        p.source_B(layer, s);
        for (int k = 0; k < 3; ++k) want[k] += uint64_t(pl.layer[size_t(layer)].cold) * s[k];
    }
    CHECK(want[0] == pl.read_B[0] && want[1] == pl.read_B[1] && want[2] == pl.read_B[2]);
    CHECK(pl.never_read_base_B == 616ull * 8515584 * 61);
    // A band-aligned plan pads only to the 256 B grid: KMUL 4,856,960 -> 4,857,088 B.
    CHECK(pl.layer[1].stride_B == 4857088 && pl.layer[31].stride_B == 8515584 && pl.layer[62].stride_B == 11956224);
    uint64_t pad = 0;
    for (int r = 0; r < 4; ++r) pad += pl.tier_padding_B[r];
    uint64_t kmul_frozen = 0;
    for (int layer = 1; layer <= 30; ++layer)
        for (int r = 0; r < 4; ++r) kmul_frozen += pl.layer[size_t(layer)].frozen[r];
    CHECK(pad == kmul_frozen * 128);

    // Misaligned tiers: KMUL to 24, All-3 from 70. The store is not bound; the band pools take
    // the largest record of their band, and the padding is counted.
    rt::Profile q = p;
    q.kmul_end = 24; q.all3_start = 70; q.mqr_first = 25; q.mqr_last = 69;
    rt::Plan ql;
    CHECK(rt::plan(q, counts, &ql) && ql.ok && !ql.store_bound);
    CHECK(ql.arena_schedule.band_bytes[0] == 8515584 && ql.arena_schedule.band_bytes[2] == 11956224);
    uint64_t qpad = 0;
    for (int r = 0; r < 4; ++r) qpad += ql.tier_padding_B[r];
    CHECK(qpad > pad);
    uint64_t want_pad = 0;
    for (int layer = 1; layer <= 92; ++layer)
        for (int r = 0; r < 4; ++r) want_pad += uint64_t(ql.layer[size_t(layer)].frozen[r]) * (ql.layer[size_t(layer)].stride_B - ql.layer[size_t(layer)].record_B);
    CHECK(want_pad == qpad);

    // Each aligned late format binds the store; mixed Down reads the base pack's Gate and Up.
    // (A) on these pools the two larger All-3 formats do not fit the 427 GiB pin cap with KMUL and
    // a 12-stripe mid tier: the store is bound, the breach is signed, and the plan is refused.
    for (rt::Late f : {rt::Late::Q2Q2Mxfp4, rt::Late::Q3Q3Q3}) {
        rt::Profile r = p;
        r.all3 = f;
        rt::Plan rl;
        CHECK(!rt::plan(r, counts, &rl) && rl.store_bound && rl.max_record_B == rt::late_bytes(f) && rl.host.pin_margin_B < 0 &&
              std::string(rl.refused) == "cold_pinned + h_raw_pinned_delta is above the pin cap");
    }
    {
        rt::Profile r = p;
        r.all3 = rt::Late::None; r.all3_start = 0; r.mxdown_start = 62;
        rt::Plan rl;
        CHECK(rt::plan(r, counts, &rl) && rl.store_bound && rl.max_record_B == 11526144);
        CHECK(rl.never_read_base_B == 616ull * 8515584 * 30 + 616ull * 2838528 * 31);
    }
    {   // the uniform baseline: no KMUL, no late tier
        rt::Profile r = p;
        r.kmul_end = 0; r.all3 = rt::Late::None; r.all3_start = 0; r.mqr_first = 1; r.mqr_last = 92;
        rt::Plan rl;
        CHECK(rt::plan(r, counts, &rl) && rl.store_bound && rl.max_record_B == 8515584 && rl.h_raw_pinned_delta_B == 0 && rl.never_read_base_B == 0);
    }

    // Card floor: the dynamic slots alone may not fit; a pool below the floor is refused, signed.
    {
        rt::Profile r = p;
        r.dynamic[3][2] = 400;
        rt::Plan rl;
        CHECK(!rt::plan(r, counts, &rl) && std::string(rl.refused) == "the dynamic slots alone do not fit the rank");
        r = p;
        r.card_pool_B[3] = 32ull * (11956224 - 8515584) - 1;   // the staging growth alone breaks the floor
        CHECK(!rt::plan(r, counts, &rl) && std::string(rl.refused) == "a card would have less than its floor free" && rl.min_card_free_B == int64_t(p.card_floor_B) - 1);
        // refused before the layout: the P line shows the card budget's signed free bytes
        CHECK(!rl.laid_out && rt::plan_line(rl).find(" r3=0/0/0:0:" + std::to_string(int64_t(p.card_floor_B) - 1) + ":0 ") != std::string::npos);
        CHECK(rt::plan_line(rl).find(" r0=0/0/0:0:" + std::to_string(p.card_floor_B) + ":0 ") != std::string::npos);
        r.card_pool_B[3] += 1;
        CHECK(!rt::plan(r, counts, &rl) && std::string(rl.refused) == "the dynamic slots alone do not fit the rank");
        CHECK(!rl.laid_out && rt::plan_line(rl).find(" r3=0/0/0:0:" + std::to_string(p.card_floor_B) + ":0 ") != std::string::npos);
        // a card's headroom (pool + floor) above 2^40 is refused with the budget left at zero
        r = p;
        r.card_pool_B[3] = rt::kMaxPoolB - p.card_floor_B;
        CHECK(rt::plan(r, counts, &rl) && rl.laid_out);
        r.card_pool_B[3] += 1;
        CHECK(!rt::plan(r, counts, &rl) && std::string(rl.refused) == "a card's headroom is outside +-2^40 bytes" && rl.min_card_free_B == 0 && !rl.laid_out);
        CHECK(rt::plan_line(rl).find(" r3=0/0/0:0:0:0 ") != std::string::npos);
    }
    // Host: the 19 GiB floor and the pin cap, exactly at and one byte past the boundary; swap.
    {
        rt::Profile r = p;
        r.mem_available_B = p.mem_available_B - uint64_t(pl.host.desktop_margin_B);
        rt::Plan rl;
        CHECK(rt::plan(r, counts, &rl) && rl.host.desktop_margin_B == 0);
        r.mem_available_B -= 1;
        CHECK(!rt::plan(r, counts, &rl) && rl.host.desktop_margin_B == -1 && std::string(rl.refused) == "MemAvailable after the load would be below the host floor");
        r = p;
        r.pin_cap_B = pl.mapping_B + pl.h_raw_pinned_delta_B;
        CHECK(rt::plan(r, counts, &rl) && rl.host.pin_margin_B == 0);
        r.pin_cap_B -= 1;
        CHECK(!rt::plan(r, counts, &rl) && rl.host.pin_margin_B == -1 && std::string(rl.refused) == "cold_pinned + h_raw_pinned_delta is above the pin cap");
        r = p;
        r.swap_total_B = 1 << 20; r.swap_free_B = (1 << 20) - 4096;
        CHECK(!rt::plan(r, counts, &rl) && std::string(rl.refused) == "swap is in use");
        r.swap_free_B = 1 << 20;
        CHECK(rt::plan(r, counts, &rl));
    }
    // Note (a): a warm restart over a resident mapping subtracts only what is still pending from
    // MemAvailable; the pin cap is still checked on the whole mapping.
    {
        rt::Profile r = p;
        r.mem_available_B = p.mem_available_B - uint64_t(pl.host.desktop_margin_B) - 1;   // the cold path is 1 B short
        r.resident_already_B = 1ull << 30;
        rt::Plan rl;
        CHECK(rt::plan(r, counts, &rl) && rl.host.desktop_margin_B == int64_t(1ull << 30) - 1 && rl.host.cold_path_desktop_margin_B == -1);
        CHECK(rl.host.pending_B == rl.mapping_B - (1ull << 30) && rl.host.pin_margin_B == pl.host.pin_margin_B);
        r.resident_already_B = pl.mapping_B;
        r.pin_cap_B = pl.mapping_B + pl.h_raw_pinned_delta_B - 1;
        CHECK(!rt::plan(r, counts, &rl) && std::string(rl.refused) == "cold_pinned + h_raw_pinned_delta is above the pin cap" && rl.host.pending_B == 0);
        r = p;
        r.resident_already_B = pl.mapping_B + (2ull << 20);
        CHECK(!rt::plan(r, counts, &rl) && std::string(rl.refused) == "more bytes are said to be resident than the mapping has");
    }
    // Bad counts.
    {
        rt::Plan rl;
        rt::Counts bad = counts;
        bad.pop_back();
        CHECK(!rt::plan(p, bad, &rl) && std::string(rl.refused) == "the profile counts must have 92 layers");
        bad = counts;
        bad[5].pop_back();
        CHECK(!rt::plan(p, bad, &rl));
    }
}

static void check_runtime() {
    const rt::Counts counts = zipf_counts(616, 11);
    const rt::Profile p = base_profile();
    vram::LogicalMask members(616, true);
    members.set(40, 600, false);
    rt::Plan pl;
    CHECK(rt::plan(p, counts, &pl, &members) && pl.placement.owner[size_t(39 * 616 + 600)] == -1);
    rt::Runtime run;
    const char* why = nullptr;
    CHECK(run.init(pl, members, &why));
    const uint64_t fresh = run.cache().digest();
    CHECK(run.check(&why));

    // Notes (b) and (c), against the bare cache.
    {
        vram::Ticket t;
        int reason = -1;
        CHECK(!run.begin_admit(0, 40, 600, 1, &t, &reason) && reason == rt::kNotMember && !t.live);
        CHECK(!run.begin_admit(0, 40, 599, 0, &t, &reason) && reason == rt::kEpochZero && !t.live);
        CHECK(run.cache().digest() == fresh && run.cache().loading() == 0);
        // The bare cache takes the non-member: the wrapper is what keeps it out.
        vram::SameBandCache bare;
        CHECK(bare.init(pl.layout, pl.placement, members, &why, 0));
        vram::Ticket u;
        CHECK(bare.begin_admit(0, 40, 600, 1, &u, &why) && bare.cancel_admit(&u));
    }

    // Steps of every width, with lookahead; the invariants hold after each.
    std::vector<std::vector<sched::LayerCall>> steps;
    for (int w : {1, 3, 5, 7})
        for (int s = 0; s < 3; ++s) steps.push_back(synthetic_step(616, w, 1000 * uint64_t(w) + uint64_t(s)));
    for (auto& calls : steps) {   // expert 600 of layer 40 is not a member: a call may not name it
        auto& act = calls[39].act;
        act.erase(std::remove_if(act.begin(), act.end(), [](const sched::Active& a) { return a.expert == 600; }), act.end());
    }
    uint64_t committed = 0, begun = 0, evicted = 0, hits = 0, misses = 0;
    for (size_t s = 0; s < steps.size(); ++s) {
        rt::StepInput in;
        in.calls = steps[s];
        if (s + 1 < steps.size()) {
            in.lookahead.assign(92, std::vector<int>());
            for (int layer = 1; layer <= 92; ++layer)
                for (const auto& a : steps[s + 1][size_t(layer - 1)].act) in.lookahead[size_t(layer - 1)].push_back(a.expert);
        }
        rt::StepReport rep;
        CHECK(run.step(in, &rep));
        CHECK(rep.epoch == s + 1 && rep.layers.size() == 92);
        CHECK(run.check(&why));
        uint64_t ns = 0, link = 0, copies = 0;
        for (const auto& l : rep.layers) {
            ns += l.makespan_ns;
            uint64_t worst = 0;
            for (int r = 0; r < 4; ++r) { worst = std::max(worst, l.finish_ns[r]); link += l.link_B[r]; copies += l.copies[r]; }
            CHECK(worst == l.makespan_ns && l.finish_ns[l.critical] == l.makespan_ns);
            CHECK(l.link_B[0] + l.link_B[1] + l.link_B[2] + l.link_B[3] == uint64_t(l.cold) * p.record_B(l.layer));
        }
        CHECK(ns == rep.step_ns && link == rep.rank_link_B[0] + rep.rank_link_B[1] + rep.rank_link_B[2] + rep.rank_link_B[3]);
        CHECK(rep.misses == copies);
        uint64_t refused = 0;
        for (int k = 1; k < rt::kReasons; ++k) refused += rep.refused[k];
        CHECK(rep.begun + refused == rep.events.size() && rep.begun == rep.committed + rep.rolled_back && rep.refused[rt::kNotMember] == 0 && rep.refused[rt::kEpochZero] == 0);
        CHECK(rep.critical_layers[0] + rep.critical_layers[1] + rep.critical_layers[2] + rep.critical_layers[3] == 92);
        committed += rep.committed; begun += rep.begun; evicted += rep.evicted; hits += rep.hits; misses += rep.misses;
    }
    CHECK(committed > 0 && evicted > 0 && hits > 0 && misses > 0);
    CHECK(run.cache().admits_committed() == committed && run.cache().admits_begun() == begun);

    // A refused step changes nothing.
    {
        const uint64_t before = run.cache().digest();
        const uint32_t epoch = run.epoch();
        rt::StepInput in;
        in.calls = steps[0];
        in.calls[39].act[0].expert = 600;   // a non-member
        rt::StepReport rep;
        CHECK(!run.step(in, &rep) && std::string(rep.refused_step) == "a call names an expert that is not a member of its layer");
        in.calls = steps[0];
        in.calls.pop_back();
        CHECK(!run.step(in, &rep));
        in.calls = steps[0];
        in.calls[3].width = 2;
        CHECK(!run.step(in, &rep));
        in.calls = steps[0];
        in.lookahead.assign(92, std::vector<int>{616});
        CHECK(!run.step(in, &rep) && std::string(rep.refused_step) == "the lookahead names an expert outside the layer");
        in.lookahead.clear();
        in.fail_ppm = 1000001;
        CHECK(!run.step(in, &rep));
        CHECK(run.cache().digest() == before && run.epoch() == epoch && run.check(&why));
    }
    // Every copy fails: each admission is rolled back and the residency is what it was.
    {
        const std::vector<int8_t> owners = run.residency().owner;
        rt::StepInput in;
        in.calls = steps[5];
        in.fail_ppm = 1000000;
        rt::StepReport rep;
        CHECK(run.step(in, &rep) && rep.committed == 0 && rep.rolled_back == rep.begun && rep.begun > 0 && rep.evicted == 0);
        CHECK(run.residency().owner == owners && run.cache().to_placement().owner == owners && run.check(&why));
        CHECK(run.cache().rollbacks() + run.cache().invalidations() == rep.rolled_back);
    }
    // reset() returns to the frozen state of the plan.
    CHECK(run.reset(&why) && run.cache().digest() == fresh && run.epoch() == 0 && run.residency().owner == pl.placement.owner && run.check(&why));
    // A plan hook that refuses stops the step and the runtime then needs a reset.
    {
        rt::StepInput in;
        in.calls = steps[0];
        in.on_plan = [](const sched::LayerCall& c, const sched::LayerPlan&) { return c.layer < 10; };
        rt::StepReport rep;
        CHECK(!run.step(in, &rep) && std::string(rep.refused_step) == "the plan's run was refused");
        in.on_plan = nullptr;
        CHECK(!run.step(in, &rep) && std::string(rep.refused_step) == "a step stopped half way: reset() first");
        CHECK(run.reset(&why) && run.step(in, &rep) && run.check(&why));
    }
}

// The plans run by real threads through the #148 rings: a small band-aligned recipe, K = 2.
static void check_execution() {
    rt::Profile p = base_profile();
    for (int r = 0; r < 4; ++r) p.card_pool_B[r] = 160ull << 20;
    for (int r = 0; r < 4; ++r)
        for (int b = 0; b < 3; ++b) p.dynamic[r][b] = 1;
    const rt::Counts counts = zipf_counts(616, 3);
    rt::Plan pl;
    // A small arena leaves almost the whole bank cold, which the 427 GiB pin cap refuses: that
    // gate is the last one plan() runs, so the plan is otherwise complete. Admission is checked
    // in check_plan(); this test checks the threaded run, so it is let past that one gate.
    CHECK(!rt::plan(p, counts, &pl) && pl.store_bound && std::string(pl.refused) == "cold_pinned + h_raw_pinned_delta is above the pin cap");
    pl.ok = true;
    pl.refused = nullptr;
    rt::Runtime run;
    const char* why = nullptr;
    CHECK(run.init(pl, vram::LogicalMask(616, true), &why));
    const sched::Bank bank{20261215};
    const sched::Schedule& sa = pl.arena_schedule;
    std::vector<std::vector<uint8_t>> arena(4);
    for (int r = 0; r < 4; ++r) arena[size_t(r)].assign(size_t(pl.layout.rank[r].hot_B), 0);
    for (int r = 0; r < 4; ++r)
        for (uint32_t slot = 0; slot < pl.layout.slots(r); ++slot) {
            const int32_t key = run.cache().owner_key(vram::SlotRef{r, slot});
            if (key >= 0) bank.fill(sa, key / 616 + 1, key % 616, arena[size_t(r)].data() + pl.layout.rank[r].slot_byte_offsets[slot]);
        }
    std::map<int, std::vector<uint8_t>> cold;
    auto cold_record = [&](int layer, int expert) -> const uint8_t* {
        std::vector<uint8_t>& v = cold[(layer - 1) * 616 + expert];
        if (v.empty()) { v.resize(size_t(sched::record_bytes(sa, layer))); bank.fill(sa, layer, expert, v.data()); }
        return v.data();
    };
    vram::Staging staging;
    vram::make_staging(pl.layout.ring_buffer_B, &staging);
    vram::RingTotals totals;
    sched::Stats stats;
    uint64_t layers_run = 0, digests_equal = 0;
    for (int s = 0; s < 2; ++s) {
        rt::StepInput in;
        in.calls = synthetic_step(616, s == 0 ? 3 : 7, 77 + uint64_t(s));
        for (auto& c : in.calls) c.act.resize(std::min<size_t>(c.act.size(), 6));   // records are 5 to 12 MB: keep the threaded run short
        in.on_plan = [&](const sched::LayerCall& call, const sched::LayerPlan& lp) {
            if (call.layer > 3) return true;   // the first three layers of a step run on threads
            cold.clear();
            const sched::ExecReport rep = vram::execute_layer(run.cache(), arena, &staging, call, lp, cold_record, vram::ExecControl(), &totals);
            if (rep.refused) return false;
            ++layers_run;
            digests_equal += sched::ordered_digest(call, rep.result) == sched::reference_digest(sa, bank, call);
            return sched::settle(lp, rep, true, &stats);
        };
        in.on_write = [&](int rank, uint32_t slot, int layer, int expert) {
            bank.fill(sa, layer, expert, arena[size_t(rank)].data() + pl.layout.rank[rank].slot_byte_offsets[slot]);
        };
        rt::StepReport rep;
        CHECK(run.step(in, &rep));
        CHECK(run.check(&why));
    }
    CHECK(layers_run == 6 && digests_equal == layers_run);
    CHECK(sched::reconciled(stats) && stats.committed_layers == layers_run && stats.unreconciled_layers == 0);
    CHECK(totals.hazard_violations == 0 && totals.rings_left_busy == 0 && totals.size_refusals == 0 && totals.copy_committed == totals.compute_completed);
}

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--replay") == 0) return replay(argv[2], argv[3]);
    if (argc != 1) { std::fprintf(stderr, "usage: hetero-runtime-fixture [--replay PROFILE TRACE]\n"); return 2; }
    check_switch();
    check_parser();
    check_plan();
    check_runtime();
    check_execution();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
