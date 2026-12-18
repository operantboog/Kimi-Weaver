// Host fixture for k31_hetero_live_bridge.hpp. No GPU, no model file, no network.
//
//   hetero-live-bridge-fixture                    unit checks; the last line is "N checks, M failed"
//   hetero-live-bridge-fixture --tune DEMAND POOLS SIDECARS [PHASE [MAX_STEPS [THREADS]]]
//                                                 the tuner's canonical text, which
//                                                 scripts/kimi-hetero-tune.py must print byte for
//                                                 byte. Exit 0 with a certified profile, 3 with none,
//                                                 2 when an input is refused ("R <input> <why>").
//   hetero-live-bridge-fixture --trace DEMAND [PHASE [MAX_STEPS]]
//                                                 the #154 trace text of the demand, which
//                                                 kimi-hetero-replay.py `demand` prints the same
//
// Labels: everything here is (A) proposed synthetic model on a host. The record bytes, D line
// fields and env rules it reads are (B) installed engine arithmetic (unverified against installed
// binary). Nothing is (C) measured device evidence.
#include "k31_hetero_live_bridge.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace live = k31_hetero_live;
namespace rt = k31_hetero_rt;

static int g_checks = 0, g_failed = 0;
#define CHECK(cond)                                                                              \
    do {                                                                                         \
        ++g_checks;                                                                              \
        if (!(cond)) { ++g_failed; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

static bool read_file(const char* path, std::string* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    *out = ss.str();
    return true;
}

static bool number(const char* s, uint64_t lo, uint64_t hi, uint64_t* out) { return live::detail::u64(s, lo, hi, out); }

static int tune_main(int argc, char** argv) {
    std::string dtext, ptext, stext;
    if (!read_file(argv[2], &dtext) || !read_file(argv[3], &ptext) || !read_file(argv[4], &stext)) { std::fprintf(stderr, "cannot read the inputs\n"); return 2; }
    const char* phase = argc > 5 ? argv[5] : "verify";
    uint64_t max_steps = 0, threads = 1;
    if ((argc > 6 && !number(argv[6], 0, 1u << 20, &max_steps)) || (argc > 7 && !number(argv[7], 1, 256, &threads))) { std::fprintf(stderr, "bad arguments\n"); return 2; }
    live::Demand d;
    live::Pools pools;
    live::Sidecars sc;
    const char* why = nullptr;
    if (!live::parse_demand(dtext, phase, max_steps, &d, &why)) { std::printf("R demand %s\n", why); return 2; }
    if (!live::parse_pools(ptext, &pools, &why)) { std::printf("R pools %s\n", why); return 2; }
    if (!live::parse_sidecars(stext, &sc, &why)) { std::printf("R sidecars %s\n", why); return 2; }
    live::Tuning t;
    live::tune(d, pools, sc, unsigned(threads), &t);
    std::fputs(t.text.c_str(), stdout);
    for (const std::string& c : t.certified)
        if (c.empty()) return 0;
    return 3;
}

static int trace_main(int argc, char** argv) {
    std::string dtext;
    if (!read_file(argv[2], &dtext)) { std::fprintf(stderr, "cannot read the demand trace\n"); return 2; }
    uint64_t max_steps = 0;
    if (argc > 4 && !number(argv[4], 0, 1u << 20, &max_steps)) { std::fprintf(stderr, "bad arguments\n"); return 2; }
    live::Demand d;
    const char* why = nullptr;
    if (!live::parse_demand(dtext, argc > 3 ? argv[3] : "verify", max_steps, &d, &why)) { std::printf("R demand %s\n", why); return 2; }
    std::fputs(live::trace_text(d).c_str(), stdout);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Unit checks on a small (A) synthetic capture.
static uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// `steps` verify blocks of one prompt; each layer draws `per_layer` experts from a skewed pool.
static std::string capture(int steps, int per_layer, uint64_t seed, bool prefill_too) {
    std::string s = "R\t0\t0.123456789\nR\t1\t0.123456789\n";
    uint64_t x = seed;
    for (int st = 0; st < steps; ++st)
        for (int layer = 1; layer <= 92; ++layer) {
            for (int k = 0; k < per_layer; ++k) {
                x = mix(x);
                const int e = int((x % 40) * (x % 40) % 616);
                s += "D\tp0\tverify\t" + std::to_string(st) + "\t" + std::to_string(layer) + "\t" + std::to_string(e) + "\t" +
                     std::to_string(int(x % 4)) + "\t-1\t0\t12\t" + std::to_string(12 * 491520) + "\t0\t0\t12\n";
            }
            s += "B\tp0\tverify\t" + std::to_string(st) + "\t" + std::to_string(layer) + "\t0123456789abcdef\t1.500000\t1024";
            for (int g = 0; g < 4; ++g) s += "\t1.000000\t0.500000\t0.250000";
            s += "\n";
            if (prefill_too) s += "D\tp0\tprefill\t" + std::to_string(st) + "\t" + std::to_string(layer) + "\t7\t0\t0\t12\t12\t0\t0\t0\t12\n";
        }
    return s;
}

static const char* const kPools =
    "# (A) a 131,072-cell snapshot for the unit checks\n"
    "ctx_cells=131072\n"
    "matryoshka_12s=1\n"
    "card_total_B=25769803776,25769803776,25769803776,25769803776\n"
    "card_free_B=1073741824,1073741824,1073741824,1073741824\n"
    "card_hot_B=9663676416,9663676416,8589934592,4294967296\n"
    "card_reserve_B=0,0,0,0\n"
    "card_floor_B=536870912\n"
    "mem_available_B=520239550464\n"
    "other_pending_B=22396248064\n"
    "live_mem_available_B=40802189312\n"
    "swap_total_B=0\n"
    "swap_free_B=0\n"
    "host_floor_B=20401094656\n"
    "pin_cap_B=458487758848\n"
    "resident_already_B=0\n"
    "link_Bps=23592960000,23592960000,23592960000,23592960000\n"
    "device_read_Bps=900000000000\n";

static const char* const kSidecars =
    "mul1=1-30:/srv/k31/mul1.k31mul\n"
    "mxdown=62-92:/srv/k31/mxdown.k31mxd\n"
    "all3_q2_q2_q3=62-92:/srv/k31/all3-q2q2q3.k31la3\n"
    "all3_q2_q2_mxfp4=72-92:/srv/k31/all3-q2q2mx.k31la3\n"
    "all3_q3_q3_q3=80-92:/srv/k31/all3-q3.k31la3\n"
    "mqr_patch=/srv/k31/mqr.k31mqr\n"
    "mqr_sha256=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n";

static std::string with(const char* base, const std::string& key, const std::string& value) {
    std::string s(base);
    const size_t at = s.find("\n" + key + "=");
    const size_t end = s.find('\n', at + 1);
    return s.substr(0, at + 1) + key + "=" + value + s.substr(end);
}

static void check_demand() {
    live::Demand d;
    const char* why = nullptr;
    const std::string cap = capture(3, 20, 11, true);
    CHECK(live::parse_demand(cap, "verify", 0, &d, &why));
    CHECK(d.steps.size() == 3 && d.d_lines == 3 * 92 * 21 && d.used_lines == 3 * 92 * 20 && d.other_phase == 3 * 92 && d.other_lines == 2 + 3 * 92);
    uint64_t calls = 0, uses = 0;
    for (const auto& step : d.steps)
        for (const auto& c : step) {
            ++calls;
            uses += c.act.size();
            CHECK(int(c.act.size()) <= 16 * c.width && (c.width == 1 || int(c.act.size()) > 16 * (c.width - 2)));
            for (size_t i = 1; i < c.act.size(); ++i) CHECK(c.act[i - 1].expert < c.act[i].expert);
        }
    CHECK(calls == 3 * 92 && uses == d.band_uses[0] + d.band_uses[1] + d.band_uses[2]);
    CHECK(live::parse_demand(cap, "verify", 2, &d, &why) && d.steps.size() == 2 && d.late_steps == 92 * 20);
    CHECK(live::parse_demand(cap, "prefill", 0, &d, &why) && d.steps.size() == 3 && d.steps[0][0].act.size() == 1);
    // Refusals, each with its own reason.
    const std::string good = "D\tp0\tverify\t0\t1\t5\t0\t-1\t0\t12\t100\t0\t0\t12\n";
    struct Bad { std::string text; const char* why; } bad[] = {
        {good.substr(0, good.size() - 1), "the demand trace ends inside a line"},
        {good + "\n", "an empty line in the demand trace"},
        {"D\tp0\tverify\t0\t1\t5\n", "a D line does not have 14 fields"},
        {"D\tp0\tverify\t0\t93\t5\t0\t-1\t0\t12\t100\t0\t0\t12\n", "a D line has a field out of its form"},
        {"D\tp0\tverify\t0\t1\t616\t0\t-1\t0\t12\t100\t0\t0\t12\n", "a D line has a field out of its form"},
        {"D\tp0\tverify\t01\t1\t5\t0\t-1\t0\t12\t100\t0\t0\t12\n", "a D line has a field out of its form"},
        {"D\tp0\tdecode\t0\t1\t5\t0\t-1\t0\t12\t100\t0\t0\t12\n", "a D line has a field out of its form"},
        {"D\tp0\tverify\t0\t1\t5\t4\t-1\t0\t12\t100\t0\t0\t12\n", "a D line has a field out of its form"},
        {"D\tp0\tverify\t0\t1\t5\t0\t-1\t0\t12\t100\t0\t1\t12\n", "a D line has a field out of its form"},
        {"D\tp 0\tverify\t0\t1\t5\t0\t-1\t0\t12\t100\t0\t0\t12\n", "a D line has a field out of its form"},
        {"R\t4\t0.5\n" + good, "an R line is out of its form"},
        {"R\t0\t5\n" + good, "an R line is out of its form"},
        {"B\tp0\tverify\t0\t1\tx\t1.0\t0\t1\t2\n" + good, "a B line is out of its form"},
        {"O\tp0\tverify\t0\t1\t2\n" + good, "an O line is out of its form"},
        {"X\t1\n" + good, "an unknown line in the demand trace"},
        {good, "a step of the demand trace has a layer with no expert"},
        {std::string(), "no D line of the chosen phase"},
    };
    for (const Bad& b : bad) {
        why = nullptr;
        CHECK(!live::parse_demand(b.text, "verify", 0, &d, &why) && why && std::string(why) == b.why);
    }
    CHECK(!live::parse_demand(good, "decode", 0, &d, &why) && std::string(why) == "the phase must be prefill or verify");
    std::string wide;
    for (int layer = 1; layer <= 92; ++layer)
        for (int e = 0; e < (layer == 50 ? 113 : 1); ++e)
            wide += "D\tp\tverify\t0\t" + std::to_string(layer) + "\t" + std::to_string(e) + "\t0\t0\t0\t0\t0\t0\t0\t0\n";
    CHECK(!live::parse_demand(wide, "verify", 0, &d, &why) && std::string(why) == "a layer of the demand trace has more than 112 experts");
    // The #154 trace text: rows dealt round robin, widths from the union's size.
    CHECK(live::parse_demand(capture(1, 40, 3, false), "verify", 0, &d, &why));
    const std::string tt = live::trace_text(d);
    CHECK(tt.rfind("# (A) from a demand trace: rows dealt round robin\nK 1 ", 0) == 0 && tt.find("\nT 1 92 ") != std::string::npos);
}

static void check_pools_and_sidecars() {
    live::Pools p;
    const char* why = nullptr;
    CHECK(live::parse_pools(kPools, &p, &why));
    CHECK(p.pool_B[0] == 9663676416ull + 1073741824ull - 536870912ull && p.pool_B[3] == 4294967296ull + 536870912ull);
    struct Bad { std::string key, value; const char* why; } bad[] = {
        {"ctx_cells", "139264", "the pools were not taken at 131,072 cells"},
        {"card_floor_B", "536870911", "the card floor is below 512 MiB"},
        {"card_free_B", "1073741824,1073741824,536870911,1073741824", "a card has less free memory than the floor now"},
        {"card_hot_B", "9663676416,9663676416,8589934592,25000000000", "a card's free and hot bytes exceed its total"},
        {"card_reserve_B", "0,0,0,9000000000", "a card's pool is negative after the floor and reserve"},
        {"host_floor_B", "20401094655", "the host floor is below 19 GiB"},
        {"live_mem_available_B", "20401094655", "host MemAvailable is below the floor now"},
        {"swap_free_B", "1", "SwapFree is above SwapTotal"},
        {"swap_total_B", "4096", "swap is in use"},
        {"pin_cap_B", "458487758849", "the pin cap must be between 1 B and 427 GiB"},
        {"resident_already_B", "1048576", "resident bytes of a warm restart are not on the 2 MiB grid"},
        {"link_Bps", "1,1,1,1", "a value is not canonical or not in its range"},
        {"matryoshka_12s", "2", "a value is not canonical or not in its range"},
    };
    for (const Bad& b : bad) {
        why = nullptr;
        CHECK(!live::parse_pools(with(kPools, b.key, b.value), &p, &why) && why && std::string(why) == b.why);
    }
    CHECK(!live::parse_pools(std::string(kPools) + "ctx_cells=131072\n", &p, &why) && std::string(why) == "a key is given twice");
    CHECK(!live::parse_pools("ctx_cells=131072\n", &p, &why) && std::string(why) == "a key is missing");
    CHECK(!live::parse_pools(std::string(kPools) + "gpu=1\n", &p, &why) && std::string(why) == "unknown key");
    live::Sidecars s;
    CHECK(live::parse_sidecars(kSidecars, &s, &why) && s.mul1_last == 30 && s.mxdown_first == 62 && s.all3_first[1] == 72 && s.all3_first[2] == 80);
    CHECK(live::parse_sidecars("", &s, &why) && s.mul1_last == 0 && s.mqr_patch.empty());
    const char* bad_sc[] = {"mul1=2-30:/a/b\n", "mul1=1-31:/a/b\n", "mxdown=61-92:/a/b\n", "mxdown=62-91:/a/b\n", "all3_q3_q3_q3=80-92:rel/b\n",
                            "mqr_patch=/a/$b\nmqr_sha256=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n", "mqr_sha256=ABC\n"};
    for (const char* b : bad_sc) CHECK(!live::parse_sidecars(b, &s, &why));
    CHECK(!live::parse_sidecars("mqr_patch=/a/b\n", &s, &why) && std::string(why) == "mqr_patch and mqr_sha256 go together");
}

static void check_tuner() {
    live::Demand d;
    live::Pools p;
    live::Sidecars s;
    const char* why = nullptr;
    CHECK(live::parse_demand(capture(2, 24, 5, false), "verify", 0, &d, &why) && live::parse_pools(kPools, &p, &why) && live::parse_sidecars(kSidecars, &s, &why));
    uint32_t split[3];
    live::demand_split(d, split);
    CHECK(split[0] + split[1] + split[2] == 12 && split[0] >= 1 && split[1] >= 1 && split[2] >= 1);
    const std::vector<live::Candidate> cands = live::candidates(d, p, s);
    CHECK(cands.size() == 2 * 2 * 5 * 3);
    for (const live::Candidate& c : cands) {
        CHECK(live::env_refusal(live::env_text(c, p, s)) == nullptr);
        rt::Profile prof;
        CHECK(rt::parse_profile(live::profile_text(c, p), &prof, &why));
    }
    // No 12S pack, no MQR; no sidecars, only the plain IQ2 pack.
    live::Pools flat = p;
    flat.matryoshka_12s = false;
    CHECK(live::candidates(d, flat, s).size() == 2 * 1 * 5 * 3);
    CHECK(live::candidates(d, p, live::Sidecars()).size() == 3);
    // The engine's env rules refuse what the launcher or the engine would.
    const std::string env = live::env_text(cands.back(), p, s);
    const std::pair<std::string, std::string> edits[] = {
        {"K31_STRATA_MATRYOSHKA_12S=1", "K31_STRATA_MATRYOSHKA_12S=0"},
        {"K31_STRATA_MUL1_END_LAYER=30", "K31_STRATA_MUL1_END_LAYER=31"},
        {"K31_STRATA_MIXED_DOWN_FORMAT=off", "K31_STRATA_MIXED_DOWN_FORMAT=mxfp4\nK31_STRATA_MIXED_DOWN_START_LAYER=62\nK31_STRATA_MXFP4_DOWN_SIDECAR=/a/b"},
        {"K31_STRATA_LATE_ALL3_START_LAYER=80", "K31_STRATA_LATE_ALL3_START_LAYER=61"},
        {"K31_STRATA_MQR=1", "K31_STRATA_MQR=2"},
        {"K31_STRATA_LATE_ALL3=1", "K31_STRATA_LATE_ALL3=yes"},
    };
    CHECK(env.find("K31_STRATA_LATE_ALL3_START_LAYER=80") != std::string::npos);
    for (const auto& [from, to] : edits) {
        std::string e = env;
        const size_t at = e.find(from);
        CHECK(at != std::string::npos);
        if (at != std::string::npos) e.replace(at, from.size(), to);
        CHECK(live::env_refusal(e) != nullptr);
    }
    // The text does not depend on the thread count; the frontier is certified.
    live::Tuning one, four;
    live::tune(d, p, s, 1, &one);
    live::tune(d, p, s, 4, &four);
    CHECK(one.text == four.text && !one.frontier.empty());
    size_t certified = 0;
    for (const std::string& c : one.certified) certified += c.empty();
    CHECK(certified == one.frontier.size());
    for (size_t i : one.frontier) CHECK(one.results[i].ok && one.results[i].steps == 2);
    // Every certified member is undominated and every other admitted candidate is dominated.
    for (size_t i = 0; i < one.cands.size(); ++i) {
        if (!one.results[i].ok) continue;
        bool dominated = false;
        for (size_t j = 0; j < one.cands.size(); ++j)
            dominated = dominated || (one.results[j].ok && live::dominates(one.results[j], one.cands[j].mqr, one.results[i], one.cands[i].mqr));
        CHECK(dominated == (std::find(one.frontier.begin(), one.frontier.end(), i) == one.frontier.end()));
    }
    // Host pressure: at 400 GiB MemAvailable only the KMUL tier's smaller cold store still fits, and
    // the frontier holds only KMUL profiles; at 200 GiB every candidate is refused at the plan.
    live::Pools tight = p;
    tight.mem_available_B = 400ull << 30;
    live::Tuning some, none;
    live::tune(d, tight, s, 2, &some);
    CHECK(!some.frontier.empty() && some.text.find("refused=MemAvailable after the load would be below the host floor") != std::string::npos);
    for (size_t i : some.frontier) CHECK(some.cands[i].kmul_end == 30);
    tight.mem_available_B = 200ull << 30;
    live::tune(d, tight, s, 2, &none);
    CHECK(none.frontier.empty() && none.text.find(" ok=1 ") == std::string::npos && none.text.find("certified=0\n") != std::string::npos);
}

int main(int argc, char** argv) {
    if (argc >= 5 && std::string(argv[1]) == "--tune") return tune_main(argc, argv);
    if (argc >= 3 && std::string(argv[1]) == "--trace") return trace_main(argc, argv);
    if (argc != 1) { std::fprintf(stderr, "usage: hetero-live-bridge-fixture [--tune DEMAND POOLS SIDECARS [PHASE [MAX_STEPS [THREADS]]] | --trace DEMAND [PHASE [MAX_STEPS]]]\n"); return 2; }
    check_demand();
    check_pools_and_sidecars();
    check_tuner();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
