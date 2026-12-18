// Host fixture for csrc/k31_cold_dispatch_balancer.hpp. Never touches a GPU.
//
//   cold-dispatch-balancer-fixture                       self checks; last line "N checks, M failed"
//   cold-dispatch-balancer-fixture --replay TRACE [opts] canonical replay line, the same bytes the
//                                                        Python twin prints (scripts/kimi-cold-balance-replay.py)
//   options: --mode owner|balanced|cpu --hot N --link-gbps G|a,b,c,d --cpu-gbps G --cpu-max N
//            --copy-ns N --cpu-ns N --min-tokens N --plans
#include "k31_cold_dispatch_balancer.hpp"
#include "k31_exact_sum.h"

#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

using namespace k31_cold_balance;

static int g_checks = 0;
static int g_failed = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_failed;                                                               \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
        }                                                                             \
    } while (0)

static bool parse_long(const char* s, long lo, long hi, long* out) {
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (errno || end == s || *end != '\0' || v < lo || v > hi) return false;
    *out = v;
    return true;
}

static bool parse_gbps(const char* s, uint64_t* out) {
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end != '\0') return false;
    return gbps_to_Bps(v, out);
}

// ---------------------------------------------------------------------------------------------
// Replay: two passes over the trace. Pass 1 counts the steps each (layer, expert) appears in;
// pass 2 plans each layer. All tables are static: nothing is allocated.
static uint32_t g_count[kLayers][kMaxExperts];
static uint8_t g_hot[kLayers][kMaxExperts];
static char g_line[1 << 16];

struct TLine {
    long step = 0, layer = 0, width = 0;
    int n = 0;
    uint16_t e[kMaxItems];
    uint8_t mask[kMaxItems];
};

// 1 = a T line, 0 = a line to skip, -1 = refused.
static int parse_t(char* line, TLine* t) {
    char* save = nullptr;
    char* tok = strtok_r(line, " \t\r\n", &save);
    if (!tok || tok[0] == '#' || !std::strcmp(tok, "K") || !std::strcmp(tok, "P")) return 0;
    if (std::strcmp(tok, "T")) return -1;
    const char* s1 = strtok_r(nullptr, " \t\r\n", &save);
    const char* s2 = strtok_r(nullptr, " \t\r\n", &save);
    const char* s3 = strtok_r(nullptr, " \t\r\n", &save);
    if (!s1 || !s2 || !s3 || !parse_long(s1, 0, (1L << 24) - 1, &t->step) || !parse_long(s2, 1, kLayers, &t->layer) ||
        !parse_long(s3, 1, 8, &t->width)) return -1;
    t->n = 0;
    long prev = -1;
    for (char* e = strtok_r(nullptr, " \t\r\n", &save); e; e = strtok_r(nullptr, " \t\r\n", &save)) {
        char* colon = std::strchr(e, ':');
        long ex = 0, mask = 1;
        if (colon) { *colon = '\0'; if (!parse_long(colon + 1, 1, (1L << t->width) - 1, &mask)) return -1; }
        if (t->n == kMaxItems || !parse_long(e, 0, kMaxExperts - 1, &ex) || ex <= prev) return -1;
        prev = ex;
        t->e[t->n] = uint16_t(ex);
        t->mask[t->n] = uint8_t(mask);
        ++t->n;
    }
    return 1;
}

static int popcount8(unsigned v) { int n = 0; while (v) { v &= v - 1; ++n; } return n; }

static int replay_main(int argc, char** argv) {
    const char* path = nullptr;
    const char* mode_s = "owner";
    long hot = 42, min_tokens = 2, cpu_max = 24, copy_ns = 0, cpu_ns = 0;
    bool plans = false;
    Params p;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        auto bad = [&](const char* what) { std::fprintf(stderr, "refused: %s\n", what); return 2; };
        if (!std::strcmp(a, "--replay") && v) { path = v; ++i; }
        else if (!std::strcmp(a, "--plans")) plans = true;
        else if (!std::strcmp(a, "--mode") && v) {
            ++i;
            mode_s = v;
            if (!std::strcmp(v, "owner")) p.mode = Mode::Owner;
            else if (!std::strcmp(v, "balanced")) p.mode = Mode::Balanced;
            else if (!std::strcmp(v, "cpu")) p.mode = Mode::BalancedCpu;
            else return bad("unknown mode");
        } else if (!std::strcmp(a, "--link-gbps") && v) {
            ++i;
            char buf[256];
            if (std::strlen(v) >= sizeof buf) return bad("--link-gbps");
            std::strcpy(buf, v);
            int n = 0;
            uint64_t bps[kRanks];
            for (char* t = std::strtok(buf, ","); t; t = std::strtok(nullptr, ",")) {
                if (n == kRanks || !parse_gbps(t, &bps[n])) return bad("--link-gbps");
                ++n;
            }
            if (n != 1 && n != kRanks) return bad("--link-gbps: give one value or four");
            for (int r = 0; r < kRanks; ++r) p.link_Bps[r] = bps[n == 1 ? 0 : r];
        } else if (!std::strcmp(a, "--cpu-gbps") && v) {
            ++i;
            if (!parse_gbps(v, &p.cpu_Bps)) return bad("--cpu-gbps");
        } else if (v && (!std::strcmp(a, "--hot") || !std::strcmp(a, "--min-tokens") || !std::strcmp(a, "--cpu-max") ||
                         !std::strcmp(a, "--copy-ns") || !std::strcmp(a, "--cpu-ns"))) {
            ++i;
            long n = 0;
            if (!parse_long(v, 0, 1000000000000L, &n)) return bad(a);
            if (!std::strcmp(a, "--hot")) hot = n;
            else if (!std::strcmp(a, "--min-tokens")) min_tokens = n;
            else if (!std::strcmp(a, "--cpu-max")) cpu_max = n;
            else if (!std::strcmp(a, "--copy-ns")) copy_ns = n;
            else cpu_ns = n;
        } else return bad(a);
    }
    if (!path) { std::fprintf(stderr, "refused: no trace\n"); return 2; }
    if (hot < 0 || hot > kMaxExperts || min_tokens < 1 || min_tokens > 8) { std::fprintf(stderr, "refused: --hot 0..896, --min-tokens 1..8\n"); return 2; }
    p.cpu_max_items = int(cpu_max > 1000 ? 1000 : cpu_max);
    p.copy_overhead_ns = uint64_t(copy_ns);
    p.cpu_overhead_ns = uint64_t(cpu_ns);
    const char* why = nullptr;
    if (!valid_params(p, &why)) { std::fprintf(stderr, "refused: %s\n", why); return 2; }
    FILE* f = std::fopen(path, "r");
    if (!f) { std::fprintf(stderr, "refused: cannot open the trace\n"); return 2; }
    std::memset(g_count, 0, sizeof g_count);
    std::memset(g_hot, 0, sizeof g_hot);
    static TLine t;
    long lineno = 0;
    while (std::fgets(g_line, sizeof g_line, f)) {
        ++lineno;
        const int k = parse_t(g_line, &t);
        if (k < 0) { std::fprintf(stderr, "refused: line %ld\n", lineno); std::fclose(f); return 2; }
        if (k == 0) continue;
        for (int i = 0; i < t.n; ++i) ++g_count[t.layer - 1][t.e[i]];
    }
    // hot set: the `hot` experts a layer seen in the most steps, then the lower id
    for (int l = 0; l < kLayers; ++l) {
        for (long h = 0; h < hot; ++h) {
            int best = -1;
            for (int e = 0; e < kMaxExperts; ++e)
                if (g_count[l][e] && !g_hot[l][e] && (best < 0 || g_count[l][e] > g_count[l][best])) best = e;
            if (best < 0) break;
            g_hot[l][best] = 1;
        }
    }
    std::rewind(f);
    const uint64_t hot_ns = transfer_ns(kRecordB, 900000000000ull);
    uint64_t layers = 0, misses_n = 0, hits = 0, makespan = 0, base_max = 0, gpu_max = 0, moved = 0;
    uint64_t bytes[kSites] = {}, items[kSites] = {}, slowest[kSites] = {};
    uint64_t steps = 0;
    long last_step = -1;
    uint64_t digest = 0x6B33315F62616C61ull;
    Miss m[kMaxItems];
    Plan plan;
    while (std::fgets(g_line, sizeof g_line, f)) {
        if (parse_t(g_line, &t) != 1) continue;
        if (steps == 0 || t.step != last_step) { ++steps; last_step = t.step; }
        Params q = p;
        int n = 0;
        for (int i = 0; i < t.n; ++i) {
            const int o = owner_of(int(t.layer), t.e[i]);
            if (g_hot[t.layer - 1][t.e[i]]) { q.base_ns[o] += hot_ns; ++hits; continue; }
            m[n].expert = t.e[i];
            m[n].tokens = uint8_t(popcount8(t.mask[i]));
            m[n].stripes = kStripes;
            m[n].owner = uint8_t(o);
            m[n].admissible = m[n].tokens >= min_tokens;
            ++n;
        }
        if (!plan_layer(q, int(t.layer), m, n, &plan, &why)) { std::fprintf(stderr, "refused: %s\n", why); std::fclose(f); return 2; }
        ++layers;
        misses_n += uint64_t(n);
        makespan += plan.makespan_ns;
        uint64_t bm = 0, gm = 0;
        for (int r = 0; r < kRanks; ++r) { if (q.base_ns[r] > bm) bm = q.base_ns[r]; if (plan.finish_ns[r] > gm) gm = plan.finish_ns[r]; }
        base_max += bm;
        gpu_max += gm;
        moved += plan.moved;
        ++slowest[plan.slowest];
        for (int s = 0; s < kSites; ++s) { bytes[s] += plan.bytes[s]; items[s] += plan.items[s]; }
        digest = mix64(digest ^ plan.digest);
        if (plans) {
            std::printf("L %ld %ld %" PRIu64 " %d", t.step, t.layer, plan.makespan_ns, plan.slowest);
            for (int s = 0; s < kSites; ++s) std::printf(" %" PRIu64, plan.finish_ns[s]);
            std::printf(" ");
            for (int i = 0; i < n; ++i) std::putchar('0' + plan.site[i]);
            std::printf("\n");
        }
    }
    std::fclose(f);
    std::printf("{\"mode\":\"%s\",\"hot\":%ld,\"steps\":%" PRIu64 ",\"layers\":%" PRIu64 ",\"hits\":%" PRIu64 ",\"misses\":%" PRIu64
                ",\"makespan_ns\":%" PRIu64 ",\"base_max_ns\":%" PRIu64 ",\"gpu_max_ns\":%" PRIu64 ",\"moved\":%" PRIu64 ",",
                mode_s, hot, steps, layers, hits, misses_n, makespan, base_max, gpu_max, moved);
    std::printf("\"bytes\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],", bytes[0], bytes[1], bytes[2], bytes[3], bytes[4]);
    std::printf("\"items\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],", items[0], items[1], items[2], items[3], items[4]);
    std::printf("\"slowest\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],", slowest[0], slowest[1], slowest[2], slowest[3], slowest[4]);
    std::printf("\"digest\":\"%016" PRIx64 "\"}\n", digest);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Self checks.
static Miss mk(int expert, int tokens, int owner, bool admissible, int stripes = kStripes) {
    Miss m;
    m.expert = uint16_t(expert);
    m.tokens = uint8_t(tokens);
    m.owner = uint8_t(owner);
    m.admissible = admissible;
    m.stripes = uint8_t(stripes);
    return m;
}

static void test_constants() {
    CHECK(kRecordB == 8515584ull);
    CHECK(kSites == 5 && kCpu == 4);
    CHECK(transfer_ns(kRecordB, kDefaultLinkBps) == 340488);     // ceil(8,515,584 / 25.01 GB/s)
    CHECK(transfer_ns(1, 1000000000ull) == 1);
    CHECK(transfer_ns(0, 7) == 0);
    CHECK(transfer_ns(uint64_t(kStripes) * kStripeB, 1) == 8515584000000000ull);   // the slowest legal link fits
    uint64_t v = 0;
    CHECK(gbps_to_Bps(25.01, &v) && v == 25010000000ull);
    CHECK(!gbps_to_Bps(std::nan(""), &v));
    CHECK(!gbps_to_Bps(HUGE_VAL, &v));
    CHECK(!gbps_to_Bps(-HUGE_VAL, &v));
    CHECK(!gbps_to_Bps(0.0, &v));
    CHECK(!gbps_to_Bps(-3.0, &v));
    CHECK(!gbps_to_Bps(2.0e6, &v));
    for (int l = 1; l <= kLayers; ++l)
        for (int e = 0; e < 616; e += 37) CHECK(owner_of(l, e) >= 0 && owner_of(l, e) < kRanks);
}

static void test_refusals() {
    const char* why = nullptr;
    Plan plan;
    Params p;
    Miss one[1] = {mk(3, 1, 0, false)};
    CHECK(plan_layer(p, 1, one, 1, &plan, &why));
    CHECK(!plan_layer(p, 0, one, 1, &plan, &why));
    CHECK(!plan_layer(p, 93, one, 1, &plan, &why));
    CHECK(!plan_layer(p, 1, one, -1, &plan, &why));
    CHECK(!plan_layer(p, 1, one, kMaxItems + 1, &plan, &why));
    CHECK(!plan_layer(p, 1, nullptr, 1, &plan, &why));
    CHECK(!plan_layer(p, 1, one, 1, nullptr, &why));
    Miss bad[1] = {mk(896, 1, 0, false)};
    CHECK(!plan_layer(p, 1, bad, 1, &plan, &why));
    bad[0] = mk(1, 0, 0, false);  CHECK(!plan_layer(p, 1, bad, 1, &plan, &why));
    bad[0] = mk(1, 9, 0, false);  CHECK(!plan_layer(p, 1, bad, 1, &plan, &why));
    bad[0] = mk(1, 1, 4, false);  CHECK(!plan_layer(p, 1, bad, 1, &plan, &why));
    bad[0] = mk(1, 1, 0, false, 0);  CHECK(!plan_layer(p, 1, bad, 1, &plan, &why));
    bad[0] = mk(1, 1, 0, false, 13); CHECK(!plan_layer(p, 1, bad, 1, &plan, &why));
    Miss dup[2] = {mk(5, 1, 0, false), mk(5, 2, 1, true)};
    CHECK(!plan_layer(p, 1, dup, 2, &plan, &why));
    Params q;
    q.link_Bps[2] = 0;                 CHECK(!plan_layer(q, 1, one, 1, &plan, &why));
    q = Params(); q.link_Bps[0] = kMaxBps + 1; CHECK(!valid_params(q, &why));
    q = Params(); q.cpu_Bps = 0;       CHECK(!valid_params(q, &why));
    q = Params(); q.base_ns[3] = kMaxBaseNs + 1; CHECK(!valid_params(q, &why));
    q = Params(); q.cpu_max_items = -1; CHECK(!valid_params(q, &why));
    q = Params(); q.cpu_max_items = 129; CHECK(!valid_params(q, &why));
    q = Params(); q.copy_overhead_ns = kMaxBaseNs + 1; CHECK(!valid_params(q, &why));
    q = Params(); q.mode = Mode(3);    CHECK(!valid_params(q, &why));
    // the largest legal inputs do not overflow
    q = Params();
    q.mode = Mode::BalancedCpu;
    for (int r = 0; r < kRanks; ++r) { q.base_ns[r] = kMaxBaseNs; q.link_Bps[r] = 1; }
    q.cpu_Bps = 1; q.cpu_base_ns = kMaxBaseNs; q.copy_overhead_ns = q.cpu_overhead_ns = kMaxBaseNs; q.cpu_max_items = kMaxItems;
    static Miss big[kMaxItems];
    for (int i = 0; i < kMaxItems; ++i) big[i] = mk(i, 1, i % 4, false);
    CHECK(plan_layer(q, 92, big, kMaxItems, &plan, &why));
    CHECK(plan.makespan_ns > kMaxBaseNs && plan.makespan_ns < (1ull << 60));
    // empty layer: the makespan is the base
    Params e;
    e.base_ns[2] = 77;
    CHECK(plan_layer(e, 5, nullptr, 0, &plan, &why) && plan.makespan_ns == 77 && plan.slowest == 2 && plan.moved == 0);
}

static void test_owner_and_balance() {
    const char* why = nullptr;
    Plan plan;
    // eight free single-token misses all owned by rank 0
    Miss m[8];
    for (int i = 0; i < 8; ++i) m[i] = mk(10 + i, 1, 0, false);
    Params p;
    CHECK(plan_layer(p, 1, m, 8, &plan, &why));
    const uint64_t t = transfer_ns(kRecordB, kDefaultLinkBps);
    CHECK(plan.items[0] == 8 && plan.makespan_ns == 8 * t && plan.slowest == 0 && plan.moved == 0);
    p.mode = Mode::Balanced;
    CHECK(plan_layer(p, 1, m, 8, &plan, &why));
    for (int r = 0; r < kRanks; ++r) CHECK(plan.items[r] == 2 && plan.finish_ns[r] == 2 * t);
    CHECK(plan.makespan_ns == 2 * t && plan.moved == 6 && plan.items[kCpu] == 0);
    // ties go to the lower rank: expert 10 (first by id at equal size) lands on rank 0
    CHECK(plan.site[0] == 0 && plan.site[1] == 1 && plan.site[2] == 2 && plan.site[3] == 3);
    // admissible misses stay home even when balancing
    for (int i = 0; i < 8; ++i) m[i].admissible = true;
    CHECK(plan_layer(p, 1, m, 8, &plan, &why) && plan.items[0] == 8 && plan.moved == 0);
    // a slow link and a busy rank get less
    Miss f[12];
    for (int i = 0; i < 12; ++i) f[i] = mk(i, 1, 1, false);
    Params s;
    s.mode = Mode::Balanced;
    s.link_Bps[3] = kDefaultLinkBps / 2;
    s.base_ns[0] = 3 * t;
    CHECK(plan_layer(s, 1, f, 12, &plan, &why));
    CHECK(plan.items[3] < plan.items[1] && plan.items[0] < plan.items[1]);
    uint64_t total = 0;
    for (int r = 0; r < kRanks; ++r) total += plan.items[r];
    CHECK(total == 12);
    // longest first: a 12-stripe miss is placed before 1-stripe ones regardless of input order
    Miss l[3] = {mk(1, 1, 0, false, 1), mk(2, 1, 0, false, 1), mk(3, 1, 0, false, 12)};
    Params b;
    b.mode = Mode::Balanced;
    CHECK(plan_layer(b, 1, l, 3, &plan, &why));
    CHECK(plan.site[2] == 0 && plan.site[0] == 1 && plan.site[1] == 2);
    // LPT never does worse than owner on these inputs
    Params o;
    CHECK(plan_layer(o, 1, f, 12, &plan, &why));
    const uint64_t owner_span = plan.makespan_ns;
    CHECK(plan_layer(b, 1, f, 12, &plan, &why) && plan.makespan_ns <= owner_span);
}

static void test_cpu_overflow() {
    const char* why = nullptr;
    Plan plan;
    const uint64_t t = transfer_ns(kRecordB, kDefaultLinkBps);
    const uint64_t c = transfer_ns(kRecordB, kDefaultCpuBps);
    CHECK(c < t);
    Params p;
    p.mode = Mode::BalancedCpu;
    // five single-token misses: four ranks take one each in parallel, the CPU is strictly earlier for the first
    Miss m[5];
    for (int i = 0; i < 5; ++i) m[i] = mk(i, 1, 0, false);
    CHECK(plan_layer(p, 1, m, 5, &plan, &why));
    CHECK(plan.site[0] == kCpu);                       // the CPU finishes 1 record before any link
    CHECK(plan.items[kCpu] >= 1 && plan.makespan_ns <= t + 0);
    // multi-token misses never go to the CPU, admissible or not
    Miss two[4];
    for (int i = 0; i < 4; ++i) two[i] = mk(i, 2, 0, false);
    CHECK(plan_layer(p, 1, two, 4, &plan, &why) && plan.items[kCpu] == 0);
    // the cap
    p.cpu_max_items = 0;
    CHECK(plan_layer(p, 1, m, 5, &plan, &why) && plan.items[kCpu] == 0);
    p.cpu_max_items = 1;
    static Miss many[40];
    for (int i = 0; i < 40; ++i) many[i] = mk(i, 1, i % 4, false);
    CHECK(plan_layer(p, 1, many, 40, &plan, &why) && plan.items[kCpu] == 1);
    // strictly earlier: an equal finish stays on the GPU
    Params eq;
    eq.mode = Mode::BalancedCpu;
    eq.cpu_Bps = kDefaultLinkBps;
    Miss single[1] = {mk(9, 1, 2, false)};
    CHECK(plan_layer(eq, 1, single, 1, &plan, &why) && plan.site[0] == 0 && plan.items[kCpu] == 0);
    // a busy CPU is not used
    eq.cpu_Bps = kDefaultCpuBps;
    eq.cpu_base_ns = 10 * t;
    CHECK(plan_layer(eq, 1, single, 1, &plan, &why) && plan.items[kCpu] == 0);
}

// The routed outputs summed in k31_exact_sum fixed point are the same bits for every plan.
static void test_exact_sum_invariance() {
    const char* why = nullptr;
    constexpr int kDim = 48;
    uint64_t x = 12345;
    int differ_float = 0;
    for (int trial = 0; trial < 64; ++trial) {
        Miss m[kMaxItems];
        static float out[kMaxItems][kDim];
        int n = 0;
        x = mix64(x);
        const int want = 24 + int(x % 90);
        for (int e = 0; e < 616 && n < want; ++e) {
            x = mix64(x);
            if (x % 5) continue;
            x = mix64(x);
            m[n] = mk(e, 1 + int(x % 3), owner_of(1 + trial % 92, e), (x >> 8) % 3 == 0, 1 + int((x >> 16) % 12));
            for (int d = 0; d < kDim; ++d) {
                x = mix64(x);
                const int32_t raw = int32_t(uint32_t(x >> 32));
                out[n][d] = float(raw) * 1.0e-9f * float(1 + (x & 7));   // mixed magnitudes
            }
            ++n;
        }
        uint64_t digests[3];
        uint64_t float_digests[3];
        for (int mode = 0; mode < 3; ++mode) {
            Params p;
            p.mode = Mode(mode);
            p.link_Bps[mode] = kDefaultLinkBps / 3;
            Plan plan;
            CHECK(plan_layer(p, 1 + trial % 92, m, n, &plan, &why));
            long long site_sum[kSites][kDim] = {};
            float site_float[kSites][kDim] = {};
            for (int i = 0; i < n; ++i) {
                const int s = plan.site[i];
                CHECK(s >= 0 && s < kSites);
                CHECK(!(m[i].admissible || p.mode == Mode::Owner) || s == m[i].owner);   // pinned misses stay home
                for (int d = 0; d < kDim; ++d) {
                    site_sum[s][d] += k31_exact_sum::to_fixed(out[i][d]).fixed;
                    site_float[s][d] += out[i][d];
                }
            }
            long long total[kDim] = {};
            float ftotal[kDim] = {};
            for (int s = 0; s < kSites; ++s) {
                k31_exact_sum::add_cells(total, site_sum[s], kDim);
                for (int d = 0; d < kDim; ++d) ftotal[d] += site_float[s][d];
            }
            float result[kDim];
            k31_exact_sum::finish(result, total, kDim);
            digests[mode] = k31_exact_sum::bits_digest(result, kDim);
            float_digests[mode] = k31_exact_sum::bits_digest(ftotal, kDim);
        }
        CHECK(digests[0] == digests[1] && digests[1] == digests[2]);
        differ_float += float_digests[0] != float_digests[1] || float_digests[1] != float_digests[2];
    }
    // plain float sums do change with the plan, which is why the fixed point matters
    CHECK(differ_float > 0);
}

// Planning is a pure function of its inputs: four threads planning all layers agree with one.
static Miss g_layer_m[kLayers][kMaxItems];
static int g_layer_n[kLayers];
static Plan g_seq[kLayers];
static Plan g_par[kLayers];

static void plan_range(const Params* p, int first, int step) {
    const char* why = nullptr;
    for (int l = first; l < kLayers; l += step) plan_layer(*p, l + 1, g_layer_m[l], g_layer_n[l], &g_par[l], &why);
}

static void test_threads() {
    uint64_t x = 777;
    for (int l = 0; l < kLayers; ++l) {
        int n = 0;
        for (int e = 0; e < 616 && n < kMaxItems; ++e) {
            x = mix64(x);
            if (x % 7) continue;
            g_layer_m[l][n] = mk(e, 1 + int((x >> 8) % 4), owner_of(l + 1, e), (x >> 12) % 4 == 0, 1 + int((x >> 20) % 12));
            ++n;
        }
        g_layer_n[l] = n;
    }
    for (int mode = 0; mode < 3; ++mode) {
        Params p;
        p.mode = Mode(mode);
        p.link_Bps[1] = 18000000000ull;
        p.base_ns[2] = 500000;
        const char* why = nullptr;
        for (int l = 0; l < kLayers; ++l) CHECK(plan_layer(p, l + 1, g_layer_m[l], g_layer_n[l], &g_seq[l], &why));
        std::thread t[kRanks];
        for (int r = 0; r < kRanks; ++r) t[r] = std::thread(plan_range, &p, r, kRanks);
        for (int r = 0; r < kRanks; ++r) t[r].join();
        for (int l = 0; l < kLayers; ++l) {
            CHECK(g_seq[l].digest == g_par[l].digest && g_seq[l].makespan_ns == g_par[l].makespan_ns);
            CHECK(std::memcmp(g_seq[l].site, g_par[l].site, sizeof g_seq[l].site) == 0);
        }
    }
}

int main(int argc, char** argv) {
    if (argc > 1) return replay_main(argc, argv);
    test_constants();
    test_refusals();
    test_owner_and_balance();
    test_cpu_overflow();
    test_exact_sum_invariance();
    test_threads();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
