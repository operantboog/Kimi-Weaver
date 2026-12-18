// Host fixture for csrc/k31_adaptive_cache_policy.hpp. Never touches a GPU.
//
//   adaptive-cache-fixture                       self checks; last line "N checks, M failed"
//   adaptive-cache-fixture --replay TRACE [opts] canonical replay line, the same bytes the Python
//                                                twin prints (scripts/kimi-cache-prefetch-replay.py)
//   options: --policy lru|pacer|specmd|wreuse --slots N|a,b,c,d --free-mib F|a,b,c,d
//            --prefetch off|prev|hint --cap N --gate PCT --warmup N --protect --min-dwell N
//            --window N --half-life N --min-tokens N --experts E --layers L --owner hash|modulo
//            --events
#include "k31_adaptive_cache_policy.hpp"

#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <thread>

using namespace k31_adaptive_cache;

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

// Static storage: the cache never allocates and is too large for a stack.
static AdaptiveCache g_a;
static AdaptiveCache g_b;

static const char* kOutcome[] = {"hit", "pf_hit", "admit", "bypass", "pf_issue", "pf_already", "pf_drop", "pf_gated"};

// ---------------------------------------------------------------------------------------------
// Replay. One T line is one layer of one step; every rank runs it in rank order.
struct Replay {
    uint32_t steps = 0;
    bool have_step = false;
    uint32_t step = 0;
    uint64_t step_miss[kRanks] = {0, 0, 0, 0};
    uint64_t slowest = 0;
    uint64_t rank_miss[kRanks] = {0, 0, 0, 0};
};

static void print_event(void*, const Event& e) {
    std::printf("E %u %d %d %d %s %d %d\n", e.step, e.layer, e.rank, e.expert, kOutcome[int(e.outcome)], e.slot, e.victim_key);
}

static void close_step(Replay* rp) {
    if (!rp->have_step) return;
    uint64_t worst = 0;
    for (int r = 0; r < kRanks; ++r) {
        if (rp->step_miss[r] > worst) worst = rp->step_miss[r];
        rp->rank_miss[r] += rp->step_miss[r];
        rp->step_miss[r] = 0;
    }
    rp->slowest += worst;
}

static bool parse_u(const char* s, long lo, long hi, long* out) {
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (errno || end == s || *end != '\0' || v < lo || v > hi) return false;
    *out = v;
    return true;
}

static bool split4(const char* s, double* out) {
    char buf[256];
    if (std::strlen(s) >= sizeof buf) return false;
    std::strcpy(buf, s);
    int n = 0;
    for (char* tok = std::strtok(buf, ","); tok; tok = std::strtok(nullptr, ",")) {
        if (n == kRanks) return false;
        char* end = nullptr;
        const double v = std::strtod(tok, &end);
        if (end == tok || *end != '\0' || !(v == v) || v < 0 || v > 1.0e9) return false;
        out[n++] = v;
    }
    if (n == 1) for (int r = 1; r < kRanks; ++r) out[r] = out[0];
    return n == 1 || n == kRanks;
}

static int replay_main(int argc, char** argv) {
    const char* path = nullptr;
    bool events = false;
    Config c;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        long n = 0;
        double four[kRanks];
        auto bad = [&](const char* what) { std::fprintf(stderr, "refused: %s\n", what); return 2; };
        if (!std::strcmp(a, "--replay") && v) { path = v; ++i; }
        else if (!std::strcmp(a, "--events")) events = true;
        else if (!std::strcmp(a, "--protect")) c.protect_prefetch = true;
        else if (!std::strcmp(a, "--policy") && v) {
            ++i;
            if (!std::strcmp(v, "lru")) c.policy = Policy::Lru;
            else if (!std::strcmp(v, "pacer")) c.policy = Policy::Pacer;
            else if (!std::strcmp(v, "specmd")) c.policy = Policy::SpecMd;
            else if (!std::strcmp(v, "wreuse")) c.policy = Policy::WReuse;
            else return bad("unknown policy");
        } else if (!std::strcmp(a, "--prefetch") && v) {
            ++i;
            if (!std::strcmp(v, "off")) c.prefetch = Prefetch::Off;
            else if (!std::strcmp(v, "prev")) c.prefetch = Prefetch::Prev;
            else if (!std::strcmp(v, "hint")) c.prefetch = Prefetch::Hint;
            else return bad("unknown prefetch mode");
        } else if (!std::strcmp(a, "--owner") && v) {
            ++i;
            if (!std::strcmp(v, "hash")) c.owner = Owner::Hash;
            else if (!std::strcmp(v, "modulo")) c.owner = Owner::Modulo;
            else return bad("unknown owner rule");
        } else if (!std::strcmp(a, "--slots") && v) {
            ++i;
            if (!split4(v, four)) return bad("--slots");
            for (int r = 0; r < kRanks; ++r) { if (four[r] != double(uint32_t(four[r]))) return bad("--slots"); c.slots[r] = uint32_t(four[r]); }
        } else if (!std::strcmp(a, "--free-mib") && v) {
            ++i;
            if (!split4(v, four)) return bad("--free-mib");
            for (int r = 0; r < kRanks; ++r) c.vram_free_B[r] = int64_t(four[r] * double(1 << 20));
        } else if (v && (!std::strcmp(a, "--cap") || !std::strcmp(a, "--gate") || !std::strcmp(a, "--warmup") ||
                         !std::strcmp(a, "--min-dwell") || !std::strcmp(a, "--window") || !std::strcmp(a, "--half-life") ||
                         !std::strcmp(a, "--min-tokens") || !std::strcmp(a, "--experts") || !std::strcmp(a, "--layers"))) {
            ++i;
            if (!parse_u(v, 0, 1000000, &n)) return bad(a);
            if (!std::strcmp(a, "--cap")) c.prefetch_cap = int(n);
            else if (!std::strcmp(a, "--gate")) c.gate_pct = int(n);
            else if (!std::strcmp(a, "--warmup")) c.gate_warmup = uint32_t(n);
            else if (!std::strcmp(a, "--min-dwell")) c.min_dwell = uint32_t(n);
            else if (!std::strcmp(a, "--window")) c.pacer_window = int(n);
            else if (!std::strcmp(a, "--half-life")) c.wreuse_half_life = int(n);
            else if (!std::strcmp(a, "--min-tokens")) c.wreuse_min_tokens = int(n);
            else if (!std::strcmp(a, "--experts")) c.experts = int(n);
            else c.layers = int(n);
        } else return bad(a);
    }
    const char* why = nullptr;
    if (!path) { std::fprintf(stderr, "refused: no trace\n"); return 2; }
    if (!g_a.init(c, &why)) { std::fprintf(stderr, "refused: %s\n", why); return 2; }
    FILE* f = std::fopen(path, "r");
    if (!f) { std::fprintf(stderr, "refused: cannot open the trace\n"); return 2; }
    static char line[1 << 16];
    static uint16_t hint[kMaxDemand];
    int n_hint = 0;
    long hint_step = -1, hint_layer = -1;
    Demand dem[kMaxDemand];
    Replay rp;
    long lineno = 0;
    int rc = 0;
    while (std::fgets(line, sizeof line, f)) {
        ++lineno;
        if (std::strlen(line) == sizeof line - 1) { std::fprintf(stderr, "refused: line %ld is too long\n", lineno); rc = 2; break; }
        char* save = nullptr;
        char* tok = strtok_r(line, " \t\r\n", &save);
        if (!tok || tok[0] == '#' || !std::strcmp(tok, "K")) continue;
        long step = 0, layer = 0, width = 0;
        if (!std::strcmp(tok, "P")) {
            const char* s1 = strtok_r(nullptr, " \t\r\n", &save);
            const char* s2 = strtok_r(nullptr, " \t\r\n", &save);
            if (!s1 || !s2 || !parse_u(s1, 0, kMaxStep - 1, &hint_step) || !parse_u(s2, 0, 1000, &hint_layer)) { std::fprintf(stderr, "refused: line %ld: a P line needs a step and a layer\n", lineno); rc = 2; break; }
            n_hint = 0;
            for (char* e = strtok_r(nullptr, " \t\r\n", &save); e; e = strtok_r(nullptr, " \t\r\n", &save)) {
                long x = 0;
                if (n_hint == kMaxDemand || !parse_u(e, 0, kMaxExperts - 1, &x)) { std::fprintf(stderr, "refused: line %ld: bad hint\n", lineno); rc = 2; break; }
                hint[n_hint++] = uint16_t(x);
            }
            if (rc) break;
            continue;
        }
        if (std::strcmp(tok, "T")) { std::fprintf(stderr, "refused: line %ld: unknown record\n", lineno); rc = 2; break; }
        const char* s1 = strtok_r(nullptr, " \t\r\n", &save);
        const char* s2 = strtok_r(nullptr, " \t\r\n", &save);
        const char* s3 = strtok_r(nullptr, " \t\r\n", &save);
        if (!s1 || !s2 || !s3 || !parse_u(s1, 0, kMaxStep - 1, &step) || !parse_u(s2, 0, 1000, &layer) || !parse_u(s3, 1, kMaxWidth, &width)) {
            std::fprintf(stderr, "refused: line %ld: a T line needs a step, a layer and a width\n", lineno); rc = 2; break;
        }
        int n = 0;
        for (char* e = strtok_r(nullptr, " \t\r\n", &save); e; e = strtok_r(nullptr, " \t\r\n", &save)) {
            char* colon = std::strchr(e, ':');
            long ex = 0, mask = 1;
            if (colon) { *colon = '\0'; if (!parse_u(colon + 1, 0, 255, &mask)) { rc = 2; break; } }
            if (n == kMaxDemand || !parse_u(e, 0, 1000000, &ex) || (mask >> width)) { rc = 2; break; }
            dem[n].expert = uint16_t(ex > 65535 ? 65535 : ex);
            dem[n].mask = uint8_t(mask);
            ++n;
        }
        if (rc) { std::fprintf(stderr, "refused: line %ld: bad demand\n", lineno); break; }
        const bool use_hint = hint_step == step && hint_layer == layer + 1;
        if (!rp.have_step || uint32_t(step) != rp.step) {
            close_step(&rp);
            rp.have_step = true;
            rp.step = uint32_t(step);
            ++rp.steps;
        }
        for (int r = 0; r < kRanks; ++r) {
            LayerResult res;
            if (!g_a.process_layer(r, uint32_t(step), int(layer), dem, n, use_hint ? hint : nullptr, use_hint ? n_hint : 0,
                                   &res, &why, events ? print_event : nullptr, nullptr)) {
                std::fprintf(stderr, "refused: %s\n", why); rc = 2; break;
            }
            rp.step_miss[r] += res.misses;
        }
        if (rc) break;
        hint_step = hint_layer = -1;
        n_hint = 0;
    }
    std::fclose(f);
    if (rc) return rc;
    close_step(&rp);
    for (int r = 0; r < kRanks; ++r) g_a.finish(r);
    Counters t;
    t.digest = 0;
#define K31_SUM(f) for (int r = 0; r < kRanks; ++r) t.f += g_a.counters(r).f;
    K31_SUM(accesses) K31_SUM(hits) K31_SUM(misses) K31_SUM(admitted) K31_SUM(bypass) K31_SUM(evictions) K31_SUM(thrash)
    K31_SUM(single_misses) K31_SUM(multi_misses) K31_SUM(pf_issued) K31_SUM(pf_useful) K31_SUM(pf_pollution) K31_SUM(pf_dropped)
    K31_SUM(pf_gated) K31_SUM(pf_already) K31_SUM(pf_predicted) K31_SUM(pf_correct) K31_SUM(miss_B) K31_SUM(pf_B)
#undef K31_SUM
    std::printf("{\"policy\":\"%s\",\"prefetch\":\"%s\",\"experts\":%d,\"layers\":%d,\"capacity\":[%u,%u,%u,%u],\"steps\":%u,"
                "\"slowest_rank_misses\":%" PRIu64 ",\"rank_misses\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],",
                policy_name(g_a.cfg.policy), prefetch_name(g_a.cfg.prefetch), g_a.cfg.experts, g_a.cfg.layers,
                g_a.capv.slots[0], g_a.capv.slots[1], g_a.capv.slots[2], g_a.capv.slots[3], rp.steps, rp.slowest,
                rp.rank_miss[0], rp.rank_miss[1], rp.rank_miss[2], rp.rank_miss[3]);
    std::printf("\"accesses\":%" PRIu64 ",\"hits\":%" PRIu64 ",\"misses\":%" PRIu64 ",\"admitted\":%" PRIu64 ",\"bypass\":%" PRIu64
                ",\"evictions\":%" PRIu64 ",\"thrash\":%" PRIu64 ",\"single_misses\":%" PRIu64 ",\"multi_misses\":%" PRIu64
                ",\"pf_issued\":%" PRIu64 ",\"pf_useful\":%" PRIu64 ",\"pf_pollution\":%" PRIu64 ",\"pf_dropped\":%" PRIu64
                ",\"pf_gated\":%" PRIu64 ",\"pf_already\":%" PRIu64 ",\"pf_predicted\":%" PRIu64 ",\"pf_correct\":%" PRIu64
                ",\"miss_B\":%" PRIu64 ",\"pf_B\":%" PRIu64 ",",
                t.accesses, t.hits, t.misses, t.admitted, t.bypass, t.evictions, t.thrash, t.single_misses, t.multi_misses,
                t.pf_issued, t.pf_useful, t.pf_pollution, t.pf_dropped, t.pf_gated, t.pf_already, t.pf_predicted, t.pf_correct,
                t.miss_B, t.pf_B);
    std::printf("\"digests\":[\"%016" PRIx64 "\",\"%016" PRIx64 "\",\"%016" PRIx64 "\",\"%016" PRIx64 "\"]}\n",
                g_a.counters(0).digest, g_a.counters(1).digest, g_a.counters(2).digest, g_a.counters(3).digest);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Self checks.
static Config small(Policy p, uint32_t slots) {
    Config c;
    c.policy = p;
    c.owner = Owner::Modulo;      // expert % 4: experts 0, 4, 8, ... live on rank 0
    c.layers = 4;
    c.min_dwell = 0;
    for (int r = 0; r < kRanks; ++r) c.slots[r] = slots;
    return c;
}

static bool one(AdaptiveCache& a, uint32_t step, int layer, std::initializer_list<int> experts, uint8_t mask = 1, LayerResult* out = nullptr) {
    Demand d[kMaxDemand];
    int n = 0;
    for (int e : experts) { d[n].expert = uint16_t(e); d[n].mask = mask; ++n; }
    const char* why = nullptr;
    LayerResult res;
    const bool ok = a.process_layer(0, step, layer, d, n, nullptr, 0, &res, &why);
    if (out) *out = res;
    return ok;
}

static void test_constants_and_capacity() {
    CHECK(kRecordB == 8515584ull);
    CHECK(kFloorB == 536870912ll);
    CHECK(kKeys == 92u * 896u);
    Config c;
    const char* why = nullptr;
    CHECK(valid_config(c, &why));
    c.vram_free_B[0] = kFloorB + 3 * int64_t(kRecordB) + 1;   // three records above the floor
    c.vram_free_B[1] = kFloorB - 1;                            // already below the floor
    c.vram_free_B[2] = kFloorB;                                // exactly at the floor
    c.slots[3] = 7;                                             // the request binds
    const Capacity cap = capacity(c);
    CHECK(cap.slots[0] == 3 && cap.clamped[0] && cap.free_after_B[0] >= kFloorB);
    CHECK(cap.slots[1] == 0 && cap.clamped[1]);
    CHECK(cap.slots[2] == 0 && cap.clamped[2] && cap.free_after_B[2] == kFloorB);
    CHECK(cap.slots[3] == 7 && !cap.clamped[3]);
    for (int r = 0; r < kRanks; ++r) CHECK(cap.slots[r] == 0 || cap.free_after_B[r] >= kFloorB);
    // the floor holds for any free figure
    for (int64_t extra = -5; extra < 40; ++extra) {
        Config d;
        d.vram_free_B[0] = kFloorB + extra * int64_t(kRecordB / 3);
        d.slots[0] = 4096;
        const Capacity k = capacity(d);
        CHECK(k.slots[0] == 0 || k.free_after_B[0] >= kFloorB);
    }
}

static void test_refusals() {
    const char* why = nullptr;
    Config c;
    c.experts = 15; CHECK(!valid_config(c, &why));
    c = Config(); c.experts = 897; CHECK(!valid_config(c, &why));
    c = Config(); c.layers = 0; CHECK(!valid_config(c, &why));
    c = Config(); c.layers = 93; CHECK(!valid_config(c, &why));
    c = Config(); c.slots[2] = 4097; CHECK(!valid_config(c, &why));
    c = Config(); c.vram_free_B[1] = -1; CHECK(!valid_config(c, &why));
    c = Config(); c.prefetch_cap = 0; CHECK(!valid_config(c, &why));
    c = Config(); c.prefetch_cap = 65; CHECK(!valid_config(c, &why));
    c = Config(); c.gate_pct = 101; CHECK(!valid_config(c, &why));
    c = Config(); c.pacer_window = 0; CHECK(!valid_config(c, &why));
    c = Config(); c.pacer_window = 65; CHECK(!valid_config(c, &why));
    c = Config(); c.wreuse_half_life = 0; CHECK(!valid_config(c, &why));
    c = Config(); c.wreuse_min_tokens = 9; CHECK(!valid_config(c, &why));
    c = Config(); c.record_B = 0; CHECK(!valid_config(c, &why));
    c = Config(); c.policy = Policy(7); CHECK(!valid_config(c, &why));
    CHECK(!g_a.init(c, &why) && !g_a.ready);

    CHECK(g_a.init(small(Policy::Lru, 4), &why));
    Demand d[2] = {{4, 1}, {8, 1}};
    LayerResult res;
    CHECK(!g_a.process_layer(-1, 0, 1, d, 2, nullptr, 0, &res, &why));
    CHECK(!g_a.process_layer(4, 0, 1, d, 2, nullptr, 0, &res, &why));
    CHECK(!g_a.process_layer(0, kMaxStep, 1, d, 2, nullptr, 0, &res, &why));
    CHECK(!g_a.process_layer(0, 0, 0, d, 2, nullptr, 0, &res, &why));
    CHECK(!g_a.process_layer(0, 0, 5, d, 2, nullptr, 0, &res, &why));        // layers = 4
    CHECK(!g_a.process_layer(0, 0, 1, d, kMaxDemand + 1, nullptr, 0, &res, &why));
    CHECK(!g_a.process_layer(0, 0, 1, nullptr, 1, nullptr, 0, &res, &why));
    Demand bad_order[2] = {{8, 1}, {4, 1}};
    CHECK(!g_a.process_layer(0, 0, 1, bad_order, 2, nullptr, 0, &res, &why));
    Demand dup[2] = {{4, 1}, {4, 1}};
    CHECK(!g_a.process_layer(0, 0, 1, dup, 2, nullptr, 0, &res, &why));
    Demand nomask[1] = {{4, 0}};
    CHECK(!g_a.process_layer(0, 0, 1, nomask, 1, nullptr, 0, &res, &why));
    Demand range[1] = {{616, 1}};
    CHECK(!g_a.process_layer(0, 0, 1, range, 1, nullptr, 0, &res, &why));
    uint16_t hint_bad[1] = {700};
    CHECK(!g_a.process_layer(0, 0, 1, d, 2, hint_bad, 1, &res, &why));
    CHECK(g_a.counters(0).accesses == 0);                                  // refusals change nothing
    CHECK(g_a.process_layer(0, 3, 2, d, 2, nullptr, 0, &res, &why));
    CHECK(!g_a.process_layer(0, 3, 2, d, 2, nullptr, 0, &res, &why));       // same layer again
    CHECK(!g_a.process_layer(0, 3, 1, d, 2, nullptr, 0, &res, &why));       // backwards
    CHECK(!g_a.process_layer(0, 2, 4, d, 2, nullptr, 0, &res, &why));       // earlier step
    CHECK(g_a.process_layer(0, 4, 1, d, 2, nullptr, 0, &res, &why));
}

static void test_gbps_guard() {
    uint64_t v = 0;
    CHECK(gbps_to_Bps(25.0, &v) && v == 25000000000ull);
    CHECK(!gbps_to_Bps(std::nan(""), &v));
    CHECK(!gbps_to_Bps(HUGE_VAL, &v));
    CHECK(!gbps_to_Bps(-HUGE_VAL, &v));
    CHECK(!gbps_to_Bps(-1.0, &v));
    CHECK(!gbps_to_Bps(0.0, &v));
    CHECK(!gbps_to_Bps(1.0e300, &v));
    CHECK(gbps_to_Bps(1.0e6, &v) && v == 1000000000000000ull);
}

static void test_lru() {
    const char* why = nullptr;
    CHECK(g_a.init(small(Policy::Lru, 2), &why));
    LayerResult r;
    CHECK(one(g_a, 0, 1, {0, 4}, 1, &r) && r.misses == 2 && r.hits == 0);     // fills both slots
    CHECK(one(g_a, 0, 2, {8}, 1, &r) && r.misses == 1);                         // evicts 0 (oldest)
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(1, 0)] == -1);
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(1, 4)] >= 0);
    CHECK(one(g_a, 1, 1, {4}, 1, &r) && r.hits == 1);
    CHECK(one(g_a, 1, 2, {12}, 1, &r) && r.misses == 1);                        // evicts (2,8): read before (1,4)
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(2, 8)] == -1);
    CHECK(g_a.counters(0).evictions == 2 && g_a.counters(0).admitted == 4);
    CHECK(g_a.counters(0).miss_B == 4 * kRecordB);
    // pinned: two misses in one layer with one slot: the second bypasses
    CHECK(g_a.init(small(Policy::Lru, 1), &why));
    CHECK(one(g_a, 0, 1, {0, 4}, 1, &r) && r.misses == 2);
    CHECK(g_a.counters(0).admitted == 1 && g_a.counters(0).bypass == 1);
    // zero capacity: everything streams
    Config z = small(Policy::Lru, 3);
    z.vram_free_B[0] = kFloorB;
    CHECK(g_a.init(z, &why) && g_a.capv.slots[0] == 0);
    CHECK(one(g_a, 0, 1, {0, 4, 8}, 1, &r) && r.misses == 3);
    CHECK(g_a.counters(0).bypass == 3 && g_a.counters(0).admitted == 0);
}

static void test_dwell_and_thrash() {
    const char* why = nullptr;
    Config c = small(Policy::Lru, 1);
    c.min_dwell = 10;
    CHECK(g_a.init(c, &why));
    LayerResult r;
    CHECK(one(g_a, 0, 1, {0}));
    CHECK(one(g_a, 0, 2, {4}));                     // (1,0) is 1 epoch old: held
    CHECK(g_a.counters(0).bypass == 1);
    CHECK(one(g_a, 1, 1, {8}));                     // epoch 93 - 1 >= 10: evicted
    CHECK(g_a.counters(0).evictions == 1);
    CHECK(one(g_a, 2, 1, {0}, 1, &r) && r.misses == 1);
    CHECK(g_a.counters(0).thrash == 1);             // (1,0) evicted at 93, missed at 185: within two steps
    CHECK(one(g_a, 5, 1, {8}));                     // (1,8) was evicted at 185; 461 is more than two steps on
    CHECK(g_a.counters(0).thrash == 1);
    Config t = small(Policy::Lru, 1);
    CHECK(g_a.init(t, &why));
    CHECK(one(g_a, 0, 1, {0}));
    CHECK(one(g_a, 0, 2, {4}));                     // evicts (1,0)
    CHECK(one(g_a, 1, 1, {0}));                     // back within two steps: thrash
    CHECK(g_a.counters(0).thrash == 1);
}

static void test_pacer() {
    const char* why = nullptr;
    CHECK(g_a.init(small(Policy::Pacer, 2), &why));
    // (1,0) read in steps 0, 1, 2; (1,4) read in step 2 only; then a miss in step 3 evicts (1,4)
    CHECK(one(g_a, 0, 1, {0}));
    CHECK(one(g_a, 1, 1, {0}));
    CHECK(one(g_a, 2, 1, {0, 4}));
    CHECK(one(g_a, 3, 2, {8}));
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(1, 0)] >= 0);
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(1, 4)] == -1);
    CHECK(g_a.cfg.protect_prefetch);                // Pacer always protects
    // window: after 40 steps the old reads have left a 32-step window
    Config w = small(Policy::Pacer, 2);
    w.pacer_window = 4;
    CHECK(g_a.init(w, &why));
    CHECK(one(g_a, 0, 1, {0}));
    CHECK(one(g_a, 1, 1, {0}));
    CHECK(one(g_a, 2, 1, {0}));
    CHECK(one(g_a, 9, 1, {4}));                     // (1,0) window empty; (1,4) has 1 read
    CHECK(one(g_a, 10, 2, {8}));                    // evicts (1,0) though it was read more often
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(1, 0)] == -1);
}

static void test_specmd() {
    const char* why = nullptr;
    Config c = small(Policy::SpecMd, 3);
    CHECK(g_a.init(c, &why));
    // step 0: layer 1 reads 0; layer 3 reads 4. step 1: layer 2 reads 8 (fills); layer 3 reads 12.
    CHECK(one(g_a, 0, 1, {0}));
    CHECK(one(g_a, 0, 3, {4}));
    CHECK(one(g_a, 1, 2, {8}));
    CHECK(one(g_a, 1, 3, {12}));                    // stale first, by layer position: (1,0) goes
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(1, 0)] == -1);
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(3, 4)] >= 0);
    CHECK(one(g_a, 1, 4, {16}));                    // stale (3,4) goes before current-left (2,8)
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(3, 4)] == -1);
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(2, 8)] >= 0);
    CHECK(one(g_a, 2, 1, {20}));                    // all stale now: lowest layer (2,8) goes
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(2, 8)] == -1);
    // current-left before current-right
    CHECK(g_a.init(c, &why));
    CHECK(one(g_a, 0, 1, {0}));
    CHECK(one(g_a, 0, 2, {4}));
    CHECK(one(g_a, 0, 3, {8}));
    CHECK(one(g_a, 0, 4, {12}));                    // all current and left: layer 1 goes
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(1, 0)] == -1);
}

static void test_wreuse() {
    const char* why = nullptr;
    CHECK(g_a.init(small(Policy::WReuse, 1), &why));
    CHECK(one(g_a, 0, 1, {0}, 0x7F));               // seven tokens: score 7
    CHECK(one(g_a, 0, 2, {4}, 0x01));               // one token, score 1 < 7: bypass
    CHECK(g_a.counters(0).bypass == 1 && g_a.counters(0).single_misses == 1);
    CHECK(one(g_a, 0, 3, {8}, 0x03));               // two tokens: always admitted
    CHECK(g_a.counters(0).admitted == 2 && g_a.counters(0).multi_misses == 2);
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(3, 8)] >= 0);
    // a single-token expert that keeps coming back beats a decayed one
    Config c = small(Policy::WReuse, 1);
    c.wreuse_half_life = 1;
    CHECK(g_a.init(c, &why));
    CHECK(one(g_a, 0, 1, {0}, 0x07));               // score 3 at step 0
    for (uint32_t s = 1; s <= 4; ++s) CHECK(one(g_a, s, 2, {4}, 0x01));
    // at step 4 (1,0) has 3 >> 4 = 0; (2,4) has been read 4 times with halving
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(2, 4)] >= 0);
    // saturation never wraps
    RankState& s = g_a.rank[0];
    const int32_t k = AdaptiveCache::key_of(3, 8);
    s.score[k] = 0xFFFFFFF0u;
    s.score_period[k] = 5;
    CHECK(one(g_a, 5, 3, {8}, 0xFF));
    CHECK(s.score[k] == 0xFFFFFFF8u);
    CHECK(one(g_a, 5, 4, {12}, 0xFF));
    s.score[k] = 0xFFFFFFFFu;
    s.score_period[k] = 6;
    CHECK(one(g_a, 6, 3, {8}, 0xFF) && s.score[k] == 0xFFFFFFFFu);
}

static void test_prefetch() {
    const char* why = nullptr;
    // hints: layer 1 predicts layer 2 = {4, 8}; 4 is read at layer 2, 8 is not
    Config c = small(Policy::Pacer, 4);
    c.prefetch = Prefetch::Hint;
    c.gate_warmup = 0;
    c.gate_pct = 0;
    CHECK(g_a.init(c, &why));
    Demand d1[1] = {{0, 1}};
    uint16_t h[3] = {4, 8, 5};                       // 5 lives on rank 1
    LayerResult r;
    CHECK(g_a.process_layer(0, 0, 1, d1, 1, h, 3, &r, &why));
    CHECK(g_a.counters(0).pf_issued == 2 && g_a.counters(0).pf_B == 2 * kRecordB);
    const int s8 = g_a.rank[0].where[AdaptiveCache::key_of(2, 8)];
    CHECK(s8 >= 0 && g_a.rank[0].protect_until[s8] == AdaptiveCache::epoch_of(0, 2));
    Demand d2[2] = {{4, 1}, {12, 1}};
    CHECK(g_a.process_layer(0, 0, 2, d2, 2, nullptr, 0, &r, &why));
    CHECK(r.hits == 1 && r.misses == 1);
    CHECK(g_a.counters(0).pf_useful == 1 && g_a.counters(0).pf_pollution == 1);
    CHECK(g_a.counters(0).pf_predicted == 2 && g_a.counters(0).pf_correct == 1);
    CHECK(g_a.rank[0].where[AdaptiveCache::key_of(2, 8)] >= 0);   // protected through layer 2
    // capacity 1 and a protected slot: a demand miss at layer 2 bypasses instead of evicting it
    Config p = small(Policy::Pacer, 1);
    p.prefetch = Prefetch::Hint;
    p.gate_warmup = 0;
    CHECK(g_a.init(p, &why));
    uint16_t h1[1] = {8};
    Demand none[1] = {{0, 1}};
    CHECK(g_a.process_layer(0, 0, 1, none, 1, h1, 1, &r, &why));   // (1,0) pins the only slot: drop
    CHECK(g_a.counters(0).pf_dropped == 1);
    CHECK(g_a.process_layer(0, 0, 2, none, 1, h1, 1, &r, &why));   // predict layer 3 = {8}: evicts (1,0)
    CHECK(g_a.counters(0).pf_issued == 0 && g_a.counters(0).pf_gated == 1);   // 0 of 1 correct closes the gate
    // gate: hints that are always wrong close the gate after the warm-up
    Config g = small(Policy::Lru, 64);
    g.prefetch = Prefetch::Hint;
    g.gate_warmup = 8;
    g.gate_pct = 70;
    CHECK(g_a.init(g, &why));
    for (uint32_t s = 0; s < 6; ++s) {
        for (int layer = 1; layer <= 4; ++layer) {
            Demand d[1] = {{uint16_t(4 * layer), 1}};
            uint16_t wrong[2] = {uint16_t(400 + 4 * layer + 16 * s), uint16_t(404 + 4 * layer + 16 * s)};
            CHECK(g_a.process_layer(0, s, layer, d, 1, wrong, 2, &r, &why));
        }
    }
    const Counters& n = g_a.counters(0);
    CHECK(n.pf_correct == 0 && n.pf_predicted >= 8);
    CHECK(n.pf_issued == 8 && n.pf_gated == 6 * 3 * 2 - 8);   // open for the first 8 predictions only
    // prev mode: last step's layer + 1 experts, most tokens first, capped
    Config v = small(Policy::Lru, 64);
    v.prefetch = Prefetch::Prev;
    v.prefetch_cap = 2;
    v.gate_warmup = 1000;
    CHECK(g_a.init(v, &why));
    Demand a1[1] = {{0, 1}};
    Demand a2[3] = {{4, 1}, {8, 0x0F}, {12, 0x03}};
    CHECK(g_a.process_layer(0, 0, 1, a1, 1, nullptr, 0, &r, &why));
    CHECK(g_a.process_layer(0, 0, 2, a2, 3, nullptr, 0, &r, &why));
    CHECK(g_a.process_layer(0, 1, 1, a1, 1, nullptr, 0, &r, &why));   // predicts {8, 12}: both resident
    CHECK(g_a.counters(0).pf_already == 2 && g_a.counters(0).pf_issued == 0);
    // finish() settles predictions left at the end
    g_a.finish(0);
    CHECK(g_a.counters(0).pf_predicted == 2 && g_a.counters(0).pf_correct == 0);
}

// A deterministic trace in memory for the determinism and thread checks.
struct MemTrace {
    static constexpr int kSteps = 6;
    static constexpr int kLay = 12;
    Demand d[kSteps][kLay][kMaxDemand];
    int n[kSteps][kLay];
    uint16_t h[kSteps][kLay][kMaxDemand];
    int nh[kSteps][kLay];
};
static MemTrace g_trace;

static void build_trace() {
    uint64_t x = 99;
    for (int s = 0; s < MemTrace::kSteps; ++s)
        for (int l = 0; l < MemTrace::kLay; ++l) {
            uint8_t mask[kMaxExperts] = {};
            for (int j = 0; j < 7; ++j) {
                int got = 0;
                while (got < kTopK) {
                    x = mix64(x);
                    const int e = int((x >> 8) % 160);          // a 160-expert hot range
                    if (mask[e] & (1u << j)) continue;
                    mask[e] = uint8_t(mask[e] | (1u << j));
                    ++got;
                }
            }
            int n = 0;
            for (int e = 0; e < kMaxExperts; ++e)
                if (mask[e]) { g_trace.d[s][l][n].expert = uint16_t(e); g_trace.d[s][l][n].mask = mask[e]; ++n; }
            g_trace.n[s][l] = n;
            int nh = 0;
            for (int i = 0; i < 40; ++i) { x = mix64(x); g_trace.h[s][l][nh++] = uint16_t((x >> 8) % 160); }
            g_trace.nh[s][l] = nh;
        }
}

static void run_rank(AdaptiveCache* a, int r, uint64_t* misses) {
    const char* why = nullptr;
    LayerResult res;
    for (int s = 0; s < MemTrace::kSteps; ++s)
        for (int l = 0; l < MemTrace::kLay; ++l) {
            if (!a->process_layer(r, uint32_t(s), l + 1, g_trace.d[s][l], g_trace.n[s][l],
                                  l + 1 < MemTrace::kLay ? g_trace.h[s][l + 1] : nullptr,
                                  l + 1 < MemTrace::kLay ? g_trace.nh[s][l + 1] : 0, &res, &why)) {
                ++*misses;   // never expected
                return;
            }
            misses[1 + s] += res.misses;
        }
    a->finish(r);
}

static bool same(const Counters& p, const Counters& q) {
    return p.accesses == q.accesses && p.hits == q.hits && p.misses == q.misses && p.admitted == q.admitted &&
           p.bypass == q.bypass && p.evictions == q.evictions && p.thrash == q.thrash && p.pf_issued == q.pf_issued &&
           p.pf_useful == q.pf_useful && p.pf_pollution == q.pf_pollution && p.pf_gated == q.pf_gated &&
           p.pf_dropped == q.pf_dropped && p.pf_already == q.pf_already && p.miss_B == q.miss_B && p.pf_B == q.pf_B &&
           p.digest == q.digest;
}

static void test_threads() {
    build_trace();
    for (int pol = 0; pol < 4; ++pol) {
        Config c;
        c.policy = Policy(pol);
        c.layers = MemTrace::kLay;
        c.prefetch = Prefetch::Hint;
        c.experts = 616;
        for (int r = 0; r < kRanks; ++r) c.slots[r] = 24 + 8 * uint32_t(r);
        const char* why = nullptr;
        CHECK(g_a.init(c, &why));
        CHECK(g_b.init(c, &why));
        static uint64_t seq[kRanks][1 + MemTrace::kSteps];
        static uint64_t par[kRanks][1 + MemTrace::kSteps];
        for (int r = 0; r < kRanks; ++r)
            for (int s = 0; s <= MemTrace::kSteps; ++s) seq[r][s] = par[r][s] = 0;
        for (int r = 0; r < kRanks; ++r) run_rank(&g_a, r, seq[r]);
        std::thread t[kRanks];
        for (int r = 0; r < kRanks; ++r) t[r] = std::thread(run_rank, &g_b, r, par[r]);
        for (int r = 0; r < kRanks; ++r) t[r].join();
        for (int r = 0; r < kRanks; ++r) {
            CHECK(seq[r][0] == 0 && par[r][0] == 0);
            CHECK(same(g_a.counters(r), g_b.counters(r)));
            for (int s = 1; s <= MemTrace::kSteps; ++s) CHECK(seq[r][s] == par[r][s]);
        }
        CHECK(g_a.total_misses.load() == g_b.total_misses.load());
        CHECK(g_a.total_accesses.load() == g_b.total_accesses.load());
        uint64_t sum = 0;
        for (int r = 0; r < kRanks; ++r) sum += g_b.counters(r).misses;
        CHECK(sum == g_b.total_misses.load());
        // the four policies see the same reads
        uint64_t acc = 0;
        for (int r = 0; r < kRanks; ++r) acc += g_b.counters(r).accesses;
        CHECK(acc == g_b.total_accesses.load());
    }
}

int main(int argc, char** argv) {
    if (argc > 1) return replay_main(argc, argv);
    test_constants_and_capacity();
    test_refusals();
    test_gbps_guard();
    test_lru();
    test_dwell_and_thrash();
    test_pacer();
    test_specmd();
    test_wreuse();
    test_prefetch();
    test_threads();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
