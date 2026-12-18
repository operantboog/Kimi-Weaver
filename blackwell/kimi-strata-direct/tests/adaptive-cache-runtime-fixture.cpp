// Host fixture for csrc/k31_adaptive_cache_runtime.hpp. Never touches a GPU.
//
//   adaptive-cache-runtime-fixture                       self checks; last line "N checks, M failed"
//   adaptive-cache-runtime-fixture --replay TRACE [opts] canonical replay line; with the #180 options
//                                                        and --protect-demand 0 on the pool geometry,
//                                                        the same bytes as #180's adaptive-cache-fixture
//   adaptive-cache-runtime-fixture --bench TRACE [opts]  host time of the runtime calls, per layer
//   options: the options of #180's fixture (--policy --slots --free-mib --prefetch --cap --gate --warmup
//            --protect --min-dwell --window --half-life --min-tokens --experts --layers --owner --events)
//            and --plan TEXT (a k31hso1 plan: per-layer ranges instead of the pool), --protect-demand 0|1
//            (default 1), --env (take policy and prefetch from K31_STRATA_ADAPTIVE_*; off: the
//            inherited-LRU stand-in), --extra (a second line: fall-backs and degraded ranks),
//            --reps N (bench repetitions)
#include "k31_adaptive_cache_runtime.hpp"

#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <new>
#include <thread>

namespace acr = k31_adaptive_cache_runtime;
namespace aci = k31_adaptive_cache;
namespace hso = k31_hetero_slot_override;
using acr::Demand;
using acr::Event;
using acr::Outcome;
using acr::Owner;
using acr::Policy;
using acr::Prefetch;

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

// Heap counter: the runtime's calls must not allocate.
static std::atomic<long> g_allocs{0};
void* operator new(std::size_t n) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

// Static storage: both engines are too large for a stack.
static acr::Runtime g_rt;
static acr::Runtime g_rt2;
static aci::AdaptiveCache g_ref;

static const char* kOutcome[] = {"hit", "pf_hit", "admit", "bypass", "pf_issue", "pf_already", "pf_drop", "pf_gated"};
static const char* kPlanReclaim =
    "k31hso1:layers=92:bands=30,31,31:slots=444,438,444/457,446,457/429,422,411/280,241,200:reserve_mib=1460,1496,2688,4739:fnv=2f9c774bdb6f596f";

// ---------------------------------------------------------------------------------------------
// Replay (the same reader and output as #180's adaptive-cache-fixture).
struct Replay {
    uint32_t steps = 0;
    bool have_step = false;
    uint32_t step = 0;
    uint64_t step_miss[acr::kRanks] = {0, 0, 0, 0};
    uint64_t slowest = 0;
    uint64_t rank_miss[acr::kRanks] = {0, 0, 0, 0};
};

static void print_event(void*, const Event& e) {
    std::printf("E %u %d %d %d %s %d %d\n", e.step, e.layer, e.rank, e.expert, kOutcome[int(e.outcome)], e.slot, e.victim_key);
}

static void close_step(Replay* rp) {
    if (!rp->have_step) return;
    uint64_t worst = 0;
    for (int r = 0; r < acr::kRanks; ++r) {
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
        if (n == acr::kRanks) return false;
        char* end = nullptr;
        const double v = std::strtod(tok, &end);
        if (end == tok || *end != '\0' || !(v == v) || v < 0 || v > 1.0e9) return false;
        out[n++] = v;
    }
    if (n == 1) for (int r = 1; r < acr::kRanks; ++r) out[r] = out[0];
    return n == 1 || n == acr::kRanks;
}

// A parsed trace kept in memory for --bench.
struct Line {
    uint32_t step;
    int layer;
    int n;
    int n_hint;
    Demand d[acr::kMaxDemand];
    uint16_t hint[acr::kMaxDemand];
};
static Line g_lines[1 << 12];
static int g_n_lines = 0;

static int replay_main(int argc, char** argv) {
    const char* path = nullptr;
    const char* plan_text = nullptr;
    bool events = false, extra = false, bench = false, use_env = false;
    long reps = 20;
    aci::Config c180;                                   // #180's options, for the pool capacity
    acr::Config c;
    c.policy = Policy::Lru;                             // #180's fixture defaults
    c.protect_prefetch = false;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        long n = 0;
        double four[acr::kRanks];
        auto bad = [&](const char* what) { std::fprintf(stderr, "refused: %s\n", what); return 2; };
        if ((!std::strcmp(a, "--replay") || !std::strcmp(a, "--bench")) && v) { bench = a[2] == 'b'; path = v; ++i; }
        else if (!std::strcmp(a, "--events")) events = true;
        else if (!std::strcmp(a, "--extra")) extra = true;
        else if (!std::strcmp(a, "--env")) use_env = true;
        else if (!std::strcmp(a, "--protect")) c.protect_prefetch = true;
        else if (!std::strcmp(a, "--plan") && v) { plan_text = v; ++i; }
        else if (!std::strcmp(a, "--protect-demand") && v) {
            ++i;
            if (!parse_u(v, 0, 1, &n)) return bad("--protect-demand");
            c.protect_demand = n == 1;
        } else if (!std::strcmp(a, "--reps") && v) {
            ++i;
            if (!parse_u(v, 1, 100000, &reps)) return bad("--reps");
        } else if (!std::strcmp(a, "--policy") && v) {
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
            for (int r = 0; r < acr::kRanks; ++r) { if (four[r] != double(uint32_t(four[r]))) return bad("--slots"); c180.slots[r] = uint32_t(four[r]); }
        } else if (!std::strcmp(a, "--free-mib") && v) {
            ++i;
            if (!split4(v, four)) return bad("--free-mib");
            for (int r = 0; r < acr::kRanks; ++r) c180.vram_free_B[r] = int64_t(four[r] * double(1 << 20));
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
            else c180.layers = int(n);
        } else return bad(a);
    }
    const char* why = nullptr;
    if (!path) { std::fprintf(stderr, "refused: no trace\n"); return 2; }
    const char* mode = "adaptive";
    if (use_env) {
        const acr::Switches sw = acr::from_env();
        if (sw.status == acr::Status::kRefused) { std::fprintf(stderr, "refused: %s\n", sw.why); return 2; }
        if (sw.status == acr::Status::kOn) {
            c.policy = sw.policy;
            c.prefetch = sw.prefetch ? Prefetch::Prev : Prefetch::Off;
            c.protect_prefetch = true;
        } else {                                        // the inherited-LRU stand-in
            mode = "inherited";
            c.policy = Policy::Lru;
            c.prefetch = Prefetch::Off;
        }
    }
    acr::Geometry geo;
    if (plan_text) {
        hso::Plan plan;
        const hso::Parsed p = hso::parse(plan_text, acr::kRanks, c180.layers, plan);
        if (p.status != hso::Status::kOk) { std::fprintf(stderr, "refused: plan %s\n", p.why); return 2; }
        if (!acr::from_plan(plan, &geo, &why)) { std::fprintf(stderr, "refused: %s\n", why); return 2; }
    } else {
        c180.experts = c.experts;
        if (!aci::valid_config(c180, &why)) { std::fprintf(stderr, "refused: %s\n", why); return 2; }
        const aci::Capacity cap = aci::capacity(c180);
        if (!acr::make_pool(cap.slots, c180.layers, &geo, &why)) { std::fprintf(stderr, "refused: %s\n", why); return 2; }
    }
    if (!g_rt.init(c, geo, &why)) { std::fprintf(stderr, "refused: %s\n", why); return 2; }
    if (events) g_rt.set_sink(print_event, nullptr);
    FILE* f = std::fopen(path, "r");
    if (!f) { std::fprintf(stderr, "refused: cannot open the trace\n"); return 2; }
    static char line[1 << 16];
    static uint16_t hint[acr::kMaxDemand];
    int n_hint = 0;
    long hint_step = -1, hint_layer = -1;
    Demand dem[acr::kMaxDemand];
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
            if (!s1 || !s2 || !parse_u(s1, 0, acr::kMaxStep - 1, &hint_step) || !parse_u(s2, 0, 1000, &hint_layer)) { std::fprintf(stderr, "refused: line %ld: a P line needs a step and a layer\n", lineno); rc = 2; break; }
            n_hint = 0;
            for (char* e = strtok_r(nullptr, " \t\r\n", &save); e; e = strtok_r(nullptr, " \t\r\n", &save)) {
                long x = 0;
                if (n_hint == acr::kMaxDemand || !parse_u(e, 0, acr::kMaxExperts - 1, &x)) { std::fprintf(stderr, "refused: line %ld: bad hint\n", lineno); rc = 2; break; }
                hint[n_hint++] = uint16_t(x);
            }
            if (rc) break;
            continue;
        }
        if (std::strcmp(tok, "T")) { std::fprintf(stderr, "refused: line %ld: unknown record\n", lineno); rc = 2; break; }
        const char* s1 = strtok_r(nullptr, " \t\r\n", &save);
        const char* s2 = strtok_r(nullptr, " \t\r\n", &save);
        const char* s3 = strtok_r(nullptr, " \t\r\n", &save);
        if (!s1 || !s2 || !s3 || !parse_u(s1, 0, acr::kMaxStep - 1, &step) || !parse_u(s2, 0, 1000, &layer) || !parse_u(s3, 1, acr::kMaxWidth, &width)) {
            std::fprintf(stderr, "refused: line %ld: a T line needs a step, a layer and a width\n", lineno); rc = 2; break;
        }
        int n = 0;
        for (char* e = strtok_r(nullptr, " \t\r\n", &save); e; e = strtok_r(nullptr, " \t\r\n", &save)) {
            char* colon = std::strchr(e, ':');
            long ex = 0, mask = 1;
            if (colon) { *colon = '\0'; if (!parse_u(colon + 1, 0, 255, &mask)) { rc = 2; break; } }
            if (n == acr::kMaxDemand || !parse_u(e, 0, 1000000, &ex) || (mask >> width)) { rc = 2; break; }
            dem[n].expert = uint16_t(ex > 65535 ? 65535 : ex);
            dem[n].mask = uint8_t(mask);
            ++n;
        }
        if (rc) { std::fprintf(stderr, "refused: line %ld: bad demand\n", lineno); break; }
        const bool use_hint = hint_step == step && hint_layer == layer + 1;
        if (bench) {
            if (g_n_lines == int(sizeof g_lines / sizeof g_lines[0])) { std::fprintf(stderr, "refused: the bench trace has more than 4096 lines\n"); rc = 2; break; }
            Line& L = g_lines[g_n_lines++];
            L.step = uint32_t(step); L.layer = int(layer); L.n = n; L.n_hint = use_hint ? n_hint : 0;
            for (int i = 0; i < n; ++i) L.d[i] = dem[i];
            for (int i = 0; i < L.n_hint; ++i) L.hint[i] = hint[i];
            hint_step = hint_layer = -1;
            n_hint = 0;
            continue;
        }
        if (!rp.have_step || uint32_t(step) != rp.step) {
            close_step(&rp);
            rp.have_step = true;
            rp.step = uint32_t(step);
            ++rp.steps;
        }
        for (int r = 0; r < acr::kRanks; ++r) {
            aci::LayerResult res;
            if (!g_rt.process_layer(r, uint32_t(step), int(layer), dem, n, use_hint ? hint : nullptr, use_hint ? n_hint : 0, &res, &why)) {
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
    if (bench) {
        // Host time of the runtime calls alone: every line, every rank, `reps` times from a fresh init.
        double best = 1e300, total = 0;
        long allocs = 0;
        for (long k = 0; k < reps; ++k) {
            if (!g_rt.init(c, geo, &why)) { std::fprintf(stderr, "refused: %s\n", why); return 2; }
            const long a0 = g_allocs.load();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < g_n_lines; ++i) {
                const Line& L = g_lines[i];
                for (int r = 0; r < acr::kRanks; ++r)
                    if (!g_rt.process_layer(r, L.step, L.layer, L.d, L.n, L.n_hint ? L.hint : nullptr, L.n_hint, nullptr, &why)) {
                        std::fprintf(stderr, "refused: %s\n", why); return 2;
                    }
            }
            const auto t1 = std::chrono::steady_clock::now();
            allocs += g_allocs.load() - a0;
            const double ns = double(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) / double(g_n_lines);
            total += ns;
            if (ns < best) best = ns;
        }
        std::printf("{\"policy\":\"%s\",\"prefetch\":\"%s\",\"geometry\":\"%s\",\"layers_timed\":%d,\"reps\":%ld,"
                    "\"ns_per_layer_best\":%.0f,\"ns_per_layer_mean\":%.0f,\"allocations\":%ld}\n",
                    aci::policy_name(c.policy), aci::prefetch_name(c.prefetch), plan_text ? "plan" : "pool", g_n_lines, reps,
                    best, total / double(reps), allocs);
        return 0;
    }
    close_step(&rp);
    for (int r = 0; r < acr::kRanks; ++r) g_rt.finish(r);
    aci::Counters t;
    t.digest = 0;
#define K31_SUM(f) for (int r = 0; r < acr::kRanks; ++r) t.f += g_rt.counters(r).f;
    K31_SUM(accesses) K31_SUM(hits) K31_SUM(misses) K31_SUM(admitted) K31_SUM(bypass) K31_SUM(evictions) K31_SUM(thrash)
    K31_SUM(single_misses) K31_SUM(multi_misses) K31_SUM(pf_issued) K31_SUM(pf_useful) K31_SUM(pf_pollution) K31_SUM(pf_dropped)
    K31_SUM(pf_gated) K31_SUM(pf_already) K31_SUM(pf_predicted) K31_SUM(pf_correct) K31_SUM(miss_B) K31_SUM(pf_B)
#undef K31_SUM
    std::printf("{\"policy\":\"%s\",\"prefetch\":\"%s\",\"experts\":%d,\"layers\":%d,\"capacity\":[%u,%u,%u,%u],\"steps\":%u,"
                "\"slowest_rank_misses\":%" PRIu64 ",\"rank_misses\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],",
                aci::policy_name(g_rt.cfg.policy), aci::prefetch_name(g_rt.cfg.prefetch), g_rt.cfg.experts, g_rt.geo.layers,
                g_rt.geo.arena[0], g_rt.geo.arena[1], g_rt.geo.arena[2], g_rt.geo.arena[3], rp.steps, rp.slowest,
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
                g_rt.counters(0).digest, g_rt.counters(1).digest, g_rt.counters(2).digest, g_rt.counters(3).digest);
    if (extra) {
        uint64_t fb = 0;
        for (int r = 0; r < acr::kRanks; ++r) fb += g_rt.fallbacks(r);
        std::printf("{\"mode\":\"%s\",\"geometry\":\"%s\",\"protect_demand\":%d,\"fallbacks\":%" PRIu64 ",\"degraded\":[%d,%d,%d,%d]}\n",
                    mode, plan_text ? "plan" : "pool", int(c.protect_demand), fb,
                    int(g_rt.degraded(0)), int(g_rt.degraded(1)), int(g_rt.degraded(2)), int(g_rt.degraded(3)));
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Synthetic traces for the self checks.
struct Gen {
    uint64_t s;
    uint32_t next() { s = aci::mix64(s); return uint32_t(s >> 32); }
};

constexpr int kSteps = 14;
constexpr int kSmallLayers = 8;
struct SynLayer {
    int n;
    Demand d[acr::kMaxDemand];
};
static SynLayer g_syn[kSteps][kSmallLayers + 1];

// Demand of `per_layer` distinct experts out of `experts`, skewed towards low ids, width 5.
static void make_trace(uint64_t seed, int experts, int per_layer) {
    Gen g{seed};
    for (int st = 0; st < kSteps; ++st)
        for (int l = 1; l <= kSmallLayers; ++l) {
            bool used[acr::kMaxExperts] = {};
            int got = 0;
            while (got < per_layer) {
                const uint32_t a = g.next() % uint32_t(experts), b = g.next() % uint32_t(experts);
                const uint32_t e = a < b ? a : b;
                if (!used[e]) { used[e] = true; ++got; }
            }
            SynLayer& L = g_syn[st][l];
            L.n = 0;
            for (int e = 0; e < experts; ++e)
                if (used[e]) {
                    L.d[L.n].expert = uint16_t(e);
                    uint8_t m = uint8_t(g.next() & 31u);
                    L.d[L.n].mask = m ? m : 1;
                    ++L.n;
                }
        }
}

// Events of one run, kept for comparison.
struct EvLog {
    int n = 0;
    bool overflow = false;
    Event e[1 << 15];
};
static EvLog g_log_a, g_log_b;
static void log_event(void* ctx, const Event& e) {
    EvLog* L = static_cast<EvLog*>(ctx);
    if (L->n == int(sizeof L->e / sizeof L->e[0])) { L->overflow = true; return; }
    L->e[L->n++] = e;
}
static bool same_events(const EvLog& a, const EvLog& b) {
    if (a.overflow || b.overflow || a.n != b.n) return false;
    for (int i = 0; i < a.n; ++i) {
        const Event& x = a.e[i];
        const Event& y = b.e[i];
        if (x.step != y.step || x.layer != y.layer || x.rank != y.rank || x.expert != y.expert || x.outcome != y.outcome ||
            x.slot != y.slot || x.victim_key != y.victim_key)
            return false;
    }
    return true;
}

static bool same_counters(const aci::Counters& a, const aci::Counters& b) {
    return a.accesses == b.accesses && a.hits == b.hits && a.misses == b.misses && a.admitted == b.admitted && a.bypass == b.bypass &&
           a.evictions == b.evictions && a.thrash == b.thrash && a.single_misses == b.single_misses && a.multi_misses == b.multi_misses &&
           a.pf_issued == b.pf_issued && a.pf_useful == b.pf_useful && a.pf_pollution == b.pf_pollution && a.pf_dropped == b.pf_dropped &&
           a.pf_gated == b.pf_gated && a.pf_already == b.pf_already && a.pf_predicted == b.pf_predicted && a.pf_correct == b.pf_correct &&
           a.miss_B == b.miss_B && a.pf_B == b.pf_B && a.digest == b.digest;
}

// The next layer's demand as a hint (layer + 1 of the same step), the first `k` experts.
static int hint_for(int st, int l, int k, uint16_t* out) {
    if (l >= kSmallLayers) return 0;
    const SynLayer& N = g_syn[st][l + 1];
    int n = 0;
    for (int i = 0; i < N.n && n < k; ++i) out[n++] = N.d[i].expert;
    return n;
}

// Runs #180 and the runtime (pool, protect_demand off) on the synthetic trace; true when every
// rank's counters, digest and event stream agree.
static int g_parity_runs = 0;
static bool parity_run(Policy pol, Prefetch pf, bool protect, uint32_t dwell, uint32_t slots, Owner owner) {
    aci::Config a;
    a.policy = pol; a.prefetch = pf; a.protect_prefetch = protect; a.min_dwell = dwell; a.owner = owner;
    a.experts = 64; a.layers = kSmallLayers; a.gate_warmup = 8; a.gate_pct = 40; a.prefetch_cap = 6;
    for (int r = 0; r < acr::kRanks; ++r) a.slots[r] = slots + uint32_t(r);
    const char* why = nullptr;
    if (!g_ref.init(a, &why)) return false;
    acr::Config c;
    c.policy = pol; c.prefetch = pf; c.protect_prefetch = protect; c.min_dwell = dwell; c.owner = owner;
    c.experts = 64; c.gate_warmup = 8; c.gate_pct = 40; c.prefetch_cap = 6; c.protect_demand = false;
    acr::Geometry geo;
    if (!acr::make_pool(g_ref.capv.slots, kSmallLayers, &geo, &why) || !g_rt.init(c, geo, &why)) return false;
    g_log_a.n = g_log_b.n = 0;
    g_log_a.overflow = g_log_b.overflow = false;
    g_rt.set_sink(log_event, &g_log_b);
    uint16_t hint[acr::kMaxDemand];
    for (int st = 0; st < kSteps; ++st)
        for (int l = 1; l <= kSmallLayers; ++l) {
            const int nh = hint_for(st, l, 20, hint);
            for (int r = 0; r < acr::kRanks; ++r) {
                aci::LayerResult x, y;
                if (!g_ref.process_layer(r, uint32_t(st), l, g_syn[st][l].d, g_syn[st][l].n, hint, nh, &x, &why, log_event, &g_log_a)) return false;
                if (!g_rt.process_layer(r, uint32_t(st), l, g_syn[st][l].d, g_syn[st][l].n, hint, nh, &y, &why)) return false;
                if (x.hits != y.hits || x.misses != y.misses) return false;
            }
        }
    for (int r = 0; r < acr::kRanks; ++r) { g_ref.finish(r); g_rt.finish(r); }
    g_rt.set_sink(nullptr, nullptr);
    for (int r = 0; r < acr::kRanks; ++r)
        if (!same_counters(g_ref.counters(r), g_rt.counters(r))) return false;
    ++g_parity_runs;
    return same_events(g_log_a, g_log_b) && g_log_a.n > 0;
}

// A small ranged geometry: layer l of rank r gets `w + (l + r) % 3` slots, packed from 0.
static void small_ranges(int w, acr::Geometry* geo) {
    static int beg[acr::kRanks][kSmallLayers + 1], end[acr::kRanks][kSmallLayers + 1];
    const int* bp[acr::kRanks];
    const int* ep[acr::kRanks];
    uint32_t arena[acr::kRanks];
    for (int r = 0; r < acr::kRanks; ++r) {
        int at = 0;
        for (int l = 1; l <= kSmallLayers; ++l) { beg[r][l] = at; at += w + (l + r) % 3; end[r][l] = at; }
        arena[r] = uint32_t(at);
        bp[r] = beg[r]; ep[r] = end[r];
    }
    const char* why = nullptr;
    const bool ok = acr::make_ranges(bp, ep, kSmallLayers, arena, geo, &why);
    CHECK(ok);
}

// Event checks for the ranged runs.
static const acr::Runtime* g_watch = nullptr;
static const SynLayer* g_cur = nullptr;
static long g_range_violations = 0, g_demand_violations = 0, g_watched = 0;
static void watch_event(void*, const Event& e) {
    ++g_watched;
    const acr::Runtime& rt = *g_watch;
    if (e.outcome == Outcome::Admit || e.outcome == Outcome::PrefetchIssue) {
        const int target = e.outcome == Outcome::Admit ? e.layer : e.layer + 1;
        if (e.slot < rt.range_beg(e.rank, target) || e.slot >= rt.range_end(e.rank, target)) ++g_range_violations;
        if (e.victim_key >= 0 && e.outcome == Outcome::Admit && acr::Runtime::layer_of_key(e.victim_key) == e.layer) {
            const int ve = e.victim_key % acr::kMaxExperts;
            for (int i = 0; i < g_cur->n; ++i)
                if (g_cur->d[i].expert == ve) ++g_demand_violations;
        }
    }
}

static bool run_watched(acr::Runtime& rt, const acr::Config& c, const acr::Geometry& geo) {
    const char* why = nullptr;
    if (!rt.init(c, geo, &why)) return false;
    g_watch = &rt;
    rt.set_sink(watch_event, nullptr);
    uint16_t hint[acr::kMaxDemand];
    for (int st = 0; st < kSteps; ++st)
        for (int l = 1; l <= kSmallLayers; ++l) {
            g_cur = &g_syn[st][l];
            const int nh = hint_for(st, l, 20, hint);
            for (int r = 0; r < acr::kRanks; ++r)
                if (!rt.process_layer(r, uint32_t(st), l, g_cur->d, g_cur->n, hint, nh, nullptr, &why)) return false;
        }
    rt.set_sink(nullptr, nullptr);
    return true;
}

// Every resident record sits in its own layer's range on its own rank, and where[] agrees.
static bool mirror_consistent(const acr::Runtime& rt) {
    for (int r = 0; r < acr::kRanks; ++r)
        for (uint32_t i = 0; i < rt.geo.arena[r]; ++i) {
            const int32_t k = rt.rank[r].key[i];
            if (k < 0) continue;
            const int l = acr::Runtime::layer_of_key(k);
            if (int(i) < rt.range_beg(r, l) || int(i) >= rt.range_end(r, l)) return false;
            if (rt.where[k] != int16_t((r << 12) | int(i))) return false;
        }
    for (uint32_t k = 0; k < acr::kKeys; ++k) {
        const int w = rt.where[k];
        if (w >= 0 && rt.rank[w >> 12].key[w & 0xFFF] != int32_t(k)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
static void check_switches() {
    struct Row { const char* c; const char* p; const char* pol; acr::Status st; bool cache, prefetch; Policy policy; };
    const Row rows[] = {
        {nullptr, nullptr, nullptr, acr::Status::kOff, false, false, Policy::WReuse},
        {"0", nullptr, nullptr, acr::Status::kOff, false, false, Policy::WReuse},
        {"0", "0", "lru", acr::Status::kOff, false, false, Policy::Lru},
        {"1", nullptr, nullptr, acr::Status::kOn, true, false, Policy::WReuse},
        {"1", "0", nullptr, acr::Status::kOn, true, false, Policy::WReuse},
        {"1", "1", nullptr, acr::Status::kOn, true, true, Policy::WReuse},
        {"1", "1", "lru", acr::Status::kOn, true, true, Policy::Lru},
        {"1", "1", "pacer", acr::Status::kOn, true, true, Policy::Pacer},
        {"1", nullptr, "specmd", acr::Status::kOn, true, false, Policy::SpecMd},
        {"1", nullptr, "wreuse", acr::Status::kOn, true, false, Policy::WReuse},
    };
    for (const Row& r : rows) {
        const acr::Switches s = acr::parse_switches(r.c, r.p, r.pol);
        CHECK(s.status == r.st);
        CHECK(s.cache == r.cache);
        CHECK(s.prefetch == r.prefetch);
        CHECK(s.policy == r.policy);
        const acr::Config c = acr::config_for(s);
        CHECK(c.policy == r.policy);
        CHECK(c.prefetch == (r.prefetch ? Prefetch::Prev : Prefetch::Off));
        CHECK(c.protect_demand && c.protect_prefetch);
    }
    const char* bad[] = {"", " ", "2", "01", "00", "1 ", " 1", "true", "on", "off", "yes", "-0", "+1", "0x1", "1\n", "\xd9\xa1"};
    for (const char* b : bad) {
        CHECK(acr::parse_switches(b, nullptr, nullptr).status == acr::Status::kRefused);
        CHECK(acr::parse_switches("1", b, nullptr).status == acr::Status::kRefused);
        CHECK(acr::parse_switches("0", b, nullptr).status == acr::Status::kRefused);
    }
    const char* bad_policy[] = {"", "LRU", "lru ", "belady", "w", "wreuse\n"};
    for (const char* b : bad_policy) {
        CHECK(acr::parse_switches("1", nullptr, b).status == acr::Status::kRefused);
        CHECK(acr::parse_switches(nullptr, nullptr, b).status == acr::Status::kRefused);
    }
    // prefetch without the cache is refused, never silently dropped
    CHECK(acr::parse_switches(nullptr, "1", nullptr).status == acr::Status::kRefused);
    CHECK(acr::parse_switches("0", "1", nullptr).status == acr::Status::kRefused);
    // the reasons name the variable
    CHECK(std::strstr(acr::parse_switches("2", nullptr, nullptr).why, acr::kEnvCache) != nullptr);
    CHECK(std::strstr(acr::parse_switches("1", "2", nullptr).why, acr::kEnvPrefetch) != nullptr);
    CHECK(std::strstr(acr::parse_switches("1", nullptr, "x").why, acr::kEnvPolicy) != nullptr);
}

static void check_geometry() {
    const char* why = nullptr;
    acr::Geometry g;
    const uint32_t ok4[4] = {10, 20, 30, 4096};
    CHECK(acr::make_pool(ok4, 92, &g, &why) && g.pooled && g.end[3][92] == 4096 && g.beg[0][1] == 0);
    const uint32_t big[4] = {10, 20, 30, 4097};
    CHECK(!acr::make_pool(big, 92, &g, &why));
    CHECK(!acr::make_pool(ok4, 0, &g, &why) && !acr::make_pool(ok4, 93, &g, &why));

    static int beg[4][93], end[4][93];
    const int* bp[4] = {beg[0], beg[1], beg[2], beg[3]};
    const int* ep[4] = {end[0], end[1], end[2], end[3]};
    uint32_t arena[4] = {200, 200, 200, 200};
    for (int r = 0; r < 4; ++r)
        for (int l = 1; l <= 92; ++l) { beg[r][l] = 2 * (l - 1); end[r][l] = 2 * l; }   // descending would work too
    CHECK(acr::make_ranges(bp, ep, 92, arena, &g, &why) && !g.pooled);
    end[2][5] = 11;                                                                    // overlaps layer 6
    CHECK(!acr::make_ranges(bp, ep, 92, arena, &g, &why) && g.layers == 0);
    end[2][5] = 10; beg[2][5] = 11;                                                    // begins after it ends
    CHECK(!acr::make_ranges(bp, ep, 92, arena, &g, &why));
    beg[2][5] = 8;
    arena[1] = 183;                                                                    // layer 92 ends at 184
    CHECK(!acr::make_ranges(bp, ep, 92, arena, &g, &why));
    arena[1] = 4097;
    CHECK(!acr::make_ranges(bp, ep, 92, arena, &g, &why));
    arena[1] = 200;
    beg[3][7] = -1;
    CHECK(!acr::make_ranges(bp, ep, 92, arena, &g, &why));
    beg[3][7] = 12;
    beg[1][9] = end[1][9] = 150;                                                       // an empty range may sit anywhere
    CHECK(acr::make_ranges(bp, ep, 92, arena, &g, &why));
    const int* null_tab[4] = {beg[0], nullptr, beg[2], beg[3]};
    CHECK(!acr::make_ranges(null_tab, ep, 92, arena, &g, &why));

    // #187's certified reclaimed plan: layer_slots() spread, contiguous, totals 1,326/1,360/1,262/721
    hso::Plan plan;
    CHECK(hso::parse(kPlanReclaim, 4, 92, plan).status == hso::Status::kOk);
    CHECK(acr::from_plan(plan, &g, &why));
    const uint32_t totals[4] = {1326, 1360, 1262, 721};
    for (int r = 0; r < 4; ++r) {
        CHECK(g.arena[r] == totals[r]);
        int at = 0;
        bool good = true;
        for (int l = 1; l <= 92; ++l) {
            good = good && g.beg[r][l] == at && g.end[r][l] - g.beg[r][l] == hso::layer_slots(plan, r, l);
            at = g.end[r][l];
        }
        CHECK(good && at == int(totals[r]));
    }
    // the same ranges through make_ranges give the same geometry
    static int pb[4][93], pe[4][93];
    const int* pbp[4] = {pb[0], pb[1], pb[2], pb[3]};
    const int* pep[4] = {pe[0], pe[1], pe[2], pe[3]};
    for (int r = 0; r < 4; ++r) for (int l = 1; l <= 92; ++l) { pb[r][l] = g.beg[r][l]; pe[r][l] = g.end[r][l]; }
    acr::Geometry g2;
    CHECK(acr::make_ranges(pbp, pep, 92, g.arena, &g2, &why) && std::memcmp(g.beg, g2.beg, sizeof g.beg) == 0 &&
          std::memcmp(g.end, g2.end, sizeof g.end) == 0);
    hso::Plan off;
    CHECK(!acr::from_plan(off, &g, &why));
    hso::Plan three;
    const char* t3 = "k31hso1:layers=92:bands=92:slots=10/10/10:reserve_mib=512,512,512:fnv=";
    char text[200];
    std::snprintf(text, sizeof text, "%s%016" PRIx64, t3, hso::fnv1a64(t3, std::strlen(t3) - 5));
    CHECK(hso::parse(text, 3, 92, three).status == hso::Status::kOk && !acr::from_plan(three, &g, &why));

    // an invalid geometry is refused by init and leaves the runtime off
    acr::Geometry bad = g2;
    bad.end[0][3] = uint16_t(bad.end[0][3] + 1);
    acr::Config c;
    CHECK(!g_rt.init(c, bad, &why) && !g_rt.on());
    acr::Geometry none;
    CHECK(!g_rt.init(c, none, &why) && !g_rt.on());
}

static void check_config() {
    const char* why = nullptr;
    acr::Geometry geo;
    const uint32_t s[4] = {16, 16, 16, 16};
    CHECK(acr::make_pool(s, 8, &geo, &why));
    acr::Config base;
    CHECK(acr::valid_config(base, &why) && g_rt.init(base, geo, &why) && g_rt.on());
    for (int k = 0; k < 14; ++k) {
        acr::Config c = base;
        switch (k) {
        case 0: c.policy = Policy(4); break;
        case 1: c.prefetch = Prefetch(3); break;
        case 2: c.owner = Owner(2); break;
        case 3: c.experts = 15; break;
        case 4: c.experts = 897; break;
        case 5: c.record_B = 0; break;
        case 6: c.prefetch_cap = 65; break;
        case 7: c.gate_pct = 101; break;
        case 8: c.gate_warmup = 1000001; break;
        case 9: c.min_dwell = 1000001; break;
        case 10: c.pacer_window = 0; break;
        case 11: c.wreuse_half_life = 65; break;
        case 12: c.wreuse_min_tokens = 9; break;
        case 13: c.prefetch_cap = 0; break;
        }
        CHECK(!acr::valid_config(c, &why));
        CHECK(!g_rt.init(c, geo, &why) && !g_rt.on());
    }
    // Pacer always protects its prefetch slots, as in #180
    acr::Config p = base;
    p.policy = Policy::Pacer;
    p.protect_prefetch = false;
    CHECK(g_rt.init(p, geo, &why) && g_rt.cfg.protect_prefetch);
}

static void check_parity() {
    const Policy pols[] = {Policy::Lru, Policy::Pacer, Policy::SpecMd, Policy::WReuse};
    const Prefetch pfs[] = {Prefetch::Off, Prefetch::Prev, Prefetch::Hint};
    for (uint64_t seed = 1; seed <= 2; ++seed) {
        make_trace(seed * 7919, 64, 26);
        for (Policy pol : pols)
            for (Prefetch pf : pfs)
                for (int protect = 0; protect < 2; ++protect)
                    for (uint32_t dwell : {0u, 5u}) {
                        CHECK(parity_run(pol, pf, protect != 0, dwell, 9 + uint32_t(seed), seed == 1 ? Owner::Hash : Owner::Modulo));
                    }
    }
}

// The engine's order: begin every rank, then each read in demand order (victim() asked on every
// rank before miss() on the owner), then end every rank. Must equal the composite.
static void check_two_phase() {
    const Policy pols[] = {Policy::Lru, Policy::Pacer, Policy::SpecMd, Policy::WReuse};
    make_trace(4242, 64, 26);
    acr::Geometry geo;
    small_ranges(3, &geo);
    for (Policy pol : pols)
        for (int pf = 0; pf < 2; ++pf) {
            acr::Config c;
            c.policy = pol; c.prefetch = pf ? Prefetch::Prev : Prefetch::Off; c.experts = 64; c.gate_warmup = 8; c.gate_pct = 40;
            const char* why = nullptr;
            CHECK(g_rt.init(c, geo, &why) && g_rt2.init(c, geo, &why));
            bool ok = true;
            acr::Copy copies[acr::kMaxPrefetch];
            for (int st = 0; st < kSteps && ok; ++st)
                for (int l = 1; l <= kSmallLayers && ok; ++l) {
                    const SynLayer& L = g_syn[st][l];
                    for (int r = 0; r < acr::kRanks; ++r) ok = ok && g_rt.process_layer(r, uint32_t(st), l, L.d, L.n, nullptr, 0, nullptr, &why);
                    for (int r = 0; r < acr::kRanks; ++r) {
                        for (int i = 0; i < g_rt2.rank[r].pend_n; ++i)
                            if (g_rt2.rank[r].pend_slot[i] >= 0) g_rt2.copy_done(r, g_rt2.rank[r].pend_slot[i]);
                        ok = ok && g_rt2.begin_layer(r, uint32_t(st), l, L.d, L.n, &why);
                    }
                    for (int i = 0; i < L.n && ok; ++i) {
                        const int e = L.d[i].expert;
                        const int tok = aci::popcount64(L.d[i].mask);
                        const int own = acr::owner_of(c.owner, l, e);
                        if (g_rt2.where[acr::Runtime::key_of(l, e)] >= 0) { ok = g_rt2.hit(own, l, e, tok) >= 0; continue; }
                        int v[acr::kRanks];
                        for (int r = 0; r < acr::kRanks; ++r) v[r] = g_rt2.victim(r, l, e, tok);   // look only
                        for (int r = 0; r < acr::kRanks; ++r) ok = ok && v[r] != acr::kInherit;
                        ok = ok && g_rt2.miss(own, l, e, tok, v[own]);
                    }
                    for (int r = 0; r < acr::kRanks && ok; ++r) {
                        const int nc = g_rt2.end_layer(r, nullptr, 0, copies, acr::kMaxPrefetch);
                        ok = nc >= 0;
                        for (int j = 0; j < nc; ++j)
                            ok = ok && copies[j].layer == l + 1 && copies[j].slot >= g_rt2.range_beg(r, l + 1) &&
                                 copies[j].slot < g_rt2.range_end(r, l + 1) && g_rt2.rank[r].inflight[copies[j].slot];
                    }
                }
            CHECK(ok);
            for (int r = 0; r < acr::kRanks; ++r) CHECK(same_counters(g_rt.counters(r), g_rt2.counters(r)));
            CHECK(mirror_consistent(g_rt) && mirror_consistent(g_rt2));
        }
}

static void check_ranges_and_protection() {
    const Policy pols[] = {Policy::Lru, Policy::Pacer, Policy::SpecMd, Policy::WReuse};
    make_trace(99, 64, 30);
    acr::Geometry ranged, pool;
    small_ranges(2, &ranged);
    const uint32_t s[4] = {12, 12, 12, 12};
    const char* why = nullptr;
    CHECK(acr::make_pool(s, kSmallLayers, &pool, &why));
    long admitted = 0;
    for (Policy pol : pols)
        for (int pf = 0; pf < 3; ++pf) {
            acr::Config c;
            c.policy = pol; c.prefetch = Prefetch(pf); c.experts = 64; c.gate_warmup = 4; c.gate_pct = 10;
            g_range_violations = g_demand_violations = 0;
            CHECK(run_watched(g_rt, c, ranged));
            CHECK(g_range_violations == 0 && g_demand_violations == 0);
            CHECK(mirror_consistent(g_rt));
            for (int r = 0; r < acr::kRanks; ++r) { CHECK(!g_rt.degraded(r)); admitted += long(g_rt.counters(r).admitted); }
            g_range_violations = g_demand_violations = 0;
            CHECK(run_watched(g_rt, c, pool));
            CHECK(g_demand_violations == 0);
        }
    CHECK(admitted > 1000);
    // Without the guard, #180's order does evict experts the open layer names (pool, LRU): the guard matters.
    // A pool about one step deep keeps a record until its own layer comes round again, when it is
    // the oldest: exactly the record the open layer is about to read.
    const uint32_t deep[4] = {48, 48, 48, 48};
    acr::Geometry deep_pool;
    CHECK(acr::make_pool(deep, kSmallLayers, &deep_pool, &why));
    acr::Config c;
    c.policy = Policy::Lru; c.experts = 64; c.protect_demand = false;
    g_demand_violations = 0;
    CHECK(run_watched(g_rt, c, deep_pool));
    CHECK(g_demand_violations > 0);
    c.protect_demand = true;
    g_demand_violations = 0;
    CHECK(run_watched(g_rt, c, deep_pool));
    CHECK(g_demand_violations == 0);
}

static void check_frozen() {
    // layer 1 of every rank has 4 slots; rank 0 holds 3 frozen seeds and 1 open slot
    static int beg[4][3], end[4][3];
    const int* bp[4] = {beg[0], beg[1], beg[2], beg[3]};
    const int* ep[4] = {end[0], end[1], end[2], end[3]};
    const uint32_t arena[4] = {8, 8, 8, 8};
    for (int r = 0; r < 4; ++r) { beg[r][1] = 0; end[r][1] = 4; beg[r][2] = 4; end[r][2] = 8; }
    acr::Geometry geo;
    const char* why = nullptr;
    CHECK(acr::make_ranges(bp, ep, 2, arena, &geo, &why));
    acr::Config c;
    c.policy = Policy::Lru; c.owner = Owner::Modulo; c.experts = 64;
    CHECK(g_rt.init(c, geo, &why));
    CHECK(g_rt.seed(0, 0, 1, 0, true, &why) && g_rt.seed(0, 1, 1, 4, true, &why) && g_rt.seed(0, 2, 1, 8, true, &why));
    CHECK(!g_rt.seed(1, 4, 1, 1, true, &why) && g_rt.degraded(1));          // slot 4 is layer 2's
    CHECK(g_rt.init(c, geo, &why));
    CHECK(g_rt.seed(0, 0, 1, 0, true, &why) && g_rt.seed(0, 1, 1, 4, true, &why) && g_rt.seed(0, 2, 1, 8, true, &why));
    CHECK(!g_rt.seed(0, 2, 1, 12, false, &why) && g_rt.degraded(0));         // taken slot
    CHECK(g_rt.init(c, geo, &why));
    CHECK(g_rt.seed(0, 0, 1, 0, true, &why) && g_rt.seed(0, 1, 1, 4, true, &why) && g_rt.seed(0, 2, 1, 8, true, &why));
    CHECK(g_rt.seed(0, 3, 1, 60, false, &why));                             // an evictable seed
    // 20 steps of new experts on layer 1: only slot 3 ever turns over
    for (uint32_t st = 0; st < 20; ++st) {
        Demand d[1];
        d[0].expert = uint16_t(12 + 4 * (st % 11));
        d[0].mask = 1;
        CHECK(g_rt.begin_layer(0, st, 1, d, 1, &why));
        const int e = d[0].expert;
        const int v = g_rt.where[acr::Runtime::key_of(1, e)] >= 0 ? -3 : g_rt.victim(0, 1, e, 1);
        if (v == -3) CHECK(g_rt.hit(0, 1, e, 1) == 3);
        else { CHECK(v == 3); CHECK(g_rt.miss(0, 1, e, 1, v)); }
        CHECK(g_rt.end_layer(0, nullptr, 0, nullptr, 0) == 0);
    }
    for (int i = 0; i < 3; ++i) CHECK(g_rt.rank[0].key[i] == acr::Runtime::key_of(1, 4 * i) && g_rt.rank[0].frozen[i]);
    // a frozen slot handed back by a confused caller is refused and degrades the rank
    Demand d[1];
    d[0].expert = 52; d[0].mask = 1;
    CHECK(g_rt.begin_layer(0, 20, 1, d, 1, &why));
    CHECK(!g_rt.miss(0, 1, 52, 1, 0) && g_rt.degraded(0));
    // all four slots frozen: every miss streams
    CHECK(g_rt.init(c, geo, &why));
    for (int i = 0; i < 4; ++i) CHECK(g_rt.seed(0, i, 1, 4 * i, true, &why));
    CHECK(g_rt.begin_layer(0, 0, 1, d, 1, &why));
    CHECK(g_rt.victim(0, 1, 52, 1) == acr::kBypass && g_rt.miss(0, 1, 52, 1, acr::kBypass));
    CHECK(g_rt.counters(0).bypass == 1 && g_rt.counters(0).evictions == 0);
    // seeds after the first layer are refused
    CHECK(g_rt.end_layer(0, nullptr, 0, nullptr, 0) == 0);
    CHECK(g_rt.seed(1, 0, 1, 1, false, &why));                              // rank 1 has not started
    CHECK(!g_rt.seed(0, 0, 2, 1, false, &why) && g_rt.degraded(0));
}

static void check_inflight() {
    // rank 0 (modulo owner), layer 2 has two slots; prefetch prev, no protected copies (LRU)
    static int beg[4][3], end[4][3];
    const int* bp[4] = {beg[0], beg[1], beg[2], beg[3]};
    const int* ep[4] = {end[0], end[1], end[2], end[3]};
    const uint32_t arena[4] = {4, 4, 4, 4};
    for (int r = 0; r < 4; ++r) { beg[r][1] = 0; end[r][1] = 2; beg[r][2] = 2; end[r][2] = 4; }
    acr::Geometry geo;
    const char* why = nullptr;
    CHECK(acr::make_ranges(bp, ep, 2, arena, &geo, &why));
    acr::Config c;
    c.policy = Policy::Lru; c.owner = Owner::Modulo; c.experts = 64; c.prefetch = Prefetch::Prev;
    c.protect_prefetch = false; c.gate_warmup = 0; c.gate_pct = 0;
    CHECK(g_rt.init(c, geo, &why));
    auto layer = [&](uint32_t st, int l, std::initializer_list<int> ex, acr::Copy* out, int* nc) {
        Demand d[8];
        int n = 0;
        for (int e : ex) { d[n].expert = uint16_t(e); d[n].mask = 1; ++n; }
        bool ok = g_rt.begin_layer(0, st, l, d, n, &why);
        for (int i = 0; i < n && ok; ++i) {
            const int e = d[i].expert;
            if (g_rt.where[acr::Runtime::key_of(l, e)] >= 0) ok = g_rt.hit(0, l, e, 1) >= 0;
            else ok = g_rt.miss(0, l, e, 1, g_rt.victim(0, l, e, 1));
        }
        *nc = g_rt.end_layer(0, nullptr, 0, out, acr::kMaxPrefetch);
        return ok && *nc >= 0;
    };
    acr::Copy cp[acr::kMaxPrefetch];
    int nc = 0;
    CHECK(layer(0, 1, {0}, cp, &nc));
    CHECK(layer(0, 2, {4, 8, 12}, cp, &nc));               // 12 streams: two slots, both pinned
    CHECK(g_rt.counters(0).bypass == 1);
    CHECK(layer(1, 1, {0}, cp, &nc));                      // predicts 4, 8, 12 of layer 2: 12 is copied
    CHECK(nc == 1 && cp[0].layer == 2 && cp[0].expert == 12);
    const int x = cp[0].slot;
    CHECK(x >= 2 && x < 4 && g_rt.rank[0].inflight[x]);
    const int y = x == 2 ? 3 : 2;
    Demand d[2];
    d[0].expert = 16; d[0].mask = 1; d[1].expert = 20; d[1].mask = 1;
    CHECK(g_rt.begin_layer(0, 1, 2, d, 2, &why));
    CHECK(g_rt.victim(0, 2, 16, 1) == y);                  // never the slot still landing
    CHECK(!g_rt.miss(0, 2, 16, 1, x) && g_rt.degraded(0));   // nor may a caller hand it in
}

static void check_inflight_release() {
    static int beg[4][3], end[4][3];
    const int* bp[4] = {beg[0], beg[1], beg[2], beg[3]};
    const int* ep[4] = {end[0], end[1], end[2], end[3]};
    const uint32_t arena[4] = {4, 4, 4, 4};
    for (int r = 0; r < 4; ++r) { beg[r][1] = 0; end[r][1] = 2; beg[r][2] = 2; end[r][2] = 4; }
    acr::Geometry geo;
    const char* why = nullptr;
    CHECK(acr::make_ranges(bp, ep, 2, arena, &geo, &why));
    acr::Config c;
    c.policy = Policy::Lru; c.owner = Owner::Modulo; c.experts = 64; c.prefetch = Prefetch::Prev;
    c.protect_prefetch = false; c.gate_warmup = 0; c.gate_pct = 0;
    CHECK(g_rt.init(c, geo, &why));
    Demand one[1], three[3];
    one[0].expert = 0; one[0].mask = 1;
    for (int i = 0; i < 3; ++i) { three[i].expert = uint16_t(4 + 4 * i); three[i].mask = 1; }
    acr::Copy cp[acr::kMaxPrefetch];
    CHECK(g_rt.begin_layer(0, 0, 1, one, 1, &why) && g_rt.miss(0, 1, 0, 1, g_rt.victim(0, 1, 0, 1)));
    CHECK(g_rt.end_layer(0, nullptr, 0, cp, acr::kMaxPrefetch) == 0);
    CHECK(g_rt.begin_layer(0, 0, 2, three, 3, &why));
    for (int i = 0; i < 3; ++i) CHECK(g_rt.miss(0, 2, three[i].expert, 1, g_rt.victim(0, 2, three[i].expert, 1)));
    CHECK(g_rt.end_layer(0, nullptr, 0, cp, acr::kMaxPrefetch) == 0);
    CHECK(g_rt.begin_layer(0, 1, 1, one, 1, &why) && g_rt.hit(0, 1, 0, 1) >= 0);
    CHECK(g_rt.end_layer(0, nullptr, 0, cp, acr::kMaxPrefetch) == 1);
    const int x = cp[0].slot, y = x == 2 ? 3 : 2;
    Demand two[2];
    two[0].expert = 16; two[0].mask = 1; two[1].expert = 20; two[1].mask = 1;
    CHECK(g_rt.begin_layer(0, 1, 2, two, 2, &why));
    CHECK(g_rt.victim(0, 2, 16, 1) == y && g_rt.miss(0, 2, 16, 1, y));
    CHECK(g_rt.victim(0, 2, 20, 1) == acr::kBypass);       // x lands, y pinned by 16
    g_rt.copy_done(0, x);
    CHECK(g_rt.victim(0, 2, 20, 1) == x);                  // landed: an unprotected copy may go
    CHECK(g_rt.miss(0, 2, 20, 1, x) && g_rt.counters(0).pf_pollution == 1);
    CHECK(g_rt.end_layer(0, nullptr, 0, cp, acr::kMaxPrefetch) == 0 && !g_rt.degraded(0));
    // a copy list shorter than the cap is refused
    CHECK(g_rt.begin_layer(0, 2, 1, one, 1, &why) && g_rt.hit(0, 1, 0, 1) >= 0);
    CHECK(g_rt.end_layer(0, nullptr, 0, cp, 15) == -1 && g_rt.degraded(0));
}

static void check_degrade() {
    acr::Geometry geo;
    small_ranges(2, &geo);
    acr::Config c;
    c.policy = Policy::WReuse; c.owner = Owner::Modulo; c.experts = 64;
    const char* why = nullptr;
    // off: every call answers kInherit and changes nothing
    acr::Config bad = c;
    bad.experts = 1;
    CHECK(!g_rt.init(bad, geo, &why) && !g_rt.on());
    Demand d[2];
    d[0].expert = 0; d[0].mask = 1; d[1].expert = 4; d[1].mask = 3;
    CHECK(!g_rt.begin_layer(0, 0, 1, d, 2, &why) && g_rt.victim(0, 1, 0, 1) == acr::kInherit && g_rt.hit(0, 1, 0, 1) == acr::kInherit);
    CHECK(!g_rt.miss(0, 1, 0, 1, 0) && g_rt.end_layer(0, nullptr, 0, nullptr, 0) == -1);
    CHECK(!g_rt.process_layer(0, 0, 1, d, 2, nullptr, 0, nullptr, &why));
    // a slot outside the layer's range: refused, rank 0 degrades, ranks 1-3 go on
    CHECK(g_rt.init(c, geo, &why));
    for (int r = 0; r < 4; ++r) CHECK(g_rt.begin_layer(r, 0, 1, d, 2, &why));
    const int outside = g_rt.range_end(0, 1);
    CHECK(!g_rt.miss(0, 1, 0, 1, outside) && g_rt.degraded(0));
    CHECK(g_rt.rank[0].n.accesses == 0 && g_rt.where[acr::Runtime::key_of(1, 0)] == -1);
    CHECK(g_rt.victim(0, 1, 4, 2) == acr::kInherit && g_rt.hit(0, 1, 4, 2) == acr::kInherit);
    CHECK(g_rt.end_layer(0, nullptr, 0, nullptr, 0) == -1 && !g_rt.begin_layer(0, 0, 2, d, 2, &why));
    CHECK(g_rt.fallbacks(0) >= 5 && std::strcmp(g_rt.degraded_why(0), "a promotion slot is outside its layer's range") == 0);
    CHECK(!g_rt.degraded(1) && g_rt.victim(1, 1, 1, 1) >= g_rt.range_beg(1, 1));
    // other bad calls, each on a fresh runtime
    for (int kind = 0; kind < 12; ++kind) {
        CHECK(g_rt.init(c, geo, &why));
        CHECK(g_rt.begin_layer(0, 3, 2, d, 2, &why));
        bool refused = false;
        switch (kind) {
        case 0: refused = g_rt.hit(0, 2, 0, 1) == acr::kInherit; break;                  // not resident
        case 1: refused = g_rt.victim(0, 1, 0, 1) == acr::kInherit; break;               // layer not open
        case 2: refused = g_rt.victim(0, 2, 64, 1) == acr::kInherit; break;              // expert out of range
        case 3: refused = g_rt.victim(0, 2, 0, 9) == acr::kInherit; break;               // tokens
        case 4: refused = g_rt.victim(0, 2, 0, 0) == acr::kInherit; break;
        case 5: refused = !g_rt.begin_layer(0, 3, 3, d, 2, &why); break;                 // open twice
        case 6: { g_rt.end_layer(0, nullptr, 0, nullptr, 0); refused = !g_rt.begin_layer(0, 3, 2, d, 2, &why); break; }  // same layer again
        case 7: { g_rt.end_layer(0, nullptr, 0, nullptr, 0); refused = !g_rt.begin_layer(0, 2, 5, d, 2, &why); break; }  // back in time
        case 8: { g_rt.end_layer(0, nullptr, 0, nullptr, 0); Demand x[2] = {d[1], d[0]}; refused = !g_rt.begin_layer(0, 4, 1, x, 2, &why); break; }
        case 9: { g_rt.end_layer(0, nullptr, 0, nullptr, 0); refused = !g_rt.begin_layer(0, acr::kMaxStep, 1, d, 2, &why); break; }
        case 10: { g_rt.end_layer(0, nullptr, 0, nullptr, 0); refused = !g_rt.begin_layer(0, 4, kSmallLayers + 1, d, 2, &why); break; }
        case 11: { const uint16_t h[1] = {64}; refused = g_rt.end_layer(0, h, 1, nullptr, 0) == -1; break; }
        }
        CHECK(refused && g_rt.degraded(0));
        CHECK(g_rt.victim(0, 2, 8, 1) == acr::kInherit);
        CHECK(!g_rt.degraded(2));
    }
    // a miss for a resident record
    CHECK(g_rt.init(c, geo, &why));
    CHECK(g_rt.begin_layer(0, 0, 1, d, 2, &why) && g_rt.miss(0, 1, 0, 1, g_rt.victim(0, 1, 0, 1)));
    CHECK(!g_rt.miss(0, 1, 0, 1, acr::kBypass) && g_rt.degraded(0));
    // the composite refuses a bad hint before it changes anything
    CHECK(g_rt.init(c, geo, &why));
    const uint16_t badh[1] = {70};
    CHECK(!g_rt.process_layer(0, 0, 1, d, 2, badh, 1, nullptr, &why) && g_rt.degraded(0) && g_rt.rank[0].n.accesses == 0);
}

static void check_no_heap() {
    make_trace(5, 64, 26);
    acr::Geometry geo;
    small_ranges(3, &geo);
    acr::Config c;
    c.policy = Policy::WReuse; c.prefetch = Prefetch::Prev; c.experts = 64; c.gate_warmup = 0; c.gate_pct = 0;
    const char* why = nullptr;
    const long a0 = g_allocs.load();
    bool ok = g_rt.init(c, geo, &why);
    acr::Copy cp[acr::kMaxPrefetch];
    for (int st = 0; st < kSteps && ok; ++st)
        for (int l = 1; l <= kSmallLayers && ok; ++l) {
            for (int r = 0; r < acr::kRanks; ++r) ok = ok && g_rt.process_layer(r, uint32_t(st), l, g_syn[st][l].d, g_syn[st][l].n, nullptr, 0, nullptr, &why);
            ok = ok && g_rt.begin_layer(0, uint32_t(st) + 100, 1, nullptr, 0, &why) == false;   // out of order: degrades, no heap
        }
    (void)cp;
    CHECK(g_allocs.load() == a0);
    CHECK(acr::parse_switches("1", "1", "pacer").status == acr::Status::kOn && g_allocs.load() == a0);
}

// Four rank threads on one runtime (pool, owner rule) give the same digests as one thread.
static uint64_t g_seq_digest[acr::kRanks];
static void thread_rank(int r, bool* ok) {
    const char* why = nullptr;
    uint16_t hint[acr::kMaxDemand];
    for (int st = 0; st < kSteps; ++st)
        for (int l = 1; l <= kSmallLayers; ++l) {
            const int nh = hint_for(st, l, 20, hint);
            if (!g_rt.process_layer(r, uint32_t(st), l, g_syn[st][l].d, g_syn[st][l].n, hint, nh, nullptr, &why)) { *ok = false; return; }
        }
    g_rt.finish(r);
}
static void check_threads() {
    make_trace(31337, 64, 30);
    acr::Geometry geo;
    const uint32_t s[4] = {14, 15, 16, 17};
    const char* why = nullptr;
    CHECK(acr::make_pool(s, kSmallLayers, &geo, &why));
    for (Prefetch pf : {Prefetch::Prev, Prefetch::Hint}) {
        acr::Config c;
        c.policy = Policy::WReuse; c.prefetch = pf; c.experts = 64; c.gate_warmup = 4; c.gate_pct = 20;
        CHECK(g_rt.init(c, geo, &why));
        bool ok[4] = {true, true, true, true};
        for (int r = 0; r < 4; ++r) thread_rank(r, &ok[r]);
        for (int r = 0; r < 4; ++r) { CHECK(ok[r]); g_seq_digest[r] = g_rt.counters(r).digest; }
        const uint64_t total = g_rt.total_accesses.load();
        CHECK(g_rt.init(c, geo, &why));
        std::thread t[4];
        bool tok[4] = {true, true, true, true};
        for (int r = 0; r < 4; ++r) t[r] = std::thread(thread_rank, r, &tok[r]);
        for (int r = 0; r < 4; ++r) t[r].join();
        for (int r = 0; r < 4; ++r) CHECK(tok[r] && g_rt.counters(r).digest == g_seq_digest[r]);
        CHECK(g_rt.total_accesses.load() == total && total > 0);
    }
}

int main(int argc, char** argv) {
    if (argc > 1) return replay_main(argc, argv);
    check_switches();
    check_geometry();
    check_config();
    check_parity();
    check_two_phase();
    check_ranges_and_protection();
    check_frozen();
    check_inflight();
    check_inflight_release();
    check_degrade();
    check_no_heap();
    check_threads();
    std::printf("parity runs against #180: %d\n", g_parity_runs);
    std::printf("runtime bytes: %zu\n", sizeof(acr::Runtime));
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
