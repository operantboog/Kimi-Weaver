// Host fixture for the k31_cold_balance_wire block of csrc/k31_strata_backend.cu. Never touches a GPU.
//
// review/kimi-cold-balance-backend-wire/check.py copies the block between the
// "k31_cold_balance_wire: begin" and "end" markers of the backend, byte for byte, into
// k31_cold_balance_wire_extract.hpp and builds this file against it, so the code tested here is
// the code the engine compiles.
//
//   cold-balance-live-wire-fixture                        self checks; last line "N checks, M failed"
//   cold-balance-live-wire-fixture --replay TRACE --mode balanced|cpu [--hot N] [--plans]
//       every T line through the engine wire (wire::plan) with the replay's model inputs; prints
//       the bytes scripts/kimi-cold-balance-replay.py prints for the same trace and mode
#include "k31_cold_balance_wire_extract.hpp"
#include "k31_exact_sum.h"

#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <new>
#include <thread>

namespace cb = k31_cold_balance;
namespace wire = k31_cold_balance_wire;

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

// Every heap allocation of the process is counted, so a plan that allocated would show.
static std::atomic<long> g_news{0};
void* operator new(std::size_t n) {
    g_news.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

struct Rng {
    uint64_t x;
    explicit Rng(uint64_t s) : x(cb::mix64(s)) {}
    uint32_t below(uint32_t n) { x = cb::mix64(x); return uint32_t(x % n); }
};

// ---------------------------------------------------------------------------------------------
// Replay through the wire. Pass 1 counts the steps each (layer, expert) appears in; pass 2 feeds
// each layer to wire::plan as the engine would: tokens = positions, 12 stripes, no resident prefix,
// no promotion, an empty CPU share, 32 staging slots a rank, the replay's default rates.
static uint32_t g_count[cb::kLayers][cb::kMaxExperts];
static uint8_t g_hot[cb::kLayers][cb::kMaxExperts];
static char g_line[1 << 16];

struct TLine {
    long step = 0, layer = 0, width = 0;
    int n = 0;
    uint16_t e[cb::kMaxItems];
    uint8_t mask[cb::kMaxItems];
};

static bool parse_long(const char* s, long lo, long hi, long* out) {
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (errno || end == s || *end != '\0' || v < lo || v > hi) return false;
    *out = v;
    return true;
}

// 1 = a T line, 0 = a line to skip, -1 = refused.
static int parse_t(char* line, TLine* t) {
    char* save = nullptr;
    char* tok = strtok_r(line, " \t\r\n", &save);
    if (!tok || tok[0] == '#' || !std::strcmp(tok, "K") || !std::strcmp(tok, "P")) return 0;
    if (std::strcmp(tok, "T")) return -1;
    const char* s1 = strtok_r(nullptr, " \t\r\n", &save);
    const char* s2 = strtok_r(nullptr, " \t\r\n", &save);
    const char* s3 = strtok_r(nullptr, " \t\r\n", &save);
    if (!s1 || !s2 || !s3 || !parse_long(s1, 0, (1L << 24) - 1, &t->step) ||
        !parse_long(s2, 1, cb::kLayers, &t->layer) || !parse_long(s3, 1, 8, &t->width)) return -1;
    t->n = 0;
    long prev = -1;
    for (char* e = strtok_r(nullptr, " \t\r\n", &save); e; e = strtok_r(nullptr, " \t\r\n", &save)) {
        char* colon = std::strchr(e, ':');
        long ex = 0, mask = 1;
        if (colon) { *colon = '\0'; if (!parse_long(colon + 1, 1, (1L << t->width) - 1, &mask)) return -1; }
        if (t->n == cb::kMaxItems || !parse_long(e, 0, cb::kMaxExperts - 1, &ex) || ex <= prev) return -1;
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
    const char* mode_s = nullptr;
    long hot = 42;
    bool plans = false;
    wire::Knobs knobs;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!std::strcmp(a, "--replay") && v) { path = v; ++i; }
        else if (!std::strcmp(a, "--plans")) plans = true;
        else if (!std::strcmp(a, "--hot") && v) {
            ++i;
            if (!parse_long(v, 0, cb::kMaxExperts, &hot)) { std::fprintf(stderr, "refused: --hot 0..896\n"); return 2; }
        } else if (!std::strcmp(a, "--mode") && v) {
            ++i;
            mode_s = v;
            const char* why = nullptr;
            const bool ok = !std::strcmp(v, "balanced") ? wire::parse_knobs("1", nullptr, false, &knobs, &why)
                          : !std::strcmp(v, "cpu")      ? wire::parse_knobs(nullptr, "1", false, &knobs, &why)
                                                        : false;
            if (!ok) { std::fprintf(stderr, "refused: --mode balanced|cpu\n"); return 2; }
        } else {
            std::fprintf(stderr, "refused: %s\n", a);
            return 2;
        }
    }
    if (!path || !mode_s) { std::fprintf(stderr, "refused: --replay TRACE --mode balanced|cpu\n"); return 2; }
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
    for (int l = 0; l < cb::kLayers; ++l) {
        for (long h = 0; h < hot; ++h) {
            int best = -1;
            for (int e = 0; e < cb::kMaxExperts; ++e)
                if (g_count[l][e] && !g_hot[l][e] && (best < 0 || g_count[l][e] > g_count[l][best])) best = e;
            if (best < 0) break;
            g_hot[l][best] = 1;
        }
    }
    std::rewind(f);
    const uint64_t hot_ns = wire::hot_ns(cb::kStripes);
    uint64_t layers = 0, misses_n = 0, hits = 0, makespan = 0, base_max = 0, gpu_max = 0, moved = 0, respilled = 0;
    uint64_t bytes[cb::kSites] = {}, items[cb::kSites] = {}, slowest[cb::kSites] = {};
    uint64_t steps = 0;
    long last_step = -1;
    uint64_t digest = 0x6B33315F62616C61ull;
    wire::Item it[cb::kMaxItems];
    uint8_t owner[cb::kMaxItems];
    wire::Result res;
    while (std::fgets(g_line, sizeof g_line, f)) {
        if (parse_t(g_line, &t) != 1) continue;
        if (steps == 0 || t.step != last_step) { ++steps; last_step = t.step; }
        wire::Layer lay;
        int n = 0;
        for (int i = 0; i < t.n; ++i) {
            const int o = cb::owner_of(int(t.layer), t.e[i]);
            if (g_hot[t.layer - 1][t.e[i]]) { lay.base_ns[o] += hot_ns; ++hits; continue; }
            it[n] = wire::Item{};
            it[n].expert = t.e[i];
            it[n].tokens = uint8_t(popcount8(t.mask[i]));
            owner[n] = uint8_t(o);
            ++n;
        }
        uint64_t fin[cb::kSites];
        int8_t site[cb::kMaxItems];
        uint64_t layer_digest = 0;
        const char* why = nullptr;
        if (n > 0) {
            if (!wire::plan(knobs, int(t.layer), it, n, lay, &res)) {
                std::fprintf(stderr, "refused: %s\n", res.why);
                std::fclose(f);
                return 2;
            }
            for (int s = 0; s < cb::kSites; ++s) fin[s] = res.finish_ns[s];
            for (int i = 0; i < n; ++i) site[i] = res.site[i];
            layer_digest = res.digest;
            respilled += res.respilled;
        } else {
            // The engine plans nothing for a layer without a GPU-bound miss; the replay's empty
            // plan is the base times and the balancer's digest of an empty layer.
            cb::Params p;
            p.mode = knobs.mode == wire::Mode::Cpu ? cb::Mode::BalancedCpu : cb::Mode::Balanced;
            for (int r = 0; r < cb::kRanks; ++r) p.base_ns[r] = lay.base_ns[r];
            cb::Plan P;
            if (!cb::plan_layer(p, int(t.layer), nullptr, 0, &P, &why)) { std::fclose(f); return 2; }
            for (int s = 0; s < cb::kSites; ++s) fin[s] = P.finish_ns[s];
            layer_digest = P.digest;
        }
        uint64_t span = 0;
        int slow = 0;
        for (int s = 0; s < cb::kSites; ++s)
            if (fin[s] > span) { span = fin[s]; slow = s; }
        ++layers;
        misses_n += uint64_t(n);
        makespan += span;
        uint64_t bm = 0, gm = 0;
        for (int r = 0; r < cb::kRanks; ++r) {
            if (lay.base_ns[r] > bm) bm = lay.base_ns[r];
            if (fin[r] > gm) gm = fin[r];
        }
        base_max += bm;
        gpu_max += gm;
        for (int i = 0; i < n; ++i) {
            moved += site[i] != owner[i];
            bytes[site[i]] += cb::kRecordB;
            ++items[site[i]];
        }
        ++slowest[slow];
        digest = cb::mix64(digest ^ layer_digest);
        if (plans) {
            std::printf("L %ld %ld %" PRIu64 " %d", t.step, t.layer, span, slow);
            for (int s = 0; s < cb::kSites; ++s) std::printf(" %" PRIu64, fin[s]);
            std::printf(" ");
            for (int i = 0; i < n; ++i) std::putchar('0' + site[i]);
            std::printf("\n");
        }
    }
    std::fclose(f);
    std::printf("{\"mode\":\"%s\",\"hot\":%ld,\"steps\":%" PRIu64 ",\"layers\":%" PRIu64 ",\"hits\":%" PRIu64
                ",\"misses\":%" PRIu64 ",\"makespan_ns\":%" PRIu64 ",\"base_max_ns\":%" PRIu64 ",\"gpu_max_ns\":%" PRIu64
                ",\"moved\":%" PRIu64 ",",
                mode_s, hot, steps, layers, hits, misses_n, makespan, base_max, gpu_max, moved);
    std::printf("\"bytes\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],", bytes[0], bytes[1], bytes[2], bytes[3], bytes[4]);
    std::printf("\"items\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],", items[0], items[1], items[2], items[3], items[4]);
    std::printf("\"slowest\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],", slowest[0], slowest[1], slowest[2], slowest[3], slowest[4]);
    std::printf("\"digest\":\"%016" PRIx64 "\"}\n", digest);
    std::fprintf(stderr, "respilled %" PRIu64 "\n", respilled);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Self checks.

static void check_switches() {
    CHECK(wire::parse_switch(nullptr) == 0);
    CHECK(wire::parse_switch("") == 0);
    CHECK(wire::parse_switch("0") == 0);
    CHECK(wire::parse_switch("1") == 1);
    const char* bad[] = {"2", "-1", "01", "10", " 1", "1 ", "yes", "on", "true", "x"};
    for (const char* b : bad) CHECK(wire::parse_switch(b) == -1);

    struct Row { const char* b; const char* o; bool locked; bool ok; wire::Mode mode; bool suppressed; };
    const Row rows[] = {
        {nullptr, nullptr, false, true, wire::Mode::Off, false},
        {"", "", false, true, wire::Mode::Off, false},
        {"0", "0", false, true, wire::Mode::Off, false},
        {"0", "0", true, true, wire::Mode::Off, false},
        {"1", nullptr, false, true, wire::Mode::Balanced, false},
        {"1", "0", true, true, wire::Mode::Balanced, false},
        {nullptr, "1", false, true, wire::Mode::Cpu, false},
        {"1", "1", false, true, wire::Mode::Cpu, false},
        {"0", "1", false, true, wire::Mode::Cpu, false},
        {nullptr, "1", true, true, wire::Mode::Balanced, true},
        {"1", "1", true, true, wire::Mode::Balanced, true},
        {"2", nullptr, false, false, wire::Mode::Off, false},
        {nullptr, "yes", false, false, wire::Mode::Off, false},
        {"1", "2", true, false, wire::Mode::Off, false},
    };
    for (const Row& r : rows) {
        wire::Knobs k;
        k.mode = wire::Mode::Cpu;   // a refused parse must leave its output alone
        const char* why = nullptr;
        const bool ok = wire::parse_knobs(r.b, r.o, r.locked, &k, &why);
        CHECK(ok == r.ok);
        if (ok) {
            CHECK(k.mode == r.mode);
            CHECK(k.overflow_suppressed == r.suppressed);
        } else {
            CHECK(why != nullptr && k.mode == wire::Mode::Cpu);
        }
    }
    CHECK(!std::strcmp(wire::mode_name(wire::Mode::Off), "off"));
    CHECK(!std::strcmp(wire::mode_name(wire::Mode::Balanced), "balanced"));
    CHECK(!std::strcmp(wire::mode_name(wire::Mode::Cpu), "cpu"));
}

static wire::Knobs knobs_of(wire::Mode m) {
    wire::Knobs k;
    k.mode = m;
    return k;
}

static void check_refusals() {
    wire::Item it[2];
    it[1].expert = 7;
    wire::Layer lay;
    wire::Result res;
    const wire::Knobs on = knobs_of(wire::Mode::Balanced);
    CHECK(!wire::plan(knobs_of(wire::Mode::Off), 5, it, 2, lay, &res) && res.why);
    CHECK(!wire::plan(on, 5, it, 0, lay, &res));
    CHECK(!wire::plan(on, 5, nullptr, 2, lay, &res));
    CHECK(!wire::plan(on, 5, it, 2, lay, nullptr));
    CHECK(!wire::plan(on, 5, it, cb::kMaxItems + 1, lay, &res));
    CHECK(!wire::plan(on, 0, it, 2, lay, &res));
    CHECK(!wire::plan(on, 93, it, 2, lay, &res));
    CHECK(wire::plan(on, 92, it, 2, lay, &res));
    wire::Item dup[2];
    CHECK(!wire::plan(on, 5, dup, 2, lay, &res));   // expert 0 twice
    auto bad_item = [&](void (*edit)(wire::Item&)) {
        wire::Item x[2];
        x[1].expert = 9;
        edit(x[0]);
        return !wire::plan(on, 5, x, 2, lay, &res);
    };
    CHECK(bad_item([](wire::Item& x) { x.tokens = 0; }));
    CHECK(bad_item([](wire::Item& x) { x.tokens = 9; }));
    CHECK(bad_item([](wire::Item& x) { x.stripes = 0; }));
    CHECK(bad_item([](wire::Item& x) { x.full_stripes = 13; x.stripes = 13; }));
    CHECK(bad_item([](wire::Item& x) { x.full_stripes = 4; x.stripes = 5; }));
    CHECK(bad_item([](wire::Item& x) { x.prefix_rank = 4; }));
    CHECK(bad_item([](wire::Item& x) { x.prefix_rank = -2; }));
    CHECK(bad_item([](wire::Item& x) { x.expert = 896; }));
    wire::Layer l2;
    l2.cpu_items = -1;
    CHECK(!wire::plan(on, 5, it, 2, l2, &res));
    l2 = wire::Layer{};
    l2.slots_free[2] = 129;
    CHECK(!wire::plan(on, 5, it, 2, l2, &res));
    l2 = wire::Layer{};
    l2.link_Bps[1] = 0;
    CHECK(!wire::plan(on, 5, it, 2, l2, &res));
}

// A random engine layer: hot work, partial widths, prefixes, promotions, an inherited CPU share.
struct Case {
    int layer = 1, n = 0;
    wire::Item it[cb::kMaxItems];
    wire::Layer lay;
};

static void make_case(Rng& g, Case* c, int max_n, bool tight_slots) {
    c->layer = 1 + int(g.below(cb::kLayers));
    c->n = 1 + int(g.below(uint32_t(max_n)));
    c->lay = wire::Layer{};
    bool seen[cb::kMaxExperts] = {};
    for (int i = 0; i < c->n; ++i) {
        int e;
        do { e = int(g.below(616)); } while (seen[e]);
        seen[e] = true;
        wire::Item& x = c->it[i];
        x = wire::Item{};
        x.expert = uint16_t(e);
        x.tokens = uint8_t(1 + (g.below(3) == 0 ? g.below(8) : 0));
        x.full_stripes = uint8_t(1 + g.below(12));
        const int prefix = g.below(5) == 0 ? int(g.below(x.full_stripes)) : 0;
        x.stripes = uint8_t(x.full_stripes - prefix);
        x.prefix_rank = int8_t(prefix ? int(g.below(4)) : -1);
        x.gpu_only = g.below(6) == 0;
    }
    for (int r = 0; r < cb::kRanks; ++r) {
        c->lay.base_ns[r] = uint64_t(g.below(4000000));
        c->lay.link_Bps[r] = cb::kDefaultLinkBps / (1 + g.below(2));
        c->lay.slots_free[r] = tight_slots ? int(g.below(9)) : cb::kMaxItems;
    }
    c->lay.cpu_items = int(g.below(30));
    c->lay.cpu_base_ns = uint64_t(c->lay.cpu_items) * 300000;
}

static void check_invariants(wire::Mode mode, bool tight) {
    Rng g(tight ? 77 : 11 + uint64_t(mode));
    const wire::Knobs k = knobs_of(mode);
    int respilled_layers = 0, cpu_layers = 0, moved_layers = 0;
    for (int trial = 0; trial < 3000; ++trial) {
        Case c;
        make_case(g, &c, tight ? 64 : 128, tight);
        wire::Result a, b;
        const bool ok = wire::plan(k, c.layer, c.it, c.n, c.lay, &a);
        CHECK(ok);
        if (!ok) continue;
        CHECK(wire::plan(k, c.layer, c.it, c.n, c.lay, &b));
        CHECK(std::memcmp(a.site, b.site, size_t(c.n)) == 0 && a.makespan_ns == b.makespan_ns && a.digest == b.digest);
        int used[cb::kSites] = {}, kept[cb::kRanks] = {};
        uint64_t span = 0;
        for (int i = 0; i < c.n; ++i) {
            const wire::Item& x = c.it[i];
            const int s = a.site[i];
            CHECK(s >= 0 && s < cb::kSites);
            ++used[s];
            if (a.use_prefix[i]) {
                CHECK(x.prefix_rank >= 0 && s == x.prefix_rank);
                ++kept[x.prefix_rank];
            } else if (a.respilled == 0 && x.tokens >= 2) {
                CHECK(s == cb::owner_of(c.layer, x.expert));   // admissible: its owner, as in #181
            }
            if (a.respilled == 0 && s == cb::kCpu) {
                CHECK(mode == wire::Mode::Cpu && x.tokens == 1 && !x.gpu_only && !a.use_prefix[i]);
            }
        }
        for (int r = 0; r < cb::kRanks; ++r) {
            CHECK(used[r] <= c.lay.slots_free[r]);
            CHECK(kept[r] <= c.lay.slots_free[r]);
            CHECK(a.items[r] == used[r]);
        }
        CHECK(a.items[cb::kCpu] == used[cb::kCpu]);
        if (a.respilled == 0) CHECK(c.lay.cpu_items + used[cb::kCpu] <= wire::kCpuCap || used[cb::kCpu] == 0);
        if (mode == wire::Mode::Balanced && a.respilled == 0) CHECK(used[cb::kCpu] == 0);
        for (int s = 0; s < cb::kSites; ++s) span = a.finish_ns[s] > span ? a.finish_ns[s] : span;
        CHECK(span == a.makespan_ns);
        respilled_layers += a.respilled > 0;
        cpu_layers += used[cb::kCpu] > 0;
        moved_layers += a.moved > 0;
    }
    // The random cases reach every branch.
    CHECK(moved_layers > 100);
    if (mode == wire::Mode::Cpu || tight) CHECK(cpu_layers > 10);
    if (tight) CHECK(respilled_layers > 100);
    else CHECK(respilled_layers == 0);
}

// The balanced plan never ends later than the owner rule the balancer replaces (#181's baseline),
// when the wire and the header see the same misses and no rank runs out of slots.
static void check_not_worse_than_owner() {
    Rng g(4242);
    const wire::Knobs bal = knobs_of(wire::Mode::Balanced);
    const wire::Knobs cpu = knobs_of(wire::Mode::Cpu);
    int strictly = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        Case c;
        make_case(g, &c, 96, false);
        for (int i = 0; i < c.n; ++i) { c.it[i].prefix_rank = -1; c.it[i].stripes = c.it[i].full_stripes; }
        c.lay.cpu_items = 0;
        c.lay.cpu_base_ns = 0;
        cb::Miss m[cb::kMaxItems];
        for (int i = 0; i < c.n; ++i) {
            m[i].expert = c.it[i].expert;
            m[i].tokens = c.it[i].tokens;
            m[i].stripes = c.it[i].full_stripes;
            m[i].owner = uint8_t(cb::owner_of(c.layer, c.it[i].expert));
            m[i].admissible = c.it[i].tokens >= 2;
        }
        cb::Params p;
        for (int r = 0; r < cb::kRanks; ++r) { p.base_ns[r] = c.lay.base_ns[r]; p.link_Bps[r] = c.lay.link_Bps[r]; }
        cb::Plan owner;
        const char* why = nullptr;
        CHECK(cb::plan_layer(p, c.layer, m, c.n, &owner, &why));
        wire::Result rb, rc;
        CHECK(wire::plan(bal, c.layer, c.it, c.n, c.lay, &rb));
        CHECK(wire::plan(cpu, c.layer, c.it, c.n, c.lay, &rc));
        CHECK(rb.makespan_ns <= owner.makespan_ns);
        CHECK(rc.makespan_ns <= rb.makespan_ns);
        strictly += rb.makespan_ns < owner.makespan_ns;
    }
    CHECK(strictly > 1000);
}

// Staging slots, by hand.
static void check_slots() {
    const wire::Knobs k = knobs_of(wire::Mode::Balanced);
    wire::Item it[20];
    for (int i = 0; i < 20; ++i) { it[i].expert = uint16_t(10 * i); it[i].tokens = 1; }
    wire::Layer lay;
    for (int r = 0; r < cb::kRanks; ++r) lay.slots_free[r] = 2;
    wire::Result res;
    CHECK(wire::plan(k, 3, it, 20, lay, &res));
    CHECK(res.items[0] == 2 && res.items[1] == 2 && res.items[2] == 2 && res.items[3] == 2);
    CHECK(res.items[cb::kCpu] == 12 && res.respilled >= 12);   // every rank full: the CPU teams, as inherited

    // A prefix on a rank with no slot left is not reused and the miss uploads its full width.
    wire::Item p[2];
    p[0].expert = 3; p[0].tokens = 2; p[0].full_stripes = 12; p[0].stripes = 4; p[0].prefix_rank = 0;
    p[1].expert = 5; p[1].tokens = 1; p[1].full_stripes = 6; p[1].stripes = 2; p[1].prefix_rank = 2;
    wire::Layer l2;
    l2.slots_free[0] = 0;
    CHECK(wire::plan(k, 3, p, 2, l2, &res));
    CHECK(!res.use_prefix[0] && res.site[0] != 0);
    CHECK(res.use_prefix[1] && res.site[1] == 2);
    // The reused prefix uploads only its 2 missing stripes (plus the first miss, if it landed there).
    const uint64_t own = cb::transfer_ns(2 * cb::kStripeB, cb::kDefaultLinkBps) +
                         (res.site[0] == 2 ? cb::transfer_ns(12 * cb::kStripeB, cb::kDefaultLinkBps) : 0);
    CHECK(res.finish_ns[2] == own);

    // A pinned prefix is never the one that leaves a full rank.
    wire::Item q[3];
    for (int i = 0; i < 3; ++i) { q[i].expert = uint16_t(100 + i); q[i].tokens = 3; q[i].prefix_rank = 1; q[i].stripes = 6; }
    wire::Layer l3;
    l3.slots_free[1] = 2;
    CHECK(wire::plan(k, 9, q, 3, l3, &res));
    CHECK(res.use_prefix[0] && res.use_prefix[1] && !res.use_prefix[2]);
    CHECK(res.site[0] == 1 && res.site[1] == 1 && res.site[2] != 1 && res.site[2] < cb::kCpu);
}

// The CPU share: 24 records a layer in all, and never a multi-position miss or a GPU-only one.
static void check_cpu_cap() {
    const wire::Knobs k = knobs_of(wire::Mode::Cpu);
    wire::Item it[64];
    for (int i = 0; i < 64; ++i) { it[i].expert = uint16_t(i); it[i].tokens = 1; }
    wire::Layer lay;
    for (int r = 0; r < cb::kRanks; ++r) { lay.base_ns[r] = 50000000; lay.slots_free[r] = 128; }   // slow ranks
    wire::Result res;
    for (int share : {0, 5, 23, 24, 40}) {
        lay.cpu_items = share;
        CHECK(wire::plan(k, 40, it, 64, lay, &res));
        const int want = share >= wire::kCpuCap ? 0 : wire::kCpuCap - share;
        CHECK(res.items[cb::kCpu] == want);
    }
    lay.cpu_items = 0;
    for (int i = 0; i < 64; ++i) it[i].gpu_only = i % 2 == 0;
    CHECK(wire::plan(k, 40, it, 64, lay, &res));
    for (int i = 0; i < 64; i += 2) CHECK(res.site[i] < cb::kCpu);
    for (int i = 0; i < 64; ++i) { it[i].gpu_only = false; it[i].tokens = 2; }
    CHECK(wire::plan(k, 40, it, 64, lay, &res));
    CHECK(res.items[cb::kCpu] == 0);
    // Balanced mode never uses the CPU, however slow the ranks.
    for (int i = 0; i < 64; ++i) it[i].tokens = 1;
    CHECK(wire::plan(knobs_of(wire::Mode::Balanced), 40, it, 64, lay, &res));
    CHECK(res.items[cb::kCpu] == 0);
}

// k31_exact_sum.h: a GPU rank's expert rows go into its own fixed-point buffer and the host adds
// the buffers in rank order. The total must have the same bits for the owner placement and for
// every balanced plan; the same rows summed in float are shown to depend on placement.
static constexpr int kDim = 96;
static float row_value(int layer, int expert, int d) {
    const uint64_t h = cb::mix64((uint64_t(layer) << 40) ^ (uint64_t(expert) << 16) ^ uint64_t(d));
    const float mant = float(h & 0xFFFFFF) / float(1 << 24) - 0.5f;
    const int shift = int((h >> 32) % 16);   // magnitudes from 2^-12 to 2^3
    return mant * float(1 << shift) / 4096.0f;
}

static void sum_exact(int layer, const wire::Item* it, int n, const int8_t* site, float* out) {
    long long cells[cb::kRanks][kDim] = {};
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < kDim; ++d) cells[site[i]][d] += k31_exact_sum::to_fixed(row_value(layer, it[i].expert, d)).fixed;
    long long total[kDim] = {};
    for (int r = 0; r < cb::kRanks; ++r) k31_exact_sum::add_cells(total, cells[r], kDim);
    k31_exact_sum::finish(out, total, kDim);
}

static void sum_float(int layer, const wire::Item* it, int n, const int8_t* site, float* out) {
    float rank[cb::kRanks][kDim] = {};
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < kDim; ++d) rank[site[i]][d] += row_value(layer, it[i].expert, d);
    for (int d = 0; d < kDim; ++d) {
        out[d] = 0.0f;
        for (int r = 0; r < cb::kRanks; ++r) out[d] += rank[r][d];
    }
}

static void check_exact_sum_invariance() {
    Rng g(9001);
    const wire::Knobs k = knobs_of(wire::Mode::Balanced);   // the only mode left under EXACT_SUM=1
    int float_differs = 0, layers = 0;
    for (int trial = 0; trial < 400; ++trial) {
        Case c;
        make_case(g, &c, 128, trial % 2 == 1);
        c.lay.cpu_items = 0;
        for (int r = 0; r < cb::kRanks; ++r) c.lay.slots_free[r] = cb::kMaxItems;
        wire::Result res;
        if (!wire::plan(k, c.layer, c.it, c.n, c.lay, &res)) { CHECK(false); continue; }
        int8_t owner[cb::kMaxItems];
        for (int i = 0; i < c.n; ++i) {
            CHECK(res.site[i] < cb::kCpu);
            owner[i] = int8_t(c.it[i].prefix_rank >= 0 ? c.it[i].prefix_rank : cb::owner_of(c.layer, c.it[i].expert));
        }
        float a[kDim], b[kDim], fa[kDim], fb[kDim];
        sum_exact(c.layer, c.it, c.n, owner, a);
        sum_exact(c.layer, c.it, c.n, res.site, b);
        CHECK(std::memcmp(a, b, sizeof a) == 0);
        sum_float(c.layer, c.it, c.n, owner, fa);
        sum_float(c.layer, c.it, c.n, res.site, fb);
        float_differs += std::memcmp(fa, fb, sizeof fa) != 0;
        ++layers;
    }
    CHECK(layers == 400);
    CHECK(float_differs > 100);   // the check is sensitive: plain float sums move with placement
}

// No plan allocates, and planning is safe from four threads at once.
static void check_no_heap_and_threads() {
    Case cases[64];
    Rng g(31337);
    for (auto& c : cases) make_case(g, &c, 128, false);
    const wire::Knobs k = knobs_of(wire::Mode::Cpu);
    wire::Result ref[64];
    const long before = g_news.load();
    for (int i = 0; i < 64; ++i) {
        CHECK(wire::plan(k, cases[i].layer, cases[i].it, cases[i].n, cases[i].lay, &ref[i]));
    }
    CHECK(g_news.load() == before);
    std::atomic<int> mismatches{0};
    auto worker = [&](int tid) {
        for (int rep = 0; rep < 50; ++rep) {
            for (int i = tid; i < 64; i += 4) {
                wire::Result r;
                if (!wire::plan(k, cases[i].layer, cases[i].it, cases[i].n, cases[i].lay, &r) ||
                    std::memcmp(r.site, ref[i].site, size_t(cases[i].n)) != 0 || r.makespan_ns != ref[i].makespan_ns)
                    mismatches.fetch_add(1);
            }
        }
    };
    std::thread t0(worker, 0), t1(worker, 1), t2(worker, 2), t3(worker, 3);
    t0.join(); t1.join(); t2.join(); t3.join();
    CHECK(mismatches.load() == 0);
}

int main(int argc, char** argv) {
    if (argc > 1) return replay_main(argc, argv);
    check_switches();
    check_refusals();
    check_invariants(wire::Mode::Balanced, false);
    check_invariants(wire::Mode::Cpu, false);
    check_invariants(wire::Mode::Balanced, true);
    check_invariants(wire::Mode::Cpu, true);
    check_not_worse_than_owner();
    check_slots();
    check_cpu_cap();
    check_exact_sum_invariance();
    check_no_heap_and_threads();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
