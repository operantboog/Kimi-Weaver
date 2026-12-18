// Host checks for csrc/k31_hetero_slot_override.hpp. No card is opened.
//
//   hetero-slot-override-fixture                      unit checks; prints "checks=N failed=0"
//   hetero-slot-override-fixture --describe FILE      one line a plan text in FILE (OK ..., OFF, R <why>),
//                                                     the same bytes review/kimi-live-hetero-profile/slot_plan.py prints
//   hetero-slot-override-fixture --admit FILE MIB,..  the plan of an env file admitted against each card's free MiB
//
// The unit checks cover: the off forms; a valid plan; every single-byte change and every prefix of
// a valid plan (none may parse); fixed malformed plans with their reasons; the spread of each band;
// equality with k31_mixed_arena::layer_budget() for a one-band plan; admit() at its exact boundary;
// the certified live plans against the snapshot they were sized on; no heap allocation inside the
// header's calls; and four threads reading one plan against a one-thread run.
#include "k31_hetero_slot_override.hpp"
#include "k31_mixed_arena.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>

namespace hso = k31_hetero_slot_override;

static std::atomic<long> g_allocs{0};
static std::atomic<bool> g_count{false};

void* operator new(std::size_t n) {
    if (g_count.load(std::memory_order_relaxed)) g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static long g_checks = 0, g_failed = 0;

static void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAILED line %d: %s\n", line, what);
    }
}
#define CHECK(x) check((x), #x, __LINE__)

static constexpr uint64_t kRecordB = 8515584ull;   // (B) K31_EXP_BYTES
static constexpr uint64_t kMiB = 1ull << 20;

// The plan text, as slot_plan.py emit() writes it.
static int emit(char* out, std::size_t cap, int layers, const int* bands, int nb, const uint32_t (*slots)[hso::kMaxBands], int ranks,
                const uint32_t* reserve) {
    char body[560];
    int n = std::snprintf(body, sizeof(body), "k31hso1:layers=%d:bands=", layers);
    for (int b = 0; b < nb; ++b) n += std::snprintf(body + n, sizeof(body) - n, b ? ",%d" : "%d", bands[b]);
    n += std::snprintf(body + n, sizeof(body) - n, ":slots=");
    for (int r = 0; r < ranks; ++r) {
        for (int b = 0; b < nb; ++b) n += std::snprintf(body + n, sizeof(body) - n, b ? ",%u" : (r ? "/%u" : "%u"), slots[r][b]);
    }
    n += std::snprintf(body + n, sizeof(body) - n, ":reserve_mib=");
    for (int r = 0; r < ranks; ++r) n += std::snprintf(body + n, sizeof(body) - n, r ? ",%u" : "%u", reserve[r]);
    return std::snprintf(out, cap, "%s:fnv=%016llx", body, (unsigned long long)hso::fnv1a64(body, std::size_t(n)));
}

static uint64_t spread_digest(const hso::Plan& p) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int r = 0; r < p.ranks; ++r) {
        for (int layer = 1; layer <= p.layers; ++layer) {
            h ^= uint64_t(uint32_t(hso::layer_slots(p, r, layer)));
            h *= 0x100000001b3ull;
        }
    }
    return h;
}

static void describe(const char* text, char* out, std::size_t cap) {
    hso::Plan p;
    const hso::Parsed st = hso::parse(text, 4, 92, p);
    if (st.status == hso::Status::kOff) { std::snprintf(out, cap, "OFF"); return; }
    if (st.status == hso::Status::kRefused) { std::snprintf(out, cap, "R %s", st.why); return; }
    int n = std::snprintf(out, cap, "OK layers=%d bands=", p.layers);
    for (int b = 0; b < p.bands; ++b) n += std::snprintf(out + n, cap - n, b ? ",%d" : "%d", p.band_len[b]);
    n += std::snprintf(out + n, cap - n, " totals=");
    for (int r = 0; r < p.ranks; ++r) n += std::snprintf(out + n, cap - n, r ? ",%u" : "%u", p.rank_total[r]);
    n += std::snprintf(out + n, cap - n, " reserve_mib=");
    for (int r = 0; r < p.ranks; ++r) n += std::snprintf(out + n, cap - n, r ? ",%u" : "%u", p.reserve_mib[r]);
    std::snprintf(out + n, cap - n, " fnv=%016llx spread=%016llx", (unsigned long long)p.fnv, (unsigned long long)spread_digest(p));
}

// The live certified plan (A): #154's plan of the iq2-iq2-none-d4 profile on the live capture,
// sized on the decode snapshot (C).
static const int kLiveBands[3] = {30, 31, 31};
static const uint32_t kLiveSlots[4][hso::kMaxBands] = {{444, 438, 444}, {457, 446, 457}, {429, 422, 411}, {280, 241, 200}};
static const uint32_t kBaseSlots[4][hso::kMaxBands] = {{435, 419, 390}, {443, 430, 405}, {418, 402, 360}, {237, 193, 161}};
static const uint32_t kLiveReserve[4] = {1460, 1496, 2688, 4739};
static const uint64_t kAvailMiB[4] = {12230, 12544, 12938, 10600};   // (C) arena-time free, after staging
static const uint64_t kHotB[4] = {10593386496ull, 10882916352ull, 10048389120ull, 5032710144ull};  // (C) as launched
static const uint64_t kDecodeFreeMiB[4] = {1180, 1182, 1180, 1574};  // (C) free at decode

static void unit_checks() {
    hso::Plan p;
    // Off forms.
    const char* offs[] = {nullptr, "", "0", "off"};
    for (const char* t : offs) {
        p.on = true;
        CHECK(hso::parse(t, 4, 92, p).status == hso::Status::kOff && !p.on);
    }
    const char* not_off[] = {"OFF", "1", " off", "off ", "00", "no", "false"};
    for (const char* t : not_off) CHECK(hso::parse(t, 4, 92, p).status == hso::Status::kRefused && !p.on);

    // The live plan.
    char live[600];
    emit(live, sizeof(live), 92, kLiveBands, 3, kLiveSlots, 4, kLiveReserve);
    CHECK(std::strcmp(live, "k31hso1:layers=92:bands=30,31,31:slots=444,438,444/457,446,457/429,422,411/280,241,200:"
                            "reserve_mib=1460,1496,2688,4739:fnv=2f9c774bdb6f596f") == 0);
    hso::Parsed st = hso::parse(live, 4, 92, p);
    CHECK(st.status == hso::Status::kOk && p.on && std::strcmp(st.why, "ok") == 0);
    CHECK(p.layers == 92 && p.bands == 3 && p.ranks == 4);
    CHECK(p.band_first[0] == 1 && p.band_first[1] == 31 && p.band_first[2] == 62);
    const uint32_t totals[4] = {1326, 1360, 1262, 721};
    for (int r = 0; r < 4; ++r) {
        CHECK(p.rank_total[r] == totals[r] && p.reserve_mib[r] == kLiveReserve[r]);
        for (int b = 0; b < 3; ++b) CHECK(p.slots[r][b] == kLiveSlots[r][b]);
    }
    // The engine's count must match.
    hso::Plan q;
    CHECK(hso::parse(live, 3, 92, q).status == hso::Status::kRefused && !q.on);
    CHECK(hso::parse(live, 4, 91, q).status == hso::Status::kRefused && !q.on);
    CHECK(hso::parse(live, 0, 92, q).status == hso::Status::kRefused);
    CHECK(hso::parse(live, 4, 129, q).status == hso::Status::kRefused);

    // Every band's layers add up to its total, and band_of() agrees with the bands.
    for (int r = 0; r < 4; ++r) {
        for (int b = 0; b < 3; ++b) {
            long sum = 0;
            for (int layer = p.band_first[b]; layer < p.band_first[b] + p.band_len[b]; ++layer) {
                const int s = hso::layer_slots(p, r, layer);
                CHECK(s >= 0);
                CHECK(s == int(kLiveSlots[r][b] / uint32_t(p.band_len[b])) || s == int(kLiveSlots[r][b] / uint32_t(p.band_len[b])) + 1);
                CHECK(hso::band_of(p, layer) == b);
                sum += s;
            }
            CHECK(sum == long(kLiveSlots[r][b]));
        }
    }
    CHECK(hso::layer_slots(p, 0, 0) == -1 && hso::layer_slots(p, 0, 93) == -1 && hso::layer_slots(p, 4, 1) == -1 && hso::layer_slots(p, -1, 1) == -1);
    CHECK(hso::band_of(p, 0) == -1 && hso::band_of(p, 93) == -1);
    CHECK(hso::layer_slots(hso::Plan{}, 0, 1) == -1);

    // A one-band plan reproduces the engine's present spread exactly.
    const uint32_t fulls[] = {0, 1, 91, 92, 93, 183, 591, 1180, 1244, 1278, 1326, 4096};
    for (uint32_t full : fulls) {
        const int one[1] = {92};
        uint32_t s1[4][hso::kMaxBands] = {{full}, {full}, {full}, {full}};
        const uint32_t res[4] = {512, 512, 512, 512};
        char t[600];
        emit(t, sizeof(t), 92, one, 1, s1, 4, res);
        hso::Plan o;
        CHECK(hso::parse(t, 4, 92, o).status == hso::Status::kOk);
        for (int g = 0; g < 4; ++g) {
            for (int il = 1; il <= 92; ++il) {
                CHECK(k31_mixed_arena::full_width * hso::layer_slots(o, g, il) == k31_mixed_arena::layer_budget(int(full), il, g, 92));
            }
        }
    }

    // Every prefix of the live plan is refused, and so is every single-byte change.
    const std::size_t len = std::strlen(live);
    for (std::size_t k = 1; k < len; ++k) {
        char t[600];
        std::memcpy(t, live, k);
        t[k] = '\0';
        hso::Plan o;
        o.on = true;
        CHECK(hso::parse(t, 4, 92, o).status == hso::Status::kRefused && !o.on);
    }
    const char alphabet[] = "0123456789abcdefk;=,/ -+.xA";
    long changes = 0;
    for (std::size_t k = 0; k < len; ++k) {
        for (const char* a = alphabet; *a; ++a) {
            if (*a == live[k]) continue;
            char t[600];
            std::memcpy(t, live, len + 1);
            t[k] = *a;
            hso::Plan o;
            const hso::Parsed r = hso::parse(t, 4, 92, o);
            ++changes;
            if (r.status != hso::Status::kRefused || o.on) check(false, "a single-byte change parsed", __LINE__);
        }
    }
    CHECK(changes > 2000);

    // Fixed malformed plans and their reasons (the fnv is right where the reason is not the fnv).
    struct Bad { const char* body; const char* why; };
    const Bad bad[] = {
        {"k31hso2;layers=92:bands=92:slots=1/1/1/1:reserve_mib=512,512,512,512", "the plan does not start with k31hso1:layers="},
        {"k31hso1:layers=092:bands=92:slots=1/1/1/1:reserve_mib=512,512,512,512", "layers is not a canonical number in 1..128"},
        {"k31hso1:layers=91:bands=91:slots=1/1/1/1:reserve_mib=512,512,512,512", "layers is not the engine's layer count"},
        {"k31hso1:layers=92:slots=1/1/1/1:reserve_mib=512,512,512,512", "bands is missing"},
        {"k31hso1:layers=92:bands=20,20,20,20,12:slots=1,1,1,1,1/1,1,1,1,1/1,1,1,1,1/1,1,1,1,1:reserve_mib=512,512,512,512", "more than 4 bands"},
        {"k31hso1:layers=92:bands=0,92:slots=1,1/1,1/1,1/1,1:reserve_mib=512,512,512,512", "a band is not a canonical number in 1..128"},
        {"k31hso1:layers=92:bands=30,31,30:slots=1,1,1/1,1,1/1,1,1/1,1,1:reserve_mib=512,512,512,512", "the bands do not add up to layers"},
        {"k31hso1:layers=92:bands=92:reserve_mib=512,512,512,512", "slots is missing"},
        {"k31hso1:layers=92:bands=30,62:slots=1/1/1/1:reserve_mib=512,512,512,512", "a rank does not have one slot count a band"},
        {"k31hso1:layers=92:bands=92:slots=4097/1/1/1:reserve_mib=512,512,512,512", "a slot count is not a canonical number in 0..4096"},
        {"k31hso1:layers=92:bands=92:slots=-1/1/1/1:reserve_mib=512,512,512,512", "a slot count is not a canonical number in 0..4096"},
        {"k31hso1:layers=92:bands=46,46:slots=2048,2049/1,1/1,1/1,1:reserve_mib=512,512,512,512", "a rank has more than 4096 slots"},
        {"k31hso1:layers=92:bands=92:slots=1/1/1/1/1/1/1/1/1:reserve_mib=512,512,512,512", "more than 8 ranks"},
        {"k31hso1:layers=92:bands=92:slots=1/1/1:reserve_mib=512,512,512", "the plan's rank count is not the engine's"},
        {"k31hso1:layers=92:bands=92:slots=1/1/1/1:reserve=512,512,512,512", "reserve_mib is missing"},
        {"k31hso1:layers=92:bands=92:slots=1/1/1/1:reserve_mib=512,512,512", "reserve_mib does not have one value a rank"},
        {"k31hso1:layers=92:bands=92:slots=1/1/1/1:reserve_mib=511,512,512,512", "a reserve is not a canonical number in 512..1048576"},
        {"k31hso1:layers=92:bands=92:slots=1/1/1/1:reserve_mib=512,512,512,1048577", "a reserve is not a canonical number in 512..1048576"},
        {"k31hso1:layers=92:bands=92:slots=1/1/1/1:reserve_mib=512,512,512,512,512", "fnv is missing or a field has extra values"},
        {"k31hso1:layers=92:bands=92:slots=1 /1/1/1:reserve_mib=512,512,512,512", "the plan's rank count is not the engine's"},
    };
    for (const Bad& b : bad) {
        char t[700];
        std::snprintf(t, sizeof(t), "%s:fnv=%016llx", b.body, (unsigned long long)hso::fnv1a64(b.body, std::strlen(b.body)));
        hso::Plan o;
        const hso::Parsed r = hso::parse(t, 4, 92, o);
        check(r.status == hso::Status::kRefused && !o.on && std::strcmp(r.why, b.why) == 0, b.body, __LINE__);
    }
    {
        char t[700];
        std::snprintf(t, sizeof(t), "%s:fnv=0000000000000000", "k31hso1:layers=92:bands=92:slots=1/1/1/1:reserve_mib=512,512,512,512");
        CHECK(std::strcmp(hso::parse(t, 4, 92, p).why, "fnv does not match the plan") == 0);
        std::snprintf(t, sizeof(t), "%sX", live);
        CHECK(std::strcmp(hso::parse(t, 4, 92, p).why, "bytes follow the fnv field") == 0);
        std::strcpy(t, live);
        for (char* c = t + std::strlen(t) - 16; *c; ++c) if (*c >= 'a' && *c <= 'f') *c = char(*c - 'a' + 'A');
        CHECK(std::strcmp(hso::parse(t, 4, 92, p).why, "fnv is not 16 lowercase hex digits") == 0);
        static char longer[1200];
        std::memset(longer, '1', 1100);
        longer[1100] = '\0';
        CHECK(std::strcmp(hso::parse(longer, 4, 92, p).why, "the plan is longer than 512 bytes") == 0 && !p.on);
    }

    // admit() at its exact boundary.
    CHECK(hso::parse(live, 4, 92, p).status == hso::Status::kOk);
    for (int r = 0; r < 4; ++r) {
        const uint64_t need = uint64_t(totals[r]) * kRecordB + (uint64_t(kLiveReserve[r]) << 20);
        hso::Admission a = hso::admit(p, r, need, kRecordB);
        CHECK(a.ok && a.slots == totals[r] && a.need_B == need && a.free_after_B == (uint64_t(kLiveReserve[r]) << 20));
        a = hso::admit(p, r, need - 1, kRecordB);
        CHECK(!a.ok && a.slots == 0 && a.need_B == need && a.free_after_B == 0);
        CHECK(!hso::admit(p, r, UINT64_MAX, 0).ok && !hso::admit(p, r, UINT64_MAX, (1ull << 32) + 1).ok);
        CHECK(hso::admit(p, r, UINT64_MAX, 1ull << 32).ok);
        // The certified plan admits on the arena-time snapshot it was sized on, and leaves each card
        // at or above the 512 MiB floor at decode (C).
        a = hso::admit(p, r, kAvailMiB[r] << 20, kRecordB);
        CHECK(a.ok);
        const int64_t after_arena = int64_t(kAvailMiB[r] << 20) - int64_t(kHotB[r]) - int64_t(kDecodeFreeMiB[r] << 20);
        CHECK(int64_t(a.free_after_B) - after_arena >= int64_t(512 * kMiB));
        // It does not admit when the card has 64 MiB less free than at certification.
        CHECK(!hso::admit(p, r, (kAvailMiB[r] - 64) << 20, kRecordB).ok);
    }
    CHECK(!hso::admit(p, 4, UINT64_MAX, kRecordB).ok && !hso::admit(p, -1, UINT64_MAX, kRecordB).ok);
    CHECK(!hso::admit(hso::Plan{}, 0, UINT64_MAX, kRecordB).ok);
    // The as-launched (baseline) plan has the same reserves and fewer slots: the reclaim is the difference.
    {
        char t[600];
        emit(t, sizeof(t), 92, kLiveBands, 3, kBaseSlots, 4, kLiveReserve);
        hso::Plan b;
        CHECK(hso::parse(t, 4, 92, b).status == hso::Status::kOk);
        const uint32_t base[4] = {1244, 1278, 1180, 591};
        uint32_t extra = 0;
        for (int r = 0; r < 4; ++r) {
            CHECK(b.rank_total[r] == base[r] && uint64_t(base[r]) * kRecordB == kHotB[r]);
            CHECK(hso::admit(b, r, kAvailMiB[r] << 20, kRecordB).ok);
            extra += p.rank_total[r] - b.rank_total[r];
        }
        CHECK(extra == 376);
    }

    // No heap inside the header's calls.
    g_allocs = 0;
    g_count = true;
    long sink = 0;
    for (int i = 0; i < 64; ++i) {
        hso::Plan o;
        sink += long(hso::parse(live, 4, 92, o).status);
        sink += hso::layer_slots(o, i & 3, 1 + i % 92) + hso::band_of(o, 1 + i % 92);
        sink += long(hso::admit(o, i & 3, kAvailMiB[i & 3] << 20, kRecordB).ok);
        sink += long(hso::parse("k31hso1:layers=92", 4, 92, o).status);
        sink += long(hso::from_env(4, 92, o).status);
    }
    g_count = false;
    CHECK(g_allocs.load() == 0 && sink != 0);
}

// Four threads read one plan (and parse their own) and must equal a one-thread run.
static void thread_checks() {
    char live[600];
    emit(live, sizeof(live), 92, kLiveBands, 3, kLiveSlots, 4, kLiveReserve);
    hso::Plan shared;
    CHECK(hso::parse(live, 4, 92, shared).status == hso::Status::kOk);
    auto work = [&](int seed) {
        uint64_t h = uint64_t(seed);
        for (int rep = 0; rep < 200; ++rep) {
            hso::Plan own;
            h = h * 31 + uint64_t(hso::parse(live, 4, 92, own).status);
            for (int r = 0; r < 4; ++r) {
                for (int layer = 1; layer <= 92; ++layer) h = h * 1099511628211ull + uint64_t(hso::layer_slots(shared, r, layer) + hso::layer_slots(own, r, layer));
                const hso::Admission a = hso::admit(shared, r, kAvailMiB[r] << 20, kRecordB);
                h = h * 1099511628211ull + a.free_after_B + a.slots;
            }
        }
        return h;
    };
    uint64_t one[4], many[4];
    for (int t = 0; t < 4; ++t) one[t] = work(t);
    std::thread th[4];
    for (int t = 0; t < 4; ++t) th[t] = std::thread([&, t] { many[t] = work(t); });
    for (auto& t : th) t.join();
    for (int t = 0; t < 4; ++t) CHECK(one[t] == many[t]);
}

static bool read_file(const char* path, char* buf, std::size_t cap, std::size_t* len) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    *len = std::fread(buf, 1, cap - 1, f);
    const bool more = std::fgetc(f) != EOF;
    std::fclose(f);
    buf[*len] = '\0';
    return !more;
}

static int describe_main(const char* path) {
    static char buf[1 << 20];
    std::size_t len = 0;
    if (!read_file(path, buf, sizeof(buf), &len)) { std::fprintf(stderr, "cannot read %s\n", path); return 2; }
    char* line = buf;
    for (std::size_t i = 0; i < len; ++i) {
        if (buf[i] != '\n') continue;
        buf[i] = '\0';
        char out[1024];
        describe(line, out, sizeof(out));
        std::printf("%s\n", out);
        line = buf + i + 1;
    }
    return 0;
}

static int admit_main(const char* path, const char* mibs) {
    static char buf[1 << 16];
    std::size_t len = 0;
    if (!read_file(path, buf, sizeof(buf), &len)) { std::fprintf(stderr, "cannot read %s\n", path); return 2; }
    uint64_t mib[hso::kMaxRanks] = {};
    int ranks = 0;
    for (const char* s = mibs; *s && ranks < hso::kMaxRanks;) {
        char* e = nullptr;
        mib[ranks++] = std::strtoull(s, &e, 10);
        s = *e == ',' ? e + 1 : e;
    }
    const char* key = "K31_STRATA_HETERO_SLOT_PLAN=";
    const std::size_t kl = std::strlen(key);
    const char* text = nullptr;
    int found = 0;
    char* line = buf;
    for (std::size_t i = 0; i <= len; ++i) {
        if (i < len && buf[i] != '\n') continue;
        buf[i] = '\0';
        if (std::strncmp(line, key, kl) == 0) { text = line + kl; ++found; }
        line = buf + i + 1;
    }
    if (found > 1) { std::printf("R the env file sets the plan twice\n"); return 0; }
    hso::Plan p;
    const hso::Parsed st = hso::parse(text, ranks, 92, p);
    if (st.status == hso::Status::kOff) { std::printf("OFF\n"); return 0; }
    if (st.status == hso::Status::kRefused) { std::printf("R %s\n", st.why); return 0; }
    for (int r = 0; r < ranks; ++r) {
        const hso::Admission a = hso::admit(p, r, mib[r] << 20, kRecordB);
        std::printf("A %d ok=%d slots=%u need_B=%llu free_after_B=%llu why=%s\n", r, int(a.ok), a.slots, (unsigned long long)a.need_B,
                    (unsigned long long)a.free_after_B, a.why);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--describe") == 0) return describe_main(argv[2]);
    if (argc == 4 && std::strcmp(argv[1], "--admit") == 0) return admit_main(argv[2], argv[3]);
    if (argc != 1) { std::fprintf(stderr, "usage: %s [--describe FILE | --admit ENVFILE MIB,MIB,...]\n", argv[0]); return 2; }
    unit_checks();
    thread_checks();
    std::printf("checks=%ld failed=%ld\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
