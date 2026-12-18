// Host checks for the order-independent expert sum and the saved copy calibration.
// Build: c++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Icsrc tests/exact-sum-fixture.cpp
#include "k31_exact_sum.h"
#include "k31_h2d_calibration.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace xs = k31_exact_sum;
namespace cal = k31_h2d_calibration;

static uint32_t bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Terms shaped like expert outputs: mixed signs, a wide spread of magnitudes.
static std::vector<float> draw_terms(std::mt19937_64& rng, int count) {
    std::normal_distribution<float> normal(0.f, 1.f);
    std::uniform_int_distribution<int> exponent(-10, 6);
    std::vector<float> terms(count);
    for (float& term : terms) term = std::ldexp(normal(rng), exponent(rng));
    return terms;
}

static float float_sum(const std::vector<float>& terms) {
    float sum = 0.f;
    for (float term : terms) sum += term;
    return sum;
}

// What the engine does: each rank adds its own terms, then the host adds the ranks.
static float partitioned_fixed_sum(const std::vector<float>& terms, const std::vector<int>& rank_of, int ranks,
                                   bool floats_on_cpu = false) {
    std::vector<long long> rank_sum(ranks, 0);
    for (size_t i = 0; i < terms.size(); ++i) rank_sum[rank_of[i]] += xs::to_fixed(terms[i]).fixed;
    long long total = 0;
    for (int r = 0; r < ranks; ++r) xs::add_cells(&total, &rank_sum[r], 1);
    if (floats_on_cpu) {
        const float zero = 0.f;
        CHECK(xs::add_floats(&total, &zero, 1) == 0);
    }
    float out;
    xs::finish(&out, &total, 1);
    return out;
}

static float partitioned_float_sum(const std::vector<float>& terms, const std::vector<int>& rank_of, int ranks) {
    std::vector<float> rank_sum(ranks, 0.f);
    for (size_t i = 0; i < terms.size(); ++i) rank_sum[rank_of[i]] += terms[i];
    float total = 0.f;
    for (int r = 0; r < ranks; ++r) total += rank_sum[r];
    return total;
}

static void test_conversion() {
    // Exact for anything with no bits below 2^-36.
    for (float v : {0.f, -0.f, 1.f, -1.f, 0.5f, 3.25f, 1234.5678f, -4194303.5f, 0x1p-12f, 0x1.fffffep-12f, 0x1.fffffep21f}) {
        const xs::Term term = xs::to_fixed(v);
        CHECK(!term.clamped);
        CHECK(xs::to_float(term.fixed) == v);
    }
    // Ties go to the even neighbour, in both directions.
    CHECK(xs::to_fixed(0x1p-37f).fixed == 0);        // 0.5 units
    CHECK(xs::to_fixed(0x1.8p-36f).fixed == 2);      // 1.5 units
    CHECK(xs::to_fixed(0x1.4p-35f).fixed == 2);      // 2.5 units
    CHECK(xs::to_fixed(-0x1p-37f).fixed == 0);
    CHECK(xs::to_fixed(-0x1.8p-36f).fixed == -2);
    CHECK(xs::to_fixed(0x1.2p-36f).fixed == 1);      // 1.125 units
    CHECK(xs::to_fixed(-0x1.cp-36f).fixed == -2);    // -1.75 units
    CHECK(xs::to_fixed(std::numeric_limits<float>::denorm_min()).fixed == 0);
    // Outside the range, and not finite: clamped and counted.
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(xs::to_fixed(0x1p22f).clamped && xs::to_fixed(0x1p22f).fixed == xs::kTermLimitFixed);
    CHECK(xs::to_fixed(-0x1p22f).clamped && xs::to_fixed(-0x1p22f).fixed == -xs::kTermLimitFixed);
    CHECK(xs::to_fixed(inf).clamped && xs::to_fixed(inf).fixed == xs::kTermLimitFixed);
    CHECK(xs::to_fixed(-inf).clamped && xs::to_fixed(-inf).fixed == -xs::kTermLimitFixed);
    CHECK(xs::to_fixed(std::numeric_limits<float>::quiet_NaN()).clamped);
    CHECK(xs::to_fixed(std::numeric_limits<float>::quiet_NaN()).fixed == 0);
    // Sixteen clamped terms still fit.
    long long worst = 0;
    for (int i = 0; i < xs::kMaxTermsWithoutOverflow; ++i) worst += xs::kTermLimitFixed;
    CHECK(worst > 0 && worst == (1LL << 62));
}

struct OrderResult {
    int cases = 0;
    int float_changed = 0;
    int float_partition_changed = 0;
};

static OrderResult test_order_and_partition() {
    std::mt19937_64 rng(20261212);
    OrderResult result;
    for (int trial = 0; trial < 4000; ++trial) {
        const int count = 2 + int(rng() % 15); // up to the 16 routed experts of one token
        std::vector<float> terms = draw_terms(rng, count);
        std::vector<int> rank_of(count, 0);
        const float fixed_reference = partitioned_fixed_sum(terms, rank_of, 1);
        const float float_reference = float_sum(terms);

        // The fixed sum is the correctly rounded exact sum whenever no term has bits below 2^-36.
        // (Sixteen 24-bit terms between 2^-36 and 2^7 fit a long double's 64-bit significand.)
        bool representable = true;
        long double exact = 0;
        for (float term : terms) {
            representable &= xs::to_float(xs::to_fixed(term).fixed) == term;
            exact += (long double)term;
        }
        if (representable) CHECK(bits(fixed_reference) == bits((float)exact));

        bool float_differs = false, float_partition_differs = false;
        for (int shuffle = 0; shuffle < 12; ++shuffle) {
            std::vector<size_t> order(count);
            for (int i = 0; i < count; ++i) order[i] = i;
            std::shuffle(order.begin(), order.end(), rng);
            std::vector<float> permuted(count);
            for (int i = 0; i < count; ++i) permuted[i] = terms[order[i]];
            const int ranks = 1 + int(rng() % 4);
            for (int& rank : rank_of) rank = int(rng() % ranks);

            CHECK(bits(partitioned_fixed_sum(permuted, rank_of, ranks)) == bits(fixed_reference));
            CHECK(bits(partitioned_fixed_sum(permuted, rank_of, ranks, true)) == bits(fixed_reference));
            float_differs |= bits(float_sum(permuted)) != bits(float_reference);
            float_partition_differs |= bits(partitioned_float_sum(terms, rank_of, ranks)) != bits(float_reference);
        }
        ++result.cases;
        result.float_changed += float_differs;
        result.float_partition_changed += float_partition_differs;
    }
    // The float sum does depend on order and on the rank split: this is the behaviour being removed.
    CHECK(result.float_changed > result.cases / 4);
    CHECK(result.float_partition_changed > result.cases / 4);
    return result;
}

// The device adds with atomicAdd from two streams. Threads racing on one cell stand in for that.
static void test_concurrent_adds() {
    std::mt19937_64 rng(7);
    constexpr int kCells = 64, kThreads = 8, kTermsPerThread = 2;
    std::vector<float> terms = draw_terms(rng, kCells * kThreads * kTermsPerThread);
    std::vector<long long> expected(kCells, 0);
    for (size_t i = 0; i < terms.size(); ++i) expected[i % kCells] += xs::to_fixed(terms[i]).fixed;

    for (int round = 0; round < 20; ++round) {
        std::vector<std::atomic<unsigned long long>> cells(xs::kHeaderCells + kCells);
        for (auto& cell : cells) cell.store(0);
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                // Each thread walks its share in a different direction.
                const size_t n = terms.size();
                for (size_t k = 0; k < n; ++k) {
                    const size_t i = (t % 2) ? n - 1 - k : k;
                    if (int(i / kCells) % kThreads != t) continue;
                    const xs::Term term = xs::to_fixed(terms[i]);
                    cells[xs::kHeaderCells + i % kCells].fetch_add((unsigned long long)term.fixed);
                    if (term.clamped) cells[0].fetch_add(1);
                }
            });
        }
        for (auto& thread : threads) thread.join();
        CHECK(cells[0].load() == 0);
        for (int c = 0; c < kCells; ++c) CHECK((long long)cells[xs::kHeaderCells + c].load() == expected[c]);
    }
}

static void test_clamp_count() {
    const float parts[4] = {1.5f, std::numeric_limits<float>::quiet_NaN(), 0x1p30f, -2.f};
    long long total[4] = {0, 0, 0, 0};
    CHECK(xs::add_floats(total, parts, 4) == 2);
    float out[4];
    xs::finish(out, total, 4);
    CHECK(out[0] == 1.5f && out[1] == 0.f && out[2] == 0x1p22f && out[3] == -2.f);
}

static cal::Table sample_table() {
    cal::Table table;
    table.n_ranks = 4;
    const char* pci[4] = {"0000:01:00.0", "0000:41:00.0", "0000:81:00.0", "0000:c1:00.0"};
    for (int g = 0; g < 4; ++g) {
        table.pci[g] = pci[g];
        table.solo[g] = {1850.25 + g, 0.0241 + 0.0003 * g, 310.5 - g};
        table.all[g] = {2100.125 + g, 0.0229 - 0.0001 * g, 512.0 + g};
    }
    table.all_wall = {2400.0, 0.0907, 640.75};
    cal::Bridge bridge;
    bridge.ranks = {1, 3};
    bridge.per_rank[1] = {1900.5, 0.0188, 400.0};
    bridge.per_rank[3] = {1910.5, 0.0186, 410.0};
    bridge.wall = {2000.0, 0.0371, 450.0};
    table.bridges.push_back(bridge);
    return table;
}

static void test_calibration_round_trip() {
    const cal::Table table = sample_table();
    const std::string text = cal::serialize(table);
    cal::Table loaded;
    std::string error;
    CHECK(cal::parse(text, loaded, error));
    CHECK(cal::serialize(loaded) == text);
    CHECK(cal::digest(cal::serialize(loaded)) == cal::digest(text));
    CHECK(loaded.n_ranks == 4 && loaded.bridges.size() == 1 && loaded.bridges[0].ranks == std::vector<int>({1, 3}));
    for (int g = 0; g < 4; ++g) {
        // Bit-for-bit: the placement score must not move after a reload.
        CHECK(std::memcmp(&loaded.solo[g], &table.solo[g], sizeof(cal::Timing)) == 0);
        CHECK(std::memcmp(&loaded.all[g], &table.all[g], sizeof(cal::Timing)) == 0);
        CHECK(loaded.pci[g] == table.pci[g]);
    }
    CHECK(std::memcmp(&loaded.all_wall, &table.all_wall, sizeof(cal::Timing)) == 0);
    CHECK(std::memcmp(&loaded.bridges[0].wall, &table.bridges[0].wall, sizeof(cal::Timing)) == 0);

    // A different measurement has a different digest.
    cal::Table other = table;
    other.solo[2].bytes_per_ns = std::nextafter(other.solo[2].bytes_per_ns, 1.0);
    CHECK(cal::digest(cal::serialize(other)) != cal::digest(text));

    // One rank: the all-ranks timing is never measured and never written.
    cal::Table single;
    single.n_ranks = 1;
    single.pci[0] = "0000:01:00.0";
    single.solo[0] = {1800.0, 0.025, 300.0};
    CHECK(cal::parse(cal::serialize(single), loaded, error) && loaded.n_ranks == 1);

    // Damaged files are refused with a reason.
    auto refused = [&](std::string damaged) {
        cal::Table scratch;
        std::string why;
        const bool ok = cal::parse(damaged, scratch, why);
        CHECK(!ok && !why.empty());
    };
    refused("");
    refused(text.substr(0, text.size() - 4));                         // no end line
    refused(text + "solo 0 0 0x1p+0 0x1p+0 0x1p+0\n");                // text after end
    std::string wrong = text;
    wrong.replace(wrong.find("calibration 1"), 13, "calibration 2");
    refused(wrong);
    wrong = text;
    wrong.erase(wrong.find("solo 2"), wrong.find('\n', wrong.find("solo 2")) - wrong.find("solo 2") + 1);
    refused(wrong);                                                   // a rank without a solo line
    wrong = text;
    wrong.replace(wrong.find("bridge 0 2 1 3"), 14, "bridge 0 2 1 1");
    refused(wrong);                                                   // repeated bridge rank
    wrong = text;
    wrong.insert(wrong.find("end\n"), "solo 1 0 0x1p+0 -0x1p+0 0x1p+0\n");
    refused(wrong);                                                   // negative rate, and a repeat

    // File round trip through the temporary name.
    const std::string path = "/tmp/k31-h2d-calibration-fixture-" + std::to_string(std::random_device{}()) + ".txt";
    CHECK(cal::write_file(path.c_str(), text));
    std::string back;
    CHECK(cal::read_file(path.c_str(), back) && back == text);
    std::remove(path.c_str());
    CHECK(!cal::read_file(path.c_str(), back));
}

// The digest must follow the bits: equal bits give equal digests, and a change of one bit,
// of the order or of the length gives a different one.
static void test_bits_digest() {
    std::mt19937_64 rng(20261212);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    std::vector<float> row(3584 * 3);
    for (float& v : row) v = dist(rng);
    const uint64_t base = xs::bits_digest(row.data(), row.size());
    std::vector<float> copy = row;
    CHECK(xs::bits_digest(copy.data(), copy.size()) == base);
    CHECK(xs::bits_digest(row.data(), row.size() - 1) != base);

    int collisions = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        const size_t at = rng() % copy.size();
        const uint32_t saved = bits(copy[at]);
        const uint32_t flipped = saved ^ (1u << (rng() % 32));       // one bit, low or high
        std::memcpy(copy.data() + at, &flipped, sizeof flipped);
        collisions += xs::bits_digest(copy.data(), copy.size()) == base;
        std::memcpy(copy.data() + at, &saved, sizeof saved);
    }
    CHECK(collisions == 0);
    CHECK(xs::bits_digest(copy.data(), copy.size()) == base);

    std::swap(copy[10], copy[11]);
    CHECK(copy[10] == copy[11] || xs::bits_digest(copy.data(), copy.size()) != base);

    const float zeros[2] = {0.0f, -0.0f}, swapped[2] = {-0.0f, 0.0f};
    CHECK(xs::bits_digest(zeros, 2) != xs::bits_digest(swapped, 2)); // equal as floats, not as bits
    CHECK(xs::bits_digest(zeros, 0) != xs::bits_digest(zeros, 1));
}

int main() {
    test_conversion();
    test_bits_digest();
    const OrderResult order = test_order_and_partition();
    test_concurrent_adds();
    test_clamp_count();
    test_calibration_round_trip();
    std::printf("Fixed-point expert sum: %d cases, identical bits under every order and rank split. "
                "The float sum changed with order in %d cases and with the rank split in %d.\n",
                order.cases, order.float_changed, order.float_partition_changed);
    std::puts("Copy calibration: saved tables reload bit for bit and damaged files are refused.");
    std::puts("Output digest: 2,000 single-bit changes, a swap, a shorter row and a signed zero all change it.");
}
