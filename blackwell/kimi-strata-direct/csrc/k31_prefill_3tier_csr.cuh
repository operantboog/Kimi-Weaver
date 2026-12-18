#ifndef K31_PREFILL_3TIER_CSR_CUH
#define K31_PREFILL_3TIER_CSR_CUH

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace k31_prefill {

// No allocation in routing/CSR construction. Large K is handled by subchunking.
constexpr int kMaxExperts = 640;
constexpr int kMaxAssignments = 8192 * 16;
constexpr int kWidths = 12;
constexpr uint64_t kStripeBytes = 709632;
constexpr uint64_t kStripeMacs = 3ULL * 3584 * 256;

struct Tile {
    int expert, begin, count, width;
};

struct FlatCsr {
    std::array<int, kMaxAssignments> routed_expert{};
    std::array<float, kMaxAssignments> routed_weight{};
    std::array<uint8_t, kMaxAssignments> routed_width{};
    std::array<int, kMaxAssignments> token{};
    std::array<float, kMaxAssignments> weight{};
    std::array<uint8_t, kMaxAssignments> width{};
    std::array<Tile, kMaxAssignments> cpu_tasks{};
    std::array<int, kMaxExperts> count{}, max_width{}, tile_stripes{}, tiles{};
    std::array<int, kMaxExperts + 1> offset{};
    std::array<std::array<int, kWidths>, kMaxExperts> bucket_count{}, bucket_begin{};
    int experts = 0, assignments = 0;
    bool three_tier = false;

    // The 4/8/12 path uses exactly three populated buckets. Other configured
    // widths retain their exact semantics in the same flat layout.
    void build(int n_expert, int n_token, int top_k, bool force_exact) {
        assert(n_expert > 0 && n_expert <= kMaxExperts);
        assert(top_k > 0 && top_k <= n_expert);
        assert(n_token >= 0 && n_token <= kMaxAssignments / top_k);
        experts = n_expert;
        assignments = n_token * top_k;
        three_tier = true;
        for (int e = 0; e < experts; ++e) {
            count[e] = max_width[e] = tile_stripes[e] = tiles[e] = 0;
            bucket_count[e].fill(0);
        }
        for (int i = 0; i < assignments; ++i) {
            const int e = routed_expert[i];
            assert(e >= 0 && e < experts);
            const int s = force_exact ? 12 : std::clamp(int(routed_width[i]), 1, 12);
            three_tier = three_tier && (s == 4 || s == 8 || s == 12);
            ++count[e];
            ++bucket_count[e][s - 1];
            max_width[e] = std::max(max_width[e], s);
        }
        offset[0] = 0;
        for (int e = 0; e < experts; ++e) {
            offset[e + 1] = offset[e] + count[e];
            int p = offset[e];
            for (int s = 12; s >= 1; --s) {
                bucket_begin[e][s - 1] = p;
                p += bucket_count[e][s - 1];
                const int n_tiles = (bucket_count[e][s - 1] + 7) / 8;
                tiles[e] += n_tiles;
                tile_stripes[e] += n_tiles * s;
            }
        }
        // Cursors fit on the stack; bucket_begin remains immutable for consumers.
        auto cursor = bucket_begin;
        for (int i = 0; i < assignments; ++i) {
            const int e = routed_expert[i];
            const int s = force_exact ? 12 : std::clamp(int(routed_width[i]), 1, 12);
            const int p = cursor[e][s - 1]++;
            token[p] = i / top_k;
            weight[p] = routed_weight[i];
            width[p] = uint8_t(s);
        }
    }

    Tile tile(int expert, int local_offset) const {
        assert(local_offset >= 0 && local_offset < count[expert]);
        const int p = offset[expert] + local_offset;
        const int s = width[p];
        const int end = bucket_begin[expert][s - 1] + bucket_count[expert][s - 1];
        return {expert, p, std::min(8, end - p), s};
    }

    int append_cpu_tasks(int expert, int at) {
        for (int off = 0; off < count[expert];) {
            Tile t = tile(expert, off);
            cpu_tasks[at++] = t;
            off += t.count;
        }
        assert(at <= kMaxAssignments);
        return at;
    }
};

// Calibration values are microseconds per transferred byte and per 8-token
// stripe tile. Supply measurements from the target machine; defaults are
// explicitly estimates and never represented as measurements.
struct CostModel {
    double dma_us_per_byte = 1.0 / 12000.0;
    double gpu_us_per_tile_stripe = 0.5;
    double cpu_us_per_tile_stripe = 100.0;
    bool measured = false;

    static CostModel from_env() {
        CostModel m;
        const char* d = std::getenv("K31_PREFILL_DMA_US_PER_BYTE");
        const char* g = std::getenv("K31_PREFILL_GPU_US_PER_TILE_STRIPE");
        const char* c = std::getenv("K31_PREFILL_CPU_US_PER_TILE_STRIPE");
        auto parse = [](const char* p, double& value) {
            if (!p) return false;
            char* end = nullptr;
            const double v = std::strtod(p, &end);
            if (end == p || *end || !std::isfinite(v) || v <= 0.0) return false;
            value = v;
            return true;
        };
        double dv = 0, gv = 0, cv = 0;
        if (parse(d, dv) && parse(g, gv) && parse(c, cv)) {
            m.dma_us_per_byte = dv;
            m.gpu_us_per_tile_stripe = gv;
            m.cpu_us_per_tile_stripe = cv;
            m.measured = true;
        }
        return m;
    }
    double gpu_cost(int max_width, int tile_stripes) const {
        return double(max_width) * kStripeBytes * dma_us_per_byte + tile_stripes * gpu_us_per_tile_stripe;
    }
    double cpu_cost(int tile_stripes) const {
        return tile_stripes * cpu_us_per_tile_stripe;
    }
};

// Slot residency is independent of metadata ping-pong banks. A continuation
// retains its slot even when the next metadata wave uses the other bank.
struct ColdSlots {
    std::array<int, 32> last_read_bank{};
    int retained = -1;
    ColdSlots() { last_read_bank.fill(-1); }
    int acquire(int bank, bool continuation, const std::array<bool, 32>& used) const {
        if (continuation) { assert(retained >= 0); return retained; }
        for (int i = bank * 16; i < bank * 16 + 16; ++i)
            if (!used[i]) return i;
        return -1;
    }
    void finish(int slot, bool more) { retained = more ? slot : -1; }
};

} // namespace k31_prefill
#endif
