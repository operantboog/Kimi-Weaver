// Standalone C++17 lock-free per-rank step-budget counters and serving-objective
// gap reporting for Kimi K3.1 Pro (4-GPU ROMED8-2T workstation).
//
// Zero dynamic allocation, zero mutexes on the hot path, cache-line isolated per
// rank to prevent false sharing, and guarded against unsigned overflow, NaN/Inf,
// negative durations, and zero-division.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace k31_step_budget {

static constexpr uint32_t k_max_ranks  = 4u;
static constexpr uint32_t k_num_stages = 7u;

// Serving-objective rate targets from docs/serving-objective.md:
// 14, 20, and 25 committed decode tokens/s correspond to 71.428571..., 50.0, and 40.0 ms/tok.
static constexpr double k_target_rate_14_tok_s = 14.0;
static constexpr double k_target_rate_20_tok_s = 20.0;
static constexpr double k_target_rate_25_tok_s = 25.0;

static constexpr double k_budget_14_tok_s_ms = 1000.0 / k_target_rate_14_tok_s;
static constexpr double k_budget_20_tok_s_ms = 1000.0 / k_target_rate_20_tok_s;
static constexpr double k_budget_25_tok_s_ms = 1000.0 / k_target_rate_25_tok_s;

// Max exact double representable safely below UINT64_MAX to prevent float-cast-overflow UB.
// 2^64 is 18446744073709551616.0; the largest IEEE-754 double strictly less than 2^64 is
// 18446744073709549568.0 (0x1.fffffffffffffp+63).
static constexpr double k_max_safe_u64_double = 18446744073709549568.0;

enum class Stage : uint32_t {
    dense_attn_kda = 0u,
    shared_ffn     = 1u,
    hot_moe        = 2u,
    cold_moe       = 3u,
    collectives    = 4u,
    draft          = 5u,
    tail_sync      = 6u,
};

inline constexpr const char * stage_name(Stage s) noexcept {
    switch (s) {
        case Stage::dense_attn_kda: return "dense_attn_kda_us";
        case Stage::shared_ffn:     return "shared_ffn_us";
        case Stage::hot_moe:        return "hot_moe_us";
        case Stage::cold_moe:       return "cold_moe_us";
        case Stage::collectives:    return "collectives_us";
        case Stage::draft:          return "draft_us";
        case Stage::tail_sync:      return "tail_sync_us";
    }
    return "unknown";
}

inline constexpr bool is_valid_stage(uint32_t idx) noexcept {
    return idx < k_num_stages;
}

inline constexpr bool is_valid_rank(uint32_t rank) noexcept {
    return rank < k_max_ranks;
}

// Saturating unsigned 64-bit addition for non-atomic values.
inline uint64_t saturating_add_u64(uint64_t a, uint64_t b, bool * clamped = nullptr) noexcept {
    const uint64_t max_v = std::numeric_limits<uint64_t>::max();
    if (b > max_v - a) {
        if (clamped) {
            *clamped = true;
        }
        return max_v;
    }
    return a + b;
}

// Lock-free saturating atomic add. Returns true if the counter saturated at UINT64_MAX.
inline bool atomic_saturating_add_u64(std::atomic<uint64_t> & dst, uint64_t delta) noexcept {
    if (delta == 0u) {
        return false;
    }
    const uint64_t max_v = std::numeric_limits<uint64_t>::max();
    uint64_t cur = dst.load(std::memory_order_relaxed);
    for (;;) {
        const bool will_clamp = delta > (max_v - cur);
        const uint64_t next = will_clamp ? max_v : (cur + delta);
        if (dst.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
            return will_clamp;
        }
    }
}

// Converts a non-negative finite double microsecond value to uint64_t without UB.
// Returns false on NaN, Inf, negative (< 0.0), or > k_max_safe_u64_double.
inline bool checked_double_to_u64(double value, uint64_t & out) noexcept {
    if (!std::isfinite(value)) {
        return false;
    }
    // Reject strictly negative values; normalize -0.0 to 0.
    if (value < 0.0) {
        return false;
    }
    if (value == 0.0) {
        out = 0u;
        return true;
    }
    if (value > k_max_safe_u64_double) {
        return false;
    }
    const double rounded = std::round(value);
    if (!std::isfinite(rounded) || rounded < 0.0 || rounded > k_max_safe_u64_double) {
        return false;
    }
    out = static_cast<uint64_t>(rounded);
    return true;
}

struct StepSample {
    uint64_t dense_attn_kda_us = 0u;
    uint64_t shared_ffn_us     = 0u;
    uint64_t hot_moe_us        = 0u;
    uint64_t cold_moe_us       = 0u;
    uint64_t collectives_us    = 0u;
    uint64_t draft_us          = 0u;
    uint64_t tail_sync_us      = 0u;
    uint64_t executed_rows     = 0u;
    uint64_t committed_tokens  = 0u;
    uint64_t steps             = 1u;
};

struct StepSnapshot {
    std::array<uint64_t, k_num_stages> stage_us{};
    uint64_t steps            = 0u;
    uint64_t executed_rows    = 0u;
    uint64_t committed_tokens = 0u;
    uint64_t rejected_samples = 0u;
    uint64_t overflow_clamps  = 0u;

    uint64_t stage(Stage s) const noexcept {
        return stage_us[static_cast<size_t>(s)];
    }

    uint64_t total_us(bool * clamped = nullptr) const noexcept {
        uint64_t sum = 0u;
        for (uint32_t i = 0u; i < k_num_stages; ++i) {
            sum = saturating_add_u64(sum, stage_us[i], clamped);
        }
        return sum;
    }
};

struct alignas(64) RankCounters {
    std::array<std::atomic<uint64_t>, k_num_stages> stage_us{};
    std::atomic<uint64_t> steps{0u};
    std::atomic<uint64_t> executed_rows{0u};
    std::atomic<uint64_t> committed_tokens{0u};
    std::atomic<uint64_t> rejected_samples{0u};
    std::atomic<uint64_t> overflow_clamps{0u};

    RankCounters() noexcept {
        reset();
    }

    RankCounters(const RankCounters &) = delete;
    RankCounters & operator=(const RankCounters &) = delete;

    void reset() noexcept {
        for (uint32_t i = 0u; i < k_num_stages; ++i) {
            stage_us[i].store(0u, std::memory_order_relaxed);
        }
        steps.store(0u, std::memory_order_relaxed);
        executed_rows.store(0u, std::memory_order_relaxed);
        committed_tokens.store(0u, std::memory_order_relaxed);
        rejected_samples.store(0u, std::memory_order_relaxed);
        overflow_clamps.store(0u, std::memory_order_relaxed);
    }

    void add_stage_us(Stage s, uint64_t us) noexcept {
        const uint32_t idx = static_cast<uint32_t>(s);
        if (!is_valid_stage(idx)) {
            atomic_saturating_add_u64(rejected_samples, 1u);
            return;
        }
        if (atomic_saturating_add_u64(stage_us[idx], us)) {
            atomic_saturating_add_u64(overflow_clamps, 1u);
        }
    }

    bool add_stage_us_f64(Stage s, double us) noexcept {
        const uint32_t idx = static_cast<uint32_t>(s);
        uint64_t rounded = 0u;
        if (!is_valid_stage(idx) || !checked_double_to_u64(us, rounded)) {
            atomic_saturating_add_u64(rejected_samples, 1u);
            return false;
        }
        if (atomic_saturating_add_u64(stage_us[idx], rounded)) {
            atomic_saturating_add_u64(overflow_clamps, 1u);
        }
        return true;
    }

    bool record_rows(uint64_t exec_rows, uint64_t comm_tokens, uint64_t step_inc = 1u) noexcept {
        // A single target decode/verify step cannot commit more tokens than rows executed.
        if (comm_tokens > exec_rows) {
            atomic_saturating_add_u64(rejected_samples, 1u);
            return false;
        }
        bool clamped = false;
        clamped |= atomic_saturating_add_u64(executed_rows, exec_rows);
        clamped |= atomic_saturating_add_u64(committed_tokens, comm_tokens);
        clamped |= atomic_saturating_add_u64(steps, step_inc);
        if (clamped) {
            atomic_saturating_add_u64(overflow_clamps, 1u);
        }
        return true;
    }

    bool record_step(const StepSample & sample) noexcept {
        if (sample.committed_tokens > sample.executed_rows) {
            atomic_saturating_add_u64(rejected_samples, 1u);
            return false;
        }
        const std::array<uint64_t, k_num_stages> vals = {
            sample.dense_attn_kda_us,
            sample.shared_ffn_us,
            sample.hot_moe_us,
            sample.cold_moe_us,
            sample.collectives_us,
            sample.draft_us,
            sample.tail_sync_us,
        };
        uint64_t clamps = 0u;
        for (uint32_t i = 0u; i < k_num_stages; ++i) {
            if (atomic_saturating_add_u64(stage_us[i], vals[i])) {
                ++clamps;
            }
        }
        if (atomic_saturating_add_u64(executed_rows, sample.executed_rows)) {
            ++clamps;
        }
        if (atomic_saturating_add_u64(committed_tokens, sample.committed_tokens)) {
            ++clamps;
        }
        if (atomic_saturating_add_u64(steps, sample.steps)) {
            ++clamps;
        }
        if (clamps > 0u) {
            atomic_saturating_add_u64(overflow_clamps, clamps);
        }
        return true;
    }

    StepSnapshot snapshot() const noexcept {
        StepSnapshot out{};
        for (uint32_t i = 0u; i < k_num_stages; ++i) {
            out.stage_us[i] = stage_us[i].load(std::memory_order_relaxed);
        }
        out.steps            = steps.load(std::memory_order_relaxed);
        out.executed_rows    = executed_rows.load(std::memory_order_relaxed);
        out.committed_tokens = committed_tokens.load(std::memory_order_relaxed);
        out.rejected_samples = rejected_samples.load(std::memory_order_relaxed);
        out.overflow_clamps  = overflow_clamps.load(std::memory_order_relaxed);
        return out;
    }
};

static_assert(alignof(RankCounters) >= 64, "RankCounters must be cache-line aligned");

enum class AggregateMode : uint32_t {
    // Sum stage durations across ranks (disjoint pipeline stages / layer-split owners).
    // Row and step counts are summed across active ranks unless replicated_rows is true.
    sum_across_ranks = 0u,
    // Take per-stage max across active ranks (synchronized parallel step critical path)
    // and max of steps/executed_rows/committed_tokens so replicated steps are never
    // double-counted across ranks.
    critical_path_max = 1u,
};

struct StepBudgetCounters {
    std::array<RankCounters, k_max_ranks> ranks{};
    std::atomic<uint64_t> invalid_rank_calls{0u};

    void reset() noexcept {
        for (uint32_t r = 0u; r < k_max_ranks; ++r) {
            ranks[r].reset();
        }
        invalid_rank_calls.store(0u, std::memory_order_relaxed);
    }

    bool add_stage_us(uint32_t rank, Stage s, uint64_t us) noexcept {
        if (!is_valid_rank(rank)) {
            atomic_saturating_add_u64(invalid_rank_calls, 1u);
            return false;
        }
        const uint32_t idx = static_cast<uint32_t>(s);
        if (!is_valid_stage(idx)) {
            atomic_saturating_add_u64(ranks[rank].rejected_samples, 1u);
            return false;
        }
        ranks[rank].add_stage_us(s, us);
        return true;
    }

    bool add_stage_us_f64(uint32_t rank, Stage s, double us) noexcept {
        if (!is_valid_rank(rank)) {
            atomic_saturating_add_u64(invalid_rank_calls, 1u);
            return false;
        }
        return ranks[rank].add_stage_us_f64(s, us);
    }

    bool record_rows(uint32_t rank, uint64_t exec_rows, uint64_t comm_tokens, uint64_t step_inc = 1u) noexcept {
        if (!is_valid_rank(rank)) {
            atomic_saturating_add_u64(invalid_rank_calls, 1u);
            return false;
        }
        return ranks[rank].record_rows(exec_rows, comm_tokens, step_inc);
    }

    bool record_step(uint32_t rank, const StepSample & sample) noexcept {
        if (!is_valid_rank(rank)) {
            atomic_saturating_add_u64(invalid_rank_calls, 1u);
            return false;
        }
        return ranks[rank].record_step(sample);
    }

    StepSnapshot snapshot_rank(uint32_t rank) const noexcept {
        if (!is_valid_rank(rank)) {
            return StepSnapshot{};
        }
        return ranks[rank].snapshot();
    }

    StepSnapshot aggregate(AggregateMode mode = AggregateMode::sum_across_ranks,
                           bool replicated_rows = false) const noexcept {
        StepSnapshot out{};
        uint64_t extra_clamps = 0u;
        for (uint32_t r = 0u; r < k_max_ranks; ++r) {
            const StepSnapshot rs = ranks[r].snapshot();
            for (uint32_t s = 0u; s < k_num_stages; ++s) {
                if (mode == AggregateMode::sum_across_ranks) {
                    bool c = false;
                    out.stage_us[s] = saturating_add_u64(out.stage_us[s], rs.stage_us[s], &c);
                    if (c) {
                        ++extra_clamps;
                    }
                } else {
                    out.stage_us[s] = std::max(out.stage_us[s], rs.stage_us[s]);
                }
            }
            if (mode == AggregateMode::critical_path_max || replicated_rows) {
                out.steps            = std::max(out.steps, rs.steps);
                out.executed_rows    = std::max(out.executed_rows, rs.executed_rows);
                out.committed_tokens = std::max(out.committed_tokens, rs.committed_tokens);
            } else {
                bool c = false;
                out.steps            = saturating_add_u64(out.steps, rs.steps, &c);
                out.executed_rows    = saturating_add_u64(out.executed_rows, rs.executed_rows, &c);
                out.committed_tokens = saturating_add_u64(out.committed_tokens, rs.committed_tokens, &c);
                if (c) {
                    ++extra_clamps;
                }
            }
            out.rejected_samples = saturating_add_u64(out.rejected_samples, rs.rejected_samples);
            out.overflow_clamps  = saturating_add_u64(out.overflow_clamps, rs.overflow_clamps);
        }
        out.rejected_samples = saturating_add_u64(
            out.rejected_samples, invalid_rank_calls.load(std::memory_order_relaxed));
        out.overflow_clamps = saturating_add_u64(out.overflow_clamps, extra_clamps);
        return out;
    }
};

struct BudgetGap {
    double target_tok_s      = 0.0;
    double budget_ms_per_tok = 0.0;
    // Positive => currently slower than target (ms/tok to cut); negative => headroom below budget.
    double gap_ms_per_tok    = 0.0;
    double gap_ms_per_step   = 0.0;
    bool   meets_target      = false;
};

struct BudgetReport {
    bool     valid                = false;
    bool     total_clamped        = false;
    uint64_t total_us             = 0u;
    double   total_ms             = 0.0;
    uint64_t steps                = 0u;
    uint64_t executed_rows        = 0u;
    uint64_t committed_tokens     = 0u;
    uint64_t rejected_samples     = 0u;
    uint64_t overflow_clamps      = 0u;

    double ms_per_step            = 0.0;
    double ms_per_executed_row    = 0.0;
    double ms_per_committed_tok   = 0.0;
    double committed_per_step     = 0.0;
    double executed_per_step      = 0.0;
    double commit_yield           = 0.0;
    double tok_per_s              = 0.0;

    std::array<double, k_num_stages> stage_ms_per_step{};
    std::array<double, k_num_stages> stage_ms_per_committed_tok{};
    std::array<double, k_num_stages> stage_share_pct{};

    Stage dominant_stage          = Stage::dense_attn_kda;

    BudgetGap gap_14{};
    BudgetGap gap_20{};
    BudgetGap gap_25{};

    bool in_serving_band          = false; // 14.0 <= tok_per_s <= 25.0
    bool above_serving_band       = false; // tok_per_s > 25.0
};

inline BudgetGap make_budget_gap(double target_tok_s,
                                 bool valid,
                                 double ms_per_committed_tok,
                                 double committed_per_step) noexcept {
    BudgetGap g{};
    g.target_tok_s = target_tok_s;
    g.budget_ms_per_tok = (target_tok_s > 0.0 && std::isfinite(target_tok_s))
        ? (1000.0 / target_tok_s)
        : 0.0;
    if (!valid || !std::isfinite(ms_per_committed_tok) || g.budget_ms_per_tok <= 0.0) {
        g.gap_ms_per_tok  = 0.0;
        g.gap_ms_per_step = 0.0;
        g.meets_target    = false;
        return g;
    }
    g.gap_ms_per_tok = ms_per_committed_tok - g.budget_ms_per_tok;
    g.gap_ms_per_step = std::isfinite(committed_per_step)
        ? (g.gap_ms_per_tok * committed_per_step)
        : 0.0;
    g.meets_target = (ms_per_committed_tok <= g.budget_ms_per_tok);
    return g;
}

inline BudgetReport compute_budget_report(const StepSnapshot & snap) noexcept {
    BudgetReport r{};
    r.steps            = snap.steps;
    r.executed_rows    = snap.executed_rows;
    r.committed_tokens = snap.committed_tokens;
    r.rejected_samples = snap.rejected_samples;
    r.overflow_clamps  = snap.overflow_clamps;

    bool clamped = false;
    r.total_us      = snap.total_us(&clamped);
    r.total_clamped = clamped;
    r.total_ms      = static_cast<double>(r.total_us) * 1e-3;

    // Identify dominant stage deterministically (tie-break by lowest Stage index).
    uint64_t best_us = snap.stage_us[0];
    uint32_t best_idx = 0u;
    for (uint32_t i = 1u; i < k_num_stages; ++i) {
        if (snap.stage_us[i] > best_us) {
            best_us  = snap.stage_us[i];
            best_idx = i;
        }
    }
    r.dominant_stage = static_cast<Stage>(best_idx);

    if (r.steps > 0u) {
        const double inv_steps = 1.0 / static_cast<double>(r.steps);
        r.ms_per_step        = r.total_ms * inv_steps;
        r.committed_per_step = static_cast<double>(r.committed_tokens) * inv_steps;
        r.executed_per_step  = static_cast<double>(r.executed_rows) * inv_steps;
        for (uint32_t i = 0u; i < k_num_stages; ++i) {
            r.stage_ms_per_step[i] = (static_cast<double>(snap.stage_us[i]) * 1e-3) * inv_steps;
        }
    }

    if (r.executed_rows > 0u) {
        const double inv_exec = 1.0 / static_cast<double>(r.executed_rows);
        r.ms_per_executed_row = r.total_ms * inv_exec;
        r.commit_yield        = static_cast<double>(r.committed_tokens) * inv_exec;
    }

    if (r.total_us > 0u) {
        const double inv_total = 100.0 / static_cast<double>(r.total_us);
        for (uint32_t i = 0u; i < k_num_stages; ++i) {
            r.stage_share_pct[i] = static_cast<double>(snap.stage_us[i]) * inv_total;
        }
    }

    if (r.committed_tokens > 0u && r.total_us > 0u) {
        r.valid = true;
        const double inv_comm = 1.0 / static_cast<double>(r.committed_tokens);
        r.ms_per_committed_tok = r.total_ms * inv_comm;
        r.tok_per_s            = (static_cast<double>(r.committed_tokens) * 1e6) / static_cast<double>(r.total_us);
        for (uint32_t i = 0u; i < k_num_stages; ++i) {
            r.stage_ms_per_committed_tok[i] = (static_cast<double>(snap.stage_us[i]) * 1e-3) * inv_comm;
        }
        r.in_serving_band    = (r.tok_per_s >= k_target_rate_14_tok_s && r.tok_per_s <= k_target_rate_25_tok_s);
        r.above_serving_band = (r.tok_per_s > k_target_rate_25_tok_s);
    }

    r.gap_14 = make_budget_gap(k_target_rate_14_tok_s, r.valid, r.ms_per_committed_tok, r.committed_per_step);
    r.gap_20 = make_budget_gap(k_target_rate_20_tok_s, r.valid, r.ms_per_committed_tok, r.committed_per_step);
    r.gap_25 = make_budget_gap(k_target_rate_25_tok_s, r.valid, r.ms_per_committed_tok, r.committed_per_step);
    return r;
}

} // namespace k31_step_budget
