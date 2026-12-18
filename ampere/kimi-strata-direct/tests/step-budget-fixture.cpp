// Host verification fixture for k31_step_budget_counters.hpp.
// Supports both self-test mode (no arguments) and deterministic CLI parity mode:
//   --eval <dense> <shared> <hot> <cold> <coll> <draft> <tail> <steps> <exec_rows> <committed>
#include "k31_step_budget_counters.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

using namespace k31_step_budget;

int g_checks = 0;
int g_failed = 0;

void check_impl(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAILED line %d: %s\n", line, expr);
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

bool near(double a, double b, double tol = 1e-9) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

bool parse_u64_arg(const char * s, uint64_t & out) {
    if (!s || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    if (*s == '-') {
        return false;
    }
    unsigned long long val = std::strtoull(s, &end, 10);
    if (!end || *end != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
}

int run_eval_cli(int argc, char ** argv) {
    if (argc != 12) {
        std::fprintf(stderr, "usage: %s --eval dense shared hot cold coll draft tail steps exec committed\n", argv[0]);
        return 2;
    }
    uint64_t vals[10]{};
    for (int i = 0; i < 10; ++i) {
        if (!parse_u64_arg(argv[2 + i], vals[i])) {
            std::fprintf(stderr, "invalid integer argument at index %d\n", i);
            return 2;
        }
    }
    StepSnapshot snap{};
    for (uint32_t s = 0u; s < k_num_stages; ++s) {
        snap.stage_us[s] = vals[s];
    }
    snap.steps            = vals[7];
    snap.executed_rows    = vals[8];
    snap.committed_tokens = vals[9];

    const BudgetReport r = compute_budget_report(snap);
    std::printf(
        "{"
        "\"valid\":%s,"
        "\"total_us\":%llu,"
        "\"total_ms\":%.12f,"
        "\"ms_per_step\":%.12f,"
        "\"ms_per_executed_row\":%.12f,"
        "\"ms_per_committed_tok\":%.12f,"
        "\"committed_per_step\":%.12f,"
        "\"executed_per_step\":%.12f,"
        "\"commit_yield\":%.12f,"
        "\"tok_per_s\":%.12f,"
        "\"dominant_stage\":\"%s\","
        "\"in_serving_band\":%s,"
        "\"above_serving_band\":%s,"
        "\"gap_14_ms_per_tok\":%.12f,"
        "\"gap_14_ms_per_step\":%.12f,"
        "\"meets_14\":%s,"
        "\"gap_20_ms_per_tok\":%.12f,"
        "\"gap_20_ms_per_step\":%.12f,"
        "\"meets_20\":%s,"
        "\"gap_25_ms_per_tok\":%.12f,"
        "\"gap_25_ms_per_step\":%.12f,"
        "\"meets_25\":%s,"
        "\"stage_ms_per_committed_tok\":[%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f],"
        "\"stage_share_pct\":[%.12f,%.12f,%.12f,%.12f,%.12f,%.12f,%.12f]"
        "}\n",
        r.valid ? "true" : "false",
        static_cast<unsigned long long>(r.total_us),
        r.total_ms,
        r.ms_per_step,
        r.ms_per_executed_row,
        r.ms_per_committed_tok,
        r.committed_per_step,
        r.executed_per_step,
        r.commit_yield,
        r.tok_per_s,
        stage_name(r.dominant_stage),
        r.in_serving_band ? "true" : "false",
        r.above_serving_band ? "true" : "false",
        r.gap_14.gap_ms_per_tok,
        r.gap_14.gap_ms_per_step,
        r.gap_14.meets_target ? "true" : "false",
        r.gap_20.gap_ms_per_tok,
        r.gap_20.gap_ms_per_step,
        r.gap_20.meets_target ? "true" : "false",
        r.gap_25.gap_ms_per_tok,
        r.gap_25.gap_ms_per_step,
        r.gap_25.meets_target ? "true" : "false",
        r.stage_ms_per_committed_tok[0], r.stage_ms_per_committed_tok[1],
        r.stage_ms_per_committed_tok[2], r.stage_ms_per_committed_tok[3],
        r.stage_ms_per_committed_tok[4], r.stage_ms_per_committed_tok[5],
        r.stage_ms_per_committed_tok[6],
        r.stage_share_pct[0], r.stage_share_pct[1], r.stage_share_pct[2],
        r.stage_share_pct[3], r.stage_share_pct[4], r.stage_share_pct[5],
        r.stage_share_pct[6]);
    return 0;
}

void test_serving_constants_and_layout() {
    CHECK(near(k_budget_14_tok_s_ms, 71.42857142857143, 1e-12));
    CHECK(near(k_budget_20_tok_s_ms, 50.0, 1e-12));
    CHECK(near(k_budget_25_tok_s_ms, 40.0, 1e-12));
    CHECK(std::strcmp(stage_name(Stage::dense_attn_kda), "dense_attn_kda_us") == 0);
    CHECK(std::strcmp(stage_name(Stage::shared_ffn), "shared_ffn_us") == 0);
    CHECK(std::strcmp(stage_name(Stage::hot_moe), "hot_moe_us") == 0);
    CHECK(std::strcmp(stage_name(Stage::cold_moe), "cold_moe_us") == 0);
    CHECK(std::strcmp(stage_name(Stage::collectives), "collectives_us") == 0);
    CHECK(std::strcmp(stage_name(Stage::draft), "draft_us") == 0);
    CHECK(std::strcmp(stage_name(Stage::tail_sync), "tail_sync_us") == 0);

    StepBudgetCounters counters{};
    const auto p0 = reinterpret_cast<uintptr_t>(&counters.ranks[0]);
    const auto p1 = reinterpret_cast<uintptr_t>(&counters.ranks[1]);
    CHECK((p0 % 64u) == 0u);
    CHECK((p1 % 64u) == 0u);
    CHECK((p1 - p0) >= 64u);
}

void test_single_rank_budget_accounting() {
    StepBudgetCounters counters{};

    // Representative 100-step decode run (~19.5 tok/s, 3.0 committed / 5.0 executed rows per step).
    // Per step: 51,000 dense + 11,000 shared + 58,000 hot + 20,000 cold + 3,000 coll + 6,500 draft + 4,346 tail
    // Total = 153,846 us/step -> 51.282 ms/tok -> 19.5000195 tok/s.
    StepSample s{};
    s.dense_attn_kda_us = 51000u;
    s.shared_ffn_us     = 11000u;
    s.hot_moe_us        = 58000u;
    s.cold_moe_us       = 20000u;
    s.collectives_us    = 3000u;
    s.draft_us          = 6500u;
    s.tail_sync_us      = 4346u;
    s.executed_rows     = 5u;
    s.committed_tokens  = 3u;
    s.steps             = 1u;

    for (int i = 0; i < 100; ++i) {
        CHECK(counters.record_step(0u, s));
    }

    const StepSnapshot snap = counters.snapshot_rank(0u);
    CHECK(snap.steps == 100u);
    CHECK(snap.executed_rows == 500u);
    CHECK(snap.committed_tokens == 300u);
    CHECK(snap.total_us() == 15384600u);
    CHECK(snap.rejected_samples == 0u);
    CHECK(snap.overflow_clamps == 0u);

    const BudgetReport r = compute_budget_report(snap);
    CHECK(r.valid);
    CHECK(!r.total_clamped);
    CHECK(near(r.ms_per_step, 153.846, 1e-9));
    CHECK(near(r.ms_per_executed_row, 30.7692, 1e-9));
    CHECK(near(r.ms_per_committed_tok, 51.282, 1e-9));
    CHECK(near(r.committed_per_step, 3.0, 1e-12));
    CHECK(near(r.executed_per_step, 5.0, 1e-12));
    CHECK(near(r.commit_yield, 0.6, 1e-12));
    CHECK(near(r.tok_per_s, 300.0e6 / 15384600.0, 1e-9));
    CHECK(r.dominant_stage == Stage::hot_moe);
    CHECK(r.in_serving_band);
    CHECK(!r.above_serving_band);

    // Budget gaps: meets 14 tok/s (headroom), misses 20 tok/s (+1.282 ms/tok), misses 25 tok/s (+11.282 ms/tok).
    CHECK(r.gap_14.meets_target);
    CHECK(near(r.gap_14.gap_ms_per_tok, 51.282 - k_budget_14_tok_s_ms, 1e-9));
    CHECK(!r.gap_20.meets_target);
    CHECK(near(r.gap_20.gap_ms_per_tok, 1.282, 1e-9));
    CHECK(near(r.gap_20.gap_ms_per_step, 3.846, 1e-9));
    CHECK(!r.gap_25.meets_target);
    CHECK(near(r.gap_25.gap_ms_per_tok, 11.282, 1e-9));
    CHECK(near(r.gap_25.gap_ms_per_step, 33.846, 1e-9));

    double share_sum = 0.0;
    double stage_ms_sum = 0.0;
    for (uint32_t i = 0u; i < k_num_stages; ++i) {
        share_sum += r.stage_share_pct[i];
        stage_ms_sum += r.stage_ms_per_committed_tok[i];
    }
    CHECK(near(share_sum, 100.0, 1e-9));
    CHECK(near(stage_ms_sum, r.ms_per_committed_tok, 1e-9));
}

void test_zero_division_nan_and_overflow_guards() {
    // 1. Empty snapshot.
    {
        const StepSnapshot empty{};
        const BudgetReport r = compute_budget_report(empty);
        CHECK(!r.valid);
        CHECK(r.total_us == 0u);
        CHECK(r.tok_per_s == 0.0);
        CHECK(r.ms_per_step == 0.0);
        CHECK(r.ms_per_executed_row == 0.0);
        CHECK(r.ms_per_committed_tok == 0.0);
        CHECK(!r.in_serving_band);
        CHECK(!r.above_serving_band);
        CHECK(!r.gap_14.meets_target);
        CHECK(!r.gap_20.meets_target);
        CHECK(!r.gap_25.meets_target);
        CHECK(r.dominant_stage == Stage::dense_attn_kda);
    }

    // 2. Nonzero time, zero committed tokens (all draft proposals rejected / prompt-only).
    {
        StepSnapshot snap{};
        snap.stage_us[static_cast<size_t>(Stage::dense_attn_kda)] = 42000u;
        snap.steps = 1u;
        snap.executed_rows = 4u;
        snap.committed_tokens = 0u;
        const BudgetReport r = compute_budget_report(snap);
        CHECK(!r.valid);
        CHECK(near(r.ms_per_step, 42.0, 1e-12));
        CHECK(near(r.ms_per_executed_row, 10.5, 1e-12));
        CHECK(r.ms_per_committed_tok == 0.0);
        CHECK(r.tok_per_s == 0.0);
        CHECK(r.commit_yield == 0.0);
    }

    // 3. Zero time, nonzero committed tokens (cannot divide by zero total_us).
    {
        StepSnapshot snap{};
        snap.steps = 2u;
        snap.executed_rows = 6u;
        snap.committed_tokens = 4u;
        const BudgetReport r = compute_budget_report(snap);
        CHECK(!r.valid);
        CHECK(r.tok_per_s == 0.0);
        CHECK(near(r.commit_yield, 4.0 / 6.0, 1e-12));
    }

    // 4. NaN, Inf, negative, huge double (> UINT64_MAX), invalid rank/stage, committed > executed.
    {
        StepBudgetCounters c{};
        CHECK(!c.add_stage_us_f64(0u, Stage::dense_attn_kda, std::numeric_limits<double>::quiet_NaN()));
        CHECK(!c.add_stage_us_f64(0u, Stage::dense_attn_kda, std::numeric_limits<double>::infinity()));
        CHECK(!c.add_stage_us_f64(0u, Stage::dense_attn_kda, -std::numeric_limits<double>::infinity()));
        CHECK(!c.add_stage_us_f64(0u, Stage::dense_attn_kda, -1.0));
        CHECK(!c.add_stage_us_f64(0u, Stage::dense_attn_kda, -1e-12));
        CHECK(!c.add_stage_us_f64(0u, Stage::dense_attn_kda, 1e30));
        CHECK(!c.add_stage_us_f64(0u, Stage::dense_attn_kda, 18446744073709551616.0)); // exact 2^64
        CHECK(c.add_stage_us_f64(0u, Stage::dense_attn_kda, -0.0));
        CHECK(c.add_stage_us_f64(0u, Stage::dense_attn_kda, 12.6));
        CHECK(c.add_stage_us_f64(0u, Stage::dense_attn_kda, 12.4));

        // Invalid stage cast.
        CHECK(!c.add_stage_us(0u, static_cast<Stage>(99u), 10u));
        // Invalid rank.
        CHECK(!c.add_stage_us(k_max_ranks, Stage::hot_moe, 10u));
        CHECK(!c.record_rows(k_max_ranks, 3u, 1u));
        // committed > executed must be rejected.
        CHECK(!c.record_rows(0u, 3u, 4u));
        StepSample bad{};
        bad.dense_attn_kda_us = 1000u;
        bad.executed_rows     = 2u;
        bad.committed_tokens  = 3u;
        CHECK(!c.record_step(0u, bad));

        const StepSnapshot s0 = c.snapshot_rank(0u);
        CHECK(s0.stage(Stage::dense_attn_kda) == 25u); // 0 + 13 + 12
        CHECK(s0.rejected_samples == 10u); // 7 bad f64 + 1 bad stage + 1 bad record_rows + 1 bad record_step
        const StepSnapshot agg = c.aggregate();
        CHECK(agg.rejected_samples == 12u); // + 2 invalid rank calls
    }

    // 5. uint64_t overflow saturation (never wraps around).
    {
        StepBudgetCounters c{};
        const uint64_t near_max = std::numeric_limits<uint64_t>::max() - 10u;
        CHECK(c.add_stage_us(1u, Stage::cold_moe, near_max));
        CHECK(c.add_stage_us(1u, Stage::cold_moe, 100u));
        CHECK(c.add_stage_us(1u, Stage::hot_moe, 500u));
        const StepSnapshot s1 = c.snapshot_rank(1u);
        CHECK(s1.stage(Stage::cold_moe) == std::numeric_limits<uint64_t>::max());
        CHECK(s1.overflow_clamps == 1u);
        bool total_clamped = false;
        CHECK(s1.total_us(&total_clamped) == std::numeric_limits<uint64_t>::max());
        CHECK(total_clamped);
        const BudgetReport r = compute_budget_report(s1);
        CHECK(r.total_clamped);
    }

    // 6. Rate bands: > 25 tok/s above_serving_band.
    {
        StepSnapshot fast{};
        fast.stage_us[static_cast<size_t>(Stage::dense_attn_kda)] = 35000u;
        fast.steps = 1u;
        fast.executed_rows = 2u;
        fast.committed_tokens = 1u;
        const BudgetReport r = compute_budget_report(fast);
        CHECK(r.valid);
        CHECK(r.above_serving_band);
        CHECK(!r.in_serving_band);
        CHECK(r.gap_14.meets_target);
        CHECK(r.gap_20.meets_target);
        CHECK(r.gap_25.meets_target);
        CHECK(near(r.gap_25.gap_ms_per_tok, -5.0, 1e-12));
    }
}

void test_multirank_aggregation_modes() {
    StepBudgetCounters c{};
    // Simulate 4 ranks participating in the same 10 synchronized decode steps (30 committed / 50 executed).
    for (uint32_t r = 0u; r < k_max_ranks; ++r) {
        StepSample s{};
        s.dense_attn_kda_us = 10000u + r * 1000u; // pipeline sum = 46,000; max = 13,000
        s.shared_ffn_us     = 2000u + r * 500u;   // sum = 11,000; max = 3,500
        s.hot_moe_us        = 40000u + r * 2000u; // max = 46,000
        s.cold_moe_us       = 15000u + (3u - r) * 1000u; // max = 18,000 (rank 0 slowest cold)
        s.collectives_us    = 3000u;
        s.draft_us          = (r == 3u) ? 6000u : 0u; // draft lives on rank 3
        s.tail_sync_us      = 1000u + r * 250u;
        s.executed_rows     = 50u;
        s.committed_tokens  = 30u;
        s.steps             = 10u;
        CHECK(c.record_step(r, s));
    }

    // Pipeline sum with replicated row counters (no 4x double count of committed tokens!).
    const StepSnapshot pipe = c.aggregate(AggregateMode::sum_across_ranks, /*replicated_rows=*/true);
    CHECK(pipe.stage(Stage::dense_attn_kda) == 46000u);
    CHECK(pipe.stage(Stage::draft) == 6000u);
    CHECK(pipe.steps == 10u);
    CHECK(pipe.executed_rows == 50u);
    CHECK(pipe.committed_tokens == 30u);

    // Critical-path max mode (parallel synchronized stages, never double-counts rows).
    const StepSnapshot crit = c.aggregate(AggregateMode::critical_path_max);
    CHECK(crit.stage(Stage::dense_attn_kda) == 13000u);
    CHECK(crit.stage(Stage::hot_moe) == 46000u);
    CHECK(crit.stage(Stage::cold_moe) == 18000u);
    CHECK(crit.stage(Stage::draft) == 6000u);
    CHECK(crit.steps == 10u);
    CHECK(crit.executed_rows == 50u);
    CHECK(crit.committed_tokens == 30u);
}

void test_concurrent_four_ranks_tsan() {
    StepBudgetCounters counters{};
    constexpr uint64_t k_iters = 20000u;
    std::atomic<bool> done{false};

    // Concurrent reader polling snapshots and reports while all 4 ranks update lock-free.
    std::atomic<uint64_t> reader_polls{0u};
    std::thread reader([&]() {
        while (!done.load(std::memory_order_acquire)) {
            const StepSnapshot agg = counters.aggregate(AggregateMode::sum_across_ranks);
            const BudgetReport rep = compute_budget_report(agg);
            if (rep.valid && (!std::isfinite(rep.tok_per_s) || rep.tok_per_s < 0.0)) {
                std::abort();
            }
            reader_polls.fetch_add(1u, std::memory_order_relaxed);
        }
    });

    std::vector<std::thread> workers;
    workers.reserve(k_max_ranks);
    for (uint32_t r = 0u; r < k_max_ranks; ++r) {
        workers.emplace_back([&, r]() {
            for (uint64_t i = 0u; i < k_iters; ++i) {
                StepSample s{};
                s.dense_attn_kda_us = 100u + r;
                s.shared_ffn_us     = 20u;
                s.hot_moe_us        = 200u + r * 2u;
                s.cold_moe_us       = 50u;
                s.collectives_us    = 10u;
                s.draft_us          = (r == 3u) ? 30u : 0u;
                s.tail_sync_us      = 5u;
                s.executed_rows     = 5u;
                s.committed_tokens  = 3u;
                s.steps             = 1u;
                counters.record_step(r, s);
                // Also exercise incremental double update on same rank.
                counters.add_stage_us_f64(r, Stage::tail_sync, 1.0);
            }
        });
    }

    for (auto & th : workers) {
        th.join();
    }
    done.store(true, std::memory_order_release);
    reader.join();

    CHECK(reader_polls.load(std::memory_order_relaxed) > 0u);
    for (uint32_t r = 0u; r < k_max_ranks; ++r) {
        const StepSnapshot s = counters.snapshot_rank(r);
        CHECK(s.steps == k_iters);
        CHECK(s.executed_rows == k_iters * 5u);
        CHECK(s.committed_tokens == k_iters * 3u);
        CHECK(s.stage(Stage::dense_attn_kda) == k_iters * (100u + r));
        CHECK(s.stage(Stage::shared_ffn) == k_iters * 20u);
        CHECK(s.stage(Stage::hot_moe) == k_iters * (200u + r * 2u));
        CHECK(s.stage(Stage::cold_moe) == k_iters * 50u);
        CHECK(s.stage(Stage::collectives) == k_iters * 10u);
        CHECK(s.stage(Stage::draft) == k_iters * ((r == 3u) ? 30u : 0u));
        CHECK(s.stage(Stage::tail_sync) == k_iters * 6u);
        CHECK(s.rejected_samples == 0u);
        CHECK(s.overflow_clamps == 0u);
    }

    const StepSnapshot total = counters.aggregate(AggregateMode::sum_across_ranks);
    CHECK(total.steps == k_iters * k_max_ranks);
    CHECK(total.committed_tokens == k_iters * k_max_ranks * 3u);
    CHECK(total.executed_rows == k_iters * k_max_ranks * 5u);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--eval") == 0) {
        return run_eval_cli(argc, argv);
    }
    if (argc != 1) {
        std::fprintf(stderr, "unexpected arguments\n");
        return 2;
    }

    test_serving_constants_and_layout();
    test_single_rank_budget_accounting();
    test_zero_division_nan_and_overflow_guards();
    test_multirank_aggregation_modes();
    test_concurrent_four_ranks_tsan();

    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
