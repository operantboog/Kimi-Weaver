#include "strata-cost-draft.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_checks{0};

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
    g_checks.fetch_add(1, std::memory_order_relaxed);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double u01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

inline void fnv1a_mix(uint64_t & h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
}

struct EnvEntry {
    const char * key;
    const char * val;
};

template <size_t N>
k31_causal_iv::EnvConfig parse_map(const std::array<EnvEntry, N> & entries) {
    return k31_causal_iv::parse_env_config_with([&](const char * name) noexcept -> const char * {
        for (const auto & e : entries) {
            if (e.key && std::strcmp(e.key, name) == 0) {
                return e.val;
            }
        }
        return nullptr;
    });
}

void test_strict_env_parsing_threadsafe() {
    using namespace k31_causal_iv;

    // Default-OFF when unset or "0"
    {
        const auto cfg = parse_env_config_with([](const char *) noexcept -> const char * { return nullptr; });
        check(!cfg.enabled && cfg.valid && cfg.error_var == nullptr, "unset K31_DSPARK_CAUSAL_IV defaults off and valid");
    }
    {
        const std::array<EnvEntry, 2> env{{
            {"K31_DSPARK_CAUSAL_IV", "0"},
            {"K31_DSPARK_CAUSAL_IV_SEED", "not-parsed-when-disabled"},
        }};
        const auto cfg = parse_map(env);
        check(!cfg.enabled && cfg.valid && cfg.error_var == nullptr, "K31_DSPARK_CAUSAL_IV=0 stays disabled and valid");
    }

    // Reject every malformed value for K31_DSPARK_CAUSAL_IV fail-closed
    const std::array<const char *, 13> bad_bools{{
        "", " ", " 1", "1 ", "\t1", "1\n", "+1", "-1", "01", "00", "0x1", "2", "true"
    }};
    for (const char * bad : bad_bools) {
        const std::array<EnvEntry, 1> env{{{"K31_DSPARK_CAUSAL_IV", bad}}};
        const auto cfg = parse_map(env);
        check(!cfg.enabled && !cfg.valid && cfg.error_var != nullptr &&
                  std::strcmp(cfg.error_var, "K31_DSPARK_CAUSAL_IV") == 0,
              "malformed K31_DSPARK_CAUSAL_IV fails closed");
    }

    // Valid opt-in with custom decimal parameters
    {
        const std::array<EnvEntry, 6> env{{
            {"K31_DSPARK_CAUSAL_IV", "1"},
            {"K31_DSPARK_CAUSAL_IV_PROBE_EVERY", "16"},
            {"K31_DSPARK_CAUSAL_IV_SEED", "18446744073709551615"},
            {"K31_DSPARK_CAUSAL_IV_MIN_PROBES", "32"},
            {"K31_DSPARK_CAUSAL_IV_RHO_MILLI", "12500"},
            {"K31_DSPARK_CAUSAL_IV_TRACE", "1"},
        }};
        const auto cfg = parse_map(env);
        check(cfg.enabled && cfg.valid && cfg.trace && cfg.probe_every == 16u &&
                  cfg.seed == std::numeric_limits<uint64_t>::max() &&
                  cfg.min_probes == 32u && std::fabs(cfg.rho_fallback - 12.5) < 1e-12,
              "valid decimal K31_DSPARK_CAUSAL_IV config parsed accurately");
    }

    // Valid boundary values (probe_every=0 disables probing; seed=1; min_probes=4; rho_milli=2000)
    {
        const std::array<EnvEntry, 5> env{{
            {"K31_DSPARK_CAUSAL_IV", "1"},
            {"K31_DSPARK_CAUSAL_IV_PROBE_EVERY", "0"},
            {"K31_DSPARK_CAUSAL_IV_SEED", "1"},
            {"K31_DSPARK_CAUSAL_IV_MIN_PROBES", "4"},
            {"K31_DSPARK_CAUSAL_IV_RHO_MILLI", "2000"},
        }};
        const auto cfg = parse_map(env);
        check(cfg.enabled && cfg.valid && cfg.probe_every == 0u && cfg.seed == 1u &&
                  cfg.min_probes == 4u && std::fabs(cfg.rho_fallback - 2.0) < 1e-12,
              "boundary decimal config accepted");
    }

    // Invalid optional knobs must fail closed (disable entire governor)
    const std::array<EnvEntry, 12> bad_knobs{{
        {"K31_DSPARK_CAUSAL_IV_PROBE_EVERY", "08"},
        {"K31_DSPARK_CAUSAL_IV_PROBE_EVERY", "1025"},
        {"K31_DSPARK_CAUSAL_IV_PROBE_EVERY", "-1"},
        {"K31_DSPARK_CAUSAL_IV_SEED", "0"},
        {"K31_DSPARK_CAUSAL_IV_SEED", "0x1234"},
        {"K31_DSPARK_CAUSAL_IV_SEED", "18446744073709551616"},
        {"K31_DSPARK_CAUSAL_IV_MIN_PROBES", "3"},
        {"K31_DSPARK_CAUSAL_IV_MIN_PROBES", " 24"},
        {"K31_DSPARK_CAUSAL_IV_RHO_MILLI", "1999"},
        {"K31_DSPARK_CAUSAL_IV_RHO_MILLI", "64001"},
        {"K31_DSPARK_CAUSAL_IV_RHO_MILLI", "10.0"},
        {"K31_DSPARK_CAUSAL_IV_TRACE", "yes"},
    }};
    for (const auto & item : bad_knobs) {
        const std::array<EnvEntry, 2> env{{
            {"K31_DSPARK_CAUSAL_IV", "1"},
            item,
        }};
        const auto cfg = parse_map(env);
        check(!cfg.enabled && !cfg.valid && cfg.error_var != nullptr &&
                  std::strcmp(cfg.error_var, item.key) == 0,
              "malformed tuning knob fails closed and names offending env var");
    }
}

void test_real_getenv_single_threaded() {
    ::unsetenv("K31_DSPARK_CAUSAL_IV");
    ::unsetenv("K31_DSPARK_CAUSAL_IV_PROBE_EVERY");
    ::unsetenv("K31_DSPARK_CAUSAL_IV_SEED");
    ::unsetenv("K31_DSPARK_CAUSAL_IV_MIN_PROBES");
    ::unsetenv("K31_DSPARK_CAUSAL_IV_RHO_MILLI");
    ::unsetenv("K31_DSPARK_CAUSAL_IV_TRACE");

    auto cfg = k31_causal_iv::parse_env_config();
    check(!cfg.enabled && cfg.valid, "process env default off");

    ::setenv("K31_DSPARK_CAUSAL_IV", " 1", 1);
    cfg = k31_causal_iv::parse_env_config();
    check(!cfg.enabled && !cfg.valid, "process env rejects leading space");

    ::setenv("K31_DSPARK_CAUSAL_IV", "1", 1);
    ::setenv("K31_DSPARK_CAUSAL_IV_SEED", "42", 1);
    cfg = k31_causal_iv::parse_env_config();
    check(cfg.enabled && cfg.valid && cfg.seed == 42u, "process env accepts K31_DSPARK_CAUSAL_IV=1");

    ::unsetenv("K31_DSPARK_CAUSAL_IV");
    ::unsetenv("K31_DSPARK_CAUSAL_IV_SEED");
}

void test_global_argmax_vs_greedy_and_concave_buckets() {
    using namespace k31_causal_iv;

    // 1. #127 discrete CUDA-Graph bucket trap W in {1, 3, 5, 7} -> k in {0, 2, 4, 6}:
    //    step_ms = {110, 145, 145, 185, 185, 220, 220}
    //    s = {0.85, 0.72, 0.62, 0.54, 0.46, 0.38}
    //    Unit-step greedy halts at k=2 (17.72 tok/s); global argmax selects k=6 (20.77 tok/s, +17.2%).
    {
        CostTable ct{};
        ct.step_ms = {110.0, 145.0, 145.0, 185.0, 185.0, 220.0, 220.0};
        const std::array<double, 6> surv{0.85, 0.72, 0.62, 0.54, 0.46, 0.38};
        const int k_greedy = choose_k_greedy_one_step(ct, surv.data(), 6u, 0u, 1u);
        const int k_global = choose_k_global_argmax(ct, surv.data(), 6u, 0u, 2u);
        const double r_greedy = 1000.0 * expected_commits(surv.data(), static_cast<uint32_t>(k_greedy)) / ct.step_ms[k_greedy];
        const double r_global = 1000.0 * expected_commits(surv.data(), static_cast<uint32_t>(k_global)) / ct.step_ms[k_global];
        check(k_greedy == 2 && k_global == 6 && r_global > r_greedy + 2.5,
              "CUDA-Graph bucket trap: global argmax escapes k=2 greedy local stop to k=6");
    }

    // 2. Concave even-bucket trap where EVEN-STEP greedy (step_k=2) stops at k=0 while global argmax picks k=6:
    //    k=0: 1.00 / 100 = 0.01000
    //    k=2: 2.85 / 300 = 0.00950 (< k=0 -> greedy stops at k=0!)
    //    k=4: 4.50 / 320 = 0.01406
    //    k=6: 5.95 / 335 = 0.01776 (global optimum!)
    {
        CostTable ct{};
        ct.step_ms = {100.0, 300.0, 300.0, 320.0, 320.0, 335.0, 335.0};
        const std::array<double, 6> surv{0.95, 0.90, 0.85, 0.80, 0.75, 0.70};
        const int k_greedy_even = choose_k_greedy_one_step(ct, surv.data(), 6u, 0u, 2u);
        const int k_global_even = choose_k_global_argmax(ct, surv.data(), 6u, 0u, 2u);
        check(k_greedy_even == 0 && k_global_even == 6,
              "concave even-bucket trap: global argmax escapes even-step greedy stop at k=0 to k=6");

        // Verify strata_causal_iv_draft with custom concave CostTable picks k=6 as well (probe_every=0).
        CausalIvGovernor gov{};
        gov.probe_every = 0u;
        const std::array<float, 6> conf{0.95f, 0.9473684f, 0.9444444f, 0.9411765f, 0.9375f, 0.9333333f};
        const int picked = strata_causal_iv_draft(gov, conf.data(), 6, 0, &ct);
        check(picked == 6, "strata_causal_iv_draft selects global optimum k=6 under concave bucket table");
    }

    // 3. Concave coupon-collector cold-expert union cost T(k) = 95 + 140*(1 - 0.76^(1+k)) over 1,000 curves:
    {
        CostTable ct{};
        ct.step_ms.resize(7u);
        for (uint32_t k = 0u; k <= 6u; ++k) {
            ct.step_ms[k] = 95.0 + 140.0 * (1.0 - std::pow(0.76, static_cast<double>(1u + k)));
        }
        Rng rng(0xABCD1234ULL);
        uint32_t opt_exact = 0u;
        uint32_t strict_wins_vs_unit_greedy = 0u;
        for (uint32_t t = 0u; t < 1000u; ++t) {
            std::array<double, 6> s{};
            double cur = 1.0;
            for (uint32_t i = 0u; i < 6u; ++i) {
                cur *= (0.35 + 0.60 * rng.u01());
                s[i] = cur;
            }
            const int ko = choose_k_global_argmax(ct, s.data(), 6u, 0u, 2u);
            const int kg = choose_k_greedy_one_step(ct, s.data(), 6u, 0u, 2u);
            check(ko >= 0 && (ko % 2) == 0 && kg >= 0 && (kg % 2) == 0, "valid even picks on concave cost");
            const double ro = expected_commits(s.data(), static_cast<uint32_t>(ko)) / ct.step_ms[ko];
            const double rg = expected_commits(s.data(), static_cast<uint32_t>(kg)) / ct.step_ms[kg];
            double brute = 0.0;
            for (uint32_t k = 0u; k <= 6u; k += 2u) {
                brute = std::max(brute, expected_commits(s.data(), k) / ct.step_ms[k]);
            }
            if (ro >= brute - 1e-15) {
                ++opt_exact;
            }
            if (ro > rg + 1e-12) {
                ++strict_wins_vs_unit_greedy;
            }
        }
        check(opt_exact == 1000u, "concave union cost: global argmax achieves 1000/1000 exact even-bucket optimum");
        (void)strict_wins_vs_unit_greedy;
    }

    // 4. Exact tie-break keeps smaller k and minimum alignment respects even boundaries
    {
        CostTable ct{};
        ct.step_ms = {100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0};
        const std::array<double, 6> surv{0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
        // k=0: 1/100 = 0.01; k=2: 2/200 = 0.01; k=4: 3/300 = 0.01; k=6: 4/400 = 0.01 (all tied!)
        check(choose_k_global_argmax(ct, surv.data(), 6u, 0u, 2u) == 0, "exact tie prefers smaller k=0");
        check(choose_k_global_argmax(ct, surv.data(), 6u, 1u, 2u) == 2, "min_k=1 aligns to even k=2");
        check(choose_k_global_argmax(ct, surv.data(), 6u, 3u, 2u) == 4, "min_k=3 aligns to even k=4");
    }
}

void test_negative_controls_and_legacy_identity() {
    using namespace k31_causal_iv;

    // Invalid inputs to strata_causal_iv_draft must return -1 without mutating state
    CausalIvGovernor gov{};
    const std::array<float, 6> valid_conf{0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f};
    const std::array<float, 6> nan_conf{0.9f, std::numeric_limits<float>::quiet_NaN(), 0.7f, 0.6f, 0.5f, 0.4f};
    const std::array<float, 6> neg_conf{0.9f, -0.1f, 0.7f, 0.6f, 0.5f, 0.4f};
    const std::array<float, 6> hi_conf{0.9f, 1.05f, 0.7f, 0.6f, 0.5f, 0.4f};

    check(strata_causal_iv_draft(gov, nullptr, 6, 0) == -1, "reject null confidence");
    check(strata_causal_iv_draft(gov, valid_conf.data(), 0, 0) == -1, "reject max_even=0");
    check(strata_causal_iv_draft(gov, valid_conf.data(), 5, 0) == -1, "reject odd max_even=5");
    check(strata_causal_iv_draft(gov, valid_conf.data(), 6, -1) == -1, "reject negative minimum");
    check(strata_causal_iv_draft(gov, valid_conf.data(), 6, 7) == -1, "reject minimum > max_even");
    check(strata_causal_iv_draft(gov, nan_conf.data(), 6, 0) == -1, "reject NaN confidence");
    check(strata_causal_iv_draft(gov, neg_conf.data(), 6, 0) == -1, "reject negative confidence");
    check(strata_causal_iv_draft(gov, hi_conf.data(), 6, 0) == -1, "reject confidence > 1.001");

    CostTable bad_ct{};
    bad_ct.step_ms = {100.0, 90.0, 90.0};
    check(strata_causal_iv_draft(gov, valid_conf.data(), 2, 0, &bad_ct) == -1, "reject non-monotonic CostTable");
    bad_ct.step_ms = {1e-309, 1e-309, 1e-309};
    check(strata_causal_iv_draft(gov, valid_conf.data(), 2, 0, &bad_ct) == -1, "reject overflowing CostTable rate");
    check(gov.n_drafts == 0u && gov.n_observed == 0u, "failed calls do not mutate governor counters");

    // Probe invalidation on downstream truncation and clock reset
    gov.probe_every = 1u;
    const int k_probed = strata_causal_iv_draft(gov, valid_conf.data(), 6, 0);
    check(k_probed >= 0 && (k_probed % 2) == 0 && gov.last_was_probe, "probe armed on scheduled step");
    const size_t alt_kept = (k_probed == 0) ? 2u : 0u;
    gov.commit_draft(alt_kept);
    check(!gov.last_was_probe, "downstream length override invalidates IV probe cleanly");

    gov.tick(100000);
    const int k_probed2 = strata_causal_iv_draft(gov, valid_conf.data(), 6, 0);
    check(k_probed2 >= 0 && gov.last_was_probe, "second probe armed");
    gov.reset_clock();
    check(gov.t_last_us == -1 && !gov.last_was_probe, "reset_clock clears pending probe and clock");
    gov.tick(500000);
    check(gov.estimator.n0 == 0.0 && gov.estimator.n1 == 0.0, "post-reset gap does not pollute IV estimator");

    // Legacy strata_cost_draft(ergo_draft_governor, ...) bit-identical regression check
    ergo_draft_governor legacy{};
    legacy.explore_every = 0;
    const std::array<float, 6> high{0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const std::array<float, 6> low{0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    check(strata_cost_draft(legacy, high.data(), 6, 2) == 6, "legacy strata_cost_draft high conf -> 6");
    check(strata_cost_draft(legacy, low.data(), 6, 0) == 0, "legacy strata_cost_draft low conf min 0 -> 0");
    check(strata_cost_draft(legacy, low.data(), 6, 2) == 2, "legacy strata_cost_draft low conf min 2 -> 2");
    check(strata_cost_draft(legacy, low.data(), 6, 3) == 4, "legacy strata_cost_draft low conf min 3 -> 4");
}

struct TokenStep {
    uint32_t target_token_id = 0u;
    double base_step_ms = 75.0;
    double true_pos_ms = 18.0;
    std::array<float, 6> reported_conf{};
    std::array<uint8_t, 6> matches{};
};

std::vector<TokenStep> make_confounded_stream(size_t n_tokens, uint64_t seed) {
    Rng rng(seed);
    std::vector<TokenStep> stream(n_tokens);
    constexpr double kTruePosMs = 18.0;
    for (size_t i = 0u; i < n_tokens; ++i) {
        TokenStep st{};
        st.target_token_id = static_cast<uint32_t>(rng.next_u64() % 163840ULL);
        const bool hard = ((i / 16u) % 2u) == 1u;
        st.base_step_ms = hard ? 165.0 : 75.0; // +90 ms cold-expert base confounding!
        st.true_pos_ms = kTruePosMs;
        const double base_p = hard ? 0.38 : 0.90;
        for (size_t j = 0u; j < 6u; ++j) {
            const double p_true = std::clamp(
                base_p - 0.04 * static_cast<double>(j) + 0.06 * (rng.u01() - 0.5), 0.05, 0.98);
            st.reported_conf[j] = static_cast<float>(std::pow(p_true, 0.75));
            st.matches[j] = (rng.u01() < p_true) ? 1u : 0u;
        }
        stream[i] = st;
    }
    return stream;
}

struct ReplayResult {
    uint64_t calls = 0u;
    uint64_t commits = 0u;
    double total_ms = 0.0;
    double tok_s = 0.0;
    bool fitted = false;
    double est_fixed_ms = 0.0;
    double est_pos_ms = 0.0;
    double final_rho = 0.0;
    uint64_t token_digest = 14695981039346656037ULL;
};

ReplayResult replay_legacy_ols(const std::vector<TokenStep> & stream) {
    ergo_draft_governor gov{};
    gov.fit_decay = 0.999;
    gov.rho_config = 10.0f;
    gov.explore_every = 16;

    ReplayResult res{};
    int64_t clock_us = 0;
    size_t pos = 0u;
    while (pos < stream.size()) {
        gov.tick(clock_us);
        const auto & st = stream[pos];
        const size_t rem = stream.size() - pos;
        const int avail_even = static_cast<int>(std::min<size_t>(6u, ((rem - 1u) & ~size_t(1u))));
        int k_chosen = 0;
        if (avail_even >= 2) {
            k_chosen = strata_cost_draft(gov, st.reported_conf.data(), avail_even, 0);
            check(k_chosen >= 0 && (k_chosen % 2) == 0 && k_chosen <= avail_even, "legacy valid even k");
        } else {
            gov.begin_draft();
            gov.commit_draft(0u);
        }

        int n_accepted = 0;
        while (n_accepted < k_chosen && st.matches[static_cast<size_t>(n_accepted)] != 0u) {
            ++n_accepted;
        }
        const uint32_t committed = static_cast<uint32_t>(1 + n_accepted);
        const double step_ms = st.base_step_ms + st.true_pos_ms * static_cast<double>(k_chosen);
        gov.observe(n_accepted);

        ++res.calls;
        res.commits += committed;
        res.total_ms += step_ms;
        clock_us += static_cast<int64_t>(std::llround(step_ms * 1000.0));
        for (uint32_t c = 0u; c < committed; ++c) {
            fnv1a_mix(res.token_digest, stream[pos + c].target_token_id);
        }
        pos += committed;
    }
    gov.tick(clock_us);
    res.tok_s = 1000.0 * static_cast<double>(res.commits) / res.total_ms;
    res.fitted = gov.cost_fit(res.est_fixed_ms, res.est_pos_ms);
    res.final_rho = static_cast<double>(gov.rho());
    return res;
}

ReplayResult replay_causal_iv(const std::vector<TokenStep> & stream, uint64_t seed) {
    k31_causal_iv::CausalIvGovernor gov{};
    k31_causal_iv::EnvConfig cfg{};
    cfg.enabled = true;
    cfg.probe_every = 8u;
    cfg.seed = seed;
    cfg.min_probes = 24u;
    cfg.rho_fallback = 10.0;
    gov.configure(cfg);

    ReplayResult res{};
    int64_t clock_us = 0;
    size_t pos = 0u;
    while (pos < stream.size()) {
        gov.tick(clock_us);
        const auto & st = stream[pos];
        const size_t rem = stream.size() - pos;
        const int avail_even = static_cast<int>(std::min<size_t>(6u, ((rem - 1u) & ~size_t(1u))));
        int k_chosen = 0;
        if (avail_even >= 2) {
            k_chosen = strata_causal_iv_draft(gov, st.reported_conf.data(), avail_even, 0);
            check(k_chosen >= 0 && (k_chosen % 2) == 0 && k_chosen <= avail_even, "causal IV valid even k");
            gov.commit_draft(static_cast<size_t>(k_chosen));
        } else {
            gov.commit_draft(0u);
        }

        int n_accepted = 0;
        while (n_accepted < k_chosen && st.matches[static_cast<size_t>(n_accepted)] != 0u) {
            ++n_accepted;
        }
        const uint32_t committed = static_cast<uint32_t>(1 + n_accepted);
        const double step_ms = st.base_step_ms + st.true_pos_ms * static_cast<double>(k_chosen);
        gov.observe(n_accepted);

        ++res.calls;
        res.commits += committed;
        res.total_ms += step_ms;
        clock_us += static_cast<int64_t>(std::llround(step_ms * 1000.0));
        for (uint32_t c = 0u; c < committed; ++c) {
            fnv1a_mix(res.token_digest, stream[pos + c].target_token_id);
        }
        pos += committed;
    }
    gov.tick(clock_us);
    res.tok_s = 1000.0 * static_cast<double>(res.commits) / res.total_ms;
    res.fitted = gov.estimator.fit(res.est_fixed_ms, res.est_pos_ms);
    res.final_rho = gov.rho();
    return res;
}

void test_simpsons_paradox_and_lossless_stream() {
    const auto stream = make_confounded_stream(25000u, 0xCAFE5566ULL);
    const auto r_ols = replay_legacy_ols(stream);
    const auto r_iv = replay_causal_iv(stream, 0x998877ULL);

    check(r_ols.commits == stream.size() && r_iv.commits == stream.size(),
          "both policies commit exact 25,000 target tokens");
    check(r_ols.token_digest == r_iv.token_digest,
          "0-diff lossless output token stream between legacy OLS and causal IV governor");
    check(r_ols.fitted && r_ols.est_pos_ms < 0.0 && r_ols.final_rho == 64.0,
          "naive online OLS suffers Simpson's-paradox sign flip (est_pos_ms < 0, rho clamped to 64.0)");
    check(r_iv.fitted && std::fabs(r_iv.est_pos_ms - 18.0) < 4.0 &&
              r_iv.final_rho > 3.0 && r_iv.final_rho < 15.0,
          "causal IV probe recovers positive slope near 18.0 ms/pos and valid rho");
    check(r_iv.tok_s > r_ols.tok_s,
          "causal IV global-argmax governor beats confounded naive OLS in committed tok/s");

    std::printf("Simpson's paradox witness (25k tokens, even buckets {0,2,4,6}, true c=18.0 ms): "
                "naive_ols(c_hat=%.2f ms, rho=%.2f, %.4f tok/s) vs causal_iv(c_hat=%.2f ms, rho=%.2f, %.4f tok/s) "
                "digest=0x%016llx\n",
                r_ols.est_pos_ms, r_ols.final_rho, r_ols.tok_s,
                r_iv.est_pos_ms, r_iv.final_rho, r_iv.tok_s,
                static_cast<unsigned long long>(r_iv.token_digest));
}

void test_threaded_tsan_determinism() {
    const auto stream = make_confounded_stream(2000u, 0x5555ULL);
    std::array<ReplayResult, 4> results{};
    std::array<std::thread, 4> threads{};
    for (size_t i = 0u; i < threads.size(); ++i) {
        threads[i] = std::thread([&, i] {
            test_strict_env_parsing_threadsafe();
            test_global_argmax_vs_greedy_and_concave_buckets();
            test_negative_controls_and_legacy_identity();
            results[i] = replay_causal_iv(stream, 0x99ULL);
        });
    }
    for (auto & t : threads) {
        t.join();
    }
    for (size_t i = 1u; i < results.size(); ++i) {
        check(results[i].token_digest == results[0].token_digest &&
                  results[i].calls == results[0].calls &&
                  std::fabs(results[i].total_ms - results[0].total_ms) == 0.0 &&
                  std::fabs(results[i].final_rho - results[0].final_rho) == 0.0,
              "multi-threaded causal IV governor deterministic under TSan");
    }
}

} // namespace

int main() {
    test_real_getenv_single_threaded();
    test_strict_env_parsing_threadsafe();
    test_global_argmax_vs_greedy_and_concave_buckets();
    test_negative_controls_and_legacy_identity();
    test_simpsons_paradox_and_lossless_stream();
    test_threaded_tsan_determinism();
    std::printf("PASS causal-iv-governor-fixture: checks=%d\n", g_checks.load(std::memory_order_relaxed));
    return 0;
}
