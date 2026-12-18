#pragma once

// Lossless Causal-IV + Global-Argmax Draft-Length Governor for Kimi Strata DSpark (#127).
//
// Default-OFF opt-in path gated by K31_DSPARK_CAUSAL_IV=1.
//
// Key properties:
//   1. Global argmax over discrete even-bucket draft lengths k in {0, 2, 4, 6}
//      (matching Strata CUDA-Graph target verification widths W in {1, 3, 5, 7}),
//      maximizing E[committed(k)] / C(k) without stopping early at local minima
//      under concave cold-expert union costs or discrete bucket step costs.
//   2. Randomized z in {0, 1} causal instrumental-variable (IV) probe with a
//      deterministic seedable xorshift64* PRNG. Decouples same-step draft-length
//      treatment from same-step unobserved cold-expert base latency, avoiding the
//      Simpson's-paradox sign flip of naive online OLS (where hard low-confidence
//      tokens with higher base latency flip c_hat negative and pin rho to rho_max).
//   3. Strict decimal-only environment parsing (rejecting whitespace, signs, hex,
//      leading zeros, floats, empty strings, and out-of-range values) with
//      fail-closed refusal (disabled + valid=false) on malformed configuration.
//   4. Zero target logit or token modification: selects only draft length k.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace k31_causal_iv {

enum class EnvStatus : uint8_t {
    Unset   = 0,
    Valid   = 1,
    Invalid = 2,
};

// Strict ASCII decimal-only unsigned integer parser.
// Rejects nullptr, empty string, whitespace, signs (+/-), hex (0x...), floats,
// leading zeros on multi-digit numbers ("00", "01"), overflow, and out-of-range values.
inline bool parse_strict_uint64(const char * s, uint64_t & out,
                                uint64_t min_val, uint64_t max_val) noexcept {
    if (!s || s[0] == '\0') {
        return false;
    }
    if (s[0] == '0' && s[1] != '\0') {
        return false;
    }
    uint64_t acc = 0u;
    for (const char * p = s; *p != '\0'; ++p) {
        const unsigned char ch = static_cast<unsigned char>(*p);
        if (ch < static_cast<unsigned char>('0') || ch > static_cast<unsigned char>('9')) {
            return false;
        }
        const uint64_t digit = static_cast<uint64_t>(ch - static_cast<unsigned char>('0'));
        if (acc > (std::numeric_limits<uint64_t>::max() - digit) / 10u) {
            return false;
        }
        acc = acc * 10u + digit;
    }
    if (acc < min_val || acc > max_val) {
        return false;
    }
    out = acc;
    return true;
}

inline EnvStatus parse_env_uint64(const char * raw, uint64_t & out,
                                  uint64_t min_val, uint64_t max_val) noexcept {
    if (!raw) {
        return EnvStatus::Unset;
    }
    return parse_strict_uint64(raw, out, min_val, max_val)
        ? EnvStatus::Valid
        : EnvStatus::Invalid;
}

inline EnvStatus parse_env_bool01(const char * raw, bool & out) noexcept {
    uint64_t val = 0u;
    const EnvStatus st = parse_env_uint64(raw, val, 0u, 1u);
    if (st == EnvStatus::Valid) {
        out = (val == 1u);
    }
    return st;
}

struct EnvConfig {
    static constexpr uint32_t kDefaultProbeEvery = 8u;
    static constexpr uint64_t kDefaultSeed       = 0x12345678ULL; // 305419896
    static constexpr uint32_t kDefaultMinProbes  = 24u;
    static constexpr uint32_t kDefaultRhoMilli   = 10000u;        // rho_fallback = 10.0

    bool         enabled        = false;
    bool         valid          = true;
    bool         trace          = false;
    uint32_t     probe_every    = kDefaultProbeEvery;
    uint64_t     seed           = kDefaultSeed;
    uint32_t     min_probes     = kDefaultMinProbes;
    double       rho_fallback   = 10.0;
    const char * error_var      = nullptr;
};

template <typename GetEnvFn>
inline EnvConfig parse_env_config_with(GetEnvFn && get_env) noexcept {
    EnvConfig cfg{};
    auto fail = [&](const char * var_name) noexcept -> EnvConfig {
        cfg.enabled = false;
        cfg.valid = false;
        cfg.error_var = var_name;
        return cfg;
    };

    bool en = false;
    const EnvStatus en_st = parse_env_bool01(get_env("K31_DSPARK_CAUSAL_IV"), en);
    if (en_st == EnvStatus::Invalid) {
        return fail("K31_DSPARK_CAUSAL_IV");
    }
    if (en_st == EnvStatus::Unset || !en) {
        cfg.enabled = false;
        cfg.valid = true;
        return cfg;
    }

    cfg.enabled = true;

    uint64_t probe_every = EnvConfig::kDefaultProbeEvery;
    const EnvStatus pe_st = parse_env_uint64(get_env("K31_DSPARK_CAUSAL_IV_PROBE_EVERY"), probe_every, 0u, 1024u);
    if (pe_st == EnvStatus::Invalid) {
        return fail("K31_DSPARK_CAUSAL_IV_PROBE_EVERY");
    }
    if (pe_st == EnvStatus::Valid) {
        cfg.probe_every = static_cast<uint32_t>(probe_every);
    }

    uint64_t seed = EnvConfig::kDefaultSeed;
    const EnvStatus sd_st = parse_env_uint64(
        get_env("K31_DSPARK_CAUSAL_IV_SEED"), seed, 1u, std::numeric_limits<uint64_t>::max());
    if (sd_st == EnvStatus::Invalid) {
        return fail("K31_DSPARK_CAUSAL_IV_SEED");
    }
    if (sd_st == EnvStatus::Valid) {
        cfg.seed = seed;
    }

    uint64_t min_probes = EnvConfig::kDefaultMinProbes;
    const EnvStatus mp_st = parse_env_uint64(get_env("K31_DSPARK_CAUSAL_IV_MIN_PROBES"), min_probes, 4u, 4096u);
    if (mp_st == EnvStatus::Invalid) {
        return fail("K31_DSPARK_CAUSAL_IV_MIN_PROBES");
    }
    if (mp_st == EnvStatus::Valid) {
        cfg.min_probes = static_cast<uint32_t>(min_probes);
    }

    uint64_t rho_milli = EnvConfig::kDefaultRhoMilli;
    const EnvStatus rm_st = parse_env_uint64(get_env("K31_DSPARK_CAUSAL_IV_RHO_MILLI"), rho_milli, 2000u, 64000u);
    if (rm_st == EnvStatus::Invalid) {
        return fail("K31_DSPARK_CAUSAL_IV_RHO_MILLI");
    }
    if (rm_st == EnvStatus::Valid) {
        cfg.rho_fallback = static_cast<double>(rho_milli) / 1000.0;
    }

    bool trace = false;
    const EnvStatus tr_st = parse_env_bool01(get_env("K31_DSPARK_CAUSAL_IV_TRACE"), trace);
    if (tr_st == EnvStatus::Invalid) {
        return fail("K31_DSPARK_CAUSAL_IV_TRACE");
    }
    if (tr_st == EnvStatus::Valid) {
        cfg.trace = trace;
    }

    return cfg;
}

inline EnvConfig parse_env_config() noexcept {
    return parse_env_config_with([](const char * name) noexcept -> const char * {
        return std::getenv(name);
    });
}

// =========================================================================
// Discrete Verification Cost Table C(k) for k in [0..K_max]
// Supports linear C(k)=rho+k, discrete CUDA-Graph buckets {1,3,5,7}, and
// concave coupon-collector cold-expert union cost curves.
// =========================================================================
struct CostTable {
    static constexpr size_t kMaxK = 64u;
    std::vector<double> step_ms; // size = K_max + 1; step_ms[k] = cost of verifying 1 + k rows

    bool is_valid() const noexcept {
        if (step_ms.size() < 2u || step_ms.size() > kMaxK + 1u) {
            return false;
        }
        for (size_t k = 0u; k < step_ms.size(); ++k) {
            if (!std::isfinite(step_ms[k]) || !(step_ms[k] > 0.0)) {
                return false;
            }
            const double max_rate = static_cast<double>(1u + k) / step_ms[k];
            if (!std::isfinite(max_rate) || !(max_rate > 0.0)) {
                return false;
            }
            if (k > 0u && step_ms[k] < step_ms[k - 1u]) {
                return false;
            }
        }
        return true;
    }

    uint32_t k_max() const noexcept {
        return step_ms.empty() ? 0u : static_cast<uint32_t>(step_ms.size() - 1u);
    }
};

inline bool validate_survival_curve(const double * s, uint32_t len) noexcept {
    if (!s || len == 0u || len > CostTable::kMaxK) {
        return false;
    }
    for (uint32_t i = 0u; i < len; ++i) {
        if (!std::isfinite(s[i]) || s[i] < 0.0 || s[i] > 1.0) {
            return false;
        }
        if (i > 0u && s[i] > s[i - 1u]) {
            return false;
        }
    }
    return true;
}

inline double expected_commits(const double * s, uint32_t k) noexcept {
    double tok = 1.0;
    for (uint32_t i = 0u; i < k; ++i) {
        tok += s[i];
    }
    return tok;
}

// Round minimum draft length up to the next valid step boundary (e.g. even for step_k=2).
inline uint32_t align_min_k(uint32_t min_k, uint32_t step_k) noexcept {
    if (min_k == 0u || step_k <= 1u) {
        return min_k;
    }
    const uint32_t rem = min_k % step_k;
    return rem == 0u ? min_k : (min_k + (step_k - rem));
}

// Exact Global Argmax over k in {eff_min, eff_min + step_k, ..., max_k}.
// Evaluates every supported bucket in O(K_max) without stopping early at local minima.
// Strict > tie-breaking keeps smaller k (fewer speculative rows) on exact ties.
// Returns -1 on invalid inputs.
inline int choose_k_global_argmax(const CostTable & ct,
                                  const double * surv,
                                  uint32_t max_k,
                                  uint32_t min_k = 0u,
                                  uint32_t step_k = 2u) noexcept {
    if (step_k == 0u || !ct.is_valid() || !validate_survival_curve(surv, max_k)) {
        return -1;
    }
    if (max_k > ct.k_max() || (max_k % step_k) != 0u) {
        return -1;
    }
    const uint32_t eff_min = align_min_k(min_k, step_k);
    if (eff_min > max_k) {
        return -1;
    }

    uint32_t best_k = eff_min;
    double tok = expected_commits(surv, eff_min);
    double best_rate = tok / ct.step_ms[eff_min];
    if (!std::isfinite(best_rate) || !(best_rate > 0.0)) {
        return -1;
    }

    for (uint32_t k = eff_min + step_k; k <= max_k; k += step_k) {
        for (uint32_t i = k - step_k; i < k; ++i) {
            tok += surv[i];
        }
        const double rate = tok / ct.step_ms[k];
        if (!std::isfinite(rate) || !(rate > 0.0)) {
            return -1;
        }
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return static_cast<int>(best_k);
}

// Greedy 1-step local marginal stopper (provided for regression comparison against global argmax).
inline int choose_k_greedy_one_step(const CostTable & ct,
                                    const double * surv,
                                    uint32_t max_k,
                                    uint32_t min_k = 0u,
                                    uint32_t step_k = 1u) noexcept {
    if (step_k == 0u || !ct.is_valid() || !validate_survival_curve(surv, max_k)) {
        return -1;
    }
    if (max_k > ct.k_max() || (max_k % step_k) != 0u) {
        return -1;
    }
    const uint32_t eff_min = align_min_k(min_k, step_k);
    if (eff_min > max_k) {
        return -1;
    }

    uint32_t cur_k = eff_min;
    double cur_tok = expected_commits(surv, cur_k);
    double cur_rate = cur_tok / ct.step_ms[cur_k];
    if (!std::isfinite(cur_rate) || !(cur_rate > 0.0)) {
        return -1;
    }

    while (cur_k + step_k <= max_k) {
        double next_tok = cur_tok;
        for (uint32_t i = cur_k; i < cur_k + step_k; ++i) {
            next_tok += surv[i];
        }
        const uint32_t next_k = cur_k + step_k;
        const double next_rate = next_tok / ct.step_ms[next_k];
        if (!std::isfinite(next_rate) || !(next_rate > 0.0)) {
            return -1;
        }
        if (next_rate > cur_rate) {
            cur_tok = next_tok;
            cur_rate = next_rate;
            cur_k = next_k;
        } else {
            break;
        }
    }
    return static_cast<int>(cur_k);
}

// =========================================================================
// Online Survival Calibrator (16-bin empirical Bayes shrinkage)
// =========================================================================
struct SurvivalCalibrator {
    static constexpr uint32_t kBins = 16u;
    double prior_weight = 8.0;
    std::array<double, kBins> seen{};
    std::array<double, kBins> hit{};

    static uint32_t bin_of(double x) noexcept {
        if (!(x > 0.0)) {
            return 0u;
        }
        if (x >= 1.0) {
            return kBins - 1u;
        }
        const uint32_t b = static_cast<uint32_t>(x * static_cast<double>(kBins));
        return (b >= kBins) ? (kBins - 1u) : b;
    }

    double survival(double proxy) const noexcept {
        const double p = std::isfinite(proxy) ? std::min(1.0, std::max(0.0, proxy)) : 0.0;
        const uint32_t b = bin_of(p);
        return (hit[b] + prior_weight * p) / (seen[b] + prior_weight);
    }

    void observe(const double * kept_proxies, size_t n_kept, uint32_t n_accepted) noexcept {
        if (!kept_proxies) {
            return;
        }
        const size_t acc = std::min<size_t>(n_accepted, n_kept);
        for (size_t i = 0u; i < n_kept; ++i) {
            const uint32_t b = bin_of(kept_proxies[i]);
            if (seen[b] >= 4096.0) {
                seen[b] *= 0.5;
                hit[b] *= 0.5;
            }
            seen[b] += 1.0;
            if (i < acc) {
                hit[b] += 1.0;
            }
        }
    }
};

// =========================================================================
// Randomized Causal Probe (IV) Marginal Cost Estimator
//   On scheduled probe steps, assigns z in {0, 1} by an independent coin flip
//   after selecting k_base and executes k_exec = k_base + z * step_k.
//   Wald slope c_hat = (E[t|z=1] - E[t|z=0]) / (E[k|z=1] - E[k|z=0])
//   decouples treatment from same-step unobserved cold-expert base latency.
// =========================================================================
struct CausalIvCostEstimator {
    double decay              = 0.998;
    double n0                 = 0.0;
    double sum_t0             = 0.0;
    double sum_k0             = 0.0;
    double n1                 = 0.0;
    double sum_t1             = 0.0;
    double sum_k1             = 0.0;
    double min_probes_per_arm = 24.0;
    double rho_fallback       = 10.0;
    double rho_min            = 2.0;
    double rho_max            = 64.0;

    bool observe_probe(bool treated_z1, uint32_t k_exec, double step_ms) noexcept {
        if (!std::isfinite(step_ms) || !(step_ms > 0.0)) {
            return false;
        }
        if (treated_z1) {
            n1     = n1     * decay + 1.0;
            sum_t1 = sum_t1 * decay + step_ms;
            sum_k1 = sum_k1 * decay + static_cast<double>(k_exec);
        } else {
            n0     = n0     * decay + 1.0;
            sum_t0 = sum_t0 * decay + step_ms;
            sum_k0 = sum_k0 * decay + static_cast<double>(k_exec);
        }
        return true;
    }

    bool fit(double & fixed_ms, double & pos_ms) const noexcept {
        if (n0 < min_probes_per_arm || n1 < min_probes_per_arm) {
            return false;
        }
        const double mt0 = sum_t0 / n0;
        const double mt1 = sum_t1 / n1;
        const double mk0 = sum_k0 / n0;
        const double mk1 = sum_k1 / n1;
        const double dk  = mk1 - mk0;
        if (!std::isfinite(dk) || dk < 0.25) {
            return false;
        }
        pos_ms = (mt1 - mt0) / dk;
        const double f0 = mt0 - pos_ms * mk0;
        const double f1 = mt1 - pos_ms * mk1;
        fixed_ms = 0.5 * (f0 + f1);
        return std::isfinite(fixed_ms) && std::isfinite(pos_ms);
    }

    double rho() const noexcept {
        double f = 0.0, c = 0.0;
        if (!fit(f, c)) {
            return std::clamp(rho_fallback, rho_min, rho_max);
        }
        if (f <= 0.0) {
            return rho_min;
        }
        if (c <= f / rho_max) {
            return rho_max;
        }
        return std::clamp(f / c, rho_min, rho_max);
    }
};

// =========================================================================
// Full Strata Causal-IV + Global-Argmax Draft Governor
// =========================================================================
struct CausalIvGovernor {
    SurvivalCalibrator    calibrator{};
    CausalIvCostEstimator estimator{};

    uint32_t probe_every = EnvConfig::kDefaultProbeEvery;
    uint64_t init_seed   = EnvConfig::kDefaultSeed;
    uint64_t rng_state   = EnvConfig::kDefaultSeed;

    std::vector<double> proxies;
    uint64_t n_drafts       = 0u;
    uint64_t n_observed     = 0u;
    int64_t  t_last_us      = -1;
    uint32_t k_last         = 0u;
    bool     last_was_probe = false;
    bool     last_probe_z   = false;
    uint32_t last_probe_k   = 0u;

    void configure(const EnvConfig & cfg) noexcept {
        probe_every = cfg.probe_every;
        init_seed = cfg.seed == 0u ? EnvConfig::kDefaultSeed : cfg.seed;
        rng_state = init_seed;
        estimator.min_probes_per_arm = static_cast<double>(cfg.min_probes);
        estimator.rho_fallback = cfg.rho_fallback;
    }

    void reset_preserve_config() noexcept {
        const uint32_t saved_probe_every = probe_every;
        const uint64_t saved_seed = init_seed;
        const double saved_min_probes = estimator.min_probes_per_arm;
        const double saved_rho_fallback = estimator.rho_fallback;
        *this = CausalIvGovernor{};
        probe_every = saved_probe_every;
        init_seed = saved_seed == 0u ? EnvConfig::kDefaultSeed : saved_seed;
        rng_state = init_seed;
        estimator.min_probes_per_arm = saved_min_probes;
        estimator.rho_fallback = saved_rho_fallback;
    }

    // Deterministic xorshift64* coin flip z in {0, 1}, matching #127.
    bool next_coin() noexcept {
        if (rng_state == 0u) {
            rng_state = EnvConfig::kDefaultSeed;
        }
        rng_state ^= (rng_state >> 12);
        rng_state ^= (rng_state << 25);
        rng_state ^= (rng_state >> 27);
        return ((rng_state * 0x2545F4914F6CDD1DULL) >> 63) != 0u;
    }

    double rho() const noexcept {
        return estimator.rho();
    }

    void reset_clock() noexcept {
        t_last_us = -1;
        last_was_probe = false;
        last_probe_z = false;
        last_probe_k = 0u;
    }

    // Close the timing interval for the previous draft step.
    // Only valid un-overridden IV probe steps update the causal cost estimator.
    void tick(int64_t now_us) noexcept {
        if (t_last_us >= 0 && now_us > t_last_us) {
            const double step_ms = static_cast<double>(now_us - t_last_us) / 1000.0;
            if (step_ms > 0.0 && step_ms < 2000.0 && last_was_probe) {
                (void)estimator.observe_probe(last_probe_z, last_probe_k, step_ms);
            }
        }
        last_was_probe = false;
        last_probe_z = false;
        last_probe_k = 0u;
        t_last_us = now_us;
    }

    // Select an even draft length k in {0, 2, 4, ..., max_even} via global argmax
    // over E[committed(k)] / C(k), applying the randomized z in {0, 1} IV probe
    // on every probe_every-th draft (shifting by +0 or +2 to stay on even CUDA-Graph buckets).
    // Returns -1 without mutating state if inputs are invalid.
    int select_even_k(const float * confidence,
                      int max_even,
                      int minimum,
                      const CostTable * custom_costs = nullptr) {
        if (!confidence || max_even < 2 || max_even > static_cast<int>(CostTable::kMaxK) ||
            (max_even & 1) != 0 || minimum < 0 || minimum > max_even) {
            return -1;
        }
        const uint32_t umax = static_cast<uint32_t>(max_even);
        const uint32_t umin = static_cast<uint32_t>(minimum);
        const uint32_t eff_min = align_min_k(umin, 2u);
        if (eff_min > umax) {
            return -1;
        }
        if (custom_costs && (!custom_costs->is_valid() || custom_costs->k_max() < umax)) {
            return -1;
        }

        std::array<double, CostTable::kMaxK> raw_proxies{};
        std::array<double, CostTable::kMaxK> surv{};
        double prod = 1.0;
        double last_s = 1.0;
        for (uint32_t i = 0u; i < umax; ++i) {
            const float cf = confidence[i];
            if (!std::isfinite(cf) || cf < 0.0f || cf > 1.001f) {
                return -1;
            }
            const double p = std::min(1.0, std::max(0.0, static_cast<double>(cf)));
            prod *= p;
            raw_proxies[i] = prod;
            const double s = std::min(last_s, calibrator.survival(prod));
            surv[i] = s;
            last_s = s;
        }

        CostTable linear_ct{};
        const CostTable * ct_ptr = custom_costs;
        if (!ct_ptr) {
            const double r = estimator.rho();
            linear_ct.step_ms.resize(static_cast<size_t>(umax) + 1u);
            for (uint32_t k = 0u; k <= umax; ++k) {
                linear_ct.step_ms[k] = r + static_cast<double>(k);
            }
            ct_ptr = &linear_ct;
        }

        const int picked = choose_k_global_argmax(*ct_ptr, surv.data(), umax, eff_min, /*step_k=*/2u);
        if (picked < 0) {
            return -1;
        }

        uint32_t k_exec = static_cast<uint32_t>(picked);
        const uint64_t call_idx = n_drafts++;
        if (probe_every > 0u && (call_idx % static_cast<uint64_t>(probe_every) == 0u) &&
            umax >= eff_min + 2u) {
            const uint32_t k_base = std::min<uint32_t>(k_exec, umax - 2u);
            const bool z = next_coin();
            k_exec = k_base + (z ? 2u : 0u);
            last_was_probe = true;
            last_probe_z = z;
            last_probe_k = k_exec;
        } else {
            last_was_probe = false;
            last_probe_z = false;
            last_probe_k = 0u;
        }

        proxies.assign(raw_proxies.begin(), raw_proxies.begin() + static_cast<ptrdiff_t>(k_exec));
        k_last = k_exec;
        return static_cast<int>(k_exec);
    }

    // Record the final kept draft length after downstream truncation/clamping.
    // If downstream altered the probed length, invalidate the probe so the IV
    // estimator is never contaminated by post-treatment overrides.
    void commit_draft(size_t n_kept) noexcept {
        if (last_was_probe && n_kept != static_cast<size_t>(last_probe_k)) {
            last_was_probe = false;
            last_probe_z = false;
            last_probe_k = 0u;
        }
        if (proxies.size() > n_kept) {
            proxies.resize(n_kept);
        }
        k_last = static_cast<uint32_t>(proxies.size());
    }

    void observe(int n_accepted) noexcept {
        const uint32_t acc = n_accepted > 0 ? static_cast<uint32_t>(n_accepted) : 0u;
        if (!proxies.empty()) {
            calibrator.observe(proxies.data(), proxies.size(), acc);
            ++n_observed;
        }
        proxies.clear();
    }
};

} // namespace k31_causal_iv
