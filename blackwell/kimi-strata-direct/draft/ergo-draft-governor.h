#pragma once

// Cost-aware draft-length governor for DSpark block drafts.
//
// A fixed confidence threshold cuts a draft at the same place whatever one
// more verified position costs. This governor keeps draft position k+1 only
// when that raises expected committed tokens per millisecond.
//
// With k drafts a verify step costs F + c*k and commits 1 + A(k) tokens, where
// A(k) = s[1] + ... + s[k] and s[i] is the probability that the first i draft
// tokens are all accepted. Position k+1 pays for itself exactly when
//
//     s[k+1] * (rho + k) > 1 + A(k),      rho = F / c.
//
// s is non-increasing, so stopping at the first position that fails is optimal.
//
// Two things are learned while decoding and neither changes target logits:
//   - s is calibrated against what the target actually accepted. The proxy is
//     the running product of the drafter's per-position confidence. Each bin
//     starts at the proxy's own value and moves to the observed frequency.
//   - rho is fitted from wall time between drafts against draft length, so a
//     position that drags in cold experts raises c and shortens later drafts.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

struct ergo_draft_governor {
    static constexpr int   n_bins  = 16;
    static constexpr float rho_min = 2.0f;
    static constexpr float rho_max = 64.0f;

    // Step cost over the cost of one more position. Used until the fit is trusted.
    float rho_config = 12.0f;
    bool  online_cost = true;
    // Pseudo-count that holds a calibration bin at its prior.
    float prior_weight = 8.0f;
    // Every Nth draft carries one position past the rule so that bins below
    // the cut keep receiving labels. 0 disables.
    int explore_every = 16;

    std::array<double, n_bins> seen{};
    std::array<double, n_bins> hit{};

    // Exponentially weighted fit of step_ms against draft length.
    double fit_decay = 0.995;
    double fit_w = 0.0, fit_k = 0.0, fit_t = 0.0, fit_kk = 0.0, fit_kt = 0.0;

    std::vector<float> proxies; // survival proxy of each kept position
    float    proxy = 1.0f;
    float    expected = 0.0f;   // A(k) over the kept positions
    float    last_survival = 1.0f;
    bool     explored = false;
    uint64_t n_drafts = 0;
    uint64_t n_observed = 0;
    int64_t  t_last_us = -1;
    int      k_last = 0;

    static int bin_of(float x) {
        const float clamped = std::min(1.0f, std::max(0.0f, x));
        return std::min(n_bins - 1, int(clamped * n_bins));
    }

    // Calibrated probability that a prefix with this proxy is fully accepted.
    float survival(float x) const {
        const float prior = std::min(1.0f, std::max(0.0f, x));
        const int b = bin_of(prior);
        return float((hit[b] + double(prior_weight) * prior) / (seen[b] + double(prior_weight)));
    }

    bool cost_fit(double & fixed_ms, double & position_ms) const {
        if (fit_w < 32.0) {
            return false;
        }
        const double mean_k = fit_k / fit_w;
        const double mean_t = fit_t / fit_w;
        const double var_k = fit_kk / fit_w - mean_k * mean_k;
        if (var_k < 0.25) {
            return false;
        }
        position_ms = (fit_kt / fit_w - mean_k * mean_t) / var_k;
        fixed_ms = mean_t - position_ms * mean_k;
        return true;
    }

    float rho() const {
        double fixed_ms = 0.0, position_ms = 0.0;
        if (!online_cost || !cost_fit(fixed_ms, position_ms)) {
            return std::min(rho_max, std::max(rho_min, rho_config));
        }
        if (fixed_ms <= 0.0) {
            return rho_min;
        }
        if (position_ms <= fixed_ms / rho_max) {
            return rho_max;
        }
        return std::min(rho_max, std::max(rho_min, float(fixed_ms / position_ms)));
    }

    // A new prompt: the gap since the last draft is not a decode step.
    void reset_clock() {
        t_last_us = -1;
    }

    // Call when a draft starts. Closes the step that the previous draft began.
    void tick(int64_t now_us) {
        if (t_last_us >= 0) {
            const double step_ms = double(now_us - t_last_us) / 1000.0;
            if (step_ms > 0.0 && step_ms < 2000.0) {
                fit_w  = fit_w  * fit_decay + 1.0;
                fit_k  = fit_k  * fit_decay + k_last;
                fit_t  = fit_t  * fit_decay + step_ms;
                fit_kk = fit_kk * fit_decay + double(k_last) * k_last;
                fit_kt = fit_kt * fit_decay + double(k_last) * step_ms;
            }
        }
        t_last_us = now_us;
    }

    void begin_draft() {
        proxies.clear();
        proxy = 1.0f;
        expected = 0.0f;
        last_survival = 1.0f;
        explored = false;
        ++n_drafts;
    }

    // Offer the next draft position. Returns false to end the draft here.
    // can_truncate is false while the draft is below its required minimum.
    bool consider(float p_step, bool can_truncate) {
        const float p = std::min(1.0f, std::max(0.0f, p_step));
        const float next_proxy = proxy * p;
        const float s = std::min(last_survival, survival(next_proxy));
        const int k = int(proxies.size());
        if (can_truncate && !(s * (rho() + k) > 1.0f + expected)) {
            const bool explore = explore_every > 0 && !explored && n_drafts % uint64_t(explore_every) == 0;
            if (!explore) {
                return false;
            }
            explored = true;
        }
        proxies.push_back(next_proxy);
        proxy = next_proxy;
        expected += s;
        last_survival = s;
        return true;
    }

    // The caller may shorten or drop the draft after the loop.
    void commit_draft(size_t n_kept) {
        if (proxies.size() > n_kept) {
            proxies.resize(n_kept);
        }
        k_last = int(proxies.size());
    }

    // The target accepted the first n_accepted tokens of the last draft.
    void observe(int n_accepted) {
        for (size_t i = 0; i < proxies.size(); ++i) {
            const int b = bin_of(proxies[i]);
            if (seen[b] >= 4096.0) {
                // Halve old evidence so the table follows a change of regime.
                seen[b] *= 0.5;
                hit[b] *= 0.5;
            }
            seen[b] += 1.0;
            if (int(i) < n_accepted) {
                hit[b] += 1.0;
            }
        }
        if (!proxies.empty()) {
            ++n_observed;
        }
        proxies.clear();
    }
};
