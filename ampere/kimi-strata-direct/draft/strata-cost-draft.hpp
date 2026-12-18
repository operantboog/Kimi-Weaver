#pragma once

#include "ergo-draft-governor.h"
#include "k31_causal_iv_governor.hpp"

#include <cmath>

// Strata captures 1/3/5/7 target rows. Compare the same Fable objective
// at the supported two-token boundaries before selecting a proposal.
inline int strata_cost_draft(ergo_draft_governor & gov, const float * confidence,
                            int max_even, int minimum) {
    if (!confidence || max_even < 2 || minimum > max_even) return -1;
    for (int k = 0; k < max_even; ++k) {
        if (!std::isfinite(confidence[k]) || confidence[k] < 0.0f || confidence[k] > 1.001f) return -1;
    }
    gov.begin_draft();
    const float rho = gov.rho();
    int best = minimum > 0 ? std::max(2, (minimum + 1) & ~1) : 0;
    float best_rate = best ? -1.0f : 1.0f / rho;
    for (int k = 1; k <= max_even; ++k) {
        gov.consider(confidence[k - 1], false);
        if ((k & 1) || k < minimum) continue;
        const float rate = (1.0f + gov.expected) / (rho + k);
        if (rate > best_rate) {
            best = k;
            best_rate = rate;
        }
    }
    if (gov.explore_every > 0 && gov.n_drafts % uint64_t(gov.explore_every) == 0)
        best = std::min(max_even, best + 2);
    gov.commit_draft(best);
    return best;
}

// Default-OFF opt-in (#127) Causal-IV + Global-Argmax Strata adapter.
// Active only when the caller enables K31_DSPARK_CAUSAL_IV=1.
inline int strata_causal_iv_draft(k31_causal_iv::CausalIvGovernor & gov,
                                  const float * confidence,
                                  int max_even,
                                  int minimum,
                                  const k31_causal_iv::CostTable * custom_costs = nullptr) {
    return gov.select_even_k(confidence, max_even, minimum, custom_costs);
}
