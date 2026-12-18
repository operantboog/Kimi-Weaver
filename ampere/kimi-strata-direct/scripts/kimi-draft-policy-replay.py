#!/usr/bin/env python3
"""Offline lossless draft-length and prompt-lookup replay simulator for Kimi Strata-Direct.

Strictly CPU-only, Python 3 standard library only, forces CUDA_VISIBLE_DEVICES="",
reads no model weights or private files, and never modifies target token logits.

Exact C++ parity twins included from kimi-strata-direct/draft/:
  - k31_causal_iv_governor.hpp  (CostTable, SurvivalCalibrator, CausalIvCostEstimator,
                                 CausalIvGovernor, xorshift64*, global argmax vs greedy,
                                 strict decimal env parsing)
  - k31_strata_prompt_lookup.hpp (PromptLookup 3-gram-anchored contiguous span matcher)
  - phase-estimates.hpp          (k31_phase_adapt_estimates prior survival and step curves)

Subcommands:
  parse-log FILE [--json]
      Parse real LLAMA_SPEC_PROF=1 / [K31-Spec-Prof] / [K31-PhaseAdapt] /
      [K31-CAUSAL-IV] / [STRATA-COST] / [STRATA-FABLE-TARGET] / [K31-Dcut] logs
      or structured JSONL step traces into regime-segmented acceptance statistics
      (think, tool_call, answer) and an OLS-fitted verification cost curve.

  replay FILE [--curve baseline|baseline_with_draft|post_150_155|post_150_155_with_draft|fitted|custom]
              [--base-ms F] [--per-row-ms F] [--neural-draft-ms F] [--prompt-lookup-ms F]
              [--kda-saving-ms F] [--hot-v2-row-saving-ms F] [--seed N] [--json]
      Evaluate counterfactual lossless draft-length policies over W in {1, 3, 5, 7}
      (k in {0, 2, 4, 6}) under committed-token / decode-second accounting
      (docs/serving-objective.md).

  stress [--turns N] [--context-tokens 131072] [--seed N] [--json]
      Run the deterministic 131K multi-turn tool-call synthetic stress generator,
      verifying zero Causal-IV estimator bias under confounding, monotonic bounds,
      100% lossless token parity, and expected tok/s deltas under both the measured
      ROMED8 baseline curve (83.0 + 14.8 * W ms) and the projected post-#150+#155
      curve (77.8 + 13.2 * W ms; -5.2 ms KDA + hot-IQ2 v2 row savings).

  self-test (or --self-test)
      Execute all deterministic parity, bias, bound, lossless, and 131K stress checks.

Evidence labels:
  (A) Proposed synthetic model / projected curve: counterfactual replay rates,
      synthetic 131K multi-turn stress fixtures, and projected post-#150+#155 deltas.
  (B) Offline engine arithmetic / source constants: exact governor and prompt-lookup
      equations from kimi-strata-direct/draft/ and the published arm-T fit
      83.0 + 14.8 * W ms from kimi-strata-direct/README.md.
  (C) Measured device evidence: none (offline CPU simulator only).
"""

from __future__ import annotations

import argparse
import bisect
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

# ---------------------------------------------------------------------------
# Constants matching kimi-strata-direct/draft/ and kimi-strata-direct/README.md
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1
UINT64_MAX = MASK64
XORSHIFT64_STAR_MULT = 0x2545F4914F6CDD1D

VALID_WIDTHS: Tuple[int, ...] = (1, 3, 5, 7)
VALID_KS: Tuple[int, ...] = (0, 2, 4, 6)
REGIMES: Tuple[str, ...] = ("think", "tool_call", "answer")

# (B) Published arm-T fit in kimi-strata-direct/README.md:
#     span_ms(W) = 83.0 + 14.8 * W  (W = 1 + k in {1, 3, 5, 7})
BASELINE_BASE_MS = 83.0
BASELINE_PER_ROW_MS = 14.8

# (A) Projected post-#150 (KDA 6-proj fused) + #155 (hot IQ2 v2 SM86) savings:
#     -5.2 ms fixed dense/KDA saving + -1.6 ms/row hot-IQ2 v2 slope saving.
DEFAULT_KDA_SAVING_MS = 5.2
DEFAULT_HOT_V2_ROW_SAVING_MS = 1.6
DEFAULT_NEURAL_DRAFT_MS = 14.5
DEFAULT_PROMPT_LOOKUP_MS = 0.05

# (B) Exact priors from kimi-strata-direct/draft/phase-estimates.hpp
PHASE_EST_SURV_EWMA: Tuple[Tuple[float, ...], Tuple[float, ...]] = (
    (0.68, 0.46, 0.31, 0.21, 0.14, 0.09),  # phase 0: think
    (0.84, 0.71, 0.60, 0.50, 0.42, 0.35),  # phase 1: answer/response
)
PHASE_EST_CUM_CONF_EWMA: Tuple[Tuple[float, ...], Tuple[float, ...]] = (
    (0.42, 0.22, 0.12, 0.07, 0.04, 0.025),
    (0.72, 0.54, 0.40, 0.30, 0.22, 0.16),
)
PHASE_EST_STEP_MS_EWMA: Tuple[float, ...] = (126.0, 133.0, 152.0, 171.0)


# ---------------------------------------------------------------------------
# Strict decimal env parsing (exact twin of k31_causal_iv_governor.hpp)
# ---------------------------------------------------------------------------
ENV_UNSET = 0
ENV_VALID = 1
ENV_INVALID = 2


def parse_strict_uint64(raw: Optional[str], min_val: int, max_val: int) -> Tuple[bool, int]:
    """Strict ASCII decimal-only unsigned 64-bit parser matching C++ parse_strict_uint64."""
    if raw is None or raw == "":
        return False, 0
    if raw[0] == "0" and len(raw) > 1:
        return False, 0
    acc = 0
    for ch in raw:
        o = ord(ch)
        if o < 48 or o > 57:
            return False, 0
        digit = o - 48
        if acc > (UINT64_MAX - digit) // 10:
            return False, 0
        acc = acc * 10 + digit
    if acc < min_val or acc > max_val:
        return False, 0
    return True, acc


def parse_env_uint64(raw: Optional[str], min_val: int, max_val: int) -> Tuple[int, int]:
    if raw is None:
        return ENV_UNSET, 0
    ok, val = parse_strict_uint64(raw, min_val, max_val)
    return (ENV_VALID, val) if ok else (ENV_INVALID, 0)


def parse_env_bool01(raw: Optional[str]) -> Tuple[int, bool]:
    st, val = parse_env_uint64(raw, 0, 1)
    return st, (val == 1)


@dataclass
class CausalIvEnvConfig:
    DEFAULT_PROBE_EVERY = 8
    DEFAULT_SEED = 0x12345678
    DEFAULT_MIN_PROBES = 24
    DEFAULT_RHO_MILLI = 10000

    enabled: bool = False
    valid: bool = True
    trace: bool = False
    probe_every: int = DEFAULT_PROBE_EVERY
    seed: int = DEFAULT_SEED
    min_probes: int = DEFAULT_MIN_PROBES
    rho_fallback: float = 10.0
    error_var: Optional[str] = None


def parse_causal_iv_env(get_env: Callable[[str], Optional[str]]) -> CausalIvEnvConfig:
    """Exact twin of k31_causal_iv::parse_env_config_with (fail-closed on malformed values)."""
    cfg = CausalIvEnvConfig()

    def fail(var_name: str) -> CausalIvEnvConfig:
        cfg.enabled = False
        cfg.valid = False
        cfg.error_var = var_name
        return cfg

    st, en = parse_env_bool01(get_env("K31_DSPARK_CAUSAL_IV"))
    if st == ENV_INVALID:
        return fail("K31_DSPARK_CAUSAL_IV")
    if st == ENV_UNSET or not en:
        cfg.enabled = False
        cfg.valid = True
        return cfg
    cfg.enabled = True

    st, val = parse_env_uint64(get_env("K31_DSPARK_CAUSAL_IV_PROBE_EVERY"), 0, 1024)
    if st == ENV_INVALID:
        return fail("K31_DSPARK_CAUSAL_IV_PROBE_EVERY")
    if st == ENV_VALID:
        cfg.probe_every = val

    st, val = parse_env_uint64(get_env("K31_DSPARK_CAUSAL_IV_SEED"), 1, UINT64_MAX)
    if st == ENV_INVALID:
        return fail("K31_DSPARK_CAUSAL_IV_SEED")
    if st == ENV_VALID:
        cfg.seed = val

    st, val = parse_env_uint64(get_env("K31_DSPARK_CAUSAL_IV_MIN_PROBES"), 4, 4096)
    if st == ENV_INVALID:
        return fail("K31_DSPARK_CAUSAL_IV_MIN_PROBES")
    if st == ENV_VALID:
        cfg.min_probes = val

    st, val = parse_env_uint64(get_env("K31_DSPARK_CAUSAL_IV_RHO_MILLI"), 2000, 64000)
    if st == ENV_INVALID:
        return fail("K31_DSPARK_CAUSAL_IV_RHO_MILLI")
    if st == ENV_VALID:
        cfg.rho_fallback = float(val) / 1000.0

    st, tr = parse_env_bool01(get_env("K31_DSPARK_CAUSAL_IV_TRACE"))
    if st == ENV_INVALID:
        return fail("K31_DSPARK_CAUSAL_IV_TRACE")
    if st == ENV_VALID:
        cfg.trace = tr

    return cfg


# ---------------------------------------------------------------------------
# Cost Curve & CostTable (exact twin of k31_causal_iv::CostTable)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VerificationCostCurve:
    """Parameterized ROMED8 verification + draft cost curve over W = 1 + k in {1, 3, 5, 7}."""

    name: str
    base_ms: float = BASELINE_BASE_MS
    per_row_ms: float = BASELINE_PER_ROW_MS
    neural_draft_ms: float = 0.0
    prompt_lookup_ms: float = 0.0
    custom_verify_ms: Optional[Tuple[float, ...]] = None  # optional explicit step_ms[0..6]
    evidence_label: str = "(B)"

    def verify_ms_for_k(self, k: int) -> float:
        if k < 0:
            raise ValueError(f"negative draft length k={k}")
        if self.custom_verify_ms is not None:
            return float(self.custom_verify_ms[k])
        width = 1 + k
        return self.base_ms + self.per_row_ms * float(width)

    def step_ms_for_k(self, k: int, used_prompt_lookup: bool = False) -> float:
        v_ms = self.verify_ms_for_k(k)
        if k == 0:
            return v_ms
        if used_prompt_lookup:
            return v_ms + self.prompt_lookup_ms
        return v_ms + self.neural_draft_ms

    def to_cost_table(self, max_k: int = 6, include_neural_draft: bool = True) -> "CostTable":
        if self.custom_verify_ms is not None:
            arr = [float(self.custom_verify_ms[k]) for k in range(max_k + 1)]
        else:
            arr = [
                self.verify_ms_for_k(k) + (self.neural_draft_ms if (include_neural_draft and k > 0) else 0.0)
                for k in range(max_k + 1)
            ]
        return CostTable(arr)

    def true_fixed_and_slope(self) -> Tuple[float, float]:
        """Return (f, c) for step_ms(k) = f + c * k (where W = 1 + k)."""
        f = self.base_ms + self.per_row_ms
        c = self.per_row_ms
        return f, c

    def true_rho(self) -> float:
        f, c = self.true_fixed_and_slope()
        return f / c

    def width_table_ms(self) -> Dict[int, float]:
        return {w: round(self.verify_ms_for_k(w - 1), 4) for w in VALID_WIDTHS}

    def to_dict(self) -> Dict[str, object]:
        f, c = self.true_fixed_and_slope()
        return {
            "name": self.name,
            "evidence_label": self.evidence_label,
            "base_ms": self.base_ms,
            "per_row_ms": self.per_row_ms,
            "fixed_k0_ms": round(f, 4),
            "slope_per_draft_tok_ms": round(c, 4),
            "true_rho": round(f / c, 4) if c > 0 else None,
            "neural_draft_ms": self.neural_draft_ms,
            "prompt_lookup_ms": self.prompt_lookup_ms,
            "verify_ms_by_width": self.width_table_ms(),
        }


def builtin_cost_curves(
    kda_saving_ms: float = DEFAULT_KDA_SAVING_MS,
    hot_v2_row_saving_ms: float = DEFAULT_HOT_V2_ROW_SAVING_MS,
    neural_draft_ms: float = DEFAULT_NEURAL_DRAFT_MS,
    prompt_lookup_ms: float = DEFAULT_PROMPT_LOOKUP_MS,
) -> Dict[str, VerificationCostCurve]:
    post_base = BASELINE_BASE_MS - kda_saving_ms
    post_row = BASELINE_PER_ROW_MS - hot_v2_row_saving_ms
    return {
        "baseline": VerificationCostCurve(
            name="romed8_baseline",
            base_ms=BASELINE_BASE_MS,
            per_row_ms=BASELINE_PER_ROW_MS,
            neural_draft_ms=0.0,
            prompt_lookup_ms=0.0,
            evidence_label="(B)",
        ),
        "baseline_with_draft": VerificationCostCurve(
            name="romed8_baseline_with_draft",
            base_ms=BASELINE_BASE_MS,
            per_row_ms=BASELINE_PER_ROW_MS,
            neural_draft_ms=neural_draft_ms,
            prompt_lookup_ms=prompt_lookup_ms,
            evidence_label="(A)",
        ),
        "post_150_155": VerificationCostCurve(
            name="romed8_post_150_155",
            base_ms=post_base,
            per_row_ms=post_row,
            neural_draft_ms=0.0,
            prompt_lookup_ms=0.0,
            evidence_label="(A)",
        ),
        "post_150_155_with_draft": VerificationCostCurve(
            name="romed8_post_150_155_with_draft",
            base_ms=post_base,
            per_row_ms=post_row,
            neural_draft_ms=neural_draft_ms,
            prompt_lookup_ms=prompt_lookup_ms,
            evidence_label="(A)",
        ),
    }


def fit_linear_cost_curve(observations: Sequence[Tuple[int, float]]) -> Optional[Tuple[float, float]]:
    """Ordinary least squares fit for span_ms = base_ms + per_row_ms * rows (W)."""
    if len(observations) < 2:
        return None
    xs = [float(w) for w, _ in observations]
    ys = [float(ms) for _, ms in observations]
    if len(set(xs)) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) * (x - mx) for x in xs)
    if sxx <= 0.0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    if not (math.isfinite(intercept) and math.isfinite(slope)):
        return None
    return intercept, slope


class CostTable:
    """Exact twin of k31_causal_iv::CostTable."""

    MAX_K = 64

    def __init__(self, step_ms: Sequence[float]) -> None:
        self.step_ms: List[float] = [float(x) for x in step_ms]

    def is_valid(self) -> bool:
        n = len(self.step_ms)
        if n < 2 or n > self.MAX_K + 1:
            return False
        for k, val in enumerate(self.step_ms):
            if not math.isfinite(val) or not (val > 0.0):
                return False
            max_rate = float(1 + k) / val
            if not math.isfinite(max_rate) or not (max_rate > 0.0):
                return False
            if k > 0 and val < self.step_ms[k - 1]:
                return False
        return True

    def k_max(self) -> int:
        return 0 if not self.step_ms else len(self.step_ms) - 1


def validate_survival_curve(surv: Sequence[float], length: int) -> bool:
    if length <= 0 or length > CostTable.MAX_K or len(surv) < length:
        return False
    for i in range(length):
        v = surv[i]
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            return False
        if i > 0 and v > surv[i - 1]:
            return False
    return True


def expected_commits(surv: Sequence[float], k: int) -> float:
    tok = 1.0
    for i in range(k):
        tok += surv[i]
    return tok


def align_min_k(min_k: int, step_k: int) -> int:
    if min_k == 0 or step_k <= 1:
        return min_k
    rem = min_k % step_k
    return min_k if rem == 0 else (min_k + (step_k - rem))


def choose_k_global_argmax(
    ct: CostTable,
    surv: Sequence[float],
    max_k: int,
    min_k: int = 0,
    step_k: int = 2,
) -> int:
    """Exact twin of k31_causal_iv::choose_k_global_argmax."""
    if step_k <= 0 or not ct.is_valid() or not validate_survival_curve(surv, max_k):
        return -1
    if max_k > ct.k_max() or (max_k % step_k) != 0:
        return -1
    eff_min = align_min_k(min_k, step_k)
    if eff_min > max_k:
        return -1

    best_k = eff_min
    tok = expected_commits(surv, eff_min)
    best_rate = tok / ct.step_ms[eff_min]
    if not math.isfinite(best_rate) or not (best_rate > 0.0):
        return -1

    k = eff_min + step_k
    while k <= max_k:
        for i in range(k - step_k, k):
            tok += surv[i]
        rate = tok / ct.step_ms[k]
        if not math.isfinite(rate) or not (rate > 0.0):
            return -1
        if rate > best_rate:
            best_rate = rate
            best_k = k
        k += step_k
    return best_k


def choose_k_greedy_one_step(
    ct: CostTable,
    surv: Sequence[float],
    max_k: int,
    min_k: int = 0,
    step_k: int = 1,
) -> int:
    """Exact twin of k31_causal_iv::choose_k_greedy_one_step."""
    if step_k <= 0 or not ct.is_valid() or not validate_survival_curve(surv, max_k):
        return -1
    if max_k > ct.k_max() or (max_k % step_k) != 0:
        return -1
    eff_min = align_min_k(min_k, step_k)
    if eff_min > max_k:
        return -1

    cur_k = eff_min
    cur_tok = expected_commits(surv, cur_k)
    cur_rate = cur_tok / ct.step_ms[cur_k]
    if not math.isfinite(cur_rate) or not (cur_rate > 0.0):
        return -1

    while cur_k + step_k <= max_k:
        next_tok = cur_tok
        for i in range(cur_k, cur_k + step_k):
            next_tok += surv[i]
        next_k = cur_k + step_k
        next_rate = next_tok / ct.step_ms[next_k]
        if not math.isfinite(next_rate) or not (next_rate > 0.0):
            return -1
        if next_rate > cur_rate:
            cur_tok = next_tok
            cur_rate = next_rate
            cur_k = next_k
        else:
            break
    return cur_k


# ---------------------------------------------------------------------------
# SurvivalCalibrator, CausalIvCostEstimator, CausalIvGovernor (exact C++ twin)
# ---------------------------------------------------------------------------
class SurvivalCalibrator:
    """Exact twin of k31_causal_iv::SurvivalCalibrator (16-bin empirical Bayes)."""

    K_BINS = 16

    def __init__(self, prior_weight: float = 8.0) -> None:
        self.prior_weight = float(prior_weight)
        self.seen: List[float] = [0.0] * self.K_BINS
        self.hit: List[float] = [0.0] * self.K_BINS

    @classmethod
    def bin_of(cls, x: float) -> int:
        if not (x > 0.0):
            return 0
        if x >= 1.0:
            return cls.K_BINS - 1
        b = int(x * float(cls.K_BINS))
        return cls.K_BINS - 1 if b >= cls.K_BINS else b

    def survival(self, proxy: float) -> float:
        p = min(1.0, max(0.0, proxy)) if math.isfinite(proxy) else 0.0
        b = self.bin_of(p)
        return (self.hit[b] + self.prior_weight * p) / (self.seen[b] + self.prior_weight)

    def observe(self, kept_proxies: Sequence[float], n_accepted: int) -> None:
        n_kept = len(kept_proxies)
        acc = min(max(0, n_accepted), n_kept)
        for i in range(n_kept):
            b = self.bin_of(kept_proxies[i])
            if self.seen[b] >= 4096.0:
                self.seen[b] *= 0.5
                self.hit[b] *= 0.5
            self.seen[b] += 1.0
            if i < acc:
                self.hit[b] += 1.0


class CausalIvCostEstimator:
    """Exact twin of k31_causal_iv::CausalIvCostEstimator (Wald IV estimator)."""

    def __init__(
        self,
        decay: float = 0.998,
        min_probes_per_arm: float = 24.0,
        rho_fallback: float = 10.0,
        rho_min: float = 2.0,
        rho_max: float = 64.0,
    ) -> None:
        self.decay = float(decay)
        self.n0 = 0.0
        self.sum_t0 = 0.0
        self.sum_k0 = 0.0
        self.n1 = 0.0
        self.sum_t1 = 0.0
        self.sum_k1 = 0.0
        self.min_probes_per_arm = float(min_probes_per_arm)
        self.rho_fallback = float(rho_fallback)
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)

    def observe_probe(self, treated_z1: bool, k_exec: int, step_ms: float) -> bool:
        if not math.isfinite(step_ms) or not (step_ms > 0.0):
            return False
        if treated_z1:
            self.n1 = self.n1 * self.decay + 1.0
            self.sum_t1 = self.sum_t1 * self.decay + step_ms
            self.sum_k1 = self.sum_k1 * self.decay + float(k_exec)
        else:
            self.n0 = self.n0 * self.decay + 1.0
            self.sum_t0 = self.sum_t0 * self.decay + step_ms
            self.sum_k0 = self.sum_k0 * self.decay + float(k_exec)
        return True

    def fit(self) -> Tuple[bool, float, float]:
        if self.n0 < self.min_probes_per_arm or self.n1 < self.min_probes_per_arm:
            return False, 0.0, 0.0
        mt0 = self.sum_t0 / self.n0
        mt1 = self.sum_t1 / self.n1
        mk0 = self.sum_k0 / self.n0
        mk1 = self.sum_k1 / self.n1
        dk = mk1 - mk0
        if not math.isfinite(dk) or dk < 0.25:
            return False, 0.0, 0.0
        pos_ms = (mt1 - mt0) / dk
        f0 = mt0 - pos_ms * mk0
        f1 = mt1 - pos_ms * mk1
        fixed_ms = 0.5 * (f0 + f1)
        if not (math.isfinite(fixed_ms) and math.isfinite(pos_ms)):
            return False, 0.0, 0.0
        return True, fixed_ms, pos_ms

    def rho(self) -> float:
        ok, f, c = self.fit()
        if not ok:
            return max(self.rho_min, min(self.rho_max, self.rho_fallback))
        if f <= 0.0:
            return self.rho_min
        if c <= f / self.rho_max:
            return self.rho_max
        return max(self.rho_min, min(self.rho_max, f / c))


class CausalIvGovernor:
    """Exact twin of k31_causal_iv::CausalIvGovernor."""

    def __init__(self) -> None:
        self.calibrator = SurvivalCalibrator()
        self.estimator = CausalIvCostEstimator()
        self.probe_every: int = CausalIvEnvConfig.DEFAULT_PROBE_EVERY
        self.init_seed: int = CausalIvEnvConfig.DEFAULT_SEED
        self.rng_state: int = CausalIvEnvConfig.DEFAULT_SEED
        self.proxies: List[float] = []
        self.n_drafts: int = 0
        self.n_observed: int = 0
        self.t_last_us: int = -1
        self.k_last: int = 0
        self.last_was_probe: bool = False
        self.last_probe_z: bool = False
        self.last_probe_k: int = 0

    def configure(self, cfg: CausalIvEnvConfig) -> None:
        self.probe_every = int(cfg.probe_every)
        self.init_seed = CausalIvEnvConfig.DEFAULT_SEED if cfg.seed == 0 else (int(cfg.seed) & MASK64)
        self.rng_state = self.init_seed
        self.estimator.min_probes_per_arm = float(cfg.min_probes)
        self.estimator.rho_fallback = float(cfg.rho_fallback)

    def reset_preserve_config(self) -> None:
        saved_pe = self.probe_every
        saved_seed = self.init_seed
        saved_mp = self.estimator.min_probes_per_arm
        saved_rho = self.estimator.rho_fallback
        self.__init__()
        self.probe_every = saved_pe
        self.init_seed = CausalIvEnvConfig.DEFAULT_SEED if saved_seed == 0 else saved_seed
        self.rng_state = self.init_seed
        self.estimator.min_probes_per_arm = saved_mp
        self.estimator.rho_fallback = saved_rho

    def next_coin(self) -> bool:
        """Exact xorshift64* coin flip matching k31_causal_iv::CausalIvGovernor::next_coin."""
        if self.rng_state == 0:
            self.rng_state = CausalIvEnvConfig.DEFAULT_SEED
        x = self.rng_state & MASK64
        x ^= (x >> 12)
        x &= MASK64
        x ^= (x << 25) & MASK64
        x &= MASK64
        x ^= (x >> 27)
        x &= MASK64
        self.rng_state = x
        return (((x * XORSHIFT64_STAR_MULT) & MASK64) >> 63) != 0

    def rho(self) -> float:
        return self.estimator.rho()

    def reset_clock(self) -> None:
        self.t_last_us = -1
        self.last_was_probe = False
        self.last_probe_z = False
        self.last_probe_k = 0

    def tick(self, now_us: int) -> None:
        if self.t_last_us >= 0 and now_us > self.t_last_us:
            step_ms = float(now_us - self.t_last_us) / 1000.0
            if 0.0 < step_ms < 2000.0 and self.last_was_probe:
                self.estimator.observe_probe(self.last_probe_z, self.last_probe_k, step_ms)
        self.last_was_probe = False
        self.last_probe_z = False
        self.last_probe_k = 0
        self.t_last_us = now_us

    def select_even_k(
        self,
        confidence: Sequence[float],
        max_even: int,
        minimum: int,
        custom_costs: Optional[CostTable] = None,
    ) -> int:
        if (
            confidence is None
            or max_even < 2
            or max_even > CostTable.MAX_K
            or (max_even & 1) != 0
            or minimum < 0
            or minimum > max_even
            or len(confidence) < max_even
        ):
            return -1
        eff_min = align_min_k(minimum, 2)
        if eff_min > max_even:
            return -1
        if custom_costs is not None and (not custom_costs.is_valid() or custom_costs.k_max() < max_even):
            return -1

        raw_proxies: List[float] = [0.0] * max_even
        surv: List[float] = [0.0] * max_even
        prod = 1.0
        last_s = 1.0
        for i in range(max_even):
            cf = float(confidence[i])
            if not math.isfinite(cf) or cf < 0.0 or cf > 1.001:
                return -1
            p = min(1.0, max(0.0, cf))
            prod *= p
            raw_proxies[i] = prod
            s = min(last_s, self.calibrator.survival(prod))
            surv[i] = s
            last_s = s

        if custom_costs is None:
            r = self.estimator.rho()
            ct = CostTable([r + float(k) for k in range(max_even + 1)])
        else:
            ct = custom_costs

        picked = choose_k_global_argmax(ct, surv, max_even, eff_min, step_k=2)
        if picked < 0:
            return -1

        k_exec = picked
        call_idx = self.n_drafts
        self.n_drafts += 1
        if self.probe_every > 0 and (call_idx % self.probe_every == 0) and max_even >= eff_min + 2:
            k_base = min(k_exec, max_even - 2)
            z = self.next_coin()
            k_exec = k_base + (2 if z else 0)
            self.last_was_probe = True
            self.last_probe_z = z
            self.last_probe_k = k_exec
        else:
            self.last_was_probe = False
            self.last_probe_z = False
            self.last_probe_k = 0

        self.proxies = raw_proxies[:k_exec]
        self.k_last = k_exec
        return k_exec

    def commit_draft(self, n_kept: int) -> None:
        if self.last_was_probe and n_kept != self.last_probe_k:
            self.last_was_probe = False
            self.last_probe_z = False
            self.last_probe_k = 0
        if len(self.proxies) > n_kept:
            self.proxies = self.proxies[:n_kept]
        self.k_last = len(self.proxies)

    def observe(self, n_accepted: int) -> None:
        acc = n_accepted if n_accepted > 0 else 0
        if self.proxies:
            self.calibrator.observe(self.proxies, acc)
            self.n_observed += 1
        self.proxies = []


# ---------------------------------------------------------------------------
# PromptLookup (exact twin of k31_strata_prompt_lookup.hpp)
# ---------------------------------------------------------------------------
class PromptLookup:
    """Exact twin of k31_strata_order8::PromptLookup (3-gram anchored contiguous span)."""

    MATCH_MIN = 3
    MAX_BACK_MATCH = 32
    MAX_CANDIDATES = 16

    def __init__(self) -> None:
        self._prompt: List[int] = []
        self._valid: List[bool] = []
        self._entries: List[Tuple[Tuple[int, int, int], int]] = []
        self._keys: List[Tuple[int, int, int]] = []

    def prepare(self, prompt: Sequence[int], is_text: Callable[[int], bool]) -> None:
        self._prompt = list(prompt)
        self._valid = [bool(is_text(t)) for t in self._prompt]
        self._entries = []
        n = len(self._prompt)
        if n <= self.MATCH_MIN:
            self._keys = []
            return
        for end in range(self.MATCH_MIN, n):
            if (
                not self._valid[end - 3]
                or not self._valid[end - 2]
                or not self._valid[end - 1]
                or not self._valid[end]
            ):
                continue
            key = (self._prompt[end - 3], self._prompt[end - 2], self._prompt[end - 1])
            self._entries.append((key, end))
        self._entries.sort(key=lambda item: (item[0], item[1]))
        self._keys = [item[0] for item in self._entries]

    def propose(
        self,
        committed: Sequence[int],
        anchor: int,
        maximum: int,
        minimum: int,
        is_text: Callable[[int], bool],
    ) -> List[int]:
        cap = max(0, min(6, int(maximum))) & ~1
        min_req = max(2, int(minimum))
        if cap < min_req or len(committed) < self.MATCH_MIN - 1 or not self._entries:
            return []

        def suffix(back: int) -> int:
            return anchor if back == 0 else committed[len(committed) - back]

        key = (suffix(2), suffix(1), suffix(0))
        if not (is_text(key[0]) and is_text(key[1]) and is_text(key[2])):
            return []

        idx = bisect.bisect_right(self._keys, key)
        best_match = 0
        best_end = 0
        best_width = 0
        checked = 0
        prompt_len = len(self._prompt)
        while checked < self.MAX_CANDIDATES and idx > 0:
            idx -= 1
            checked += 1
            entry_key, end = self._entries[idx]
            if entry_key != key:
                break
            max_match = min(end, len(committed) + 1, self.MAX_BACK_MATCH)
            matched = self.MATCH_MIN
            while (
                matched < max_match
                and self._valid[end - matched - 1]
                and suffix(matched) == self._prompt[end - matched - 1]
            ):
                matched += 1
            if matched < best_match:
                continue
            width = 0
            while width < cap and end + width < prompt_len and self._valid[end + width]:
                width += 1
            width &= ~1
            if width < min_req or (matched == best_match and width <= best_width):
                continue
            best_match = matched
            best_end = end
            best_width = width
        if best_width <= 0:
            return []
        return self._prompt[best_end : best_end + best_width]


# ---------------------------------------------------------------------------
# Log & JSONL Trace Parsing
# ---------------------------------------------------------------------------
RE_SPEC_PROF = re.compile(
    r"\[K31-Spec-Prof\]\s+batches=(\d+)\s*\|\s*emitted/batch=([-\d.]+)\s*"
    r"\(acc=([-\d.]+)/([-\d.]+)\)\s*\|\s*gpu_phases=([-\d.]+)\s*ms\s*"
    r"\(tgt_plus_sched=([-\d.]+),\s*dft_inject=([-\d.]+),\s*dft_draft=([-\d.]+)\)\s*\|\s*(.*)"
)
RE_POS_PAIR = re.compile(r"p(\d+)=(\d+)/(\d+)")
RE_PHASE_ADAPT = re.compile(
    r"\[K31-PhaseAdapt\]\s+think_k=\{0:(\d+),2:(\d+),4:(\d+),6:(\d+)\}\s+"
    r"step_ms=\{([-\d.]+),([-\d.]+),([-\d.]+)\}\s+surv0\.\.2=\{([-\d.]+),([-\d.]+),([-\d.]+)\}\s*\|\s*"
    r"ans_k=\{0:(\d+),2:(\d+),4:(\d+),6:(\d+)\}\s+"
    r"step_ms=\{([-\d.]+),([-\d.]+),([-\d.]+)\}\s+surv0\.\.2=\{([-\d.]+),([-\d.]+),([-\d.]+)\}"
)
RE_CAUSAL_IV = re.compile(
    r"\[K31-CAUSAL-IV\]\s+kept=(\d+)\s+rho=([-\d.]+)\s+fitted=(\d+)\s+"
    r"est_c_ms=([-\d.]+)\s+observations=(\d+)\s+probe=(\d+)\s+z=(\d+)\s+"
    r"draft_ms=([-\d.]+)\s+previous_step_ms=([-\d.]+)"
)
RE_STRATA_COST = re.compile(
    r"\[STRATA-COST\]\s+kept=(\d+)\s+rho=([-\d.]+)\s+observations=(\d+)\s+"
    r"draft_ms=([-\d.]+)\s+previous_step_ms=([-\d.]+)"
)
RE_FABLE_TARGET = re.compile(
    r"\[STRATA-FABLE-TARGET\]\s+rows=(\d+)\s+layers=(\d+)\s+span_ms=([-\d.]+)\s+"
    r"dense_shared_io_ms=([-\d.]+)\s+router_plan_ms=([-\d.]+)\s+"
    r"hot_moe_attributed_ms=([-\d.]+)\s+cold_compute_attributed_ms=([-\d.]+)\s+"
    r"copy_overlapped_ms=([-\d.]+)"
)
RE_DCUT = re.compile(
    r"\[K31-Dcut\]\s+slot=(\d+)\s+phase=(\S+)\s+probes_k2=(\d+)\s+probes_k4=(\d+)\s+"
    r"probe_accepts=(\d+)\s+probe_elapsed_us=(\d+)"
)
RE_PROMPT_LOOKUP_LOG = re.compile(
    r"\[K31-PromptLookup\]\s+(?:regime=(\S+)\s+)?hit=(\d+)\s+width=(\d+)\s+accepted=(\d+)"
)
RE_REGIME_MARKER = re.compile(
    r"(?:regime=(think|tool_call|answer)|phase=(think|tool_call|tools|answer|response)|"
    r"<\|open\|>(think|tools|response)<\|sep\|>|(<think>)|(</think>))"
)


def normalize_regime(raw: Optional[str]) -> str:
    if not raw:
        return "answer"
    s = raw.strip().lower()
    if s in ("think", "reasoning", "thought", "0"):
        return "think"
    if s in ("tool_call", "tool", "tools", "toolcall", "function_call"):
        return "tool_call"
    if s in ("answer", "response", "final", "1"):
        return "answer"
    return "answer"


@dataclass
class ReplayStep:
    step_id: int
    regime: str  # "think" | "tool_call" | "answer"
    confidences: Tuple[float, ...]  # length 6 in [0, 1]
    accepted_max: int  # 0..6 true target prefix match if drafted up to k=6
    prompt_lookup_width: int = 0  # even width in {0, 2, 4, 6} proposed by prompt lookup
    prompt_lookup_accepted: int = 0  # accepted tokens if prompt lookup used
    observed_k: Optional[int] = None
    observed_step_ms: Optional[float] = None
    base_latency_jitter_ms: float = 0.0
    turn: int = 0
    context_tokens: int = 0


@dataclass
class ParsedLogSummary:
    source_kind: str  # "jsonl" | "server_log"
    steps: List[ReplayStep] = field(default_factory=list)
    spec_prof_windows: List[Dict[str, object]] = field(default_factory=list)
    causal_iv_records: List[Dict[str, object]] = field(default_factory=list)
    strata_cost_records: List[Dict[str, object]] = field(default_factory=list)
    fable_target_records: List[Dict[str, object]] = field(default_factory=list)
    phase_adapt_records: List[Dict[str, object]] = field(default_factory=list)
    dcut_records: List[Dict[str, object]] = field(default_factory=list)
    prompt_lookup_records: List[Dict[str, object]] = field(default_factory=list)

    def regime_acceptance_stats(self) -> Dict[str, Dict[str, object]]:
        stats: Dict[str, Dict[str, object]] = {}
        for r in REGIMES:
            stats[r] = {
                "steps": 0,
                "pos_try": [0] * 6,
                "pos_acc": [0] * 6,
                "pos_survival": [0.0] * 6,
                "mean_accepted_max": 0.0,
                "prompt_lookup_hits": 0,
                "prompt_lookup_accepted": 0,
                "prompt_lookup_drafted": 0,
            }

        if self.steps:
            for st in self.steps:
                bucket = stats[normalize_regime(st.regime)]
                bucket["steps"] += 1
                for i in range(6):
                    bucket["pos_try"][i] += 1
                    if i < st.accepted_max:
                        bucket["pos_acc"][i] += 1
                if st.prompt_lookup_width > 0:
                    bucket["prompt_lookup_hits"] += 1
                    bucket["prompt_lookup_drafted"] += st.prompt_lookup_width
                    bucket["prompt_lookup_accepted"] += min(st.prompt_lookup_width, st.prompt_lookup_accepted)
            for r in REGIMES:
                b = stats[r]
                n = b["steps"]
                if n > 0:
                    b["pos_survival"] = [round(b["pos_acc"][i] / float(b["pos_try"][i]), 4) for i in range(6)]
                    b["mean_accepted_max"] = round(sum(b["pos_acc"]) / float(n), 4)
            return stats

        # Aggregate from [K31-Spec-Prof] windows and [K31-PromptLookup] lines if no per-step JSONL.
        for win in self.spec_prof_windows:
            reg = normalize_regime(str(win.get("regime", "answer")))
            b = stats[reg]
            b["steps"] += int(win["window_batches"])
            pos_try = win["pos_try"]
            pos_acc = win["pos_acc"]
            for i in range(6):
                b["pos_try"][i] += int(pos_try[i])
                b["pos_acc"][i] += int(pos_acc[i])
        for pl in self.prompt_lookup_records:
            reg = normalize_regime(str(pl.get("regime", "tool_call")))
            b = stats[reg]
            if int(pl["hit"]) > 0:
                b["prompt_lookup_hits"] += 1
                b["prompt_lookup_drafted"] += int(pl["width"])
                b["prompt_lookup_accepted"] += int(pl["accepted"])
        for r in REGIMES:
            b = stats[r]
            surv = []
            for i in range(6):
                tr = b["pos_try"][i]
                surv.append(round(b["pos_acc"][i] / float(tr), 4) if tr > 0 else 0.0)
            b["pos_survival"] = surv
            b["mean_accepted_max"] = round(sum(surv), 4)
        return stats

    def fitted_cost_curve(self) -> Optional[VerificationCostCurve]:
        obs: List[Tuple[int, float]] = []
        for rec in self.fable_target_records:
            obs.append((int(rec["rows"]), float(rec["span_ms"])))
        if len(obs) < 2:
            for st in self.steps:
                if st.observed_k is not None and st.observed_step_ms is not None:
                    obs.append((1 + int(st.observed_k), float(st.observed_step_ms)))
        if len(obs) < 2:
            # Fallback to [K31-CAUSAL-IV] previous_step_ms paired with prior kept width.
            prev_k: Optional[int] = None
            for rec in self.causal_iv_records:
                prev_ms = float(rec["previous_step_ms"])
                if prev_k is not None and prev_ms > 0.0:
                    obs.append((1 + prev_k, prev_ms))
                prev_k = int(rec["kept"])
        fit = fit_linear_cost_curve(obs)
        if fit is None:
            return None
        base_ms, per_row_ms = fit
        if base_ms <= 0.0 or per_row_ms <= 0.0:
            return None
        draft_samples = [
            float(w["dft_draft_ms"])
            for w in self.spec_prof_windows
            if float(w.get("dft_draft_ms", 0.0)) > 0.0
        ]
        mean_draft = (sum(draft_samples) / len(draft_samples)) if draft_samples else 0.0
        return VerificationCostCurve(
            name="fitted_from_log",
            base_ms=round(base_ms, 4),
            per_row_ms=round(per_row_ms, 4),
            neural_draft_ms=round(mean_draft, 4),
            prompt_lookup_ms=DEFAULT_PROMPT_LOOKUP_MS if mean_draft > 0.0 else 0.0,
            evidence_label="(B)",
        )


def _detect_regime_from_line(line: str, current: str) -> str:
    m = RE_REGIME_MARKER.search(line)
    if not m:
        return current
    g1, g2, g3, g4, g5 = m.groups()
    if g1:
        return normalize_regime(g1)
    if g2:
        return normalize_regime(g2)
    if g3:
        return normalize_regime(g3)
    if g4:
        return "think"
    if g5:
        return "answer"
    return current


def parse_trace_text(text: str) -> ParsedLogSummary:
    """Parse either structured JSONL step traces or real llama-server / LLAMA_SPEC_PROF logs."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ParsedLogSummary(source_kind="server_log")

    # Detect structured JSONL if the first non-empty line is a JSON object.
    if lines[0].startswith("{"):
        summary = ParsedLogSummary(source_kind="jsonl")
        for idx, line in enumerate(lines):
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL line {idx + 1} is not a JSON object")
            regime = normalize_regime(obj.get("regime", obj.get("phase", "answer")))
            raw_conf = obj.get("confidences") or obj.get("slot_prob")
            if raw_conf is None:
                # Derive default survival-like confidence from phase-estimates.hpp prior
                prior = PHASE_EST_SURV_EWMA[0 if regime == "think" else 1]
                raw_conf = [prior[0]] + [
                    (prior[i] / prior[i - 1]) if prior[i - 1] > 0 else 0.5 for i in range(1, 6)
                ]
            if len(raw_conf) < 6:
                raw_conf = list(raw_conf) + [0.0] * (6 - len(raw_conf))
            conf = tuple(min(1.0, max(0.0, float(x))) for x in raw_conf[:6])
            acc_max = int(obj.get("accepted_max", obj.get("accepted", 0)))
            acc_max = max(0, min(6, acc_max))
            pl_w = int(obj.get("prompt_lookup_width", 0))
            pl_w = max(0, min(6, pl_w)) & ~1
            pl_acc = max(0, min(pl_w, int(obj.get("prompt_lookup_accepted", 0))))
            obs_k = obj.get("observed_k")
            if obs_k is None and "observed_width" in obj:
                obs_k = int(obj["observed_width"]) - 1
            summary.steps.append(
                ReplayStep(
                    step_id=int(obj.get("step", idx)),
                    regime=regime,
                    confidences=conf,
                    accepted_max=acc_max,
                    prompt_lookup_width=pl_w,
                    prompt_lookup_accepted=pl_acc,
                    observed_k=int(obs_k) if obs_k is not None else None,
                    observed_step_ms=float(obj["observed_step_ms"]) if "observed_step_ms" in obj else None,
                    base_latency_jitter_ms=float(obj.get("base_latency_jitter_ms", 0.0)),
                    turn=int(obj.get("turn", 0)),
                    context_tokens=int(obj.get("context_tokens", 0)),
                )
            )
        return summary

    # Parse raw LLAMA_SPEC_PROF / causal-IV / stage-trace server logs.
    summary = ParsedLogSummary(source_kind="server_log")
    active_regime = "think"
    prev_tot_batches = 0
    for line in lines:
        active_regime = _detect_regime_from_line(line, active_regime)

        m = RE_SPEC_PROF.search(line)
        if m:
            tot_batches = int(m.group(1))
            win_batches = max(1, tot_batches - prev_tot_batches) if tot_batches > prev_tot_batches else 25
            prev_tot_batches = tot_batches
            pos_try = [0] * 7
            pos_acc = [0] * 7
            for pm in RE_POS_PAIR.finditer(m.group(9)):
                idx = int(pm.group(1))
                if 0 <= idx < 7:
                    pos_acc[idx] = int(pm.group(2))
                    pos_try[idx] = int(pm.group(3))
            summary.spec_prof_windows.append(
                {
                    "regime": active_regime,
                    "tot_batches": tot_batches,
                    "window_batches": win_batches,
                    "emitted_per_batch": float(m.group(2)),
                    "acc_per_batch": float(m.group(3)),
                    "draft_per_batch": float(m.group(4)),
                    "gpu_phases_ms": float(m.group(5)),
                    "tgt_plus_sched_ms": float(m.group(6)),
                    "dft_inject_ms": float(m.group(7)),
                    "dft_draft_ms": float(m.group(8)),
                    "pos_acc": pos_acc,
                    "pos_try": pos_try,
                }
            )
            continue

        m = RE_PHASE_ADAPT.search(line)
        if m:
            summary.phase_adapt_records.append(
                {
                    "think_k": {0: int(m.group(1)), 2: int(m.group(2)), 4: int(m.group(3)), 6: int(m.group(4))},
                    "think_step_ms": [float(m.group(5)), float(m.group(6)), float(m.group(7))],
                    "think_surv0_2": [float(m.group(8)), float(m.group(9)), float(m.group(10))],
                    "ans_k": {0: int(m.group(11)), 2: int(m.group(12)), 4: int(m.group(13)), 6: int(m.group(14))},
                    "ans_step_ms": [float(m.group(15)), float(m.group(16)), float(m.group(17))],
                    "ans_surv0_2": [float(m.group(18)), float(m.group(19)), float(m.group(20))],
                }
            )
            continue

        m = RE_CAUSAL_IV.search(line)
        if m:
            summary.causal_iv_records.append(
                {
                    "regime": active_regime,
                    "kept": int(m.group(1)),
                    "rho": float(m.group(2)),
                    "fitted": int(m.group(3)),
                    "est_c_ms": float(m.group(4)),
                    "observations": int(m.group(5)),
                    "probe": int(m.group(6)),
                    "z": int(m.group(7)),
                    "draft_ms": float(m.group(8)),
                    "previous_step_ms": float(m.group(9)),
                }
            )
            continue

        m = RE_STRATA_COST.search(line)
        if m:
            summary.strata_cost_records.append(
                {
                    "regime": active_regime,
                    "kept": int(m.group(1)),
                    "rho": float(m.group(2)),
                    "observations": int(m.group(3)),
                    "draft_ms": float(m.group(4)),
                    "previous_step_ms": float(m.group(5)),
                }
            )
            continue

        m = RE_FABLE_TARGET.search(line)
        if m:
            summary.fable_target_records.append(
                {
                    "regime": active_regime,
                    "rows": int(m.group(1)),
                    "layers": int(m.group(2)),
                    "span_ms": float(m.group(3)),
                    "dense_shared_io_ms": float(m.group(4)),
                    "router_plan_ms": float(m.group(5)),
                    "hot_moe_ms": float(m.group(6)),
                    "cold_compute_ms": float(m.group(7)),
                    "copy_overlapped_ms": float(m.group(8)),
                }
            )
            continue

        m = RE_DCUT.search(line)
        if m:
            summary.dcut_records.append(
                {
                    "slot": int(m.group(1)),
                    "phase": normalize_regime(m.group(2)),
                    "probes_k2": int(m.group(3)),
                    "probes_k4": int(m.group(4)),
                    "probe_accepts": int(m.group(5)),
                    "probe_elapsed_us": int(m.group(6)),
                }
            )
            continue

        m = RE_PROMPT_LOOKUP_LOG.search(line)
        if m:
            summary.prompt_lookup_records.append(
                {
                    "regime": normalize_regime(m.group(1) or active_regime),
                    "hit": int(m.group(2)),
                    "width": int(m.group(3)),
                    "accepted": int(m.group(4)),
                }
            )
            continue

    return summary


def synthesize_steps_from_log_summary(summary: ParsedLogSummary, seed: int = 0xC0FFEE) -> List[ReplayStep]:
    """Deterministically reconstruct step-level counterfactuals from aggregate [K31-Spec-Prof] logs."""
    if summary.steps:
        return list(summary.steps)
    rng = SplitMix64(seed)
    reg_stats = summary.regime_acceptance_stats()
    steps: List[ReplayStep] = []
    step_id = 0
    for win in summary.spec_prof_windows:
        reg = normalize_regime(str(win["regime"]))
        n_batches = int(win["window_batches"])
        pos_try = win["pos_try"]
        pos_acc = win["pos_acc"]
        # Derive monotonic positional survival curve from p0..p5, filling unobserved tails with decay.
        surv: List[float] = []
        last_s = 1.0
        for i in range(6):
            if pos_try[i] > 0:
                s = min(last_s, float(pos_acc[i]) / float(pos_try[i]))
            else:
                decay = 0.72 if reg != "think" else 0.65
                s = last_s * decay
            surv.append(s)
            last_s = s
        # Convert survival curve to per-slot conditional probabilities.
        cond: List[float] = []
        prev_s = 1.0
        for s in surv:
            c = (s / prev_s) if prev_s > 1e-9 else 0.0
            cond.append(min(1.0, max(0.0, c)))
            prev_s = s

        pl_rate = 0.0
        b = reg_stats[reg]
        if b["steps"] > 0 and b["prompt_lookup_hits"] > 0:
            pl_rate = min(1.0, float(b["prompt_lookup_hits"]) / float(b["steps"]))

        for _ in range(n_batches):
            acc_max = 0
            for i in range(6):
                if rng.u01() < cond[i]:
                    acc_max += 1
                else:
                    break
            # Noisy calibrated draft confidence around true conditional probability.
            confs = tuple(
                min(0.99, max(0.02, cond[i] + (rng.u01() - 0.5) * 0.08))
                for i in range(6)
            )
            pl_w = 0
            pl_acc = 0
            if pl_rate > 0.0 and rng.u01() < pl_rate:
                pl_w = 6
                pl_acc = max(acc_max, 4)
            steps.append(
                ReplayStep(
                    step_id=step_id,
                    regime=reg,
                    confidences=confs,
                    accepted_max=acc_max,
                    prompt_lookup_width=pl_w,
                    prompt_lookup_accepted=min(pl_w, pl_acc),
                )
            )
            step_id += 1
    return steps


# ---------------------------------------------------------------------------
# Deterministic SplitMix64 PRNG (matching causal-iv-governor-fixture.cpp)
# ---------------------------------------------------------------------------
class SplitMix64:
    """Exact twin of the fixture SplitMix64 RNG for reproducible stress streams."""

    def __init__(self, seed: int) -> None:
        self.s = int(seed) & MASK64

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def u01(self) -> float:
        return float(self.next_u64() >> 11) * (1.0 / 9007199254740992.0)

    def randint(self, lo: int, hi: int) -> int:
        span = hi - lo + 1
        return lo + (self.next_u64() % span)


# ---------------------------------------------------------------------------
# Policy Accounting & Counterfactual Replay (docs/serving-objective.md)
# ---------------------------------------------------------------------------
DEFAULT_REGIME_TABLE: Dict[str, int] = {
    "think": 2,      # W = 3
    "tool_call": 6,  # W = 7
    "answer": 4,     # W = 5
}


@dataclass
class PolicyMetrics:
    policy: str
    curve: str
    steps: int = 0
    total_committed: int = 0
    total_drafted: int = 0
    total_accepted: int = 0
    total_rejected: int = 0
    total_executed_rows: int = 0
    total_verify_ms: float = 0.0
    total_draft_ms: float = 0.0
    total_decode_ms: float = 0.0
    prompt_lookup_hits: int = 0
    prompt_lookup_drafted: int = 0
    prompt_lookup_accepted: int = 0
    prompt_lookup_bypass_ms_saved: float = 0.0
    width_counts: Dict[int, int] = field(default_factory=lambda: {w: 0 for w in VALID_WIDTHS})
    regime_committed: Dict[str, int] = field(default_factory=lambda: {r: 0 for r in REGIMES})
    regime_decode_ms: Dict[str, float] = field(default_factory=lambda: {r: 0.0 for r in REGIMES})
    regime_steps: Dict[str, int] = field(default_factory=lambda: {r: 0 for r in REGIMES})
    final_rho: Optional[float] = None
    iv_fitted: Optional[bool] = None
    iv_est_fixed_ms: Optional[float] = None
    iv_est_pos_ms: Optional[float] = None
    committed_token_sha256: Optional[str] = None

    def record_step(
        self,
        regime: str,
        k: int,
        accepted: int,
        verify_ms: float,
        draft_ms: float,
        used_prompt_lookup: bool = False,
        bypass_ms_saved: float = 0.0,
        committed_override: Optional[int] = None,
    ) -> int:
        reg = normalize_regime(regime)
        w = 1 + k
        acc = max(0, min(k, accepted))
        rej = k - acc
        committed = (1 + acc) if committed_override is None else committed_override
        step_ms = verify_ms + draft_ms
        self.steps += 1
        self.total_committed += committed
        self.total_drafted += k
        self.total_accepted += acc
        self.total_rejected += rej
        self.total_executed_rows += w
        self.total_verify_ms += verify_ms
        self.total_draft_ms += draft_ms
        self.total_decode_ms += step_ms
        self.width_counts[w] = self.width_counts.get(w, 0) + 1
        self.regime_committed[reg] += committed
        self.regime_decode_ms[reg] += step_ms
        self.regime_steps[reg] += 1
        if used_prompt_lookup:
            self.prompt_lookup_hits += 1
            self.prompt_lookup_drafted += k
            self.prompt_lookup_accepted += acc
            self.prompt_lookup_bypass_ms_saved += bypass_ms_saved
        return committed

    @property
    def total_decode_s(self) -> float:
        return self.total_decode_ms / 1000.0

    @property
    def committed_tok_per_s(self) -> float:
        return (self.total_committed / self.total_decode_s) if self.total_decode_ms > 0.0 else 0.0

    @property
    def ms_per_committed_tok(self) -> float:
        return (self.total_decode_ms / float(self.total_committed)) if self.total_committed > 0 else 0.0

    @property
    def accept_rate(self) -> float:
        return (self.total_accepted / float(self.total_drafted)) if self.total_drafted > 0 else 0.0

    @property
    def mean_committed_per_step(self) -> float:
        return (self.total_committed / float(self.steps)) if self.steps > 0 else 0.0

    def to_dict(self) -> Dict[str, object]:
        per_regime = {}
        for r in REGIMES:
            ms = self.regime_decode_ms[r]
            com = self.regime_committed[r]
            per_regime[r] = {
                "steps": self.regime_steps[r],
                "committed": com,
                "decode_s": round(ms / 1000.0, 6),
                "tok_per_s": round(1000.0 * com / ms, 4) if ms > 0.0 else 0.0,
            }
        out: Dict[str, object] = {
            "policy": self.policy,
            "curve": self.curve,
            "steps": self.steps,
            "committed_tokens": self.total_committed,
            "decode_s": round(self.total_decode_s, 6),
            "committed_tok_per_s": round(self.committed_tok_per_s, 4),
            "ms_per_committed_tok": round(self.ms_per_committed_tok, 4),
            "executed_rows": self.total_executed_rows,
            "drafted_tokens": self.total_drafted,
            "accepted_tokens": self.total_accepted,
            "rejected_tokens": self.total_rejected,
            "accept_rate": round(self.accept_rate, 4),
            "mean_committed_per_step": round(self.mean_committed_per_step, 4),
            "verify_s": round(self.total_verify_ms / 1000.0, 6),
            "draft_s": round(self.total_draft_ms / 1000.0, 6),
            "width_counts": {str(w): self.width_counts[w] for w in VALID_WIDTHS},
            "prompt_lookup_hits": self.prompt_lookup_hits,
            "prompt_lookup_drafted": self.prompt_lookup_drafted,
            "prompt_lookup_accepted": self.prompt_lookup_accepted,
            "prompt_lookup_bypass_ms_saved": round(self.prompt_lookup_bypass_ms_saved, 3),
            "by_regime": per_regime,
        }
        if self.final_rho is not None:
            out["causal_iv"] = {
                "final_rho": round(self.final_rho, 4),
                "fitted": self.iv_fitted,
                "est_fixed_ms": round(self.iv_est_fixed_ms, 4) if self.iv_est_fixed_ms is not None else None,
                "est_pos_ms": round(self.iv_est_pos_ms, 4) if self.iv_est_pos_ms is not None else None,
            }
        if self.committed_token_sha256 is not None:
            out["committed_token_sha256"] = self.committed_token_sha256
        return out


def _prompt_lookup_gate(regime: str, width: int) -> bool:
    """Allow prompt-lookup pre-draft bypass on tool_call/answer spans (and full-width code hits)."""
    if width < 2 or (width & 1) != 0:
        return False
    if regime in ("tool_call", "answer"):
        return True
    # In think regime, mirror speculative.cpp think_mode==2 conservative gate: only high-width hits.
    return width >= 4


def evaluate_policy_on_steps(
    policy_name: str,
    steps: Sequence[ReplayStep],
    curve: VerificationCostCurve,
    regime_table: Optional[Dict[str, int]] = None,
    seed: int = CausalIvEnvConfig.DEFAULT_SEED,
    probe_every: int = CausalIvEnvConfig.DEFAULT_PROBE_EVERY,
    min_probes: int = CausalIvEnvConfig.DEFAULT_MIN_PROBES,
    use_custom_cost_table: bool = False,
) -> PolicyMetrics:
    """Evaluate one lossless policy on a fixed step trace (fixed-step attribution)."""
    metrics = PolicyMetrics(policy=policy_name, curve=curve.name)
    rtable = regime_table if regime_table is not None else DEFAULT_REGIME_TABLE
    gov: Optional[CausalIvGovernor] = None
    custom_ct: Optional[CostTable] = None
    now_us = 1_000_000

    if policy_name in ("causal_iv", "causal_iv_with_prompt_lookup"):
        gov = CausalIvGovernor()
        cfg = CausalIvEnvConfig(
            enabled=True,
            valid=True,
            probe_every=probe_every,
            seed=seed,
            min_probes=min_probes,
            rho_fallback=curve.true_rho(),
        )
        gov.configure(cfg)
        if use_custom_cost_table or curve.custom_verify_ms is not None:
            custom_ct = curve.to_cost_table(max_k=6, include_neural_draft=True)

    for st in steps:
        reg = normalize_regime(st.regime)
        used_pl = False
        bypass_saved = 0.0

        if policy_name == "fixed_w1":
            k = 0
            acc = 0
        elif policy_name == "fixed_w3":
            k = 2
            acc = min(k, st.accepted_max)
        elif policy_name == "fixed_w5":
            k = 4
            acc = min(k, st.accepted_max)
        elif policy_name == "fixed_w7":
            k = 6
            acc = min(k, st.accepted_max)
        elif policy_name == "regime_static":
            k = int(rtable.get(reg, 4))
            acc = min(k, st.accepted_max)
        elif policy_name == "oracle_clairvoyant":
            best_k = 0
            best_rate = -1.0
            best_acc = 0
            best_pl = False
            for cand_k in VALID_KS:
                cand_acc = min(cand_k, st.accepted_max)
                ms = curve.step_ms_for_k(cand_k, used_prompt_lookup=False) + st.base_latency_jitter_ms
                rate = float(1 + cand_acc) / ms
                if rate > best_rate:
                    best_rate = rate
                    best_k = cand_k
                    best_acc = cand_acc
                    best_pl = False
            if st.prompt_lookup_width >= 2:
                cand_k = st.prompt_lookup_width
                cand_acc = min(cand_k, st.prompt_lookup_accepted)
                ms = curve.step_ms_for_k(cand_k, used_prompt_lookup=True) + st.base_latency_jitter_ms
                rate = float(1 + cand_acc) / ms
                if rate > best_rate:
                    best_rate = rate
                    best_k = cand_k
                    best_acc = cand_acc
                    best_pl = True
            k = best_k
            acc = best_acc
            used_pl = best_pl
            if used_pl:
                bypass_saved = max(0.0, curve.neural_draft_ms - curve.prompt_lookup_ms)
        elif policy_name in ("causal_iv", "causal_iv_with_prompt_lookup"):
            assert gov is not None
            gov.tick(now_us)
            if (
                policy_name == "causal_iv_with_prompt_lookup"
                and _prompt_lookup_gate(reg, st.prompt_lookup_width)
            ):
                # Prompt-lookup bypass skips neural draft and keeps Causal-IV probes clean.
                k = st.prompt_lookup_width
                acc = min(k, st.prompt_lookup_accepted)
                used_pl = True
                bypass_saved = max(0.0, curve.neural_draft_ms - curve.prompt_lookup_ms)
                gov.reset_clock()
            else:
                picked = gov.select_even_k(st.confidences, 6, 0, custom_costs=custom_ct)
                k = max(0, picked)
                gov.commit_draft(k)
                acc = min(k, st.accepted_max)
                gov.observe(acc)
        else:
            raise ValueError(f"unknown policy: {policy_name}")

        v_ms = curve.verify_ms_for_k(k) + st.base_latency_jitter_ms
        d_ms = 0.0 if k == 0 else (curve.prompt_lookup_ms if used_pl else curve.neural_draft_ms)
        metrics.record_step(
            regime=reg,
            k=k,
            accepted=acc,
            verify_ms=v_ms,
            draft_ms=d_ms,
            used_prompt_lookup=used_pl,
            bypass_ms_saved=bypass_saved,
        )
        now_us += int(round((v_ms + d_ms) * 1000.0))

    if gov is not None:
        gov.tick(now_us)
        ok, est_f, est_c = gov.estimator.fit()
        metrics.final_rho = gov.rho()
        metrics.iv_fitted = ok
        metrics.iv_est_fixed_ms = est_f if ok else None
        metrics.iv_est_pos_ms = est_c if ok else None

    return metrics


ALL_POLICIES: Tuple[str, ...] = (
    "fixed_w1",
    "fixed_w3",
    "fixed_w5",
    "fixed_w7",
    "regime_static",
    "causal_iv",
    "causal_iv_with_prompt_lookup",
    "oracle_clairvoyant",
)


def evaluate_all_policies_on_steps(
    steps: Sequence[ReplayStep],
    curve: VerificationCostCurve,
    seed: int = CausalIvEnvConfig.DEFAULT_SEED,
    regime_table: Optional[Dict[str, int]] = None,
) -> Dict[str, PolicyMetrics]:
    return {
        name: evaluate_policy_on_steps(
            policy_name=name,
            steps=steps,
            curve=curve,
            regime_table=regime_table,
            seed=seed,
        )
        for name in ALL_POLICIES
    }


# ---------------------------------------------------------------------------
# 131K Multi-Turn Tool-Call Synthetic Stress Generator (Exact Token Stream)
# ---------------------------------------------------------------------------
CONTROL_TOKEN_BASE = 900_000  # tokens >= CONTROL_TOKEN_BASE are control/special tokens


def is_text_token(tok: int) -> bool:
    return 0 < tok < CONTROL_TOKEN_BASE


@dataclass
class TurnTokenStream:
    turn_id: int
    context_tokens: int
    prompt_tokens: List[int]  # indexed prompt / tool-output context for PromptLookup
    target_tokens: List[int]  # exact target output token sequence
    token_regimes: List[str]  # regime per output token position
    token_confidences: List[Tuple[float, ...]]  # 6-slot DSpark confidence vector at each position
    token_neural_match: List[int]  # 0..6 exact contiguous DSpark matches at each position
    token_jitter_ms: List[float]  # unobserved cold-expert base-latency confounding


def generate_131k_multiturn_stress(
    n_turns: int = 8,
    context_tokens: int = 131072,
    seed: int = 20261216,
) -> List[TurnTokenStream]:
    """Build a deterministic 131K multi-turn tool-call session with realistic token streams.

    Every turn models growing prompt + tool-result context up to `context_tokens` (131,072),
    containing structured JSON schemas, file paths, symbol identifiers, and code spans.
    Assistant generations cycle through `think`, `tool_call`, and `answer` regimes:
      - `think`: lower neural acceptance (matching phase-estimates.hpp ~0.68..0.09) plus
        unobserved +22 ms cold-expert base latency confounding on hard tokens.
      - `tool_call`: high neural acceptance + frequent exact 3-gram-anchored prompt spans
        (exercising real PromptLookup over integer token arrays).
      - `answer`: moderate-high neural acceptance (matching phase-estimates.hpp ~0.84..0.35)
        with occasional quoted code/path spans from the prompt.
    """
    rng = SplitMix64(seed)
    turns: List[TurnTokenStream] = []

    # Shared deterministic vocabulary pools:
    #   1000..1999: JSON/tool schema tokens
    #   2000..4999: code/path identifier tokens
    #   5000..9999: prose/reasoning tokens
    tool_templates: List[List[int]] = []
    for t_idx in range(12):
        base = 1000 + t_idx * 40
        # 24-token deterministic JSON tool-call / schema span
        span = [base + j for j in range(24)]
        tool_templates.append(span)

    code_templates: List[List[int]] = []
    for c_idx in range(12):
        base = 2000 + c_idx * 32
        span = [base + j for j in range(18)]
        code_templates.append(span)

    # Survival targets per regime (conditioned per position)
    regime_cond = {
        "think": (0.68, 0.68, 0.67, 0.67, 0.66, 0.64),
        "tool_call": (0.91, 0.90, 0.89, 0.88, 0.87, 0.86),
        "answer": (0.84, 0.85, 0.84, 0.83, 0.84, 0.83),
    }

    for turn_idx in range(n_turns):
        # Context scales linearly across turns up to context_tokens (131,072 on final turn).
        frac = float(turn_idx + 1) / float(max(1, n_turns))
        cur_ctx = max(8192, int(round(context_tokens * frac)))

        # Construct a compact representative prompt window (2,048 tokens) containing the
        # active schemas, tool responses, and code snippets separated by control tokens.
        prompt: List[int] = []
        for tmpl in tool_templates:
            prompt.extend(tmpl)
            prompt.append(CONTROL_TOKEN_BASE + 1)
        for tmpl in code_templates:
            prompt.extend(tmpl)
            prompt.append(CONTROL_TOKEN_BASE + 2)
        while len(prompt) < 2048:
            prompt.append(rng.randint(5000, 9500))

        target_tokens: List[int] = []
        token_regimes: List[str] = []
        token_confs: List[Tuple[float, ...]] = []
        token_matches: List[int] = []
        token_jitters: List[float] = []

        # Segment 1: think (~110 tokens, novel reasoning tokens)
        for _ in range(110):
            tok = rng.randint(5000, 9999)
            target_tokens.append(tok)
            token_regimes.append("think")

        # Segment 2: tool_call (~78 tokens, quoting prompt JSON/tool spans directly)
        for k_rep in range(3):
            tmpl = tool_templates[(turn_idx * 3 + k_rep) % len(tool_templates)]
            for tok in tmpl:
                target_tokens.append(tok)
                token_regimes.append("tool_call")
            # 2 dynamic argument tokens between template quotes
            for _ in range(2):
                target_tokens.append(rng.randint(3000, 3999))
                token_regimes.append("tool_call")

        # Segment 3: answer (~68 tokens, prose + 1 quoted code span)
        for _ in range(25):
            target_tokens.append(rng.randint(5000, 9999))
            token_regimes.append("answer")
        code_span = code_templates[turn_idx % len(code_templates)]
        for tok in code_span:
            target_tokens.append(tok)
            token_regimes.append("answer")
        for _ in range(25):
            target_tokens.append(rng.randint(5000, 9999))
            token_regimes.append("answer")

        # Assign per-position confidences, true neural match lengths, and confounded jitter.
        for pos, reg in enumerate(token_regimes):
            cond = regime_cond[reg]
            # Latent difficulty shifts both draft acceptance and unobserved cold-expert base latency
            # (Simpson's paradox: hard tokens have lower confidence AND higher base latency).
            hard = (reg == "think" and rng.u01() < 0.45)
            diff_scale = 0.72 if hard else 1.0
            jitter = 22.0 if hard else 0.0
            eff_cond = [min(0.98, max(0.05, c * diff_scale)) for c in cond]
            acc_max = 0
            for i in range(6):
                if rng.u01() < eff_cond[i]:
                    acc_max += 1
                else:
                    break
            confs = tuple(
                min(0.99, max(0.02, eff_cond[i] + (rng.u01() - 0.5) * 0.06))
                for i in range(6)
            )
            token_confs.append(confs)
            token_matches.append(acc_max)
            token_jitters.append(jitter)

        turns.append(
            TurnTokenStream(
                turn_id=turn_idx,
                context_tokens=cur_ctx,
                prompt_tokens=prompt,
                target_tokens=target_tokens,
                token_regimes=token_regimes,
                token_confidences=token_confs,
                token_neural_match=token_matches,
                token_jitter_ms=token_jitters,
            )
        )

    return turns


def replay_policy_on_token_stream(
    policy_name: str,
    turns: Sequence[TurnTokenStream],
    curve: VerificationCostCurve,
    regime_table: Optional[Dict[str, int]] = None,
    seed: int = CausalIvEnvConfig.DEFAULT_SEED,
    probe_every: int = CausalIvEnvConfig.DEFAULT_PROBE_EVERY,
    min_probes: int = CausalIvEnvConfig.DEFAULT_MIN_PROBES,
) -> PolicyMetrics:
    """Exact-trajectory lossless replay over multi-turn integer token streams.

    Every policy emits the exact same committed token sequence (verified by SHA-256)
    by advancing the cursor by `1 + accepted` per target verification pass.
    """
    metrics = PolicyMetrics(policy=policy_name, curve=curve.name)
    rtable = regime_table if regime_table is not None else DEFAULT_REGIME_TABLE
    gov: Optional[CausalIvGovernor] = None
    now_us = 1_000_000
    hasher = hashlib.sha256()

    if policy_name in ("causal_iv", "causal_iv_with_prompt_lookup"):
        gov = CausalIvGovernor()
        gov.configure(
            CausalIvEnvConfig(
                enabled=True,
                valid=True,
                probe_every=probe_every,
                seed=seed,
                min_probes=min_probes,
                rho_fallback=curve.true_rho(),
            )
        )

    for turn in turns:
        lookup = PromptLookup()
        lookup.prepare(turn.prompt_tokens, is_text_token)
        committed: List[int] = list(turn.prompt_tokens[-4:])
        target = turn.target_tokens
        n_tgt = len(target)
        pos = 0
        if gov is not None:
            gov.reset_clock()

        while pos < n_tgt:
            reg = turn.token_regimes[pos]
            confs = turn.token_confidences[pos]
            neural_match = turn.token_neural_match[pos]
            jitter = turn.token_jitter_ms[pos]
            anchor = committed[-1]
            prefix = committed[:-1]

            # Real PromptLookup execution on the actual integer token stream.
            pl_proposal = lookup.propose(prefix, anchor, 6, 2, is_text_token)
            pl_width = len(pl_proposal)
            pl_acc = 0
            for j in range(pl_width):
                if pos + j < n_tgt and pl_proposal[j] == target[pos + j]:
                    pl_acc += 1
                else:
                    break

            used_pl = False
            bypass_saved = 0.0

            if policy_name == "fixed_w1":
                k = 0
                acc = 0
            elif policy_name == "fixed_w3":
                k = 2
                acc = min(k, neural_match)
            elif policy_name == "fixed_w5":
                k = 4
                acc = min(k, neural_match)
            elif policy_name == "fixed_w7":
                k = 6
                acc = min(k, neural_match)
            elif policy_name == "regime_static":
                k = int(rtable.get(reg, 4))
                acc = min(k, neural_match)
            elif policy_name == "oracle_clairvoyant":
                best_k = 0
                best_rate = -1.0
                best_acc = 0
                best_pl = False
                for cand_k in VALID_KS:
                    cand_acc = min(cand_k, neural_match)
                    c_toks = min(1 + cand_acc, n_tgt - pos)
                    ms = curve.step_ms_for_k(cand_k, used_prompt_lookup=False) + jitter
                    rate = float(c_toks) / ms
                    if rate > best_rate:
                        best_rate = rate
                        best_k = cand_k
                        best_acc = cand_acc
                        best_pl = False
                if pl_width >= 2:
                    c_toks = min(1 + pl_acc, n_tgt - pos)
                    ms = curve.step_ms_for_k(pl_width, used_prompt_lookup=True) + jitter
                    rate = float(c_toks) / ms
                    if rate > best_rate:
                        best_rate = rate
                        best_k = pl_width
                        best_acc = pl_acc
                        best_pl = True
                k = best_k
                acc = best_acc
                used_pl = best_pl
                if used_pl:
                    bypass_saved = max(0.0, curve.neural_draft_ms - curve.prompt_lookup_ms)
            elif policy_name in ("causal_iv", "causal_iv_with_prompt_lookup"):
                assert gov is not None
                gov.tick(now_us)
                if policy_name == "causal_iv_with_prompt_lookup" and _prompt_lookup_gate(reg, pl_width):
                    k = pl_width
                    acc = pl_acc
                    used_pl = True
                    bypass_saved = max(0.0, curve.neural_draft_ms - curve.prompt_lookup_ms)
                    gov.reset_clock()
                else:
                    picked = gov.select_even_k(confs, 6, 0)
                    k = max(0, picked)
                    gov.commit_draft(k)
                    acc = min(k, neural_match)
                    gov.observe(acc)
            else:
                raise ValueError(f"unknown policy: {policy_name}")

            # Exact lossless commit of 1 + accepted tokens (clamped to turn end).
            rem = n_tgt - pos
            eff_acc = min(acc, max(0, rem - 1))
            n_commit = min(1 + eff_acc, rem)
            emitted = target[pos : pos + n_commit]
            committed.extend(emitted)
            for tok in emitted:
                hasher.update(tok.to_bytes(4, "little", signed=False))
            pos += n_commit

            v_ms = curve.verify_ms_for_k(k) + jitter
            d_ms = 0.0 if k == 0 else (curve.prompt_lookup_ms if used_pl else curve.neural_draft_ms)
            metrics.record_step(
                regime=reg,
                k=k,
                accepted=eff_acc,
                verify_ms=v_ms,
                draft_ms=d_ms,
                used_prompt_lookup=used_pl,
                bypass_ms_saved=bypass_saved,
                committed_override=n_commit,
            )
            now_us += int(round((v_ms + d_ms) * 1000.0))

    if gov is not None:
        gov.tick(now_us)
        ok, est_f, est_c = gov.estimator.fit()
        metrics.final_rho = gov.rho()
        metrics.iv_fitted = ok
        metrics.iv_est_fixed_ms = est_f if ok else None
        metrics.iv_est_pos_ms = est_c if ok else None

    metrics.committed_token_sha256 = hasher.hexdigest()
    return metrics


# ---------------------------------------------------------------------------
# Causal-IV Zero-Bias Verification vs Confounded Naive OLS
# ---------------------------------------------------------------------------
def verify_causal_iv_zero_bias(
    true_base_ms: float = BASELINE_BASE_MS,
    true_per_row_ms: float = BASELINE_PER_ROW_MS,
    confound_ms: float = 110.0,
    n_steps: int = 2400,
    seed: int = 0x51A7A127,
) -> Dict[str, object]:
    """Verify CausalIvCostEstimator recovers unbiased marginal slope under Simpson's paradox.

    Hard steps (50% probability) have lower draft confidence (choosing k_base=0) AND
    +confound_ms unobserved cold-expert base latency, while easy steps choose k_base=4
    with 0 extra latency. Naive OLS correlates k with latency and flips c_hat negative;
    the randomized z in {0, 1} IV probe decouples treatment and recovers true_per_row_ms.
    """
    rng = SplitMix64(seed)
    gov = CausalIvGovernor()
    gov.configure(
        CausalIvEnvConfig(
            enabled=True,
            valid=True,
            probe_every=2,
            seed=seed,
            min_probes=24,
            rho_fallback=10.0,
        )
    )
    true_f = true_base_ms + true_per_row_ms
    true_c = true_per_row_ms

    ols_x: List[float] = []
    ols_y: List[float] = []
    now_us = 1_000_000

    for _ in range(n_steps):
        gov.tick(now_us)
        hard = rng.u01() < 0.5
        confs = (0.18, 0.16, 0.14, 0.12, 0.10, 0.08) if hard else (0.94, 0.93, 0.92, 0.91, 0.90, 0.89)
        k = gov.select_even_k(confs, 6, 0)
        gov.commit_draft(k)
        acc = 0
        for i in range(k):
            if rng.u01() < confs[i]:
                acc += 1
            else:
                break
        gov.observe(acc)
        noise = (rng.u01() - 0.5) * 4.0
        step_ms = true_f + true_c * float(k) + (confound_ms if hard else 0.0) + noise
        ols_x.append(float(k))
        ols_y.append(step_ms)
        now_us += int(round(step_ms * 1000.0))

    gov.tick(now_us)
    fitted, iv_f, iv_c = gov.estimator.fit()
    mx = sum(ols_x) / len(ols_x)
    my = sum(ols_y) / len(ols_y)
    sxx = sum((x - mx) ** 2 for x in ols_x)
    sxy = sum((x - mx) * (y - my) for x, y in zip(ols_x, ols_y))
    naive_ols_c = sxy / sxx if sxx > 0.0 else 0.0

    iv_slope_err = abs(iv_c - true_c)
    # Note: because E[unobserved_base] = 0.5 * confound_ms across both arms,
    # Wald slope iv_c is strictly unbiased for true_c (while iv_f estimates true_f + 0.5 * confound_ms).
    return {
        "true_per_row_ms": true_c,
        "true_fixed_k0_ms": true_f,
        "confound_ms": confound_ms,
        "iv_fitted": fitted,
        "iv_est_pos_ms": round(iv_c, 4),
        "iv_est_fixed_ms": round(iv_f, 4),
        "iv_slope_abs_err_ms": round(iv_slope_err, 4),
        "naive_ols_pos_ms": round(naive_ols_c, 4),
        "naive_ols_flipped_negative": naive_ols_c < 0.0,
        "passed": bool(fitted and iv_slope_err < 1.5 and naive_ols_c < 0.0),
    }


def verify_concave_global_argmax() -> Dict[str, object]:
    """Verify global argmax escapes discrete CUDA-Graph and concave union-cost traps (#127)."""
    # 1. Exact #127 bucket trap from causal-iv-governor-fixture.cpp
    ct_trap = CostTable([110.0, 145.0, 145.0, 185.0, 185.0, 220.0, 220.0])
    surv_trap = [0.85, 0.72, 0.62, 0.54, 0.46, 0.38]
    k_greedy = choose_k_greedy_one_step(ct_trap, surv_trap, 6, 0, step_k=1)
    k_global = choose_k_global_argmax(ct_trap, surv_trap, 6, 0, step_k=2)
    r_greedy = 1000.0 * expected_commits(surv_trap, k_greedy) / ct_trap.step_ms[k_greedy]
    r_global = 1000.0 * expected_commits(surv_trap, k_global) / ct_trap.step_ms[k_global]

    # 2. 1,000 random survival curves under concave cold-expert union cost
    ct_concave = CostTable([95.0 + 140.0 * (1.0 - (0.76 ** float(1 + k))) for k in range(7)])
    rng = SplitMix64(0xABCD1234)
    opt_exact = 0
    monotonic_ge_greedy = 0
    for _ in range(1000):
        s = []
        cur = 1.0
        for _ in range(6):
            cur *= 0.35 + 0.60 * rng.u01()
            s.append(cur)
        ko = choose_k_global_argmax(ct_concave, s, 6, 0, step_k=2)
        kg = choose_k_greedy_one_step(ct_concave, s, 6, 0, step_k=2)
        ro = expected_commits(s, ko) / ct_concave.step_ms[ko]
        rg = expected_commits(s, kg) / ct_concave.step_ms[kg]
        brute = max(expected_commits(s, k) / ct_concave.step_ms[k] for k in VALID_KS)
        if ro >= brute - 1e-15:
            opt_exact += 1
        if ro >= rg - 1e-15:
            monotonic_ge_greedy += 1

    return {
        "bucket_trap_greedy_k": k_greedy,
        "bucket_trap_global_k": k_global,
        "bucket_trap_greedy_tok_s": round(r_greedy, 4),
        "bucket_trap_global_tok_s": round(r_global, 4),
        "concave_opt_exact_of_1000": opt_exact,
        "concave_ge_greedy_of_1000": monotonic_ge_greedy,
        "passed": bool(
            k_greedy == 2
            and k_global == 6
            and r_global > r_greedy + 2.5
            and opt_exact == 1000
            and monotonic_ge_greedy == 1000
        ),
    }


def run_stress_suite(
    n_turns: int = 8,
    context_tokens: int = 131072,
    seed: int = 20261216,
    kda_saving_ms: float = DEFAULT_KDA_SAVING_MS,
    hot_v2_row_saving_ms: float = DEFAULT_HOT_V2_ROW_SAVING_MS,
) -> Dict[str, object]:
    """Run the full 131K multi-turn tool-call stress benchmark across baseline & post-#150+#155 curves."""
    turns = generate_131k_multiturn_stress(n_turns=n_turns, context_tokens=context_tokens, seed=seed)
    curves = builtin_cost_curves(
        kda_saving_ms=kda_saving_ms,
        hot_v2_row_saving_ms=hot_v2_row_saving_ms,
    )

    curve_results: Dict[str, Dict[str, PolicyMetrics]] = {}
    for cname in ("baseline", "post_150_155", "baseline_with_draft", "post_150_155_with_draft"):
        curve = curves[cname]
        curve_results[cname] = {
            pname: replay_policy_on_token_stream(pname, turns, curve, seed=seed)
            for pname in ALL_POLICIES
        }

    # Check 1: Lossless token parity (every policy on every curve emits identical committed SHA-256).
    expected_hashes = {
        m.committed_token_sha256
        for res in curve_results.values()
        for m in res.values()
    }
    expected_counts = {
        m.total_committed
        for res in curve_results.values()
        for m in res.values()
    }
    lossless_exact = len(expected_hashes) == 1 and len(expected_counts) == 1

    # Check 2: Monotonic curve improvement (post_150_155 strictly beats baseline for every policy).
    deltas_verify_only: Dict[str, Dict[str, float]] = {}
    deltas_with_draft: Dict[str, Dict[str, float]] = {}
    monotonic_post_beats_base = True
    for pname in ALL_POLICIES:
        b_rate = curve_results["baseline"][pname].committed_tok_per_s
        p_rate = curve_results["post_150_155"][pname].committed_tok_per_s
        delta = p_rate - b_rate
        pct = (100.0 * delta / b_rate) if b_rate > 0 else 0.0
        deltas_verify_only[pname] = {
            "baseline_tok_per_s": round(b_rate, 4),
            "post_150_155_tok_per_s": round(p_rate, 4),
            "delta_tok_per_s": round(delta, 4),
            "delta_pct": round(pct, 2),
        }
        if not (p_rate > b_rate):
            monotonic_post_beats_base = False

        bd_rate = curve_results["baseline_with_draft"][pname].committed_tok_per_s
        pd_rate = curve_results["post_150_155_with_draft"][pname].committed_tok_per_s
        dd = pd_rate - bd_rate
        dpct = (100.0 * dd / bd_rate) if bd_rate > 0 else 0.0
        deltas_with_draft[pname] = {
            "baseline_with_draft_tok_per_s": round(bd_rate, 4),
            "post_150_155_with_draft_tok_per_s": round(pd_rate, 4),
            "delta_tok_per_s": round(dd, 4),
            "delta_pct": round(dpct, 2),
        }
        if not (pd_rate > bd_rate):
            monotonic_post_beats_base = False

    # Check 3: Prompt-lookup pre-draft bypass yields real hits and improves tok/s under neural draft cost.
    pl_hits = curve_results["baseline_with_draft"]["causal_iv_with_prompt_lookup"].prompt_lookup_hits
    pl_beats_no_pl_with_draft = (
        curve_results["baseline_with_draft"]["causal_iv_with_prompt_lookup"].committed_tok_per_s
        > curve_results["baseline_with_draft"]["causal_iv"].committed_tok_per_s
    )

    # Check 4: Fixed-step oracle monotonic upper bound on flattened turn steps.
    flat_steps: List[ReplayStep] = []
    sid = 0
    for turn in turns:
        for i in range(len(turn.target_tokens)):
            flat_steps.append(
                ReplayStep(
                    step_id=sid,
                    regime=turn.token_regimes[i],
                    confidences=turn.token_confidences[i],
                    accepted_max=turn.token_neural_match[i],
                    base_latency_jitter_ms=turn.token_jitter_ms[i],
                    turn=turn.turn_id,
                    context_tokens=turn.context_tokens,
                )
            )
            sid += 1
    fixed_step_eval = evaluate_all_policies_on_steps(flat_steps, curves["baseline"], seed=seed)
    oracle_rate = fixed_step_eval["oracle_clairvoyant"].committed_tok_per_s
    oracle_dominates_all = all(
        oracle_rate >= fixed_step_eval[p].committed_tok_per_s - 1e-12
        for p in ALL_POLICIES
    )

    # Check 5 & 6: Zero-bias IV estimator and concave global-argmax escape.
    iv_bias = verify_causal_iv_zero_bias()
    concave = verify_concave_global_argmax()

    all_passed = bool(
        lossless_exact
        and monotonic_post_beats_base
        and pl_hits > 0
        and pl_beats_no_pl_with_draft
        and oracle_dominates_all
        and iv_bias["passed"]
        and concave["passed"]
    )

    return {
        "evidence_labels": {
            "curves_baseline": "(B) 83.0 + 14.8 * W ms from kimi-strata-direct/README.md",
            "curves_post_150_155": "(A) projected -5.2 ms KDA + -1.6 ms/row hot-IQ2 v2 savings",
            "stress_workload": "(A) deterministic 131K multi-turn tool-call synthetic stream",
            "device_measurement": "(C) none (offline CPU simulator)",
        },
        "config": {
            "turns": n_turns,
            "max_context_tokens": max(t.context_tokens for t in turns),
            "total_committed_tokens": next(iter(expected_counts)),
            "committed_token_sha256": next(iter(expected_hashes)),
            "seed": seed,
        },
        "curves": {k: curves[k].to_dict() for k in ("baseline", "post_150_155", "baseline_with_draft", "post_150_155_with_draft")},
        "results": {
            cname: {pname: m.to_dict() for pname, m in res.items()}
            for cname, res in curve_results.items()
        },
        "deltas_verify_only": deltas_verify_only,
        "deltas_with_draft": deltas_with_draft,
        "checks": {
            "lossless_token_parity": lossless_exact,
            "monotonic_post_150_155_beats_baseline": monotonic_post_beats_base,
            "prompt_lookup_hits": pl_hits,
            "prompt_lookup_beats_causal_iv_with_draft": pl_beats_no_pl_with_draft,
            "fixed_step_oracle_dominates_all": oracle_dominates_all,
            "causal_iv_zero_bias": iv_bias,
            "concave_global_argmax": concave,
            "all_passed": all_passed,
        },
    }


# ---------------------------------------------------------------------------
# Human-readable reporting
# ---------------------------------------------------------------------------
def _format_policy_table(title: str, results: Dict[str, PolicyMetrics]) -> str:
    lines = [
        f"=== {title} ===",
        f"{'Policy':<30} {'tok/s':>8} {'ms/tok':>8} {'com/st':>7} {'acc%':>7} {'W1/W3/W5/W7':>22} {'PL hits':>8}",
        "-" * 96,
    ]
    for pname in ALL_POLICIES:
        if pname not in results:
            continue
        m = results[pname]
        w_str = "/".join(str(m.width_counts.get(w, 0)) for w in VALID_WIDTHS)
        lines.append(
            f"{pname:<30} {m.committed_tok_per_s:8.2f} {m.ms_per_committed_tok:8.2f} "
            f"{m.mean_committed_per_step:7.2f} {100.0 * m.accept_rate:6.1f}% {w_str:>22} {m.prompt_lookup_hits:8d}"
        )
    return "\n".join(lines)


def _format_stress_report(report: Dict[str, object]) -> str:
    cfg = report["config"]
    checks = report["checks"]
    lines = [
        f"Kimi Draft-Policy & Prompt-Lookup 131K Multi-Turn Stress (turns={cfg['turns']}, "
        f"max_ctx={cfg['max_context_tokens']}, committed={cfg['total_committed_tokens']}, seed={cfg['seed']})",
        f"Committed token SHA-256 (all policies): {cfg['committed_token_sha256']}",
        "",
        "Verify-only curve deltas (baseline 83.0+14.8*W vs post-#150+#155 77.8+13.2*W):",
        f"{'Policy':<30} {'Base tok/s':>11} {'Post tok/s':>11} {'Delta':>9} {'Gain%':>8}",
        "-" * 74,
    ]
    for pname in ALL_POLICIES:
        d = report["deltas_verify_only"][pname]
        lines.append(
            f"{pname:<30} {d['baseline_tok_per_s']:11.2f} {d['post_150_155_tok_per_s']:11.2f} "
            f"{d['delta_tok_per_s']:+9.2f} {d['delta_pct']:+7.2f}%"
        )
    lines.extend([
        "",
        "With neural draft cost (14.5 ms neural vs 0.05 ms prompt-lookup bypass):",
        f"{'Policy':<30} {'Base tok/s':>11} {'Post tok/s':>11} {'Delta':>9} {'Gain%':>8}",
        "-" * 74,
    ])
    for pname in ALL_POLICIES:
        d = report["deltas_with_draft"][pname]
        lines.append(
            f"{pname:<30} {d['baseline_with_draft_tok_per_s']:11.2f} {d['post_150_155_with_draft_tok_per_s']:11.2f} "
            f"{d['delta_tok_per_s']:+9.2f} {d['delta_pct']:+7.2f}%"
        )
    iv = checks["causal_iv_zero_bias"]
    cc = checks["concave_global_argmax"]
    lines.extend([
        "",
        "Verification checks:",
        f"  lossless_token_parity                  : {checks['lossless_token_parity']}",
        f"  monotonic_post_150_155_beats_baseline  : {checks['monotonic_post_150_155_beats_baseline']}",
        f"  prompt_lookup_hits                     : {checks['prompt_lookup_hits']}",
        f"  prompt_lookup_beats_causal_iv_w_draft  : {checks['prompt_lookup_beats_causal_iv_with_draft']}",
        f"  fixed_step_oracle_dominates_all        : {checks['fixed_step_oracle_dominates_all']}",
        f"  causal_iv_zero_bias                    : {iv['passed']} "
        f"(iv_c={iv['iv_est_pos_ms']} ms vs true={iv['true_per_row_ms']} ms; naive_ols={iv['naive_ols_pos_ms']} ms)",
        f"  concave_global_argmax                  : {cc['passed']} "
        f"(trap k={cc['bucket_trap_global_k']} vs greedy k={cc['bucket_trap_greedy_k']}; "
        f"{cc['concave_opt_exact_of_1000']}/1000 exact)",
        f"  all_passed                             : {checks['all_passed']}",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline lossless Kimi draft-length & prompt-lookup policy replay simulator."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run all built-in parity, bias, monotonic-bound, and 131K stress checks.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output for --self-test.")

    sub = parser.add_subparsers(dest="command")

    p_parse = sub.add_parser("parse-log", help="Parse server LLAMA_SPEC_PROF / JSONL trace into regime stats.")
    p_parse.add_argument("path", type=Path, help="Path to server log or JSONL trace file.")
    p_parse.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_rep = sub.add_parser("replay", help="Replay counterfactual draft policies on a log or JSONL trace.")
    p_rep.add_argument("path", type=Path, help="Path to server log or JSONL trace file.")
    p_rep.add_argument(
        "--curve",
        choices=("baseline", "baseline_with_draft", "post_150_155", "post_150_155_with_draft", "fitted", "custom"),
        default="baseline",
    )
    p_rep.add_argument("--base-ms", type=float, default=BASELINE_BASE_MS)
    p_rep.add_argument("--per-row-ms", type=float, default=BASELINE_PER_ROW_MS)
    p_rep.add_argument("--neural-draft-ms", type=float, default=0.0)
    p_rep.add_argument("--prompt-lookup-ms", type=float, default=0.0)
    p_rep.add_argument("--kda-saving-ms", type=float, default=DEFAULT_KDA_SAVING_MS)
    p_rep.add_argument("--hot-v2-row-saving-ms", type=float, default=DEFAULT_HOT_V2_ROW_SAVING_MS)
    p_rep.add_argument("--seed", type=int, default=CausalIvEnvConfig.DEFAULT_SEED)
    p_rep.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_stress = sub.add_parser("stress", help="Run the 131K multi-turn tool-call synthetic stress benchmark.")
    p_stress.add_argument("--turns", type=int, default=8)
    p_stress.add_argument("--context-tokens", type=int, default=131072)
    p_stress.add_argument("--kda-saving-ms", type=float, default=DEFAULT_KDA_SAVING_MS)
    p_stress.add_argument("--hot-v2-row-saving-ms", type=float, default=DEFAULT_HOT_V2_ROW_SAVING_MS)
    p_stress.add_argument("--seed", type=int, default=20261216)
    p_stress.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_st = sub.add_parser("self-test", help="Run all built-in verification checks.")
    p_st.add_argument("--json", action="store_true", help="Emit JSON output.")

    return parser


def _resolve_curve(args: argparse.Namespace, summary: ParsedLogSummary) -> VerificationCostCurve:
    if args.curve == "fitted":
        fitted = summary.fitted_cost_curve()
        if fitted is None:
            raise SystemExit("ERROR: --curve fitted requested, but log has fewer than 2 distinct widths.")
        return fitted
    if args.curve == "custom":
        return VerificationCostCurve(
            name="custom",
            base_ms=args.base_ms,
            per_row_ms=args.per_row_ms,
            neural_draft_ms=args.neural_draft_ms,
            prompt_lookup_ms=args.prompt_lookup_ms,
            evidence_label="(A)",
        )
    curves = builtin_cost_curves(
        kda_saving_ms=args.kda_saving_ms,
        hot_v2_row_saving_ms=args.hot_v2_row_saving_ms,
    )
    return curves[args.curve]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test or args.command == "self-test":
        report = run_stress_suite()
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(_format_stress_report(report))
        return 0 if report["checks"]["all_passed"] else 1

    if args.command == "parse-log":
        text = args.path.read_text(encoding="utf-8")
        summary = parse_trace_text(text)
        fitted = summary.fitted_cost_curve()
        payload = {
            "source_kind": summary.source_kind,
            "n_steps": len(summary.steps),
            "n_spec_prof_windows": len(summary.spec_prof_windows),
            "n_causal_iv_records": len(summary.causal_iv_records),
            "n_fable_target_records": len(summary.fable_target_records),
            "n_phase_adapt_records": len(summary.phase_adapt_records),
            "n_dcut_records": len(summary.dcut_records),
            "n_prompt_lookup_records": len(summary.prompt_lookup_records),
            "regime_stats": summary.regime_acceptance_stats(),
            "fitted_cost_curve": fitted.to_dict() if fitted is not None else None,
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"Parsed {summary.source_kind}: steps={payload['n_steps']}, "
                  f"spec_prof_windows={payload['n_spec_prof_windows']}, "
                  f"causal_iv={payload['n_causal_iv_records']}, "
                  f"fable_target={payload['n_fable_target_records']}")
            for reg in REGIMES:
                st = payload["regime_stats"][reg]
                print(f"  regime={reg:<10} steps={st['steps']:<6} mean_acc={st['mean_accepted_max']:.3f} "
                      f"surv={st['pos_survival']} pl_hits={st['prompt_lookup_hits']}")
            if fitted is not None:
                print(f"  fitted_curve: {fitted.base_ms:.3f} + {fitted.per_row_ms:.3f} * W ms "
                      f"(neural_draft={fitted.neural_draft_ms:.3f} ms)")
        return 0

    if args.command == "replay":
        text = args.path.read_text(encoding="utf-8")
        summary = parse_trace_text(text)
        steps = synthesize_steps_from_log_summary(summary, seed=args.seed)
        if not steps:
            print("ERROR: no replayable steps or [K31-Spec-Prof] windows found.", file=sys.stderr)
            return 2
        curve = _resolve_curve(args, summary)
        results = evaluate_all_policies_on_steps(steps, curve, seed=args.seed)
        payload = {
            "source_kind": summary.source_kind,
            "reconstructed_from_aggregates": len(summary.steps) == 0,
            "n_steps": len(steps),
            "curve": curve.to_dict(),
            "regime_stats": summary.regime_acceptance_stats(),
            "policies": {k: v.to_dict() for k, v in results.items()},
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(_format_policy_table(f"Replay ({curve.name}: {curve.base_ms:.1f} + {curve.per_row_ms:.1f}*W ms)", results))
        return 0

    if args.command == "stress":
        report = run_stress_suite(
            n_turns=args.turns,
            context_tokens=args.context_tokens,
            seed=args.seed,
            kda_saving_ms=args.kda_saving_ms,
            hot_v2_row_saving_ms=args.hot_v2_row_saving_ms,
        )
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(_format_stress_report(report))
        return 0 if report["checks"]["all_passed"] else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
