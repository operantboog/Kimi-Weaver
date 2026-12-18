#!/usr/bin/env python3
"""Decode speed arithmetic for the ROMED8-2T engines.

Every projection in this repository should be reproducible from receipt
numbers with the functions below, so that a claimed tok/s can be checked
before anyone builds toward it.

    decode tok/s = committed tokens per step / step seconds
    step ms      = floor ms + cold GB per step * ms per cold GB

Run with no arguments to print the 2026-12-10 tables. The subcommands take
fresh receipt numbers:

    decode_roofline.py fit   --step-ms 498.59 634.29 --cold-gb 20.30 29.70
    decode_roofline.py rate  --floor-ms 205 --ms-per-gb 14.4 --cold-gb 9.3 --tok-step 3.07
    decode_roofline.py need  --target 25 --tok-step 3.07
    decode_roofline.py depth --p-step 0.8 0.7 0.6 0.5 0.4 --rho 12
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass


def tok_per_s(tok_per_step: float, step_ms: float) -> float:
    if step_ms <= 0:
        raise ValueError("step_ms must be positive")
    return 1000.0 * tok_per_step / step_ms


def step_ms_needed(target_tok_s: float, tok_per_step: float) -> float:
    return 1000.0 * tok_per_step / target_tok_s


def two_point_fit(step_ms: tuple[float, float], cold_gb: tuple[float, float]) -> tuple[float, float]:
    """Split two measured steps into a floor and a cost per cold GB.

    Two runs of one engine that differ mainly in cold traffic give
    step = floor + slope * cold_gb. The slope is the real cost of a cold GB
    in that engine. It is usually above 1000 / link_rate because the step
    waits for the busiest GPU on every layer and then computes the experts.
    """
    (t0, t1), (g0, g1) = step_ms, cold_gb
    if g0 == g1:
        raise ValueError("the two runs need different cold volumes")
    slope = (t1 - t0) / (g1 - g0)
    return t0 - slope * g0, slope


def expected_commits(survival: list[float]) -> float:
    """Committed tokens of one verify step: the target token plus accepted drafts.

    survival[i] is the probability that draft tokens 0..i are all accepted.
    """
    return 1.0 + sum(survival)


def survival_from_steps(p_step: list[float]) -> list[float]:
    """Prefix survival when p_step[i] is the acceptance of draft i given 0..i-1 accepted."""
    out, s = [], 1.0
    for p in p_step:
        if not 0.0 <= p <= 1.0:
            raise ValueError("probabilities must be in 0..1")
        s *= p
        out.append(s)
    return out


def best_draft_depth(survival: list[float], rho: float) -> int:
    """Draft length that maximises committed tokens per millisecond.

    rho is the fixed cost of a verify step divided by the cost of one more
    verified position. Position k+1 pays for itself exactly when
    survival[k] * (rho + k) > 1 + sum(survival[:k]). This is the rule in
    ergo-llama/common/ergo-draft-governor.h.
    """
    if rho <= 0:
        raise ValueError("rho must be positive")
    kept, expected = 0, 0.0
    for k, s in enumerate(survival):
        if not s * (rho + k) > 1.0 + expected:
            break
        expected += s
        kept = k + 1
    return kept


def implied_step_acceptance(accepted: int, drafted: int, steps: int) -> float:
    """Per-token acceptance p that reproduces accepted/steps at the mean draft length.

    Accepted over drafted understates p because one miss also discards the
    drafts behind it. Assumes one p for every position, which is optimistic
    for positions that the confidence gate removed.
    """
    mean_len = drafted / steps
    target = accepted / steps
    whole, frac = int(mean_len), mean_len - int(mean_len)

    def mean_accepted(p: float) -> float:
        total = sum(p ** (i + 1) for i in range(whole))
        return total + frac * p ** (whole + 1)

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if mean_accepted(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass(frozen=True)
class Scenario:
    label: str
    floor_ms: float
    cold_gb: float
    ms_per_gb: float
    tok_per_step: float

    @property
    def step_ms(self) -> float:
        return self.floor_ms + self.cold_gb * self.ms_per_gb

    @property
    def tok_s(self) -> float:
        return tok_per_s(self.tok_per_step, self.step_ms)


# 2026-12-10 receipts, real box, D01..D06 panel aggregates (readout sections 3 and 4).
KIMI_CHIMERA_SPEED = {"step_ms": 498.59, "cold_gb": 20.30, "tok_step": 3.07}
KIMI_CHIMERA_EXACT = {"step_ms": 634.29, "cold_gb": 29.70, "tok_step": 3.44}
KIMI_STRATA_SPEED = {"step_ms": 140.63, "tok_s": 23.27}
ERGO_EXACT = {"step_ms": 183.7, "tok_step": 2.06, "accepted": 743, "drafted": 1227, "steps": 684}
LINK_GB_S = 98.3  # four-GPU in-engine direct read

# Mean BD2 width over the 16 router ranks, 73 early and 19 deep layers.
BD2_EARLY = (12, 12, 6, 6, 6, 6, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3)
BD2_DEEP = (12, 12, 12, 12, 8, 8, 6, 6, 6, 6, 4, 4, 4, 4, 4, 4)
BD2_FRACTION = (73 * sum(BD2_EARLY) + 19 * sum(BD2_DEEP)) / (92 * 16 * 12)


def kimi_chimera_scenarios() -> list[Scenario]:
    floor, slope = two_point_fit(
        (KIMI_CHIMERA_SPEED["step_ms"], KIMI_CHIMERA_EXACT["step_ms"]),
        (KIMI_CHIMERA_SPEED["cold_gb"], KIMI_CHIMERA_EXACT["cold_gb"]),
    )
    link = 1000.0 / LINK_GB_S
    cold = KIMI_CHIMERA_SPEED["cold_gb"]
    tok = KIMI_CHIMERA_SPEED["tok_step"]
    bd2 = cold * BD2_FRACTION
    return [
        Scenario("measured today (all 12 stripes copied, no dynamic cache)", floor, cold, slope, tok),
        Scenario("BD2 widths on the direct path", floor, bd2, slope, tok),
        Scenario("+ 800 dynamic slots at a 20% hit", floor, bd2 * 0.80, slope, tok),
        Scenario("+ adaptive cache at a 60% hit (needs the replay to confirm)", floor, bd2 * 0.40, slope, tok),
        Scenario("+ cold GB at the raw link rate (no rank skew, compute hidden)", floor, bd2 * 0.40, link, tok),
        Scenario("+ floor cut to 125 ms", 125.0, bd2 * 0.40, link, tok),
        Scenario("+ draft governor at 3.4 tok/step", 125.0, bd2 * 0.40, link, 3.4),
        Scenario("zero cold traffic at today's floor (ceiling)", floor, 0.0, slope, tok),
    ]


def print_table(title: str, rows: list[Scenario]) -> None:
    print(title)
    print(f"  {'scenario':<62} {'floor':>6} {'cold GB':>8} {'ms/GB':>6} {'step ms':>8} {'tok/step':>8} {'tok/s':>6}")
    for r in rows:
        print(f"  {r.label:<62} {r.floor_ms:6.1f} {r.cold_gb:8.2f} {r.ms_per_gb:6.2f} {r.step_ms:8.1f} {r.tok_per_step:8.2f} {r.tok_s:6.2f}")
    print()


def report() -> None:
    floor, slope = two_point_fit(
        (KIMI_CHIMERA_SPEED["step_ms"], KIMI_CHIMERA_EXACT["step_ms"]),
        (KIMI_CHIMERA_SPEED["cold_gb"], KIMI_CHIMERA_EXACT["cold_gb"]),
    )
    print(f"Kimi Chimera two-point fit: floor {floor:.1f} ms, {slope:.2f} ms per cold GB "
          f"(the link alone would be {1000.0 / LINK_GB_S:.2f} ms per GB)")
    print(f"BD2 keeps {100 * BD2_FRACTION:.1f}% of a cold expert's bytes on average\n")
    print_table("Kimi Chimera, Speed mode", kimi_chimera_scenarios())

    strata_tok_step = KIMI_STRATA_SPEED["tok_s"] * KIMI_STRATA_SPEED["step_ms"] / 1000.0
    print(f"Kimi strata-direct Speed: {KIMI_STRATA_SPEED['step_ms']} ms at {strata_tok_step:.2f} tok/step. "
          f"25 tok/s needs {step_ms_needed(25, strata_tok_step):.1f} ms/step "
          f"or {25 * KIMI_STRATA_SPEED['step_ms'] / 1000.0:.2f} tok/step.\n")

    e = ERGO_EXACT
    p = implied_step_acceptance(e["accepted"], e["drafted"], e["steps"])
    print(f"Ergo exact: {e['drafted'] / e['steps']:.2f} drafts/step, {e['accepted'] / e['drafted']:.1%} of drafts accepted, "
          f"implied per-token acceptance {p:.2f} at the depths drafted today")
    for depth in (2, 4, 6):
        flat = expected_commits(survival_from_steps([p] * depth))
        fading = expected_commits(survival_from_steps([max(0.05, p - 0.08 * i) for i in range(depth)]))
        print(f"  {depth} drafts: {flat:.2f} tok/step if deeper tokens are as good as today's, "
              f"{fading:.2f} if acceptance falls 0.08 per position")
    print("  25 tok/s needs", ", ".join(f"{step_ms_needed(25, t):.0f} ms at {t} tok/step" for t in (2.4, 2.8, 3.2, 3.6)))
    print()
    cases = [
        ("measured today", e["step_ms"], e["tok_step"]),
        ("low: mailbox -20 ms, cache -3 ms, +2.5 positions at 13 ms", e["step_ms"] - 20 - 3 + 2.5 * 13, 2.3),
        ("mid: mailbox -32 ms, cache -5 ms, +1.7 positions at 13 ms", e["step_ms"] - 32 - 5 + 1.7 * 13, 2.55),
        ("high: mailbox -45 ms, cache -8 ms, +1 position at 13 ms", e["step_ms"] - 45 - 8 + 1.0 * 13, 2.8),
    ]
    print("Ergo exact after mailbox removal, the draft governor and the reclaimed cache")
    print(f"  {'scenario':<62} {'step ms':>8} {'tok/step':>8} {'tok/s':>6}")
    for label, step, tok in cases:
        print(f"  {label:<62} {step:8.1f} {tok:8.2f} {tok_per_s(tok, step):6.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd")
    fit = sub.add_parser("fit", help="floor and cost per cold GB from two runs")
    fit.add_argument("--step-ms", nargs=2, type=float, required=True)
    fit.add_argument("--cold-gb", nargs=2, type=float, required=True)
    rate = sub.add_parser("rate", help="tok/s of one scenario")
    rate.add_argument("--floor-ms", type=float, required=True)
    rate.add_argument("--ms-per-gb", type=float, default=0.0)
    rate.add_argument("--cold-gb", type=float, default=0.0)
    rate.add_argument("--tok-step", type=float, required=True)
    need = sub.add_parser("need", help="step time that a target speed needs")
    need.add_argument("--target", type=float, required=True)
    need.add_argument("--tok-step", type=float, required=True)
    depth = sub.add_parser("depth", help="best draft length for per-position acceptance")
    depth.add_argument("--p-step", nargs="+", type=float, required=True)
    depth.add_argument("--rho", type=float, required=True)
    args = parser.parse_args()

    if args.cmd == "fit":
        floor, slope = two_point_fit(tuple(args.step_ms), tuple(args.cold_gb))
        print(f"floor {floor:.1f} ms, {slope:.2f} ms per cold GB")
    elif args.cmd == "rate":
        s = Scenario("", args.floor_ms, args.cold_gb, args.ms_per_gb, args.tok_step)
        print(f"step {s.step_ms:.1f} ms, {s.tok_s:.2f} tok/s")
    elif args.cmd == "need":
        print(f"{step_ms_needed(args.target, args.tok_step):.1f} ms per step")
    elif args.cmd == "depth":
        survival = survival_from_steps(args.p_step)
        k = best_draft_depth(survival, args.rho)
        print(f"draft {k} tokens, {expected_commits(survival[:k]):.2f} committed per step")
    else:
        report()


if __name__ == "__main__":
    main()
