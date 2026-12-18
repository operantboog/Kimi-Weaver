#!/usr/bin/env python3
"""Kimi K3.1 Pro step-budget decomposition and post-#150/#155 dense-trunk fusion analyzer.

Python 3 standard library only. Strictly offline (never touches GPUs).

Ingests:
  - LLAMA_SPEC_PROF=1 logs ([K31-Spec-Prof], optional [K31-PhaseAdapt])
  - Optional stage/wait trace logs ([STRATA-FABLE-TARGET], [STRATA-WAITS])
  - #140 KDA 6-proj timing probe logs or JSON ([K31-KDA-6PROJ-PROBE-*])
  - #155 bench_hot_iq2_v2 stdout tables (paired v1 vs v2 hot IQ2_XXS timings + parity)

Outputs:
  - Per-committed-token and per-step latency decomposition across 7 stages
    (dense_attn_kda_us, shared_ffn_us, hot_moe_us, cold_moe_us, collectives_us,
     draft_us, tail_sync_us) with exact numerical parity to k31_step_budget_counters.hpp
  - Serving-objective budget gaps vs docs/serving-objective.md
    (71.4286 ms/tok @ 14 tok/s, 50.0 ms/tok @ 20 tok/s, 40.0 ms/tok @ 25 tok/s)
  - Counterfactual post-#150 (KDA 6-proj) and post-#155 (hot IQ2 v2) remaining gap
  - Source-anchored 93-layer dense-trunk op-launch inventory and prioritized
    post-#150/#155 dense-trunk fusion headroom ledger
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

# Serving-objective targets from docs/serving-objective.md.
TARGET_RATES_TOK_S = (14.0, 20.0, 25.0)
BUDGET_14_MS = 1000.0 / 14.0
BUDGET_20_MS = 1000.0 / 20.0
BUDGET_25_MS = 1000.0 / 25.0

STAGES = (
    "dense_attn_kda_us",
    "shared_ffn_us",
    "hot_moe_us",
    "cold_moe_us",
    "collectives_us",
    "draft_us",
    "tail_sync_us",
)

# Kimi K3.1 Pro architecture constants (verified from model graph & dense payload audit).
KIMI_TOTAL_LAYERS = 93
KIMI_DENSE_LEAD_LAYERS = 1
KIMI_ROUTED_LAYERS = 92
KIMI_KDA_LAYERS = 69
KIMI_DSA_LAYERS = 24
KIMI_KDA_HEADROOM_GATE_US_PER_LAYER = 55.89
KIMI_HOT_BENCH_DEFAULT_LAYERS_61 = 61

# Dense-trunk matrix families matching review/quality-kimi-dense/results.json.
DENSE_MATRIX_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family": "kda_six",
        "layers": 69,
        "matrix_ops": 414,
        "payload_B": 13736798208,
        "one_pass_ms": 14.129132307692307,
        "status": "addressed_by_pr150",
        "critical_path": "strict_critical_path",
        "notes": "6 Q4_K shared-input projections/layer; #150 fuses 414 -> 69 (-345 launches)",
    },
    {
        "family": "shared",
        "layers": 92,
        "matrix_ops": 276,
        "payload_B": 9970974720,
        "one_pass_ms": 10.264024615384615,
        "status": "open_post_150_155",
        "critical_path": "aux_stream_overlap_eligible",
        "notes": "gate_shexp + up_shexp + down_shexp (Q6_K); gate+up share ffn_norm input",
    },
    {
        "family": "kda_rest",
        "layers": 69,
        "matrix_ops": 138,
        "payload_B": 5060100096,
        "one_pass_ms": 5.204620659340659,
        "status": "open_post_150_155",
        "critical_path": "strict_critical_path",
        "notes": "ssm_f_b (Q5_0) + attn_output (Q6_K) across 69 KDA layers",
    },
    {
        "family": "dsa",
        "layers": 24,
        "matrix_ops": 168,
        "payload_B": 4607889408,
        "one_pass_ms": 4.7471388131868135,
        "status": "open_post_150_155",
        "critical_path": "strict_critical_path",
        "notes": "wq_a, wq_b, wkv_a_mqa, wk_b, wv_b, wqkv_gate, wo across 24 DSA layers",
    },
    {
        "family": "latent",
        "layers": 92,
        "matrix_ops": 184,
        "payload_B": 3877601280,
        "one_pass_ms": 3.991565128205128,
        "status": "open_post_150_155",
        "critical_path": "strict_critical_path",
        "notes": "ffn_routed_down + ffn_routed_up (Q6_K) bracketing Strata MoE",
    },
    {
        "family": "router",
        "layers": 92,
        "matrix_ops": 92,
        "payload_B": 1624899584,
        "one_pass_ms": 1.6726558632478632,
        "status": "open_post_150_155",
        "critical_path": "strict_critical_path",
        "notes": "ffn_gate_inp (F32, 7168x616) sharing ffn_norm input with routed_down + shexp",
    },
    {
        "family": "tail",
        "layers": 1,
        "matrix_ops": 1,
        "payload_B": 963379200,
        "one_pass_ms": 0.9557333333333333,
        "status": "open_post_150_155",
        "critical_path": "strict_critical_path",
        "notes": "lm_head output.weight (Q6_K, 7168x163840) on rank 3",
    },
    {
        "family": "lead",
        "layers": 1,
        "matrix_ops": 3,
        "payload_B": 596090880,
        "one_pass_ms": 0.59136,
        "status": "open_post_150_155",
        "critical_path": "strict_critical_path",
        "notes": "layer 0 dense FFN (gate, up, down Q6_K)",
    },
    {
        "family": "indexer",
        "layers": 24,
        "matrix_ops": 72,
        "payload_B": 368050176,
        "one_pass_ms": 0.3791725714285714,
        "status": "open_post_150_155",
        "critical_path": "strict_critical_path",
        "notes": "DSA lightning indexer projections (q_b, k, proj)",
    },
)

# Non-matmul CUDA kernel launch inventory for decode (n_tokens <= 16, FAST_RES_NORM=1),
# accounting for active fusions in ggml-cuda/fusion.cu vs missed Inkling2-only patterns.
DENSE_NON_MATMUL_LAUNCHES: tuple[dict[str, Any], ...] = (
    {
        "group": "res_mix_cross_layer_residual",
        "calls_per_pass": 186,
        "launches_per_call": 11,
        "total_launches": 2046,
        "fusion_gap": "ggml_cuda_try_fuse_depth_mix matches Inkling2 MUL_MAT pattern, not Kimi MUL+SUM_ROWS+CONCAT+SOFT_MAX+CONT+CONT+DSV4_HC_PRE+MUL+ADD",
    },
    {
        "group": "kda_non_matmul_chain",
        "calls_per_pass": 69,
        "launches_per_call": 22,
        "total_launches": 1518,
        "fusion_gap": "3x conv1d state/conv+silu (9), 5-op decay gate g1 (5), beta+2xL2+GDN+cont+o_norm+gate+cont (8)",
    },
    {
        "group": "norms_and_residual_adds",
        "calls_per_pass": 93,
        "launches_per_call": 6,
        "total_launches": 545,
        "fusion_gap": "279 fused rms_norm+mul + 266 residual/shexp adds (exact: 93*2-12 + 92 + 279 = 545)",
    },
    {
        "group": "kimi_k31_situ_elementwise",
        "calls_per_pass": 93,
        "launches_per_call": 4,
        "total_launches": 372,
        "fusion_gap": "ggml_cuda_try_fuse_situ requires GGML_OP_VIEW at slot 5 (merged gate_up); Kimi uses separate g/u tensors -> 4 launches (2x softcap + unary_mul + mul)",
    },
    {
        "group": "dsa_non_matmul_and_indexer",
        "calls_per_pass": 24,
        "launches_per_call": 14,
        "total_launches": 336,
        "fusion_gap": "norms, concats, indexer top-k/mask, flash_attn, sigmoid*mul gate",
    },
    {
        "group": "res_push_checkpoint_bank",
        "calls_per_pass": 12,
        "launches_per_call": 3,
        "total_launches": 34,
        "fusion_gap": "checkpoint concat + cached rms_norm + norm-stack concat every res_bs layers (first push skips concat)",
    },
)

# Regex patterns matching exact runtime emitters.
SPEC_PROF_RE = re.compile(
    r"\[K31-Spec-Prof\]\s+batches=(\d+)\s*\|\s*emitted/batch=([-\d.]+)\s*"
    r"\(acc=([-\d.]+)/([-\d.]+)\)\s*\|\s*gpu_phases=([-\d.]+)\s*ms\s*"
    r"\(tgt_plus_sched=([-\d.]+),\s*dft_inject=([-\d.]+),\s*dft_draft=([-\d.]+)\)"
)
PHASE_ADAPT_RE = re.compile(r"\[K31-PhaseAdapt\]\s+(.*)")

FABLE_TARGET_RE = re.compile(
    r"\[STRATA-FABLE-TARGET\]\s+rows=(\d+)\s+layers=(\d+)\s+span_ms=([-\d.]+)\s+"
    r"dense_shared_io_ms=([-\d.]+)\s+router_plan_ms=([-\d.]+)\s+"
    r"hot_moe_attributed_ms=([-\d.]+)\s+cold_compute_attributed_ms=([-\d.]+)\s+"
    r"copy_overlapped_ms=([-\d.]+)"
)
STRATA_WAITS_RE = re.compile(r"\[STRATA-WAITS\]\s+(.*)")

KDA_SUMMARY_RE = re.compile(r"\[K31-KDA-6PROJ-PROBE-SUMMARY\]\s+(.*)")
KDA_SITE_RE = re.compile(r"\[K31-KDA-6PROJ-PROBE-SITE\]\s+(.*)")
KDA_LAYER_RE = re.compile(r"\[K31-KDA-6PROJ-PROBE-LAYER\]\s+(.*)")

HOT_BENCH_HEADER_RE = re.compile(
    r"device=(.+?)\s+SMs=(\d+)\s+seed=(\S+)\s+experts=(\d+)\s+"
    r"logical_bytes=(\d+)\s+warmup=(\d+)\s+samples=(\d+)"
)
HOT_BENCH_ROW_RE = re.compile(
    r"^W=(\d+)\s+mode=(FP32|EXACT_SUM)\s+v([12])\s+"
    r"v2_error_mask=(0x[0-9a-fA-F]+|\d+)\s+pair_clamps=(\d+)\s+"
    r"median_us_pass=([-\d.]+)\s+p95_us_pass=([-\d.]+)\s+"
    r"median_ms_61=([-\d.]+)\s+p95_ms_61=([-\d.]+)\s+"
    r"effective_GB_s=([-\d.]+)"
)
HOT_BENCH_PAIR_RE = re.compile(
    r"^pair\s+W=(\d+)\s+mode=(FP32|EXACT_SUM)\s+"
    r"v2_vs_v1_max_abs=([-\deE.+]+)\s+v2_vs_v1_max_rel=([-\deE.+]+)\s+"
    r"v2_vs_v1_max_ulp=(\d+)\s+same_q8=(\d+)\s+fixed_mismatch=(\d+)"
)


def _finite_nonneg(val: Any) -> float | None:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or x < 0.0:
        return None
    return x


def _parse_kv_pairs(text: str) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            pairs[k] = v
    return pairs


def _make_budget_gap(
    target_tok_s: float,
    valid: bool,
    ms_per_committed_tok: float,
    committed_per_step: float,
) -> dict[str, Any]:
    budget_ms = 1000.0 / target_tok_s if target_tok_s > 0.0 and math.isfinite(target_tok_s) else 0.0
    if not valid or not math.isfinite(ms_per_committed_tok) or budget_ms <= 0.0:
        return {
            "target_tok_s": target_tok_s,
            "budget_ms_per_tok": budget_ms,
            "gap_ms_per_tok": 0.0,
            "gap_ms_per_step": 0.0,
            "meets_target": False,
        }
    gap_tok = ms_per_committed_tok - budget_ms
    gap_step = gap_tok * committed_per_step if math.isfinite(committed_per_step) else 0.0
    return {
        "target_tok_s": target_tok_s,
        "budget_ms_per_tok": budget_ms,
        "gap_ms_per_tok": gap_tok,
        "gap_ms_per_step": gap_step,
        "meets_target": ms_per_committed_tok <= budget_ms,
    }


def compute_budget_report(
    stages_us: dict[str, int | float] | list[int | float] | tuple[int | float, ...],
    steps: int,
    executed_rows: int,
    committed_tokens: int,
) -> dict[str, Any]:
    """Exact Python twin of k31_step_budget::compute_budget_report()."""
    if isinstance(stages_us, dict):
        stage_vals = [int(stages_us.get(name, 0)) for name in STAGES]
    else:
        if len(stages_us) != len(STAGES):
            raise ValueError(f"expected {len(STAGES)} stage values, got {len(stages_us)}")
        stage_vals = [int(v) for v in stages_us]

    if any(v < 0 for v in stage_vals) or steps < 0 or executed_rows < 0 or committed_tokens < 0:
        raise ValueError("stage durations and counts must be non-negative")

    total_us = sum(stage_vals)
    total_ms = float(total_us) * 1e-3

    # Deterministic dominant stage (tie-break by lowest index).
    best_idx = 0
    best_val = stage_vals[0]
    for idx in range(1, len(stage_vals)):
        if stage_vals[idx] > best_val:
            best_val = stage_vals[idx]
            best_idx = idx
    dominant_stage = STAGES[best_idx]

    ms_per_step = (total_ms / float(steps)) if steps > 0 else 0.0
    committed_per_step = (float(committed_tokens) / float(steps)) if steps > 0 else 0.0
    executed_per_step = (float(executed_rows) / float(steps)) if steps > 0 else 0.0
    stage_ms_per_step = [(float(v) * 1e-3 / float(steps)) if steps > 0 else 0.0 for v in stage_vals]

    ms_per_executed_row = (total_ms / float(executed_rows)) if executed_rows > 0 else 0.0
    commit_yield = (float(committed_tokens) / float(executed_rows)) if executed_rows > 0 else 0.0

    stage_share_pct = [(100.0 * float(v) / float(total_us)) if total_us > 0 else 0.0 for v in stage_vals]

    valid = committed_tokens > 0 and total_us > 0
    if valid:
        ms_per_committed_tok = total_ms / float(committed_tokens)
        tok_per_s = (float(committed_tokens) * 1e6) / float(total_us)
        stage_ms_per_committed_tok = [float(v) * 1e-3 / float(committed_tokens) for v in stage_vals]
        in_serving_band = 14.0 <= tok_per_s <= 25.0
        above_serving_band = tok_per_s > 25.0
    else:
        ms_per_committed_tok = 0.0
        tok_per_s = 0.0
        stage_ms_per_committed_tok = [0.0 for _ in STAGES]
        in_serving_band = False
        above_serving_band = False

    gap_14 = _make_budget_gap(14.0, valid, ms_per_committed_tok, committed_per_step)
    gap_20 = _make_budget_gap(20.0, valid, ms_per_committed_tok, committed_per_step)
    gap_25 = _make_budget_gap(25.0, valid, ms_per_committed_tok, committed_per_step)

    return {
        "valid": valid,
        "total_us": total_us,
        "total_ms": total_ms,
        "steps": int(steps),
        "executed_rows": int(executed_rows),
        "committed_tokens": int(committed_tokens),
        "ms_per_step": ms_per_step,
        "ms_per_executed_row": ms_per_executed_row,
        "ms_per_committed_tok": ms_per_committed_tok,
        "committed_per_step": committed_per_step,
        "executed_per_step": executed_per_step,
        "commit_yield": commit_yield,
        "tok_per_s": tok_per_s,
        "dominant_stage": dominant_stage,
        "in_serving_band": in_serving_band,
        "above_serving_band": above_serving_band,
        "stage_us": dict(zip(STAGES, stage_vals)),
        "stage_ms_per_step": dict(zip(STAGES, stage_ms_per_step)),
        "stage_ms_per_committed_tok": dict(zip(STAGES, stage_ms_per_committed_tok)),
        "stage_share_pct": dict(zip(STAGES, stage_share_pct)),
        "gaps": {
            "14": gap_14,
            "20": gap_20,
            "25": gap_25,
        },
    }


def parse_spec_prof_log(text: str) -> dict[str, Any]:
    """Parse LLAMA_SPEC_PROF=1 ([K31-Spec-Prof]) and optional [STRATA-FABLE-TARGET]/[STRATA-WAITS]."""
    windows: list[dict[str, Any]] = []
    phase_adapt_lines: list[str] = []
    stage_passes: list[dict[str, Any]] = []
    prev_batches = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m = SPEC_PROF_RE.search(line)
        if m:
            batches_total = int(m.group(1))
            emitted_per_batch = _finite_nonneg(m.group(2))
            acc_per_batch = _finite_nonneg(m.group(3))
            drafted_per_batch = _finite_nonneg(m.group(4))
            gpu_phases_ms = _finite_nonneg(m.group(5))
            tgt_plus_sched_ms = _finite_nonneg(m.group(6))
            dft_inject_ms = _finite_nonneg(m.group(7))
            dft_draft_ms = _finite_nonneg(m.group(8))
            if (
                batches_total <= 0
                or emitted_per_batch is None
                or acc_per_batch is None
                or drafted_per_batch is None
                or gpu_phases_ms is None
                or tgt_plus_sched_ms is None
                or dft_inject_ms is None
                or dft_draft_ms is None
            ):
                continue
            # Consecutive [K31-Spec-Prof] lines emit cumulative tot_batches (usually +25).
            if batches_total > prev_batches:
                win_batches = batches_total - prev_batches
            else:
                win_batches = batches_total
            prev_batches = batches_total
            windows.append(
                {
                    "batches_total": batches_total,
                    "win_batches": win_batches,
                    "emitted_per_batch": emitted_per_batch,
                    "acc_per_batch": acc_per_batch,
                    "drafted_per_batch": drafted_per_batch,
                    "executed_rows_per_batch": drafted_per_batch + 1.0,
                    "gpu_phases_ms": gpu_phases_ms,
                    "tgt_plus_sched_ms": tgt_plus_sched_ms,
                    "dft_inject_ms": dft_inject_ms,
                    "dft_draft_ms": dft_draft_ms,
                }
            )
            continue

        pm = PHASE_ADAPT_RE.search(line)
        if pm:
            phase_adapt_lines.append(pm.group(1))
            continue

        fm = FABLE_TARGET_RE.search(line)
        if fm:
            rows = int(fm.group(1))
            layers = int(fm.group(2))
            vals = [_finite_nonneg(fm.group(i)) for i in range(3, 9)]
            if rows > 0 and layers > 0 and all(v is not None for v in vals):
                stage_passes.append(
                    {
                        "rows": rows,
                        "layers": layers,
                        "span_ms": vals[0],
                        "dense_shared_io_ms": vals[1],
                        "router_plan_ms": vals[2],
                        "hot_moe_ms": vals[3],
                        "cold_compute_ms": vals[4],
                        "copy_overlapped_ms": vals[5],
                    }
                )
            continue

        wm = STRATA_WAITS_RE.search(line)
        if wm and stage_passes and "waits" not in stage_passes[-1]:
            kv = _parse_kv_pairs(wm.group(1))
            try:
                waits = {
                    "rows": int(kv["rows"]),
                    "layers": int(kv["layers"]),
                    "span_ms": float(kv["span_ms"]),
                    "host_outside_ms": float(kv["host_outside_ms"]),
                    "in_ready_ms": float(kv["in_ready_ms"]),
                    "out_consumed_ms": float(kv["out_consumed_ms"]),
                    "dense_tail_ms": float(kv["dense_tail_ms"]),
                    "cross_ms": float(kv["cross_ms"]),
                    "gpu_join_ms": float(kv["gpu_join_ms"]),
                    "cpu_join_ms": float(kv["cpu_join_ms"]),
                }
            except (KeyError, ValueError):
                waits = None
            if (
                waits is not None
                and waits["rows"] == stage_passes[-1]["rows"]
                and waits["layers"] == stage_passes[-1]["layers"]
                and abs(waits["span_ms"] - stage_passes[-1]["span_ms"]) <= 0.02
            ):
                stage_passes[-1]["waits"] = waits

    spec_summary: dict[str, Any] | None = None
    if windows:
        tot_w = sum(w["win_batches"] for w in windows)
        wmean = lambda key: sum(w[key] * w["win_batches"] for w in windows) / float(tot_w)
        emitted_avg = wmean("emitted_per_batch")
        acc_avg = wmean("acc_per_batch")
        drafted_avg = wmean("drafted_per_batch")
        exec_rows_avg = drafted_avg + 1.0
        tgt_ms = wmean("tgt_plus_sched_ms")
        inj_ms = wmean("dft_inject_ms")
        dft_ms = wmean("dft_draft_ms")
        step_ms = tgt_ms + inj_ms + dft_ms
        spec_summary = {
            "windows": len(windows),
            "total_batches": tot_w,
            "emitted_per_batch": emitted_avg,
            "acc_per_batch": acc_avg,
            "drafted_per_batch": drafted_avg,
            "executed_rows_per_batch": exec_rows_avg,
            "accept_rate": (acc_avg / drafted_avg) if drafted_avg > 0.0 else 0.0,
            "commit_yield": (emitted_avg / exec_rows_avg) if exec_rows_avg > 0.0 else 0.0,
            "tgt_plus_sched_ms": tgt_ms,
            "dft_inject_ms": inj_ms,
            "dft_draft_ms": dft_ms,
            "draft_total_ms": inj_ms + dft_ms,
            "step_ms": step_ms,
            "ms_per_committed_tok": (step_ms / emitted_avg) if emitted_avg > 0.0 else 0.0,
            "tok_per_s": (1000.0 * emitted_avg / step_ms) if (emitted_avg > 0.0 and step_ms > 0.0) else 0.0,
            "phase_adapt_count": len(phase_adapt_lines),
        }

    stage_summary: dict[str, Any] | None = None
    whole_passes = [p for p in stage_passes if p["layers"] == KIMI_ROUTED_LAYERS]
    if whole_passes:
        keys = (
            "span_ms",
            "dense_shared_io_ms",
            "router_plan_ms",
            "hot_moe_ms",
            "cold_compute_ms",
            "copy_overlapped_ms",
        )
        mean_ms = {k: statistics.fmean(p[k] for p in whole_passes) for k in keys}
        median_ms = {k: statistics.median(p[k] for p in whole_passes) for k in keys}
        mean_rows = statistics.fmean(p["rows"] for p in whole_passes)
        traced_waits = [p["waits"] for p in whole_passes if "waits" in p]
        waits_mean = None
        if traced_waits:
            wkeys = ("host_outside_ms", "in_ready_ms", "out_consumed_ms", "dense_tail_ms", "cross_ms", "gpu_join_ms", "cpu_join_ms")
            waits_mean = {k: statistics.fmean(w[k] for w in traced_waits) for k in wkeys}
        stage_summary = {
            "passes": len(whole_passes),
            "mean_rows": mean_rows,
            "mean_ms": mean_ms,
            "median_ms": median_ms,
            "waits_passes": len(traced_waits),
            "waits_mean_ms": waits_mean,
        }

    return {
        "spec_prof": spec_summary,
        "stage_trace": stage_summary,
        "windows": windows,
    }


def parse_kda_probe(text: str) -> dict[str, Any]:
    """Parse #140 KDA 6-proj probe output (either JSON or server log text)."""
    stripped = text.strip()
    summaries: list[dict[str, Any]] = []
    sites: list[dict[str, Any]] = []
    layers: list[dict[str, Any]] = []

    data = None
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            data = None

    if data is not None:
        if isinstance(data, list):
            layers = [dict(row) for row in data if isinstance(row, dict)]
        elif isinstance(data, dict):
            if "summary" in data and isinstance(data["summary"], dict):
                summaries.append(dict(data["summary"]))
            if "summaries" in data and isinstance(data["summaries"], list):
                summaries.extend(dict(r) for r in data["summaries"] if isinstance(r, dict))
            if "sites" in data and isinstance(data["sites"], list):
                sites.extend(dict(r) for r in data["sites"] if isinstance(r, dict))
            if "layers" in data and isinstance(data["layers"], list):
                layers.extend(dict(r) for r in data["layers"] if isinstance(r, dict))
            # Allow direct single-layer record JSON.
            if not layers and "mean_6site_gpu_us" in data:
                layers.append(dict(data))
    else:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            ms = KDA_SUMMARY_RE.search(line)
            if ms:
                kv = _parse_kv_pairs(ms.group(1))
                try:
                    summaries.append(
                        {
                            "rank": int(kv["rank"]),
                            "seen_passes": int(kv["seen_passes"]),
                            "sampled_passes": int(kv["sampled_passes"]),
                            "replayed_passes": int(kv["replayed_passes"]),
                            "graph_host_mean_us": float(kv["graph_host_mean_us"]),
                            "ref_bw_gbps": float(kv["ref_bw_gbps"]),
                        }
                    )
                except (KeyError, ValueError):
                    pass
                continue
            msi = KDA_SITE_RE.search(line)
            if msi:
                kv = _parse_kv_pairs(msi.group(1))
                try:
                    sites.append(
                        {
                            "rank": int(kv["rank"]),
                            "width": kv["width"],
                            "site": kv["site"],
                            "calls": int(kv["calls"]),
                            "replayed": int(kv["replayed"]),
                            "gpu_mean_us": float(kv["gpu_mean_us"]),
                            "gpu_min_us": float(kv["gpu_min_us"]),
                            "gpu_max_us": float(kv["gpu_max_us"]),
                            "host_mean_us": float(kv["host_mean_us"]),
                            "weight_bytes_per_call": int(kv["weight_bytes_per_call"]),
                            "achieved_gbps": float(kv["achieved_gbps"]),
                            "shape_mismatch": int(kv["shape_mismatch"]),
                        }
                    )
                except (KeyError, ValueError):
                    pass
                continue
            ml = KDA_LAYER_RE.search(line)
            if ml:
                kv = _parse_kv_pairs(ml.group(1))
                try:
                    layers.append(
                        {
                            "rank": int(kv["rank"]),
                            "width": kv["width"],
                            "complete_layers": int(kv["complete_layers"]),
                            "same_input_layers": int(kv["same_input_layers"]),
                            "mean_6site_gpu_us": float(kv["mean_6site_gpu_us"]),
                            "min_6site_gpu_us": float(kv["min_6site_gpu_us"]),
                            "max_6site_gpu_us": float(kv["max_6site_gpu_us"]),
                            "weight_bytes_per_layer": int(kv["weight_bytes_per_layer"]),
                            "achieved_gbps": float(kv["achieved_gbps"]),
                            "ref_one_pass_us": float(kv["ref_one_pass_us"]),
                            "headroom_us": float(kv["headroom_us"]),
                            "gate_us": float(kv.get("gate_us", KIMI_KDA_HEADROOM_GATE_US_PER_LAYER)),
                            "gate_verdict": kv.get("gate_verdict", ""),
                        }
                    )
                except (KeyError, ValueError):
                    pass

    by_width: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in layers:
        w = str(row.get("width", "other"))
        grouped.setdefault(w, []).append(row)

    for w, rows in sorted(grouped.items()):
        weights = [max(int(r.get("complete_layers", 1)), 1) for r in rows]
        wsum = float(sum(weights))
        mean_gpu_us = sum(float(r["mean_6site_gpu_us"]) * wt for r, wt in zip(rows, weights)) / wsum
        ref_us = sum(float(r["ref_one_pass_us"]) * wt for r, wt in zip(rows, weights)) / wsum
        headroom_us = max(0.0, mean_gpu_us - ref_us)
        achieved_gbps = sum(float(r.get("achieved_gbps", 0.0)) * wt for r, wt in zip(rows, weights)) / wsum
        total_69_ms = mean_gpu_us * KIMI_KDA_LAYERS / 1000.0
        ref_69_ms = ref_us * KIMI_KDA_LAYERS / 1000.0
        headroom_69_ms = headroom_us * KIMI_KDA_LAYERS / 1000.0
        clears_gate = headroom_us >= KIMI_KDA_HEADROOM_GATE_US_PER_LAYER
        by_width[w] = {
            "ranks_reported": sorted({int(r.get("rank", 0)) for r in rows}),
            "complete_layers_total": int(sum(int(r.get("complete_layers", 0)) for r in rows)),
            "same_input_layers_total": int(sum(int(r.get("same_input_layers", 0)) for r in rows)),
            "mean_6site_gpu_us": mean_gpu_us,
            "ref_one_pass_us": ref_us,
            "headroom_us_per_layer": headroom_us,
            "achieved_gbps": achieved_gbps,
            "kda_69_layer_total_ms": total_69_ms,
            "kda_69_layer_ref_ms": ref_69_ms,
            "kda_69_layer_headroom_ms": headroom_69_ms,
            "gate_us_per_layer": KIMI_KDA_HEADROOM_GATE_US_PER_LAYER,
            "clears_gate": clears_gate,
            "gate_verdict": "HEADROOM_ABOVE_GATE" if clears_gate else "BELOW_GATE",
        }

    # Overall weighted summary across all observed layer records.
    overall: dict[str, Any] | None = None
    if layers:
        weights = [max(int(r.get("complete_layers", 1)), 1) for r in layers]
        wsum = float(sum(weights))
        mean_gpu_us = sum(float(r["mean_6site_gpu_us"]) * wt for r, wt in zip(layers, weights)) / wsum
        ref_us = sum(float(r["ref_one_pass_us"]) * wt for r, wt in zip(layers, weights)) / wsum
        headroom_us = max(0.0, mean_gpu_us - ref_us)
        clears_gate = headroom_us >= KIMI_KDA_HEADROOM_GATE_US_PER_LAYER
        overall = {
            "mean_6site_gpu_us": mean_gpu_us,
            "ref_one_pass_us": ref_us,
            "headroom_us_per_layer": headroom_us,
            "kda_69_layer_total_ms": mean_gpu_us * KIMI_KDA_LAYERS / 1000.0,
            "kda_69_layer_ref_ms": ref_us * KIMI_KDA_LAYERS / 1000.0,
            "kda_69_layer_headroom_ms": headroom_us * KIMI_KDA_LAYERS / 1000.0,
            "clears_gate": clears_gate,
            "gate_verdict": "HEADROOM_ABOVE_GATE" if clears_gate else "BELOW_GATE",
        }

    return {
        "summaries": summaries,
        "sites": sites,
        "layers": layers,
        "by_width": by_width,
        "overall": overall,
    }


def parse_hot_iq2_bench(text: str) -> dict[str, Any]:
    """Parse #155 bench_hot_iq2_v2 stdout tables (paired v1 vs v2 timings & parity)."""
    header: dict[str, Any] | None = None
    rows: dict[tuple[int, str], dict[str, Any]] = {}
    pairs: dict[tuple[int, str], dict[str, Any]] = {}
    parity_failures: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        hm = HOT_BENCH_HEADER_RE.search(line)
        if hm:
            header = {
                "device": hm.group(1).strip(),
                "sms": int(hm.group(2)),
                "seed": hm.group(3),
                "experts": int(hm.group(4)),
                "logical_bytes": int(hm.group(5)),
                "warmup": int(hm.group(6)),
                "samples": int(hm.group(7)),
            }
            continue
        rm = HOT_BENCH_ROW_RE.match(line)
        if rm:
            w = int(rm.group(1))
            mode = rm.group(2)
            ver = f"v{rm.group(3)}"
            err_mask = int(rm.group(4), 0)
            clamps = int(rm.group(5))
            med_us = float(rm.group(6))
            p95_us = float(rm.group(7))
            med_61 = float(rm.group(8))
            p95_61 = float(rm.group(9))
            eff_gbps = float(rm.group(10))
            if err_mask != 0 or clamps != 0 or "INVALID" in line:
                parity_failures.append(f"W={w} mode={mode} {ver}: err_mask={err_mask} clamps={clamps}")
            rows.setdefault((w, mode), {})[ver] = {
                "v2_error_mask": err_mask,
                "pair_clamps": clamps,
                "median_us_pass": med_us,
                "p95_us_pass": p95_us,
                "median_ms_61": med_61,
                "p95_ms_61": p95_61,
                "effective_GB_s": eff_gbps,
            }
            continue
        pm = HOT_BENCH_PAIR_RE.match(line)
        if pm:
            w = int(pm.group(1))
            mode = pm.group(2)
            same_q8 = int(pm.group(6))
            fixed_mismatch = int(pm.group(7))
            if same_q8 != 1 or fixed_mismatch != 0:
                parity_failures.append(f"pair W={w} mode={mode}: same_q8={same_q8} fixed_mismatch={fixed_mismatch}")
            pairs[(w, mode)] = {
                "v2_vs_v1_max_abs": float(pm.group(3)),
                "v2_vs_v1_max_rel": float(pm.group(4)),
                "v2_vs_v1_max_ulp": int(pm.group(5)),
                "same_q8": same_q8 == 1,
                "fixed_mismatch": fixed_mismatch != 0,
            }

    comparisons: list[dict[str, Any]] = []
    for (w, mode), vers in sorted(rows.items()):
        if "v1" not in vers or "v2" not in vers:
            continue
        v1 = vers["v1"]
        v2 = vers["v2"]
        v1_us = v1["median_us_pass"]
        v2_us = v2["median_us_pass"]
        delta_us = v1_us - v2_us
        delta_ms_61 = v1["median_ms_61"] - v2["median_ms_61"]
        delta_ms_92 = delta_us * KIMI_ROUTED_LAYERS / 1000.0
        speedup = (v1_us / v2_us) if v2_us > 0.0 else 0.0
        pair_info = pairs.get((w, mode))
        comparisons.append(
            {
                "width": w,
                "mode": mode,
                "v1_median_us_pass": v1_us,
                "v2_median_us_pass": v2_us,
                "delta_us_pass": delta_us,
                "delta_ms_61": delta_ms_61,
                "delta_ms_92": delta_ms_92,
                "speedup": speedup,
                "v1_effective_GB_s": v1["effective_GB_s"],
                "v2_effective_GB_s": v2["effective_GB_s"],
                "pair": pair_info,
            }
        )

    return {
        "header": header,
        "comparisons": comparisons,
        "parity_ok": len(parity_failures) == 0 and len(comparisons) > 0,
        "parity_failures": parity_failures,
    }


def scan_kimi_model_source(src_path: Path) -> dict[str, Any]:
    """Optional read-only static verification of kimi-k31.cpp graph builder structure."""
    text = src_path.read_text(errors="replace")
    return {
        "path": str(src_path.name),
        "has_res_mix": "res_mix(" in text and "ggml_dsv4_hc_pre(" in text,
        "has_fast_res_norm": "LLAMA_KIMI_FAST_RES_NORM" in text,
        "has_kimi_k31_situ": "kimi_k31_situ(" in text,
        "has_build_kda_layer": "build_kda_layer(" in text,
        "has_build_dsa_layer": "build_dsa_layer(" in text,
        "has_build_latent_moe": "build_latent_moe(" in text,
        "has_shexp_early_expand": "ffn_gate_shexp" in text and "ggml_build_forward_expand(gf, sh_early)" in text,
        "build_lora_mm_callsites": len(re.findall(r"\bbuild_lora_mm\(", text)),
        "ggml_calls": len(re.findall(r"\bggml_[a-z0-9_]+\(", text)),
    }


def build_dense_trunk_inventory() -> dict[str, Any]:
    """Return verified 93-layer Kimi K3.1 Pro dense-trunk matrix + launch inventory."""
    total_matrix_ops = sum(f["matrix_ops"] for f in DENSE_MATRIX_FAMILIES)
    total_payload_b = sum(f["payload_B"] for f in DENSE_MATRIX_FAMILIES)
    total_one_pass_ms = sum(f["one_pass_ms"] for f in DENSE_MATRIX_FAMILIES)
    ex_shared_one_pass_ms = sum(f["one_pass_ms"] for f in DENSE_MATRIX_FAMILIES if f["family"] != "shared")
    total_non_matmul = sum(g["total_launches"] for g in DENSE_NON_MATMUL_LAUNCHES)
    return {
        "model": "Kimi-K3.1-Pro",
        "total_layers": KIMI_TOTAL_LAYERS,
        "dense_lead_layers": KIMI_DENSE_LEAD_LAYERS,
        "routed_layers": KIMI_ROUTED_LAYERS,
        "kda_layers": KIMI_KDA_LAYERS,
        "dsa_layers": KIMI_DSA_LAYERS,
        "total_dense_matrix_ops": total_matrix_ops,
        "total_dense_payload_B": total_payload_b,
        "total_dense_one_pass_ms": total_one_pass_ms,
        "ex_shared_one_pass_ms": ex_shared_one_pass_ms,
        "total_non_matmul_launches": total_non_matmul,
        "total_dense_launches_per_pass": total_matrix_ops + total_non_matmul,
        "matrix_families": [dict(f) for f in DENSE_MATRIX_FAMILIES],
        "non_matmul_groups": [dict(g) for g in DENSE_NON_MATMUL_LAUNCHES],
    }


def build_fusion_headroom_ledger(committed_per_step: float = 3.27) -> list[dict[str, Any]]:
    """Prioritized post-#150 / post-#155 dense-trunk fusion headroom ledger.

    All ms estimates are explicitly labeled analytical/synthetic (A) until silicon-probed.
    """
    cps = committed_per_step if (math.isfinite(committed_per_step) and committed_per_step > 0.0) else 3.27
    candidates = [
        {
            "rank": 1,
            "target_id": "res_mix_cross_layer_fused",
            "title": "Fused Kimi res_mix cross-layer residual attention (kimi-k31.cpp:314-355)",
            "provenance": "(A) analytical estimate from (B) source launch inventory",
            "layers_affected": 93,
            "calls_per_pass": 186,
            "launches_before": 2046,
            "launches_after": 186,
            "launches_saved": 1860,
            "weight_bytes_touched": 0,
            "one_pass_bw_floor_ms": 0.0,
            "critical_path": "100% strict critical path (dense_tail inside in_ready)",
            "quantization_risk": "none (pure FP32 algebraic identity)",
            "est_save_ms_per_pass_low": 3.72,
            "est_save_ms_per_pass_high": 7.44,
            "rationale": (
                "Largest single launch-count elimination in Kimi K3.1 (1,860 launches/pass = 5.4x #150). "
                "ggml_cuda_try_fuse_depth_mix only matches Inkling2 MUL_MAT pattern, leaving all 186 Kimi "
                "res_mix calls as 11 separate CUDA kernels each + 3x checkpoint-stack global reads."
            ),
        },
        {
            "rank": 2,
            "target_id": "shared_ffn_gate_up_situ_q6k",
            "title": "Fused Shared-FFN Q6_K gate_shexp + up_shexp + SiTU (kimi-k31.cpp:799-807)",
            "provenance": "(A) analytical estimate from (B) dense payload + launch inventory",
            "layers_affected": 92,
            "calls_per_pass": 92,
            "launches_before": 552,
            "launches_after": 92,
            "launches_saved": 460,
            "weight_bytes_touched": 6647316480,
            "one_pass_bw_floor_ms": 6.842683076923077,
            "critical_path": "conditional (aux CUDA stream overlap eligible; gate on measured join tail)",
            "quantization_risk": "low (shared Q8_1 pack + in-register FP32 SiTU epilogue)",
            "est_save_ms_per_pass_low": 1.20,
            "est_save_ms_per_pass_high": 3.50,
            "rationale": (
                "Largest remaining dense weight family post-#150 (9.971 GB total shared; 6.647 GB gate+up "
                "sharing ffn_norm input). Collapses 184 Q6_K matmuls + 368 unfused SiTU launches to 92 "
                "kernels; verify non-overlapped join tail before shipping."
            ),
        },
        {
            "rank": 3,
            "target_id": "latent_routed_down_router_fused",
            "title": "Fused pre-MoE ffn_routed_down (Q6_K) + router (F32) & post-MoE routed_norm+up",
            "provenance": "(A) analytical estimate from (B) dense payload + launch inventory",
            "layers_affected": 92,
            "calls_per_pass": 92,
            "launches_before": 368,
            "launches_after": 184,
            "launches_saved": 184,
            "weight_bytes_touched": 5502500864,
            "one_pass_bw_floor_ms": 5.664220991452991,
            "critical_path": "100% strict critical path (brackets Strata MoE every routed layer)",
            "quantization_risk": "low (keep F32 router logits bit-close; fuse Q8_1 pack with norm)",
            "est_save_ms_per_pass_low": 0.90,
            "est_save_ms_per_pass_high": 2.40,
            "rationale": (
                "Unlike shared FFN, latent down (1.939 GB), router (1.625 GB), and latent norm+up (1.939 GB) "
                "cannot overlap Strata MoE; fusing ffn_norm->Q8_1 with routed_down and routed_norm->Q8_1 with "
                "routed_up trims critical-path latency directly."
            ),
        },
        {
            "rank": 4,
            "target_id": "kda_decay_gate_and_tail_fused",
            "title": "Fused KDA decay gate (5 ops -> 1) + post-scan o_norm/sigmoid epilogue",
            "provenance": "(A) analytical estimate from (B) source launch inventory",
            "layers_affected": 69,
            "calls_per_pass": 69,
            "launches_before": 690,
            "launches_after": 138,
            "launches_saved": 552,
            "weight_bytes_touched": 5060100096,
            "one_pass_bw_floor_ms": 5.204620659340659,
            "critical_path": "100% strict critical path across 69 KDA layers",
            "quantization_risk": "none for elementwise decay/gate fusion",
            "est_save_ms_per_pass_low": 1.10,
            "est_save_ms_per_pass_high": 2.30,
            "rationale": (
                "Post-#150 KDA still launches 5 separate elementwise kernels for decay gate g1 "
                "(add+mul+scale+sigmoid+scale) plus separate L2 norms, conts, and o_norm*sigmoid(g2)."
            ),
        },
        {
            "rank": 5,
            "target_id": "kimi_situ_2input_fused",
            "title": "Extend ggml_cuda_try_fuse_situ for Kimi 2-tensor gate/up (no GGML_OP_VIEW)",
            "provenance": "(A) analytical estimate from (B) fusion.cu:1427 audit",
            "layers_affected": 93,
            "calls_per_pass": 93,
            "launches_before": 372,
            "launches_after": 93,
            "launches_saved": 279,
            "weight_bytes_touched": 0,
            "one_pass_bw_floor_ms": 0.0,
            "critical_path": "lead layer + shared branch (quick standalone win)",
            "quantization_risk": "none (reuses existing ggml_cuda_op_situ kernel)",
            "est_save_ms_per_pass_low": 0.55,
            "est_save_ms_per_pass_high": 1.20,
            "rationale": (
                "Smallest-patch fusion: ggml_cuda_op_situ already exists in fusion.cu, only pattern matching "
                "requires a GGML_OP_VIEW node at slot 5 that Kimi does not emit."
            ),
        },
        {
            "rank": 6,
            "target_id": "dsa_q_kv_gate_fused",
            "title": "Fused DSA shared-input group (wq_a + wkv_a_mqa + wqkv_gate + idx_k + idx_proj)",
            "provenance": "(A) analytical estimate from (B) dense payload inventory",
            "layers_affected": 24,
            "calls_per_pass": 24,
            "launches_before": 120,
            "launches_after": 24,
            "launches_saved": 96,
            "weight_bytes_touched": 2292166656,
            "one_pass_bw_floor_ms": 2.361215,
            "critical_path": "100% strict critical path across 24 DSA layers",
            "quantization_risk": "low (mixed Q6_K/BF16/F32 weight formats complicate single grid)",
            "est_save_ms_per_pass_low": 0.30,
            "est_save_ms_per_pass_high": 0.90,
            "rationale": "Only 24 layers (vs 69 KDA / 92 routed), so lower total ROI than items 1-5.",
        },
    ]
    for item in candidates:
        item["est_save_ms_per_committed_tok_low"] = item["est_save_ms_per_pass_low"] / cps
        item["est_save_ms_per_committed_tok_high"] = item["est_save_ms_per_pass_high"] / cps
    return candidates


def synthesize_step_budget(
    spec_data: dict[str, Any] | None = None,
    stage_data: dict[str, Any] | None = None,
    kda_data: dict[str, Any] | None = None,
    hot_data: dict[str, Any] | None = None,
    hot_width: int = 4,
    hot_mode: str = "FP32",
    shared_ffn_share_of_dense: float = 0.0,
) -> dict[str, Any]:
    """Combine parsed logs into a unified 7-stage step-budget report + counterfactual headroom."""
    spec = (spec_data or {}).get("spec_prof")
    stage = (stage_data or {}).get("stage_trace") or (spec_data or {}).get("stage_trace")

    if not spec and not stage:
        empty = compute_budget_report([0] * len(STAGES), 0, 0, 0)
        return {
            "budget": empty,
            "counterfactual_post_150_155": None,
            "kda_probe": kda_data,
            "hot_bench": hot_data,
            "dense_inventory": build_dense_trunk_inventory(),
            "fusion_ledger": build_fusion_headroom_ledger(),
        }

    # Determine steps, executed_rows, committed_tokens and per-step stage milliseconds.
    if spec:
        steps = max(int(spec["total_batches"]), 1)
        committed_per_step = float(spec["emitted_per_batch"])
        executed_per_step = float(spec["executed_rows_per_batch"])
        draft_ms = float(spec["draft_total_ms"])
        tgt_plus_sched_ms = float(spec["tgt_plus_sched_ms"])
    else:
        assert stage is not None
        steps = max(int(stage["passes"]), 1)
        executed_per_step = float(stage["mean_rows"])
        committed_per_step = max(1.0, executed_per_step * 0.6)
        draft_ms = 0.0
        tgt_plus_sched_ms = float(stage["mean_ms"]["span_ms"])

    if stage:
        sm = stage["mean_ms"]
        dense_total_ms = max(0.0, float(sm["dense_shared_io_ms"]))
        hot_ms = max(0.0, float(sm["hot_moe_ms"]))
        cold_ms = max(0.0, float(sm["cold_compute_ms"]))
        router_ms = max(0.0, float(sm["router_plan_ms"]))
        waits = stage.get("waits_mean_ms")
        if waits:
            collectives_ms = max(0.0, float(waits["cross_ms"]))
            dense_ex_coll = max(0.0, dense_total_ms - collectives_ms)
        else:
            collectives_ms = 0.0
            dense_ex_coll = dense_total_ms
        sh_frac = min(max(shared_ffn_share_of_dense, 0.0), 1.0)
        shared_ms = dense_ex_coll * sh_frac
        dense_attn_kda_ms = max(0.0, dense_ex_coll - shared_ms)
        span_ms = float(sm["span_ms"])
        tail_sync_ms = max(0.0, tgt_plus_sched_ms - span_ms) + router_ms
    else:
        # Without a stage trace, attribute tgt_plus_sched conservatively to dense_attn_kda_us
        # and flag decomposition as coarse.
        dense_attn_kda_ms = max(0.0, tgt_plus_sched_ms)
        shared_ms = 0.0
        hot_ms = 0.0
        cold_ms = 0.0
        collectives_ms = 0.0
        tail_sync_ms = 0.0

    # Convert to integer microseconds scaled by steps so C++/Python counters match exactly.
    stage_us = {
        "dense_attn_kda_us": int(round(dense_attn_kda_ms * 1000.0 * steps)),
        "shared_ffn_us": int(round(shared_ms * 1000.0 * steps)),
        "hot_moe_us": int(round(hot_ms * 1000.0 * steps)),
        "cold_moe_us": int(round(cold_ms * 1000.0 * steps)),
        "collectives_us": int(round(collectives_ms * 1000.0 * steps)),
        "draft_us": int(round(draft_ms * 1000.0 * steps)),
        "tail_sync_us": int(round(tail_sync_ms * 1000.0 * steps)),
    }
    exec_rows_total = max(1, int(round(executed_per_step * steps)))
    comm_toks_total = min(exec_rows_total, max(1, int(round(committed_per_step * steps))))

    budget = compute_budget_report(stage_us, steps, exec_rows_total, comm_toks_total)

    # Counterfactual post-#150 (KDA 6-proj headroom) & post-#155 (hot IQ2 v2 delta).
    kda_save_ms_step = 0.0
    if kda_data and kda_data.get("overall"):
        kda_save_ms_step = max(0.0, float(kda_data["overall"]["kda_69_layer_headroom_ms"]))

    hot_save_ms_step = 0.0
    hot_selected = None
    if hot_data and hot_data.get("comparisons"):
        for cmp in hot_data["comparisons"]:
            if cmp["width"] == hot_width and cmp["mode"] == hot_mode:
                hot_selected = cmp
                break
        if hot_selected is None:
            hot_selected = hot_data["comparisons"][0]
        if hot_data.get("parity_ok", False):
            hot_save_ms_step = max(0.0, float(hot_selected["delta_ms_92"]))

    cf_stage_us = dict(stage_us)
    cf_stage_us["dense_attn_kda_us"] = max(0, cf_stage_us["dense_attn_kda_us"] - int(round(kda_save_ms_step * 1000.0 * steps)))
    cf_stage_us["hot_moe_us"] = max(0, cf_stage_us["hot_moe_us"] - int(round(hot_save_ms_step * 1000.0 * steps)))
    cf_budget = compute_budget_report(cf_stage_us, steps, exec_rows_total, comm_toks_total)

    return {
        "decomposition_granularity": "stage_trace_plus_spec_prof" if (spec and stage) else ("spec_prof_only" if spec else "stage_trace_only"),
        "budget": budget,
        "counterfactual_post_150_155": {
            "label": "(A) fixed-work counterfactual assuming 100% of #140 KDA headroom and #155 hot IQ2 v2 delta",
            "kda_150_headroom_ms_per_step": kda_save_ms_step,
            "hot_155_delta_ms_per_step": hot_save_ms_step,
            "hot_155_selected_row": hot_selected,
            "projected_budget": cf_budget,
        },
        "kda_probe": kda_data,
        "hot_bench": hot_data,
        "dense_inventory": build_dense_trunk_inventory(),
        "fusion_ledger": build_fusion_headroom_ledger(budget["committed_per_step"] or 3.27),
    }


def format_report(result: dict[str, Any]) -> str:
    """Format a concise ASCII Markdown report."""
    lines: list[str] = []
    b = result["budget"]
    inv = result["dense_inventory"]
    ledger = result["fusion_ledger"]

    lines.append("# Kimi K3.1 Pro Step-Budget & Post-#150/#155 Dense-Trunk Fusion Analysis")
    lines.append("")
    if b["valid"]:
        lines.append("## 1. Measured Step-Budget Decomposition")
        lines.append("")
        lines.append(
            f"- Steps: `{b['steps']}` | Executed rows: `{b['executed_rows']}` "
            f"(`{b['executed_per_step']:.2f}`/step) | Committed tokens: `{b['committed_tokens']}` "
            f"(`{b['committed_per_step']:.2f}`/step, yield `{100.0 * b['commit_yield']:.1f}%`)"
        )
        lines.append(
            f"- Step latency: `{b['ms_per_step']:.2f} ms/step` | "
            f"Per committed token: `{b['ms_per_committed_tok']:.2f} ms/tok` (`{b['tok_per_s']:.2f} tok/s`) | "
            f"Dominant stage: `{b['dominant_stage']}`"
        )
        lines.append("")
        lines.append("| Stage | ms/step | ms/committed tok | Share |")
        lines.append("|---|---:|---:|---:|")
        for s in STAGES:
            lines.append(
                f"| `{s}` | {b['stage_ms_per_step'][s]:.3f} | "
                f"{b['stage_ms_per_committed_tok'][s]:.3f} | {b['stage_share_pct'][s]:.1f}% |"
            )
        lines.append("")
        lines.append("## 2. Serving-Objective Budget Gaps (`docs/serving-objective.md`)")
        lines.append("")
        lines.append("| Target Rate | Budget (ms/tok) | Gap (ms/tok) | Gap (ms/step) | Meets Target |")
        lines.append("|---:|---:|---:|---:|---|")
        for key in ("14", "20", "25"):
            g = b["gaps"][key]
            lines.append(
                f"| {g['target_tok_s']:.0f} tok/s | {g['budget_ms_per_tok']:.2f} | "
                f"{g['gap_ms_per_tok']:+.2f} | {g['gap_ms_per_step']:+.2f} | "
                f"{'YES' if g['meets_target'] else 'NO'} |"
            )
        lines.append("")

        cf = result.get("counterfactual_post_150_155")
        if cf and (cf["kda_150_headroom_ms_per_step"] > 0.0 or cf["hot_155_delta_ms_per_step"] > 0.0):
            pb = cf["projected_budget"]
            lines.append("## 3. Counterfactual Post-#150 / Post-#155 Remaining Gap")
            lines.append("")
            lines.append(f"- Provenance: {cf['label']}")
            lines.append(
                f"- #140/#150 KDA 6-proj headroom applied: `{cf['kda_150_headroom_ms_per_step']:.2f} ms/step` | "
                f"#155 hot IQ2 v2 delta applied: `{cf['hot_155_delta_ms_per_step']:.2f} ms/step`"
            )
            lines.append(
                f"- Projected rate: `{pb['tok_per_s']:.2f} tok/s` (`{pb['ms_per_committed_tok']:.2f} ms/tok`) | "
                f"Remaining gap to 20 tok/s: `{pb['gaps']['20']['gap_ms_per_tok']:+.2f} ms/tok` "
                f"(`{pb['gaps']['20']['gap_ms_per_step']:+.2f} ms/step`) | "
                f"Remaining gap to 25 tok/s: `{pb['gaps']['25']['gap_ms_per_tok']:+.2f} ms/tok` "
                f"(`{pb['gaps']['25']['gap_ms_per_step']:+.2f} ms/step`)"
            )
            lines.append("")

    lines.append("## 4. 93-Layer Dense-Trunk Op-Launch Inventory")
    lines.append("")
    lines.append(
        f"- Total dense matrix ops: `{inv['total_dense_matrix_ops']}` "
        f"(`{inv['total_dense_payload_B'] / 1e9:.3f} GB`, `{inv['total_dense_one_pass_ms']:.3f} ms` 4-card one-pass BW floor; "
        f"`{inv['ex_shared_one_pass_ms']:.3f} ms` excluding shared FFN)"
    )
    lines.append(
        f"- Total non-matmul CUDA launches (decode `n_tokens<=16`): `{inv['total_non_matmul_launches']}` "
        f"(combined dense trunk: `{inv['total_dense_launches_per_pass']}` launches/pass)"
    )
    lines.append("")
    lines.append("## 5. Prioritized Post-#150 / Post-#155 Dense-Trunk Fusion Headroom Ledger")
    lines.append("")
    lines.append("| Rank | Target | Launches Saved | Weight GB | BW Floor (ms) | Est. Save (ms/pass) | Est. Save (ms/tok) | Critical Path |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---|")
    for item in ledger:
        lines.append(
            f"| {item['rank']} | `{item['target_id']}` | {item['launches_saved']} | "
            f"{item['weight_bytes_touched'] / 1e9:.3f} | {item['one_pass_bw_floor_ms']:.2f} | "
            f"{item['est_save_ms_per_pass_low']:.2f}-{item['est_save_ms_per_pass_high']:.2f} | "
            f"{item['est_save_ms_per_committed_tok_low']:.2f}-{item['est_save_ms_per_committed_tok_high']:.2f} | "
            f"{item['critical_path']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kimi K3.1 Pro step-budget analyzer and post-#150/#155 dense-trunk fusion ledger."
    )
    parser.add_argument("--spec-prof", type=Path, help="Path to LLAMA_SPEC_PROF=1 server log")
    parser.add_argument("--stage-trace", type=Path, help="Optional separate [STRATA-FABLE-TARGET]/[STRATA-WAITS] log")
    parser.add_argument("--kda-probe", type=Path, help="Path to #140 KDA 6-proj probe log or JSON")
    parser.add_argument("--hot-bench", type=Path, help="Path to #155 bench_hot_iq2_v2 stdout table")
    parser.add_argument("--hot-width", type=int, default=4, help="Width W to select from hot-bench (default: 4)")
    parser.add_argument("--hot-mode", choices=("FP32", "EXACT_SUM"), default="FP32", help="Hot-bench mode (default: FP32)")
    parser.add_argument(
        "--shared-ffn-share",
        type=float,
        default=0.0,
        help="Fraction [0..1] of dense_shared_io attributed to non-overlapped shared_ffn_us (default: 0.0)",
    )
    parser.add_argument("--k31-model-src", type=Path, help="Optional read-only path to kimi-k31.cpp for static source verification")
    parser.add_argument("--inventory-only", action="store_true", help="Emit the 93-layer dense inventory and fusion ledger without logs")
    parser.add_argument("--json", type=Path, dest="json_out", help="Optional path to write full JSON output")
    args = parser.parse_args(argv)

    if not args.inventory_only and not any((args.spec_prof, args.stage_trace, args.kda_probe, args.hot_bench)):
        print("ERROR: provide at least one of --spec-prof, --stage-trace, --kda-probe, --hot-bench, or --inventory-only", file=sys.stderr)
        return 2

    spec_data = None
    stage_data = None
    kda_data = None
    hot_data = None

    for label, path in (
        ("--spec-prof", args.spec_prof),
        ("--stage-trace", args.stage_trace),
        ("--kda-probe", args.kda_probe),
        ("--hot-bench", args.hot_bench),
        ("--k31-model-src", args.k31_model_src),
    ):
        if path is not None and not path.is_file():
            print(f"ERROR: {label} file not found: {path}", file=sys.stderr)
            return 2

    if args.spec_prof:
        spec_data = parse_spec_prof_log(args.spec_prof.read_text(errors="replace"))
    if args.stage_trace:
        stage_data = parse_spec_prof_log(args.stage_trace.read_text(errors="replace"))
    if args.kda_probe:
        kda_data = parse_kda_probe(args.kda_probe.read_text(errors="replace"))
    if args.hot_bench:
        hot_data = parse_hot_iq2_bench(args.hot_bench.read_text(errors="replace"))

    result = synthesize_step_budget(
        spec_data=spec_data,
        stage_data=stage_data,
        kda_data=kda_data,
        hot_data=hot_data,
        hot_width=args.hot_width,
        hot_mode=args.hot_mode,
        shared_ffn_share_of_dense=args.shared_ffn_share,
    )
    if args.k31_model_src:
        result["source_scan"] = scan_kimi_model_source(args.k31_model_src)

    sys.stdout.write(format_report(result))
    if args.json_out:
        args.json_out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
