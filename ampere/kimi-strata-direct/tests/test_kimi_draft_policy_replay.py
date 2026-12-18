"""Offline CPU-only unit tests for kimi-strata-direct/scripts/kimi-draft-policy-replay.py."""

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "kimi-strata-direct" / "scripts" / "kimi-draft-policy-replay.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("kimi_draft_policy_replay", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kimi_draft_policy_replay"] = mod
    spec.loader.exec_module(mod)
    return mod


RP = _load_module()


class StrictEnvParsingTests(unittest.TestCase):
    def test_default_off_and_disabled(self):
        cfg = RP.parse_causal_iv_env(lambda _k: None)
        self.assertFalse(cfg.enabled)
        self.assertTrue(cfg.valid)
        self.assertIsNone(cfg.error_var)

        env = {"K31_DSPARK_CAUSAL_IV": "0", "K31_DSPARK_CAUSAL_IV_SEED": "ignored-when-off"}
        cfg = RP.parse_causal_iv_env(env.get)
        self.assertFalse(cfg.enabled)
        self.assertTrue(cfg.valid)

    def test_malformed_bool_fails_closed(self):
        bad_vals = ["", " ", " 1", "1 ", "\t1", "1\n", "+1", "-1", "01", "00", "0x1", "2", "true"]
        for bad in bad_vals:
            cfg = RP.parse_causal_iv_env({"K31_DSPARK_CAUSAL_IV": bad}.get)
            self.assertFalse(cfg.enabled, bad)
            self.assertFalse(cfg.valid, bad)
            self.assertEqual(cfg.error_var, "K31_DSPARK_CAUSAL_IV", bad)

    def test_valid_and_boundary_knobs(self):
        env = {
            "K31_DSPARK_CAUSAL_IV": "1",
            "K31_DSPARK_CAUSAL_IV_PROBE_EVERY": "16",
            "K31_DSPARK_CAUSAL_IV_SEED": "18446744073709551615",
            "K31_DSPARK_CAUSAL_IV_MIN_PROBES": "32",
            "K31_DSPARK_CAUSAL_IV_RHO_MILLI": "12500",
            "K31_DSPARK_CAUSAL_IV_TRACE": "1",
        }
        cfg = RP.parse_causal_iv_env(env.get)
        self.assertTrue(cfg.enabled and cfg.valid and cfg.trace)
        self.assertEqual(cfg.probe_every, 16)
        self.assertEqual(cfg.seed, (1 << 64) - 1)
        self.assertEqual(cfg.min_probes, 32)
        self.assertAlmostEqual(cfg.rho_fallback, 12.5, places=12)

    def test_malformed_knobs_fail_closed(self):
        bad_knobs = [
            ("K31_DSPARK_CAUSAL_IV_PROBE_EVERY", "08"),
            ("K31_DSPARK_CAUSAL_IV_PROBE_EVERY", "1025"),
            ("K31_DSPARK_CAUSAL_IV_PROBE_EVERY", "-1"),
            ("K31_DSPARK_CAUSAL_IV_SEED", "0"),
            ("K31_DSPARK_CAUSAL_IV_SEED", "0x1234"),
            ("K31_DSPARK_CAUSAL_IV_SEED", "18446744073709551616"),
            ("K31_DSPARK_CAUSAL_IV_MIN_PROBES", "3"),
            ("K31_DSPARK_CAUSAL_IV_MIN_PROBES", " 24"),
            ("K31_DSPARK_CAUSAL_IV_RHO_MILLI", "1999"),
            ("K31_DSPARK_CAUSAL_IV_RHO_MILLI", "64001"),
            ("K31_DSPARK_CAUSAL_IV_RHO_MILLI", "10.0"),
            ("K31_DSPARK_CAUSAL_IV_TRACE", "yes"),
        ]
        for key, val in bad_knobs:
            env = {"K31_DSPARK_CAUSAL_IV": "1", key: val}
            cfg = RP.parse_causal_iv_env(env.get)
            self.assertFalse(cfg.enabled, (key, val))
            self.assertFalse(cfg.valid, (key, val))
            self.assertEqual(cfg.error_var, key)


class GlobalArgmaxAndGovernorTests(unittest.TestCase):
    def test_bucket_trap_and_concave_even_trap(self):
        # Exact #127 bucket trap from causal-iv-governor-fixture.cpp
        ct = RP.CostTable([110.0, 145.0, 145.0, 185.0, 185.0, 220.0, 220.0])
        surv = [0.85, 0.72, 0.62, 0.54, 0.46, 0.38]
        self.assertEqual(RP.choose_k_greedy_one_step(ct, surv, 6, 0, step_k=1), 2)
        self.assertEqual(RP.choose_k_global_argmax(ct, surv, 6, 0, step_k=2), 6)

        # Concave even-bucket trap where even-step greedy stops at k=0 while global picks k=6
        ct2 = RP.CostTable([100.0, 300.0, 300.0, 320.0, 320.0, 335.0, 335.0])
        surv2 = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70]
        self.assertEqual(RP.choose_k_greedy_one_step(ct2, surv2, 6, 0, step_k=2), 0)
        self.assertEqual(RP.choose_k_global_argmax(ct2, surv2, 6, 0, step_k=2), 6)

        gov = RP.CausalIvGovernor()
        gov.probe_every = 0
        conf = [0.95, 0.9473684, 0.9444444, 0.9411765, 0.9375, 0.9333333]
        self.assertEqual(gov.select_even_k(conf, 6, 0, custom_costs=ct2), 6)

    def test_exact_tie_keeps_smaller_k(self):
        # k=0: 1.0/100 = 0.01; k=2: 2.0/200 = 0.01 -> exact tie keeps k=0
        ct = RP.CostTable([100.0, 200.0, 200.0])
        self.assertEqual(RP.choose_k_global_argmax(ct, [0.6, 0.4], 2, 0, step_k=2), 0)

    def test_invalid_inputs_return_minus_one(self):
        bad_ct = RP.CostTable([100.0, 90.0, 120.0])  # non-monotonic
        self.assertFalse(bad_ct.is_valid())
        self.assertEqual(RP.choose_k_global_argmax(bad_ct, [0.8, 0.6], 2, 0, step_k=2), -1)

        good_ct = RP.CostTable([100.0, 120.0, 140.0])
        self.assertEqual(RP.choose_k_global_argmax(good_ct, [0.5, 0.8], 2, 0, step_k=2), -1)  # increasing surv
        self.assertEqual(RP.choose_k_global_argmax(good_ct, [float("nan"), 0.5], 2, 0, step_k=2), -1)

        gov = RP.CausalIvGovernor()
        self.assertEqual(gov.select_even_k([float("nan")] * 6, 6, 0), -1)
        self.assertEqual(gov.n_drafts, 0)  # state not mutated on error

    def test_probe_override_invalidation_and_calibrator_halving(self):
        gov = RP.CausalIvGovernor()
        gov.probe_every = 1
        gov.tick(1_000_000)
        k = gov.select_even_k([0.8] * 6, 6, 0)
        self.assertTrue(gov.last_was_probe)
        # Downstream overrides kept length -> probe must be invalidated
        override_k = 0 if k != 0 else 2
        gov.commit_draft(override_k)
        self.assertFalse(gov.last_was_probe)
        gov.tick(1_150_000)
        self.assertEqual(gov.estimator.n0, 0.0)
        self.assertEqual(gov.estimator.n1, 0.0)

        cal = RP.SurvivalCalibrator()
        cal.seen[0] = 4096.0
        cal.hit[0] = 2048.0
        cal.observe([0.01], 1)
        self.assertEqual(cal.seen[0], 2049.0)
        self.assertEqual(cal.hit[0], 1025.0)

    def test_causal_iv_zero_bias_under_simpsons_paradox(self):
        res = RP.verify_causal_iv_zero_bias()
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["naive_ols_flipped_negative"])
        self.assertLess(res["iv_slope_abs_err_ms"], 1.5)


class PromptLookupParityTests(unittest.TestCase):
    def test_exact_draft_governor_fixture_vectors(self):
        """Reproduce every PromptLookup assertion in kimi-strata-direct/tests/draft-governor-fixture.cpp."""
        is_text = lambda tok: tok > 0 and tok != 99
        lookup = RP.PromptLookup()
        p = [4, 1, 2, 3, 10, 11, 12, 13, 14, 15, 99, 5, 1, 2, 3, 20, 21, 99]
        lookup.prepare(p, is_text)
        p[4] = 777  # caller mutation must not affect internal copy
        self.assertEqual(lookup.propose([4, 1, 2], 3, 7, 2, is_text), [10, 11, 12, 13, 14, 15])
        self.assertEqual(lookup.propose([4, 1, 2], 3, 5, 2, is_text), [10, 11, 12, 13])
        self.assertEqual(lookup.propose([5, 1, 2], 3, 6, 2, is_text), [20, 21])
        self.assertEqual(lookup.propose([5, 1, 2], 3, 6, 3, is_text), [10, 11, 12, 13, 14, 15])
        self.assertEqual(lookup.propose([1, 2], 99, 6, 2, is_text), [])
        self.assertEqual(lookup.propose([1], 3, 6, 2, is_text), [])
        self.assertEqual(lookup.propose([4, 1, 2], 3, 1, 2, is_text), [])

        lookup.prepare([4, 1, 2, 3, 11, 99, 12], is_text)
        self.assertEqual(lookup.propose([4, 1, 2], 3, 6, 2, is_text), [])

        lookup.prepare([5, 1, 2, 3, 20, 21], is_text)
        self.assertEqual(lookup.propose([5, 1, 2], 3, 6, 2, is_text), [20, 21])


class LogParserAndReplayTests(unittest.TestCase):
    SAMPLE_SERVER_LOG = "\n".join([
        "<|open|>think<|sep|>",
        "[STRATA-FABLE-TARGET] rows=1 layers=92 span_ms=97.800 dense_shared_io_ms=56.700 router_plan_ms=4.100 hot_moe_attributed_ms=26.000 cold_compute_attributed_ms=11.000 copy_overlapped_ms=8.000 prior_min=0.000 prior_max=0.000",
        "[STRATA-FABLE-TARGET] rows=3 layers=92 span_ms=127.400 dense_shared_io_ms=60.900 router_plan_ms=5.200 hot_moe_attributed_ms=42.100 cold_compute_attributed_ms=19.200 copy_overlapped_ms=14.000 prior_min=0.000 prior_max=0.000",
        "[K31-Spec-Prof] batches=25 | emitted/batch=2.12 (acc=1.12/2.00) | gpu_phases=141.90 ms (tgt_plus_sched=127.40, dft_inject=1.50, dft_draft=13.00) | p0=17/25 p1=11/25 p2=0/0 p3=0/0 p4=0/0 p5=0/0 p6=0/0",
        "[K31-PhaseAdapt] think_k={0:1,2:20,4:3,6:1} step_ms={133.0,152.0,171.0} surv0..2={0.68,0.46,0.31} | ans_k={0:0,2:2,4:8,6:15} step_ms={133.0,152.0,171.0} surv0..2={0.84,0.71,0.60}",
        "[K31-CAUSAL-IV] kept=2 rho=6.6081 fitted=1 est_c_ms=14.800 observations=25 probe=1 z=0 draft_ms=13.000 previous_step_ms=127.400",
        "<|open|>tools<|sep|>",
        "[STRATA-FABLE-TARGET] rows=7 layers=92 span_ms=186.600 dense_shared_io_ms=69.300 router_plan_ms=7.500 hot_moe_attributed_ms=74.800 cold_compute_attributed_ms=35.000 copy_overlapped_ms=26.000 prior_min=0.000 prior_max=0.000",
        "[K31-Spec-Prof] batches=50 | emitted/batch=5.20 (acc=4.20/6.00) | gpu_phases=200.60 ms (tgt_plus_sched=186.60, dft_inject=1.00, dft_draft=13.00) | p0=23/25 p1=21/25 p2=19/25 p3=17/25 p4=14/25 p5=11/25 p6=0/0",
        "[K31-PromptLookup] regime=tool_call hit=1 width=6 accepted=6",
        "<|open|>response<|sep|>",
        "[STRATA-FABLE-TARGET] rows=5 layers=92 span_ms=157.000 dense_shared_io_ms=65.100 router_plan_ms=6.400 hot_moe_attributed_ms=58.500 cold_compute_attributed_ms=27.000 copy_overlapped_ms=20.000 prior_min=0.000 prior_max=0.000",
        "[K31-Spec-Prof] batches=75 | emitted/batch=3.64 (acc=2.64/4.00) | gpu_phases=171.00 ms (tgt_plus_sched=157.00, dft_inject=1.00, dft_draft=13.00) | p0=21/25 p1=18/25 p2=15/25 p3=12/25 p4=0/0 p5=0/0 p6=0/0",
        "[K31-Dcut] slot=0 phase=think probes_k2=12 probes_k4=4 probe_accepts=18 probe_elapsed_us=2100000",
    ])

    def test_parse_server_log_and_fit_exact_curve(self):
        summary = RP.parse_trace_text(self.SAMPLE_SERVER_LOG)
        self.assertEqual(summary.source_kind, "server_log")
        self.assertEqual(len(summary.spec_prof_windows), 3)
        self.assertEqual(len(summary.fable_target_records), 4)
        self.assertEqual(len(summary.causal_iv_records), 1)
        self.assertEqual(len(summary.phase_adapt_records), 1)
        self.assertEqual(len(summary.dcut_records), 1)
        self.assertEqual(len(summary.prompt_lookup_records), 1)

        stats = summary.regime_acceptance_stats()
        self.assertEqual(stats["think"]["steps"], 25)
        self.assertEqual(stats["tool_call"]["steps"], 25)
        self.assertEqual(stats["answer"]["steps"], 25)
        self.assertAlmostEqual(stats["think"]["pos_survival"][0], 17 / 25.0, places=4)
        self.assertAlmostEqual(stats["tool_call"]["pos_survival"][0], 23 / 25.0, places=4)
        self.assertEqual(stats["tool_call"]["prompt_lookup_hits"], 1)

        fitted = summary.fitted_cost_curve()
        self.assertIsNotNone(fitted)
        self.assertAlmostEqual(fitted.base_ms, 83.0, places=3)
        self.assertAlmostEqual(fitted.per_row_ms, 14.8, places=3)
        self.assertAlmostEqual(fitted.neural_draft_ms, 13.0, places=3)

        # Replay reconstructed steps on the fitted curve and verify serving-objective identities
        steps = RP.synthesize_steps_from_log_summary(summary, seed=7)
        self.assertEqual(len(steps), 75)
        results = RP.evaluate_all_policies_on_steps(steps, fitted, seed=7)
        oracle = results["oracle_clairvoyant"].committed_tok_per_s
        for pname, m in results.items():
            self.assertEqual(m.steps, 75, pname)
            self.assertEqual(m.total_drafted, m.total_accepted + m.total_rejected, pname)
            self.assertEqual(m.total_committed, m.steps + m.total_accepted, pname)
            self.assertEqual(m.total_executed_rows, m.steps + m.total_drafted, pname)
            self.assertEqual(sum(m.width_counts.values()), m.steps, pname)
            self.assertEqual(sum(m.regime_committed.values()), m.total_committed, pname)
            self.assertAlmostEqual(m.ms_per_committed_tok * m.committed_tok_per_s, 1000.0, places=6)
            self.assertGreaterEqual(oracle, m.committed_tok_per_s - 1e-12, pname)

    def test_parse_jsonl_and_prompt_lookup_bypass_gain(self):
        rows = []
        for i in range(60):
            if i < 20:
                rows.append({
                    "step": i, "regime": "think",
                    "confidences": [0.65, 0.65, 0.60, 0.55, 0.50, 0.45],
                    "accepted_max": 1, "observed_width": 3, "observed_step_ms": 127.4,
                })
            elif i < 40:
                rows.append({
                    "step": i, "regime": "tool_call",
                    "confidences": [0.92, 0.91, 0.90, 0.89, 0.88, 0.87],
                    "accepted_max": 5, "prompt_lookup_width": 6, "prompt_lookup_accepted": 6,
                    "observed_width": 7, "observed_step_ms": 186.6,
                })
            else:
                rows.append({
                    "step": i, "regime": "answer",
                    "confidences": [0.85, 0.84, 0.83, 0.82, 0.81, 0.80],
                    "accepted_max": 4, "observed_width": 5, "observed_step_ms": 157.0,
                })
        text = "\n".join(json.dumps(r) for r in rows)
        summary = RP.parse_trace_text(text)
        self.assertEqual(summary.source_kind, "jsonl")
        self.assertEqual(len(summary.steps), 60)

        curve = RP.builtin_cost_curves()["baseline_with_draft"]
        res = RP.evaluate_all_policies_on_steps(summary.steps, curve, seed=11)
        pl = res["causal_iv_with_prompt_lookup"]
        no_pl = res["causal_iv"]
        self.assertEqual(pl.prompt_lookup_hits, 20)
        self.assertGreater(pl.prompt_lookup_bypass_ms_saved, 250.0)
        self.assertGreater(pl.committed_tok_per_s, no_pl.committed_tok_per_s)


class StressAndCliTests(unittest.TestCase):
    def test_131k_stress_suite_invariants(self):
        report = RP.run_stress_suite(n_turns=8, context_tokens=131072, seed=20261216)
        self.assertTrue(report["checks"]["all_passed"], report["checks"])
        self.assertEqual(report["config"]["max_context_tokens"], 131072)
        self.assertTrue(report["checks"]["lossless_token_parity"])
        self.assertTrue(report["checks"]["monotonic_post_150_155_beats_baseline"])
        self.assertGreater(report["checks"]["prompt_lookup_hits"], 0)

    def test_cli_subcommands(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")

        # --self-test --json
        done = subprocess.run(
            [sys.executable, "-B", str(SCRIPT_PATH), "--self-test", "--json"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=60,
        )
        data = json.loads(done.stdout)
        self.assertTrue(data["checks"]["all_passed"])

        # parse-log and replay on temp server log
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "sample.log"
            log_path.write_text(LogParserAndReplayTests.SAMPLE_SERVER_LOG, encoding="utf-8")

            p1 = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "parse-log", str(log_path), "--json"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=30,
            )
            parsed = json.loads(p1.stdout)
            self.assertAlmostEqual(parsed["fitted_cost_curve"]["base_ms"], 83.0, places=3)

            p2 = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "replay", str(log_path), "--curve", "fitted", "--json"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=30,
            )
            replayed = json.loads(p2.stdout)
            self.assertEqual(replayed["n_steps"], 75)
            self.assertIn("causal_iv_with_prompt_lookup", replayed["policies"])

            empty_path = Path(td) / "empty.log"
            empty_path.write_text("unrelated log line\n", encoding="utf-8")
            p3 = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "replay", str(empty_path)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30,
            )
            self.assertEqual(p3.returncode, 2)


if __name__ == "__main__":
    unittest.main()
