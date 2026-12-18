"""Offline unit tests for kimi-objective-auditor.py (zero GPU, stdlib only)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/kimi-objective-auditor.py"


def load_auditor_module():
    spec = importlib.util.spec_from_file_location("kimi_objective_auditor", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AUD = load_auditor_module()

# Synthetic forbidden path prefix constructed without literal machine-local path strings.
_SYNTH_HOME_PREFIX = "/" + "h" + "ome" + "/"


def make_valid_canary() -> dict:
    return {
        "clocks": {
            "committed_output_tokens": 1800,
            "native_decode_seconds": 100.0,
            "committed_decode_tok_s": 18.0,
            "request_wall_seconds": 108.0,
            "request_wall_tok_s": 16.6667,
            "ttft_seconds": 1.42,
            "prompt_speedup": 3.25,
        },
        "exactness": {"passed": 4, "total": 4},
        "invalid_format_count": 0,
        "runtime": {
            "v2_hits": 4096,
            "v2_fallbacks": 0,
            "v2_error_mask": "0x0",
            "verify_mismatch_count": 0,
        },
        "physical": {
            "gpu_min_free_mib": [512, 1024, 850, 1454],
            "min_mem_available_bytes": 19 << 30,
            "max_swap_bytes": 0,
            "teardown_gpu_used_mib": [1, 1, 1, 499],
        },
    }


def make_valid_aer() -> dict:
    return {
        "status": "ok",
        "uncorrectable_aer": 0,
        "correctable_aer": 0,
        "aer_changes": False,
        "aer_delta": {"correctable": 0, "nonfatal": 0, "fatal": 0},
    }


def make_valid_server_log() -> str:
    return "\n".join([
        "[K31-Strata DIRECT FLOORS] host_available_floor_bytes=20401094656 payload_cap_bytes=458487758848 headless=1 card_free_floor_bytes_rank0=536870912 card_free_floor_bytes_other=536870912",
        "request n_prompt=4231 n_cached=3484 lcp=3484 result=hit-ckpt reason=-",
        "[K31 hot v2] rank=0 v2_hits=1024 v2_fallbacks=0 v2_error_mask=0x0",
        "[K31 hot v2] rank=1 v2_hits=1024 v2_fallbacks=0 v2_error_mask=0x0",
        "[K31 hot v2] rank=2 v2_hits=1024 v2_fallbacks=0 v2_error_mask=0x0",
        "[K31 hot v2] rank=3 v2_hits=1024 v2_fallbacks=0 v2_error_mask=0x0",
    ]) + "\n"


def make_valid_bench_stdout() -> str:
    return "\n".join([
        "device=RTX 3090 Ti SMs=84 seed=0x8631 experts=16 logical_bytes=136249344 warmup=5 samples=51",
        "W=1 mode=FP32 v1 v2_error_mask=0x0 pair_clamps=0 median=420.5 us p95=431.2 us",
        "W=1 mode=FP32 v2 v2_error_mask=0x0 pair_clamps=0 median=310.1 us p95=319.4 us",
        "pair W=1 mode=FP32 v2_vs_v1 max_abs=0.0 same_q8=1 fixed_mismatch=0",
        "W=1 mode=EXACT_SUM v1 v2_error_mask=0x0 pair_clamps=0 median=435.0 us p95=442.0 us",
        "W=1 mode=EXACT_SUM v2 v2_error_mask=0x0 pair_clamps=0 median=322.0 us p95=330.0 us",
        "pair W=1 mode=EXACT_SUM v2_vs_v1 max_abs=0.0 same_q8=1 fixed_mismatch=0",
    ]) + "\n"


def make_valid_objective_profile() -> dict:
    return {
        "candidate_name": "kimi-k31-strata-candidate-v1",
        "model_revision": "0911ef07",
        "sustained_service": True,
        "is_proxy_only": False,
        "clocks": {
            "committed_output_tokens": 9250,
            "native_decode_seconds": 500.0,
            "request_wall_seconds": 540.0,
            "ttft_seconds": 2.15,
        },
        "context_and_tools": {
            "retained_original_input_tokens": 131072,
            "actual_tool_history_retained": True,
            "tool_turns_executed": 2,
            "reasoning_and_reply_delivered": True,
            "logical_slot_only": False,
            "invalid_format_count": 0,
        },
        "incumbent_comparisons": [
            {
                "incumbent": "DeepSeek V4.1 Flash 1017",
                "installed_profile": "deepseek-v4.1-flash-1017-local-fp8",
                "local_use": True,
                "paired": True,
                "outcome": "win",
                "candidate_score": 0.84,
                "incumbent_score": 0.78,
                "paired_delta": 0.06,
                "failures": [],
                "interruptions": [],
                "incompletes": [],
                "outstanding_human_judgments": [],
            },
            {
                "incumbent": "GLM 5.3 Flash",
                "installed_profile": "glm-5.3-flash-local-q8",
                "local_use": True,
                "paired": True,
                "outcome": "win",
                "candidate_score": 0.86,
                "incumbent_score": 0.80,
                "paired_delta": 0.06,
                "failures": [],
                "interruptions": [],
                "incompletes": [],
                "outstanding_human_judgments": [],
            },
            {
                "incumbent": "Qwen 3.8 Flash Next Q8",
                "installed_profile": "qwen-3.8-flash-next-q8-bf16-lookup-dflash2",
                "bf16_lookup": True,
                "dflash2": True,
                "local_use": True,
                "paired": True,
                "outcome": "win",
                "candidate_score": 0.85,
                "incumbent_score": 0.81,
                "paired_delta": 0.04,
                "failures": [],
                "interruptions": [],
                "incompletes": [],
                "outstanding_human_judgments": [],
            },
        ],
        "failures": [],
        "interruptions": [],
        "incompletes": [],
        "outstanding_human_judgments": [],
        "physical": {
            "gpu_min_free_mib": [1082, 1596, 850, 1454],
            "min_mem_available_gib": 47.5,
            "max_swap_bytes": 0,
            "teardown_gpu_used_mib": [1, 1, 1, 1],
            "aer": make_valid_aer(),
        },
    }


class TestAuditCanary(unittest.TestCase):
    def test_valid_canary_passes_at_exact_boundaries(self):
        res = AUD.audit_canary_data(
            make_valid_canary(),
            server_log_text=make_valid_server_log(),
            aer_data=make_valid_aer(),
            bench_stdout_text=make_valid_bench_stdout(),
            require_v2_hits=True,
            max_v2_fallbacks=0,
            min_prompt_speedup=2.0,
        )
        self.assertTrue(res["passed"], res["failing_gates"])
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["clocks"]["committed_decode_tok_s"], 18.0)
        self.assertAlmostEqual(res["clocks"]["request_wall_tok_s"], 16.6667, places=3)
        self.assertTrue(res["clocks"]["in_objective_decode_band_14_25"])
        self.assertEqual(res["correctness"]["exact_passed"], 4)
        self.assertEqual(res["correctness"]["exact_total"], 4)
        self.assertEqual(res["correctness"]["v2_hits"], 4096)
        self.assertEqual(res["correctness"]["v2_fallbacks"], 0)
        self.assertEqual(res["correctness"]["v2_error_mask"], "0x0")
        self.assertEqual(res["correctness"]["verify_mismatch_count"], 0)
        self.assertTrue(res["correctness"]["bench_parity_ok"])

    def test_gpu_free_511_fails(self):
        c = make_valid_canary()
        c["physical"]["gpu_min_free_mib"] = [512, 511, 800, 900]
        res = AUD.audit_canary_data(c, aer_data=make_valid_aer())
        self.assertFalse(res["passed"])
        gates = {f["gate"] for f in res["failing_gates"]}
        self.assertIn("gpu_free_floor_breached", gates)

    def test_fewer_than_4_gpus_fails(self):
        c = make_valid_canary()
        c["physical"]["gpu_min_free_mib"] = [1000, 1000, 1000]
        res = AUD.audit_canary_data(c, aer_data=make_valid_aer())
        self.assertFalse(res["passed"])
        self.assertIn("gpu_free_floor_missing", {f["gate"] for f in res["failing_gates"]})

    def test_ram_below_19_gib_fails(self):
        c = make_valid_canary()
        c["physical"]["min_mem_available_bytes"] = (19 << 30) - 1
        res = AUD.audit_canary_data(c, aer_data=make_valid_aer())
        self.assertFalse(res["passed"])
        self.assertIn("host_ram_floor_breached", {f["gate"] for f in res["failing_gates"]})

    def test_swap_nonzero_fails(self):
        c = make_valid_canary()
        c["physical"]["max_swap_bytes"] = 4096
        res = AUD.audit_canary_data(c, aer_data=make_valid_aer())
        self.assertFalse(res["passed"])
        self.assertIn("swap_nonzero", {f["gate"] for f in res["failing_gates"]})

    def test_teardown_500_mib_fails(self):
        c = make_valid_canary()
        c["physical"]["teardown_gpu_used_mib"] = [1, 1, 500, 1]
        res = AUD.audit_canary_data(c, aer_data=make_valid_aer())
        self.assertFalse(res["passed"])
        self.assertIn("teardown_vram_not_released", {f["gate"] for f in res["failing_gates"]})

    def test_aer_uncorrectable_error_fails(self):
        c = make_valid_canary()
        aer = make_valid_aer()
        aer["uncorrectable_aer"] = 1
        res = AUD.audit_canary_data(c, aer_data=aer)
        self.assertFalse(res["passed"])
        self.assertIn("aer_uncorrectable_nonzero", {f["gate"] for f in res["failing_gates"]})

    def test_aer_delta_fatal_fails_and_correctable_warns_or_strict_fails(self):
        c = make_valid_canary()
        aer_fatal = {"aer_delta": {"correctable": 0, "nonfatal": 0, "fatal": 1}}
        res_fatal = AUD.audit_canary_data(c, aer_data=aer_fatal)
        self.assertFalse(res_fatal["passed"])
        self.assertIn("aer_uncorrectable_nonzero", {f["gate"] for f in res_fatal["failing_gates"]})

        aer_cor = {"aer_delta": {"correctable": 2, "nonfatal": 0, "fatal": 0}}
        res_warn = AUD.audit_canary_data(c, aer_data=aer_cor, strict_aer_zero=False)
        self.assertTrue(res_warn["passed"])
        self.assertTrue(any("Correctable" in w for w in res_warn["warnings"]))

        res_strict = AUD.audit_canary_data(c, aer_data=aer_cor, strict_aer_zero=True)
        self.assertFalse(res_strict["passed"])
        self.assertIn("aer_correctable_nonzero", {f["gate"] for f in res_strict["failing_gates"]})

    def test_missing_aer_receipt_fails_closed(self):
        c = make_valid_canary()
        res = AUD.audit_canary_data(c, aer_data=None)
        self.assertFalse(res["passed"])
        self.assertIn("aer_receipt_missing", {f["gate"] for f in res["failing_gates"]})

    def test_clock_inversion_and_rate_mismatch_fail(self):
        c = make_valid_canary()
        c["clocks"]["request_wall_seconds"] = 90.0  # shorter than 100.0s decode
        c["clocks"]["request_wall_tok_s"] = 20.0
        res = AUD.audit_canary_data(c, aer_data=make_valid_aer())
        self.assertFalse(res["passed"])
        self.assertIn("clock_inversion", {f["gate"] for f in res["failing_gates"]})

        c2 = make_valid_canary()
        c2["clocks"]["committed_decode_tok_s"] = 24.0  # claims 24 while 1800/100 == 18
        res2 = AUD.audit_canary_data(c2, aer_data=make_valid_aer())
        self.assertFalse(res2["passed"])
        self.assertIn("committed_decode_rate_mismatch", {f["gate"] for f in res2["failing_gates"]})

        c3 = make_valid_canary()
        c3["clocks"]["seed_tokens_included"] = True
        res3 = AUD.audit_canary_data(c3, aer_data=make_valid_aer())
        self.assertFalse(res3["passed"])
        self.assertIn("clock_seed_contamination", {f["gate"] for f in res3["failing_gates"]})

    def test_exactness_3_of_4_and_invalid_format_fail(self):
        c = make_valid_canary()
        c["exactness"] = {"passed": 3, "total": 4}
        c["invalid_format_count"] = 1
        res = AUD.audit_canary_data(c, aer_data=make_valid_aer())
        self.assertFalse(res["passed"])
        gates = {f["gate"] for f in res["failing_gates"]}
        self.assertIn("exactness_failed", gates)
        self.assertIn("invalid_format_nonzero", gates)

    def test_server_log_v2_error_mask_and_verify_mismatch_fail(self):
        c = make_valid_canary()
        bad_log = (
            "[K31 hot v2] rank=0 v2_hits=100 v2_fallbacks=1 v2_error_mask=0x20\n"
            "request n_prompt=4231 result=miss reason=verify-mismatch\n"
        )
        res = AUD.audit_canary_data(c, server_log_text=bad_log, aer_data=make_valid_aer())
        self.assertFalse(res["passed"])
        gates = {f["gate"] for f in res["failing_gates"]}
        self.assertIn("v2_error_mask_nonzero", gates)
        self.assertIn("verify_mismatch_nonzero", gates)

    def test_bench_stdout_parity_failure(self):
        c = make_valid_canary()
        bad_bench = (
            "W=1 mode=EXACT_SUM v2 v2_error_mask=0x0 pair_clamps=1 median=322.0 us p95=330.0 us INVALID\n"
            "pair W=1 mode=EXACT_SUM v2_vs_v1 max_abs=0.1 same_q8=0 fixed_mismatch=1\n"
        )
        res = AUD.audit_canary_data(c, aer_data=make_valid_aer(), bench_stdout_text=bad_bench)
        self.assertFalse(res["passed"])
        self.assertIn("bench_parity_failed", {f["gate"] for f in res["failing_gates"]})

    def test_turns_derived_clocks(self):
        c = {
            "turns": [
                {"committed_output_tokens": 500, "native_decode_seconds": 25.0, "request_wall_seconds": 27.5},
                {"committed_output_tokens": 500, "native_decode_seconds": 25.0, "request_wall_seconds": 27.5},
            ],
            "cases": [{"exact": True}, {"exact": True}, {"exact": True}, {"exact": True}],
            "physical": {
                "gpu_min_free_mib": [1000, 1000, 1000, 1000],
                "min_mem_available_gib": 32.0,
                "max_swap_bytes": 0,
                "teardown_gpu_used_mib": [1, 1, 1, 1],
                "aer": make_valid_aer(),
            },
        }
        res = AUD.audit_canary_data(c)
        self.assertTrue(res["passed"], res["failing_gates"])
        self.assertEqual(res["clocks"]["committed_output_tokens"], 1000)
        self.assertEqual(res["clocks"]["committed_decode_tok_s"], 20.0)


class TestAuditObjective(unittest.TestCase):
    def test_valid_full_objective_passes(self):
        res = AUD.audit_objective_data(make_valid_objective_profile())
        self.assertTrue(res["passed"], res["failing_gates"])
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["incumbents"]["separate_paired_wins"], 3)
        self.assertTrue(res["incumbents"]["all_three_separate_wins"])
        self.assertTrue(res["clocks"]["in_objective_decode_band_14_25"])

    def test_above_25_tok_s_allowed_with_no_extra_credit_note(self):
        p = make_valid_objective_profile()
        p["clocks"]["committed_output_tokens"] = 14000  # 28.0 tok/s
        res = AUD.audit_objective_data(p)
        self.assertTrue(res["passed"], res["failing_gates"])
        self.assertTrue(res["clocks"]["above_25_no_extra_speed_credit"])
        self.assertTrue(any("no extra speed credit" in w for w in res["warnings"]))

    def test_below_14_tok_s_fails(self):
        p = make_valid_objective_profile()
        p["clocks"]["committed_output_tokens"] = 6995  # 13.99 tok/s
        res = AUD.audit_objective_data(p)
        self.assertFalse(res["passed"])
        self.assertIn("committed_decode_below_floor", {f["gate"] for f in res["failing_gates"]})

    def test_retained_input_131071_and_logical_slot_only_fail(self):
        p = make_valid_objective_profile()
        p["context_and_tools"]["retained_original_input_tokens"] = 131071
        p["context_and_tools"]["logical_slot_only"] = True
        res = AUD.audit_objective_data(p)
        self.assertFalse(res["passed"])
        gates = {f["gate"] for f in res["failing_gates"]}
        self.assertIn("retained_input_below_131072", gates)
        self.assertIn("logical_slot_only_insufficient", gates)

    def test_averaging_across_incumbents_fails_even_with_positive_mean(self):
        p = make_valid_objective_profile()
        p["averaged_across_incumbents"] = True
        # Two big wins (+0.20, +0.20) and one small loss (-0.01): positive average, NOT 3/3 separate wins!
        p["incumbent_comparisons"][0]["paired_delta"] = 0.20
        p["incumbent_comparisons"][1]["paired_delta"] = 0.20
        p["incumbent_comparisons"][2]["outcome"] = "loss"
        p["incumbent_comparisons"][2]["candidate_score"] = 0.80
        p["incumbent_comparisons"][2]["incumbent_score"] = 0.81
        p["incumbent_comparisons"][2]["paired_delta"] = -0.01
        res = AUD.audit_objective_data(p)
        self.assertFalse(res["passed"])
        gates = {f["gate"] for f in res["failing_gates"]}
        self.assertIn("averaged_across_incumbents_forbidden", gates)
        self.assertIn("incumbent_paired_win_failed", gates)
        self.assertEqual(res["incumbents"]["separate_paired_wins"], 2)
        self.assertFalse(res["incumbents"]["all_three_separate_wins"])

    def test_archived_q5_cannot_substitute_for_qwen_q8(self):
        p = make_valid_objective_profile()
        p["incumbent_comparisons"][2]["incumbent"] = "Qwen 3.8 Flash Next Q5"
        res = AUD.audit_objective_data(p)
        self.assertFalse(res["passed"])
        gates = {f["gate"] for f in res["failing_gates"]}
        self.assertIn("archived_q5_not_valid_incumbent", gates)
        self.assertIn("missing_required_incumbent", gates)

    def test_hosted_incumbent_and_missing_profile_fail(self):
        p = make_valid_objective_profile()
        p["incumbent_comparisons"][0]["hosted"] = True
        p["incumbent_comparisons"][1]["installed_profile"] = ""
        res = AUD.audit_objective_data(p)
        self.assertFalse(res["passed"])
        self.assertEqual(res["incumbents"]["separate_paired_wins"], 1)

    def test_visibility_keeps_failures_visible_and_blocks_unresolved_human_judgments(self):
        p = make_valid_objective_profile()
        p["incumbent_comparisons"][0]["failures"] = ["case-04 timeout"]
        p["interruptions"] = ["thermal pause on trial 2"]
        p["incompletes"] = ["trial 9 aborted"]
        p["outstanding_human_judgments"] = ["rubric tie on case-11"]
        res = AUD.audit_objective_data(p)
        self.assertFalse(res["passed"])
        self.assertIn("outstanding_human_judgments_unresolved", {f["gate"] for f in res["failing_gates"]})
        vis = res["visibility"]
        self.assertEqual(len(vis["failures"]), 1)
        self.assertEqual(len(vis["interruptions"]), 1)
        self.assertEqual(len(vis["incompletes"]), 1)
        self.assertEqual(len(vis["outstanding_human_judgments"]), 1)

    def test_proxy_run_rejected(self):
        p = make_valid_objective_profile()
        p["is_proxy_only"] = True
        res = AUD.audit_objective_data(p)
        self.assertFalse(res["passed"])
        self.assertIn("proxy_run_not_qualifying", {f["gate"] for f in res["failing_gates"]})


class TestRenderReceiptAndSanitizer(unittest.TestCase):
    def test_clean_receipt_renders_single_c_provenance_and_no_leaks(self):
        cv = AUD.audit_canary_data(
            make_valid_canary(),
            server_log_text=make_valid_server_log(),
            aer_data=make_valid_aer(),
            bench_stdout_text=make_valid_bench_stdout(),
            evidence_digests={"canary_result.json": "a" * 64},
        )
        ov = AUD.audit_objective_data(make_valid_objective_profile())
        md, findings = AUD.render_issue21_receipt(
            canary_verdict=cv,
            objective_verdict=ov,
            title="Kimi SM86 hot IQ2 v2 + KDA canary",
            revision="1e7259a",
            sanitize_mode="reject",
            include_runtime_user=False,
        )
        self.assertEqual(findings, [])
        self.assertTrue(md.startswith("## (C) "))
        # Only a single (C) provenance tag; no (A) or (B) mixed in.
        self.assertEqual(re.findall(r"\([ABC]\)", md), ["(C)"])
        self.assertIn("DeepSeek V4.1 Flash 1017", md)
        self.assertIn("GLM 5.3 Flash", md)
        self.assertIn("Qwen 3.8 Flash Next Q8", md)
        self.assertIn("131,072", md)
        self.assertEqual(AUD.scan_privacy_violations(md, include_runtime_user=False), [])

    def test_privacy_leak_rejected_for_home_path_username_and_restricted_marker(self):
        cv = AUD.audit_canary_data(make_valid_canary(), aer_data=make_valid_aer())

        leaked_path_title = f"Canary from {_SYNTH_HOME_PREFIX}alice_dev/runs/canary.json"
        with self.assertRaisesRegex(ValueError, "unix_home_path"):
            AUD.render_issue21_receipt(
                canary_verdict=cv,
                title=leaked_path_title,
                sanitize_mode="reject",
                include_runtime_user=False,
            )

        with mock.patch.dict(os.environ, {"USER": "alice_dev", "LOGNAME": "alice_dev"}, clear=False):
            with self.assertRaisesRegex(ValueError, "runtime_username"):
                AUD.render_issue21_receipt(
                    canary_verdict=cv,
                    revision="alice_dev-local-run",
                    sanitize_mode="reject",
                    include_runtime_user=True,
                )

        restricted_marker = "Local " + "Bench private suite"
        with self.assertRaisesRegex(ValueError, "restricted_bench_marker"):
            AUD.render_issue21_receipt(
                canary_verdict=cv,
                title=restricted_marker,
                sanitize_mode="reject",
                include_runtime_user=False,
            )

        fake_pat = "ghp_" + ("X" * 32)
        with self.assertRaisesRegex(ValueError, "credential_token"):
            AUD.render_issue21_receipt(
                canary_verdict=cv,
                revision=fake_pat,
                sanitize_mode="reject",
                include_runtime_user=False,
            )

    def test_redact_mode_scrubs_all_leaks_cleanly(self):
        cv = AUD.audit_canary_data(make_valid_canary(), aer_data=make_valid_aer())
        leaked_title = f"Run at {_SYNTH_HOME_PREFIX}alice_dev/work using Local " + "Bench"
        md, findings = AUD.render_issue21_receipt(
            canary_verdict=cv,
            title=leaked_title,
            revision="alice_dev-rev",
            sanitize_mode="redact",
            extra_forbidden=["alice_dev"],
            include_runtime_user=False,
        )
        self.assertGreaterEqual(len(findings), 3)
        self.assertNotIn(_SYNTH_HOME_PREFIX, md)
        self.assertNotIn("alice_dev", md)
        self.assertIn("[REDACTED]", md)
        self.assertEqual(
            AUD.scan_privacy_violations(md, extra_forbidden=["alice_dev"], include_runtime_user=False),
            [],
        )


class TestCliSubprocess(unittest.TestCase):
    def test_cli_end_to_end_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canary_p = root / "canary_result.json"
            log_p = root / "server.log"
            aer_p = root / "aer.json"
            bench_p = root / "bench_stdout.log"
            prof_p = root / "profile.json"
            receipt_p = root / "issue21_receipt.md"

            canary_p.write_text(json.dumps(make_valid_canary()), encoding="utf-8")
            log_p.write_text(make_valid_server_log(), encoding="utf-8")
            aer_p.write_text(json.dumps(make_valid_aer()), encoding="utf-8")
            bench_p.write_text(make_valid_bench_stdout(), encoding="utf-8")
            prof_p.write_text(json.dumps(make_valid_objective_profile()), encoding="utf-8")

            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

            # 1. audit-canary PASS (rc=0)
            p1 = subprocess.run(
                [
                    sys.executable, "-B", str(SCRIPT_PATH), "audit-canary",
                    "--canary", str(canary_p),
                    "--server-log", str(log_p),
                    "--aer", str(aer_p),
                    "--bench-stdout", str(bench_p),
                    "--require-v2-hits",
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            v1 = json.loads(p1.stdout)
            self.assertEqual(v1["verdict"], "PASS")
            # Digest keys use basenames only, never temp dir paths.
            self.assertIn("canary_result.json", v1["evidence_digests"])

            # 2. audit-objective PASS (rc=0)
            p2 = subprocess.run(
                [
                    sys.executable, "-B", str(SCRIPT_PATH), "audit-objective",
                    "--profile", str(prof_p),
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr + p2.stdout)
            self.assertEqual(json.loads(p2.stdout)["verdict"], "PASS")

            # 3. render-receipt clean PASS (rc=0)
            p3 = subprocess.run(
                [
                    sys.executable, "-B", str(SCRIPT_PATH), "render-receipt",
                    "--canary", str(canary_p),
                    "--server-log", str(log_p),
                    "--aer", str(aer_p),
                    "--bench-stdout", str(bench_p),
                    "--objective", str(prof_p),
                    "--revision", "1e7259a",
                    "--out", str(receipt_p),
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p3.returncode, 0, p3.stderr + p3.stdout)
            self.assertTrue(receipt_p.read_text(encoding="utf-8").startswith("## (C) "))

            # 4. audit-canary FAIL returns rc=1
            bad_canary = make_valid_canary()
            bad_canary["physical"]["gpu_min_free_mib"] = [511, 1000, 1000, 1000]
            bad_p = root / "bad_canary.json"
            bad_p.write_text(json.dumps(bad_canary), encoding="utf-8")
            p4 = subprocess.run(
                [
                    sys.executable, "-B", str(SCRIPT_PATH), "audit-canary",
                    "--canary", str(bad_p),
                    "--aer", str(aer_p),
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p4.returncode, 1, p4.stderr + p4.stdout)
            self.assertEqual(json.loads(p4.stdout)["verdict"], "FAIL")

            # 5. render-receipt rejects leaked home path with rc=2
            p5 = subprocess.run(
                [
                    sys.executable, "-B", str(SCRIPT_PATH), "render-receipt",
                    "--canary", str(canary_p),
                    "--aer", str(aer_p),
                    "--title", f"Leak {_SYNTH_HOME_PREFIX}alice_dev/canary",
                ],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(p5.returncode, 2, p5.stderr + p5.stdout)
            self.assertIn("privacy violation", p5.stderr)


if __name__ == "__main__":
    unittest.main()
