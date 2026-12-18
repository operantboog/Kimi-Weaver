"""CPU-only verification for the MXFP4 Down sidecar builder/validator and backend stitch.

Runs cleanly under both `python3 -B` and `python3 -BO` with no GPU, no model weights,
and no external checkout.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

KIMI_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = KIMI_ROOT / "scripts" / "kimi-mxfp4-down-sidecar.py"
BACKEND = KIMI_ROOT / "csrc" / "k31_strata_backend.cu"
SIDECAR_HPP = KIMI_ROOT / "csrc" / "k31_mxfp4_sidecar.hpp"
FIXTURE_CPP = KIMI_ROOT / "tests" / "mxfp4-stitch-fixture.cpp"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class Mxfp4SidecarCliTests(unittest.TestCase):
    def test_plan_default_d616_s3_late_mxfp4_down(self):
        proc = run_cli("--plan")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        plan = json.loads(proc.stdout)
        self.assertEqual(plan["magic"], "K31MXD01")
        self.assertEqual(plan["version"], 1)
        self.assertEqual(plan["header_bytes"], 4096)
        self.assertEqual(plan["start_layer"], 62)
        self.assertEqual(plan["end_layer"], 92)
        self.assertEqual(plan["n_layers"], 31)
        self.assertEqual(plan["n_experts"], 616)
        self.assertEqual(plan["rows"], 3584)
        self.assertEqual(plan["cols"], 3072)
        self.assertEqual(plan["row_total_bytes"], 1632)
        self.assertEqual(plan["bytes_per_mat_mxfp4"], 5849088)
        self.assertEqual(plan["bytes_per_mat_iq2"], 2838528)
        self.assertEqual(plan["delta_bytes_per_mat"], 3010560)
        self.assertEqual(plan["payload_bytes"], 111694184448)
        self.assertEqual(plan["total_file_bytes"], 111694188544)
        self.assertEqual(plan["net_delta_over_iq2_bytes"], 57489653760)
        self.assertAlmostEqual(plan["payload_gib"], 104.023292, places=4)
        self.assertAlmostEqual(plan["net_delta_over_iq2_gib"], 53.541412, places=4)
        self.assertEqual(plan["per_rank_staging_slots"], 32)
        self.assertEqual(plan["per_rank_staging_bytes"], 32 * 5849088)
        self.assertEqual(plan["per_rank_staging_delta_over_iq2_bytes"], 96337920)
        self.assertTrue(plan["is_k31_production_geometry"])

    def test_plan_with_free_space_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = run_cli("--plan", "--check-free-dir", tmp)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            plan = json.loads(proc.stdout)
            self.assertIn("target_dir_free_bytes", plan)
            self.assertIn("fits_target_dir", plan)
            self.assertIsInstance(plan["fits_target_dir"], bool)

    def test_synthetic_build_verify_roundtrip_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            out_a = td / "sidecar_a.bin"
            out_b = td / "sidecar_b.bin"
            out_c = td / "sidecar_c.bin"

            p_a = run_cli(
                "--build-synthetic",
                "--output", str(out_a),
                "--start-layer", "62",
                "--end-layer", "64",
                "--n-experts", "3",
                "--rows", "8",
                "--cols", "256",
                "--seed", "42",
            )
            self.assertEqual(p_a.returncode, 0, p_a.stderr)
            man_a = json.loads(p_a.stdout)
            self.assertEqual(man_a["sidecar_filename"], "sidecar_a.bin")
            self.assertNotIn("/", man_a["sidecar_filename"])
            self.assertFalse(man_a["header_only"])
            self.assertEqual(man_a["bytes_per_mat"], 8 * 136)
            self.assertEqual(man_a["payload_bytes"], 3 * 3 * 8 * 136)
            self.assertEqual(out_a.stat().st_size, 4096 + man_a["payload_bytes"])

            # Same seed -> byte-for-byte identical binary and digests.
            p_b = run_cli(
                "--build-synthetic",
                "--output", str(out_b),
                "--start-layer", "62",
                "--end-layer", "64",
                "--n-experts", "3",
                "--rows", "8",
                "--cols", "256",
                "--seed", "42",
            )
            self.assertEqual(p_b.returncode, 0, p_b.stderr)
            man_b = json.loads(p_b.stdout)
            self.assertEqual(out_a.read_bytes(), out_b.read_bytes())
            self.assertEqual(man_a["payload_sha256"], man_b["payload_sha256"])
            self.assertEqual(man_a["file_sha256"], man_b["file_sha256"])

            # Different seed -> different payload SHA-256.
            p_c = run_cli(
                "--build-synthetic",
                "--output", str(out_c),
                "--start-layer", "62",
                "--end-layer", "64",
                "--n-experts", "3",
                "--rows", "8",
                "--cols", "256",
                "--seed", "43",
            )
            self.assertEqual(p_c.returncode, 0, p_c.stderr)
            man_c = json.loads(p_c.stdout)
            self.assertNotEqual(man_a["payload_sha256"], man_c["payload_sha256"])

            # Verify passes with expected bounds and manifest.
            v_ok = run_cli(
                "--verify",
                "--input", str(out_a),
                "--expected-start-layer", "62",
                "--expected-end-layer", "64",
            )
            self.assertEqual(v_ok.returncode, 0, v_ok.stderr)
            v_res = json.loads(v_ok.stdout)
            self.assertTrue(v_res["verified"])
            self.assertTrue(v_res["manifest_verified"])

            # Layer mismatch and K31 geometry enforcement must fail closed.
            v_wrong_layer = run_cli("--verify", "--input", str(out_a), "--expected-start-layer", "63")
            self.assertNotEqual(v_wrong_layer.returncode, 0)
            v_wrong_geom = run_cli("--verify", "--input", str(out_a), "--require-k31-geometry")
            self.assertNotEqual(v_wrong_geom.returncode, 0)

    def test_header_only_full_k31_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "k31_dryrun.bin"
            p = run_cli(
                "--build-synthetic",
                "--header-only",
                "--output", str(out),
                "--start-layer", "62",
                "--end-layer", "92",
                "--n-experts", "616",
                "--rows", "3584",
                "--cols", "3072",
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(out.stat().st_size, 4096)

            # Default --verify refuses header-only dry-run (fail-closed).
            v_fail = run_cli("--verify", "--input", str(out))
            self.assertNotEqual(v_fail.returncode, 0)

            # Explicit --allow-header-only --require-k31-geometry succeeds.
            v_ok = run_cli("--verify", "--input", str(out), "--allow-header-only", "--require-k31-geometry")
            self.assertEqual(v_ok.returncode, 0, v_ok.stderr)
            res = json.loads(v_ok.stdout)
            self.assertTrue(res["verified"])
            self.assertTrue(res["header_only"])
            self.assertEqual(res["payload_bytes"], 111694184448)

    def test_corruption_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            orig = td / "orig.bin"
            orig_man = td / "orig.bin.sha256.json"
            p = run_cli(
                "--build-synthetic",
                "--output", str(orig),
                "--start-layer", "62",
                "--end-layer", "63",
                "--n-experts", "2",
                "--rows", "4",
                "--cols", "256",
                "--seed", "7",
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            raw = orig.read_bytes()
            man_text = orig_man.read_text(encoding="utf-8")

            # 1. Single-bit payload flip refused (even with --no-manifest, via embedded header SHA-256).
            bad_payload = td / "bad_payload.bin"
            mut = bytearray(raw)
            mut[4096 + 17] ^= 0x01
            bad_payload.write_bytes(bytes(mut))
            self.assertNotEqual(run_cli("--verify", "--input", str(bad_payload), "--no-manifest").returncode, 0)

            # 2. Single-bit reserved header byte flip refused.
            bad_res = td / "bad_reserved.bin"
            mut = bytearray(raw)
            mut[500] ^= 0x80
            bad_res.write_bytes(bytes(mut))
            self.assertNotEqual(run_cli("--verify", "--input", str(bad_res), "--no-manifest").returncode, 0)

            # 3. Magic corruption refused.
            bad_magic = td / "bad_magic.bin"
            mut = bytearray(raw)
            mut[0] = ord("X")
            bad_magic.write_bytes(bytes(mut))
            self.assertNotEqual(run_cli("--verify", "--input", str(bad_magic), "--no-manifest").returncode, 0)

            # 4. Truncated by 1 byte refused.
            trunc = td / "trunc.bin"
            trunc.write_bytes(raw[:-1])
            self.assertNotEqual(run_cli("--verify", "--input", str(trunc), "--no-manifest").returncode, 0)

            # 5. Trailing garbage byte refused.
            extra = td / "extra.bin"
            extra.write_bytes(raw + b"\x00")
            self.assertNotEqual(run_cli("--verify", "--input", str(extra), "--no-manifest").returncode, 0)

            # 6. Tampered manifest digest refused.
            bad_man = td / "bad_man.json"
            man_obj = json.loads(man_text)
            man_obj["file_sha256"] = "0" * 64
            bad_man.write_text(json.dumps(man_obj), encoding="utf-8")
            self.assertNotEqual(
                run_cli("--verify", "--input", str(orig), "--manifest", str(bad_man)).returncode, 0
            )

            # 7. Safety cap refuses oversized synthetic build.
            oversize = run_cli(
                "--build-synthetic",
                "--output", str(td / "huge.bin"),
                "--start-layer", "62",
                "--end-layer", "92",
                "--n-experts", "616",
                "--rows", "3584",
                "--cols", "3072",
            )
            self.assertNotEqual(oversize.returncode, 0)

    def test_strict_decimal_cli_validation(self):
        bad_cases = [
            ("--plan", "--start-layer", "062"),
            ("--plan", "--start-layer", "+62"),
            ("--plan", "--start-layer", "-1"),
            ("--plan", "--start-layer", "0"),
            ("--plan", "--start-layer", "93"),
            ("--plan", "--start-layer", "0x3e"),
            ("--plan", "--start-layer", " 62"),
            ("--plan", "--start-layer", "70", "--end-layer", "62"),
            ("--plan", "--cols", "3070"),
            ("--plan", "--n-experts", "0"),
        ]
        for args in bad_cases:
            proc = run_cli(*args)
            self.assertNotEqual(proc.returncode, 0, f"expected failure for {args}")


class DefaultOffBackendStitchGuards(unittest.TestCase):
    def test_backend_includes_and_default_off_state(self):
        src = BACKEND.read_text(encoding="utf-8")
        self.assertIn('#include "k31_mxfp4_down.cuh"', src)
        self.assertIn('#include "k31_mxfp4_sidecar.hpp"', src)
        self.assertIn("bool card_floor_v2_ = false;", src)
        self.assertIn("bool mixed_down_enabled_ = false;", src)
        self.assertIn("k31_mxfp4_sidecar::parse_backend_stitch_env()", src)
        self.assertIn("k31_mxfp4_sidecar::effective_minimum_free(", src)
        self.assertIn("if (mixed_down_enabled_)", src)
        self.assertIn("free_mxfp4_down_resources()", src)
        self.assertIn("~K31StrataRuntime()", src)
        # Ensure all 4 template widths are instantiated via k31_mxfp4_down_gemv_kernel.
        for w in (1, 3, 5, 7):
            self.assertIn(f"k31_mxfp4_down_gemv_kernel<{w}, ExactSum>", src)
        # Ensure legacy DIRECT FLOORS format string remains intact for run.py parser.
        self.assertIn('"[K31-Strata DIRECT FLOORS] host_available_floor_bytes=%zu', src)

    def test_public_hygiene_no_home_paths(self):
        home_re = re.compile(r"/home/[A-Za-z0-9_.-]+")
        for path in (SCRIPT, SIDECAR_HPP, FIXTURE_CPP, Path(__file__).resolve()):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(home_re.search(text), f"private /home/ path found in {path.name}")


if __name__ == "__main__":
    unittest.main()
