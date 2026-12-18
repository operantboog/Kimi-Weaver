"""Offline CPU unit tests for kimi-step-budget-analyzer.py and C++/Python parity."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "kimi-strata-direct" / "scripts" / "kimi-step-budget-analyzer.py"
CSRC_DIR = REPO_ROOT / "kimi-strata-direct" / "csrc"
FIXTURE_PATH = REPO_ROOT / "kimi-strata-direct" / "tests" / "step-budget-fixture.cpp"


def load_analyzer():
    spec = importlib.util.spec_from_file_location("kimi_step_budget_analyzer", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


MOD = load_analyzer()

SAMPLE_SPEC_PROF_LOG = """
[K31-Spec-Prof] batches=25 | emitted/batch=3.20 (acc=2.20/4.00) | gpu_phases=164.00 ms (tgt_plus_sched=155.00, dft_inject=2.50, dft_draft=6.50) | p0=23/25 p1=18/25 p2=10/25 p3=4/25 p4=0/0 p5=0/0 p6=0/0
[K31-PhaseAdapt] think_k={0:1,2:4,4:12,6:8} step_ms={119.0,152.0,178.0} surv0..2={0.85,0.68,0.44} | ans_k={0:0,2:2,4:10,6:13} step_ms={118.0,150.0,176.0} surv0..2={0.90,0.75,0.52}
[K31-Spec-Prof] batches=50 | emitted/batch=3.40 (acc=2.40/4.00) | gpu_phases=160.00 ms (tgt_plus_sched=151.00, dft_inject=2.40, dft_draft=6.60) | p0=24/25 p1=19/25 p2=12/25 p3=5/25 p4=0/0 p5=0/0 p6=0/0
[STRATA-FABLE-TARGET] rows=5 layers=92 span_ms=148.000 dense_shared_io_ms=63.000 router_plan_ms=2.000 hot_moe_attributed_ms=61.000 cold_compute_attributed_ms=22.000 copy_overlapped_ms=14.500 prior_min=0.000 prior_max=0.000
[STRATA-WAITS] rows=5 layers=92 span_ms=148.000 host_outside_ms=3.800 in_ready_ms=58.200 out_consumed_ms=1.000 route_ms=2.000 pin_copy_ms=1.100 enqueue_ms=1.400 cpu_join_ms=20.000 gpu_join_ms=40.500 fold_ms=20.000 in_copy_gpu_ms=2.600 dense_tail_ms=55.600 dense_tail_layers=92 out_blocked=0 join_blocked=210 card_layers=368 idle_card_ms=36.000 seen_late_ms=0.700 held_ms=0.400/0.600/1.200/0.500 last_layers=18/21/36/17 last_cold_layers=12 cross_ms=1.800 cross_layers=3
"""

SAMPLE_KDA_PROBE_LOG = """
[K31-KDA-6PROJ-PROBE-SUMMARY] rank=0 seen_passes=40 sampled_passes=32 replayed_passes=30 graph_host_mean_us=420.000 ref_bw_gbps=1008.00
[K31-KDA-6PROJ-PROBE-SITE] rank=0 width=w5 site=attn_q calls=576 replayed=540 gpu_mean_us=79.500 gpu_min_us=72.100 gpu_max_us=88.200 host_mean_us=11.000 weight_bytes_per_call=49545216 achieved_gbps=623.21 kernels=mmvq:0,mmq_few:576,mmq:0,cublas:0,other:0 shape_mismatch=0
[K31-KDA-6PROJ-PROBE-LAYER] rank=0 width=w5 complete_layers=576 same_input_layers=576 mean_6site_gpu_us=285.000 min_6site_gpu_us=268.000 max_6site_gpu_us=302.000 weight_bytes_per_layer=199084032 achieved_gbps=698.54 ref_one_pass_us=197.504 headroom_us=87.496 gate_us=55.89 gate_verdict=HEADROOM_ABOVE_GATE
[K31-KDA-6PROJ-PROBE-LAYER] rank=1 width=w5 complete_layers=544 same_input_layers=544 mean_6site_gpu_us=305.000 min_6site_gpu_us=290.000 max_6site_gpu_us=320.000 weight_bytes_per_layer=199084032 achieved_gbps=652.73 ref_one_pass_us=212.697 headroom_us=92.303 gate_us=55.89 gate_verdict=HEADROOM_ABOVE_GATE
"""

SAMPLE_HOT_BENCH_STDOUT = """
device=NVIDIA GeForce RTX 3090 Ti SMs=84 seed=0x8631 experts=16 logical_bytes=56770560 warmup=5 samples=51
math W=4 mode=FP32 probes=1024 tanhf_max_abs=0 tanhf_max_rel=0 tanhf_max_ulp=0 __expf_max_abs=0 __expf_max_rel=0 __expf_max_ulp=0 situ_max_abs=0 situ_max_rel=0 situ_max_ulp=0
W=4 mode=FP32 v1 v2_error_mask=0x0 pair_clamps=0 median_us_pass=380.0000 p95_us_pass=392.0000 median_ms_61=23.18000 p95_ms_61=23.91200 effective_GB_s=149.396 scalar_max_abs=1e-05 scalar_max_rel=1e-05 scalar_max_ulp=4 avx2_max_abs=1e-05 avx2_max_rel=1e-05 avx2_max_ulp=4
W=4 mode=FP32 v2 v2_error_mask=0x0 pair_clamps=0 median_us_pass=220.0000 p95_us_pass=228.0000 median_ms_61=13.42000 p95_ms_61=13.90800 effective_GB_s=258.048 scalar_max_abs=1e-05 scalar_max_rel=1e-05 scalar_max_ulp=4 avx2_max_abs=1e-05 avx2_max_rel=1e-05 avx2_max_ulp=4
pair W=4 mode=FP32 v2_vs_v1_max_abs=0 v2_vs_v1_max_rel=0 v2_vs_v1_max_ulp=0 same_q8=1 fixed_mismatch=0
W=4 mode=EXACT_SUM v1 v2_error_mask=0x0 pair_clamps=0 median_us_pass=400.0000 p95_us_pass=410.0000 median_ms_61=24.40000 p95_ms_61=25.01000 effective_GB_s=141.926 scalar_max_abs=0 scalar_max_rel=0 scalar_max_ulp=0 avx2_max_abs=0 avx2_max_rel=0 avx2_max_ulp=0
W=4 mode=EXACT_SUM v2 v2_error_mask=0x0 pair_clamps=0 median_us_pass=240.0000 p95_us_pass=248.0000 median_ms_61=14.64000 p95_ms_61=15.12800 effective_GB_s=236.544 scalar_max_abs=0 scalar_max_rel=0 scalar_max_ulp=0 avx2_max_abs=0 avx2_max_rel=0 avx2_max_ulp=0
pair W=4 mode=EXACT_SUM v2_vs_v1_max_abs=0 v2_vs_v1_max_rel=0 v2_vs_v1_max_ulp=0 same_q8=1 fixed_mismatch=0
"""


class KimiStepBudgetTests(unittest.TestCase):
    def test_parse_spec_prof_and_stage_trace(self):
        parsed = MOD.parse_spec_prof_log(SAMPLE_SPEC_PROF_LOG)
        sp = parsed["spec_prof"]
        self.assertIsNotNone(sp)
        self.assertEqual(sp["windows"], 2)
        self.assertEqual(sp["total_batches"], 50)
        self.assertAlmostEqual(sp["emitted_per_batch"], 3.30, places=9)
        self.assertAlmostEqual(sp["executed_rows_per_batch"], 5.00, places=9)
        self.assertAlmostEqual(sp["tgt_plus_sched_ms"], 153.00, places=9)
        self.assertAlmostEqual(sp["draft_total_ms"], 9.00, places=9)
        self.assertAlmostEqual(sp["step_ms"], 162.00, places=9)
        self.assertAlmostEqual(sp["ms_per_committed_tok"], 162.0 / 3.30, places=9)
        self.assertEqual(sp["phase_adapt_count"], 1)

        st = parsed["stage_trace"]
        self.assertIsNotNone(st)
        self.assertEqual(st["passes"], 1)
        self.assertEqual(st["waits_passes"], 1)
        self.assertAlmostEqual(st["mean_ms"]["hot_moe_ms"], 61.0, places=9)
        self.assertAlmostEqual(st["waits_mean_ms"]["cross_ms"], 1.8, places=9)

    def test_parse_kda_probe_log_and_json(self):
        parsed_log = MOD.parse_kda_probe(SAMPLE_KDA_PROBE_LOG)
        self.assertEqual(len(parsed_log["summaries"]), 1)
        self.assertEqual(len(parsed_log["sites"]), 1)
        self.assertEqual(len(parsed_log["layers"]), 2)
        w5 = parsed_log["by_width"]["w5"]
        self.assertEqual(w5["ranks_reported"], [0, 1])
        self.assertTrue(w5["clears_gate"])
        self.assertEqual(w5["gate_verdict"], "HEADROOM_ABOVE_GATE")
        # Weighted headroom: (576*87.496 + 544*92.303) / 1120 ~= 89.8308 us/layer -> ~6.198 ms/pass.
        self.assertGreater(w5["kda_69_layer_headroom_ms"], 6.1)
        self.assertLess(w5["kda_69_layer_headroom_ms"], 6.3)

        # JSON form below gate must report BELOW_GATE.
        below_json = json.dumps(
            {
                "layers": [
                    {
                        "rank": 0,
                        "width": "w3",
                        "complete_layers": 100,
                        "same_input_layers": 100,
                        "mean_6site_gpu_us": 240.0,
                        "ref_one_pass_us": 197.504,
                        "achieved_gbps": 829.5,
                    }
                ]
            }
        )
        parsed_json = MOD.parse_kda_probe(below_json)
        self.assertFalse(parsed_json["overall"]["clears_gate"])
        self.assertEqual(parsed_json["overall"]["gate_verdict"], "BELOW_GATE")

    def test_parse_hot_iq2_bench_and_parity_guards(self):
        parsed = MOD.parse_hot_iq2_bench(SAMPLE_HOT_BENCH_STDOUT)
        self.assertTrue(parsed["parity_ok"])
        self.assertEqual(parsed["parity_failures"], [])
        self.assertEqual(parsed["header"]["sms"], 84)
        self.assertEqual(len(parsed["comparisons"]), 2)
        fp32 = [c for c in parsed["comparisons"] if c["mode"] == "FP32"][0]
        self.assertAlmostEqual(fp32["delta_us_pass"], 160.0, places=6)
        self.assertAlmostEqual(fp32["delta_ms_61"], 9.76, places=6)
        self.assertAlmostEqual(fp32["delta_ms_92"], 160.0 * 92 / 1000.0, places=6)
        self.assertAlmostEqual(fp32["speedup"], 380.0 / 220.0, places=6)

        # Corrupt parity: fixed_mismatch=1 must fail parity_ok.
        bad = SAMPLE_HOT_BENCH_STDOUT.replace("same_q8=1 fixed_mismatch=0", "same_q8=1 fixed_mismatch=1", 1)
        parsed_bad = MOD.parse_hot_iq2_bench(bad)
        self.assertFalse(parsed_bad["parity_ok"])
        self.assertTrue(any("fixed_mismatch=1" in msg for msg in parsed_bad["parity_failures"]))

    def test_budget_gaps_and_zero_division_guards(self):
        empty = MOD.compute_budget_report([0] * 7, 0, 0, 0)
        self.assertFalse(empty["valid"])
        self.assertEqual(empty["tok_per_s"], 0.0)
        self.assertEqual(empty["ms_per_committed_tok"], 0.0)
        self.assertFalse(empty["gaps"]["20"]["meets_target"])

        # Exact 20 tok/s (50.0 ms/tok): meets 14 and 20, misses 25 by +10.0 ms/tok.
        rep = MOD.compute_budget_report([50000, 0, 50000, 0, 0, 0, 0], steps=1, executed_rows=4, committed_tokens=2)
        self.assertTrue(rep["valid"])
        self.assertAlmostEqual(rep["tok_per_s"], 20.0, places=12)
        self.assertAlmostEqual(rep["ms_per_committed_tok"], 50.0, places=12)
        self.assertTrue(rep["in_serving_band"])
        self.assertFalse(rep["above_serving_band"])
        self.assertTrue(rep["gaps"]["14"]["meets_target"])
        self.assertTrue(rep["gaps"]["20"]["meets_target"])
        self.assertAlmostEqual(rep["gaps"]["20"]["gap_ms_per_tok"], 0.0, places=12)
        self.assertFalse(rep["gaps"]["25"]["meets_target"])
        self.assertAlmostEqual(rep["gaps"]["25"]["gap_ms_per_tok"], 10.0, places=12)
        self.assertAlmostEqual(rep["gaps"]["25"]["gap_ms_per_step"], 20.0, places=12)
        # Tie-break dominant stage chooses lowest index (dense_attn_kda_us over hot_moe_us).
        self.assertEqual(rep["dominant_stage"], "dense_attn_kda_us")

        with self.assertRaises(ValueError):
            MOD.compute_budget_report([-1, 0, 0, 0, 0, 0, 0], 1, 1, 1)

    def test_synthesize_counterfactual_and_fusion_ledger(self):
        spec_data = MOD.parse_spec_prof_log(SAMPLE_SPEC_PROF_LOG)
        kda_data = MOD.parse_kda_probe(SAMPLE_KDA_PROBE_LOG)
        hot_data = MOD.parse_hot_iq2_bench(SAMPLE_HOT_BENCH_STDOUT)

        res = MOD.synthesize_step_budget(spec_data=spec_data, kda_data=kda_data, hot_data=hot_data, hot_width=4, hot_mode="FP32")
        b = res["budget"]
        cf = res["counterfactual_post_150_155"]
        pb = cf["projected_budget"]
        self.assertTrue(b["valid"])
        self.assertGreater(cf["kda_150_headroom_ms_per_step"], 6.0)
        self.assertAlmostEqual(cf["hot_155_delta_ms_per_step"], 160.0 * 92 / 1000.0, places=6)
        self.assertGreater(pb["tok_per_s"], b["tok_per_s"])

        inv = res["dense_inventory"]
        self.assertEqual(inv["total_layers"], 93)
        self.assertEqual(inv["kda_layers"] + inv["dsa_layers"], 93)
        self.assertEqual(inv["total_dense_matrix_ops"], 1348)
        self.assertEqual(inv["total_dense_payload_B"], 40805783552)
        self.assertAlmostEqual(inv["total_dense_one_pass_ms"], 41.9354032918, places=6)
        self.assertAlmostEqual(inv["ex_shared_one_pass_ms"], 31.6713786764, places=6)
        self.assertEqual(inv["total_non_matmul_launches"], 4851)

        ledger = res["fusion_ledger"]
        self.assertEqual(ledger[0]["target_id"], "res_mix_cross_layer_fused")
        self.assertEqual(ledger[0]["launches_saved"], 1860)
        self.assertEqual(ledger[1]["target_id"], "shared_ffn_gate_up_situ_q6k")
        self.assertEqual(ledger[1]["launches_saved"], 460)
        self.assertTrue(all(item["target_id"] != "kda_six" for item in ledger))

    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory(prefix="k31-sb-cli-") as tmp:
            t = Path(tmp)
            sp = t / "spec.log"
            kp = t / "kda.log"
            hb = t / "hot.log"
            out_json = t / "out.json"
            sp.write_text(SAMPLE_SPEC_PROF_LOG)
            kp.write_text(SAMPLE_KDA_PROBE_LOG)
            hb.write_text(SAMPLE_HOT_BENCH_STDOUT)

            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
            done = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "--spec-prof", str(sp), "--kda-probe", str(kp), "--hot-bench", str(hb), "--json", str(out_json)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("res_mix_cross_layer_fused", done.stdout)
            data = json.loads(out_json.read_text())
            self.assertTrue(data["budget"]["valid"])

            # Missing args must exit 2.
            bad = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(bad.returncode, 2)

    def test_cpp_python_numerical_parity(self):
        cxx = shutil.which("g++") or shutil.which("c++")
        if cxx is None:
            self.skipTest("no C++ compiler found")
        with tempfile.TemporaryDirectory(prefix="k31-sb-par-") as tmp:
            exe = Path(tmp) / "fixture"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            subprocess.run(
                [cxx, "-std=c++17", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-pthread", f"-I{CSRC_DIR}", str(FIXTURE_PATH), "-o", str(exe)],
                env=env,
                check=True,
            )
            vectors = [
                ([5100000, 1100000, 5800000, 2000000, 300000, 650000, 434600], 100, 500, 300),
                ([90000, 10000, 95000, 45000, 5000, 8000, 7000], 2, 10, 3),
                ([30000, 5000, 35000, 10000, 2000, 5000, 3000], 1, 5, 3),
                ([20000, 0, 15000, 0, 0, 0, 0], 1, 2, 1),
                ([42000, 0, 0, 0, 0, 0, 0], 1, 4, 0),
                ([0, 0, 0, 0, 0, 0, 0], 0, 0, 0),
            ]
            for stages, steps, ex_rows, comm in vectors:
                args = [str(exe), "--eval", *[str(x) for x in stages], str(steps), str(ex_rows), str(comm)]
                out = subprocess.check_output(args, env=env, text=True)
                cpp = json.loads(out)
                py = MOD.compute_budget_report(stages, steps, ex_rows, comm)
                self.assertEqual(cpp["valid"], py["valid"])
                self.assertEqual(cpp["total_us"], py["total_us"])
                self.assertEqual(cpp["dominant_stage"], py["dominant_stage"])
                self.assertEqual(cpp["in_serving_band"], py["in_serving_band"])
                self.assertEqual(cpp["above_serving_band"], py["above_serving_band"])
                for key in ("total_ms", "ms_per_step", "ms_per_executed_row", "ms_per_committed_tok", "committed_per_step", "executed_per_step", "commit_yield", "tok_per_s"):
                    self.assertAlmostEqual(cpp[key], py[key], places=9, msg=key)
                for rate in ("14", "20", "25"):
                    self.assertEqual(cpp[f"meets_{rate}"], py["gaps"][rate]["meets_target"])
                    self.assertAlmostEqual(cpp[f"gap_{rate}_ms_per_tok"], py["gaps"][rate]["gap_ms_per_tok"], places=9)
                    self.assertAlmostEqual(cpp[f"gap_{rate}_ms_per_step"], py["gaps"][rate]["gap_ms_per_step"], places=9)
                for idx, sname in enumerate(MOD.STAGES):
                    self.assertAlmostEqual(cpp["stage_ms_per_committed_tok"][idx], py["stage_ms_per_committed_tok"][sname], places=9)
                    self.assertAlmostEqual(cpp["stage_share_pct"][idx], py["stage_share_pct"][sname], places=9)


if __name__ == "__main__":
    unittest.main()
