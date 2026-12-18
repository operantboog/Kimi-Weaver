"""CPU-only verification for the default-off KDA 6-projection timing probe patch.

Checks patch integrity, public hygiene, default-off CUDA hook guards, strict
decimal-only environment parsing, KDA 6-site attribution across widths
W in {1, 3, 5, 7}, and the 13.737 GB/call / 55.89 us/layer Stage K3b gate.
Runs entirely offline with no GPU and no external llama-revision checkout.
"""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
PATCH_PATH = REPO_ROOT / "kimi-strata-direct" / "patches" / "kimi-kda-6proj-probe.patch"
DENSE_RESULTS_PATH = REPO_ROOT / "review" / "quality-kimi-dense" / "results.json"

EXPECTED_PATCH_FILES = (
    "ggml/src/ggml-cuda/ggml-cuda.cu",
    "ggml/src/ggml-cuda/graph.cuh",
    "ggml/src/ggml-cuda/k31-kda-6proj-probe.hpp",
)

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

CPP_HARNESS = r"""
#include "k31-kda-6proj-probe.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using namespace k31_kda_6proj_probe;

static int fail(const char * msg, int line) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
    return 1;
}

#define CHECK(cond) do { if (!(cond)) return fail(#cond, __LINE__); } while (0)

int main() {
    // 1. Geometry constants: 13.737 GB/call = 44.55% of non-shared dense bytes; 55.89 us/layer gate.
    CHECK(k_expected_k == 7168);
    CHECK(k_expected_layer_rows == 49376ull);
    CHECK(k_expected_layer_bytes == 199084032ull);
    CHECK(k_kda_layers_total == 69ull);
    CHECK(k_expected_total_bytes == 13736798208ull);
    const double share_pct = 100.0 * double(k_expected_total_bytes) / double(k_non_shared_dense_bytes);
    CHECK(std::fabs(share_pct - 44.549646) < 1e-4);
    CHECK(std::fabs(k_headroom_gate_us_per_layer - 55.89) < 1e-9);

    // 2. Strict decimal-only parsing & default-off config.
    uint64_t val = 999;
    CHECK(parse_strict_decimal_u64("0", val) && val == 0ull);
    CHECK(parse_strict_decimal_u64("1", val) && val == 1ull);
    CHECK(parse_strict_decimal_u64("4096", val) && val == 4096ull);
    CHECK(parse_strict_decimal_u64("18446744073709551615", val) && val == std::numeric_limits<uint64_t>::max());

    const char * bad_decimals[] = {
        nullptr, "", " ", " 1", "1 ", "\t1", "1\n", "+1", "-1",
        "00", "01", "0x1", "1.0", "true", "1a", "a1", "18446744073709551616",
    };
    for (const char * bad : bad_decimals) {
        CHECK(!parse_strict_decimal_u64(bad, val));
    }

    // Default-off when unset or "0".
    {
        auto c = parse_config(nullptr, nullptr, nullptr);
        CHECK(!c.enabled && !c.invalid);
        c = parse_config("0", nullptr, nullptr);
        CHECK(!c.enabled && !c.invalid);
        // Even if companion vars are set, explicit "0" stays cleanly off.
        c = parse_config("0", "bad", "bad");
        CHECK(!c.enabled && !c.invalid);
    }
    // Valid enable with defaults & explicit bounds.
    {
        auto c = parse_config("1", nullptr, nullptr);
        CHECK(c.enabled && !c.invalid && c.samples == k_default_samples && c.warmup == k_default_warmup);
        c = parse_config("1", "1", "0");
        CHECK(c.enabled && !c.invalid && c.samples == 1u && c.warmup == 0u);
        c = parse_config("1", "4096", "4096");
        CHECK(c.enabled && !c.invalid && c.samples == 4096u && c.warmup == 4096u);
    }
    // Malformed enable or companion values must fail closed OFF with invalid=true.
    {
        const char * bad_enable[] = { "", "2", "01", " 1", "1 ", "+1", "-1", "true", "0x1" };
        for (const char * s : bad_enable) {
            auto c = parse_config(s, nullptr, nullptr);
            CHECK(!c.enabled && c.invalid);
        }
        const char * bad_samples[] = { "", "0", "4097", "08", "+8", "-1", " 8", "8 " };
        for (const char * s : bad_samples) {
            auto c = parse_config("1", s, nullptr);
            CHECK(!c.enabled && c.invalid);
        }
        const char * bad_warmup[] = { "", "4097", "00", "01", "+1", "-1", " 0", "0 " };
        for (const char * s : bad_warmup) {
            auto c = parse_config("1", "64", s);
            CHECK(!c.enabled && c.invalid);
        }
    }

    // 3. Weight name matching for the exact 6 KDA projections.
    {
        int layer = -1;
        Site site = Site::none;
        CHECK(match_weight_name("blk.0.attn_q.weight", layer, site) && layer == 0 && site == Site::attn_q);
        CHECK(match_weight_name("blk.17.attn_k.weight", layer, site) && layer == 17 && site == Site::attn_k);
        CHECK(match_weight_name("blk.42.attn_v.weight", layer, site) && layer == 42 && site == Site::attn_v);
        CHECK(match_weight_name("blk.68.ssm_f_a.weight", layer, site) && layer == 68 && site == Site::ssm_f_a);
        CHECK(match_weight_name("blk.91.ssm_beta.weight", layer, site) && layer == 91 && site == Site::ssm_beta);
        CHECK(match_weight_name("blk.92.ssm_g.weight", layer, site) && layer == 92 && site == Site::ssm_g);

        const char * non_matches[] = {
            nullptr, "", "token_embd.weight",
            "blk.3.attn_q_a.weight", "blk.3.attn_q_b.weight", "blk.3.attn_kv_a_mqa.weight",
            "blk.0.ssm_f_b.weight", "blk.0.attn_out.weight", "blk.0.attn_q.bias",
            "blk.01.attn_q.weight", "blk.256.attn_q.weight", "blk.-1.attn_q.weight",
            "blk.0.attn_q.weight.extra",
        };
        for (const char * nm : non_matches) {
            CHECK(!match_weight_name(nm, layer, site));
        }
    }

    // 4. Width bucketing for W in {1, 3, 5, 7} + other.
    CHECK(classify_width(1) == WidthBucket::w1);
    CHECK(classify_width(3) == WidthBucket::w3);
    CHECK(classify_width(5) == WidthBucket::w5);
    CHECK(classify_width(7) == WidthBucket::w7);
    CHECK(classify_width(0) == WidthBucket::other);
    CHECK(classify_width(2) == WidthBucket::other);
    CHECK(classify_width(4) == WidthBucket::other);
    CHECK(classify_width(6) == WidthBucket::other);
    CHECK(classify_width(8) == WidthBucket::other);

    // 5. Headroom gate logic: 55.89 us/layer cutoff on both board types and fleet average.
    {
        // 3090 Ti: 199084032 B / 1008 GB/s = 197.503999... us/layer.
        auto v_ti_below = evaluate_layer_headroom(253.39, k_expected_layer_bytes, k_ref_bw_3090ti_gbps);
        CHECK(std::fabs(v_ti_below.ref_one_pass_us - 197.504) < 1e-3);
        CHECK(!v_ti_below.clears_gate);
        auto v_ti_above = evaluate_layer_headroom(253.40, k_expected_layer_bytes, k_ref_bw_3090ti_gbps);
        CHECK(v_ti_above.clears_gate);

        // 3090: 199084032 B / 936 GB/s = 212.696615... us/layer.
        auto v_90_below = evaluate_layer_headroom(268.58, k_expected_layer_bytes, k_ref_bw_3090_gbps);
        CHECK(std::fabs(v_90_below.ref_one_pass_us - 212.6966) < 1e-3);
        CHECK(!v_90_below.clears_gate);
        auto v_90_above = evaluate_layer_headroom(268.59, k_expected_layer_bytes, k_ref_bw_3090_gbps);
        CHECK(v_90_above.clears_gate);

        // 60% achieved BW on 3090 clearly exceeds gate; 80% does not.
        auto v_60 = evaluate_layer_headroom(212.696615 / 0.60, k_expected_layer_bytes, k_ref_bw_3090_gbps);
        CHECK(std::fabs(v_60.achieved_bw_fraction - 0.60) < 1e-4);
        CHECK(v_60.clears_gate);
        auto v_80 = evaluate_layer_headroom(212.696615 / 0.80, k_expected_layer_bytes, k_ref_bw_3090_gbps);
        CHECK(std::fabs(v_80.achieved_bw_fraction - 0.80) < 1e-4);
        CHECK(!v_80.clears_gate);

        // Degenerate / non-finite inputs fail closed (clears_gate == false).
        CHECK(!evaluate_layer_headroom(0.0, k_expected_layer_bytes, k_ref_bw_3090_gbps).clears_gate);
        CHECK(!evaluate_layer_headroom(-10.0, k_expected_layer_bytes, k_ref_bw_3090_gbps).clears_gate);
        CHECK(!evaluate_layer_headroom(std::numeric_limits<double>::quiet_NaN(), k_expected_layer_bytes, k_ref_bw_3090_gbps).clears_gate);
        CHECK(!evaluate_layer_headroom(std::numeric_limits<double>::infinity(), k_expected_layer_bytes, k_ref_bw_3090_gbps).clears_gate);
        CHECK(!evaluate_layer_headroom(350.0, 0, k_ref_bw_3090_gbps).clears_gate);
        CHECK(!evaluate_layer_headroom(350.0, k_expected_layer_bytes, 0.0).clears_gate);
    }

    // 6. Accumulator attribution across W in {1, 3, 5, 7}, replay vs eager, same_input, shape_mismatch.
    {
        Accumulator acc{};
        const double site_us[k_num_sites] = { 80.0, 81.0, 82.0, 4.0, 3.0, 85.0 };  // sum = 335.0 us
        const int64_t widths[4] = { 1, 3, 5, 7 };
        for (int wi = 0; wi < 4; ++wi) {
            const int64_t w = widths[wi];
            const bool replayed = (wi >= 1);
            const KernelKind kk = (w <= 3) ? KernelKind::mmvq : KernelKind::mmq_few;
            std::vector<Observation> pass_obs;
            // Layer 0: complete 6 sites, shared input ptr.
            for (int s = 0; s < k_num_sites; ++s) {
                Observation o{};
                o.layer        = 0;
                o.site         = Site(s);
                o.width        = w;
                o.width_bucket = classify_width(w);
                o.k_dim        = k_expected_k;
                o.n_rows       = k_expected_rows[s];
                o.weight_bytes = uint64_t(k_expected_rows[s]) * uint64_t(k_expected_k) / 256ull * 144ull;
                o.src1_ptr     = 0x10000ull;
                o.kernel       = kk;
                o.replayed     = replayed;
                o.gpu_us       = site_us[s] + double(wi);
                o.host_us      = replayed ? 0.0 : 12.0;
                o.has_host_us  = !replayed;
                pass_obs.push_back(o);
            }
            // Layer 1: complete 6 sites, mismatched src1_ptr on ssm_g + shape mismatch on ssm_beta.
            for (int s = 0; s < k_num_sites; ++s) {
                Observation o{};
                o.layer        = 1;
                o.site         = Site(s);
                o.width        = w;
                o.width_bucket = classify_width(w);
                o.k_dim        = k_expected_k;
                o.n_rows       = (s == int(Site::ssm_beta)) ? 64 : k_expected_rows[s];
                o.weight_bytes = uint64_t(k_expected_rows[s]) * uint64_t(k_expected_k) / 256ull * 144ull;
                o.src1_ptr     = (s == int(Site::ssm_g)) ? 0x20000ull : 0x10000ull;
                o.kernel       = kk;
                o.replayed     = replayed;
                o.gpu_us       = site_us[s] + double(wi);
                o.host_us      = replayed ? 0.0 : 12.0;
                o.has_host_us  = !replayed;
                pass_obs.push_back(o);
            }
            // Layer 2: incomplete (only 3 sites) -> must NOT count toward complete_layers.
            for (int s = 0; s < 3; ++s) {
                Observation o{};
                o.layer        = 2;
                o.site         = Site(s);
                o.width        = w;
                o.width_bucket = classify_width(w);
                o.k_dim        = k_expected_k;
                o.n_rows       = k_expected_rows[s];
                o.weight_bytes = uint64_t(k_expected_rows[s]) * uint64_t(k_expected_k) / 256ull * 144ull;
                o.src1_ptr     = 0x30000ull;
                o.kernel       = kk;
                o.replayed     = replayed;
                o.gpu_us       = site_us[s];
                pass_obs.push_back(o);
            }
            acc.record_pass(pass_obs.data(), pass_obs.size(), replayed, 500.0);
        }

        CHECK(acc.sampled_passes == 4ull);
        CHECK(acc.replayed_passes == 3ull);
        CHECK(std::fabs(acc.graph_host_us_sum - 2000.0) < 1e-6);

        for (int wi = 0; wi < 4; ++wi) {
            const auto & lw = acc.layers[wi];
            CHECK(lw.complete_layers == 2ull);
            CHECK(lw.same_input_layers == 1ull);
            const double expected_layer_us = 335.0 + 6.0 * double(wi);
            CHECK(std::fabs(lw.gpu_us_sum / double(lw.complete_layers) - expected_layer_us) < 1e-6);
            CHECK(lw.weight_bytes_sum == 2ull * k_expected_layer_bytes);

            const auto & beta_st = acc.sites[wi][int(Site::ssm_beta)];
            CHECK(beta_st.calls == 2ull);
            CHECK(beta_st.shape_mismatch == 1ull);
            CHECK(beta_st.replayed_calls == (wi >= 1 ? 2ull : 0ull));
            CHECK(beta_st.host_calls == (wi == 0 ? 2ull : 0ull));
            if (wi <= 1) {
                CHECK(beta_st.kernel_counts[int(KernelKind::mmvq)] == 2ull);
                CHECK(beta_st.kernel_counts[int(KernelKind::mmq_few)] == 0ull);
            } else {
                CHECK(beta_st.kernel_counts[int(KernelKind::mmvq)] == 0ull);
                CHECK(beta_st.kernel_counts[int(KernelKind::mmq_few)] == 2ull);
            }
        }
    }

    std::puts("OK");
    return 0;
}
"""


def parse_patch_sections(patch_text):
    """Split a unified git diff into per-file sections and validate hunk line counts."""
    sections = {}
    current_file = None
    lines = patch_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) != 4 or not parts[2].startswith("a/") or not parts[3].startswith("b/"):
                raise ValueError(f"Malformed diff header: {line}")
            current_file = parts[3][2:]
            if current_file in sections:
                raise ValueError(f"Duplicate file section: {current_file}")
            sections[current_file] = []
            i += 1
            continue
        if current_file is None:
            raise ValueError(f"Unexpected line outside diff section: {line}")
        sections[current_file].append(line)
        i += 1
    return sections


def verify_hunk_counts(file_lines):
    """Verify every unified diff hunk has exact old/new line counts."""
    hunk_count = 0
    i = 0
    while i < len(file_lines):
        m = HUNK_RE.match(file_lines[i])
        if not m:
            i += 1
            continue
        hunk_count += 1
        old_expected = 1 if m.group(2) is None else int(m.group(2))
        new_expected = 1 if m.group(4) is None else int(m.group(4))
        old_seen = 0
        new_seen = 0
        i += 1
        while i < len(file_lines):
            body = file_lines[i]
            if body.startswith("@@ ") or body.startswith("diff --git "):
                break
            if body.startswith("\\ No newline at end of file"):
                i += 1
                continue
            if body.startswith(" "):
                old_seen += 1
                new_seen += 1
            elif body.startswith("-"):
                old_seen += 1
            elif body.startswith("+"):
                new_seen += 1
            else:
                raise ValueError(f"Unexpected hunk line prefix: {body!r}")
            i += 1
        if old_seen != old_expected or new_seen != new_expected:
            raise ValueError(
                f"Hunk line mismatch: expected -{old_expected} +{new_expected}, saw -{old_seen} +{new_seen}"
            )
    return hunk_count


def extract_new_file_from_patch(file_lines):
    """Reconstruct a newly added file (--- /dev/null) from its diff section."""
    if "--- /dev/null" not in file_lines:
        raise ValueError("Expected new-file section (--- /dev/null)")
    out = []
    in_hunk = False
    for line in file_lines:
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if in_hunk and line.startswith("+"):
            out.append(line[1:])
    return "\n".join(out) + "\n"


class Kda6ProjProbePatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patch_text = PATCH_PATH.read_text(encoding="utf-8")
        cls.sections = parse_patch_sections(cls.patch_text)

    def test_patch_exists_and_exact_file_scope(self):
        self.assertTrue(PATCH_PATH.is_file(), str(PATCH_PATH))
        self.assertEqual(tuple(sorted(self.sections.keys())), EXPECTED_PATCH_FILES)
        for rel_path, lines in self.sections.items():
            hunks = verify_hunk_counts(lines)
            self.assertGreaterEqual(hunks, 1, rel_path)

    def test_public_hygiene_zero_local_paths(self):
        forbidden = (
            "/ho" + "me/",
            "/Us" + "ers/",
            "/var/" + "tmp/",
            "C:" + "\\",
        )
        for token in forbidden:
            self.assertNotIn(token, self.patch_text, f"Forbidden path token in patch: {token}")
        test_src = Path(__file__).read_text(encoding="utf-8")
        for token in forbidden:
            self.assertNotIn(token, test_src, f"Forbidden path token in test: {token}")

    def test_default_off_guard_and_cuda_graph_preservation(self):
        cu_text = "\n".join(self.sections["ggml/src/ggml-cuda/ggml-cuda.cu"])
        self.assertIn('std::getenv("K31_KDA_6PROJ_PROBE")', cu_text)
        self.assertIn('std::getenv("K31_KDA_6PROJ_PROBE_SAMPLES")', cu_text)
        self.assertIn('std::getenv("K31_KDA_6PROJ_PROBE_WARMUP")', cu_text)
        self.assertIn("failing closed OFF", cu_text)
        self.assertIn("cudaEventRecordWithFlags", cu_text)
        self.assertIn("cudaEventRecordExternal", cu_text)
        self.assertIn("const bool   kda_probe_on  = kda_probe_cfg.enabled;", cu_text)
        self.assertIn("if (kda_probe_on)", cu_text)
        self.assertIn("[K31-KDA-6PROJ-PROBE-SUMMARY]", cu_text)
        self.assertIn("[K31-KDA-6PROJ-PROBE-SITE]", cu_text)
        self.assertIn("[K31-KDA-6PROJ-PROBE-LAYER]", cu_text)

    def test_decision_thresholds_match_dense_audit(self):
        self.assertTrue(DENSE_RESULTS_PATH.is_file(), str(DENSE_RESULTS_PATH))
        results = json.loads(DENSE_RESULTS_PATH.read_text(encoding="utf-8"))
        kda_six = results["families"]["kda_six"]
        ex_shared_bytes = sum(owner["ex_shared_B"] for owner in results["owners"])
        self.assertEqual(kda_six["ops"], 414)
        self.assertEqual(kda_six["payload_B"], 13_736_798_208)
        self.assertAlmostEqual(kda_six["payload_B"] / 1e9, 13.737, places=3)
        self.assertEqual(ex_shared_bytes, 30_834_808_832)
        self.assertAlmostEqual(100.0 * kda_six["payload_B"] / ex_shared_bytes, 44.55, places=2)
        sens = results["six_site_sensitivity"]
        self.assertAlmostEqual(sens["need_us_per_kda"], 55.89, places=2)
        self.assertAlmostEqual(sens["threshold_current_fraction_if_new_is_peak"], 0.7856, places=4)

        # Cross-check exact constants inside the patch header match the frozen audit.
        header_text = extract_new_file_from_patch(self.sections["ggml/src/ggml-cuda/k31-kda-6proj-probe.hpp"])
        self.assertIn("13736798208ull", header_text)
        self.assertIn("30834808832ull", header_text)
        self.assertIn("55.89", header_text)
        self.assertIn("0.7856", header_text)

    def test_extracted_header_compiles_and_passes_strict_unit_harness(self):
        header_text = extract_new_file_from_patch(self.sections["ggml/src/ggml-cuda/k31-kda-6proj-probe.hpp"])
        cxx = os.environ.get("CXX", "c++")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "k31-kda-6proj-probe.hpp").write_text(header_text, encoding="utf-8")
            driver = tmp_dir / "harness.cpp"
            binary = tmp_dir / "harness"
            driver.write_text(CPP_HARNESS, encoding="utf-8")
            compile_cmd = [
                cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
                f"-I{tmp_dir}", str(driver), "-o", str(binary),
            ]
            comp = subprocess.run(compile_cmd, text=True, capture_output=True)
            self.assertEqual(comp.returncode, 0, f"Compile failed:\n{comp.stderr}")
            self.assertEqual(comp.stderr, "", f"Unexpected compiler warnings:\n{comp.stderr}")
            run = subprocess.run([str(binary)], text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, f"Harness failed:\n{run.stderr}")
            self.assertEqual(run.stdout.strip(), "OK")


if __name__ == "__main__":
    unittest.main()
