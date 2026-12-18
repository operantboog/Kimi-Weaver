"""Offline tests of scripts/env-blackwell-pro6000-k14.sh: its values, its hygiene, and that launch.sh's GPU order,
projector and reserve-policy regions accept it (run in bash with CUDA hidden; no GPU, no model)."""
from pathlib import Path
import re
import shutil
import subprocess
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PROFILE = SCRIPTS / "env-blackwell-pro6000-k14.sh"
LAUNCH = SCRIPTS / "launch.sh"
BASH = shutil.which("bash") or "/bin/bash"

WANT = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "TENSOR_SPLIT": "12,12,13,63", "CTX_PER_AGENT": "163840", "UBATCH_SIZE": "2048", "BATCH_SIZE": "2048",
    "K31_MMPROJ_DEVICE": "CUDA3", "K31_DRAFT_DEVICE": "CUDA3",
    "K31_STRATA_MIXED_ARENA": "1", "K31_STRATA_TIER_B_STRIPES": "6", "K31_STRATA_DIRECT_FULL_SEEDS": "1",
    "K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER": "4",
    "K31_STRATA_AUTO_SHARE": "0", "K31_STRATA_CPU_SHARE": "0.08", "K31_STRATA_ROUTE_PRIOR": "0.07",
    "K31_ENABLE_SPARSE_Q8_MLA": "1", "K31_RES_MIX_FUSED": "1", "K31_STRATA_PREFILL_DMA_CE": "1",
    "K31_STRATA_COLD_BALANCE": "1", "K31_STRATA_HETERO_HOT_BW": "1",
    "K31_STRATA_RESERVE_POLICY": "2", "K31_STRATA_RESERVE_GPU0_MB": "2350", "K31_STRATA_RESERVE_GPU1_MB": "2190",
    "K31_STRATA_RESERVE_GPU2_MB": "2000", "K31_STRATA_RESERVE_GPU3_MB": "7000",
    "LLAMA_DSPARK_PHASE_ADAPT": "0", "LLAMA_DSPARK_THINK_MAX_K": "6", "LLAMA_DSPARK_ANSWER_MAX_K": "6",
    "LLAMA_DSPARK_MOE_COST_RATIO": "0.15",
    "K31_STRATA_PAYLOAD_CAP_FROM_PIN": "1", "K31_STRATA_PIN_GIB": "428", "K31_KDA_STATE_CODEC": "1",
    "K31_STRATA_ADAPTIVE_CACHE": "1", "K31_STRATA_ADAPTIVE_PREFETCH": "1", "K31_STRATA_HOT_IQ2_V3": "1",
    # not in the brief's list: reserve policy 2 is refused without them (launch.sh)
    "K31_STRATA_FABLE_K1": "1", "K31_GPU_HEADLESS": "1",
}


def assignments(text):
    return dict(re.findall(r"^([A-Z][A-Z0-9_]*)=(\S*)$", text, re.M))


def between(text, start, end):
    assert text.count(start) == 1, start
    begin = text.index(start)
    return text[begin:text.index(end, begin) + len(end)]


class Profile(unittest.TestCase):
    def setUp(self):
        self.text = PROFILE.read_text()

    def test_values_are_the_brief_and_nothing_else(self):
        self.assertEqual(assignments(self.text), WANT)
        code = [ln for ln in self.text.splitlines() if ln.strip() and not ln.startswith("#")]
        self.assertEqual(len(code), len(WANT), "every line that runs is one plain assignment")

    def test_hygiene(self):
        self.assertTrue(self.text.isascii())
        # split so this file does not name what it looks for
        for bad in ("/" + "home/", "/" + "Users/", "/var/" + "tmp/", r"\.gem" + "ini", "anti" + "gravity", "gm" + "ail",
                    r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-", r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"):
            self.assertIsNone(re.search(bad, self.text, re.I), bad)
        self.assertNotIn("K31_GUARD_CUDA_UUIDS=", "\n".join(ln for ln in self.text.splitlines() if not ln.startswith("#")))
        self.assertNotIn("K31_STRATA_DIRECT_COLD_INDEX=", self.text)

    def test_sources_with_set_a_and_exports_every_value(self):
        done = subprocess.run([BASH, "-c", 'set -euo pipefail; set -a; . "$1"; set +a; env', "_", str(PROFILE)],
                              env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stderr, "")
        env = dict(ln.split("=", 1) for ln in done.stdout.splitlines() if "=" in ln)
        for key, value in WANT.items():
            self.assertEqual(env.get(key), value, key)

    def test_launch_gpu_order_projector_and_reserve_policy_accept_it(self):
        launch = LAUNCH.read_text()
        order = between(launch, "# ---- K31 DEVICE-ORDER PIN BEGIN",
                        'echo "[GPU Order] ${N_VISIBLE_GPUS} CUDA ranks: ${CUDA_VISIBLE_DEVICES}; projector=${MMPROJ_DEVICE}; DSpark=${DRAFT_DEVICE}"\n')
        reserves = between(launch, 'export K31_STRATA_MAX_PREFILL="${K31_STRATA_MAX_PREFILL:-4096}"\n',
                           "# What the engine does with a reserve it is given")
        show = ('echo "mmproj=${MMPROJ_DEVICE} draft=${DRAFT_DEVICE} policy=${RESERVE_POLICY} '
                'given=${RESERVES_GIVEN} draft_dev=${K31_STRATA_DRAFT_DEV}"\n')
        script = ('set -euo pipefail; set -a; . "$1"; set +a; N_PARALLEL=1; TOTAL_CTX=$(( CTX_PER_AGENT * N_PARALLEL ))\n'
                  + order + reserves + "\n" + show)

        def go(**extra):
            env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "K31_GUARD_CUDA_UUIDS": "GPU-a,GPU-b,GPU-c,GPU-d",
                   "K31_GPU_TEARDOWN_MARKER": "marker", **extra}
            return subprocess.run([BASH, "-c", script, "_", str(PROFILE)], env=env, capture_output=True, text=True)

        done = go()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("mmproj=CUDA3 draft=CUDA3 policy=2 given=4 draft_dev=3", done.stdout)
        self.assertIn("[GPU Order] 4 CUDA ranks", done.stdout)
        done = go(K31_GPU_TEARDOWN_MARKER="")
        self.assertEqual(done.returncode, 1)
        self.assertIn("Reserve policy 2 needs", done.stderr)


if __name__ == "__main__":
    unittest.main()
