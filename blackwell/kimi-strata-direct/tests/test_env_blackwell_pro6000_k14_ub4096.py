"""Offline tests of scripts/env-blackwell-pro6000-k14-ub4096.sh: it is the stage-K14 profile with only the ub4096
changes, it is clean, and launch.sh's prefill profile, reserve, checkpoint and server-command regions accept it and
give -ub 4096 -b 4096 (run in bash with CUDA hidden; no GPU, no model)."""
from pathlib import Path
import importlib.util
import re
import shutil
import subprocess
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO = SCRIPTS.parents[1]
PROFILE = SCRIPTS / "env-blackwell-pro6000-k14-ub4096.sh"
BASE = SCRIPTS / "env-blackwell-pro6000-k14.sh"
LAUNCH = SCRIPTS / "launch.sh"
BUDGET = REPO / "review" / "kimi-launch-sm120" / "ub_budget.py"
BASH = shutil.which("bash") or "/bin/bash"

# what ub4096 changes or adds relative to env-blackwell-pro6000-k14.sh
CHANGED = {
    "UBATCH_SIZE": "4096", "BATCH_SIZE": "4096",
    "K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER": "48",
    "K31_STRATA_RESERVE_GPU0_MB": "2190", "K31_STRATA_RESERVE_GPU1_MB": "2220",
    "K31_STRATA_RESERVE_GPU2_MB": "2220", "K31_STRATA_RESERVE_GPU3_MB": "7380",
}
ADDED = {
    "K31_PREFILL_PROFILE": "ub4096", "K31_ALLOW_LARGE_UBATCH": "1", "K31_STRATA_MAX_PREFILL": "4096",
    "K31_PREFIX_CKPT_MIN_STEP": "8192",
}


def assignments(text):
    return dict(re.findall(r"^([A-Z][A-Z0-9_]*)=(\S*)$", text, re.M))


def between(text, start, end):
    assert text.count(start) == 1, start
    begin = text.index(start)
    return text[begin:text.index(end, begin) + len(end)]


def budget():
    spec = importlib.util.spec_from_file_location("ub_budget", BUDGET)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Profile(unittest.TestCase):
    def setUp(self):
        self.text = PROFILE.read_text()

    def test_it_is_the_stage_k14_profile_with_only_the_ub4096_changes(self):
        base = assignments(BASE.read_text())
        want = {**base, **CHANGED, **ADDED}
        self.assertEqual(assignments(self.text), want)
        self.assertEqual(set(CHANGED) - set(base), set(), "a changed key must exist in the base profile")
        self.assertEqual(set(ADDED) & set(base), set(), "an added key must be new")
        code = [ln for ln in self.text.splitlines() if ln.strip() and not ln.startswith("#")]
        self.assertEqual(len(code), len(want), "every line that runs is one plain assignment")

    def test_reserves_are_the_launcher_floors_and_the_budget_floors(self):
        launch = LAUNCH.read_text()
        m = re.search(r"^        ub4096\) k31_pu_floor=\((\d+) (\d+) (\d+) (\d+)\);", launch, re.M)
        self.assertIsNotNone(m)
        mine = [int(assignments(self.text)[f"K31_STRATA_RESERVE_GPU{r}_MB"]) for r in range(4)]
        self.assertEqual(mine, [int(x) for x in m.groups()])
        self.assertEqual(mine, budget().floors()[4096])

    def test_budget_fits_this_profile(self):
        b = budget()
        row = b.project((12, 12, 13, 63), 4096, 48, reserve=[int(assignments(self.text)[f"K31_STRATA_RESERVE_GPU{r}_MB"]) for r in range(4)])
        self.assertTrue(row["fits"], row)
        self.assertGreaterEqual(min(row["free_mib"]), 1000)
        self.assertLessEqual(row["mapping_gib"], 428)
        self.assertGreaterEqual(row["host_free_ckpt_full_gib"], 19)

    def test_hygiene(self):
        self.assertTrue(self.text.isascii())
        for bad in ("/" + "home/", "/" + "Users/", "/var/" + "tmp/", r"\.gem" + "ini", "anti" + "gravity", "gm" + "ail",
                    r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-", r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"):
            self.assertIsNone(re.search(bad, self.text, re.I), bad)
        self.assertNotIn("K31_GUARD_CUDA_UUIDS=", "\n".join(ln for ln in self.text.splitlines() if not ln.startswith("#")))
        self.assertNotIn("K31_STRATA_DIRECT_COLD_INDEX=", self.text)

    def test_sources_with_set_a_and_exports_every_value(self):
        done = subprocess.run([BASH, "-c", 'set -euo pipefail; set -a; . "$1"; set +a; env', "_", str(PROFILE)],
                              env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        env = dict(ln.split("=", 1) for ln in done.stdout.splitlines() if "=" in ln)
        for key, value in assignments(self.text).items():
            self.assertEqual(env.get(key), value, key)


class Launcher(unittest.TestCase):
    """The launcher regions that read the profile, in launcher order, with stand-ins for what the machine gives."""

    def run_regions(self, **after):
        launch = LAUNCH.read_text()
        prof = between(launch, "# ---- K31 PREFILL-UB MATRY BEGIN", "# ---- K31 PREFILL-UB MATRY END ----\n")
        order = between(launch, "# ---- K31 DEVICE-ORDER PIN BEGIN",
                        'echo "[GPU Order] ${N_VISIBLE_GPUS} CUDA ranks: ${CUDA_VISIBLE_DEVICES}; projector=${MMPROJ_DEVICE}; DSpark=${DRAFT_DEVICE}"\n')
        reserves = between(launch, 'export K31_STRATA_MAX_PREFILL="${K31_STRATA_MAX_PREFILL:-4096}"\n',
                           "# ---- K31 PREFILL-UB RESERVES END ----\n")
        reserves = reserves.replace(between(reserves, "# ---- K31 SM120 MM-FLOOR BEGIN", "# ---- K31 STAGE-K11 RESERVES END ----\n"), "")
        ckpt = between(launch, "# ---- K31 SM120 CKPT-STEP BEGIN", "# ---- K31 SM120 CKPT-STEP END ----\n")
        server = between(launch, "SERVER_CMD=(\n", "# ---- K31 SM120 UB-BATCH END ----\n")
        after = "".join(f"export {k}={v}\n" for k, v in after.items())   # the caller's values over the profile's
        script = ('set -euo pipefail; set -a; . "$1"; set +a; K31_MODE=regular; K31_STRATA_MATRYOSHKA_12S=1\n' + after +
                  'k31_optin_fail() { echo "[FATAL] $*" >&2; exit 1; }\n' + prof +
                  'N_PARALLEL=1; TOTAL_CTX=$(( CTX_PER_AGENT * N_PARALLEL )); UBATCH_SIZE="${UBATCH_SIZE:-512}"; CTX_KV_EXTRA_MB=0\n'
                  + order + reserves + ckpt +
                  'SPEC_ARGS=(); CTRL_AFFINITY_ARGS=(); TS_ARGS=(-ts "${TENSOR_SPLIT}"); SPEC_TYPE=ngram-mod,draft-dspark\n'
                  + server + 'printf "CMD %s\\n" "${SERVER_CMD[*]}"; echo "MAX_PREFILL=${K31_STRATA_MAX_PREFILL}"\n')
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "K31_GUARD_CUDA_UUIDS": "GPU-a,GPU-b,GPU-c,GPU-d",
               "K31_GPU_TEARDOWN_MARKER": "marker", "LLAMA_SRC": "/nonexistent", "SHARD_01": "s.gguf", "MMPROJ": "m.gguf",
               "LM_MODE": "mmap", "KV_TYPE_K": "f16", "KV_TYPE_V": "f16", "LLAMA_CACHE_RAM_MIB": "8192",
               "LLAMA_CTX_CHECKPOINTS": "32", "ANCHOR_DIR": "slots", "SERVER_PORT": "8084", "SPLIT_MODE": "layer"}
        return subprocess.run([BASH, "-c", script, "_", str(PROFILE)], env=env, capture_output=True, text=True)

    def test_the_launcher_accepts_it_and_runs_4096_token_batches(self):
        done = self.run_regions()
        self.assertEqual(done.returncode, 0, done.stderr)
        out = done.stdout
        self.assertIn("[Prefill profile] ub4096 opened by K31_ALLOW_LARGE_UBATCH=1: -b 4096, K31_STRATA_MAX_PREFILL=4096", out)
        self.assertIn("[Prefill profile] ub4096: -ub 4096 -b 4096, draft -ub 256, context 163840, cold payload left to the engine's 428-GiB cap, "
                      "floors 2190 2220 2220 7380 MiB: no reserve raised", out)
        self.assertIn("[Prefix checkpoints] --checkpoint-min-step 8192", out)
        cmd = re.search(r"^CMD (.*)$", out, re.M).group(1)
        self.assertIn(" -ub 4096 -b 4096 ", cmd)
        self.assertIn(" --checkpoint-min-step 8192 ", cmd)
        self.assertTrue(cmd.endswith(" --spec-draft-n-ubatch 256"), cmd)
        self.assertIn("MAX_PREFILL=4096", out)

    def test_without_the_cap_from_the_pin_it_is_refused(self):
        done = self.run_regions(K31_STRATA_PAYLOAD_CAP_FROM_PIN="0")
        self.assertEqual(done.returncode, 1)
        self.assertIn("needs K31_STRATA_PAYLOAD_CAP_FROM_PIN=1", done.stderr)


if __name__ == "__main__":
    unittest.main()
