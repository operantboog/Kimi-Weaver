"""v0.16: the release patches stack on the v0.15 source, and the profile sets every new switch. No CUDA."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
V015 = ("kimi-cold-bw-scale-gpu3", "kimi-enq-fusion", "kimi-prefill-overlap", "kimi-prefill-chunked-ar")
# kimi-dense-blackwell-engine contains kimi-prefill-wide; never apply both.
V016 = ("kimi-dense-blackwell-engine", "kimi-prefill-seen-table")
SWITCHES = {
    "TENSOR_SPLIT": "0,0,0,1", "K31_STRATA_PREFILL_WIDE": "1", "K31_STRATA_PREFILL_PREFETCH_SLOTS": "120",
    "K31_STRATA_PREFILL_PREFETCH_SLOTS_SM120": "150", "K31_STRATA_PREFILL_SM120_SPEED": "1.4",
    "K31_STRATA_PREFILL_ISLAND_AR": "1", "K31_STRATA_PREFILL_GPU_ONLY": "1", "K31_STRATA_SHEXP_OVERLAP": "1",
    "K31_STRATA_PARALLEL_LAUNCH": "1", "K31_RES_MIX_SPLIT": "1",
}


class Release(unittest.TestCase):
    def test_engine_patches_stack(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(ROOT / "csrc/k31_strata_backend.cu", tmp)
            for name in V015 + V016:
                with self.subTest(patch=name):
                    r = subprocess.run(["patch", "-p1", "-f", "-F0", "-i", str(ROOT / f"patches/{name}.patch")],
                                       cwd=tmp, capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            text = (Path(tmp) / "k31_strata_backend.cu").read_text()
            for name in ("PREFILL_WIDE", "PREFILL_SEEN_FILE", "PARALLEL_LAUNCH", "PREFILL_ISLAND_AR"):
                self.assertIn(f'"K31_STRATA_{name}"', text)

    def test_profile(self):
        path = ROOT / "scripts/env-blackwell-pro6000-v0.16.sh"
        out = subprocess.run(["bash", "-c", 'set -a; . "$0"; env', str(path)], capture_output=True, text=True,
                             check=True, env={"PATH": "/usr/bin:/bin"}).stdout
        env = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        for key, value in SWITCHES.items():
            self.assertEqual(env.get(key), value, key)


if __name__ == "__main__":
    unittest.main()
