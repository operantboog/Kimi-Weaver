"""CPU-only checks of the default-off heterogeneous runtime (k31_heterogeneous_runtime.hpp).

Builds tests/hetero-runtime-fixture.cpp with AddressSanitizer and UndefinedBehaviorSanitizer,
runs its unit mode, then replays generated traces through the fixture and through the Python
twin scripts/kimi-hetero-replay.py and requires byte-equal event logs and equal exit codes:
band assignment, slot allocation, cold bytes, every admission and eviction, and every layer's
per-rank schedule, at W in {1, 3, 5, 7}. No GPU, no model files, no network.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPT = ROOT / "scripts" / "kimi-hetero-replay.py"
FIXTURE = HERE / "hetero-runtime-fixture.cpp"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}


def load_replay():
    spec = importlib.util.spec_from_file_location("kimi_hetero_replay", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HeteroRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rp = load_replay()
        cls.tmp = tempfile.mkdtemp(prefix="hetero-rt-")
        cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
        if cxx is None:
            raise unittest.SkipTest("no C++ compiler")
        cls.tool = os.path.join(cls.tmp, "hetero-runtime-fixture")
        subprocess.run([cxx, "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                        "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-pthread",
                        "-I" + str(ROOT / "csrc"), str(FIXTURE), "-o", cls.tool], check=True, env=ENV)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def replay_both(self, ptext, ttext):
        got, code = self.rp.run_tool(self.tool, ptext, ttext, self.tmp)
        log, pcode, _ = self.rp.replay_text(ptext, ttext)
        return got, code, log, pcode

    def test_unit_mode(self):
        done = subprocess.run([self.tool], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV)
        out = done.stdout.decode()
        self.assertEqual(done.returncode, 0, out[-2000:])
        self.assertRegex(out, r"\b\d+ checks, 0 failed\b")

    def test_parity_widths_and_tiers(self):
        recipes = ("kmul30-mqr-all3q2q3-62", "kmul24-mqr-all3q2q3-70", "kmul30-mqr-mxdown62", "kmul30-mqr-all3q3-62", "uniform-iq2")
        runs = 0
        for w in (1, 3, 5, 7):
            for wl in ("stress", "heavy"):
                alpha, reuse = self.rp.WORKLOADS[wl]
                ttext = self.rp.make_trace("zipf", w, 2, 100 + w, alpha_milli=alpha, reuse_ppm=reuse)
                for name in recipes:
                    got, code, log, pcode = self.replay_both(self.rp.recipe_text(name), ttext)
                    self.assertEqual((code, got), (pcode, log), f"{name} W={w} {wl}")
                    self.assertTrue(log.startswith("P ok="), log[:200])
                    runs += 1
        self.assertEqual(runs, 40)

    def test_parity_rollback_exclusion_uniform(self):
        ptext = self.rp.recipe_text("kmul30-mqr-all3q2q3-62")
        for kind, fail, excl in (("zipf", 250000, ((5, 3), (77, 0))), ("uniform", 0, ()), ("zipf", 1000000, ())):
            ttext = self.rp.make_trace(kind, 7, 2, 9, fail_ppm=fail, excluded=excl)
            got, code, log, pcode = self.replay_both(ptext, ttext)
            self.assertEqual((code, got), (pcode, log), kind)
            steps = [line for line in log.split("\n") if line.startswith("S ")]
            self.assertEqual(len(steps), 2)
            if fail == 1000000:
                self.assertTrue(all(" committed=0 " in s and " evicted=0 " in s for s in steps), steps)

    def test_profile_refusals_match(self):
        good = self.rp.recipe_text("kmul30-mqr-all3q2q3-62")
        ttext = self.rp.make_trace("zipf", 1, 1, 1)
        bad = (
            ("kmul_end=30", "kmul_end=31", "KMUL band must end at layer 30"),
            ("mqr=31-61", "mqr=30-61", "MQR band overlaps the KMUL band"),
            ("all3_start=62", "all3_start=61", "start at layer 62 or later"),
            ("mxdown_start=off", "mxdown_start=62", "mixed-Down and Late-All3 bands overlap"),
            ("card_floor_B=536870912", "card_floor_B=536870911", "card floor is below 512 MiB"),
            ("experts=616", "experts=0616", "not a canonical decimal"),
            ("experts=616", "experts=616\nexperts=616", "given twice"),
            ("matryoshka_12s=1", "matryoshka_12s=0", "MATRYOSHKA_12S"),
        )
        for old, new, why in bad:
            self.assertIn(old, good)
            got, code, log, pcode = self.replay_both(good.replace(old, new, 1), ttext)
            self.assertEqual((code, got), (pcode, log), new)
            self.assertNotEqual(code, 0)
            self.assertIn(why, log)

    def test_host_gates_refuse_with_plan(self):
        good = self.rp.recipe_text("kmul30-mqr-all3q2q3-62")
        ttext = self.rp.make_trace("zipf", 1, 1, 1)
        for old, new in (("swap_total_B=0", "swap_total_B=1"), ("mem_available_B=520239550464", "mem_available_B=100000000000")):
            got, code, log, pcode = self.replay_both(good.replace(old, new, 1), ttext)
            self.assertEqual((code, got), (pcode, log), new)
            self.assertTrue(log.startswith("P ok=0 refused=1"), log[:120])

    def test_card_refusals_match_before_the_layout(self):
        good = self.rp.recipe_text("kmul30-mqr-all3q2q3-62")
        ttext = self.rp.make_trace("zipf", 1, 1, 1)
        pools = "card_pool_B=9961472000,10252976128,9177137152,"
        cases = (
            (pools + "4199546880", pools + "110100479", "R plan a card would have less than its floor free", " r3=0/0/0:0:536870911:0 "),
            ("dynamic=4,4,4,4,4,4,4,4,4,4,4,4", "dynamic=4,4,4,4,4,4,4,4,4,4,4,400", "R plan the dynamic slots alone do not fit the rank", " r3=0/0/0:0:536870912:0 "),
            (pools + "4199546880", pools + "1099511627776", "R plan a card's headroom is outside +-2^40 bytes", " r3=0/0/0:0:0:0 "),
        )
        for old, new, why, rank3 in cases:
            self.assertIn(old, good)
            got, code, log, pcode = self.replay_both(good.replace(old, new, 1), ttext)
            self.assertEqual((code, got), (pcode, log), new)
            self.assertEqual(code, 4)
            self.assertTrue(log.startswith("P ok=0 refused=1"), log[:120])
            self.assertIn(rank3, log.split("\n")[0])
            self.assertIn(why, log)

    def test_pin_cap_refuses_late_all3_wide_formats_at_62(self):
        for name in ("kmul30-mqr-all3q2mx-62", "kmul30-mqr-all3q3-62"):
            log, code, _ = self.rp.replay_text(self.rp.recipe_text(name), self.rp.make_trace("zipf", 1, 1, 1))
            self.assertNotEqual(code, 0)
            self.assertTrue(log.startswith("P ok=0 refused=1"), log[:120])


if __name__ == "__main__":
    unittest.main()
