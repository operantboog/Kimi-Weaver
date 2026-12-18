"""CPU-only checks of the live heterogeneous planner (k31_hetero_live_bridge.hpp).

Builds tests/hetero-live-bridge-fixture.cpp with AddressSanitizer and UndefinedBehaviorSanitizer,
runs its unit mode, then tunes (A) captures in the engine's D line form through the fixture and
through the Python twin scripts/kimi-hetero-tune.py and requires byte-equal text and equal exit
codes. The #154 trace of a capture must equal kimi-hetero-replay.py `demand`'s; every certified
env file must pass main's own launcher opt-in block; every certified profile must replay through
#154. No GPU, no model files, no network.
"""
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TUNE = ROOT / "scripts" / "kimi-hetero-tune.py"
REPLAY = ROOT / "scripts" / "kimi-hetero-replay.py"
LAUNCH = ROOT / "scripts" / "launch.sh"
FIXTURE = HERE / "hetero-live-bridge-fixture.cpp"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

POOLS = """# (A) a 131,072-cell snapshot
ctx_cells=131072
matryoshka_12s=1
card_total_B=25769803776,25769803776,25769803776,25769803776
card_free_B=1073741824,1073741824,1073741824,1073741824
card_hot_B=9663676416,9663676416,8589934592,4294967296
card_reserve_B=0,0,0,0
card_floor_B=536870912
mem_available_B=520239550464
other_pending_B=22396248064
live_mem_available_B=40802189312
swap_total_B=0
swap_free_B=0
host_floor_B=20401094656
pin_cap_B=458487758848
resident_already_B=0
link_Bps=23592960000,23592960000,23592960000,23592960000
device_read_Bps=900000000000
"""
SIDECARS = """mul1=1-30:/srv/k31/mul1.k31mul
mxdown=62-92:/srv/k31/mxdown.k31mxd
all3_q2_q2_q3=62-92:/srv/k31/all3-q2q2q3.k31la3
all3_q2_q2_mxfp4=72-92:/srv/k31/all3-q2q2mx.k31la3
all3_q3_q3_q3=80-92:/srv/k31/all3-q3.k31la3
mqr_patch=/srv/k31/mqr.k31mqr
mqr_sha256=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
"""


def load_tune():
    name = "kimi_hetero_tune"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, TUNE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def with_key(text, key, value):
    return re.sub(rf"^{key}=.*$", f"{key}={value}", text, count=1, flags=re.M)


class HeteroLivePlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tp = load_tune()
        cls.tmp = tempfile.mkdtemp(prefix="hetero-live-")
        cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
        if cxx is None:
            raise unittest.SkipTest("no C++ compiler")
        cls.tool = os.path.join(cls.tmp, "hetero-live-bridge-fixture")
        subprocess.run([cxx, "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-fsanitize=address,undefined",
                        "-fno-sanitize-recover=all", "-pthread", f"-I{ROOT / 'csrc'}", str(FIXTURE), "-o", cls.tool], check=True, env=ENV)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def write(self, name, text):
        path = os.path.join(self.tmp, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def both(self, demand, pools=POOLS, sidecars=SIDECARS, phase="verify", max_steps=0, tag="x"):
        paths = [self.write(f"{tag}-{n}.txt", t) for n, t in (("demand", demand), ("pools", pools), ("sidecars", sidecars))]
        cc = subprocess.run([self.tool, "--tune", *paths, phase, str(max_steps), "4"], stdout=subprocess.PIPE, env=ENV, text=True)
        py = subprocess.run([sys.executable, "-B", str(TUNE), "tune", *paths, "--phase", phase, "--max-steps", str(max_steps)],
                            stdout=subprocess.PIPE, env=ENV, text=True)
        self.assertEqual(cc.stdout, py.stdout, tag)
        self.assertEqual(cc.returncode, py.returncode, tag)
        return py.stdout, py.returncode

    def test_fixture_unit_checks(self):
        done = subprocess.run([self.tool], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV, text=True)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:])
        self.assertRegex(done.stdout, r"\n?\d+ checks, 0 failed\n$")

    def test_tuner_parity_across_captures_and_boxes(self):
        tp = self.tp
        cases = [
            ("base", tp.synth(2, 24, 5), POOLS, SIDECARS, "verify", 0),
            ("wide", tp.synth(2, 60, 8), POOLS, SIDECARS, "verify", 0),
            ("capped", tp.synth(4, 20, 3), POOLS, SIDECARS, "verify", 2),
            ("no-12s", tp.synth(2, 24, 6), with_key(POOLS, "matryoshka_12s", "0"), SIDECARS, "verify", 0),
            ("bare", tp.synth(2, 24, 7), POOLS, "", "verify", 0),
            ("tight-host", tp.synth(2, 24, 5), with_key(POOLS, "mem_available_B", str(400 << 30)), SIDECARS, "verify", 0),
            ("no-host", tp.synth(2, 24, 5), with_key(POOLS, "mem_available_B", str(200 << 30)), SIDECARS, "verify", 0),
            ("slow-link", tp.synth(2, 24, 5), with_key(POOLS, "link_Bps", "2000000000,23592960000,23592960000,8000000000"), SIDECARS, "verify", 0),
            ("prefill", tp.synth(2, 24, 5).replace("\tverify\t", "\tprefill\t"), POOLS, SIDECARS, "prefill", 0),
        ]
        seen = {}
        for tag, demand, pools, sidecars, phase, cap in cases:
            text, code = self.both(demand, pools, sidecars, phase, cap, tag)
            seen[tag] = (text, code)
            self.assertTrue(text.startswith(tp.HEADER), tag)
        self.assertEqual(seen["base"][1], 0)
        self.assertIn("T candidates=60 replayed=30 ", seen["base"][0])
        self.assertIn("steps=2 ", seen["capped"][0])
        self.assertIn("T candidates=30 replayed=30 ", seen["no-12s"][0])
        self.assertIn("T candidates=3 replayed=3 ", seen["bare"][0])
        self.assertEqual(seen["no-host"][1], 3)
        self.assertIn("frontier=0 certified=0", seen["no-host"][0])
        frontier = [line.split()[2] for line in seen["tight-host"][0].splitlines() if line.startswith("F ")]
        self.assertTrue(frontier and all(f.startswith("kmul30-") for f in frontier))

    def test_refusals_are_the_same_line_and_code(self):
        good = self.tp.synth(1, 8, 2)
        bad = [
            ("d14", good.replace("\t0\t0\t12\n", "\t0\t12\n", 1), POOLS, SIDECARS, "R demand a D line does not have 14 fields"),
            ("dform", good.replace("\tverify\t0\t1\t", "\tverify\t0\t93\t", 1), POOLS, SIDECARS, "R demand a D line has a field out of its form"),
            ("tail", good[:-1], POOLS, SIDECARS, "R demand the demand trace ends inside a line"),
            ("unknown", "Q\n" + good, POOLS, SIDECARS, "R demand an unknown line in the demand trace"),
            ("hole", "".join(l + "\n" for l in good.splitlines() if "\tverify\t0\t40\t" not in l), POOLS, SIDECARS,
             "R demand a step of the demand trace has a layer with no expert"),
            ("ctx", good, with_key(POOLS, "ctx_cells", "139264"), SIDECARS, "R pools the pools were not taken at 131,072 cells"),
            ("floor", good, with_key(POOLS, "card_free_B", "1073741824,536870911,1073741824,1073741824"), SIDECARS,
             "R pools a card has less free memory than the floor now"),
            ("ram", good, with_key(POOLS, "live_mem_available_B", str((19 << 30) - 1)), SIDECARS, "R pools host MemAvailable is below the floor now"),
            ("swap", good, with_key(with_key(POOLS, "swap_total_B", "8589934592"), "swap_free_B", "8589930496"), SIDECARS, "R pools swap is in use"),
            ("mxstart", good, POOLS, "mxdown=61-92:/srv/k31/m\n", "R sidecars a value is not canonical or not in its range"),
            ("mqr", good, POOLS, "mqr_patch=/srv/k31/q\n", "R sidecars mqr_patch and mqr_sha256 go together"),
        ]
        for tag, demand, pools, sidecars, line in bad:
            text, code = self.both(demand, pools, sidecars, tag=tag)
            self.assertEqual((text, code), (line + "\n", 2), tag)

    def test_trace_matches_the_154_demand_reader(self):
        demand = self.write("trace-demand.txt", self.tp.synth(3, 30, 9) + "R\t0\t0.125000000\n")
        mine = subprocess.run([sys.executable, "-B", str(TUNE), "trace", demand], stdout=subprocess.PIPE, env=ENV, text=True, check=True).stdout
        cc = subprocess.run([self.tool, "--trace", demand], stdout=subprocess.PIPE, env=ENV, text=True, check=True).stdout
        theirs = subprocess.run([sys.executable, "-B", str(REPLAY), "demand", demand, "--phase", "verify"], stdout=subprocess.PIPE, env=ENV,
                                text=True, check=True).stdout
        self.assertEqual(mine, theirs)
        self.assertEqual(cc, theirs)

    def test_certified_profiles_launch_and_replay(self):
        side = os.path.join(self.tmp, "side")
        os.makedirs(side, exist_ok=True)
        sidecars = SIDECARS.replace("/srv/k31", side)
        for name in ("mul1.k31mul", "mxdown.k31mxd", "all3-q2q2q3.k31la3", "all3-q2q2mx.k31la3", "all3-q3.k31la3", "mqr.k31mqr"):
            Path(side, name).write_bytes(b"\0")
        paths = [self.write(f"launch-{n}.txt", t) for n, t in (("demand", self.tp.synth(2, 24, 4)), ("pools", POOLS), ("sidecars", sidecars))]
        out = os.path.join(self.tmp, "profiles")
        done = subprocess.run([sys.executable, "-B", str(TUNE), "tune", *paths, "--out-dir", out, "--tool", self.tool], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, env=ENV, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        envs = sorted(Path(out).glob("*.env"))
        self.assertEqual(len(envs), done.stdout.count("certified=1"))
        # main's launcher opt-in block, from its helpers to the demand trace check, run as bash runs it.
        text = LAUNCH.read_text()
        block = text[text.index("k31_optin_fail() {"):text.index('if [[ -n "${K31_STRATA_DEMAND_TRACE+x}" ]]; then')]
        trace = self.write("trace.txt", subprocess.run([sys.executable, "-B", str(TUNE), "trace", paths[0]], stdout=subprocess.PIPE, env=ENV,
                                                       text=True, check=True).stdout)
        for env_file in envs:
            run = subprocess.run(["bash", "-c", 'set -euo pipefail; set -a; . "$1"; set +a; SCRIPT_DIR=/nonexistent\n' + block + "\necho launcher-ok",
                                  "k6", str(env_file)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV, text=True)
            self.assertEqual(run.returncode, 0, (env_file.name, run.stdout))
            self.assertTrue(run.stdout.endswith("launcher-ok\n"), env_file.name)
            self.assertIsNone(self.tp.env_refusal("".join(l + "\n" for l in env_file.read_text().splitlines() if not l.startswith("#"))))
            replay = subprocess.run([sys.executable, "-B", str(REPLAY), "replay", str(env_file.with_suffix(".profile")), trace],
                                    stdout=subprocess.PIPE, env=ENV, text=True)
            self.assertEqual(replay.returncode, 0, env_file.name)
            self.assertIn("\nS 2 ", replay.stdout)
        # The launcher refuses what the env rules refuse.
        bad = envs[0].read_text().replace("K31_STRATA_MATRYOSHKA_12S=1", "K31_STRATA_MATRYOSHKA_12S=0") + "K31_STRATA_MQR=1\n"
        self.assertIsNotNone(self.tp.env_refusal(bad.replace("K31_STRATA_MQR=0\n", "")))

    def test_pools_from_live_captures(self):
        smi = self.write("smi.csv", "0, 24576, 1024\n1, 24576, 1024\n2, 24576, 1536\n3, 24576, 2048\n")
        now = self.write("meminfo-now", "MemTotal: 527999999 kB\nMemAvailable: 39845888 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n")
        idle = self.write("meminfo-idle", "MemTotal: 527999999 kB\nMemAvailable: 508046436 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n")
        args = ["pools", "--smi", smi, "--meminfo-now", now, "--meminfo-idle", idle, "--hot-B", "9663676416,9663676416,8589934592,4294967296",
                "--link-Bps", "23592960000,23592960000,23592960000,23592960000", "--device-read-Bps", "900000000000",
                "--other-pending-B", "22396248064", "--matryoshka-12s", "1"]
        done = subprocess.run([sys.executable, "-B", str(TUNE), *args], stdout=subprocess.PIPE, env=ENV, text=True)
        self.assertEqual(done.returncode, 0, done.stdout)
        pools = self.tp.parse_pools(done.stdout)
        self.assertEqual(pools["card_free_B"], [1024 << 20, 1024 << 20, 1536 << 20, 2048 << 20])
        self.assertEqual(pools["live_mem_available_B"], 39845888 * 1024)
        self.assertEqual(pools["mem_available_B"], 508046436 * 1024)
        self.write("meminfo-swap", "MemAvailable: 39845888 kB\nSwapTotal: 8 kB\nSwapFree: 4 kB\n")
        swap = subprocess.run([sys.executable, "-B", str(TUNE), *[a if a != now else os.path.join(self.tmp, "meminfo-swap") for a in args]],
                              stdout=subprocess.PIPE, env=ENV, text=True)
        self.assertEqual((swap.returncode, swap.stdout), (2, "R pools swap is in use\n"))
        self.write("smi-bad.csv", "1, 24576, 1024\n0, 24576, 1024\n2, 24576, 1536\n3, 24576, 2048\n")
        order = subprocess.run([sys.executable, "-B", str(TUNE), *[a if a != smi else os.path.join(self.tmp, "smi-bad.csv") for a in args]],
                               stdout=subprocess.PIPE, env=ENV, text=True)
        self.assertEqual(order.returncode, 2)
        self.assertIn("cards 0..3, in order", order.stdout)


if __name__ == "__main__":
    unittest.main()
