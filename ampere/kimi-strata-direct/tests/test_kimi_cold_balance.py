"""Unit tests for scripts/kimi-cold-balance-replay.py (stdlib only, no GPU).

When a C++ compiler is installed, the last test also builds tests/cold-dispatch-balancer-fixture.cpp
and checks that it prints the same bytes as the Python twin on a small trace.
"""

from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPT = ROOT / "scripts" / "kimi-cold-balance-replay.py"
HEADER = ROOT / "csrc" / "k31_cold_dispatch_balancer.hpp"
FIXTURE = HERE / "cold-dispatch-balancer-fixture.cpp"

_spec = importlib.util.spec_from_file_location("kimi_cold_balance_replay", SCRIPT)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def miss(expert, tokens=1, owner=0, admissible=False, stripes=12):
    return {"expert": expert, "tokens": tokens, "stripes": stripes, "owner": owner, "admissible": admissible}


def rng_layer(rng, n, min_tokens=2):
    experts = set()
    while len(experts) < n:
        experts.add(rng.below(616))
    out = []
    for e in sorted(experts):
        tokens = 1 + rng.below(7) if rng.below(3) == 0 else 1
        out.append(miss(e, tokens, rng.below(4), tokens >= min_tokens))
    return out


class Constants(unittest.TestCase):
    def test_header_constants_match(self):
        text = HEADER.read_text()
        for name, value in (("kRanks", m.RANKS), ("kLayers", m.LAYERS), ("kMaxExperts", m.MAX_EXPERTS),
                            ("kMaxItems", m.MAX_ITEMS), ("kStripes", m.STRIPES), ("kStripeB", m.STRIPE_B),
                            ("kDefaultLinkBps", m.LINK_BPS), ("kDefaultCpuBps", m.CPU_BPS)):
            found = re.search(rf"constexpr \w+ {name} = (\d+)", text)
            self.assertIsNotNone(found, name)
            self.assertEqual(int(found.group(1)), value, name)
        self.assertEqual(m.RECORD_B, 8515584)
        self.assertEqual(m.LINK_BPS * 4, 100040000000)
        self.assertEqual(m.LINK_BPS * 4 + m.CPU_BPS, 130230000000)

    def test_transfer_and_rates(self):
        self.assertEqual(m.transfer_ns(m.RECORD_B, m.LINK_BPS), 340488)
        self.assertEqual(m.transfer_ns(0, m.LINK_BPS), 0)
        self.assertEqual(m.transfer_ns(1, 10 ** 9), 1)
        self.assertEqual(m.transfer_ns(1, 10 ** 9 + 1), 1)
        self.assertEqual(m.gbps("25.01"), m.LINK_BPS)
        for bad in ("nan", "inf", "-1", "0", "0.0009", "1e7"):
            with self.assertRaises(m.Refused, msg=bad):
                m.gbps(bad)

    def test_owner_hash(self):
        self.assertEqual(m.mix64(0), 0xE220A8397B1DCDAF)
        counts = [0] * 4
        for layer in range(1, 93):
            for e in range(616):
                counts[m.owner_of(layer, e)] += 1
        self.assertTrue(all(abs(c - 92 * 616 / 4) < 500 for c in counts), counts)


class Refusals(unittest.TestCase):
    def test_params(self):
        for kw in ({"mode": "lpt"}, {"link_Bps": [0, 1, 1, 1]}, {"link_Bps": [1, 1, 1, 10 ** 15 + 1]},
                   {"cpu_Bps": 0}, {"base_ns": [10 ** 12 + 1, 0, 0, 0]}, {"cpu_base_ns": 10 ** 12 + 1},
                   {"copy_overhead_ns": -1}, {"cpu_max_items": -1}, {"cpu_max_items": 129}):
            with self.assertRaises(m.Refused, msg=str(kw)):
                m.plan_layer(m.default_params(**kw), 1, [])
        with self.assertRaises(m.Refused):
            m.default_params(nonsense=1)

    def test_misses(self):
        p = m.default_params()
        for layer, ms in ((0, []), (93, []), (1, [miss(896)]), (1, [miss(1, tokens=0)]), (1, [miss(1, tokens=9)]),
                          (1, [miss(1, stripes=0)]), (1, [miss(1, stripes=13)]), (1, [miss(1, owner=4)]),
                          (1, [miss(3), miss(3)]), (1, [miss(i) for i in range(129)])):
            with self.assertRaises(m.Refused):
                m.plan_layer(p, layer, ms)

    def test_trace(self):
        for text in ("X 0 1 1\n", "T 0 0 1 1:1\n", "T 0 93 1 1:1\n", "T 0 1 9 1:1\n", "T 0 1 2 5:4\n",
                     "T 0 1 2 5:1 5:2\n", "T 0 1 2 7:1 5:1\n", "T 0 1 2 896:1\n", "T 0 1\n",
                     "T 0 1 8 " + " ".join(f"{e}:1" for e in range(129)) + "\n"):
            with self.assertRaises(m.Refused, msg=text[:20]):
                m.parse_trace(text)
        self.assertEqual(m.parse_trace("# c\nK x\nP 0 2 5\n\nT 3 2 2 5:3 9\n"), [(3, 2, [(5, 3), (9, 1)])])


class Planning(unittest.TestCase):
    def test_owner_mode_keeps_every_miss_home(self):
        ms = [miss(e, 1, e % 4) for e in range(10)]
        plan = m.plan_layer(m.default_params(), 7, ms)
        self.assertEqual(plan["site"], [e % 4 for e in range(10)])
        self.assertEqual(plan["moved"], 0)
        self.assertEqual(plan["items"], [3, 3, 2, 2, 0])
        self.assertEqual(plan["makespan_ns"], 3 * 340488)
        self.assertEqual(plan["slowest"], 0)

    def test_balanced_spreads_a_hot_owner(self):
        ms = [miss(e, 1, 2) for e in range(8)]
        own = m.plan_layer(m.default_params(), 1, ms)
        bal = m.plan_layer(m.default_params(mode="balanced"), 1, ms)
        self.assertEqual(own["makespan_ns"], 8 * 340488)
        self.assertEqual(bal["makespan_ns"], 2 * 340488)
        self.assertEqual(bal["site"], [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertEqual(bal["moved"], 6)

    def test_admissible_misses_stay_on_owner(self):
        ms = [miss(e, 3, 1, True) for e in range(5)] + [miss(10 + e, 1, 1) for e in range(3)]
        plan = m.plan_layer(m.default_params(mode="cpu", cpu_max_items=0), 1, ms)
        self.assertEqual(plan["site"][:5], [1] * 5)
        self.assertNotIn(1, plan["site"][5:])

    def test_longest_first_and_slow_link(self):
        ms = [miss(1, stripes=1), miss(2, stripes=12), miss(3, stripes=6)]
        plan = m.plan_layer(m.default_params(mode="balanced"), 1, ms)
        self.assertEqual(plan["site"], [2, 0, 1])
        p = m.default_params(mode="balanced", link_Bps=[m.LINK_BPS] * 3 + [m.LINK_BPS // 4])
        plan = m.plan_layer(p, 1, [miss(e) for e in range(7)])
        self.assertEqual(plan["items"][3], 0)
        self.assertEqual(sorted(plan["items"][:3]), [2, 2, 3])

    def test_cpu_takes_only_single_token_misses_strictly_earlier_and_capped(self):
        ms = [miss(e, 1 if e % 2 else 2, 0) for e in range(16)]
        plan = m.plan_layer(m.default_params(mode="cpu", cpu_max_items=3), 1, ms)
        on_cpu = [i for i, s in enumerate(plan["site"]) if s == m.CPU]
        self.assertTrue(0 < len(on_cpu) <= 3)
        self.assertTrue(all(ms[i]["tokens"] == 1 for i in on_cpu))
        # a CPU that would only tie the best rank gets nothing
        tie = m.plan_layer(m.default_params(mode="cpu", cpu_Bps=m.LINK_BPS), 1, [miss(1)])
        self.assertEqual(tie["site"], [0])
        fast = m.plan_layer(m.default_params(mode="cpu", cpu_Bps=m.LINK_BPS + 10 ** 6), 1, [miss(1)])
        self.assertEqual(fast["site"], [m.CPU])
        self.assertEqual(fast["moved"], 1)
        none = m.plan_layer(m.default_params(mode="cpu", cpu_max_items=0), 1, [miss(e) for e in range(9)])
        self.assertEqual(none["items"][m.CPU], 0)

    def test_modes_never_lose_on_whole_records(self):
        # Whole-record misses on equal links: greedy earliest finish cannot do worse than the owner
        # rule, and the CPU option cannot make the balanced plan worse.
        rng = m.Rng(11)
        for _ in range(400):
            ms = rng_layer(rng, 1 + rng.below(112))
            base = [rng.below(3000000) for _ in range(4)]
            spans = [m.plan_layer(m.default_params(mode=mode, base_ns=base), 1 + rng.below(92), ms)["makespan_ns"]
                     for mode in m.MODES]
            self.assertLessEqual(spans[1], spans[0])
            self.assertLessEqual(spans[2], spans[1])

    def test_plan_is_complete_and_deterministic(self):
        rng = m.Rng(5)
        for _ in range(100):
            ms = rng_layer(rng, 1 + rng.below(128))
            for mode in m.MODES:
                a = m.plan_layer(m.default_params(mode=mode), 3, ms)
                b = m.plan_layer(m.default_params(mode=mode), 3, ms)
                self.assertEqual(a, b)
                self.assertTrue(all(0 <= s < m.SITES for s in a["site"]))
                self.assertEqual(sum(a["items"]), len(ms))
                self.assertEqual(sum(a["bytes"]), len(ms) * m.RECORD_B)
                self.assertEqual(a["makespan_ns"], max(a["finish_ns"]))


class Replay(unittest.TestCase):
    def setUp(self):
        self.trace = m.generate(steps=3, width=5, experts=616, layers=6, seed=2)

    def test_generate_is_seeded_and_parses(self):
        self.assertEqual(self.trace, m.generate(steps=3, width=5, experts=616, layers=6, seed=2))
        self.assertNotEqual(self.trace, m.generate(steps=3, width=5, experts=616, layers=6, seed=3))
        rows = m.parse_trace(self.trace)
        self.assertEqual(len(rows), 18)
        self.assertTrue(all(len(d) <= 16 * 5 for _, _, d in rows))
        with self.assertRaises(m.Refused):
            m.generate(width=8)

    def test_totals(self):
        for mode in m.MODES:
            t, lines = m.replay(m.default_params(mode=mode), self.trace, hot=8, plans=True)
            self.assertEqual(t["steps"], 3)
            self.assertEqual(t["layers"], 18)
            self.assertEqual(len(lines), 18)
            self.assertEqual(sum(t["items"]), t["misses"])
            self.assertEqual(sum(t["bytes"]), t["misses"] * m.RECORD_B)
            self.assertEqual(sum(t["slowest"]), 18)
            self.assertGreaterEqual(t["makespan_ns"], t["gpu_max_ns"])
            if mode != "cpu":
                self.assertEqual(t["items"][m.CPU], 0)
        hot0, _ = m.replay(m.default_params(), self.trace, hot=0)
        self.assertEqual(hot0["hits"], 0)

    def test_canonical_line(self):
        t, _ = m.replay(m.default_params(mode="balanced"), self.trace, hot=8)
        line = m.canonical("balanced", 8, t)
        self.assertTrue(line.startswith('{"mode":"balanced","hot":8,"steps":3,'))
        self.assertRegex(line, r'"digest":"[0-9a-f]{16}"}$')

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.t")
            with open(path, "w") as f:
                f.write(self.trace)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(m.main(["compare", path, "--hot", "8"]), 0)
            self.assertIn("balanced", out.getvalue())
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(m.main(["replay", path, "--mode", "cpu", "--hot", "8"]), 0)
            self.assertTrue(out.getvalue().startswith('{"mode":"cpu","hot":8,'))
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertNotEqual(m.main(["replay", path, "--link-gbps", "1,2"]), 0)
                self.assertNotEqual(m.main(["replay", path, "--hot", "900"]), 0)


@unittest.skipUnless(shutil.which(os.environ.get("CXX", "g++")), "no C++ compiler")
class CppParity(unittest.TestCase):
    def test_fixture_and_replay_bytes(self):
        cxx = os.environ.get("CXX", "g++")
        trace = m.generate(steps=2, width=7, experts=616, layers=4, seed=9)
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "fx")
            subprocess.run([cxx, "-std=c++17", "-O2", "-pthread", "-I", str(ROOT / "csrc"), str(FIXTURE), "-o", exe],
                           check=True, capture_output=True, timeout=120)
            run = subprocess.run([exe], capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout[-2000:])
            self.assertRegex(run.stdout.strip().splitlines()[-1], r"^\d+ checks, 0 failed$")
            path = os.path.join(d, "t.t")
            with open(path, "w") as f:
                f.write(trace)
            for mode in m.MODES:
                for extra in ([], ["--hot", "3", "--link-gbps", "25.01,25.01,25.01,9", "--cpu-max", "5"]):
                    args = ["--mode", mode, "--plans"] + extra
                    cpp = subprocess.run([exe, "--replay", path] + args, capture_output=True, text=True, timeout=60)
                    out = io.StringIO()
                    with redirect_stdout(out):
                        self.assertEqual(m.main(["replay", path] + args), 0)
                    self.assertEqual(cpp.returncode, 0, cpp.stderr)
                    self.assertEqual(cpp.stdout, out.getvalue(), (mode, extra))


if __name__ == "__main__":
    unittest.main()
