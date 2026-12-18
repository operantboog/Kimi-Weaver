"""Unit tests for scripts/kimi-cache-prefetch-replay.py (stdlib only, no GPU).

When a C++ compiler is installed, the last test also builds tests/adaptive-cache-fixture.cpp and
checks that it prints the same bytes as the Python twin on two small traces.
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
SCRIPT = ROOT / "scripts" / "kimi-cache-prefetch-replay.py"
HEADER = ROOT / "csrc" / "k31_adaptive_cache_policy.hpp"
FIXTURE = HERE / "adaptive-cache-fixture.cpp"

_spec = importlib.util.spec_from_file_location("kimi_cache_prefetch_replay", SCRIPT)
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def cfg(**kw):
    base = dict(owner="modulo", layers=4, min_dwell=0)
    base.update(kw)
    return m.default_config(**base)


def key(layer, expert):
    return (layer - 1) * m.MAX_EXPERTS + expert


class Constants(unittest.TestCase):
    def test_header_constants_match(self):
        text = HEADER.read_text()
        for name, value in (("kLayers", m.LAYERS), ("kRanks", m.RANKS), ("kTopK", m.TOPK), ("kMaxExperts", m.MAX_EXPERTS),
                            ("kMaxWidth", m.MAX_WIDTH), ("kMaxSlots", m.MAX_SLOTS), ("kMaxPrefetch", m.MAX_PREFETCH),
                            ("kRecordB", m.RECORD_B), ("kGateHalveAt", m.GATE_HALVE_AT)):
            found = re.search(rf"constexpr \w+ {name} = (\d+)", text)
            self.assertIsNotNone(found, name)
            self.assertEqual(int(found.group(1)), value, name)
        self.assertEqual(m.RECORD_B, 12 * 709632)
        self.assertEqual(m.FLOOR_B, 512 << 20)
        self.assertIn("0x6b33315f63616368", text)
        self.assertEqual(m.DIGEST0, 0x6B33315F63616368)

    def test_mix64_matches_splitmix(self):
        self.assertEqual(m.mix64(0), 0xE220A8397B1DCDAF)
        self.assertTrue(all(0 <= m.owner_of(m.default_config(), l, e) < 4 for l in (1, 92) for e in (0, 615)))


class Capacity(unittest.TestCase):
    def test_floor(self):
        c = m.default_config(slots=[4096, 4096, 4096, 7],
                             vram_free_B=[m.FLOOR_B + 3 * m.RECORD_B + 1, m.FLOOR_B - 1, m.FLOOR_B, 24 << 30])
        self.assertEqual(m.capacity(c), [3, 0, 0, 7])
        for extra in range(-5, 40):
            c = m.default_config(slots=[4096] * 4, vram_free_B=[max(0, m.FLOOR_B + extra * (m.RECORD_B // 3))] * 4)
            cap = m.capacity(c)[0]
            self.assertTrue(cap == 0 or c["vram_free_B"][0] - cap * m.RECORD_B >= m.FLOOR_B)

    def test_config_refusals(self):
        for kw in ({"experts": 15}, {"experts": 897}, {"layers": 0}, {"layers": 93}, {"slots": [4097, 0, 0, 0]},
                   {"vram_free_B": [-1, 0, 0, 0]}, {"prefetch_cap": 0}, {"prefetch_cap": 65}, {"gate_pct": 101},
                   {"pacer_window": 0}, {"pacer_window": 65}, {"wreuse_half_life": 0}, {"wreuse_min_tokens": 9},
                   {"record_B": 0}, {"policy": "arc"}, {"prefetch": "oracle"}, {"owner": "x"}):
            with self.assertRaises(m.Refused, msg=str(kw)):
                m.Cache(m.default_config(**kw))
        with self.assertRaises(m.Refused):
            m.default_config(nonsense=1)


class Calls(unittest.TestCase):
    def test_call_refusals_change_nothing(self):
        c = m.Cache(cfg(slots=[4] * 4))
        d = [(4, 1), (8, 1)]
        for args in ((-1, 0, 1, d), (4, 0, 1, d), (0, m.MAX_STEP, 1, d), (0, 0, 0, d), (0, 0, 5, d),
                     (0, 0, 1, [(e, 1) for e in range(129)]), (0, 0, 1, [(8, 1), (4, 1)]), (0, 0, 1, [(4, 1), (4, 1)]),
                     (0, 0, 1, [(4, 0)]), (0, 0, 1, [(616, 1)])):
            with self.assertRaises(m.Refused, msg=str(args[:3])):
                c.process(*args)
        with self.assertRaises(m.Refused):
            c.process(0, 0, 1, d, hint=[700])
        self.assertEqual(c.ranks[0].n["accesses"], 0)
        c.process(0, 3, 2, d)
        for step, layer in ((3, 2), (3, 1), (2, 4)):
            with self.assertRaises(m.Refused):
                c.process(0, step, layer, d)
        c.process(0, 4, 1, d)

    def test_lru(self):
        c = m.Cache(cfg(slots=[2] * 4))
        self.assertEqual(c.process(0, 0, 1, [(0, 1), (4, 1)]), [2, 0])
        self.assertEqual(c.process(0, 0, 2, [(8, 1)]), [1, 0])
        s = c.ranks[0]
        self.assertNotIn(key(1, 0), s.where)
        self.assertIn(key(1, 4), s.where)
        self.assertEqual(c.process(0, 1, 1, [(4, 1)]), [0, 1])
        c.process(0, 1, 2, [(12, 1)])
        self.assertNotIn(key(2, 8), s.where)
        self.assertEqual((s.n["evictions"], s.n["admitted"], s.n["miss_B"]), (2, 4, 4 * m.RECORD_B))

    def test_pinned_and_zero_capacity(self):
        c = m.Cache(cfg(slots=[1] * 4))
        c.process(0, 0, 1, [(0, 1), (4, 1)])
        self.assertEqual((c.ranks[0].n["admitted"], c.ranks[0].n["bypass"]), (1, 1))
        c = m.Cache(cfg(slots=[3] * 4, vram_free_B=[m.FLOOR_B] * 4))
        self.assertEqual(c.cap, [0, 0, 0, 0])
        c.process(0, 0, 1, [(0, 1), (4, 1), (8, 1)])
        self.assertEqual(c.ranks[0].n["bypass"], 3)

    def test_dwell_and_thrash(self):
        c = m.Cache(cfg(slots=[1] * 4, min_dwell=10))
        c.process(0, 0, 1, [(0, 1)])
        c.process(0, 0, 2, [(4, 1)])
        self.assertEqual(c.ranks[0].n["bypass"], 1)
        c.process(0, 1, 1, [(8, 1)])
        c.process(0, 2, 1, [(0, 1)])
        self.assertEqual(c.ranks[0].n["thrash"], 1)
        c.process(0, 5, 1, [(8, 1)])
        self.assertEqual(c.ranks[0].n["thrash"], 1)

    def test_pacer_frequency_and_window(self):
        c = m.Cache(cfg(policy="pacer", slots=[2] * 4))
        for step in range(3):
            c.process(0, step, 1, [(0, 1)] + ([(4, 1)] if step == 2 else []))
        c.process(0, 3, 2, [(8, 1)])
        self.assertIn(key(1, 0), c.ranks[0].where)
        self.assertNotIn(key(1, 4), c.ranks[0].where)
        self.assertTrue(c.cfg["protect_prefetch"])
        c = m.Cache(cfg(policy="pacer", slots=[2] * 4, pacer_window=4))
        for step in range(3):
            c.process(0, step, 1, [(0, 1)])
        c.process(0, 9, 1, [(4, 1)])
        c.process(0, 10, 2, [(8, 1)])
        self.assertNotIn(key(1, 0), c.ranks[0].where)

    def test_specmd_order(self):
        c = m.Cache(cfg(policy="specmd", slots=[3] * 4))
        c.process(0, 0, 1, [(0, 1)])
        c.process(0, 0, 3, [(4, 1)])
        c.process(0, 1, 2, [(8, 1)])
        c.process(0, 1, 3, [(12, 1)])
        w = c.ranks[0].where
        self.assertNotIn(key(1, 0), w)
        c.process(0, 1, 4, [(16, 1)])
        self.assertNotIn(key(3, 4), w)
        self.assertIn(key(2, 8), w)
        c.process(0, 2, 1, [(20, 1)])
        self.assertNotIn(key(2, 8), w)

    def test_wreuse_admission(self):
        c = m.Cache(cfg(policy="wreuse", slots=[1] * 4))
        c.process(0, 0, 1, [(0, 0x7F)])
        c.process(0, 0, 2, [(4, 0x01)])
        n = c.ranks[0].n
        self.assertEqual((n["bypass"], n["single_misses"]), (1, 1))
        c.process(0, 0, 3, [(8, 0x03)])
        self.assertEqual((n["admitted"], n["multi_misses"]), (2, 2))
        c = m.Cache(cfg(policy="wreuse", slots=[1] * 4, wreuse_half_life=1))
        c.process(0, 0, 1, [(0, 0x07)])
        for step in range(1, 5):
            c.process(0, step, 2, [(4, 0x01)])
        self.assertIn(key(2, 4), c.ranks[0].where)
        s = c.ranks[0]
        s.score[key(3, 8)] = (0xFFFFFFF0, 5)
        c.process(0, 5, 3, [(8, 0xFF)])
        self.assertEqual(s.score[key(3, 8)][0], 0xFFFFFFF8)

    def test_prefetch_hint_protect_and_gate(self):
        c = m.Cache(cfg(policy="pacer", slots=[4] * 4, prefetch="hint", gate_warmup=0, gate_pct=0))
        c.process(0, 0, 1, [(0, 1)], hint=[4, 8, 5])
        n = c.ranks[0].n
        self.assertEqual((n["pf_issued"], n["pf_B"]), (2, 2 * m.RECORD_B))
        self.assertEqual(c.process(0, 0, 2, [(4, 1), (12, 1)]), [1, 1])
        self.assertEqual((n["pf_useful"], n["pf_pollution"], n["pf_predicted"], n["pf_correct"]), (1, 1, 2, 1))
        c = m.Cache(cfg(slots=[64] * 4, prefetch="hint", gate_warmup=8, gate_pct=70))
        for step in range(6):
            for layer in range(1, 5):
                c.process(0, step, layer, [(4 * layer, 1)], hint=[400 + 4 * layer + 16 * step, 404 + 4 * layer + 16 * step])
        n = c.ranks[0].n
        self.assertEqual((n["pf_correct"], n["pf_issued"], n["pf_gated"]), (0, 8, 28))

    def test_prefetch_prev(self):
        c = m.Cache(cfg(slots=[64] * 4, prefetch="prev", prefetch_cap=2, gate_warmup=1000))
        c.process(0, 0, 1, [(0, 1)])
        c.process(0, 0, 2, [(4, 1), (8, 0x0F), (12, 0x03)])
        c.process(0, 1, 1, [(0, 1)])
        self.assertEqual([k % m.MAX_EXPERTS for k, _ in c.ranks[0].pend], [8, 12])
        self.assertEqual(c.ranks[0].n["pf_already"], 2)
        c.finish(0)
        self.assertEqual((c.ranks[0].n["pf_predicted"], c.ranks[0].n["pf_correct"]), (2, 0))


class Traces(unittest.TestCase):
    def test_generators_are_deterministic_and_valid(self):
        for kind in ("zipf", "bursty", "xlayer"):
            a = m.generate(kind, steps=3, width=7, layers=6, seed=2)
            self.assertEqual(a, m.generate(kind, steps=3, width=7, layers=6, seed=2))
            self.assertNotEqual(a, m.generate(kind, steps=3, width=7, layers=6, seed=3))
            layers = m.parse_trace(a)
            self.assertEqual(len(layers), 18)
            for _, _, demand, _ in layers:
                for j in range(7):   # each position names exactly 16 experts
                    self.assertEqual(sum(1 for _, mask in demand if mask >> j & 1), 16)
            self.assertEqual(any(h for *_, h in layers), kind == "xlayer")
        for bad in ({"width": 8}, {"experts": 15}, {"layers": 93}, {"steps": 0}, {"rho_ppm": 1000001}):
            with self.assertRaises(m.Refused):
                m.generate("zipf", **bad)
        with self.assertRaises(m.Refused):
            m.generate("chaos")

    def test_parse_refusals(self):
        for text in ("X 1 2\n", "T 0 1\n", "T 0 1 9 3:1\n", "T 0 1 0\n", "T 0 1 3 5:8\n", "P 0\n"):
            with self.assertRaises(m.Refused, msg=text):
                m.parse_trace(text)
        layers = m.parse_trace("# c\nK 1 0,0\nP 0 2 7 9\nT 0 1 1 3:1 4\nP 0 9 1\nT 0 2 1 7:1\n")
        self.assertEqual(layers[0], (0, 1, [(3, 1), (4, 1)], [7, 9]))
        self.assertEqual(layers[1][3], [])        # a P line for another layer is ignored

    def test_demand_trace(self):
        rows = []
        for e in range(40):
            rows.append(f"D\tp0\tverify\t5\t1\t{e}\t0\t-1\t0\t12\t0\t0\t0\t12")
        rows.append("D\tp0\tverify\t5\t2\t3\t1\t-1\t0\t12\t0\t0\t0\t12")
        rows.append("D\tp0\tprefill\t1\t1\t9\t1\t-1\t0\t12\t0\t0\t0\t12")
        rows.append("B\tp0\tverify\t5\t1\t00\t0\t0")
        text = m.demand_trace("\n".join(rows) + "\n")
        layers = m.parse_trace(text)
        self.assertEqual(len(layers), 2)
        step, layer, demand, _ = layers[0]
        self.assertEqual((step, layer, len(demand)), (0, 1, 40))
        width = 3                                    # 16 * 3 >= 40
        for j in range(width):
            self.assertEqual(sum(1 for _, mask in demand if mask >> j & 1), 16)
        self.assertTrue(all(mask for _, mask in demand))
        self.assertEqual(layers[1][2], [(3, 1)])
        self.assertEqual(len(m.parse_trace(m.demand_trace("\n".join(rows), phase="prefill"))), 1)
        for bad in ("D\tp\tverify\t1\t93\t0", "D\tp\tverify\t1\t1\t896", "D\tp\tverify\t1", "D\tp\tverify\t1\tx\t0"):
            with self.assertRaises(m.Refused):
                m.demand_trace(bad + "\n")
        many = "\n".join(f"D\tp\tverify\t1\t1\t{e}" for e in range(113))
        with self.assertRaises(m.Refused):
            m.demand_trace(many)


class Cli(unittest.TestCase):
    def call(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = m.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "t.t"
            rc, text, _ = self.call("gen", "xlayer", "--steps", "2", "--width", "3", "--layers", "5")
            self.assertEqual(rc, 0)
            path.write_text(text)
            rc, out, _ = self.call("replay", str(path), "--layers", "5", "--policy", "wreuse", "--prefetch", "hint", "--slots", "9")
            self.assertEqual(rc, 0)
            self.assertTrue(out.startswith('{"policy":"wreuse","prefetch":"hint"'))
            rc, out, _ = self.call("compare", str(path), "--layers", "5", "--slots", "4,9", "--prefetch", "hint")
            self.assertEqual(rc, 0)
            self.assertEqual(len(out.strip().splitlines()), 2 + 8)
            for argv in (("replay", str(path), "--slots", "5000"), ("replay", str(path), "--free-mib", "nan"),
                         ("replay", str(path), "--free-mib", "-1"), ("gen", "zipf", "--rho", "1.5"),
                         ("compare", str(path), "--link-gbps", "0"), ("replay", str(path), "--layers", "3")):
                rc, _, err = self.call(*argv)
                self.assertEqual(rc, 2, argv)
                self.assertIn("refused", err)


@unittest.skipUnless(shutil.which("c++") or shutil.which("g++"), "no C++ compiler")
class CppParity(unittest.TestCase):
    def test_fixture_prints_the_same_bytes(self):
        cxx = shutil.which("g++") or shutil.which("c++")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "fixture"
            subprocess.run([cxx, "-std=c++17", "-O1", "-pthread", f"-I{ROOT / 'csrc'}", str(FIXTURE), "-o", str(exe)],
                           check=True, env=env)
            for kind in ("bursty", "xlayer"):
                text = m.generate(kind, steps=3, width=7, layers=6, seed=4)
                path = Path(td) / f"{kind}.t"
                path.write_text(text)
                for pol in m.POLICIES:
                    cpp = subprocess.run([str(exe), "--replay", str(path), "--policy", pol, "--prefetch", "hint",
                                          "--slots", "12", "--layers", "6", "--events"],
                                         check=True, env=env, stdout=subprocess.PIPE, text=True).stdout
                    summ, ev = m.run(m.default_config(policy=pol, prefetch="hint", slots=[12] * 4, layers=6), text, events=True)
                    self.assertEqual(cpp, "".join(m.event_line(e) + "\n" for e in ev) + m.canonical(summ) + "\n", (kind, pol))


if __name__ == "__main__":
    unittest.main()
