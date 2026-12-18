import contextlib
import ctypes as ct
import io
import json
import os
from pathlib import Path
import random
import runpy
import struct
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
m = types.SimpleNamespace(**runpy.run_path(str(ROOT/"scripts/kimi-iq2-macaq-refine.py")))


class Refinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = m.bridge()
        cls.lib = ctx.__enter__()
        cls.addClassCleanup(ctx.__exit__, None, None, None)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest, self.paths = m.synthetic(self.root)
        self.delta = self.root/"test.delta"
        self.cfg = json.loads(self.manifest.read_text())

    def save(self):
        self.manifest.write_text(json.dumps(self.cfg))

    def fit(self, minimum=4, fast=True):
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            result = m.refine(self.manifest, self.paths, self.delta, minimum, 3, fast, self.lib)
        return result, [json.loads(line)["fit"] for line in log.getvalue().splitlines()]

    def screen(self):
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            result = m.verify(self.manifest, self.paths, self.delta, True, self.lib)
        return result, [json.loads(line)["holdout"] for line in log.getvalue().splitlines()]

    def test_decode(self):
        grids, signs = m.iq["tables"](ROOT/"csrc/iq2_xxs_tables.cuh")
        rng = random.Random(31)
        for i in range(256):
            raw = struct.pack("<eB", (i-128)/256, i)+rng.randbytes(63)
            y = (ct.c_float*256)()
            self.assertEqual(self.lib.decode(raw, y), 0)
            self.assertEqual(bytes(y), m.iq["decode"](raw, grids, signs))
        self.assertNotEqual(self.lib.decode(b"\x00\x7c"+bytes(64), y), 0)

    def test_fit(self):
        original = [m.sha(path.read_bytes()) for path in self.paths]
        result, fit = self.fit()
        self.assertEqual(result["edits"], 3)
        for job in fit[0]:
            row = job["rows"][0]
            self.assertLess(row["after_sse"], row["before_sse"])
            self.assertEqual(row["edits"], 1)
        self.assertEqual(fit[1][0]["missing_route_mass"], .5)
        self.assertEqual(fit[1][0]["rows"][0]["edits"], 0)
        scores, detail = self.screen()
        self.assertLess(scores["after"]["mse"], scores["before"]["mse"])
        self.assertGreater(scores["after"]["cosine"], scores["before"]["cosine"])
        self.assertEqual(detail[1][0]["rows"][0]["before"], detail[1][0]["rows"][0]["after"])
        raw = self.delta.read_bytes()
        with self.assertRaises(ValueError):
            self.fit()
        self.delta.unlink()
        self.fit(fast=False)
        self.assertEqual(self.delta.read_bytes(), raw)
        self.delta.unlink()
        self.assertEqual(self.fit(minimum=9)[0]["edits"], 0)
        self.assertEqual(m.verify(self.manifest, self.paths, self.delta)["edits"], 0)
        self.assertEqual([m.sha(path.read_bytes()) for path in self.paths], original)

    def test_tradeoff(self):
        cases = self.cfg["cases"]
        cases[1]["jobs"][0]["target"] = cases[0]["jobs"][0]["target"]
        self.save()
        self.fit()
        scores, _ = self.screen()
        self.assertLess(scores["after"]["mse"], scores["before"]["mse"])
        self.assertLess(scores["after"]["cosine"], scores["before"]["cosine"])

    def test_tail_regression(self):
        job = self.cfg["cases"][0]["jobs"][0]
        for key, spec, n in (("target", job["target"], 1), ("fit", job["fit"]["x"], 8),
                             ("holdout", job["holdout"]["x"], 5)):
            vals = {"target": (25/64, .125), "fit": (1., 0.), "holdout": (0., 1.)}[key]
            raw = (struct.pack("<ff", *vals)+bytes((m.H-2)*4))*n
            spec["file"] = "adversarial-"+key
            (self.root/spec["file"]).write_bytes(raw)
            spec["sha256"] = m.sha(raw).hex()
        self.save()
        self.fit()
        scores, detail = self.screen()
        self.assertLess(scores["after"]["mse"], scores["before"]["mse"])
        self.assertEqual(detail[0][0]["regressions"], 1)
        self.assertGreater(detail[0][0]["worst_mse_row"]["mse_delta"], 0)
        self.assertGreater(detail[0][0]["worst_peak_row"]["peak_delta"], 0)

    def test_negative(self):
        self.fit()
        original = self.delta.read_bytes()
        for raw in (original[:-1], original+b"x", bytes(len(original))):
            self.delta.write_bytes(raw)
            with self.assertRaises(ValueError):
                m.verify(self.manifest, self.paths, self.delta)
        for offset in (0, 4, 6, 64*m.H, m.EXPERT, 0xffffffff):
            data = bytearray(original[:-32])
            m.EDIT.pack_into(data, m.HEADER.size+m.FRAME.size, offset, 1, 1)
            self.delta.write_bytes(data+m.sha(data))
            with self.assertRaises(ValueError):
                m.verify(self.manifest, self.paths, self.delta)
        self.delta.write_bytes(original)
        case = self.cfg["cases"][0]
        with m.shards(self.paths, self.cfg) as index:
            base = m.base(index, case)
        for offset in (4, 7, 64*m.H, 64*m.H+1, m.EXPERT-1):
            corrupt = bytearray(base)
            corrupt[offset] ^= 1
            with self.assertRaises(ValueError):
                m.apply(base, case, 4, m.EDIT.pack(offset, base[offset], corrupt[offset]), m.sha(corrupt))
            with self.assertRaises(ValueError):
                m.changes(base, corrupt, case, 4)
        self.delta.unlink()
        batch = case["jobs"][0]["holdout"]
        batch["docs"][0] = "fit1"
        self.save()
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.fit()
        batch["docs"][0] = "new"
        case["jobs"][0]["fit"]["x"]["sha256"] = "0"*64
        self.save()
        with self.assertRaisesRegex(ValueError, "digest"):
            self.fit()
        self.assertFalse(self.delta.exists())

    def test_race_and_source(self):
        link = os.link
        def race(src, dst):
            dst.write_bytes(b"other writer")
            link(src, dst)
        with patch.object(os, "link", race), self.assertRaises(FileExistsError):
            self.fit()
        self.assertEqual(self.delta.read_bytes(), b"other writer")
        self.delta.unlink()
        with self.paths[0].open("r+b") as f:
            f.seek(-m.iq["SLAB"]-1, 2)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.fit()
        (self.root/"matryoshka_forge_manifest.json").unlink()
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.fit()
        self.assertFalse(self.delta.exists())


if __name__ == "__main__":
    unittest.main()
