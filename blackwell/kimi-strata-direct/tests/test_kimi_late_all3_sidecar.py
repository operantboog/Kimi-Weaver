"""Offline wire controls, streaming input and independent decode checks."""
import ctypes
import hashlib
import os
import random
from pathlib import Path
import runpy
import struct
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
m = types.SimpleNamespace(**runpy.run_path(str(ROOT/"scripts/kimi-late-all3-sidecar.py")))


def gguf(path, name, kind, overlap=False):
    def string(s):
        return struct.pack("<Q", len(s))+s.encode()
    def tensor(n):
        return string(n)+struct.pack("<I3QIQ", 3, *m.SHAPES[name], 1, kind, 0)
    with path.open("wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 1+overlap, 2))
        f.write(string("general.alignment")+struct.pack("<II", 4, 64))
        f.write(string("words")+struct.pack("<IIQ", 9, 8, 1)+string("item"))
        f.write(tensor(f"blk.62.ffn_{name}_exps.weight"))
        if overlap:
            f.write(tensor("duplicate"))
        f.truncate((f.tell()+63)//64*64+m.matrix_bytes(kind))


class Bank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ctx = m.codec()
        cls.lib = ctx.__enter__()
        cls.addClassCleanup(ctx.__exit__, None, None, None)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir/"bank"
        self.args = types.SimpleNamespace(command="build-synthetic", output=self.path)

    def test_oracle(self):
        ref = None
        if os.getenv("GGML_BASE"):
            ref = ctypes.CDLL(os.environ["GGML_BASE"])
            ref.ggml_quantize_init(10)
        for name, n, expected in (
            ("q2_K", 84, "20364b866ed590a119bfb581d939a0f9054ea6053fea1617ff02a30a76aa9172"),
            ("q3_K", 110, "92edba0e4891fb5ecadbfb1d4f252640ce2e0690535147bba96006fbc8b77730")
        ):
            rng = random.Random(123)
            digest = hashlib.sha256()
            for i in range(1024):
                x = (ctypes.c_float*256)(*([0]*256 if i == 0 else [
                    (rng.randrange(65536)-32768)*2**(-12-(i%10)) for _ in range(256)]))
                a = ctypes.create_string_buffer(n)
                y = (ctypes.c_float*256)()
                self.assertEqual(self.lib.quant(x, n, a, y), 0)
                if ref:
                    b, z = ctypes.create_string_buffer(n), (ctypes.c_float*256)()
                    getattr(ref, "quantize_row_"+name+"_ref")(x, b, ctypes.c_int64(256))
                    getattr(ref, "dequantize_row_"+name)(a, z, ctypes.c_int64(256))
                    self.assertEqual(a.raw, b.raw)
                    self.assertEqual(bytes(y), bytes(z))
                digest.update(a.raw+bytes(y))
            self.assertEqual(digest.hexdigest(), expected)

    def test_size_and_admission(self):
        for mode, (name, size) in enumerate(zip(m.PROFILES, (11956224, 13074432, 14192640)), 1):
            for n in (616, 896):
                p = m.plan(name, experts=n)
                self.assertEqual(p["total_file_bytes"], 4096+size*31*n)
                self.assertEqual(p["net_delta_over_iq2_bytes"], (size-8515584)*31*n)
                with self.assertRaises(ValueError):
                    m.build(self.args, p)
            p = m.plan(name, 62, 63, 2)
            m.build(self.args, p)
            self.assertEqual(m.verify(self.path, 2, self.lib)["records_validated"], 4)
            with self.assertRaises(ValueError):
                m.verify(self.path, 1, self.lib)
            link = self.dir/"link"
            link.symlink_to(self.path)
            with self.assertRaises(ValueError):
                m.verify(link, 2, self.lib)
            link.unlink()
            self.path.unlink()
            p = m.plan(name, 62, 62, 1)
            m.build(self.args, p)
            original = self.path.read_bytes()
            down = m.PAGE+2*p["matrix_bytes"][0]
            for off in (0, 8, 12, 16, 20, 24, 28, 32, 40, 48, 4095, 4096,
                        4096+(109 if mode == 3 else 81), down+(1536 if mode == 2 else 109)):
                data = bytearray(original)
                data[off] ^= 1
                if off > 4096:
                    data[off] = 255
                    data[48:80] = bytes(32)
                    data[48:80] = hashlib.sha256(data).digest()
                self.path.write_bytes(data)
                self.assertNotEqual(self.lib.check_bank(bytes(self.path), mode, 62, 62, 1,
                                                        bytes(data[48:80])), 0, off)
                with self.assertRaises(ValueError):
                    m.verify(self.path, lib=self.lib)
            for data in (original[:-1], original+b"0"):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    m.verify(self.path, lib=self.lib)
            self.path.unlink()
        for shape in ((61, 92, 616), (62, 93, 1), (92, 91, 1), (62, 62, 897), (62, 62, 0)):
            with self.assertRaises(ValueError):
                m.plan(name, *shape)

    def test_stream(self):
        paths = []
        for name, kind in zip(m.SHAPES, (0, 30, 39)):
            paths.append(self.dir/name)
            gguf(paths[-1], name, kind)
        p = m.plan("q2_q2_mxfp4", 62, 62, 1)
        self.args.command = "encode-gguf"
        self.args.gguf = paths
        with paths[0].open("r+b") as f:
            f.seek(-1024, 2)
            f.write(struct.pack("<256f", *range(256)))
        r = m.build(self.args, p, self.lib)
        self.assertEqual(m.verify(self.path, 1, self.lib)["sha256"], r["sha256"])
        self.assertGreater(r["distortion"][62]["gate"]["cosine_similarity"], .9)
        self.assertEqual(r["distortion"][62]["up"]["relative_l2"], 0)
        with self.assertRaises(ValueError):
            m.build(self.args, p, self.lib)
        self.path.unlink()
        with paths[0].open("r+b") as f:
            f.seek(-4, 2)
            f.write(struct.pack("<f", float("nan")))
        with self.assertRaises(ValueError):
            m.build(self.args, p, self.lib)
        for subset in (paths[:2], paths+paths[:1]):
            self.args.gguf = subset
            with self.assertRaises(ValueError):
                m.build(self.args, p, self.lib)
        self.args.gguf = paths
        gguf(paths[0], "gate", 0, overlap=True)
        with self.assertRaises(ValueError):
            m.build(self.args, p, self.lib)
        self.assertEqual(set(self.dir.iterdir()), set(paths))


if __name__ == "__main__":
    unittest.main()
