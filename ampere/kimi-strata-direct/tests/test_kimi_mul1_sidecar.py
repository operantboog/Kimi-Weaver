"""Offline wire controls, streaming input and independent decode checks."""
import ctypes
import hashlib
import math
from pathlib import Path
import runpy
import struct
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
m = types.SimpleNamespace(**runpy.run_path(str(ROOT/"scripts/kimi-mul1-sidecar.py")))


def gguf(path, name, kind, overlap=False):
    def string(s):
        return struct.pack("<Q", len(s))+s.encode()
    def tensor(n):
        return string(n)+struct.pack("<I3QIQ", 3, *m.SHAPES[name], 1, kind, 0)
    with path.open("wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 1+overlap, 2))
        f.write(string("general.alignment")+struct.pack("<II", 4, 64))
        f.write(string("words")+struct.pack("<IIQ", 9, 8, 1)+string("item"))
        f.write(tensor(f"blk.1.ffn_{name}_exps.weight"))
        if overlap:
            f.write(tensor("duplicate"))
        f.truncate((f.tell()+63)//64*64+m.matrix_bytes(kind))


class Sidecar(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir/"bank"
        self.args = types.SimpleNamespace(command="build-synthetic", output=self.path)
        self.p = m.plan("D616-S3", 1, 1, 1)

    def test_budget(self):
        p = m.plan("D616-S3", directory=self.dir)
        self.assertIn("fits", p)
        self.assertEqual(p["total_file_bytes"], 89756624896)
        self.assertEqual(p["net_delta_over_iq2_bytes"], -67611371520)
        self.assertEqual(p["per_rank_staging_bytes"], 5100704)
        for profile, late in (("D896-M1", 5545088), ("D896-M2", 6921344)):
            plan = m.plan(profile)
            self.assertEqual(plan["payload_bytes"], 896*(30*4168832+31*(4856960+late)))
        with self.assertRaises(ValueError):
            m.build(self.args, p)
        with self.assertRaises(ValueError):
            m.plan("D616-S3", end=31)

    def test_records(self):
        with m.codec() as lib:
            for profile, start, end in (("D616-S3", 1, 1), ("D896-M1", 30, 31),
                                        ("D896-M1", 62, 62), ("D896-M2", 61, 62)):
                p = m.plan(profile, start, end, 1)
                m.build(self.args, p)
                self.assertEqual(lib.check_bank(bytes(self.path), 1), 0)
                self.assertNotEqual(lib.check_bank(bytes(self.path), 616), 0)
                self.path.unlink()
            m.build(self.args, self.p)
            original = self.path.read_bytes()
            for off, value in ((0, b"X"), (4095, b"?"), (88, b"!"*32),
                               (4096, b"B"), (4096+32, struct.pack("<I", 0)),
                               (4096+44, struct.pack("<I", 128)),
                               (4096+128+1376256, b"\x00\x7c"),
                               (4096+128+1376256, b"\x01\x7e")):
                data = bytearray(original)
                data[off:off+len(value)] = value
                if off >= m.PAGE:
                    data[88:120] = hashlib.sha256(data[m.PAGE:]).digest()
                self.path.write_bytes(data)
                self.assertNotEqual(lib.check_bank(bytes(self.path), 1), 0, off)
                with self.assertRaises(ValueError):
                    m.verify(self.path)
            self.path.write_bytes(original[:-1])
            self.assertNotEqual(lib.check_bank(bytes(self.path), 1), 0)
            self.path.write_bytes(original)
            self.assertEqual(m.verify(self.path, 1)["parity_tiles"], 3)
            with self.assertRaises(ValueError):
                m.verify(self.path, 896)

    def test_gguf_sources_and_rollback(self):
        paths = []
        for name, kind in zip(m.SHAPES, m.TYPES.values()):
            paths.append(self.dir/name)
            gguf(paths[-1], name, kind)
        self.args.command = "encode-gguf"
        self.args.gguf = paths
        self.args.solver = "exact"
        self.args.threads = 1
        result = m.build(self.args, self.p)
        self.assertEqual(result["distortion"][1]["down"]["relative_l2"], 0)
        with self.assertRaises(ValueError):
            m.build(self.args, self.p)
        self.path.unlink()
        gguf(paths[0], "gate", 0, overlap=True)
        with self.assertRaises(ValueError):
            m.build(self.args, self.p)
        self.args.command = "encode-stream"
        self.args.input = paths[-1]
        self.args.dtype = "fp32"
        with self.assertRaises(ValueError):
            m.build(self.args, self.p)
        self.assertEqual(set(self.dir.iterdir()), set(paths))

    def test_codec_and_distortion(self):
        # Equivalent nonzero F32, BF16 and IQ2 blocks. Grid zero has magnitude
        # eight, subgroup scale one eighth, base one, and every sign positive.
        k, n = 256, 128
        with m.codec() as lib:
            for rate in (2, 3, 4):
                results = [m.encode(lib, block*(k*n//256), kind, k, n, rate, 2, "beam")
                           for kind, block in ((0, struct.pack("<f", 1)*256),
                                               (30, b"\x80\x3f"*256),
                                               (16, b"\x00\x3c"+bytes(64)))]
                self.assertEqual(results[0], results[1])
                self.assertEqual(results[0], results[2])
                packed, stats = results[0]
                self.assertEqual(stats[0], k*n)
                self.assertTrue(math.isfinite(m.metrics(stats)["relative_l2"]))
                for i in (0, 31, 127):
                    tile = packed[i*16*rate:(i+1)*16*rate]
                    out = (ctypes.c_float*256)()
                    lib.decode_tile(tile, rate, out)
                    self.assertEqual(bytes(out), m.decode_tile(tile, rate))
            with self.assertRaises(ValueError):
                m.encode(lib, struct.pack("<f", float("nan"))*(k*n), 0, k, n, 2, 1, "beam")

    def test_matry(self):
        marker = self.dir/"matryoshka_forge_manifest.json"
        marker.write_text("{}")
        with self.assertRaises(ValueError):
            m.marked_shards([self.path])
        marker.write_text('{"schema":"K31_MATRYOSHKA_12S_V11"}')
        self.assertTrue(m.marked_shards([self.path]))
        slabs = bytearray(m.IQ2)
        with m.codec() as lib:
            for matrix in range(3):
                for stripe in range(12):
                    start = (3*stripe+matrix)*m.H*66
                    slabs[start+64*17] = stripe+1
                    slabs[start+m.H*64+34] = matrix+1
                raw = ctypes.create_string_buffer(m.IQ2//3)
                lib.unpack_matry(bytes(slabs), matrix, raw)
                for stripe in range(12):
                    i = (17*12+stripe if matrix == 2 else stripe*m.H+17)*66
                    self.assertEqual(raw[i:i+3], bytes((matrix+1, 0, stripe+1)))

    def test_off_by_default(self):
        text = (ROOT/"csrc/k31_strata_backend.cu").read_text()
        self.assertIn("if (mul1_) K31_CUDA_CHECK(cudaMalloc", text)
        self.assertIn("compact ? layer_layout_[il] : ensure_layer_host_layout", text)
        self.assertIn("!mul1_active(args->il, args->n_expert) && total_tok <= K31_MAX_TOK", text)
        self.assertIn("mixed_down.start_layer) <= opt.config.end", text)
        self.assertIn("k31_mul1::finish(work,words,stream)", text)
        self.assertIn("k31_mul1_cpu::forward(b,w,rates)", text)


if __name__ == "__main__":
    unittest.main()
