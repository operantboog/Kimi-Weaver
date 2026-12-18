"""Offline tests of generate_source_index.py on synthetic GGUF shards (sparse files, headers only)."""
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TOOL = SCRIPTS / "generate_source_index.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gsi = load(TOOL, "generate_source_index")
SLAB_NAMES = ("gate", "up", "down")
GATE_UP_DIMS = [7168, 1536, 616]   # IQ2_XXS: 7168 / 256 * 66 * 1536 = 2,838,528 bytes an expert
DOWN_DIMS = [1536, 7168, 616]


def s(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def write_shard(path, tensors, alignment=32, size_delta=0):
    """A GGUF v3 file with a few metadata kinds and the given (name, type, dims) tensors, packed back to back.
    The file is sparse: only the header is written. Returns {name: absolute offset}."""
    kv = [s("general.architecture") + struct.pack("<I", 8) + s("kimi-k31"),
          s("general.alignment") + struct.pack("<II", 4, alignment),
          s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + s("a") + s("bc") + s("é"),
          s("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 2) + struct.pack("<ff", 0.5, -1.0),
          s("split.count") + struct.pack("<IH", 2, 47)]
    infos, offset, rel = [], 0, {}
    for name, kind, dims in tensors:
        nbytes = gsi.iq2_xxs_bytes(dims) if kind == gsi.IQ2_XXS else 4 * dims[0] * dims[1]
        infos.append(s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) +
                     struct.pack("<IQ", kind, offset))
        rel[name] = (offset, nbytes)
        offset = -(-(offset + nbytes) // alignment) * alignment
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + b"".join(infos)
    start = -(-len(head) // alignment) * alignment
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(start + offset + size_delta)
    return {name: start + off for name, (off, _) in rel.items()}


def expert_tensors():
    return [(f"blk.{layer}.ffn_{slab}_exps.weight", gsi.IQ2_XXS, DOWN_DIMS if slab == "down" else GATE_UP_DIMS)
            for layer in range(1, 93) for slab in SLAB_NAMES]


class Model:
    """47 shards; the 276 routed tensors are dealt round robin, with a dense tensor in shard 1."""

    def __init__(self, root, tensors=None, shards=47, edit=None):
        self.dir = Path(root) / "model"
        self.dir.mkdir()
        tensors = expert_tensors() if tensors is None else tensors
        per = [[] for _ in range(shards)]
        for i, t in enumerate(tensors):
            per[i % shards].append(t)
        per[0].insert(0, ("token_embd.weight", 0, [7168, 4]))
        self.offsets = {}
        for idx, ts in enumerate(per, start=1):
            path = self.dir / f"kimi-k3.1-synthetic-{idx:05d}-of-00047.gguf"
            kw = edit(idx) if edit else {}
            for name, off in write_shard(path, ts, **kw).items():
                self.offsets[name] = (off, path.resolve())

    def expected(self):
        rows = []
        for layer in range(1, 93):
            for slab, name in enumerate(SLAB_NAMES):
                off, path = self.offsets[f"blk.{layer}.ffn_{name}_exps.weight"]
                rows.append(f"{layer}\t{slab}\t{off}\t{616 * 2838528}\t{json.dumps(str(path))}\n")
        return "".join(rows)


class GenerateSourceIndex(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def fails(self, model, text):
        with self.assertRaises(ValueError) as ctx:
            gsi.build_index(model.dir)
        self.assertIn(text, str(ctx.exception))

    def test_276_rows_layer_slab_offset_bytes_path(self):
        m = Model(self.root)
        text = gsi.build_index(m.dir)
        self.assertEqual(text, m.expected())
        rows = [ln.split("\t") for ln in text.splitlines()]
        self.assertEqual(len(rows), 276)
        self.assertEqual([(int(r[0]), int(r[1])) for r in rows], [(l, s) for l in range(1, 93) for s in range(3)])
        self.assertTrue(all(int(r[3]) == 1748533248 for r in rows))

    def test_cli_writes_the_same_index_atomically_and_stdout_matches(self):
        m = Model(self.root)
        out = self.root / "state" / "source-index.tsv"
        done = subprocess.run([sys.executable, "-B", str(TOOL), str(m.dir), "-o", str(out)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(out.read_text(), m.expected())
        self.assertIn("276 rows", done.stderr)
        self.assertEqual([p.name for p in out.parent.iterdir()], ["source-index.tsv"])
        done = subprocess.run([sys.executable, "-B", str(TOOL), str(m.dir)], capture_output=True, text=True)
        self.assertEqual(done.stdout, m.expected())

    def test_same_rows_as_prepare_index_from_a_manifest(self):
        m = Model(self.root)
        prepare = load(SCRIPTS / "prepare.py", "prepare")
        refs = [{"name": name, "type": 16, "bytes": 616 * 2838528, "offset": off, "path": str(path)}
                for name, (off, path) in m.offsets.items() if name.startswith("blk.")]
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"expert_refs": refs}))
        self.assertEqual(gsi.build_index(m.dir), prepare.prepare_index(manifest))

    def test_wrong_type_is_refused(self):
        ts = expert_tensors()
        ts[7] = (ts[7][0], 17, ts[7][2])
        self.fails(Model(self.root, ts), "not IQ2_XXS (16)")

    def test_wrong_size_is_refused(self):
        ts = expert_tensors()
        ts[0] = (ts[0][0], gsi.IQ2_XXS, [7168, 1536, 615])
        self.fails(Model(self.root, ts), "not 616 x 2838528")

    def test_tensor_past_the_end_of_its_file_is_refused(self):
        self.fails(Model(self.root, edit=lambda idx: {"size_delta": -1} if idx == 5 else {}), "past the file")

    def test_missing_and_repeated_tensors_are_refused(self):
        ts = expert_tensors()
        self.fails(Model(self.root, ts[:-1]), "1 of 276 routed tensors are missing, first [(92, 2)]")
        other = Path(self.root) / "b"
        other.mkdir()
        self.fails(Model(other, ts + [ts[3]]), "appears twice")

    def test_layer_outside_1_to_92_is_refused(self):
        ts = expert_tensors() + [("blk.93.ffn_up_exps.weight", gsi.IQ2_XXS, GATE_UP_DIMS)]
        self.fails(Model(self.root, ts), "outside layers 1..92")

    def test_shard_count_and_numbering(self):
        m = Model(self.root)
        last = sorted(m.dir.glob("*.gguf"))[-1]
        last.rename(last.with_name("kimi-k3.1-synthetic-00048-of-00047.gguf"))
        self.fails(m, "numbering breaks at #47")
        last.with_name("kimi-k3.1-synthetic-00048-of-00047.gguf").unlink()
        self.fails(m, "expected 47 GGUF shards")

    def test_bad_magic_and_alignment(self):
        m = Model(self.root)
        first = sorted(m.dir.glob("*.gguf"))[0]
        with open(first, "r+b") as f:
            f.write(b"GGUX")
        self.fails(m, "not a GGUF file")
        other = Path(self.root) / "b"
        other.mkdir()
        self.fails(Model(other, edit=lambda idx: {"alignment": 48} if idx == 2 else {}), "not a power of two")

    def test_cli_failure_is_one_fatal_line_and_writes_nothing(self):
        out = self.root / "source-index.tsv"
        done = subprocess.run([sys.executable, "-B", str(TOOL), str(self.root), "-o", str(out)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertTrue(done.stderr.startswith("[FATAL] generate_source_index: expected 47 GGUF shards"), done.stderr)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
