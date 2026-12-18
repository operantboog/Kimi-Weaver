#!/usr/bin/env python3
"""Write the Strata direct-store source index from the 47 GGUF shard headers of a model directory.

    python3 generate_source_index.py MODEL_DIR [-o OUT]

The index has 276 tab-separated rows, one for each blk.<L>.ffn_{gate,up,down}_exps.weight with L in 1..92:

    layer  slab  abs_offset  bytes  "path"

slab is 0 for gate, 1 for up and 2 for down; abs_offset is the tensor's byte offset in its shard file (the
shard's data section start plus the tensor's offset); bytes is 616 * 2,838,528; path is the shard's absolute
path, quoted as JSON (which the engine reads with std::quoted). Rows are sorted by layer, then slab. This is
the format of prepare.py's prepare_index(), which builds the same rows from a sealed forge manifest instead.

Each tensor must be IQ2_XXS (GGML type 16), hold exactly 616 * 2,838,528 bytes, and lie inside its file.
The shards are MODEL_DIR/*-of-00047.gguf, numbered 00001 to 00047, as launch.sh requires. Only the headers
are read. Without -o the index goes to stdout; with -o it is written to a temporary file and renamed.
"""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

SHARDS = 47
LAYERS = range(1, 93)
SLABS = {"gate": 0, "up": 1, "down": 2}
EXPERTS = 616
EXPERT_BYTES = 2_838_528
TENSOR_BYTES = EXPERTS * EXPERT_BYTES
IQ2_XXS = 16
IQ2_XXS_BLOCK, IQ2_XXS_BLOCK_BYTES = 256, 66
NAME = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
# GGUF metadata value types -> struct format of a scalar (8 string, 9 array are handled apart)
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Reader:
    def __init__(self, handle, path):
        self.f, self.path = handle, path

    def take(self, n):
        data = self.f.read(n)
        if len(data) != n:
            raise ValueError(f"{self.path.name}: truncated GGUF header")
        return data

    def scalar(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.scalar("Q")
        if n > 1 << 24:
            raise ValueError(f"{self.path.name}: GGUF string of {n} bytes")
        return self.take(n).decode("utf-8")

    def value(self, kind):
        if kind in SCALAR:
            return self.scalar(SCALAR[kind])
        if kind == 8:
            return self.string()
        if kind == 9:
            inner, count = self.scalar("I"), self.scalar("Q")
            if inner in SCALAR:   # skip numeric arrays without decoding them
                self.f.seek(count * struct.calcsize(SCALAR[inner]), os.SEEK_CUR)
                return None
            if inner == 8:        # skip string arrays (the vocabulary) without decoding them
                for _ in range(count):
                    self.f.seek(self.scalar("Q"), os.SEEK_CUR)
                return None
            for _ in range(count):
                self.value(inner)
            return None
        raise ValueError(f"{self.path.name}: unknown GGUF value type {kind}")


def read_tensors(path):
    """[(name, ggml_type, dims, abs_offset)] of one GGUF file."""
    with open(path, "rb") as handle:
        r = Reader(handle, path)
        if r.take(4) != GGUF_MAGIC:
            raise ValueError(f"{path.name}: not a GGUF file")
        version = r.scalar("I")
        if version not in (2, 3):
            raise ValueError(f"{path.name}: GGUF version {version} is not 2 or 3")
        n_tensors, n_kv = r.scalar("Q"), r.scalar("Q")
        alignment = DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            key = r.string()
            value = r.value(r.scalar("I"))
            if key == "general.alignment":
                alignment = int(value)
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"{path.name}: general.alignment {alignment} is not a power of two")
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.scalar("I")
            if not 1 <= n_dims <= 4:
                raise ValueError(f"{path.name}: {name} has {n_dims} dimensions")
            dims = [r.scalar("Q") for _ in range(n_dims)]
            infos.append((name, r.scalar("I"), dims, r.scalar("Q")))
        data_start = -(-handle.tell() // alignment) * alignment
    return [(name, kind, dims, data_start + offset) for name, kind, dims, offset in infos]


def iq2_xxs_bytes(dims):
    elements = 1
    for d in dims:
        elements *= d
    if dims[0] % IQ2_XXS_BLOCK:
        raise ValueError(f"row of {dims[0]} is not a multiple of {IQ2_XXS_BLOCK}")
    return elements // IQ2_XXS_BLOCK * IQ2_XXS_BLOCK_BYTES


def shard_paths(model_dir):
    shards = sorted(Path(model_dir).glob(f"*-of-{SHARDS:05d}.gguf"))
    if len(shards) != SHARDS:
        raise ValueError(f"expected {SHARDS} GGUF shards in {model_dir}, found {len(shards)}")
    for idx, shard in enumerate(shards, start=1):
        if not shard.name.endswith(f"-{idx:05d}-of-{SHARDS:05d}.gguf"):
            raise ValueError(f"shard numbering breaks at #{idx}: {shard.name}")
    return [shard.resolve() for shard in shards]


def build_index(model_dir):
    rows = {}
    for shard in shard_paths(model_dir):
        size = shard.stat().st_size
        for name, kind, dims, offset in read_tensors(shard):
            matched = NAME.fullmatch(name)
            if not matched:
                continue
            layer, slab = int(matched.group(1)), SLABS[matched.group(2)]
            if layer not in LAYERS:
                raise ValueError(f"{shard.name}: {name} is outside layers 1..92")
            if kind != IQ2_XXS:
                raise ValueError(f"{shard.name}: {name} is GGML type {kind}, not IQ2_XXS ({IQ2_XXS})")
            nbytes = iq2_xxs_bytes(dims)
            if nbytes != TENSOR_BYTES or dims[-1] != EXPERTS:
                raise ValueError(f"{shard.name}: {name} has {nbytes} bytes over {dims}, not {EXPERTS} x {EXPERT_BYTES}")
            if offset + nbytes > size:
                raise ValueError(f"{shard.name}: {name} ends at {offset + nbytes}, past the file's {size} bytes")
            if (layer, slab) in rows:
                raise ValueError(f"{name} appears twice ({rows[layer, slab][2].name} and {shard.name})")
            rows[layer, slab] = (offset, nbytes, shard)
    missing = sorted({(layer, slab) for layer in LAYERS for slab in SLABS.values()} - set(rows))
    if missing:
        raise ValueError(f"{len(missing)} of {len(LAYERS) * len(SLABS)} routed tensors are missing, first {missing[:3]}")
    return "".join(f"{layer}\t{slab}\t{offset}\t{nbytes}\t{json.dumps(str(path), ensure_ascii=False)}\n"
                   for (layer, slab), (offset, nbytes, path) in sorted(rows.items()))


def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="write here instead of stdout")
    args = parser.parse_args(argv)
    try:
        text = build_index(args.model_dir)
    except (OSError, ValueError, UnicodeDecodeError, struct.error) as exc:
        raise SystemExit(f"[FATAL] generate_source_index: {exc}")
    if args.output:
        write_atomic(args.output, text)
        print(f"[Source index] {text.count(chr(10))} rows from {SHARDS} shards -> {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
