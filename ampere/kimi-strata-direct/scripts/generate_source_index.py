#!/usr/bin/env python3
"""Write the Strata direct-store source index from the GGUF shard headers of a model directory.

    python3 generate_source_index.py MODEL_DIR [-o OUT]

The index has 276 tab-separated rows, one for each blk.<L>.ffn_{gate,up,down}_exps.weight with L in 1..92:

    layer  slab  abs_offset  bytes  "path"

slab is 0 for gate, 1 for up and 2 for down; abs_offset is the tensor's byte offset in its shard file (the
shard's data section start plus the tensor's offset); bytes is <experts> * 2,838,528; path is the shard's
absolute path, quoted as JSON (which the engine reads with std::quoted). Rows are sorted by layer, then slab.

Supports both pruned (616E) and unpruned (896E) uniform IQ2_XXS Kimi K3.1 Pro GGUF packs with any shard
count (auto-detected from *-of-NNNNN.gguf or a single unsharded .gguf file). Only headers are read.
Without -o the index goes to stdout; with -o it is written to a temporary file and renamed.
"""
import argparse
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

LAYERS = range(1, 93)
SLABS = {"gate": 0, "up": 1, "down": 2}
MAX_EXPERTS = 1024
EXPERT_BYTES = 2_838_528
IQ2_XXS = 16
IQ2_XXS_BLOCK, IQ2_XXS_BLOCK_BYTES = 256, 66
NAME = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 39: "MXFP4",
}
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
    root = Path(model_dir)
    if not root.is_dir():
        raise ValueError(f"model directory not found: {model_dir}")
    ggufs = sorted(p for p in root.glob("*.gguf") if p.is_file())
    if not ggufs:
        raise ValueError(f"no GGUF shards found in {model_dir}")

    sharded = []
    for p in ggufs:
        m = SHARD_RE.match(p.name)
        if m:
            sharded.append((m.group(1), int(m.group(2)), int(m.group(3)), p))

    if sharded:
        groups = {}
        for prefix, idx, total, p in sharded:
            groups.setdefault((prefix, total), []).append((idx, p))
        if len(groups) != 1:
            raise ValueError(f"multiple shard sets found in {model_dir}: {sorted(k[0] for k in groups)}")
        (_, total), items = next(iter(groups.items()))
        if total < 1:
            raise ValueError(f"invalid shard total {total} in {model_dir}")
        items.sort(key=lambda x: x[0])
        if len(items) != total:
            raise ValueError(f"expected {total} GGUF shards in {model_dir}, found {len(items)}")
        for expected_idx, (idx, shard) in enumerate(items, start=1):
            if idx != expected_idx:
                raise ValueError(f"shard numbering breaks at #{expected_idx}: {shard.name}")
        return [shard.resolve() for _, shard in items]

    # Single unsharded GGUF (excluding auxiliary mmproj/draft files when present)
    non_aux = [p for p in ggufs if not any(k in p.name.lower() for k in ("mmproj", "dspark", "draft"))]
    if len(non_aux) == 1:
        return [non_aux[0].resolve()]
    raise ValueError(f"could not identify a sharded (*-of-NNNNN.gguf) or single model GGUF in {model_dir}")


def build_index(model_dir):
    shards = shard_paths(model_dir)
    rows = {}
    experts = None
    for shard in shards:
        size = shard.stat().st_size
        for name, kind, dims, offset in read_tensors(shard):
            matched = NAME.fullmatch(name)
            if not matched:
                continue
            layer, slab = int(matched.group(1)), SLABS[matched.group(2)]
            if layer not in LAYERS:
                raise ValueError(f"{shard.name}: {name} is outside layers 1..92")
            if kind != IQ2_XXS:
                tname = GGML_TYPE_NAMES.get(kind, str(kind))
                raise ValueError(
                    f"{shard.name}: {name} is GGML type {tname} ({kind}), not IQ2_XXS ({IQ2_XXS}). "
                    "libk31_strata_direct.so accelerates uniform IQ2_XXS packs (616E or 896E); "
                    "for mixed-quant GGUFs (e.g. KLX-IQ2_XXS with IQ1_S/IQ2_S layers), run llama-server "
                    "directly with --cpu-moe --moe-cache-mib <MiB> --moe-cache-cpu-share 0.35 (without K31_STRATA_MOE=1)"
                )
            if len(dims) != 3:
                raise ValueError(f"{shard.name}: {name} has {len(dims)} dimensions {dims}, expected 3")
            n_exp = int(dims[-1])
            if not 1 <= n_exp <= MAX_EXPERTS:
                raise ValueError(f"{shard.name}: {name} has {n_exp} experts, outside 1..{MAX_EXPERTS}")
            if experts is None:
                experts = n_exp
            elif n_exp != experts:
                raise ValueError(f"{shard.name}: {name} has {n_exp} experts, expected {experts}")
            nbytes = iq2_xxs_bytes(dims)
            expected_bytes = experts * EXPERT_BYTES
            if nbytes != expected_bytes:
                raise ValueError(f"{shard.name}: {name} has {nbytes} bytes over {dims}, not {experts} x {EXPERT_BYTES}")
            if offset + nbytes > size:
                raise ValueError(f"{shard.name}: {name} ends at {offset + nbytes}, past the file's {size} bytes")
            if (layer, slab) in rows:
                raise ValueError(f"{name} appears twice ({rows[layer, slab][2].name} and {shard.name})")
            rows[layer, slab] = (offset, nbytes, shard)
    missing = sorted({(layer, slab) for layer in LAYERS for slab in SLABS.values()} - set(rows))
    if missing:
        raise ValueError(f"{len(missing)} of {len(LAYERS) * len(SLABS)} routed tensors are missing, first {missing[:3]}")
    return "".join(f"{layer}\t{slab}\t{offset}\t{nbytes}\t{json.dumps(str(path), ensure_ascii=False)}\n"
                   for (layer, slab), (offset, nbytes, path) in sorted(rows.items())), len(shards), experts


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
        text, n_shards, n_experts = build_index(args.model_dir)
    except (OSError, ValueError, UnicodeDecodeError, struct.error) as exc:
        raise SystemExit(f"[FATAL] generate_source_index: {exc}")
    if args.output:
        write_atomic(args.output, text)
        print(f"[Source index] {text.count(chr(10))} rows ({n_experts} experts) from {n_shards} shard(s) -> {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
