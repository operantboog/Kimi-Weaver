#!/usr/bin/env python3
"""K31MUL01 bank builder. Stdlib orchestration and an offline C++20 codec."""
import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PAGE, H, I = 4096, 3584, 3072
IQ2 = 3 * H * I // 256 * 66
SHAPES = dict(gate=(H, I), up=(H, I), down=(I, H))
TYPES = dict(fp32=0, bf16=30, iq2_xxs=16)
PROFILES = {
    "D616-S3": (616, 1, 30, ((2, 2, 3), (0, 0, 0), (0, 0, 0))),
    "D896-M1": (896, 2, 92, ((2, 2, 2), (2, 2, 3), (2, 2, 4))),
    "D896-M2": (896, 2, 92, ((2, 2, 2), (2, 2, 3), (3, 3, 4))),
}
HEADER = struct.Struct("<8s15I4xQQ32s")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def band(layer):
    return int(layer > 30) + int(layer > 61)


def record_header(rates):
    at, offsets = 128, []
    for rate, (k, n) in zip(rates, SHAPES.values()):
        su = at + k*n//16*rate
        offsets.extend((at, su, su + 2*k))
        at = su + 2*(k+n)
    return struct.pack("<4s16I60x", b"KMUL", 1, H, I, *rates, at, *offsets)


def plan(profile, start=1, end=None, experts=None, directory=None):
    count, mode, limit, bands = PROFILES[profile]
    end = limit if end is None else end
    experts = count if experts is None else experts
    require(1 <= start <= end <= limit and 1 <= experts <= 896, "invalid bank geometry")
    sizes = [0 if not sum(r) else 128 + sum(r)*H*I//16 + 6*(H+I) for r in bands]
    lengths = [sizes[band(layer)] for layer in range(start, end+1)]
    payload = experts * sum(lengths)
    delta = payload - IQ2 * experts * len(lengths)
    # Per rank, one record, seven FP32 rows and weights, and launch scratch.
    staging = max(lengths) + 4*(7*(H+1) + 7*(2*H+I)//2 + 1)
    result = dict(profile=profile, start_layer=start, end_layer=end, n_experts=experts,
                  mode=mode, rates=bands, bytes_per_expert=sizes, payload_bytes=payload,
                  total_file_bytes=PAGE+payload, gross_disk_gib=(PAGE+payload)/2**30,
                  iq2_xxs_bytes_per_expert=IQ2, net_delta_over_iq2_bytes=delta,
                  replacement_delta_gib=delta/2**30, per_rank_staging_bytes=staging,
                  per_rank_staging_delta_over_iq2_slot=staging-IQ2,
                  backend_increment_bytes_per_rank=staging if mode == 1 else None)
    if directory is not None:
        result["free_bytes"] = shutil.disk_usage(directory).free
        result["fits"] = result["free_bytes"] >= PAGE+payload
    return result


def header(p, digest):
    return HEADER.pack(b"K31MUL01", 1, PAGE, p["start_layer"], p["end_layer"],
                       p["n_experts"], p["mode"], *sum(p["rates"], ()),
                       p["payload_bytes"], p["total_file_bytes"], digest).ljust(PAGE, b"\0")


def read(f, n):
    b = f.read(n)
    require(len(b) == n, "truncated input")
    return b


def matrix_bytes(kind):
    require(kind in TYPES.values(), "expected FP32, BF16 or IQ2_XXS")
    return {0: 4*H*I, 30: 2*H*I, 16: IQ2//3}[kind]


def gguf(f, p):
    """Index selected expert tensors without materializing weights or tokenizer arrays."""
    size = os.fstat(f.fileno()).st_size

    def unpack(fmt):
        return struct.unpack(fmt, read(f, struct.calcsize(fmt)))

    def string():
        n, = unpack("<Q")
        require(n <= 2**20, "oversized name")
        return read(f, n).decode("utf8")

    def skip(kind, count=1):
        widths = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
        require(kind < len(widths) and kind != 9 and count <= 2**32, "invalid metadata")
        if kind == 8:
            for _ in range(count):
                n, = unpack("<Q")
                require(n <= size - f.tell(), "truncated string")
                f.seek(n, 1)
        else:
            require(count * widths[kind] <= size - f.tell(), "truncated array")
            f.seek(count * widths[kind], 1)

    magic, version, nt, nk = unpack("<4sIQQ")
    require(magic == b"GGUF" and version in (2, 3) and max(nt, nk) <= 2**20, "bad GGUF")
    alignment = 32
    for _ in range(nk):
        key = string()
        kind, = unpack("<I")
        if key == "general.alignment":
            require(kind == 4, "invalid alignment type")
            alignment, = unpack("<I")
            require(0 < alignment <= 2**20 and not alignment & (alignment-1), "alignment")
        elif kind == 9:
            skip(*unpack("<IQ"))
        else:
            skip(kind)
    selected = {f"blk.{l}.ffn_{name}_exps.weight": (l, name)
                for l in range(p["start_layer"], p["end_layer"]+1) for name in SHAPES}
    entries = []
    for _ in range(nt):
        name = string()
        ndim, = unpack("<I")
        require(1 <= ndim <= 4, "rank")
        dims = unpack("<" + "Q"*ndim)
        kind, offset = unpack("<IQ")
        require(offset % alignment == 0, "unaligned tensor")
        entries.append((offset, name, dims, kind))
    base = (f.tell()+alignment-1)//alignment*alignment
    entries.sort()
    for i, (offset, name, dims, kind) in enumerate(entries):
        limit = entries[i+1][0] if i+1 < nt else size-base
        require(offset < limit <= size-base, "overlapping or invalid tensor offsets")
        if name in selected:
            key = selected[name]
            require(dims == (*SHAPES[key[1]], p["n_experts"]), "expert shape mismatch")
            stride = matrix_bytes(kind)
            require(offset + stride*p["n_experts"] <= limit, "expert overlaps next tensor or EOF")
            yield key, (f, base+offset, kind, stride)


@contextlib.contextmanager
def codec():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp)/"codec.so"
        src = ROOT.parent/"review/kimi-mul1-sidecar/codec.cpp"
        subprocess.run(["c++", "-std=c++20", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                        "-pthread", "-I", ROOT/"csrc", src, "-o", so], check=True)
        lib = ctypes.CDLL(str(so))
        lib.encode_matrix.argtypes = [ctypes.c_void_p, *([ctypes.c_int]*4), ctypes.c_void_p,
                                      ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int]
        lib.decode_tile.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_float)]
        lib.decode_tile.restype = None
        lib.unpack_matry.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p]
        lib.unpack_matry.restype = None
        lib.check_bank.argtypes = [ctypes.c_char_p, ctypes.c_uint]
        yield lib


def encode(lib, raw, kind, k, n, rate, threads, solver):
    require(0 < k <= H and 0 < n <= H and k % 128 == n % 128 == 0 and rate in (2, 3, 4),
            "invalid codec dimensions")
    require(len(raw) == matrix_bytes(kind)*k*n//(H*I), "matrix byte count")
    require(solver in ("exact", "beam") and 1 <= threads <= 64, "solver configuration")
    out = ctypes.create_string_buffer(k*n//16*rate + 2*(k+n))
    stats = (ctypes.c_double * 5)()
    code = lib.encode_matrix(raw, kind, k, n, rate, out, stats, threads, solver == "beam")
    require(code == 0, f"matrix encode failed ({code})")
    return out.raw, list(stats)


def metrics(total):
    xx, yy, xy, err, peak = total
    return dict(relative_l2=math.sqrt(err/xx) if xx else (None if err else 0.0),
                cosine_similarity=xy/math.sqrt(xx*yy) if xx and yy else None, max_abs_error=peak)


def marked_shards(shards):
    markers = {Path(s).resolve().parent/"matryoshka_forge_manifest.json" for s in shards}
    marked = [path for path in markers if path.exists()]
    if not marked:
        return False
    require(len(markers) == 1, "mixed forge roots")
    marker = json.loads(marked[0].read_text())
    require(isinstance(marker, dict) and marker.get("schema") == "K31_MATRYOSHKA_12S_V11",
            "unknown Matryoshka forge schema")
    return True


def tensor(index, layer, name, expert):
    f, offset, kind, stride = index[layer, name]
    f.seek(offset + expert*stride)
    return read(f, stride)


def build(args, p):
    synthetic = args.command == "build-synthetic"
    path = args.output
    require(not path.exists(), "output already exists")
    if synthetic:
        require(p["payload_bytes"] <= 64*2**20, "synthetic cap is 64 MiB")
    require(shutil.disk_usage(path.parent).free >= p["total_file_bytes"], "insufficient free space")
    rng = random.Random(31)
    sha = hashlib.sha256()
    report = {}
    with contextlib.ExitStack() as stack:
        index = {}
        matry = False
        if args.command == "encode-gguf":
            matry = marked_shards(args.gguf)
            for shard in args.gguf:
                f = stack.enter_context(open(shard, "rb"))
                for key, info in gguf(f, p):
                    require(key not in index, "duplicate expert tensor")
                    index[key] = info
            require(len(index) == 3*(p["end_layer"]-p["start_layer"]+1), "missing expert tensor")
            if matry:
                require(all(v[2] == 16 for v in index.values()), "12S requires IQ2_XXS slabs")
        elif not synthetic:
            stream = sys.stdin.buffer if args.input == "-" else stack.enter_context(open(args.input, "rb"))
        if not synthetic:
            lib = stack.enter_context(codec())
        tmp = stack.enter_context(tempfile.NamedTemporaryFile(dir=path.parent, delete=False))
        stack.callback(os.unlink, tmp.name)
        tmp.write(bytes(PAGE))

        def emit(b):
            tmp.write(b)
            sha.update(b)

        for layer in range(p["start_layer"], p["end_layer"]+1):
            r = p["rates"][band(layer)]
            totals = {name: [0.0]*5 for name in SHAPES}
            for expert in range(p["n_experts"]):
                emit(record_header(r))
                if matry:
                    slabs = b"".join(tensor(index, layer, name, expert) for name in SHAPES)
                for rate, (name, (k, n)) in zip(r, SHAPES.items()):
                    if synthetic:
                        emit(rng.randbytes(k*n//16*rate))
                        emit(struct.pack("<e", 0.125)*(k+n))
                        continue
                    if matry:
                        kind = 16
                        raw = ctypes.create_string_buffer(IQ2//3)
                        lib.unpack_matry(slabs, list(SHAPES).index(name), raw)
                    elif index:
                        kind = index[layer, name][2]
                        raw = tensor(index, layer, name, expert)
                    else:
                        kind = TYPES[args.dtype]
                        raw = read(stream, matrix_bytes(kind))
                    data, stats = encode(lib, raw, kind, k, n, rate, args.threads, args.solver)
                    emit(data)
                    for j, v in enumerate(stats):
                        totals[name][j] = max(totals[name][j], v) if j == 4 else totals[name][j]+v
            if not synthetic:
                report[layer] = {name: metrics(v) for name, v in totals.items()}
                print(json.dumps(dict(layer=layer, matrices=report[layer]), allow_nan=False), file=sys.stderr)
        if args.command == "encode-stream":
            require(not stream.read(1), "trailing input")
        require(tmp.tell() == p["total_file_bytes"], "size mismatch")
        tmp.seek(0)
        tmp.write(header(p, sha.digest()))
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)  # atomic no-replace publication on the destination filesystem
    return dict(**p, payload_sha256=sha.hexdigest(), distortion=report,
                solver="synthetic" if synthetic else args.solver,
                source_layout="matry12" if matry else args.command)


def decode_tile(raw, rate):
    bits = 128*rate
    word = int.from_bytes(b"".join(raw[i:i+4][::-1] for i in range(0, len(raw), 4)), "big")
    word |= (word & 65535) << bits
    vals = [0.0]*256
    for j in range(256):
        state = (word >> (bits-(j+1)*rate//2)) & 65535
        total = sum(((state*0x83dcd12d) & 0xffffffff).to_bytes(4, "little"))
        lane, i = divmod(j, 8)
        k, n = 2*(lane % 4)+(i & 1)+4*(i & 2), lane//4+2*(i & 4)
        v = total*float.fromhex("0x1.bb8p-8") - float.fromhex("0x1.bap1")
        vals[16*k+n], = struct.unpack("<e", struct.pack("<e", v))
    return struct.pack("<256f", *vals)


def verify(path, expected=None):
    with open(path, "rb") as f:
        raw = read(f, PAGE)
        fields = HEADER.unpack_from(raw)
        start, end, count = fields[3:6]
        require(expected is None or count == expected, "n_experts mismatch")
        profile = "D616-S3" if fields[6] == 1 else ("D896-M2" if fields[13] == 3 else "D896-M1")
        p = plan(profile, start, end, count)
        require(raw == header(p, fields[-1]), "invalid header")
        require(os.fstat(f.fileno()).st_size == p["total_file_bytes"], "size mismatch")
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 << 20), b""):
            sha.update(chunk)
        require(sha.digest() == fields[-1], "bad payload SHA-256")
        rng = random.Random(sha.digest())
        with codec() as lib:
            require(lib.check_bank(os.fsencode(path), count) == 0, "C++ record validation failed")
            at = PAGE
            for layer in range(start, end+1):
                rates = p["rates"][band(layer)]
                size = p["bytes_per_expert"][band(layer)]
                f.seek(at + rng.randrange(count)*size)
                rec = read(f, size)
                require(rec[:128] == record_header(rates), "record layout mismatch")
                for rate, off in zip(rates, struct.unpack_from("<9I", rec, 32)[::3]):
                    tile = off + rng.randrange(H*I//256)*rate*16
                    data = rec[tile:tile+rate*16]
                    vals = (ctypes.c_float * 256)()
                    lib.decode_tile(data, rate, vals)
                    require(bytes(vals) == decode_tile(data, rate), "C++ tile mismatch")
                at += size*count
    return dict(**p, payload_sha256=sha.hexdigest(), records_validated=(end-start+1)*count,
                parity_tiles=3*(end-start+1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ("plan", "build-synthetic", "encode-stream", "encode-gguf", "verify"):
        sub = commands.add_parser(cmd)
        sub.add_argument("--n-experts", type=int)
        if cmd == "verify":
            sub.add_argument("file", type=Path)
            continue
        sub.add_argument("--profile", choices=PROFILES, default="D616-S3")
        sub.add_argument("--start-layer", type=int, default=1)
        sub.add_argument("--end-layer", type=int)
        if cmd == "plan":
            sub.add_argument("--check-free-dir")
            continue
        sub.add_argument("--output", type=Path, required=True)
        if cmd.startswith("encode"):
            sub.add_argument("--threads", type=int, default=1, choices=range(1, 65))
            sub.add_argument("--solver", choices=("exact", "beam"), default="exact")
            if cmd == "encode-stream":
                sub.add_argument("--input", default="-")
                sub.add_argument("--dtype", choices=TYPES, default="fp32")
            else:
                sub.add_argument("gguf", nargs="+")
    args = parser.parse_args()
    if args.command == "verify":
        return verify(args.file, args.n_experts)
    if args.command == "build-synthetic":
        if args.n_experts is None:
            args.n_experts = 1
        if args.end_layer is None:
            args.end_layer = args.start_layer
    p = plan(args.profile, args.start_layer, args.end_layer, args.n_experts,
             getattr(args, "check_free_dir", None))
    return p if args.command == "plan" else build(args, p)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), allow_nan=False, sort_keys=True))
    except (ValueError, OSError, subprocess.CalledProcessError, struct.error) as exc:
        sys.exit(f"KMUL error: {exc}")
