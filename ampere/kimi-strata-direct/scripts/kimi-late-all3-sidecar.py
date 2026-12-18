#!/usr/bin/env python3
"""Build and screen immutable late-band K31LA301 banks offline."""
import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PAGE, H, I = 4096, 3584, 3072
BLOCKS = H*I//256
IQ2 = 3*BLOCKS*66
SHAPES = dict(gate=(H, I), up=(H, I), down=(I, H))
PROFILES = {"q2_q2_q3": (84, 84, 110), "q2_q2_mxfp4": (84, 84, 136),
            "q3_q3_q3": (110, 110, 110)}
HEADER = struct.Struct("<8s6IQQ32s")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def plan(profile, start=62, end=92, experts=616, directory=None):
    require(profile in PROFILES and 62 <= start <= end <= 92 and 1 <= experts <= 896,
            "invalid bank geometry")
    sizes = [BLOCKS*r for r in PROFILES[profile]]
    records = (end-start+1)*experts
    payload = sum(sizes)*records
    delta = payload-IQ2*records
    require(payload+PAGE < 2**63 and all(n % 16 == 0 for n in sizes), "invalid extent")
    p = dict(profile=profile, start_layer=start, end_layer=end, n_experts=experts,
             matrix_bytes=sizes, bytes_per_expert=sum(sizes), payload_bytes=payload,
             total_file_bytes=payload+PAGE, iq2_xxs_bytes_per_expert=IQ2,
             net_delta_over_iq2_bytes=delta, replacement_delta_gib=delta/2**30,
             disk_delta_bytes=PAGE+payload, per_rank_record_and_scratch_bytes=sum(sizes)+7*I*4+32)
    if directory:
        p["free_bytes"] = shutil.disk_usage(directory).free
        p["fits"] = p["free_bytes"] >= PAGE+payload
    return p


def header(p, digest=bytes(32)):
    return HEADER.pack(b"K31LA301", 1, PAGE, p["start_layer"], p["end_layer"],
                       p["n_experts"], list(PROFILES).index(p["profile"])+1,
                       p["payload_bytes"], p["total_file_bytes"], digest).ljust(PAGE, b"\0")


def read(f, n):
    b = f.read(n)
    require(len(b) == n, "truncated input")
    return b


def matrix_bytes(kind):
    sizes = {0: 1024, 1: 512, 10: 84, 11: 110, 16: 66, 30: 512, 39: 136}
    require(kind in sizes, "unsupported expert GGUF type")
    return sizes[kind]*BLOCKS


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
        src = ROOT.parent/"review/kimi-late-all3-expert-exec/codec.cpp"
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                        "-pthread", "-I", ROOT/"csrc", src, "-o", so], check=True)
        lib = ctypes.CDLL(str(so))
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        lib.encode_matrix.argtypes = [ptr, integer, integer, integer, integer, ptr, ptr]
        lib.quant.argtypes = [ptr, integer, ptr, ptr]
        lib.unpack_matry.argtypes = [ptr, integer, ptr]
        lib.unpack_matry.restype = None
        lib.check_bank.argtypes = [ctypes.c_char_p, integer, integer, integer, integer, ptr]
        yield lib


def stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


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


def build(args, p, lib=None):
    synthetic = args.command == "build-synthetic"
    path = args.output
    require(not path.exists(), "output already exists")
    if synthetic:
        require(p["payload_bytes"] <= 64*2**20, "synthetic cap is 64 MiB")
    require(shutil.disk_usage(path.parent).free >= p["total_file_bytes"], "insufficient free space")
    sha = hashlib.sha256(header(p))
    report, index, sources = {}, {}, {}
    matry = False
    with contextlib.ExitStack() as stack:
        if not synthetic:
            matry = marked_shards(args.gguf)
            for shard in args.gguf:
                f = stack.enter_context(open(shard, "rb"))
                sources[f] = stamp(os.fstat(f.fileno()))
                for key, info in gguf(f, p):
                    require(key not in index, "duplicate expert tensor")
                    index[key] = info
            require(len(index) == 3*(p["end_layer"]-p["start_layer"]+1), "missing expert tensor")
            if matry:
                require(all(v[2] == 16 for v in index.values()), "12S requires IQ2_XXS slabs")
            if lib is None:
                lib = stack.enter_context(codec())
        tmp = stack.enter_context(tempfile.NamedTemporaryFile(dir=path.parent, delete=False))
        stack.callback(os.unlink, tmp.name)
        tmp.write(header(p))
        for layer in range(p["start_layer"], p["end_layer"]+1):
            totals = {name: (ctypes.c_double*5)() for name in SHAPES}
            for expert in range(p["n_experts"]):
                if matry:
                    slabs = b"".join(tensor(index, layer, name, expert) for name in SHAPES)
                for j, (name, (k, n)) in enumerate(SHAPES.items()):
                    rate = PROFILES[p["profile"]][j]
                    if synthetic:
                        if rate == 136:
                            out = (b"\x21"*(I//2)+b"\x78"*(I//32))*H
                        else:
                            tail = struct.pack("<ee", .125, .0625) if rate == 84 else struct.pack("<e", .125)
                            out = (b"\x55"*(rate-len(tail))+tail)*BLOCKS
                    else:
                        kind = index[layer, name][2]
                        if matry:
                            raw = ctypes.create_string_buffer(IQ2//3)
                            lib.unpack_matry(slabs, j, raw)
                        else:
                            raw = tensor(index, layer, name, expert)
                        out = ctypes.create_string_buffer(BLOCKS*rate)
                        require(lib.encode_matrix(raw, kind, k, n, rate, out, totals[name]) == 0,
                                "invalid weight or encoding failure")
                        del raw
                    tmp.write(out)
                    sha.update(out)
                    del out
            if not synthetic:
                report[layer] = {name: metrics(v) for name, v in totals.items()}
                print(json.dumps(dict(layer=layer, matrices=report[layer]), allow_nan=False), file=sys.stderr)
        require(tmp.tell() == p["total_file_bytes"], "size mismatch")
        tmp.seek(0)
        tmp.write(header(p, sha.digest()))
        tmp.flush()
        os.fsync(tmp.fileno())
        for f, initial in sources.items():
            require(stamp(os.fstat(f.fileno())) == initial == stamp(os.stat(f.name)), "source changed")
        os.link(tmp.name, path)
    return dict(**p, sha256=sha.hexdigest(), distortion=report,
                source_layout="matry12" if matry else args.command)


def verify(path, expected=None, lib=None):
    with open(path, "rb") as f, contextlib.ExitStack() as stack:
        initial = stamp(os.fstat(f.fileno()))
        raw = read(f, PAGE)
        fields = HEADER.unpack_from(raw)
        start, end, count, mode = fields[3:7]
        require(1 <= mode <= len(PROFILES) and (expected is None or count == expected), "mode or count")
        p = plan(list(PROFILES)[mode-1], start, end, count)
        require(raw == header(p, fields[-1]) and initial[2] == p["total_file_bytes"], "header or size")
        sha = hashlib.sha256(header(p))
        for chunk in iter(lambda: f.read(4 << 20), b""):
            sha.update(chunk)
        require(sha.digest() == fields[-1], "bad SHA-256")
        if lib is None:
            lib = stack.enter_context(codec())
        require(lib.check_bank(os.fsencode(path), mode, start, end, count, sha.digest()) == 0,
                "C++ bank validation failed")
        require(initial == stamp(os.fstat(f.fileno())) == stamp(os.lstat(path)), "bank changed")
    return dict(**p, sha256=sha.hexdigest(), records_validated=(end-start+1)*count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ("plan", "build-synthetic", "encode-gguf", "verify"):
        sub = commands.add_parser(cmd)
        sub.add_argument("--n-experts", type=int)
        if cmd == "verify":
            sub.add_argument("file", type=Path)
            continue
        sub.add_argument("--profile", choices=PROFILES, default="q2_q2_q3")
        sub.add_argument("--start-layer", type=int, default=62)
        sub.add_argument("--end-layer", type=int)
        if cmd == "plan":
            sub.add_argument("--check-free-dir")
            continue
        sub.add_argument("--output", type=Path, required=True)
        if cmd == "encode-gguf":
            sub.add_argument("gguf", nargs="+")
    a = parser.parse_args()
    if a.command == "verify":
        return verify(a.file, a.n_experts)
    synthetic = a.command == "build-synthetic"
    end = a.end_layer if a.end_layer is not None else (a.start_layer if synthetic else 92)
    n = a.n_experts if a.n_experts is not None else (1 if synthetic else 616)
    p = plan(a.profile, a.start_layer, end, n, getattr(a, "check_free_dir", None))
    return p if a.command == "plan" else build(a, p)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), allow_nan=False, sort_keys=True))
    except (ValueError, OSError, subprocess.CalledProcessError, struct.error) as exc:
        sys.exit(f"K31LA301 error: {exc}")
