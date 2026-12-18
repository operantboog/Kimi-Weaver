#!/usr/bin/env python3
"""Offline, row-streamed IQ2_XXS refinement. Original GGUF shards always open read-only."""
import argparse
import contextlib
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
bank = runpy.run_path(str(ROOT/"scripts/kimi-mul1-sidecar.py"))
iq = runpy.run_path(str(ROOT.parent/"review/quality-kimi-codes/iq2.py"))
H, I = 3584, 3072
EXPERT = iq["EXPERT"]
NAMES = tuple(bank["SHAPES"])
HEADER = struct.Struct("<8sIII32s")
FRAME = struct.Struct("<II32s32sI")
EDIT = struct.Struct("<IBB")
require = bank["require"]
read = bank["read"]


def sha(data):
    return hashlib.sha256(data).digest()


def integer(v, low, high):
    require(type(v) is int and low <= v <= high, "integer out of range")
    return v


def plan(n):
    integer(n, 1, 896)
    return dict(experts=n, stripe_bytes=iq["STRIPE"], expert_bytes=EXPERT,
                bytes_per_layer=EXPERT*n, changed_runtime_bytes=0,
                grid_slots_per_expert=3*43008*32,
                max_delta_bytes_per_expert=FRAME.size+3*43008*32*EDIT.size)


@contextlib.contextmanager
def bridge():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d)/"solver.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-march=znver3", "-mavx2", "-mf16c",
                        "-mfma", "-ffp-contract=fast", "-shared", "-fPIC", "-I", ROOT/"csrc",
                        ROOT.parent/"review/kimi-iq2-macaq-refine/bridge.cpp", "-o", so], check=True)
        lib = ct.CDLL(str(so))
        i, ptr = ct.c_int, ct.c_void_p
        common = [ptr, ct.c_size_t, i, i, i, ptr, ptr, ptr]
        lib.fit.argtypes = common+[i, i, i, ptr]
        lib.predict.argtypes = common+[ptr, ptr]
        lib.decode.argtypes = [ptr, ptr]
        yield lib


def schema(path):
    raw = path.read_bytes()
    cfg = json.loads(raw)
    require(cfg["schema"] == "K31MQR-DATA-1" and cfg["cases"], "invalid calibration manifest")
    count = integer(cfg["experts"], 1, 896)
    seen, docs = set(), [set(), set()]
    for case in cfg["cases"]:
        key = integer(case["layer"], 1, 92), integer(case["expert"], 0, count-1)
        require(key not in seen and case["jobs"], "duplicate or empty expert")
        seen.add(key)
        require(isinstance(case["basis"], str) and case["basis"].strip(), "missing source/basis ID")
        require(len(bytes.fromhex(case["sha256"])) == 32, "missing expert hash")
        used = set()
        for job in case["jobs"]:
            name = job["projection"]
            require(name in NAMES and name not in used, "duplicate or unknown projection")
            used.add(name)
            rows = job["rows"]
            require(rows and rows == sorted(set(rows)), "rows must be unique and sorted")
            for r in rows:
                integer(r, 0, bank["SHAPES"][name][1]-1)
            for split, ids in zip(("fit", "holdout"), docs):
                batch = job[split]
                n = integer(len(batch["docs"]), 0, 1048576)
                require(len(batch["widths"]) == len(batch["mass"]) == n, "sample lengths")
                for doc, w, mass in zip(batch["docs"], batch["widths"], batch["mass"]):
                    require(isinstance(doc, str) and doc == doc.strip() and doc, "document ID")
                    ids.add(doc)
                    integer(w, 1, 12)
                    require(type(mass) in (int, float) and math.isfinite(mass) and 0 <= mass <= 1,
                            "route mass")
                missing = batch["missing_mass"]
                require(type(missing) in (int, float) and math.isfinite(missing) and missing >= 0,
                        "missing mass")
    require(docs[0].isdisjoint(docs[1]), "document overlap")
    return cfg, sha(raw)


def stamp(f):
    st = os.fstat(f.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@contextlib.contextmanager
def blob(root, spec, nbytes):
    with (root/spec["file"]).open("rb") as f:
        initial = stamp(f)
        require(initial[2] == nbytes, "calibration byte length")
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        require(h.hexdigest() == spec["sha256"], "calibration digest")
        f.seek(0)
        yield f
        require(initial == stamp(f), "calibration changed")


@contextlib.contextmanager
def shards(paths, cfg):
    require(bank["marked_shards"](paths), "striped forge manifest required")
    layers = {case["layer"] for case in cfg["cases"]}
    spec = dict(start_layer=min(layers), end_layer=max(layers), n_experts=cfg["experts"])
    index, stats = {}, {}
    with contextlib.ExitStack() as stack:
        for path in paths:
            f = stack.enter_context(open(path, "rb"))
            stats[f] = stamp(f)
            for key, info in bank["gguf"](f, spec):
                if key[0] in layers:
                    require(key not in index and info[2] == 16, "duplicate tensor or non-IQ2")
                    index[key] = info
        require(len(index) == 3*len(layers), "missing stripe slabs")
        yield index
        for f, old in stats.items():
            require(old == stamp(f) and os.path.samestat(os.stat(f.name), os.fstat(f.fileno())),
                    "source changed")


def base(index, case):
    raw = b"".join(bank["tensor"](index, case["layer"], name, case["expert"]) for name in NAMES)
    require(len(raw) == EXPERT and sha(raw).hex() == case["sha256"], "wrong expert identity")
    return raw


def slots(job, row, minimum):
    name = job["projection"]
    widths = job["fit"]["widths"]
    for col in range(0, bank["SHAPES"][name][0], 256):
        stripe = (col if name == "down" else row)//256
        if sum(w > stripe for w in widths) >= minimum:
            slab, body, _, _ = iq["locations"](name, row, col)
            yield slab*iq["SLAB"]+body


def allowed(case, minimum):
    mask = bytearray(EXPERT)
    for job in case["jobs"]:
        for r in job["rows"]:
            for off in slots(job, r, minimum):
                mask[off:off+64] = (b"\1"*4+b"\0"*4)*8
    return mask


def changes(old, new, case, minimum):
    mask = allowed(case, minimum)
    edits = bytearray()
    require(len(old) == len(new) == EXPERT, "wrong extent")
    for start in range(0, EXPERT, 64):
        if old[start:start+64] == new[start:start+64]:
            continue
        for j in range(start, start+64):
            if old[j] != new[j]:
                require(mask[j], "frozen metadata or uncovered row")
                edits.extend(EDIT.pack(j, old[j], new[j]))
    return edits


def apply(old, case, minimum, edits, digest):
    mask = allowed(case, minimum)
    patched = bytearray(old)
    last = -1
    for off, before, after in EDIT.iter_unpack(edits):
        require(last < off < EXPERT and mask[off] and old[off] == before and before != after,
                "illegal delta")
        patched[off], last = after, off
    require(sha(patched) == digest, "patched digest")
    return patched


@contextlib.contextmanager
def publish(path):
    require(not path.exists(), "destination exists")
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        yield f
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def exposure(job, minimum):
    b = job["fit"]
    rare = len(b["docs"]) < minimum
    return dict(samples=len(b["docs"]), rare=rare, route_mass=math.fsum(b["mass"]),
                missing_route_mass=b["missing_mass"]+(math.fsum(b["mass"]) if rare else 0))


@contextlib.contextmanager
def inputs(root, job, split):
    batch = job[split]
    p = NAMES.index(job["projection"])
    k = I if p == 2 else H
    n = len(batch["docs"])
    with blob(root, batch["x"], n*k*4) as f, blob(root, job["target"], len(job["rows"])*k*4) as t:
        x, widths = read(f, n*k*4), bytes(batch["widths"])
        yield p, n, x, widths, lambda: read(t, k*4)


def fit_case(lib, root, case, raw, minimum, passes, fast):
    buf = ct.create_string_buffer(raw, EXPERT)
    summary = []
    for job in case["jobs"]:
        info = exposure(job, minimum)
        rows = []
        with inputs(root, job, "fit") as (p, n, x, widths, target):
            for r in job["rows"]:
                out = (ct.c_double*5)()
                require(lib.fit(buf, EXPERT, p, r, n, x, widths, target(), minimum, passes,
                                int(fast), out) == 0, "invalid fit")
                require(out[1] <= out[0], "fit regression")
                rows.append(dict(row=r, before_sse=out[0], after_sse=out[1], edits=int(out[2]),
                                 passes=int(out[3]), skipped_blocks=int(out[4])))
        summary.append(dict(projection=job["projection"], rows=rows, **info))
    return buf.raw, summary


def refine(manifest, paths, output, minimum, passes, fast=True, lib=None):
    integer(minimum, 1, 1048576)
    integer(passes, 1, 64)
    cfg, identity = schema(manifest)
    count = 0
    with publish(output) as f, shards(paths, cfg) as index, contextlib.ExitStack() as stack:
        if lib is None:
            lib = stack.enter_context(bridge())
        h = hashlib.sha256()

        def emit(data):
            f.write(data)
            h.update(data)
        emit(HEADER.pack(b"K31MQR01", len(cfg["cases"]), minimum, passes, identity))
        for case in cfg["cases"]:
            raw = base(index, case)
            new, info = fit_case(lib, manifest.parent, case, raw, minimum, passes, fast)
            edits = changes(raw, new, case, minimum)
            require(apply(raw, case, minimum, edits, sha(new)) == new, "replay mismatch")
            size = len(edits)//EDIT.size
            require(size == sum(r["edits"] for j in info for r in j["rows"]), "edit count mismatch")
            count += size
            emit(FRAME.pack(case["layer"], case["expert"], sha(raw), sha(new), size))
            emit(edits)
            print(json.dumps(dict(layer=case["layer"], expert=case["expert"], fit=info),
                             allow_nan=False), file=sys.stderr)
        f.write(h.digest())
    return dict(edits=count, delta_bytes=output.stat().st_size, digest=h.hexdigest(),
                experts=len(cfg["cases"]), runtime_delta_bytes=0)


class Metrics:
    def __init__(self):
        self.n = 0
        self.xx = self.yy = self.xy = self.sse = self.peak = 0.

    def add(self, a, b):
        self.n += 1
        self.xx += a*a
        self.yy += b*b
        self.xy += a*b
        self.sse += (a-b)**2
        self.peak = max(self.peak, abs(a-b))

    def result(self):
        return dict(n=self.n, mse=self.sse/self.n if self.n else None, peak=self.peak,
                    cosine=self.xy/math.sqrt(self.xx*self.yy) if self.xx and self.yy else None)


def pair():
    return Metrics(), Metrics()


def report(stats):
    return dict(before=stats[0].result(), after=stats[1].result())


def screen(lib, root, case, old, new, minimum, pooled):
    out = []
    for job in case["jobs"]:
        batch = job["holdout"]
        rows, strata = [], {}
        with inputs(root, job, "holdout") as (p, n, x, widths, target):
            require(n > 0, "empty holdout")
            for r in job["rows"]:
                ref = target()
                truth, a, b = ((ct.c_double*n)() for _ in range(3))
                for rec, pred in ((old, a), (new, b)):
                    require(lib.predict(rec, EXPERT, p, r, n, x, widths, ref, truth, pred) == 0,
                            "invalid holdout")
                metrics = pair()
                for i in range(n):
                    width = widths[i]
                    if width not in strata:
                        strata[width] = pair()
                    for group in (pooled, metrics, strata[width]):
                        group[0].add(truth[i], a[i])
                        group[1].add(truth[i], b[i])
                rows.append(dict(row=r, **report(metrics),
                                 mse_delta=(metrics[1].sse-metrics[0].sse)/n,
                                 peak_delta=metrics[1].peak-metrics[0].peak))
        bands = {w: dict(**report(v), route_mass=math.fsum(m for m, width in
                 zip(batch["mass"], widths) if width == w)) for w, v in strata.items()}
        out.append(dict(projection=job["projection"], rows=rows,
                        worst_mse_row=max(rows, key=lambda r: r["mse_delta"]),
                        worst_peak_row=max(rows, key=lambda r: r["peak_delta"]),
                        regressions=sum(r["mse_delta"] > 0 for r in rows),
                        by_width=bands, holdout_missing_mass=batch["missing_mass"],
                        fit_coverage=exposure(job, minimum)))
    return out


def verify(manifest, paths, delta, holdout=False, lib=None):
    cfg, identity = schema(manifest)
    pooled, count = pair(), 0
    # Authenticate the full byte stream before emitting any holdout statistics.
    with delta.open("rb") as f, shards(paths, cfg) as index, contextlib.ExitStack() as stack:
        initial = stamp(f)
        h = hashlib.sha256()
        remaining = initial[2]-32
        require(remaining >= HEADER.size, "truncated delta")
        while remaining:
            piece = read(f, min(remaining, 1 << 20))
            h.update(piece)
            remaining -= len(piece)
        require(read(f, 32) == h.digest(), "delta checksum")
        f.seek(0)
        magic, cases, minimum, passes, manifest_hash = HEADER.unpack(read(f, HEADER.size))
        require(magic == b"K31MQR01" and cases == len(cfg["cases"]) and manifest_hash == identity,
                "wrong manifest or version")
        integer(minimum, 1, 1048576)
        integer(passes, 1, 64)
        if holdout and lib is None:
            lib = stack.enter_context(bridge())
        for case in cfg["cases"]:
            layer, expert, before, after, n = FRAME.unpack(read(f, FRAME.size))
            require((layer, expert) == (case["layer"], case["expert"]) and n <= 3*43008*32,
                    "wrong frame")
            raw = base(index, case)
            require(sha(raw) == before, "base digest")
            patched = apply(raw, case, minimum, read(f, n*EDIT.size), after)
            count += n
            if holdout:
                info = screen(lib, manifest.parent, case, raw, bytes(patched), minimum, pooled)
                print(json.dumps(dict(layer=layer, expert=expert, holdout=info), allow_nan=False),
                      file=sys.stderr)
        require(f.tell() == initial[2]-32 and stamp(f) == initial, "trailing data or changed delta")
    result = dict(edits=count, experts=cases, metadata_changes=0, digest=h.hexdigest())
    if holdout:
        result.update(report(pooled))
    return result


def synthetic(root):
    # Three logical rows cross all slab boundaries. Expert one is underexposed.
    rec = bytearray(EXPERT)
    jobs = []
    for name, row in zip(NAMES, (0, 1024, 3583)):
        k = I if name == "down" else H
        def save(suffix, data):
            path = root/(name+suffix)
            with path.open("xb") as f:
                f.write(data)
            return dict(file=path.name, sha256=sha(data).hex())
        slab, _, scale, _ = iq["locations"](name, row, 0)
        struct.pack_into("<e", rec, slab*iq["SLAB"]+scale, .125)
        target = [43/64, 25/64]+[.125]*254+[0.]*(k-256)
        job = dict(projection=name, rows=[row], target=save("-target", struct.pack(f"<{k}f", *target)))
        for split, n in (("fit", 8), ("holdout", 5)):
            x = bytearray(n*k*4)
            for i in range(n):
                struct.pack_into("<ff", x, 4*i*k, (i+1)/n, (-1)**i*(.25 if split=="fit" else .75))
            job[split] = dict(x=save("-"+split, x), docs=[split+str(i) for i in range(n)],
                              widths=[12 if i%2 else 6 for i in range(n)], mass=[.25]*n,
                              missing_mass=0.)
        jobs.append(job)
    rare = json.loads(json.dumps(jobs[0]))
    # Identity control with no training exposure and a separately specified donor.
    rare_target = struct.pack(f"<{H}f", *([.125]*256+[0.]*(H-256)))
    rare["target"] = save("-identity", rare_target)
    rare["fit"] = dict(x=dict(file="empty", sha256=sha(b"").hex()), docs=[], widths=[],
                       mass=[], missing_mass=.5)
    (root/"empty").touch(exist_ok=False)
    cfg = dict(schema="K31MQR-DATA-1", experts=2, cases=[
        dict(layer=62, expert=e, sha256=sha(rec).hex(), basis="synthetic-identity",
             jobs=jobs if e == 0 else [rare]) for e in range(2)])
    manifest = root/"data.json"
    manifest.write_text(json.dumps(cfg))
    (root/"matryoshka_forge_manifest.json").write_text('{"schema":"K31_MATRYOSHKA_12S_V11"}')
    paths = []
    for j, name in enumerate(NAMES):
        paths.append(root/(name+".gguf"))
        tensor = f"blk.62.ffn_{name}_exps.weight".encode()
        with paths[-1].open("xb") as f:
            f.write(struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(tensor))+tensor)
            f.write(struct.pack("<I3QIQ", 3, *bank["SHAPES"][name], 2, 16, 0))
            f.write(bytes(-f.tell()%32))
            f.write(rec[j*iq["SLAB"]:(j+1)*iq["SLAB"]]*2)
    return manifest, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan").add_argument("--n-experts", type=int, default=616)
    for cmd in ("refine-synthetic", "refine-matry12s-gguf", "verify-invariants", "screen-holdout"):
        sub = commands.add_parser(cmd)
        if cmd.startswith("refine"):
            sub.add_argument("--min-samples", type=int, default=4 if cmd=="refine-synthetic" else 32)
            sub.add_argument("--passes", type=int, default=2)
            sub.add_argument("--scalar", action="store_true")
        if cmd == "refine-synthetic":
            sub.add_argument("--directory", type=Path, required=True)
        else:
            sub.add_argument("--manifest", type=Path, required=True)
            sub.add_argument("--delta", type=Path, required=True)
            sub.add_argument("gguf", nargs="+", type=Path)
    a = parser.parse_args()
    if a.command == "plan":
        return plan(a.n_experts)
    if a.command == "refine-synthetic":
        a.directory.mkdir()
        manifest, paths = synthetic(a.directory)
        delta = a.directory/"codes.mqr"
        with bridge() as lib:
            refine(manifest, paths, delta, a.min_samples, a.passes, not a.scalar, lib)
            return verify(manifest, paths, delta, True, lib)
    if a.command == "refine-matry12s-gguf":
        return refine(a.manifest, a.gguf, a.delta, a.min_samples, a.passes, not a.scalar)
    return verify(a.manifest, a.gguf, a.delta, a.command == "screen-holdout")


if __name__ == "__main__":
    try:
        print(json.dumps(main(), allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, OverflowError, subprocess.CalledProcessError,
            struct.error) as exc:
        sys.exit(f"K31MQR01 error: {exc}")
