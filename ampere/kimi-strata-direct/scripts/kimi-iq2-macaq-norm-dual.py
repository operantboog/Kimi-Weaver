"""Offline row diagnostics and constrained IQ2 code search on #149 inputs."""
import argparse
import contextlib
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import numpy as np

here = Path(__file__).resolve().parent
m = runpy.run_path(str(here / "kimi-iq2-macaq-refine.py"))
require, expert = m["require"], m["EXPERT"]
CAP = .01


@contextlib.contextmanager
def bridge():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "norm.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-march=znver3", "-ffp-contract=fast",
                        "-shared", "-fPIC", here.parent/"csrc/k31_iq2_macaq_norm.cpp",
                        "-o", so], check=True)
        lib = ct.CDLL(str(so))
        ptr, i = ct.c_void_p, ct.c_int
        common = [ptr, ct.c_size_t, i, i]
        lib.norm_decode.argtypes = common + [ptr]
        lib.norm_fit.argtypes = common + [i, ptr, ptr, ptr, i, i, ptr]
        yield lib


def rms_rows(a):
    require(a.ndim == 2 and a.shape[1] > 0 and np.isfinite(a).all(), "expected finite rows")
    return np.sqrt(np.mean(np.square(a.astype(np.float64)), axis=1))


def drift(weights, target):
    src, ref = rms_rows(weights), rms_rows(target)
    return [dict(encoded=float(x), reference=float(y), difference=float(x-y),
                 relative=float(x/y-1) if y else None) for x, y in zip(src, ref)]


def residual_noise(change, base, u):
    perp = change - u @ (u.T @ change)
    num, den = np.linalg.norm(perp), np.linalg.norm(base)
    return float(num/den) if den else (0. if not num else float("inf"))


def assessment(u, w0, w1, y0, y1, truth, incumbent):
    # Both budgets are cumulative against the same norm-only anchor.
    noise = max(residual_noise(w1-w0, w0, u), residual_noise(y1-y0, y0, u))
    old, new = incumbent-truth, y1-truth
    projected = float(np.linalg.norm(u.T @ new))
    accept = (noise <= CAP and projected < np.linalg.norm(u.T @ old)
              and np.all(np.sum(new*new, axis=1) <= np.sum(old*old, axis=1)))
    return bool(accept), noise, projected


def dual(w0, y0, truth, raw, propose, k, rounds):
    require(1 <= k <= 64 and 1 <= rounds <= 16, "dual bounds")
    meta = dict(accepted=0, directions=0, orth_noise=0., trials=[])
    if min(truth.shape) < 2:
        return raw, w0, y0, meta
    u, sigma, _ = np.linalg.svd(truth, full_matrices=False)
    rank = int(np.sum(sigma > sigma[0]*max(truth.shape)*np.finfo(float).eps))
    # Retain a nonempty orthogonal complement even on tiny fixtures.
    u = u[:, :min(k, rank, len(truth)-1)]
    meta["directions"] = u.shape[1]
    if not u.shape[1]:
        return raw, w0, y0, meta
    w, y = w0, y0
    limit = rms_rows(u.T @ (y0-truth))[:, None]
    multiplier = np.zeros((u.shape[1], truth.shape[1]))
    for iteration in range(rounds):
        projected = u.T @ (y-truth)
        if not np.any(projected):
            break
        step = limit / (2*(iteration+1))
        # Leaky sign ascent on the projected residual with a fixed box bound.
        multiplier = np.clip(.5*multiplier + step*np.sign(projected), -limit, limit)
        candidate, wc, yc = propose(raw, u @ multiplier)
        ok, noise, error = assessment(u, w0, wc, y0, yc, truth, y)
        meta["trials"].append(dict(accepted=ok, projected_l2=error,
                                   orth_noise=noise if np.isfinite(noise) else None))
        if ok:
            raw, w, y = candidate, wc, yc
            meta.update(accepted=meta["accepted"]+1, orth_noise=noise)
    return raw, w, y, meta


def process(lib, root, job, raw, mode, minimum, passes, k, rounds):
    rows = job["rows"]
    with m["inputs"](root, job, "fit") as (p, n, xb, widths, read_row):
        target = np.stack([np.frombuffer(read_row(), "<f4") for _ in rows])
    require(np.isfinite(target).all(), "nonfinite reference")
    cols = target.shape[1]
    x = np.frombuffer(xb, "<f4").reshape(n, cols).astype(np.float64)
    require(np.isfinite(x).all(), "nonfinite fit")
    width = np.frombuffer(widths, "u1").astype(int)
    truth = target @ x.T
    if p == 2:
        x[np.arange(cols)[None, :] >= 256*width[:, None]] = 0
    active = None if p == 2 else np.asarray(rows)[:, None] < 256*width[None, :]

    def evaluate(buf):
        w = np.empty(target.shape, dtype="<f4")
        for i, row in enumerate(rows):
            require(lib.norm_decode(buf, expert, p, row, w[i].ctypes.data) == 0, "invalid IQ2 row")
        y = w @ x.T
        if active is not None:
            y[~active] = 0
        return w.astype(np.float64), y

    def propose(src, bias=None):
        buf = ct.create_string_buffer(src, expert)
        if bias is not None:
            bias = np.ascontiguousarray(bias, dtype=np.float64)
            require(bias.shape == truth.shape and np.isfinite(bias).all(), "dual shape")
        for i, row in enumerate(rows):
            require(lib.norm_fit(buf, expert, p, row, n, xb, widths, target[i].ctypes.data,
                                 minimum, passes if bias is None else 1,
                                 None if bias is None else bias[i].ctypes.data) == 0, "norm fit")
        return buf.raw, *evaluate(buf)

    src, ysrc = evaluate(raw)
    report = dict(projection=job["projection"], rows=rows, weight_rms=drift(src, target),
                  fit_output_rms=drift(ysrc, truth) if n else None)
    if mode == "diagnose":
        return raw, report
    new, w, y = propose(raw)
    if mode == "dual" and p == 2 and n >= minimum:
        new, w, y, report["dual"] = dual(w, y, truth, new, propose, k, rounds)
    before, after = (np.sum((a-truth)**2, axis=1) for a in (ysrc, y))
    require(np.all(after <= before), "fit regression")
    # Exact integer energy is checked inside the solver. Check decoded RMS too.
    require(np.allclose(rms_rows(src), rms_rows(w), rtol=1e-13, atol=0), "row RMS drift")
    report.update(before_sse=before.tolist(), after_sse=after.tolist(),
                  final_weight_rms=drift(w, target), final_fit_output_rms=drift(y, truth) if n else None)
    return new, report


def execute(mode, manifest, paths, delta=None, minimum=32, passes=2, k=4, rounds=3):
    require(mode in ("diagnose", "norm", "dual") and
            (delta is None) == (mode == "diagnose"), "delta only for encoding")
    for value, high in ((minimum, 1048576), (passes, 64), (k, 64), (rounds, 16)):
        m["integer"](value, 1, high)
    cfg, identity = m["schema"](manifest)
    h, count = hashlib.sha256(), 0
    output = m["publish"](delta) if delta else contextlib.nullcontext()
    with output as file, m["shards"](paths, cfg) as index, bridge() as lib:
        def emit(data):
            file.write(data)
            h.update(data)
        if file:
            emit(m["HEADER"].pack(b"K31MQR01", len(cfg["cases"]), minimum, passes, identity))
        for case in cfg["cases"]:
            raw = new = m["base"](index, case)
            reports = []
            for job in case["jobs"]:
                new, info = process(lib, manifest.parent, job, new, mode, minimum, passes, k, rounds)
                reports.append(info)
            if file:
                edits = m["changes"](raw, new, case, minimum)
                digest = m["sha"](new)
                require(m["apply"](raw, case, minimum, edits, digest) == new, "replay mismatch")
                size = len(edits)//m["EDIT"].size
                emit(m["FRAME"].pack(case["layer"], case["expert"], m["sha"](raw), digest, size))
                emit(edits)
                count += size
            else:
                require(new == raw, "diagnostic changed bytes")
            print(json.dumps(dict(layer=case["layer"], expert=case["expert"], jobs=reports),
                             allow_nan=False), file=sys.stderr)
        if file:
            file.write(h.digest())
    return dict(mode=mode, edits=count, runtime_delta_bytes=0, digest=h.hexdigest() if delta else None)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["diagnose", "norm", "dual"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--delta", type=Path)
    parser.add_argument("--min-samples", type=int, default=32)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(execute(args.mode, args.manifest, args.shards, args.delta,
                             args.min_samples, args.passes, args.top_k, args.rounds)))
