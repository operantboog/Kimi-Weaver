#!/usr/bin/env python3
"""Offline builder, verifier, and storage planner for Kimi K31 MXFP4 Down sidecars.

Stdlib-only, safe under both `python3 -B` and `python3 -BO`.
Binary header layout (4096 B, little-endian, uint4/page-aligned, matches
`kimi-strata-direct/csrc/k31_mxfp4_sidecar.hpp`):
  offset  0: char[8]   magic            ("K31MXD01")
  offset  8: uint32    version          (1)
  offset 12: uint32    header_bytes     (4096)
  offset 16: uint32    start_layer      ([1..92])
  offset 20: uint32    end_layer        ([start_layer..92])
  offset 24: uint32    n_experts        (e.g. 616)
  offset 28: uint32    rows             (3584)
  offset 32: uint32    cols             (3072)
  offset 36: uint32    flags            (0)
  offset 40: uint64    bytes_per_mat    (5,849,088)
  offset 48: uint64    payload_bytes    (n_layers * n_experts * bytes_per_mat)
  offset 56: uint64    total_file_bytes (4096 + payload_bytes)
  offset 64: uint8[32] payload_sha256   (SHA-256 digest of payload bytes)
  offset 96: uint8[4000] reserved       (must be zero in v1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import sys
from typing import Any

MAGIC = b"K31MXD01"
FORMAT_VERSION = 1
HEADER_BYTES = 4096
HEADER_PREFIX_STRUCT = struct.Struct("<8sIIIIIIIIQQQ32s")
HEADER_PREFIX_BYTES = HEADER_PREFIX_STRUCT.size  # 96
RESERVED_BYTES = HEADER_BYTES - HEADER_PREFIX_BYTES  # 4000

K31_MOE_LAYERS = 92
K31_DEFAULT_START_LAYER = 62
K31_DEFAULT_END_LAYER = 92
K31_DEFAULT_EXPERTS = 616
K31_MAX_EXPERTS = 640
K31_MAX_GENERIC_EXPERTS = 65536
K31_ROWS = 3584
K31_COLS = 3072
K31_STAGING_SLOTS = 32
MXFP4_SUBBLOCK_ELEMS = 32
IQ2_SUPERBLOCK_ELEMS = 256
IQ2_SUPERBLOCK_BYTES = 66
DEFAULT_SYNTHETIC_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap
MANIFEST_SCHEMA = "k31_mxfp4_down_sidecar_manifest_v1"
GIB = float(1 << 30)


def parse_strict_decimal(raw: str, name: str, min_val: int, max_val: int) -> int:
    """Parse canonical unsigned decimal integer: rejects signs, spaces, leading zeros, hex."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"{name}: expected non-empty canonical decimal integer")
    if len(raw) > 1 and raw[0] == "0":
        raise ValueError(f"{name}: leading zeros rejected ({raw!r})")
    for ch in raw:
        if ch < "0" or ch > "9":
            raise ValueError(f"{name}: non-decimal character in {raw!r}")
    val = int(raw, 10)
    if val < min_val or val > max_val:
        raise ValueError(f"{name}: {val} outside [{min_val}, {max_val}]")
    return val


def row_bytes_for_cols(cols: int) -> tuple[int, int, int]:
    if cols < MXFP4_SUBBLOCK_ELEMS or (cols % MXFP4_SUBBLOCK_ELEMS) != 0:
        raise ValueError(f"cols must be a positive multiple of {MXFP4_SUBBLOCK_ELEMS}, got {cols}")
    code_bytes = cols // 2
    scale_bytes = cols // MXFP4_SUBBLOCK_ELEMS
    return code_bytes, scale_bytes, code_bytes + scale_bytes


def compute_plan(
    start_layer: int,
    end_layer: int,
    n_experts: int,
    rows: int,
    cols: int,
    staging_slots: int = K31_STAGING_SLOTS,
    check_free_dir: str | None = None,
) -> dict[str, Any]:
    if start_layer < 1 or start_layer > K31_MOE_LAYERS:
        raise ValueError(f"start_layer {start_layer} outside [1, {K31_MOE_LAYERS}]")
    if end_layer < start_layer or end_layer > K31_MOE_LAYERS:
        raise ValueError(f"end_layer {end_layer} outside [{start_layer}, {K31_MOE_LAYERS}]")
    if n_experts < 1 or n_experts > K31_MAX_GENERIC_EXPERTS:
        raise ValueError(f"n_experts {n_experts} outside [1, {K31_MAX_GENERIC_EXPERTS}]")
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")
    if staging_slots < 1:
        raise ValueError(f"staging_slots must be >= 1, got {staging_slots}")

    row_code_b, row_scale_b, row_total_b = row_bytes_for_cols(cols)
    bytes_per_mat = rows * row_total_b
    n_layers = end_layer - start_layer + 1
    n_matrices = n_layers * n_experts
    payload_bytes = n_matrices * bytes_per_mat
    total_file_bytes = HEADER_BYTES + payload_bytes

    iq2_applicable = ((rows * cols) % IQ2_SUPERBLOCK_ELEMS) == 0
    bytes_per_mat_iq2 = ((rows * cols) // IQ2_SUPERBLOCK_ELEMS) * IQ2_SUPERBLOCK_BYTES if iq2_applicable else None
    delta_bytes_per_mat = (bytes_per_mat - bytes_per_mat_iq2) if bytes_per_mat_iq2 is not None else None
    net_delta_over_iq2_bytes = (n_matrices * delta_bytes_per_mat) if delta_bytes_per_mat is not None else None
    staging_bytes_per_rank = staging_slots * bytes_per_mat
    staging_delta_per_rank = (
        staging_slots * delta_bytes_per_mat if delta_bytes_per_mat is not None else None
    )

    is_k31_geom = (
        rows == K31_ROWS
        and cols == K31_COLS
        and bytes_per_mat == 5849088
        and n_experts <= K31_MAX_EXPERTS
    )

    plan: dict[str, Any] = {
        "schema": "k31_mxfp4_down_sidecar_plan_v1",
        "magic": MAGIC.decode("ascii"),
        "version": FORMAT_VERSION,
        "header_bytes": HEADER_BYTES,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "n_matrices": n_matrices,
        "rows": rows,
        "cols": cols,
        "row_code_bytes": row_code_b,
        "row_scale_bytes": row_scale_b,
        "row_total_bytes": row_total_b,
        "bytes_per_mat_mxfp4": bytes_per_mat,
        "bytes_per_mat_iq2": bytes_per_mat_iq2,
        "delta_bytes_per_mat": delta_bytes_per_mat,
        "payload_bytes": payload_bytes,
        "payload_gib": round(payload_bytes / GIB, 6),
        "total_file_bytes": total_file_bytes,
        "total_file_gib": round(total_file_bytes / GIB, 6),
        "net_delta_over_iq2_bytes": net_delta_over_iq2_bytes,
        "net_delta_over_iq2_gib": (
            round(net_delta_over_iq2_bytes / GIB, 6) if net_delta_over_iq2_bytes is not None else None
        ),
        "per_rank_staging_slots": staging_slots,
        "per_rank_staging_bytes": staging_bytes_per_rank,
        "per_rank_staging_mib": round(staging_bytes_per_rank / float(1 << 20), 6),
        "per_rank_staging_delta_over_iq2_bytes": staging_delta_per_rank,
        "per_rank_staging_delta_over_iq2_mib": (
            round(staging_delta_per_rank / float(1 << 20), 6) if staging_delta_per_rank is not None else None
        ),
        "is_k31_production_geometry": is_k31_geom,
    }

    if check_free_dir is not None:
        st = os.statvfs(check_free_dir)
        avail_bytes = st.f_bavail * st.f_frsize
        plan["target_dir_free_bytes"] = avail_bytes
        plan["target_dir_free_gib"] = round(avail_bytes / GIB, 6)
        plan["fits_target_dir"] = avail_bytes >= total_file_bytes
    return plan


def pack_header(
    start_layer: int,
    end_layer: int,
    n_experts: int,
    rows: int,
    cols: int,
    bytes_per_mat: int,
    payload_bytes: int,
    total_file_bytes: int,
    payload_sha256: bytes,
    flags: int = 0,
) -> bytes:
    if len(payload_sha256) != 32:
        raise ValueError(f"payload_sha256 must be 32 bytes, got {len(payload_sha256)}")
    prefix = HEADER_PREFIX_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        HEADER_BYTES,
        start_layer,
        end_layer,
        n_experts,
        rows,
        cols,
        flags,
        bytes_per_mat,
        payload_bytes,
        total_file_bytes,
        payload_sha256,
    )
    header = prefix + (b"\x00" * RESERVED_BYTES)
    if len(header) != HEADER_BYTES:
        raise RuntimeError("internal error: packed header size mismatch")
    return header


def unpack_and_validate_header(
    raw_header: bytes,
    actual_file_bytes: int,
    *,
    allow_header_only: bool = False,
    require_k31_geometry: bool = False,
) -> dict[str, Any]:
    if len(raw_header) != HEADER_BYTES:
        raise ValueError(f"header length must be {HEADER_BYTES} bytes, got {len(raw_header)}")
    (
        magic,
        version,
        header_bytes,
        start_layer,
        end_layer,
        n_experts,
        rows,
        cols,
        flags,
        bytes_per_mat,
        payload_bytes,
        total_file_bytes,
        payload_sha256,
    ) = HEADER_PREFIX_STRUCT.unpack_from(raw_header, 0)

    if magic != MAGIC:
        raise ValueError(f"invalid magic {magic!r} (expected {MAGIC!r})")
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported version {version} (expected {FORMAT_VERSION})")
    if header_bytes != HEADER_BYTES:
        raise ValueError(f"invalid header_bytes {header_bytes} (expected {HEADER_BYTES})")
    if flags != 0:
        raise ValueError(f"unsupported non-zero flags {flags}")
    if start_layer < 1 or start_layer > K31_MOE_LAYERS or end_layer < start_layer or end_layer > K31_MOE_LAYERS:
        raise ValueError(f"invalid layer range [{start_layer}, {end_layer}]")
    max_exp = K31_MAX_EXPERTS if require_k31_geometry else K31_MAX_GENERIC_EXPERTS
    if n_experts < 1 or n_experts > max_exp:
        raise ValueError(f"n_experts {n_experts} outside [1, {max_exp}]")

    _, _, row_total_b = row_bytes_for_cols(cols)
    if rows < 1:
        raise ValueError(f"invalid rows {rows}")
    expected_bpm = rows * row_total_b
    if bytes_per_mat != expected_bpm:
        raise ValueError(f"bytes_per_mat {bytes_per_mat} != expected {expected_bpm}")
    if require_k31_geometry and (rows != K31_ROWS or cols != K31_COLS or bytes_per_mat != 5849088):
        raise ValueError(
            f"sidecar geometry ({rows}x{cols}, {bytes_per_mat} B) does not match Kimi K31 Down (3584x3072, 5849088 B)"
        )

    n_layers = end_layer - start_layer + 1
    expected_payload = n_layers * n_experts * bytes_per_mat
    expected_total = HEADER_BYTES + expected_payload
    if payload_bytes != expected_payload:
        raise ValueError(f"payload_bytes {payload_bytes} != expected {expected_payload}")
    if total_file_bytes != expected_total:
        raise ValueError(f"total_file_bytes {total_file_bytes} != expected {expected_total}")

    reserved = raw_header[HEADER_PREFIX_BYTES:]
    if any(b != 0 for b in reserved):
        raise ValueError("reserved header bytes must all be zero")

    is_header_only = actual_file_bytes == HEADER_BYTES and payload_bytes > 0
    if is_header_only:
        if not allow_header_only:
            raise ValueError(
                f"file size {actual_file_bytes} B is header-only (expected full {expected_total} B; pass --allow-header-only for dry-run inspection)"
            )
    elif actual_file_bytes != expected_total:
        raise ValueError(f"file size {actual_file_bytes} B != header total_file_bytes {expected_total} B")

    return {
        "magic": magic.decode("ascii"),
        "version": version,
        "header_bytes": header_bytes,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "rows": rows,
        "cols": cols,
        "flags": flags,
        "bytes_per_mat": bytes_per_mat,
        "payload_bytes": payload_bytes,
        "total_file_bytes": total_file_bytes,
        "payload_sha256": payload_sha256.hex(),
        "header_only": is_header_only,
    }


def _synthetic_row(seed: int, layer: int, expert: int, row: int, row_code_b: int, row_scale_b: int) -> bytes:
    """Deterministic valid OCP MXFP4 row: [qs(cols/2) | e8m0(cols/32)], non-NaN scales."""
    tag = struct.pack("<QIII", seed, layer, expert, row)
    code_out = bytearray()
    ctr = 0
    while len(code_out) < row_code_b:
        digest = hashlib.blake2b(tag + struct.pack("<I", ctr), digest_size=32).digest()
        code_out.extend(digest)
        ctr += 1
    del code_out[row_code_b:]

    scale_raw = bytearray()
    while len(scale_raw) < row_scale_b:
        digest = hashlib.blake2b(b"S" + tag + struct.pack("<I", ctr), digest_size=32).digest()
        scale_raw.extend(digest)
        ctr += 1
    del scale_raw[row_scale_b:]
    # Map UE8M0 scales cleanly into normal range [120, 135] (2^-7 .. 2^+8), never 0xFF (NaN).
    scales = bytes(120 + (b & 0x0F) for b in scale_raw)
    return bytes(code_out) + scales


def build_synthetic(
    output_path: Path,
    manifest_path: Path,
    start_layer: int,
    end_layer: int,
    n_experts: int,
    rows: int,
    cols: int,
    seed: int = 0,
    header_only: bool = False,
    max_bytes: int = DEFAULT_SYNTHETIC_MAX_BYTES,
) -> dict[str, Any]:
    plan = compute_plan(start_layer, end_layer, n_experts, rows, cols)
    row_code_b = plan["row_code_bytes"]
    row_scale_b = plan["row_scale_bytes"]
    bytes_per_mat = plan["bytes_per_mat_mxfp4"]
    payload_bytes = plan["payload_bytes"]
    total_file_bytes = plan["total_file_bytes"]

    if not header_only and total_file_bytes > max_bytes:
        raise ValueError(
            f"synthetic file size {total_file_bytes} B exceeds safety cap {max_bytes} B "
            "(use smaller dimensions, --header-only, or raise --max-bytes)"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if header_only:
        zero_sha = b"\x00" * 32
        header = pack_header(
            start_layer,
            end_layer,
            n_experts,
            rows,
            cols,
            bytes_per_mat,
            payload_bytes,
            total_file_bytes,
            zero_sha,
        )
        with open(output_path, "wb") as f:
            f.write(header)
        header_sha = hashlib.sha256(header).hexdigest()
        file_sha = header_sha
        payload_sha_hex = zero_sha.hex()
    else:
        payload_hasher = hashlib.sha256()
        placeholder = b"\x00" * HEADER_BYTES
        with open(output_path, "wb") as f:
            f.write(placeholder)
            for layer in range(start_layer, end_layer + 1):
                for expert in range(n_experts):
                    mat_buf = bytearray()
                    for row in range(rows):
                        mat_buf.extend(_synthetic_row(seed, layer, expert, row, row_code_b, row_scale_b))
                    if len(mat_buf) != bytes_per_mat:
                        raise RuntimeError("internal error: synthetic matrix byte length mismatch")
                    payload_hasher.update(mat_buf)
                    f.write(mat_buf)

            payload_sha = payload_hasher.digest()
            header = pack_header(
                start_layer,
                end_layer,
                n_experts,
                rows,
                cols,
                bytes_per_mat,
                payload_bytes,
                total_file_bytes,
                payload_sha,
            )
            f.seek(0)
            f.write(header)

        header_sha = hashlib.sha256(header).hexdigest()
        file_hasher = hashlib.sha256()
        file_hasher.update(header)
        with open(output_path, "rb") as f:
            f.seek(HEADER_BYTES)
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                file_hasher.update(chunk)
        file_sha = file_hasher.hexdigest()
        payload_sha_hex = payload_sha.hex()

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "sidecar_filename": output_path.name,
        "magic": MAGIC.decode("ascii"),
        "version": FORMAT_VERSION,
        "header_bytes": HEADER_BYTES,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "n_layers": plan["n_layers"],
        "n_experts": n_experts,
        "rows": rows,
        "cols": cols,
        "bytes_per_mat": bytes_per_mat,
        "payload_bytes": payload_bytes,
        "total_file_bytes": total_file_bytes,
        "header_only": header_only,
        "synthetic_seed": seed,
        "payload_sha256": payload_sha_hex,
        "header_sha256": header_sha,
        "file_sha256": file_sha,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_sidecar(
    input_path: Path,
    manifest_path: Path | None = None,
    *,
    allow_header_only: bool = False,
    require_k31_geometry: bool = False,
    expected_start_layer: int | None = None,
    expected_end_layer: int | None = None,
) -> dict[str, Any]:
    try:
        st = os.stat(input_path)
    except OSError as exc:
        raise ValueError(f"cannot stat sidecar: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("sidecar path is not a regular file")
    if st.st_size < HEADER_BYTES:
        raise ValueError(f"sidecar too small ({st.st_size} B < {HEADER_BYTES} B)")

    with open(input_path, "rb") as f:
        raw_header = f.read(HEADER_BYTES)
        info = unpack_and_validate_header(
            raw_header,
            st.st_size,
            allow_header_only=allow_header_only,
            require_k31_geometry=require_k31_geometry,
        )

        if expected_start_layer is not None and info["start_layer"] != expected_start_layer:
            raise ValueError(
                f"start_layer {info['start_layer']} != expected {expected_start_layer}"
            )
        if expected_end_layer is not None and info["end_layer"] != expected_end_layer:
            raise ValueError(
                f"end_layer {info['end_layer']} != expected {expected_end_layer}"
            )

        header_sha = hashlib.sha256(raw_header).hexdigest()
        file_hasher = hashlib.sha256()
        file_hasher.update(raw_header)
        payload_hasher = hashlib.sha256()
        read_payload = 0
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            read_payload += len(chunk)
            payload_hasher.update(chunk)
            file_hasher.update(chunk)

    if not info["header_only"]:
        if read_payload != info["payload_bytes"]:
            raise ValueError(f"read payload {read_payload} B != expected {info['payload_bytes']} B")
        computed_payload_sha = payload_hasher.hexdigest()
        if computed_payload_sha != info["payload_sha256"]:
            raise ValueError(
                f"payload SHA-256 mismatch: header={info['payload_sha256']} computed={computed_payload_sha}"
            )
    else:
        if read_payload != 0:
            raise ValueError("header-only file unexpectedly contains payload bytes")
        computed_payload_sha = info["payload_sha256"]

    computed_file_sha = file_hasher.hexdigest()

    manifest_verified = False
    if manifest_path is not None:
        if not manifest_path.is_file():
            raise ValueError(f"manifest file not found: {manifest_path.name}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"failed to parse manifest JSON: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValueError("manifest root must be a JSON object")
        if manifest.get("schema") != MANIFEST_SCHEMA:
            raise ValueError(f"unexpected manifest schema {manifest.get('schema')!r}")
        for key in (
            "magic",
            "version",
            "header_bytes",
            "start_layer",
            "end_layer",
            "n_layers",
            "n_experts",
            "rows",
            "cols",
            "bytes_per_mat",
            "payload_bytes",
            "total_file_bytes",
            "header_only",
        ):
            if manifest.get(key) != info[key]:
                raise ValueError(f"manifest field {key!r} mismatch: {manifest.get(key)!r} != {info[key]!r}")
        if manifest.get("header_sha256") != header_sha:
            raise ValueError("manifest header_sha256 mismatch")
        if manifest.get("payload_sha256") != computed_payload_sha:
            raise ValueError("manifest payload_sha256 mismatch")
        if manifest.get("file_sha256") != computed_file_sha:
            raise ValueError("manifest file_sha256 mismatch")
        manifest_verified = True

    return {
        **info,
        "header_sha256": header_sha,
        "file_sha256": computed_file_sha,
        "manifest_verified": manifest_verified,
        "verified": True,
    }


def _default_manifest_for(sidecar_path: Path) -> Path:
    return Path(str(sidecar_path) + ".sha256.json")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build, verify, or plan deterministic Kimi K31 MXFP4 Down sidecars."
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="Emit exact byte/storage feasibility report.")
    mode.add_argument("--build-synthetic", action="store_true", help="Build a deterministic synthetic sidecar + SHA-256 manifest.")
    mode.add_argument("--verify", action="store_true", help="Verify binary header, exact size, and SHA-256 integrity.")

    p.add_argument("--start-layer", default=str(K31_DEFAULT_START_LAYER), help="Start MoE layer [1..92] (default 62).")
    p.add_argument("--end-layer", default=str(K31_DEFAULT_END_LAYER), help="End MoE layer [start..92] (default 92).")
    p.add_argument("--n-experts", default=str(K31_DEFAULT_EXPERTS), help="Experts per layer (default 616).")
    p.add_argument("--rows", default=str(K31_ROWS), help="Down output rows (default 3584).")
    p.add_argument("--cols", default=str(K31_COLS), help="Down input cols, multiple of 32 (default 3072).")
    p.add_argument("--staging-slots", default=str(K31_STAGING_SLOTS), help="Per-rank staging slots for --plan (default 32).")
    p.add_argument("--check-free-dir", default=None, help="Optional directory to check free space during --plan.")

    p.add_argument("--output", default=None, help="Output sidecar binary path for --build-synthetic.")
    p.add_argument("--input", default=None, help="Input sidecar binary path for --verify.")
    p.add_argument("--manifest", default=None, help="Optional SHA-256 JSON manifest path (defaults to <file>.sha256.json).")
    p.add_argument("--no-manifest", action="store_true", help="Skip automatic manifest lookup during --verify.")
    p.add_argument("--seed", default="0", help="Unsigned decimal RNG seed for --build-synthetic (default 0).")
    p.add_argument("--header-only", action="store_true", help="Write 4096 B header-only dry-run during --build-synthetic.")
    p.add_argument("--allow-header-only", action="store_true", help="Allow verifying a header-only dry-run during --verify.")
    p.add_argument("--require-k31-geometry", action="store_true", help="Require exact 3584x3072 K31 geometry during --verify.")
    p.add_argument("--expected-start-layer", default=None, help="Require exact start_layer during --verify.")
    p.add_argument("--expected-end-layer", default=None, help="Require exact end_layer during --verify.")
    p.add_argument("--max-bytes", default=str(DEFAULT_SYNTHETIC_MAX_BYTES), help="Safety cap in bytes for --build-synthetic.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        start_layer = parse_strict_decimal(args.start_layer, "--start-layer", 1, K31_MOE_LAYERS)
        end_layer = parse_strict_decimal(args.end_layer, "--end-layer", start_layer, K31_MOE_LAYERS)
        n_experts = parse_strict_decimal(args.n_experts, "--n-experts", 1, K31_MAX_GENERIC_EXPERTS)
        rows = parse_strict_decimal(args.rows, "--rows", 1, 1 << 24)
        cols = parse_strict_decimal(args.cols, "--cols", MXFP4_SUBBLOCK_ELEMS, 1 << 24)
        staging_slots = parse_strict_decimal(args.staging_slots, "--staging-slots", 1, 4096)

        if args.plan:
            result = compute_plan(
                start_layer,
                end_layer,
                n_experts,
                rows,
                cols,
                staging_slots=staging_slots,
                check_free_dir=args.check_free_dir,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0

        if args.build_synthetic:
            if not args.output:
                raise ValueError("--build-synthetic requires --output <path>")
            seed = parse_strict_decimal(args.seed, "--seed", 0, (1 << 64) - 1)
            max_bytes = parse_strict_decimal(args.max_bytes, "--max-bytes", HEADER_BYTES, 1 << 42)
            out_path = Path(args.output)
            man_path = Path(args.manifest) if args.manifest else _default_manifest_for(out_path)
            result = build_synthetic(
                out_path,
                man_path,
                start_layer,
                end_layer,
                n_experts,
                rows,
                cols,
                seed=seed,
                header_only=bool(args.header_only),
                max_bytes=max_bytes,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0

        if args.verify:
            if not args.input:
                raise ValueError("--verify requires --input <path>")
            in_path = Path(args.input)
            exp_start = (
                parse_strict_decimal(args.expected_start_layer, "--expected-start-layer", 1, K31_MOE_LAYERS)
                if args.expected_start_layer is not None
                else None
            )
            exp_end = (
                parse_strict_decimal(args.expected_end_layer, "--expected-end-layer", 1, K31_MOE_LAYERS)
                if args.expected_end_layer is not None
                else None
            )
            man_path: Path | None
            if args.manifest is not None:
                man_path = Path(args.manifest)
            elif args.no_manifest:
                man_path = None
            else:
                default_man = _default_manifest_for(in_path)
                man_path = default_man if default_man.exists() else None
            result = verify_sidecar(
                in_path,
                man_path,
                allow_header_only=bool(args.allow_header_only),
                require_k31_geometry=bool(args.require_k31_geometry),
                expected_start_layer=exp_start,
                expected_end_layer=exp_end,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0

        raise ValueError("no mode selected")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
