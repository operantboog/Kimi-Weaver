#!/usr/bin/env python3
"""Serving-objective qualification auditor and public-safe Issue #21 (C) receipt generator.

Stdlib-only Python 3 tool enforcing the physical floors, distinct-clock accounting,
and 3-incumbent paired win rules in docs/serving-objective.md and docs/measurement.md.

Subcommands:
  - audit-canary:    Audit a silicon canary JSON + optional server.log, aer.json,
                     and bench_stdout.log against distinct clocks, exactness (4/4),
                     hot IQ2 v2 / KDA verify-mismatch invariants, and 4-GPU + host
                     workstation safety floors.
  - audit-objective: Audit a full candidate qualification profile JSON against the
                     14-25 committed decode tok/s floor, 131,072 retained original
                     input tokens + real tool history, 3/3 separate paired wins
                     over the named incumbents (never averaged), visibility of
                     failures/incompletes/interruptions/human judgments, and
                     physical workstation floors.
  - render-receipt:  Render a strictly sanitized public-safe Issue #21 (C)
                     Markdown receipt from audited artifacts, refusing or
                     redacting private filesystem paths, usernames, credentials,
                     and restricted benchmark markers.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable

SCHEMA_VERSION = 1

# Authoritative workstation & serving-objective constants
# (docs/serving-objective.md and docs/measurement.md).
EXPECTED_GPU_COUNT = 4
MIN_GPU_FREE_MIB = 512
MIN_RAM_GIB = 19
MIN_RAM_BYTES = MIN_RAM_GIB << 30
MAX_SWAP_BYTES = 0
TEARDOWN_USED_MIB_LIMIT = 500  # Strictly < 500 MiB used on every card after teardown.
MAX_AER_UNCORRECTABLE = 0
DEFAULT_EXPECTED_EXACT_TOTAL = 4

MIN_RETAINED_INPUT_TOKENS = 131072
OBJECTIVE_DECODE_MIN_TOK_S = 14.0
OBJECTIVE_DECODE_MAX_TOK_S = 25.0

REQUIRED_INCUMBENTS: tuple[str, ...] = (
    "DeepSeek V4.1 Flash 1017",
    "GLM 5.3 Flash",
    "Qwen 3.8 Flash Next Q8",
)

_INCUMBENT_ALIASES: dict[str, str] = {
    "deepseek v4.1 flash 1017": "DeepSeek V4.1 Flash 1017",
    "deepseek-v4.1-flash-1017": "DeepSeek V4.1 Flash 1017",
    "deepseek_v4_1_flash_1017": "DeepSeek V4.1 Flash 1017",
    "glm 5.3 flash": "GLM 5.3 Flash",
    "glm-5.3-flash": "GLM 5.3 Flash",
    "glm_5_3_flash": "GLM 5.3 Flash",
    "qwen 3.8 flash next q8": "Qwen 3.8 Flash Next Q8",
    "qwen-3.8-flash-next-q8": "Qwen 3.8 Flash Next Q8",
    "qwen_3_8_flash_next_q8": "Qwen 3.8 Flash Next Q8",
}

_GENERIC_USERNAMES = frozenset({
    "root", "runner", "ubuntu", "nobody", "admin", "user", "test", "ci",
    "agent", "daemon", "bin", "sys", "sync", "games", "man", "mail", "www-data",
})

# Regexes for server.log and bench_stdout.log parsing.
_RE_HOT_V2_SUMMARY = re.compile(
    r"\[K31 hot v2\]\s+rank=(\d+)\s+v2_hits=(\d+)\s+v2_fallbacks=(\d+)\s+v2_error_mask=(0x[0-9a-fA-F]+|\d+)"
)
_RE_HOT_V2_LAYER_ERR = re.compile(
    r"\[K31 hot v2\]\s+rank=(\d+)\s+layer=(\d+)\s+v2_error_mask=(0x[0-9a-fA-F]+|\d+)"
)
_RE_VERIFY_MISMATCH = re.compile(r"\bverify[-_]mismatch\b", re.IGNORECASE)
_RE_RAM_FLOOR_BREACH = re.compile(
    r"(?:GiB host floor after cold registration region|cold store RAM floor at|"
    r"prevents registering cold store region|FLOOR BREACH)",
    re.IGNORECASE,
)
_RE_BENCH_ROW = re.compile(
    r"\bW=(\d+)\s+mode=(FP32|EXACT_SUM)\s+v([12])\s+v2_error_mask=(0x[0-9a-fA-F]+|\d+)\s+pair_clamps=(\d+)(.*)"
)
_RE_BENCH_PAIR = re.compile(
    r"\bpair\s+W=(\d+)\s+mode=(FP32|EXACT_SUM)\b.*?\bsame_q8=([01])\s+fixed_mismatch=([01])\b"
)
_RE_BENCH_MEDIAN = re.compile(r"\bmedian=([0-9]+(?:\.[0-9]+)?)\s*(?:us|µs)?")
_RE_BENCH_P95 = re.compile(r"\bp95=([0-9]+(?:\.[0-9]+)?)\s*(?:us|µs)?")

# Privacy patterns built without embedding literal machine-local directory prefixes.
_UNIX_HOME_SEG = "/" + "h" + "ome" + "/"
_ROOT_HOME_SEG = "/" + "r" + "oot" + "/"
_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_home_path", re.compile(re.escape(_UNIX_HOME_SEG) + r"[^\s\"'`<>)\]]*", re.IGNORECASE)),
    ("macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+(?:/[^\s\"'`<>)\]]*)?")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+(?:\\[^\s\"'`<>)\]]*)?")),
    ("root_home_path", re.compile(re.escape(_ROOT_HOME_SEG) + r"[^\s\"'`<>)\]]+")),
    ("restricted_bench_marker", re.compile(r"\blocal[\s_-]?bench\b", re.IGNORECASE)),
    ("credential_token", re.compile(
        r"\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,})\b"
    )),
    ("auth_bearer_header", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b")),
)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _as_nonneg_int(value: Any) -> int | None:
    iv = _as_int(value)
    return iv if (iv is not None and iv >= 0) else None


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fv = float(value)
    return fv if math.isfinite(fv) else None


def _parse_hex_or_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            iv = int(s, 0)
            return iv if iv >= 0 else None
        except ValueError:
            return None
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a JSON object")
    return raw


def _add_failure(
    failures: list[dict[str, Any]],
    gate: str,
    reason: str,
    observed: Any = None,
    threshold: Any = None,
) -> None:
    entry: dict[str, Any] = {"gate": gate, "reason": reason}
    if observed is not None:
        entry["observed"] = observed
    if threshold is not None:
        entry["threshold"] = threshold
    failures.append(entry)


def _collect_runtime_usernames() -> list[str]:
    names: set[str] = set()
    for key in ("USER", "LOGNAME", "USERNAME"):
        val = os.environ.get(key, "").strip()
        if val:
            names.add(val)
    try:
        u = getpass.getuser().strip()
        if u:
            names.add(u)
    except Exception:
        pass
    try:
        home_name = Path.home().name.strip()
        if home_name:
            names.add(home_name)
    except Exception:
        pass
    return sorted(
        n for n in names
        if len(n) >= 3 and n.lower() not in _GENERIC_USERNAMES
    )


def scan_privacy_violations(
    text: str,
    extra_forbidden: Iterable[str] = (),
    include_runtime_user: bool = True,
) -> list[dict[str, str]]:
    """Return every privacy or repo-hygiene violation found in text."""
    findings: list[dict[str, str]] = []
    for kind, pattern in _PRIVACY_PATTERNS:
        for match in pattern.finditer(text):
            findings.append({"kind": kind, "match": match.group(0)})

    tokens: list[tuple[str, str]] = []
    if include_runtime_user:
        for user in _collect_runtime_usernames():
            tokens.append(("runtime_username", user))
    for item in extra_forbidden:
        tok = str(item).strip()
        if tok:
            tokens.append(("extra_forbidden", tok))

    for kind, tok in tokens:
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(tok) + r"(?![A-Za-z0-9_])", re.IGNORECASE)
        for match in pat.finditer(text):
            findings.append({"kind": kind, "match": match.group(0)})
    return findings


def sanitize_public_text(
    text: str,
    mode: str = "reject",
    extra_forbidden: Iterable[str] = (),
    include_runtime_user: bool = True,
) -> tuple[str, list[dict[str, str]]]:
    """Enforce public-safe text hygiene in either 'reject' (fail-closed) or 'redact' mode."""
    if mode not in ("reject", "redact"):
        raise ValueError(f"unsupported sanitize mode: {mode!r}")

    findings = scan_privacy_violations(
        text,
        extra_forbidden=extra_forbidden,
        include_runtime_user=include_runtime_user,
    )
    if not findings:
        return text, []
    if mode == "reject":
        kinds = sorted({f["kind"] for f in findings})
        raise ValueError(
            f"public receipt rejected due to {len(findings)} privacy violation(s): {', '.join(kinds)}"
        )

    sanitized = text
    for _, pattern in _PRIVACY_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    tokens: list[str] = []
    if include_runtime_user:
        tokens.extend(_collect_runtime_usernames())
    for item in extra_forbidden:
        tok = str(item).strip()
        if tok:
            tokens.append(tok)
    for tok in sorted(set(tokens), key=len, reverse=True):
        pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(tok) + r"(?![A-Za-z0-9_])", re.IGNORECASE)
        sanitized = pat.sub("[REDACTED]", sanitized)

    remaining = scan_privacy_violations(
        sanitized,
        extra_forbidden=extra_forbidden,
        include_runtime_user=include_runtime_user,
    )
    if remaining:
        raise ValueError("redaction left unresolved privacy violations")
    return sanitized, findings


def parse_server_log(text: str) -> dict[str, Any]:
    """Extract hot IQ2 v2 counters, KDA verify-mismatch count, and RAM breach lines from server.log."""
    ranks: dict[int, dict[str, int]] = {}
    layer_error_mask = 0
    for m in _RE_HOT_V2_SUMMARY.finditer(text):
        rank = int(m.group(1))
        hits = int(m.group(2))
        fallbacks = int(m.group(3))
        mask = int(m.group(4), 0)
        slot = ranks.setdefault(rank, {"v2_hits": 0, "v2_fallbacks": 0, "v2_error_mask": 0})
        slot["v2_hits"] += hits
        slot["v2_fallbacks"] += fallbacks
        slot["v2_error_mask"] |= mask

    for m in _RE_HOT_V2_LAYER_ERR.finditer(text):
        rank = int(m.group(1))
        mask = int(m.group(3), 0)
        layer_error_mask |= mask
        slot = ranks.setdefault(rank, {"v2_hits": 0, "v2_fallbacks": 0, "v2_error_mask": 0})
        slot["v2_error_mask"] |= mask

    verify_mismatch_count = len(_RE_VERIFY_MISMATCH.findall(text))
    ram_breach_lines = [
        line.strip() for line in text.splitlines() if _RE_RAM_FLOOR_BREACH.search(line)
    ]

    total_hits = sum(r["v2_hits"] for r in ranks.values()) if ranks else None
    total_fallbacks = sum(r["v2_fallbacks"] for r in ranks.values()) if ranks else None
    combined_mask = layer_error_mask
    for r in ranks.values():
        combined_mask |= r["v2_error_mask"]

    return {
        "has_v2_lines": bool(ranks),
        "per_rank": {str(k): ranks[k] for k in sorted(ranks)},
        "v2_hits": total_hits,
        "v2_fallbacks": total_fallbacks,
        "v2_error_mask": combined_mask if (ranks or layer_error_mask) else 0,
        "verify_mismatch_count": verify_mismatch_count,
        "ram_floor_breach_count": len(ram_breach_lines),
    }


def parse_bench_stdout(text: str) -> dict[str, Any]:
    """Parse bench_hot_iq2_v2 stdout for sticky errors, clamps, and v2-vs-v1 parity."""
    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    combined_mask = 0
    total_clamps = 0
    invalid_lines = 0

    for line in text.splitlines():
        if " INVALID" in line or line.strip().endswith("INVALID"):
            invalid_lines += 1
        m_row = _RE_BENCH_ROW.search(line)
        if m_row:
            w = int(m_row.group(1))
            mode = m_row.group(2)
            ver = int(m_row.group(3))
            mask = int(m_row.group(4), 0)
            clamps = int(m_row.group(5))
            tail = m_row.group(6)
            med_m = _RE_BENCH_MEDIAN.search(tail)
            p95_m = _RE_BENCH_P95.search(tail)
            combined_mask |= mask
            total_clamps += clamps
            rows.append({
                "width": w,
                "mode": mode,
                "version": f"v{ver}",
                "v2_error_mask": mask,
                "pair_clamps": clamps,
                "median_us": float(med_m.group(1)) if med_m else None,
                "p95_us": float(p95_m.group(1)) if p95_m else None,
            })
            continue
        m_pair = _RE_BENCH_PAIR.search(line)
        if m_pair:
            pairs.append({
                "width": int(m_pair.group(1)),
                "mode": m_pair.group(2),
                "same_q8": int(m_pair.group(3)) == 1,
                "fixed_mismatch": int(m_pair.group(4)) != 0,
            })

    parity_failures = [
        p for p in pairs if (not p["same_q8"]) or p["fixed_mismatch"]
    ]
    parity_ok = (
        bool(rows or pairs)
        and invalid_lines == 0
        and combined_mask == 0
        and total_clamps == 0
        and len(parity_failures) == 0
    )
    return {
        "rows": rows,
        "pairs": pairs,
        "v2_error_mask": combined_mask,
        "total_clamps": total_clamps,
        "invalid_lines": invalid_lines,
        "parity_failures": parity_failures,
        "parity_ok": parity_ok,
    }


def _extract_gpu_values(raw: Any, value_keys: tuple[str, ...]) -> list[int] | None:
    """Extract a list of non-negative integer MiB measurements from list or dict forms."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        vals: list[int] = []
        for k in sorted(raw.keys(), key=str):
            v = raw[k]
            if isinstance(v, dict):
                found = None
                for vk in value_keys:
                    if vk in v:
                        found = _as_nonneg_int(v[vk])
                        break
                if found is None:
                    return None
                vals.append(found)
            else:
                iv = _as_nonneg_int(v)
                if iv is None:
                    return None
                vals.append(iv)
        return vals
    if isinstance(raw, list):
        vals = []
        for item in raw:
            if isinstance(item, dict):
                found = None
                for vk in value_keys:
                    if vk in item:
                        found = _as_nonneg_int(item[vk])
                        break
                if found is None:
                    return None
                vals.append(found)
            else:
                iv = _as_nonneg_int(item)
                if iv is None:
                    return None
                vals.append(iv)
        return vals
    return None


def parse_aer_receipt(aer: dict[str, Any]) -> dict[str, Any]:
    """Extract uncorrectable and correctable PCIe AER deltas from an AER JSON receipt."""
    status = aer.get("status")
    status_bad = isinstance(status, str) and status.strip().lower() in ("fail", "failed", "error")

    uncorrectable: int | None = None
    correctable: int | None = None

    for key in ("uncorrectable_aer", "uncorrectable_errors", "uncorrectable_delta", "uncorrectable"):
        if key in aer:
            uncorrectable = _as_nonneg_int(aer[key])
            break
    for key in ("correctable_aer", "correctable_errors", "correctable_delta", "correctable"):
        if key in aer:
            correctable = _as_nonneg_int(aer[key])
            break

    aer_delta = aer.get("aer_delta")
    if isinstance(aer_delta, dict):
        nf = _as_nonneg_int(aer_delta.get("nonfatal", 0))
        ft = _as_nonneg_int(aer_delta.get("fatal", 0))
        uc = _as_nonneg_int(aer_delta.get("uncorrectable", 0))
        cr = _as_nonneg_int(aer_delta.get("correctable", 0))
        if nf is not None and ft is not None and uc is not None:
            delta_uc = nf + ft + uc
            uncorrectable = delta_uc if uncorrectable is None else max(uncorrectable, delta_uc)
        if cr is not None:
            correctable = cr if correctable is None else max(correctable, cr)

    port_deltas = aer.get("port_deltas")
    if isinstance(port_deltas, (list, dict)):
        entries = list(port_deltas.values()) if isinstance(port_deltas, dict) else port_deltas
        p_uc = 0
        p_cr = 0
        valid_ports = True
        for entry in entries:
            if not isinstance(entry, dict):
                valid_ports = False
                break
            for k, v in entry.items():
                kl = str(k).lower()
                iv = _as_nonneg_int(v)
                if iv is None:
                    continue
                if any(tag in kl for tag in ("nonfatal", "fatal", "uncorrectable")):
                    p_uc += iv
                elif "correctable" in kl or "err_cor" in kl or "badtlp" in kl or "baddllp" in kl:
                    p_cr += iv
        if valid_ports and entries:
            uncorrectable = p_uc if uncorrectable is None else max(uncorrectable, p_uc)
            correctable = p_cr if correctable is None else max(correctable, p_cr)

    aer_changes = aer.get("aer_changes")
    strict_aer_zero = aer.get("strict_aer_zero")
    return {
        "status_bad": status_bad,
        "uncorrectable": uncorrectable,
        "correctable": 0 if correctable is None else correctable,
        "aer_changes": bool(aer_changes) if isinstance(aer_changes, bool) else (
            isinstance(aer_changes, int) and not isinstance(aer_changes, bool) and aer_changes > 0
        ),
        "strict_aer_zero": strict_aer_zero if isinstance(strict_aer_zero, bool) else None,
    }


def _audit_clocks(
    data: dict[str, Any],
    failures: list[dict[str, Any]],
    warnings: list[str],
    *,
    min_decode_tok_s: float | None = None,
    min_prompt_speedup: float | None = None,
) -> dict[str, Any]:
    """Validate distinct committed decode vs request wall clocks per docs/serving-objective.md."""
    clocks_src = data.get("clocks") if isinstance(data.get("clocks"), dict) else data

    if clocks_src.get("seed_tokens_included") is True or data.get("seed_tokens_included") is True:
        _add_failure(
            failures,
            "clock_seed_contamination",
            "Prompt-derived seed tokens must not be counted in committed output numerator",
            observed=True,
            threshold=False,
        )
    if clocks_src.get("double_counted_prefix") is True or data.get("double_counted_prefix") is True:
        _add_failure(
            failures,
            "clock_double_counted_prefix",
            "Tentative or replayed prefix tokens must not be counted twice",
            observed=True,
            threshold=False,
        )
    if clocks_src.get("clocks_conflated") is True or data.get("clocks_conflated") is True:
        _add_failure(
            failures,
            "clocks_conflated",
            "Decode clock and request wall clock must remain strictly distinct",
            observed=True,
            threshold=False,
        )

    committed = _as_nonneg_int(
        clocks_src.get("committed_output_tokens", clocks_src.get("total_committed_output_tokens"))
    )
    native_decode_s = _as_finite_float(
        clocks_src.get("native_decode_seconds", clocks_src.get("total_native_decode_seconds"))
    )
    if native_decode_s is None and "native_decode_ms" in clocks_src:
        ms = _as_finite_float(clocks_src.get("native_decode_ms"))
        if ms is not None:
            native_decode_s = ms / 1000.0
    request_wall_s = _as_finite_float(
        clocks_src.get("request_wall_seconds", clocks_src.get("total_request_wall_seconds"))
    )
    if request_wall_s is None and "request_wall_ms" in clocks_src:
        ms = _as_finite_float(clocks_src.get("request_wall_ms"))
        if ms is not None:
            request_wall_s = ms / 1000.0

    # Derive from per-turn / per-case records if top-level totals are omitted.
    records = data.get("turns") or data.get("cases") or data.get("rows")
    if isinstance(records, list) and records:
        if committed is None:
            tok_vals = []
            for r in records:
                if not isinstance(r, dict):
                    continue
                val = _as_nonneg_int(r.get("committed_output_tokens", r.get("tokens")))
                if val is None and isinstance(r.get("timings"), dict):
                    val = _as_nonneg_int(r["timings"].get("predicted_n"))
                if val is not None:
                    tok_vals.append(val)
            if len(tok_vals) == len(records):
                committed = sum(tok_vals)
        if native_decode_s is None:
            dec_vals = []
            for r in records:
                if not isinstance(r, dict):
                    continue
                val = _as_finite_float(r.get("native_decode_seconds"))
                if val is None and "decode_ms" in r:
                    ms = _as_finite_float(r.get("decode_ms"))
                    val = (ms / 1000.0) if ms is not None else None
                if val is None and isinstance(r.get("timings"), dict):
                    ms = _as_finite_float(r["timings"].get("predicted_ms"))
                    val = (ms / 1000.0) if ms is not None else None
                if val is not None:
                    dec_vals.append(val)
            if len(dec_vals) == len(records):
                native_decode_s = sum(dec_vals)
        if request_wall_s is None:
            wall_vals = []
            for r in records:
                if not isinstance(r, dict):
                    continue
                val = _as_finite_float(r.get("request_wall_seconds"))
                if val is None and "request_ms" in r:
                    ms = _as_finite_float(r.get("request_ms"))
                    val = (ms / 1000.0) if ms is not None else None
                if val is not None:
                    wall_vals.append(val)
            if len(wall_vals) == len(records):
                request_wall_s = sum(wall_vals)

    if committed is None or committed <= 0:
        _add_failure(
            failures,
            "committed_output_tokens",
            "Missing or non-positive post-seed committed_output_tokens",
            observed=committed,
            threshold="> 0",
        )
    if native_decode_s is None or native_decode_s <= 0.0:
        _add_failure(
            failures,
            "native_decode_seconds",
            "Missing or non-positive summed native_decode_seconds",
            observed=native_decode_s,
            threshold="> 0",
        )
    if request_wall_s is None or request_wall_s <= 0.0:
        _add_failure(
            failures,
            "request_wall_seconds",
            "Missing or non-positive summed request_wall_seconds",
            observed=request_wall_s,
            threshold="> 0",
        )

    if (
        native_decode_s is not None
        and request_wall_s is not None
        and native_decode_s > 0.0
        and request_wall_s > 0.0
        and request_wall_s + 1e-6 < native_decode_s
    ):
        _add_failure(
            failures,
            "clock_inversion",
            "request_wall_seconds cannot be shorter than native_decode_seconds",
            observed={"request_wall_seconds": request_wall_s, "native_decode_seconds": native_decode_s},
            threshold="request_wall_seconds >= native_decode_seconds",
        )

    decode_tok_s = (
        (committed / native_decode_s)
        if (committed is not None and committed > 0 and native_decode_s is not None and native_decode_s > 0.0)
        else None
    )
    wall_tok_s = (
        (committed / request_wall_s)
        if (committed is not None and committed > 0 and request_wall_s is not None and request_wall_s > 0.0)
        else None
    )

    claimed_decode = _as_finite_float(clocks_src.get("committed_decode_tok_s"))
    if claimed_decode is not None and decode_tok_s is not None:
        if abs(claimed_decode - decode_tok_s) > max(1e-3, 1e-3 * abs(decode_tok_s)):
            _add_failure(
                failures,
                "committed_decode_rate_mismatch",
                "Reported committed_decode_tok_s disagrees with committed_output_tokens / native_decode_seconds",
                observed=claimed_decode,
                threshold=round(decode_tok_s, 6),
            )
    claimed_wall = _as_finite_float(clocks_src.get("request_wall_tok_s"))
    if claimed_wall is not None and wall_tok_s is not None:
        if abs(claimed_wall - wall_tok_s) > max(1e-3, 1e-3 * abs(wall_tok_s)):
            _add_failure(
                failures,
                "request_wall_rate_mismatch",
                "Reported request_wall_tok_s disagrees with committed_output_tokens / request_wall_seconds",
                observed=claimed_wall,
                threshold=round(wall_tok_s, 6),
            )

    ttft_raw = clocks_src.get("ttft_seconds", clocks_src.get("first_turn_ttft_seconds"))
    if ttft_raw is None and "ttft_ms" in clocks_src:
        ms = _as_finite_float(clocks_src.get("ttft_ms"))
        ttft_s = (ms / 1000.0) if ms is not None else None
    else:
        ttft_s = _as_finite_float(ttft_raw) if ttft_raw is not None else None
    if ttft_raw is not None and (ttft_s is None or ttft_s < 0.0):
        _add_failure(
            failures,
            "ttft_invalid",
            "TTFT must be a finite non-negative number of seconds",
            observed=ttft_raw,
            threshold=">= 0",
        )

    prompt_speedup_raw = clocks_src.get("prompt_speedup", data.get("prompt_speedup"))
    prompt_speedup = _as_finite_float(prompt_speedup_raw) if prompt_speedup_raw is not None else None
    if prompt_speedup is None:
        base_pm = _as_finite_float(clocks_src.get("baseline_prompt_ms", data.get("baseline_prompt_ms")))
        cand_pm = _as_finite_float(clocks_src.get("candidate_prompt_ms", data.get("candidate_prompt_ms")))
        if base_pm is not None and cand_pm is not None and base_pm > 0.0 and cand_pm > 0.0:
            prompt_speedup = base_pm / cand_pm
    if prompt_speedup_raw is not None and (prompt_speedup is None or prompt_speedup <= 0.0):
        _add_failure(
            failures,
            "prompt_speedup_invalid",
            "prompt_speedup must be a finite positive ratio",
            observed=prompt_speedup_raw,
            threshold="> 0",
        )
    if min_prompt_speedup is not None:
        if prompt_speedup is None or prompt_speedup < min_prompt_speedup:
            _add_failure(
                failures,
                "prompt_speedup_below_floor",
                f"prompt_speedup below required minimum {min_prompt_speedup}x",
                observed=prompt_speedup,
                threshold=f">= {min_prompt_speedup}",
            )

    if min_decode_tok_s is not None:
        if decode_tok_s is None or decode_tok_s < min_decode_tok_s:
            _add_failure(
                failures,
                "committed_decode_below_floor",
                f"committed_decode_tok_s below required minimum {min_decode_tok_s}",
                observed=round(decode_tok_s, 4) if decode_tok_s is not None else None,
                threshold=f">= {min_decode_tok_s}",
            )

    in_band = (
        decode_tok_s is not None
        and OBJECTIVE_DECODE_MIN_TOK_S <= decode_tok_s <= OBJECTIVE_DECODE_MAX_TOK_S
    )
    above_25 = decode_tok_s is not None and decode_tok_s > OBJECTIVE_DECODE_MAX_TOK_S
    if above_25:
        warnings.append(
            f"committed_decode_tok_s={decode_tok_s:.3f} exceeds 25 tok/s; "
            "per docs/serving-objective.md no extra speed credit is granted above 25 tok/s."
        )

    return {
        "committed_output_tokens": committed,
        "native_decode_seconds": round(native_decode_s, 6) if native_decode_s is not None else None,
        "committed_decode_tok_s": round(decode_tok_s, 4) if decode_tok_s is not None else None,
        "ms_per_committed_token": round(1000.0 / decode_tok_s, 3) if (decode_tok_s is not None and decode_tok_s > 0) else None,
        "request_wall_seconds": round(request_wall_s, 6) if request_wall_s is not None else None,
        "request_wall_tok_s": round(wall_tok_s, 4) if wall_tok_s is not None else None,
        "ttft_seconds": round(ttft_s, 6) if ttft_s is not None else None,
        "prompt_speedup": round(prompt_speedup, 4) if prompt_speedup is not None else None,
        "in_objective_decode_band_14_25": in_band,
        "above_25_no_extra_speed_credit": above_25,
    }


def _audit_physical_floors(
    data: dict[str, Any],
    aer_data: dict[str, Any] | None,
    failures: list[dict[str, Any]],
    warnings: list[str],
    *,
    expected_gpus: int = EXPECTED_GPU_COUNT,
    min_gpu_free_mib: int = MIN_GPU_FREE_MIB,
    min_ram_gib: int = MIN_RAM_GIB,
    teardown_used_mib_limit: int = TEARDOWN_USED_MIB_LIMIT,
    strict_aer_zero: bool = False,
) -> dict[str, Any]:
    """Enforce docs/serving-objective.md & docs/measurement.md physical workstation floors."""
    phys = data.get("physical") if isinstance(data.get("physical"), dict) else data

    # 1. Per-GPU minimum free MiB during run (>= 512 MiB on all 4 cards).
    gpu_free = None
    for candidate in (
        phys.get("gpu_min_free_mib"),
        phys.get("per_gpu_min_free_mib"),
        phys.get("per_bus_min_free_mib"),
        phys.get("gpus_during_run"),
        data.get("gpu_min_free_mib"),
        data.get("per_bus_min_free_mib"),
        (data.get("telemetry_during") or {}).get("gpu") if isinstance(data.get("telemetry_during"), dict) else None,
    ):
        if candidate is not None:
            gpu_free = _extract_gpu_values(candidate, ("free_mib", "memory_free_mib", "min_free_mib"))
            break

    if gpu_free is None or len(gpu_free) < expected_gpus:
        _add_failure(
            failures,
            "gpu_free_floor_missing",
            f"Expected per-GPU minimum free MiB telemetry for all {expected_gpus} GPUs",
            observed=gpu_free,
            threshold=f"{expected_gpus} GPUs >= {min_gpu_free_mib} MiB free",
        )
    else:
        for idx, free_mib in enumerate(gpu_free):
            if free_mib < min_gpu_free_mib:
                _add_failure(
                    failures,
                    "gpu_free_floor_breached",
                    f"GPU {idx} minimum free VRAM {free_mib} MiB < {min_gpu_free_mib} MiB floor",
                    observed={"gpu": idx, "free_mib": free_mib},
                    threshold=f">= {min_gpu_free_mib} MiB",
                )

    # 2. Host MemAvailable >= 19 GiB.
    min_ram_bytes = None
    min_ram_observed_gib = None
    for bkey in ("min_mem_available_bytes", "minimum_available_bytes", "mem_available_bytes"):
        if bkey in phys:
            min_ram_bytes = _as_nonneg_int(phys[bkey])
            break
    if min_ram_bytes is None and isinstance(data.get("telemetry_during"), dict):
        ram_sub = data["telemetry_during"].get("ram")
        if isinstance(ram_sub, dict) and "mem_available_bytes" in ram_sub:
            min_ram_bytes = _as_nonneg_int(ram_sub["mem_available_bytes"])

    if min_ram_bytes is not None:
        min_ram_observed_gib = min_ram_bytes / float(1 << 30)
        floor_bytes = min_ram_gib << 30
        if min_ram_bytes < floor_bytes:
            _add_failure(
                failures,
                "host_ram_floor_breached",
                f"Host MemAvailable {min_ram_observed_gib:.3f} GiB < {min_ram_gib} GiB floor",
                observed=round(min_ram_observed_gib, 4),
                threshold=f">= {min_ram_gib} GiB",
            )
    else:
        for gkey in ("min_mem_available_gib", "mem_available_gib"):
            if gkey in phys:
                min_ram_observed_gib = _as_finite_float(phys[gkey])
                break
        if min_ram_observed_gib is None or min_ram_observed_gib < 0.0:
            _add_failure(
                failures,
                "host_ram_floor_missing",
                f"Missing host MemAvailable telemetry (requires >= {min_ram_gib} GiB)",
                observed=min_ram_observed_gib,
                threshold=f">= {min_ram_gib} GiB",
            )
        elif min_ram_observed_gib < float(min_ram_gib):
            _add_failure(
                failures,
                "host_ram_floor_breached",
                f"Host MemAvailable {min_ram_observed_gib:.3f} GiB < {min_ram_gib} GiB floor",
                observed=round(min_ram_observed_gib, 4),
                threshold=f">= {min_ram_gib} GiB",
            )

    # 3. Zero swap (0 B).
    swap_samples: list[tuple[str, float]] = []
    for skey, scale in (
        ("max_swap_bytes", 1.0),
        ("swap_used_bytes", 1.0),
        ("swap_B", 1.0),
        ("scope_swap_bytes", 1.0),
        ("cgroup_swap_bytes", 1.0),
        ("swap_delta", 1.0),
        ("worker_swap_kib", 1024.0),
        ("max_swap_used_mib", float(1 << 20)),
    ):
        if skey in phys and phys[skey] is not None:
            fv = _as_finite_float(phys[skey])
            if fv is None or fv < 0.0:
                _add_failure(
                    failures,
                    "swap_telemetry_invalid",
                    f"Invalid swap counter {skey}={phys[skey]!r}",
                    observed=phys[skey],
                    threshold="== 0 B",
                )
            else:
                swap_samples.append((skey, fv * scale))

    if not swap_samples:
        _add_failure(
            failures,
            "swap_telemetry_missing",
            "Missing swap telemetry (requires strictly 0 B swap)",
            observed=None,
            threshold="== 0 B",
        )
        max_swap_bytes = None
    else:
        max_swap_bytes = max(val for _, val in swap_samples)
        for skey, val in swap_samples:
            if val > MAX_SWAP_BYTES:
                _add_failure(
                    failures,
                    "swap_nonzero",
                    f"Non-zero swap detected ({skey}: {int(math.ceil(val))} B > 0 B)",
                    observed={skey: val},
                    threshold="== 0 B",
                )

    # 4. Post-teardown < 500 MiB used on all 4 cards.
    teardown_used = None
    teardown_src = phys.get("teardown") if isinstance(phys.get("teardown"), dict) else data.get("teardown")
    for candidate in (
        phys.get("teardown_gpu_used_mib"),
        phys.get("post_teardown_gpu_used_mib"),
        teardown_src.get("gpu_used_mib") if isinstance(teardown_src, dict) else None,
        teardown_src.get("per_gpu_used_mib") if isinstance(teardown_src, dict) else None,
        teardown_src.get("gpus") if isinstance(teardown_src, dict) else None,
        data.get("teardown_gpu_used_mib"),
    ):
        if candidate is not None:
            teardown_used = _extract_gpu_values(candidate, ("used_mib", "memory_used_mib"))
            break

    if teardown_used is None or len(teardown_used) < expected_gpus:
        _add_failure(
            failures,
            "teardown_telemetry_missing",
            f"Expected post-teardown VRAM used MiB for all {expected_gpus} GPUs",
            observed=teardown_used,
            threshold=f"{expected_gpus} GPUs < {teardown_used_mib_limit} MiB used",
        )
    else:
        for idx, used_mib in enumerate(teardown_used):
            if used_mib >= teardown_used_mib_limit:
                _add_failure(
                    failures,
                    "teardown_vram_not_released",
                    f"Post-teardown GPU {idx} used VRAM {used_mib} MiB >= {teardown_used_mib_limit} MiB limit",
                    observed={"gpu": idx, "used_mib": used_mib},
                    threshold=f"< {teardown_used_mib_limit} MiB",
                )

    # 5. Zero uncorrectable PCIe AER errors.
    embedded_aer = phys.get("aer") if isinstance(phys.get("aer"), dict) else (
        data.get("aer") if isinstance(data.get("aer"), dict) else None
    )
    aer_effective = aer_data if aer_data is not None else embedded_aer
    aer_uncorrectable: int | None = None
    aer_correctable: int | None = None
    if aer_effective is None:
        _add_failure(
            failures,
            "aer_receipt_missing",
            "Missing PCIe AER receipt (requires verified 0 uncorrectable AER errors)",
            observed=None,
            threshold="== 0 uncorrectable AER",
        )
    else:
        parsed_aer = parse_aer_receipt(aer_effective)
        aer_uncorrectable = parsed_aer["uncorrectable"]
        aer_correctable = parsed_aer["correctable"]
        if parsed_aer["status_bad"]:
            _add_failure(
                failures,
                "aer_receipt_status_failed",
                "PCIe AER receipt reported failed status",
                observed=aer_effective.get("status"),
                threshold="ok",
            )
        if aer_uncorrectable is None:
            _add_failure(
                failures,
                "aer_uncorrectable_missing",
                "PCIe AER receipt missing uncorrectable error count",
                observed=None,
                threshold="== 0",
            )
        elif aer_uncorrectable > MAX_AER_UNCORRECTABLE:
            _add_failure(
                failures,
                "aer_uncorrectable_nonzero",
                f"Uncorrectable PCIe AER errors detected: {aer_uncorrectable} > 0",
                observed=aer_uncorrectable,
                threshold="== 0",
            )
        if aer_correctable and aer_correctable > 0:
            if strict_aer_zero:
                _add_failure(
                    failures,
                    "aer_correctable_nonzero",
                    f"Correctable PCIe AER errors detected under strict mode: {aer_correctable} > 0",
                    observed=aer_correctable,
                    threshold="== 0",
                )
            else:
                warnings.append(f"Correctable PCIe AER errors observed: {aer_correctable} (uncorrectable=0).")

    return {
        "expected_gpu_count": expected_gpus,
        "gpu_min_free_mib": gpu_free,
        "min_gpu_free_mib_observed": min(gpu_free) if gpu_free else None,
        "min_mem_available_gib": round(min_ram_observed_gib, 4) if min_ram_observed_gib is not None else None,
        "max_swap_bytes": int(math.ceil(max_swap_bytes)) if max_swap_bytes is not None else None,
        "teardown_gpu_used_mib": teardown_used,
        "max_teardown_used_mib_observed": max(teardown_used) if teardown_used else None,
        "aer_uncorrectable_errors": aer_uncorrectable,
        "aer_correctable_errors": aer_correctable,
    }


def audit_canary_data(
    canary: dict[str, Any],
    *,
    server_log_text: str | None = None,
    aer_data: dict[str, Any] | None = None,
    bench_stdout_text: str | None = None,
    expected_gpus: int = EXPECTED_GPU_COUNT,
    min_gpu_free_mib: int = MIN_GPU_FREE_MIB,
    min_ram_gib: int = MIN_RAM_GIB,
    teardown_used_mib_limit: int = TEARDOWN_USED_MIB_LIMIT,
    expected_exact_total: int = DEFAULT_EXPECTED_EXACT_TOTAL,
    require_v2_hits: bool = False,
    max_v2_fallbacks: int | None = None,
    min_decode_tok_s: float | None = None,
    min_prompt_speedup: float | None = None,
    strict_aer_zero: bool = False,
    evidence_digests: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit a silicon canary payload + optional logs against docs/serving-objective.md."""
    failures: list[dict[str, Any]] = []
    warnings: list[str] = []

    clocks = _audit_clocks(
        canary,
        failures,
        warnings,
        min_decode_tok_s=min_decode_tok_s,
        min_prompt_speedup=min_prompt_speedup,
    )

    # Exactness (default 4/4).
    exact_passed: int | None = None
    exact_total: int | None = None
    exact_block = canary.get("exactness")
    if isinstance(exact_block, dict):
        exact_passed = _as_nonneg_int(exact_block.get("passed"))
        exact_total = _as_nonneg_int(exact_block.get("total"))
    elif isinstance(exact_block, str) and "/" in exact_block:
        parts = exact_block.strip().split("/", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            exact_passed, exact_total = int(parts[0]), int(parts[1])
    if exact_passed is None and "exact_passed" in canary:
        exact_passed = _as_nonneg_int(canary.get("exact_passed"))
    if exact_total is None and "exact_total" in canary:
        exact_total = _as_nonneg_int(canary.get("exact_total"))
    if (exact_passed is None or exact_total is None) and isinstance(canary.get("cases"), list) and canary["cases"]:
        cases = canary["cases"]
        flags = []
        for c in cases:
            if not isinstance(c, dict):
                continue
            for fk in ("exact", "tokens_equal", "passed"):
                if isinstance(c.get(fk), bool):
                    flags.append(c[fk])
                    break
        if len(flags) == len(cases):
            exact_passed = sum(1 for f in flags if f)
            exact_total = len(flags)

    if exact_passed is None or exact_total is None or exact_total <= 0:
        _add_failure(
            failures,
            "exactness_missing",
            "Missing canary exactness count (e.g. 4/4)",
            observed={"passed": exact_passed, "total": exact_total},
            threshold=f"{expected_exact_total}/{expected_exact_total}" if expected_exact_total > 0 else "all passed",
        )
    else:
        if expected_exact_total > 0 and exact_total < expected_exact_total:
            _add_failure(
                failures,
                "exactness_incomplete",
                f"Canary exactness total {exact_total} < expected {expected_exact_total}",
                observed=f"{exact_passed}/{exact_total}",
                threshold=f"{expected_exact_total}/{expected_exact_total}",
            )
        if exact_passed != exact_total:
            _add_failure(
                failures,
                "exactness_failed",
                f"Canary exactness failed: {exact_passed}/{exact_total}",
                observed=f"{exact_passed}/{exact_total}",
                threshold=f"{exact_total}/{exact_total}",
            )

    invalid_format_count = _as_nonneg_int(canary.get("invalid_format_count", 0))
    if invalid_format_count is None or invalid_format_count > 0:
        _add_failure(
            failures,
            "invalid_format_nonzero",
            f"Canary reported invalid_format_count={canary.get('invalid_format_count')!r}",
            observed=canary.get("invalid_format_count"),
            threshold="== 0",
        )

    # Runtime v2_hits / v2_fallbacks / v2_error_mask / verify-mismatch.
    runtime_src = canary.get("runtime") if isinstance(canary.get("runtime"), dict) else canary
    json_v2_hits = _as_nonneg_int(runtime_src.get("v2_hits")) if "v2_hits" in runtime_src else None
    json_v2_fallbacks = _as_nonneg_int(runtime_src.get("v2_fallbacks")) if "v2_fallbacks" in runtime_src else None
    json_v2_mask = _parse_hex_or_int(runtime_src.get("v2_error_mask")) if "v2_error_mask" in runtime_src else None
    if "v2_error_mask" in runtime_src and json_v2_mask is None:
        _add_failure(
            failures,
            "v2_error_mask_invalid",
            f"Malformed v2_error_mask={runtime_src.get('v2_error_mask')!r}",
            observed=runtime_src.get("v2_error_mask"),
            threshold="== 0",
        )

    json_verify_mismatch = None
    for vk in ("verify_mismatch_count", "verify_mismatch", "verify-mismatch"):
        if vk in runtime_src:
            json_verify_mismatch = _as_nonneg_int(runtime_src.get(vk))
            if json_verify_mismatch is None:
                _add_failure(
                    failures,
                    "verify_mismatch_invalid",
                    f"Malformed {vk}={runtime_src.get(vk)!r}",
                    observed=runtime_src.get(vk),
                    threshold="== 0",
                )
            break

    log_info = parse_server_log(server_log_text) if server_log_text is not None else None
    bench_info = parse_bench_stdout(bench_stdout_text) if bench_stdout_text is not None else None

    v2_hits = log_info["v2_hits"] if (log_info and log_info["v2_hits"] is not None) else json_v2_hits
    v2_fallbacks = (
        log_info["v2_fallbacks"] if (log_info and log_info["v2_fallbacks"] is not None) else json_v2_fallbacks
    )
    v2_error_mask = (json_v2_mask or 0) | (log_info["v2_error_mask"] if log_info else 0)
    if bench_info is not None:
        v2_error_mask |= bench_info["v2_error_mask"]

    verify_mismatch_count = max(
        json_verify_mismatch or 0,
        log_info["verify_mismatch_count"] if log_info else 0,
    )

    if v2_error_mask != 0:
        _add_failure(
            failures,
            "v2_error_mask_nonzero",
            f"Sticky hot IQ2 v2_error_mask is non-zero: 0x{v2_error_mask:x}",
            observed=f"0x{v2_error_mask:x}",
            threshold="0x0",
        )
    if require_v2_hits and (v2_hits is None or v2_hits <= 0):
        _add_failure(
            failures,
            "v2_hits_missing",
            "Hot IQ2 v2 was required to execute but v2_hits <= 0",
            observed=v2_hits,
            threshold="> 0",
        )
    if max_v2_fallbacks is not None:
        if v2_fallbacks is None or v2_fallbacks > max_v2_fallbacks:
            _add_failure(
                failures,
                "v2_fallbacks_exceeded",
                f"Hot IQ2 v2_fallbacks={v2_fallbacks} exceeds allowed maximum {max_v2_fallbacks}",
                observed=v2_fallbacks,
                threshold=f"<= {max_v2_fallbacks}",
            )
    if verify_mismatch_count != 0:
        _add_failure(
            failures,
            "verify_mismatch_nonzero",
            f"KDA prefix-cache verify-mismatch count is {verify_mismatch_count} (must be 0)",
            observed=verify_mismatch_count,
            threshold="== 0",
        )
    if log_info is not None and log_info["ram_floor_breach_count"] > 0:
        _add_failure(
            failures,
            "server_log_ram_floor_breach",
            f"server.log reported {log_info['ram_floor_breach_count']} host RAM/floor breach event(s)",
            observed=log_info["ram_floor_breach_count"],
            threshold="== 0",
        )
    if bench_info is not None and not bench_info["parity_ok"]:
        _add_failure(
            failures,
            "bench_parity_failed",
            "Microbench stdout failed sticky error, clamp, or v2-vs-v1 parity checks",
            observed={
                "invalid_lines": bench_info["invalid_lines"],
                "v2_error_mask": f"0x{bench_info['v2_error_mask']:x}",
                "total_clamps": bench_info["total_clamps"],
                "parity_failures": len(bench_info["parity_failures"]),
            },
            threshold="zero errors/clamps and full parity",
        )

    physical = _audit_physical_floors(
        canary,
        aer_data,
        failures,
        warnings,
        expected_gpus=expected_gpus,
        min_gpu_free_mib=min_gpu_free_mib,
        min_ram_gib=min_ram_gib,
        teardown_used_mib_limit=teardown_used_mib_limit,
        strict_aer_zero=strict_aer_zero,
    )

    passed = len(failures) == 0
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "audit-canary",
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "failing_gates": failures,
        "warnings": warnings,
        "clocks": clocks,
        "correctness": {
            "exact_passed": exact_passed,
            "exact_total": exact_total,
            "invalid_format_count": invalid_format_count,
            "v2_hits": v2_hits,
            "v2_fallbacks": v2_fallbacks,
            "v2_error_mask": f"0x{v2_error_mask:x}",
            "verify_mismatch_count": verify_mismatch_count,
            "bench_parity_ok": bench_info["parity_ok"] if bench_info is not None else None,
            "bench_rows": bench_info["rows"] if bench_info is not None else None,
        },
        "physical": physical,
        "evidence_digests": evidence_digests or {},
    }


def _normalize_incumbent_name(raw_name: str) -> tuple[str | None, bool]:
    """Return (canonical_incumbent_name, is_archived_q5)."""
    s = " ".join(raw_name.strip().lower().split())
    if "qwen" in s and re.search(r"\bq5\b", s):
        return None, True
    if s in _INCUMBENT_ALIASES:
        return _INCUMBENT_ALIASES[s], False
    if "deepseek" in s and "v4.1" in s and "flash" in s and "1017" in s:
        return "DeepSeek V4.1 Flash 1017", False
    if "glm" in s and "5.3" in s and "flash" in s:
        return "GLM 5.3 Flash", False
    if "qwen" in s and "3.8" in s and "flash" in s and "next" in s and "q8" in s:
        return "Qwen 3.8 Flash Next Q8", False
    return None, False


def _collect_visibility_items(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, int) and not isinstance(raw, bool):
        return [f"count={raw}"] if raw > 0 else []
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    return [str(raw)]


def audit_objective_data(
    profile: dict[str, Any],
    *,
    aer_data: dict[str, Any] | None = None,
    skip_physical: bool = False,
    strict_aer_zero: bool = False,
    evidence_digests: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit a full candidate profile JSON against docs/serving-objective.md."""
    failures: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Sustained service & distinct clocks (>= 14 committed decode tok/s).
    if profile.get("is_proxy_only") is True:
        _add_failure(
            failures,
            "proxy_run_not_qualifying",
            "A short run or proxy cannot establish a product win",
            observed=True,
            threshold=False,
        )
    if profile.get("sustained_service") is not True:
        _add_failure(
            failures,
            "sustained_service_required",
            "Candidate profile must establish sustained_service=true",
            observed=profile.get("sustained_service"),
            threshold=True,
        )

    clocks = _audit_clocks(
        profile,
        failures,
        warnings,
        min_decode_tok_s=OBJECTIVE_DECODE_MIN_TOK_S,
    )

    # 2. 131,072 retained original input tokens + real tool history.
    ctx = profile.get("context_and_tools") if isinstance(profile.get("context_and_tools"), dict) else profile
    retained_input = _as_nonneg_int(ctx.get("retained_original_input_tokens"))
    tool_history_retained = ctx.get("actual_tool_history_retained")
    tool_turns = _as_nonneg_int(ctx.get("tool_turns_executed"))
    logical_slot_only = ctx.get("logical_slot_only") is True
    reasoning_and_reply = ctx.get("reasoning_and_reply_delivered", True)
    invalid_format_count = _as_nonneg_int(ctx.get("invalid_format_count", 0))

    if logical_slot_only:
        _add_failure(
            failures,
            "logical_slot_only_insufficient",
            "A logical slot length alone does not prove retained input after a real tool turn",
            observed=True,
            threshold=False,
        )
    if retained_input is None or retained_input < MIN_RETAINED_INPUT_TOKENS:
        _add_failure(
            failures,
            "retained_input_below_131072",
            f"retained_original_input_tokens={retained_input} < {MIN_RETAINED_INPUT_TOKENS}",
            observed=retained_input,
            threshold=f">= {MIN_RETAINED_INPUT_TOKENS}",
        )
    if tool_history_retained is not True:
        _add_failure(
            failures,
            "tool_history_not_retained",
            "Must retain actual tool history alongside the 131,072 original input tokens",
            observed=tool_history_retained,
            threshold=True,
        )
    if tool_turns is None or tool_turns < 1:
        _add_failure(
            failures,
            "tool_turns_missing",
            "Must execute at least one real tool turn in context",
            observed=tool_turns,
            threshold=">= 1",
        )
    if reasoning_and_reply is not True:
        _add_failure(
            failures,
            "reasoning_and_reply_missing",
            "Candidate must deliver reasoning and final reply after tool history",
            observed=reasoning_and_reply,
            threshold=True,
        )
    if invalid_format_count is None or invalid_format_count > 0:
        _add_failure(
            failures,
            "invalid_format_nonzero",
            f"invalid_format_count={ctx.get('invalid_format_count')!r} (must be 0)",
            observed=ctx.get("invalid_format_count"),
            threshold="== 0",
        )

    # 3. Three separate paired wins over ALL THREE named incumbents (never averaged).
    if (
        profile.get("averaged_across_incumbents") is True
        or str(profile.get("win_claim_basis", "")).strip().lower() in ("average", "mean", "pooled")
    ):
        _add_failure(
            failures,
            "averaged_across_incumbents_forbidden",
            "An average across the three incumbents cannot establish three separate paired wins",
            observed=profile.get("win_claim_basis", "averaged"),
            threshold="3 separate paired wins",
        )

    raw_comps = profile.get("incumbent_comparisons")
    comp_list: list[dict[str, Any]] = []
    if isinstance(raw_comps, list):
        comp_list = [c for c in raw_comps if isinstance(c, dict)]
    elif isinstance(raw_comps, dict):
        for k, v in raw_comps.items():
            if isinstance(v, dict):
                merged = dict(v)
                merged.setdefault("incumbent", k)
                comp_list.append(merged)

    if not comp_list:
        _add_failure(
            failures,
            "incumbent_comparisons_missing",
            "Missing paired comparisons against the three required local incumbents",
            observed=0,
            threshold=len(REQUIRED_INCUMBENTS),
        )

    # Visibility tracking (failures, interruptions, incompletes, outstanding human judgments).
    vis_failures = _collect_visibility_items(profile.get("failures"))
    vis_interruptions = _collect_visibility_items(profile.get("interruptions"))
    vis_incompletes = _collect_visibility_items(profile.get("incompletes"))
    vis_human = _collect_visibility_items(profile.get("outstanding_human_judgments"))

    if profile.get("hide_failures") is True or profile.get("suppress_incompletes") is True:
        _add_failure(
            failures,
            "visibility_suppression_forbidden",
            "Failures, interruptions, incompletes, and outstanding human judgments must stay visible",
            observed=True,
            threshold=False,
        )

    by_incumbent: dict[str, dict[str, Any]] = {}
    archived_q5_seen = False

    for comp in comp_list:
        raw_name = str(comp.get("incumbent", comp.get("name", ""))).strip()
        canonical, is_q5 = _normalize_incumbent_name(raw_name)
        if is_q5 or comp.get("archived_q5") is True:
            archived_q5_seen = True
            _add_failure(
                failures,
                "archived_q5_not_valid_incumbent",
                f"Archived Q5 comparison ({raw_name!r}) remains historical and cannot substitute for Qwen 3.8 Flash Next Q8",
                observed=raw_name,
                threshold="Qwen 3.8 Flash Next Q8",
            )
            continue

        # Always collect per-comparison visibility fields.
        prefix = canonical or raw_name or "unknown"
        vis_failures.extend(f"{prefix}: {x}" for x in _collect_visibility_items(comp.get("failures")))
        vis_interruptions.extend(f"{prefix}: {x}" for x in _collect_visibility_items(comp.get("interruptions")))
        vis_incompletes.extend(f"{prefix}: {x}" for x in _collect_visibility_items(comp.get("incompletes")))
        vis_human.extend(f"{prefix}: {x}" for x in _collect_visibility_items(comp.get("outstanding_human_judgments")))

        if canonical is None:
            warnings.append(f"Unrecognized non-required incumbent entry preserved: {raw_name!r}")
            continue
        if canonical in by_incumbent:
            _add_failure(
                failures,
                "duplicate_incumbent_entry",
                f"Duplicate paired comparison entry for required incumbent {canonical!r}",
                observed=canonical,
                threshold="unique entry per incumbent",
            )
            continue
        by_incumbent[canonical] = comp

    incumbent_results: dict[str, dict[str, Any]] = {}
    separate_wins = 0
    for req_name in REQUIRED_INCUMBENTS:
        comp = by_incumbent.get(req_name)
        if comp is None:
            _add_failure(
                failures,
                "missing_required_incumbent",
                f"Missing paired local comparison against required incumbent {req_name!r}",
                observed=None,
                threshold=f"paired local win vs {req_name}",
            )
            incumbent_results[req_name] = {
                "present": False,
                "paired_win": False,
                "outcome": "missing",
                "installed_profile": None,
            }
            continue

        inc_failures: list[str] = []
        installed_profile = comp.get("installed_profile")
        if not installed_profile or (isinstance(installed_profile, str) and not installed_profile.strip()):
            inc_failures.append("missing registered installed_profile")
        if comp.get("hosted") is True or comp.get("local_use") is False:
            inc_failures.append("hosted runs have a separate purpose; local_use must be true")
        if comp.get("paired") is not True:
            inc_failures.append("comparison must be paired=true")
        if comp.get("averaged") is True:
            inc_failures.append("comparison cannot be averaged across incumbents")

        if req_name == "Qwen 3.8 Flash Next Q8":
            if comp.get("bf16_lookup") is False:
                inc_failures.append("Qwen 3.8 Flash Next Q8 incumbent requires original BF16 lookup")
            if comp.get("dflash2") is False:
                inc_failures.append("Qwen 3.8 Flash Next Q8 incumbent requires DFlash2")

        outcome = str(comp.get("outcome", "")).strip().lower()
        won_flag = comp.get("won")
        cand_score = _as_finite_float(comp.get("candidate_score"))
        inc_score = _as_finite_float(comp.get("incumbent_score"))
        paired_delta = _as_finite_float(comp.get("paired_delta"))

        is_win = False
        if outcome == "win" or (not outcome and won_flag is True):
            is_win = True
        elif outcome in ("loss", "tie", "incomplete", "interrupted", "failed", "pending_human_judgment"):
            inc_failures.append(f"outcome={outcome!r} is not a paired win")
        else:
            inc_failures.append(f"outcome={outcome!r} / won={won_flag!r} does not establish a win")

        if won_flag is False:
            is_win = False
            inc_failures.append("won=false contradicts win claim")
        if cand_score is not None and inc_score is not None and cand_score <= inc_score:
            is_win = False
            inc_failures.append(f"candidate_score ({cand_score}) <= incumbent_score ({inc_score})")
        if paired_delta is not None and paired_delta <= 0.0:
            is_win = False
            inc_failures.append(f"paired_delta ({paired_delta}) <= 0")

        comp_human = _collect_visibility_items(comp.get("outstanding_human_judgments"))
        if comp_human:
            is_win = False
            inc_failures.append(f"outstanding human judgments remain ({len(comp_human)})")

        paired_win_ok = is_win and len(inc_failures) == 0
        if paired_win_ok:
            separate_wins += 1
        else:
            _add_failure(
                failures,
                "incumbent_paired_win_failed",
                f"Failed paired local win vs {req_name}: {'; '.join(inc_failures)}",
                observed={"incumbent": req_name, "outcome": outcome or None, "reasons": inc_failures},
                threshold="separate paired local win",
            )

        incumbent_results[req_name] = {
            "present": True,
            "paired_win": paired_win_ok,
            "outcome": outcome or ("win" if won_flag is True else "unspecified"),
            "installed_profile": installed_profile,
            "local_use": comp.get("local_use", not bool(comp.get("hosted", False))),
            "paired": bool(comp.get("paired", False)),
            "candidate_score": cand_score,
            "incumbent_score": inc_score,
            "paired_delta": paired_delta,
            "issues": inc_failures,
        }

    if vis_human:
        _add_failure(
            failures,
            "outstanding_human_judgments_unresolved",
            f"{len(vis_human)} outstanding human judgment(s) remain unresolved",
            observed=vis_human,
            threshold="0 unresolved human judgments",
        )
    if vis_failures:
        warnings.append(f"Visible failures recorded ({len(vis_failures)}); kept visible in verdict.")
    if vis_interruptions:
        warnings.append(f"Visible interruptions recorded ({len(vis_interruptions)}); kept visible in verdict.")
    if vis_incompletes:
        warnings.append(f"Visible incompletes recorded ({len(vis_incompletes)}); kept visible in verdict.")

    physical = None
    if not skip_physical:
        physical = _audit_physical_floors(
            profile,
            aer_data,
            failures,
            warnings,
            strict_aer_zero=strict_aer_zero,
        )

    passed = len(failures) == 0
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "audit-objective",
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "candidate_name": profile.get("candidate_name", "unnamed-candidate"),
        "model_revision": profile.get("model_revision"),
        "failing_gates": failures,
        "warnings": warnings,
        "clocks": clocks,
        "context_and_tools": {
            "retained_original_input_tokens": retained_input,
            "actual_tool_history_retained": bool(tool_history_retained is True),
            "tool_turns_executed": tool_turns,
            "reasoning_and_reply_delivered": bool(reasoning_and_reply is True),
            "logical_slot_only": logical_slot_only,
            "invalid_format_count": invalid_format_count,
        },
        "incumbents": {
            "required_count": len(REQUIRED_INCUMBENTS),
            "separate_paired_wins": separate_wins,
            "all_three_separate_wins": separate_wins == len(REQUIRED_INCUMBENTS),
            "archived_q5_seen": archived_q5_seen,
            "by_incumbent": incumbent_results,
        },
        "visibility": {
            "failures": vis_failures,
            "interruptions": vis_interruptions,
            "incompletes": vis_incompletes,
            "outstanding_human_judgments": vis_human,
        },
        "physical": physical,
        "evidence_digests": evidence_digests or {},
    }


def _fmt_num(val: Any, suffix: str = "", digits: int = 3) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int) and not isinstance(val, bool):
        return f"{val:,}{suffix}"
    if isinstance(val, float):
        return f"{val:.{digits}f}{suffix}"
    return f"{val}{suffix}"


def render_issue21_receipt(
    *,
    canary_verdict: dict[str, Any] | None = None,
    objective_verdict: dict[str, Any] | None = None,
    title: str = "Issue #21 silicon qualification receipt",
    revision: str | None = None,
    sanitize_mode: str = "reject",
    extra_forbidden: Iterable[str] = (),
    include_runtime_user: bool = True,
) -> tuple[str, list[dict[str, str]]]:
    """Render a strictly sanitized public-safe Issue #21 (C) Markdown receipt."""
    if canary_verdict is None and objective_verdict is None:
        raise ValueError("at least one of canary_verdict or objective_verdict is required")

    verdicts = [v for v in (canary_verdict, objective_verdict) if v is not None]
    overall_pass = all(v["passed"] for v in verdicts)
    overall_label = "PASS" if overall_pass else "FAIL"

    lines: list[str] = []
    lines.append(f"## (C) {title}")
    lines.append("")
    meta_parts = [f"Verdict: **{overall_label}**"]
    if revision:
        meta_parts.append(f"Revision: `{revision}`")
    if objective_verdict and objective_verdict.get("candidate_name"):
        meta_parts.append(f"Candidate: `{objective_verdict['candidate_name']}`")
    lines.append(" · ".join(meta_parts))
    lines.append("")

    if canary_verdict is not None:
        c = canary_verdict["clocks"]
        corr = canary_verdict["correctness"]
        phys = canary_verdict["physical"]
        lines.append("### Canary clocks and invariants")
        lines.append("")
        lines.append("| Metric | Value | Rule |")
        lines.append("|---|---:|---|")
        lines.append(f"| Verdict | {canary_verdict['verdict']} | All gates pass |")
        lines.append(f"| Committed output (post-seed) | {_fmt_num(c['committed_output_tokens'], ' tok')} | > 0, no seed or double count |")
        lines.append(f"| Native decode time | {_fmt_num(c['native_decode_seconds'], ' s')} | Summed native decode clock |")
        lines.append(f"| Committed decode rate | {_fmt_num(c['committed_decode_tok_s'], ' tok/s')} | 14–25 tok/s serving band |")
        lines.append(f"| Request wall time | {_fmt_num(c['request_wall_seconds'], ' s')} | Distinct from decode clock |")
        lines.append(f"| Request wall rate | {_fmt_num(c['request_wall_tok_s'], ' tok/s')} | Loaded-service client clock |")
        lines.append(f"| First-token time (TTFT) | {_fmt_num(c['ttft_seconds'], ' s')} | Reported separately |")
        lines.append(f"| Prompt speedup | {_fmt_num(c['prompt_speedup'], 'x')} | Cached vs baseline prefill |")
        exact_str = (
            f"{corr['exact_passed']}/{corr['exact_total']}"
            if (corr["exact_passed"] is not None and corr["exact_total"] is not None)
            else "n/a"
        )
        lines.append(f"| Exactness | {exact_str} | All cases exact |")
        lines.append(f"| Hot IQ2 v2 hits / fallbacks | {_fmt_num(corr['v2_hits'])} / {_fmt_num(corr['v2_fallbacks'])} | Logged per rank |")
        lines.append(f"| Hot IQ2 v2 error mask | `{corr['v2_error_mask']}` | `0x0` |")
        lines.append(f"| KDA verify-mismatch | {_fmt_num(corr['verify_mismatch_count'])} | `0` |")
        lines.append(f"| Invalid format count | {_fmt_num(corr['invalid_format_count'])} | `0` |")
        if corr["bench_parity_ok"] is not None:
            lines.append(f"| Microbench parity | {'PASS' if corr['bench_parity_ok'] else 'FAIL'} | Zero errors/clamps, Q8 & fixed parity |")
        lines.append("")

        lines.append("### Workstation physical floors")
        lines.append("")
        lines.append("| Guard | Observed | Floor |")
        lines.append("|---|---:|---|")
        gpu_free_str = (
            ", ".join(str(x) for x in phys["gpu_min_free_mib"]) + " MiB"
            if phys["gpu_min_free_mib"] is not None
            else "n/a"
        )
        teardown_str = (
            ", ".join(str(x) for x in phys["teardown_gpu_used_mib"]) + " MiB"
            if phys["teardown_gpu_used_mib"] is not None
            else "n/a"
        )
        lines.append(f"| Per-GPU min free VRAM (4 cards) | {gpu_free_str} | >= {MIN_GPU_FREE_MIB} MiB each |")
        lines.append(f"| Min host MemAvailable | {_fmt_num(phys['min_mem_available_gib'], ' GiB')} | >= {MIN_RAM_GIB} GiB |")
        lines.append(f"| Max swap | {_fmt_num(phys['max_swap_bytes'], ' B')} | 0 B |")
        lines.append(f"| Post-teardown VRAM used (4 cards) | {teardown_str} | < {TEARDOWN_USED_MIB_LIMIT} MiB each |")
        lines.append(f"| PCIe AER uncorrectable | {_fmt_num(phys['aer_uncorrectable_errors'])} | 0 |")
        lines.append(f"| PCIe AER correctable | {_fmt_num(phys['aer_correctable_errors'])} | Reported transparently |")
        lines.append("")

    if objective_verdict is not None:
        oc = objective_verdict["clocks"]
        ctx = objective_verdict["context_and_tools"]
        inc = objective_verdict["incumbents"]
        vis = objective_verdict["visibility"]

        lines.append("### Serving-objective qualification")
        lines.append("")
        lines.append("| Requirement | Observed | Rule |")
        lines.append("|---|---:|---|")
        lines.append(f"| Objective verdict | {objective_verdict['verdict']} | All objective gates pass |")
        lines.append(f"| Committed decode rate | {_fmt_num(oc['committed_decode_tok_s'], ' tok/s')} | Sustained >= 14 tok/s (14–25 band) |")
        lines.append(f"| Request wall rate | {_fmt_num(oc['request_wall_tok_s'], ' tok/s')} | Distinct loaded-service clock |")
        lines.append(f"| Retained original input | {_fmt_num(ctx['retained_original_input_tokens'], ' tok')} | >= {MIN_RETAINED_INPUT_TOKENS:,} tok |")
        lines.append(f"| Actual tool history retained | {'yes' if ctx['actual_tool_history_retained'] else 'no'} | Required after real tool turn |")
        lines.append(f"| Real tool turns executed | {_fmt_num(ctx['tool_turns_executed'])} | >= 1 |")
        lines.append(f"| Separate incumbent wins | {inc['separate_paired_wins']}/{inc['required_count']} | 3/3 separate paired local wins (never averaged) |")
        lines.append("")

        lines.append("| Incumbent | Installed profile | Outcome | Paired win |")
        lines.append("|---|---|---|---|")
        for req_name in REQUIRED_INCUMBENTS:
            row = inc["by_incumbent"][req_name]
            prof = row.get("installed_profile") or "unregistered"
            lines.append(
                f"| {req_name} | `{prof}` | {row['outcome']} | {'YES' if row['paired_win'] else 'NO'} |"
            )
        lines.append("")

        lines.append("### Visible failures, interruptions, incompletes and human judgments")
        lines.append("")
        lines.append(f"- Failures: {len(vis['failures'])}" + (f" ({'; '.join(vis['failures'])})" if vis["failures"] else ""))
        lines.append(f"- Interruptions: {len(vis['interruptions'])}" + (f" ({'; '.join(vis['interruptions'])})" if vis["interruptions"] else ""))
        lines.append(f"- Incompletes: {len(vis['incompletes'])}" + (f" ({'; '.join(vis['incompletes'])})" if vis["incompletes"] else ""))
        lines.append(
            f"- Outstanding human judgments: {len(vis['outstanding_human_judgments'])}"
            + (f" ({'; '.join(vis['outstanding_human_judgments'])})" if vis["outstanding_human_judgments"] else "")
        )
        lines.append("")

    # Failing gates and warnings across all verdicts.
    all_failures = [f for v in verdicts for f in v["failing_gates"]]
    all_warnings = [w for v in verdicts for w in v["warnings"]]
    if all_failures:
        lines.append("### Failing gates")
        lines.append("")
        for fg in all_failures:
            lines.append(f"- `{fg['gate']}`: {fg['reason']}")
        lines.append("")
    if all_warnings:
        lines.append("### Notes")
        lines.append("")
        for w in all_warnings:
            lines.append(f"- {w}")
        lines.append("")

    # Artifact digests (basenames only — never emit full filesystem paths).
    merged_digests: dict[str, str] = {}
    for v in verdicts:
        for name, digest in sorted(v.get("evidence_digests", {}).items()):
            merged_digests[Path(name).name] = digest
    if merged_digests:
        lines.append("### Input artifact digests (SHA-256)")
        lines.append("")
        for name, digest in sorted(merged_digests.items()):
            lines.append(f"- `{name}`: `{digest}`")
        lines.append("")

    raw_md = "\n".join(lines).rstrip() + "\n"
    sanitized_md, findings = sanitize_public_text(
        raw_md,
        mode=sanitize_mode,
        extra_forbidden=extra_forbidden,
        include_runtime_user=include_runtime_user,
    )
    if findings and sanitize_mode == "redact":
        sanitized_md += f"\n> Sanitizer redacted {len(findings)} private token(s) before emission.\n"
        # Re-verify after appending note.
        remaining = scan_privacy_violations(
            sanitized_md,
            extra_forbidden=extra_forbidden,
            include_runtime_user=include_runtime_user,
        )
        if remaining:
            raise ValueError("final public-safety verification failed after redaction")
    return sanitized_md, findings


def _cmd_audit_canary(args: argparse.Namespace) -> int:
    digests: dict[str, str] = {}
    canary_path = Path(args.canary)
    canary = _load_json_object(canary_path, "canary JSON")
    digests[canary_path.name] = _sha256_file(canary_path)

    server_log_text = None
    if args.server_log:
        p = Path(args.server_log)
        server_log_text = p.read_text(encoding="utf-8", errors="replace")
        digests[p.name] = _sha256_file(p)

    aer_data = None
    if args.aer:
        p = Path(args.aer)
        aer_data = _load_json_object(p, "AER JSON")
        digests[p.name] = _sha256_file(p)

    bench_stdout_text = None
    if args.bench_stdout:
        p = Path(args.bench_stdout)
        bench_stdout_text = p.read_text(encoding="utf-8", errors="replace")
        digests[p.name] = _sha256_file(p)

    verdict = audit_canary_data(
        canary,
        server_log_text=server_log_text,
        aer_data=aer_data,
        bench_stdout_text=bench_stdout_text,
        expected_gpus=args.expected_gpus,
        min_gpu_free_mib=args.min_gpu_free_mib,
        min_ram_gib=args.min_ram_gib,
        teardown_used_mib_limit=args.teardown_used_mib_limit,
        expected_exact_total=args.expected_exact_total,
        require_v2_hits=args.require_v2_hits,
        max_v2_fallbacks=args.max_v2_fallbacks,
        min_decode_tok_s=args.min_decode_tok_s,
        min_prompt_speedup=args.min_prompt_speedup,
        strict_aer_zero=args.strict_aer_zero,
        evidence_digests=digests,
    )
    rendered = json.dumps(verdict, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0 if verdict["passed"] else 1


def _cmd_audit_objective(args: argparse.Namespace) -> int:
    digests: dict[str, str] = {}
    prof_path = Path(args.profile)
    profile = _load_json_object(prof_path, "objective profile JSON")
    digests[prof_path.name] = _sha256_file(prof_path)

    aer_data = None
    if args.aer:
        p = Path(args.aer)
        aer_data = _load_json_object(p, "AER JSON")
        digests[p.name] = _sha256_file(p)

    verdict = audit_objective_data(
        profile,
        aer_data=aer_data,
        skip_physical=args.skip_physical,
        strict_aer_zero=args.strict_aer_zero,
        evidence_digests=digests,
    )
    rendered = json.dumps(verdict, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0 if verdict["passed"] else 1


def _cmd_render_receipt(args: argparse.Namespace) -> int:
    if not args.canary and not args.objective:
        raise ValueError("render-receipt requires --canary and/or --objective")

    canary_verdict = None
    if args.canary:
        digests: dict[str, str] = {}
        cp = Path(args.canary)
        canary = _load_json_object(cp, "canary JSON")
        digests[cp.name] = _sha256_file(cp)
        slog = None
        if args.server_log:
            sp = Path(args.server_log)
            slog = sp.read_text(encoding="utf-8", errors="replace")
            digests[sp.name] = _sha256_file(sp)
        aer = None
        if args.aer:
            ap = Path(args.aer)
            aer = _load_json_object(ap, "AER JSON")
            digests[ap.name] = _sha256_file(ap)
        btext = None
        if args.bench_stdout:
            bp = Path(args.bench_stdout)
            btext = bp.read_text(encoding="utf-8", errors="replace")
            digests[bp.name] = _sha256_file(bp)
        canary_verdict = audit_canary_data(
            canary,
            server_log_text=slog,
            aer_data=aer,
            bench_stdout_text=btext,
            require_v2_hits=args.require_v2_hits,
            strict_aer_zero=args.strict_aer_zero,
            evidence_digests=digests,
        )

    objective_verdict = None
    if args.objective:
        odigests: dict[str, str] = {}
        op = Path(args.objective)
        profile = _load_json_object(op, "objective profile JSON")
        odigests[op.name] = _sha256_file(op)
        aer = None
        if args.aer:
            ap = Path(args.aer)
            aer = _load_json_object(ap, "AER JSON")
            odigests[ap.name] = _sha256_file(ap)
        objective_verdict = audit_objective_data(
            profile,
            aer_data=aer,
            skip_physical=args.skip_physical,
            strict_aer_zero=args.strict_aer_zero,
            evidence_digests=odigests,
        )

    md, _ = render_issue21_receipt(
        canary_verdict=canary_verdict,
        objective_verdict=objective_verdict,
        title=args.title,
        revision=args.revision,
        sanitize_mode=args.sanitize_mode,
        extra_forbidden=args.extra_forbidden or (),
    )
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_can = sub.add_parser("audit-canary", help="Audit silicon canary JSON + optional logs and AER receipt")
    p_can.add_argument("--canary", required=True, help="Path to canary_result.json")
    p_can.add_argument("--server-log", default=None, help="Optional path to server.log")
    p_can.add_argument("--aer", default=None, help="Optional path to aer.json")
    p_can.add_argument("--bench-stdout", default=None, help="Optional path to bench_stdout.log")
    p_can.add_argument("--expected-gpus", type=int, default=EXPECTED_GPU_COUNT)
    p_can.add_argument("--min-gpu-free-mib", type=int, default=MIN_GPU_FREE_MIB)
    p_can.add_argument("--min-ram-gib", type=int, default=MIN_RAM_GIB)
    p_can.add_argument("--teardown-used-mib-limit", type=int, default=TEARDOWN_USED_MIB_LIMIT)
    p_can.add_argument("--expected-exact-total", type=int, default=DEFAULT_EXPECTED_EXACT_TOTAL)
    p_can.add_argument("--require-v2-hits", action="store_true")
    p_can.add_argument("--max-v2-fallbacks", type=int, default=None)
    p_can.add_argument("--min-decode-tok-s", type=float, default=None)
    p_can.add_argument("--min-prompt-speedup", type=float, default=None)
    p_can.add_argument("--strict-aer-zero", action="store_true")
    p_can.add_argument("--out", default=None, help="Optional output path for JSON verdict")
    p_can.set_defaults(func=_cmd_audit_canary)

    p_obj = sub.add_parser("audit-objective", help="Audit full candidate profile against 3-incumbent serving objective")
    p_obj.add_argument("--profile", required=True, help="Path to candidate qualification profile JSON")
    p_obj.add_argument("--aer", default=None, help="Optional path to aer.json")
    p_obj.add_argument("--skip-physical", action="store_true", help="Skip workstation physical floor checks")
    p_obj.add_argument("--strict-aer-zero", action="store_true")
    p_obj.add_argument("--out", default=None, help="Optional output path for JSON verdict")
    p_obj.set_defaults(func=_cmd_audit_objective)

    p_rec = sub.add_parser("render-receipt", help="Render strictly sanitized public-safe Issue #21 (C) Markdown receipt")
    p_rec.add_argument("--canary", default=None, help="Optional path to canary_result.json")
    p_rec.add_argument("--server-log", default=None, help="Optional path to server.log")
    p_rec.add_argument("--aer", default=None, help="Optional path to aer.json")
    p_rec.add_argument("--bench-stdout", default=None, help="Optional path to bench_stdout.log")
    p_rec.add_argument("--objective", default=None, help="Optional path to candidate qualification profile JSON")
    p_rec.add_argument("--title", default="Issue #21 silicon qualification receipt")
    p_rec.add_argument("--revision", default=None, help="Optional git revision / PR tag")
    p_rec.add_argument("--require-v2-hits", action="store_true")
    p_rec.add_argument("--skip-physical", action="store_true")
    p_rec.add_argument("--strict-aer-zero", action="store_true")
    p_rec.add_argument("--sanitize-mode", choices=("reject", "redact"), default="reject")
    p_rec.add_argument("--extra-forbidden", action="append", default=None, help="Additional forbidden token to block/redact")
    p_rec.add_argument("--out", default=None, help="Optional output path for Markdown receipt")
    p_rec.set_defaults(func=_cmd_render_receipt)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"kimi-objective-auditor error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
