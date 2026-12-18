#!/usr/bin/env python3
"""131,072-input + multi-turn real tool-turn gate harness for Kimi Strata serving.

Self-contained stdlib-only Python 3 harness implementing the serving-objective
clocks and fail-closed verification rules in docs/serving-objective.md:
  - Enforces >= 131,072 retained original input tokens on Turn 1 AND retention
    of original input + tool history across multi-turn tool continuations.
  - Enforces valid multi-turn tool call emission, tool execution, and final
    answer completion, with explicit finish_reason == "invalid_format" counting
    and fail-closed failure handling.
  - Keeps committed decode tok/s (post-seed committed output / summed native
    decode seconds) strictly distinct from request wall tok/s (committed output
    / summed loaded-service request wall seconds) and TTFT.
  - Supports optional RAM/swap and GPU safety telemetry capture (>= 512 MiB free
    per card, >= 19 GiB MemAvailable, 0 B swap) and zero-GPU --dry-run mode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_MIN_PROMPT_TOKENS = 131072
DEFAULT_TARGET_PROMPT_TOKENS = 131584
DEFAULT_MIN_GPU_FREE_MIB = 512
DEFAULT_MIN_RAM_GIB = 19

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_ledger_checksum",
            "description": "Look up the authoritative verification token for a synthetic ledger record and partition.",
            "parameters": {
                "type": "object",
                "properties": {
                    "record_id": {
                        "type": "string",
                        "description": "Ledger record identifier, e.g. REC-123456.",
                    },
                    "partition": {
                        "type": "string",
                        "description": "Ledger partition code, e.g. P07.",
                    },
                },
                "required": ["record_id", "partition"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_ledger_entry",
            "description": "Verify a record checksum against the synthetic audit store.",
            "parameters": {
                "type": "object",
                "properties": {
                    "record_id": {"type": "string"},
                    "checksum": {"type": "string"},
                },
                "required": ["record_id", "checksum"],
                "additionalProperties": False,
            },
        },
    },
]

_WORD_BANK = (
    "alpha", "beacon", "cipher", "delta", "epoch", "fabric", "granite", "harbor",
    "index", "journal", "kernel", "lattice", "matrix", "nexus", "oracle", "parity",
    "quartz", "router", "sector", "tensor", "uplink", "vector", "window", "xenon",
    "yield", "zenith", "anchor", "bridge", "column", "digest", "engine", "filter",
)


def deterministic_digest(tag: str, *parts: str) -> str:
    h = hashlib.sha256()
    h.update(tag.encode("utf-8"))
    for part in parts:
        h.update(b"\x1f")
        h.update(part.encode("utf-8"))
    return h.hexdigest()[:16]


def build_synthetic_task(
    seed: int,
    target_prompt_tokens: int,
    chars_per_token: float = 4.0,
) -> dict:
    """Build a deterministic synthetic long-context multi-turn tool task."""
    if seed < 0:
        raise ValueError("seed must be >= 0")
    if target_prompt_tokens < 1:
        raise ValueError("target_prompt_tokens must be >= 1")
    if not math.isfinite(chars_per_token) or chars_per_token <= 0.5:
        raise ValueError("chars_per_token must be finite and > 0.5")

    rng = random.Random(seed)
    target_record_id = f"REC-{rng.randint(100000, 999999)}"
    target_partition = f"P{rng.randint(1, 32):02d}"
    target_checksum = deterministic_digest("ledger-checksum", str(seed), target_record_id, target_partition)
    verified_token = deterministic_digest("tool-verified", str(seed), target_record_id, target_partition, target_checksum)

    header = (
        "You are auditing a synthetic distributed telemetry ledger. "
        "Locate the target record tagged AUDIT_TARGET in the archive below, call "
        "lookup_ledger_checksum(record_id, partition) using the exact values found, "
        "and after receiving the tool result report the returned verified_token in your final answer.\n"
        f"TARGET_HINT: search for record tag AUDIT_TARGET in partition {target_partition}.\n"
        "--- BEGIN SYNTHETIC ARCHIVE ---\n"
    )
    footer = (
        "--- END SYNTHETIC ARCHIVE ---\n"
        "Call lookup_ledger_checksum for the AUDIT_TARGET record now, then summarize the verified_token."
    )
    target_line = (
        f"EVENT=AUDIT_TARGET record_id={target_record_id} partition={target_partition} "
        f"checksum={target_checksum} status=PENDING_TOOL_VERIFICATION\n"
    )

    target_chars = int(math.ceil(target_prompt_tokens * chars_per_token))
    overhead = len(header) + len(footer) + len(target_line)
    body_budget = max(0, target_chars - overhead)

    # Build distinct synthetic records so BPE tokenizers do not collapse repeated text.
    lines: list[str] = []
    cur_chars = 0
    idx = 0
    inserted_target = False
    midpoint = body_budget // 2
    while cur_chars < body_budget:
        if not inserted_target and cur_chars >= midpoint:
            lines.append(target_line)
            inserted_target = True
        w1 = _WORD_BANK[(idx * 7 + rng.randrange(len(_WORD_BANK))) % len(_WORD_BANK)]
        w2 = _WORD_BANK[(idx * 13 + rng.randrange(len(_WORD_BANK))) % len(_WORD_BANK)]
        w3 = _WORD_BANK[(idx * 19 + rng.randrange(len(_WORD_BANK))) % len(_WORD_BANK)]
        part = f"P{(idx % 32) + 1:02d}"
        rec_num = 200000 + ((seed * 31 + idx * 17) % 700000)
        sig = f"{(rng.getrandbits(48)):012x}"
        line = f"ROW {idx:06d} REC-{rec_num} {part} {w1}_{w2}_{w3} sig={sig} delta={(idx * 29) % 997}\n"
        lines.append(line)
        cur_chars += len(line)
        idx += 1
    if not inserted_target:
        lines.append(target_line)

    user_prompt = header + "".join(lines) + footer
    return {
        "seed": seed,
        "target_prompt_tokens": target_prompt_tokens,
        "chars_per_token": chars_per_token,
        "prompt_chars": len(user_prompt),
        "prompt_sha256": hashlib.sha256(user_prompt.encode("utf-8")).hexdigest(),
        "target_record_id": target_record_id,
        "target_partition": target_partition,
        "target_checksum": target_checksum,
        "verified_token": verified_token,
        "system_prompt": (
            "You are a precise systems assistant. Use the provided tools when asked to "
            "verify ledger records and preserve exact identifiers."
        ),
        "user_prompt": user_prompt,
    }


def execute_tool_call(name: str, arguments_raw: str, task: dict) -> tuple[bool, str | None, str | None]:
    """Deterministically execute a tool call; fail closed on schema or JSON errors."""
    if not isinstance(arguments_raw, str):
        return False, "tool call arguments must be a JSON string", None
    try:
        args = json.loads(arguments_raw)
    except json.JSONDecodeError as exc:
        return False, f"malformed tool call JSON arguments: {exc}", None
    if not isinstance(args, dict):
        return False, "tool call arguments JSON must decode to an object", None

    if name == "lookup_ledger_checksum":
        record_id = args.get("record_id")
        partition = args.get("partition")
        if not isinstance(record_id, str) or not record_id.strip():
            return False, "lookup_ledger_checksum missing non-empty string record_id", None
        if not isinstance(partition, str) or not partition.strip():
            return False, "lookup_ledger_checksum missing non-empty string partition", None
        matched = (record_id == task["target_record_id"] and partition == task["target_partition"])
        token = (
            task["verified_token"]
            if matched
            else deterministic_digest("tool-other", str(task["seed"]), record_id, partition)
        )
        payload = {
            "ok": True,
            "record_id": record_id,
            "partition": partition,
            "matched_target": matched,
            "checksum": task["target_checksum"] if matched else deterministic_digest("other-cs", record_id, partition),
            "verified_token": token,
        }
        return True, None, json.dumps(payload, sort_keys=True)

    if name == "verify_ledger_entry":
        record_id = args.get("record_id")
        checksum = args.get("checksum")
        if not isinstance(record_id, str) or not record_id.strip():
            return False, "verify_ledger_entry missing non-empty string record_id", None
        if not isinstance(checksum, str) or not checksum.strip():
            return False, "verify_ledger_entry missing non-empty string checksum", None
        matched = (record_id == task["target_record_id"] and checksum == task["target_checksum"])
        payload = {
            "ok": True,
            "record_id": record_id,
            "checksum_valid": matched,
            "verified_token": task["verified_token"] if matched else "MISMATCH",
        }
        return True, None, json.dumps(payload, sort_keys=True)

    return False, f"unknown tool name: {name!r}", None


def _http_post_json(url: str, payload: dict, timeout_s: float, api_key: str | None = None) -> urllib.response.addinfourl:
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    return urllib.request.urlopen(req, timeout=timeout_s)


def tokenize_count(base_url: str, text: str, timeout_s: float, api_key: str | None = None) -> int:
    url = base_url.rstrip("/") + "/tokenize"
    with _http_post_json(url, {"content": text, "add_special": True}, timeout_s, api_key=api_key) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/tokenize returned HTTP {resp.status}")
        data = json.loads(resp.read().decode("utf-8"))
    tokens = data.get("tokens")
    if not isinstance(tokens, list):
        raise RuntimeError("/tokenize response missing tokens list")
    return len(tokens)


def calibrate_task_prompt(
    base_url: str,
    seed: int,
    target_prompt_tokens: int,
    timeout_s: float,
    api_key: str | None = None,
) -> tuple[dict, int]:
    """Calibrate synthetic prompt chars_per_token against /tokenize so prompt >= target_prompt_tokens."""
    chars_per_token = 4.0
    last_task = None
    last_count = 0
    for _ in range(4):
        task = build_synthetic_task(seed=seed, target_prompt_tokens=target_prompt_tokens, chars_per_token=chars_per_token)
        count = tokenize_count(base_url, task["user_prompt"], timeout_s=timeout_s, api_key=api_key)
        last_task, last_count = task, count
        if count >= target_prompt_tokens and count <= int(target_prompt_tokens * 1.08):
            return task, count
        if count <= 0:
            raise RuntimeError("/tokenize returned 0 tokens")
        actual_cpt = task["prompt_chars"] / float(count)
        # Add 2% headroom so chat-template formatting never drops below target.
        chars_per_token = actual_cpt * 1.02
    if last_task is None or last_count < target_prompt_tokens:
        raise RuntimeError(
            f"failed to calibrate prompt to >= {target_prompt_tokens} tokens (got {last_count})"
        )
    return last_task, last_count


def _as_nonneg_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _as_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _extract_turn_metrics(
    usage: dict | None,
    timings: dict | None,
    wall_s: float,
    ttft_s: float | None,
) -> dict:
    prompt_tokens = _as_nonneg_int(usage.get("prompt_tokens")) if isinstance(usage, dict) else None
    completion_tokens = _as_nonneg_int(usage.get("completion_tokens")) if isinstance(usage, dict) else None

    predicted_n = _as_nonneg_int(timings.get("predicted_n")) if isinstance(timings, dict) else None
    predicted_ms = _as_finite_float(timings.get("predicted_ms")) if isinstance(timings, dict) else None
    prompt_n = _as_nonneg_int(timings.get("prompt_n")) if isinstance(timings, dict) else None
    prompt_ms = _as_finite_float(timings.get("prompt_ms")) if isinstance(timings, dict) else None
    cache_n = _as_nonneg_int(timings.get("cache_n")) if isinstance(timings, dict) else None

    if prompt_tokens is None and prompt_n is not None:
        prompt_tokens = prompt_n + (cache_n or 0)

    # Committed output delivered after the seed (never includes prompt tokens).
    if predicted_n is not None and predicted_n > 0:
        committed_output_tokens = predicted_n
        committed_source = "timings.predicted_n"
    elif completion_tokens is not None:
        committed_output_tokens = completion_tokens
        committed_source = "usage.completion_tokens"
    elif predicted_n is not None:
        committed_output_tokens = predicted_n
        committed_source = "timings.predicted_n"
    else:
        committed_output_tokens = None
        committed_source = "missing"

    native_decode_s = (predicted_ms / 1000.0) if (predicted_ms is not None and predicted_ms > 0.0) else None
    prompt_eval_s = (prompt_ms / 1000.0) if (prompt_ms is not None and prompt_ms >= 0.0) else None

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "committed_output_tokens": committed_output_tokens,
        "committed_source": committed_source,
        "native_decode_seconds": native_decode_s,
        "prompt_eval_seconds": prompt_eval_s,
        "request_wall_seconds": wall_s,
        "ttft_seconds": ttft_s,
        "cache_n": cache_n,
        "timings_raw": timings if isinstance(timings, dict) else None,
    }


def call_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict],
    tools: list[dict],
    max_tokens: int,
    temperature: float,
    seed: int,
    stream: bool,
    timeout_s: float,
    api_key: str | None = None,
) -> dict:
    """Issue one OpenAI-compatible chat completion turn and collect exact clocks."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    t0 = time.monotonic()
    ttft_s: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict] = {}
    finish_reason: str | None = None
    usage: dict | None = None
    timings: dict | None = None

    with _http_post_json(url, payload, timeout_s=timeout_s, api_key=api_key) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} from {url}")
        if not stream:
            raw = resp.read().decode("utf-8")
            wall_s = time.monotonic() - t0
            data = json.loads(raw)
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise RuntimeError("chat completion response missing non-empty choices")
            c0 = choices[0]
            if not isinstance(c0, dict):
                raise RuntimeError("invalid choice entry")
            finish_reason = c0.get("finish_reason")
            msg = c0.get("message") or {}
            if not isinstance(msg, dict):
                raise RuntimeError("invalid message entry")
            if isinstance(msg.get("content"), str):
                content_parts.append(msg["content"])
            if isinstance(msg.get("reasoning_content"), str):
                reasoning_parts.append(msg["reasoning_content"])
            if isinstance(msg.get("tool_calls"), list):
                for idx, tc in enumerate(msg["tool_calls"]):
                    if isinstance(tc, dict):
                        tool_calls_by_idx[idx] = tc
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else None
            timings = data.get("timings") if isinstance(data.get("timings"), dict) else None
        else:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                chunk = json.loads(data_str)
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
                choices = chunk.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                c0 = choices[0]
                if not isinstance(c0, dict):
                    continue
                if c0.get("finish_reason") is not None:
                    finish_reason = c0.get("finish_reason")
                delta = c0.get("delta")
                if not isinstance(delta, dict):
                    continue
                emitted_token = False
                dc = delta.get("content")
                if isinstance(dc, str) and dc:
                    content_parts.append(dc)
                    emitted_token = True
                dr = delta.get("reasoning_content")
                if isinstance(dr, str) and dr:
                    reasoning_parts.append(dr)
                    emitted_token = True
                dtcs = delta.get("tool_calls")
                if isinstance(dtcs, list) and dtcs:
                    emitted_token = True
                    for item in dtcs:
                        if not isinstance(item, dict):
                            continue
                        idx = item.get("index", 0)
                        if not isinstance(idx, int) or idx < 0:
                            idx = len(tool_calls_by_idx)
                        slot = tool_calls_by_idx.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if isinstance(item.get("id"), str) and item["id"]:
                            slot["id"] = item["id"]
                        if isinstance(item.get("type"), str) and item["type"]:
                            slot["type"] = item["type"]
                        fn = item.get("function")
                        if isinstance(fn, dict):
                            if isinstance(fn.get("name"), str):
                                slot["function"]["name"] += fn["name"]
                            if isinstance(fn.get("arguments"), str):
                                slot["function"]["arguments"] += fn["arguments"]
                if emitted_token and ttft_s is None:
                    ttft_s = time.monotonic() - t0
            wall_s = time.monotonic() - t0

    tool_calls = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx.keys())]
    metrics = _extract_turn_metrics(usage=usage, timings=timings, wall_s=wall_s, ttft_s=ttft_s)
    return {
        "finish_reason": finish_reason,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "metrics": metrics,
    }


def capture_ram_swap_telemetry() -> dict:
    """Read host MemAvailable and swap counters without touching any GPU."""
    mem_avail_bytes = None
    swap_total_bytes = None
    swap_free_bytes = None
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            mem_avail_bytes = int(line.split()[1]) * 1024
        elif line.startswith("SwapTotal:"):
            swap_total_bytes = int(line.split()[1]) * 1024
        elif line.startswith("SwapFree:"):
            swap_free_bytes = int(line.split()[1]) * 1024
    if mem_avail_bytes is None:
        raise RuntimeError("MemAvailable missing from /proc/meminfo")
    swap_used_bytes = 0
    if swap_total_bytes is not None and swap_free_bytes is not None:
        swap_used_bytes = max(0, swap_total_bytes - swap_free_bytes)

    cgroup_swap_bytes = None
    try:
        cg_line = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()[0]
        rel = cg_line.split(":", 2)[2].lstrip("/")
        swap_file = Path("/sys/fs/cgroup") / rel / "memory.swap.current"
        if swap_file.is_file():
            cgroup_swap_bytes = int(swap_file.read_text(encoding="utf-8").strip())
    except OSError:
        cgroup_swap_bytes = None

    return {
        "mem_available_bytes": mem_avail_bytes,
        "swap_used_bytes": swap_used_bytes,
        "cgroup_swap_bytes": cgroup_swap_bytes,
    }


def capture_gpu_telemetry() -> list[dict]:
    """Query per-card GPU free/used memory via nvidia-smi (opt-in only)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise RuntimeError("refusing GPU telemetry while CUDA_VISIBLE_DEVICES is empty")
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,pci.bus_id,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed (rc={proc.returncode}): {proc.stderr.strip()}")
    cards = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            raise RuntimeError(f"unexpected nvidia-smi line: {line!r}")
        cards.append({
            "index": int(parts[0]),
            "pci_bus_id": parts[1],
            "memory_used_mib": int(parts[2]),
            "memory_free_mib": int(parts[3]),
            "memory_total_mib": int(parts[4]),
        })
    if not cards:
        raise RuntimeError("nvidia-smi returned zero GPUs")
    return cards


def evaluate_safety_telemetry(
    ram_snap: dict | None,
    gpu_snap: list[dict] | None,
    min_ram_gib: int,
    min_gpu_free_mib: int,
    label: str,
) -> list[str]:
    violations: list[str] = []
    if ram_snap is not None:
        floor_bytes = min_ram_gib << 30
        if ram_snap["mem_available_bytes"] < floor_bytes:
            violations.append(
                f"{label}: MemAvailable {ram_snap['mem_available_bytes']} B < {min_ram_gib} GiB floor ({floor_bytes} B)"
            )
        if ram_snap["swap_used_bytes"] != 0:
            violations.append(f"{label}: host swap_used_bytes={ram_snap['swap_used_bytes']} != 0")
        if ram_snap["cgroup_swap_bytes"] is not None and ram_snap["cgroup_swap_bytes"] != 0:
            violations.append(f"{label}: cgroup_swap_bytes={ram_snap['cgroup_swap_bytes']} != 0")
    if gpu_snap is not None:
        for card in gpu_snap:
            if card["memory_free_mib"] < min_gpu_free_mib:
                violations.append(
                    f"{label}: GPU {card['index']} ({card['pci_bus_id']}) free {card['memory_free_mib']} MiB "
                    f"< {min_gpu_free_mib} MiB floor"
                )
    return violations


def run_gate(args: argparse.Namespace) -> tuple[int, dict]:
    """Execute the 131K multi-turn tool gate and return (exit_code, receipt_dict)."""
    receipt: dict = {
        "schema_version": 1,
        "mode": "dry_run" if args.dry_run else "live",
        "model": args.model,
        "state": args.state,
        "boot_seconds": args.boot_seconds,
        "min_prompt_tokens": args.min_prompt_tokens,
        "target_prompt_tokens": args.target_prompt_tokens,
        "max_tool_turns": args.max_tool_turns,
        "stream": args.stream,
        "seed": args.seed,
        "status": "running",
        "failures": [],
        "safety_violations": [],
        "invalid_format_count": 0,
        "tool_calls_executed": 0,
        "turns": [],
    }

    telemetry_before_ram = capture_ram_swap_telemetry() if args.telemetry_ram else None
    telemetry_before_gpu = capture_gpu_telemetry() if args.telemetry_gpu else None
    if telemetry_before_ram is not None or telemetry_before_gpu is not None:
        receipt["telemetry_before"] = {
            "ram": telemetry_before_ram,
            "gpu": telemetry_before_gpu,
        }
        receipt["safety_violations"].extend(
            evaluate_safety_telemetry(
                telemetry_before_ram,
                telemetry_before_gpu,
                min_ram_gib=args.min_ram_gib,
                min_gpu_free_mib=args.min_gpu_free_mib,
                label="before",
            )
        )

    if args.dry_run:
        task = build_synthetic_task(
            seed=args.seed,
            target_prompt_tokens=args.target_prompt_tokens,
            chars_per_token=args.chars_per_token,
        )
        receipt["task"] = {
            "prompt_chars": task["prompt_chars"],
            "prompt_sha256": task["prompt_sha256"],
            "target_record_id": task["target_record_id"],
            "target_partition": task["target_partition"],
            "verified_token": task["verified_token"],
            "tools": [t["function"]["name"] for t in TOOL_SCHEMAS],
        }
        receipt["safety_ok"] = len(receipt["safety_violations"]) == 0
        receipt["status"] = "dry_run_ok" if receipt["safety_ok"] else "failed"
        return (0 if receipt["safety_ok"] else 2), receipt

    if receipt["safety_violations"]:
        receipt["safety_ok"] = False
        receipt["failures"].append("pre_run_safety_violation")
        receipt["status"] = "failed"
        return 2, receipt

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.calibrate_tokenize:
        task, tok_count = calibrate_task_prompt(
            base_url=args.base_url,
            seed=args.seed,
            target_prompt_tokens=args.target_prompt_tokens,
            timeout_s=args.timeout,
            api_key=api_key,
        )
        receipt["calibrated_tokenize_count"] = tok_count
    else:
        task = build_synthetic_task(
            seed=args.seed,
            target_prompt_tokens=args.target_prompt_tokens,
            chars_per_token=args.chars_per_token,
        )

    receipt["task"] = {
        "prompt_chars": task["prompt_chars"],
        "prompt_sha256": task["prompt_sha256"],
        "target_record_id": task["target_record_id"],
        "target_partition": task["target_partition"],
        "tools": [t["function"]["name"] for t in TOOL_SCHEMAS],
    }

    messages: list[dict] = [
        {"role": "system", "content": task["system_prompt"]},
        {"role": "user", "content": task["user_prompt"]},
    ]

    whole_start = time.monotonic()
    turn1_prompt_tokens: int | None = None
    prev_prompt_tokens: int | None = None
    final_answer_text = ""
    executed_tokens: list[str] = []
    completed_final_answer = False

    max_requests = args.max_tool_turns + 1
    for turn_idx in range(1, max_requests + 1):
        try:
            turn_res = call_chat_completion(
                base_url=args.base_url,
                model=args.model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed + turn_idx - 1,
                stream=args.stream,
                timeout_s=args.timeout,
                api_key=api_key,
            )
        except (urllib.error.URLError, TimeoutError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
            receipt["failures"].append(f"turn_{turn_idx}_request_error: {exc}")
            break

        metrics = turn_res["metrics"]
        finish_reason = turn_res["finish_reason"]
        turn_record = {
            "turn": turn_idx,
            "finish_reason": finish_reason,
            "prompt_tokens": metrics["prompt_tokens"],
            "completion_tokens": metrics["completion_tokens"],
            "committed_output_tokens": metrics["committed_output_tokens"],
            "committed_source": metrics["committed_source"],
            "native_decode_seconds": metrics["native_decode_seconds"],
            "prompt_eval_seconds": metrics["prompt_eval_seconds"],
            "request_wall_seconds": metrics["request_wall_seconds"],
            "ttft_seconds": metrics["ttft_seconds"],
            "cache_n": metrics["cache_n"],
            "reasoning_chars": len(turn_res["reasoning_content"]),
            "content_chars": len(turn_res["content"]),
            "tool_calls_emitted": len(turn_res["tool_calls"]),
        }
        receipt["turns"].append(turn_record)

        # Gate A: strict >= min_prompt_tokens (131,072) original retention + multi-turn history retention.
        pt = metrics["prompt_tokens"]
        if pt is None:
            receipt["failures"].append(f"turn_{turn_idx}_missing_prompt_tokens")
            break
        if pt < args.min_prompt_tokens:
            receipt["failures"].append(
                f"turn_{turn_idx}_prompt_tokens_below_minimum: {pt} < {args.min_prompt_tokens}"
            )
            break
        if turn_idx == 1:
            turn1_prompt_tokens = pt
        else:
            if prev_prompt_tokens is not None and pt <= prev_prompt_tokens:
                receipt["failures"].append(
                    f"turn_{turn_idx}_tool_history_not_retained: prompt_tokens={pt} <= prev={prev_prompt_tokens}"
                )
                break
        prev_prompt_tokens = pt

        # Gate B: explicit invalid_format detection (fail closed!).
        if finish_reason == "invalid_format":
            receipt["invalid_format_count"] += 1
            receipt["failures"].append(f"turn_{turn_idx}_invalid_format")
            break

        if metrics["committed_output_tokens"] is None or metrics["committed_output_tokens"] <= 0:
            receipt["failures"].append(f"turn_{turn_idx}_missing_committed_output_tokens")
            break

        tool_calls = turn_res["tool_calls"]
        if finish_reason == "tool_calls" or tool_calls:
            if finish_reason != "tool_calls":
                receipt["failures"].append(
                    f"turn_{turn_idx}_tool_calls_with_unexpected_finish_reason: {finish_reason!r}"
                )
                break
            if not tool_calls:
                receipt["failures"].append(f"turn_{turn_idx}_empty_tool_calls")
                break
            if turn_idx > args.max_tool_turns:
                receipt["failures"].append(f"max_tool_turns_exceeded: {args.max_tool_turns}")
                break

            assistant_msg: dict = {
                "role": "assistant",
                "content": turn_res["content"] if turn_res["content"] else None,
                "tool_calls": tool_calls,
            }
            if turn_res["reasoning_content"]:
                assistant_msg["reasoning_content"] = turn_res["reasoning_content"]
            messages.append(assistant_msg)

            tool_error = False
            for tc_i, tc in enumerate(tool_calls):
                tc_id = tc.get("id")
                fn = tc.get("function")
                if not isinstance(tc_id, str) or not tc_id.strip():
                    receipt["failures"].append(f"turn_{turn_idx}_tool_{tc_i}_missing_id")
                    tool_error = True
                    break
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    receipt["failures"].append(f"turn_{turn_idx}_tool_{tc_i}_missing_function_name")
                    tool_error = True
                    break
                ok, err, result_str = execute_tool_call(fn["name"], fn.get("arguments", ""), task)
                if not ok or result_str is None:
                    receipt["failures"].append(f"turn_{turn_idx}_tool_{tc_i}_invalid: {err}")
                    tool_error = True
                    break
                parsed_res = json.loads(result_str)
                if isinstance(parsed_res.get("verified_token"), str):
                    executed_tokens.append(parsed_res["verified_token"])
                receipt["tool_calls_executed"] += 1
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn["name"],
                    "content": result_str,
                })
            if tool_error:
                break
            continue

        # No tool call emitted on this turn.
        if turn_idx == 1:
            receipt["failures"].append(
                f"turn_1_expected_tool_calls_got_finish_reason: {finish_reason!r}"
            )
            break
        if finish_reason != "stop":
            receipt["failures"].append(
                f"turn_{turn_idx}_unexpected_final_finish_reason: {finish_reason!r}"
            )
            break
        if not turn_res["content"].strip():
            receipt["failures"].append(f"turn_{turn_idx}_empty_final_answer")
            break
        final_answer_text = turn_res["content"]
        if args.require_answer_token:
            if not any(tok in final_answer_text for tok in executed_tokens):
                receipt["failures"].append("final_answer_missing_tool_verified_token")
                break
        completed_final_answer = True
        break
    else:
        receipt["failures"].append(f"max_tool_turns_exceeded: {args.max_tool_turns}")

    whole_task_wall_s = time.monotonic() - whole_start

    # Gate C: Aggregate distinct clocks per docs/serving-objective.md.
    turns = receipt["turns"]
    total_committed = sum(
        t["committed_output_tokens"] for t in turns if isinstance(t["committed_output_tokens"], int)
    )
    total_request_wall_s = sum(t["request_wall_seconds"] for t in turns)
    all_have_native_decode = bool(turns) and all(
        t["native_decode_seconds"] is not None and t["native_decode_seconds"] > 0.0 for t in turns
    )
    total_native_decode_s = (
        sum(t["native_decode_seconds"] for t in turns) if all_have_native_decode else None
    )
    committed_decode_tok_s = (
        (total_committed / total_native_decode_s)
        if (total_native_decode_s is not None and total_native_decode_s > 0.0)
        else None
    )
    request_wall_tok_s = (
        (total_committed / total_request_wall_s) if total_request_wall_s > 0.0 else None
    )

    receipt["clocks"] = {
        "total_committed_output_tokens": total_committed,
        "total_native_decode_seconds": total_native_decode_s,
        "committed_decode_tok_s": committed_decode_tok_s,
        "total_request_wall_seconds": total_request_wall_s,
        "request_wall_tok_s": request_wall_tok_s,
        "whole_task_wall_seconds": whole_task_wall_s,
        "first_turn_ttft_seconds": turns[0]["ttft_seconds"] if turns else None,
        "prompt_tokens_turn1": turn1_prompt_tokens,
        "prompt_tokens_max": max((t["prompt_tokens"] for t in turns if t["prompt_tokens"] is not None), default=None),
        "turns_completed": len(turns),
        "completed_final_answer": completed_final_answer,
        "final_answer_chars": len(final_answer_text),
    }

    # Gate D: Post-run optional safety telemetry.
    telemetry_after_ram = capture_ram_swap_telemetry() if args.telemetry_ram else None
    telemetry_after_gpu = capture_gpu_telemetry() if args.telemetry_gpu else None
    if telemetry_after_ram is not None or telemetry_after_gpu is not None:
        receipt["telemetry_after"] = {
            "ram": telemetry_after_ram,
            "gpu": telemetry_after_gpu,
        }
        receipt["safety_violations"].extend(
            evaluate_safety_telemetry(
                telemetry_after_ram,
                telemetry_after_gpu,
                min_ram_gib=args.min_ram_gib,
                min_gpu_free_mib=args.min_gpu_free_mib,
                label="after",
            )
        )

    receipt["safety_ok"] = len(receipt["safety_violations"]) == 0
    if not receipt["safety_ok"]:
        receipt["failures"].append("post_run_safety_violation")

    passed = (
        completed_final_answer
        and receipt["tool_calls_executed"] >= 1
        and receipt["invalid_format_count"] == 0
        and len(receipt["failures"]) == 0
        and receipt["safety_ok"]
    )
    receipt["status"] = "pass" if passed else "fail"
    return (0 if passed else 1), receipt


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible llama-server base URL")
    parser.add_argument("--model", type=str, default="kimi-k31", help="Model name sent to /v1/chat/completions")
    parser.add_argument("--api-key-env", type=str, default=None, help="Optional env var name holding Bearer token")
    parser.add_argument("--min-prompt-tokens", type=int, default=DEFAULT_MIN_PROMPT_TOKENS)
    parser.add_argument("--target-prompt-tokens", type=int, default=DEFAULT_TARGET_PROMPT_TOKENS)
    parser.add_argument("--chars-per-token", type=float, default=4.0)
    parser.add_argument("--calibrate-tokenize", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-tool-turns", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--stream", dest="stream", action="store_true", default=True)
    parser.add_argument("--no-stream", dest="stream", action="store_false")
    parser.add_argument("--require-answer-token", action="store_true")
    parser.add_argument("--state", choices=("unknown", "cold", "warm"), default="unknown")
    parser.add_argument("--boot-seconds", type=float, default=None)
    parser.add_argument("--telemetry-ram", action="store_true")
    parser.add_argument("--telemetry-gpu", action="store_true")
    parser.add_argument("--min-ram-gib", type=int, default=DEFAULT_MIN_RAM_GIB)
    parser.add_argument("--min-gpu-free-mib", type=int, default=DEFAULT_MIN_GPU_FREE_MIB)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.dry_run:
        if not args.base_url:
            parser.error("--base-url is required unless --dry-run is set")
        parsed = urllib.parse.urlparse(args.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            parser.error("--base-url must be a valid http:// or https:// URL")
    if args.min_prompt_tokens < DEFAULT_MIN_PROMPT_TOKENS:
        parser.error(f"--min-prompt-tokens must be >= {DEFAULT_MIN_PROMPT_TOKENS} for the 128K gate")
    if args.target_prompt_tokens < args.min_prompt_tokens:
        parser.error("--target-prompt-tokens must be >= --min-prompt-tokens")
    if not math.isfinite(args.chars_per_token) or args.chars_per_token <= 0.5:
        parser.error("--chars-per-token must be finite and > 0.5")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if args.max_tool_turns < 1 or args.max_tool_turns > 16:
        parser.error("--max-tool-turns must be in [1, 16]")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        parser.error("--temperature must be finite and >= 0")
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        parser.error("--timeout must be finite and > 0")
    if args.boot_seconds is not None and (not math.isfinite(args.boot_seconds) or args.boot_seconds < 0.0):
        parser.error("--boot-seconds must be finite and >= 0")
    if args.min_ram_gib < 1:
        parser.error("--min-ram-gib must be >= 1")
    if args.min_gpu_free_mib < 1:
        parser.error("--min-gpu-free-mib must be >= 1")
    if args.out is not None and args.out.exists() and not args.overwrite:
        parser.error(f"refusing to overwrite existing receipt: {args.out} (pass --overwrite)")


def write_receipt_atomic(path: Path, receipt: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    code, receipt = run_gate(args)
    if args.out is not None:
        write_receipt_atomic(args.out, receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
