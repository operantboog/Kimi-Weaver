#!/usr/bin/env python3
"""Summarize the Strata fixed-2/6 and adaptive six-prompt receipts without running them."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

ARMS = ("fixed", "adaptive")
SHARED_DIGESTS = (
    "source_sha256", "source_index_sha256", "plugin_sha256",
    "runtime_manifest_sha256", "llama_server_sha256", "validator_source_sha256",
)
UNMEASURED = "unmeasured"


def read_json(path):
    if not path.is_file():
        return {}
    with path.open() as source:
        return json.load(source)


def sha256(path):
    if path.is_file():
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()
    return None


def write_atomic(path, contents):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        output.write(contents)
    temporary.chmod(0o644)
    temporary.replace(path)


def count(value):
    return type(value) is int and value >= 0


def milliseconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def token_ids(row):
    # Read only explicit model-returned output token IDs. The frozen
    # chat helper currently stores text and output counts without IDs.
    for source in (row, row.get("raw_result") or {}):
        for key in ("raw_token_ids", "output_token_ids", "token_ids", "tokens"):
            value = source.get(key)
            if isinstance(value, list) and value and all(count(token) for token in value):
                return value
    return None


def case_metrics(row, cap):
    timing = row.get("timings", {})
    committed = timing.get("predicted_n")
    elapsed = timing.get("predicted_ms")
    proposed = timing.get("draft_n")
    accepted = timing.get("draft_n_accepted")
    validator = row.get("validator", {}).get("passed")
    return {
        "committed_tokens": committed if count(committed) and 0 < committed <= cap else None,
        "decode_ms": elapsed if milliseconds(elapsed) else None,
        "draft_proposed": proposed if count(proposed) and count(accepted) and accepted <= proposed else None,
        "draft_accepted": accepted if count(proposed) and count(accepted) and accepted <= proposed else None,
        "validator_passed": validator if isinstance(validator, bool) else None,
        "finish_reason": row.get("finish_reason"),
        "raw_token_ids_available": token_ids(row) is not None,
    }


def arm_result(root, name, frozen_ids):
    relative = Path(f"live-speed-{name}/receipt.json")
    receipt = read_json(root / relative)
    recovered_path = relative.with_name("receipt-recovered.json")
    recovered = read_json(root / recovered_path)
    if (receipt.get("status") == "interrupted" and recovered.get("status") == "complete"
            and recovered.get("original_receipt_sha256") == sha256(root / relative)
            and [arm.get("rows") for arm in receipt.get("attempts", [])] ==
                [arm.get("rows") for arm in recovered.get("attempts", [])]):
        receipt, relative = recovered, recovered_path
    attempts = receipt.get("attempts", [])
    entries = []
    if not receipt:
        entries = sorted((root / relative.parent).glob("*/receipt.json"))
        attempts = [read_json(path) for path in entries]
    complete = [attempt for attempt in attempts if attempt.get("status") == "complete"]
    attempt = complete[0] if len(complete) == 1 else attempts[-1] if attempts else {}
    rows = attempt.get("rows", [])
    ids = [row.get("id") for row in rows]
    token_cap = receipt.get("token_cap")
    metrics = {row.get("id"): case_metrics(row, token_cap if count(token_cap) else 0) for row in rows}
    panel_valid = len(ids) == len(frozen_ids) == 6 and set(ids) == set(frozen_ids)
    complete_receipt = receipt.get("status") == "complete" and len(complete) == 1
    timing_valid = all(row["committed_tokens"] is not None and row["decode_ms"] is not None
                       for row in metrics.values())
    timing_valid = complete_receipt and panel_valid and timing_valid
    draft_valid = complete_receipt and panel_valid and all(row["draft_proposed"] is not None
                                                          for row in metrics.values())
    committed = sum(row["committed_tokens"] for row in metrics.values()) if timing_valid else None
    decode_s = sum(row["decode_ms"] for row in metrics.values()) / 1000 if timing_valid else None
    proposed = sum(row["draft_proposed"] for row in metrics.values()) if draft_valid else None
    accepted = sum(row["draft_accepted"] for row in metrics.values()) if draft_valid else None
    policy = None
    if attempt.get("placement"):
        knobs = root / relative.parent / attempt["placement"] / "shm/k31_dspark_knobs"
        if knobs.is_file():
            parts = knobs.read_text().split()
            if len(parts) == 8:
                policy = {"adaptive": int(parts[3]), "think_max": int(parts[5]), "answer_max": int(parts[7])}
    return {
        "source": str(relative) if receipt else None,
        "in_progress_sources": [str(path.relative_to(root)) for path in entries] if not receipt else [],
        "status": receipt.get("status") or attempt.get("status") or "pending",
        "complete": complete_receipt,
        "case_ids_match_frozen": panel_valid if complete_receipt else None,
        "draft_mode": receipt.get("draft_mode"),
        "backend": receipt.get("backend"),
        "mode": receipt.get("mode"),
        "token_cap": token_cap,
        "context_tokens": attempt.get("context_tokens"),
        "placement": attempt.get("placement"),
        "native_dspark_policy": policy,
        "attempts": [{"placement": item.get("placement"), "status": item.get("status"),
                      "cases": len(item.get("rows", []))} for item in attempts],
        "prompt_fixture_sha256": receipt.get("prompt_fixture_sha256"),
        "recorded_digests": {
            key: receipt.get(key) or attempt.get(key) or (receipt.get("provenance") or {}).get(key)
            for key in SHARED_DIGESTS
        },
        "cases": metrics,
        "committed_tokens": committed,
        "decode_seconds": decode_s,
        "weighted_tok_s": committed / decode_s if decode_s else None,
        "draft_proposed": proposed,
        "draft_accepted": accepted,
        "acceptance_pct": 100 * accepted / proposed if proposed else None,
        "validators_passed": sum(row["validator_passed"] is True for row in metrics.values()),
        "validators_reported": sum(row["validator_passed"] is not None for row in metrics.values()),
    }, {row.get("id"): token_ids(row) for row in rows}


def same(left, right):
    return None if left is None or right is None else left == right


def collect(root, panel_path):
    panel = read_json(panel_path)
    ids = [row["id"] for row in panel["cases"]]
    if len(ids) != 6 or len(set(ids)) != 6:
        raise ValueError("The frozen prompt manifest requires six distinct case IDs.")
    panel_sha = sha256(panel_path)
    validator_sha = sha256(Path(panel["source"])) if panel.get("source") else None
    arms = {}
    output_ids = {}
    for name in ARMS:
        arms[name], output_ids[name] = arm_result(root, name, ids)
    fixed, adaptive = (arms[name] for name in ARMS)
    both_complete = fixed["complete"] and adaptive["complete"]
    metrics_available = all(arm["weighted_tok_s"] is not None for arm in arms.values())
    checks = {key: same(fixed[key], adaptive[key])
              for key in ("backend", "mode", "token_cap", "context_tokens", "placement")}
    checks["requested_speed_backend"] = (
        all((arm["mode"], arm["backend"]) == ("speed", "direct") for arm in arms.values())
        if both_complete else None
    )
    checks["requested_draft_modes"] = (
        all(arm["draft_mode"] == name for name, arm in arms.items()) if both_complete else None
    )
    checks["native_dspark_caps"] = (
        fixed["native_dspark_policy"] == {"adaptive": 0, "think_max": 2, "answer_max": 6}
        and adaptive["native_dspark_policy"] == {"adaptive": 1, "think_max": 6, "answer_max": 6}
        if both_complete else None
    )
    checks["frozen_case_ids"] = (
        all(arm["case_ids_match_frozen"] is True for arm in arms.values()) if both_complete else None
    )
    checks["frozen_prompt_digest"] = (
        all(arm["prompt_fixture_sha256"] == panel_sha for arm in arms.values()) if both_complete else None
    )
    shared_digests = {key: same(fixed["recorded_digests"][key], adaptive["recorded_digests"][key])
                      for key in SHARED_DIGESTS}
    offline = read_json(root / "offline.json")
    local_artifacts = [{"path": name, "sha256": sha256(root / name), "expected_sha256": expected}
                       for name, expected in {
                           "libk31_strata_direct.so": offline.get("plugin_sha256"),
                           "source-index.tsv": offline.get("source_index_sha256"),
                           "order08/libstrata-draft.so": None,
                       }.items()]
    required_inputs_match = (both_complete and all(value is True for value in checks.values())
                             and False not in shared_digests.values()
                             and same(validator_sha, panel.get("source_sha256")) is not False)
    if required_inputs_match and metrics_available:
        faster = adaptive["weighted_tok_s"] > fixed["weighted_tok_s"]
        status = "qualified_faster" if faster else "speed_gate_failed"
    else:
        faster = None
        terminal_incomplete = any(
            arm["source"] and arm["status"] not in ("starting", "running", "complete")
            for arm in arms.values()
        )
        status = ("comparison_invalid" if both_complete else
                  "incomplete_pair" if terminal_incomplete else "awaiting_complete_pair")

    token_parity = {case: same(output_ids["fixed"].get(case), output_ids["adaptive"].get(case))
                    for case in ids}
    all_parity = (all(token_parity.values()) if both_complete
                  and None not in token_parity.values() else None)
    preliminary_path = "interrupted-predecision/receipt.json"
    preliminary = read_json(root / preliminary_path)
    preliminary_summary = {
        "source": preliminary_path, "status": preliminary.get("status"),
        "attempts": [{"status": item.get("status"), "placement": item.get("placement"),
                      "cases": len(item.get("rows", [])), "error": item.get("error")}
                     for item in preliminary.get("attempts", [])],
    } if preliminary else None
    return {
        "order": 8, "status": status, "comparison_checks": checks, "arms": arms,
        "frozen_cases": ids, "frozen_prompt_sha256": panel_sha,
        "validator_source_sha256": validator_sha, "expected_validator_source_sha256": panel.get("source_sha256"),
        "shared_recorded_digests_match": shared_digests, "local_artifacts": local_artifacts,
        "token_parity_by_case": token_parity, "all_raw_token_ids_equal": all_parity,
        "adaptive_faster": faster, "predecision_attempt": preliminary_summary,
    }


def fmt(value, digits=3):
    if value is None:
        return UNMEASURED
    if type(value) is bool:
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def markdown(result):
    lines = [
        "# Order 8 — Strata direct drafting A/B", "",
        f"**{result['status'].replace('_', ' ').capitalize()}**", "",
        "The speed gate requires strictly higher adaptive throughput than fixed 2/6 on the matched six-case panel. "
        "Weighted throughput divides the native committed count by summed decode time. "
        "Acceptance divides accepted draft tokens by proposed draft tokens across the panel.",
        "", "| Arm | Receipt status | Cases | Context | Placement | Token cap | Committed | Decode s | tok/s | Accepted / proposed | Acceptance % | Validators passed / reported |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in result["arms"].items():
        lines.append(
            f"| {name} | {row['status']} | {len(row['cases'])}/6 | {fmt(row['context_tokens'])} | "
            f"{fmt(row['placement'])} | {fmt(row['token_cap'])} | {fmt(row['committed_tokens'])} | "
            f"{fmt(row['decode_seconds'])} | {fmt(row['weighted_tok_s'])} | "
            f"{fmt(row['draft_accepted'])} / {fmt(row['draft_proposed'])} | {fmt(row['acceptance_pct'])} | "
            f"{row['validators_passed']} / {row['validators_reported']} |"
        )
    lines.extend(["", f"**Adaptive strictly faster** {fmt(result['adaptive_faster'])}. "
                  f"**All raw output token IDs equal** {fmt(result['all_raw_token_ids_equal'])}.", "",
                  "The frozen chat helper stores generated text and counters. "
                  "The parity column requires raw token IDs from both receipts.", "",
                  "| Case | Fixed validator | Adaptive validator | Raw IDs equal |",
                  "| --- | --- | --- | --- |"])
    for case in result["frozen_cases"]:
        fixed, adaptive = (arm["cases"].get(case, {}) for arm in result["arms"].values())
        lines.append(f"| `{case}` | {fmt(fixed.get('validator_passed'))} | "
                     f"{fmt(adaptive.get('validator_passed'))} | {fmt(result['token_parity_by_case'][case])} |")
    lines.extend(["", "## Matching inputs and provenance", ""])
    for key, value in result["comparison_checks"].items():
        lines.append(f"- {key.replace('_', ' ')} matches {fmt(value)}.")
    lines.append(f"- Frozen prompt SHA-256 `{result['frozen_prompt_sha256']}`.")
    validator_match = same(result["validator_source_sha256"], result["expected_validator_source_sha256"])
    lines.append(f"- Local validator hash matches frozen manifest {fmt(validator_match)}.")
    shared = result["shared_recorded_digests_match"]
    lines.append("- Shared live artifact hashes " + ", ".join(f"{key} {fmt(value)}" for key, value in shared.items()) + ".")
    for artifact in result["local_artifacts"]:
        current = artifact["sha256"]
        if current:
            expected = artifact["expected_sha256"]
            compared = f", matching build receipt {fmt(current == expected)}" if expected else ""
            lines.append(f"- Local `{artifact['path']}` SHA-256 `{current}`{compared}.")
    for name, arm in result["arms"].items():
        if arm["source"]:
            lines.append(f"- {name} [run receipt]({arm['source']}).")
        else:
            for source in arm["in_progress_sources"]:
                lines.append(f"- {name} [attempt receipt]({source}).")
    initial = result["predecision_attempt"]
    if initial:
        cases = sum(row["cases"] for row in initial["attempts"])
        lines.extend(["", "## Interrupted preliminary run", "",
                      f"Status {initial['status']}, {cases} completed cases. "
                      f"The paired aggregates exclude this run. [Preliminary receipt]({initial['source']})"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--panel", type=Path)
    args = parser.parse_args()
    root = args.strata_dir.resolve()
    panel = args.panel or root.parents[1] / "probes/kimi/truth-prompts.json"
    result = collect(root, panel)
    write_atomic(root / "order-08-ab.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_atomic(root / "order-08-ab.md", markdown(result))


if __name__ == "__main__":
    main()
