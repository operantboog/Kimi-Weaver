"""Host-only unit tests for kimi-128k-tool-gate.py (zero GPU, ephemeral localhost mock)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/kimi-128k-tool-gate.py"


def load_gate_module():
    spec = importlib.util.spec_from_file_location("kimi_128k_tool_gate", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GATE = load_gate_module()


class MockLlamaServer:
    """Thread-safe ephemeral localhost mock for OpenAI /v1/chat/completions and /tokenize."""

    def __init__(self, scenario: str = "valid_stream"):
        self.scenario = scenario
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent._lock:
                    req_idx = len(parent.requests)
                    parent.requests.append({"path": self.path, "body": body})

                if self.path == "/tokenize":
                    text = body.get("content", "")
                    # Deterministic mock: 1 token per 4 chars.
                    n_tok = max(1, len(text) // 4)
                    resp = json.dumps({"tokens": list(range(n_tok))}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return

                messages = body.get("messages", [])
                stream = bool(body.get("stream", False))
                chat_turns = [r for r in parent.requests if r["path"] == "/v1/chat/completions"]
                turn_no = len(chat_turns)

                # Extract target record and partition from user prompt for realistic tool args.
                user_text = next((m["content"] for m in messages if m.get("role") == "user"), "")
                record_id, partition = "REC-000000", "P01"
                for line in user_text.splitlines():
                    if line.startswith("EVENT=AUDIT_TARGET "):
                        for tok in line.split():
                            if tok.startswith("record_id="):
                                record_id = tok.split("=", 1)[1]
                            elif tok.startswith("partition="):
                                partition = tok.split("=", 1)[1]
                        break

                tool_verified = ""
                for m in messages:
                    if m.get("role") == "tool":
                        try:
                            tool_verified = json.loads(m["content"]).get("verified_token", "")
                        except json.JSONDecodeError:
                            pass

                if parent.scenario == "short_prompt":
                    self._send_json({
                        "id": "cmpl-short",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup_ledger_checksum",
                                        "arguments": json.dumps({"record_id": record_id, "partition": partition}),
                                    },
                                }],
                            },
                        }],
                        "usage": {"prompt_tokens": 131071, "completion_tokens": 40, "total_tokens": 131111},
                        "timings": {"predicted_n": 40, "predicted_ms": 2000.0, "prompt_n": 131071, "prompt_ms": 5000.0},
                    }, stream=stream)
                    return

                if parent.scenario == "invalid_format_turn1":
                    self._send_json({
                        "id": "cmpl-inv1",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "invalid_format",
                            "message": {"role": "assistant", "content": "<bad tool call"},
                        }],
                        "usage": {"prompt_tokens": 131200, "completion_tokens": 18, "total_tokens": 131218},
                        "timings": {"predicted_n": 18, "predicted_ms": 900.0},
                    }, stream=stream)
                    return

                if parent.scenario == "invalid_format_turn2" and turn_no == 2:
                    self._send_json({
                        "id": "cmpl-inv2",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "invalid_format",
                            "message": {"role": "assistant", "content": "<broken"},
                        }],
                        "usage": {"prompt_tokens": 131340, "completion_tokens": 22, "total_tokens": 131362},
                        "timings": {"predicted_n": 22, "predicted_ms": 1100.0},
                    }, stream=stream)
                    return

                if parent.scenario == "truncated_turn2" and turn_no == 2:
                    # Returns prompt_tokens == turn1 (not > turn1): fails tool history retention!
                    self._send_json({
                        "id": "cmpl-trunc",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": f"Verified {tool_verified}"},
                        }],
                        "usage": {"prompt_tokens": 131200, "completion_tokens": 30, "total_tokens": 131230},
                        "timings": {"predicted_n": 30, "predicted_ms": 1500.0},
                    }, stream=stream)
                    return

                if parent.scenario == "bad_tool_json" and turn_no == 1:
                    self._send_json({
                        "id": "cmpl-badjson",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "lookup_ledger_checksum", "arguments": "{not valid json"},
                                }],
                            },
                        }],
                        "usage": {"prompt_tokens": 131200, "completion_tokens": 32, "total_tokens": 131232},
                        "timings": {"predicted_n": 32, "predicted_ms": 1600.0},
                    }, stream=stream)
                    return

                if turn_no == 1:
                    args_str = json.dumps({"record_id": record_id, "partition": partition})
                    if stream:
                        time.sleep(0.03)
                        chunks = [
                            {
                                "id": "cmpl-t1",
                                "choices": [{"index": 0, "delta": {"reasoning_content": "Locating target record. "}, "finish_reason": None}],
                            },
                            {
                                "id": "cmpl-t1",
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 0,
                                            "id": "call_ledger_1",
                                            "type": "function",
                                            "function": {"name": "lookup_ledger_checksum", "arguments": args_str[:12]},
                                        }]
                                    },
                                    "finish_reason": None,
                                }],
                            },
                            {
                                "id": "cmpl-t1",
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": 0,
                                            "function": {"arguments": args_str[12:]},
                                        }]
                                    },
                                    "finish_reason": "tool_calls",
                                }],
                            },
                        ]
                        final_meta = {
                            "id": "cmpl-t1",
                            "choices": [],
                            "usage": {"prompt_tokens": 131200, "completion_tokens": 80, "total_tokens": 131280},
                        }
                        if parent.scenario != "no_timings":
                            final_meta["timings"] = {
                                "predicted_n": 80,
                                "predicted_ms": 4000.0,
                                "prompt_n": 131200,
                                "prompt_ms": 12000.0,
                                "cache_n": 0,
                            }
                        chunks.append(final_meta)
                        self._send_sse(chunks)
                    else:
                        time.sleep(0.03)
                        resp = {
                            "id": "cmpl-t1",
                            "choices": [{
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "Locating target record.",
                                    "content": None,
                                    "tool_calls": [{
                                        "id": "call_ledger_1",
                                        "type": "function",
                                        "function": {"name": "lookup_ledger_checksum", "arguments": args_str},
                                    }],
                                },
                            }],
                            "usage": {"prompt_tokens": 131200, "completion_tokens": 80, "total_tokens": 131280},
                        }
                        if parent.scenario != "no_timings":
                            resp["timings"] = {
                                "predicted_n": 80,
                                "predicted_ms": 4000.0,
                                "prompt_n": 131200,
                                "prompt_ms": 12000.0,
                                "cache_n": 0,
                            }
                        self._send_json(resp, stream=False)
                    return

                # Turn 2: final answer
                answer = f"Audit complete for {record_id}. Verified token: {tool_verified}"
                if stream:
                    time.sleep(0.03)
                    chunks = [
                        {
                            "id": "cmpl-t2",
                            "choices": [{"index": 0, "delta": {"reasoning_content": "Summarizing tool output. "}, "finish_reason": None}],
                        },
                        {
                            "id": "cmpl-t2",
                            "choices": [{"index": 0, "delta": {"content": answer[:20]}, "finish_reason": None}],
                        },
                        {
                            "id": "cmpl-t2",
                            "choices": [{"index": 0, "delta": {"content": answer[20:]}, "finish_reason": "stop"}],
                        },
                    ]
                    final_meta = {
                        "id": "cmpl-t2",
                        "choices": [],
                        "usage": {"prompt_tokens": 131340, "completion_tokens": 120, "total_tokens": 131460},
                    }
                    if parent.scenario != "no_timings":
                        final_meta["timings"] = {
                            "predicted_n": 120,
                            "predicted_ms": 6000.0,
                            "prompt_n": 140,
                            "prompt_ms": 450.0,
                            "cache_n": 131200,
                        }
                    chunks.append(final_meta)
                    self._send_sse(chunks)
                else:
                    time.sleep(0.03)
                    resp = {
                        "id": "cmpl-t2",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Summarizing tool output.",
                                "content": answer,
                            },
                        }],
                        "usage": {"prompt_tokens": 131340, "completion_tokens": 120, "total_tokens": 131460},
                    }
                    if parent.scenario != "no_timings":
                        resp["timings"] = {
                            "predicted_n": 120,
                            "predicted_ms": 6000.0,
                            "prompt_n": 140,
                            "prompt_ms": 450.0,
                            "cache_n": 131200,
                        }
                    self._send_json(resp, stream=False)

            def _send_sse(self, chunks: list[dict]):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in chunks:
                    line = f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _send_json(self, obj: dict, stream: bool):
                if stream:
                    c0 = obj["choices"][0]
                    msg = c0.get("message", {})
                    delta = {}
                    if msg.get("content"):
                        delta["content"] = msg["content"]
                    if msg.get("tool_calls"):
                        delta["tool_calls"] = [
                            {**tc, "index": idx} for idx, tc in enumerate(msg["tool_calls"])
                        ]
                    chunks = [
                        {"id": obj["id"], "choices": [{"index": 0, "delta": delta, "finish_reason": c0.get("finish_reason")}]},
                        {"id": obj["id"], "choices": [], "usage": obj.get("usage"), "timings": obj.get("timings")},
                    ]
                    self._send_sse(chunks)
                    return
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class TestKimi128kToolGate(unittest.TestCase):
    def _run_args(self, argv: list[str]) -> tuple[int, dict]:
        parser = GATE.build_arg_parser()
        args = parser.parse_args(argv)
        GATE.validate_args(parser, args)
        return GATE.run_gate(args)

    def test_valid_131k_multi_turn_streaming_and_clock_separation(self):
        with MockLlamaServer("valid_stream") as srv:
            code, receipt = self._run_args([
                "--base-url", srv.base_url,
                "--model", "kimi-k31-test",
                "--stream",
                "--require-answer-token",
                "--state", "warm",
                "--boot-seconds", "42.5",
                "--calibrate-tokenize",
            ])
        self.assertEqual(code, 0, receipt)
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["invalid_format_count"], 0)
        self.assertEqual(receipt["tool_calls_executed"], 1)
        self.assertEqual(receipt["failures"], [])
        self.assertGreaterEqual(receipt["calibrated_tokenize_count"], 131584)

        clocks = receipt["clocks"]
        self.assertEqual(clocks["prompt_tokens_turn1"], 131200)
        self.assertEqual(clocks["prompt_tokens_max"], 131340)
        self.assertEqual(clocks["turns_completed"], 2)
        self.assertTrue(clocks["completed_final_answer"])
        # Exact native decode rate: (80 + 120) / (4.0 + 6.0) = 20.0 tok/s
        self.assertEqual(clocks["total_committed_output_tokens"], 200)
        self.assertAlmostEqual(clocks["total_native_decode_seconds"], 10.0, places=9)
        self.assertAlmostEqual(clocks["committed_decode_tok_s"], 20.0, places=9)
        # Request wall clock is strictly distinct from native decode seconds (mock slept ~0.06s << 10s).
        self.assertGreater(clocks["total_request_wall_seconds"], 0.04)
        self.assertLess(clocks["total_request_wall_seconds"], 5.0)
        self.assertAlmostEqual(
            clocks["request_wall_tok_s"],
            200.0 / clocks["total_request_wall_seconds"],
            places=6,
        )
        self.assertNotAlmostEqual(clocks["committed_decode_tok_s"], clocks["request_wall_tok_s"], places=1)
        self.assertIsNotNone(clocks["first_turn_ttft_seconds"])
        self.assertGreater(clocks["first_turn_ttft_seconds"], 0.0)
        self.assertLessEqual(clocks["first_turn_ttft_seconds"], receipt["turns"][0]["request_wall_seconds"])
        # Verify full original user prompt + assistant tool_calls + role=tool were sent on Turn 2.
        chat_reqs = [r["body"] for r in srv.requests if r["path"] == "/v1/chat/completions"]
        self.assertEqual(len(chat_reqs), 2)
        roles_t2 = [m["role"] for m in chat_reqs[1]["messages"]]
        self.assertEqual(roles_t2, ["system", "user", "assistant", "tool"])
        self.assertEqual(chat_reqs[1]["messages"][1]["content"], chat_reqs[0]["messages"][1]["content"])

    def test_valid_131k_multi_turn_non_streaming(self):
        with MockLlamaServer("valid_stream") as srv:
            code, receipt = self._run_args([
                "--base-url", srv.base_url,
                "--no-stream",
                "--require-answer-token",
            ])
        self.assertEqual(code, 0, receipt)
        self.assertEqual(receipt["status"], "pass")
        self.assertIsNone(receipt["clocks"]["first_turn_ttft_seconds"])
        self.assertAlmostEqual(receipt["clocks"]["committed_decode_tok_s"], 20.0, places=9)

    def test_missing_timings_does_not_fabricate_native_decode_rate(self):
        with MockLlamaServer("no_timings") as srv:
            code, receipt = self._run_args([
                "--base-url", srv.base_url,
                "--stream",
            ])
        self.assertEqual(code, 0, receipt)
        self.assertIsNone(receipt["clocks"]["total_native_decode_seconds"])
        self.assertIsNone(receipt["clocks"]["committed_decode_tok_s"])
        self.assertGreater(receipt["clocks"]["request_wall_tok_s"], 0.0)

    def test_invalid_format_rejected_fail_closed_turn1_and_turn2(self):
        for scenario, expected_fail in (
            ("invalid_format_turn1", "turn_1_invalid_format"),
            ("invalid_format_turn2", "turn_2_invalid_format"),
        ):
            with MockLlamaServer(scenario) as srv:
                code, receipt = self._run_args(["--base-url", srv.base_url, "--stream"])
            self.assertNotEqual(code, 0, scenario)
            self.assertEqual(receipt["status"], "fail", scenario)
            self.assertEqual(receipt["invalid_format_count"], 1, scenario)
            self.assertIn(expected_fail, receipt["failures"], scenario)

    def test_below_131072_prompt_tokens_rejected_fail_closed(self):
        with MockLlamaServer("short_prompt") as srv:
            code, receipt = self._run_args(["--base-url", srv.base_url, "--stream"])
        self.assertNotEqual(code, 0)
        self.assertEqual(receipt["status"], "fail")
        self.assertTrue(any("prompt_tokens_below_minimum" in f for f in receipt["failures"]), receipt["failures"])

    def test_turn2_truncated_tool_history_rejected_fail_closed(self):
        with MockLlamaServer("truncated_turn2") as srv:
            code, receipt = self._run_args(["--base-url", srv.base_url, "--stream"])
        self.assertNotEqual(code, 0)
        self.assertEqual(receipt["status"], "fail")
        self.assertTrue(any("tool_history_not_retained" in f for f in receipt["failures"]), receipt["failures"])

    def test_malformed_tool_json_rejected_fail_closed(self):
        with MockLlamaServer("bad_tool_json") as srv:
            code, receipt = self._run_args(["--base-url", srv.base_url, "--no-stream"])
        self.assertNotEqual(code, 0)
        self.assertEqual(receipt["status"], "fail")
        self.assertTrue(any("malformed tool call JSON" in f for f in receipt["failures"]), receipt["failures"])

    def test_dry_run_deterministic_and_atomic_receipt_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "dry1.json"
            out2 = Path(tmp) / "dry2.json"
            for out_path in (out1, out2):
                proc = subprocess.run(
                    [sys.executable, "-B", str(SCRIPT_PATH), "--dry-run", "--seed", "777", "--out", str(out_path)],
                    capture_output=True, text=True, check=False,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
            r1 = json.loads(out1.read_text(encoding="utf-8"))
            r2 = json.loads(out2.read_text(encoding="utf-8"))
            self.assertEqual(r1["status"], "dry_run_ok")
            self.assertEqual(r1["task"]["prompt_sha256"], r2["task"]["prompt_sha256"])
            self.assertGreaterEqual(r1["task"]["prompt_chars"], 131584 * 4)

            # Refuses overwrite without --overwrite.
            refuse = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), "--dry-run", "--out", str(out1)],
                capture_output=True, text=True, check=False,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            self.assertNotEqual(refuse.returncode, 0)
            self.assertIn("refusing to overwrite", refuse.stderr)

    def test_safety_telemetry_rules_and_zero_gpu_guard(self):
        good_ram = {"mem_available_bytes": 24 << 30, "swap_used_bytes": 0, "cgroup_swap_bytes": 0}
        good_gpu = [
            {"index": i, "pci_bus_id": f"0000:0{i}:00.0", "memory_used_mib": 20000, "memory_free_mib": 512, "memory_total_mib": 24576}
            for i in range(4)
        ]
        self.assertEqual(GATE.evaluate_safety_telemetry(good_ram, good_gpu, 19, 512, "before"), [])

        low_ram = {"mem_available_bytes": (19 << 30) - 1, "swap_used_bytes": 0, "cgroup_swap_bytes": 0}
        self.assertEqual(len(GATE.evaluate_safety_telemetry(low_ram, good_gpu, 19, 512, "before")), 1)

        swapped_ram = {"mem_available_bytes": 24 << 30, "swap_used_bytes": 4096, "cgroup_swap_bytes": 4096}
        self.assertEqual(len(GATE.evaluate_safety_telemetry(swapped_ram, good_gpu, 19, 512, "after")), 2)

        low_gpu = list(good_gpu)
        low_gpu[2] = {**low_gpu[2], "memory_free_mib": 511}
        v = GATE.evaluate_safety_telemetry(good_ram, low_gpu, 19, 512, "after")
        self.assertEqual(len(v), 1)
        self.assertIn("GPU 2", v[0])

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            with self.assertRaises(RuntimeError):
                GATE.capture_gpu_telemetry()

    def test_strict_cli_validation(self):
        bad_invocations = [
            [],  # missing --base-url without --dry-run
            ["--base-url", "ftp://127.0.0.1:8080"],
            ["--dry-run", "--min-prompt-tokens", "131071"],
            ["--dry-run", "--min-prompt-tokens", "131072", "--target-prompt-tokens", "131071"],
            ["--dry-run", "--max-tool-turns", "0"],
            ["--dry-run", "--max-tool-turns", "17"],
            ["--dry-run", "--timeout", "0"],
            ["--dry-run", "--seed", "-1"],
            ["--dry-run", "--min-ram-gib", "0"],
            ["--dry-run", "--min-gpu-free-mib", "0"],
        ]
        for argv in bad_invocations:
            proc = subprocess.run(
                [sys.executable, "-B", str(SCRIPT_PATH), *argv],
                capture_output=True, text=True, check=False,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            )
            self.assertNotEqual(proc.returncode, 0, f"expected CLI failure for {argv}")


if __name__ == "__main__":
    unittest.main()
