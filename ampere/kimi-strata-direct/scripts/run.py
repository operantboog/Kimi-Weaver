"""Run the frozen six-prompt Strata arm inside the caller's guarded GPU lease."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
R0 = STAGE / "probes/kimi"
spec = importlib.util.spec_from_file_location("r0_truth", R0 / "truth.py")
truth = importlib.util.module_from_spec(spec)
spec.loader.exec_module(truth)
# Host memory that must stay available during a run. The machine's owner set this on
# 12 December 2026 (it was 60 GiB): 20 to 25 GB for the desktop, the rest for the models.
# 19 GiB (20.4 GB) is the smallest whole GiB in that range.
FLOOR = 19 << 30
# The most the engine may register. The launcher's default on this machine, stated here so
# that a start with less memory available does not fall back to the launcher's 400.
PIN_CAP_GIB = 427
PLAN = re.compile(r"\[K31-Strata DIRECT PLAN\] full_seed_plan=(\d+) frozen_full=(\d+) "
                  r"packed_bytes=(\d+) available_bytes=(\d+)")
REGISTERED = re.compile(r"\[K31-Strata DIRECT\] frozen_full=(\d+) packed_bytes=(\d+) register_bytes=(\d+)")
DIRECT_VRAM = re.compile(r"\[K31-Strata DIRECT VRAM\] phase=(admission|registered) rank=(\d+) "
                         r"free_bytes=(\d+) required_bytes=(\d+)")
FLOORS = re.compile(r"\[K31-Strata DIRECT FLOORS\] host_available_floor_bytes=(\d+) payload_cap_bytes=(\d+) "
                    r"headless=([01]) card_free_floor_bytes_rank0=(\d+) card_free_floor_bytes_other=(\d+)")


def mem_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is unavailable")


def swap_current():
    group = Path("/proc/self/cgroup").read_text().splitlines()[0].split(":", 2)[2]
    return int((Path("/sys/fs/cgroup") / group.lstrip("/") / "memory.swap.current").read_text())


@contextmanager
def teardown_marker():
    marker = Path(os.environ["K31_GPU_TEARDOWN_MARKER"])
    temp = marker.with_suffix(".pending")
    pid = os.getppid() if os.environ.get("K31_PROBE_PARENT_MARKER") == "1" else os.getpid()
    temp.write_text(f"{pid} {time.monotonic()}\n")
    temp.replace(marker)
    try:
        yield
    finally:
        marker.unlink(missing_ok=True)


def verify_artifacts():
    receipt = json.loads((HERE / "offline.json").read_text())
    for filename, field in (("libk31_strata_direct.so", "plugin_sha256"),
                            ("source-index.tsv", "source_index_sha256")):
        if hashlib.sha256((HERE / filename).read_bytes()).hexdigest() != receipt[field]:
            raise RuntimeError(f"Strata port artifact changed after offline build: {filename}")
    subprocess.run(["sha256sum", "--check", str(R0 / "strata/runtime.sha256")], check=True)
    cases, suite = truth.load_prompts()
    ids = [row["id"] for row in cases]
    validators = {t["id"]: t["validate"] for t in suite["PANEL_TASKS"] if t["id"] in ids}
    if len(ids) != 6 or set(ids) != validators.keys():
        raise RuntimeError("frozen Strata truth table or validator IDs changed")
    return validators


def launch_env(args, root, gpu_ids, placement):
    port = truth.port_number()
    env = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu_ids,
        "LLAMA_SRC": str(truth.STRATA / "llama-revision"),
        "MODEL_DIR": "/mnt/models2/Kimi-K3.1-Pro-616E-Matryoshka-12S-GGUF",
        "K31_STRATA_CORE_LIST": "0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30",
        "K31_STRATA_CPU_THREADS": "24", "K31_STRATA_MAX_THREADS": "24", "K31_FORCE_SINGLE_SOCKET_NODE": "0",
        "K31_STRATA_PROFILE_PATH": str(STAGE / "configs/k31_routing_profile_matry12s.bin"),
        "K31_STRATA_SAVE_PROFILE": "0", "K31_LOAD_MODE": "mmap", "K31_STRATA_MIXED_ARENA": "1",
        "K31_STRATA_COALESCE_SEAMS": "1", "K31_R0_KEEP_PAGE_CACHE": "1",
        "K31_STRATA_TRACE_PROMPT_FILE": str(root / "prompt-label"),
        "LLAMA_TRACE": "1", "LLAMA_SPEC_PROF": "1", "K31_SPLIT_MODE": "layer", "K31_ANCHOR_REUSE": "0",
        "K31_STRATA_DEMAND_TRACE": str(root / "demand.tsv"), "K31_STRATA_TRACE_VERIFY_BLOCKS": "8192",
        "K31_STRATA_TRACE_PREFILL_BLOCKS": os.environ.get("K31_STRATA_TRACE_PREFILL_BLOCKS", "0"),
        "STRATA_R0_ANCHOR_DIR": str(root / "slots"),
        "K31_STRATA_ALLOC_TELEMETRY": "1", "N_PARALLEL": "1", "CTX_PER_AGENT": str(args.context),
        "UBATCH_SIZE": os.environ.get("UBATCH_SIZE", "512"), "SERVER_PORT": str(port),
        # What the engine leaves available and unpinned when it registers host memory. Both
        # follow the host memory rule: the owner's instruction is that the memory goes to the
        # models, so no budget holds any back above the rule. Runs up to 12 December 2026 had
        # 60 and the launcher's 76 here: set the variables to repeat one of them.
        "K31_STRATA_MIN_LIVE_AVAIL_GIB": os.environ.get("K31_STRATA_MIN_LIVE_AVAIL_GIB", str(FLOOR >> 30)),
        "K31_STRATA_MIN_UNPINNED_GIB": os.environ.get("K31_STRATA_MIN_UNPINNED_GIB", str(FLOOR >> 30)),
        "K31_STRATA_PIN_GIB": os.environ.get("K31_STRATA_PIN_GIB", str(PIN_CAP_GIB)),
    }
    if args.backend == "direct":
        env.update(
            K31_STRATA_DMA_MODE="sm_uint4", K31_STRATA_STRAGGLER_PACK="0",
            K31_STRATA_DIRECT_FULL_SEEDS=str(int(placement == "compact")),
            K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER="1",
            LLAMA_CACHE_RAM_MIB="0", K31_CTX_CHECKPOINTS="0",
        )
    else:
        for key in ("K31_STRATA_DIRECT_COLD_INDEX", "K31_STRATA_DIRECT_FULL_SEEDS",
                    "K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER"):
            env.pop(key, None)
    draft_mode = getattr(args, "draft_mode", "stock")
    if draft_mode == "fixed":
        env.update(LLAMA_DSPARK_PHASE_ADAPT="0", LLAMA_DSPARK_THINK_MAX_K="2",
                   LLAMA_DSPARK_ANSWER_MAX_K="6")
    elif draft_mode == "adaptive":
        if args.backend != "direct":
            raise ValueError("the request-local draft overlay requires the isolated Strata launcher")
        overlay = HERE / "order08/libstrata-draft.so"
        if not overlay.is_file():
            raise RuntimeError("Strata draft overlay was not linked")
        env.update(LLAMA_DSPARK_PHASE_ADAPT="1", LLAMA_DSPARK_REQUEST_LOCAL="1",
                   LLAMA_DSPARK_THINK_MAX_K="6", LLAMA_DSPARK_ANSWER_MAX_K="6",
                   LLAMA_K31_PROMPT_ONLY_NGRAM="1", K31_STRATA_DRAFT_OVERLAY=str(overlay))
    return port, env


def observe_memory(proc, root, stop, result):
    lowest = None
    started = time.monotonic()
    with (root / "memory.jsonl").open("x", buffering=1) as log:
        while not stop.is_set() and proc.poll() is None:
            available, swap = mem_available(), swap_current()
            lowest = available if lowest is None else min(lowest, available)
            sample = {"elapsed_s": round(time.monotonic() - started, 4),
                      "mem_available_bytes": available, "scope_swap_bytes": swap}
            log.write(json.dumps(sample) + "\n")
            result["minimum_available_bytes"] = lowest
            if available < FLOOR or swap:
                result["memory_violation"] = sample
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                return
            stop.wait(2)


def teardown(proc, worker_pid):
    with teardown_marker():
        if proc.poll() is None:
            try:
                worker = worker_pid or truth.find_strata_server(proc.pid)
            except (RuntimeError, FileNotFoundError):
                worker = None
            # Keep bwrap attached to its CUDA worker until the worker exits.
            if worker:
                try:
                    os.kill(worker, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                try:
                    if worker:
                        os.kill(worker, signal.SIGKILL)
                    else:
                        os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=15)
        return truth.teardown_census()


def profile_log(root, receipt):
    text = (root / "server.log").read_text(errors="replace")
    if match := PLAN.search(text):
        receipt["registration_plan"] = dict(zip(
            ("compact", "frozen_full_experts", "packed_bytes", "available_bytes"),
            map(int, match.groups())))
    if match := REGISTERED.search(text):
        receipt["registration"] = dict(zip(
            ("frozen_full_experts", "packed_bytes", "registration_bytes"), map(int, match.groups())))
    vram = [
        {"phase": phase, "rank": int(rank), "free_bytes": int(free), "required_bytes": int(required)}
        for phase, rank, free, required in DIRECT_VRAM.findall(text)
    ]
    if vram:
        receipt["registration_vram"] = vram
    if match := FLOORS.search(text):
        receipt["engine_floors"] = dict(zip(
            ("host_available_floor_bytes", "payload_cap_bytes", "headless",
             "card_free_floor_bytes_rank0", "card_free_floor_bytes_other"),
            map(int, match.groups())))
    if "GiB host floor after cold registration region" in text:
        receipt["ram_registration_stop"] = [
            line for line in text.splitlines() if "GiB host floor after cold registration region" in line
        ]
    if "cold store RAM floor at" in text or "prevents registering cold store region" in text:
        receipt["ram_floor_log"] = [
            line for line in text.splitlines()
            if "cold store RAM floor at" in line or "prevents registering cold store region" in line
        ]


def run_attempt(args, gpu_ids, validators, placement, receipt):
    root = args.out / placement
    root.mkdir()
    private = root / "shm"
    private.mkdir(mode=0o700)
    port, env = launch_env(args, root, gpu_ids, placement)
    launcher = HERE / "launch.sh" if args.backend == "direct" else R0 / "strata/launch.sh"
    cmd = ["bwrap", "--bind", "/", "/", "--dev-bind", "/dev", "/dev",
           "--ro-bind", "/mnt/models2", "/mnt/models2", "--ro-bind", "/mnt/models3", "/mnt/models3",
           "--bind", str(private), "/dev/shm", "--",
           "/usr/bin/bash", str(launcher), f"--{args.mode}", "--no-rebuild"]
    started = time.monotonic()
    stop = threading.Event()
    receipt.update(status="starting", rows=[], startup_mem_available_bytes=mem_available(),
                   context_tokens=args.context, placement=placement, startup_timeout_s=args.startup_timeout)
    truth.write_receipt(root / "receipt.json", receipt)
    outer_error = None
    with (root / "server.log").open("x", buffering=1) as log:
        proc = subprocess.Popen(cmd, env=env, cwd="/var/tmp", stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        monitor = threading.Thread(target=observe_memory, args=(proc, root, stop, receipt), daemon=True)
        monitor.start()
        try:
            url = f"http://127.0.0.1:{port}"
            truth.wait_ready(proc, url, args.startup_timeout)
            pid = truth.find_strata_server(proc.pid)
            receipt["ready_seconds"] = time.monotonic() - started
            receipt["worker_pid"] = pid
            remaining_boot = args.startup_timeout - receipt["ready_seconds"]
            if remaining_boot <= 0:
                raise TimeoutError("no startup time remained for the frozen warmup")
            receipt["status"] = "running"
            truth.write_receipt(root / "receipt.json", receipt)
            # The frozen helper issues its original warmup and D01–D06. Disable
            # request time limits after readiness and the first warmup.
            table_args = SimpleNamespace(arm=args.mode, tokens=args.tokens, deadline_epoch=None,
                                         warmup_timeout=remaining_boot, case_timeout=None,
                                         out=root / "receipt.json")
            for row in truth.table(url, pid, table_args):
                if row["worker_io"]["worker_swap_kib"]:
                    raise RuntimeError(f"Strata worker swapped while processing {row['id']}")
                passed, note = validators[row["id"]](row["raw_result"])
                row["validator"] = {"passed": bool(passed), "note": note}
                receipt["rows"].append(row)
                truth.write_receipt(root / "receipt.json", receipt)
            receipt["status"] = "complete" if len(receipt["rows"]) == 6 else "incomplete"
        except Exception as exc:
            receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        except BaseException as exc:
            receipt.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
            outer_error = exc
        finally:
            stop.set()
            monitor.join()
            truth.write_receipt(root / "receipt.json", receipt)
            try:
                receipt["teardown"] = teardown(proc, receipt.get("worker_pid"))
            except Exception as exc:
                receipt.update(status="failed", teardown_error=str(exc))
                outer_error = exc
            receipt["server_returncode"] = proc.returncode

    profile_log(root, receipt)
    if receipt.get("ram_registration_stop"):
        receipt["status"] = "ram_floor_breached"
    elif receipt.get("ram_floor_log") or receipt.get("memory_violation", {}).get("mem_available_bytes", FLOOR) < FLOOR:
        receipt["status"] = "ram_admission_refused" if not receipt["rows"] else "ram_floor_breached"
    if receipt.get("memory_violation", {}).get("scope_swap_bytes") or receipt.get("teardown_error"):
        receipt["status"] = "failed"
    metrics = [row["timings"] for row in receipt["rows"]]
    committed = sum(int(item.get("predicted_n") or 0) for item in metrics)
    seconds = sum(float(item.get("predicted_ms") or 0) for item in metrics) / 1000
    receipt["weighted_speed"] = {"committed_tokens": committed, "decode_seconds": seconds,
                                 "tokens_per_second": committed / seconds if seconds else None}
    receipt["validators"] = sum(row["validator"]["passed"] for row in receipt["rows"])
    truth.write_receipt(root / "receipt.json", receipt)
    if outer_error:
        raise outer_error


def write_summary(args, result):
    truth.write_receipt(args.out / "receipt.json", result)
    lines = ["# Strata fallback truth table", "", f"Status **{result['status']}**.", "",
             "Throughput uses reported committed tokens divided by the sum of native decode seconds.", ""]
    for attempt in result["attempts"]:
        speed = attempt.get("weighted_speed", {}).get("tokens_per_second")
        lines.append(f"- {attempt['placement']} completed {len(attempt['rows'])}/6 cases at "
                     f"{format(speed, '.3f') if speed is not None else 'unmeasured'} tok/s. "
                     f"Validators passed {attempt.get('validators', 0)}/6. [Attempt receipt]({attempt['placement']}/receipt.json)")
    (args.out / "receipt.md").write_text("\n".join(lines) + "\n")


def handle_stop(signum, _frame):
    raise KeyboardInterrupt(f"received signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("regular", "speed", "exact"), default="speed")
    parser.add_argument("--backend", choices=("direct", "stock"), default="direct")
    parser.add_argument("--draft-mode", choices=("stock", "fixed", "adaptive"), default="stock")
    parser.add_argument("--placement", choices=("auto", "mixed", "compact"), default="auto")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--startup-timeout", type=int, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.startup_timeout != 2400:
        parser.error("the overnight directive requires 2400 s server startup")
    if args.context < 8192 or args.tokens < 1 or args.tokens >= args.context:
        parser.error("use at least the frozen 8192-token context and a valid output cap")
    validators = verify_artifacts()
    if args.offline:
        print("Verified source index, candidate ABI build hash, stock binary hashes, and D01–D06 validators")
        return 0
    if args.out is None:
        parser.error("--out is required for live results")
    truth.require_lease()
    signal.signal(signal.SIGTERM, handle_stop)
    args.out = args.out.resolve()
    args.out.mkdir()
    inventory = truth.gpu_inventory()
    gpu_ids = ",".join(inventory[bus]["uuid"] for bus in truth.GPU_ORDER)
    result = {"status": "starting", "backend": args.backend, "mode": args.mode,
              "draft_mode": args.draft_mode,
              "token_cap": args.tokens, "prompt_fixture_sha256": truth.FROZEN_SHA,
              "inventory_before": inventory, "floor_bytes": FLOOR, "attempts": []}
    choices = ("mixed", "compact") if args.backend == "direct" and args.placement == "auto" else (
        "mixed" if args.backend == "stock" else args.placement,)
    try:
        for placement in choices:
            receipt = {"placement": placement, "rows": []}
            result["attempts"].append(receipt)
            run_attempt(args, gpu_ids, validators, placement, receipt)
            result["status"] = receipt["status"]
            write_summary(args, result)
            if (receipt["status"] != "ram_admission_refused" or
                receipt.get("registration") or not receipt.get("teardown")):
                break
        return 0 if result["status"] == "complete" else 4
    except BaseException:
        result["status"] = "interrupted"
        raise
    finally:
        write_summary(args, result)


if __name__ == "__main__":
    raise SystemExit(main())
