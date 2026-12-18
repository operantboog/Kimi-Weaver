#!/usr/bin/env python3
"""Multi-GPU workstation lease gate for 4-GPU Ampere + EPYC MoE workloads.

Acquires an exclusive advisory flock before launching a 4-GPU inference job,
verifies available host RAM (>= 19 GiB), zero swap, and per-GPU free VRAM
(defaulting to headless inference on all cards with a 512 MiB floor, with an
optional --display-bus override that binds --min-display-free-mib unconditionally
to that PCI bus even when display_active reports Disabled), continuously
enforces those limits throughout the entire child lifetime (including model
load and cold registration), exports the teardown marker expected by the
runtime, and verifies clean VRAM release on exit.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable


DEFAULT_DISPLAY_BUS = ""


def read_meminfo() -> tuple[float, float]:
    """Return (mem_available_gib, swap_used_mib) from /proc/meminfo."""
    mem_avail_kib: int | None = None
    swap_total_kib: int | None = None
    swap_free_kib: int | None = None
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                mem_avail_kib = int(line.split()[1])
            elif line.startswith("SwapTotal:"):
                swap_total_kib = int(line.split()[1])
            elif line.startswith("SwapFree:"):
                swap_free_kib = int(line.split()[1])
    if mem_avail_kib is None:
        raise RuntimeError("MemAvailable not found in /proc/meminfo")
    swap_used_kib = 0
    if swap_total_kib is not None and swap_free_kib is not None:
        swap_used_kib = max(0, swap_total_kib - swap_free_kib)
    return mem_avail_kib / (1024.0 * 1024.0), swap_used_kib / 1024.0


def read_mem_available_gib() -> float:
    avail_gib, _ = read_meminfo()
    return avail_gib


def bus_matches_suffix(bus_id: str, suffix: str | None) -> bool:
    if not suffix:
        return False
    norm = suffix.strip().lower()
    if not norm or norm in ("none", "off", "0"):
        return False
    b = bus_id.strip().lower()
    return b == norm or b.endswith(":" + norm) or b.endswith(norm)


def is_display_gpu(gpu: dict[str, object], display_bus_suffix: str | None) -> bool:
    """Bind the display floor unconditionally to display_bus_suffix (ignoring display_active)."""
    if bus_matches_suffix(str(gpu["bus_id"]), display_bus_suffix):
        return True
    return str(gpu.get("display_active", "")).strip().lower() == "enabled"


def query_gpus(timeout_s: float = 10.0) -> list[dict[str, object]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,pci.bus_id,memory.used,memory.free,memory.total,display_active",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=timeout_s,
    )
    gpus: list[dict[str, object]] = []
    for raw in out.strip().splitlines():
        if not raw.strip():
            continue
        parts = [part.strip() for part in raw.split(",")]
        idx, bus, used, free, total = parts[:5]
        disp = parts[5] if len(parts) > 5 else "Disabled"
        gpus.append(
            {
                "index": int(idx),
                "bus_id": bus,
                "used_mib": int(used),
                "free_mib": int(free),
                "total_mib": int(total),
                "display_active": disp,
            }
        )
    return gpus


def evaluate_live_headroom(
    avail_gib: float,
    swap_used_mib: float,
    gpus: list[dict[str, object]],
    *,
    min_ram_gib: float,
    max_swap_mib: float,
    min_free_mib: int = 512,
    min_display_free_mib: int = 1800,
    display_bus_suffix: str | None = None,
) -> str | None:
    """Return a violation reason string if any live floor is breached, else None."""
    if avail_gib < min_ram_gib:
        return f"Host MemAvailable {avail_gib:.2f} GiB < {min_ram_gib:.2f} GiB"
    if swap_used_mib > max_swap_mib:
        return f"Host swap in use {swap_used_mib:.1f} MiB > {max_swap_mib:.1f} MiB"
    for gpu in gpus:
        if is_display_gpu(gpu, display_bus_suffix):
            if int(gpu["free_mib"]) < min_display_free_mib:
                return (
                    f"Display GPU {gpu['bus_id']} (nvml={gpu['index']}, "
                    f"display_active={gpu.get('display_active', 'unknown')}) "
                    f"free VRAM {gpu['free_mib']} MiB < {min_display_free_mib} MiB"
                )
        elif int(gpu["free_mib"]) < min_free_mib:
            return (
                f"Headless GPU {gpu['bus_id']} (nvml={gpu['index']}) "
                f"free VRAM {gpu['free_mib']} MiB < {min_free_mib} MiB"
            )
    return None


def check_preconditions(
    min_ram_gib: float,
    max_headless_used_mib: int,
    min_display_free_mib: int,
    display_bus_suffix: str | None,
    *,
    min_free_mib: int = 512,
    max_swap_mib: float = 0.0,
    require_display_bus: bool = False,
    mem_fn: Callable[[], tuple[float, float]] = read_meminfo,
    gpu_fn: Callable[[], list[dict[str, object]]] = query_gpus,
) -> list[dict[str, object]]:
    avail_gib, swap_used_mib = mem_fn()
    gpus = gpu_fn()
    if not gpus:
        raise RuntimeError("No NVIDIA GPUs reported by nvidia-smi")
    if require_display_bus and display_bus_suffix and display_bus_suffix.lower() not in ("none", "off", "0"):
        if not any(bus_matches_suffix(str(g["bus_id"]), display_bus_suffix) for g in gpus):
            raise RuntimeError(
                f"Required display bus '{display_bus_suffix}' not found in {[g['bus_id'] for g in gpus]}"
            )
    reason = evaluate_live_headroom(
        avail_gib,
        swap_used_mib,
        gpus,
        min_ram_gib=min_ram_gib,
        max_swap_mib=max_swap_mib,
        min_free_mib=min_free_mib,
        min_display_free_mib=min_display_free_mib,
        display_bus_suffix=display_bus_suffix,
    )
    if reason is not None:
        raise RuntimeError(reason)
    for gpu in gpus:
        bus = str(gpu["bus_id"])
        if not is_display_gpu(gpu, display_bus_suffix):
            if int(gpu["used_mib"]) > max_headless_used_mib:
                raise RuntimeError(
                    f"Headless GPU {bus} (nvml={gpu['index']}) already in use "
                    f"({gpu['used_mib']} MiB > {max_headless_used_mib} MiB)"
                )
    return gpus


def terminate_process_group(proc: subprocess.Popen[bytes], grace_s: float) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def run_guarded_command(
    cmd: list[str],
    env: dict[str, str],
    *,
    min_ram_gib: float,
    max_swap_mib: float,
    min_free_mib: int = 512,
    min_display_free_mib: int = 1800,
    display_bus_suffix: str | None = None,
    poll_interval_s: float = 1.0,
    kill_grace_s: float = 120.0,
    max_query_failures: int = 3,
    mem_fn: Callable[[], tuple[float, float]] = read_meminfo,
    gpu_fn: Callable[[], list[dict[str, object]]] = query_gpus,
) -> tuple[int, dict[str, object]]:
    """Run cmd in its own process group while continuously enforcing live floors."""
    started = time.monotonic()
    telemetry: dict[str, object] = {
        "display_bus": display_bus_suffix or None,
        "min_ram_gib": min_ram_gib,
        "max_swap_mib": max_swap_mib,
        "min_free_mib": min_free_mib,
        "min_display_free_mib": min_display_free_mib,
        "kill_grace_s": kill_grace_s,
        "max_query_failures": max_query_failures,
        "sample_count": 0,
        "query_failure_count": 0,
        "min_mem_available_gib": None,
        "max_swap_used_mib": 0.0,
        "per_bus_min_free_mib": {},
        "per_bus_max_used_mib": {},
        "violation": None,
    }
    stop = threading.Event()
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)

    def watchdog() -> None:
        consecutive_failures = 0
        fail_limit = max(1, max_query_failures)
        while not stop.is_set() and proc.poll() is None:
            try:
                avail_gib, swap_mib = mem_fn()
                gpus = gpu_fn()
            except Exception as exc:
                consecutive_failures += 1
                telemetry["query_failure_count"] = int(telemetry["query_failure_count"]) + 1
                print(
                    f"[gpu_lease_gate] telemetry query error ({consecutive_failures}/{fail_limit}): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if consecutive_failures >= fail_limit:
                    telemetry["violation"] = {
                        "elapsed_s": round(time.monotonic() - started, 3),
                        "reason": f"Telemetry query failed {consecutive_failures} consecutive times (fail-closed): {exc}",
                    }
                    terminate_process_group(proc, kill_grace_s)
                    return
                stop.wait(poll_interval_s)
                continue
            consecutive_failures = 0

            telemetry["sample_count"] = int(telemetry["sample_count"]) + 1
            prev_ram = telemetry["min_mem_available_gib"]
            telemetry["min_mem_available_gib"] = (
                avail_gib if prev_ram is None else min(float(prev_ram), avail_gib)
            )
            telemetry["max_swap_used_mib"] = max(float(telemetry["max_swap_used_mib"]), swap_mib)
            min_free = telemetry["per_bus_min_free_mib"]
            max_used = telemetry["per_bus_max_used_mib"]
            assert isinstance(min_free, dict) and isinstance(max_used, dict)
            for gpu in gpus:
                bus = str(gpu["bus_id"])
                free_m = int(gpu["free_mib"])
                used_m = int(gpu["used_mib"])
                min_free[bus] = free_m if bus not in min_free else min(int(min_free[bus]), free_m)
                max_used[bus] = used_m if bus not in max_used else max(int(max_used[bus]), used_m)

            reason = evaluate_live_headroom(
                avail_gib,
                swap_mib,
                gpus,
                min_ram_gib=min_ram_gib,
                max_swap_mib=max_swap_mib,
                min_free_mib=min_free_mib,
                min_display_free_mib=min_display_free_mib,
                display_bus_suffix=display_bus_suffix,
            )
            if reason is not None:
                telemetry["violation"] = {
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "reason": reason,
                    "mem_available_gib": round(avail_gib, 3),
                    "swap_used_mib": round(swap_mib, 2),
                    "gpus": gpus,
                }
                print(f"[gpu_lease_gate] FLOOR BREACH — aborting child: {reason}", file=sys.stderr, flush=True)
                terminate_process_group(proc, kill_grace_s)
                return

            stop.wait(poll_interval_s)

    thread = threading.Thread(target=watchdog, daemon=True)
    thread.start()
    try:
        rc = proc.wait()
    except BaseException:
        terminate_process_group(proc, kill_grace_s)
        raise
    finally:
        stop.set()
        thread.join(timeout=max(5.0, poll_interval_s * 3.0))

    telemetry["elapsed_s"] = round(time.monotonic() - started, 3)
    telemetry["child_returncode"] = rc
    if telemetry["violation"] is not None:
        return 2, telemetry
    return rc, telemetry


def verify_post_exit_idle(
    *,
    checks: int = 3,
    interval_s: float = 0.5,
    max_headless_used_mib: int = 500,
    min_display_free_mib: int = 1800,
    display_bus_suffix: str | None = None,
    gpu_fn: Callable[[], list[dict[str, object]]] = query_gpus,
) -> tuple[bool, list[list[dict[str, object]]]]:
    samples: list[list[dict[str, object]]] = []
    ok = True
    for i in range(max(0, checks)):
        if i > 0 and interval_s > 0:
            time.sleep(interval_s)
        gpus = gpu_fn()
        samples.append(gpus)
        for gpu in gpus:
            if is_display_gpu(gpu, display_bus_suffix):
                if int(gpu["free_mib"]) < min_display_free_mib:
                    ok = False
            elif int(gpu["used_mib"]) > max_headless_used_mib:
                ok = False
    return ok, samples


def child_env(base: dict[str, str]) -> dict[str, str]:
    """The leased command's environment: CUDA ordinals follow the PCI bus, as nvidia-smi indices do.

    CUDA's default FASTEST_FIRST order makes a faster card (an RTX PRO 5000 beside RTX 3090s) CUDA0, so a
    numeric CUDA_VISIBLE_DEVICES or a per-rank setting would land on another card than the one this gate
    watches by bus ID. Another explicit order is refused rather than overridden.
    """
    order = base.get("CUDA_DEVICE_ORDER")
    if order not in (None, "", "PCI_BUS_ID"):
        raise RuntimeError(f"CUDA_DEVICE_ORDER={order!r}: leased commands run with PCI_BUS_ID order")
    env = dict(base)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--lock-file",
        type=Path,
        default=Path(os.environ.get("CHIMERA_GPU_LOCK", "/var/tmp/chimera-gpu.lock")),
    )
    ap.add_argument(
        "--min-ram-gib",
        type=float,
        default=19.0,
        help="Host memory that must stay available; 19 GiB (20.4 GB) is the owner's rule of 12 December 2026",
    )
    ap.add_argument("--max-swap-mib", type=float, default=0.0)
    ap.add_argument("--max-idle-used-mib", type=int, default=500)
    ap.add_argument(
        "--min-free-mib",
        type=int,
        default=512,
        help="Minimum free VRAM (MiB) enforced continuously on every headless GPU",
    )
    ap.add_argument("--min-display-free-mib", type=int, default=1800)
    ap.add_argument(
        "--display-bus",
        default=os.environ.get("CHIMERA_DISPLAY_BUS", DEFAULT_DISPLAY_BUS),
        help="Optional PCI bus suffix (empty = all cards headless per owner's 12 Dec 19:40 ruling; set e.g. 46:00.0 to bind --min-display-free-mib unconditionally)",
    )
    ap.add_argument(
        "--require-display-bus",
        action="store_true",
        help="Fail preflight if --display-bus is not found in nvidia-smi",
    )
    ap.add_argument(
        "--poll-interval-s",
        type=float,
        default=1.0,
        help="Continuous watchdog poll interval in seconds (0 disables mid-run polling)",
    )
    ap.add_argument(
        "--query-timeout-s",
        type=float,
        default=10.0,
        help="Timeout in seconds for each nvidia-smi telemetry query",
    )
    ap.add_argument(
        "--max-query-failures",
        type=int,
        default=3,
        help="Consecutive telemetry query failures/timeouts tolerated before fail-closed abort",
    )
    ap.add_argument(
        "--kill-grace-s",
        type=float,
        default=120.0,
        help="Seconds to wait after SIGTERM before SIGKILL on breach (120 s allows 412 GiB registration teardown)",
    )
    ap.add_argument("--post-checks", type=int, default=3)
    ap.add_argument("--receipt-json", type=Path, default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute after '--'")
    args = ap.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Provide a command after '--'")

    display_bus = None if str(args.display_bus).strip().lower() in ("", "none", "off", "0") else args.display_bus
    gpu_poller = lambda: query_gpus(timeout_s=args.query_timeout_s)

    args.lock_file.parent.mkdir(parents=True, exist_ok=True)
    with args.lock_file.open("a+b") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        check_preconditions(
            min_ram_gib=args.min_ram_gib,
            max_headless_used_mib=args.max_idle_used_mib,
            min_display_free_mib=args.min_display_free_mib,
            display_bus_suffix=display_bus,
            min_free_mib=args.min_free_mib,
            max_swap_mib=args.max_swap_mib,
            require_display_bus=args.require_display_bus,
            gpu_fn=gpu_poller,
        )
        with tempfile.TemporaryDirectory(prefix="chimera-lease-") as tmpdir:
            env = child_env(os.environ.copy())
            env["K31_GPU_TEARDOWN_MARKER"] = str(Path(tmpdir) / "teardown.marker")
            if args.poll_interval_s > 0:
                rc, telemetry = run_guarded_command(
                    cmd,
                    env,
                    min_ram_gib=args.min_ram_gib,
                    max_swap_mib=args.max_swap_mib,
                    min_free_mib=args.min_free_mib,
                    min_display_free_mib=args.min_display_free_mib,
                    display_bus_suffix=display_bus,
                    poll_interval_s=args.poll_interval_s,
                    kill_grace_s=args.kill_grace_s,
                    max_query_failures=args.max_query_failures,
                    gpu_fn=gpu_poller,
                )
            else:
                proc = subprocess.run(cmd, env=env, check=False)
                rc = proc.returncode
                telemetry = {"child_returncode": rc, "polling": False}

            idle_ok, post_samples = verify_post_exit_idle(
                checks=args.post_checks,
                max_headless_used_mib=args.max_idle_used_mib,
                min_display_free_mib=args.min_display_free_mib,
                display_bus_suffix=display_bus,
                gpu_fn=gpu_poller,
            )
            telemetry["post_exit_idle_ok"] = idle_ok
            telemetry["post_exit_samples"] = post_samples
            if args.receipt_json is not None:
                args.receipt_json.parent.mkdir(parents=True, exist_ok=True)
                args.receipt_json.write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
            if rc == 0 and not idle_ok:
                print("[gpu_lease_gate] Post-exit idle check failed", file=sys.stderr, flush=True)
                return 3
            return rc


if __name__ == "__main__":
    sys.exit(main())
