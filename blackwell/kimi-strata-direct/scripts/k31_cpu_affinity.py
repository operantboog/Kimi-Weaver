#!/usr/bin/env python3
"""Print the caller's allowed physical CPUs, one logical CPU per core, on a single socket.

    python3 k31_cpu_affinity.py [PID]

launch.sh runs this as `k31_cpu_affinity.py "$$"` and exports the result as K31_WORK_CPU_LIST, which the
Strata engine reads in place of its own sched_getaffinity(). The output is a comma-separated, ascending
list: for every physical core with at least one allowed hardware thread, the lowest allowed thread.

It only reads. It does not change any affinity. It exits non-zero, with one line on stderr, when:
  - no allowed CPU is online,
  - the allowed CPUs sit on more than one socket (pin the launcher to one socket first, e.g. with taskset),
  - more than 32 physical cores are allowed (the engine's EPYC 7543 envelope).

K31_SYSFS_CPU_ROOT (default /sys/devices/system/cpu) is read for the online list and the topology.
Without topology files a CPU counts as its own core on socket 0.
"""
import os
from pathlib import Path
import sys

MAX_PHYSICAL_CORES = 32


def parse_cpu_list(text):
    """'0-3,8,10-11' -> {0, 1, 2, 3, 8, 10, 11}. Raises ValueError on a malformed list."""
    cpus = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        first, dash, last = part.partition("-")
        lo, hi = int(first), int(last) if dash else int(first)
        if lo < 0 or hi < lo:
            raise ValueError(f"bad CPU range {part!r}")
        cpus.update(range(lo, hi + 1))
    return cpus


def _read_int(path, default):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return default


def physical_cpus(allowed, sysfs):
    """Map allowed logical CPUs to {(socket, core): lowest allowed thread}."""
    online_file = sysfs / "online"
    if online_file.is_file():
        allowed = allowed & parse_cpu_list(online_file.read_text())
    cores = {}
    for cpu in sorted(allowed):
        topo = sysfs / f"cpu{cpu}" / "topology"
        socket = _read_int(topo / "physical_package_id", 0)
        core = _read_int(topo / "core_id", None)
        key = (socket, cpu if core is None else core)
        cores.setdefault(key, cpu)
    return cores


def work_cpu_list(allowed, sysfs, limit=MAX_PHYSICAL_CORES):
    """The sorted CPU list to print, or raise SystemExit with the reason."""
    cores = physical_cpus(set(allowed), Path(sysfs))
    if not cores:
        raise SystemExit("[FATAL] k31_cpu_affinity: no allowed CPU is online")
    sockets = sorted({socket for socket, _ in cores})
    if len(sockets) > 1:
        raise SystemExit(f"[FATAL] k31_cpu_affinity: the allowed CPUs span sockets {sockets}; pin the launcher to one socket")
    if len(cores) > limit:
        raise SystemExit(f"[FATAL] k31_cpu_affinity: {len(cores)} physical cores are allowed; at most {limit}")
    return sorted(cores.values())


def main(argv):
    if len(argv) > 2:
        raise SystemExit("usage: k31_cpu_affinity.py [PID]")
    try:
        pid = int(argv[1]) if len(argv) == 2 else 0
        allowed = os.sched_getaffinity(pid)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"[FATAL] k31_cpu_affinity: cannot read the affinity of {argv[1:] or 'this process'}: {exc}")
    sysfs = os.environ.get("K31_SYSFS_CPU_ROOT") or "/sys/devices/system/cpu"
    print(",".join(map(str, work_cpu_list(allowed, sysfs))))


if __name__ == "__main__":
    main(sys.argv)
