#!/usr/bin/env python3
"""Bring-up preflight for one RTX PRO Blackwell card (SM120) in the GPU 3 role + 3x RTX 3090 / 3090 Ti (SM86).

The primary target is the RTX PRO 6000 Blackwell 96 GB (Max-Q or Workstation, 188 SMs; about 91.7 GiB usable
with ECC on, 95.5 GiB with ECC off). The RTX PRO 5000 Blackwell 72 GB is the secondary target. --expected-gpu
picks one; the default, auto, takes whichever of the two the inventory shows.

Run it through kimi-pro5000-preflight.sh, which records the caller's CUDA_DEVICE_ORDER first. Live mode reads
nvidia-smi and sysfs only: no CUDA context, no allocation, no kernel. Offline mode reads a captured folder.

  kimi-pro5000-preflight.sh --capture DIR [options]   capture the raw outputs into DIR, then check them
  kimi-pro5000-preflight.sh --from DIR [options]      check a captured folder (no GPU access at all)

Checks: CUDA_DEVICE_ORDER, the PCI bus to rank mapping (01/46/81/C1 by default), which card holds the GPU 3
role, one driver, ReBAR BAR1 size (>= 128 GiB on the PRO card), the PRO card's ECC mode against its usable
memory, nvidia-smi topo -m and the P2P read and write matrices, AER counters, kernel log Xid and gpu_unlock
lines, power limits, optional fatbin architectures, the repository's device-order audit, the nvidia driver's
PCIe Relaxed Ordering parameter (a WARN, never a FAIL), and the asymmetric VRAM budget at -c 163840. See
kimi-pro5000-preflight.md.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MIB = 1 << 20
GIB = 1 << 30

# ---------------------------------------------------------------- expected rig
BUSES = ["01", "46", "81", "C1"]            # PCI bus of ranks 0..3 under PCI_BUS_ID order
GPU3_ROLE_BUS = "C1"                         # the 3090 that the PRO card replaces held GPU 3
PRO_CC = "12.0"
SM86_CC = "8.6"
SM86_MAX_TOTAL_MIB = 32768
PRO_MIN_BAR1_MIB = 128 * 1024                # BAR1 must cover the PRO card for direct BAR1 P2P (72 or 96 GB)
ECC_BAND_MIB = 1024                          # how far memory.total may sit from the profile's value for its ECC mode

# The PRO cards the GPU 3 role accepts. Usable totals are (A) from the vendor's capacity less the ECC carve-out:
# the PRO 6000 values are the brief's ~91.7 GiB (ECC on) and ~95.5 GiB (ECC off); the PRO 5000 keeps the earlier
# 72 GiB nominal and is not checked against an ECC value until a card is captured.
PROFILES = {
    "pro6000": {"label": "PRO 6000", "match": "PRO 6000", "gb": 96, "sms": 188, "min_total_mib": 90 * 1024,
                "ecc_on_mib": round(91.7 * 1024), "ecc_off_mib": round(95.5 * 1024)},
    "pro5000": {"label": "PRO 5000", "match": "PRO 5000", "gb": 72, "sms": None, "min_total_mib": 65536,
                "ecc_on_mib": None, "ecc_off_mib": 72 * 1024},
}
PRO_NAME = PROFILES["pro5000"]["match"]      # kept for callers of the earlier single-card version
PRO_MIN_TOTAL_MIB = PROFILES["pro5000"]["min_total_mib"]
POWER_CAP_W = 250.0                          # every card ran under a 250 W limit (docs, review/serving-path)

# ---------------------------------------------------------------- (C) measured at 139,264 cells
# UBATCH=1024, TIER_B=6, policy 2, Fable K1, DFlash draft on GPU 3 at reserve 6150 (the stage-k11b 6150 run;
# review/kimi-stage-k12-stack-check/budget.json). Per rank 0..3, on the 24 GB rig.
MEASURED = {
    "ctx": 139264,
    "total_mib": [24564, 24564, 24576, 24576],
    "arena_available_mib": [11112, 11380, 11692, 9312],
    "kv_mib": [765 + 170, 918 + 204, 918 + 204, 1071 + 238],       # both KV buffers
    "compute_mib": [1492.02, 1548.41, 1682.42, 1738.43],
    "reserve_mib": [2750, 1650, 3040, 6150],
    "lowest_free_mib": [1774, 642, 838, 698],                       # lease guard (0-2); worst observed (3)
    "hot_slots": [1029, 1198, 1065, 389],
    "frozen_full": 2884,
    "projector_rank": 2,
}
RECORD_B = 8515584                           # one full IQ2 expert record (B, k31 backend)
RECORDS = 92 * 616
PAYLOAD_CAP_B = 427 * GIB                    # (B) k31_strata_fable max_cold_payload
FLOOR_MIB = 512                              # card free floor (lease guard and engine)
MM_FLOOR_MIB = {0: 2350, 2: 3040}            # (B) launcher multimodal floors, projector on rank 2
LAUNCHER_MAX_RESERVE_MIB = 98304             # (B) launch.sh refuses a larger K31_STRATA_RESERVE_GPU<n>_MB
SLOT_PLAN_MAX_RANK_SLOTS = 4096              # (B) k31_hetero_slot_override.hpp kMaxRankSlots
SM86_CUSHION_MIB = 100
PRO_CUSHION_MIB = 1024                       # unmeasured architecture: context, cuBLAS workspace, lazy modules
PRO_NOMINAL_TOTAL_MIB = 72 * 1024            # used only when no live total is given (PRO 5000)


def nominal_total_mib(profile):
    """The planning total when no live memory.total is captured: the smaller, ECC-on value where one is known."""
    p = PROFILES[profile]
    return p["ecc_on_mib"] or p["ecc_off_mib"]

QUERY = ("index,pci.bus_id,name,uuid,compute_cap,memory.total,driver_version,power.limit,enforced.power.limit,"
         "power.default_limit,power.max_limit,ecc.mode.current,pcie.link.gen.max,pcie.link.width.current,"
         "pcie.link.width.max")
FIELDS = QUERY.split(",")
FILES = {"gpus": "gpus.csv", "memory": "memory.txt", "topo": "topo.txt", "p2p_r": "p2p_read.txt", "p2p_w": "p2p_write.txt",
         "kmsg": "dmesg.txt", "nv_params": "nvidia_params.txt"}
XID = re.compile(r"NVRM: Xid\b")
UNLOCK = re.compile(r"gpu_unlock", re.IGNORECASE)

# PCIe Relaxed Ordering: the nvidia module sets the attribute on the GPU's own PCIe writes only when
# NVreg_EnablePCIERelaxedOrderingMode=1. The live value is in the driver's params file. Recommended, not required.
NV_PARAMS = "/proc/driver/nvidia/params"
RO_KEY = "EnablePCIERelaxedOrderingMode"
RO_CONF = "/etc/modprobe.d/nvidia-relaxed-ordering.conf"
RO_OPTION = "options nvidia NVreg_EnablePCIERelaxedOrderingMode=1"
RO_FIX = f'fix: put "{RO_OPTION}" in {RO_CONF}, then reboot (rebuild the initramfs first if it loads nvidia)'


# ---------------------------------------------------------------- capture (live)
def run(cmd):
    try:
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        return done.returncode, done.stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, f"{type(e).__name__}: {e}\n"


def sysfs_bdf(bus_id):
    """nvidia-smi '00000000:C1:00.0' -> sysfs '0000:c1:00.0'."""
    dom, rest = bus_id.split(":", 1)
    return f"{int(dom, 16) & 0xFFFF:04x}:{rest.lower()}"


def capture(out, fatbins, sysfs_root="/sys/bus/pci/devices", nv_params=NV_PARAMS):
    out.mkdir(parents=True, exist_ok=True)
    cmds = {"gpus": ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
            "memory": ["nvidia-smi", "-q", "-d", "MEMORY"], "topo": ["nvidia-smi", "topo", "-m"],
            "p2p_r": ["nvidia-smi", "topo", "-p2p", "r"], "p2p_w": ["nvidia-smi", "topo", "-p2p", "w"]}
    for key, cmd in cmds.items():
        rc, text = run(cmd)
        (out / FILES[key]).write_text(text if rc == 0 else f"# command failed rc={rc}: {' '.join(cmd)}\n{text}")
    # The kernel log since boot, for Xid and gpu_unlock lines. dmesg may be restricted; the journal is the fallback.
    tries = (["dmesg", "--ctime"], ["journalctl", "-k", "-b", "--no-pager", "-q"])
    for i, cmd in enumerate(tries):
        rc, text = run(cmd)
        if rc == 0 and text.strip():
            (out / FILES["kmsg"]).write_text(text)
            break
        if i == len(tries) - 1:
            (out / FILES["kmsg"]).write_text(f"# command failed rc={rc}: {' '.join(cmd)}\n{text}")
    # The loaded nvidia module's parameters (a world-readable procfs file; no CUDA context).
    try:
        (out / FILES["nv_params"]).write_text(Path(nv_params).read_text())
    except OSError as e:
        (out / FILES["nv_params"]).write_text(f"# unreadable: {e}\n")
    aer = out / "aer"
    aer.mkdir(exist_ok=True)
    for row in parse_gpus((out / FILES["gpus"]).read_text())[0]:
        bdf = sysfs_bdf(row["pci.bus_id"])
        for kind in ("correctable", "nonfatal", "fatal"):
            src = Path(sysfs_root) / bdf / f"aer_dev_{kind}"
            try:
                (aer / f"{bdf}.{kind}").write_text(src.read_text())
            except OSError as e:
                (aer / f"{bdf}.{kind}").write_text(f"# unreadable: {e}\n")
    for i, fb in enumerate(fatbins):
        rc, text = run(["cuobjdump", "--list-elf", str(fb)])
        (out / f"fatbin-{i}.txt").write_text(f"# {Path(fb).name} rc={rc}\n{text}")


# ---------------------------------------------------------------- parsers
def parse_gpus(text):
    rows, errors = [], []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            if line.startswith("# command failed"):
                errors.append(line)
            continue
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != len(FIELDS):
            errors.append(f"unexpected nvidia-smi line: {line!r}")
            continue
        rows.append(dict(zip(FIELDS, cells)))
    return rows, errors


def bus_of(bus_id):
    """'00000000:C1:00.0' -> 'C1'."""
    parts = bus_id.split(":")
    return parts[-2].upper() if len(parts) >= 2 else bus_id.upper()


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_bar1(text):
    """nvidia-smi -q -d MEMORY -> {bus: BAR1 total MiB}."""
    out, bus, in_bar1 = {}, None, False
    for line in text.splitlines():
        m = re.match(r"^GPU ([0-9A-Fa-f]+:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9])\s*$", line)
        if m:
            bus, in_bar1 = bus_of(m.group(1)), False
            continue
        if re.match(r"^\s+BAR1 Memory Usage\s*$", line):
            in_bar1 = True
            continue
        if in_bar1 and bus:
            t = re.match(r"^\s+Total\s*:\s*(\d+)\s*MiB", line)
            if t:
                out[bus] = int(t.group(1))
                in_bar1 = False
            elif re.match(r"^\s{4}\S", line):     # the next sub-section
                in_bar1 = False
    return out


def parse_matrix(text):
    """nvidia-smi topo -m / topo -p2p r|w -> {(i, j): label} over GPU rows and columns."""
    header, cells = None, {}
    for line in text.splitlines():
        toks = line.split()
        if not toks:
            continue
        if header is None and toks[0].startswith("GPU") and all(re.fullmatch(r"GPU\d+", t) for t in toks[:2]):
            header = [int(t[3:]) for t in toks if re.fullmatch(r"GPU\d+", t)]
            continue
        if header is not None and re.fullmatch(r"GPU\d+", toks[0]):
            i = int(toks[0][3:])
            for j, label in zip(header, toks[1:1 + len(header)]):
                cells[(i, j)] = label
    return header or [], cells


def parse_aer(text):
    if text.startswith("# unreadable"):
        return None
    vals = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            vals[parts[0]] = int(parts[1])
    total = next((v for k, v in vals.items() if k.startswith("TOTAL_")), sum(vals.values()))
    return total, vals


def parse_nv_params(text):
    """/proc/driver/nvidia/params -> {name: value}; 'Key: 1' and 'Key: "text"' lines, quotes removed."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*:\s*(.*?)\s*$", line)
        if m:
            out[m.group(1)] = m.group(2).strip('"')
    return out


def parse_elf_list(text):
    return sorted(set(re.findall(r"\.(sm_\d+[a-z]?)\.cubin", text)))


# ---------------------------------------------------------------- the VRAM budget at a new context (A)
def ceil10(x):
    return int(math.ceil(x / 10.0)) * 10


def plan_budget(ctx=163840, pro_total_mib=None, projector_on_pro=False, sm86_cushion=SM86_CUSHION_MIB,
                pro_cushion=PRO_CUSHION_MIB, m=MEASURED, profile="pro5000"):
    """Arena reserves and hot slots per rank at `ctx`, the PRO card (`profile`) at rank 3. Conservative (A) model:
    KV grows with the context; compute buffers are taken to grow with it too (an upper bound); what each card
    used out of its reserve after the arena was sized (reserve - lowest free) is scaled by the same factor.
    The PRO card carries what the 3090 at rank 3 carried outside its arena, plus a cushion for the new card."""
    f = ctx / m["ctx"]
    total3 = pro_total_mib if pro_total_mib else nominal_total_mib(profile)
    consumed = [r - low for r, low in zip(m["reserve_mib"], m["lowest_free_mib"])]
    # The projector's share: what its card used beyond the mean of the two cards with neither model.
    projector_mib = consumed[m["projector_rank"]] - (consumed[0] + consumed[1]) / 2
    projector = 3 if projector_on_pro else m["projector_rank"]
    rows = []
    for g in range(4):
        grow = (m["kv_mib"][g] + m["compute_mib"][g]) * (f - 1)
        # What the card uses out of its reserve at ctx: the measured use scaled, the projector moved if asked.
        use = consumed[g] * f
        if g == m["projector_rank"] and projector != g:
            use -= projector_mib
        if g == 3 and projector == 3:
            use += projector_mib
        if g < 3:
            total = m["total_mib"][g]
            available = m["arena_available_mib"][g] - grow
            keep = m["reserve_mib"][g] if g != m["projector_rank"] or projector == g else 0   # never below today's
            floor = MM_FLOOR_MIB.get(g, 0) if (g != m["projector_rank"] or projector == g) else 0
            reserve = max(keep, floor, ceil10(use + FLOOR_MIB + sm86_cushion))
        else:
            total = total3
            outside = m["total_mib"][3] - m["arena_available_mib"][3]          # model share, KV, RS, compute, context
            available = total - outside - grow
            reserve = max(m["reserve_mib"][3], ceil10(use + FLOOR_MIB + pro_cushion))
        slots = int(max(0.0, available - reserve) * MIB // RECORD_B)
        rows.append({"rank": g, "total_mib": total, "arena_available_mib": round(available, 1), "reserve_mib": reserve,
                     "hot_slots": slots, "hot_slots_now": m["hot_slots"][g], "growth_mib": round(grow, 1),
                     "use_mib": round(use, 1), "projected_low_free_mib": round(reserve - use, 1)})
    total_slots = sum(r["hot_slots"] for r in rows)
    full_fraction = m["frozen_full"] / sum(m["hot_slots"])
    frozen_est = int(total_slots * full_fraction)
    payload = (RECORDS - frozen_est) * RECORD_B
    return {"ctx": ctx, "factor": round(f, 6), "profile": profile, "pro_total_mib": total3, "pro_total_source": "live" if pro_total_mib else "nominal",
            "projector_on_pro": projector_on_pro, "projector_mib": round(projector_mib, 1), "ranks": rows,
            "total_hot_slots": total_slots, "extra_hot_slots": total_slots - sum(m["hot_slots"]),
            "pro_extra_slots": rows[3]["hot_slots"] - m["hot_slots"][3],
            "frozen_full_estimate": frozen_est, "payload_gib_estimate": round(payload / GIB, 2),
            "payload_margin_records_estimate": (PAYLOAD_CAP_B - payload) // RECORD_B}


def env_text(plan):
    r = [x["reserve_mib"] for x in plan["ranks"]]
    lines = [
        f"# kimi-pro5000-preflight: -c {plan['ctx']} with the RTX {PROFILES[plan['profile']]['label']} in the GPU 3 role (A plan, default off).",
        f"# Reserves from the 139,264-cell 6150 run scaled to {plan['ctx']} cells; {PROFILES[plan['profile']]['label']} total {plan['pro_total_mib']} MiB"
        f" ({plan['pro_total_source']}). Hot slots {'/'.join(str(x['hot_slots']) for x in plan['ranks'])}.",
        "# Use: set -a; . this.env.sh; set +a; then launch.sh, with the caller's teardown marker (policy 2).",
        "# No K31_STRATA_HETERO_SLOT_PLAN: a plan holds at most 4096 slots a rank; the uniform arena sizes GPU 3.",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        f"CTX_PER_AGENT={plan['ctx']}",
        "N_PARALLEL=1",
        "UBATCH_SIZE=1024",
        "K31_STRATA_TIER_B_STRIPES=6",
        "K31_STRATA_FABLE_K1=1",
        "K31_GPU_HEADLESS=1",
        "K31_STRATA_RESERVE_POLICY=2",
    ] + [f"K31_STRATA_RESERVE_GPU{g}_MB={v}" for g, v in enumerate(r)] + [
        "K31_STRATA_PIN_GIB=428",
        "K31_STRATA_PAYLOAD_CAP_FROM_PIN=0",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- checks
class Report:
    def __init__(self):
        self.rows = []

    def add(self, name, status, detail=""):
        self.rows.append({"check": name, "status": status, "detail": detail})

    @property
    def failed(self):
        return [r for r in self.rows if r["status"] == "FAIL"]


def load_audit():
    spec = importlib.util.spec_from_file_location("kimi_device_order_audit", HERE / "kimi-device-order-audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate(src, args):
    rep = Report()
    read = lambda key: (src / FILES[key]).read_text() if (src / FILES[key]).exists() else ""

    # 1. Device order, in the caller's environment and in the repository's launchers.
    order = args.caller_device_order
    if order == "PCI_BUS_ID":
        rep.add("CUDA_DEVICE_ORDER in the caller", "PASS", "PCI_BUS_ID")
    elif not order:
        rep.add("CUDA_DEVICE_ORDER in the caller", "WARN", "unset: launch.sh, live-arm.sh and the lease gate pin it; "
                "set it in every unit and shell that starts CUDA work")
    else:
        rep.add("CUDA_DEVICE_ORDER in the caller", "FAIL", f"{order!r}: must be PCI_BUS_ID")
    if not args.skip_repo_audit:
        audit = load_audit()
        bad = audit.failures(audit.audit(), [""])
        rep.add("repository launchers pin PCI_BUS_ID", "FAIL" if bad else "PASS",
                ", ".join(r["path"] for r in bad) or "kimi-device-order-audit.py: none missing")

    # 1b. PCIe Relaxed Ordering in the nvidia driver: recommended for P2P collectives and H2D copies. WARN only.
    ro_check = "PCIe Relaxed Ordering in the nvidia driver"
    ppath = src / FILES["nv_params"]
    if not ppath.exists():
        rep.add(ro_check, "SKIP", f"no {FILES['nv_params']} in the folder (captured before this check existed)")
    else:
        ptext = ppath.read_text(errors="replace")
        value = None if ptext.startswith("# unreadable") else parse_nv_params(ptext).get(RO_KEY)
        if value == "1":
            rep.add(ro_check, "PASS", f"{RO_KEY}: 1")
        elif ptext.startswith("# unreadable"):
            rep.add(ro_check, "WARN", f"{NV_PARAMS} was unreadable (nvidia module not loaded?); {RO_FIX}")
        elif value is None:
            rep.add(ro_check, "WARN", f"{RO_KEY} is not in {NV_PARAMS} (driver too old?); {RO_FIX}")
        else:
            rep.add(ro_check, "WARN", f"{RO_KEY}: {value}, want 1; {RO_FIX}")

    # 2. Inventory: bus to rank mapping, which card holds the GPU 3 role, one driver.
    gpus, errors = parse_gpus(read("gpus"))
    if errors or not gpus:
        rep.add("nvidia-smi inventory", "FAIL", "; ".join(errors) or "no GPU rows")
        return rep, gpus, None
    buses = [bus_of(g["pci.bus_id"]) for g in gpus]
    idx = [int(g["index"]) for g in gpus]
    want = [b.upper() for b in args.buses]
    ok = buses == want and idx == list(range(len(want)))
    rep.add("PCI bus to rank mapping", "PASS" if ok else "FAIL",
            " ".join(f"{i}:{b}" for i, b in zip(idx, buses)) + ("" if ok else f" (want {' '.join(want)})"))
    # Which PRO card: the one asked for, or (auto) the one the inventory shows.
    found = {k for k, prof in PROFILES.items() for g in gpus if prof["match"] in g["name"]}
    if args.expected_gpu != "auto":
        profile = args.expected_gpu
    elif len(found) == 1:
        profile = found.pop()
    else:
        profile = "pro6000"                                   # the primary target names the failure below
    prof = PROFILES[profile]
    label = prof["label"]
    is_pro = lambda g: any(q["match"] in g["name"] for q in PROFILES.values())
    rep.add("expected PRO card", "PASS",
            f"{label} ({args.expected_gpu}); {prof['gb']} GB" + (f", {prof['sms']} SMs (not readable by nvidia-smi)" if prof["sms"] else ""))
    pro = [g for g in gpus if prof["match"] in g["name"]]
    wrong = [g for g in gpus if is_pro(g) and prof["match"] not in g["name"]]
    role = args.gpu3_bus.upper()
    if wrong:
        rep.add(f"no other PRO card than the RTX {label}", "FAIL", ", ".join(f"{bus_of(g['pci.bus_id'])} {g['name']}" for g in wrong))
    if len(pro) != 1:
        rep.add(f"the RTX {label} is present once", "FAIL", f"{len(pro)} cards named *{prof['match']}*")
    else:
        p = pro[0]
        where = bus_of(p["pci.bus_id"])
        rank = want.index(where) if where in want else -1
        rep.add(f"the RTX {label} holds the GPU 3 role", "PASS" if where == role and rank == 3 else "FAIL",
                f"bus {where}, rank {rank}; the draft, reserve and slot plan put the large card at rank 3 (bus {role})")
        cc, tot = p["compute_cap"], num(p["memory.total"]) or 0
        rep.add(f"RTX {label} is SM 12.0 with about {prof['gb']} GB",
                "PASS" if cc == PRO_CC and tot >= prof["min_total_mib"] else "FAIL",
                f"{p['name']}: compute_cap {cc}, memory.total {tot:.0f} MiB (need >= {prof['min_total_mib']})")
        # ECC: the mode decides the usable memory, and a change takes a reboot. Record it, and check that the total
        # matches the mode where the profile knows the value.
        ecc = p["ecc.mode.current"]
        on = ecc.strip().lower() == "enabled"
        expect = prof["ecc_on_mib"] if on else prof["ecc_off_mib"]
        if expect is None or ecc.strip().lower() not in ("enabled", "disabled"):
            rep.add(f"RTX {label} ECC mode and usable memory", "WARN" if ecc.strip().lower() not in ("enabled", "disabled") else "PASS",
                    f"ECC {ecc}, memory.total {tot:.0f} MiB (no reference value for this mode)")
        else:
            close = abs(tot - expect) <= ECC_BAND_MIB
            rep.add(f"RTX {label} ECC mode and usable memory", "PASS" if close else "WARN",
                    f"ECC {ecc}, memory.total {tot:.0f} MiB, expected about {expect} MiB with ECC {'on' if on else 'off'}"
                    + ("" if close else "; plan with the live total and recheck the ECC mode (a change takes a reboot)"))
    others = [g for g in gpus if not is_pro(g)]
    bad = [g for g in others if g["compute_cap"] != SM86_CC or (num(g["memory.total"]) or 0) > SM86_MAX_TOTAL_MIB]
    rep.add("the other cards are 24 GB SM 8.6", "FAIL" if bad or len(others) != 3 else "PASS",
            ", ".join(f"{bus_of(g['pci.bus_id'])} {g['name']} cc {g['compute_cap']}" for g in others))
    drivers = sorted({g["driver_version"] for g in gpus})
    rep.add("one driver for all cards", "PASS" if len(drivers) == 1 else "FAIL", ", ".join(drivers))

    # 3. ReBAR: BAR1 covers each card, and at least 128 GiB on the 72 GB card.
    bar1 = parse_bar1(read("memory"))
    for g in gpus:
        b = bus_of(g["pci.bus_id"])
        size, tot = bar1.get(b), num(g["memory.total"]) or 0
        need = PRO_MIN_BAR1_MIB if is_pro(g) else tot
        rep.add(f"BAR1 on {b}", "FAIL" if size is None or size < need else "PASS",
                f"{size} MiB, need >= {need:.0f} MiB" if size is not None else "no BAR1 total in nvidia-smi -q -d MEMORY")

    # 4. Topology and P2P, every ordered pair.
    n = len(gpus)
    head, topo = parse_matrix(read("topo"))
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    missing = [p for p in pairs if p not in topo]
    labels = sorted({topo[p] for p in pairs if p in topo})
    rep.add("nvidia-smi topo -m covers every pair", "FAIL" if missing or head != list(range(n)) else "PASS",
            f"links {', '.join(labels)}" + (f"; missing {missing}" if missing else ""))
    if "SYS" in labels:
        rep.add("no pair crosses sockets (SYS)", "WARN", "a SYS link on a one-socket board is unexpected; check BIOS NPS and slots")
    for key, what in (("p2p_r", "read"), ("p2p_w", "write")):
        _, mat = parse_matrix(read(key))
        not_ok = sorted(f"{i}->{j}:{mat.get((i, j), 'missing')}" for i, j in pairs if mat.get((i, j)) != "OK")
        rep.add(f"P2P {what} on every pair", "FAIL" if not_ok else "PASS",
                (", ".join(not_ok) + "; the BAR1 collectives need P2P, host staging is the fallback") if not_ok
                else f"{len(pairs)} ordered pairs OK")

    # 5. AER counters.
    for g in gpus:
        bdf = sysfs_bdf(g["pci.bus_id"])
        got = {}
        for kind in ("correctable", "nonfatal", "fatal"):
            f = src / "aer" / f"{bdf}.{kind}"
            got[kind] = parse_aer(f.read_text()) if f.exists() else None
        if any(v is None for v in got.values()):
            rep.add(f"AER on {bus_of(g['pci.bus_id'])}", "WARN", "counters unreadable (AER off or no sysfs files)")
            continue
        unc = got["nonfatal"][0] + got["fatal"][0]
        cor = got["correctable"][0]
        rep.add(f"AER on {bus_of(g['pci.bus_id'])}", "FAIL" if unc else ("WARN" if cor else "PASS"),
                f"uncorrectable {unc}, correctable {cor}")

    # 5b. Kernel log: any NVRM Xid since boot fails; gpu_unlock lines are listed for review.
    kpath = src / FILES["kmsg"]
    if not kpath.exists():
        rep.add("kernel log: no NVRM Xid", "SKIP", "no dmesg.txt in the folder (captured before this check existed)")
    else:
        ktext = kpath.read_text(errors="replace")
        if ktext.startswith("# command failed"):
            rep.add("kernel log: no NVRM Xid", "WARN", "dmesg and journalctl -k were unreadable; run the capture with access to the kernel log")
        else:
            xid = [l.strip() for l in ktext.splitlines() if XID.search(l)]
            rep.add("kernel log: no NVRM Xid", "FAIL" if xid else "PASS",
                    (f"{len(xid)} Xid lines, first: {xid[0][:160]}") if xid else "none since boot")
            unl = [l.strip() for l in ktext.splitlines() if UNLOCK.search(l)]
            rep.add("kernel log: gpu_unlock lines", "WARN" if unl else "PASS",
                    (f"{len(unl)} lines, first: {unl[0][:160]}; read them before the first load") if unl else "none")

    # 6. Power limits.
    caps = dict(args.power_cap or [])
    for g in gpus:
        b = bus_of(g["pci.bus_id"])
        cap = caps.get(b, args.default_power_cap_w)
        lim = num(g["enforced.power.limit"])
        rep.add(f"power limit on {b}", "FAIL" if lim is None or lim > cap + 0.5 else "PASS",
                f"enforced {g['enforced.power.limit']} W, cap {cap:.0f} W (default {g['power.default_limit']}, max {g['power.max_limit']})")
    rep.add("ECC mode recorded", "PASS", ", ".join(f"{bus_of(g['pci.bus_id'])}:{g['ecc.mode.current']}" for g in gpus))
    narrow = [f"{bus_of(g['pci.bus_id'])} x{g['pcie.link.width.current']}" for g in gpus if g["pcie.link.width.current"] != g["pcie.link.width.max"]]
    rep.add("PCIe link width at its maximum", "WARN" if narrow else "PASS",
            ", ".join(narrow) or ", ".join(f"{bus_of(g['pci.bus_id'])} x{g['pcie.link.width.current']} gen{g['pcie.link.gen.max']}" for g in gpus))

    # 7. Fatbins: real images for both architectures (no PTX JIT on the PRO card).
    fb = sorted(src.glob("fatbin-*.txt"))
    if not fb:
        rep.add("fatbins carry sm_86 and sm_120", "SKIP", "no --fatbin given")
    for f in fb:
        text = f.read_text()
        first = text.splitlines()[0] if text else ""
        name = first[2:].rsplit(" rc=", 1)[0] if first.startswith("# ") else f.name
        archs = parse_elf_list(text)
        has = "sm_86" in archs and any(a.startswith("sm_120") for a in archs)
        rep.add(f"fatbin {name} has sm_86 and sm_120", "PASS" if has else "FAIL", ", ".join(archs) or "no cubin listed")

    # 8. The budget at -c CTX.
    tot = num(pro[0]["memory.total"]) if len(pro) == 1 else None
    plan = plan_budget(args.ctx, tot, args.projector_on_pro, profile=profile)
    low = [r for r in plan["ranks"] if r["projected_low_free_mib"] < FLOOR_MIB]
    big = [r for r in plan["ranks"] if r["reserve_mib"] > LAUNCHER_MAX_RESERVE_MIB]
    rep.add(f"VRAM budget at -c {args.ctx}", "FAIL" if low or big or plan["payload_margin_records_estimate"] < 0 else "PASS",
            f"reserves {'/'.join(str(r['reserve_mib']) for r in plan['ranks'])} MiB, hot slots "
            f"{'/'.join(str(r['hot_slots']) for r in plan['ranks'])} (+{plan['extra_hot_slots']}), payload ~{plan['payload_gib_estimate']} GiB")
    if plan["ranks"][3]["hot_slots"] > SLOT_PLAN_MAX_RANK_SLOTS:
        rep.add("GPU 3 slots fit a hetero slot plan", "WARN",
                f"{plan['ranks'][3]['hot_slots']} > {SLOT_PLAN_MAX_RANK_SLOTS} (kMaxRankSlots): run without K31_STRATA_HETERO_SLOT_PLAN")
    if args.projector_on_pro:
        rep.add(f"projector on the RTX {label} needs a launcher change", "WARN",
                "launch.sh sets MMPROJ_DEVICE=CUDA2 for four ranks and has no override yet")
    return rep, gpus, plan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--from", dest="src", type=Path, help="a captured folder (offline)")
    src.add_argument("--capture", type=Path, help="capture nvidia-smi and sysfs outputs into this folder, then check")
    ap.add_argument("--caller-device-order", default=os.environ.get("CUDA_DEVICE_ORDER", ""),
                    help="the caller's CUDA_DEVICE_ORDER (the .sh wrapper passes it)")
    ap.add_argument("--buses", nargs=4, default=BUSES, metavar="BUS", help="PCI bus of ranks 0..3 (default 01 46 81 C1)")
    ap.add_argument("--gpu3-bus", default=GPU3_ROLE_BUS, help="bus of the card that takes the GPU 3 role (default C1)")
    ap.add_argument("--expected-gpu", choices=["auto", *PROFILES], default="auto",
                    help="the PRO card in the GPU 3 role: pro6000 (96 GB, primary), pro5000 (72 GB), or auto (default)")
    ap.add_argument("--fatbin", action="append", default=[], help="a binary or library to list with cuobjdump (capture only)")
    ap.add_argument("--default-power-cap-w", type=float, default=POWER_CAP_W)
    ap.add_argument("--power-cap", action="append", type=lambda s: (s.split("=")[0].upper(), float(s.split("=")[1])),
                    metavar="BUS=W", help="a per-card power cap, e.g. C1=300")
    ap.add_argument("--ctx", type=int, default=163840)
    ap.add_argument("--projector-on-pro", action="store_true", help="plan with the projector moved to GPU 3")
    ap.add_argument("--skip-repo-audit", action="store_true")
    ap.add_argument("--json", type=Path, help="write the report and the plan as JSON")
    ap.add_argument("--env-out", type=Path, help="write the planned env file (default off; nothing sources it)")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""       # nothing here may open a CUDA context
    if a.capture:
        capture(a.capture, a.fatbin)
        a.src = a.capture
    rep, gpus, plan = evaluate(a.src, a)
    width = max(len(r["check"]) for r in rep.rows)
    for r in rep.rows:
        print(f"{r['status']:<4}  {r['check']:<{width}}  {r['detail']}")
    if plan:
        print(f"\nplan at -c {plan['ctx']} (A, {PROFILES[plan['profile']]['label']} total {plan['pro_total_mib']} MiB {plan['pro_total_source']}):")
        print("rank  total  arena-avail  reserve  hot-slots (now)  projected-low-free")
        for r in plan["ranks"]:
            print(f"{r['rank']:>4} {r['total_mib']:>6.0f} {r['arena_available_mib']:>12.1f} {r['reserve_mib']:>8} "
                  f"{r['hot_slots']:>10} ({r['hot_slots_now']:>4}) {r['projected_low_free_mib']:>18.1f}")
        if a.env_out:
            a.env_out.write_text(env_text(plan))
    if a.json:
        a.json.write_text(json.dumps({"checks": rep.rows, "gpus": gpus, "plan": plan}, indent=1) + "\n")
    verdict = "FAIL" if rep.failed else "PASS"
    print(f"\npreflight: {verdict} ({len(rep.failed)} failed, {sum(r['status'] == 'WARN' for r in rep.rows)} warnings)")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
