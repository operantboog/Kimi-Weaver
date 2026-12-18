"""Offline tests of kimi-pro5000-preflight.{sh,py}. No GPU: every nvidia-smi and sysfs output is a synthetic fixture.

The fixtures describe the planned rigs (RTX 3090 / 3090 Ti on buses 01, 46, 81 and an RTX PRO 5000 or RTX PRO 6000
on C1).
Their values are made up for the test, not read from a card.
"""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO = SCRIPTS.parents[1]
PY = SCRIPTS / "kimi-pro5000-preflight.py"
SH = SCRIPTS / "kimi-pro5000-preflight.sh"
ENV = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"}


def load():
    spec = importlib.util.spec_from_file_location("kimi_pro5000_preflight", PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CARDS = [  # bus, name, cc, total MiB, enforced W
    ("01", "NVIDIA GeForce RTX 3090 Ti", "8.6", 24564, "250.00"),
    ("46", "NVIDIA GeForce RTX 3090 Ti", "8.6", 24564, "250.00"),
    ("81", "NVIDIA GeForce RTX 3090", "8.6", 24576, "250.00"),
    ("C1", "NVIDIA RTX PRO 5000 Blackwell", "12.0", 73728, "250.00"),
]
PRO6000 = ("C1", "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", "12.0", 93901, "250.00")
CARDS6 = CARDS[:3] + [PRO6000]


def gpus_csv(cards=CARDS, driver=("595.00.00",) * 4, ecc_pro="Enabled"):
    rows = []
    for i, (bus, name, cc, total, watts) in enumerate(cards):
        ecc = ecc_pro if "PRO" in name else "[N/A]"
        rows.append(f"{i}, 00000000:{bus}:00.0, {name}, GPU-{i:08d}-0000-0000-0000-000000000000, {cc}, {total}, "
                    f"{driver[i]}, {watts}, {watts}, 300.00, 450.00, {ecc}, 4, 16, 16")
    return "\n".join(rows) + "\n"


def memory_txt(bar1=(32768, 32768, 32768, 131072), cards=CARDS):
    out = ["==============NVSMI LOG==============", "", "Driver Version                            : 595.00.00", "",
           "Attached GPUs                             : 4"]
    for (bus, _, _, total, _), b in zip(cards, bar1):
        out += [f"GPU 00000000:{bus}:00.0", "    FB Memory Usage", f"        Total                             : {total} MiB",
                "        Reserved                          : 300 MiB", "        Used                              : 1 MiB",
                "    BAR1 Memory Usage", f"        Total                             : {b} MiB",
                "        Used                              : 1 MiB", "    Conf Compute Protected Memory Usage",
                "        Total                             : 0 MiB", ""]
    return "\n".join(out) + "\n"


def matrix(cell, extra_cols=""):
    head = "\t" + "\t".join(f"GPU{j}" for j in range(4)) + extra_cols
    rows = [head]
    for i in range(4):
        rows.append(f"GPU{i}\t" + "\t".join("X" if i == j else cell(i, j) for j in range(4)) + ("\t0-31\t0\t\tN/A" if extra_cols else ""))
    return "\n".join(rows) + "\n\nLegend:\n\n  X    = Self\n  OK   = Status Ok\n"


AER = {"correctable": "RxErr 0\nBadTLP 0\nBadDLLP 0\nRollover 0\nTimeout 0\nNonFatalErr 0\nCorrIntErr 0\nHeaderOF 0\nTOTAL_ERR_COR {n}\n",
       "nonfatal": "Undefined 0\nDLP 0\nSDES 0\nTLP 0\nFCP 0\nCmpltTO 0\nTOTAL_ERR_NONFATAL {n}\n",
       "fatal": "Undefined 0\nDLP 0\nSDES 0\nTLP 0\nFCP 0\nCmpltTO 0\nTOTAL_ERR_FATAL {n}\n"}


KMSG_CLEAN = "[Wed Dec 17 10:00:00 2026] nvidia: loading out-of-tree module taints kernel.\n" \
             "[Wed Dec 17 10:00:01 2026] NVRM: loading NVIDIA UNIX Open Kernel Module for x86_64  595.00.00\n"


def nv_params(ro="1"):
    """A /proc/driver/nvidia/params excerpt; ro=None leaves the Relaxed Ordering line out."""
    lines = ["ResmanDebugLevel: 4294967295", "EnableMSI: 1", "NvLinkDisable: 0", "RegisterPCIDriver: 1"]
    if ro is not None:
        lines.append(f"EnablePCIERelaxedOrderingMode: {ro}")
    lines += ["EnableResizableBar: 1", 'RegistryDwords: ""', 'TemporaryFilePath: "/var"']
    return "\n".join(lines) + "\n"


def fixture(root, cards=CARDS, bar1=(32768, 32768, 32768, 131072), p2p_w=lambda i, j: "OK", aer=None, fatbins=(),
            driver=("595.00.00",) * 4, ecc_pro="Enabled", kmsg=KMSG_CLEAN, params=nv_params()):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "gpus.csv").write_text(gpus_csv(cards, driver, ecc_pro))
    if kmsg is not None:
        (root / "dmesg.txt").write_text(kmsg)
    if params is not None:
        (root / "nvidia_params.txt").write_text(params)
    (root / "memory.txt").write_text(memory_txt(bar1, cards))
    (root / "topo.txt").write_text(matrix(lambda i, j: "NODE", "\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID"))
    (root / "p2p_read.txt").write_text(matrix(lambda i, j: "OK"))
    (root / "p2p_write.txt").write_text(matrix(p2p_w))
    (root / "aer").mkdir(exist_ok=True)
    for bus, *_ in cards:
        for kind, text in AER.items():
            n = (aer or {}).get((bus, kind), 0)
            (root / "aer" / f"0000:{bus.lower()}:00.0.{kind}").write_text(text.format(n=n))
    for i, archs in enumerate(fatbins):
        (root / f"fatbin-{i}.txt").write_text(f"# libggml-cuda.so rc=0\n" + "".join(
            f"ELF file    {k + 1}: libggml-cuda.{k + 1}.{a}.cubin\n" for k, a in enumerate(archs)))
    return root


def run_py(src, *extra, order="PCI_BUS_ID"):
    done = subprocess.run([sys.executable, "-B", str(PY), "--from", str(src), "--caller-device-order", order, *extra],
                          env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    return done.returncode, done.stdout


def status(out, check):
    for line in out.splitlines():
        if check in line:
            return line.split()[0]
    return None


class Preflight(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="pro5000-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_planned_rig_passes(self):
        src = fixture(self.tmp / "good", fatbins=[("sm_86", "sm_120a")])
        rc, out = run_py(src, "--json", str(self.tmp / "r.json"), "--env-out", str(self.tmp / "p.env.sh"))
        self.assertEqual(rc, 0, out)
        self.assertIn("preflight: PASS (0 failed, 1 warnings)", out)     # only: GPU 3 slots exceed a slot plan
        for check in ("PCI bus to rank mapping", "the RTX PRO 5000 holds the GPU 3 role", "BAR1 on C1", "P2P write on every pair",
                      "AER on C1", "power limit on C1", "repository launchers pin PCI_BUS_ID", "VRAM budget at -c 163840",
                      "fatbin libggml-cuda.so has sm_86 and sm_120", "PCIe Relaxed Ordering in the nvidia driver"):
            self.assertEqual(status(out, check), "PASS", check)
        self.assertEqual(status(out, "GPU 3 slots fit a hetero slot plan"), "WARN")
        report = json.loads((self.tmp / "r.json").read_text())
        plan = report["plan"]
        self.assertEqual(plan["pro_total_source"], "live")
        self.assertEqual([r["reserve_mib"] for r in plan["ranks"]], [2750, 1800, 3210, 7960])
        self.assertEqual([r["hot_slots"] for r in plan["ranks"]], [976, 1121, 983, 6152])
        self.assertEqual(plan["pro_extra_slots"], 5763)
        self.assertGreater(plan["payload_margin_records_estimate"], 0)
        env = (self.tmp / "p.env.sh").read_text()
        values = dict(line.split("=", 1) for line in env.splitlines() if line and not line.startswith("#"))
        self.assertEqual(values["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(values["CTX_PER_AGENT"], "163840")
        self.assertEqual([values[f"K31_STRATA_RESERVE_GPU{g}_MB"] for g in range(4)], ["2750", "1800", "3210", "7960"])
        self.assertNotIn("K31_STRATA_HETERO_SLOT_PLAN", values)
        self.assertTrue(all(re.fullmatch(r"[A-Z][A-Z0-9_]*", k) for k in values))
        done = subprocess.run(["bash", "-c", 'set -euo pipefail; set -a; . "$1"; set +a; echo "$K31_STRATA_RESERVE_GPU3_MB"',
                               "_", str(self.tmp / "p.env.sh")], env=ENV, stdout=subprocess.PIPE, text=True)
        self.assertEqual(done.stdout, "7960\n")

    def test_each_fault_fails_its_check(self):
        good = dict(cards=CARDS)
        swapped = [("01",) + CARDS[3][1:], CARDS[1], CARDS[2], ("C1",) + CARDS[0][1:]]   # PRO 5000 at rank 0
        cases = {
            "the RTX PRO 5000 holds the GPU 3 role": dict(cards=swapped),
            "BAR1 on C1": dict(bar1=(32768, 32768, 32768, 256)),
            "BAR1 on 46": dict(bar1=(32768, 256, 32768, 131072)),
            "P2P write on every pair": dict(p2p_w=lambda i, j: "CNS" if (i, j) == (3, 0) else "OK"),
            "AER on 81": dict(aer={("81", "fatal"): 1}),
            "one driver for all cards": dict(driver=("595.00.00",) * 3 + ("596.00.00",)),
            "power limit on C1": dict(cards=CARDS[:3] + [CARDS[3][:4] + ("300.00",)]),
            "RTX PRO 5000 is SM 12.0 with about 72 GB": dict(cards=CARDS[:3] + [("C1", CARDS[3][1], "8.6", 73728, "250.00")]),
            "PCI bus to rank mapping": dict(cards=[("02",) + CARDS[0][1:]] + list(CARDS[1:])),
        }
        for check, kw in cases.items():
            with self.subTest(check=check):
                src = fixture(self.tmp / re.sub(r"\W+", "-", check), **{**good, **kw})
                rc, out = run_py(src)
                self.assertEqual(rc, 1, out)
                self.assertEqual(status(out, check), "FAIL", out)

    def test_a_correctable_aer_count_only_warns_and_a_cap_override_passes(self):
        rc, out = run_py(fixture(self.tmp / "a", aer={("46", "correctable"): 3}))
        self.assertEqual((rc, status(out, "AER on 46")), (0, "WARN"), out)
        src = fixture(self.tmp / "b", cards=CARDS[:3] + [CARDS[3][:4] + ("300.00",)])
        rc, out = run_py(src, "--power-cap", "C1=300")
        self.assertEqual((rc, status(out, "power limit on C1")), (0, "PASS"), out)

    def test_fatbins_need_both_architectures(self):
        rc, out = run_py(fixture(self.tmp / "a", fatbins=[("sm_86",)]))
        self.assertEqual((rc, status(out, "has sm_86 and sm_120")), (1, "FAIL"), out)
        rc, out = run_py(fixture(self.tmp / "b"))
        self.assertEqual(status(out, "fatbins carry sm_86 and sm_120"), "SKIP")

    def test_device_order_in_the_caller(self):
        src = fixture(self.tmp / "g")
        rc, out = run_py(src, order="FASTEST_FIRST")
        self.assertEqual((rc, status(out, "CUDA_DEVICE_ORDER in the caller")), (1, "FAIL"))
        rc, out = run_py(src, order="")
        self.assertEqual((rc, status(out, "CUDA_DEVICE_ORDER in the caller")), (0, "WARN"))

    def test_the_wrapper_records_the_callers_order_then_pins_it(self):
        src = fixture(self.tmp / "g")
        self.assertEqual(subprocess.run(["bash", "-n", str(SH)]).returncode, 0)
        for order, rc_want, st in (("FASTEST_FIRST", 1, "FAIL"), (None, 0, "WARN"), ("PCI_BUS_ID", 0, "PASS")):
            env = dict(ENV, **({"CUDA_DEVICE_ORDER": order} if order is not None else {}))
            done = subprocess.run(["bash", str(SH), "--from", str(src)], env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, timeout=120)
            self.assertEqual((done.returncode, status(done.stdout, "CUDA_DEVICE_ORDER in the caller")), (rc_want, st), done.stdout)

    def test_a_failed_capture_fails_closed(self):
        src = self.tmp / "empty"
        src.mkdir()
        (src / "gpus.csv").write_text("# command failed rc=9: nvidia-smi --query-gpu=...\nNVIDIA-SMI has failed\n")
        rc, out = run_py(src)
        self.assertEqual((rc, status(out, "nvidia-smi inventory")), (1, "FAIL"), out)

    def test_the_pro6000_rig_passes_with_ecc_on_and_off(self):
        src = fixture(self.tmp / "p6", cards=CARDS6, fatbins=[("sm_86", "sm_120a")])
        rc, out = run_py(src, "--json", str(self.tmp / "r6.json"))
        self.assertEqual(rc, 0, out)
        for check in ("the RTX PRO 6000 holds the GPU 3 role", "RTX PRO 6000 is SM 12.0 with about 96 GB",
                      "RTX PRO 6000 ECC mode and usable memory", "BAR1 on C1", "kernel log: no NVRM Xid",
                      "kernel log: gpu_unlock lines", "expected PRO card"):
            self.assertEqual(status(out, check), "PASS", check)
        self.assertIn("188 SMs", out)
        plan = json.loads((self.tmp / "r6.json").read_text())["plan"]
        self.assertEqual((plan["profile"], plan["pro_total_mib"], plan["pro_total_source"]), ("pro6000", 93901, "live"))
        self.assertGreater(plan["ranks"][3]["hot_slots"], 4096)                       # far past a slot plan's rank cap
        self.assertEqual(status(out, "GPU 3 slots fit a hetero slot plan"), "WARN")
        off = fixture(self.tmp / "p6off", cards=CARDS[:3] + [PRO6000[:3] + (97792, "250.00")], ecc_pro="Disabled")
        rc, out = run_py(off, "--expected-gpu", "pro6000")
        self.assertEqual((rc, status(out, "RTX PRO 6000 ECC mode and usable memory")), (0, "PASS"), out)
        self.assertIn("ECC off", out)

    def test_pro6000_faults(self):
        # ECC off on the card but the total of ECC on: the plan would use the wrong total.
        rc, out = run_py(fixture(self.tmp / "m", cards=CARDS6, ecc_pro="Disabled"))
        self.assertEqual((rc, status(out, "RTX PRO 6000 ECC mode and usable memory")), (0, "WARN"), out)
        # A 72 GB card where a 96 GB card is expected, and both PRO cards at once.
        rc, out = run_py(fixture(self.tmp / "e"), "--expected-gpu", "pro6000")
        self.assertEqual((rc, status(out, "the RTX PRO 6000 is present once")), (1, "FAIL"), out)
        self.assertEqual(status(out, "no other PRO card than the RTX PRO 6000"), "FAIL", out)
        both = [("01",) + CARDS[3][1:], CARDS[1], CARDS[2], PRO6000]
        rc, out = run_py(fixture(self.tmp / "b", cards=both))
        self.assertEqual(rc, 1, out)
        self.assertEqual(status(out, "the other cards are 24 GB SM 8.6"), "FAIL", out)
        # A PRO 6000 that reports too little memory.
        rc, out = run_py(fixture(self.tmp / "s", cards=CARDS[:3] + [PRO6000[:3] + (81920, "250.00")]))
        self.assertEqual((rc, status(out, "RTX PRO 6000 is SM 12.0 with about 96 GB")), (1, "FAIL"), out)
        # BAR1 still has to reach 128 GiB on the 96 GB card.
        rc, out = run_py(fixture(self.tmp / "r", cards=CARDS6, bar1=(32768, 32768, 32768, 98304)))
        self.assertEqual((rc, status(out, "BAR1 on C1")), (1, "FAIL"), out)

    def test_the_kernel_log(self):
        xid = KMSG_CLEAN + "[Wed Dec 17 10:05:00 2026] NVRM: Xid (PCI:0000:c1:00): 79, pid=1234, GPU has fallen off the bus.\n"
        rc, out = run_py(fixture(self.tmp / "x", cards=CARDS6, kmsg=xid))
        self.assertEqual((rc, status(out, "kernel log: no NVRM Xid")), (1, "FAIL"), out)
        self.assertIn("Xid (PCI:0000:c1:00): 79", out)
        unl = KMSG_CLEAN + "[Wed Dec 17 10:00:02 2026] nvidia 0000:c1:00.0: gpu_unlock: done\n"
        rc, out = run_py(fixture(self.tmp / "u", cards=CARDS6, kmsg=unl))
        self.assertEqual((rc, status(out, "kernel log: gpu_unlock lines"), status(out, "kernel log: no NVRM Xid")),
                         (0, "WARN", "PASS"), out)
        rc, out = run_py(fixture(self.tmp / "n", cards=CARDS6, kmsg=None))
        self.assertEqual((rc, status(out, "kernel log: no NVRM Xid")), (0, "SKIP"), out)
        rc, out = run_py(fixture(self.tmp / "f", cards=CARDS6, kmsg="# command failed rc=1: dmesg --ctime\nOperation not permitted\n"))
        self.assertEqual((rc, status(out, "kernel log: no NVRM Xid")), (0, "WARN"), out)

    def test_relaxed_ordering_off_only_warns_with_the_fix(self):
        check = "PCIe Relaxed Ordering in the nvidia driver"
        fix = 'put "options nvidia NVreg_EnablePCIERelaxedOrderingMode=1" in /etc/modprobe.d/nvidia-relaxed-ordering.conf, then reboot'
        cases = {
            "off": (nv_params("0"), "WARN", "EnablePCIERelaxedOrderingMode: 0, want 1"),
            "missing-key": (nv_params(None), "WARN", "is not in /proc/driver/nvidia/params"),
            "unreadable": ("# unreadable: [Errno 2] No such file or directory: '/proc/driver/nvidia/params'\n", "WARN",
                           "was unreadable"),
            "on": (nv_params("1"), "PASS", "EnablePCIERelaxedOrderingMode: 1"),
        }
        for name, (params, st, detail) in cases.items():
            with self.subTest(case=name):
                rc, out = run_py(fixture(self.tmp / name, params=params), "--json", str(self.tmp / f"{name}.json"))
                self.assertEqual((rc, status(out, check)), (0, st), out)     # never a FAIL: the verdict stays PASS
                self.assertIn("preflight: PASS", out)
                row = next(r for r in json.loads((self.tmp / f"{name}.json").read_text())["checks"] if r["check"] == check)
                self.assertIn(detail, row["detail"])
                (self.assertIn if st == "WARN" else self.assertNotIn)(fix, row["detail"])
        # A folder captured before this check existed: SKIP, not WARN.
        rc, out = run_py(fixture(self.tmp / "old", params=None))
        self.assertEqual((rc, status(out, check)), (0, "SKIP"), out)
        # Relaxed Ordering off adds exactly one warning to the planned rig.
        rc, out = run_py(fixture(self.tmp / "off-rig", fatbins=[("sm_86", "sm_120a")], params=nv_params("0")))
        self.assertIn("preflight: PASS (0 failed, 2 warnings)", out)

    def test_capture_with_stand_in_tools_then_check(self):
        """The live path, with nvidia-smi and cuobjdump replaced by scripts that print the fixtures."""
        fx = fixture(self.tmp / "fx")
        bin_ = self.tmp / "bin"
        bin_.mkdir()
        (bin_ / "nvidia-smi").write_text(
            "#!/bin/bash\n"
            f'case "$*" in\n'
            f'  --query-gpu=*) cat "{fx}/gpus.csv" ;;\n'
            f'  "-q -d MEMORY") cat "{fx}/memory.txt" ;;\n'
            f'  "topo -m") cat "{fx}/topo.txt" ;;\n'
            f'  "topo -p2p r") cat "{fx}/p2p_read.txt" ;;\n'
            f'  "topo -p2p w") cat "{fx}/p2p_write.txt" ;;\n'
            '  *) exit 3 ;;\nesac\n')
        (bin_ / "dmesg").write_text(f'#!/bin/bash\ncat "{fx}/dmesg.txt"\n')
        (bin_ / "cuobjdump").write_text("#!/bin/bash\necho 'ELF file    1: x.1.sm_86.cubin'\necho 'ELF file    2: x.2.sm_120a.cubin'\n")
        for t in bin_.iterdir():
            t.chmod(0o755)
        sysfs = self.tmp / "sys"
        for bus, *_ in CARDS:
            d = sysfs / f"0000:{bus.lower()}:00.0"
            d.mkdir(parents=True)
            for kind, text in AER.items():
                (d / f"aer_dev_{kind}").write_text(text.format(n=0))
        params = self.tmp / "params"
        params.write_text(nv_params("1"))
        m = load()
        out = self.tmp / "cap"
        old = os.environ["PATH"]
        os.environ["PATH"] = f"{bin_}:{old}"
        try:
            m.capture(out, [self.tmp / "libx.so"], sysfs_root=str(sysfs), nv_params=str(params))
            m.capture(self.tmp / "cap-noparams", [], sysfs_root=str(sysfs), nv_params=str(self.tmp / "absent"))
        finally:
            os.environ["PATH"] = old
        for name in ("gpus.csv", "memory.txt", "topo.txt", "p2p_read.txt", "p2p_write.txt", "fatbin-0.txt", "dmesg.txt",
                     "nvidia_params.txt"):
            self.assertTrue((out / name).read_text().strip(), name)
        self.assertEqual(len(list((out / "aer").iterdir())), 12)
        rc, text = run_py(out)
        self.assertEqual(rc, 0, text)
        self.assertEqual(status(text, "fatbin libx.so has sm_86 and sm_120"), "PASS", text)
        self.assertEqual(status(text, "PCIe Relaxed Ordering in the nvidia driver"), "PASS", text)
        self.assertTrue((self.tmp / "cap-noparams" / "nvidia_params.txt").read_text().startswith("# unreadable"))
        rc, text = run_py(self.tmp / "cap-noparams")
        self.assertEqual((rc, status(text, "PCIe Relaxed Ordering in the nvidia driver")), (0, "WARN"), text)


class Budget(unittest.TestCase):
    def test_measured_inputs_match_the_review_packages(self):
        m = load()
        b = json.loads((REPO / "review/kimi-stage-k12-stack-check/budget.json").read_text())
        v3 = {r["name"]: r for r in b["runs"]}["v3"]
        M = m.MEASURED
        self.assertEqual(M["reserve_mib"][3], v3["gpu3_reserve_mib"])
        self.assertEqual(M["hot_slots"][3], v3["gpu3_uniform_slots"])
        self.assertEqual(M["frozen_full"], v3["frozen_full"])
        self.assertEqual(M["lowest_free_mib"][3], b["v3_measured"]["gpu3_lowest_free_mib"])
        self.assertEqual(M["reserve_mib"][:3], b["gpu012_reserve_mib"])
        a = json.loads((REPO / "review/kimi-k11-hetero-band-audit/analysis.json").read_text())["budgets"]["ub1024-tb6"]
        self.assertEqual([r["avail_mib"] for r in a["accounting"]], M["arena_available_mib"])
        self.assertEqual(a["slots"], M["hot_slots"])
        self.assertEqual(a["pack"]["uniform"]["frozen_full"], M["frozen_full"])
        self.assertEqual(m.RECORD_B, 8515584)

    def test_the_model_reproduces_the_measured_rig_at_its_own_context(self):
        m = load()
        p = m.plan_budget(m.MEASURED["ctx"], 24576, pro_cushion=0, sm86_cushion=0)
        self.assertEqual([r["hot_slots"] for r in p["ranks"]], m.MEASURED["hot_slots"])
        self.assertEqual([r["projected_low_free_mib"] for r in p["ranks"]], [float(x) for x in m.MEASURED["lowest_free_mib"]])

    def test_the_163840_plan(self):
        m = load()
        p = m.plan_budget(163840, 73728)
        self.assertEqual([r["reserve_mib"] for r in p["ranks"]], [2750, 1800, 3210, 7960])
        self.assertTrue(all(r["projected_low_free_mib"] >= m.FLOOR_MIB for r in p["ranks"]))
        self.assertTrue(5000 <= p["pro_extra_slots"] <= 6000, p["pro_extra_slots"])
        # The SM86 cards lose slots to the larger KV and compute buffers; the PRO 5000 gains thousands.
        self.assertTrue(all(r["hot_slots"] < r["hot_slots_now"] for r in p["ranks"][:3]))
        moved = m.plan_budget(163840, 73728, projector_on_pro=True)
        self.assertEqual(moved["ranks"][2]["reserve_mib"], 2000)                  # the projector's 1,210 MiB leaves GPU 2
        self.assertEqual(moved["ranks"][3]["reserve_mib"] - p["ranks"][3]["reserve_mib"], 1210)
        self.assertEqual(moved["total_hot_slots"], p["total_hot_slots"])
        # A smaller card than planned shrinks only GPU 3's arena; a 24 GB card at rank 3 keeps about a quarter of today's.
        self.assertEqual(m.plan_budget(163840, 65536)["ranks"][3]["hot_slots"], 6152 - (73728 - 65536) * (1 << 20) // 8515584 - 1)
        self.assertEqual(m.plan_budget(163840, 65536)["ranks"][:3], p["ranks"][:3])
        self.assertLess(m.plan_budget(163840, 24576)["ranks"][3]["hot_slots"], m.MEASURED["hot_slots"][3] // 2)

    def test_the_pro6000_nominal_total_is_the_ecc_on_value(self):
        m = load()
        self.assertEqual(m.nominal_total_mib("pro6000"), round(91.7 * 1024))
        self.assertEqual(m.nominal_total_mib("pro5000"), 72 * 1024)
        p6 = m.plan_budget(163840, profile="pro6000")
        p5 = m.plan_budget(163840, profile="pro5000")
        self.assertEqual(p6["pro_total_source"], "nominal")
        self.assertEqual(p6["ranks"][:3], p5["ranks"][:3])
        self.assertEqual(p6["ranks"][3]["hot_slots"] - p5["ranks"][3]["hot_slots"],
                         int((p6["ranks"][3]["arena_available_mib"] - p6["ranks"][3]["reserve_mib"]) * (1 << 20) // m.RECORD_B)
                         - int((p5["ranks"][3]["arena_available_mib"] - p5["ranks"][3]["reserve_mib"]) * (1 << 20) // m.RECORD_B))
        self.assertIn("RTX PRO 6000", m.env_text(p6))

    def test_parsers(self):
        m = load()
        self.assertEqual(m.parse_bar1(memory_txt()), {"01": 32768, "46": 32768, "81": 32768, "C1": 131072})
        head, cells = m.parse_matrix(matrix(lambda i, j: "PHB", "\tCPU Affinity\tNUMA Affinity"))
        self.assertEqual(head, [0, 1, 2, 3])
        self.assertEqual(len(cells), 16)
        self.assertEqual(cells[(1, 2)], "PHB")
        self.assertEqual(m.parse_aer(AER["fatal"].format(n=2))[0], 2)
        self.assertIsNone(m.parse_aer("# unreadable: [Errno 2]\n"))
        self.assertEqual(m.sysfs_bdf("00000000:C1:00.0"), "0000:c1:00.0")
        self.assertEqual(m.parse_elf_list("ELF file 1: a.1.sm_86.cubin\nELF file 2: a.2.sm_120a.cubin\n"), ["sm_120a", "sm_86"])
        self.assertEqual(m.bus_of("00000000:46:00.0"), "46")
        params = m.parse_nv_params(nv_params("0"))
        self.assertEqual((params["EnablePCIERelaxedOrderingMode"], params["RegistryDwords"], params["TemporaryFilePath"]),
                         ("0", "", "/var"))
        self.assertNotIn("EnablePCIERelaxedOrderingMode", m.parse_nv_params(nv_params(None)))


if __name__ == "__main__":
    unittest.main()
