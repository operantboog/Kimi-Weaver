"""Offline tests of kimi-device-order-audit.py: what each textual rule matches, and that the repository passes."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TOOL = SCRIPTS / "kimi-device-order-audit.py"


def load():
    spec = importlib.util.spec_from_file_location("kimi_device_order_audit", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Classify(unittest.TestCase):
    def setUp(self):
        self.m = load()

    def status(self, text):
        c = self.m.classify(text)
        if c["wrong_order"]:
            return "wrong-order"
        if c["launcher"]:
            return "pinned" if c["pinned"] else "missing"
        return "cpu-only" if c["cpu_only"] else "no-launch"

    def test_launch_forms(self):
        cases = {
            "export CUDA_VISIBLE_DEVICES=0,1,2,3\n./llama-server\n": "missing",
            "export CUDA_DEVICE_ORDER=PCI_BUS_ID\nexport CUDA_VISIBLE_DEVICES=0,1,2,3\n": "pinned",
            'CUDA_DEVICE_ORDER="PCI_BUS_ID" CUDA_VISIBLE_DEVICES="$GPU" ./x\n': "pinned",
            ': "${CUDA_VISIBLE_DEVICES:?set it}"\n': "missing",
            "systemd-run --user --scope ./x\n": "missing",
            "systemd-run --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID ./x\n": "pinned",
            'env["CUDA_VISIBLE_DEVICES"] = "0"\n': "missing",
            'env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "3"}\n': "pinned",
            "export CUDA_DEVICE_ORDER=FASTEST_FIRST\nexport CUDA_VISIBLE_DEVICES=0\n": "wrong-order",
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.status(text), want)

    def test_cpu_only_and_reads_are_not_launches(self):
        cases = {
            'CUDA_VISIBLE_DEVICES="" python3 x.py\n': "cpu-only",
            "CUDA_VISIBLE_DEVICES= taskset -c 48 x\n": "cpu-only",
            'env = dict(os.environ, CUDA_VISIBLE_DEVICES="")\n': "cpu-only",
            'os.environ["CUDA_VISIBLE_DEVICES"] = ""\n': "cpu-only",
            'cmd = "CUDA_VISIBLE_DEVICES=\\"\\" python3 x.py"\n': "cpu-only",
            'v = os.environ.get("CUDA_VISIBLE_DEVICES", None)\n': "no-launch",
            "if [[ $CUDA_VISIBLE_DEVICES == 0 ]]; then :; fi\n": "no-launch",
            "# export CUDA_VISIBLE_DEVICES=0,1,2,3\n": "no-launch",
            "echo nothing about GPUs\n": "no-launch",
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self.status(text), want)

    def test_skips_and_requirements(self):
        tmp = Path(tempfile.mkdtemp(prefix="order-audit-"))
        try:
            files = {"kimi-strata-direct/scripts/a.sh": "export CUDA_VISIBLE_DEVICES=0\n",
                     "tools/b.py": 'env["CUDA_VISIBLE_DEVICES"] = "1"\n',
                     "ergo-llama/c.sh": "export CUDA_VISIBLE_DEVICES=0\n",
                     "kimi-strata-direct/tests/test_d.py": 'env["CUDA_VISIBLE_DEVICES"] = "1"\n',
                     "tools/e.txt": "export CUDA_VISIBLE_DEVICES=0\n"}
            for rel, text in files.items():
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                (tmp / rel).write_text(text)
            rows = self.m.audit(tmp, sorted(files))
            self.assertEqual({r["path"]: r["status"] for r in rows},
                             {"kimi-strata-direct/scripts/a.sh": "missing", "tools/b.py": "missing"})
            self.assertEqual([r["path"] for r in self.m.failures(rows, list(self.m.DEFAULT_REQUIRE))],
                             ["kimi-strata-direct/scripts/a.sh"])
            self.assertEqual(len(self.m.failures(rows, [""])), 2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Repository(unittest.TestCase):
    def test_every_launcher_in_the_repository_is_pinned(self):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
        done = subprocess.run([sys.executable, "-B", str(TOOL), "--require", ""], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout)
        for rel in ("kimi-strata-direct/scripts/launch.sh", "kimi-strata-direct/scripts/live-arm.sh",
                    "review/kimi-dense-trunk-sm86-speed-fix/run.sh"):
            self.assertIn(f"pinned      {rel}", done.stdout)
        self.assertNotIn("kimi-device-order-audit.py", done.stdout)

    def test_launch_sh_refuses_another_order_and_pins_pci_bus_id(self):
        text = (SCRIPTS / "launch.sh").read_text()
        begin = text.index("# ---- K31 DEVICE-ORDER PIN BEGIN")
        end = text.index("# ---- K31 DEVICE-ORDER PIN END ----")
        frag = text[begin:end]
        for order, rc, out in (("FASTEST_FIRST", 1, ""), ("", 0, "PCI_BUS_ID\n"), ("PCI_BUS_ID", 0, "PCI_BUS_ID\n")):
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
            if order:
                env["CUDA_DEVICE_ORDER"] = order
            done = subprocess.run(["bash", "-c", "set -euo pipefail\n" + frag + 'echo "$CUDA_DEVICE_ORDER"\n'], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
            self.assertEqual((done.returncode, done.stdout), (rc, out), (order, done.stderr))


if __name__ == "__main__":
    unittest.main()
