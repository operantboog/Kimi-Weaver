"""Offline tests of k31_cpu_affinity.py against a synthetic sysfs CPU tree."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "scripts" / "k31_cpu_affinity.py"
spec = importlib.util.spec_from_file_location("k31_cpu_affinity", TOOL)
aff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aff)


def sysfs(root, sockets=1, cores=32, smt=2, online=None):
    """Linux numbering: logical CPU = thread * (sockets * cores) + socket * cores + core."""
    total = sockets * cores
    for thread in range(smt):
        for socket in range(sockets):
            for core in range(cores):
                cpu = thread * total + socket * cores + core
                topo = root / f"cpu{cpu}" / "topology"
                topo.mkdir(parents=True)
                (topo / "physical_package_id").write_text(f"{socket}\n")
                (topo / "core_id").write_text(f"{core}\n")
    (root / "online").write_text((online or f"0-{total * smt - 1}") + "\n")
    return root


class CpuAffinity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_cpu_list(self):
        self.assertEqual(aff.parse_cpu_list("0-3,8,10-11\n"), {0, 1, 2, 3, 8, 10, 11})
        self.assertEqual(aff.parse_cpu_list(""), set())
        for bad in ("3-1", "a", "1-", "-1"):
            with self.assertRaises(ValueError):
                aff.parse_cpu_list(bad)

    def test_one_thread_per_physical_core(self):
        sd = sysfs(self.root)
        self.assertEqual(aff.work_cpu_list(set(range(64)), sd), list(range(32)))
        self.assertEqual(aff.work_cpu_list(set(range(48, 56)), sd), list(range(48, 56)))
        self.assertEqual(aff.work_cpu_list({16, 48, 17, 49, 50}, sd), [16, 17, 50])

    def test_offline_cpus_are_dropped(self):
        sd = sysfs(self.root, online="0-31")
        self.assertEqual(aff.work_cpu_list({30, 31, 62, 63}, sd), [30, 31])
        with self.assertRaises(SystemExit) as ctx:
            aff.work_cpu_list({62, 63}, sd)
        self.assertIn("no allowed CPU is online", str(ctx.exception))

    def test_more_than_32_physical_cores_is_refused(self):
        sd = sysfs(self.root, cores=64)
        self.assertEqual(len(aff.work_cpu_list(set(range(32)), sd)), 32)
        with self.assertRaises(SystemExit) as ctx:
            aff.work_cpu_list(set(range(33)), sd)
        self.assertIn("33 physical cores are allowed; at most 32", str(ctx.exception))
        # the SMT siblings of 32 allowed cores do not count twice
        self.assertEqual(aff.work_cpu_list(set(range(32)) | set(range(64, 96)), sd), list(range(32)))

    def test_two_sockets_are_refused_one_socket_is_kept(self):
        sd = sysfs(self.root, sockets=2, cores=16)
        self.assertEqual(aff.work_cpu_list(set(range(16, 32)) | set(range(48, 64)), sd), list(range(16, 32)))
        with self.assertRaises(SystemExit) as ctx:
            aff.work_cpu_list({0, 16}, sd)
        self.assertIn("span sockets [0, 1]", str(ctx.exception))

    def test_without_topology_each_cpu_is_its_own_core(self):
        self.assertEqual(aff.work_cpu_list({3, 1, 2}, self.root / "absent"), [1, 2, 3])

    def test_cli_reads_the_pid_affinity_and_changes_nothing(self):
        sd = sysfs(self.root, cores=max(os.cpu_count() or 1, 1), smt=1)
        mine = sorted(os.sched_getaffinity(0))
        env = {**os.environ, "K31_SYSFS_CPU_ROOT": str(sd)}
        done = subprocess.run([sys.executable, "-B", str(TOOL), str(os.getpid())], env=env, capture_output=True, text=True)
        if len(mine) > 32:
            self.assertEqual(done.returncode, 1)
            self.assertIn("at most 32", done.stderr)
        else:
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout, ",".join(map(str, mine)) + "\n")
        self.assertEqual(sorted(os.sched_getaffinity(0)), mine)
        done = subprocess.run([sys.executable, "-B", str(TOOL), "not-a-pid"], env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertTrue(done.stderr.startswith("[FATAL] k31_cpu_affinity: cannot read the affinity"), done.stderr)


if __name__ == "__main__":
    unittest.main()
