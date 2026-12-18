#!/usr/bin/env python3
"""Offline unit tests for scripts/gpu_lease_gate.py (zero GPU access)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_lease_gate as gate


def make_rom8_gpus(free_46: int = 24165, disp_active: str = "Disabled", used_other: int = 1) -> list[dict[str, object]]:
    return [
        {"index": 0, "bus_id": "00000000:01:00.0", "used_mib": used_other, "free_mib": 24165 - used_other, "total_mib": 24564, "display_active": "Disabled"},
        {"index": 1, "bus_id": "00000000:46:00.0", "used_mib": 24166 - free_46, "free_mib": free_46, "total_mib": 24564, "display_active": disp_active},
        {"index": 2, "bus_id": "00000000:81:00.0", "used_mib": used_other, "free_mib": 24177 - used_other, "total_mib": 24576, "display_active": "Disabled"},
        {"index": 3, "bus_id": "00000000:C1:00.0", "used_mib": used_other, "free_mib": 24177 - used_other, "total_mib": 24576, "display_active": "Disabled"},
    ]


class GpuLeaseGateTest(unittest.TestCase):
    def test_child_env_pins_pci_bus_device_order(self) -> None:
        self.assertEqual(gate.child_env({"A": "1"}), {"A": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        self.assertEqual(gate.child_env({"CUDA_DEVICE_ORDER": ""})["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(gate.child_env({"CUDA_DEVICE_ORDER": "PCI_BUS_ID"})["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        with self.assertRaises(RuntimeError):
            gate.child_env({"CUDA_DEVICE_ORDER": "FASTEST_FIRST"})
        base = {"CUDA_VISIBLE_DEVICES": "0"}
        gate.child_env(base)
        self.assertEqual(base, {"CUDA_VISIBLE_DEVICES": "0"})  # the caller's mapping is not changed

    def test_unconditional_display_bus_ignores_disabled_flag(self) -> None:
        # Reproduces the T4/U2 bug: 46:00.0 reports display_active=Disabled and dips below 1800 MiB.
        gpus = make_rom8_gpus(free_46=1724, disp_active="Disabled")
        reason = gate.evaluate_live_headroom(
            64.0,
            0.0,
            gpus,
            min_ram_gib=19.0,
            max_swap_mib=0.0,
            min_display_free_mib=1800,
            display_bus_suffix="46:00.0",
        )
        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertIn("46:00.0", reason)
        self.assertIn("1724 MiB < 1800 MiB", reason)

    def test_headless_all_four_cards_512_mib_floor(self) -> None:
        # Owner's 12 Dec 19:40 ruling: all 4 cards headless, 512 MiB floor on every card.
        gpus_ok = make_rom8_gpus(free_46=1082, disp_active="Disabled")
        self.assertIsNone(
            gate.evaluate_live_headroom(
                58.7, 0.0, gpus_ok, min_ram_gib=19.0, max_swap_mib=0.0, min_free_mib=512, display_bus_suffix=None
            )
        )
        gpus_low = make_rom8_gpus(free_46=480, disp_active="Disabled")
        reason = gate.evaluate_live_headroom(
            58.7, 0.0, gpus_low, min_ram_gib=19.0, max_swap_mib=0.0, min_free_mib=512, display_bus_suffix=None
        )
        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertIn("480 MiB < 512 MiB", reason)

    def test_preflight_checks_display_bus_swap_ram_and_headless(self) -> None:
        # Clean idle passes
        gate.check_preconditions(
            19.0, 500, 1800, "46:00.0",
            require_display_bus=True,
            mem_fn=lambda: (480.0, 0.0),
            gpu_fn=lambda: make_rom8_gpus(free_46=24165),
        )
        # Swap in use rejected
        with self.assertRaisesRegex(RuntimeError, "swap"):
            gate.check_preconditions(
                19.0, 500, 1800, "46:00.0",
                mem_fn=lambda: (480.0, 12.0),
                gpu_fn=lambda: make_rom8_gpus(free_46=24165),
            )
        # Low RAM rejected
        with self.assertRaisesRegex(RuntimeError, "MemAvailable"):
            gate.check_preconditions(
                19.0, 500, 1800, "46:00.0",
                mem_fn=lambda: (18.5, 0.0),
                gpu_fn=lambda: make_rom8_gpus(free_46=24165),
            )
        # Busy headless GPU rejected
        with self.assertRaisesRegex(RuntimeError, "already in use"):
            gate.check_preconditions(
                19.0, 500, 1800, "46:00.0",
                mem_fn=lambda: (480.0, 0.0),
                gpu_fn=lambda: make_rom8_gpus(free_46=24165, used_other=800),
            )
        # Missing required display bus rejected
        with self.assertRaisesRegex(RuntimeError, "not found"):
            gate.check_preconditions(
                19.0, 500, 1800, "99:00.0",
                require_display_bus=True,
                mem_fn=lambda: (480.0, 0.0),
                gpu_fn=lambda: make_rom8_gpus(free_46=24165),
            )

    def test_continuous_watchdog_aborts_mid_run_display_breach(self) -> None:
        # First sample healthy (2150 MiB), second sample breaches (1724 MiB) -> child aborted with rc=2
        seq = [make_rom8_gpus(free_46=2150), make_rom8_gpus(free_46=1724), make_rom8_gpus(free_46=1090)]
        idx = {"n": 0}

        def gpu_fn() -> list[dict[str, object]]:
            i = min(idx["n"], len(seq) - 1)
            idx["n"] += 1
            return seq[i]

        rc, tel = gate.run_guarded_command(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            {},
            min_ram_gib=19.0,
            max_swap_mib=0.0,
            min_display_free_mib=1800,
            display_bus_suffix="46:00.0",
            poll_interval_s=0.05,
            kill_grace_s=2.0,
            mem_fn=lambda: (65.0, 0.0),
            gpu_fn=gpu_fn,
        )
        self.assertEqual(rc, 2)
        self.assertIsNotNone(tel["violation"])
        self.assertIn("46:00.0", tel["violation"]["reason"])
        self.assertEqual(tel["per_bus_min_free_mib"]["00000000:46:00.0"], 1724)

    def test_continuous_watchdog_clean_pass_and_telemetry(self) -> None:
        rc, tel = gate.run_guarded_command(
            [sys.executable, "-c", "import time; time.sleep(0.15)"],
            {},
            min_ram_gib=19.0,
            max_swap_mib=0.0,
            min_display_free_mib=1800,
            display_bus_suffix="46:00.0",
            poll_interval_s=0.03,
            mem_fn=lambda: (63.2, 0.0),
            gpu_fn=lambda: make_rom8_gpus(free_46=2071),
        )
        self.assertEqual(rc, 0)
        self.assertIsNone(tel["violation"])
        self.assertGreaterEqual(int(tel["sample_count"]), 2)
        self.assertEqual(tel["per_bus_min_free_mib"]["00000000:46:00.0"], 2071)

    def test_post_exit_idle_verification(self) -> None:
        ok, samples = gate.verify_post_exit_idle(
            checks=3, interval_s=0.0, max_headless_used_mib=10, min_display_free_mib=1800,
            display_bus_suffix="46:00.0", gpu_fn=lambda: make_rom8_gpus(free_46=24165, used_other=1),
        )
        self.assertTrue(ok)
        self.assertEqual(len(samples), 3)

        bad, _ = gate.verify_post_exit_idle(
            checks=2, interval_s=0.0, max_headless_used_mib=10, min_display_free_mib=1800,
            display_bus_suffix="46:00.0", gpu_fn=lambda: make_rom8_gpus(free_46=24165, used_other=250),
        )
        self.assertFalse(bad)

    def test_transient_vs_consecutive_query_failures(self) -> None:
        # 2 transient timeouts followed by recovery should NOT abort when max_query_failures=3
        calls = {"n": 0}

        def flaky_ok() -> list[dict[str, object]]:
            calls["n"] += 1
            if calls["n"] <= 2:
                raise TimeoutError("nvidia-smi slow")
            return make_rom8_gpus(free_46=2071)

        rc, tel = gate.run_guarded_command(
            [sys.executable, "-c", "import time; time.sleep(0.20)"],
            {},
            min_ram_gib=19.0,
            max_swap_mib=0.0,
            min_free_mib=512,
            poll_interval_s=0.03,
            max_query_failures=3,
            mem_fn=lambda: (64.0, 0.0),
            gpu_fn=flaky_ok,
        )
        self.assertEqual(rc, 0)
        self.assertIsNone(tel["violation"])
        self.assertEqual(tel["query_failure_count"], 2)

        # 3 consecutive failures MUST abort fail-closed with rc=2
        def always_hang() -> list[dict[str, object]]:
            raise TimeoutError("nvidia-smi hung")

        rc2, tel2 = gate.run_guarded_command(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            {},
            min_ram_gib=19.0,
            max_swap_mib=0.0,
            min_free_mib=512,
            poll_interval_s=0.02,
            kill_grace_s=2.0,
            max_query_failures=3,
            mem_fn=lambda: (64.0, 0.0),
            gpu_fn=always_hang,
        )
        self.assertEqual(rc2, 2)
        self.assertIsNotNone(tel2["violation"])
        self.assertIn("3 consecutive times", tel2["violation"]["reason"])


if __name__ == "__main__":
    unittest.main()
