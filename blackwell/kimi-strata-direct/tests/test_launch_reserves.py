"""The launcher's card reserves, and what reaches the launcher through live-arm.sh.

launch.sh cannot run here (it needs the reference machine), so the test cuts the two fragments
that set the reserves out of its text and runs them in bash with the rank count and the context
given. If the launcher is restructured so that the fragments are not found, the test fails.
live-arm.sh is run whole, with systemd-run replaced by a stand-in that starts its command with
only the variables it was handed, as a transient unit would.
"""
import ast
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
LAUNCH = (SCRIPTS / "launch.sh").read_text()

# MiB a rank needs outside the expert arena for 640 MiB free at the lowest point of the
# short-prompt panel, measured at 8,192 and 131,072 cells (kimi-strata-direct/README.md).
MEASURED_NEED_AT_640 = (1710, 1745, 2935, 5390)
DEFAULT_LOW = 1024  # the free memory policy 2 aims at, twice the 512 MiB floor
MEASURED_UP_TO = 139264  # the largest context any of those loads had
ORIGINAL = (6100, 2800, 3500, 6800)  # policy 1, the four-rank defaults before policy 2 existed
MEASURED = (2120, 2160, 3350, 5800)  # policy 2
REFERENCE = (3016, 1744, 2928, 5380)  # the explicit reserves of a measured load (README.md)
# What the engine needs before it applies one 512 MiB floor to every card (direct_headless in
# k31_strata_backend.cu). The caller sets these. The launcher never does.
FABLE = {"K31_STRATA_FABLE_K1": 1, "K31_GPU_HEADLESS": 1, "K31_GPU_TEARDOWN_MARKER": "/run/marker"}
POLICY_2 = {"K31_STRATA_RESERVE_POLICY": 2, **FABLE}


def fragment(start, end):
    begin = LAUNCH.index(start)
    return LAUNCH[begin:LAUNCH.index(end, begin) + len(end)]


# From the rank count to the draft device, then from the context to the [GPU Reserves] line.
RANK_DEFAULTS = fragment('case "${N_VISIBLE_GPUS}" in', 'DRAFT_DEVICE="${K31_DRAFT_DEVICE:-CUDA${DEFAULT_DRAFT_RANK}}"\n')
RESERVE_EXPORTS = fragment('CTX_PER_AGENT="${CTX_PER_AGENT:-32768}"', '; done)"\n')


def script(ranks, context):
    return "\n".join((
        "set -euo pipefail",
        f"N_VISIBLE_GPUS={ranks}", "CUDA_VISIBLE_DEVICES=stub",
        f"CTX_PER_AGENT={context}",
        RANK_DEFAULTS, RESERVE_EXPORTS,
        'for rank in "${!GPU_RESERVES[@]}"; do name="K31_STRATA_RESERVE_GPU${rank}_MB"; echo "${!name}"; done',
    ))


def launch(ranks, context, **env):
    kept = {"PATH": "/usr/bin:/bin", **{key: str(value) for key, value in env.items()}}
    return subprocess.run(["bash", "-c", script(ranks, context)], env=kept, text=True, capture_output=True)


def digits(text):
    return tuple(int(line) for line in text.splitlines() if line.isdigit())


def reserves(ranks, context, **env):
    out = launch(ranks, context, **env)
    if out.returncode:
        raise AssertionError(out.stderr)
    return digits(out.stdout)


def allowance(context):
    return (context - 32768) * 9 // 1024 if context > 32768 else 0


def given(values):
    return {f"K31_STRATA_RESERVE_GPU{rank}_MB": value for rank, value in enumerate(values)}


class LaunchReserves(unittest.TestCase):
    def assertRefused(self, out, text):
        self.assertNotEqual(out.returncode, 0, out.stdout)
        self.assertIn(text, out.stderr)
        self.assertEqual(out.stdout, "")  # stops before any reserve is exported or printed

    def test_fragments_set_the_reserves(self):
        self.assertIn("GPU_RESERVES=(", RANK_DEFAULTS)
        self.assertIn("K31_STRATA_RESERVE_GPU${rank}_MB", RESERVE_EXPORTS)
        self.assertIn("export K31_STRATA_DRAFT_DEV=", RESERVE_EXPORTS)

    def test_policy_1_is_the_default_and_the_original_result(self):
        for context in (8192, 32768, 131072, MEASURED_UP_TO, 196608, 262144):
            want = tuple(value + allowance(context) for value in ORIGINAL)
            self.assertEqual(reserves(4, context), want, context)
            self.assertEqual(reserves(4, context, K31_STRATA_RESERVE_POLICY=1), want, context)
            self.assertEqual(reserves(4, context, **FABLE), want, context)  # Fable mode does not select policy 2
        self.assertEqual(allowance(131072), 864)

    def test_policy_1_leaves_rank_0_the_requirement_without_fable_mode(self):
        self.assertGreaterEqual(reserves(4, 8192)[0], 2600)

    def test_policy_2_does_not_grow_with_the_context(self):
        for context in (8192, 32768, 131072, MEASURED_UP_TO):
            self.assertEqual(reserves(4, context, **POLICY_2), MEASURED, context)

    def test_policy_2_keeps_the_stated_headroom(self):
        for rank, (value, need) in enumerate(zip(reserves(4, 131072, **POLICY_2), MEASURED_NEED_AT_640)):
            headroom = value - need + 640
            self.assertGreaterEqual(headroom, DEFAULT_LOW, rank)
            self.assertLess(headroom, DEFAULT_LOW + 64, rank)  # and no more idle memory than that

    def test_policy_2_is_refused_without_fable_mode_and_never_turns_it_on(self):
        self.assertLess(MEASURED[0], 2600)  # why: rank 0 could not pass the engine's check without the mode
        for missing in FABLE:
            env = {key: value for key, value in POLICY_2.items() if key != missing}
            for extra in ({}, given(REFERENCE)):  # explicit reserves do not lift the condition
                self.assertRefused(launch(4, 8192, **env, **extra), "[FATAL] Reserve policy 2 needs the engine's uniform")
        self.assertRefused(launch(4, 8192, **{**POLICY_2, "K31_STRATA_FABLE_K1": 0}), "Reserve policy 2 needs")
        self.assertIsNone(re.search(r"^\s*(export\s+)?K31_STRATA_FABLE_K1=", LAUNCH, re.M))  # no assignment

    def test_policy_2_refuses_a_context_it_was_not_measured_at(self):
        values = given((3000, 3001, 3002, 3003))
        for context in (MEASURED_UP_TO + 1, 196608):
            self.assertRefused(launch(4, context, **POLICY_2), "[FATAL] Reserve policy 2 was measured up to 139264 cells")
            for missing in range(4):  # one reserve left to the default is still a refusal
                partial = {key: value for key, value in values.items() if not key.endswith(f"GPU{missing}_MB")}
                self.assertRefused(launch(4, context, **POLICY_2, **partial), "was measured up to 139264 cells")
            self.assertEqual(reserves(4, context, **POLICY_2, **values), (3000, 3001, 3002, 3003))

    def test_policy_2_refuses_a_draft_model_moved_off_its_measured_rank(self):
        text = "[FATAL] Reserve policy 2 was measured with the draft model on rank 3"
        for moved in ({"K31_DRAFT_DEVICE": "CUDA0"}, {"K31_STRATA_DRAFT_DEV": 1},
                      {"K31_DRAFT_DEVICE": "CUDA3", "K31_STRATA_DRAFT_DEV": 2}):
            self.assertRefused(launch(4, 8192, **POLICY_2, **moved), text)
            self.assertRefused(launch(4, 8192, **POLICY_2, **moved, K31_STRATA_RESERVE_GPU3_MB=5380), text)
            self.assertEqual(reserves(4, 8192, **POLICY_2, **moved, **given(REFERENCE)), REFERENCE)
            want = reserves(4, 8192)  # policy 1 does not depend on the placement
            self.assertEqual(reserves(4, 8192, **moved), want)
        self.assertEqual(reserves(4, 8192, **POLICY_2, K31_DRAFT_DEVICE="CUDA3", K31_STRATA_DRAFT_DEV=3), MEASURED)

    def test_an_unknown_policy_is_refused(self):
        for value in ("0", "3", "measured", "2 ", "02", ""):
            out = launch(4, 8192, K31_STRATA_RESERVE_POLICY=value, **FABLE)
            if value == "":  # unset and empty both mean the default
                self.assertEqual(digits(out.stdout), ORIGINAL)
                continue
            self.assertRefused(out, "K31_STRATA_RESERVE_POLICY must be 1 or 2")

    def test_reserves_given_by_the_caller_win_under_either_policy(self):
        self.assertEqual(reserves(4, 131072, **given(REFERENCE)), REFERENCE)  # the measured profile, unchanged
        self.assertEqual(reserves(4, 131072, **POLICY_2, **given(REFERENCE)), REFERENCE)
        one = reserves(4, 131072, **POLICY_2, K31_STRATA_RESERVE_GPU1_MB=1744)
        self.assertEqual(one, (MEASURED[0], 1744, MEASURED[2], MEASURED[3]))
        one = reserves(4, 131072, K31_STRATA_RESERVE_GPU1_MB=1744)
        self.assertEqual(one, (ORIGINAL[0] + 864, 1744, ORIGINAL[2] + 864, ORIGINAL[3] + 864))

    def test_a_reserve_that_is_not_a_plausible_number_of_mib_is_refused(self):
        for bad in ("0", "511", "98305", "100000", "-1744", "+1744", "01744", "1744.0", "1744MiB", "1,744", " 1744",
                    "0x6d0", "1744 2000", "$(id)"):
            for rank in range(4):
                for policy in ({}, POLICY_2):
                    values = {**given(REFERENCE), f"K31_STRATA_RESERVE_GPU{rank}_MB": bad}
                    self.assertRefused(launch(4, 8192, **policy, **values),
                                       f"[FATAL] K31_STRATA_RESERVE_GPU{rank}_MB='{bad}' must be a whole number of MiB")
        for good in (512, 1694, 24576, 98304):
            self.assertEqual(reserves(4, 8192, K31_STRATA_RESERVE_GPU2_MB=good)[2], good)
        self.assertEqual(reserves(4, 8192, K31_STRATA_RESERVE_GPU2_MB=""), ORIGINAL)  # empty means not given

    def test_three_ranks_have_policy_1_only(self):
        for policy in ({}, {"K31_STRATA_RESERVE_POLICY": 1}, FABLE):
            self.assertEqual(reserves(3, 32768, **policy), (6500, 5200, 7600))
            self.assertEqual(reserves(3, 131072, **policy), (6500 + 864, 5200 + 864, 7600 + 864))
            self.assertEqual(reserves(3, 196608, **policy), tuple(v + allowance(196608) for v in (6500, 5200, 7600)))
        self.assertRefused(launch(3, 32768, **POLICY_2), "three ranks have policy 1 only")

    def test_the_launcher_prints_what_it_decided(self):
        out = launch(4, 131072, **POLICY_2, K31_STRATA_RESERVE_GPU1_MB=1744)
        self.assertIn("[GPU Reserves] policy=2 context=131072 draft_rank=3 fable_k1=1 given=1 "
                      "effective_arena_reserve_mib=2120 1744 3350 5800 card_free_floor_mib=512 "
                      "arena_reserve_mib=2120 1744 3350 5800", out.stdout)
        out = launch(4, 131072, **given(REFERENCE))
        self.assertIn("[GPU Reserves] policy=1 context=131072 draft_rank=3 fable_k1=0 given=4 "
                      "effective_arena_reserve_mib=3016 1744 2928 5380 card_free_floor_mib=512 "
                      "arena_reserve_mib=3016 1744 2928 5380", out.stdout)

    def test_a_reserve_under_the_engine_minimum_is_shown_as_the_engine_applies_it(self):
        # The engine raises a reserve it is given to 1024 MiB. The launcher passes the value on
        # unchanged and prints what will be in effect, apart from the 512 MiB free floor.
        backend = (SCRIPTS.parent / "csrc/k31_strata_backend.cu").read_text()
        self.assertEqual(backend.count("gpu_res_mb = std::max<size_t>((size_t)std::atoll(env_g_val), 1024ULL);"), 1)
        self.assertIn("ENGINE_MIN_ARENA_RESERVE_MB=1024\n", LAUNCH)
        for value, effective in ((512, 1024), (1023, 1024), (1024, 1024), (1025, 1025)):
            out = launch(4, 8192, **given((value, 1744, 2928, 5380)))
            self.assertEqual(digits(out.stdout)[0], value)  # exported as given
            self.assertIn(f"given=4 effective_arena_reserve_mib={effective} 1744 2928 5380 card_free_floor_mib=512 "
                          f"arena_reserve_mib={value} 1744 2928 5380", out.stdout)


STAND_IN = """#!/bin/bash
# In place of systemd-run: a transient unit has the manager's environment (the file unit-env here)
# and the --setenv values, and nothing of the calling shell's.
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
unit=()
while (( $# )); do
    case "$1" in
        --setenv=*) unit+=("${1#--setenv=}"); shift ;;
        -p) shift 2 ;;
        --*) shift ;;
        *) break ;;
    esac
done
printf '%s\n' "$@" > "$here/unit-command"
mapfile -t manager < "$here/unit-env"
exec /usr/bin/env -i PATH=/usr/bin:/bin "${manager[@]}" "${unit[@]}" /bin/bash "$here/unit.sh"
"""


class LiveArmPropagation(unittest.TestCase):
    """What the launcher sees of the reserves when it is started by live-arm.sh."""

    def run_arm(self, caller, manager=()):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "stage/report/scripts"
            scripts.mkdir(parents=True)
            shutil.copy(SCRIPTS / "live-arm.sh", scripts)
            tools = Path(tmp) / "bin"
            tools.mkdir()
            (tools / "systemd-run").write_text(STAND_IN)
            (tools / "nvidia-smi").write_text("#!/bin/bash\n")
            for tool in tools.iterdir():
                tool.chmod(0o755)
            (tools / "unit.sh").write_text(script(4, 131072))
            (tools / "unit-env").write_text("".join(f"{key}={value}\n" for key, value in dict(manager).items()))
            env = {"PATH": f"{tools}:/usr/bin:/bin", **{key: str(value) for key, value in caller.items()}}
            out = subprocess.run(["bash", str(scripts / "live-arm.sh"), str(Path(tmp) / "out"), "--context", "131072"],
                                 env=env, text=True, capture_output=True)
            lease, = scripts.glob("lease.*")
            self.assertEqual(int((lease / "exit-code").read_text()), out.returncode)
            self.assertIn("lease.py", (tools / "unit-command").read_text())  # the real command was the one replaced
            return out.returncode, (lease / "live.log").read_text()

    def test_nothing_given_is_policy_1(self):
        code, log = self.run_arm({})
        self.assertEqual((code, digits(log)), (0, tuple(v + 864 for v in ORIGINAL)))
        self.assertIn("policy=1 context=131072", log)

    def test_the_four_values_arrive(self):
        code, log = self.run_arm(given(REFERENCE))
        self.assertEqual((code, digits(log)), (0, REFERENCE))
        self.assertIn("policy=1 context=131072 draft_rank=3 fable_k1=0 given=4", log)

    def test_the_policy_selector_arrives(self):
        code, log = self.run_arm({"K31_STRATA_RESERVE_POLICY": 2}, manager=FABLE)
        self.assertEqual((code, digits(log)), (0, MEASURED))
        code, log = self.run_arm({"K31_STRATA_RESERVE_POLICY": 2, "K31_STRATA_RESERVE_GPU0_MB": 3016}, manager=FABLE)
        self.assertEqual((code, digits(log)), (0, (3016,) + MEASURED[1:]))
        code, log = self.run_arm({"K31_STRATA_RESERVE_POLICY": 3}, manager=FABLE)
        self.assertNotEqual(code, 0)
        self.assertIn("K31_STRATA_RESERVE_POLICY must be 1 or 2, got '3'", log)

    def test_fable_mode_is_not_carried_from_the_calling_shell(self):
        code, log = self.run_arm({**POLICY_2})  # K31_GPU_HEADLESS and teardown marker stay unit-owned
        self.assertNotEqual(code, 0)
        self.assertIn("[FATAL] Reserve policy 2 needs the engine's uniform", log)
        self.assertEqual(digits(log), ())

    def test_fable_k1_opt_in_forwarding_unblocks_policy_2_when_unit_is_headless(self):
        unit_headless = {"K31_GPU_HEADLESS": 1, "K31_GPU_TEARDOWN_MARKER": "/run/marker"}
        # Unset K31_STRATA_FABLE_K1 stays refused (default-off preserved).
        code, log = self.run_arm({"K31_STRATA_RESERVE_POLICY": 2}, manager=unit_headless)
        self.assertNotEqual(code, 0)
        self.assertIn("[FATAL] Reserve policy 2 needs the engine's uniform", log)
        # Explicit K31_STRATA_FABLE_K1=1 from caller arrives and unblocks Policy 2.
        code, log = self.run_arm(
            {"K31_STRATA_RESERVE_POLICY": 2, "K31_STRATA_FABLE_K1": 1},
            manager=unit_headless,
        )
        self.assertEqual((code, digits(log)), (0, MEASURED))
        self.assertIn("policy=2 context=131072 draft_rank=3 fable_k1=1", log)
        # Explicit K31_STRATA_FABLE_K1=0 from caller overrides manager and refuses Policy 2.
        code, log = self.run_arm(
            {"K31_STRATA_RESERVE_POLICY": 2, "K31_STRATA_FABLE_K1": 0},
            manager=FABLE,
        )
        self.assertNotEqual(code, 0)
        self.assertIn("[FATAL] Reserve policy 2 needs the engine's uniform", log)

    def test_opt_in_experiment_passthroughs_arrive_only_when_explicitly_set(self):
        opt_in = {
            "K31_STRATA_FABLE_K1": "1",
            "UBATCH_SIZE": "256",
            "K31_STRATA_LIB": "/tmp/custom-strata.so",
            "K31_STRATA_MATCH_ARENA_BYTES": "1",
            "K31_STRATA_EXACT_SUM": "1",
            "K31_STRATA_PIN_PLACEMENT": "1",
            "K31_STRATA_H2D_CALIBRATION": "/var/tmp/cal.txt",
            "K31_STRATA_GPU_EXPERTS_ONLY": "1",
            "K31_STRATA_TRACE_OUTPUT_DIGEST": "1",
            "K31_STRATA_TRACE_PREFILL_BLOCKS": "8",
            "K31_DSPARK_CAUSAL_IV": "1",
        }
        probe_lines = [
            "set -euo pipefail",
            'for k in ' + " ".join(opt_in.keys()) + ' UNRELATED_CALLER_VAR K31_GPU_HEADLESS K31_GPU_TEARDOWN_MARKER; do',
            '    if [[ -v "$k" ]]; then printf "%s=%s\\n" "$k" "${!k}"; else printf "%s=<UNSET>\\n" "$k"; fi',
            'done',
        ]
        probe_script = "\n".join(probe_lines) + "\n"

        def run_probe(caller):
            with tempfile.TemporaryDirectory() as tmp:
                scripts = Path(tmp) / "stage/report/scripts"
                scripts.mkdir(parents=True)
                shutil.copy(SCRIPTS / "live-arm.sh", scripts)
                tools = Path(tmp) / "bin"
                tools.mkdir()
                (tools / "systemd-run").write_text(STAND_IN)
                (tools / "nvidia-smi").write_text("#!/bin/bash\n")
                for tool in tools.iterdir():
                    tool.chmod(0o755)
                (tools / "unit.sh").write_text(probe_script)
                (tools / "unit-env").write_text("")
                env = {"PATH": f"{tools}:/usr/bin:/bin", **caller}
                out = subprocess.run(
                    ["bash", str(scripts / "live-arm.sh"), str(Path(tmp) / "out")],
                    env=env, text=True, capture_output=True,
                )
                self.assertEqual(out.returncode, 0, out.stderr)
                lease, = scripts.glob("lease.*")
                seen = {}
                for line in (lease / "live.log").read_text().splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        seen[k] = v
                return seen

        # Default: when unset in caller, none of the opt-in vars are injected.
        unset_seen = run_probe({"UNRELATED_CALLER_VAR": "leak", "K31_GPU_HEADLESS": "1", "K31_GPU_TEARDOWN_MARKER": "/x"})
        for key in (*opt_in.keys(), "UNRELATED_CALLER_VAR", "K31_GPU_HEADLESS", "K31_GPU_TEARDOWN_MARKER"):
            self.assertEqual(unset_seen[key], "<UNSET>", key)

        # Opt-in: every allowlisted variable arrives verbatim, while non-allowlisted variables stay unset.
        set_seen = run_probe({**opt_in, "UNRELATED_CALLER_VAR": "leak", "K31_GPU_HEADLESS": "1", "K31_GPU_TEARDOWN_MARKER": "/x"})
        for key, expected in opt_in.items():
            self.assertEqual(set_seen[key], expected, key)
        for blocked in ("UNRELATED_CALLER_VAR", "K31_GPU_HEADLESS", "K31_GPU_TEARDOWN_MARKER"):
            self.assertEqual(set_seen[blocked], "<UNSET>", blocked)

    def test_a_bad_value_is_refused_in_the_unit(self):
        code, log = self.run_arm({**given(REFERENCE), "K31_STRATA_RESERVE_GPU2_MB": "2928 --setenv=X=1"})
        self.assertNotEqual(code, 0)
        self.assertIn("K31_STRATA_RESERVE_GPU2_MB='2928 --setenv=X=1' must be a whole number of MiB", log)

    def test_only_the_allowlisted_variables_are_passed(self):
        text = (SCRIPTS / "live-arm.sh").read_text()
        expected_vars = (
            "K31_STRATA_RESERVE_POLICY",
            "K31_STRATA_RESERVE_GPU{0,1,2,3}_MB",
            "K31_STRATA_FABLE_K1",
            "UBATCH_SIZE",
            "K31_STRATA_LIB",
            "K31_STRATA_MATCH_ARENA_BYTES",
            "K31_STRATA_EXACT_SUM",
            "K31_STRATA_PIN_PLACEMENT",
            "K31_STRATA_H2D_CALIBRATION",
            "K31_STRATA_GPU_EXPERTS_ONLY",
            "K31_STRATA_TRACE_OUTPUT_DIGEST",
            "K31_STRATA_TRACE_PREFILL_BLOCKS",
            "K31_DSPARK_CAUSAL_IV",
        )
        for name in expected_vars:
            self.assertIn(name, text, name)
        self.assertNotIn("--setenv=K31_GPU_HEADLESS", text)
        self.assertNotIn("--setenv=K31_GPU_TEARDOWN_MARKER", text)
        # The receipt path, the fixed PCI device order (a constant, nothing of the caller's), and the loop above.
        self.assertEqual(text.count("--setenv="), 3)
        self.assertEqual(text.count("--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID \\\n"), 1)


class RunPyEnvPassthrough(unittest.TestCase):
    """Verify run.py launch_env defaults and opt-in env passthroughs without importing truth.py."""

    @classmethod
    def setUpClass(cls):
        run_path = SCRIPTS / "run.py"
        tree = ast.parse(run_path.read_text(), filename=str(run_path))
        fn_node = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "launch_env"
        )
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ns = {
            "os": os,
            "HERE": SCRIPTS,
            "STAGE": Path("/tmp/stage"),
            "FLOOR": 19 << 30,
            "PIN_CAP_GIB": 427,
            "truth": SimpleNamespace(port_number=lambda: 18080, STRATA=Path("/tmp/strata")),
        }
        exec(compile(mod, str(run_path), "exec"), ns)
        cls.launch_env = staticmethod(ns["launch_env"])

    def test_defaults_unchanged_when_unset(self):
        args = SimpleNamespace(context=8192, backend="direct", draft_mode="stock")
        with mock.patch.dict(os.environ, {}, clear=True):
            port, env = self.launch_env(args, Path("/tmp/out"), "GPU-0", "mixed")
        self.assertEqual(port, 18080)
        self.assertEqual(env["K31_STRATA_TRACE_PREFILL_BLOCKS"], "0")
        self.assertEqual(env["UBATCH_SIZE"], "512")

    def test_opt_in_prefill_blocks_and_ubatch_size_pass_through(self):
        args = SimpleNamespace(context=139264, backend="direct", draft_mode="stock")
        with mock.patch.dict(
            os.environ,
            {"K31_STRATA_TRACE_PREFILL_BLOCKS": "8", "UBATCH_SIZE": "256"},
            clear=True,
        ):
            _, env = self.launch_env(args, Path("/tmp/out"), "GPU-0", "mixed")
        self.assertEqual(env["K31_STRATA_TRACE_PREFILL_BLOCKS"], "8")
        self.assertEqual(env["UBATCH_SIZE"], "256")
        self.assertEqual(env["CTX_PER_AGENT"], "139264")


if __name__ == "__main__":
    unittest.main()
