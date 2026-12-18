"""Checks scripts/compare-placement.py on small synthetic demand traces."""
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "compare-placement.py"
spec = importlib.util.spec_from_file_location("compare_placement", SCRIPT)
compare_placement = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_placement)

HEADER = "# WP6-S1 demand v1\n"
SAME, DIFFER, INCOMPLETE = 0, 1, 2


def demand(block, layer, expert, rank, resident=-1, width=12, phase="verify"):
    return f"D\tp1\t{phase}\t{block}\t{layer}\t{expert}\t{rank}\t{resident}\t0\t{width}\t0\t0\t0\t{width}\n"


def routed(block, layer, route, cpu_us, phase="verify"):
    return f"B\tp1\t{phase}\t{block}\t{layer}\t{route:016x}\t{cpu_us:.6f}\t0\t1.5\t0.2\t0.1\n"


def output(block, layer, digest, rows=1, phase="verify"):
    return f"O\tp1\t{phase}\t{block}\t{layer}\t{rows}\t{digest:016x}\n"


LOG = ("[K31-Strata v12] H2D calibration loaded from /var/tmp/c.txt, digest 00000000deadbeef; no copies were timed\n"
       "[WP6-S1] CUDA0 frozen=0 slot_budget=866 hot_bytes=1 allocated_bytes=2\n"
       "[WP6-S1] CUDA1 frozen=0 slot_budget=866 hot_bytes=1 allocated_bytes=2\n"
       "[K31-Strata PIN] seed digest 0123456789abcdef (92 layers)\n")


def full_run(layers=3, cpu_rank=None, digests=True, prefill=True, bits=0, drop_layer=None):
    """One prefill pass and two verify passes over `layers` layers, two experts a block."""
    text = HEADER + "# O prompt phase verify_block layer rows output_bits_digest\n"
    passes = ([("prefill", 0)] if prefill else []) + [("verify", 1), ("verify", 2)]
    for phase, block in passes:
        for layer in range(1, layers + 1):
            if (phase, block, layer) == drop_layer:
                continue
            second = cpu_rank if cpu_rank is not None and (phase, layer) == ("verify", 2) else 1
            text += demand(block, layer, 7, 0, resident=0, phase=phase) + demand(block, layer, 40, second, phase=phase)
            text += routed(block, layer, 0xA000 + layer, 5.0, phase=phase)
            if digests:
                text += output(block, layer, 0xD000 + layer * 16 + block + bits, phase=phase)
    return text


class ComparePlacement(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, name, text):
        path = Path(self.dir.name) / name
        path.write_text(text)
        return str(path)

    def run_compare(self, a, b, logs=None, **options):
        out = io.StringIO()
        return compare_placement.compare(a, b, logs, out, **options), out.getvalue()

    def qualify(self, text_a, text_b, log_a=LOG, log_b=LOG):
        logs = None if log_a is None else [self.write("a.log", log_a), self.write("b.log", log_b)]
        return self.run_compare(self.write("a.tsv", text_a), self.write("b.tsv", text_b), logs, qualify=True, layers=3)

    def base(self, cpu_us=10.0, rank_of_7=1, route_l2=0xBEEF):
        return (HEADER + "R\t0\t0.012345678\n"
                + demand(0, 1, 7, rank_of_7) + demand(0, 1, 3, 0, resident=0) + routed(0, 1, 0xABC, cpu_us)
                + demand(0, 2, 9, 2) + routed(0, 2, route_l2, cpu_us))

    def test_timings_and_row_order_are_ignored(self):
        a = self.write("a.tsv", self.base(cpu_us=10.0))
        reordered = (HEADER + demand(0, 1, 3, 0, resident=0) + demand(0, 1, 7, 1) + routed(0, 1, 0xABC, 99.0)
                     + demand(0, 2, 9, 2) + routed(0, 2, 0xBEEF, 99.0))
        status, text = self.run_compare(a, self.write("b.tsv", reordered))
        self.assertEqual(status, SAME, text)
        self.assertIn("blocks compared: 2", text)
        self.assertIn("output bits: not compared", text)
        self.assertIn("RESULT: identical routing and placement\n", text)

    def test_placement_drift_is_located(self):
        a = self.write("a.tsv", self.base())
        b = self.write("b.tsv", self.base(rank_of_7=3))
        status, text = self.run_compare(a, b)
        self.assertEqual(status, DIFFER)
        self.assertIn("blocks with different routing: 0", text)
        self.assertIn("blocks with the same routing but different placement: 1", text)
        self.assertIn("first different placement: prompt p1 verify block 0 layer 1", text)
        self.assertIn("expert 7: rank 1 resident -1 width 0/12/12 vs rank 3", text)

    def test_routing_difference_is_separate_from_drift(self):
        a = self.write("a.tsv", self.base())
        b = self.write("b.tsv", self.base(route_l2=0xF00D))
        status, text = self.run_compare(a, b)
        self.assertEqual(status, DIFFER)
        self.assertIn("blocks with different routing: 1", text)
        self.assertIn("blocks with the same routing but different placement: 0", text)
        self.assertIn("first different routing: prompt p1 verify block 0 layer 2", text)

    def test_missing_blocks_are_not_a_match(self):
        a = self.write("a.tsv", self.base())
        b = self.write("b.tsv", self.base() + demand(1, 1, 5, 0) + routed(1, 1, 0x1, 1.0))
        status, text = self.run_compare(a, b)
        self.assertEqual(status, DIFFER)
        self.assertIn("only in second: 1", text)

    def test_two_empty_traces_are_not_a_match(self):
        empty = self.write("a.tsv", HEADER)
        status, text = self.run_compare(empty, empty)
        self.assertEqual(status, DIFFER)
        self.assertIn("no shared blocks", text)

    def test_log_digests(self):
        trace = self.write("a.tsv", self.base())
        first = self.write("a.log", LOG)
        status, text = self.run_compare(trace, trace, [first, self.write("b.log", LOG)])
        self.assertEqual(status, SAME, text)
        self.assertIn("seed digest: same (0123456789abcdef)", text)
        self.assertIn("slot budget CUDA0: same (866)", text)
        other = LOG.replace("0123456789abcdef", "fedcba9876543210")
        status, text = self.run_compare(trace, trace, [first, self.write("c.log", other)])
        self.assertEqual(status, DIFFER)
        self.assertIn("seed digest: DIFFERS", text)
        measured = "[K31-Strata v12] H2D calibration measured and saved to /var/tmp/c.txt, digest 00000000deadbeef\n"
        self.assertEqual(compare_placement.read_log(self.write("d.log", measured))["copy calibration digest"],
                         "00000000deadbeef")

    def slot_env(self, text):
        out = io.StringIO()
        return compare_placement.slot_env(self.write("first.log", text), out), out.getvalue()

    def test_slot_env_turns_the_first_log_into_settings_for_the_second_start(self):
        line = "[WP6-S1] CUDA{} frozen=0 slot_budget={} hot_bytes=1 allocated_bytes=2\n"
        status, text = self.slot_env("noise\n" + line.format(1, 870) + line.format(0, 866) + line.format(1, 870)
                                     + "[K31-Strata PIN] seed digest 0123456789abcdef (92 layers)\n")
        self.assertEqual(status, SAME)
        self.assertEqual(text.splitlines()[0], "K31_STRATA_MATCH_ARENA_BYTES=1")
        self.assertEqual(text.splitlines()[1:3], ["K31_STRATA_ARENA_GPU0_SLOTS=866", "K31_STRATA_ARENA_GPU1_SLOTS=870"])
        # A log without budgets, a log of two starts that disagree, and a log missing a rank are refused.
        self.assertEqual(self.slot_env("[K31-Strata PIN] seed digest 0123456789abcdef\n"), (INCOMPLETE, ""))
        self.assertEqual(self.slot_env(line.format(0, 866) + line.format(0, 865)), (INCOMPLETE, ""))
        self.assertEqual(self.slot_env(line.format(0, 866) + line.format(2, 866)), (INCOMPLETE, ""))

    def test_short_or_damaged_line_is_an_error(self):
        for name, text in (("short.tsv", "D\tp1\tverify\t0\t1\n"),
                           ("cut.tsv", "O\tp1\tverify\t0\t1\tx\tabc\n")):
            with self.assertRaises(SystemExit):
                compare_placement.read_trace(self.write(name, text))

    def test_output_bits_are_compared_and_attributed(self):
        a = self.write("a.tsv", full_run())
        status, text = self.run_compare(a, self.write("b.tsv", full_run()))
        self.assertEqual(status, SAME, text)
        self.assertIn("blocks with an output digest in both runs: 9", text)
        self.assertIn("RESULT: identical routing, placement and output bits", text)

        status, text = self.run_compare(a, self.write("c.tsv", full_run(bits=1)))
        self.assertEqual(status, DIFFER)
        self.assertIn("blocks with different output bits: 9", text)
        self.assertIn("blocks with the same routing and placement but different output bits: 9", text)
        self.assertIn("first different output bits: prompt p1 prefill block 0 layer 1", text)
        self.assertIn("routing and placement are the same in this block", text)

        # A placement change that also moves the bits is not counted as a bits-only difference.
        moved = full_run().replace(demand(1, 2, 40, 1), demand(1, 2, 40, 0)).replace(
            output(1, 2, 0xD000 + 2 * 16 + 1), output(1, 2, 0xFFFF))
        status, text = self.run_compare(a, self.write("d.tsv", moved))
        self.assertEqual(status, DIFFER)
        self.assertIn("blocks with different output bits: 1", text)
        self.assertIn("blocks with the same routing and placement but different output bits: 0", text)
        self.assertIn("placement differs in this block", text)

    def test_qualify_accepts_complete_matching_evidence(self):
        status, text = self.qualify(full_run(), full_run())
        self.assertEqual(status, SAME, text)
        self.assertIn("RESULT: QUALIFIED for routing, placement and output bits. "
                      "Logits still need the fixed-feed comparison.", text)

    def test_qualify_refuses_evidence_missing_from_both_runs(self):
        cases = {
            "no output digest": (full_run(digests=False), LOG, "blocks have no output digest"),
            "no prefill": (full_run(prefill=False), LOG, "no prefill blocks"),
            "partial pass": (full_run(drop_layer=("verify", 2, 3)), LOG, "1 of 3 passes do not cover layers 1 to 3"),
            "cpu expert": (full_run(cpu_rank=-1), LOG, "2 experts ran on the CPU teams"),
            "no seed digest": (full_run(), LOG.replace("[K31-Strata PIN] seed digest", "[x]"), "the log has no seed digest"),
            "no calibration": (full_run(), LOG.replace("H2D calibration loaded", "H2D"), "the log has no copy calibration digest"),
            "no slot budget": (full_run(), LOG.replace("CUDA1 frozen", "CUDA1 thawed"), "no slot budget line for CUDA1"),
            "empty": (HEADER, LOG, "the trace has no B, D or O lines"),
        }
        for name, (trace, log, expected) in cases.items():
            with self.subTest(name):
                status, text = self.qualify(trace, trace, log, log)
                self.assertEqual(status, INCOMPLETE, text)
                self.assertIn("missing in the first run: ", text)
                self.assertIn("missing in the second run: ", text)
                self.assertIn(expected, text)
                self.assertIn("RESULT: NOT QUALIFIED, the evidence is incomplete", text)

    def test_qualify_needs_logs_and_verify_blocks(self):
        status, text = self.qualify(full_run(), full_run(), log_a=None)
        self.assertEqual(status, INCOMPLETE)
        self.assertIn("no server log (pass --logs)", text)
        prefill_only = "".join(line + "\n" for line in full_run().splitlines() if "\tverify\t" not in line)
        status, text = self.qualify(prefill_only, prefill_only)
        self.assertEqual(status, INCOMPLETE)
        self.assertIn("no verify blocks", text)

    def test_allow_placement_still_requires_routing_and_bits(self):
        # The slot-count test: expert 40 moves to rank 0 in one block and the budgets differ.
        moved = full_run().replace(demand(1, 2, 40, 1), demand(1, 2, 40, 0))
        other_log = LOG.replace("slot_budget=866", "slot_budget=700").replace("0123456789abcdef", "fedcba9876543210")
        status, text = self.qualify(full_run(), moved, LOG, other_log)
        self.assertEqual(status, DIFFER)

        logs = [self.write("a.log", LOG), self.write("b.log", other_log)]
        a, b = self.write("a.tsv", full_run()), self.write("b.tsv", moved)
        status, text = self.run_compare(a, b, logs, qualify=True, layers=3, allow_placement=True)
        self.assertEqual(status, SAME, text)
        self.assertIn("seed digest: differs, as allowed", text)
        self.assertIn("slot budget CUDA0: differs, as allowed", text)
        self.assertIn("RESULT: QUALIFIED for routing and output bits (1 blocks placed differently, as allowed).", text)

        # The calibration digest is not placement, and output bits may not move.
        status, text = self.run_compare(a, b, [logs[0], self.write("c.log", LOG.replace("deadbeef", "deadbee0"))],
                                        qualify=True, layers=3, allow_placement=True)
        self.assertEqual(status, DIFFER)
        self.assertIn("copy calibration digest: DIFFERS", text)
        bits = self.write("d.tsv", moved.replace(output(1, 2, 0xD000 + 2 * 16 + 1), output(1, 2, 0xFFFF)))
        status, text = self.run_compare(a, bits, logs, qualify=True, layers=3, allow_placement=True)
        self.assertEqual(status, DIFFER)
        self.assertIn("placement differs in this block", text)

    def test_qualify_reports_a_difference_with_complete_evidence(self):
        status, text = self.qualify(full_run(), full_run(bits=1))
        self.assertEqual(status, DIFFER)
        self.assertIn("RESULT: NOT QUALIFIED, the runs differ", text)
        # A digest present in one log only is a difference under --qualify, and a gap in that run.
        status, text = self.qualify(full_run(), full_run(), LOG, LOG.replace("[K31-Strata PIN] seed digest", "[x]"))
        self.assertEqual(status, INCOMPLETE)
        self.assertIn("seed digest: only in first log", text)
        self.assertIn("missing in the second run: the log has no seed digest", text)
        self.assertIn("and the runs differ", text)


if __name__ == "__main__":
    unittest.main()
