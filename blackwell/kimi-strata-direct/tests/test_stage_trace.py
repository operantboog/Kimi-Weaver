"""Checks scripts/stage-trace.py on synthetic stage lines."""
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "stage-trace.py"
spec = importlib.util.spec_from_file_location("stage_trace", SCRIPT)
stage_trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage_trace)


def line(rows, dense, router, hot, cold, copy=1.0, layers=92, span=None, prefix=""):
    span = dense + router + hot + cold if span is None else span
    return (f"{prefix}[STRATA-FABLE-TARGET] rows={rows} layers={layers} span_ms={span:.3f} dense_shared_io_ms={dense:.3f} "
            f"router_plan_ms={router:.3f} hot_moe_attributed_ms={hot:.3f} cold_compute_attributed_ms={cold:.3f} "
            f"copy_overlapped_ms={copy:.3f} prior_min=0.0600 prior_max=0.0850\n")


def model(rows, jitter=0.0):
    """dense 10 + 1/row, router 2 + 0.5/row, hot 3 + 2/row, cold 5 + 4/row."""
    return line(rows, 10 + rows + jitter, 2 + 0.5 * rows, 3 + 2 * rows, 5 + 4 * rows - jitter, copy=2.0 * rows)


def waits(rows, span, outside, in_ready, busy=10, held=(0.0, 0.0, 3.0, 0.5), last=(0, 0, 20, 4),
          out_consumed=0.0, gpu_join=12.0, layers=92, join_blocked=60, card_layers=300, last_cold=15,
          in_copy=4.0, tail=1.5, seen_late=0.25, cross=1.5, cross_layers=3):
    """The second line of a pass. route 2, pin_copy 0, enqueue 3, cpu_join 0, fold 1."""
    return (f"[STRATA-WAITS] rows={rows} layers={layers} span_ms={span:.3f} host_outside_ms={outside:.3f} "
            f"in_ready_ms={in_ready:.3f} out_consumed_ms={out_consumed:.3f} route_ms=2.000 pin_copy_ms=0.000 "
            f"enqueue_ms=3.000 cpu_join_ms=0.000 gpu_join_ms={gpu_join:.3f} fold_ms=1.000 "
            f"in_copy_gpu_ms={in_copy:.3f} dense_tail_ms={tail:.3f} dense_tail_layers={busy} "
            f"out_blocked=0 join_blocked={join_blocked} card_layers={card_layers} "
            f"idle_card_ms=7.500 seen_late_ms={seen_late:.3f} cross_ms={cross:.3f} cross_layers={cross_layers} held_ms={'/'.join(f'{value:.3f}' for value in held)} "
            f"last_layers={'/'.join(str(value) for value in last)} last_cold_layers={last_cold}\n")


def traced(rows, in_ready, outside, **changes):
    """A stage line and its wait line that agree: dense = outside + in_ready, routed layers 18 ms."""
    dense = outside + in_ready
    return line(rows, dense, 2, 10, 6) + waits(rows, dense + 18, outside, in_ready, **changes)


class StageTrace(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)

    def run_tool(self, text, *arguments, name="server.log"):
        path = self.root / name
        path.write_text(text)
        out = io.StringIO()
        status = stage_trace.main([str(path), *arguments], out=out)
        return status, out.getvalue()

    def test_the_fit_recovers_a_known_cost_per_pass_and_per_row(self):
        text = "".join(model(rows, jitter) for rows in (1, 3, 7) for jitter in (-0.2, 0.0, 0.2))
        target = self.root / "out.json"
        status, report = self.run_tool(text, "--json", str(target))
        self.assertEqual(status, 0, report)
        fit = json.loads(target.read_text())["fit"]
        expected = {"span": (20, 7.5), "dense_shared_io": (10, 1), "router_plan": (2, 0.5),
                    "hot_moe": (3, 2), "cold_compute": (5, 4), "copy_overlapped": (0, 2)}
        for field, (per_pass, per_row) in expected.items():
            self.assertAlmostEqual(fit[field]["per_pass_ms"], per_pass, places=6, msg=field)
            self.assertAlmostEqual(fit[field]["per_row_ms"], per_row, places=6, msg=field)
        self.assertAlmostEqual(fit["span"]["rms_ms"], 0.0, places=6)
        self.assertIn("costs 20.00 ms before its first row and 7.50 ms for each row", report)
        self.assertIn("largest part of the cost per pass is dense_shared_io (10.00 ms)", report)

    def test_medians_are_reported_per_row_count(self):
        text = model(3) + model(1) + model(3, 0.4) + model(3, -0.4) + "unrelated line\n"
        status, report = self.run_tool(text)
        self.assertEqual(status, 0)
        self.assertIn("4 decode passes over all 92 routed layers", report)
        rows = [entry.split() for entry in report.splitlines() if entry.strip().startswith(("1 ", "3 "))]
        self.assertEqual([entry[:3] for entry in rows], [["1", "1", "27.50"], ["3", "3", "42.50"]])

    def test_one_row_count_gives_a_table_and_no_fit(self):
        status, report = self.run_tool(model(3) * 4)
        self.assertEqual(status, 0)
        self.assertIn("No fit: all passes have the same number of rows", report)

    def test_a_timestamp_before_the_tag_is_accepted(self):
        status, report = self.run_tool(model(1).replace("[STRATA", "12:00:01.123 srv [STRATA") + model(2))
        self.assertEqual(status, 0)
        self.assertIn("2 decode passes", report)

    def test_warm_up_passes_can_be_left_out_of_each_log(self):
        slow = line(1, 500, 2, 3, 5)
        first = self.root / "a.log"
        second = self.root / "b.log"
        first.write_text(slow + model(1) + model(3))
        second.write_text(slow + model(1) + model(7))
        out = io.StringIO()
        self.assertEqual(stage_trace.main([str(first), str(second), "--skip", "1"], out=out), 0)
        self.assertIn("4 decode passes", out.getvalue())
        self.assertIn("costs 20.00 ms before its first row", out.getvalue())

    def test_a_clamped_remainder_is_called_out(self):
        clamped = line(2, 0.0, 4, 20, 30, span=50.0)
        status, report = self.run_tool(model(1) + clamped)
        self.assertEqual(status, 0)
        self.assertIn("in 1 passes the routed stages add up to more than the span", report)
        status, report = self.run_tool(model(1) + model(2))
        self.assertNotIn("add up to more than the span", report)

    def test_another_layer_count_is_left_out_and_said(self):
        status, report = self.run_tool(model(1) + model(3) + line(3, 1, 1, 1, 1, layers=40))
        self.assertEqual(status, 0)
        self.assertIn("2 decode passes", report)
        self.assertIn("1 lines report another layer count", report)

    def test_ms_per_output_uses_the_given_outputs_per_pass(self):
        status, report = self.run_tool(model(1) + model(3), "--outputs-per-pass", "1=1", "3=2.5")
        self.assertEqual(status, 0)
        table = [entry.split() for entry in report.splitlines() if entry.strip().startswith(("1 ", "3 "))]
        self.assertEqual([entry[-1] for entry in table], ["27.50", "17.00"])

    def test_wide_scatter_is_called_out(self):
        text = "".join(line(rows, dense, 1, 1, 1) for rows in (1, 3) for dense in (1, 60))
        status, report = self.run_tool(text)
        self.assertEqual(status, 0)
        self.assertIn("scatter widely around the line", report)

    def test_the_host_section_needs_wait_lines(self):
        status, report = self.run_tool(model(1) + model(3))
        self.assertEqual(status, 0)
        self.assertNotIn("Host thread", report)

    def test_wait_lines_give_the_host_section(self):
        text = traced(7, 20, 58) + traced(7, 22, 60) + traced(7, 24, 62, held=(0.0, 0.0, 5.0, 1.5), last=(0, 0, 30, 6))
        target = self.root / "out.json"
        status, report = self.run_tool(text, "--json", str(target))
        self.assertEqual(status, 0, report)
        self.assertIn("Host thread, from the wait lines of 3 passes", report)
        section = report[report.index("Host thread"):]
        table = [entry.split() for entry in section.splitlines() if entry.strip().startswith("7 ")]
        # rows, passes, span, host_outside, in_ready, out_consumed, route, pin_copy, enqueue, cpu_join, gpu_join, fold
        self.assertEqual(table[0], ["7", "3", "100.00", "60.00", "22.00", "0.00", "2.00", "0.00", "3.00",
                                    "0.00", "12.00", "1.00"])
        self.assertEqual(table[1], ["7", "4.00", "1.50", "10.0"])
        # rows, host_outside, cross, cross_layers, per crossing, per other gap: (60 - 1.5) / 88
        self.assertEqual(table[2], ["7", "60.00", "1.50", "3.0", "0.500", "0.665"])
        self.assertEqual(table[3][:5], ["7", "60.0", "300.0", "7.50", "0.25"])
        self.assertIn("0.00 0.00 3.67 0.83 / 0.0 0.0 23.3 4.7 / 15.0", section)
        self.assertIn("7 rows: the card still had dense work to finish at 10 of 92 layers", section)
        self.assertIn("the host's graph walk sets the pace of the dense part", section)
        self.assertIn("Waiting on one card alone cost 4.50 ms a pass, 3.67 ms of it on card 2", section)
        self.assertNotIn("differs from host_outside", section)
        summary = json.loads(target.read_text())["waits"]
        self.assertEqual(summary["passes"], 3)
        self.assertEqual(summary["lines_disagree"], 0)
        self.assertAlmostEqual(summary["groups"][0]["mean_held_ms"][2], 11 / 3)

    def test_a_dense_tail_at_most_layers_reads_as_card_paced(self):
        status, report = self.run_tool(traced(1, 60, 8, busy=90, tail=50.0) + traced(3, 10, 58, busy=5) +
                                       traced(2, 30, 30, busy=46))
        self.assertEqual(status, 0)
        section = report[report.index("Host thread"):]
        self.assertIn("1 row: the card still had dense work to finish at 90 of 92 layers when the host could "
                      "only wait: the cards set the pace of the dense part.", section)
        self.assertIn("3 rows: the card still had dense work to finish at 5 of 92 layers when the host could "
                      "only wait: the cards had run dry before the host came back", section)
        # Exactly half the layers is not "most".
        self.assertIn("2 rows: the card still had dense work to finish at 46 of 92 layers when the host could "
                      "only wait: the cards had run dry", section)

    def test_passes_without_a_wait_line_are_counted(self):
        status, report = self.run_tool(model(3) + traced(3, 20, 58) + model(3))
        self.assertEqual(status, 0)
        self.assertIn("3 decode passes", report)
        self.assertIn("wait lines of 1 passes", report)
        self.assertIn("2 passes have no wait line", report)

    def test_a_wait_line_of_another_pass_or_a_broken_one_is_not_used(self):
        stage = line(3, 78, 2, 10, 6)
        other_span = waits(3, 95.0, 58, 20)
        other_rows = waits(7, 96.0, 58, 20)
        broken = waits(3, 96.0, 58, 20).replace("gpu_join_ms=12.000 ", "")
        uneven = waits(3, 96.0, 58, 20, last=(0, 0, 20))
        orphan = waits(3, 96.0, 58, 20)
        for bad in (other_span, other_rows, broken, uneven):
            status, report = self.run_tool(stage + bad)
            self.assertEqual(status, 0)
            self.assertNotIn("Host thread", report, bad)
        # A wait line before any stage line, and a second wait line for the same pass.
        status, report = self.run_tool(orphan + stage + orphan + waits(3, 96.0, 1, 1))
        self.assertEqual(status, 0)
        self.assertIn("wait lines of 1 passes", report)
        self.assertIn(" 58.00 ", report)

    def test_two_lines_that_do_not_add_up_are_called_out(self):
        text = traced(3, 20, 58) + line(3, 78, 2, 10, 6) + waits(3, 96.0, 50, 20)
        status, report = self.run_tool(text)
        self.assertEqual(status, 0)
        self.assertIn("in 1 passes dense_shared_io differs from host_outside + in_ready + out_consumed", report)

    def test_no_trace_line_a_missing_file_and_bad_options_exit_2(self):
        self.assertEqual(self.run_tool("nothing here\n")[0], 2)
        self.assertEqual(self.run_tool(line(1, 1, 1, 1, 1, layers=40))[0], 2)
        out = io.StringIO()
        self.assertEqual(stage_trace.main([str(self.root / "absent.log")], out=out), 2)
        self.assertEqual(self.run_tool(model(1), "--outputs-per-pass", "three=2")[0], 2)
        self.assertEqual(self.run_tool(model(1), "--outputs-per-pass", "3=0")[0], 2)
        self.assertEqual(self.run_tool(model(1), "--skip", "-1")[0], 2)


if __name__ == "__main__":
    unittest.main()
