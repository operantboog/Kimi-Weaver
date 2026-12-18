#!/usr/bin/env python3
"""Break the time of a Kimi decode pass into stages, and into a part that every pass pays
and a part that grows with the number of rows.

Start the server with K31_STRATA_FABLE_STAGE_TRACE=1. Each decode pass that walks all 92
routed layers then writes one line to the log:

  [STRATA-FABLE-TARGET] rows=3 layers=92 span_ms=... dense_shared_io_ms=... router_plan_ms=...
      hot_moe_attributed_ms=... cold_compute_attributed_ms=... copy_overlapped_ms=... prior_min=... prior_max=...

  stage-trace.py server.log [more.log ...] [--skip 8] [--outputs-per-pass 1=1 3=1.9 7=3.3] [--json out.json]

What the fields are, from the backend (k31_strata_backend.cu and k31_strata_fable.hpp):

  span             from the moment the first routed layer began to wait for its input to the
                   end of the last routed layer. The output head, sampling, the drafter and
                   the server loop are outside it
  router_plan      per layer, from entry to the end of routing and planning, summed
  hot_moe          per layer, the smaller of the routed wall time and the slowest card's
                   hot-expert kernel time, summed
  cold_compute     per layer, the routed wall time less that hot part, summed. It holds the
                   wait for cold copies, not only arithmetic
  dense_shared_io  span less the three above: attention, the shared expert, the dense
                   layers and waiting between layers. It is a remainder, clamped at zero
  copy_overlapped  per layer, the slowest card's host-to-device copy time, summed. It runs
                   under the other stages, so it is not added to them

The fit uses every pass: time = per_pass + per_row x rows, by least squares. per_pass is the
cost a pass pays however few rows it carries. It is the part of the fixed time per output
that lies inside the routed layers, which is where a change to this backend can act. The fit
needs at least two different row counts, so collect runs at 1, 3 and 7 rows.

With K31_STRATA_WAIT_TRACE=1 as well (it turns the stage trace on by itself), each pass
writes a second line, [STRATA-WAITS], and the report gains a section on the host thread:

  host_outside     span less the eight parts below: the host's time between two routed
                   layers, which is the graph walk that issues the dense kernels and the
                   crossings from one card to the next. The cards can run while the host is
                   here, so it is neither all waiting nor all launching
  in_ready         issuing the kernel and copies that bring the layer's input and routing
                   scores to the host, then the spin until they are there. The spin cannot
                   end before the card has finished the dense work issued before the layer
  out_consumed     spin until the previous layer's output had been copied back to the cards
  route            top-k, bias and the placement plan on the CPU (router_plan above)
  pin_copy         host copies into pinned staging
  enqueue          issuing every card's copies and kernels
  cpu_join         waiting for the CPU teams' experts
  gpu_join         spin for each card in rank order, until it had finished
  fold             the rest of the join: adding each card's output on the host as soon as it
                   had finished, the residency tables, and the trace's own reading of the
                   cards' timers. The host waits for a card, folds it, then waits for the
                   next, so these two alternate

  dense_shared_io of the first line = host_outside + in_ready + out_consumed.

  in_copy_gpu      inside in_ready: the card's own time for that kernel and those copies,
                   from the card's timers
  dense_tail       inside in_ready: the spin less in_copy_gpu, floored at zero per layer. It
                   is how long the card still had dense work to finish once the host had
                   issued everything and could only wait
  dense_tail_layers  layers where that tail was above 0.010 ms. When it is most layers, the
                   cards set the pace of the dense part. When it is few, the cards had run
                   dry before the host came back, and the host's graph walk sets the pace.
                   A tail says the card had work left at that moment, not that it was busy
                   all the time before it
  join_blocked     cards not finished when their turn came in rank order, out of card_layers
                   cards with work
  idle_card        card time spent finished while another card of the same layer still ran
  held, by card    time a layer waited for that card alone: its finish less the finish of
                   the card before it
  last, by card    layers that card finished last; last_cold of them had a cold copy
  seen_late        over the cards the host waited for: when the host saw the card finished,
                   less the finish used above. Near zero when the two clocks agree
  cross            inside host_outside: the gaps before the cross_layers routed layers whose
                   input is on another card than the layer before. A gap runs from the end of
                   one routed layer to the entry of the next

A card's finish is the host's clock when it issued the card's first event, plus the card's
own time from that event to its last. The host does not look at the cards for it, so it
waits for them and folds them in the engine's own order, with and without the trace.

Exit status: 0 report printed, 2 no usable trace line or a usage error.
Only the Python standard library is used.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

STAGES = ("dense_shared_io", "router_plan", "hot_moe", "cold_compute")
LINE = re.compile(
    r"\[STRATA-FABLE-TARGET\] rows=(\d+) layers=(\d+) span_ms=([-\d.]+) dense_shared_io_ms=([-\d.]+) "
    r"router_plan_ms=([-\d.]+) hot_moe_attributed_ms=([-\d.]+) cold_compute_attributed_ms=([-\d.]+) "
    r"copy_overlapped_ms=([-\d.]+) prior_min=([-\d.]+) prior_max=([-\d.]+)")
FIELDS = ("span", *STAGES, "copy_overlapped")
CLAMP_SLACK_MS = 0.01  # the line prints three decimals per field

WAITS_LINE = re.compile(r"\[STRATA-WAITS\] (.*)")
WAIT_PARTS = ("in_ready", "out_consumed", "route", "pin_copy", "enqueue", "cpu_join", "gpu_join", "fold")
WAIT_MS = ("host_outside", *WAIT_PARTS, "in_copy_gpu", "dense_tail", "idle_card", "seen_late", "cross")
WAIT_COUNTS = ("dense_tail_layers", "out_blocked", "join_blocked", "card_layers", "last_cold_layers",
               "cross_layers")
WAIT_BY_CARD = ("held_ms", "last_layers")
WAIT_SLACK_MS = 0.02  # the two lines print three decimals per field, and a sum has ten of them


def read_waits(text):
    """The fields of one [STRATA-WAITS] line, or None when a field is missing or unreadable."""
    pairs = dict(token.split("=", 1) for token in text.split() if "=" in token)
    try:
        waits = {"rows": int(pairs["rows"]), "layers": int(pairs["layers"]), "span": float(pairs["span_ms"])}
        for name in WAIT_MS:
            waits[name] = float(pairs[name + "_ms"])
        for name in WAIT_COUNTS:
            waits[name] = int(pairs[name])
        waits["held_ms"] = [float(value) for value in pairs["held_ms"].split("/")]
        waits["last_layers"] = [int(value) for value in pairs["last_layers"].split("/")]
    except (KeyError, ValueError):
        return None
    if len(waits["held_ms"]) != len(waits["last_layers"]):
        return None
    return waits


def read_passes(path, skip):
    """Returns the passes of one log, in order, without its first `skip`."""
    passes = []
    with open(path, errors="replace") as handle:
        for line in handle:
            match = LINE.search(line)
            if not match:
                # The wait line follows the stage line of its own pass.
                match = WAITS_LINE.search(line)
                waits = read_waits(match.group(1)) if match else None
                if waits and passes and "waits" not in passes[-1] and \
                        all(waits[key] == passes[-1][key] for key in ("rows", "layers", "span")):
                    passes[-1]["waits"] = waits
                continue
            numbers = [float(value) for value in match.groups()[2:8]]
            passes.append({"rows": int(match.group(1)), "layers": int(match.group(2)),
                           **dict(zip(FIELDS, numbers))})
    return passes[skip:]


def summarise_waits(whole):
    """The host-thread section, from the passes that carry a wait line. None without one."""
    traced = [p for p in whole if "waits" in p]
    if not traced:
        return None
    by_rows = {}
    for entry in traced:
        by_rows.setdefault(entry["rows"], []).append(entry)
    groups = []
    for rows in sorted(by_rows):
        group = [p["waits"] for p in by_rows[rows]]
        cards = max(len(w["held_ms"]) for w in group)
        same = [w for w in group if len(w["held_ms"]) == cards]
        groups.append({
            "rows": rows, "passes": len(group),
            "median_ms": {name: statistics.median(w[name] for w in group) for name in ("span", *WAIT_MS)},
            "mean": {name: statistics.fmean(w[name] for w in group) for name in (*WAIT_COUNTS, "idle_card", "seen_late")},
            "mean_held_ms": [statistics.fmean(w["held_ms"][g] for w in same) for g in range(cards)],
            "mean_last_layers": [statistics.fmean(w["last_layers"][g] for w in same) for g in range(cards)],
        })
    # dense_shared_io is a remainder of the same clock readings, so the two lines must agree.
    disagree = sum(1 for p in traced
                   if p["dense_shared_io"] > 0 and p["waits"]["host_outside"] > 0 and
                   abs(p["dense_shared_io"] - (p["waits"]["host_outside"] + p["waits"]["in_ready"] +
                                               p["waits"]["out_consumed"])) > WAIT_SLACK_MS)
    return {"passes": len(traced), "without_wait_line": len(whole) - len(traced),
            "groups": groups, "lines_disagree": disagree}


def percentile(values, share):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def fit_line(points):
    """Least squares of y = a + b x. Returns (a, b, rms of the residuals)."""
    count = len(points)
    mean_x = sum(x for x, _ in points) / count
    mean_y = sum(y for _, y in points) / count
    spread = sum((x - mean_x) ** 2 for x, _ in points)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / spread
    start = mean_y - slope * mean_x
    rms = (sum((y - start - slope * x) ** 2 for x, y in points) / count) ** 0.5
    return start, slope, rms


def summarise(passes, layers):
    """Everything the report prints, as plain data."""
    whole = [p for p in passes if p["layers"] == layers]
    by_rows = {}
    for entry in whole:
        by_rows.setdefault(entry["rows"], []).append(entry)
    groups = []
    for rows in sorted(by_rows):
        group = by_rows[rows]
        medians = {field: statistics.median(p[field] for p in group) for field in FIELDS}
        clamped = sum(1 for p in group
                      if p["router_plan"] + p["hot_moe"] + p["cold_compute"] > p["span"] + CLAMP_SLACK_MS)
        groups.append({"rows": rows, "passes": len(group), "median_ms": medians,
                       "p90_span_ms": percentile([p["span"] for p in group], 0.9),
                       "stages_exceed_span": clamped})
    fit = None
    if len(by_rows) >= 2:
        fit = {}
        for field in FIELDS:
            start, slope, rms = fit_line([(p["rows"], p[field]) for p in whole])
            fit[field] = {"per_pass_ms": start, "per_row_ms": slope, "rms_ms": rms}
    return {"layers": layers, "passes": len(whole), "other_layer_counts": len(passes) - len(whole),
            "groups": groups, "fit": fit, "waits": summarise_waits(whole)}


def share(part, whole):
    return f"{100.0 * part / whole:3.0f}%" if whole > 0 else "  - "


def print_report(summary, outputs, out):
    print(f"{summary['passes']} decode passes over all {summary['layers']} routed layers", file=out)
    if summary["other_layer_counts"]:
        print(f"NOTE: {summary['other_layer_counts']} lines report another layer count and were left out", file=out)
    print("", file=out)
    print("Median per pass, in ms, with the share of the span. copy_overlapped runs under the other stages.", file=out)
    header = f"{'rows':>4} {'passes':>6} {'span':>8} {'p90':>8}"
    for stage in STAGES:
        header += f" {stage:>18}"
    header += f" {'copy_overlapped':>16}"
    if outputs:
        header += f" {'ms_per_output':>14}"
    print(header, file=out)
    for group in summary["groups"]:
        medians = group["median_ms"]
        row = f"{group['rows']:>4} {group['passes']:>6} {medians['span']:>8.2f} {group['p90_span_ms']:>8.2f}"
        for stage in STAGES:
            row += f" {medians[stage]:>12.2f} {share(medians[stage], medians['span'])}"
        row += f" {medians['copy_overlapped']:>16.2f}"
        if outputs:
            per = outputs.get(group["rows"])
            row += f" {medians['span'] / per:>14.2f}" if per else f" {'-':>14}"
        print(row, file=out)
    clamped = sum(group["stages_exceed_span"] for group in summary["groups"])
    if clamped:
        print(f"NOTE: in {clamped} passes the routed stages add up to more than the span, so "
              "dense_shared_io was clamped to 0 there. Treat the split of those passes as unreliable.", file=out)
    print("", file=out)
    if summary["fit"] is None:
        print("No fit: all passes have the same number of rows. Add runs at other row counts "
              "to separate the cost per pass from the cost per row.", file=out)
        return
    print("Fit over all passes: time = per_pass + per_row x rows", file=out)
    print(f"{'stage':<18} {'per_pass_ms':>12} {'per_row_ms':>11} {'rms_ms':>8}", file=out)
    for field in FIELDS:
        entry = summary["fit"][field]
        print(f"{field:<18} {entry['per_pass_ms']:>12.2f} {entry['per_row_ms']:>11.2f} {entry['rms_ms']:>8.2f}", file=out)
    span = summary["fit"]["span"]
    largest = max(STAGES, key=lambda stage: summary["fit"][stage]["per_pass_ms"])
    print("", file=out)
    print(f"Inside the routed layers a pass costs {span['per_pass_ms']:.2f} ms before its first row and "
          f"{span['per_row_ms']:.2f} ms for each row. The largest part of the cost per pass is {largest} "
          f"({summary['fit'][largest]['per_pass_ms']:.2f} ms).", file=out)
    if span["rms_ms"] > 0.25 * max(span["per_pass_ms"], 1e-9):
        print("NOTE: the passes scatter widely around the line (rms above a quarter of the cost per pass). "
              "Look at the per-row table before trusting the fit.", file=out)


def print_waits(waits, layers, out):
    print("", file=out)
    print(f"Host thread, from the wait lines of {waits['passes']} passes. Median per pass, in ms.", file=out)
    if waits["without_wait_line"]:
        print(f"NOTE: {waits['without_wait_line']} passes have no wait line and are left out of this part", file=out)
    header = f"{'rows':>4} {'passes':>6} {'span':>8}"
    for name in ("host_outside", *WAIT_PARTS):
        header += f" {name:>12}"
    print(header, file=out)
    for group in waits["groups"]:
        medians = group["median_ms"]
        row = f"{group['rows']:>4} {group['passes']:>6} {medians['span']:>8.2f}"
        for name in ("host_outside", *WAIT_PARTS):
            row += f" {medians[name]:>12.2f}"
        print(row, file=out)
    print("", file=out)
    print("Inside in_ready, median per pass in ms, and the mean number of layers with a dense tail.", file=out)
    print(f"{'rows':>4} {'in_copy_gpu':>12} {'dense_tail':>12} {'dense_tail_layers':>18}", file=out)
    for group in waits["groups"]:
        medians = group["median_ms"]
        print(f"{group['rows']:>4} {medians['in_copy_gpu']:>12.2f} {medians['dense_tail']:>12.2f} "
              f"{group['mean']['dense_tail_layers']:>18.1f}", file=out)
    print("", file=out)
    print("Between routed layers: the host's time outside them, and the part of it in the gaps where", file=out)
    print("the next layer's input is on another card. Median per pass in ms, mean count, ms per gap.", file=out)
    print(f"{'rows':>4} {'host_outside':>12} {'cross':>8} {'cross_layers':>13} {'per_crossing':>13} {'per_other_gap':>14}",
          file=out)
    for group in waits["groups"]:
        medians = group["median_ms"]
        crossings = group["mean"]["cross_layers"]
        others = layers - 1 - crossings
        print(f"{group['rows']:>4} {medians['host_outside']:>12.2f} {medians['cross']:>8.2f} {crossings:>13.1f} "
              f"{medians['cross'] / crossings if crossings else 0.0:>13.3f} "
              f"{(medians['host_outside'] - medians['cross']) / others if others > 0 else 0.0:>14.3f}", file=out)
    print("", file=out)
    print("The expert join, mean per pass. held and last are by card, in rank order.", file=out)
    print(f"{'rows':>4} {'cards_not_done':>15} {'of_card_layers':>15} {'idle_card_ms':>13} {'seen_late_ms':>13}  "
          "held_ms / last_layers / last_cold_layers", file=out)
    for group in waits["groups"]:
        mean = group["mean"]
        held = " ".join(f"{value:.2f}" for value in group["mean_held_ms"])
        last = " ".join(f"{value:.1f}" for value in group["mean_last_layers"])
        print(f"{group['rows']:>4} {mean['join_blocked']:>15.1f} {mean['card_layers']:>15.1f} "
              f"{mean['idle_card']:>13.2f} {mean['seen_late']:>13.2f}  "
              f"{held} / {last} / {mean['last_cold_layers']:.1f}", file=out)
    print("", file=out)
    for group in waits["groups"]:
        busy = group["mean"]["dense_tail_layers"]
        medians = group["median_ms"]
        pace = ("the cards set the pace of the dense part" if 2 * busy > layers else
                "the cards had run dry before the host came back, so the host's graph walk sets "
                "the pace of the dense part")
        held = group["mean_held_ms"]
        worst = max(range(len(held)), key=held.__getitem__) if held else 0
        rows = f"{group['rows']} row{'' if group['rows'] == 1 else 's'}"
        print(f"{rows}: the card still had dense work to finish at {busy:.0f} of {layers} layers when the host "
              f"could only wait: {pace}. Waiting on one card alone cost {sum(held):.2f} ms a pass, "
              f"{held[worst] if held else 0.0:.2f} ms of it on card {worst}. The expert join took "
              f"{medians['gpu_join']:.2f} ms.", file=out)
    if waits["lines_disagree"]:
        print(f"NOTE: in {waits['lines_disagree']} passes dense_shared_io differs from host_outside + in_ready + "
              "out_consumed by more than rounding. The two lines should come from the same build.", file=out)


def parse_outputs(pairs):
    outputs = {}
    for pair in pairs:
        rows, _, value = pair.partition("=")
        try:
            outputs[int(rows)] = float(value)
        except ValueError:
            raise SystemExit(f"--outputs-per-pass takes ROWS=OUTPUTS, for example 3=1.9. Got '{pair}'.")
        if outputs[int(rows)] <= 0:
            raise SystemExit(f"--outputs-per-pass needs a positive number of outputs. Got '{pair}'.")
    return outputs


def main(argv=None, out=sys.stdout):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", help="server logs written with K31_STRATA_FABLE_STAGE_TRACE=1")
    parser.add_argument("--skip", type=int, default=0, help="leave out the first N passes of each log (warm-up)")
    parser.add_argument("--layers", type=int, default=92, help="routed layers a whole pass walks (default 92)")
    parser.add_argument("--outputs-per-pass", nargs="*", default=[], metavar="ROWS=OUTPUTS",
                        help="mean committed tokens of a pass with that many rows, to print ms per output")
    parser.add_argument("--json", help="also write the summary to this file")
    try:
        arguments = parser.parse_args(argv)
    except SystemExit as stop:
        return 2 if stop.code else 0
    if arguments.skip < 0:
        print("ERROR: --skip cannot be negative", file=out)
        return 2
    try:
        outputs = parse_outputs(arguments.outputs_per_pass)
    except SystemExit as stop:
        print(f"ERROR: {stop}", file=out)
        return 2
    passes = []
    for path in arguments.logs:
        if not Path(path).is_file():
            print(f"ERROR: {path} is not a file", file=out)
            return 2
        passes += read_passes(path, arguments.skip)
    summary = summarise(passes, arguments.layers)
    if summary["passes"] == 0:
        print("ERROR: no [STRATA-FABLE-TARGET] line for a whole pass was found. "
              "Start the server with K31_STRATA_FABLE_STAGE_TRACE=1 and give its log.", file=out)
        return 2
    print_report(summary, outputs, out)
    if summary["waits"]:
        print_waits(summary["waits"], arguments.layers, out)
    if arguments.json:
        Path(arguments.json).write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
