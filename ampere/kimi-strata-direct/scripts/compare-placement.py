#!/usr/bin/env python3
"""Compare the routing, placement and expert output bits of two Kimi runs.

Each run writes a trace with K31_STRATA_DEMAND_TRACE. A `B` line carries the hash of one
layer block's routing, a `D` line says which rank served one expert of that block and where
the expert was resident, and with K31_STRATA_TRACE_OUTPUT_DIGEST=1 an `O` line carries a
digest of the bits the block returned. Timings in the trace are ignored.

    compare-placement.py a/demand.tsv b/demand.tsv --logs a/server.log b/server.log

Exit status 0 means the two runs agree on everything both traces record, and every digest
found in both logs matched. Status 1 means they differ.

    compare-placement.py a/demand.tsv b/demand.tsv --logs a/server.log b/server.log --qualify

`--qualify` is for accepting a reproducibility test. It also requires the evidence to be
complete in each run on its own, and exits with status 2 when it is not, even if both runs
lack the same thing: both digests and the slot budget of every serving rank in each log,
prefill and verify blocks, every layer in every pass, a routing hash, a placement and an
output digest for every block, and no expert on the CPU teams.

`--allow-placement` is for the test that changes the slot counts on purpose: placement, the
seed digest and the slot budgets may differ, and routing and output bits must still match.

    compare-placement.py --slot-env a/server.log

`--slot-env` prints the settings that give a second start the slot counts of the first, read
from the first start's log, one NAME=value per line. The first start has to run with
K31_STRATA_MATCH_ARENA_BYTES=1, or it logs no slot budgets. Exit status 2 when the log holds
no slot budget, or holds two different budgets for one rank.

The trace covers the routed experts only. Attention, the dense layers and the logits are
outside it, so a match here does not replace the fixed-feed comparison of logits.
See REPRODUCIBLE.md.
"""
import argparse
import re
import sys
from collections import Counter

LAYERS = 92
MIN_FIELDS = {"B": 6, "D": 14, "O": 7}


class Trace:
    def __init__(self):
        self.routes = {}      # block -> route hash
        self.placements = {}  # block -> sorted rows
        self.outputs = {}     # block -> (rows, digest)
        self.order = []       # blocks in file order
        self._seen = set()

    def note(self, block):
        if block not in self._seen:
            self._seen.add(block)
            self.order.append(block)


def read_trace(path):
    trace = Trace()
    with open(path, encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            kind = fields[0]
            if kind not in MIN_FIELDS:
                continue
            if len(fields) < MIN_FIELDS[kind]:
                raise SystemExit(f"{path}:{number}: short {kind} line (the trace is cut off or damaged)")
            try:
                # prompt, phase, block, layer
                block = (fields[1], fields[2], int(fields[3]), int(fields[4]))
                trace.note(block)
                if kind == "B":
                    trace.routes[block] = fields[5]
                elif kind == "O":
                    trace.outputs[block] = (int(fields[5]), fields[6])
                else:
                    # expert, serving rank, resident rank, resident width, requested width, served width
                    trace.placements.setdefault(block, []).append(
                        (int(fields[5]), int(fields[6]), int(fields[7]), int(fields[8]), int(fields[9]), int(fields[13])))
            except ValueError:
                raise SystemExit(f"{path}:{number}: unreadable {kind} line (the trace is cut off or damaged)")
    for rows in trace.placements.values():
        rows.sort()
    return trace


CALIBRATION, SEED = "copy calibration digest", "seed digest"
LOG_PATTERNS = {
    CALIBRATION: re.compile(r"H2D calibration (?:loaded from|measured and saved to) .*digest ([0-9a-f]{16})"),
    SEED: re.compile(r"\[K31-Strata PIN\] seed digest ([0-9a-f]{16})"),
}
SLOTS = re.compile(r"CUDA(\d+) frozen=\d+ slot_budget=(\d+)")


def slot_name(rank):
    return f"slot budget CUDA{rank}"


def read_log(path):
    found = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            for name, pattern in LOG_PATTERNS.items():
                match = pattern.search(line)
                if match:
                    found[name] = match.group(1)
            match = SLOTS.search(line)
            if match:
                found[slot_name(match.group(1))] = match.group(2)
    return found


def slot_env(path, out=sys.stdout):
    """Prints the settings that pin a second start to the slot counts logged by the first."""
    budgets, clash = {}, set()
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = SLOTS.search(line)
            if match:
                rank, budget = int(match.group(1)), int(match.group(2))
                if budgets.setdefault(rank, budget) != budget:
                    clash.add(rank)
    if not budgets:
        print(f"{path} has no slot budget line. Start the first run with K31_STRATA_MATCH_ARENA_BYTES=1.", file=sys.stderr)
        return 2
    if clash or sorted(budgets) != list(range(len(budgets))):
        problem = (f"two different budgets for rank {min(clash)}" if clash
                   else f"budgets for ranks {sorted(budgets)}, expected 0 to {len(budgets) - 1}")
        print(f"{path}: {problem}. Use the log of one complete start.", file=sys.stderr)
        return 2
    print("K31_STRATA_MATCH_ARENA_BYTES=1", file=out)
    for rank in sorted(budgets):
        print(f"K31_STRATA_ARENA_GPU{rank}_SLOTS={budgets[rank]}", file=out)
    return 0


def describe(block):
    prompt, phase, index, layer = block
    return f"prompt {prompt or '-'} {phase} block {index} layer {layer}"


def evidence_gaps(trace, log, layers=LAYERS):
    """What one run lacks for a reproducibility test to be accepted. Empty when complete."""
    gaps = []
    if not trace.order:
        return ["the trace has no B, D or O lines"]
    phases = Counter(block[1] for block in trace.order)
    if not phases.get("prefill"):
        gaps.append("no prefill blocks (K31_STRATA_TRACE_PREFILL_BLOCKS must be above 0)")
    if not phases.get("verify"):
        gaps.append("no verify blocks")

    passes = {}
    for prompt, phase, index, layer in trace.order:
        passes.setdefault((prompt, phase, index), set()).add(layer)
    wanted = set(range(1, layers + 1))
    partial = [key for key, seen in passes.items() if seen != wanted]
    if partial:
        prompt, phase, index = partial[0]
        gaps.append(f"{len(partial)} of {len(passes)} passes do not cover layers 1 to {layers} "
                    f"(first: prompt {prompt or '-'} {phase} block {index}, {len(passes[partial[0]])} layers)")

    for label, table, hint in (("routing hash", trace.routes, ""),
                               ("placement", trace.placements, ""),
                               ("output digest", trace.outputs, " (set K31_STRATA_TRACE_OUTPUT_DIGEST=1)")):
        missing = [block for block in trace.order if block not in table]
        if missing:
            gaps.append(f"{len(missing)} of {len(trace.order)} blocks have no {label}{hint} "
                        f"(first: {describe(missing[0])})")

    on_cpu = [(block, row) for block, rows in trace.placements.items() for row in rows if row[1] < 0]
    if on_cpu:
        first = min(on_cpu, key=lambda item: trace.order.index(item[0]))[0]
        gaps.append(f"{len(on_cpu)} experts ran on the CPU teams (set K31_STRATA_GPU_EXPERTS_ONLY=1; "
                    f"first: {describe(first)})")

    if log is None:
        gaps.append("no server log (pass --logs)")
        return gaps
    for name, hint in ((CALIBRATION, "set K31_STRATA_H2D_CALIBRATION=<file>"),
                       (SEED, "set K31_STRATA_PIN_PLACEMENT=1 and run until every layer is seeded")):
        if name not in log:
            gaps.append(f"the log has no {name} ({hint})")
    ranks = sorted({row[1] for rows in trace.placements.values() for row in rows if row[1] >= 0})
    for rank in ranks:
        if slot_name(rank) not in log:
            gaps.append(f"the log has no slot budget line for CUDA{rank}")
    return gaps


def is_placement(name):
    return name == SEED or name.startswith("slot budget")


def compare(trace_a, trace_b, logs=None, out=sys.stdout, qualify=False, layers=LAYERS, allow_placement=False):
    """Returns 0 when the runs agree, 1 when they differ, 2 when --qualify finds evidence missing."""
    a, b = read_trace(trace_a), read_trace(trace_b)
    in_b = set(b.order)
    shared = [block for block in a.order if block in in_b]
    only_a, only_b = len(a.order) - len(shared), len(b.order) - len(shared)

    same = True
    log_a = log_b = None
    if logs:
        log_a, log_b = read_log(logs[0]), read_log(logs[1])
        for name in sorted(set(log_a) | set(log_b)):
            va, vb = log_a.get(name), log_b.get(name)
            if va is None or vb is None:
                same = same and not qualify
                print(f"{name}: only in {'first' if vb is None else 'second'} log ({va or vb})", file=out)
            elif va == vb:
                print(f"{name}: same ({va})", file=out)
            elif allow_placement and is_placement(name):
                print(f"{name}: differs, as allowed ({va} vs {vb})", file=out)
            else:
                same = False
                print(f"{name}: DIFFERS ({va} vs {vb})", file=out)
        if not log_a and not log_b:
            print("logs: no calibration digest, seed digest or slot budget lines found", file=out)

    route_diff = [k for k in shared if a.routes.get(k) != b.routes.get(k)]
    place_diff = [k for k in shared if a.placements.get(k, []) != b.placements.get(k, [])]
    with_output = [k for k in shared if k in a.outputs and k in b.outputs]
    output_diff = [k for k in with_output if a.outputs[k] != b.outputs[k]]
    route_set, place_set = set(route_diff), set(place_diff)
    drift = [k for k in place_diff if k not in route_set]
    bits_only = [k for k in output_diff if k not in route_set and k not in place_set]
    print(f"blocks compared: {len(shared)} (only in first: {only_a}, only in second: {only_b})", file=out)
    print(f"blocks with different routing: {len(route_diff)}", file=out)
    print(f"blocks with the same routing but different placement: {len(drift)}", file=out)
    if with_output:
        print(f"blocks with an output digest in both runs: {len(with_output)}", file=out)
        print(f"blocks with different output bits: {len(output_diff)}", file=out)
        print(f"blocks with the same routing and placement but different output bits: {len(bits_only)}", file=out)
    else:
        print("output bits: not compared (no O lines in both traces; set K31_STRATA_TRACE_OUTPUT_DIGEST=1)", file=out)
    if not shared:
        print("no shared blocks: the traces do not cover the same prompt and positions", file=out)

    for label, blocks in (("first different routing", route_diff), ("first different placement", place_diff),
                          ("first different output bits", output_diff)):
        if not blocks:
            continue
        block = blocks[0]
        print(f"{label}: {describe(block)}", file=out)
        if label.endswith("routing"):
            print(f"  route hash {a.routes.get(block)} vs {b.routes.get(block)}", file=out)
            continue
        if label.endswith("bits"):
            (rows_a, bits_a), (rows_b, bits_b) = a.outputs[block], b.outputs[block]
            cause = ("routing differs" if block in route_set else
                     "placement differs" if block in place_set else "routing and placement are the same")
            print(f"  output digest {bits_a} ({rows_a} rows) vs {bits_b} ({rows_b} rows); {cause} in this block", file=out)
            continue
        rows_a = {row[0]: row for row in a.placements.get(block, [])}
        rows_b = {row[0]: row for row in b.placements.get(block, [])}
        shown = 0
        for expert in sorted(set(rows_a) | set(rows_b)):
            ra, rb = rows_a.get(expert), rows_b.get(expert)
            if ra == rb:
                continue
            fmt = lambda r: "absent" if r is None else f"rank {r[1]} resident {r[2]} width {r[3]}/{r[4]}/{r[5]}"
            print(f"  expert {expert}: {fmt(ra)} vs {fmt(rb)}", file=out)
            shown += 1
            if shown == 8:
                print("  ...", file=out)
                break
    if place_diff:
        per_layer = Counter(block[3] for block in place_diff)
        first_layers = ", ".join(f"L{layer}: {count}" for layer, count in sorted(per_layer.items())[:8])
        print(f"different placements by layer (first eight layers): {first_layers}", file=out)

    identical = (same and bool(shared) and not route_diff and not output_diff and only_a == 0 and only_b == 0
                 and (allow_placement or not place_diff))
    parts = ["routing"] + ([] if allow_placement else ["placement"]) + (["output bits"] if with_output else [])
    covered = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    if allow_placement:
        covered += f" ({len(place_diff)} blocks placed differently, as allowed)"
    if not qualify:
        print(f"RESULT: identical {covered}" if identical else "RESULT: the runs differ", file=out)
        return 0 if identical else 1

    incomplete = False
    for name, trace, log in (("first", a, log_a), ("second", b, log_b)):
        for gap in evidence_gaps(trace, log, layers):
            incomplete = True
            print(f"missing in the {name} run: {gap}", file=out)
    if incomplete:
        print("RESULT: NOT QUALIFIED, the evidence is incomplete" +
              ("" if identical else " and the runs differ"), file=out)
        return 2
    if not identical:
        print("RESULT: NOT QUALIFIED, the runs differ", file=out)
        return 1
    print(f"RESULT: QUALIFIED for {covered}. Logits still need the fixed-feed comparison.", file=out)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace_a", nargs="?")
    parser.add_argument("trace_b", nargs="?")
    parser.add_argument("--slot-env", metavar="LOG",
                        help="print the slot settings for a second start from the first start's log, and stop")
    parser.add_argument("--logs", nargs=2, metavar=("LOG_A", "LOG_B"), help="server logs of the two runs")
    parser.add_argument("--qualify", action="store_true",
                        help="also require complete evidence in each run; exit 2 when something is missing")
    parser.add_argument("--allow-placement", action="store_true",
                        help="placement, the seed digest and the slot budgets may differ; routing and output bits may not")
    parser.add_argument("--layers", type=int, default=LAYERS, help=f"routed layers per pass (default {LAYERS})")
    opts = parser.parse_args()
    if opts.slot_env:
        if opts.trace_a or opts.logs or opts.qualify or opts.allow_placement:
            parser.error("--slot-env takes one log and nothing else")
        return slot_env(opts.slot_env)
    if not opts.trace_a or not opts.trace_b:
        parser.error("two traces are required")
    return compare(opts.trace_a, opts.trace_b, opts.logs, qualify=opts.qualify, layers=opts.layers,
                   allow_placement=opts.allow_placement)


if __name__ == "__main__":
    sys.exit(main())
