#!/usr/bin/env python3
"""Kimi K3.1 cold-expert dispatch replay: 4-rank straggler balancing and inverted CPU overflow.

Exact Python twin of csrc/k31_cold_dispatch_balancer.hpp (plan_layer) and of the replay in
tests/cold-dispatch-balancer-fixture.cpp: the same plans, the same integer nanoseconds, the same
canonical output, byte for byte. Standard library only. Nothing here reads a GPU or the network.

Usage:
  kimi-cold-balance-replay.py gen [--steps N] [--width W] [--experts E] [--layers L] [--seed S] > trace.t
  kimi-cold-balance-replay.py replay TRACE [--mode owner|balanced|cpu] [--hot N] [--plans] ...
  kimi-cold-balance-replay.py compare TRACE [--hot N] ...

Trace: the T lines of kimi-cache-prefetch-replay.py and kimi-hetero-replay.py,
  T <step> <layer> <width> <expert>:<positions mask> ...
other records (P, K, #) are ignored.

Residency model of the replay (A): each layer keeps its `hot` most-used experts of the whole trace
(most steps first, then the lower id) resident on their owner rank; every other expert a step names
is a cold miss. A hit costs its owner rank one record read at `hot_gbps` (900 GB/s, the GDDR6X figure
kimi-hetero-replay.py uses); that is the rank's base time before its cold misses. Layers run one
after another, so a step's cold time is the sum of its layers' makespans.

Labels: (A) the residency model, the traces and every time this prints; (B) 4 ranks, 92 layers,
616/896 experts, 12 stripes of 709,632 B, the k31_exact_sum.h fixed point, read from source text;
(C) cited, not re-measured: 25.01 GB/s a link and 30.19 GB/s for the CPU teams, from the
100.04 GB/s and 130.23 GB/s figures in docs/BOTTLENECKS_AND_OPEN_PROBLEMS.md.
"""

from __future__ import annotations

import argparse
import bisect
import math
import sys

RANKS = 4
CPU = RANKS
SITES = RANKS + 1
LAYERS = 92
MAX_EXPERTS = 896
MAX_ITEMS = 128
STRIPES = 12
STRIPE_B = 709632
RECORD_B = STRIPES * STRIPE_B
LINK_BPS = 25010000000
CPU_BPS = 30190000000
HOT_BPS = 900000000000
MAX_BPS = 10 ** 15
MAX_BASE_NS = 10 ** 12
TOPK = 16
M64 = (1 << 64) - 1
MODES = ("owner", "balanced", "cpu")


class Refused(ValueError):
    pass


def mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def owner_of(layer, expert):
    return mix64(((layer & 0xFFFFFFFF) << 32) | expert) & 3


def transfer_ns(nbytes, bps):
    return (nbytes * 1000000000 + bps - 1) // bps


def default_params(**kw):
    p = {"mode": "owner", "link_Bps": [LINK_BPS] * RANKS, "cpu_Bps": CPU_BPS, "base_ns": [0] * RANKS,
         "cpu_base_ns": 0, "copy_overhead_ns": 0, "cpu_overhead_ns": 0, "cpu_max_items": 24}
    for k, v in kw.items():
        if k not in p:
            raise Refused(f"unknown setting {k}")
        p[k] = v
    return p


def valid_params(p):
    if p["mode"] not in MODES:
        raise Refused("unknown mode")
    for r in range(RANKS):
        if not 0 < p["link_Bps"][r] <= MAX_BPS:
            raise Refused("a link must move between 1 B/s and 10^15 B/s")
        if not 0 <= p["base_ns"][r] <= MAX_BASE_NS:
            raise Refused("a rank's base time is above 1000 s")
    if not 0 < p["cpu_Bps"] <= MAX_BPS:
        raise Refused("the CPU must move between 1 B/s and 10^15 B/s")
    for k in ("cpu_base_ns", "copy_overhead_ns", "cpu_overhead_ns"):
        if not 0 <= p[k] <= MAX_BASE_NS:
            raise Refused("a fixed time is above 1000 s")
    if not 0 <= p["cpu_max_items"] <= MAX_ITEMS:
        raise Refused("the CPU item cap must be between 0 and 128")


def plan_layer(p, layer, misses):
    """misses: list of dicts expert, tokens, stripes, owner, admissible. Returns the plan dict."""
    valid_params(p)
    if not 1 <= layer <= LAYERS:
        raise Refused("the layer is outside 1..92")
    if len(misses) > MAX_ITEMS:
        raise Refused("a layer has between 0 and 128 misses")
    seen = set()
    for m in misses:
        if not 0 <= m["expert"] < MAX_EXPERTS:
            raise Refused("an expert is out of range")
        if not 1 <= m["tokens"] <= 8:
            raise Refused("a miss needs between 1 and 8 positions")
        if not 1 <= m["stripes"] <= STRIPES:
            raise Refused("a miss reads between 1 and 12 stripes")
        if not 0 <= m["owner"] < RANKS:
            raise Refused("no such owner rank")
        if m["expert"] in seen:
            raise Refused("an expert is named twice")
        seen.add(m["expert"])
    finish = list(p["base_ns"]) + [p["cpu_base_ns"]]
    nbytes = [0] * SITES
    items = [0] * SITES
    site = [-1] * len(misses)
    moved = 0

    def rank_done(i, r):
        return finish[r] + transfer_ns(misses[i]["stripes"] * STRIPE_B, p["link_Bps"][r]) + p["copy_overhead_ns"]

    def put(i, s, done):
        nonlocal moved
        site[i] = s
        finish[s] = done
        nbytes[s] += misses[i]["stripes"] * STRIPE_B
        items[s] += 1
        if s != misses[i]["owner"]:
            moved += 1

    free = []
    for i, m in enumerate(misses):
        if p["mode"] == "owner" or m["admissible"]:
            put(i, m["owner"], rank_done(i, m["owner"]))
        else:
            free.append(i)
    free.sort(key=lambda i: (-misses[i]["stripes"], misses[i]["expert"]))
    for i in free:
        best, best_t = 0, rank_done(i, 0)
        for r in range(1, RANKS):
            t = rank_done(i, r)
            if t < best_t:
                best, best_t = r, t
        if p["mode"] == "cpu" and misses[i]["tokens"] == 1 and items[CPU] < p["cpu_max_items"]:
            t = finish[CPU] + transfer_ns(misses[i]["stripes"] * STRIPE_B, p["cpu_Bps"]) + p["cpu_overhead_ns"]
            if t < best_t:
                best, best_t = CPU, t
        put(i, best, best_t)
    makespan, slowest = 0, 0
    for s in range(SITES):
        if finish[s] > makespan:
            makespan, slowest = finish[s], s
    d = mix64(layer ^ (MODES.index(p["mode"]) << 8) ^ (len(misses) << 16))
    for i, m in enumerate(misses):
        d = mix64(d ^ (m["expert"] << 8) ^ (site[i] & 0xFF))
    return {"site": site, "finish_ns": finish, "bytes": nbytes, "items": items, "makespan_ns": makespan,
            "slowest": slowest, "moved": moved, "digest": d}


# ---------------------------------------------------------------------------------------------
def parse_trace(text):
    out = []
    for lineno, line in enumerate(text.split("\n"), start=1):
        f = line.split()
        if not f or f[0].startswith("#") or f[0] in ("K", "P"):
            continue
        if f[0] != "T" or len(f) < 4:
            raise Refused(f"line {lineno}: expected a T line with a step, a layer and a width")
        step, layer, width = int(f[1]), int(f[2]), int(f[3])
        if not 0 <= step < 1 << 24 or not 1 <= layer <= LAYERS or not 1 <= width <= 8:
            raise Refused(f"line {lineno}: step, layer or width out of range")
        demand = []
        prev = -1
        for tok in f[4:]:
            e, _, mk = tok.partition(":")
            e, mask = int(e), int(mk) if mk else 1
            if not 0 <= e < MAX_EXPERTS or not 0 < mask < 1 << width or e <= prev:
                raise Refused(f"line {lineno}: bad demand {tok}")
            prev = e
            demand.append((e, mask))
        if len(demand) > MAX_ITEMS:
            raise Refused(f"line {lineno}: more than 128 experts")
        out.append((step, layer, demand))
    return out


def hot_sets(layers, hot):
    counts = [[0] * MAX_EXPERTS for _ in range(LAYERS)]
    for _, layer, demand in layers:
        for e, _ in demand:
            counts[layer - 1][e] += 1
    sets = []
    for li in range(LAYERS):
        order = sorted((e for e in range(MAX_EXPERTS) if counts[li][e]), key=lambda e: (-counts[li][e], e))
        sets.append(set(order[:hot]))
    return sets


def replay(p, text, hot=42, hot_bps=HOT_BPS, min_tokens=2, plans=False):
    layers = parse_trace(text)
    sets = hot_sets(layers, hot)
    hot_ns = transfer_ns(RECORD_B, hot_bps)
    tot = {"layers": 0, "misses": 0, "hits": 0, "makespan_ns": 0, "base_max_ns": 0, "gpu_max_ns": 0,
           "moved": 0, "bytes": [0] * SITES, "items": [0] * SITES, "slowest": [0] * SITES}
    steps = []
    digest = 0x6B33315F62616C61
    lines = []
    for step, layer, demand in layers:
        if not steps or steps[-1] != step:
            steps.append(step)
        base = [0] * RANKS
        misses = []
        for e, mask in demand:
            o = owner_of(layer, e)
            if e in sets[layer - 1]:
                base[o] += hot_ns
                tot["hits"] += 1
            else:
                tokens = bin(mask).count("1")
                misses.append({"expert": e, "tokens": tokens, "stripes": STRIPES, "owner": o,
                               "admissible": tokens >= min_tokens})
        q = dict(p, base_ns=[p["base_ns"][r] + base[r] for r in range(RANKS)])
        plan = plan_layer(q, layer, misses)
        tot["layers"] += 1
        tot["misses"] += len(misses)
        tot["makespan_ns"] += plan["makespan_ns"]
        tot["base_max_ns"] += max(q["base_ns"])
        tot["gpu_max_ns"] += max(plan["finish_ns"][:RANKS])
        tot["moved"] += plan["moved"]
        tot["slowest"][plan["slowest"]] += 1
        for s in range(SITES):
            tot["bytes"][s] += plan["bytes"][s]
            tot["items"][s] += plan["items"][s]
        digest = mix64(digest ^ plan["digest"])
        if plans:
            lines.append(f"L {step} {layer} {plan['makespan_ns']} {plan['slowest']} " +
                         " ".join(str(x) for x in plan["finish_ns"]) + " " + "".join("01234"[s] for s in plan["site"]))
    tot["steps"] = len(steps)
    tot["digest"] = digest
    return tot, lines


def canonical(mode, hot, t):
    def arr(v):
        return "[" + ",".join(str(x) for x in v) + "]"
    return (f'{{"mode":"{mode}","hot":{hot},"steps":{t["steps"]},"layers":{t["layers"]},"hits":{t["hits"]},'
            f'"misses":{t["misses"]},"makespan_ns":{t["makespan_ns"]},"base_max_ns":{t["base_max_ns"]},'
            f'"gpu_max_ns":{t["gpu_max_ns"]},"moved":{t["moved"]},"bytes":{arr(t["bytes"])},"items":{arr(t["items"])},'
            f'"slowest":{arr(t["slowest"])},"digest":"{t["digest"]:016x}"}}')


# ---------------------------------------------------------------------------------------------
class Rng:
    def __init__(self, seed):
        self.x = mix64(seed & M64)

    def below(self, n):
        self.x = mix64(self.x)
        return self.x % n


def generate(steps=8, width=7, experts=616, layers=LAYERS, seed=1, zipf_milli=1100, reuse_ppm=350000):
    """(A) per-layer Zipf popularity over a seeded permutation; a position reuses the previous
    step's experts of the same position with probability reuse_ppm."""
    if not 1 <= width <= 7 or not TOPK <= experts <= MAX_EXPERTS or not 1 <= layers <= LAYERS or not 1 <= steps <= 4096:
        raise Refused("width 1..7, experts 16..896, layers 1..92, steps 1..4096")
    if not 0 <= reuse_ppm <= 1000000 or not 0 <= zipf_milli <= 5000:
        raise Refused("reuse 0..1, Zipf 0..5")
    rng = Rng(seed * 1000003 + 7)
    tables = []
    for _ in range(layers):
        order = list(range(experts))
        for i in range(experts - 1, 0, -1):
            j = rng.below(i + 1)
            order[i], order[j] = order[j], order[i]
        cum, total = [], 0
        for k in range(experts):
            total += max(1, int(1000000 / (k + 1) ** (zipf_milli / 1000.0)))
            cum.append(total)
        tables.append((order, cum, total))
    last = [[None] * layers for _ in range(width)]
    lines = [f"# (A) synthetic zipf: steps={steps} width={width} experts={experts} layers={layers} seed={seed}"]
    for step in range(steps):
        for layer in range(layers):
            order, cum, total = tables[layer]
            masks = {}
            for j in range(width):
                taken, seen = [], set()
                prev = last[j][layer]
                while len(taken) < TOPK:
                    if prev is not None and rng.below(1000000) < reuse_ppm:
                        e = prev[rng.below(len(prev))]
                    else:
                        e = order[bisect.bisect_right(cum, rng.below(total))]
                    if e not in seen:
                        seen.add(e)
                        taken.append(e)
                last[j][layer] = taken
                for e in taken:
                    masks[e] = masks.get(e, 0) | (1 << j)
            lines.append(f"T {step} {layer + 1} {width} " + " ".join(f"{e}:{masks[e]}" for e in sorted(masks)))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
def gbps(text):
    v = float(text)
    if not math.isfinite(v) or not 0.001 <= v <= 1e6:
        raise Refused("a rate must be finite and between 0.001 and 10^6 GB/s")
    return int(v * 1e9 + 0.5)


def params_from(args, mode):
    links = [gbps(x) for x in str(args.link_gbps).split(",")]
    if len(links) == 1:
        links *= RANKS
    if len(links) != RANKS:
        raise Refused("--link-gbps: give one value or four")
    return default_params(mode=mode, link_Bps=links, cpu_Bps=gbps(args.cpu_gbps), cpu_max_items=args.cpu_max,
                          copy_overhead_ns=args.copy_ns, cpu_overhead_ns=args.cpu_ns)


def add_args(p):
    p.add_argument("--hot", type=int, default=42, help="resident experts a layer")
    p.add_argument("--link-gbps", default="25.01")
    p.add_argument("--cpu-gbps", default="30.19")
    p.add_argument("--cpu-max", type=int, default=24)
    p.add_argument("--copy-ns", type=int, default=0)
    p.add_argument("--cpu-ns", type=int, default=0)
    p.add_argument("--min-tokens", type=int, default=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--steps", type=int, default=8)
    g.add_argument("--width", type=int, default=7)
    g.add_argument("--experts", type=int, default=616)
    g.add_argument("--layers", type=int, default=LAYERS)
    g.add_argument("--seed", type=int, default=1)
    r = sub.add_parser("replay")
    r.add_argument("trace")
    r.add_argument("--mode", choices=MODES, default="owner")
    r.add_argument("--plans", action="store_true")
    add_args(r)
    c = sub.add_parser("compare")
    c.add_argument("trace")
    add_args(c)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "gen":
            sys.stdout.write(generate(args.steps, args.width, args.experts, args.layers, args.seed))
            return 0
        if not 0 <= args.hot <= MAX_EXPERTS or not 1 <= args.min_tokens <= 8:
            raise Refused("--hot 0..896, --min-tokens 1..8")
        with open(args.trace) as f:
            text = f.read()
        if args.cmd == "replay":
            t, lines = replay(params_from(args, args.mode), text, args.hot, min_tokens=args.min_tokens, plans=args.plans)
            sys.stdout.write("".join(x + "\n" for x in lines))
            print(canonical(args.mode, args.hot, t))
        else:
            print("(A) cold time a step = sum over layers of the slowest site; hot work is each rank's base")
            print(f"{'mode':<9} {'cold ms/step':>12} {'gpu-max ms':>11} {'vs owner':>9} {'moved':>7} {'cpu items':>9} {'cpu GB/step':>11} {'slowest r0..r3,cpu':>20}")
            base = None
            for mode in MODES:
                t, _ = replay(params_from(args, mode), text, args.hot, min_tokens=args.min_tokens)
                st = max(1, t["steps"])
                ms = t["makespan_ns"] / st / 1e6
                base = ms if base is None else base
                print(f"{mode:<9} {ms:>12.2f} {t['gpu_max_ns'] / st / 1e6:>11.2f} {ms / base - 1:>+9.1%} {t['moved']:>7} "
                      f"{t['items'][CPU]:>9} {t['bytes'][CPU] / st / 1e9:>11.3f} {'/'.join(str(x) for x in t['slowest']):>20}")
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
