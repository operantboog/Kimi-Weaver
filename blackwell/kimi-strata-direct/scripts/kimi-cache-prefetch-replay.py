#!/usr/bin/env python3
"""Kimi K3.1 adaptive VRAM expert cache and L -> L+1 prefetch replay.

Exact Python twin of csrc/k31_adaptive_cache_policy.hpp: the same four policies (lru, pacer,
specmd, wreuse), the same anti-thrashing rules, the same gated next-layer prefetch, the same
trajectory digest and the same canonical output, byte for byte. Standard library only. Nothing here
reads a GPU or the network.

Usage:
  kimi-cache-prefetch-replay.py gen {zipf,bursty,xlayer} [--steps N] [--width W] [--experts E]
                                [--layers L] [--seed S] [--zipf S] [--rho R] > trace.t
  kimi-cache-prefetch-replay.py demand FILE.tsv [--phase verify] > trace.t
  kimi-cache-prefetch-replay.py replay TRACE [--policy P] [--slots N|a,b,c,d] [--prefetch MODE] [--events] ...
  kimi-cache-prefetch-replay.py compare TRACE [--slots 256,512] [--prefetch MODE] ...

Trace format (also read by tests/adaptive-cache-fixture.cpp, and written by kimi-hetero-replay.py):
  T <step> <layer> <width> <expert>:<positions mask> ...   one layer of one verify step
  P <step> <layer> <expert> ...                            engine hint: predicted experts of <layer>,
                                                           read while <layer> - 1 runs; it must come
                                                           right before the T line of <layer> - 1
  lines starting with # or K are ignored.

Labels: (A) proposed synthetic model and every rate this prints; (B) the 92 layers, 616/896 experts,
top-16 routing, 4 ranks, the 8,515,584 B record, the 512 MiB floor and the D line, read from source
text; (C) measured device evidence: none.
"""

from __future__ import annotations

import argparse
import bisect
import heapq
import json
import math
import sys

LAYERS = 92
RANKS = 4
TOPK = 16
MAX_EXPERTS = 896
MAX_WIDTH = 8
MAX_DEMAND = TOPK * MAX_WIDTH
MAX_SLOTS = 4096
MAX_PREFETCH = 64
RECORD_B = 8515584
FLOOR_B = 512 << 20
MAX_STEP = 1 << 24
GATE_HALVE_AT = 1024
M64 = (1 << 64) - 1
POLICIES = ("lru", "pacer", "specmd", "wreuse")
PREFETCH = ("off", "prev", "hint")
OUTCOMES = ("hit", "pf_hit", "admit", "bypass", "pf_issue", "pf_already", "pf_drop", "pf_gated")
HIT, PF_HIT, ADMIT, BYPASS, PF_ISSUE, PF_ALREADY, PF_DROP, PF_GATED = range(8)
DIGEST0 = 0x6B33315F63616368
COUNTERS = ("accesses", "hits", "misses", "admitted", "bypass", "evictions", "thrash", "single_misses",
            "multi_misses", "pf_issued", "pf_useful", "pf_pollution", "pf_dropped", "pf_gated", "pf_already",
            "pf_predicted", "pf_correct", "miss_B", "pf_B")


class Refused(ValueError):
    pass


def mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def owner_of(cfg, layer, expert):
    if cfg["owner"] == "modulo":
        return expert % RANKS
    return mix64(((layer & 0xFFFFFFFF) << 32) | expert) & 3


def default_config(**kw):
    cfg = {"policy": "lru", "experts": 616, "layers": LAYERS, "slots": [512] * RANKS,
           "vram_free_B": [24 << 30] * RANKS, "record_B": RECORD_B, "floor_B": FLOOR_B, "prefetch": "off",
           "prefetch_cap": 16, "gate_pct": 70, "gate_warmup": 64, "protect_prefetch": False,
           "min_dwell": 0, "pacer_window": 32, "wreuse_half_life": 8, "wreuse_min_tokens": 2, "owner": "hash"}
    for k, v in kw.items():
        if k not in cfg:
            raise Refused(f"unknown setting {k}")
        cfg[k] = v
    return cfg


def valid_config(c):
    def need(ok, why):
        if not ok:
            raise Refused(why)
    need(c["policy"] in POLICIES, "unknown policy")
    need(c["prefetch"] in PREFETCH, "unknown prefetch mode")
    need(c["owner"] in ("hash", "modulo"), "unknown owner rule")
    need(TOPK <= c["experts"] <= MAX_EXPERTS, "experts a layer must be between 16 and 896")
    need(1 <= c["layers"] <= LAYERS, "layers must be between 1 and 92")
    need(0 < c["record_B"] <= 1 << 32, "the record must have between 1 and 2^32 bytes")
    need(0 <= c["floor_B"] <= 1 << 40, "the card floor is outside 0..2^40 bytes")
    need(len(c["slots"]) == RANKS and len(c["vram_free_B"]) == RANKS, "four ranks")
    for r in range(RANKS):
        need(0 <= c["slots"][r] <= MAX_SLOTS, "a rank asks for more than 4096 slots")
        need(0 <= c["vram_free_B"][r] <= 1 << 40, "a card's free bytes are outside 0..2^40")
    need(1 <= c["prefetch_cap"] <= MAX_PREFETCH, "the prefetch cap must be between 1 and 64")
    need(0 <= c["gate_pct"] <= 100, "the gate must be between 0 and 100 percent")
    need(0 <= c["gate_warmup"] <= 1000000, "the gate warm-up is above 1,000,000 predictions")
    need(0 <= c["min_dwell"] <= 1000000, "the dwell is above 1,000,000 layer epochs")
    need(1 <= c["pacer_window"] <= 64, "the Pacer window must be between 1 and 64 steps")
    need(1 <= c["wreuse_half_life"] <= 64, "the reuse half-life must be between 1 and 64 steps")
    need(1 <= c["wreuse_min_tokens"] <= MAX_WIDTH, "the reuse token threshold must be between 1 and 8")


def capacity(c):
    out = []
    for r in range(RANKS):
        spare = c["vram_free_B"][r] - c["floor_B"]
        fit = spare // c["record_B"] if spare > 0 else 0
        out.append(min(fit, c["slots"][r]))
    return out


class Rank:
    def __init__(self, cap):
        self.cap = cap
        self.key = [-1] * cap
        self.born = [0] * cap
        self.used_epoch = [0] * cap
        self.used_step = [0] * cap
        self.protect_until = [0] * cap
        self.win_step = [0] * cap
        self.win = [0] * cap
        self.clock = [0] * cap
        self.prefetched = [0] * cap
        self.filled = 0
        self.heap = []
        self.heap_epoch = -1
        self.where = {}
        self.score = {}          # key -> (score, period)
        self.evicted_at = {}
        self.prev = [[] for _ in range(LAYERS)]   # (expert, tokens) in ascending expert order
        self.pend = []           # [key, slot]
        self.pend_epoch = 0
        self.gate_pred = 0
        self.gate_correct = 0
        self.cur_step = 0
        self.cur_layer = 0
        self.started = False
        self.tick = 0
        self.n = dict.fromkeys(COUNTERS, 0)
        self.digest = DIGEST0

    def note(self, item):
        self.digest = mix64(self.digest ^ (item & M64))


class Cache:
    """One AdaptiveCache. Ranks are independent; process() runs one rank's part of a layer."""

    def __init__(self, cfg):
        valid_config(cfg)
        self.cfg = dict(cfg)
        if self.cfg["policy"] == "pacer":
            self.cfg["protect_prefetch"] = True
        self.cap = capacity(self.cfg)
        self.ranks = [Rank(self.cap[r]) for r in range(RANKS)]
        c = self.cfg
        self.window_keep = M64 if c["pacer_window"] == 64 else (1 << c["pacer_window"]) - 1

    @staticmethod
    def epoch_of(step, layer):
        return step * LAYERS + layer

    def check_call(self, r, step, layer, demand, hint):
        c = self.cfg
        if not 0 <= r < RANKS:
            raise Refused("no such rank")
        if not 0 <= step < MAX_STEP:
            raise Refused("the step is at or above 2^24")
        if not 1 <= layer <= c["layers"]:
            raise Refused("the layer is outside 1..layers")
        s = self.ranks[r]
        if s.started and (step < s.cur_step or (step == s.cur_step and layer <= s.cur_layer)):
            raise Refused("layers must come in order, step by step")
        if len(demand) > MAX_DEMAND:
            raise Refused("a layer names between 0 and 128 experts")
        prev = -1
        for e, mask in demand:
            if not 0 <= e < c["experts"]:
                raise Refused("an expert is out of range")
            if not 0 < mask < 256:
                raise Refused("an expert has no verify position")
            if e <= prev:
                raise Refused("experts must be strictly ascending")
            prev = e
        if len(hint) > MAX_DEMAND:
            raise Refused("a hint names between 0 and 128 experts")
        for e in hint:
            if not 0 <= e < c["experts"]:
                raise Refused("a hinted expert is out of range")

    # -- helpers mirroring the header --------------------------------------------------------
    def decayed_score(self, s, key, step):
        v, period = s.score.get(key, (0, 0))
        gap = step // self.cfg["wreuse_half_life"] - period
        return 0 if gap >= 32 else v >> gap

    def add_score(self, s, key, step, tokens):
        v = self.decayed_score(s, key, step)
        s.score[key] = (min(v + tokens, 0xFFFFFFFF), step // self.cfg["wreuse_half_life"])

    def window_bits(self, s, slot, step):
        delta = step - s.win_step[slot]
        if delta >= self.cfg["pacer_window"]:
            return 0
        return (s.win[slot] << delta) & self.window_keep

    def mark_read(self, s, slot, step, epoch):
        s.win[slot] = self.window_bits(s, slot, step) | 1
        s.win_step[slot] = step
        s.used_epoch[slot] = epoch
        s.used_step[slot] = step
        s.tick += 1
        s.clock[slot] = s.tick

    def victim_key(self, s, i, step, layer):
        pol = self.cfg["policy"]
        if pol == "lru":
            return (0, 0, s.clock[i])
        if pol == "pacer":
            return (bin(self.window_bits(s, i, step)).count("1"), 0, s.clock[i])
        if pol == "specmd":
            kl = s.key[i] // MAX_EXPERTS + 1
            return (0 if s.used_step[i] < step else (1 if kl < layer else 2), kl, s.clock[i])
        return (self.decayed_score(s, s.key[i], step), 0, s.clock[i])

    def evictable(self, s, i, epoch):
        return not (s.used_epoch[i] == epoch or s.protect_until[i] >= epoch or epoch - s.born[i] < self.cfg["min_dwell"])

    def choose_victim(self, s, step, layer, epoch):
        """Same victim as the header's full scan. Slots are filled in index order and never emptied,
        so the first empty slot is s.filled. Within one layer call a slot's sort key cannot change
        while it stays evictable (whatever is read, installed or protected in this layer is pinned),
        so one heap a (rank, layer), with stale entries dropped lazily, gives the scan's minimum.
        Clocks are unique, so there are no ties to break."""
        if s.filled < s.cap:
            return s.filled, 0
        if s.heap_epoch != epoch:
            s.heap = [(self.victim_key(s, i, step, layer), i) for i in range(s.cap) if self.evictable(s, i, epoch)]
            heapq.heapify(s.heap)
            s.heap_epoch = epoch
        h = s.heap
        while h and not self.evictable(s, h[0][1], epoch):
            heapq.heappop(h)
        if not h:
            return -1, 0
        return h[0][1], min(h[0][0][0], 0xFFFFFFFF)

    def evict(self, s, slot, epoch):
        old = s.key[slot]
        if old < 0:
            return
        if s.prefetched[slot]:
            s.n["pf_pollution"] += 1
            s.prefetched[slot] = 0
        del s.where[old]
        s.evicted_at[old] = epoch + 1
        s.n["evictions"] += 1

    def install(self, s, slot, key, step, epoch):
        if slot == s.filled:
            s.filled += 1
        s.key[slot] = key
        s.where[key] = slot
        s.born[slot] = epoch
        s.protect_until[slot] = 0
        s.prefetched[slot] = 0
        s.win[slot] = 0
        s.win_step[slot] = step
        self.mark_read(s, slot, step, epoch)

    def read_one(self, s, r, step, layer, epoch, expert, tokens, res, events):
        c = self.cfg
        key = (layer - 1) * MAX_EXPERTS + expert
        s.n["accesses"] += 1
        self.add_score(s, key, step, tokens)
        slot = s.where.get(key, -1)
        if slot >= 0:
            s.n["hits"] += 1
            res[1] += 1
            o = HIT
            if s.prefetched[slot]:
                s.prefetched[slot] = 0
                s.n["pf_useful"] += 1
                o = PF_HIT
            self.mark_read(s, slot, step, epoch)
            s.note((key << 24) | (o << 16) | slot)
            if events is not None:
                events.append((step, layer, r, expert, o, slot, -1))
            return
        s.n["misses"] += 1
        res[0] += 1
        s.n["miss_B"] += c["record_B"]
        if tokens >= c["wreuse_min_tokens"]:
            s.n["multi_misses"] += 1
        else:
            s.n["single_misses"] += 1
        ev = s.evicted_at.get(key, 0)
        if ev != 0 and epoch + 1 - ev <= 2 * LAYERS:
            s.n["thrash"] += 1
        victim, vscore = self.choose_victim(s, step, layer, epoch)
        admit = victim >= 0
        if admit and c["policy"] == "wreuse" and s.key[victim] >= 0 and tokens < c["wreuse_min_tokens"]:
            admit = self.decayed_score(s, key, step) > vscore
        if not admit:
            s.n["bypass"] += 1
            s.note((key << 24) | (BYPASS << 16) | 0xFFFF)
            if events is not None:
                events.append((step, layer, r, expert, BYPASS, -1, -1))
            return
        old = s.key[victim]
        self.evict(s, victim, epoch)
        self.install(s, victim, key, step, epoch)
        s.n["admitted"] += 1
        s.note((key << 24) | (ADMIT << 16) | victim)
        s.note((old & 0xFFFFFFFF) | (1 << 40))
        if events is not None:
            events.append((step, layer, r, expert, ADMIT, victim, old))

    def settle(self, s, epoch, layer, own_set):
        if not s.pend:
            return
        on_target = layer > 0 and s.pend_epoch == epoch
        for key, slot in s.pend:
            hit = on_target and (key % MAX_EXPERTS) in own_set
            s.n["pf_predicted"] += 1
            s.gate_pred += 1
            if hit:
                s.n["pf_correct"] += 1
                s.gate_correct += 1
            if slot >= 0 and s.key[slot] == key and s.prefetched[slot]:
                s.prefetched[slot] = 0
                s.n["pf_pollution"] += 1
        if s.gate_pred >= GATE_HALVE_AT:
            s.gate_pred >>= 1
            s.gate_correct >>= 1
        s.pend = []

    def gate_open(self, s):
        c = self.cfg
        if s.n["pf_predicted"] < c["gate_warmup"]:
            return True
        return s.gate_correct * 100 >= c["gate_pct"] * s.gate_pred

    def predict_next(self, s, r, step, layer, epoch, hint, events):
        c = self.cfg
        nxt = layer + 1
        pred = []
        if c["prefetch"] == "hint":
            for e in hint:
                if len(pred) >= c["prefetch_cap"]:
                    break
                if owner_of(c, nxt, e) != r:
                    continue
                key = (nxt - 1) * MAX_EXPERTS + e
                if key not in pred:
                    pred.append(key)
        else:
            prev = s.prev[nxt - 1]
            order = sorted(range(len(prev)), key=lambda i: (-prev[i][1], i))
            pred = [(nxt - 1) * MAX_EXPERTS + prev[i][0] for i in order[:c["prefetch_cap"]]]
        is_open = self.gate_open(s)
        s.pend_epoch = self.epoch_of(step, nxt)
        s.pend = []
        for key in pred:
            expert = key % MAX_EXPERTS
            entry = [key, -1]
            s.pend.append(entry)
            slot = s.where.get(key, -1)
            if slot >= 0:
                if c["protect_prefetch"] and s.protect_until[slot] < s.pend_epoch:
                    s.protect_until[slot] = s.pend_epoch
                s.n["pf_already"] += 1
                s.note((key << 24) | (PF_ALREADY << 16) | slot)
                if events is not None:
                    events.append((step, layer, r, expert, PF_ALREADY, slot, -1))
                continue
            if not is_open:
                s.n["pf_gated"] += 1
                s.note((key << 24) | (PF_GATED << 16) | 0xFFFF)
                if events is not None:
                    events.append((step, layer, r, expert, PF_GATED, -1, -1))
                continue
            victim, _ = self.choose_victim(s, step, layer, epoch)
            if victim < 0:
                s.n["pf_dropped"] += 1
                s.note((key << 24) | (PF_DROP << 16) | 0xFFFF)
                if events is not None:
                    events.append((step, layer, r, expert, PF_DROP, -1, -1))
                continue
            old = s.key[victim]
            self.evict(s, victim, epoch)
            self.install(s, victim, key, step, epoch)
            s.win[victim] = 0
            s.prefetched[victim] = 1
            if c["protect_prefetch"]:
                s.protect_until[victim] = s.pend_epoch
            entry[1] = victim
            s.n["pf_issued"] += 1
            s.n["pf_B"] += c["record_B"]
            s.note((key << 24) | (PF_ISSUE << 16) | victim)
            s.note((old & 0xFFFFFFFF) | (1 << 40))
            if events is not None:
                events.append((step, layer, r, expert, PF_ISSUE, victim, old))

    def process(self, r, step, layer, demand, hint=(), events=None):
        """demand: [(expert, mask)] strictly ascending. Returns [misses, hits] of rank r."""
        self.check_call(r, step, layer, demand, hint)
        c = self.cfg
        s = self.ranks[r]
        s.started, s.cur_step, s.cur_layer = True, step, layer
        epoch = self.epoch_of(step, layer)
        res = [0, 0]
        own = []
        for e, mask in demand:
            if owner_of(c, layer, e) != r:
                continue
            tokens = bin(mask).count("1")
            own.append((e, tokens))
            self.read_one(s, r, step, layer, epoch, e, tokens, res, events)
        self.settle(s, epoch, layer, {e for e, _ in own})
        if c["prefetch"] != "off" and layer < c["layers"]:
            self.predict_next(s, r, step, layer, epoch, hint, events)
        s.prev[layer - 1] = own
        return res

    def finish(self, r):
        s = self.ranks[r]
        self.settle(s, s.pend_epoch, 0, set())


# ---------------------------------------------------------------------------------------------
# Trace reading, shared with the C++ fixture.
def parse_trace(text, experts=MAX_EXPERTS):
    """-> list of (step, layer, demand, hint) in file order. Same rules as the C++ reader."""
    out = []
    pending = None
    for lineno, line in enumerate(text.split("\n"), start=1):
        f = line.split()
        if not f or f[0].startswith("#") or f[0] == "K":
            continue
        if f[0] == "P":
            if len(f) < 3:
                raise Refused(f"line {lineno}: a P line needs a step and a layer")
            pending = (int(f[1]), int(f[2]), [int(x) for x in f[3:]])
            continue
        if f[0] != "T":
            raise Refused(f"line {lineno}: unknown record {f[0]!r}")
        if len(f) < 4:
            raise Refused(f"line {lineno}: a T line needs a step, a layer and a width")
        step, layer, width = int(f[1]), int(f[2]), int(f[3])
        if not 1 <= width <= MAX_WIDTH:
            raise Refused(f"line {lineno}: the width is outside 1..8")
        demand = []
        for tok in f[4:]:
            e, _, m = tok.partition(":")
            mask = int(m) if m else 1
            if mask >> width:
                raise Refused(f"line {lineno}: a positions mask names a position at or above the width")
            demand.append((int(e), mask))
        hint = []
        if pending is not None and pending[0] == step and pending[1] == layer + 1:
            hint = pending[2]
        pending = None
        out.append((step, layer, demand, hint))
    return out


def run(cfg, trace_text, events=False):
    """Replays a trace with every rank in turn. Returns (summary dict, event lines)."""
    cache = Cache(cfg)
    layers = parse_trace(trace_text)
    ev = [] if events else None
    step_max = {}
    for step, layer, demand, hint in layers:
        worst = step_max.get(step, [0] * RANKS)
        for r in range(RANKS):
            worst[r] += cache.process(r, step, layer, demand, hint, ev)[0]
        step_max[step] = worst
    for r in range(RANKS):
        cache.finish(r)
    return summary(cache, step_max), ev


def summary(cache, step_max):
    c = cache.cfg
    out = {"policy": c["policy"], "prefetch": c["prefetch"], "experts": c["experts"], "layers": c["layers"],
           "capacity": cache.cap, "steps": len(step_max),
           "slowest_rank_misses": sum(max(v) for v in step_max.values()),
           "rank_misses": [sum(v[r] for v in step_max.values()) for r in range(RANKS)]}
    tot = dict.fromkeys(COUNTERS, 0)
    digests = []
    for s in cache.ranks:
        for k in COUNTERS:
            tot[k] += s.n[k]
        digests.append(f"{s.digest:016x}")
    out.update(tot)
    out["digests"] = digests
    return out


def canonical(summary_dict):
    """The exact line the C++ fixture prints."""
    s = summary_dict
    parts = [f'"policy":"{s["policy"]}"', f'"prefetch":"{s["prefetch"]}"', f'"experts":{s["experts"]}',
             f'"layers":{s["layers"]}', '"capacity":[' + ",".join(str(x) for x in s["capacity"]) + "]",
             f'"steps":{s["steps"]}', f'"slowest_rank_misses":{s["slowest_rank_misses"]}',
             '"rank_misses":[' + ",".join(str(x) for x in s["rank_misses"]) + "]"]
    parts += [f'"{k}":{s[k]}' for k in COUNTERS]
    parts.append('"digests":[' + ",".join(f'"{d}"' for d in s["digests"]) + "]")
    return "{" + ",".join(parts) + "}"


def event_line(e):
    step, layer, r, expert, o, slot, victim = e
    return f"E {step} {layer} {r} {expert} {OUTCOMES[o]} {slot} {victim}"


# ---------------------------------------------------------------------------------------------
# Deterministic synthetic traces (A).
class Rng:
    def __init__(self, seed):
        self.x = mix64(seed & M64)

    def next(self):
        self.x = mix64(self.x)
        return self.x

    def below(self, n):
        return self.next() % n


def zipf_table(experts, s_milli, rng):
    """Cumulative integer weights over a seeded permutation of the experts."""
    order = list(range(experts))
    for i in range(experts - 1, 0, -1):
        j = rng.below(i + 1)
        order[i], order[j] = order[j], order[i]
    s = s_milli / 1000.0
    cum, total = [], 0
    for rank_ in range(experts):
        total += max(1, int(1_000_000 / (rank_ + 1) ** s))
        cum.append(total)
    return order, cum, total


def pick(order, cum, total, rng):
    return order[bisect.bisect_right(cum, rng.below(total))]


def generate(kind, steps=16, width=7, experts=616, layers=LAYERS, seed=1, zipf_milli=900, rho_ppm=800000,
             reuse_ppm=350000, burst=4):
    """kind: zipf (per-layer Zipf popularity, tokens reuse the previous token's experts), bursty
    (two popularity tables, switching every `burst` steps, as a tool call would), xlayer (layer L+1
    follows a fixed map of layer L's experts with probability rho; P hints carry that map)."""
    if kind not in ("zipf", "bursty", "xlayer"):
        raise Refused("unknown trace kind")
    if not 1 <= width <= 7 or not TOPK <= experts <= MAX_EXPERTS or not 1 <= layers <= LAYERS or not 1 <= steps <= 4096:
        raise Refused("width 1..7, experts 16..896, layers 1..92, steps 1..4096")
    for v in (rho_ppm, reuse_ppm):
        if not 0 <= v <= 1_000_000:
            raise Refused("a probability is outside 0..1")
    rng = Rng(seed * 1000003 + {"zipf": 1, "bursty": 2, "xlayer": 3}[kind])
    tables = [[zipf_table(experts, zipf_milli, rng) for _ in range(layers)] for _ in range(2 if kind == "bursty" else 1)]
    maps = []
    for _ in range(layers):
        perm = list(range(experts))
        for i in range(experts - 1, 0, -1):
            j = rng.below(i + 1)
            perm[i], perm[j] = perm[j], perm[i]
        maps.append(perm)
    lines = [f"# (A) synthetic {kind}: steps={steps} width={width} experts={experts} layers={layers} seed={seed}"]
    last_tok = [[None] * layers for _ in range(width)]
    for step in range(steps):
        table = tables[(step // burst) % len(tables)]
        chosen = []          # chosen[layer][j] = list of experts of token j
        for layer in range(layers):
            order, cum, total = table[layer]
            rows = []
            for j in range(width):
                taken = []
                seen = set()
                prev_layer = chosen[layer - 1][j] if (kind == "xlayer" and layer > 0) else None
                prev_tok = last_tok[j][layer]
                guard = 0
                while len(taken) < TOPK:
                    guard += 1
                    if guard > 100000:
                        raise Refused("generator could not fill a row")
                    u = rng.below(1_000_000)
                    if prev_layer is not None and u < rho_ppm:
                        e = maps[layer][prev_layer[rng.below(len(prev_layer))]]
                    elif prev_tok is not None and rng.below(1_000_000) < reuse_ppm:
                        e = prev_tok[rng.below(len(prev_tok))]
                    else:
                        e = pick(order, cum, total, rng)
                    if e not in seen:
                        seen.add(e)
                        taken.append(e)
                rows.append(taken)
                last_tok[j][layer] = taken
            chosen.append(rows)
        for layer in range(layers):
            if kind == "xlayer" and layer + 1 < layers:
                # the hint for layer + 1: this layer's experts mapped forward, most-chosen first
                votes = {}
                for row in chosen[layer]:
                    for e in row:
                        m = maps[layer + 1][e]
                        votes[m] = votes.get(m, 0) + 1
                hint = sorted(votes, key=lambda e: (-votes[e], e))[:MAX_DEMAND]
                lines.append(f"P {step} {layer + 2} " + " ".join(str(e) for e in hint))
            masks = {}
            for j, row in enumerate(chosen[layer]):
                for e in row:
                    masks[e] = masks.get(e, 0) | (1 << j)
            lines.append(f"T {step} {layer + 1} {width} " + " ".join(f"{e}:{masks[e]}" for e in sorted(masks)))
    return "\n".join(lines) + "\n"


def demand_trace(text, phase="verify", experts=MAX_EXPERTS):
    """K31_STRATA_DEMAND_TRACE D lines -> a T trace. A step is one (prompt, block). D lines carry no
    positions, so (A) each layer's experts are dealt to W = the smallest of 1, 3, 5, 7 with 16 W >= n
    positions, 16 to a position, cycling through the sorted experts: every expert gets at least one
    position and the token counts are as even as 16 W picks over n experts allow."""
    steps, order = {}, []
    for line in text.split("\n"):
        f = line.split("\t") if "\t" in line else line.split()
        if not f or f[0] != "D":
            continue
        if len(f) < 6:
            raise Refused("a D line has fewer than five fields")
        prompt, ph, block = f[1], f[2], f[3]
        try:
            layer, e = int(f[4]), int(f[5])
        except ValueError:
            raise Refused("a D line has a layer or expert that is not a number") from None
        if not 1 <= layer <= LAYERS or not 0 <= e < experts:
            raise Refused("a D line names a layer or expert out of range")
        if phase is not None and ph != phase:
            continue
        k = (prompt, block)
        if k not in steps:
            steps[k] = [set() for _ in range(LAYERS)]
            order.append(k)
        steps[k][layer - 1].add(e)
    lines = ["# (A) from a demand trace: positions dealt evenly, see demand_trace()"]
    for s, k in enumerate(order):
        top = max((layer for layer in range(1, LAYERS + 1) if steps[k][layer - 1]), default=0)
        for layer in range(1, top + 1):
            es = sorted(steps[k][layer - 1])
            n = len(es)
            if n > 7 * TOPK:
                raise Refused("a layer of the demand trace has more than 112 experts")
            if n == 0:
                lines.append(f"T {s} {layer} 1")
                continue
            width = next(w for w in (1, 3, 5, 7) if TOPK * w >= n)
            masks = dict.fromkeys(es, 0)
            per = min(TOPK, n)
            for j in range(width):
                for t in range(per):
                    masks[es[(j * per + t) % n]] |= 1 << j
            lines.append(f"T {s} {layer} {width} " + " ".join(f"{e}:{masks[e]}" for e in es))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
def parse_list(text, n, what, conv=int):
    vals = [conv(x) for x in str(text).split(",")]
    if len(vals) == 1:
        vals = vals * n
    if len(vals) != n:
        raise Refused(f"{what}: give one value or {n}")
    return vals


def finite_nonneg(text):
    v = float(text)
    if not math.isfinite(v) or v < 0:
        raise Refused("a number must be finite and not negative")
    return v


def config_from(args):
    free = parse_list(args.free_mib, RANKS, "--free-mib", finite_nonneg)
    return default_config(policy=args.policy, experts=args.experts, layers=args.layers,
                          slots=parse_list(args.slots, RANKS, "--slots"),
                          vram_free_B=[int(f * (1 << 20)) for f in free], prefetch=args.prefetch,
                          prefetch_cap=args.cap, gate_pct=args.gate, gate_warmup=args.warmup,
                          protect_prefetch=args.protect, min_dwell=args.min_dwell, pacer_window=args.window,
                          wreuse_half_life=args.half_life, wreuse_min_tokens=args.min_tokens, owner=args.owner)


def add_cache_args(p):
    p.add_argument("--policy", choices=POLICIES, default="lru")
    p.add_argument("--experts", type=int, default=616)
    p.add_argument("--layers", type=int, default=LAYERS)
    p.add_argument("--slots", default="512")
    p.add_argument("--free-mib", default=str(24 << 10), help="free MiB a card before the dynamic slots")
    p.add_argument("--prefetch", choices=PREFETCH, default="off")
    p.add_argument("--cap", type=int, default=16)
    p.add_argument("--gate", type=int, default=70)
    p.add_argument("--warmup", type=int, default=64)
    p.add_argument("--protect", action="store_true")
    p.add_argument("--min-dwell", type=int, default=0)
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--half-life", type=int, default=8)
    p.add_argument("--min-tokens", type=int, default=2)
    p.add_argument("--owner", choices=("hash", "modulo"), default="hash")


def table_row(s, link_gbps):
    steps = max(1, s["steps"])
    acc = max(1, s["accesses"])
    gb_step = (s["miss_B"] + s["pf_B"]) / steps / 1e9
    crit_ms = s["slowest_rank_misses"] * RECORD_B / steps / (link_gbps * 1e9) * 1e3
    issued = max(1, s["pf_issued"])
    return (f"{s['policy']:<7} {s['capacity'][0]:>5} {s['hits'] / acc:>7.2%} {gb_step:>9.3f} "
            f"{s['slowest_rank_misses'] / steps:>9.1f} {crit_ms:>8.2f} {s['pf_issued']:>7} "
            f"{s['pf_useful'] / issued:>7.2%} {s['pf_pollution'] / issued:>7.2%} {s['bypass']:>7} {s['thrash']:>6}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("kind", choices=("zipf", "bursty", "xlayer"))
    g.add_argument("--steps", type=int, default=16)
    g.add_argument("--width", type=int, default=7)
    g.add_argument("--experts", type=int, default=616)
    g.add_argument("--layers", type=int, default=LAYERS)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--zipf", type=finite_nonneg, default=0.9)
    g.add_argument("--rho", type=finite_nonneg, default=0.8)
    d = sub.add_parser("demand")
    d.add_argument("file")
    d.add_argument("--phase", default="verify")
    r = sub.add_parser("replay")
    r.add_argument("trace")
    r.add_argument("--events", action="store_true")
    add_cache_args(r)
    c = sub.add_parser("compare")
    c.add_argument("trace")
    c.add_argument("--link-gbps", type=finite_nonneg, default=25.0)
    add_cache_args(c)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "gen":
            if args.rho > 1:
                raise Refused("--rho is a probability")
            sys.stdout.write(generate(args.kind, args.steps, args.width, args.experts, args.layers, args.seed,
                                      int(round(args.zipf * 1000)), int(round(args.rho * 1e6))))
        elif args.cmd == "demand":
            with open(args.file) as f:
                sys.stdout.write(demand_trace(f.read(), args.phase))
        elif args.cmd == "replay":
            with open(args.trace) as f:
                summ, ev = run(config_from(args), f.read(), args.events)
            if ev is not None:
                sys.stdout.write("".join(event_line(e) + "\n" for e in ev))
            print(canonical(summ))
        else:
            with open(args.trace) as f:
                text = f.read()
            if args.link_gbps <= 0:
                raise Refused("--link-gbps must be above 0")
            print("(A) replay on this trace; GB/step counts demand misses plus prefetch copies; "
                  f"critical ms = slowest rank's demand misses at {args.link_gbps:g} GB/s")
            print(f"{'policy':<7} {'slots':>5} {'hit':>7} {'GB/step':>9} {'maxmiss':>9} {'crit ms':>8} "
                  f"{'pf':>7} {'pf hit':>7} {'pollute':>7} {'bypass':>7} {'thrash':>6}")
            for budget in [int(x) for x in str(args.slots).split(",")]:
                for pol in POLICIES:
                    args.policy = pol
                    saved, args.slots = args.slots, str(budget)
                    cfg = config_from(args)
                    args.slots = saved
                    summ, _ = run(cfg, text)
                    print(table_row(summ, args.link_gbps))
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
