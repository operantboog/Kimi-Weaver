#!/usr/bin/env python3
"""Offline, CPU-only trace replay and Pareto planner for the Kimi heterogeneous runtime.

This is the Python twin of kimi-strata-direct/csrc/k31_heterogeneous_runtime.hpp, which composes
the mixed scheduler (#145), the heterogeneous cold store and the mixed VRAM arena (#148). It plans
a three-tier profile (early KMUL, mid IQ2 with an optional MQR patch, late All-3 or mixed MXFP4
Down), then replays decode steps through the same deterministic state machine and writes the same
event log, byte for byte, as `tests/hetero-runtime-fixture --replay`. It opens no card, sets
CUDA_VISIBLE_DEVICES="" for anything it starts, uses the standard library only, and reads no
private file.

  kimi-hetero-replay.py recipe NAME [--dynamic N] [--stage-slots K] > profile.txt   (Policy 2 pools at 139,264 cells)
  kimi-hetero-replay.py trace [--kind zipf|uniform] [--workload stress|heavy|light] --width W --steps N [--seed S]
                              [--fail-ppm P] [--exclude L:E] > trace.txt
  kimi-hetero-replay.py demand FILE.tsv [--phase NAME] > trace.txt      (K31_STRATA_DEMAND_TRACE "D" lines)
  kimi-hetero-replay.py replay PROFILE TRACE [--json]                    the event log, or a JSON summary
  kimi-hetero-replay.py pareto [--steps N] [--seed S] [--tool FIXTURE] [--json]

Exit codes of replay: 0 replayed, 2 bad input, 3 profile refused, 4 plan refused, 6 step refused.
The `R ...` line of a refusal matches the fixture's.

Labels: (A) proposed synthetic model: every price, trace, admission and speed here is arithmetic
on stated inputs. (B) installed engine arithmetic (unverified against installed binary): record
bytes, the 256 B slot grid, 32 staging slots, the 2 MiB region grid, the 427 GiB pin cap, read
from source text. (C) measured device evidence: none.
"""
import argparse
import bisect
import json
import math
import os
import subprocess
import sys
from fractions import Fraction

os.environ["CUDA_VISIBLE_DEVICES"] = ""

LAYERS, RANKS, BANDS, EXPERTS = 92, 4, 3, 616
MIB, GIB = 1 << 20, 1 << 30
IQ2_SLAB = 2838528
IQ2_RECORD = 3 * IQ2_SLAB                  # (B) 8,515,584
KMUL223 = 4856960                          # (B) k31_mul1_expert.cuh layout({2,2,3})
MXFP4_DOWN = 5849088                       # (B)
MIXED_DOWN = 2 * IQ2_SLAB + MXFP4_DOWN     # (B) 11,526,144
ALL3 = {"q2_q2_q3": 11956224, "q2_q2_mxfp4": 13074432, "q3_q3_q3": 14192640}   # (B) k31_late_all3_expert.cuh
LATE_BYTES = {"none": IQ2_RECORD, "mixed_down": MIXED_DOWN, **ALL3}
CARD_FLOOR_MIN = 512 * MIB
HOST_FLOOR_MIN = 19 * GIB
PIN_CAP_MAX = 427 * GIB                    # (B)
REGION_ALIGN = 2 * MIB                     # (B)
SLOT_ALIGN = 256                           # (B)
STAGING_SLOTS = 32                         # (B)
MAX_BYTES = 1 << 50
MAX_POOL = 1 << 40
MAX_DYNAMIC = 1 << 20
MAX_PREFETCH = 4096
MIN_LINK = 1 << 20
NS = 10 ** 9
PPM = 10 ** 6
MAX_STAGE_SLOTS = 32
WINDOW_DEFAULT_FACTOR = 4
KEYS = ["experts", "kmul_end", "mqr", "matryoshka_12s", "mxdown_start", "all3_profile", "all3_start", "card_pool_B",
        "card_floor_B", "mem_available_B", "swap_total_B", "swap_free_B", "other_pending_B", "resident_already_B",
        "host_floor_B", "pin_cap_B", "dynamic", "stage_slots", "link_Bps", "row_ns", "window_uses", "prefetch_cap"]
REASONS = ["admitted", "not_member", "epoch_zero", "already_resident", "no_dynamic_slot", "all_held", "not_hotter", "other"]
M64 = (1 << 64) - 1


class Refused(Exception):
    pass


def band_of(layer):
    return 0 if layer <= 30 else 1 if layer <= 61 else 2


def stride_of(b):
    return (b + SLOT_ALIGN - 1) & ~(SLOT_ALIGN - 1)


def mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def ceil_div(a, b):
    return a // b + (a % b != 0)


def popcount(v):
    return bin(v).count("1")


# ---------------------------------------------------------------------------------------------
# The profile: the same keys, ranges, order of checks and refusal texts as parse_profile().
def canonical(s, lo, hi):
    if not s or len(s) > 20 or not (s.isascii() and s.isdigit()) or (len(s) > 1 and s[0] == "0"):   # ASCII digits only
        return None
    v = int(s)
    return v if lo <= v <= hi and v < 1 << 64 else None


def parse_profile(text):
    p, seen = {}, set()
    bad = "a profile value is not a canonical decimal in its range"
    for line in text.split("\n"):
        if not line or line[0] == "#":
            continue
        eq = line.find("=")
        if eq <= 0:
            raise Refused("a profile line is not key=value")
        key, val = line[:eq], line[eq + 1:]
        if key not in KEYS:
            raise Refused("unknown profile key")
        if key in seen:
            raise Refused("a profile key is given twice")
        seen.add(key)

        def one(lo, hi):
            v = canonical(val, lo, hi)
            if v is None:
                raise Refused(bad)
            return v

        def off_or(lo, hi):
            return 0 if val == "off" else one(lo, hi)

        def many(n, lo, hi):
            parts = val.split(",")
            if len(parts) != n:
                raise Refused(bad)
            out = [canonical(x, lo, hi) for x in parts]
            if any(v is None for v in out):
                raise Refused(bad)
            return out

        if key == "experts":
            p[key] = one(1, 4096)
        elif key in ("kmul_end", "mxdown_start", "all3_start"):
            p[key] = off_or(1, 92)
        elif key == "mqr":
            if val == "off":
                p["mqr"] = None
            else:
                a, dash, b = val.partition("-")
                x, y = canonical(a, 1, 92), canonical(b, 1, 92)
                if not dash or x is None or y is None:
                    raise Refused(bad)
                p["mqr"] = (x, y)
        elif key == "matryoshka_12s":
            p[key] = one(0, 1)
        elif key == "all3_profile":
            if val != "off" and val not in ALL3:
                raise Refused(bad)
            p[key] = None if val == "off" else val
        elif key == "card_pool_B":
            p[key] = many(4, 0, MAX_POOL)
        elif key == "card_floor_B":
            p[key] = one(0, MAX_POOL)
        elif key in ("mem_available_B", "swap_total_B", "swap_free_B", "other_pending_B", "resident_already_B", "host_floor_B", "pin_cap_B"):
            p[key] = one(0, MAX_BYTES)
        elif key == "dynamic":
            d = many(12, 0, MAX_DYNAMIC)
            p[key] = [d[r * 3:(r + 1) * 3] for r in range(RANKS)]
        elif key == "stage_slots":
            p[key] = one(1, MAX_STAGE_SLOTS)
        elif key == "link_Bps":
            p[key] = many(4, MIN_LINK, 1 << 40)
        elif key == "row_ns":
            p[key] = many(3, 1, NS)
        elif key == "window_uses":
            p[key] = one(0, 1 << 40)
        else:
            p[key] = one(0, MAX_PREFETCH)
    for k in KEYS:
        if k not in seen:
            raise Refused("a profile key is missing")
    pr = Profile(p)
    if pr.experts != EXPERTS:
        raise Refused("the stitched bank is 616 experts wide")
    if pr.kmul_end > 30:
        raise Refused("the KMUL band must end at layer 30 or before (K31MUL01 l1_30)")
    if (pr.all3 is None) != (pr.all3_start == 0):
        raise Refused("Late-All3 needs both a profile and a start layer")
    if pr.all3_start and pr.all3_start < 62:
        raise Refused("the Late-All3 band must start at layer 62 or later (K31LA301)")
    if pr.mxdown_start and pr.mxdown_start < 62:
        raise Refused("the mixed-Down band must start at layer 62 or later (K31MXD01)")
    if pr.mxdown_start and pr.all3_start:
        raise Refused("the mixed-Down and Late-All3 bands overlap")
    if pr.mqr:
        a, b = pr.mqr
        if a > b:
            raise Refused("the MQR band is empty")
        if a <= pr.kmul_end:
            raise Refused("the MQR band overlaps the KMUL band")
        if b >= pr.late_start:
            raise Refused("the MQR band overlaps the late band")
        if not pr.matryoshka_12s:
            raise Refused("MQR requires MATRYOSHKA_12S=1")
    if pr.card_floor_B < CARD_FLOOR_MIN:
        raise Refused("the card floor is below 512 MiB")
    if pr.host_floor_B < HOST_FLOOR_MIN:
        raise Refused("the host floor is below 19 GiB")
    if pr.pin_cap_B == 0 or pr.pin_cap_B > PIN_CAP_MAX:
        raise Refused("the pin cap must be between 1 B and 427 GiB")
    if pr.swap_free_B > pr.swap_total_B:
        raise Refused("SwapFree is above SwapTotal")
    if pr.resident_already_B % REGION_ALIGN:
        raise Refused("resident bytes of a warm restart are not on the 2 MiB grid")
    if pr.window_uses and pr.window_uses < LAYERS * pr.experts:
        raise Refused("the ageing window is shorter than the tables it ages")
    return pr


class Profile:
    def __init__(self, d):
        self.experts = d["experts"]
        self.kmul_end = d["kmul_end"]
        self.mqr = d["mqr"]
        self.matryoshka_12s = d["matryoshka_12s"]
        self.mxdown_start = d["mxdown_start"]
        self.all3 = d["all3_profile"]
        self.all3_start = d["all3_start"]
        self.card_pool_B = d["card_pool_B"]
        self.card_floor_B = d["card_floor_B"]
        self.mem_available_B = d["mem_available_B"]
        self.swap_total_B = d["swap_total_B"]
        self.swap_free_B = d["swap_free_B"]
        self.other_pending_B = d["other_pending_B"]
        self.resident_already_B = d["resident_already_B"]
        self.host_floor_B = d["host_floor_B"]
        self.pin_cap_B = d["pin_cap_B"]
        self.dynamic = d["dynamic"]
        self.stage_slots = d["stage_slots"]
        self.link_Bps = d["link_Bps"]
        self.row_ns = d["row_ns"]
        self.window_uses = d["window_uses"]
        self.prefetch_cap = d["prefetch_cap"]
        self.late_start = self.all3_start if self.all3 else self.mxdown_start if self.mxdown_start else LAYERS + 1
        self.late_format = self.all3 if self.all3 else "mixed_down" if self.mxdown_start else "none"

    def tier_of(self, layer):
        return 0 if layer <= self.kmul_end else 2 if layer >= self.late_start else 1

    def record_B(self, layer):
        t = self.tier_of(layer)
        return KMUL223 if t == 0 else LATE_BYTES[self.late_format] if t == 2 else IQ2_RECORD

    def replaced_base_B(self, layer):
        t = self.tier_of(layer)
        if t == 0:
            return IQ2_RECORD
        if t == 2:
            return IQ2_SLAB if self.late_format == "mixed_down" else IQ2_RECORD
        return 0

    def source_B(self, layer):
        t = self.tier_of(layer)
        if t == 0:
            return (0, KMUL223, 0)
        if t == 1:
            return (IQ2_RECORD, 0, 0)
        if self.late_format == "mixed_down":
            return (2 * IQ2_SLAB, 0, MXFP4_DOWN)
        return (0, 0, LATE_BYTES[self.late_format])

    def band_aligned(self):
        return self.kmul_end in (0, 30) and self.late_start in (62, LAYERS + 1)


# ---------------------------------------------------------------------------------------------
# The plan, step for step as plan(): card_budget, byte_weighted, place_frozen (GlobalBalanced),
# the membership strip, build_layout, the cold store and admission.
class Plan:
    pass


def place_global(strides, experts, budget, weighted):
    """k31_mixed_sched::place(GlobalBalanced) on a schedule whose band bytes are `strides`."""
    items = [(weighted[layer - 1][e], layer, e) for layer in range(1, LAYERS + 1) for e in range(experts)]
    lcm = math.lcm(*strides)                    # count / stride, exactly, as a whole number
    scale = [lcm // strides[b] for b in range(BANDS)]
    items.sort(key=lambda it: -it[0] * scale[band_of(it[1])])   # stable: count a byte, falling
    smallest = min(strides)
    owner = [-1] * (LAYERS * experts)
    used = [0] * RANKS
    records = [[0] * BANDS for _ in range(RANKS)]
    load = [[0] * RANKS for _ in range(LAYERS)]
    for count, layer, e in items:
        need = strides[band_of(layer)]
        here = load[layer - 1]
        best, best_free, most_free = -1, 0, 0
        for r in range(RANKS):
            free = budget[r] - used[r]
            most_free = max(most_free, free)
            if free < need:
                continue
            if best < 0 or here[r] < here[best] or (here[r] == here[best] and free > best_free):
                best, best_free = r, free
        if most_free < smallest:
            break
        if best >= 0:
            owner[(layer - 1) * experts + e] = best
            used[best] += need
            records[best][band_of(layer)] += 1
            here[best] += count
    return owner, used, records


def admit_host(p, mapping, h_raw_delta):
    a = {"ok": False, "pin_margin_B": 0, "mem_available_after_B": 0, "desktop_margin_B": 0, "pending_B": 0, "swap_used_B": 0,
         "cold_path_desktop_margin_B": 0, "refused": None}
    if p.resident_already_B > mapping:
        a["refused"] = "more bytes are said to be resident than the mapping has"
        return a
    pending = mapping - p.resident_already_B
    for v in (mapping, h_raw_delta, p.other_pending_B, p.mem_available_B, p.pin_cap_B, p.host_floor_B):
        if v > MAX_BYTES:   # store::admit() refuses before any margin; parse_profile() keeps it unreachable
            a["refused"] = "an admission input is above 2^50 bytes"
            return a
    a["pin_margin_B"] = p.pin_cap_B - mapping - h_raw_delta
    a["cold_path_desktop_margin_B"] = p.mem_available_B - mapping - h_raw_delta - p.other_pending_B - p.host_floor_B
    a["mem_available_after_B"] = p.mem_available_B - pending - h_raw_delta - p.other_pending_B
    a["desktop_margin_B"] = a["mem_available_after_B"] - p.host_floor_B
    a["pending_B"] = pending
    a["swap_used_B"] = p.swap_total_B - p.swap_free_B
    if mapping % REGION_ALIGN:
        a["refused"] = "the cold store is not a whole number of 2 MiB pages"
    elif a["pin_margin_B"] < 0:
        a["refused"] = "cold_pinned + h_raw_pinned_delta is above the pin cap"
    elif a["desktop_margin_B"] < 0:
        a["refused"] = "MemAvailable after the load would be below the host floor"
    elif a["swap_used_B"]:
        a["refused"] = "swap is in use"
    a["ok"] = a["refused"] is None
    return a


def plan(p, counts, members=None):
    pl = Plan()
    pl.p = p
    pl.ok, pl.refused = False, None
    pl.store_bound = False
    E = p.experts
    pl.record = [0] + [p.record_B(layer) for layer in range(1, LAYERS + 1)]
    band_bytes = [0, 0, 0]
    for layer in range(1, LAYERS + 1):
        band_bytes[band_of(layer)] = max(band_bytes[band_of(layer)], pl.record[layer])
    pl.band_bytes = band_bytes
    pl.max_record_B = max(band_bytes)
    strides = [stride_of(b) for b in band_bytes]
    pl.strides = strides
    pl.frozen = [[0] * BANDS for _ in range(RANKS)]
    pl.hot_B = [0] * RANKS
    pl.card_free_after_B = [0] * RANKS
    pl.tier_padding_B = [0] * RANKS
    pl.frozen_records = pl.cold_records = pl.mapping_B = pl.payload_B = pl.never_read_B = 0
    pl.read_B = [0, 0, 0]
    pl.h_raw_delta_B = 0
    pl.host = admit_host_zero()
    pl.layers = []

    def refuse(why):
        pl.refused = why
        return pl

    if len(counts) != LAYERS:
        return refuse("the profile counts must have 92 layers")
    if any(len(row) != E for row in counts):
        return refuse("a layer of the profile counts does not have one count for every expert")
    # valid_card(): each card's headroom (pool + floor) must be within +-2^40 bytes; refused with
    # the budget left at zero, as card_budget() leaves it.
    if any(p.card_pool_B[r] + p.card_floor_B > MAX_POOL for r in range(RANKS)):
        pl.min_card_free_B = 0
        return refuse("a card's headroom is outside +-2^40 bytes")
    # card_budget(): stage growth, hot capacity, signed free bytes.
    stage_delta = STAGING_SLOTS * max(0, pl.max_record_B - IQ2_RECORD)
    hot = []
    for r in range(RANKS):
        cap = p.card_pool_B[r] - stage_delta
        hot.append(max(cap, 0))
        pl.card_free_after_B[r] = p.card_pool_B[r] + p.card_floor_B - hot[r] - stage_delta
    card_refused = None
    if any(f < p.card_floor_B for f in pl.card_free_after_B):
        card_refused = "a card would have less than its floor free"
    dyn_B = [sum(p.dynamic[r][b] * strides[b] for b in range(BANDS)) for r in range(RANKS)]
    if card_refused is None and any(dyn_B[r] > hot[r] for r in range(RANKS)):
        card_refused = "the dynamic slots alone do not fit the rank"
    if card_refused:
        pl.min_card_free_B = min(pl.card_free_after_B)
        return refuse(card_refused)
    # byte_weighted(): counts times stride / gcd of the strides.
    g = 0
    for s in strides:
        g = math.gcd(s, g)
    weighted = []
    for layer in range(1, LAYERS + 1):
        unit = strides[band_of(layer)] // g
        row = [c * unit for c in counts[layer - 1]]
        if any(v > 0xFFFFFFFF for v in row):
            return refuse("a byte-weighted count does not fit 32 bits")
        weighted.append(row)
    budget = [hot[r] - dyn_B[r] for r in range(RANKS)]
    owner, used, records = place_global(strides, E, budget, weighted)
    if members is not None:
        for key in range(LAYERS * E):
            r = owner[key]
            if r < 0 or members[key]:
                continue
            b = band_of(key // E + 1)
            owner[key] = -1
            used[r] -= strides[b]
            records[r][b] -= 1
    pl.owner = owner
    pl.frozen = records
    # build_layout(): band pools, contiguous, at their strides.
    pl.pool = []
    for r in range(RANKS):
        at, slot, pools = 0, 0, []
        for b in range(BANDS):
            n = records[r][b] + p.dynamic[r][b]
            pools.append({"first_slot": slot, "frozen": records[r][b], "slots": n})
            at += n * strides[b]
            slot += n
        pl.pool.append(pools)
        pl.hot_B[r] = at
        pl.card_free_after_B[r] = p.card_pool_B[r] + p.card_floor_B - at - stage_delta
    pl.min_card_free_B = min(pl.card_free_after_B)
    if pl.min_card_free_B < p.card_floor_B:
        return refuse("a card would have less than its floor free")
    # The cold store, layer by layer.
    for layer in range(1, LAYERS + 1):
        rec, stride = pl.record[layer], strides[band_of(layer)]
        frozen, cold = [0] * RANKS, 0
        base = (layer - 1) * E
        for e in range(E):
            r = owner[base + e]
            if r >= 0:
                frozen[r] += 1
                pl.tier_padding_B[r] += stride - rec
                pl.frozen_records += 1
            else:
                cold += 1
        payload = cold * rec
        region = ceil_div(payload, REGION_ALIGN) * REGION_ALIGN
        src = p.source_B(layer)
        pl.layers.append({"layer": layer, "tier": p.tier_of(layer), "record_B": rec, "stride_B": stride, "frozen": frozen, "cold": cold,
                          "payload_B": payload, "region_B": region})
        pl.mapping_B += region
        pl.payload_B += payload
        pl.cold_records += cold
        for k in range(3):
            pl.read_B[k] += cold * src[k]
        pl.never_read_B += E * p.replaced_base_B(layer)
    pl.store_bound = p.band_aligned()   # the C++ binds plan_store() here and refuses on any difference
    pl.h_raw_delta_B = RANKS * STAGING_SLOTS * max(0, pl.max_record_B - IQ2_RECORD)
    pl.h_raw_total_B = RANKS * STAGING_SLOTS * pl.max_record_B
    pl.host = admit_host(p, pl.mapping_B, pl.h_raw_delta_B)
    if not pl.host["ok"]:
        return refuse(pl.host["refused"])
    pl.ok = True
    return pl


def admit_host_zero():
    return {"ok": False, "pin_margin_B": 0, "mem_available_after_B": 0, "desktop_margin_B": 0, "pending_B": 0, "swap_used_B": 0,
            "cold_path_desktop_margin_B": 0, "refused": None}


def plan_line(pl):
    s = f"P ok={int(pl.ok)} refused={1 if pl.refused else 0} max_record_B={pl.max_record_B}"
    for b in range(BANDS):
        s += f" band{b}_B={pl.band_bytes[b]}"
    for r in range(RANKS):
        s += f" r{r}=" + "/".join(str(pl.frozen[r][b]) for b in range(BANDS)) + f":{pl.hot_B[r]}:{pl.card_free_after_B[r]}:{pl.tier_padding_B[r]}"
    h = pl.host
    s += (f" frozen={pl.frozen_records} cold={pl.cold_records} mapping_B={pl.mapping_B} payload_B={pl.payload_B}"
          f" read_B={pl.read_B[0]}/{pl.read_B[1]}/{pl.read_B[2]} never_read_B={pl.never_read_B} h_raw_delta_B={pl.h_raw_delta_B}"
          f" pin_margin_B={h['pin_margin_B']} desktop_margin_B={h['desktop_margin_B']} cold_path_margin_B={h['cold_path_desktop_margin_B']}"
          f" store_bound={int(pl.store_bound)}")
    return s


# ---------------------------------------------------------------------------------------------
# The same-band dynamic cache of k31_mixed_vram_arena.hpp, and the scheduler's plan_layer() with
# no CPU policy.
EMPTY, FROZEN, RESIDENT, LOADING = 0, 1, 2, 3
WINDOW = 16


class Cache:
    def __init__(self, pl, members):
        E = pl.p.experts
        self.E, self.pl = E, pl
        self.pools = pl.pool
        n = [sum(pool["slots"] for pool in pl.pool[r]) for r in range(RANKS)]
        self.owner = [[-1] * n[r] for r in range(RANKS)]
        self.state = [[EMPTY] * n[r] for r in range(RANKS)]
        self.freq = [[0] * n[r] for r in range(RANKS)]
        self.pins = [[0] * n[r] for r in range(RANKS)]
        self.prot = [[0] * n[r] for r in range(RANKS)]
        self.where = [-1] * (LAYERS * E)
        self.ghost = [0] * (LAYERS * E)
        self.loading = []
        self.hand = [[0] * BANDS for _ in range(RANKS)]
        seated = [[0] * BANDS for _ in range(RANKS)]
        for key in range(LAYERS * E):
            r = pl.owner[key]
            if r < 0:
                continue
            if not members[key]:
                raise Refused("a frozen record is not a member of the logical mask")
            b = band_of(key // E + 1)
            slot = self.pools[r][b]["first_slot"] + seated[r][b]
            seated[r][b] += 1
            self.owner[r][slot] = key
            self.state[r][slot] = FROZEN
            self.where[key] = (r, slot)
        w = pl.p.window_uses
        self.window = w if w else WINDOW_DEFAULT_FACTOR * LAYERS * E
        self.touches = 0
        self.committed = self.rollbacks = self.invalidations = 0

    def age(self):
        self.touches = 0
        for r in range(RANKS):
            self.freq[r] = [f >> 1 for f in self.freq[r]]
        self.ghost = [g >> 1 for g in self.ghost]

    def touch(self, key):
        self.touches += 1
        if self.touches >= self.window:
            self.age()
        w = self.where[key]
        if w != -1:
            r, slot = w
            if self.freq[r][slot] != 255:
                self.freq[r][slot] += 1
            return True
        if self.ghost[key] != 255:
            self.ghost[key] += 1
        return False

    def protect(self, key, epoch):
        w = self.where[key]
        if w == -1:
            return False
        r, slot = w
        self.prot[r][slot] = max(self.prot[r][slot], epoch)
        return True

    def begin_admit(self, rank, layer, expert, epoch):
        key = (layer - 1) * self.E + expert
        band = band_of(layer)
        if self.where[key] != -1:
            return None, "already_resident"
        if key in self.loading:
            return None, "already_resident"
        pool = self.pools[rank][band]
        dyn = pool["slots"] - pool["frozen"]
        if dyn == 0:
            return None, "no_dynamic_slot"
        hand = self.hand[rank][band]
        look = min(dyn, WINDOW)
        best, empty = -1, False
        for i in range(look):
            slot = pool["first_slot"] + pool["frozen"] + (hand + i) % dyn
            st = self.state[rank][slot]
            if st == EMPTY:
                best, empty = slot, True
                break
            if st != RESIDENT:
                continue
            held = self.pins[rank][slot] != 0 or self.prot[rank][slot] >= epoch
            if not held and (best < 0 or self.freq[rank][slot] < self.freq[rank][best]):
                best = slot
        self.hand[rank][band] = (hand + look) % dyn
        if best < 0:
            return None, "all_held"
        if not empty and self.ghost[key] <= self.freq[rank][best]:
            return None, "not_hotter"
        old = -1 if empty else self.owner[rank][best]
        t = {"rank": rank, "slot": best, "new": key, "old": old, "old_freq": self.freq[rank][best], "wrote": False}
        if old >= 0:
            self.where[old] = -1
        self.owner[rank][best] = key
        self.state[rank][best] = LOADING
        self.freq[rank][best] = 0
        self.prot[rank][best] = 0
        self.loading.append(key)
        return t, None

    def _done(self, t):
        i = self.loading.index(t["new"])
        self.loading[i] = self.loading[-1]
        self.loading.pop()

    def commit(self, t):
        r, slot = t["rank"], t["slot"]
        self.state[r][slot] = RESIDENT
        self.freq[r][slot] = self.ghost[t["new"]]
        self.ghost[t["new"]] = 0
        if t["old"] >= 0:
            self.ghost[t["old"]] = t["old_freq"]
        self.where[t["new"]] = (r, slot)
        self._done(t)
        self.committed += 1

    def cancel(self, t):
        r, slot = t["rank"], t["slot"]
        if not t["wrote"] and t["old"] >= 0:
            self.owner[r][slot] = t["old"]
            self.state[r][slot] = RESIDENT
            self.freq[r][slot] = t["old_freq"]
            self.where[t["old"]] = (r, slot)
            self.rollbacks += 1
        else:
            self.owner[r][slot] = -1
            self.state[r][slot] = EMPTY
            self.freq[r][slot] = 0
            if t["old"] >= 0:
                self.ghost[t["old"]] = t["old_freq"]
            self.invalidations += 1
        self._done(t)


def rank_line_finish(hot_ns, copy, comp, slots):
    t = []
    copy_end, comp_end = 0, hot_ns
    for g in range(len(copy)):
        slot_free = t[g - slots][3] if g >= slots else 0
        cs = max(copy_end, slot_free)
        copy_end = cs + copy[g]
        ks = max(copy_end, comp_end)
        comp_end = ks + comp[g]
        t.append((cs, copy_end, ks, comp_end))
    return comp_end


def plan_layer(rec_bytes, row_ns, links, slots, owner_of, call):
    """plan_layer() with CpuPolicy::None: hot on their rank, cold by earliest completion."""
    layer, width, act = call
    hot_ns = [0] * RANKS
    queue = [[] for _ in range(RANKS)]
    jobs_hot = [False] * len(act)
    cold = []
    for i, (e, rows) in enumerate(act):
        o = owner_of(layer, e)
        if o >= 0:
            jobs_hot[i] = True
            hot_ns[o] += popcount(rows) * row_ns
            queue[o].append(i)
        else:
            cold.append(i)
    cold.sort(key=lambda i: -popcount(act[i][1]))   # stable: most rows first
    copy_ns = [ceil_div(rec_bytes * NS, links[r]) for r in range(RANKS)]
    t = [[] for _ in range(RANKS)]
    on_rank = [[] for _ in range(RANKS)]
    for i in cold:
        comp = popcount(act[i][1]) * row_ns
        best, best_end = 0, 0
        for r in range(RANKS):
            g = len(t[r])
            copy_end_prev = t[r][g - 1][1] if g else 0
            comp_end_prev = t[r][g - 1][3] if g else hot_ns[r]
            slot_free = t[r][g - slots][3] if g >= slots else 0
            ce = max(copy_end_prev, slot_free) + copy_ns[r]
            ke = max(ce, comp_end_prev) + comp
            if r == 0 or ke < best_end:
                best, best_end = r, ke
        g = len(t[best])
        copy_end_prev = t[best][g - 1][1] if g else 0
        comp_end_prev = t[best][g - 1][3] if g else hot_ns[best]
        slot_free = t[best][g - slots][3] if g >= slots else 0
        cs = max(copy_end_prev, slot_free)
        ce = cs + copy_ns[best]
        ks = max(ce, comp_end_prev)
        t[best].append((cs, ce, ks, ks + comp))
        on_rank[best].append(i)
    finish, copies = [0] * RANKS, [0] * RANKS
    for r in range(RANKS):
        finish[r] = rank_line_finish(hot_ns[r], [copy_ns[r]] * len(on_rank[r]), [popcount(act[i][1]) * row_ns for i in on_rank[r]], slots)
        queue[r] += on_rank[r]
        copies[r] = len(on_rank[r])
    makespan, critical = 0, 0
    for r in range(RANKS):
        if finish[r] > makespan:
            makespan, critical = finish[r], r
    return {"queue": queue, "hot": jobs_hot, "finish": finish, "copies": copies, "link": [c * rec_bytes for c in copies],
            "makespan": makespan, "critical": critical, "cold": len(cold)}


class Runtime:
    def __init__(self, pl, members):
        self.pl, self.p = pl, pl.p
        self.members = members
        self.cache = Cache(pl, members)
        self.cur = list(pl.owner)
        self.epoch = 0

    def step(self, calls, lookahead, fail_seed, fail_ppm):
        p, E, c = self.p, self.p.experts, self.cache
        if len(calls) != LAYERS:
            raise Refused("a step needs one call for each of the 92 layers")
        for layer, (lyr, width, act) in enumerate(calls, start=1):
            if lyr != layer or width not in (1, 3, 5, 7) or not act or len(act) > 16 * width:
                raise Refused("a call is not valid for its layer")
            for e, _ in act:
                if not self.members[(layer - 1) * E + e]:
                    raise Refused("a call names an expert that is not a member of its layer")
        self.epoch += 1
        epoch = self.epoch
        rep = {"epoch": epoch, "layers": [], "events": [], "step_ns": 0, "rank_ns": [0] * RANKS, "rank_link_B": [0] * RANKS,
               "critical": [0] * RANKS, "hits": 0, "misses": 0, "protected": 0, "begun": 0, "committed": 0, "rolled_back": 0,
               "evicted": 0, "refused": [0] * len(REASONS)}
        protections = 0
        for layer in range(1, LAYERS + 1):
            _, width, act = calls[layer - 1]
            base = (layer - 1) * E
            pinned = []
            for e, _ in act:
                w = c.where[base + e]
                if w != -1 and c.state[w[0]][w[1]] not in (EMPTY, LOADING) and c.pins[w[0]][w[1]] != 0xFFFF:
                    c.pins[w[0]][w[1]] += 1
                    pinned.append(w)
            if lookahead is not None:
                for e in lookahead[layer - 1]:
                    if protections < p.prefetch_cap and c.protect(base + e, epoch):
                        protections += 1
                        rep["protected"] += 1
            for e, _ in act:
                if c.touch(base + e):
                    rep["hits"] += 1
                else:
                    rep["misses"] += 1
            lp = plan_layer(p.record_B(layer), p.row_ns[p.tier_of(layer)], p.link_Bps, p.stage_slots, lambda l, e: self.cur[(l - 1) * E + e],
                            (layer, width, act))
            rep["layers"].append((layer, lp))
            rep["step_ns"] += lp["makespan"]
            rep["critical"][lp["critical"]] += 1
            for r in range(RANKS):
                rep["rank_ns"][r] += lp["finish"][r]
                rep["rank_link_B"][r] += lp["link"][r]
            live = []
            for r in range(RANKS):
                for i in lp["queue"][r]:
                    if lp["hot"][i]:
                        continue
                    e = act[i][0]
                    ev = {"layer": layer, "expert": e, "rank": r, "reason": 0, "slot": 0, "evicted": -1, "rolled_back": False}
                    if not self.members[base + e]:
                        ev["reason"] = 1
                    elif epoch == 0:
                        ev["reason"] = 2
                    else:
                        t, why = c.begin_admit(r, layer, e, epoch)
                        if t is None:
                            ev["reason"] = REASONS.index(why)
                        else:
                            rep["begun"] += 1
                            ev["slot"], ev["evicted"] = t["slot"], t["old"]
                            live.append((t, ev))
                    if ev["reason"]:
                        rep["refused"][ev["reason"]] += 1
                    rep["events"].append(ev)
            for t, ev in live:
                failed = fail_ppm != 0 and mix64(fail_seed ^ (epoch << 40) ^ (layer << 20) ^ ev["expert"]) % PPM < fail_ppm
                if failed:
                    c.cancel(t)
                    ev["rolled_back"] = True
                    rep["rolled_back"] += 1
                    continue
                t["wrote"] = True
                c.commit(t)
                rep["committed"] += 1
                self.cur[base + ev["expert"]] = ev["rank"]
                if ev["evicted"] >= 0:
                    self.cur[ev["evicted"]] = -1
                    rep["evicted"] += 1
            for r, slot in pinned:
                c.pins[r][slot] -= 1
        return rep


def step_lines(rep):
    out = []
    epoch = rep["epoch"]
    for layer, lp in rep["layers"]:
        hot = sum(1 for h in lp["hot"] if h)
        out.append(f"L {epoch} {layer} {lp['critical']} {lp['makespan']} " + " ".join(f"{lp['finish'][r]}:{lp['copies'][r]}" for r in range(RANKS))
                   + f" {hot}/{lp['cold']}")
    for ev in rep["events"]:
        head = f"A {epoch} {ev['layer']} {ev['expert']} {ev['rank']} "
        if ev["reason"]:
            out.append(head + f"refused:{ev['reason']}")
        else:
            out.append(head + f"{ev['slot']} {ev['evicted']} " + ("rollback" if ev["rolled_back"] else "commit"))
    s = (f"S {epoch} ns={rep['step_ns']} hits={rep['hits']} misses={rep['misses']} protected={rep['protected']} begun={rep['begun']}"
         f" committed={rep['committed']} rolled_back={rep['rolled_back']} evicted={rep['evicted']}")
    for r in range(RANKS):
        s += f" r{r}={rep['rank_ns'][r]}:{rep['rank_link_B'][r]}:{rep['critical'][r]}"
    s += " refused=" + "/".join(str(rep["refused"][k]) for k in range(1, len(REASONS)))
    out.append(s)
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------
# Traces.
def parse_trace(text, experts):
    counts = [None] * LAYERS
    excluded, fail, steps = [], (0, 0), []
    fail_seen = False
    for line in text.split("\n"):
        if not line or line[0] == "#":
            continue
        f = line.split()
        tag, f = f[0], f[1:]
        num = lambda s, lo=0, hi=(1 << 64) - 1: canonical(s, lo, hi)
        if tag == "K":
            layer = num(f[0], 1, LAYERS) if len(f) == 2 else None
            if layer is None or counts[layer - 1] is not None:
                raise Refused("bad K line")
            row = [num(x, 0, 0xFFFFFFFF) for x in f[1].split(",")]
            if any(v is None for v in row) or len(row) != experts:
                raise Refused("bad count")
            counts[layer - 1] = row
        elif tag == "X":
            layer, e = (num(f[0], 1, LAYERS), num(f[1], 0, experts - 1)) if len(f) == 2 else (None, None)
            if layer is None or e is None:
                raise Refused("bad X line")
            excluded.append((layer, e))
        elif tag == "F":
            if fail_seen or len(f) != 2 or num(f[0]) is None or num(f[1], 0, PPM) is None:
                raise Refused("bad F line")
            fail, fail_seen = (int(f[0]), int(f[1])), True
        elif tag == "T":
            s, layer, width = num(f[0]), num(f[1]), num(f[2])
            if None in (s, layer, width) or len(f) < 4:
                raise Refused("bad T line")
            if layer == 1:
                if s != len(steps) + 1:
                    raise Refused("steps out of order")
                steps.append([])
            if not steps or s != len(steps) or layer != len(steps[-1]) + 1:
                raise Refused("layers out of order")
            act = []
            for x in f[3:]:
                e, colon, m = x.partition(":")
                e, m = num(e, 0, experts - 1), num(m, 0, 255)
                if not colon or e is None or m is None:
                    raise Refused("bad active expert")
                act.append((e, m))
            steps[-1].append((layer, width, act))
        else:
            raise Refused("unknown trace line")
    if any(c is None for c in counts):
        raise Refused("the trace does not give counts for every layer")
    if any(len(s) != LAYERS for s in steps):
        raise Refused("a step does not have 92 layers")
    return counts, excluded, fail, steps


def members_of(excluded, experts):
    m = [True] * (LAYERS * experts)
    for layer, e in excluded:
        m[(layer - 1) * experts + e] = False
    return m


def replay_text(ptext, ttext):
    """The event log, exactly as the fixture prints it, and the exit code."""
    try:
        p = parse_profile(ptext)
    except Refused as r:
        return f"R profile {r}\n", 3, None
    counts, excluded, (fseed, fppm), steps = parse_trace(ttext, p.experts)
    members = members_of(excluded, p.experts)
    pl = plan(p, counts, members)
    out = [plan_line(pl) + "\n"]
    if not pl.ok:
        out.append(f"R plan {pl.refused}\n")
        return "".join(out), 4, pl
    run = Runtime(pl, members)
    reps = []
    for s in range(len(steps)):
        look = None
        if p.prefetch_cap and s + 1 < len(steps):
            look = [[e for e, _ in steps[s + 1][layer][2]] for layer in range(LAYERS)]
        try:
            rep = run.step(steps[s], look, fseed, fppm)
        except Refused as r:
            out.append(f"R step {r}\n")
            return "".join(out), 6, pl
        reps.append(rep)
        out.append(step_lines(rep))
    pl.reps = reps
    return "".join(out), 0, pl


def zipf_weights(n, alpha_milli=1000):
    """Integer popularity weights of ranks 0..n-1: 2^24 / (k+1)^alpha, alpha in thousandths."""
    return [max(1, int((1 << 24) / (k + 1) ** (alpha_milli / 1000))) for k in range(n)]


def permutation(n, seed):
    perm = list(range(n))
    x = seed
    for i in range(n - 1, 0, -1):
        x = mix64(x)
        j = x % (i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def make_trace(kind, width, steps, seed, experts=EXPERTS, fail_ppm=0, excluded=(), drift_milli=100, alpha_milli=1000, reuse_ppm=0):
    """(A) synthetic decode steps. zipf: each layer has its own popularity order, and the order a
    trace uses has `drift_milli`/1000 of its neighbours swapped against the order its profile
    counts come from, so a frozen placement is good but not perfect. uniform: every expert alike.
    reuse_ppm: each pick of a row after the first copies one of the previous row's experts with
    this chance, as #145's workloads do (rows of one verify block share experts)."""
    w = zipf_weights(experts, alpha_milli) if kind == "zipf" else [1] * experts
    lines = [f"# (A) synthetic trace: kind={kind} width={width} steps={steps} seed={seed} drift_milli={drift_milli} alpha_milli={alpha_milli} reuse_ppm={reuse_ppm}"]
    excl = set(excluded)
    orders = []
    for layer in range(1, LAYERS + 1):
        perm = permutation(experts, mix64(seed ^ (layer << 32)))
        counts = [0] * experts
        for k, e in enumerate(perm):
            counts[e] = (w[k] >> 10) if kind == "zipf" else 64
        lines.append(f"K {layer} " + ",".join(str(c) for c in counts))
        x = mix64(seed ^ 0xD1F7 ^ layer)
        used = list(perm)
        for k in range(experts - 1):
            x = mix64(x)
            if x % 1000 < drift_milli:
                used[k], used[k + 1] = used[k + 1], used[k]
        orders.append(used)
    for layer, e in sorted(excl):
        lines.append(f"X {layer} {e}")
    if fail_ppm:
        lines.append(f"F {mix64(seed ^ 0xFA11)} {fail_ppm}")
    cum = []
    acc = 0
    for v in w:
        acc += v
        cum.append(acc)
    total = acc
    x = mix64(seed ^ 0x5EED)
    for s in range(1, steps + 1):
        for layer in range(1, LAYERS + 1):
            order = orders[layer - 1]
            rows = {}
            prev = []
            for j in range(width):
                taken = set()
                while len(taken) < 16:
                    x = mix64(x)
                    if prev and x % PPM < reuse_ppm:
                        x = mix64(x)
                        e = prev[x % len(prev)]
                    else:
                        x = mix64(x)
                        e = order[bisect.bisect_right(cum, x % total)]
                    if e in taken or (layer, e) in excl:
                        continue
                    taken.add(e)
                    rows[e] = rows.get(e, 0) | (1 << j)
                prev = sorted(taken)
            lines.append(f"T {s} {layer} {width} " + " ".join(f"{e}:{rows[e]}" for e in sorted(rows)))
    return "\n".join(lines) + "\n"


def demand_trace(text, phase=None, experts=EXPERTS):
    """K31_STRATA_DEMAND_TRACE "D" lines -> a trace. A step is one (prompt, verify_block); a
    layer's experts are its rows' union. Rows are not in the demand trace, so experts are dealt
    to the narrowest width that holds them, round robin (A). Counts are the trace's own uses."""
    steps, order = {}, []
    for line in text.split("\n"):
        f = line.split()
        if not f or f[0] != "D":
            continue
        if len(f) < 6:
            raise Refused("a D line has fewer than five fields")
        prompt, ph, block, layer, e = f[1], f[2], f[3], canonical(f[4], 1, LAYERS), canonical(f[5], 0, experts - 1)
        if layer is None or e is None:
            raise Refused("a D line names a layer or expert out of range")
        if phase is not None and ph != phase:
            continue
        k = (prompt, block)
        if k not in steps:
            steps[k] = [set() for _ in range(LAYERS)]
            order.append(k)
        steps[k][layer - 1].add(e)
    counts = [[0] * experts for _ in range(LAYERS)]
    out = ["# (A) from a demand trace: rows dealt round robin"]
    body = []
    for s, k in enumerate(order, start=1):
        for layer in range(1, LAYERS + 1):
            es = sorted(steps[k][layer - 1])
            if not es:
                raise Refused("a step of the demand trace has a layer with no expert")
            if len(es) > 112:
                raise Refused("a layer of the demand trace has more than 112 experts")
            width = next(w for w in (1, 3, 5, 7) if 16 * w >= len(es))
            for e in es:
                counts[layer - 1][e] += 1
            body.append(f"T {s} {layer} {width} " + " ".join(f"{e}:{1 << (i % width)}" for i, e in enumerate(es)))
    for layer in range(1, LAYERS + 1):
        out.append(f"K {layer} " + ",".join(str(c) for c in counts[layer - 1]))
    return "\n".join(out + body) + "\n"


# ---------------------------------------------------------------------------------------------
# Recipes and the Pareto planner, all (A) on the stated inputs.
# Inputs copied from review/kimi-k1-depth-budget/budget_model.py, where they carry that package's
# own labels; this package measures nothing.
POLICY2_RESERVE_MIB = (2120, 2160, 3350, 5800)
PRE_MIB_8K = (12784, 13278, 13442, 11321)
ATTN_LAYERS_BY_RANK = (5, 6, 6, 7)
CELLS, PRE_CELLS = 139264, 8192                       # the 128K-floor context and the context PRE_MIB_8K was taken at
FP16_KV_DELTA_B = tuple((CELLS - PRE_CELLS) * n * 704 * 2 for n in ATTN_LAYERS_BY_RANK)
POLICY2_POOL_B = tuple((PRE_MIB_8K[r] - FP16_KV_DELTA_B[r] // MIB - 156 - POLICY2_RESERVE_MIB[r] - 128) * MIB for r in range(RANKS))
HOST_IDLE_AVAIL_B = 520_239_550_464
HOST_NON_COLD_B = 22_341_722_112 + 54_525_952          # non-cold draw + host mask delta at 139,264 cells
LINK_BPS = 23_592_960_000                              # 22.5 MiB/ms a card, the depth budget's price parameter
DEVICE_READ_BPS = 900 * 10 ** 9                        # (A) a card reads a record at 900 GB/s for one row
# The published Dec 12 receipt at 139,264 cells (review/kimi-full-width-price, as #145 cites it):
# decoder seconds minus hot and cold compute spans, over target calls, is the time a call spends
# outside routed expert work. #145 holds it fixed across schedules; so does this planner.
RECEIPT = {"output_tokens": 2444, "target_calls": 659, "decoder_s": "105.316", "hot_s": "40.397", "cold_compute_s": "11.085"}
FIXED_MS_PER_CALL = (Fraction(RECEIPT["decoder_s"]) - Fraction(RECEIPT["hot_s"]) - Fraction(RECEIPT["cold_compute_s"])) * 1000 / RECEIPT["target_calls"]
OUTPUTS_PER_CALL = {"receipt": Fraction(RECEIPT["output_tokens"], RECEIPT["target_calls"]), "replay": Fraction("2.771")}
# The one published trace (8,192 cells, 4,735 slots): calls by width, layer blocks, resident uses, fetches.
PUBLISHED_TRACE = {"width_calls": {1: 3, 3: 188, 5: 197, 7: 313}, "layer_blocks": 64492, "resident_uses": 1803077, "fetches": 620615}
SPEED_BAND = (14, 25)
# (A) generated workloads: #145's heavy and light popularity exponents and row reuse, plus a flat stress case.
WORKLOADS = {"stress": (1000, 0), "heavy": (1500, 360000), "light": (2000, 360000)}

RECIPES = {
    # name: (kmul_end, mqr range or None, mxdown_start, all3 profile, all3_start)
    "uniform-iq2": (0, None, 0, None, 0),
    "kmul30-mqr-mxdown62": (30, (31, 61), 62, None, 0),
    "kmul30-mqr-all3q2q3-62": (30, (31, 61), 0, "q2_q2_q3", 62),
    "kmul30-mqr-all3q2mx-62": (30, (31, 61), 0, "q2_q2_mxfp4", 62),
    "kmul30-mqr-all3q3-62": (30, (31, 61), 0, "q3_q3_q3", 62),
    "kmul30-mqr-all3q2mx-72": (30, (31, 71), 0, "q2_q2_mxfp4", 72),
    "kmul30-mqr-all3q3-80": (30, (31, 79), 0, "q3_q3_q3", 80),
    "kmul24-mqr-all3q2q3-70": (24, (25, 69), 0, "q2_q2_q3", 70),
}


def recipe_text(name, dynamic=4, stage_slots=2, prefetch_cap=256):
    kmul, mqr, mx, all3, start = RECIPES[name]
    rows = [IQ2_RECORD, IQ2_RECORD, IQ2_RECORD]
    rows[0] = KMUL223 if kmul else IQ2_RECORD
    rows[2] = (MIXED_DOWN if mx else ALL3[all3]) if (mx or all3) else IQ2_RECORD
    row_ns = [ceil_div(b * NS, DEVICE_READ_BPS) for b in rows]
    lines = [f"# (A) recipe {name} on the Policy 2 pools at 139,264 cells; record bytes (B)",
             f"experts={EXPERTS}", f"kmul_end={kmul or 'off'}", f"mqr={'off' if mqr is None else f'{mqr[0]}-{mqr[1]}'}",
             f"matryoshka_12s={1 if mqr else 0}", f"mxdown_start={mx or 'off'}", f"all3_profile={all3 or 'off'}", f"all3_start={start or 'off'}",
             "card_pool_B=" + ",".join(str(b) for b in POLICY2_POOL_B), f"card_floor_B={CARD_FLOOR_MIN}",
             f"mem_available_B={HOST_IDLE_AVAIL_B}", "swap_total_B=0", "swap_free_B=0", f"other_pending_B={HOST_NON_COLD_B}",
             "resident_already_B=0", f"host_floor_B={HOST_FLOOR_MIN}", f"pin_cap_B={PIN_CAP_MAX}",
             "dynamic=" + ",".join(str(dynamic) for _ in range(12)), f"stage_slots={stage_slots}",
             "link_Bps=" + ",".join(str(LINK_BPS) for _ in range(RANKS)), "row_ns=" + ",".join(str(x) for x in row_ns),
             "window_uses=0", f"prefetch_cap={prefetch_cap}"]
    return "\n".join(lines) + "\n"


def summary(pl, width=None):
    """A JSON-ready summary of a plan and its replay."""
    out = {"ok": pl.ok, "refused": pl.refused, "max_record_B": pl.max_record_B, "band_bytes": pl.band_bytes,
           "frozen_by_rank_band": pl.frozen, "slots_by_rank": [sum(pool["slots"] for pool in pl.pool[r]) for r in range(RANKS)] if hasattr(pl, "pool") else None,
           "hot_B": pl.hot_B, "card_free_after_B": pl.card_free_after_B, "min_card_free_B": getattr(pl, "min_card_free_B", None),
           "tier_padding_B": pl.tier_padding_B, "frozen_records": pl.frozen_records, "cold_records": pl.cold_records,
           "mapping_B": pl.mapping_B, "payload_B": pl.payload_B, "read_B": pl.read_B, "never_read_base_B": pl.never_read_B,
           "h_raw_delta_B": pl.h_raw_delta_B, "host": pl.host, "store_bound": pl.store_bound,
           "mean_record_B": sum(pl.record[1:]) / LAYERS if hasattr(pl, "record") else None,
           "late_record_B": pl.record[LAYERS] if hasattr(pl, "record") else None}
    reps = getattr(pl, "reps", None)
    if reps:
        n = len(reps)
        step_ns = [r["step_ns"] for r in reps]
        out["steps"] = n
        out["mean_step_ms"] = sum(step_ns) / n / 1e6
        out["slowest_rank_ms_per_step"] = max(sum(r["rank_ns"][k] for r in reps) for k in range(RANKS)) / n / 1e6
        out["h2d_B_per_step"] = sum(sum(r["rank_link_B"]) for r in reps) / n
        out["h2d_B_per_step_by_rank"] = [sum(r["rank_link_B"][k] for r in reps) / n for k in range(RANKS)]
        out["critical_layers_by_rank"] = [sum(r["critical"][k] for r in reps) for k in range(RANKS)]
        out["hit_rate"] = sum(r["hits"] for r in reps) / max(1, sum(r["hits"] + r["misses"] for r in reps))
        out["cold_per_layer_block"] = sum(r["misses"] for r in reps) / (n * LAYERS)
        out["admissions"] = {k: sum(r[k] for r in reps) for k in ("begun", "committed", "rolled_back", "evicted")}
        out["slowest_rank_h2d_ms_per_step"] = max(out["h2d_B_per_step_by_rank"]) * 1000.0 / LINK_BPS
        out["call_ms"] = out["mean_step_ms"] + float(FIXED_MS_PER_CALL)
    return out


def run_tool(tool, ptext, ttext, tmpdir):
    pp, tp = os.path.join(tmpdir, "profile.txt"), os.path.join(tmpdir, "trace.txt")
    with open(pp, "w") as f:
        f.write(ptext)
    with open(tp, "w") as f:
        f.write(ttext)
    done = subprocess.run([tool, "--replay", pp, tp], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return done.stdout.decode(), done.returncode


def outputs_needed(call_ms, tok_s):
    """Committed outputs a call must make for `tok_s` at `call_ms` a call."""
    return tok_s * call_ms / 1000.0


def pareto(steps, seed, widths=(1, 3, 5, 7), tool=None, workloads=tuple(WORKLOADS), recipes=tuple(RECIPES)):
    """Every recipe on every workload and width, then the published width mix of calls.
    Speed is (A): the fixed time a call plus the replayed expert makespan, and the two published
    outputs a call. The frontier is over speed and host pin headroom; record bytes are reported
    for the reader and are not a quality measure."""
    import tempfile
    rows, mixed, parity = [], [], {"runs": 0, "equal": 0, "lines": 0}
    mix = PUBLISHED_TRACE["width_calls"]
    with tempfile.TemporaryDirectory() as tmp:
        for wl in workloads:
            alpha, reuse = WORKLOADS[wl]
            traces = {w: make_trace("zipf", w, steps, seed, alpha_milli=alpha, reuse_ppm=reuse) for w in widths}   # one popularity order a workload
            for name in recipes:
                ptext = recipe_text(name)
                per = {}
                for w in widths:
                    log, code, pl = replay_text(ptext, traces[w])
                    if tool:
                        got, tcode = run_tool(tool, ptext, traces[w], tmp)
                        parity["runs"] += 1
                        parity["equal"] += int(got == log and tcode == code)
                        parity["lines"] += log.count("\n")
                    row = {"workload": wl, "recipe": name, "width": w, **summary(pl, w)}
                    rows.append(row)
                    per[w] = row
                first = per[widths[0]]
                m = {"workload": wl, "recipe": name, "ok": first["ok"] and all(w in per for w in mix), "refused": first["refused"]}
                if m["ok"]:
                    calls = sum(mix.values())
                    m["mean_record_B"] = first["mean_record_B"]
                    m["late_record_B"] = first["late_record_B"]
                    m["min_card_free_B"] = first["min_card_free_B"]
                    m["pin_margin_B"] = first["host"]["pin_margin_B"]
                    m["desktop_margin_B"] = first["host"]["desktop_margin_B"]
                    m["call_ms"] = sum(per[w]["call_ms"] * c for w, c in mix.items()) / calls
                    m["expert_ms"] = sum(per[w]["mean_step_ms"] * c for w, c in mix.items()) / calls
                    m["slowest_rank_h2d_ms"] = sum(per[w]["slowest_rank_h2d_ms_per_step"] * c for w, c in mix.items()) / calls
                    m["h2d_B_per_call"] = sum(per[w]["h2d_B_per_step"] * c for w, c in mix.items()) / calls
                    hits = sum(per[w]["hit_rate"] * c for w, c in mix.items()) / calls
                    m["hit_rate"] = hits
                    m["cold_per_layer_block"] = sum(per[w]["cold_per_layer_block"] * c for w, c in mix.items()) / calls
                    for k, v in OUTPUTS_PER_CALL.items():
                        m[f"tok_s_{k}"] = float(v) * 1000.0 / m["call_ms"]
                    m["outputs_for_14"] = outputs_needed(m["call_ms"], SPEED_BAND[0])
                    m["outputs_for_25"] = outputs_needed(m["call_ms"], SPEED_BAND[1])
                    m["in_band_receipt"] = SPEED_BAND[0] <= m["tok_s_receipt"] <= SPEED_BAND[1]
                    m["in_band_replay"] = SPEED_BAND[0] <= m["tok_s_replay"] <= SPEED_BAND[1]
                mixed.append(m)
    for wl in workloads:
        ok = [m for m in mixed if m["workload"] == wl and m["ok"]]
        for m in ok:
            # Two priced axes: speed and host pin headroom. Bits are shown, never priced as quality.
            m["pareto"] = not any(o is not m and o["pin_margin_B"] >= m["pin_margin_B"] and o["tok_s_receipt"] >= m["tok_s_receipt"] and
                                  (o["pin_margin_B"] > m["pin_margin_B"] or o["tok_s_receipt"] > m["tok_s_receipt"]) for o in ok)
    return rows, mixed, parity


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("recipe")
    a.add_argument("name", choices=sorted(RECIPES))
    a.add_argument("--dynamic", type=int, default=4)
    a.add_argument("--stage-slots", type=int, default=2)
    a = sub.add_parser("trace")
    a.add_argument("--kind", choices=("zipf", "uniform"), default="zipf")
    a.add_argument("--workload", choices=sorted(WORKLOADS), default="stress", help="zipf exponent and row reuse")
    a.add_argument("--width", type=int, choices=(1, 3, 5, 7), required=True)
    a.add_argument("--steps", type=int, required=True)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--fail-ppm", type=int, default=0)
    a.add_argument("--exclude", action="append", default=[], help="LAYER:EXPERT, not a member")
    a = sub.add_parser("demand")
    a.add_argument("tsv")
    a.add_argument("--phase")
    a = sub.add_parser("replay")
    a.add_argument("profile")
    a.add_argument("trace")
    a.add_argument("--json", action="store_true")
    a = sub.add_parser("pareto")
    a.add_argument("--steps", type=int, default=8)
    a.add_argument("--seed", type=int, default=20261215)
    a.add_argument("--tool")
    a.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "recipe":
        if not 0 <= args.dynamic <= MAX_DYNAMIC or not 1 <= args.stage_slots <= MAX_STAGE_SLOTS:
            ap.error("--dynamic or --stage-slots out of range")
        sys.stdout.write(recipe_text(args.name, args.dynamic, args.stage_slots))
        return 0
    if args.cmd == "trace":
        if args.steps < 1 or not 0 <= args.fail_ppm <= PPM:
            ap.error("--steps must be at least 1 and --fail-ppm at most 1000000")
        excl = []
        for x in args.exclude:
            layer, _, e = x.partition(":")
            if canonical(layer, 1, LAYERS) is None or canonical(e, 0, EXPERTS - 1) is None:
                ap.error("--exclude takes LAYER:EXPERT")
            excl.append((int(layer), int(e)))
        alpha, reuse = WORKLOADS[args.workload]
        sys.stdout.write(make_trace(args.kind, args.width, args.steps, args.seed, fail_ppm=args.fail_ppm, excluded=excl, alpha_milli=alpha, reuse_ppm=reuse))
        return 0
    if args.cmd == "demand":
        with open(args.tsv) as f:
            try:
                sys.stdout.write(demand_trace(f.read(), args.phase))
            except Refused as r:
                print(f"refused: {r}", file=sys.stderr)
                return 2
        return 0
    if args.cmd == "replay":
        with open(args.profile) as f:
            ptext = f.read()
        with open(args.trace) as f:
            ttext = f.read()
        try:
            log, code, pl = replay_text(ptext, ttext)
        except Refused as r:
            print(f"trace: {r}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(summary(pl) if pl else {"refused": log.strip()}, indent=1, sort_keys=True))
        else:
            sys.stdout.write(log)
        return code
    rows, mixed, parity = pareto(args.steps, args.seed, tool=args.tool)
    if args.json:
        print(json.dumps({"rows": rows, "mixed": mixed, "parity": parity}, indent=1, sort_keys=True))
        return 0
    print(f"{'workload':8} {'recipe':26} ok  rec_MB  L92_MB  card_free_MiB  pin_GiB  desk_GiB  hit  cold/blk  expert_ms  h2d_ms  call_ms  tok/s@3.709  tok/s@2.771  out_for_14  pareto")
    for m in mixed:
        if m["ok"]:
            print(f"{m['workload']:8} {m['recipe']:26} yes {m['mean_record_B'] / 1e6:6.3f}  {m['late_record_B'] / 1e6:6.3f}  {m['min_card_free_B'] / MIB:13.1f}  {m['pin_margin_B'] / GIB:7.2f}  {m['desktop_margin_B'] / GIB:8.2f}"
                  f"  {m['hit_rate']:.2f}  {m['cold_per_layer_block']:8.2f}  {m['expert_ms']:9.2f}  {m['slowest_rank_h2d_ms']:6.2f}  {m['call_ms']:7.2f}"
                  f"  {m['tok_s_receipt']:11.2f}  {m['tok_s_replay']:11.2f}  {m['outputs_for_14']:10.3f}  {'yes' if m['pareto'] else ''}")
        else:
            print(f"{m['workload']:8} {m['recipe']:26} no  refused: {m['refused']}")
    if args.tool:
        print(f"parity: {parity['equal']} of {parity['runs']} runs byte-equal ({parity['lines']} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
