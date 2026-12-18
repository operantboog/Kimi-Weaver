#!/usr/bin/env python3
"""Live heterogeneous planner for Kimi K3.1: a live demand trace and live pools in, certified
depth-band and residency profiles out, as ready-to-launch env files.

This is the Python twin of kimi-strata-direct/csrc/k31_hetero_live_bridge.hpp. It reads the
engine's own K31_STRATA_DEMAND_TRACE=1 lines and a strict snapshot of the box at 131,072 cells,
offers every profile the box's sidecars can launch (early IQ2 or KMUL, mid IQ2 or MQR on a 12S
pack, late none, mixed MXFP4 Down or each Late-All3 profile, and three dynamic cache splits),
plans and replays each through #154 (kimi-hetero-replay.py, imported, not copied), keeps the
profiles no other beats on replayed expert time, precision record bytes, MQR and host headroom,
certifies them and writes their env files. Its text must equal the fixture's byte for byte:

  kimi-hetero-tune.py tune DEMAND POOLS SIDECARS [--phase verify] [--max-steps N] [--tool FIXTURE] [--out-dir DIR]
  kimi-hetero-tune.py trace DEMAND [--phase verify] [--max-steps N]         the #154 trace of the demand
  kimi-hetero-tune.py pools --smi CSV --meminfo-now FILE --meminfo-idle FILE --hot-B a,b,c,d --link-Bps a,b,c,d
                            --device-read-Bps N --other-pending-B N --matryoshka-12s 0|1 [--reserve-B a,b,c,d]
                            [--card-floor-B N] [--host-floor-B N] [--pin-cap-B N] [--resident-already-B N]
                                                                            a pools file from live captures
  kimi-hetero-tune.py synth --steps N --per-layer K --seed S                (A) a synthetic capture for tests

`pools` reads `nvidia-smi --query-gpu=index,memory.total,memory.free --format=csv,noheader,nounits`
(MiB) taken with the server up at 131,072 cells, /proc/meminfo now and before the load, and the
hot-pool bytes the server reports for each card.

Exit codes of tune: 0 at least one certified profile, 3 none, 2 an input refused ("R <input> <why>"
on stdout, as the fixture), 5 the fixture's text or exit code differs. It opens no card, sets
CUDA_VISIBLE_DEVICES="" for anything it starts, and uses the standard library only.

Labels: (A) proposed synthetic model: every price, replay and admission is #154 arithmetic on the
trace and pools given; rows inside a layer are dealt, not read. (B) installed engine arithmetic
(unverified against installed binary): D line fields, record bytes, band contracts and env rules,
read from source text. (C) measured device evidence: none here; the trace and pools a box hands
this script are.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent


def load_replay():
    name = "kimi_hetero_replay"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "kimi-hetero-replay.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


rp = load_replay()
LAYERS, RANKS, EXPERTS, MIB, GIB = rp.LAYERS, rp.RANKS, rp.EXPERTS, rp.MIB, rp.GIB
CTX_CELLS = 131072
D_FIELDS = 14
MAX_PROMPT = 128
PREFETCH_CAP = 256
STAGE_SLOTS = 2
SPLIT_TOTAL = 12
MAX_CALLS = 112
U64 = (1 << 64) - 1
KMUL_LAST, LATE_FIRST = 30, 62
ALL3_NAMES = ["q2_q2_q3", "q2_q2_mxfp4", "q3_q3_q3"]
LATE_TAG = ["none", "mxdown", "all3q2q3", "all3q2mx", "all3q3"]
DYN_TAG = ["d2", "d4", "dm"]
HEADER = "# k31 hetero live tuner v1: (A) #154 arithmetic on the live trace and pools given; (B) record bytes and env rules; (C) none here\n"


class Refused(Exception):
    pass


def num(s, lo, hi):
    return rp.canonical(s, lo, hi)


def num_list(s, n, lo, hi):
    parts = s.split(",")
    if len(parts) != n:
        return None
    out = [num(x, lo, hi) for x in parts]
    return None if None in out else out


def card(s):
    return s == "-1" or num(s, 0, 3) is not None


def printable(s, mx):
    return 0 < len(s) <= mx and all(0x21 <= ord(c) <= 0x7E for c in s)


def fixed_point(s):
    dot = s.find(".")
    if dot <= 0 or dot + 1 == len(s):
        return False
    return all("0" <= c <= "9" for i, c in enumerate(s) if i != dot)


def is_path(s):
    return len(s) >= 2 and s[0] == "/" and printable(s, 4096) and not any(c in s for c in "\"'\\$`")


def hex64(s):
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def key_values(text, keys, all_required, setter):
    seen = {}
    for line in text.split("\n"):
        if not line or line[0] == "#":
            continue
        eq = line.find("=")
        if eq <= 0:
            raise Refused("a line is not key=value")
        key, val = line[:eq], line[eq + 1:]
        if key not in keys:
            raise Refused("unknown key")
        if key in seen:
            raise Refused("a key is given twice")
        seen[key] = True
        if not setter(key, val):
            raise Refused("a value is not canonical or not in its range")
    if all_required and len(seen) != len(keys):
        raise Refused("a key is missing")


# ---------------------------------------------------------------------------------------------
# 1. The live demand trace.
def parse_demand(text, phase="verify", max_steps=0):
    if phase not in ("prefill", "verify"):
        raise Refused("the phase must be prefill or verify")
    if text and not text.endswith("\n"):
        raise Refused("the demand trace ends inside a line")
    d = {"phase": phase, "d_lines": 0, "used_lines": 0, "other_phase": 0, "late_steps": 0, "other_lines": 0}
    index, sets = {}, []
    for line in (text.split("\n")[:-1] if text else []):
        if not line:
            raise Refused("an empty line in the demand trace")
        f = line.split("\t")
        if f[0] == "D":
            if len(f) != D_FIELDS:
                raise Refused("a D line does not have 14 fields")
            block, layer, expert = num(f[3], 0, U64), num(f[4], 1, LAYERS), num(f[5], 0, EXPERTS - 1)
            if (not printable(f[1], MAX_PROMPT) or f[2] not in ("prefill", "verify") or block is None or layer is None or expert is None
                    or not card(f[6]) or not card(f[7]) or num(f[8], 0, 255) is None or num(f[9], 0, 255) is None
                    or num(f[10], 0, U64) is None or num(f[11], 0, U64) is None or f[12] != "0" or num(f[13], 0, 255) is None):
                raise Refused("a D line has a field out of its form")
            d["d_lines"] += 1
            if f[2] != phase:
                d["other_phase"] += 1
                continue
            key = (f[1], block)
            if key not in index:
                if max_steps and len(sets) >= max_steps:
                    d["late_steps"] += 1
                    continue
                index[key] = len(sets)
                sets.append([[] for _ in range(LAYERS)])
            row = sets[index[key]][layer - 1]
            if expert not in row:
                row.append(expert)
            d["used_lines"] += 1
        elif f[0] == "R":
            if len(f) != 3 or num(f[1], 0, 3) is None or not fixed_point(f[2]):
                raise Refused("an R line is out of its form")
            d["other_lines"] += 1
        elif f[0] == "B":
            if len(f) < 11 or len(f) > 20 or (len(f) - 8) % 3 or f[2] not in ("prefill", "verify") or num(f[4], 1, LAYERS) is None:
                raise Refused("a B line is out of its form")
            d["other_lines"] += 1
        elif f[0] == "O":
            if len(f) != 7 or f[2] not in ("prefill", "verify"):
                raise Refused("an O line is out of its form")
            d["other_lines"] += 1
        else:
            raise Refused("an unknown line in the demand trace")
    if not sets:
        raise Refused("no D line of the chosen phase")
    counts = [[0] * EXPERTS for _ in range(LAYERS)]
    widths, band_uses, steps = [0, 0, 0, 0], [0, 0, 0], []
    for step in sets:
        calls = []
        for layer in range(1, LAYERS + 1):
            es = sorted(step[layer - 1])
            if not es:
                raise Refused("a step of the demand trace has a layer with no expert")
            if len(es) > MAX_CALLS:
                raise Refused("a layer of the demand trace has more than 112 experts")
            wi = next(k for k in range(4) if 16 * (2 * k + 1) >= len(es))
            width = 2 * wi + 1
            calls.append((layer, width, [(e, 1 << (i % width)) for i, e in enumerate(es)]))
            for e in es:
                counts[layer - 1][e] += 1
            widths[wi] += 1
            band_uses[rp.band_of(layer)] += len(es)
        steps.append(calls)
    d.update(steps=steps, counts=counts, widths=widths, band_uses=band_uses)
    return d


def trace_text(d):
    out = ["# (A) from a demand trace: rows dealt round robin"]
    for layer in range(1, LAYERS + 1):
        out.append(f"K {layer} " + ",".join(str(c) for c in d["counts"][layer - 1]))
    for s, calls in enumerate(d["steps"], start=1):
        for layer, width, act in calls:
            out.append(f"T {s} {layer} {width} " + " ".join(f"{e}:{m}" for e, m in act))
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------
# 2. The live pools.
POOL_KEYS = ["ctx_cells", "matryoshka_12s", "card_total_B", "card_free_B", "card_hot_B", "card_reserve_B", "card_floor_B",
             "mem_available_B", "other_pending_B", "live_mem_available_B", "swap_total_B", "swap_free_B", "host_floor_B",
             "pin_cap_B", "resident_already_B", "link_Bps", "device_read_Bps"]


def parse_pools(text):
    p = {}
    lists = {"card_total_B": (1, rp.MAX_POOL), "card_free_B": (0, rp.MAX_POOL), "card_hot_B": (0, rp.MAX_POOL),
             "card_reserve_B": (0, rp.MAX_POOL), "link_Bps": (rp.MIN_LINK, 1 << 40)}
    ones = {"ctx_cells": (1, 1 << 32), "matryoshka_12s": (0, 1), "card_floor_B": (0, rp.MAX_POOL), "device_read_Bps": (1, rp.MAX_BYTES)}

    def setter(key, val):
        if key in lists:
            v = num_list(val, 4, *lists[key])
        else:
            v = num(val, *ones.get(key, (0, rp.MAX_BYTES)))
        p[key] = v
        return v is not None

    key_values(text, POOL_KEYS, True, setter)
    if p["ctx_cells"] != CTX_CELLS:
        raise Refused("the pools were not taken at 131,072 cells")
    if p["card_floor_B"] < rp.CARD_FLOOR_MIN:
        raise Refused("the card floor is below 512 MiB")
    pool = []
    for r in range(RANKS):
        tot, free, hot, res = p["card_total_B"][r], p["card_free_B"][r], p["card_hot_B"][r], p["card_reserve_B"][r]
        if free > tot or hot > tot - free:
            raise Refused("a card's free and hot bytes exceed its total")
        if free < p["card_floor_B"]:
            raise Refused("a card has less free memory than the floor now")
        if hot + free < p["card_floor_B"] + res:
            raise Refused("a card's pool is negative after the floor and reserve")
        pool.append(hot + free - p["card_floor_B"] - res)
    if p["host_floor_B"] < rp.HOST_FLOOR_MIN:
        raise Refused("the host floor is below 19 GiB")
    if p["live_mem_available_B"] < p["host_floor_B"]:
        raise Refused("host MemAvailable is below the floor now")
    if p["swap_free_B"] > p["swap_total_B"]:
        raise Refused("SwapFree is above SwapTotal")
    if p["swap_free_B"] != p["swap_total_B"]:
        raise Refused("swap is in use")
    if p["pin_cap_B"] == 0 or p["pin_cap_B"] > rp.PIN_CAP_MAX:
        raise Refused("the pin cap must be between 1 B and 427 GiB")
    if p["resident_already_B"] % rp.REGION_ALIGN:
        raise Refused("resident bytes of a warm restart are not on the 2 MiB grid")
    p["pool_B"] = pool
    return p


# ---------------------------------------------------------------------------------------------
# 3. The sidecars on the box.
SIDECAR_KEYS = ["mul1", "mxdown", "all3_q2_q2_q3", "all3_q2_q2_mxfp4", "all3_q3_q3_q3", "mqr_patch", "mqr_sha256"]


def ranged(val, a_lo, a_hi, b_lo, b_hi):
    dash, colon = val.find("-"), val.find(":")
    if dash < 0 or colon < 0 or colon < dash:
        return None
    a, b, path = num(val[:dash], a_lo, a_hi), num(val[dash + 1:colon], b_lo, b_hi), val[colon + 1:]
    return (a, b, path) if a is not None and b is not None and is_path(path) else None


def parse_sidecars(text):
    s = {"mul1_last": 0, "mxdown_first": 0, "all3_first": [0, 0, 0], "mul1_path": "", "mxdown_path": "", "all3_path": ["", "", ""],
         "mqr_patch": "", "mqr_sha256": ""}

    def setter(key, val):
        if key == "mul1":
            v = ranged(val, 1, 1, 1, KMUL_LAST)
            if v:
                s["mul1_last"], s["mul1_path"] = v[1], v[2]
            return v is not None
        if key == "mxdown" or key.startswith("all3_"):
            v = ranged(val, LATE_FIRST, 92, 92, 92)
            if v and key == "mxdown":
                s["mxdown_first"], s["mxdown_path"] = v[0], v[2]
            elif v:
                i = ALL3_NAMES.index(key[5:])
                s["all3_first"][i], s["all3_path"][i] = v[0], v[2]
            return v is not None
        if key == "mqr_patch":
            s["mqr_patch"] = val
            return is_path(val)
        s["mqr_sha256"] = val
        return hex64(val)

    key_values(text, SIDECAR_KEYS, False, setter)
    if (s["mqr_patch"] == "") != (s["mqr_sha256"] == ""):
        raise Refused("mqr_patch and mqr_sha256 go together")
    return s


# ---------------------------------------------------------------------------------------------
# 4. The candidates.
def demand_split(d):
    uses = d["band_uses"]
    total, extra = sum(uses), SPLIT_TOTAL - 3
    out = [1 + extra * u // total for u in uses]
    rem = [extra * u % total for u in uses]
    given = sum(extra * u // total for u in uses)
    order = sorted(range(3), key=lambda b: -rem[b])
    for k in range(extra - given):
        out[order[k]] += 1
    return out


def candidates(d, pools, s):
    early = [0] + ([s["mul1_last"]] if s["mul1_last"] else [])
    mids = [False] + ([True] if pools["matryoshka_12s"] and s["mqr_patch"] else [])
    lates = [(0, 0)] + ([(1, s["mxdown_first"])] if s["mxdown_first"] else []) + [(2 + i, s["all3_first"][i]) for i in range(3) if s["all3_first"][i]]
    split = demand_split(d)
    out = []
    for k in early:
        for m in mids:
            for late, start in lates:
                for dy in range(3):
                    dyn = [2, 2, 2] if dy == 0 else [4, 4, 4] if dy == 1 else list(split)
                    cid = (f"kmul{k}" if k else "iq2") + ("-mqr-" if m else "-iq2-") + LATE_TAG[late] + (f"from{start}" if late else "") + "-" + DYN_TAG[dy]
                    out.append({"id": cid, "kmul_end": k, "mqr": m, "late": late, "late_start": start, "dyn": dy, "dynamic": [list(dyn) for _ in range(RANKS)]})
    return out


def profile_text(c, p):
    late_B = rp.IQ2_RECORD if c["late"] == 0 else rp.MIXED_DOWN if c["late"] == 1 else rp.ALL3[ALL3_NAMES[c["late"] - 2]]
    rows = [rp.KMUL223 if c["kmul_end"] else rp.IQ2_RECORD, rp.IQ2_RECORD, late_B]
    row_ns = [rp.ceil_div(b * rp.NS, p["device_read_Bps"]) for b in rows]
    late_start = c["late_start"] if c["late"] else LAYERS + 1
    dyn = [c["dynamic"][i // 3][i % 3] for i in range(12)]
    lines = [f"# (A) live tuner candidate {c['id']} on the live pools at 131,072 cells; record bytes (B)",
             f"experts={EXPERTS}", f"kmul_end={c['kmul_end'] or 'off'}",
             "mqr=" + (f"{c['kmul_end'] + 1}-{late_start - 1}" if c["mqr"] else "off"),
             f"matryoshka_12s={p['matryoshka_12s']}", "mxdown_start=" + (str(c["late_start"]) if c["late"] == 1 else "off"),
             "all3_profile=" + (ALL3_NAMES[c["late"] - 2] if c["late"] >= 2 else "off"),
             "all3_start=" + (str(c["late_start"]) if c["late"] >= 2 else "off"),
             "card_pool_B=" + ",".join(map(str, p["pool_B"])), f"card_floor_B={p['card_floor_B']}",
             f"mem_available_B={p['mem_available_B']}", f"swap_total_B={p['swap_total_B']}", f"swap_free_B={p['swap_free_B']}",
             f"other_pending_B={p['other_pending_B']}", f"resident_already_B={p['resident_already_B']}",
             f"host_floor_B={p['host_floor_B']}", f"pin_cap_B={p['pin_cap_B']}", "dynamic=" + ",".join(map(str, dyn)),
             f"stage_slots={STAGE_SLOTS}", "link_Bps=" + ",".join(map(str, p["link_Bps"])), "row_ns=" + ",".join(map(str, row_ns)),
             "window_uses=0", f"prefetch_cap={PREFETCH_CAP}"]
    return "\n".join(lines) + "\n"


def env_text(c, p, s):
    e = f"K31_STRATA_MATRYOSHKA_12S={p['matryoshka_12s']}\n"
    if c["kmul_end"]:
        e += f"K31_STRATA_MUL1_COMPACT_MODE=l1_30\nK31_STRATA_MUL1_END_LAYER={c['kmul_end']}\nK31_STRATA_MUL1_SIDECAR={s['mul1_path']}\n"
    else:
        e += "K31_STRATA_MUL1_COMPACT_MODE=off\n"
    if c["mqr"]:
        e += f"K31_STRATA_MQR=1\nK31_STRATA_MQR_PATCH={s['mqr_patch']}\nK31_STRATA_MQR_SHA256={s['mqr_sha256']}\n"
    else:
        e += "K31_STRATA_MQR=0\n"
    if c["late"] == 1:
        e += f"K31_STRATA_MIXED_DOWN_FORMAT=mxfp4\nK31_STRATA_MIXED_DOWN_START_LAYER={c['late_start']}\nK31_STRATA_MXFP4_DOWN_SIDECAR={s['mxdown_path']}\n"
    else:
        e += "K31_STRATA_MIXED_DOWN_FORMAT=off\n"
    if c["late"] >= 2:
        e += (f"K31_STRATA_LATE_ALL3=1\nK31_STRATA_LATE_ALL3_PROFILE={ALL3_NAMES[c['late'] - 2]}\n"
              f"K31_STRATA_LATE_ALL3_START_LAYER={c['late_start']}\nK31_STRATA_LATE_ALL3_SIDECAR={s['all3_path'][c['late'] - 2]}\n")
    else:
        e += "K31_STRATA_LATE_ALL3=0\n"
    return e


def env_refusal(env):
    """The engine's rules for the band switches: None when the env would start."""
    v = {}
    for line in env.split("\n"):
        if not line:
            continue
        eq = line.find("=")
        if eq < 0 or line[:eq] in v:
            return "an env line is not one new NAME=value"
        v[line[:eq]] = line[eq + 1:]
    get = lambda k: v.get(k, "")

    def layer(k, lo, hi):
        x = num(v[k], lo, hi) if k in v else None
        return -1 if x is None else x

    if get("K31_STRATA_MATRYOSHKA_12S") not in ("0", "1"):
        return "MATRYOSHKA_12S must be 0 or 1"
    kmul = 0
    mode = get("K31_STRATA_MUL1_COMPACT_MODE")
    if mode == "off":
        if "K31_STRATA_MUL1_END_LAYER" in v or "K31_STRATA_MUL1_SIDECAR" in v:
            return "MUL1 is off but has an end layer or sidecar"
    elif mode == "l1_30":
        kmul = layer("K31_STRATA_MUL1_END_LAYER", 1, KMUL_LAST)
        if kmul < 0 or not is_path(get("K31_STRATA_MUL1_SIDECAR")):
            return "MUL1 l1_30 needs an end layer 1..30 and a sidecar"
    else:
        return "MUL1_COMPACT_MODE must be off or l1_30"
    mx = 0
    fmt = get("K31_STRATA_MIXED_DOWN_FORMAT")
    if fmt == "off":
        if "K31_STRATA_MIXED_DOWN_START_LAYER" in v or "K31_STRATA_MXFP4_DOWN_SIDECAR" in v:
            return "mixed Down is off but has a start layer or sidecar"
    elif fmt == "mxfp4":
        mx = layer("K31_STRATA_MIXED_DOWN_START_LAYER", LATE_FIRST, LAYERS)
        if mx < 0 or not is_path(get("K31_STRATA_MXFP4_DOWN_SIDECAR")):
            return "mixed Down needs a start layer 62..92 and a sidecar"
    else:
        return "MIXED_DOWN_FORMAT must be off or mxfp4"
    late = get("K31_STRATA_LATE_ALL3")
    if late == "1":
        first = layer("K31_STRATA_LATE_ALL3_START_LAYER", LATE_FIRST, LAYERS)
        if get("K31_STRATA_LATE_ALL3_PROFILE") not in ALL3_NAMES or first < 0 or not is_path(get("K31_STRATA_LATE_ALL3_SIDECAR")):
            return "Late-All3 needs a profile, a start layer 62..92 and a sidecar"
        if first <= kmul or mx != 0:
            return "invalid or overlapping late-all3 settings"
    elif late == "0":
        if any(k in v for k in ("K31_STRATA_LATE_ALL3_PROFILE", "K31_STRATA_LATE_ALL3_START_LAYER", "K31_STRATA_LATE_ALL3_SIDECAR")):
            return "Late-All3 is off but has settings"
    else:
        return "LATE_ALL3 must be 0 or 1"
    mqr = get("K31_STRATA_MQR")
    if mqr == "1":
        if not is_path(get("K31_STRATA_MQR_PATCH")) or get("K31_STRATA_MATRYOSHKA_12S") != "1" or not hex64(get("K31_STRATA_MQR_SHA256")):
            return "MQR requires a patch and MATRYOSHKA_12S=1"
    elif mqr == "0":
        if "K31_STRATA_MQR_PATCH" in v or "K31_STRATA_MQR_SHA256" in v:
            return "MQR is off but has a patch"
    else:
        return "MQR must be 0 or 1"
    return None


# ---------------------------------------------------------------------------------------------
# 5. Evaluation through #154.
def blank():
    return {"ok": False, "stage": "", "refused": "", "steps": 0, "step_ns": 0, "hits": 0, "misses": 0, "link_B": 0, "record_sum_B": 0,
            "min_card_free_B": 0, "pin_margin_B": 0, "desktop_margin_B": 0, "margin_B": 0}


def evaluate(c, d, pools):
    res = blank()
    try:
        p = rp.parse_profile(profile_text(c, pools))
    except rp.Refused as r:
        res.update(stage="profile", refused=str(r))
        return res
    res["record_sum_B"] = sum(p.record_B(layer) for layer in range(1, LAYERS + 1))
    members = rp.members_of([], p.experts)
    pl = rp.plan(p, d["counts"], members)
    res["min_card_free_B"] = min(pl.card_free_after_B)
    res["pin_margin_B"], res["desktop_margin_B"] = pl.host["pin_margin_B"], pl.host["desktop_margin_B"]
    res["margin_B"] = min(res["pin_margin_B"], res["desktop_margin_B"])
    if not pl.ok:
        res.update(stage="plan", refused=pl.refused)
        return res
    run = rp.Runtime(pl, members)
    steps = d["steps"]
    for s in range(len(steps)):
        look = [[e for e, _ in steps[s + 1][layer][2]] for layer in range(LAYERS)] if s + 1 < len(steps) else None
        try:
            rep = run.step(steps[s], look, 0, 0)
        except rp.Refused as r:
            res.update(stage="step", refused=str(r))
            return res
        res["steps"] += 1
        res["step_ns"] += rep["step_ns"]
        res["hits"] += rep["hits"]
        res["misses"] += rep["misses"]
        res["link_B"] += sum(rep["rank_link_B"])
    res.update(ok=True, stage="done")
    return res


def dominates(a, am, b, bm):
    ge = a["step_ns"] <= b["step_ns"] and a["record_sum_B"] >= b["record_sum_B"] and am >= bm and a["margin_B"] >= b["margin_B"]
    gt = a["step_ns"] < b["step_ns"] or a["record_sum_B"] > b["record_sum_B"] or am > bm or a["margin_B"] > b["margin_B"]
    return ge and gt


# ---------------------------------------------------------------------------------------------
# 6. The tuner.
def tune(d, pools, s):
    cands = candidates(d, pools, s)
    base = list(range(len(cands)))
    for i, c in enumerate(cands):
        if c["mqr"]:
            for j in range(i):
                o = cands[j]
                if not o["mqr"] and (o["kmul_end"], o["late"], o["dyn"]) == (c["kmul_end"], c["late"], c["dyn"]):
                    base[i] = j
    work = [i for i in range(len(cands)) if base[i] == i]
    results = [None] * len(cands)
    for i in work:
        results[i] = evaluate(cands[i], d, pools)
    for i in range(len(cands)):
        if base[i] == i:
            continue
        results[i] = dict(results[base[i]])
        try:
            rp.parse_profile(profile_text(cands[i], pools))
        except rp.Refused as r:
            results[i] = blank()
            results[i].update(stage="profile", refused=str(r))
    frontier = [i for i in range(len(cands)) if results[i]["ok"] and not any(
        j != i and results[j]["ok"] and dominates(results[j], cands[j]["mqr"], results[i], cands[i]["mqr"]) for j in range(len(cands)))]
    frontier.sort(key=lambda i: (results[i]["step_ns"], -results[i]["record_sum_B"], not cands[i]["mqr"], -results[i]["margin_B"], cands[i]["id"]))
    certified = []
    for i in frontier:
        r, c = results[i], cands[i]
        why = ""
        ptext = profile_text(c, pools)
        if not r["ok"] or r["steps"] != len(d["steps"]):
            why = "the replay did not finish clean"
        elif r["min_card_free_B"] < pools["card_floor_B"] or r["pin_margin_B"] < 0 or r["desktop_margin_B"] < 0:
            why = "a floor or cap is breached"
        else:
            try:
                rp.parse_profile(ptext)
                if profile_text(c, pools) != ptext:
                    why = "the profile does not re-parse"
            except rp.Refused:
                why = "the profile does not re-parse"
            if not why:
                why = env_refusal(env_text(c, pools, s)) or ""
        certified.append(why)
    o = [HEADER]
    o.append(f"I demand phase={d['phase']} steps={len(d['steps'])} d_lines={d['d_lines']} used={d['used_lines']} other_phase={d['other_phase']}"
             f" late_steps={d['late_steps']} other_lines={d['other_lines']} widths=" + "/".join(map(str, d["widths"])) +
             " band_uses=" + "/".join(map(str, d["band_uses"])) + "\n")
    o.append("I pools pool_B=" + ",".join(map(str, pools["pool_B"])) + f" min_free_now_B={min(pools['card_free_B'])} floor_B={pools['card_floor_B']}"
             f" live_mem_available_B={pools['live_mem_available_B']} host_floor_B={pools['host_floor_B']} swap_used_B=0"
             f" matryoshka_12s={pools['matryoshka_12s']}\n")
    for c, r in zip(cands, results):
        o.append(f"C {c['id']} ok={int(r['ok'])} stage={r['stage']} steps={r['steps']} step_ns={r['step_ns']} hits={r['hits']} misses={r['misses']}"
                 f" link_B={r['link_B']} min_card_free_B={r['min_card_free_B']} pin_margin_B={r['pin_margin_B']} desktop_margin_B={r['desktop_margin_B']}"
                 f" margin_B={r['margin_B']} record_sum_B={r['record_sum_B']} mqr={int(c['mqr'])} refused={r['refused'] or '-'}\n")
    for k, i in enumerate(frontier):
        r = results[i]
        o.append(f"F {k + 1} {cands[i]['id']} mean_step_ns={r['step_ns'] // r['steps']} record_sum_B={r['record_sum_B']} mqr={int(cands[i]['mqr'])}"
                 f" margin_B={r['margin_B']} certified=" + ("1" if not certified[k] else "0 " + certified[k]) + "\n")
    for k, i in enumerate(frontier):
        if not certified[k]:
            o.append(f"E {cands[i]['id']}\n" + env_text(cands[i], pools, s) + "E end\n")
    o.append(f"T candidates={len(cands)} replayed={len(work)} ok={sum(r['ok'] for r in results)} frontier={len(frontier)}"
             f" certified={sum(1 for w in certified if not w)}\n")
    return {"cands": cands, "results": results, "frontier": frontier, "certified": certified, "text": "".join(o)}


# ---------------------------------------------------------------------------------------------
# Live captures to a pools file, and a synthetic capture for tests.
def meminfo(text):
    out = {}
    for line in text.splitlines():
        name, colon, rest = line.partition(":")
        f = rest.split()
        if colon and len(f) == 2 and f[1] == "kB" and num(f[0], 0, U64) is not None:
            out[name] = int(f[0]) * 1024
    for k in ("MemAvailable", "SwapTotal", "SwapFree"):
        if k not in out:
            raise Refused(f"meminfo has no {k} in kB")
    return out


def smi(text):
    rows = [[x.strip() for x in line.split(",")] for line in text.splitlines() if line.strip()]
    if len(rows) != RANKS or any(len(r) != 3 for r in rows) or [r[0] for r in rows] != ["0", "1", "2", "3"]:
        raise Refused("the nvidia-smi capture must hold index, memory.total, memory.free for cards 0..3, in order")
    vals = [[num(x, 0, 1 << 30) for x in r[1:]] for r in rows]
    if any(v is None for r in vals for v in r):
        raise Refused("the nvidia-smi capture holds a value that is not a whole number of MiB")
    return [r[0] * MIB for r in vals], [r[1] * MIB for r in vals]


def pools_text(a):
    total, free = smi(Path(a.smi).read_text())
    now, idle = meminfo(Path(a.meminfo_now).read_text()), meminfo(Path(a.meminfo_idle).read_text())
    rows = ["# (C) when taken on the box: nvidia-smi and /proc/meminfo with the server up at 131,072 cells; MemAvailable before the load from the idle capture",
            f"ctx_cells={a.ctx}", f"matryoshka_12s={a.matryoshka_12s}", "card_total_B=" + ",".join(map(str, total)),
            "card_free_B=" + ",".join(map(str, free)), f"card_hot_B={a.hot_B}", f"card_reserve_B={a.reserve_B}", f"card_floor_B={a.card_floor_B}",
            f"mem_available_B={idle['MemAvailable']}", f"other_pending_B={a.other_pending_B}", f"live_mem_available_B={now['MemAvailable']}",
            f"swap_total_B={now['SwapTotal']}", f"swap_free_B={now['SwapFree']}", f"host_floor_B={a.host_floor_B}", f"pin_cap_B={a.pin_cap_B}",
            f"resident_already_B={a.resident_already_B}", f"link_Bps={a.link_Bps}", f"device_read_Bps={a.device_read_Bps}"]
    text = "\n".join(rows) + "\n"
    parse_pools(text)
    return text


def synth(steps, per_layer, seed, prompt="p0"):
    """(A) a capture in the engine's D line form: each layer draws from a skewed pool of experts."""
    out, x = [], seed
    for st in range(steps):
        for layer in range(1, LAYERS + 1):
            for _ in range(per_layer):
                x = rp.mix64(x)
                e = (x % 40) * (x % 40) % EXPERTS if x % 5 else x % EXPERTS
                out.append(f"D\t{prompt}\tverify\t{st}\t{layer}\t{e}\t{x % 4}\t-1\t0\t12\t{12 * 491520}\t0\t0\t12")
            out.append(f"B\t{prompt}\tverify\t{st}\t{layer}\t0123456789abcdef\t1.500000\t1024" + "\t1.000000\t0.500000\t0.250000" * RANKS)
    return "\n".join(out) + "\n"


def run_tool(tool, paths, phase, max_steps):
    done = subprocess.run([tool, "--tune", *map(str, paths), phase, str(max_steps), "4"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return done.stdout.decode(), done.returncode


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("demand")
    t.add_argument("pools")
    t.add_argument("sidecars")
    tr = sub.add_parser("trace")
    tr.add_argument("demand")
    for x in (t, tr):
        x.add_argument("--phase", default="verify")
        x.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--tool", help="the compiled hetero-live-bridge-fixture: its text must be the same")
    t.add_argument("--out-dir", help="write <id>.env and <id>.profile for every certified profile")
    po = sub.add_parser("pools")
    for name in ("--smi", "--meminfo-now", "--meminfo-idle", "--hot-B", "--link-Bps", "--device-read-Bps", "--other-pending-B", "--matryoshka-12s"):
        po.add_argument(name, required=True)
    po.add_argument("--ctx", default=str(CTX_CELLS))
    po.add_argument("--reserve-B", default="0,0,0,0")
    po.add_argument("--card-floor-B", default=str(rp.CARD_FLOOR_MIN))
    po.add_argument("--host-floor-B", default=str(rp.HOST_FLOOR_MIN))
    po.add_argument("--pin-cap-B", default=str(rp.PIN_CAP_MAX))
    po.add_argument("--resident-already-B", default="0")
    sy = sub.add_parser("synth")
    sy.add_argument("--steps", type=int, required=True)
    sy.add_argument("--per-layer", type=int, required=True)
    sy.add_argument("--seed", type=int, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "synth":
        sys.stdout.write(synth(a.steps, a.per_layer, a.seed))
        return 0
    if a.cmd == "pools":
        try:
            sys.stdout.write(pools_text(a))
        except (Refused, OSError) as r:
            print(f"R pools {r}")
            return 2
        return 0
    if a.max_steps < 0:
        print("--max-steps must be 0 or more", file=sys.stderr)
        return 2
    try:
        dtext = Path(a.demand).read_text()
    except OSError as e:
        print(f"cannot read the inputs: {e}", file=sys.stderr)
        return 2
    try:
        d = parse_demand(dtext, a.phase, a.max_steps)
    except Refused as r:
        print(f"R demand {r}")
        return 2
    if a.cmd == "trace":
        sys.stdout.write(trace_text(d))
        return 0
    try:
        ptext, stext = Path(a.pools).read_text(), Path(a.sidecars).read_text()
    except OSError as e:
        print(f"cannot read the inputs: {e}", file=sys.stderr)
        return 2
    for name, fn, text in (("pools", parse_pools, ptext), ("sidecars", parse_sidecars, stext)):
        try:
            if name == "pools":
                pools = fn(text)
            else:
                sc = fn(text)
        except Refused as r:
            print(f"R {name} {r}")
            return 2
    out = tune(d, pools, sc)
    code = 0 if any(not w for w in out["certified"]) else 3
    sys.stdout.write(out["text"])
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        for k, i in enumerate(out["frontier"]):
            if out["certified"][k]:
                continue
            c = out["cands"][i]
            with open(os.path.join(a.out_dir, c["id"] + ".env"), "w") as f:
                f.write(f"# k31 hetero live tuner: certified profile {c['id']}, frontier rank {k + 1}. (A) #154 arithmetic on the live trace\n"
                        "# and pools given; not a speed measurement. Source it before launch.sh; stage-ab measures it.\n" + env_text(c, pools, sc))
            with open(os.path.join(a.out_dir, c["id"] + ".profile"), "w") as f:
                f.write(profile_text(c, pools))
    if a.tool:
        text, rc = run_tool(a.tool, (a.demand, a.pools, a.sidecars), a.phase, a.max_steps)
        if text != out["text"] or rc != code:
            print(f"parity: the fixture's text or exit code ({rc}) differs from this script's ({code})", file=sys.stderr)
            return 5
    return code


if __name__ == "__main__":
    sys.exit(main())
