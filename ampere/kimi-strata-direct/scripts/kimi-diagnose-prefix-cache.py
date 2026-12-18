#!/usr/bin/env python3
"""Diagnose Kimi K3.1 multi-turn prompt re-prefill in llama-server, offline and CPU only.

  analyze LOG [--json]       read a llama-server log and say, request by request, how many prompt
                             tokens were prefilled again although the slot already held them
  simulate TURNS.json        replay the K31_KDA_PREFIX_CACHE_FIX=1 slot policy over a turn list
                             (n_prompt, n_cached, lcp per turn) and print the reuse it gives
  budget [--budget-mib N] [--mem-available-mib M] [--floor-mib F] [--checkpoints C]
                             exact bytes of one Kimi checkpoint and what a budget costs on the host

The analyzer needs no switch on the server: it pairs each "selected slot by LCP similarity"
line with the request's "prompt eval time" line. f_sim_best is lcp / n_prompt (server-slot-sched),
so when the whole prompt was prefilled again (n_prompt tokens evaluated) the tokens that were
already in the slot are f_sim_best * n_prompt. With K31_KDA_PREFIX_CACHE_DIAG=1 or
K31_KDA_PREFIX_CACHE_FIX=1 the server writes one exact "k31-prefix-cache: request" line per
request and the analyzer uses it instead of the estimate.

Exit codes: 0 ok, 2 bad arguments or input. Labels: everything here is (A) a model of the
server's slot logic or (B) arithmetic read from engine source; nothing is (C) measured.
"""
import argparse
import json
import re
import sys

# ---- exact checkpoint bytes, label B (engine source at llama.cpp b80ec40d + patch chain) ----
KDA_LAYERS = 69
KDA_HEADS = 96
KDA_HEAD_DIM = 128
CONV_TAIL = 3          # d_conv - 1
PENDING = 8            # n_rs_seq + 1 with DSpark --spec-draft-n-max 7
LAYER_ELEMS = (3 * KDA_HEADS * KDA_HEAD_DIM * (CONV_TAIL + PENDING) + KDA_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM +
               4 * KDA_HEADS * KDA_HEAD_DIM * PENDING)
LAYER_BYTES = 4 * LAYER_ELEMS
CHECKPOINT_BYTES = KDA_LAYERS * LAYER_BYTES
MIB = 1 << 20
GIB = 1 << 30
DEFAULT_BUDGET_MIB = 5120
RAM_FLOOR_MIB = 19 * 1024
assert LAYER_BYTES == 9486336 and CHECKPOINT_BYTES == 654557184

TIME_RE = re.compile(r"\| task (-?\d+) \| prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens")
SELECT_RE = re.compile(r"selected slot by LCP similarity, f_sim_best = ([0-9.]+) \(> [0-9.]+ thold\), f_keep = ([0-9.]+)")
LRU_RE = re.compile(r"selected slot by (LRU|id)")
K31_RE = re.compile(r"\| task (-?\d+) \| k31-prefix-cache: request (.*)$")
K31_FIELDS = ("n_prompt", "n_cached", "lcp", "prefill_prefix", "grid", "n_past_req", "n_past", "reprefill", "ckpt_n_tokens",
              "ckpt_bytes")


def fail(msg):
    sys.stderr.write(f"kimi-diagnose-prefix-cache: {msg}\n")
    raise SystemExit(2)


def parse_k31(text):
    out = {}
    for part in text.split():
        if "=" not in part:
            fail(f"malformed k31-prefix-cache field {part!r}")
        k, v = part.split("=", 1)
        out[k] = v
    for k in K31_FIELDS:
        if k not in out or not re.fullmatch(r"-?\d+", out[k]):
            fail(f"k31-prefix-cache line lacks integer field {k}")
        out[k] = int(out[k])
    for k in ("result", "reason"):
        if k not in out:
            fail(f"k31-prefix-cache line lacks field {k}")
    if out["reprefill"] != out["n_prompt"] - out["n_past"]:
        fail("k31-prefix-cache line: reprefill != n_prompt - n_past")
    return out


def analyze(lines):
    """One record per finished request, in log order."""
    requests = []
    pending_select = None
    k31_by_task = {}
    for line in lines:
        m = SELECT_RE.search(line)
        if m:
            pending_select = (float(m.group(1)), float(m.group(2)))
            continue
        if LRU_RE.search(line):
            pending_select = (0.0, 0.0)
            continue
        m = K31_RE.search(line)
        if m:
            k31_by_task[int(m.group(1))] = parse_k31(m.group(2))
            continue
        m = TIME_RE.search(line)
        if m:
            task, ms, n_eval = int(m.group(1)), float(m.group(2)), int(m.group(3))
            f_sim, f_keep = pending_select if pending_select else (0.0, 0.0)
            pending_select = None
            k = k31_by_task.pop(task, None)
            rec = {"task": task, "f_sim_best": f_sim, "f_keep": f_keep, "prompt_eval_tokens": n_eval, "prompt_eval_ms": ms}
            if k is not None:
                rec.update(source="k31-line", n_prompt=k["n_prompt"], lcp=k["lcp"], n_past=k["n_past"], result=k["result"],
                           reason=k["reason"])
                # tokens the slot held and the request shares, but that were prefilled again
                wasted = max(0, min(k["lcp"], k["n_prompt"] - 1) - k["n_past"])
            else:
                # without the k31 line: assume the whole prompt was evaluated (n_prompt = n_eval);
                # f_sim_best = lcp / n_prompt then gives the tokens the slot already held.
                lcp_est = int(f_sim * n_eval + 0.5)
                rec.update(source="estimate", n_prompt=n_eval, lcp=lcp_est, n_past=None, result="?", reason="?")
                wasted = max(0, min(lcp_est, n_eval - 1)) if f_sim > 0 else 0
            rec["wasted_tokens"] = wasted
            rec["wasted_ms"] = round(ms * wasted / n_eval, 2) if n_eval > 0 else 0.0
            requests.append(rec)
    total_ms = sum(r["prompt_eval_ms"] for r in requests)
    total_wasted_ms = sum(r["wasted_ms"] for r in requests)
    summary = {
        "requests": len(requests),
        "prompt_eval_tokens": sum(r["prompt_eval_tokens"] for r in requests),
        "wasted_tokens": sum(r["wasted_tokens"] for r in requests),
        "prompt_eval_ms": round(total_ms, 2),
        "wasted_ms": round(total_wasted_ms, 2),
        "full_reprefill_despite_match": sum(1 for r in requests if r["f_sim_best"] >= 0.5 and r["wasted_tokens"] * 2 >= r["n_prompt"]),
    }
    return {"summary": summary, "requests": requests}


# ---- policy simulator: an independent port of k31_prefix_cache_policy.hpp + the fix-mode slot path ----
def request_prefix(lcp, prefill_prefix, grid):
    n = min(lcp, prefill_prefix)
    return 0 if n <= 0 or grid <= 0 else n - n % grid


def last_grid_below(n_prompt, grid):
    if n_prompt <= 1 or grid <= 0:
        return 0
    m = n_prompt - 1
    return m - m % grid


def want_checkpoint(n_start, n_prompt, grid, last_n_tokens, min_step):
    if grid <= 0 or n_start <= 0 or n_start % grid or n_start >= n_prompt:
        return False
    if n_start == last_grid_below(n_prompt, grid):
        return True
    return last_n_tokens is None or n_start >= last_n_tokens + min_step


def simulate(turns, grid=512, n_batch=2048, n_ctx_checkpoints=32, min_step=512, budget_mib=DEFAULT_BUDGET_MIB,
             ckpt_bytes=CHECKPOINT_BYTES):
    """turns: list of {n_prompt, n_cached, lcp}. The slot's recurrent position before a request is
    n_cached - 1 (every cached token was decoded). Returns per-turn reuse and run totals."""
    budget = budget_mib * MIB
    ckpts = []  # dicts: n_tokens, pos_min, pos_max, task
    prefix = 0
    task = 0
    saves = evictions = peak_bytes = peak_count = 0
    out = []
    for t in turns:
        task += 1
        n_prompt, n_cached, lcp = t["n_prompt"], t["n_cached"], t["lcp"]
        if not (0 <= lcp <= min(n_prompt, n_cached)) or n_prompt <= 0:
            fail(f"bad turn {t}")
        rec = {"n_prompt": n_prompt, "prefill_prefix": prefix, "ckpt_n_tokens": -1, "reason": ""}
        n_past = request_prefix(lcp, prefix, grid)
        rec["n_past_req"] = n_past
        n_prefix, pos_next, result = n_past, n_past, "miss"
        if 0 < n_past <= n_cached:
            pos_min_live = max(0, n_cached - 1)
            thold = max(0, n_past - (0 if n_past < n_prompt else 1))
            if pos_min_live < thold:
                result = "hit-live"
            else:
                found = None
                for c in reversed(ckpts):
                    if c["pos_max"] > n_past:
                        continue
                    if c["pos_min"] < thold or c["pos_min"] == 0:
                        found = c
                        break
                if found is None:
                    n_past = pos_next = 0
                else:
                    pos_next = min(n_past, max(found["pos_min"] + 1, found["pos_max"]))
                    n_past = min(pos_next, found["n_tokens"])
                    rec["ckpt_n_tokens"] = found["n_tokens"]
                    result = "hit-ckpt"
        ckpts = [c for c in ckpts if not (c["pos_max"] > pos_next or c["n_tokens"] > n_prefix)]
        if n_past == n_prompt and n_past > 0:
            n_past -= 1
        if n_past % grid:
            rec["reason"] = "misaligned"
            n_past = 0
            ckpts = []
        if n_past == 0:
            result = "miss"
            if not rec["reason"]:
                rec["reason"] = "no-common-prefix" if lcp == 0 else "prefix-below-grid" if rec["n_past_req"] == 0 else "no-checkpoint"
        prefix = min(prefix, n_past)
        rec["n_past"], rec["result"] = n_past, result
        # prompt batches, fix mode: break only on the last grid point below the prompt end
        n_tokens = n_past
        pos_rec = n_past - 1
        while n_tokens < n_prompt:
            n_start = n_tokens
            n = n_start
            g = last_grid_below(n_prompt, grid)
            while n < n_prompt and n - n_start < n_batch:
                n += 1
                if g > 0 and n == g:
                    break
            do = n_ctx_checkpoints > 0 and pos_rec >= 0
            do = do and want_checkpoint(n_start, n_prompt, grid, ckpts[-1]["n_tokens"] if ckpts else None, min_step)
            if do:
                sizes = [ckpt_bytes for _ in ckpts]
                total = sum(sizes)
                if ckpt_bytes <= budget:
                    ev = 0
                    while ev < len(ckpts) and total + ckpt_bytes > budget:
                        total -= sizes[ev]
                        ev += 1
                    ckpts = ckpts[ev:]
                    # upstream: while full, drop checkpoints of older tasks within min_step of the previous one
                    last = None
                    i = 0
                    while len(ckpts) + 1 >= n_ctx_checkpoints and i < len(ckpts):
                        c = ckpts[i]
                        if c["task"] != task and last is not None and c["n_tokens"] <= last + min_step:
                            ckpts.pop(i)
                            ev += 1
                            continue
                        last = c["n_tokens"]
                        i += 1
                    while len(ckpts) >= n_ctx_checkpoints:
                        ckpts.pop(0)
                        ev += 1
                    ckpts = [c for c in ckpts if c["n_tokens"] != n_start]
                    ckpts.append({"n_tokens": n_start, "pos_min": max(0, pos_rec), "pos_max": pos_rec, "task": task})
                    saves += 1
                    evictions += ev
                    peak_bytes = max(peak_bytes, len(ckpts) * ckpt_bytes)
                    peak_count = max(peak_count, len(ckpts))
            pos_rec = n - 1
            n_tokens = n
        prefix = n_prompt
        out.append(rec)
    return {"turns": out, "saves": saves, "evictions": evictions, "peak_ckpt_bytes": peak_bytes, "peak_ckpt_count": peak_count}


def budget_report(budget_mib, mem_available_mib, floor_mib, checkpoints):
    budget = budget_mib * MIB
    fit = budget // CHECKPOINT_BYTES
    rep = {
        "layer_bytes": LAYER_BYTES,
        "checkpoint_bytes": CHECKPOINT_BYTES,
        "checkpoint_mib": CHECKPOINT_BYTES / MIB,
        "budget_mib": budget_mib,
        "checkpoints_in_budget": fit,
        "checkpoints_requested": checkpoints,
        "bytes_for_requested": checkpoints * CHECKPOINT_BYTES,
        "gib_for_requested": checkpoints * CHECKPOINT_BYTES / GIB,
        "floor_mib": floor_mib,
    }
    if mem_available_mib is not None:
        left = mem_available_mib - budget_mib
        rep.update(mem_available_mib=mem_available_mib, left_after_budget_mib=left, starts=left >= floor_mib)
    return rep


def strict_int(text, lo, hi, name):
    if not re.fullmatch(r"0|[1-9][0-9]{0,17}", text or ""):
        fail(f"{name} must be a canonical decimal")
    v = int(text)
    if not lo <= v <= hi:
        fail(f"{name} must be in [{lo}, {hi}]")
    return v


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("log")
    a.add_argument("--json", action="store_true")
    s = sub.add_parser("simulate")
    s.add_argument("turns")
    s.add_argument("--grid", default="512")
    s.add_argument("--budget-mib", default=str(DEFAULT_BUDGET_MIB))
    s.add_argument("--ctx-checkpoints", default="32")
    s.add_argument("--min-step", default="512")
    s.add_argument("--batch", default="2048")
    b = sub.add_parser("budget")
    b.add_argument("--budget-mib", default=str(DEFAULT_BUDGET_MIB))
    b.add_argument("--mem-available-mib", default=None)
    b.add_argument("--floor-mib", default=str(RAM_FLOOR_MIB))
    b.add_argument("--checkpoints", default="8")
    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        try:
            with open(args.log, encoding="utf-8", errors="replace") as f:
                res = analyze(f)
        except OSError as e:
            fail(str(e))
        if args.json:
            print(json.dumps(res, indent=1))
        else:
            for r in res["requests"]:
                print(f"task {r['task']:>6}  f_sim {r['f_sim_best']:.3f}  n_prompt {r['n_prompt']:>7}  evaluated {r['prompt_eval_tokens']:>7}  "
                      f"wasted {r['wasted_tokens']:>7} tok {r['wasted_ms']:>12.2f} ms  ({r['source']}, {r['result']}, {r['reason']})")
            sm = res["summary"]
            print(f"{sm['requests']} requests, {sm['prompt_eval_tokens']} prompt tokens evaluated in {sm['prompt_eval_ms']:.2f} ms; "
                  f"{sm['wasted_tokens']} of them were already in the slot ({sm['wasted_ms']:.2f} ms); "
                  f"{sm['full_reprefill_despite_match']} requests re-prefilled most of a matching prompt")
        return 0
    if args.cmd == "simulate":
        try:
            with open(args.turns, encoding="utf-8") as f:
                turns = json.load(f)
        except (OSError, ValueError) as e:
            fail(str(e))
        if not isinstance(turns, list) or not all(isinstance(t, dict) and all(isinstance(t.get(k), int) for k in ("n_prompt", "n_cached", "lcp"))
                                                  for t in turns):
            fail("turns must be a list of objects with integer n_prompt, n_cached and lcp")
        grid = strict_int(args.grid, 1, 1 << 20, "--grid")
        batch = strict_int(args.batch, 1, 1 << 20, "--batch")
        if batch % grid:
            fail("--batch must be a multiple of --grid")
        res = simulate(turns, grid=grid, n_batch=batch, n_ctx_checkpoints=strict_int(args.ctx_checkpoints, 1, 4096, "--ctx-checkpoints"),
                       min_step=strict_int(args.min_step, 0, 1 << 30, "--min-step"),
                       budget_mib=strict_int(args.budget_mib, 1, 1 << 20, "--budget-mib"))
        print(json.dumps(res, indent=1))
        return 0
    rep = budget_report(strict_int(args.budget_mib, 1, 1 << 20, "--budget-mib"),
                        None if args.mem_available_mib is None else strict_int(args.mem_available_mib, 0, 1 << 30, "--mem-available-mib"),
                        strict_int(args.floor_mib, 0, 1 << 20, "--floor-mib"), strict_int(args.checkpoints, 0, 4096, "--checkpoints"))
    print(json.dumps(rep, indent=1))
    return 0 if rep.get("starts", True) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
