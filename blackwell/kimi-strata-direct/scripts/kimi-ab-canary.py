#!/usr/bin/env python3
"""Paired live-box A/B canary and demand-trace Pareto bridge for Kimi K3.1 on llama-server.

  kimi-ab-canary.py prefix-ab --url http://127.0.0.1:PORT (--session FILE.json | --builtin N)
                              [--n-predict N] [--n-probs K] [--seed S] [--slot ID] [--timeout S]
                              [--prob-tol X] [--json] [--out FILE]
      Run one multi-turn session twice against a server that is already up: first every turn with
      cache_prompt=true (the cached arm, in order, so each turn can reuse the last), then every
      same prompt again with cache_prompt=false (the reference arm, a full prefill each). Greedy
      sampling. A turn is exact when its output token ids and its per-token probabilities are
      equal in both arms. Prompt speed-up is the reference arm's prompt time over the cached
      arm's. This is the box test of #152 (K31_KDA_PREFIX_CACHE_FIX=1 K31_KDA_PREFIX_CACHE_VERIFY=1).

  kimi-ab-canary.py trace-to-pareto TSV|- [--phase NAME] [--max-steps N] [--recipe NAME ...]
                                    [--tool FIXTURE] [--emit-trace FILE] [--json]
      Read K31_STRATA_DEMAND_TRACE "D" lines from a file or from stdin (a live `tail -f` works with
      --max-steps: reading stops after that many whole steps, and a step still being written is
      dropped), turn them into a #154 trace with kimi-hetero-replay.py's own `demand` reader, and
      replay that one trace through every recipe of the #154 planner. With --tool the compiled
      tests/hetero-runtime-fixture replays it too and its event log must be byte-equal.

  kimi-ab-canary.py stage-ab plan [--flags 152,155,156,166,167,138] [--out PLAN.json] [--json]
  kimi-ab-canary.py stage-ab arm --plan PLAN.json --arm NAME --url http://127.0.0.1:PORT
                              (--session FILE.json | --builtin N) [--server-log FILE] [--physical FILE.json]
                              [--aer FILE.json] [prefix-ab request options] --out ARM.json
  kimi-ab-canary.py stage-ab report --plan PLAN.json ARM.json... [--prob-tol X] [--no-physical]
                              [--receipt FILE.md] [--revision REV] [--out FILE] [--json]
      Paired isolation and ablation of the startup flags #152 #155 #156 #166 #167 #138. `plan`
      writes the arms (baseline, each flag alone, all, all but one) with the exact switches each
      sets and the one build all of them share. For each arm the operator starts launch.sh with
      that arm's switches and runs `arm`: prefix-ab's cached and from-zero arms, the server's
      decode clock apart from the request wall clock, the log's evidence that each flag ran or
      stayed off ([Opt-ins] lines, #155 v2_hits/v2_fallbacks/v2_error_mask and #152
      verify-mismatch read with #161's parser, #167 res_mix hits and fallbacks, #152 prefix-cache
      results, #138 start), #159's 7-stage ms per committed token and #160's acceptance from the
      same log, and #161's physical-floor audit when --physical is given. `report` fails closed
      unless every arm ran, every arm is exact cached against from zero, every arm's tokens equal
      the baseline's, and every flag's evidence matches its arm; it prints each flag's effect
      alone and in the stack and renders a (C) receipt that #161's sanitizer must pass.
      #156 and #166 print no counters, so for them only the launcher's consumer check is shown.

The canary only talks to a server on 127.0.0.1, localhost or [::1]; it refuses any other host.
It starts no server, opens no card and sets CUDA_VISIBLE_DEVICES="" for anything it starts.
Standard library only.

Exit codes. prefix-ab: 0 every turn exact, 1 a turn differs, 2 bad input, 3 the server could not
be reached or answered badly. trace-to-pareto: 0 planned (refused recipes are listed, not
errors), 1 the fixture's log differs from the replay's, 2 bad input. stage-ab: 0 written or
passed, 1 an arm is not exact or the report fails, 2 bad input or a receipt that is not
public-safe, 3 the server could not be reached or answered badly.

Labels: (A) proposed synthetic model: every price, admission and speed trace-to-pareto prints is
#154 arithmetic on stated inputs. (B) installed engine arithmetic: the record bytes and grids the
replay reads from source text. (C) measured device evidence: only what a live server or a live
demand trace hands this script; the script itself measures nothing offline.
"""
import argparse
import hashlib
import importlib.util
import ipaddress
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
REPLAY = HERE / "kimi-hetero-replay.py"
LOCAL_NAMES = {"localhost"}
MAX_TURNS = 256
MAX_N_PREDICT = 4096
MAX_N_PROBS = 64


class BadInput(Exception):
    pass


class ServerError(Exception):
    pass


def load_replay():
    spec = importlib.util.spec_from_file_location("kimi_hetero_replay", REPLAY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------
# prefix-ab
def local_url(url):
    """The server URL, refused unless it is plain http on a loopback host."""
    u = urllib.parse.urlsplit(url)
    if u.scheme != "http" or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise BadInput("the server URL must be http://HOST:PORT on a loopback host")
    host = u.hostname
    if host not in LOCAL_NAMES:
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise BadInput("the server must be on 127.0.0.1, localhost or [::1]")
        except ValueError:
            raise BadInput("the server must be on 127.0.0.1, localhost or [::1]") from None
    if u.port is None:
        raise BadInput("the server URL needs a port")
    return f"http://{u.netloc}{u.path.rstrip('/')}"


def builtin_session(turns):
    """A deterministic synthetic session: no private prompt, each turn a few hundred tokens."""
    if not 1 <= turns <= MAX_TURNS:
        raise BadInput(f"--builtin takes 1 to {MAX_TURNS} turns")
    words = ("prefix", "cache", "grid", "checkpoint", "decode", "verify", "expert", "stripe", "layer", "rank")
    system = "You are a careful assistant. Answer in one short paragraph.\n"
    out = []
    for t in range(turns):
        body = " ".join(words[(t * 7 + i * 3) % len(words)] for i in range(160))
        out.append(f"\nUser turn {t + 1}: summarise these words in one sentence: {body}\nAssistant:")
    return {"system": system, "turns": out}


def read_session(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise BadInput(f"cannot read the session: {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("turns"), list) or not data["turns"]:
        raise BadInput('the session must be {"system": "...", "turns": ["...", ...]}')
    system = data.get("system", "")
    if not isinstance(system, str) or not all(isinstance(t, str) and t for t in data["turns"]):
        raise BadInput("the system text and every turn must be strings, and turns not empty")
    if len(data["turns"]) > MAX_TURNS:
        raise BadInput(f"a session has at most {MAX_TURNS} turns")
    return {"system": system, "turns": list(data["turns"])}


def post(base, body, timeout):
    req = urllib.request.Request(base + "/completion", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as exc:
        raise ServerError(f"HTTP {exc.code} from /completion") from None
    except (urllib.error.URLError, OSError) as exc:
        raise ServerError(f"cannot reach the server: {exc}") from None
    try:
        out = json.loads(raw)
    except ValueError:
        raise ServerError("the server's answer is not JSON") from None
    if not isinstance(out, dict):
        raise ServerError("the server's answer is not a JSON object")
    return out


def request_body(prompt, cached, a):
    body = {"prompt": prompt, "n_predict": a.n_predict, "temperature": 0.0, "top_k": 1, "seed": a.seed,
            "n_probs": a.n_probs, "cache_prompt": cached, "return_tokens": True, "stream": False}
    if a.slot is not None:
        body["id_slot"] = a.slot
    return body


def turn_record(out):
    """What one answer is compared and timed by. Missing fields are refused, never guessed."""
    timings = out.get("timings")
    tokens = out.get("tokens")
    probs = out.get("completion_probabilities")
    if not isinstance(timings, dict) or not isinstance(tokens, list) or not isinstance(out.get("content"), str):
        raise ServerError("the answer lacks content, tokens or timings (return_tokens needs a newer server)")
    for key in ("prompt_n", "prompt_ms"):
        if not isinstance(timings.get(key), (int, float)):
            raise ServerError(f"the answer's timings lack {key}")
    if not all(isinstance(t, int) for t in tokens):
        raise ServerError("the answer's tokens are not token ids")
    probs = probs if isinstance(probs, list) else []
    return {"content": out["content"], "tokens": tokens, "probs": probs,
            "probs_sha256": hashlib.sha256(json.dumps(probs, sort_keys=True).encode()).hexdigest(),
            "prompt_n": timings["prompt_n"], "prompt_ms": float(timings["prompt_ms"]),
            "cache_n": timings.get("cache_n"), "predicted_n": timings.get("predicted_n"),
            "predicted_ms": timings.get("predicted_ms")}


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def probs_close(p, q, tol):
    """Probabilities of two answers: equal as JSON, or every number within tol when tol > 0."""
    if tol == 0:
        return p == q
    if type(p) is not type(q):
        return isinstance(p, (int, float)) and isinstance(q, (int, float)) and not isinstance(p, bool) and abs(p - q) <= tol
    if isinstance(p, dict):
        return p.keys() == q.keys() and all(probs_close(p[k], q[k], tol) for k in p)
    if isinstance(p, list):
        return len(p) == len(q) and all(probs_close(x, y, tol) for x, y in zip(p, q))
    if isinstance(p, float):
        return abs(p - q) <= tol
    return p == q


def timed_record(base, body, timeout, post_fn):
    """One answer and the request wall clock around it (a different clock from the server's)."""
    t0 = time.monotonic()
    rec = turn_record(post_fn(base, body, timeout))
    rec["wall_s"] = time.monotonic() - t0
    return rec


def paired_arms(base, session, a, post_fn=post):
    """The cached arm in order, then every same prompt from zero: (prompts, cached, reference)."""
    prompts, cached = [], []
    prompt = session["system"]
    for text in session["turns"]:
        prompt = prompt + text
        rec = timed_record(base, request_body(prompt, True, a), a.timeout, post_fn)
        prompts.append(prompt)
        cached.append(rec)
        prompt = prompt + rec["content"]
    reference = [timed_record(base, request_body(p, False, a), a.timeout, post_fn) for p in prompts]
    return prompts, cached, reference


def prefix_ab(base, session, a, post_fn=post, arms=None):
    prompts, cached, reference = arms or paired_arms(base, session, a, post_fn)
    turns = []
    for i, (c, r) in enumerate(zip(cached, reference), start=1):
        tok_diff = first_difference(c["tokens"], r["tokens"])
        probs_ok = probs_close(c["probs"], r["probs"], a.prob_tol)
        turns.append({"turn": i, "exact": tok_diff is None and probs_ok, "first_token_difference": tok_diff, "probs_equal": probs_ok,
                      "prompt_chars": len(prompts[i - 1]), "cached_prompt_n": c["prompt_n"], "reference_prompt_n": r["prompt_n"],
                      "cached_prompt_ms": c["prompt_ms"], "reference_prompt_ms": r["prompt_ms"],
                      "cached_cache_n": c["cache_n"], "output_tokens": len(c["tokens"]),
                      "cached_probs_sha256": c["probs_sha256"], "reference_probs_sha256": r["probs_sha256"]})
    cms = sum(t["cached_prompt_ms"] for t in turns)
    rms = sum(t["reference_prompt_ms"] for t in turns)
    later = turns[1:]
    report = {
        "label": "(C) measured on the server named, if it is the box; nothing here is measured offline",
        "server": base, "n_predict": a.n_predict, "n_probs": a.n_probs, "seed": a.seed, "prob_tol": a.prob_tol,
        "turns": turns, "exact_turns": sum(t["exact"] for t in turns), "all_exact": all(t["exact"] for t in turns),
        "cached_prompt_ms": cms, "reference_prompt_ms": rms, "prompt_speedup": (rms / cms) if cms > 0 else None,
        "later_turn_speedup": (sum(t["reference_prompt_ms"] for t in later) / sum(t["cached_prompt_ms"] for t in later))
        if later and sum(t["cached_prompt_ms"] for t in later) > 0 else None,
        "prompt_tokens_not_prefilled": sum(t["reference_prompt_n"] - t["cached_prompt_n"] for t in turns),
    }
    return report


def print_prefix_ab(rep, out):
    out.write(f"prefix-ab on {rep['server']}: {rep['exact_turns']} of {len(rep['turns'])} turns exact "
              f"(tokens and probabilities, n_probs={rep['n_probs']}, tol={rep['prob_tol']})\n")
    out.write("turn  exact  first_diff  cached_n  ref_n  cached_ms  ref_ms  speedup\n")
    for t in rep["turns"]:
        sp = t["reference_prompt_ms"] / t["cached_prompt_ms"] if t["cached_prompt_ms"] > 0 else float("nan")
        fd = "-" if t["first_token_difference"] is None else str(t["first_token_difference"])
        out.write(f"{t['turn']:4}  {'yes' if t['exact'] else 'NO':5}  {fd:>10}  {t['cached_prompt_n']:8}  {t['reference_prompt_n']:5}"
                  f"  {t['cached_prompt_ms']:9.1f}  {t['reference_prompt_ms']:6.1f}  {sp:7.2f}\n")
    sp = rep["prompt_speedup"]
    out.write(f"prompt time {rep['cached_prompt_ms']:.1f} ms cached against {rep['reference_prompt_ms']:.1f} ms from zero"
              f" ({'n/a' if sp is None else f'{sp:.2f}x'}); {rep['prompt_tokens_not_prefilled']} prompt tokens not prefilled again\n")


# ---------------------------------------------------------------------------------------------
# trace-to-pareto
def read_demand(stream, phase=None, max_steps=None):
    """The D lines of the first max_steps whole steps (a step is one (prompt, verify_block) of
    the chosen phase). Reading stops as soon as a further step starts, so a live stream ends."""
    keep, keys = [], set()
    for line in stream:
        f = line.split()
        if not f or f[0] != "D":
            continue
        if len(f) < 6:
            raise BadInput("a D line has fewer than five fields")
        if phase is not None and f[2] != phase:
            continue
        k = (f[1], f[3])
        if k not in keys:
            if max_steps is not None and len(keys) >= max_steps:
                break
            keys.add(k)
        keep.append(line if line.endswith("\n") else line + "\n")
    if not keys:
        raise BadInput("no D line" + (f" of phase {phase}" if phase else "") + " in the demand trace")
    return "".join(keep), len(keys)


def trace_to_pareto(rp, dtext, phase, recipes, tool=None):
    try:
        ttext = rp.demand_trace(dtext, phase)
    except rp.Refused as r:
        raise BadInput(f"the demand trace is refused: {r}") from None
    rows, parity = [], {"runs": 0, "equal": 0, "lines": 0}
    with tempfile.TemporaryDirectory(prefix="k31-canary-") as tmp:
        for name in recipes:
            ptext = rp.recipe_text(name)
            log, code, pl = rp.replay_text(ptext, ttext)
            if tool:
                got, tcode = rp.run_tool(tool, ptext, ttext, tmp)
                parity["runs"] += 1
                parity["equal"] += int(got == log and tcode == code)
                parity["lines"] += log.count("\n")
            row = {"recipe": name, "exit": code, "ok": code == 0}
            if code == 0:
                s = rp.summary(pl)
                row.update({k: s[k] for k in ("steps", "mean_record_B", "late_record_B", "min_card_free_B", "hit_rate",
                                              "cold_per_layer_block", "mean_step_ms", "slowest_rank_h2d_ms_per_step",
                                              "h2d_B_per_step", "call_ms")})
                row["pin_margin_B"] = s["host"]["pin_margin_B"]
                row["desktop_margin_B"] = s["host"]["desktop_margin_B"]
                for k, v in rp.OUTPUTS_PER_CALL.items():
                    row[f"tok_s_{k}"] = float(v) * 1000.0 / row["call_ms"]
                row["in_band_receipt"] = rp.SPEED_BAND[0] <= row["tok_s_receipt"] <= rp.SPEED_BAND[1]
            else:
                row["refused"] = log.strip().split("\n")[-1]
            rows.append(row)
    ok = [r for r in rows if r["ok"]]
    for r in ok:
        r["pareto"] = not any(o is not r and o["pin_margin_B"] >= r["pin_margin_B"] and o["tok_s_receipt"] >= r["tok_s_receipt"] and
                              (o["pin_margin_B"] > r["pin_margin_B"] or o["tok_s_receipt"] > r["tok_s_receipt"]) for o in ok)
    return ttext, rows, parity


def print_pareto(rows, parity, steps, out, tool):
    out.write(f"trace-to-pareto: {steps} demand steps; prices are (A) #154 arithmetic on this trace\n")
    out.write(f"{'recipe':26} ok  hit   cold/blk  expert_ms  h2d_ms  call_ms  tok/s@3.709  pin_GiB  card_free_MiB  pareto\n")
    for r in rows:
        if r["ok"]:
            out.write(f"{r['recipe']:26} yes {r['hit_rate']:.2f}  {r['cold_per_layer_block']:8.2f}  {r['mean_step_ms']:9.2f}  {r['slowest_rank_h2d_ms_per_step']:6.2f}"
                      f"  {r['call_ms']:7.2f}  {r['tok_s_receipt']:11.2f}  {r['pin_margin_B'] / (1 << 30):7.2f}  {r['min_card_free_B'] / (1 << 20):13.1f}"
                      f"  {'yes' if r['pareto'] else ''}\n")
        else:
            out.write(f"{r['recipe']:26} no  {r['refused']}\n")
    if tool:
        out.write(f"parity: {parity['equal']} of {parity['runs']} replays byte-equal with the fixture ({parity['lines']} lines)\n")


# ---------------------------------------------------------------------------------------------
# stage-ab: paired multi-flag isolation and ablation over separate server launches
#
# Every flag below is read once at server startup, so each arm is its own launch. One build with
# every *_PATCH switch of the chosen flags serves all arms: the stitches are default-off, and an
# arm differs from another only in the runtime switches it sets. `plan` writes the arms, `arm`
# measures one server that is up, `report` joins the arms, judges them and renders the receipt.
STAGE_FLAGS = {
    "152": {"title": "#152 KDA prefix-cache fix", "on": {"K31_KDA_PREFIX_CACHE_FIX": "1", "K31_KDA_PREFIX_CACHE_VERIFY": "1"},
            "build": {"K31_KDA_PREFIX_CACHE_PATCH": "1"}, "launcher": "#152 prefix cache fix=1 verify=1 diag=0"},
    "155": {"title": "#155 hot IQ2 v2", "on": {"K31_STRATA_HOT_IQ2_V2": "1"}, "build": {}, "launcher": "#155 hot IQ2 v2",
            "needs": "K31_STRATA_LIB built with #155"},
    "156": {"title": "#156 KDA 6-proj fused", "on": {"K31_KDA_6PROJ_FUSED": "1"}, "build": {"K31_KDA_6PROJ_FUSED_PATCH": "1"},
            "launcher": "#156 KDA 6-proj fused"},
    "166": {"title": "#166 SiTU fused", "on": {"K31_SITU_FUSED": "1"}, "build": {"K31_SITU_FUSED_PATCH": "1"},
            "launcher": "#166 SiTU fused"},
    "167": {"title": "#167 res_mix fused", "on": {"K31_RES_MIX_FUSED": "1"}, "build": {"K31_RES_MIX_FUSED_PATCH": "1"},
            "launcher": "#167 res_mix fused"},
    "138": {"title": "#138 causal-IV draft governor", "on": {"K31_DSPARK_CAUSAL_IV": "1"}, "build": {}, "launcher": None},
}
# What each flag leaves in the server log when it runs. #156 and #166 print nothing, so for them
# the launcher's consumer check (the "[Opt-ins stage-k6]" line) is the only sign, and the report
# says so instead of claiming a hit count.
NO_EMITTER = {"156", "166"}
RE_OPTINS = re.compile(r"^\[Opt-ins\] (.*)$", re.M)
RE_OPTINS_K6 = re.compile(r"^\[Opt-ins stage-k6\] (.*)$", re.M)
RE_PREFIX_REQ = re.compile(r"\brequest n_prompt=\d+ .*?\bresult=(\S+) reason=(\S+)")
RE_RESMIX_ON = re.compile(r"\[K31-RES-MIX-FUSED\] enabled=1\b")
RE_RESMIX_SUM = re.compile(r"\[K31-RES-MIX-FUSED\] summary passes=(\d+) hits=(\d+) .*?\bfallbacks=(\d+)")
RE_RESMIX_ANY = re.compile(r"\[K31-RES-MIX-FUSED\]")
RE_CIV_ON = re.compile(r"\bK31_DSPARK_CAUSAL_IV=1 enabled\b")
RE_CIV_REFUSED = re.compile(r"\bK31_DSPARK_CAUSAL_IV refused\b")
STAGE_PARAMS = ("n_predict", "n_probs", "seed", "slot", "prob_tol")


LOADED = {}


def load_script(name, mod):
    if mod in LOADED:
        return LOADED[mod]
    spec = importlib.util.spec_from_file_location(mod, HERE / name)
    out = importlib.util.module_from_spec(spec)
    sys.modules[mod] = out   # the dataclasses of #160 look their module up by name
    spec.loader.exec_module(out)
    LOADED[mod] = out
    return out


def parse_flags(text):
    flags = [f.strip().lstrip("#") for f in text.split(",") if f.strip()]
    bad = [f for f in flags if f not in STAGE_FLAGS]
    if bad or not flags or len(set(flags)) != len(flags):
        raise BadInput(f"--flags takes distinct PR numbers from {', '.join(STAGE_FLAGS)}")
    return [f for f in STAGE_FLAGS if f in flags]   # one fixed order whatever was typed


def arm_env(flags, on):
    env = {}
    for f in flags:
        for k, v in STAGE_FLAGS[f]["on"].items():
            env[k] = v if f in on else "0"
    return env


def stage_plan(flags):
    """baseline, each flag alone (isolation), all of them, and all but one (ablation)."""
    sets = [("baseline", ())] + [(f"only-{f}", (f,)) for f in flags]
    if len(flags) > 1:
        sets.append(("all", tuple(flags)))
    if len(flags) > 2:
        sets += [(f"all-minus-{f}", tuple(g for g in flags if g != f)) for f in flags]
    build = {}
    for f in flags:
        build.update(STAGE_FLAGS[f]["build"])
    return {"kind": "k31-stage-ab-plan", "version": 1, "flags": flags, "build_env": build,
            "needs": {f: STAGE_FLAGS[f]["needs"] for f in flags if "needs" in STAGE_FLAGS[f]},
            "arms": [{"name": n, "on": list(s), "env": arm_env(flags, s)} for n, s in sets],
            "label": "(B) the switches each arm sets; nothing here is measured"}


def read_plan(path):
    try:
        plan = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise BadInput(f"cannot read the plan: {exc}") from None
    if not isinstance(plan, dict) or plan.get("kind") != "k31-stage-ab-plan":
        raise BadInput("the plan is not a stage-ab plan")
    flags = plan.get("flags")
    if not isinstance(flags, list) or parse_flags(",".join(map(str, flags))) != flags or stage_plan(flags) != plan:
        raise BadInput("the plan was edited: write it again with stage-ab plan")
    return plan


def log_evidence(text, auditor):
    """Counters and markers one arm's server log carries, read with the auditor's own parser where
    it has one (#155 counters, #152 verify-mismatch, host RAM floor breaches)."""
    srv = auditor.parse_server_log(text)
    names = set()
    for m in RE_OPTINS.finditer(text):
        names.update(n.strip() for n in m.group(1).split(";"))
    for m in RE_OPTINS_K6.finditer(text):
        names.update(n.strip() for n in m.group(1).split(";"))
    results = {}
    for m in RE_PREFIX_REQ.finditer(text):
        results[m.group(1)] = results.get(m.group(1), 0) + 1
    resmix = [tuple(int(x) for x in m.groups()) for m in RE_RESMIX_SUM.finditer(text)]
    return {
        "launcher_optins": sorted(names),
        "v2_lines": srv["has_v2_lines"], "v2_hits": srv["v2_hits"], "v2_fallbacks": srv["v2_fallbacks"],
        "v2_error_mask": srv["v2_error_mask"], "verify_mismatch": srv["verify_mismatch_count"],
        "ram_floor_breaches": srv["ram_floor_breach_count"],
        "prefix_requests": results,
        "resmix_lines": len(RE_RESMIX_ANY.findall(text)), "resmix_enabled": bool(RE_RESMIX_ON.search(text)),
        "resmix_passes": sum(r[0] for r in resmix), "resmix_hits": sum(r[1] for r in resmix),
        "resmix_fallbacks": sum(r[2] for r in resmix), "resmix_summaries": len(resmix),
        "causal_iv_enabled": bool(RE_CIV_ON.search(text)), "causal_iv_refused": bool(RE_CIV_REFUSED.search(text)),
    }


def log_budget(text, budget, policy):
    """#159's 7-stage ms per committed token and #160's acceptance, when the log has their lines."""
    spec = budget.parse_spec_prof_log(text)
    if not spec.get("spec_prof") and not spec.get("stage_trace"):
        out = {"budget": None, "why": "no [K31-Spec-Prof] or [STRATA-FABLE-TARGET] lines (start the server with LLAMA_SPEC_PROF=1)"}
    else:
        b = budget.synthesize_step_budget(spec_data=spec)["budget"]
        out = {"budget": {k: b[k] for k in ("ms_per_committed_tok", "tok_per_s", "committed_per_step", "ms_per_step",
                                            "dominant_stage") if k in b},
               "stage_ms_per_committed_tok": dict(zip(budget.STAGES, b.get("stage_ms_per_committed_tok", [])))}
    summary = policy.parse_trace_text(text)
    fitted = summary.fitted_cost_curve()
    out["draft"] = {"steps": len(summary.steps), "spec_prof_windows": len(summary.spec_prof_windows),
                    "regime_mean_accepted": {r: s["mean_accepted_max"] for r, s in summary.regime_acceptance_stats().items()},
                    "fitted_curve": fitted.to_dict() if fitted is not None else None}
    return out


def clocks(records):
    """Server decode clock and request wall clock of one arm's answers, never mixed."""
    ms = [r["predicted_ms"] for r in records]
    if any(not isinstance(x, (int, float)) or isinstance(x, bool) for x in ms) or \
            any(not isinstance(r["predicted_n"], int) or isinstance(r["predicted_n"], bool) for r in records):
        raise ServerError("the answer's timings lack predicted_n or predicted_ms")
    n = sum(r["predicted_n"] for r in records)
    dec_s = sum(ms) / 1000.0
    return {"committed_output_tokens": n, "native_decode_seconds": dec_s,
            "request_wall_seconds": sum(r["wall_s"] for r in records),
            "ms_per_committed_tok": (1000.0 * dec_s / n) if n else None,
            "committed_decode_tok_s": (n / dec_s) if dec_s > 0 else None}


def stage_arm(plan, name, base, session, a, post_fn=post, log_text=None, physical=None, aer=None):
    arm = next((x for x in plan["arms"] if x["name"] == name), None)
    if arm is None:
        raise BadInput(f"the plan has no arm {name}; it has {', '.join(x['name'] for x in plan['arms'])}")
    prompts, cached, reference = paired_arms(base, session, a, post_fn)
    pab = prefix_ab(base, session, a, post_fn, arms=(prompts, cached, reference))
    out = {"kind": "k31-stage-ab-arm", "version": 1, "arm": name, "on": arm["on"], "env": arm["env"],
           "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
           "session_sha256": hashlib.sha256(json.dumps(session, sort_keys=True).encode()).hexdigest(),
           "params": {k: getattr(a, k) for k in STAGE_PARAMS}, "server": base,
           "exact_turns": pab["exact_turns"], "turns": len(pab["turns"]), "all_exact": pab["all_exact"],
           "prompt_speedup": pab["prompt_speedup"], "later_turn_speedup": pab["later_turn_speedup"],
           "reference_tokens": [r["tokens"] for r in reference], "reference_probs": [r["probs"] for r in reference],
           "cached_clocks": clocks(cached), "reference_clocks": clocks(reference),
           "evidence": None, "log": None, "audit": None,
           "label": "(C) measured on the server named, if it is the box; nothing here is measured offline"}
    out["first_differences"] = [t["first_token_difference"] for t in pab["turns"]]
    auditor = load_script("kimi-objective-auditor.py", "kimi_objective_auditor")
    if log_text is not None:
        out["evidence"] = log_evidence(log_text, auditor)
        out["log"] = log_budget(log_text, load_script("kimi-step-budget-analyzer.py", "kimi_step_budget_analyzer"),
                                load_script("kimi-draft-policy-replay.py", "kimi_draft_policy_replay"))
    if physical is not None:
        c = out["cached_clocks"]
        canary = {"clocks": {k: c[k] for k in ("committed_output_tokens", "native_decode_seconds", "request_wall_seconds")},
                  "exactness": {"passed": pab["exact_turns"], "total": len(pab["turns"])}, "physical": physical}
        if pab["prompt_speedup"] is not None:
            canary["clocks"]["prompt_speedup"] = pab["prompt_speedup"]
        v = auditor.audit_canary_data(canary, server_log_text=log_text, aer_data=aer, expected_exact_total=len(pab["turns"]),
                                      require_v2_hits="155" in arm["on"])
        out["audit"] = {"passed": v["passed"], "failing_gates": sorted({f["gate"] for f in v["failing_gates"]})}
    return out


def read_arm(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise BadInput(f"cannot read the arm {path}: {exc}") from None
    if not isinstance(data, dict) or data.get("kind") != "k31-stage-ab-arm":
        raise BadInput(f"{path} is not a stage-ab arm")
    return data


def flag_evidence(flag, on, ev):
    """One flag in one arm: ('ok' | 'unobservable' | a failure text)."""
    title = STAGE_FLAGS[flag]["launcher"]
    if title is not None and (title in ev["launcher_optins"]) != on:
        return f"the launcher {'did not report' if on else 'reported'} {title}"
    if flag == "152":
        hits = sum(n for r, n in ev["prefix_requests"].items() if r.startswith("hit"))
        if on and (not hits or ev["verify_mismatch"]):
            return f"#152 on: {hits} prefix-cache hits, {ev['verify_mismatch']} verify mismatches"
        if not on and ev["prefix_requests"]:
            return "#152 off but the server logged prefix-cache decisions"
    elif flag == "155":
        if on and (not ev["v2_hits"] or ev["v2_error_mask"]):
            return f"#155 on: v2_hits={ev['v2_hits']} v2_error_mask=0x{(ev['v2_error_mask'] or 0):x}"
        if not on and ev["v2_lines"]:
            return "#155 off but the server logged hot v2 counters"
    elif flag == "167":
        if on and not (ev["resmix_enabled"] and ev["resmix_summaries"] and ev["resmix_hits"]):
            return f"#167 on: enabled line {'seen' if ev['resmix_enabled'] else 'missing'}, {ev['resmix_hits']} hits"
        if not on and ev["resmix_lines"]:
            return "#167 off but the server logged res_mix lines"
    elif flag == "138":
        if ev["causal_iv_refused"] or ev["causal_iv_enabled"] != on:
            return f"#138 {'on' if on else 'off'} but the governor {'refused its switches' if ev['causal_iv_refused'] else ('did not start' if on else 'started')}"
    elif flag in NO_EMITTER:
        return "unobservable" if on else "ok"
    return "ok"


def stage_report(plan, arms, prob_tol=0.0, need_audit=True):
    fails = []
    by = {}
    for x in arms:
        if x["arm"] in by:
            raise BadInput(f"arm {x['arm']} is given twice")
        by[x["arm"]] = x
    want = [x["name"] for x in plan["arms"]]
    missing = [n for n in want if n not in by]
    extra = sorted(set(by) - set(want))
    if missing:
        fails.append(f"arms not run: {', '.join(missing)}")
    if extra:
        fails.append(f"arms not in the plan: {', '.join(extra)}")
    psha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    ran = [by[n] for n in want if n in by]
    for x in ran:
        spec = next(a for a in plan["arms"] if a["name"] == x["arm"])
        if x["plan_sha256"] != psha or x["env"] != spec["env"] or x["on"] != spec["on"]:
            fails.append(f"{x['arm']}: measured under another plan")
    for key in ("session_sha256", "params"):
        if len({json.dumps(x[key], sort_keys=True) for x in ran}) > 1:
            fails.append(f"the arms differ in {key.replace('_sha256', '')}: they are not paired")
    base = by.get("baseline")
    rows = []
    for x in ran:
        row = {"arm": x["arm"], "on": x["on"], "exact": f"{x['exact_turns']}/{x['turns']}", "prompt_speedup": x["prompt_speedup"],
               "ms_per_committed_tok": x["reference_clocks"]["ms_per_committed_tok"],
               "committed_decode_tok_s": x["reference_clocks"]["committed_decode_tok_s"],
               "cached_ms_per_committed_tok": x["cached_clocks"]["ms_per_committed_tok"], "flags": {}}
        if not x["all_exact"]:
            fails.append(f"{x['arm']}: cached and from-zero answers differ ({row['exact']} turns exact)")
        if base is not None and x is not base:
            same = len(x["reference_tokens"]) == len(base["reference_tokens"])
            for i, (p, q) in enumerate(zip(x["reference_tokens"], base["reference_tokens"]), start=1):
                d = first_difference(p, q)
                if d is not None:
                    fails.append(f"{x['arm']}: turn {i} tokens differ from baseline at {d}")
                    same = False
                elif not probs_close(x["reference_probs"][i - 1], base["reference_probs"][i - 1], prob_tol):
                    fails.append(f"{x['arm']}: turn {i} probabilities differ from baseline (tol {prob_tol})")
                    same = False
            row["equal_to_baseline"] = same
        ev = x.get("evidence")
        if ev is None:
            fails.append(f"{x['arm']}: no server log, so no flag can be shown to have run or stayed off")
        else:
            if ev["ram_floor_breaches"]:
                fails.append(f"{x['arm']}: {ev['ram_floor_breaches']} host RAM floor breaches in the log")
            for f in plan["flags"]:
                verdict = flag_evidence(f, f in x["on"], ev)
                row["flags"][f] = verdict
                if verdict not in ("ok", "unobservable"):
                    fails.append(f"{x['arm']}: {verdict}")
            row["v2"] = None if ev["v2_hits"] is None else {"hits": ev["v2_hits"], "fallbacks": ev["v2_fallbacks"], "error_mask": ev["v2_error_mask"]}
            row["resmix"] = {"hits": ev["resmix_hits"], "fallbacks": ev["resmix_fallbacks"], "passes": ev["resmix_passes"]} if ev["resmix_summaries"] else None
            row["prefix_requests"] = ev["prefix_requests"] or None
            row["verify_mismatch"] = ev["verify_mismatch"]
        lg = x.get("log") or {}
        row["budget_159"] = lg.get("budget")
        row["stage_ms_per_committed_tok"] = lg.get("stage_ms_per_committed_tok")
        if x.get("audit") is None:
            if need_audit:
                fails.append(f"{x['arm']}: physical floors not audited (give arm --physical, or report --no-physical)")
        elif not x["audit"]["passed"]:
            fails.append(f"{x['arm']}: objective auditor failed {', '.join(x['audit']['failing_gates'])}")
        row["audit"] = None if x.get("audit") is None else ("PASS" if x["audit"]["passed"] else "FAIL")
        rows.append(row)
    ms = {r["arm"]: r["ms_per_committed_tok"] for r in rows}

    def delta(a, b):
        return None if ms.get(a) is None or ms.get(b) is None else ms[a] - ms[b]
    effects = {f: {"isolation_ms_per_tok": delta(f"only-{f}", "baseline"),
                   "ablation_ms_per_tok": delta("all", f"all-minus-{f}") if len(plan["flags"]) > 2 else None}
               for f in plan["flags"]}
    return {"kind": "k31-stage-ab-report", "passed": not fails, "verdict": "PASS" if not fails else "FAIL", "failures": fails,
            "flags": plan["flags"], "rows": rows, "effects": effects, "prob_tol": prob_tol, "physical_audited": need_audit,
            "label": "(C) only if every arm ran on the box; ms per committed token is the server's own decode clock"}


def fmt(v, spec="{:.2f}"):
    return "n/a" if v is None else spec.format(v)


def render_stage_receipt(rep, revision, auditor):
    lines = [f"## (C) Stage-K6 stage-ab {'+'.join('#' + f for f in rep['flags'])}", "",
             f"Verdict: **{rep['verdict']}**" + (f"; revision `{revision}`" if revision else ""), "",
             "| arm | on | cached = from zero | = baseline | ms/committed tok | tok/s | prompt speed-up | evidence | floors |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        ev = ", ".join(f"#{f} {v}" for f, v in r["flags"].items() if f in r["on"]) or "-"
        lines.append(f"| {r['arm']} | {' '.join('#' + f for f in r['on']) or '-'} | {r['exact']} | "
                     f"{'-' if 'equal_to_baseline' not in r else ('yes' if r['equal_to_baseline'] else 'NO')} | "
                     f"{fmt(r['ms_per_committed_tok'])} | {fmt(r['committed_decode_tok_s'])} | {fmt(r['prompt_speedup'], '{:.2f}x')} | "
                     f"{ev} | {r['audit'] or 'not audited'} |")
    lines += ["", "| flag | alone vs baseline (ms/tok) | in the stack: all vs all-minus (ms/tok) |", "|---|---|---|"]
    for f, e in rep["effects"].items():
        lines.append(f"| #{f} | {fmt(e['isolation_ms_per_tok'], '{:+.3f}')} | {fmt(e['ablation_ms_per_tok'], '{:+.3f}')} |")
    lines.append("")
    if rep["failures"]:
        lines += ["Failures:", ""] + [f"- {f}" for f in rep["failures"]] + [""]
    lines.append("#156 and #166 print no counters: for them the launcher's consumer check is the only sign they ran"
                 if any(f in NO_EMITTER for f in rep["flags"]) else "Every flag here prints its own counters.")
    if not rep["physical_audited"]:
        lines.append("Physical floors were not audited for this receipt.")
    text = "\n".join(lines) + "\n"
    return auditor.sanitize_public_text(text, mode="reject")[0]


def stage_main(args, stdout, post_fn):
    if args.action == "plan":
        plan = stage_plan(parse_flags(args.flags))
        text = json.dumps(plan, indent=1, sort_keys=True) + "\n"
        if args.out:
            Path(args.out).write_text(text)
        stdout.write(text if args.json or not args.out else
                     f"stage-ab plan: {len(plan['arms'])} arms over {', '.join('#' + f for f in plan['flags'])}; build once with "
                     f"{' '.join(f'{k}=1' for k in sorted(plan['build_env'])) or 'no extra build switch'}\n")
        return 0
    plan = read_plan(args.plan)
    if args.action == "arm":
        if not 1 <= args.n_predict <= MAX_N_PREDICT or not 0 <= args.n_probs <= MAX_N_PROBS:
            raise BadInput(f"--n-predict takes 1 to {MAX_N_PREDICT} and --n-probs 0 to {MAX_N_PROBS}")
        if not 0 <= args.prob_tol < 1 or args.timeout <= 0 or (args.slot is not None and args.slot < 0) or args.seed < 0:
            raise BadInput("--prob-tol must be in [0, 1), --timeout positive, --slot and --seed not negative")
        base = local_url(args.url)
        session = builtin_session(args.builtin) if args.builtin is not None else read_session(args.session)
        texts = {}
        for key in ("server_log", "physical", "aer"):
            path = getattr(args, key)
            if path:
                try:
                    texts[key] = Path(path).read_text(errors="replace")
                except OSError as exc:
                    raise BadInput(f"cannot read --{key.replace('_', '-')}: {exc}") from None
        try:
            phys = json.loads(texts["physical"]) if "physical" in texts else None
            aer = json.loads(texts["aer"]) if "aer" in texts else None
        except ValueError as exc:
            raise BadInput(f"--physical and --aer must be JSON: {exc}") from None
        try:
            arm = stage_arm(plan, args.arm, base, session, args, post_fn, texts.get("server_log"), phys, aer)
        except ServerError as exc:
            print(f"server: {exc}", file=sys.stderr)
            return 3
        Path(args.out).write_text(json.dumps(arm, indent=1, sort_keys=True) + "\n")
        stdout.write(f"stage-ab arm {arm['arm']}: {arm['exact_turns']} of {arm['turns']} turns exact, "
                     f"{fmt(arm['reference_clocks']['ms_per_committed_tok'])} ms per committed token\n")
        return 0 if arm["all_exact"] else 1
    if not 0 <= args.prob_tol < 1:
        raise BadInput("--prob-tol must be in [0, 1)")
    rep = stage_report(plan, [read_arm(p) for p in args.arms], args.prob_tol, not args.no_physical)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    if args.receipt:
        try:
            Path(args.receipt).write_text(render_stage_receipt(rep, args.revision, load_script("kimi-objective-auditor.py", "kimi_objective_auditor")))
        except ValueError as exc:
            print(f"refused: the receipt is not public-safe: {exc}", file=sys.stderr)
            return 2
    if args.json:
        stdout.write(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    else:
        stdout.write(f"stage-ab report: {rep['verdict']} over {len(rep['rows'])} arms\n")
        for r in rep["rows"]:
            stdout.write(f"  {r['arm']:16} exact {r['exact']:>5}  {fmt(r['ms_per_committed_tok']):>8} ms/tok  "
                         f"baseline-equal {r.get('equal_to_baseline', '-')}\n")
        for f in rep["failures"]:
            stdout.write(f"  FAIL {f}\n")
    return 0 if rep["passed"] else 1


# ---------------------------------------------------------------------------------------------
def main(argv=None, stdin=None, stdout=None, post_fn=post):
    stdin = stdin if stdin is not None else sys.stdin
    stdout = stdout if stdout is not None else sys.stdout
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prefix-ab")
    a.add_argument("--url", required=True)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--session")
    g.add_argument("--builtin", type=int)
    a.add_argument("--n-predict", type=int, default=64)
    a.add_argument("--n-probs", type=int, default=8)
    a.add_argument("--seed", type=int, default=20261216)
    a.add_argument("--slot", type=int)
    a.add_argument("--timeout", type=float, default=3600.0)
    a.add_argument("--prob-tol", type=float, default=0.0)
    a.add_argument("--json", action="store_true")
    a.add_argument("--out")
    a = sub.add_parser("trace-to-pareto")
    a.add_argument("tsv", help="a demand trace file, or - for stdin")
    a.add_argument("--phase")
    a.add_argument("--max-steps", type=int)
    a.add_argument("--recipe", action="append")
    a.add_argument("--tool")
    a.add_argument("--emit-trace")
    a.add_argument("--json", action="store_true")
    s = sub.add_parser("stage-ab").add_subparsers(dest="action", required=True)
    a = s.add_parser("plan")
    a.add_argument("--flags", default=",".join(STAGE_FLAGS))
    a.add_argument("--out")
    a.add_argument("--json", action="store_true")
    a = s.add_parser("arm")
    a.add_argument("--plan", required=True)
    a.add_argument("--arm", required=True)
    a.add_argument("--url", required=True)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--session")
    g.add_argument("--builtin", type=int)
    a.add_argument("--n-predict", type=int, default=64)
    a.add_argument("--n-probs", type=int, default=8)
    a.add_argument("--seed", type=int, default=20261216)
    a.add_argument("--slot", type=int)
    a.add_argument("--timeout", type=float, default=3600.0)
    a.add_argument("--prob-tol", type=float, default=0.0)
    a.add_argument("--server-log")
    a.add_argument("--physical")
    a.add_argument("--aer")
    a.add_argument("--out", required=True)
    a = s.add_parser("report")
    a.add_argument("--plan", required=True)
    a.add_argument("arms", nargs="+")
    a.add_argument("--prob-tol", type=float, default=0.0)
    a.add_argument("--no-physical", action="store_true")
    a.add_argument("--receipt")
    a.add_argument("--revision")
    a.add_argument("--out")
    a.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "stage-ab":
            return stage_main(args, stdout, post_fn)
        if args.cmd == "prefix-ab":
            if not 1 <= args.n_predict <= MAX_N_PREDICT or not 0 <= args.n_probs <= MAX_N_PROBS:
                raise BadInput(f"--n-predict takes 1 to {MAX_N_PREDICT} and --n-probs 0 to {MAX_N_PROBS}")
            if not 0 <= args.prob_tol < 1 or args.timeout <= 0 or (args.slot is not None and args.slot < 0) or args.seed < 0:
                raise BadInput("--prob-tol must be in [0, 1), --timeout positive, --slot and --seed not negative")
            base = local_url(args.url)
            session = builtin_session(args.builtin) if args.builtin is not None else read_session(args.session)
            try:
                rep = prefix_ab(base, session, args, post_fn)
            except ServerError as exc:
                print(f"server: {exc}", file=sys.stderr)
                return 3
            if args.out:
                Path(args.out).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
            if args.json:
                stdout.write(json.dumps(rep, indent=1, sort_keys=True) + "\n")
            else:
                print_prefix_ab(rep, stdout)
            return 0 if rep["all_exact"] else 1
        rp = load_replay()
        recipes = args.recipe or list(rp.RECIPES)
        unknown = [r for r in recipes if r not in rp.RECIPES]
        if unknown:
            raise BadInput(f"unknown recipe {unknown[0]}; choose from {', '.join(sorted(rp.RECIPES))}")
        if args.max_steps is not None and args.max_steps < 1:
            raise BadInput("--max-steps must be at least 1")
        if args.tool and not os.access(args.tool, os.X_OK):
            raise BadInput("--tool must be the compiled tests/hetero-runtime-fixture")
        if args.tsv == "-":
            dtext, steps = read_demand(stdin, args.phase, args.max_steps)
        else:
            try:
                with open(args.tsv) as f:
                    dtext, steps = read_demand(f, args.phase, args.max_steps)
            except OSError as exc:
                raise BadInput(f"cannot read the demand trace: {exc}") from None
        ttext, rows, parity = trace_to_pareto(rp, dtext, args.phase, recipes, args.tool)
        if args.emit_trace:
            Path(args.emit_trace).write_text(ttext)
        if args.json:
            stdout.write(json.dumps({"steps": steps, "rows": rows, "parity": parity,
                                     "label": "(A) #154 prices on the given trace; the trace is (C) only if it came from the box"},
                                    indent=1, sort_keys=True) + "\n")
        else:
            print_pareto(rows, parity, steps, stdout, args.tool)
        return 1 if args.tool and parity["equal"] != parity["runs"] else 0
    except BadInput as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
