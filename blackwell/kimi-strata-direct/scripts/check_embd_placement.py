#!/usr/bin/env python3
"""Report where a llama-server boot log put token_embd.weight and the output layer (lm_head).

    check_embd_placement.py server.log
    check_embd_placement.py server.log --tensor-split 12,12,13,63 --json

The script only reads the log. It never opens a GGUF file and never touches a GPU.

Evidence, strongest first:

1. A debug line `tensor token_embd.weight (... MiB Q6_K) buffer type overridden to X`. The loader
   prints it at debug verbosity when an -ot pattern matches the tensor. Launching with
   -ot "token_embd\\.weight=CPU" therefore proves the placement in the log at no cost, because
   llama.cpp already keeps the input layer on the CPU.
2. A host buffer (CPU, CPU_Mapped, CPU_REPACK, CUDA_Host) whose size equals n_vocab x n_embd at
   one quant type, to within 0.01 MiB. n_vocab and n_embd come from the log's print_info lines.
3. Nothing else. The verdict is then `unknown` and the exit status is 2.

The output layer is reported as on the GPU when the log says "offloading output layer to GPU".
With --tensor-split the script also names the card, with the same rule llama.cpp uses for
-sm layer: the output layer is layer n_layer of n_layer + 1 offloaded layers.

A routed-expert hot slot holds gate, up and down of one expert. The default slot size is
8,515,584 B (8.1211 MiB), one IQ2_XXS expert of the 616-expert Kimi layout. Change it with
--slot-bytes. Freed slots are floor(tensor bytes / slot bytes), and they count only when the
tensor is on a GPU now.

Exit status: 0 when the token_embd.weight placement was found, 2 when it is unknown or the log
has no model load.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

MIB = 1024 * 1024
DEFAULT_SLOT_BYTES = 8_515_584
MATCH_TOLERANCE_MIB = 0.01

# bytes per block and elements per block of the ggml types a large embedding table uses
TYPE_BLOCK = {
    "F32": (4, 1), "F16": (2, 1), "BF16": (2, 1),
    "Q8_0": (34, 32), "Q6_K": (210, 256), "Q5_K": (176, 256), "Q5_0": (22, 32), "Q5_1": (24, 32),
    "Q4_K": (144, 256), "Q4_0": (18, 32), "Q4_1": (20, 32), "Q3_K": (110, 256), "Q2_K": (84, 256),
    "IQ4_XS": (136, 256), "IQ4_NL": (18, 32), "IQ3_S": (110, 256), "IQ3_XXS": (98, 256),
    "IQ2_S": (82, 256), "IQ2_XS": (74, 256), "IQ2_XXS": (66, 256), "MXFP4": (17, 32),
}

HOST_BUFFERS = ("CPU", "CPU_Mapped", "CPU_REPACK", "CUDA_Host")

RE_INFO = re.compile(r"print_info: (n_vocab|n_embd|n_layer_all|n_layer|n_expert) +=\s*(\d+)\s*$")
RE_BUFFER = re.compile(r"load_tensors:\s+(\S+) model buffer size =\s*([\d.]+) MiB")
RE_OVERRIDE = re.compile(r"tensor (\S+) \((\d+) MiB (\S+)\) buffer type overridden to (\S+)")
RE_OFFLOADED = re.compile(r"load_tensors: offloaded (\d+)/(\d+) layers to GPU")
RE_DEVICE = re.compile(r"using device (\S+) \(")
RE_START = re.compile(r"load_tensors: loading model tensors")
RE_END = re.compile(r"llama_context: constructing llama_context|common_speculative_init_result: loading draft")


def bytes_for(n_vocab: int, n_embd: int, qtype: str) -> int:
    size, per = TYPE_BLOCK[qtype]
    return n_vocab * n_embd // per * size


def parse_log(lines) -> dict:
    """Collect the target model's facts. Lines after its first llama_context belong to drafts."""
    info: dict = {"buffers": [], "overrides": {}, "devices": [], "output_offloaded": False,
                  "offloaded": None, "loaded": False}
    in_load = False
    for line in lines:
        line = line.rstrip("\n")
        if RE_END.search(line) and info["loaded"]:
            break
        m = RE_INFO.search(line)
        if m and m.group(1) not in info:
            info[m.group(1)] = int(m.group(2))
            continue
        m = RE_DEVICE.search(line)
        if m and m.group(1) not in info["devices"]:
            info["devices"].append(m.group(1))
            continue
        if RE_START.search(line):
            in_load = info["loaded"] = True
            continue
        if not in_load:
            continue
        m = RE_OVERRIDE.search(line)
        if m:
            info["overrides"][m.group(1)] = {"mib": int(m.group(2)), "type": m.group(3), "buffer": m.group(4)}
            continue
        if "offloading output layer to GPU" in line:
            info["output_offloaded"] = True
            continue
        m = RE_OFFLOADED.search(line)
        if m:
            info["offloaded"] = (int(m.group(1)), int(m.group(2)))
            continue
        m = RE_BUFFER.search(line)
        if m:
            info["buffers"].append((m.group(1), float(m.group(2))))
    info.setdefault("n_layer_all", info.get("n_layer"))
    return info


def output_device(n_layer_all: int, offloaded: int, split: list[float], devices: list[str]) -> str | None:
    """llama.cpp's -sm layer rule for layer index n_layer_all (the output layer)."""
    if not split or sum(split) <= 0 or offloaded <= 0:
        return None
    i_gpu_start = max(n_layer_all + 1 - offloaded, 0)
    act = min(offloaded, n_layer_all + 1)
    il = n_layer_all
    if il < i_gpu_start or il - i_gpu_start >= act:
        return "CPU"
    total, cumulative = sum(split), []
    running = 0.0
    for s in split:
        running += s
        cumulative.append(running / total)
    frac = (il - i_gpu_start) / act
    idx = next((i for i, c in enumerate(cumulative) if c > frac), len(cumulative) - 1)
    return devices[idx] if idx < len(devices) else f"device {idx}"


def is_host(buffer: str) -> bool:
    return buffer in HOST_BUFFERS or buffer.startswith("CPU")


def analyse(info: dict, slot_bytes: int = DEFAULT_SLOT_BYTES, split: list[float] | None = None,
            embd_type: str | None = None) -> dict:
    n_vocab, n_embd = info.get("n_vocab"), info.get("n_embd")
    report: dict = {"n_vocab": n_vocab, "n_embd": n_embd, "slot_bytes": slot_bytes,
                    "token_embd": {"placement": "unknown", "evidence": None, "type": None, "bytes": None},
                    "output": {"placement": "unknown", "device": None},
                    "slots_freed_by_moving_token_embd_to_cpu": 0}
    if not info["loaded"]:
        report["token_embd"]["evidence"] = "no model load in the log"
        return report

    emb = report["token_embd"]
    override = info["overrides"].get("token_embd.weight")
    if override:
        emb["placement"] = "cpu" if is_host(override["buffer"]) else "gpu"
        emb["device"] = override["buffer"]
        emb["type"] = override["type"]
        emb["evidence"] = f"override debug line: buffer type {override['buffer']}"
        if n_vocab and n_embd and override["type"].upper() in TYPE_BLOCK:
            emb["bytes"] = bytes_for(n_vocab, n_embd, override["type"].upper())
    elif n_vocab and n_embd:
        types = [embd_type.upper()] if embd_type else list(TYPE_BLOCK)
        for qtype in types:
            want = bytes_for(n_vocab, n_embd, qtype) / MIB
            hit = next((b for b in info["buffers"] if is_host(b[0]) and abs(b[1] - want) <= MATCH_TOLERANCE_MIB), None)
            if hit:
                evidence = f"{hit[0]} buffer of {hit[1]:.2f} MiB = {n_vocab} x {n_embd} at {qtype}"
                if not info["output_offloaded"]:
                    evidence += "; output layer was not offloaded, so this buffer may hold output.weight instead"
                emb.update(placement="cpu", device=hit[0], type=qtype, bytes=bytes_for(n_vocab, n_embd, qtype),
                           evidence=evidence)
                break
        else:
            emb["evidence"] = ("no host buffer matches n_vocab x n_embd; relaunch with "
                               "-ot \"token_embd\\.weight=CPU\" at debug verbosity to get a per-tensor line")
            if embd_type:
                emb["type"] = embd_type.upper()
                emb["bytes"] = bytes_for(n_vocab, n_embd, embd_type.upper())

    if emb["placement"] == "gpu" and emb["bytes"]:
        report["slots_freed_by_moving_token_embd_to_cpu"] = emb["bytes"] // slot_bytes

    out = report["output"]
    out_override = info["overrides"].get("output.weight")
    if out_override:
        out["placement"] = "cpu" if is_host(out_override["buffer"]) else "gpu"
        out["device"] = out_override["buffer"]
    elif info["output_offloaded"]:
        out["placement"] = "gpu"
        if split and info["offloaded"] and info.get("n_layer_all"):
            out["device"] = output_device(info["n_layer_all"], info["offloaded"][0], split, info["devices"])
    elif info["offloaded"]:
        out["placement"] = "cpu"
    if out["placement"] == "gpu" and emb["bytes"]:
        # tied-size head: same shape as token_embd; the type can differ, so this is an estimate
        out["slots_if_moved_to_cpu_same_type"] = emb["bytes"] // slot_bytes
    return report


def render(report: dict) -> str:
    emb, out = report["token_embd"], report["output"]
    lines = [f"model: n_vocab={report['n_vocab']} n_embd={report['n_embd']}"]
    size = f", {emb['bytes'] / MIB:.2f} MiB" if emb.get("bytes") else ""
    kind = f" {emb['type']}" if emb.get("type") else ""
    lines.append(f"token_embd.weight: {emb['placement'].upper()}{kind}{size} ({emb['evidence']})")
    slots = report["slots_freed_by_moving_token_embd_to_cpu"]
    if emb["placement"] == "cpu":
        lines.append("  already on CPU: moving it frees 0 hot expert slots")
    elif emb["placement"] == "gpu":
        lines.append(f"  moving it to CPU frees {slots} hot expert slots of {report['slot_bytes'] / MIB:.4f} MiB")
    where = f" on {out['device']}" if out.get("device") else ""
    lines.append(f"output layer (lm_head): {out['placement'].upper()}{where}")
    if "slots_if_moved_to_cpu_same_type" in out:
        lines.append(f"  if it had token_embd's type, moving it would free {out['slots_if_moved_to_cpu_same_type']} "
                     "slots and put a full-vocab matmul on the CPU for every target call")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("log", help="llama-server boot log")
    ap.add_argument("--slot-bytes", type=int, default=DEFAULT_SLOT_BYTES, help="bytes of one hot expert slot")
    ap.add_argument("--tensor-split", help="the -ts value, to name the output layer's card")
    ap.add_argument("--embd-type", choices=sorted(TYPE_BLOCK), type=str.upper,
                    help="match only this quant type for token_embd.weight")
    ap.add_argument("--json", action="store_true", help="print JSON")
    args = ap.parse_args(argv)
    if args.slot_bytes <= 0:
        ap.error("--slot-bytes must be positive")
    split = [float(x) for x in args.tensor_split.split(",")] if args.tensor_split else None
    with open(args.log, encoding="utf-8", errors="replace") as fh:
        info = parse_log(fh)
    report = analyse(info, args.slot_bytes, split, args.embd_type)
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render(report))
    return 0 if report["token_embd"]["placement"] in ("cpu", "gpu") else 2


if __name__ == "__main__":
    sys.exit(main())
