#!/usr/bin/env python3
"""Find launchers that put work on GPUs without pinning CUDA_DEVICE_ORDER=PCI_BUS_ID. CPU only: it reads text.

CUDA numbers devices FASTEST_FIRST unless CUDA_DEVICE_ORDER=PCI_BUS_ID. On a mixed rig (an RTX PRO 5000
next to RTX 3090s) the faster card becomes CUDA0, so a numeric CUDA_VISIBLE_DEVICES no longer means the
nvidia-smi index, and every per-rank setting (reserves, tensor split, projector, draft rank) lands on the
wrong card. See kimi-pro5000-preflight.md.

  kimi-device-order-audit.py                 audit the repository; fail if a launcher under
                                             kimi-strata-direct/scripts/ is not pinned
  kimi-device-order-audit.py --require ''    fail on any unpinned launcher in the repository
  kimi-device-order-audit.py --json          the same, as JSON

A file is a GPU launcher when it gives CUDA_VISIBLE_DEVICES a value that is not empty, requires it to be
set (${CUDA_VISIBLE_DEVICES:?...}), or starts a transient unit with systemd-run. A file whose only uses
make CUDA_VISIBLE_DEVICES empty is CPU only. ergo-llama/ is not audited. Test files and this tool are skipped.
Comment lines are ignored. The rules are textual; the unit test fixes what each one matches.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
SKIP_TOP = ("ergo-llama/",)
SUFFIXES = (".sh", ".bash", ".py")
DEFAULT_REQUIRE = ("kimi-strata-direct/scripts/",)
SELF = "kimi-strata-direct/scripts/kimi-device-order-audit.py"   # its own patterns would match its rules

# After the name: '=' in a shell assignment, or a closing quote (and ']') then ':', ',' or '=' in Python.
ASSIGN = r"""(=(?!=)|["']\]?\s*(?:[:,]|=(?!=)))"""
ORDER = re.compile(r"CUDA_DEVICE_ORDER" + ASSIGN + r"""\s*\\?["']?([A-Z_]+)""")
VISIBLE = re.compile(r"CUDA_VISIBLE_DEVICES" + ASSIGN + r"(.*)")
REQUIRED = re.compile(r"""\$\{CUDA_VISIBLE_DEVICES:\?""")
READ_CALL = re.compile(r"""(?:\.get|getenv|\.pop)\(\s*["']$""")   # environ.get("X", default) reads, not sets
UNIT = re.compile(r"""(?:^|[\s;&|(])systemd-run\s""")
EMPTY_VALUE = re.compile(r"""(?:""|''|\\"\\"|\\'\\'|$|[;,)}\]])""")


def tracked(root):
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, check=True).stdout.decode()
        names = [n for n in out.split("\0") if n]
    except (OSError, subprocess.CalledProcessError):
        names = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]
    return sorted(names)


def is_test(rel):
    parts = rel.split("/")
    return "tests" in parts[:-1] or parts[-1].startswith("test_")


def code_lines(text):
    for line in text.splitlines():
        if not line.lstrip().startswith("#"):
            yield line


def classify(text):
    """-> dict(launcher, cpu_only, pinned, wrong_order, reasons)."""
    pinned, wrong, reasons, empties = False, [], [], 0
    for line in code_lines(text):
        for m in ORDER.finditer(line):
            if m.group(2) == "PCI_BUS_ID":
                pinned = True
            else:
                wrong.append(m.group(2))
        if REQUIRED.search(line):
            reasons.append("requires CUDA_VISIBLE_DEVICES")
        for m in VISIBLE.finditer(line):
            if READ_CALL.search(line[:m.start()]):
                continue
            sep, value = m.group(1), m.group(2)
            # A shell assignment ends at whitespace (VAR= cmd is empty); Python allows a space after ':'.
            if (sep == "=" and (not value or value[0].isspace())) or EMPTY_VALUE.match(value.lstrip()):
                empties += 1
            else:
                reasons.append("sets CUDA_VISIBLE_DEVICES=" + value.strip()[:40])
        if UNIT.search(line):
            reasons.append("starts a systemd-run unit")
    launcher = bool(reasons)
    return {"launcher": launcher, "cpu_only": not launcher and empties > 0, "pinned": pinned,
            "wrong_order": sorted(set(wrong)), "reasons": reasons}


def audit(root=REPO, names=None):
    rows = []
    for rel in names if names is not None else tracked(root):
        if rel.startswith(SKIP_TOP) or rel == SELF or not rel.endswith(SUFFIXES) or is_test(rel):
            continue
        path = Path(root) / rel
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if "CUDA_VISIBLE_DEVICES" not in text and "CUDA_DEVICE_ORDER" not in text and "systemd-run" not in text:
            continue
        c = classify(text)
        if c["wrong_order"]:
            status = "wrong-order"
        elif c["launcher"]:
            status = "pinned" if c["pinned"] else "missing"
        else:
            status = "cpu-only" if c["cpu_only"] else "no-launch"
        rows.append({"path": rel, "status": status, **c})
    return rows


def failures(rows, require):
    return [r for r in rows if r["status"] in ("missing", "wrong-order") and any(r["path"].startswith(p) for p in require)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--require", nargs="*", default=list(DEFAULT_REQUIRE),
                    help="path prefixes where an unpinned launcher fails the run ('' = everywhere)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    rows = audit(Path(a.root))
    bad = failures(rows, a.require)
    if a.json:
        print(json.dumps({"rows": rows, "failures": [r["path"] for r in bad], "require": a.require}, indent=1))
    else:
        for r in rows:
            if r["status"] in ("pinned", "missing", "wrong-order"):
                print(f"{r['status']:<11} {r['path']}  ({'; '.join(r['reasons'] or ['order set'])})")
        counts = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        print("summary: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        for r in bad:
            print(f"FAIL {r['path']}: GPU launcher without CUDA_DEVICE_ORDER=PCI_BUS_ID", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
