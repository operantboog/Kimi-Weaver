#!/bin/bash
# judge.sh BIN OUTDIR  (BIN built with -DK31_LAB_MUTANTS) -> mutation-tested bitwise verdict
set -euo pipefail
bin=$1; o=$2; mkdir -p "$o"
"$bin" --regime shallow --small --reps 0 --dump "$o/c"
python3 - "$o" <<'P'
import json,sys
o=sys.argv[1]; n=["all zeros","last 8 rows dropped","one group scale skipped","token map ignored","stale weights","width tiers ignored"]
json.dump([{"case":"64 tok, 16 experts, 5 width tiers","reference":"c.ref.f32","candidate":"c.new.f32",
 "repeats":[f"c.r{i}.f32" for i in range(1,21)],"mutants":{x:f"c.m{i+1}.f32" for i,x in enumerate(n)}}],open(o+"/cases.json","w"))
P
python3 ~/.claude/skills/blackwell-kernel-lab/scripts/kernel_judge.py "$o/cases.json" --bitwise --dtype f32
