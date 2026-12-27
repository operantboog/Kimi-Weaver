#!/bin/bash
# build.sh ARCH OUT [-D...]   (scratch output; prints the wide kernels' ptxas lines)
set -euo pipefail
cd "$(dirname "$0")"; arch=$1; out=$2; shift 2
nvcc -O3 -std=c++17 -arch="$arch" -Xptxas=-v,-warn-spills "$@" bench.cu -lnvidia-ml -o "$out" 2>"$out.ptxas" || { grep -v '^ptxas info' "$out.ptxas" | head -40; exit 1; }
c++filt <"$out.ptxas" | grep -A4 'prefill_wide' | grep -E "Compiling entry|registers|spill|stack" | sed -E 's/.*prefill_wide::detail::([a-z_]+<[^>]*>).*/\1/'
grep -cE '[1-9][0-9]* bytes spill' "$out.ptxas" | sed 's/^/lines_with_spills=/' || true
