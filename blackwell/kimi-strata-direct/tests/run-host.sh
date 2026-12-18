#!/usr/bin/env bash
# Builds and runs the host fixtures with AddressSanitizer and UndefinedBehaviorSanitizer.
# No GPU and no model files. resident-store-fixture is left out: it needs two store
# directories and is run by hand.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
for name in plan-fixture fable-k1-fixture card-floor-v2-fixture draft-governor-fixture causal-iv-governor-fixture exact-sum-fixture mxfp4-down-fixture mxfp4-stitch-fixture mul1-sidecar-fixture; do
    "${CXX:-c++}" -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -pthread \
        -I"$here/csrc" -I"$here/draft" "$here/tests/$name.cpp" -o "$out/$name"
    "$out/$name"
done
# The sum must not depend on optimisation level or on contraction into fused multiply-add.
"${CXX:-c++}" -std=c++20 -O3 -mfma -ffp-contract=fast -Wall -Wextra -Werror -pthread \
    -I"$here/csrc" "$here/tests/exact-sum-fixture.cpp" -o "$out/exact-sum-fma"
"$out/exact-sum-fma"
python3 -B -m unittest discover -s "$here/tests" -p 'test_*.py'
