#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
report=$(dirname "$here")
stage=$(dirname "$report")
cd "$stage"
[[ $# -ge 1 ]]
out="$(realpath -m "$1")"
shift
[[ ! -e "$out" ]]
mkdir -p "$(dirname "$out")"
meta="$(mktemp -d "$here/lease.XXXXXX")"
printf '%s\n' "$out" > "$meta/results-path.txt"
df -B1 /dev/shm > "$meta/shm-before.txt"
# The unit starts from the user manager's environment, not from this shell's, so what the launcher reads
# about the reserves and opt-in experiment controls is passed by name only when explicitly set here.
# K31_GPU_HEADLESS and K31_GPU_TEARDOWN_MARKER are never forwarded from the calling shell: Policy 2
# still requires them in the unit environment and the launcher refuses Policy 2 without them.
reserve_env=()
for value in \
    K31_STRATA_RESERVE_POLICY K31_STRATA_RESERVE_GPU{0,1,2,3}_MB K31_STRATA_FABLE_K1 \
    UBATCH_SIZE K31_STRATA_LIB K31_STRATA_MATCH_ARENA_BYTES K31_STRATA_EXACT_SUM \
    K31_STRATA_PIN_PLACEMENT K31_STRATA_H2D_CALIBRATION K31_STRATA_GPU_EXPERTS_ONLY \
    K31_STRATA_TRACE_OUTPUT_DIGEST K31_STRATA_TRACE_PREFILL_BLOCKS K31_DSPARK_CAUSAL_IV; do
    if [[ -v "$value" ]]; then reserve_env+=("--setenv=$value=${!value}"); fi
done
status=0
# CUDA ordinals follow the PCI bus in the whole unit, not only in the server run.py starts
# (a mixed-architecture rig otherwise makes the fastest card CUDA0; kimi-pro5000-preflight.md).
systemd-run --user --wait --pipe --collect -p MemorySwapMax=0 -p LimitCORE=0 \
    --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID \
    --setenv=K31_PROBE_AER_RECEIPT="$meta/aer.json" \
    "${reserve_env[@]}" \
    /usr/bin/python3 -B -u "$report/lease.py" --wait-seconds 0 --max-idle-used-mib 499 \
    --min-display-free-mib 0 --min-ram-gib 19 -- \
    /usr/bin/python3 -B -u "$report/order-01-aer-runner.py" \
    /var/tmp/wp7-phase-b-venv/bin/python -B -u "$here/run.py" \
        --startup-timeout 2400 --out "$out" "$@" > "$meta/live.log" 2>&1 || status=$?
df -B1 /dev/shm > "$meta/shm-after.txt"
nvidia-smi --query-gpu=pci.bus_id,memory.used,memory.free,display_active --format=csv,noheader,nounits \
    > "$meta/teardown.csv"
printf '%s\n' "$status" > "$meta/exit-code"
printf 'Strata runtime and AER receipts: %s\n' "$meta"
exit "$status"
