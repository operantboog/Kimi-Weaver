#!/usr/bin/env bash
# Bring-up preflight for one RTX PRO Blackwell card (SM120) in the GPU 3 role beside three RTX 3090 / 3090 Ti
# (SM86): the RTX PRO 6000 96 GB (primary) or the RTX PRO 5000 72 GB (--expected-gpu pro6000|pro5000|auto).
# Live: --capture DIR reads nvidia-smi, sysfs, /proc/driver/nvidia/params and the kernel log only (no CUDA context,
# no allocation) and keeps the raw outputs in DIR. Offline: --from DIR. A PCIe Relaxed Ordering parameter other
# than 1 is a WARN with the modprobe.d fix. See kimi-pro5000-preflight.md.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Record the caller's order before pinning it, so the check sees what the caller's own shell or unit had.
caller_order="${CUDA_DEVICE_ORDER-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=""
exec python3 -B "$here/kimi-pro5000-preflight.py" --caller-device-order "${caller_order}" "$@"
