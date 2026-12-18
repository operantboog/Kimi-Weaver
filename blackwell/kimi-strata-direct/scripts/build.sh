#!/usr/bin/env bash
# Builds libk31_strata_direct.so from candidate/k31_strata_backend.cu.
#   K31_CUDA_ARCHS  architectures to build real images for, separated by ';', ',' or spaces (default "86").
#                   Each entry is a compute capability without the dot, with an optional 'a' or 'f' suffix:
#                   "86;120" or "86;120a" builds sm_86 for the RTX 3090 / 3090 Ti and sm_120(a) for the RTX
#                   PRO 5000 / 6000. Each entry becomes -gencode arch=compute_<a>,code=sm_<a>: real cubins
#                   only, no PTX, so no card JIT-compiles the backend at load.
#   DRY_RUN=1       print the nvcc command and exit without running nvcc.
#   LLAMA_SRC       the llama.cpp tree with ggml headers and build/bin (default below).
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
llama="${LLAMA_SRC:-/var/tmp/wp6-s1-strata/llama-revision}"
export CUDA_VISIBLE_DEVICES=""

archs_raw="${K31_CUDA_ARCHS:-86}"
gencode=()
seen=" "
for arch in ${archs_raw//[;,]/ }; do
    if [[ ! "${arch}" =~ ^[1-9][0-9]{1,2}[af]?$ ]]; then
        echo "[FATAL] K31_CUDA_ARCHS entry '${arch}' is not a compute capability such as 86, 120 or 120a." >&2
        exit 2
    fi
    [[ "${seen}" == *" ${arch} "* ]] && continue
    seen+="${arch} "
    gencode+=(-gencode "arch=compute_${arch},code=sm_${arch}")
done
if (( ${#gencode[@]} == 0 )); then
    echo "[FATAL] K31_CUDA_ARCHS='${archs_raw}' names no architecture." >&2
    exit 2
fi

cmd=(nvcc -O3 -shared -std=c++17 "${gencode[@]}" -Xptxas -v
    -Xcompiler "-fPIC -O3 -march=znver3 -mavx2 -mfma -mf16c -mbmi2 -pthread"
    -I"$llama/ggml/include" -I"$llama/ggml/src" -I"$here/candidate"
    "$here/candidate/k31_strata_backend.cu" -L"$llama/build/bin"
    -Xlinker -rpath,"$llama/build/bin"
    -o "$here/libk31_strata_direct.so" -lggml-base -lcublas -lcudart -ldl -lpthread)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi

/usr/bin/time -o "$here/compile-seconds.txt" -f '%e' "${cmd[@]}" > "$here/ptxas.log" 2>&1
nm -D --defined-only "$here/libk31_strata_direct.so" | awk '/ k31_strata_/ { print }' > "$here/exported-abi.txt"
python3 - "$here/libk31_strata_direct.so" <<'PY'
import ctypes,sys
lib=ctypes.CDLL(sys.argv[1])
for symbol in ('k31_strata_is_enabled','k31_strata_moe_custom_op','k31_strata_moe_cuda_op','k31_strata_moe_cuda_tp_op'):
    getattr(lib,symbol)
print('Loaded Strata backend with GPUs hidden and verified its custom-op symbols')
PY
