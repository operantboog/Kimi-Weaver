#!/usr/bin/env bash
set -Eeuo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
llama="${LLAMA_SRC:-/var/tmp/wp6-s1-strata/llama-revision}"
export CUDA_VISIBLE_DEVICES=""
/usr/bin/time -o "$here/compile-seconds.txt" -f '%e' \
nvcc -O3 -shared -std=c++17 -arch=sm_86 -Xptxas -v \
    -Xcompiler "-fPIC -O3 -march=znver3 -mavx2 -mfma -mf16c -mbmi2 -pthread" \
    -I"$llama/ggml/include" -I"$llama/ggml/src" -I"$here/candidate" \
    "$here/candidate/k31_strata_backend.cu" -L"$llama/build/bin" \
    -Xlinker -rpath,"$llama/build/bin" \
    -o "$here/libk31_strata_direct.so" -lggml-base -lcublas -lcudart -ldl -lpthread \
    > "$here/ptxas.log" 2>&1
nm -D --defined-only "$here/libk31_strata_direct.so" | awk '/ k31_strata_/ { print }' > "$here/exported-abi.txt"
python3 - "$here/libk31_strata_direct.so" <<'PY'
import ctypes,sys
lib=ctypes.CDLL(sys.argv[1])
for symbol in ('k31_strata_is_enabled','k31_strata_moe_custom_op','k31_strata_moe_cuda_op','k31_strata_moe_cuda_tp_op'):
    getattr(lib,symbol)
print('Loaded Strata backend with GPUs hidden and verified its custom-op symbols')
PY
