#!/usr/bin/env bash
# End-to-end source build for Weaver (patched llama.cpp + libk31_strata_direct.so).
#
# Usage:
#   ./scripts/build-from-source.sh --target ampere
#   ./scripts/build-from-source.sh --target blackwell
#   ./scripts/build-from-source.sh --target blackwell-v015
#
# Options:
#   --target <name>       ampere (sm_86, v0.11-ampere), blackwell (sm_86;120a, v0.16-blackwell),
#                         or blackwell-v015 (sm_86;120a, v0.15-blackwell). Default: ampere
#   --llama-src <dir>     Directory for llama.cpp checkout & build. Default: ./build/llama.cpp-<target>
#   --out-dir <dir>       Output directory for libk31_strata_direct.so & logs. Default: ./build/<target>
#   --cuda-archs <list>   Semicolon-separated CUDA SM list (e.g. "86" or "86;120a").
#   --cpu-march <arch>    GCC -march target (default: znver3; pass "native" for non-Zen3 CPUs).
#   --jobs <N>            Parallel build jobs (default: 6).
#   --reference <dir>     Optional local llama.cpp git clone for --reference-if-able.
#   --patch-only          Clone/checkout and apply all patches & headers, then stop before compiling.
#   --skip-llama-build    Reuse existing built llama.cpp at --llama-src and only build libk31_strata_direct.so.
#   -h, --help            Show this help text.
set -Eeuo pipefail

REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
LLAMA_URL="https://github.com/ggml-org/llama.cpp.git"
LLAMA_COMMIT="b80ec40d090c71399d9eb42eed17f4575ddef97c"

TARGET="ampere"
LLAMA_SRC=""
OUT_DIR=""
CUDA_ARCHS=""
CPU_MARCH="${K31_CPU_MARCH:-znver3}"
JOBS="${K31_BUILD_JOBS:-6}"
REF_REPO=""
PATCH_ONLY=0
SKIP_LLAMA_BUILD=0

usage() {
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="$2"; shift 2 ;;
        --llama-src) LLAMA_SRC="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --cuda-archs) CUDA_ARCHS="$2"; shift 2 ;;
        --cpu-march) CPU_MARCH="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --reference) REF_REPO="$2"; shift 2 ;;
        --patch-only) PATCH_ONLY=1; shift ;;
        --skip-llama-build) SKIP_LLAMA_BUILD=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[FATAL] Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "${TARGET}" in
    ampere)
        SIDE_DIR="${REPO_ROOT}/ampere/kimi-strata-direct"
        DEFAULT_ARCHS="86"
        ;;
    blackwell|blackwell-v015)
        SIDE_DIR="${REPO_ROOT}/blackwell/kimi-strata-direct"
        DEFAULT_ARCHS="86;120a"
        ;;
    *)
        echo "[FATAL] Unsupported --target '${TARGET}' (expected: ampere, blackwell, blackwell-v015)" >&2
        exit 2
        ;;
esac

CUDA_ARCHS="${CUDA_ARCHS:-${K31_CUDA_ARCHS:-${DEFAULT_ARCHS}}}"
LLAMA_SRC="${LLAMA_SRC:-${REPO_ROOT}/build/llama.cpp-${TARGET}}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/${TARGET}}"
BASE_PATCH_DIR="${REPO_ROOT}/base-patches"
SIDE_PATCH_DIR="${SIDE_DIR}/patches"
SIDE_CSRC_DIR="${SIDE_DIR}/csrc"

export CUDA_VISIBLE_DEVICES=""

BASE_PATCHES=(
    0001-kimi-k31-dspark-dcut-freetoken.patch
    0002-k31-strata-dlopen-hook.patch
    0003-opt-in-ggml-selected-row-q8-mla.patch
    0004-k31-strata-v12-phase-policy.patch
    0005-k31-atomic-slot-save.patch
    0006-k31-validate-anchor-namespace.patch
    0007-k31-sglang1-online-dcut-and-conf-bridge.patch
    0008-ggml-cuda-ssm-conv-tail-bounds.patch
    0009-k31-xtml-empty-think-and-ifeval-guard.patch
)

COMMON_LLAMA_PATCHES=(
    kimi-kda-prefix-cache.patch
    kimi-kda-6proj-probe.patch
    kimi-kda-6proj-fused-stitch.patch
    kimi-situ-fused-stitch.patch
    kimi-res-mix-fused-stitch.patch
    kimi-dsa-qkv-fused-stitch.patch
    kimi-shared-ffn-q6k-stitch.patch
    kimi-kda-tail-fused-stitch.patch
    kimi-latent-router-fused-stitch.patch
    kimi-kda-replay-conv-fused-stitch.patch
    kimi-loopguard-tool-safe.patch
    kimi-spec-aged-calibrator.patch
    kimi-v120-tier1-cherrypicks.patch
    kimi-kda-state-codec-wire.patch
    kimi-draft-rope-strict.patch
)

EXTRA_LLAMA_PATCHES=()
ENGINE_PATCHES=()

case "${TARGET}" in
    ampere)
        EXTRA_LLAMA_PATCHES=(
            kimi-prefix-grid-ubatch-split.patch
        )
        ;;
    blackwell-v015)
        EXTRA_LLAMA_PATCHES=(
            kimi-fast-ckpt.patch
            kimi-dsa-qkv-sm120.patch
            kimi-shared-ffn-q6k-sm120.patch
            kimi-sparse-ggml-sm120.patch
            kimi-res-mix-sm120-launch-bounds.patch
        )
        ENGINE_PATCHES=(
            kimi-cold-bw-scale-gpu3.patch
            kimi-enq-fusion.patch
            kimi-prefill-overlap.patch
            kimi-prefill-chunked-ar.patch
        )
        ;;
    blackwell)
        EXTRA_LLAMA_PATCHES=(
            kimi-fast-ckpt.patch
            kimi-dsa-qkv-sm120.patch
            kimi-shared-ffn-q6k-sm120.patch
            kimi-sparse-ggml-sm120.patch
            kimi-res-mix-sm120-launch-bounds.patch
            kimi-res-mix-split.patch
            kimi-shexp-overlap.patch
        )
        ENGINE_PATCHES=(
            kimi-cold-bw-scale-gpu3.patch
            kimi-enq-fusion.patch
            kimi-prefill-overlap.patch
            kimi-prefill-chunked-ar.patch
            kimi-dense-blackwell-engine.patch
            kimi-prefill-seen-table.patch
        )
        ;;
esac

mkdir -p "${OUT_DIR}" "$(dirname -- "${LLAMA_SRC}")"

if (( SKIP_LLAMA_BUILD == 0 )); then
    echo "[1/4] Preparing llama.cpp at ${LLAMA_COMMIT} in ${LLAMA_SRC}..."
    if [[ ! -d "${LLAMA_SRC}/.git" ]]; then
        ref_args=()
        if [[ -n "${REF_REPO}" ]]; then
            ref_args=(--reference-if-able "${REF_REPO}")
        fi
        git clone "${ref_args[@]}" --no-checkout "${LLAMA_URL}" "${LLAMA_SRC}"
        git -C "${LLAMA_SRC}" checkout --detach "${LLAMA_COMMIT}"
    fi

    STAMP_FILE="${LLAMA_SRC}/.weaver_patch_target"
    if [[ -f "${STAMP_FILE}" && "$(cat "${STAMP_FILE}")" == "${TARGET}" ]]; then
        echo "  already patched for target '${TARGET}' (reusing tree)"
    else
        if [[ -n "$(git -C "${LLAMA_SRC}" status --porcelain)" ]]; then
            echo "[FATAL] ${LLAMA_SRC} has uncommitted changes and does not match target '${TARGET}'." >&2
            echo "        Pass a fresh --llama-src path or reset it to ${LLAMA_COMMIT}." >&2
            exit 1
        fi
        head_sha="$(git -C "${LLAMA_SRC}" rev-parse HEAD)"
        if [[ "${head_sha}" != "${LLAMA_COMMIT}" ]]; then
            git -C "${LLAMA_SRC}" checkout --detach "${LLAMA_COMMIT}"
        fi

        echo "[2/4] Applying base patches (0001..0009), csrc headers, and ${TARGET} llama.cpp patches..."
        for p in "${BASE_PATCHES[@]}"; do
            git -C "${LLAMA_SRC}" apply "${BASE_PATCH_DIR}/${p}"
        done

        # Copy stitch/helper headers expected under ggml/src/ggml-cuda before applying patches that modify them.
        for hdr in "${SIDE_CSRC_DIR}"/*.h "${SIDE_CSRC_DIR}"/*.hpp "${SIDE_CSRC_DIR}"/*.cuh; do
            [[ -f "${hdr}" ]] || continue
            install -m 0644 "${hdr}" "${LLAMA_SRC}/ggml/src/ggml-cuda/$(basename -- "${hdr}")"
        done

        for p in "${COMMON_LLAMA_PATCHES[@]}" "${EXTRA_LLAMA_PATCHES[@]}"; do
            git -C "${LLAMA_SRC}" apply "${SIDE_PATCH_DIR}/${p}"
        done

        printf '%s\n' "${TARGET}" > "${STAMP_FILE}"
    fi
fi

# Always stage csrc/ into OUT_DIR/candidate/ (and apply release engine patches if needed).
CANDIDATE_DIR="${OUT_DIR}/candidate"
rm -rf "${CANDIDATE_DIR}"
mkdir -p "${CANDIDATE_DIR}"
cp -a "${SIDE_CSRC_DIR}/." "${CANDIDATE_DIR}/"
for ep in "${ENGINE_PATCHES[@]}"; do
    patch -p1 -f -F0 -d "${CANDIDATE_DIR}" -i "${SIDE_PATCH_DIR}/${ep}" > /dev/null
done

if (( PATCH_ONLY )); then
    echo "[PatchOnly OK] Patched llama.cpp (${TARGET}) at ${LLAMA_SRC} and staged plugin source at ${CANDIDATE_DIR}"
    exit 0
fi

if (( SKIP_LLAMA_BUILD == 0 )); then
    echo "[3/4] Building llama-server and llama-cli (CUDA_ARCHS=${CUDA_ARCHS}, march=${CPU_MARCH}, jobs=${JOBS})..."
    cmake_gen=()
    if command -v ninja >/dev/null 2>&1; then
        cmake_gen=(-G Ninja)
    fi
    cpu_flags="-O3 -march=${CPU_MARCH}"
    if [[ "${CPU_MARCH}" == "znver3" ]]; then
        cpu_flags+=" -mavx2 -mfma -mf16c -mbmi2"
    fi
    cmake -S "${LLAMA_SRC}" -B "${LLAMA_SRC}/build" "${cmake_gen[@]}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_FA=ON \
        -DGGML_CUDA_FA_ALL_QUANTS=OFF \
        -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" \
        -DGGML_CUDA_GRAPHS=ON \
        -DGGML_CUDA_K31_SELECTED_Q8_MLA=OFF \
        -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_COMMON=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
        -DCMAKE_CUDA_FLAGS="-Xptxas=-v" \
        -DCMAKE_CXX_FLAGS="${cpu_flags}" \
        -DCMAKE_C_FLAGS="${cpu_flags}" \
        > "${OUT_DIR}/cmake-configure.log" 2>&1

    cmake --build "${LLAMA_SRC}/build" --target llama-server llama-cli -j "${JOBS}" \
        > "${OUT_DIR}/cmake-build.log" 2>&1
    echo "  built ${LLAMA_SRC}/build/bin/llama-server"
fi

echo "[4/4] Building libk31_strata_direct.so (CUDA_ARCHS=${CUDA_ARCHS})..."
gencode=()
seen=" "
for arch in ${CUDA_ARCHS//[;,]/ }; do
    if [[ ! "${arch}" =~ ^[1-9][0-9]{1,2}[af]?$ ]]; then
        echo "[FATAL] Invalid CUDA arch '${arch}' (expected e.g. 86 or 120a)" >&2
        exit 2
    fi
    [[ "${seen}" == *" ${arch} "* ]] && continue
    seen+="${arch} "
    gencode+=(-gencode "arch=compute_${arch},code=sm_${arch}")
done

nvcc_cxx_flags="-fPIC -O3 -march=${CPU_MARCH} -pthread"
if [[ "${CPU_MARCH}" == "znver3" ]]; then
    nvcc_cxx_flags="-fPIC -O3 -march=znver3 -mavx2 -mfma -mf16c -mbmi2 -pthread"
fi

nvcc -O3 -shared -std=c++17 "${gencode[@]}" -Xptxas -v \
    -Xcompiler "${nvcc_cxx_flags}" \
    -I"${LLAMA_SRC}/ggml/include" -I"${LLAMA_SRC}/ggml/src" -I"${CANDIDATE_DIR}" \
    "${CANDIDATE_DIR}/k31_strata_backend.cu" \
    -L"${LLAMA_SRC}/build/bin" -Xlinker -rpath,"${LLAMA_SRC}/build/bin" \
    -o "${OUT_DIR}/libk31_strata_direct.so" -lggml-base -lcublas -lcudart -ldl -lpthread \
    > "${OUT_DIR}/ptxas.log" 2>&1

nm -D --defined-only "${OUT_DIR}/libk31_strata_direct.so" | awk '/ k31_strata_/ { print }' > "${OUT_DIR}/exported-abi.txt"

python3 - "${OUT_DIR}/libk31_strata_direct.so" "${OUT_DIR}/ptxas.log" <<'PY'
import ctypes, pathlib, re, sys
so_path, log_path = sys.argv[1], sys.argv[2]
lib = ctypes.CDLL(so_path)
for sym in ("k31_strata_is_enabled", "k31_strata_moe_custom_op", "k31_strata_moe_cuda_op", "k31_strata_moe_cuda_tp_op"):
    getattr(lib, sym)
spills = re.findall(r"[1-9][0-9]* bytes spill (?:stores|loads)", pathlib.Path(log_path).read_text(errors="replace"))
if spills:
    raise SystemExit(f"[FATAL] Found {len(spills)} register spill line(s) in {log_path}")
print(f"Verified {so_path}: ABI symbols loaded, 0 register spills")
PY

echo "[Build OK] target=${TARGET}"
echo "  llama-server : ${LLAMA_SRC}/build/bin/llama-server"
echo "  plugin       : ${OUT_DIR}/libk31_strata_direct.so"
