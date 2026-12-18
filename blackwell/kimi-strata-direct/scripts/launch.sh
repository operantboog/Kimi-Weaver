#!/usr/bin/env bash
# ==============================================================================
# 02_build_and_serve_patched_dspark_epyc.sh
# Target Hardware Launcher for EPYC 7543 (32C Zen 3, 8 CCD) + 3 or 4 RTX 3090/3090 Ti + 512 GiB DDR4
#   - Unifies K31-Strata v11 (12-Stripe Matryoshka + /boost 2-Bank Prefill Pipeline + LPT Cold Balance)
#     with WP4-S4..S6 Stage A (24-Core 3/CCD SpinPool + <think> k<=2 + ngram-mod Gate + Hybrid TP2/TP4)
#   - Enforces ancestor-cgroup-aware 503.5 GiB RAM safety defaults & fail-closed Matryoshka shard guards
# ==============================================================================
set -euo pipefail
export GGML_NO_BACKTRACE=1
ulimit -c 0

# ---- K31 SM120 SCRIPT-DIR BEGIN: K31_SCRIPT_DIR, else the directory above the one holding this script ----
#|SCRIPT_DIR="/var/tmp/romed8-post-reboot.h1uc3p6I/probes/kimi/strata"
# K31_LAUNCH_DIR is this script's own directory, from BASH_SOURCE[0] through any symlink. An unset or empty
# K31_SCRIPT_DIR is the directory above it, so a checkout of kimi-strata-direct/ is its own SCRIPT_DIR
# (scripts/k31_cpu_affinity.py). A deploy directory with k31_hybrid_engine/, configs/, engine_patches/ and
# forgeworld_sync/ is given as K31_SCRIPT_DIR.
K31_LAUNCH_DIR="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")" && pwd -P)"
SCRIPT_DIR="${K31_SCRIPT_DIR:-$(cd -- "${K31_LAUNCH_DIR}/.." && pwd -P)}"
if [[ ! -d "${SCRIPT_DIR}/scripts" ]]; then
    echo "[FATAL] SCRIPT_DIR='${SCRIPT_DIR}' has no scripts/ directory (K31_SCRIPT_DIR='${K31_SCRIPT_DIR-}')" >&2
    exit 1
fi
# ---- K31 SM120 SCRIPT-DIR END ----
export LLAMA_SRC="${LLAMA_SRC:-/var/tmp/wp6-s1-strata/llama-revision}"

LAUNCH_ACTION=serve
NO_REBUILD=1
for arg in "$@"; do
    case "$arg" in
        --regular|--speed|--exact|--boost) export K31_MODE="${arg#--}" ;;
        --build-only|--print-ram-defaults-only|--check-layout-only) LAUNCH_ACTION="${arg#--}" ;;
        --no-rebuild) NO_REBUILD=1 ;;
        --help|-h)
            echo "Usage: $0 [--regular|--speed|--exact|--boost] [--no-rebuild|--build-only|--print-ram-defaults-only|--check-layout-only|--help]"
            exit 0
            ;;
        *) echo "[FATAL] Unknown argument: ${arg}" >&2; exit 1 ;;
    esac
done
if (( NO_REBUILD )) && [[ "${LAUNCH_ACTION}" != "serve" ]]; then
    echo "[FATAL] --no-rebuild requires a serving launch" >&2
    exit 1
fi

export K31_WORK_CPU_LIST="$(python3 "${SCRIPT_DIR}/scripts/k31_cpu_affinity.py" "$$")"
[[ -n "${K31_WORK_CPU_LIST}" ]] || exit 1
live_memavail_gib() {
    awk '/^MemAvailable:/ { print int($2 / 1048576); found=1 } END { if (!found) print 0 }' /proc/meminfo
}

admit_dio() {
    local available="$1"
    if (( available < 478 )) && [[ "${K31_ALLOW_LOW_RAM_DIO:-0}" != "1" ]]; then
        echo "[FATAL] -lm dio needs at least 478 GiB MemAvailable before loading 450.35 GiB of expert slabs; found ${available} GiB. Bare-host override: K31_ALLOW_LOW_RAM_DIO=1." >&2
        exit 1
    fi
}

if [[ "${LAUNCH_ACTION}" == "serve" && "${K31_LOAD_MODE:-}" == "dio" ]]; then
    admit_dio "$(live_memavail_gib)"
fi
if [[ "${LAUNCH_ACTION}" == "serve" ]]; then
    [[ "${K31_GPU_HEADLESS:-}" == 1 && -n "${K31_GPU_TEARDOWN_MARKER:-}" ]]
fi
if [[ "${LAUNCH_ACTION}" == "build-only" ]]; then
    export CUDA_VISIBLE_DEVICES=''
fi
if [[ -z "${MODEL_DIR:-}" ]]; then
    if [[ -f "/mnt/models2/Kimi-K3.1-Pro-616E-Matryoshka-12S-GGUF/matryoshka_forge_manifest.json" ]]; then
        MODEL_DIR="/mnt/models2/Kimi-K3.1-Pro-616E-Matryoshka-12S-GGUF"
    elif [[ -d "/mnt/models2/Kimi-K3.1-Pro-616E-Unrestricted-ZeroSSD-GGUF" ]]; then
        MODEL_DIR="/mnt/models2/Kimi-K3.1-Pro-616E-Unrestricted-ZeroSSD-GGUF"
    elif [[ -d "/mnt/models/Kimi-K3.1-Pro-616E-Unrestricted-ZeroSSD-GGUF" ]]; then
        MODEL_DIR="/mnt/models/Kimi-K3.1-Pro-616E-Unrestricted-ZeroSSD-GGUF"
    else
        MODEL_DIR="/mnt/models/Kimi-K3.1-Pro-616E-Unrestricted-ZeroSSD-GGUF"
    fi
fi
if [[ -z "${LLAMA_SRC:-}" ]]; then
    if [[ -w "/opt/llama.cpp-k31-strata" ]] || [[ ! -e "/opt/llama.cpp-k31-strata" && -w "/opt" ]]; then
        LLAMA_SRC="/opt/llama.cpp-k31-strata"
    elif [[ -d "/mnt/models2" && -w "/mnt/models2" ]]; then
        mkdir -p "/mnt/models2/k31-build"
        LLAMA_SRC="/mnt/models2/k31-build/llama.cpp-k31-strata"
    else
        mkdir -p "${HOME}/.cache"
        LLAMA_SRC="${HOME}/.cache/llama.cpp-k31-strata"
    fi
fi
LLAMA_COMMIT="${LLAMA_COMMIT:-b80ec40d090c71399d9eb42eed17f4575ddef97c}"
if [[ -z "${K31_STRATA_MATRYOSHKA_12S:-}" ]]; then
    if [[ -f "${MODEL_DIR}/matryoshka_forge_manifest.json" ]]; then
        export K31_STRATA_MATRYOSHKA_12S="1"
    else
        export K31_STRATA_MATRYOSHKA_12S="0"
    fi
fi
export K31_STRATA_MATRY_DEEP_MIN_IL="${K31_STRATA_MATRY_DEEP_MIN_IL:-74}"
export K31_STRATA_MATRY_DRAFT_ONLY="${K31_STRATA_MATRY_DRAFT_ONLY:-0}"

# Compute effective host RAM budget (min of physical /proc/meminfo MemTotal and ALL ancestor cgroup v1/v2 memory caps!)
# plus preallocated boot hugepages so 4KB-page 503.5 GiB hosts preserve post-pin headroom (K31-003) while 1 GiB hugepage / >=600 GiB hosts pin 100% (K31-008).
read -r HOST_RAM_GIB HOST_HUGEPAGES_GIB < <(python3 -c '
import os, pathlib
mem_bytes = 0
hp_total = 0
hp_size_kb = 0
meminfo = pathlib.Path(os.environ.get("K31_PROC_MEMINFO_FILE", "/proc/meminfo"))
for ln in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
    if ln.startswith("MemTotal:"):
        mem_bytes = int(ln.split()[1]) * 1024
    elif ln.startswith("HugePages_Total:"):
        hp_total = int(ln.split()[1])
    elif ln.startswith("Hugepagesize:"):
        hp_size_kb = int(ln.split()[1])

cg_candidates: list[pathlib.Path] = []
override_cf = os.environ.get("K31_CGROUP_MEM_MAX_FILE", "").strip()
if override_cf:
    cg_candidates.append(pathlib.Path(override_cf))

cg_v2_root = pathlib.Path(os.environ.get("K31_CGROUP_V2_ROOT", "/sys/fs/cgroup"))
cg_v1_root = pathlib.Path(os.environ.get("K31_CGROUP_V1_MEM_ROOT", "/sys/fs/cgroup/memory"))
cg_candidates.extend([cg_v2_root / "memory.max", cg_v1_root / "memory.limit_in_bytes"])

proc_cg = pathlib.Path(os.environ.get("K31_PROC_CGROUP_FILE", "/proc/self/cgroup"))
if proc_cg.is_file():
    for ln in proc_cg.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = ln.split(":", 2)
        if len(parts) != 3:
            continue
        hid, subsys, rel = parts[0].strip(), parts[1].strip(), parts[2].strip()
        segs = [s for s in rel.split("/") if s and s != "."]
        if hid == "0" and subsys == "":
            cur = cg_v2_root
            cg_candidates.append(cur / "memory.max")
            for s in segs:
                cur = cur / s
                cg_candidates.append(cur / "memory.max")
        elif "memory" in subsys.split(","):
            cur = cg_v1_root
            cg_candidates.append(cur / "memory.limit_in_bytes")
            for s in segs:
                cur = cur / s
                cg_candidates.append(cur / "memory.limit_in_bytes")

seen_cg: set[str] = set()
for p in cg_candidates:
    ps = str(p)
    if ps in seen_cg:
        continue
    seen_cg.add(ps)
    if p.is_file():
        try:
            raw = p.read_text(encoding="utf-8", errors="replace").strip()
            if raw and raw != "max":
                cg_b = int(raw)
                if 0 < cg_b < (1 << 60):
                    mem_bytes = min(mem_bytes, cg_b) if mem_bytes > 0 else cg_b
        except Exception:
            pass
hp_gib = (hp_total * hp_size_kb * 1024) // (1024 ** 3)
print(f"{mem_bytes // (1024 ** 3)} {hp_gib}")
')
if (( HOST_RAM_GIB <= 0 )); then
    echo "[FATAL] Could not determine a positive host/container RAM budget!" >&2
    exit 1
fi
if (( HOST_RAM_GIB < 600 )); then
    # K31-003 + Wing 3 containment: On <600 GiB hosts, never auto-promote to 460 GiB from host HugePages_Total
    # (which counts reserved host HugeTLB rather than verified arena backing); preserve >=36 GiB live unpinned RAM
    # for ~11 GiB nvidia.ko SGT/IOMMU slab + ~22 GiB post-pin allocations (DSpark, mmproj, 128K ctx, /dev/shm, STREAM).
    DEF_LIVE_AVAIL_GIB=36
    DEF_MIN_UNPINNED_GIB=76
    DEF_PIN_GIB=427
    DEF_ANCHOR_MAX_RAM_GB="6.0"
    DEF_CACHE_RAM_MIB=1024
    DEF_CTX_CHECKPOINTS=8
else
    DEF_LIVE_AVAIL_GIB=22
    DEF_MIN_UNPINNED_GIB=36
    DEF_PIN_GIB=460
    DEF_ANCHOR_MAX_RAM_GB="16.0"
    DEF_CACHE_RAM_MIB=8192
    DEF_CTX_CHECKPOINTS=32
fi

if [[ "${LAUNCH_ACTION}" == "print-ram-defaults-only" ]]; then
    echo "HOST_RAM_GIB=${HOST_RAM_GIB} HOST_HUGEPAGES_GIB=${HOST_HUGEPAGES_GIB} DEF_PIN_GIB=${DEF_PIN_GIB} DEF_MIN_UNPINNED_GIB=${DEF_MIN_UNPINNED_GIB} DEF_LIVE_AVAIL_GIB=${DEF_LIVE_AVAIL_GIB} DEF_ANCHOR_MAX_RAM_GB=${DEF_ANCHOR_MAX_RAM_GB} DEF_CACHE_RAM_MIB=${DEF_CACHE_RAM_MIB} DEF_CTX_CHECKPOINTS=${DEF_CTX_CHECKPOINTS}"
    exit 0
fi

export K31_MODE="${K31_MODE:-regular}"
case "${K31_MODE}" in
    regular|speed|exact|boost) ;;
    *) echo "[FATAL] Unknown profile: ${K31_MODE}" >&2; exit 1 ;;
esac
export K31_ENABLE_SPARSE_Q8_MLA="${K31_ENABLE_SPARSE_Q8_MLA:-1}"
export LLAMA_K31_SPEED_PROSE_MARGIN=0
if [[ "${K31_MODE}" == "exact" ]]; then
    export K31_STRATA_PREFILL_PRIOR=0
    export K31_STRATA_PREFILL_MATRY=0
fi
export K31_STRATA_PREFILL_PRIOR="${K31_STRATA_PREFILL_PRIOR:-0}"

if [[ "${K31_MODE}" == "speed" || "${K31_MODE}" == "regular" ]]; then
    export K31_STRATA_MATRY_DEEP_MIN_IL=74 K31_STRATA_MATRY_DRAFT_ONLY=0
    export K31_STRATA_MATRY_DEEP_SCHED=12,12,12,12,12,12,12,12,6,6,6,6,6,6,6,6
    export K31_STRATA_PREFILL_PRIOR=0
    if [[ "${K31_MODE}" == "speed" ]]; then
        export K31_STRATA_MATRY_SCHED=12,8,6,4,3,3,3,3,3,3,3,3,3,3,3,3
        export K31_STRATA_PREFILL_MATRY=1
    else
        export K31_STRATA_MATRY_SCHED=12,12,8,8,6,6,6,6,4,4,4,4,3,3,3,3
        export K31_STRATA_PREFILL_MATRY=0
    fi
elif [[ "${K31_MODE}" == "boost" ]]; then
    export K31_STRATA_MATRY_SCHED="${K31_STRATA_MATRY_SCHED:-12,12,8,8,6,6,6,6,4,4,4,4,3,3,3,3}"
    export K31_STRATA_MATRY_DEEP_SCHED="${K31_STRATA_MATRY_DEEP_SCHED:-12,12,12,12,12,12,12,12,6,6,6,6,6,6,6,6}"
    export K31_STRATA_PREFILL_MATRY="${K31_STRATA_PREFILL_MATRY:-${K31_STRATA_MATRYOSHKA_12S}}"
else
    # PLAN.md Rule #2 Default ("exact" / changes_output="no"): full 12/12 stripes on all 16 routed experts!
    export K31_STRATA_MATRY_SCHED="${K31_STRATA_MATRY_SCHED:-12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12}"
    export K31_STRATA_MATRY_DEEP_SCHED="${K31_STRATA_MATRY_DEEP_SCHED:-12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12}"
    export K31_STRATA_PREFILL_MATRY="${K31_STRATA_PREFILL_MATRY:-0}"
fi

# ---- K31 PREFILL-UB MATRY BEGIN: default-off prefill sweep switches (review/kimi-prefill-ubatch-budget) ----
# K31_PREFILL_PROFILE=ub256|ub512|ub1024|ub2048 sets -ub, keeps the draft microbatch at 256, raises
# the arena reserves to the profile's floors and refuses a context above the profile's cold-payload
# fit. K31_STRATA_PREFILL_MATRY_OVERRIDE=0|1 replaces the mode's K31_STRATA_PREFILL_MATRY (speed 1,
# regular 0) so that both prefill widths can run in one mode. With both unset, or the profile 0,
# these fragments export nothing, print nothing and leave the server's arguments as they were.
case "${K31_PREFILL_PROFILE-}" in
    ""|0) ;;
    # ---- K31 SM120 PU-PROFILE BEGIN: ub4096 / ub8192 on the 168 GB rig, opt-in (review/kimi-launch-sm120/ub_budget.py) ----
    # Main refuses them: on 4x 24 GB they fit no context. With the RTX PRO 6000 at rank 3 they fit -c 163840
    # when the caller opens them with K31_ALLOW_LARGE_UBATCH=1, or gives all four reserves under policy 2.
    # Then -b follows -ub (llama runs min(-b, -ub), and #152 needs -b to be a multiple of its grid),
    # K31_STRATA_MAX_PREFILL defaults to -ub, and ub8192 needs at most 32 mutable full seeds a layer.
#|    ub256|ub512|ub1024|ub2048)
    ub256|ub512|ub1024|ub2048|ub4096|ub8192)
        case "${K31_ALLOW_LARGE_UBATCH-}" in
            0|1|"") ;;
            *) echo "[FATAL] K31_ALLOW_LARGE_UBATCH must be unset, 0 or 1" >&2; exit 1 ;;
        esac
        if [[ "${K31_PREFILL_PROFILE}" == ub4096 || "${K31_PREFILL_PROFILE}" == ub8192 ]]; then
            if [[ "${K31_ALLOW_LARGE_UBATCH-}" == 1 ]]; then
                k31_sm120_gate="K31_ALLOW_LARGE_UBATCH=1"
            elif [[ "${K31_STRATA_RESERVE_POLICY-}" == 2 && -n "${K31_STRATA_RESERVE_GPU0_MB-}" && -n "${K31_STRATA_RESERVE_GPU1_MB-}" &&
                    -n "${K31_STRATA_RESERVE_GPU2_MB-}" && -n "${K31_STRATA_RESERVE_GPU3_MB-}" ]]; then
                k31_sm120_gate="four reserves under K31_STRATA_RESERVE_POLICY=2"
            else
                echo "[FATAL] K31_PREFILL_PROFILE must be unset, 0, ub256, ub512, ub1024 or ub2048 (ub4096 does not fit; see review/kimi-prefill-ubatch-budget)" >&2
                echo "[FATAL] On the 168 GB rig (RTX PRO 6000 at rank 3) ${K31_PREFILL_PROFILE} needs K31_ALLOW_LARGE_UBATCH=1, or all four K31_STRATA_RESERVE_GPU<n>_MB with K31_STRATA_RESERVE_POLICY=2 (review/kimi-launch-sm120)" >&2
                exit 1
            fi
            k31_sm120_batch="${K31_PREFILL_PROFILE#ub}"
            if [[ -z "${K31_STRATA_MAX_PREFILL-}" ]]; then
                export K31_STRATA_MAX_PREFILL="${k31_sm120_batch}"
            elif [[ ! "${K31_STRATA_MAX_PREFILL}" =~ ^[1-9][0-9]{3}$ ]] || (( K31_STRATA_MAX_PREFILL < k31_sm120_batch || K31_STRATA_MAX_PREFILL > 8192 )); then
                echo "[FATAL] K31_STRATA_MAX_PREFILL='${K31_STRATA_MAX_PREFILL}' must be unset or from ${k31_sm120_batch} to 8192 under ${K31_PREFILL_PROFILE} (the engine clamps to 8192)" >&2
                exit 1
            fi
            if [[ "${K31_PREFILL_PROFILE}" == ub8192 && "${K31_STRATA_DIRECT_FULL_SEEDS-}" == 1 ]] &&
               ! { [[ "${K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER:-1}" =~ ^[1-9][0-9]?$ ]] && (( ${K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER:-1} <= 32 )); }; then
                echo "[FATAL] K31_PREFILL_PROFILE=ub8192 needs K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER from 1 to 32 (48 puts the DirectStore at about 435 GiB, over the 428 GiB cap)" >&2
                exit 1
            fi
            echo "[Prefill profile] ${K31_PREFILL_PROFILE} opened by ${k31_sm120_gate}: -b ${k31_sm120_batch}, K31_STRATA_MAX_PREFILL=${K31_STRATA_MAX_PREFILL}"
            unset k31_sm120_gate
        fi
    # ---- K31 SM120 PU-PROFILE END ----
        if [[ -n "${UBATCH_SIZE-}" && "${UBATCH_SIZE}" != "${K31_PREFILL_PROFILE#ub}" ]]; then
            echo "[FATAL] K31_PREFILL_PROFILE=${K31_PREFILL_PROFILE} sets UBATCH_SIZE=${K31_PREFILL_PROFILE#ub}; unset UBATCH_SIZE or give that value" >&2
            exit 1
        fi
        UBATCH_SIZE="${K31_PREFILL_PROFILE#ub}"
        ;;
    *) echo "[FATAL] K31_PREFILL_PROFILE must be unset, 0, ub256, ub512, ub1024 or ub2048 (ub4096 does not fit; see review/kimi-prefill-ubatch-budget)" >&2; exit 1 ;;
esac
case "${K31_STRATA_PREFILL_MATRY_OVERRIDE-}" in
    "") ;;
    0|1)
        if [[ "${K31_MODE}" == "exact" && "${K31_STRATA_PREFILL_MATRY_OVERRIDE}" == 1 ]]; then
            echo "[FATAL] K31_STRATA_PREFILL_MATRY_OVERRIDE=1 is refused in exact mode, which keeps prefill full width" >&2
            exit 1
        fi
        if [[ "${K31_STRATA_MATRYOSHKA_12S}" != 1 && "${K31_STRATA_PREFILL_MATRY_OVERRIDE}" == 1 ]]; then
            echo "[FATAL] K31_STRATA_PREFILL_MATRY_OVERRIDE=1 needs K31_STRATA_MATRYOSHKA_12S=1 (without it the engine reads no prefill stripes)" >&2
            exit 1
        fi
        echo "[Prefill sweep] K31_STRATA_PREFILL_MATRY ${K31_STRATA_PREFILL_MATRY-}->${K31_STRATA_PREFILL_MATRY_OVERRIDE} (mode ${K31_MODE})"
        export K31_STRATA_PREFILL_MATRY="${K31_STRATA_PREFILL_MATRY_OVERRIDE}"
        ;;
    *) echo "[FATAL] K31_STRATA_PREFILL_MATRY_OVERRIDE must be unset, 0 or 1" >&2; exit 1 ;;
esac
# ---- K31 PREFILL-UB MATRY END ----
# Validate the Matryoshka schedule knobs BEFORE layout/build/launch (fails closed on malformed schedules!)
VALIDATED_MATRY_KNOBS_LINE="$(python3 -c '
import os, re, sys
try:
    prose_margin = float(os.environ["LLAMA_K31_SPEED_PROSE_MARGIN"])
except ValueError as exc:
    raise SystemExit(f"[FATAL] Invalid LLAMA_K31_SPEED_PROSE_MARGIN: {exc}")
if not 0 <= prose_margin <= 1:
    raise SystemExit("[FATAL] LLAMA_K31_SPEED_PROSE_MARGIN must be in [0, 1]")
m12 = int(sys.argv[1]) != 0
if not m12:
    print("74 " + " ".join(["12"] * 32) + f" 0 0 0 {prose_margin}")
    sys.exit(0)
try:
    deep_min = int(os.environ.get("K31_STRATA_MATRY_DEEP_MIN_IL", "74").strip())
    draft_only = int(os.environ.get("K31_STRATA_MATRY_DRAFT_ONLY", "0").strip())
    pref_matry = int(os.environ.get("K31_STRATA_PREFILL_MATRY", "1").strip())
except ValueError as exc:
    raise SystemExit(f"[FATAL] Non-integer Matryoshka scalar knob: {exc}")
if not (0 <= deep_min <= 96):
    raise SystemExit(f"[FATAL] K31_STRATA_MATRY_DEEP_MIN_IL={deep_min} out of valid range [0, 96]!")
if draft_only not in (0, 1):
    raise SystemExit(f"[FATAL] K31_STRATA_MATRY_DRAFT_ONLY={draft_only} must be 0 or 1!")
if pref_matry not in (0, 1):
    raise SystemExit(f"[FATAL] K31_STRATA_PREFILL_MATRY={pref_matry} must be 0 or 1!")
def parse_sched(name: str, default_s: str) -> list[int]:
    raw = os.environ.get(name, default_s).strip()
    parts = [p for p in re.split(r"[\s,]+", raw) if p]
    if len(parts) != 16:
        raise SystemExit(f"[FATAL] {name} must contain exactly 16 stripe counts (got {len(parts)} from {raw!r})!")
    vals: list[int] = []
    for p in parts:
        try:
            v = int(p)
        except ValueError:
            raise SystemExit(f"[FATAL] {name} contains non-integer token {p!r} in {raw!r}!")
        if not (1 <= v <= 12):
            raise SystemExit(f"[FATAL] {name} stripe count {v} out of valid range [1, 12] in {raw!r}!")
        vals.append(v)
    return vals
early = parse_sched("K31_STRATA_MATRY_SCHED", "12,12,8,8,6,6,6,6,4,4,4,4,3,3,3,3")
deep = parse_sched("K31_STRATA_MATRY_DEEP_SCHED", "12,12,12,12,12,12,12,12,6,6,6,6,6,6,6,6")
tokens = [str(deep_min)] + [str(x) for x in early] + [str(x) for x in deep] + [str(draft_only), str(pref_matry)]
prior = float(os.environ["K31_STRATA_PREFILL_PRIOR"])
if not 0 <= prior <= 1:
    raise SystemExit("[FATAL] K31_STRATA_PREFILL_PRIOR must be in [0, 1]")
print(" ".join(tokens + [str(prior), str(prose_margin)]))
' "${K31_STRATA_MATRYOSHKA_12S}")"

# ---- K31 OPT-INS BEGIN: default-off #151 #152 #154 #155 and the demand trace ----
# Every switch is unset, "0" or "1"; anything else is refused. With every opt-in unset or 0 this
# block exports nothing, prints nothing and leaves the patch chain, its stamp and the server's
# arguments exactly as before. Values are checked here so a bad one fails before the 450 GiB load.
#   #152 K31_KDA_PREFIX_CACHE_PATCH=1  build: add engine_patches/kimi-kda-prefix-cache.patch after 0009
#        K31_KDA_PREFIX_CACHE_FIX / _VERIFY / _DIAG, K31_KDA_PREFIX_GRID / _CKPT_MAX_MIB / _RAM_FLOOR_MIB
#   #155 K31_STRATA_HOT_IQ2_V2           #151 K31_STRATA_LATE_ALL3 (+ _PROFILE _START_LAYER _SIDECAR),
#        K31_STRATA_MQR (+ _PATCH _SHA256)
#   #154 K31_STRATA_DEMAND_TRACE=PATH (+ K31_STRATA_TRACE_VERIFY_BLOCKS / _PREFILL_BLOCKS / _OUTPUT_DIGEST):
#        the D lines kimi-ab-canary.py trace-to-pareto hands to kimi-hetero-replay.py;
#        K31_STRATA_HETERO_RUNTIME is refused while no engine code reads it
K31_PREFIX_CACHE_PATCH_REL="engine_patches/kimi-kda-prefix-cache.patch"
K31_PREFIX_CACHE_PATCH_SHA256="7baffb35a836154090d5e5cf892accdc028b67bba699f9e7eff5bc6b2a366ccd"
k31_optin_fail() { echo "[FATAL] $*" >&2; exit 1; }
k31_optin_switch() {
    case "${!1-}" in
        ""|0|1) ;;
        *) k31_optin_fail "$1 must be unset, 0 or 1" ;;
    esac
}
k31_optin_on() { [[ "${!1-}" == "1" ]]; }
k31_optin_decimal() {   # NAME LO HI: unset, or a canonical decimal in [LO, HI]
    local v="${!1-}"
    [[ -z "${v}" ]] && return 0
    [[ "${v}" =~ ^(0|[1-9][0-9]{0,17})$ ]] && (( v >= $2 && v <= $3 )) || k31_optin_fail "$1 must be a canonical decimal in [$2, $3]"
}
k31_optin_readable() {   # NAME: an absolute path to a readable regular file
    local v="${!1-}"
    [[ "${v}" == /* && -f "${v}" && -r "${v}" ]] || k31_optin_fail "$1 must name a readable file by absolute path"
}
for k31_name in K31_KDA_PREFIX_CACHE_PATCH K31_KDA_PREFIX_CACHE_FIX K31_KDA_PREFIX_CACHE_VERIFY K31_KDA_PREFIX_CACHE_DIAG \
                K31_STRATA_HOT_IQ2_V2 K31_STRATA_LATE_ALL3 K31_STRATA_MQR K31_STRATA_TRACE_OUTPUT_DIGEST K31_STRATA_HETERO_RUNTIME; do
    k31_optin_switch "${k31_name}"
done
if ! k31_optin_on K31_KDA_PREFIX_CACHE_FIX; then   # as the patch's own parser: these are read only with the fix
    k31_optin_on K31_KDA_PREFIX_CACHE_VERIFY && k31_optin_fail "K31_KDA_PREFIX_CACHE_VERIFY=1 needs K31_KDA_PREFIX_CACHE_FIX=1"
    for k31_name in K31_KDA_PREFIX_GRID K31_KDA_PREFIX_CKPT_MAX_MIB K31_KDA_PREFIX_RAM_FLOOR_MIB; do
        [[ -z "${!k31_name+x}" ]] || k31_optin_fail "${k31_name} is set but needs K31_KDA_PREFIX_CACHE_FIX=1"
    done
fi
if k31_optin_on K31_KDA_PREFIX_CACHE_FIX; then
    k31_optin_decimal K31_KDA_PREFIX_GRID 1 1048576
    k31_optin_decimal K31_KDA_PREFIX_CKPT_MAX_MIB 1 1048576
    k31_optin_decimal K31_KDA_PREFIX_RAM_FLOOR_MIB 0 1048576
fi
if k31_optin_on K31_KDA_PREFIX_CACHE_PATCH; then
    [[ -f "${SCRIPT_DIR}/${K31_PREFIX_CACHE_PATCH_REL}" ]] ||
        k31_optin_fail "K31_KDA_PREFIX_CACHE_PATCH=1 needs ${K31_PREFIX_CACHE_PATCH_REL} (kimi-strata-direct/patches/kimi-kda-prefix-cache.patch) under the launcher"
    [[ "$(sha256sum < "${SCRIPT_DIR}/${K31_PREFIX_CACHE_PATCH_REL}" | awk '{print $1}')" == "${K31_PREFIX_CACHE_PATCH_SHA256}" ]] ||
        k31_optin_fail "${K31_PREFIX_CACHE_PATCH_REL} is not the merged #152 patch (sha256 differs)"
fi
if k31_optin_on K31_STRATA_LATE_ALL3; then
    [[ "${K31_STRATA_LATE_ALL3_PROFILE-}" =~ ^(q2_q2_q3|q2_q2_mxfp4|q3_q3_q3)$ ]] ||
        k31_optin_fail "K31_STRATA_LATE_ALL3_PROFILE must be q2_q2_q3, q2_q2_mxfp4 or q3_q3_q3"
    k31_optin_decimal K31_STRATA_LATE_ALL3_START_LAYER 62 92
    [[ -n "${K31_STRATA_LATE_ALL3_START_LAYER-}" ]] || k31_optin_fail "K31_STRATA_LATE_ALL3=1 needs K31_STRATA_LATE_ALL3_START_LAYER"
    k31_optin_readable K31_STRATA_LATE_ALL3_SIDECAR
fi
if k31_optin_on K31_STRATA_MQR; then
    [[ "${K31_STRATA_MATRYOSHKA_12S}" == "1" ]] || k31_optin_fail "K31_STRATA_MQR=1 needs K31_STRATA_MATRYOSHKA_12S=1"
    k31_optin_readable K31_STRATA_MQR_PATCH
    [[ "${K31_STRATA_MQR_SHA256-}" =~ ^[0-9a-f]{64}$ ]] || k31_optin_fail "K31_STRATA_MQR_SHA256 must be 64 lowercase hex digits"
fi
if [[ -n "${K31_STRATA_DEMAND_TRACE+x}" ]]; then
    k31_trace="${K31_STRATA_DEMAND_TRACE}"
    [[ "${k31_trace}" == /* ]] || k31_optin_fail "K31_STRATA_DEMAND_TRACE must be an absolute path"
    [[ ! -e "${k31_trace}" && ! -L "${k31_trace}" ]] || k31_optin_fail "K31_STRATA_DEMAND_TRACE already exists (the engine opens it with O_EXCL and would abort)"
    [[ -d "${k31_trace%/*}/" && -w "${k31_trace%/*}/" ]] || k31_optin_fail "K31_STRATA_DEMAND_TRACE's folder must exist and be writable"
fi
k31_optin_decimal K31_STRATA_TRACE_VERIFY_BLOCKS 1 1048576
k31_optin_decimal K31_STRATA_TRACE_PREFILL_BLOCKS 0 1048576
unset k31_name k31_trace
# ---- K31 OPT-INS END ----
# ---- K31 STAGE-K6 OPT-INS BEGIN: default-off #156 #166 #167 zero-drift server stitches ----
# As in the block above: with every switch here unset or 0 nothing is exported or printed, and the
# patch chain, its stamp and the server's arguments stay exactly as they were. A *_PATCH switch
# adds its pinned patches after 0009 (and after #152 when that is on) and copies its pinned headers
# into ggml/src/ggml-cuda. Every file is looked for under engine_patches/ beside the launcher; the
# repository keeps the patches in kimi-strata-direct/patches and the headers in kimi-strata-direct/csrc.
#   #156 K31_KDA_6PROJ_FUSED_PATCH=1  #140 kimi-kda-6proj-probe.patch, then kimi-kda-6proj-fused-stitch.patch
#   #166 K31_SITU_FUSED_PATCH=1       kimi-situ-fused-stitch.patch
#   #167 K31_RES_MIX_FUSED_PATCH=1    #140 kimi-kda-6proj-probe.patch (its hunks sit in #140's context; added
#                                     once when #156 is on too), then kimi-res-mix-fused-stitch.patch
# The server reads K31_KDA_6PROJ_FUSED, K31_SITU_FUSED and K31_RES_MIX_FUSED once at startup and
# aborts on any value other than unset, 0 or 1, so a value that is set but empty is refused here too.
K31_K6_FILES=(   # SWITCH[,SWITCH] PR FILE SHA256, in chain order; a file is used when any of its switches is 1
    "K31_KDA_6PROJ_FUSED_PATCH,K31_RES_MIX_FUSED_PATCH #140 engine_patches/kimi-kda-6proj-probe.patch 1b8131689269a8b5a2d4af14ffaa6a63d455b93e5f89466ecc8d700660c6803a"
    # ---- K31 SM120 KDA-6PROJ-SHA BEGIN: widened GA10X guard from #2 ----
#|    "K31_KDA_6PROJ_FUSED_PATCH #156 engine_patches/kimi-kda-6proj-fused-stitch.patch 97ff14e08511f59f8071b8f521f2763a4f13537b00970eb7b786c08470944cc8"
    "K31_KDA_6PROJ_FUSED_PATCH #156 engine_patches/kimi-kda-6proj-fused-stitch.patch 6e0cc21b3bc27b4b47cfc49208eac27818f38227f0e9f4f814f0f37e08dbab4e"
    # ---- K31 SM120 KDA-6PROJ-SHA END ----
    "K31_KDA_6PROJ_FUSED_PATCH #156 engine_patches/csrc/k31_kda_6proj_cpu.hpp cc29ff13c05f688ed84b3f4b7fc92dc7737b5c49918c0cbec0c9eae969455e68"
    "K31_KDA_6PROJ_FUSED_PATCH #156 engine_patches/csrc/k31_kda_6proj_plan.hpp 34574c016c1ce4c3eaa52f18bafc205f7e0468b0713f718fd60e8f4b4fa6a49c"
    "K31_KDA_6PROJ_FUSED_PATCH #156 engine_patches/csrc/k31_kda_6proj_q4k.cuh d11b163dce92f30b67107c0b873411933a922b97be4d0de521f1ff2db6cef6df"
    "K31_KDA_6PROJ_FUSED_PATCH #156 engine_patches/csrc/k31_kda_6proj_stitch.cuh 7b8ba88cfeffc92e6d599706026262358997c1c5f116451e6e8c56de75d101bb"
    "K31_SITU_FUSED_PATCH #166 engine_patches/kimi-situ-fused-stitch.patch b844209516a63d0ad21c37decfea9750374e5fcd397dd3d160fb65351bbc5c12"
    "K31_SITU_FUSED_PATCH #166 engine_patches/csrc/k31_situ_cpu.hpp 55212b12524c78eeedb43d865db01a441f77cd1a55cfad0c0dac58ed14bd463f"
    "K31_SITU_FUSED_PATCH #166 engine_patches/csrc/k31_situ_fused.cuh e9f0575fa424468d5d3c2df9a4bfe03f6c407eece5db2584bca47f9b5f7a1715"
    "K31_SITU_FUSED_PATCH #166 engine_patches/csrc/k31_situ_plan.hpp ee13595a24681d8f0d2ae212a5428901c78c2f4b6c5a12813ca262aac27c0840"
    "K31_SITU_FUSED_PATCH #166 engine_patches/csrc/k31_situ_stitch.cuh 587b5331f13d260d4dc79843dbcfae8cce8d1548fb226128f3c46e0149ea85a7"
    "K31_RES_MIX_FUSED_PATCH #167 engine_patches/kimi-res-mix-fused-stitch.patch 10402e65c583b6ebc440ef4d19260ca3079516248f59b35e2bbdb32b1bc4b46c"
    "K31_RES_MIX_FUSED_PATCH #167 engine_patches/csrc/k31_res_mix_cpu.hpp c2d9110e19c51fee9743aef47b80315710e5f83f0df6b5287162220be80c7b93"
    "K31_RES_MIX_FUSED_PATCH #167 engine_patches/csrc/k31_res_mix_fused.cuh 1c29141ed5302ef1c37de9588a024ca9acfa69f489d88882258b695bcb378554"
    "K31_RES_MIX_FUSED_PATCH #167 engine_patches/csrc/k31_res_mix_plan.hpp b9b93a9892bea837c5f822a5cac81aaf77d9eb7e231420c30b8a6d0d926aeae3"
    "K31_RES_MIX_FUSED_PATCH #167 engine_patches/csrc/k31_res_mix_stitch.cuh 6865cc0f47888f1691274c48f3712c9515a708ca952d348b70619eac0ed501f3"
)
for k31_name in K31_KDA_6PROJ_FUSED_PATCH K31_SITU_FUSED_PATCH K31_RES_MIX_FUSED_PATCH K31_KDA_6PROJ_FUSED K31_SITU_FUSED K31_RES_MIX_FUSED; do
    [[ -z "${!k31_name+x}" || "${!k31_name}" == 0 || "${!k31_name}" == 1 ]] ||
        k31_optin_fail "${k31_name} must be unset, 0 or 1 (the engine aborts on anything else, an empty value included)"
done
for k31_row in "${K31_K6_FILES[@]}"; do
    read -r k31_name k31_pr k31_file k31_sum <<< "${k31_row}"
    IFS=, read -ra k31_sws <<< "${k31_name}"
    k31_on=""
    for k31_sw in "${k31_sws[@]}"; do
        if [[ -z "${k31_on}" ]] && k31_optin_on "${k31_sw}"; then k31_on="${k31_sw}"; fi
    done
    [[ -n "${k31_on}" ]] || continue
    [[ -f "${SCRIPT_DIR}/${k31_file}" ]] || k31_optin_fail "${k31_on}=1 needs ${k31_file} (${k31_pr}) under the launcher"
    [[ "$(sha256sum < "${SCRIPT_DIR}/${k31_file}" | awk '{print $1}')" == "${k31_sum}" ]] ||
        k31_optin_fail "${k31_file} is not the merged ${k31_pr} file (sha256 differs)"
done
unset k31_name k31_row k31_pr k31_file k31_sum k31_sws k31_sw k31_on
# ---- K31 STAGE-K6 OPT-INS END ----
# ---- K31 STAGE-K11 OPT-INS BEGIN: default-off #194 #189 #193 and the multimodal reserve floors ----
# With every switch below unset or 0 this block and the other STAGE-K11 fragments export nothing,
# print nothing and leave the patch chain, its stamp, the reserves, the draft knobs and the server's
# arguments exactly as they were. Every value is checked here, before the 450 GiB load.
#   #194 K31_LOOPGUARD_TOOL_SAFE_PATCH=1  build: add engine_patches/kimi-loopguard-tool-safe.patch after
#        0009, #152 and the stage-k6 stitches. K31_LOOPGUARD_TOOL_SAFE=1 (serve) needs the patch, and the
#        server that was built must read it.
#   #189 K31_STRATA_HETERO_SLOT_PLAN=k31hso1:...  checked as k31_hetero_slot_override.hpp parses it, FNV-1a
#        64 included; unset, empty, 0 or off is off. Its ranks must be the visible GPUs and K31_STRATA_LIB
#        must read it. The plan's reserve_mib replace the arena reserves below in the engine.
#   #193 K31_DSPARK_DRAFT_PROFILE=f6-p1|f6-p2|f6-p3  the F6 draft-cap profiles of
#        review/kimi-live-draft-calibration, applied after the mode defaults so that regular and speed
#        mode do not overwrite them. A draft knob the caller gives that differs from the profile is refused.
#   K31_STRATA_MULTIMODAL_RESERVE=1  four ranks only: the arena reserve of GPU0 is at least 2350 MiB and
#        that of GPU2 (the projector) at least 3040 MiB, plus K31_STRATA_MULTIMODAL_CUSHION_MB (0-4096)
#        on both. It only raises a reserve, never lowers one.
K31_K11_LOOPGUARD_PATCH_REL="engine_patches/kimi-loopguard-tool-safe.patch"
K31_K11_LOOPGUARD_PATCH_SHA256="dd310d2f9c40e9b0ac20af8a07dff24d5209ca3b068cb845e8cb6bb95967995b"
K31_K11_MM_FLOOR_MB=(2350 0 3040 0)   # GPU0 and GPU2 floors of K31_STRATA_MULTIMODAL_RESERVE=1, 4 ranks
K31_K11_DRAFT_KNOBS=(LLAMA_DSPARK_PHASE_ADAPT LLAMA_DSPARK_THINK_MAX_K LLAMA_DSPARK_ANSWER_MAX_K LLAMA_DSPARK_P_MIN
                     LLAMA_DSPARK_CUM_P_MIN LLAMA_DSPARK_MOE_COST_RATIO)
k31_k11_draft_profile() {   # PROFILE: the values of K31_K11_DRAFT_KNOBS, in order (#193 f6-p*.env.sh)
    case "$1" in
        f6-p1) echo "0 4 6 0.0800 0.2500 0.1200" ;;
        f6-p2) echo "0 4 6 0.0300 0.0650 0.1500" ;;
        f6-p3) echo "0 2 4 0.0300 0.0650 0.1500" ;;
        *) return 1 ;;
    esac
}
for k31_name in K31_LOOPGUARD_TOOL_SAFE_PATCH K31_STRATA_MULTIMODAL_RESERVE; do
    k31_optin_switch "${k31_name}"
done
[[ -z "${K31_LOOPGUARD_TOOL_SAFE+x}" || "${K31_LOOPGUARD_TOOL_SAFE}" == 0 || "${K31_LOOPGUARD_TOOL_SAFE}" == 1 ]] ||
    k31_optin_fail "K31_LOOPGUARD_TOOL_SAFE must be unset, 0 or 1 (the engine aborts on anything else, an empty value included)"
if k31_optin_on K31_LOOPGUARD_TOOL_SAFE && ! k31_optin_on K31_LOOPGUARD_TOOL_SAFE_PATCH; then
    k31_optin_fail "K31_LOOPGUARD_TOOL_SAFE=1 needs K31_LOOPGUARD_TOOL_SAFE_PATCH=1 (#194 is not in the default chain)"
fi
if k31_optin_on K31_LOOPGUARD_TOOL_SAFE_PATCH; then
    [[ -f "${SCRIPT_DIR}/${K31_K11_LOOPGUARD_PATCH_REL}" ]] ||
        k31_optin_fail "K31_LOOPGUARD_TOOL_SAFE_PATCH=1 needs ${K31_K11_LOOPGUARD_PATCH_REL} (kimi-strata-direct/patches/kimi-loopguard-tool-safe.patch) under the launcher"
    [[ "$(sha256sum < "${SCRIPT_DIR}/${K31_K11_LOOPGUARD_PATCH_REL}" | awk '{print $1}')" == "${K31_K11_LOOPGUARD_PATCH_SHA256}" ]] ||
        k31_optin_fail "${K31_K11_LOOPGUARD_PATCH_REL} is not the merged #194 patch (sha256 differs)"
fi
K31_K11_HSO=""   # "RANKS RESERVE0,RESERVE1,..." of a valid #189 plan, empty when the plan is off
case "${K31_STRATA_HETERO_SLOT_PLAN-}" in
    ""|0|off) ;;
    *)
        K31_K11_HSO="$(python3 -c '
import os, re, sys
t = os.environb[b"K31_STRATA_HETERO_SLOT_PLAN"]
def no(why):
    sys.stderr.write(why + "\n")
    sys.exit(1)
if len(t) > 512:
    no("the plan is longer than 512 bytes")
n = rb"(0|[1-9][0-9]{0,9})"
m = re.fullmatch(rb"k31hso1:layers=" + n + rb":bands=([0-9,]+):slots=([0-9,/]+):reserve_mib=([0-9,]+):fnv=([0-9a-f]{16})", t)
if not m:
    no("the plan is not k31hso1:layers=N:bands=...:slots=...:reserve_mib=...:fnv=<16 lowercase hex digits>")
def nums(field, lo, hi):
    out = []
    for x in field.split(b","):
        if not re.fullmatch(n, x) or not lo <= int(x) <= hi:
            no("a number is not canonical or out of its range")
        out.append(int(x))
    return out
if int(m.group(1)) != 92:
    no("layers is not the engine'"'"'s 92 routed layers")
bands = nums(m.group(2), 1, 128)
if len(bands) > 4 or sum(bands) != 92:
    no("bands are not 1 to 4 counts that add up to layers")
groups = m.group(3).split(b"/")
if len(groups) > 8:
    no("more than 8 ranks")
for g in groups:
    # ---- K31 SM120 HSO-CAP BEGIN: up to 8192 slots a rank, as k31_hetero_slot_override.hpp since #1 ----
#|    counts = nums(g, 0, 4096)
#|    if len(counts) != len(bands) or sum(counts) > 4096:
#|        no("a rank does not have one slot count a band, or has more than 4096 slots")
    counts = nums(g, 0, 8192)
    if len(counts) != len(bands) or sum(counts) > 8192:
        no("a rank does not have one slot count a band, or has more than 8192 slots")
    # ---- K31 SM120 HSO-CAP END ----
reserves = nums(m.group(4), 512, 1048576)
if len(reserves) != len(groups):
    no("reserve_mib does not have one value a rank")
h = 0xcbf29ce484222325
for b in t[:t.index(b":fnv=")]:
    h = ((h ^ b) * 0x100000001b3) & 0xffffffffffffffff
if "%016x" % h != m.group(5).decode():
    no("fnv does not match the plan")
print(len(groups), ",".join(map(str, reserves)))
')" || k31_optin_fail "K31_STRATA_HETERO_SLOT_PLAN is refused (the engine would abort at startup)"
        ;;
esac
case "${K31_DSPARK_DRAFT_PROFILE-}" in
    ""|0) ;;
    f6-p1|f6-p2|f6-p3)
        read -ra k31_k11_vals <<< "$(k31_k11_draft_profile "${K31_DSPARK_DRAFT_PROFILE}")"
        for k31_i in "${!K31_K11_DRAFT_KNOBS[@]}"; do
            k31_name="${K31_K11_DRAFT_KNOBS[k31_i]}"
            [[ -z "${!k31_name+x}" || "${!k31_name}" == "${k31_k11_vals[k31_i]}" ]] ||
                k31_optin_fail "K31_DSPARK_DRAFT_PROFILE=${K31_DSPARK_DRAFT_PROFILE} sets ${k31_name}=${k31_k11_vals[k31_i]}; unset ${k31_name} or give that value"
        done
        [[ -z "${K31_DSPARK_CAUSAL_IV-}" || "${K31_DSPARK_CAUSAL_IV}" == 0 ]] ||
            k31_optin_fail "K31_DSPARK_DRAFT_PROFILE=${K31_DSPARK_DRAFT_PROFILE} is calibrated with K31_DSPARK_CAUSAL_IV=0"
        unset k31_k11_vals k31_i
        ;;
    *) k31_optin_fail "K31_DSPARK_DRAFT_PROFILE must be unset, 0, f6-p1, f6-p2 or f6-p3" ;;
esac
if k31_optin_on K31_STRATA_MULTIMODAL_RESERVE; then
    k31_optin_decimal K31_STRATA_MULTIMODAL_CUSHION_MB 0 4096
else
    [[ -z "${K31_STRATA_MULTIMODAL_CUSHION_MB+x}" ]] ||
        k31_optin_fail "K31_STRATA_MULTIMODAL_CUSHION_MB is set but needs K31_STRATA_MULTIMODAL_RESERVE=1"
fi
unset k31_name
# ---- K31 STAGE-K11 OPT-INS END ----

# Helper: build/refresh patched llama-server + libk31_strata.so (supports --build-only before shards land!)
build_strata_stack() {
    local patches=(engine_patches/0001-kimi-k31-dspark-dcut-freetoken.patch engine_patches/0002-k31-strata-dlopen-hook.patch)
    local enable_sparse_q8="${K31_ENABLE_SPARSE_Q8_MLA:-0}"
    local cuda_archs="${K31_CUDA_ARCHS:-86}"
    if [[ "${enable_sparse_q8}" == "1" ]]; then
        patches+=(engine_patches/0003-opt-in-ggml-selected-row-q8-mla.patch)
    fi
    patches+=(engine_patches/0004-k31-strata-v12-phase-policy.patch engine_patches/0005-k31-atomic-slot-save.patch engine_patches/0006-k31-validate-anchor-namespace.patch
              engine_patches/0007-k31-sglang1-online-dcut-and-conf-bridge.patch
              engine_patches/0008-ggml-cuda-ssm-conv-tail-bounds.patch
              engine_patches/0009-k31-xtml-empty-think-and-ifeval-guard.patch)
    if [[ "${K31_KDA_PREFIX_CACHE_PATCH:-0}" == "1" ]]; then   # #152, default off: the chain is unchanged when unset
        patches+=("${K31_PREFIX_CACHE_PATCH_REL}")
    fi
    # ---- K31 STAGE-K6 CHAIN BEGIN: #140 once, then #156, #166, #167, each only when its switch is 1 ----
    local k31_k6_csrc=() k31_k6_row k31_k6_on k31_k6_file k31_k6_sws k31_k6_sw k31_k6_use
    for k31_k6_row in "${K31_K6_FILES[@]}"; do
        read -r k31_k6_on _ k31_k6_file _ <<< "${k31_k6_row}"
        IFS=, read -ra k31_k6_sws <<< "${k31_k6_on}"
        k31_k6_use=0
        for k31_k6_sw in "${k31_k6_sws[@]}"; do
            if [[ "${!k31_k6_sw:-0}" == "1" ]]; then k31_k6_use=1; fi
        done
        (( k31_k6_use )) || continue
        case "${k31_k6_file}" in
            *.patch) patches+=("${k31_k6_file}") ;;
            *) k31_k6_csrc+=("${k31_k6_file}") ;;
        esac
    done
    # ---- K31 STAGE-K6 CHAIN END ----
    # ---- K31 STAGE-K11 CHAIN BEGIN: #194 last, only when K31_LOOPGUARD_TOOL_SAFE_PATCH=1 ----
    if [[ "${K31_LOOPGUARD_TOOL_SAFE_PATCH:-0}" == "1" ]]; then
        patches+=("${K31_K11_LOOPGUARD_PATCH_REL}")
    fi
    # ---- K31 STAGE-K11 CHAIN END ----
    local patch_hash
    patch_hash="$(cd "${SCRIPT_DIR}" && sha256sum "${patches[@]}" | sha256sum | awk '{print $1}')"
    local desired_stamp="${LLAMA_COMMIT}-${cuda_archs}-spq8=${enable_sparse_q8}-${patch_hash}"
    # ---- K31 STAGE-K6 STAMP BEGIN: the copied headers are part of what gets built ----
    if (( ${#k31_k6_csrc[@]} )); then
        desired_stamp+="-k6csrc=$(cd "${SCRIPT_DIR}" && sha256sum "${k31_k6_csrc[@]}" | sha256sum | awk '{print $1}')"
    fi
    # ---- K31 STAGE-K6 STAMP END ----
    local stamp_file="${LLAMA_SRC}/.k31_patch_stamp"
    local ref_args=()
    if [[ -d "${SCRIPT_DIR}/reference_repos/llama.cpp/.git" ]]; then
        ref_args=(--reference-if-able "${SCRIPT_DIR}/reference_repos/llama.cpp")
    fi

    local need_rebuild=0
    if [[ ! -d "${LLAMA_SRC}/.git" ]]; then
        git clone "${ref_args[@]}" https://github.com/ggml-org/llama.cpp.git "${LLAMA_SRC}"
        git -C "${LLAMA_SRC}" checkout --detach "${LLAMA_COMMIT}"
    fi
    if [[ ! -f "${stamp_file}" || "$(cat "${stamp_file}")" != "${desired_stamp}" ]]; then
        (
            index_dir="$(mktemp -d)"
            trap 'rm -f "${index_dir}/index"; rmdir "${index_dir}"' EXIT
            export GIT_INDEX_FILE="${index_dir}/index"
            local matching_tree="" current_tree
            git -C "${LLAMA_SRC}" read-tree "${LLAMA_COMMIT}"
            if git -C "${LLAMA_SRC}" diff --no-ext-diff --quiet; then
                matching_tree="$(git -C "${LLAMA_SRC}" write-tree)"
            fi
            for patch in "${patches[@]}"; do
                git -C "${LLAMA_SRC}" apply --cached "${SCRIPT_DIR}/${patch}"
                if git -C "${LLAMA_SRC}" diff --no-ext-diff --quiet; then
                    matching_tree="$(git -C "${LLAMA_SRC}" write-tree)"
                fi
            done
            current_tree="$(git -C "${LLAMA_SRC}" write-tree)"
            if [[ -z "${matching_tree}" ]]; then
                echo "[FATAL] Existing checkout differs from every prefix of the managed patch chain: ${LLAMA_SRC}" >&2
                exit 1
            fi
            if [[ "${matching_tree}" != "${current_tree}" ]]; then
                git -C "${LLAMA_SRC}" diff --no-ext-diff --binary "${matching_tree}" "${current_tree}" | \
                    git -C "${LLAMA_SRC}" apply
            fi
        )
        # ---- K31 STAGE-K6 CSRC BEGIN: the stitches include these headers from ggml/src/ggml-cuda ----
        local k31_k6_hdr
        for k31_k6_hdr in "${k31_k6_csrc[@]}"; do
            install -m 0644 "${SCRIPT_DIR}/${k31_k6_hdr}" "${LLAMA_SRC}/ggml/src/ggml-cuda/${k31_k6_hdr##*/}"
        done
        # ---- K31 STAGE-K6 CSRC END ----
        need_rebuild=1
    fi

    local cmake_sparse_args=()
    if [[ "${enable_sparse_q8}" == "1" ]]; then
        cmake_sparse_args=(-DK31_ENABLE_SPARSE_Q8_MLA=ON)
    fi

    if [[ "${need_rebuild}" -eq 1 || ! -x "${LLAMA_SRC}/build/bin/llama-server" ]]; then
        echo "[2/5] Compiling llama-server for CUDA SM(${cuda_archs}) + Zen 3 (znver3 AVX2+BMI2+FMA)..."
        cmake -B "${LLAMA_SRC}/build" -S "${LLAMA_SRC}" \
            -DGGML_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES="${cuda_archs}" \
            -DGGML_NATIVE=OFF \
            "${cmake_sparse_args[@]}" \
            -DCMAKE_CXX_FLAGS="-O3 -march=znver3 -mavx2 -mfma -mf16c -mbmi2" \
            -DCMAKE_C_FLAGS="-O3 -march=znver3 -mavx2 -mfma -mf16c -mbmi2"
        local build_jobs="${K31_BUILD_JOBS:-6}"
        if [[ ! "${build_jobs}" =~ ^[1-6]$ ]]; then
            echo "[FATAL] K31_BUILD_JOBS must be between 1 and 6" >&2
            exit 1
        fi
        cmake --build "${LLAMA_SRC}/build" --target llama-server llama-cli -j "${build_jobs}"
        echo "${desired_stamp}" > "${stamp_file}"
    fi

    STRATA_SO="${SCRIPT_DIR}/k31_hybrid_engine/libk31_strata.so"
    local plugin_stamp
    plugin_stamp="$(
        cd "${SCRIPT_DIR}"
        printf '%s\n' "${desired_stamp}" "${LLAMA_SRC}"
        nvcc --version
        # ---- K31 SM120 STAMP BEGIN: every k31_hybrid_engine/*.{h,hpp,cuh,cu} is part of the plugin stamp ----
        # The seven files main named come first, in the order main used, so the stamp does not change while they
        # are the only ones. Any other header or source beside them follows in C-locale order, so editing
        # it rebuilds libk31_strata.so. A missing one of the seven still fails the launch, as on main.
#|        sha256sum 02_build_and_serve_patched_dspark_epyc.sh k31_hybrid_engine/k31_strata_backend.{cu,h}             k31_hybrid_engine/k31_host_budget.h k31_hybrid_engine/k31_mixed_arena.h k31_hybrid_engine/k31_prefill_3tier_csr.cuh k31_hybrid_engine/iq2_xxs_tables.cuh
        k31_sm120_src=(k31_hybrid_engine/k31_strata_backend.{cu,h} k31_hybrid_engine/k31_host_budget.h
                       k31_hybrid_engine/k31_mixed_arena.h k31_hybrid_engine/k31_prefill_3tier_csr.cuh
                       k31_hybrid_engine/iq2_xxs_tables.cuh)
        LC_ALL=C
        shopt -s nullglob
        for k31_sm120_f in k31_hybrid_engine/*.{h,hpp,cuh,cu}; do
            [[ " ${k31_sm120_src[*]} " == *" ${k31_sm120_f} "* ]] || k31_sm120_src+=("${k31_sm120_f}")
        done
        sha256sum 02_build_and_serve_patched_dspark_epyc.sh "${k31_sm120_src[@]}"
        # ---- K31 SM120 STAMP END ----
    )"
    plugin_stamp="$(printf '%s' "${plugin_stamp}" | sha256sum | awk '{print $1}')"
    if [[ -f "${STRATA_SO}" && -f "${STRATA_SO}.stamp" && "$(cat "${STRATA_SO}.stamp")" == "${plugin_stamp}" ]]; then
        return
    fi

    local nvcc_gencodes=()
    IFS=';' read -ra ARCH_LIST <<< "${cuda_archs}"
    for a in "${ARCH_LIST[@]}"; do
        [[ -n "${a}" ]] && nvcc_gencodes+=(-gencode "arch=compute_${a},code=sm_${a}")
    done
    echo "[3/5] Compiling K31-Strata v12 (Exact-Width 3-Tier CSR Prefill + LPT Cold Balance + 24-Core CCD SpinPool)..."
    nvcc -O3 -shared -std=c++17 -Xcompiler "-fPIC -O3 -march=znver3 -mavx2 -mfma -mf16c -mbmi2 -pthread" \
        "${nvcc_gencodes[@]}" \
        -I"${LLAMA_SRC}/ggml/include" -I"${LLAMA_SRC}/ggml/src" -I"${SCRIPT_DIR}/k31_hybrid_engine" \
        "${SCRIPT_DIR}/k31_hybrid_engine/k31_strata_backend.cu" \
        -L"${LLAMA_SRC}/build/bin" -Xlinker -rpath,"${LLAMA_SRC}/build/bin" \
        -o "${STRATA_SO}.tmp.$$" -lggml-base -lcublas -lcudart -ldl -lpthread
    mv -f "${STRATA_SO}.tmp.$$" "${STRATA_SO}"
    printf '%s\n' "${plugin_stamp}" > "${STRATA_SO}.stamp"
}

if [[ "${LAUNCH_ACTION}" == "build-only" ]]; then
    build_strata_stack
    echo "[BuildOnly OK] Built ${LLAMA_SRC}/build/bin/llama-server and ${STRATA_SO}"
    exit 0
fi

# Fail-closed artifact, GGUF header, & on-disk tensor head+tail SHA256 guard (prevents serving incomplete/swapped/double-swizzled weights!)
SEALED_MATRY_SHARDS="$(python3 -c '
import os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[3]) / "forgeworld_sync"))
import forge_v11_matryoshka_4gpu as fm
import stamp_local_split_headers as sls

mdir = pathlib.Path(sys.argv[1])
m12 = int(sys.argv[2]) != 0
shards = sorted(mdir.glob("*-of-00047.gguf"))
if len(shards) != 47:
    raise SystemExit(f"[FATAL] Expected 47 GGUF shards in {mdir}, found {len(shards)}")
for idx, sp in enumerate(shards, start=1):
    exp_suf = f"-{idx:05d}-of-00047.gguf"
    if not sp.name.endswith(exp_suf):
        raise SystemExit(f"[FATAL] Shard numbering mismatch at #{idx}: got {sp.name!r}, expected suffix {exp_suf!r}")
mf_path = mdir / "matryoshka_forge_manifest.json"
if not m12:
    if mf_path.exists() or "matryoshka" in mdir.name.lower():
        raise SystemExit(
            f"[FATAL] Refusing to serve forged Matryoshka-12S directory {mdir} with K31_STRATA_MATRYOSHKA_12S=0 "
            "(would Option-1A double-swizzle 4+4+4 stripes)! Set K31_STRATA_MATRYOSHKA_12S=1."
        )
    try:
        fm.parse_local_gguf_header(shards[0])
    except Exception as exc:
        raise SystemExit(f"[FATAL] Invalid GGUF header on {shards[0]}: {exc}")
    print("0")
else:
    if not mf_path.is_file():
        raise SystemExit(f"[FATAL] K31_STRATA_MATRYOSHKA_12S=1 requires {mf_path} (refusing to serve unforged layout)!")
    verify_full = os.environ.get("K31_VERIFY_FULL_SHARD_SHA256", "0").strip() == "1"
    try:
        mf = fm.verify_matryoshka_model_dir_on_disk(mdir, verify_full_shard_sha256=verify_full, require_all_47_shard_sha256=verify_full)
    except Exception as exc:
        raise SystemExit(str(exc))
    has_sealed_sha = bool(mf.get("shard_sha256"))
    if has_sealed_sha:
        metas = [sls._read_header_meta(sp) for sp in shards]
        tot_t = sum(tc for tc, _ in metas)
        unstamped = [
            sp.name for idx, (sp, (_, found)) in enumerate(zip(shards, metas))
            if not (found.get("split.no") == idx and found.get("split.count") == 47 and found.get("split.tensors.count") == tot_t)
        ]
        if unstamped:
            raise SystemExit(
                f"[FATAL] Sealed Matryoshka directory {mdir} has shard_sha256 digests in manifest, "
                f"but {len(unstamped)} shard(s) lack split.* headers ({unstamped[:3]}). Refusing to mutate sealed shards!"
            )
    print("1" if has_sealed_sha else "0")
' "${MODEL_DIR}" "${K31_STRATA_MATRYOSHKA_12S}" "${SCRIPT_DIR}")"

if [[ "${LAUNCH_ACTION}" == "check-layout-only" ]]; then
    echo "[LayoutCheck OK] Verified ${MODEL_DIR} matches K31_STRATA_MATRYOSHKA_12S=${K31_STRATA_MATRYOSHKA_12S} (matry_knobs='${VALIDATED_MATRY_KNOBS_LINE}')"
    exit 0
fi

# ---- K31 DEVICE-ORDER PIN BEGIN: CUDA ordinals follow the PCI bus (kimi-pro5000-preflight.md) ----
# CUDA's default FASTEST_FIRST order makes a faster card CUDA0. With a mixed rig that silently moves
# every per-rank setting below (reserves, tensor split, projector, draft rank) onto the wrong card,
# and makes a numeric CUDA_VISIBLE_DEVICES mean something other than the nvidia-smi index.
if [[ -n "${CUDA_DEVICE_ORDER-}" && "${CUDA_DEVICE_ORDER}" != PCI_BUS_ID ]]; then
    echo "[FATAL] CUDA_DEVICE_ORDER='${CUDA_DEVICE_ORDER}': the per-rank settings assume PCI_BUS_ID order." >&2
    exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# ---- K31 DEVICE-ORDER PIN END ----
# The supervisor supplies the verified rig UUIDs with the display first.
# Honor explicit CUDA masks and pick defaults from the resulting rank count.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${K31_GUARD_CUDA_UUIDS:?missing verified rig GPU inventory}}"
IFS=, read -ra CUDA_RANKS <<< "${CUDA_VISIBLE_DEVICES}"
N_VISIBLE_GPUS="${#CUDA_RANKS[@]}"
case "${N_VISIBLE_GPUS}" in
    3)
        DEFAULT_TENSOR_SPLIT=30,34,29
        # ---- K31 SM120 MMPROJ3 BEGIN: K31_MMPROJ_DEVICE moves the projector (checked after the case) ----
#|        MMPROJ_DEVICE=CUDA1
        MMPROJ_DEVICE="${K31_MMPROJ_DEVICE:-CUDA1}"
        # ---- K31 SM120 MMPROJ3 END ----
        DEFAULT_DRAFT_RANK=2
        GPU_RESERVES=(6500 5200 7600)
        # Three ranks have not been measured: one policy, the original values with the context allowance.
        if [[ "${K31_STRATA_RESERVE_POLICY:-1}" != 1 ]]; then
            echo "[FATAL] K31_STRATA_RESERVE_POLICY='${K31_STRATA_RESERVE_POLICY}': three ranks have policy 1 only." >&2
            exit 1
        fi
        RESERVE_POLICY=1
        RESERVE_CTX_ALLOWANCE=1
        RESERVE_MAX_CTX=0
        ;;
    4)
        DEFAULT_TENSOR_SPLIT=24,24,24,28
        # ---- K31 SM120 MMPROJ4 BEGIN: K31_MMPROJ_DEVICE moves the projector (checked after the case) ----
#|        MMPROJ_DEVICE=CUDA2
        MMPROJ_DEVICE="${K31_MMPROJ_DEVICE:-CUDA2}"
        # ---- K31 SM120 MMPROJ4 END ----
        DEFAULT_DRAFT_RANK=3
        # Two versioned policies for the arena reserve of each rank, chosen with K31_STRATA_RESERVE_POLICY.
        # A K31_STRATA_RESERVE_GPU<n>_MB given by the caller wins under either policy.
        #   1  The original defaults (default), which grow with the context. Unchanged, so that an
        #      earlier load reproduces exactly and a load without Fable mode keeps room for the
        #      engine's rank 0 requirement (2,600 MiB before registration, 1,800 MiB after).
        #   2  Measured use, opt-in. What each rank needs outside the expert arena, measured on the
        #      reference machine at 8,192, 131,072 and 139,264 cells (the same within 16 MiB), is
        #      1,710 / 1,745 / 2,935 / 5,390 MiB for 640 MiB free at the lowest point of a short-prompt
        #      panel. These values aim at 1,024 MiB free, twice the 512 MiB floor of the card memory
        #      rule (docs/measurement.md), because no prompt near the context has been measured yet.
        #      The caches and compute buffers of the context are allocated before the arena is sized,
        #      so the reserve does not grow with the context. The measurements hold only under the
        #      conditions they were made in, and the launcher refuses policy 2 outside them:
        #        - the engine's uniform floor (512 MiB, plus the separate 800 MiB registration reserve
        #          until the host store is registered), which the engine applies only when the caller
        #          has set K31_STRATA_FABLE_K1=1 with K31_GPU_HEADLESS=1 and the teardown marker. This
        #          script never sets K31_STRATA_FABLE_K1;
        #        - the draft model on its default rank (3);
        #        - at most 139,264 cells.
        #      Outside the last two the caller gives all four reserves from a memory check made in
        #      that configuration with both models loaded, or selects policy 1.
        # The arena reserve is not the engine's free-memory floor. The engine checks that floor and its
        # registration reserve itself, before and after registration ([K31-Strata DIRECT VRAM]).
        RESERVE_POLICY="${K31_STRATA_RESERVE_POLICY:-1}"
        case "${RESERVE_POLICY}" in
            1) GPU_RESERVES=(6100 2800 3500 6800); RESERVE_CTX_ALLOWANCE=1; RESERVE_MAX_CTX=0 ;;
            2) GPU_RESERVES=(2120 2160 3350 5800); RESERVE_CTX_ALLOWANCE=0; RESERVE_MAX_CTX=139264 ;;
            *) echo "[FATAL] K31_STRATA_RESERVE_POLICY must be 1 or 2, got '${RESERVE_POLICY}'" >&2; exit 1 ;;
        esac
        ;;
    *)
        echo "[FATAL] Expected 3 or 4 CUDA ranks, found ${N_VISIBLE_GPUS}: ${CUDA_VISIBLE_DEVICES}" >&2
        exit 1
        ;;
esac
# ---- K31 SM120 MMPROJ BEGIN: K31_MMPROJ_DEVICE must name a visible CUDA rank ----
# Unset or empty keeps main's projector (CUDA1 for three ranks, CUDA2 for four). CUDA3 puts it on the
# RTX PRO 6000 at rank 3; the multimodal floor follows it (SM120 MM-FLOOR below).
if [[ -n "${K31_MMPROJ_DEVICE-}" ]]; then
    if [[ ! "${K31_MMPROJ_DEVICE}" =~ ^CUDA(0|[1-9][0-9]?)$ ]] || (( BASH_REMATCH[1] >= N_VISIBLE_GPUS )); then
        echo "[FATAL] K31_MMPROJ_DEVICE='${K31_MMPROJ_DEVICE}' must be CUDA0 to CUDA$(( N_VISIBLE_GPUS - 1 )) (${N_VISIBLE_GPUS} ranks are visible)" >&2
        exit 1
    fi
fi
# ---- K31 SM120 MMPROJ END ----
DRAFT_DEVICE="${K31_DRAFT_DEVICE:-CUDA${DEFAULT_DRAFT_RANK}}"
echo "[GPU Order] ${N_VISIBLE_GPUS} CUDA ranks: ${CUDA_VISIBLE_DEVICES}; projector=${MMPROJ_DEVICE}; DSpark=${DRAFT_DEVICE}"

# Ensure all 47 shard headers carry split.no / split.count / split.tensors.count (already verified above when sealed!), then evict shard page-cache!
[[ "${SEALED_MATRY_SHARDS}" == 1 ]] || { echo "R0 requires sealed shards" >&2; exit 1; }

if [[ "${K31_R0_KEEP_PAGE_CACHE:-0}" != 1 ]]; then
    sync || true
    python3 -c '
import glob, os, sys
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.gguf"))):
    try:
        fd = os.open(p, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except Exception:
        pass
' "${MODEL_DIR}"
fi

if (( NO_REBUILD )); then
    STRATA_SO="${SCRIPT_DIR}/k31_hybrid_engine/libk31_strata.so"
    if [[ ! -x "${LLAMA_SRC}/build/bin/llama-server" || ! -r "${STRATA_SO}" ||
          ! -s "${LLAMA_SRC}/.k31_patch_stamp" || ! -s "${STRATA_SO}.stamp" ]]; then
        echo "[FATAL] --no-rebuild requires the existing llama-server, ${STRATA_SO}, and both build stamps" >&2
        exit 1
    fi
    echo "[Build] Reusing the existing llama-server and ${STRATA_SO}"
else
    build_strata_stack
fi

DSPARK_GGUF="${K31_DSPARK_GGUF:-${MODEL_DIR}/inferact-kimi-k31-dspark-q8_0.gguf}"
if [[ ! -f "${DSPARK_GGUF}" && "${K31_SPEC_TYPE:-draft-dspark}" == *draft-dspark* ]]; then
    echo "[FATAL] Missing DSpark GGUF: ${DSPARK_GGUF}" >&2
    exit 1
fi

SHARD_01="$(ls "${MODEL_DIR}"/*-00001-of-00047.gguf | head -n 1)"
MMPROJ="${MODEL_DIR}/kimi-k31-mmproj-f16.gguf"

# Lift the process memlock limit so Strata can register the cold weight arena.
ulimit -l unlimited 2>/dev/null || true

FORCE_SINGLE_SOCKET_NODE="${K31_FORCE_SINGLE_SOCKET_NODE:--1}"

# WP4-S4: Discover (package, L3 CCD) physical topology (strictly <= 32 physical cores on Socket FORCE_SINGLE_SOCKET_NODE when >= 0,
# allocating 3 physical cores/CCD = 24 SpinPool cores + 1 physical core/CCD = 8 control/CUDA/OS cores across 8 CCDs!)
read -r AUTO_SPIN_THREADS AUTO_CTRL_THREADS AUTO_CTRL_MASK AUTO_SOCK_CPUS AUTO_SPIN_CORES < <(python3 - "${FORCE_SINGLE_SOCKET_NODE}" <<'PYEOF'
import glob, os, sys

force_node = int(sys.argv[1])

def parse_cpulist(txt: str) -> list[int]:
    out = []
    for part in txt.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out

eff = set(os.sched_getaffinity(0))
if not eff:
    raise SystemExit("[FATAL] Process affinity has no allowed CPUs!")

if force_node >= 0:
    np = f"/sys/devices/system/node/node{force_node}/cpulist"
    if not os.path.exists(np):
        raise SystemExit(f"[FATAL] Requested K31_FORCE_SINGLE_SOCKET_NODE={force_node} missing {np}!")
    nset = set(parse_cpulist(open(np).read()))
    if not nset:
        raise SystemExit(f"[FATAL] Requested K31_FORCE_SINGLE_SOCKET_NODE={force_node} has empty cpulist {np}!")
    eff = (eff & nset) if eff is not None else nset
    if not eff:
        raise SystemExit(f"[FATAL] Empty intersection between process CPU affinity and NUMA node {force_node}!")

ccds = {}
for p in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list")):
    d = os.path.basename(os.path.dirname(os.path.dirname(p)))
    if not (d.startswith("cpu") and d[3:].isdigit()):
        continue
    cpu = int(d[3:])
    if eff is not None and cpu not in eff:
        continue
    raw = open(p).read().strip()
    if not raw:
        continue
    sibs = sorted(c for c in parse_cpulist(raw) if eff is None or c in eff)
    if not sibs or cpu != sibs[0]:
        continue
    pkg_p = f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id"
    l3_p = f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/id"
    if force_node >= 0 and (not os.path.exists(pkg_p) or not os.path.exists(l3_p)):
        raise SystemExit(f"[FATAL] Missing CPU package/L3 topology sysfs for cpu{cpu} ({pkg_p}, {l3_p})!")
    pkg = int(open(pkg_p).read().strip()) if os.path.exists(pkg_p) else 0
    l3 = int(open(l3_p).read().strip()) if os.path.exists(l3_p) else 0
    ccds.setdefault((pkg, l3), []).append(cpu)

for k in ccds:
    ccds[k].sort()

# When single-socket bound (or native 8-CCD EPYC), cap to <= 4 physical cores/CCD (<= 32 physical cores = EPYC 7543 envelope!)
if force_node >= 0 and len(ccds) >= 8:
    sel_keys = sorted(ccds.keys())[:8]
    ccds = {k: ccds[k][:4] for k in sel_keys if len(ccds[k]) >= 1}

all_phys = [c for _, v in sorted(ccds.items()) for c in v]
if force_node >= 0 and len(all_phys) > 32:
    all_phys = all_phys[:32]
total_phys = len(all_phys)
fmt = lambda xs: ",".join(str(x) for x in xs) if xs else "NONE"

if len(ccds) == 8 and all(3 <= len(v) <= 4 for v in ccds.values()) and total_phys > 24:
    spin_c = []
    ctrl_c = []
    for _, v in sorted(ccds.items()):
        spin_c.extend(v[:3])
        ctrl_c.extend(v[3:])
    sock_c = spin_c + ctrl_c
    mask = f"0x{sum(1 << c for c in ctrl_c):08x}"
    print(f"24 {len(ctrl_c)} {mask} {fmt(sock_c)} {fmt(spin_c)}")
elif total_phys >= 8:
    n_ctrl = 4 if total_phys >= 16 else 2
    n_spin = min(28, total_phys - n_ctrl)
    spin_c = all_phys[:n_spin]
    ctrl_c = all_phys[n_spin:n_spin + n_ctrl]
    sock_c = spin_c + ctrl_c
    mask = f"0x{sum(1 << c for c in ctrl_c):08x}"
    print(f"{n_spin} {n_ctrl} {mask} {fmt(sock_c)} {fmt(spin_c)}")
elif total_phys >= 2:
    n_ctrl = 1
    n_spin = total_phys - 1
    spin_c = all_phys[:n_spin]
    ctrl_c = all_phys[n_spin:]
    sock_c = spin_c + ctrl_c
    mask = f"0x{sum(1 << c for c in ctrl_c):08x}"
    print(f"{n_spin} {n_ctrl} {mask} {fmt(sock_c)} {fmt(spin_c)}")
else:
    raise SystemExit("[FATAL] At least two allowed physical cores are required for separate worker/control pools!")
PYEOF
)

# K31-Strata v11 + WP4-S4..S6 live-calibrated environment
export LD_LIBRARY_PATH="${LLAMA_SRC}/build/bin:${LD_LIBRARY_PATH:-}"
export LLAMA_DROP_PAGE_CACHE=1
export K31_STRATA_MOE=1
# ---- K31 SM120 STRATA-PATHS BEGIN: the plugin and its direct cold index default beside this script ----
#|export K31_STRATA_LIB="${K31_STRATA_LIB:-/var/tmp/romed8-post-reboot.h1uc3p6I/direct-read-report/fable-dec10-25tps/strata-k1/build/libk31_strata_direct.so}"
#|export K31_STRATA_DIRECT_COLD_INDEX="/var/tmp/romed8-post-reboot.h1uc3p6I/direct-read-report/strata-direct/source-index.tsv"
# K31_STRATA_LIB defaults to what build.sh (beside this script) writes. An unset or empty
# K31_STRATA_DIRECT_COLD_INDEX is regenerated beside this script from the shard headers of MODEL_DIR on every
# launch, so it cannot go stale or point at a directory a reboot removed; a path the caller gives must exist.
export K31_STRATA_LIB="${K31_STRATA_LIB:-${K31_LAUNCH_DIR}/libk31_strata_direct.so}"
if [[ ! -r "${K31_STRATA_LIB}" ]]; then
    echo "[FATAL] K31_STRATA_LIB='${K31_STRATA_LIB}' cannot be read. Build it with kimi-strata-direct/scripts/build.sh or set K31_STRATA_LIB." >&2
    exit 1
fi
if [[ -z "${K31_STRATA_DIRECT_COLD_INDEX-}" ]]; then
    K31_STRATA_DIRECT_COLD_INDEX="${K31_LAUNCH_DIR}/source-index.tsv"
    python3 "${K31_LAUNCH_DIR}/generate_source_index.py" "${MODEL_DIR}" -o "${K31_STRATA_DIRECT_COLD_INDEX}" || exit 1
elif [[ ! -r "${K31_STRATA_DIRECT_COLD_INDEX}" ]]; then
    echo "[FATAL] K31_STRATA_DIRECT_COLD_INDEX='${K31_STRATA_DIRECT_COLD_INDEX}' cannot be read. Unset it to regenerate it from ${MODEL_DIR}." >&2
    exit 1
fi
export K31_STRATA_DIRECT_COLD_INDEX
# ---- K31 SM120 STRATA-PATHS END ----
export K31_STRATA_DMA_MODE="${K31_STRATA_DMA_MODE:-sm_uint4}"
export K31_LOAD_MODE=mmap
# ---- K31 SM120 ARENA BEGIN: the caller's K31_STRATA_MIXED_ARENA is kept; unset or empty is 1, as before ----
#|export K31_STRATA_MIXED_ARENA=1
case "${K31_STRATA_MIXED_ARENA-}" in
    ""|1) export K31_STRATA_MIXED_ARENA=1 ;;
    0)
        if [[ -n "${K31_K11_HSO-}" ]]; then
            echo "[FATAL] K31_STRATA_MIXED_ARENA=0 with K31_STRATA_HETERO_SLOT_PLAN: the engine reads a slot plan only with the mixed arena" >&2
            exit 1
        fi
        export K31_STRATA_MIXED_ARENA=0
        echo "[Mixed arena] off: K31_STRATA_MIXED_ARENA=0 from the caller"
        ;;
    *) echo "[FATAL] K31_STRATA_MIXED_ARENA must be unset, 0 or 1, got '${K31_STRATA_MIXED_ARENA}'" >&2; exit 1 ;;
esac
# ---- K31 SM120 ARENA END ----
# ---- K31 SM120 FATBIN BEGIN: optional check that each CUDA binary has a real cubin for every listed SM ----
# K31_VERIFY_FATBIN_ARCHS=86,120 (the 3090 / 3090 Ti and the RTX PRO 6000). Unset, empty or 0 skips it.
# cuobjdump --list-elf must list sm_<N> in the ggml CUDA library (llama-server in a static build) and in
# K31_STRATA_LIB. A number without a letter also matches its a/f variant (120 matches sm_120a); 120a
# matches only sm_120a. A card without its cubin falls back to PTX JIT or fails at its first kernel.
case "${K31_VERIFY_FATBIN_ARCHS-}" in
    ""|0) ;;
    *)
        [[ "${K31_VERIFY_FATBIN_ARCHS}" =~ ^[1-9][0-9]{1,2}[a-z]?(,[1-9][0-9]{1,2}[a-z]?)*$ ]] ||
            k31_optin_fail "K31_VERIFY_FATBIN_ARCHS must be SM numbers joined by commas, such as 86,120; got '${K31_VERIFY_FATBIN_ARCHS}'"
        command -v cuobjdump >/dev/null || k31_optin_fail "K31_VERIFY_FATBIN_ARCHS needs cuobjdump on PATH"
        if [[ -e "${LLAMA_SRC}/build/bin/libggml-cuda.so" ]]; then
            k31_sm120_bins=("${LLAMA_SRC}/build/bin/libggml-cuda.so" "${K31_STRATA_LIB}")
        else
            k31_sm120_bins=("${LLAMA_SRC}/build/bin/llama-server" "${K31_STRATA_LIB}")
        fi
        for k31_sm120_bin in "${k31_sm120_bins[@]}"; do
            [[ -r "${k31_sm120_bin}" ]] || k31_optin_fail "K31_VERIFY_FATBIN_ARCHS: ${k31_sm120_bin} cannot be read"
            k31_sm120_elfs="$(cuobjdump --list-elf "${k31_sm120_bin}" 2>&1)" ||
                k31_optin_fail "K31_VERIFY_FATBIN_ARCHS: cuobjdump --list-elf ${k31_sm120_bin##*/} failed"
            for k31_sm120_arch in ${K31_VERIFY_FATBIN_ARCHS//,/ }; do
                k31_sm120_pat="sm_${k31_sm120_arch}"
                [[ "${k31_sm120_arch}" =~ [a-z]$ ]] || k31_sm120_pat+="[a-z]?"
                grep -Eq "(^|[^0-9a-z_])${k31_sm120_pat}([^0-9a-z]|$)" <<< "${k31_sm120_elfs}" ||
                    k31_optin_fail "K31_VERIFY_FATBIN_ARCHS: ${k31_sm120_bin##*/} has no sm_${k31_sm120_arch} cubin"
            done
        done
        echo "[Fatbin] sm_${K31_VERIFY_FATBIN_ARCHS//,/ sm_} cubins in ${k31_sm120_bins[*]##*/}"
        unset k31_sm120_bins k31_sm120_bin k31_sm120_elfs k31_sm120_arch k31_sm120_pat
        ;;
esac
# ---- K31 SM120 FATBIN END ----

# ---- K31 OPT-IN CONSUMERS BEGIN: a switch that is on must reach code that reads it ----
# Each opt-in that is on is looked for, by name, in the binary that reads it, so a server built
# without #152 or a K31_STRATA_LIB without #151/#155 is refused instead of silently ignoring it.
k31_optin_reads() {   # BINARY NAME...
    local bin="$1" name
    shift
    [[ -r "${bin}" ]] || k31_optin_fail "${bin} is needed to check $1 but cannot be read"
    for name in "$@"; do
        LC_ALL=C grep -aqF -- "${name}" "${bin}" || k31_optin_fail "$name is set but ${bin##*/} does not read it (build it with the change that adds it)"
    done
}
k31_optin_names=()
if k31_optin_on K31_KDA_PREFIX_CACHE_FIX || k31_optin_on K31_KDA_PREFIX_CACHE_DIAG; then
    k31_optin_reads "$( [[ -e "${LLAMA_SRC}/build/bin/libllama-server-impl.so" ]] && echo "${LLAMA_SRC}/build/bin/libllama-server-impl.so" || echo "${LLAMA_SRC}/build/bin/llama-server" )" K31_KDA_PREFIX_CACHE_FIX
    k31_optin_names+=("#152 prefix cache fix=${K31_KDA_PREFIX_CACHE_FIX:-0} verify=${K31_KDA_PREFIX_CACHE_VERIFY:-0} diag=${K31_KDA_PREFIX_CACHE_DIAG:-0}")
fi
if k31_optin_on K31_STRATA_HOT_IQ2_V2; then
    k31_optin_reads "${K31_STRATA_LIB}" K31_STRATA_HOT_IQ2_V2
    k31_optin_names+=("#155 hot IQ2 v2")
fi
if k31_optin_on K31_STRATA_LATE_ALL3; then
    k31_optin_reads "${K31_STRATA_LIB}" K31_STRATA_LATE_ALL3_SIDECAR
    k31_optin_names+=("#151 late all3 ${K31_STRATA_LATE_ALL3_PROFILE} from ${K31_STRATA_LATE_ALL3_START_LAYER}")
fi
if k31_optin_on K31_STRATA_MQR; then
    k31_optin_reads "${K31_STRATA_LIB}" K31_STRATA_MQR_PATCH
    k31_optin_names+=("#151 MQR")
fi
if k31_optin_on K31_STRATA_HETERO_RUNTIME; then   # #154 is a header and an offline replay: on, it needs a stitched engine
    k31_optin_reads "${K31_STRATA_LIB}" K31_STRATA_HETERO_RUNTIME
    k31_optin_names+=("#154 heterogeneous runtime")
fi
if [[ -n "${K31_STRATA_DEMAND_TRACE+x}" ]]; then
    k31_optin_reads "${K31_STRATA_LIB}" K31_STRATA_DEMAND_TRACE
    k31_optin_names+=("#154 demand trace")
fi
if (( ${#k31_optin_names[@]} )); then
    echo "[Opt-ins] $(IFS=';'; echo "${k31_optin_names[*]}")"
fi
unset k31_optin_names
# ---- K31 OPT-IN CONSUMERS END ----
# ---- K31 STAGE-K6 CONSUMERS BEGIN: #156 #166 #167 switches must reach the library that reads them ----
# A shared build loads libggml-cuda.so and libllama.so from build/bin; a static build has both in
# llama-server. #166 is read twice: by the ggml-cuda fusion and by the Kimi graph in libllama.
k31_k6_lib() {   # NAME: build/bin/libNAME.so when the build made one, else llama-server
    if [[ -e "${LLAMA_SRC}/build/bin/lib$1.so" ]]; then
        echo "${LLAMA_SRC}/build/bin/lib$1.so"
    else
        echo "${LLAMA_SRC}/build/bin/llama-server"
    fi
}
k31_k6_names=()
if k31_optin_on K31_KDA_6PROJ_FUSED; then
    k31_optin_reads "$(k31_k6_lib ggml-cuda)" K31_KDA_6PROJ_FUSED
    k31_k6_names+=("#156 KDA 6-proj fused")
fi
if k31_optin_on K31_SITU_FUSED; then
    k31_optin_reads "$(k31_k6_lib ggml-cuda)" K31_SITU_FUSED
    k31_optin_reads "$(k31_k6_lib llama)" K31_SITU_FUSED
    k31_k6_names+=("#166 SiTU fused")
fi
if k31_optin_on K31_RES_MIX_FUSED; then
    k31_optin_reads "$(k31_k6_lib ggml-cuda)" K31_RES_MIX_FUSED
    k31_k6_names+=("#167 res_mix fused")
fi
if (( ${#k31_k6_names[@]} )); then
    echo "[Opt-ins stage-k6] $(IFS=';'; echo "${k31_k6_names[*]}")"
fi
unset k31_k6_names
# ---- K31 STAGE-K6 CONSUMERS END ----
# ---- K31 STAGE-K11 CONSUMERS BEGIN: #194 and #189 must reach the binary that reads them ----
# A shared build has the sampler and drafter of #194 in libllama-common.so; a static build has them
# in llama-server. #189 is read by the Strata library.
k31_k11_names=()
if k31_optin_on K31_LOOPGUARD_TOOL_SAFE_PATCH; then
    if [[ -e "${LLAMA_SRC}/build/bin/libllama-common.so" ]]; then
        k31_optin_reads "${LLAMA_SRC}/build/bin/libllama-common.so" K31_LOOPGUARD_TOOL_SAFE
    else
        k31_optin_reads "${LLAMA_SRC}/build/bin/llama-server" K31_LOOPGUARD_TOOL_SAFE
    fi
    k31_k11_names+=("#194 tool-safe LoopGuard patch, switch=${K31_LOOPGUARD_TOOL_SAFE:-unset}")
fi
if [[ -n "${K31_K11_HSO-}" ]]; then
    k31_optin_reads "${K31_STRATA_LIB}" K31_STRATA_HETERO_SLOT_PLAN
    k31_k11_names+=("#189 hetero slot plan, ${K31_K11_HSO%% *} ranks")
fi
if (( ${#k31_k11_names[@]} )); then
    echo "[Opt-ins stage-k11] $(IFS=';'; echo "${k31_k11_names[*]}")"
fi
unset k31_k11_names
# ---- K31 STAGE-K11 CONSUMERS END ----
# ---- K31 SM120 HSO-LIB BEGIN: a plan rank above 4096 slots needs a Strata library built since #1 ----
# k31_hetero_slot_override.hpp allows 8192 slots a rank since #1. A library built before #1 caps a rank
# at 4096 and aborts the load on more; its refusal text is in the binary. While K31_STRATA_LIB still
# carries that text, a plan with a rank above 4096 is refused here, before the load.
if [[ -n "${K31_K11_HSO-}" ]]; then
    k31_sm120_slots="${K31_STRATA_HETERO_SLOT_PLAN#*:slots=}"
    k31_sm120_max=0
    IFS=/ read -ra k31_sm120_groups <<< "${k31_sm120_slots%%:*}"
    for k31_sm120_g in "${k31_sm120_groups[@]}"; do
        k31_sm120_sum=0
        IFS=, read -ra k31_sm120_counts <<< "${k31_sm120_g}"
        for k31_sm120_c in "${k31_sm120_counts[@]}"; do k31_sm120_sum=$(( k31_sm120_sum + 10#${k31_sm120_c} )); done
        (( k31_sm120_sum <= k31_sm120_max )) || k31_sm120_max="${k31_sm120_sum}"
    done
    if (( k31_sm120_max > 4096 )) && LC_ALL=C grep -aqF -- "a rank has more than 4096 slots" "${K31_STRATA_LIB}"; then
        k31_optin_fail "K31_STRATA_HETERO_SLOT_PLAN gives a rank ${k31_sm120_max} slots and ${K31_STRATA_LIB##*/} still caps a rank at 4096 (built before #1): rebuild it or plan at most 4096"
    fi
    unset k31_sm120_slots k31_sm120_max k31_sm120_groups k31_sm120_g k31_sm120_sum k31_sm120_counts k31_sm120_c
fi
# ---- K31 SM120 HSO-LIB END ----

export K31_STRATA_SWIZZLE_HOST="${K31_STRATA_SWIZZLE_HOST:-1}"
export K31_STRATA_CUDA_OP="${K31_STRATA_CUDA_OP:-1}"
export K31_STRATA_SIM_VRAM_MB="${K31_STRATA_SIM_VRAM_MB:-0}"
USER_SET_MIN_LIVE_AVAIL_GIB="${K31_STRATA_MIN_LIVE_AVAIL_GIB:-}"
USER_SET_PIN_GIB="${K31_STRATA_PIN_GIB:-}"
USER_SET_CACHE_RAM_MIB="${LLAMA_CACHE_RAM_MIB:-}"
export K31_STRATA_MIN_UNPINNED_GIB="${K31_STRATA_MIN_UNPINNED_GIB:-${DEF_MIN_UNPINNED_GIB}}"
export K31_STRATA_MIN_LIVE_AVAIL_GIB="${K31_STRATA_MIN_LIVE_AVAIL_GIB:-${DEF_LIVE_AVAIL_GIB}}"
export K31_STRATA_PIN_GIB="${K31_STRATA_PIN_GIB:-${DEF_PIN_GIB}}"
export K31_STRATA_CPU_THREADS="${K31_STRATA_CPU_THREADS:-${AUTO_SPIN_THREADS}}"
export K31_STRATA_MAX_THREADS="${K31_STRATA_MAX_THREADS:-${K31_STRATA_CPU_THREADS}}"
export K31_STRATA_BASE_CORE="${K31_STRATA_BASE_CORE:-0}"
export K31_STRATA_DUAL_NUMA_OFFSET="${K31_STRATA_DUAL_NUMA_OFFSET:-0}"
export K31_STRATA_FORCE_NODE="${FORCE_SINGLE_SOCKET_NODE}"
if [[ "${AUTO_SPIN_CORES}" != "NONE" && "${K31_STRATA_CPU_THREADS}" == "${AUTO_SPIN_THREADS}" ]]; then
    export K31_STRATA_CORE_LIST="${K31_STRATA_CORE_LIST:-${AUTO_SPIN_CORES}}"
fi
if (( FORCE_SINGLE_SOCKET_NODE >= 0 )); then
    python3 - "${K31_STRATA_CPU_THREADS}" "${K31_STRATA_MAX_THREADS}" "${AUTO_CTRL_THREADS}" "${AUTO_SOCK_CPUS}" "${K31_STRATA_CORE_LIST:-}" "${LLAMA_CPU_RANGE:-}" <<'PYEOF'
import pathlib, sys
spin_n, max_n, ctrl_n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
sock_csv, spin_csv, range_csv = sys.argv[4], sys.argv[5], sys.argv[6]
def parse_cpus(txt: str) -> list[int]:
    if not txt or txt == "NONE":
        return []
    out = []
    for seg in txt.split(","):
        seg = seg.strip()
        if not seg:
            continue
        if "-" in seg:
            a, b = seg.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(seg))
    return out
eff_ctrl = len(parse_cpus(range_csv)) if range_csv else ctrl_n
if spin_n < 4 or spin_n > 28 or max_n > 28 or (spin_n + eff_ctrl) > 32:
    raise SystemExit(
        f"[FATAL] Single-socket <=32 physical-core envelope violated: "
        f"K31_STRATA_CPU_THREADS={spin_n} (max={max_n}) + ctrl={eff_ctrl} > 32!"
    )
all_c = set(parse_cpus(sock_csv)) | set(parse_cpus(spin_csv)) | set(parse_cpus(range_csv))
if not all_c or sock_csv == "NONE":
    raise SystemExit("[FATAL] Single-socket <=32 physical-core envelope requires resolved AUTO_SOCK_CPUS!")
pkgs = set()
cores = set()
for c in all_c:
    pp = pathlib.Path(f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id")
    cp = pathlib.Path(f"/sys/devices/system/cpu/cpu{c}/topology/core_id")
    lp = pathlib.Path(f"/sys/devices/system/cpu/cpu{c}/cache/index3/id")
    if not (pp.is_file() and cp.is_file() and lp.is_file()):
        raise SystemExit(f"[FATAL] Missing CPU package/core/L3 topology sysfs for cpu{c}!")
    pkg = int(pp.read_text().strip())
    cid = int(cp.read_text().strip())
    _ = int(lp.read_text().strip())
    pkgs.add(pkg)
    cores.add((pkg, cid))
if len(pkgs) != 1 or len(cores) > 32:
    raise SystemExit(
        f"[FATAL] Single-socket <=32 physical-core envelope violated: "
        f"packages={sorted(pkgs)}, distinct_physical_cores={len(cores)} > 32!"
    )
PYEOF
fi
if [[ "${K31_MODE}" == "speed" || "${K31_MODE}" == "regular" ]]; then
    AUTO_SHARE_DEFAULT=0
    CPU_SHARE_DEFAULT=0.08
else
    AUTO_SHARE_DEFAULT=1
    CPU_SHARE_DEFAULT=0.35
fi
export K31_STRATA_AUTO_SHARE="${K31_STRATA_AUTO_SHARE:-${AUTO_SHARE_DEFAULT}}"
export K31_STRATA_CPU_SHARE="${K31_STRATA_CPU_SHARE:-${CPU_SHARE_DEFAULT}}"
export K31_STRATA_PURE_GPU_MAX_M="${K31_STRATA_PURE_GPU_MAX_M:-2}"
case "${K31_MODE}" in
    regular) export K31_STRATA_ROUTE_PRIOR="${K31_STRATA_ROUTE_PRIOR:-0.07}" ;;
    speed)   export K31_STRATA_ROUTE_PRIOR="${K31_STRATA_ROUTE_PRIOR:-0.085}" ;;
    boost)   export K31_STRATA_ROUTE_PRIOR="${K31_STRATA_ROUTE_PRIOR:-0.085}" ;;
    exact)   export K31_STRATA_ROUTE_PRIOR="${K31_STRATA_ROUTE_PRIOR:-0}" ;;
esac
export K31_STRATA_TAIL_SKIP_MIN_K="${K31_STRATA_TAIL_SKIP_MIN_K:-16}"
export K31_STRATA_TAIL_SKIP_MAX_FRAC="${K31_STRATA_TAIL_SKIP_MAX_FRAC:-0.000}"
export K31_STRATA_DRAFT_ONLY_APPROX="${K31_STRATA_DRAFT_ONLY_APPROX:-0}"
export K31_STRATA_PROMOTE_MIN_CRF="${K31_STRATA_PROMOTE_MIN_CRF:-6.0}"
export K31_STRATA_PROMOTE_MARGIN="${K31_STRATA_PROMOTE_MARGIN:-2.0}"
CTX_PER_AGENT="${CTX_PER_AGENT:-32768}"
N_PARALLEL="${N_PARALLEL:-1}"
TOTAL_CTX=$(( CTX_PER_AGENT * N_PARALLEL ))
UBATCH_SIZE="${UBATCH_SIZE:-512}"
CTX_KV_EXTRA_MB=$(( (RESERVE_CTX_ALLOWANCE && TOTAL_CTX > 32768) ? ((TOTAL_CTX - 32768) * 9 / 1024) : 0 ))

export K31_STRATA_MAX_PREFILL="${K31_STRATA_MAX_PREFILL:-4096}"
export K31_STRATA_DRAFT_DEV="${K31_STRATA_DRAFT_DEV:-${DRAFT_DEVICE#CUDA}}"
export K31_STRATA_RESERVE_MB="${K31_STRATA_RESERVE_MB:-5000}"
# Every reserve the caller gives is checked before any is used: a whole number of MiB, no smaller than the
# 512 MiB card floor and no larger than a 24 GiB card. A value from 512 to 1023 is accepted and passed on
# as given, and the engine then holds back 1024 MiB (see the effective reserve below).
RESERVES_GIVEN=0
for rank in "${!GPU_RESERVES[@]}"; do
    reserve_var="K31_STRATA_RESERVE_GPU${rank}_MB"
    [[ -n "${!reserve_var:-}" ]] || continue
    # ---- K31 SM120 RESERVE-CAP BEGIN: up to a 96 GiB card (RTX PRO 6000 Max-Q at rank 3) ----
#|    if [[ ! "${!reserve_var}" =~ ^[1-9][0-9]{2,4}$ ]] || (( ${!reserve_var} < 512 || ${!reserve_var} > 24576 )); then
#|        echo "[FATAL] ${reserve_var}='${!reserve_var}' must be a whole number of MiB from 512 to 24576." >&2
    if [[ ! "${!reserve_var}" =~ ^[1-9][0-9]{2,4}$ ]] || (( ${!reserve_var} < 512 || ${!reserve_var} > 98304 )); then
        echo "[FATAL] ${reserve_var}='${!reserve_var}' must be a whole number of MiB from 512 to 98304." >&2
    # ---- K31 SM120 RESERVE-CAP END ----
        exit 1
    fi
    RESERVES_GIVEN=$(( RESERVES_GIVEN + 1 ))
done
if (( RESERVE_POLICY == 2 )); then
    # Policy 2 leaves rank 0 less than the engine asks of it without Fable mode. Refuse here instead of
    # at the engine's admission check, and never turn the mode on for the caller.
    if [[ "${K31_STRATA_FABLE_K1:-0}" != 1 || "${K31_GPU_HEADLESS:-}" != 1 || -z "${K31_GPU_TEARDOWN_MARKER:-}" ]]; then
        echo "[FATAL] Reserve policy 2 needs the engine's uniform 512 MiB card floor, which applies only with" \
             "K31_STRATA_FABLE_K1=1, K31_GPU_HEADLESS=1 and K31_GPU_TEARDOWN_MARKER set by the caller. Without them" \
             "rank 0 must keep 2600 MiB free before registration and 1800 MiB after. Use K31_STRATA_RESERVE_POLICY=1." >&2
        exit 1
    fi
    if (( RESERVES_GIVEN < ${#GPU_RESERVES[@]} )); then
        if [[ "${DRAFT_DEVICE}" != "CUDA${DEFAULT_DRAFT_RANK}" || "${K31_STRATA_DRAFT_DEV}" != "${DEFAULT_DRAFT_RANK}" ]]; then
            echo "[FATAL] Reserve policy 2 was measured with the draft model on rank ${DEFAULT_DRAFT_RANK} and it is on" \
                 "'${DRAFT_DEVICE}' (engine rank '${K31_STRATA_DRAFT_DEV}'). Give all ${#GPU_RESERVES[@]} K31_STRATA_RESERVE_GPU<n>_MB from a memory check" \
                 "with this placement, or K31_STRATA_RESERVE_POLICY=1." >&2
            exit 1
        fi
        if (( TOTAL_CTX > RESERVE_MAX_CTX )); then
            echo "[FATAL] Reserve policy 2 was measured up to ${RESERVE_MAX_CTX} cells and the context is ${TOTAL_CTX}." \
                 "Give all ${#GPU_RESERVES[@]} K31_STRATA_RESERVE_GPU<n>_MB from a memory check at this context, or" \
                 "K31_STRATA_RESERVE_POLICY=1." >&2
            exit 1
        fi
    fi
fi
# What the engine does with a reserve it is given: it holds back at least 1024 MiB of a card from the
# arena, whatever smaller number it reads (k31_strata_backend.cu). That is the arena reserve in effect,
# and it is printed beside the value given. It is a different quantity from the 512 MiB that must stay
# free on a card while the load serves.
ENGINE_MIN_ARENA_RESERVE_MB=1024
EFFECTIVE_RESERVES=()
for rank in "${!GPU_RESERVES[@]}"; do
    reserve_var="K31_STRATA_RESERVE_GPU${rank}_MB"
    export "${reserve_var}=${!reserve_var:-$(( GPU_RESERVES[rank] + CTX_KV_EXTRA_MB ))}"
    EFFECTIVE_RESERVES+=("$(( ${!reserve_var} > ENGINE_MIN_ARENA_RESERVE_MB ? ${!reserve_var} : ENGINE_MIN_ARENA_RESERVE_MB ))")
done
# ---- K31 SM120 MM-FLOOR BEGIN: the projector's multimodal floor follows K31_MMPROJ_DEVICE ----
# K31_K11_MM_FLOOR_MB holds the projector's 3040 MiB at GPU2, where main always puts it. When the
# projector moves, that floor moves with it (the larger of the two floors where it lands), so CUDA3
# raises GPU3 and leaves GPU2 alone. With the projector on CUDA2, the default, nothing changes.
if [[ "${K31_STRATA_MULTIMODAL_RESERVE:-0}" == 1 && "${MMPROJ_DEVICE-CUDA2}" != CUDA2 ]] && (( ${#GPU_RESERVES[@]} == 4 )); then
    k31_sm120_rank="${MMPROJ_DEVICE#CUDA}"
    k31_sm120_floor="${K31_K11_MM_FLOOR_MB[2]}"
    K31_K11_MM_FLOOR_MB[2]=0
    (( K31_K11_MM_FLOOR_MB[k31_sm120_rank] >= k31_sm120_floor )) || K31_K11_MM_FLOOR_MB[k31_sm120_rank]="${k31_sm120_floor}"
    echo "[Multimodal reserve] projector on ${MMPROJ_DEVICE}: its ${k31_sm120_floor} MiB floor moves from GPU2 to GPU${k31_sm120_rank}"
    unset k31_sm120_rank k31_sm120_floor
fi
# ---- K31 SM120 MM-FLOOR END ----
# ---- K31 STAGE-K11 RESERVES BEGIN: the #189 plan's ranks, and the multimodal floors (opt-in) ----
# (C, lead, stage-k10) a heavy vision turn took GPU0 +596 MiB, below the 512 MiB card floor. Floors of
# 2350 MiB (GPU0) and 3040 MiB (GPU2, the projector) hold that turn with room to spare; see
# review/kimi-launch-stage-k11. A #189 plan carries its own reserves, so the floors are checked on it.
if [[ -n "${K31_K11_HSO-}" && "${K31_K11_HSO%% *}" != "${N_VISIBLE_GPUS}" ]]; then
    k31_optin_fail "K31_STRATA_HETERO_SLOT_PLAN has ${K31_K11_HSO%% *} ranks and ${N_VISIBLE_GPUS} GPUs are visible"
fi
if [[ "${K31_STRATA_MULTIMODAL_RESERVE:-0}" == "1" ]]; then
    (( ${#GPU_RESERVES[@]} == 4 )) || k31_optin_fail "K31_STRATA_MULTIMODAL_RESERVE=1 has floors for four ranks only"
    k31_k11_mm=()
    for k31_k11_rank in "${!K31_K11_MM_FLOOR_MB[@]}"; do
        (( K31_K11_MM_FLOOR_MB[k31_k11_rank] )) || continue
        k31_k11_floor=$(( K31_K11_MM_FLOOR_MB[k31_k11_rank] + ${K31_STRATA_MULTIMODAL_CUSHION_MB:-0} ))
        if [[ -n "${K31_K11_HSO-}" ]]; then
            IFS=, read -ra k31_k11_plan <<< "${K31_K11_HSO#* }"
            (( k31_k11_plan[k31_k11_rank] >= k31_k11_floor )) ||
                k31_optin_fail "K31_STRATA_MULTIMODAL_RESERVE=1 needs reserve_mib >= ${k31_k11_floor} for rank ${k31_k11_rank} in K31_STRATA_HETERO_SLOT_PLAN, which has ${k31_k11_plan[k31_k11_rank]}: plan again with that reserve"
            k31_k11_mm+=("GPU${k31_k11_rank} plan=${k31_k11_plan[k31_k11_rank]}>=${k31_k11_floor}")
            continue
        fi
        reserve_var="K31_STRATA_RESERVE_GPU${k31_k11_rank}_MB"
        k31_k11_old="${!reserve_var}"
        if (( k31_k11_old < k31_k11_floor )); then
            export "${reserve_var}=${k31_k11_floor}"
            EFFECTIVE_RESERVES[k31_k11_rank]="$(( k31_k11_floor > ENGINE_MIN_ARENA_RESERVE_MB ? k31_k11_floor : ENGINE_MIN_ARENA_RESERVE_MB ))"
        fi
        k31_k11_mm+=("GPU${k31_k11_rank} ${k31_k11_old}->${!reserve_var}")
    done
    echo "[Multimodal reserve] floors GPU0>=$(( K31_K11_MM_FLOOR_MB[0] + ${K31_STRATA_MULTIMODAL_CUSHION_MB:-0} )) GPU2>=$(( K31_K11_MM_FLOOR_MB[2] + ${K31_STRATA_MULTIMODAL_CUSHION_MB:-0} )) MiB (cushion ${K31_STRATA_MULTIMODAL_CUSHION_MB:-0}): ${k31_k11_mm[*]}"
    unset k31_k11_mm k31_k11_rank k31_k11_floor k31_k11_plan k31_k11_old
fi
# ---- K31 STAGE-K11 RESERVES END ----
# ---- K31 PREFILL-UB RESERVES BEGIN: the profile's reserve floors and cold-payload context fit (opt-in) ----
# Four ranks, draft on rank 3, no #189 plan. (B from two C points, review/kimi-prefill-ubatch-budget)
# The compute buffers grow by about 6.3 MiB per -ub row at 139,264 cells and come out of the hot
# arena; every MiB the arena loses adds about 0.73-0.82 MiB of cold payload, and the engine refuses
# a payload above 427 GiB. Each profile's context limit keeps that payload 256 MiB under the cap,
# one limit for Tier-B width 8 and one for width 6 (PR #203's replay: width 6 freezes more full
# records). With K31_STRATA_PAYLOAD_CAP_FROM_PIN=1 the cap is the pin, so the engine's check decides.
# The floors only raise a reserve, never lower one.
if [[ -n "${K31_PREFILL_PROFILE-}" && "${K31_PREFILL_PROFILE}" != 0 ]]; then
    case "${K31_PREFILL_PROFILE}" in
        ub256)  k31_pu_floor=(2850 1650 3040 4890); k31_pu_ctx8=139264; k31_pu_ctx6=139264 ;;
        ub512)  k31_pu_floor=(2850 1650 3040 4890); k31_pu_ctx8=126976; k31_pu_ctx6=139264 ;;
        ub1024) k31_pu_floor=(2850 1650 3040 4890); k31_pu_ctx8=77824; k31_pu_ctx6=139264 ;;
        ub2048) k31_pu_floor=(2850 1650 3040 5010); k31_pu_ctx8=28672; k31_pu_ctx6=65536 ;;
    esac
    # ---- K31 SM120 PU-LARGE BEGIN: ub4096 / ub8192 floors on 3x 24 GB + the RTX PRO 6000 at rank 3 (opt-in, PU-PROFILE) ----
    # (A from C, review/kimi-launch-sm120/ub_budget.py) The stage-K14 run at -ub 2048, -c 163840 calibrates the
    # model; the compute buffers double at 4096 and quadruple at 8192, and the pool and rank 3's re-reserve
    # grow after registration. These floors keep a projected 1,000 MiB free on every card (the 900 MiB rule
    # plus 100 for the (B) terms) under either -ts 12,12,13,63 or 15,15,15,55 and any mutable seed count the
    # profile allows (64 at ub4096, 32 at ub8192). They are not measured at these sizes. They hold up to
    # 163,840 cells, and the cold payload is left to the engine's cap from the pin, so
    # K31_STRATA_PAYLOAD_CAP_FROM_PIN=1 is required.
    case "${K31_PREFILL_PROFILE}" in
        ub4096) k31_pu_floor=(2190 2220 2220 7380); k31_pu_ctx8=163840; k31_pu_ctx6=163840 ;;
        ub8192) k31_pu_floor=(2590 2620 2610 8630); k31_pu_ctx8=163840; k31_pu_ctx6=163840 ;;
    esac
    if [[ "${K31_PREFILL_PROFILE}" == ub4096 || "${K31_PREFILL_PROFILE}" == ub8192 ]]; then
        if [[ "${K31_STRATA_PAYLOAD_CAP_FROM_PIN-}" != 1 ]]; then
            echo "[FATAL] K31_PREFILL_PROFILE=${K31_PREFILL_PROFILE} needs K31_STRATA_PAYLOAD_CAP_FROM_PIN=1: its DirectStore budget (review/kimi-launch-sm120/ub_budget.py) is the 168 GB rig's against the pin, not 427 GiB" >&2
            exit 1
        fi
        if (( TOTAL_CTX > 163840 )); then
            echo "[FATAL] K31_PREFILL_PROFILE=${K31_PREFILL_PROFILE} has floors up to 163840 cells and the context is ${TOTAL_CTX}: the DSA workspace grows with both" >&2
            exit 1
        fi
    fi
    # ---- K31 SM120 PU-LARGE END ----
    k31_pu_ub="${K31_PREFILL_PROFILE#ub}"
    # ---- K31 SM120 PU-WIDTH BEGIN: with K31_STRATA_MIXED_ARENA=0 the profile does not read the Tier-B width ----
    # The width-8 and width-6 limits model the mixed arena's frozen full records. With the mixed arena off
    # K31_STRATA_TIER_B_STRIPES is not read here and the smaller of the two limits applies.
#|    k31_pu_w="${K31_STRATA_TIER_B_STRIPES:-}"
#|    if [[ -z "${k31_pu_w}" ]]; then
#|        k31_pu_w=8
#|        if [[ "${K31_MODE}" == speed ]]; then k31_pu_w=6; fi
#|    fi
#|    case "${k31_pu_w}" in
#|        6) k31_pu_ctx="${k31_pu_ctx6}" ;;
#|        8) k31_pu_ctx="${k31_pu_ctx8}" ;;
#|        *) echo "[FATAL] K31_STRATA_TIER_B_STRIPES must be 6 or 8" >&2; exit 1 ;;
#|    esac
    if [[ "${K31_STRATA_MIXED_ARENA-1}" == 0 ]]; then
        k31_pu_w="off (K31_STRATA_MIXED_ARENA=0)"
        k31_pu_ctx="$(( k31_pu_ctx8 < k31_pu_ctx6 ? k31_pu_ctx8 : k31_pu_ctx6 ))"
    else
        k31_pu_w="${K31_STRATA_TIER_B_STRIPES:-}"
        if [[ -z "${k31_pu_w}" ]]; then
            k31_pu_w=8
            if [[ "${K31_MODE}" == speed ]]; then k31_pu_w=6; fi
        fi
        case "${k31_pu_w}" in
            6) k31_pu_ctx="${k31_pu_ctx6}" ;;
            8) k31_pu_ctx="${k31_pu_ctx8}" ;;
            *) echo "[FATAL] K31_STRATA_TIER_B_STRIPES must be 6 or 8" >&2; exit 1 ;;
        esac
    fi
    # ---- K31 SM120 PU-WIDTH END ----
    # ---- K31 SM120 PU-FLOOR BEGIN: GPU3 floor 6150 MiB at ub1024 with Tier-B width 6 or the mixed arena off ----
    # (C, PR #220, review/kimi-stage-k12-stack-check) At ub1024 + TIER_B=6 with the draft on GPU3, a GPU3
    # reserve of 4890 MiB OOMs the draft's 1,308.75 MiB prefill compute buffer; 6150 leaves 812 MiB at the
    # first prefill and keeps the cold payload at 426.58 GiB. Width 8 (77,824 cells) and the other
    # profiles keep their floors: 6150 is not measured there, and width 8 has no payload room for it.
    if [[ "${k31_pu_ub}" == 1024 && "${k31_pu_w}" != 8 ]] && (( k31_pu_floor[3] < 6150 )); then
        k31_pu_floor[3]=6150
    fi
    # ---- K31 SM120 PU-FLOOR END ----
    if (( ${#GPU_RESERVES[@]} != 4 )) || [[ -n "${K31_K11_HSO-}" || "${K31_STRATA_DRAFT_DEV-}" != 3 ]]; then
        echo "[FATAL] K31_PREFILL_PROFILE has floors for four ranks with the draft on rank 3 and no K31_STRATA_HETERO_SLOT_PLAN" >&2
        exit 1
    fi
    k31_pu_fit="context ${TOTAL_CTX}<=${k31_pu_ctx} at Tier-B width ${k31_pu_w}"
    if [[ "${K31_STRATA_PAYLOAD_CAP_FROM_PIN-}" == 1 ]]; then
        k31_pu_fit="context ${TOTAL_CTX}, cold payload left to the engine's ${K31_STRATA_PIN_GIB}-GiB cap"
    elif (( TOTAL_CTX > k31_pu_ctx )); then
        echo "[FATAL] K31_PREFILL_PROFILE=${K31_PREFILL_PROFILE} fits a context of ${k31_pu_ctx} cells at Tier-B width ${k31_pu_w} and this one is ${TOTAL_CTX}: the larger compute buffers would push the cold payload past the engine's 427 GiB cap" >&2
        exit 1
    fi
    # ---- K31 SM120 PU-GRID BEGIN: K31_KDA_PREFIX_SPLIT_UBATCH=1 (#216) allows a grid below -ub ----
    # #216 splits a microbatch at the grid points, so the grid need not be a multiple of -ub. It must still
    # divide -b (2048, or -ub under ub4096 / ub8192, PU-PROFILE), and the server that was built must read the
    # switch (#216 is a standalone patch).
#|    if [[ "${K31_KDA_PREFIX_CACHE_FIX-}" == 1 && -n "${K31_KDA_PREFIX_GRID-}" ]] &&
#|       (( K31_KDA_PREFIX_GRID % k31_pu_ub != 0 || 2048 % K31_KDA_PREFIX_GRID != 0 )); then
#|        echo "[FATAL] K31_KDA_PREFIX_GRID=${K31_KDA_PREFIX_GRID} must be a multiple of -ub ${k31_pu_ub} and divide -b 2048 (#152 refuses it after the load)" >&2
    if [[ "${K31_KDA_PREFIX_SPLIT_UBATCH:-0}" != 0 && "${K31_KDA_PREFIX_SPLIT_UBATCH}" != 1 ]]; then
        echo "[FATAL] K31_KDA_PREFIX_SPLIT_UBATCH must be unset, 0 or 1" >&2
        exit 1
    fi
    if [[ "${K31_KDA_PREFIX_CACHE_FIX-}" == 1 && -n "${K31_KDA_PREFIX_GRID-}" && "${K31_KDA_PREFIX_SPLIT_UBATCH-}" == 1 ]] &&
       (( K31_KDA_PREFIX_GRID % k31_pu_ub != 0 && ${k31_sm120_batch:-2048} % K31_KDA_PREFIX_GRID == 0 )); then
        k31_optin_reads "$( [[ -e "${LLAMA_SRC}/build/bin/libllama-server-impl.so" ]] && echo "${LLAMA_SRC}/build/bin/libllama-server-impl.so" || echo "${LLAMA_SRC}/build/bin/llama-server" )" K31_KDA_PREFIX_SPLIT_UBATCH
        echo "[Prefill profile] #216 K31_KDA_PREFIX_SPLIT_UBATCH=1: grid ${K31_KDA_PREFIX_GRID} below -ub ${k31_pu_ub}, microbatches split at grid points"
    fi
    if [[ "${K31_KDA_PREFIX_CACHE_FIX-}" == 1 && -n "${K31_KDA_PREFIX_GRID-}" ]] &&
       (( (K31_KDA_PREFIX_GRID % k31_pu_ub != 0 && ${K31_KDA_PREFIX_SPLIT_UBATCH:-0} != 1) || ${k31_sm120_batch:-2048} % K31_KDA_PREFIX_GRID != 0 )); then
        echo "[FATAL] K31_KDA_PREFIX_GRID=${K31_KDA_PREFIX_GRID} must be a multiple of -ub ${k31_pu_ub} (or K31_KDA_PREFIX_SPLIT_UBATCH=1) and divide -b ${k31_sm120_batch:-2048} (#152 refuses it after the load)" >&2
    # ---- K31 SM120 PU-GRID END ----
        exit 1
    fi
    k31_pu_changed=()
    for k31_pu_rank in 0 1 2 3; do
        reserve_var="K31_STRATA_RESERVE_GPU${k31_pu_rank}_MB"
        if (( ${!reserve_var} < k31_pu_floor[k31_pu_rank] )); then
            k31_pu_changed+=("GPU${k31_pu_rank} ${!reserve_var}->${k31_pu_floor[k31_pu_rank]}")
            export "${reserve_var}=${k31_pu_floor[k31_pu_rank]}"
            EFFECTIVE_RESERVES[k31_pu_rank]="$(( k31_pu_floor[k31_pu_rank] > ENGINE_MIN_ARENA_RESERVE_MB ? k31_pu_floor[k31_pu_rank] : ENGINE_MIN_ARENA_RESERVE_MB ))"
        fi
    done
    # ---- K31 SM120 PU-ECHO BEGIN: the line names -b as run (-ub under ub4096 / ub8192, PU-PROFILE) ----
#|    echo "[Prefill profile] ${K31_PREFILL_PROFILE}: -ub ${k31_pu_ub} -b 2048, draft -ub 256, ${k31_pu_fit}, floors ${k31_pu_floor[*]} MiB: ${k31_pu_changed[*]:-no reserve raised}"
    echo "[Prefill profile] ${K31_PREFILL_PROFILE}: -ub ${k31_pu_ub} -b ${k31_sm120_batch:-2048}, draft -ub 256, ${k31_pu_fit}, floors ${k31_pu_floor[*]} MiB: ${k31_pu_changed[*]:-no reserve raised}"
    # ---- K31 SM120 PU-ECHO END ----
    unset k31_pu_floor k31_pu_ctx k31_pu_ctx6 k31_pu_ctx8 k31_pu_w k31_pu_fit k31_pu_ub k31_pu_changed k31_pu_rank
fi
# ---- K31 PREFILL-UB RESERVES END ----
echo "[GPU Reserves] policy=${RESERVE_POLICY} context=${TOTAL_CTX} draft_rank=${K31_STRATA_DRAFT_DEV} fable_k1=${K31_STRATA_FABLE_K1:-0} given=${RESERVES_GIVEN} effective_arena_reserve_mib=${EFFECTIVE_RESERVES[*]} card_free_floor_mib=512 arena_reserve_mib=$(for rank in "${!GPU_RESERVES[@]}"; do v="K31_STRATA_RESERVE_GPU${rank}_MB"; printf '%s ' "${!v}"; done)"
export K31_STRATA_PROFILE_PATH="${K31_STRATA_PROFILE_PATH:-${MODEL_DIR}/k31_routing_profile.bin}"
if [[ ! -f "${K31_STRATA_PROFILE_PATH}" ]]; then
    if [[ "${K31_STRATA_MATRYOSHKA_12S}" == "1" ]]; then
        export K31_STRATA_PROFILE_PATH="${SCRIPT_DIR}/configs/k31_routing_profile_matry12s.bin"
    else
        export K31_STRATA_PROFILE_PATH="${SCRIPT_DIR}/configs/k31_routing_profile.bin"
    fi
fi
export K31_STRATA_SAVE_PROFILE="${K31_STRATA_SAVE_PROFILE:-0}"
if [[ "${K31_STRATA_SAVE_PROFILE}" != "0" && "$(realpath -m "${K31_STRATA_PROFILE_PATH}")" == /mnt/models2/* ]]; then
    echo "[FATAL] Route profile writes under /mnt/models2 are disabled" >&2; exit 1
fi
export LLAMA_KIMI_DSPARK_RES_MIX="${LLAMA_KIMI_DSPARK_RES_MIX:-0}"
export LLAMA_KIMI_FAST_RES_NORM="${LLAMA_KIMI_FAST_RES_NORM:-1}"
export LLAMA_SPEC_PROF="${LLAMA_SPEC_PROF:-0}"
export LLAMA_K31_ROUTE_PROBE="${LLAMA_K31_ROUTE_PROBE:-0}"
export K31_STRATA_NTA_PREFETCH="${K31_STRATA_NTA_PREFETCH:-0}"
export LLAMA_DSPARK_ONLINE_CAL="${LLAMA_DSPARK_ONLINE_CAL:-0}"
export K31_STRATA_DRAFT_CONF="${K31_STRATA_DRAFT_CONF:-0}"
export K31_STRATA_CONF_WAVE_ORDER="${K31_STRATA_CONF_WAVE_ORDER:-0}"
export K31_STRATA_CONF_PROMO_MIN="${K31_STRATA_CONF_PROMO_MIN:-0.0}"
export K31_STRATA_CONF_STRIPE_SCALE="${K31_STRATA_CONF_STRIPE_SCALE:-0}"
export K31_STRATA_SEED_BYTE_EFFICIENCY="${K31_STRATA_SEED_BYTE_EFFICIENCY:-0}"
export K31_STRATA_MIXED_ARENA="${K31_STRATA_MIXED_ARENA:-0}"
export K31_STRATA_COALESCE_SEAMS="${K31_STRATA_COALESCE_SEAMS:-0}"
export LLAMA_KIMI_EMPTY_THINK_BLOCK="${LLAMA_KIMI_EMPTY_THINK_BLOCK:-0}"
TIER_B_DEFAULT=8
if [[ "${K31_MODE}" == "speed" ]]; then
    TIER_B_DEFAULT=6
fi
export K31_STRATA_TIER_B_STRIPES="${K31_STRATA_TIER_B_STRIPES:-${TIER_B_DEFAULT}}"
case "${K31_STRATA_TIER_B_STRIPES}" in
    6|8) ;;
    *) echo "[FATAL] K31_STRATA_TIER_B_STRIPES must be 6 or 8" >&2; exit 1 ;;
esac
export LLAMA_DSPARK_PHASE_ADAPT="${LLAMA_DSPARK_PHASE_ADAPT:-0}"
case "${K31_MODE}" in
    regular) export LLAMA_DSPARK_THINK_MAX_K=6 LLAMA_DSPARK_ANSWER_MAX_K=6 LLAMA_K31_THINK_MARGIN="${LLAMA_K31_THINK_MARGIN:-0.25}" LLAMA_DSPARK_MOE_COST_RATIO=0.15 ;;
    speed)   export LLAMA_DSPARK_THINK_MAX_K="${LLAMA_DSPARK_THINK_MAX_K:-6}" LLAMA_DSPARK_ANSWER_MAX_K="${LLAMA_DSPARK_ANSWER_MAX_K:-4}" LLAMA_K31_THINK_MARGIN=0.40 LLAMA_DSPARK_MOE_COST_RATIO=0.12 ;;
    boost)   THINK_K_DEFAULT=2; ANSWER_K_DEFAULT=6; THINK_MARGIN_DEFAULT=0.25; DRAFT_MOE_COST_DEFAULT=0.12 ;;
    exact)   THINK_K_DEFAULT=2; ANSWER_K_DEFAULT=6; THINK_MARGIN_DEFAULT=0; DRAFT_MOE_COST_DEFAULT=0.15 ;;
esac
if [[ "${K31_MODE}" == "boost" || "${K31_MODE}" == "exact" ]]; then
    export LLAMA_DSPARK_THINK_MAX_K="${LLAMA_DSPARK_THINK_MAX_K:-${THINK_K_DEFAULT}}"
    export LLAMA_DSPARK_ANSWER_MAX_K="${LLAMA_DSPARK_ANSWER_MAX_K:-${ANSWER_K_DEFAULT}}"
    export LLAMA_K31_THINK_MARGIN="${LLAMA_K31_THINK_MARGIN:-${THINK_MARGIN_DEFAULT}}"
    export LLAMA_DSPARK_MOE_COST_RATIO="${LLAMA_DSPARK_MOE_COST_RATIO:-${DRAFT_MOE_COST_DEFAULT}}"
fi
export LLAMA_NGRAM_SKIP_THINK="${LLAMA_NGRAM_SKIP_THINK:-1}"
export LLAMA_DSPARK_AUTO_PROB_TEMP="${LLAMA_DSPARK_AUTO_PROB_TEMP:-1}"
if [[ "${K31_MODE}" == "boost" ]]; then
    export LLAMA_K31_LOOP_PENALTY="${LLAMA_K31_LOOP_PENALTY:-1.15}"
    export LLAMA_K31_LOOP_WRAPUP="${LLAMA_K31_LOOP_WRAPUP:-1}"
    export LLAMA_DSPARK_P_MIN="${LLAMA_DSPARK_P_MIN:-0.0800}"
    export LLAMA_DSPARK_CUM_P_MIN="${LLAMA_DSPARK_CUM_P_MIN:-0.1800}"
else
    export LLAMA_K31_LOOP_PENALTY="${LLAMA_K31_LOOP_PENALTY:-1.00}"
    export LLAMA_K31_LOOP_WRAPUP="${LLAMA_K31_LOOP_WRAPUP:-0}"
    export LLAMA_DSPARK_P_MIN="${LLAMA_DSPARK_P_MIN:-0.0300}"
    export LLAMA_DSPARK_CUM_P_MIN="${LLAMA_DSPARK_CUM_P_MIN:-0.0650}"
fi
# ---- K31 STAGE-K11 DRAFT BEGIN: #193 F6 draft-cap profile (opt-in), after the mode defaults ----
if [[ -n "${K31_DSPARK_DRAFT_PROFILE-}" && "${K31_DSPARK_DRAFT_PROFILE}" != 0 ]]; then
    read -ra k31_k11_vals <<< "$(k31_k11_draft_profile "${K31_DSPARK_DRAFT_PROFILE}")"
    for k31_k11_i in "${!K31_K11_DRAFT_KNOBS[@]}"; do
        export "${K31_K11_DRAFT_KNOBS[k31_k11_i]}=${k31_k11_vals[k31_k11_i]}"
    done
    echo "[Opt-ins stage-k11] #193 draft profile ${K31_DSPARK_DRAFT_PROFILE} (A, predicted only): think_max_k=${LLAMA_DSPARK_THINK_MAX_K} answer_max_k=${LLAMA_DSPARK_ANSWER_MAX_K} p_min=${LLAMA_DSPARK_P_MIN} cum_p_min=${LLAMA_DSPARK_CUM_P_MIN} moe_cost_ratio=${LLAMA_DSPARK_MOE_COST_RATIO} phase_adapt=${LLAMA_DSPARK_PHASE_ADAPT}"
    unset k31_k11_vals k31_k11_i
fi
# ---- K31 STAGE-K11 DRAFT END ----

if [[ "${K31_MODE}" == "speed" ]]; then
    export K31_STRATA_DECODE_TOP_K=12 K31_STRATA_MAX_COLD_EXPERTS=8 K31_STRATA_MAX_COLD_PER_TOK=3 K31_STRATA_HOT_PARTIAL=1
elif [[ "${K31_MODE}" == "regular" ]]; then
    export K31_STRATA_DECODE_TOP_K=16 K31_STRATA_MAX_COLD_EXPERTS=0 K31_STRATA_MAX_COLD_PER_TOK=16 K31_STRATA_HOT_PARTIAL=0
else
    export K31_STRATA_DECODE_TOP_K="${K31_STRATA_DECODE_TOP_K:-16}"
    export K31_STRATA_MAX_COLD_EXPERTS="${K31_STRATA_MAX_COLD_EXPERTS:-0}"
    export K31_STRATA_MAX_COLD_PER_TOK="${K31_STRATA_MAX_COLD_PER_TOK:-16}"
    export K31_STRATA_HOT_PARTIAL="${K31_STRATA_HOT_PARTIAL:-0}"
fi
for entry in K31_STRATA_DECODE_TOP_K:1:16 K31_STRATA_MAX_COLD_EXPERTS:0:128 K31_STRATA_MAX_COLD_PER_TOK:0:16 K31_STRATA_HOT_PARTIAL:0:1; do
    IFS=: read -r name low high <<< "${entry}"
    value="${!name}"
    if [[ ! "${value}" =~ ^(0|[1-9][0-9]{0,2})$ ]] || (( value < low || value > high )); then
        echo "[FATAL] Invalid ${name}=${value}; expected ${low}..${high}" >&2; exit 1
    fi
done
case "${LLAMA_DSPARK_ANSWER_MAX_K}" in
    0|2|4|6) ;;
    *) echo "[FATAL] LLAMA_DSPARK_ANSWER_MAX_K must be 0, 2, 4 or 6" >&2; exit 1 ;;
esac

if [[ "${K31_MODE}" == "exact" ]]; then
    export K31_STRATA_FORCE_EXACT_DECODE=1
    export LLAMA_K31_THINK_MARGIN=0
fi

SHMEM_THP="$(cat /sys/kernel/mm/transparent_hugepage/shmem_enabled 2>/dev/null || echo unknown)"
echo "[pre-flight] transparent_hugepage/shmem_enabled: ${SHMEM_THP} (target: [always])"

# Publish the decoded startup profiles atomically for live tuning.
printf "%s %s %s %s %s %s %s %s %s %s %s %s %s\n" \
    "${K31_STRATA_CPU_THREADS}" "${K31_STRATA_CPU_SHARE}" "${K31_STRATA_ROUTE_PRIOR}" \
    "${K31_STRATA_TAIL_SKIP_MIN_K}" "${K31_STRATA_TAIL_SKIP_MAX_FRAC}" "${K31_STRATA_AUTO_SHARE}" \
    "${K31_STRATA_DRAFT_ONLY_APPROX}" "${K31_STRATA_PURE_GPU_MAX_M}" "${K31_STRATA_NTA_PREFETCH}" \
    "${K31_STRATA_DECODE_TOP_K}" "${K31_STRATA_MAX_COLD_EXPERTS}" "${K31_STRATA_MAX_COLD_PER_TOK}" "${K31_STRATA_HOT_PARTIAL}" > /dev/shm/.k31_knobs.tmp.$$ && mv -f /dev/shm/.k31_knobs.tmp.$$ /dev/shm/k31_knobs
printf "%s %s %s %s %s %s %s %s\n" \
    "${LLAMA_DSPARK_P_MIN}" "${LLAMA_DSPARK_CUM_P_MIN}" "${LLAMA_DSPARK_MOE_COST_RATIO}" \
    "${LLAMA_DSPARK_PHASE_ADAPT}" "${LLAMA_K31_THINK_MARGIN}" "${LLAMA_DSPARK_THINK_MAX_K}" "${LLAMA_NGRAM_SKIP_THINK}" "${LLAMA_DSPARK_ANSWER_MAX_K}" > /dev/shm/.k31_dspark_knobs.tmp.$$ && mv -f /dev/shm/.k31_dspark_knobs.tmp.$$ /dev/shm/k31_dspark_knobs
printf "%s\n" "${VALIDATED_MATRY_KNOBS_LINE}" > /dev/shm/.k31_matry_knobs.tmp.$$ && mv -f /dev/shm/.k31_matry_knobs.tmp.$$ /dev/shm/k31_matry_knobs

SERVER_PORT="${SERVER_PORT:-8084}"
PROXY_PORT="${PROXY_PORT:-8085}"
ANCHOR_MAX_GIB="${K31_ANCHOR_MAX_GIB:-${ANCHOR_MAX_RAM_GB:-${DEF_ANCHOR_MAX_RAM_GB}}}"
LLAMA_CACHE_RAM_MIB="${LLAMA_CACHE_RAM_MIB:-${DEF_CACHE_RAM_MIB}}"
LLAMA_CTX_CHECKPOINTS="${K31_CTX_CHECKPOINTS:-${LLAMA_CTX_CHECKPOINTS:-${DEF_CTX_CHECKPOINTS}}}"
# ---- K31 SM120 CKPT-STEP BEGIN: K31_PREFIX_CKPT_MIN_STEP spaces the context checkpoints (opt-in) ----
# Unset keeps main's --checkpoint-min-step (K31_CHECKPOINT_MIN_STEP, else 2048). With the #152 fix on, a
# checkpoint is taken only on the prefix grid (-ub unless K31_KDA_PREFIX_GRID), at the first grid point, at the
# last grid point below the prompt's end, and otherwise once n_tokens >= the last checkpoint + this step.
# Each one is a synchronous copy of the recurrent state (about 502 MiB, 2.1 s median on stage-K14), so 4096
# or 8192 saves half or three quarters of them in a long prefill at grid 2048. Follow-up turns still find the
# checkpoint at the previous prompt's last grid point; only a reuse that branches earlier re-prefills more.
#|CHECKPOINT_MIN_STEP="${K31_CHECKPOINT_MIN_STEP:-2048}"
CHECKPOINT_MIN_STEP="${K31_CHECKPOINT_MIN_STEP:-2048}"
if [[ -n "${K31_PREFIX_CKPT_MIN_STEP-}" ]]; then
    if [[ ! "${K31_PREFIX_CKPT_MIN_STEP}" =~ ^(0|[1-9][0-9]{0,6})$ ]] || (( K31_PREFIX_CKPT_MIN_STEP > 1048576 )); then
        echo "[FATAL] K31_PREFIX_CKPT_MIN_STEP='${K31_PREFIX_CKPT_MIN_STEP}' must be a whole number of tokens from 0 to 1048576" >&2
        exit 1
    fi
    if [[ -n "${K31_CHECKPOINT_MIN_STEP-}" && "${K31_CHECKPOINT_MIN_STEP}" != "${K31_PREFIX_CKPT_MIN_STEP}" ]]; then
        echo "[FATAL] K31_PREFIX_CKPT_MIN_STEP=${K31_PREFIX_CKPT_MIN_STEP} and K31_CHECKPOINT_MIN_STEP=${K31_CHECKPOINT_MIN_STEP} disagree; give one" >&2
        exit 1
    fi
    CHECKPOINT_MIN_STEP="${K31_PREFIX_CKPT_MIN_STEP}"
    echo "[Prefix checkpoints] --checkpoint-min-step ${CHECKPOINT_MIN_STEP} (K31_PREFIX_CKPT_MIN_STEP; 2048 without it)"
fi
# ---- K31 SM120 CKPT-STEP END ----

export K31_STRATA_FREEZE_PREFILL=1

echo "[Topology] SpinPool=${K31_STRATA_CPU_THREADS} (${AUTO_SPIN_CORES}) control=${AUTO_CTRL_THREADS} (${AUTO_CTRL_MASK})"
SPLIT_MODE="${K31_SPLIT_MODE:-layer}"                           # WP4-S6: set K31_SPLIT_MODE=tensor for hybrid TP2/TP4 dense core + unsplit Strata MoE
if [[ "${SPLIT_MODE}" != "layer" && "${SPLIT_MODE}" != "tensor" ]]; then
    echo "[ERROR] Invalid K31_SPLIT_MODE='${SPLIT_MODE}' (must be 'layer' or 'tensor')" >&2
    exit 1
fi
TS_ARGS=()
if [[ "${SPLIT_MODE}" == "tensor" ]]; then
    export GGML_CUDA_ALLREDUCE="${GGML_CUDA_ALLREDUCE:-bar1}"
    export GGML_CUDA_P2P_BAR1="${GGML_CUDA_P2P_BAR1:-1}"
    if [[ -n "${TENSOR_SPLIT:-}" ]]; then
        TS_ARGS=(-ts "${TENSOR_SPLIT}")
    fi
else
    TENSOR_SPLIT="${TENSOR_SPLIT:-${DEFAULT_TENSOR_SPLIT}}"
    TS_ARGS=(-ts "${TENSOR_SPLIT}")
fi

LIVE_MEMAVAIL_GIB="$(live_memavail_gib)"
if [[ -n "${K31_LOAD_MODE:-}" ]]; then
    LM_MODE="${K31_LOAD_MODE}"
elif (( LIVE_MEMAVAIL_GIB >= 478 )); then
    # Bare-metal >=503.5 GiB hosts with >=478 GiB live MemAvailable: DirectIO (-lm dio) loads all 450.35 GiB expert slabs
    # into private RW anonymous RAM BEFORE cudaHostRegister runs (zero post-pin page-fault RAM growth & zero page-cache duplication),
    # enabling full 427 GiB cudaHostRegister async PCIe DMA + 1-DMA UnifiedArena transposition while keeping ~30 GiB live RAM free!
    LM_MODE=$(python3 -c '
import os, sys
try:
    fd = os.open(sys.argv[1], os.O_RDONLY | getattr(os, "O_DIRECT", 0))
    os.close(fd)
    print("dio")
except Exception:
    print("none")
' "${SHARD_01}")
    if [[ -z "${USER_SET_CACHE_RAM_MIB}" ]]; then
        LLAMA_CACHE_RAM_MIB=3072
    fi
else
    # Tight/containerized hosts (<478 GiB MemAvailable): fallback to -lm mmap so cold tail stays file-backed & reclaimable.
    LM_MODE="mmap"
fi

if [[ "${LM_MODE}" == "dio" ]]; then
    admit_dio "${LIVE_MEMAVAIL_GIB}"
    export K31_STRATA_MIN_LIVE_AVAIL_GIB="${USER_SET_MIN_LIVE_AVAIL_GIB:-24}"
elif [[ "${LM_MODE}" == "mmap" ]] && (( LIVE_MEMAVAIL_GIB < 478 )); then
    export K31_STRATA_PIN_GIB="${USER_SET_PIN_GIB:-400}"
    export K31_STRATA_MIN_LIVE_AVAIL_GIB="${USER_SET_MIN_LIVE_AVAIL_GIB:-24}"
fi
export K31_STRATA_MIN_NORMAL_MIB="${K31_STRATA_MIN_NORMAL_MIB:-10240}"
echo "[Pin budget] load=${LM_MODE} live_floor=${K31_STRATA_MIN_LIVE_AVAIL_GIB} GiB reserve=${K31_STRATA_MIN_UNPINNED_GIB} GiB cap=${K31_STRATA_PIN_GIB} GiB Normal_floor=${K31_STRATA_MIN_NORMAL_MIB} MiB"
# ---- K31 PREFILL-UB PAYLOAD BEGIN: opt-in cold payload cap from K31_STRATA_PIN_GIB (k31_strata_fable.hpp) ----
# Unset, empty or 0 keeps the engine's 427 GiB cap. 1 makes the cap K31_STRATA_PIN_GIB, which the
# caller must then give as a whole number of GiB in [1, 1024]. The engine reads the same two
# variables when it loads and stops on a bad value, so this only refuses earlier.
case "${K31_STRATA_PAYLOAD_CAP_FROM_PIN-}" in
    ""|0) ;;
    1)
        if [[ -z "${USER_SET_PIN_GIB}" ]] || ! [[ "${K31_STRATA_PIN_GIB}" =~ ^[1-9][0-9]{0,3}$ ]] || (( K31_STRATA_PIN_GIB > 1024 )); then
            echo "[FATAL] K31_STRATA_PAYLOAD_CAP_FROM_PIN=1 needs K31_STRATA_PIN_GIB from the caller, a whole number of GiB in [1, 1024]" >&2
            exit 1
        fi
        echo "[Payload cap] K31_STRATA_PAYLOAD_CAP_FROM_PIN=1: the engine's cold payload cap is ${K31_STRATA_PIN_GIB} GiB (427 without it)"
        ;;
    *) echo "[FATAL] K31_STRATA_PAYLOAD_CAP_FROM_PIN must be unset, 0 or 1" >&2; exit 1 ;;
esac
# ---- K31 PREFILL-UB PAYLOAD END ----

# Honor a stronger service-level OOM preference.
if (( $(</proc/$$/oom_score_adj) < 500 )); then
    echo 500 > /proc/$$/oom_score_adj 2>/dev/null || true
fi

SPEC_TYPE="${K31_SPEC_TYPE:-ngram-mod,draft-dspark}"
NGRAM_N_MATCH="${K31_NGRAM_N_MATCH:-16}"
NGRAM_N_MIN="${K31_NGRAM_N_MIN:-2}"
NGRAM_N_MAX="${K31_NGRAM_N_MAX:-4}"
KV_TYPE_K="${K31_KV_TYPE:-f16}"
KV_TYPE_V="${K31_KV_TYPE_V:-f16}"

export K31_STRATA_DMA_MODE="${K31_STRATA_DMA_MODE:-ce}"
case "${K31_STRATA_DMA_MODE}" in
    ce|sm_uint4|auto) ;;
    *) echo "[FATAL] K31_STRATA_DMA_MODE must be ce, sm_uint4 or auto" >&2; exit 1 ;;
esac
case "${LLAMA_KIMI_DSPARK_RES_MIX}" in
    0|1) ;;
    *) echo "[FATAL] LLAMA_KIMI_DSPARK_RES_MIX must be 0 or 1" >&2; exit 1 ;;
esac
MATRY_PREFILL_KNOBS="${VALIDATED_MATRY_KNOBS_LINE% *}"
ANCHOR_DIR="${STRATA_R0_ANCHOR_DIR:?private R0 slot storage required}"
mkdir -p -- "${ANCHOR_DIR}"
export K31_STRATA_ANCHOR_FINGERPRINT="${ANCHOR_DIR##*/}"
# Reuse is gated separately from serialization. One-shot prefill parity has to qualify before enabling reuse.
ANCHOR_REUSE_ARGS=(--disable-restore)
case "${K31_ANCHOR_REUSE:-0}" in
    0) ;;
    1)
        if [[ "${K31_STRATA_PREFILL_MATRY}" == "0" && "${MATRY_PREFILL_KNOBS##* }" == "0.0" ]]; then
            export K31_STRATA_PREFILL_FINGERPRINT="${K31_STRATA_ANCHOR_FINGERPRINT}"
            ANCHOR_REUSE_ARGS=()
        else
            echo "[FATAL] Anchor reuse requires full-width prefill and zero prefill route prior" >&2
            exit 1
        fi
        ;;
    *) echo "[FATAL] K31_ANCHOR_REUSE must be 0 or 1" >&2; exit 1 ;;
esac
if (( ${#ANCHOR_REUSE_ARGS[@]} )); then
    unset K31_STRATA_PREFILL_FINGERPRINT
    echo "[Anchors] automatic restore disabled pending prefill parity"
fi

CTRL_AFFINITY_ARGS=(-t "${AUTO_CTRL_THREADS}" -tb "${AUTO_CTRL_THREADS}")
if [[ -n "${LLAMA_CPU_RANGE:-}" ]]; then
    CONTROL_OVERRIDE="$(python3 - "${SCRIPT_DIR}" "${LLAMA_CPU_RANGE}" <<'PYEOF'
import os, sys
sys.path.insert(0, sys.argv[1] + "/scripts")
from k31_cpu_affinity import parse_cpu_list

allowed = parse_cpu_list(sys.argv[2]) & os.sched_getaffinity(0)
if not allowed:
    raise SystemExit("[FATAL] LLAMA_CPU_RANGE has no eligible control CPUs")
print(f"{min(4, len(allowed))} 0x{sum(1 << cpu for cpu in allowed):08x}")
PYEOF
)"
    read -r CTRL_THREADS CTRL_MASK <<< "${CONTROL_OVERRIDE}"
    CTRL_AFFINITY_ARGS=(-t "${CTRL_THREADS}" -tb "${CTRL_THREADS}" --cpu-mask "${CTRL_MASK}" --cpu-mask-batch "${CTRL_MASK}")
elif [[ "${AUTO_CTRL_MASK}" == range:* ]]; then
    CTRL_RANGE="${AUTO_CTRL_MASK#range:}"
    CTRL_AFFINITY_ARGS+=(--cpu-range "${CTRL_RANGE}" --cpu-range-batch "${CTRL_RANGE}")
else
    CTRL_AFFINITY_ARGS+=(--cpu-mask "${AUTO_CTRL_MASK}" --cpu-mask-batch "${AUTO_CTRL_MASK}")
fi

SPEC_ARGS=()
if [[ "${SPEC_TYPE}" != "none" ]]; then
    if [[ "${SPEC_TYPE}" == *"draft-dspark"* ]]; then
        SPEC_ARGS+=(
            --spec-draft-model "${DSPARK_GGUF}"
            --spec-draft-device "${DRAFT_DEVICE}"
            --spec-draft-ngl 999
            --spec-draft-n-max 7
            --spec-draft-n-min 1
            --spec-draft-p-min "${LLAMA_DSPARK_P_MIN}"
            --spec-draft-backend-sampling
        )
    fi
    SPEC_ARGS+=(--spec-type "${SPEC_TYPE}")
    if [[ "${SPEC_TYPE}" == *"ngram-mod"* ]]; then
        SPEC_ARGS+=(
            --spec-ngram-mod-n-match "${NGRAM_N_MATCH}"
            --spec-ngram-mod-n-min "${NGRAM_N_MIN}"
            --spec-ngram-mod-n-max "${NGRAM_N_MAX}"
        )
    fi
fi

SERVER_CMD=(
    "${LLAMA_SRC}/build/bin/llama-server"
    -m "${SHARD_01}"
    -lm "${LM_MODE}" --no-host --no-repack
    --mmproj "${MMPROJ}" --mmproj-device "${MMPROJ_DEVICE}"
    "${SPEC_ARGS[@]}"
    --backend-sampling
    -fit off -sm "${SPLIT_MODE}" -ngl 999 "${TS_ARGS[@]}" -ot ".ffn_.*_exps.=CPU"
    "${CTRL_AFFINITY_ARGS[@]}"
    -c "${TOTAL_CTX}" -np "${N_PARALLEL}" -ub "${UBATCH_SIZE}" -b 2048 --flash-attn on
    -ctk "${KV_TYPE_K}" -ctv "${KV_TYPE_V}"
    --cache-ram "${LLAMA_CACHE_RAM_MIB}"
    --ctx-checkpoints "${LLAMA_CTX_CHECKPOINTS}" --checkpoint-min-step "${CHECKPOINT_MIN_STEP}"
    --slots --slot-save-path "${ANCHOR_DIR}"
    --jinja --reasoning-format deepseek
    --host 127.0.0.1 --port "${SERVER_PORT}"
)
# ---- K31 PREFILL-UB SERVER BEGIN: the profile keeps the draft microbatch at the measured 256 ----
if [[ -n "${K31_PREFILL_PROFILE-}" && "${K31_PREFILL_PROFILE}" != 0 && "${SPEC_TYPE}" == *"draft-dspark"* ]]; then
    SERVER_CMD+=(--spec-draft-n-ubatch 256)
fi
# ---- K31 PREFILL-UB SERVER END ----
# ---- K31 SM120 UB-BATCH BEGIN: under ub4096 / ub8192 -b follows -ub (PU-PROFILE) ----
# llama runs min(-b, -ub), so -ub 4096 with main's -b 2048 would still run 2048-token microbatches, and #152
# refuses a -b that is not a multiple of its grid (-ub by default).
if [[ -n "${k31_sm120_batch-}" ]]; then
    k31_sm120_hits=0
    for k31_sm120_i in "${!SERVER_CMD[@]}"; do
        if [[ "${SERVER_CMD[k31_sm120_i]}" == -b ]]; then
            SERVER_CMD[k31_sm120_i + 1]="${k31_sm120_batch}"
            k31_sm120_hits=$(( k31_sm120_hits + 1 ))
        fi
    done
    if (( k31_sm120_hits != 1 )); then
        echo "[FATAL] expected one -b in the server command, found ${k31_sm120_hits}" >&2
        exit 1
    fi
    unset k31_sm120_hits k31_sm120_i
fi
# ---- K31 SM120 UB-BATCH END ----

echo "[5/5] Launching Kimi K3.1 Pro 616E Unrestricted + K31-Strata v12 (${K31_MODE}, ${SPEC_TYPE}, -sm ${SPLIT_MODE}) on :${SERVER_PORT} (Proxy on :${PROXY_PORT}, -lm ${LM_MODE})..."
if (( FORCE_SINGLE_SOCKET_NODE >= 0 )); then
    export K31_STRATA_DUAL_NUMA_OFFSET=0
    unset LLAMA_NUMA_INTERLEAVE_CORES
    echo "[Single-Socket Bind] Socket ${FORCE_SINGLE_SOCKET_NODE} <=32 CCD-balanced Zen3 physical cores: SpinPool=${K31_STRATA_CPU_THREADS} (${K31_STRATA_CORE_LIST:-auto}) ctrl=${AUTO_CTRL_THREADS} (${AUTO_CTRL_MASK})"
    if [[ "${AUTO_SOCK_CPUS}" != "NONE" ]] && command -v numactl >/dev/null 2>&1 && numactl --physcpubind="${AUTO_SOCK_CPUS}" --membind="${FORCE_SINGLE_SOCKET_NODE}" true 2>/dev/null; then
        SERVER_CMD=(numactl --physcpubind="${AUTO_SOCK_CPUS}" --membind="${FORCE_SINGLE_SOCKET_NODE}" "${SERVER_CMD[@]}")
    elif [[ "${AUTO_SOCK_CPUS}" != "NONE" ]]; then
        echo "[Single-Socket Bind] Seccomp blocks set_mempolicy; binding process + first-touch NUMA allocation via taskset (${AUTO_SOCK_CPUS})"
        SERVER_CMD=(taskset -c "${AUTO_SOCK_CPUS}" "${SERVER_CMD[@]}")
    else
        echo "[FATAL] Refusing to launch single-socket mode without explicit <=32-core AUTO_SOCK_CPUS mask!" >&2
        exit 1
    fi
elif command -v numactl >/dev/null 2>&1 && numactl --interleave=all true 2>/dev/null; then
    SERVER_CMD=(numactl --interleave=all "${SERVER_CMD[@]}")
else
    if (( K31_STRATA_DUAL_NUMA_OFFSET > 0 )); then
        export LLAMA_NUMA_INTERLEAVE_CORES="${LLAMA_NUMA_INTERLEAVE_CORES:-2,$(( K31_STRATA_DUAL_NUMA_OFFSET + 2 ))}"
    fi
fi

if [[ "${LM_MODE}" == "dio" ]]; then
    export K31_STRATA_TRIM_PINNING_CACHE="${K31_STRATA_TRIM_PINNING_CACHE:-1}"
    python3 "${SCRIPT_DIR}/scripts/k31_trim_file_cache.py"
    admit_dio "$(live_memavail_gib)"
fi

if [[ -n "${K31_STRATA_DRAFT_OVERLAY:-}" ]]; then
    [[ -r "$K31_STRATA_DRAFT_OVERLAY" ]]
    export LD_PRELOAD="${K31_STRATA_DRAFT_OVERLAY}${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec "${SERVER_CMD[@]}"
