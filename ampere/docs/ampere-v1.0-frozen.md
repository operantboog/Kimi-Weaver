# Weaver v0.11-ampere — Frozen Baseline (`4× 24 GB SM86`)

This document freezes the verified **all-Ampere (`sm_86`-only)** release **`Weaver v0.11-ampere`** (`stage-k11b`) for running **`Kimi-K3.1-Pro-616E-IQ2_XXS-M12S`** (`616` of `896` routed experts, `1.93T` of `2.8T`, `IQ2_XXS`, Matryoshka-12S) on four 24 GB Ampere GPUs. Blended Blackwell + Ampere releases (`Weaver v0.15-blackwell`) live under [`blackwell/`](../../blackwell/).

- **Frozen code commit:** `903a934f3fedbf966ddf7376ba9734142b487757`
- **Frozen tag / release:** `weaver-v0.11-ampere` (alias `ampere-v1.0`)
- **Target hardware:** ASRock Rack ROMED8-2T, AMD EPYC 7543 (32C/64T, NPS1), 503.5 GiB 8-channel DDR4-3200 ECC RAM (`0 B` swap), 2× RTX 3090 Ti (24 GB, `sm_86`) + 2× RTX 3090 (24 GB, `sm_86`) = **96 GB VRAM** across four unshared PCIe Gen4 ×16 links.
- **Model pack:** `Kimi-K3.1-Pro-616E-IQ2_XXS-M12S` (`488.41 GiB` across 47 shards) + `DSpark-Q8_0` (5-layer draft) + `ngram-mod` speculative decoding + `mmproj-F16` vision projector.
- **Toolchain verified:** Linux `7.0.0`, NVIDIA OpenRM `615.71.09`, CUDA `13.5.37` (`nvcc`), GCC `13.3.0`.

---

## 1. Two Archived `sm_86`-Only Builds

| Build | Status | Kernel Audit (`sm_86`) | Role |
| --- | --- | --- | --- |
| **`stage-k11b`** | **Live-verified** (passed 131K gate + multi-turn suite) | `0` stack / `0` local / `0` spills | **Recommended reference build** for 4× 24 GB Ampere rigs. |
| **`stage-k12`** | **Offline-verified** (not yet live-benchmarked) | `57/57` K31 server + `100/100` Weaver plugin, `0` spills (`322/322` stack checks) | Next candidate adding `#209` opt-in async CE prefill DMA (`K31_STRATA_PREFILL_DMA_CE=1`). |

### Binary Archive Checksums (SHA-256)

Compiled binaries are built with `-arch=sm_86`, `-march=znver3`, CUDA `13.5`, and glibc `2.39`, and are kept outside git:

```text
2779001eb058d04e8b90517a2be138026f55f69e369843d09ec7d712546be5a6  ampere-v1.0-stage-k11b-verified-sm86.tar.gz
7d4b5244510505dc5622638d5bc27aea2f8ed260a40a44fdaa9ad89eb61bd59b  ampere-v1.0-stage-k12-offline-sm86.tar.gz
```

---

## 2. Verified `stage-k11b` Serving Speeds & Headroom (`4x 24 GB SM86`)

Measured on `stage-k11b` with `-sm layer`, `-ts 24,24,24,28`, `-c 139264`, `-ub 1024`, `-b 2048`, `TIER_B=6`, `--flash-attn on`, `-ctk f16 -ctv f16`, `--spec-type ngram-mod,draft-dspark` (`--spec-draft-device CUDA3`), `--mmproj-device CUDA2`, `0 B` swap:

| Metric | Measured Value | Notes |
| --- | ---: | --- |
| **Cold server boot** | `~31–33 min` (`1,884–2,003 s`) | One-time model mmap + hot-arena load from NVMe/DDR4. |
| **Short-prompt reading (cold, 5K tokens)** | `95.65 tok/s` | `5,081` tokens in `53.1 s`. |
| **Short-prompt reading (cached follow-up)** | `80.72 tok/s` | `4,096` cached + `2,423` new tokens in `30.0 s`. |
| **Short-prompt writing speed** | `17.59 tok/s` | Turn 1 (`13.41–17.59 tok/s` across turns). |
| **Full 131K in-prompt reading (cold, 134,561 tokens)** | `~78.8 tok/s` (`28.5 min` TTFT) | First turn of `134,561` tokens (`1,707.3 s`). |
| **Full 131K cached follow-up (134,761 tokens)** | **`11.19 s` TTFT** | `99.5%` cache hit (`134,144` tokens reused). |
| **Full 131K writing speed (committed decode)** | **`14.87 tok/s`** | `167` committed tokens across 2 turns with tool call; `0` format errors, `0` safety violations. |
| **GPU free VRAM after 131K gate** | `1,774 / 642 / 840 / 720 MiB` | Ranks `0 / 1 / 2 / 3` (all safely above `512 MiB` floor). |
| **Host RAM available after 131K gate** | `~29.1 GiB` | `0 B` swap used (`MemorySwapMax=0`). |

### Critical Safety Floor

For `UBATCH=1024 + TIER_B=6` with `DSpark` on GPU 3, keep **`K31_STRATA_RESERVE_GPU3_MB >= 6150`** (worst-case observed free VRAM `698–718 MiB`; minimum safe reserve `~5,964 MiB`). Do **not** use older `4,890 MiB` slot plans (they OOM GPU 3).

---

## 3. Included Changes at `903a934`

- `#209` — Opt-in async CE prefill DMA (`K31_STRATA_PREFILL_DMA_CE=1`)
- `#210` — Draft RoPE 131K phase probe
- `#213` — Standalone opt-in `sm_86` residual-mix width experiment (`W=9..256`)
- `#214` — Opt-in strict `DSpark` RoPE patch
- `#215` — Stage-k12 GPU 3 budget (`6,150 MiB` reserve floor) and offline patch/header stack check
- `#216` — Prefix grid below `-ub` via microbatch splitting (`K31_KDA_PREFIX_SPLIT_UBATCH=1`, default off)

---

## 4. Rebuilding From Source (`sm_86` Only)

1. From the repository root, run the end-to-end builder (clones `llama.cpp` at `b80ec40d`, applies `base-patches/0001..0009`, stages the `csrc/` headers into `ggml/src/ggml-cuda/`, applies the Ampere patch chain in order, builds `llama-server`, and compiles `libk31_strata_direct.so` with `CUDA_VISIBLE_DEVICES=""` and zero register spills verified):
   ```bash
   ./scripts/build-from-source.sh --target ampere
   ```
   Outputs land in `./build/llama.cpp-ampere/build/bin/llama-server` and `./build/ampere/libk31_strata_direct.so`.
   *(To rebuild only the plugin against an existing patched `llama.cpp` tree, run `CUDA_VISIBLE_DEVICES="" LLAMA_SRC=<path-to-patched-llama-cpp> ./ampere/kimi-strata-direct/scripts/build.sh`.)*
2. **Running unpruned `896E` models on 1 TB RAM + 4× 24 GB Ampere rigs:**
   - **Uniform `IQ2_XXS` unpruned `896E` GGUF (via `libk31_strata_direct.so`):** generate `source-index.tsv` with `ampere/kimi-strata-direct/scripts/generate_source_index.py <model-dir> -o source-index.tsv`, then set `K31_STRATA_MOE=1`, `K31_STRATA_LIB=./build/ampere/libk31_strata_direct.so`, `K31_STRATA_DIRECT_COLD_INDEX=<path-to-source-index.tsv>`, `K31_STRATA_MATRYOSHKA_12S=0`, `K31_STRATA_MIXED_ARENA=0`, `K31_STRATA_PAYLOAD_CAP_FROM_PIN=1`, and `K31_STRATA_PIN_GIB=700`.
   - **Mixed-quant unpruned `896E` GGUF (such as `KarLexAI/Kimi-K3.1-Pro-GGUF` `KLX-IQ2_XXS`, where 87 of 92 layers use `IQ1_S`/`IQ2_S`/`IQ2_XS`/`Q2_K`):** leave `K31_STRATA_MOE` unset and run `./build/llama.cpp-ampere/build/bin/llama-server` directly with `-sm layer -cmoe --moe-cache-mib 48000 --moe-cache-cpu-share 0.35 -ts 25,25,25,25 -c 131072 --flash-attn on -ctk f16 -ctv f16` (tune `--moe-cache-mib` up or down to leave `>= 1 GiB` free VRAM per GPU).
3. Launch exclusively under `ampere/scripts/gpu_lease_gate.py` with `MemorySwapMax=0`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and `K31_STRATA_RESERVE_GPU3_MB=6150` (when running the `616E` `DSpark` preset).
