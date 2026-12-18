# Kimi-Weaver

**Weaver** is a custom multi-GPU Mixture-of-Experts (MoE) decode and serving engine for running **Kimi K3.1 Pro** (1.93T MoE, 616-expert Matryoshka-12S `IQ2_XXS`, `131K–164K` context) on a single-socket **ASRock Rack ROMED8-2T** workstation (AMD EPYC 7543, 512 GiB 8-channel DDR4-3200 ECC, `0 B` swap) with four unshared PCIe Gen4 ×16 GPUs.

This repository contains **only clean, finished release builds** (no scratch development history or internal review bundles).

## Releases

| Directory | Hardware | CUDA Arch | Status |
| :--- | :--- | :---: | :--- |
| [`ampere/`](ampere/) | 4× 24 GB Ampere (2× RTX 3090 Ti + 2× RTX 3090, **96 GB VRAM**) | `sm_86` | **Frozen v1.0** (`stage-k11b` live-verified at 131K+ context) |
| `blackwell/` *(coming soon)* | 1× RTX PRO 6000 Blackwell Max-Q (96 GB) + 3× 24 GB Ampere (**168 GB VRAM**) | `sm_86` + `sm_120a` | In progress |

## What Weaver Adds

Weaver runs as a native CUDA + Zen 3 AVX2 backend plugin loaded into `llama.cpp` (`b80ec40d`), combining:

- **`DirectStore` pinned cold pool:** 2 MiB-aligned `MAP_ANONYMOUS` THP slabs (`276` contiguous `cudaHostRegister` regions) with strict host-RAM and zero-swap guards (`>= 19 GiB` `MemAvailable`, `0 B` bounce copies).
- **Matryoshka-12S mixed-width VRAM arena:** 12-stripe saliency-sorted `IQ2_XXS` experts split across frozen full-width seeds and adaptive `wreuse` prefetch slots.
- **Heterogeneous multi-GPU scheduling:** Asymmetric per-rank slot budgets, per-link H2D calibration, straggler balancing, and 24-core CCD-grouped Zen 3 SpinPool offload.
- **Custom zero-spill kernels & prefix caching:** Fused IMMA hot-expert kernels, KDA/residual-mix/tail fusions, and grid-aligned checkpointed prefix caching with verification.
- **Speculative decoding & live tuning:** `DSpark` (`Q8_0`) + `ngram-mod` with an online aged-calibration draft-depth governor and atomic zero-restart `/dev/shm` knob files (`k31_knobs`, `k31_dspark_knobs`).
- **Safety gate:** Exclusive 4-GPU lease wrapper (`scripts/gpu_lease_gate.py`) enforcing per-card VRAM floors, host RAM availability, zero swap, and clean teardown.

## Quick Start (Ampere v1.0)

- Release notes, hardware layout, verified speeds, and binary SHA-256s: [`ampere/docs/ampere-v1.0-frozen.md`](ampere/docs/ampere-v1.0-frozen.md)
- Engine reference & details: [`ampere/kimi-strata-direct/README.md`](ampere/kimi-strata-direct/README.md)
- Reproducible build guide: [`ampere/kimi-strata-direct/REPRODUCIBLE.md`](ampere/kimi-strata-direct/REPRODUCIBLE.md)
- Port & runtime overview: [`ampere/kimi-strata-direct/PORT.md`](ampere/kimi-strata-direct/PORT.md)
- Measurement & memory rules: [`ampere/docs/measurement.md`](ampere/docs/measurement.md)

## Origin & Attribution

Weaver is built on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) as its host server, GGUF loader, and `ggml-cuda` runtime, and originally evolved from the `Strata` (`1ed3763`) plugin architecture with extensive custom engineering for 4-GPU Kimi K3.1 Pro serving. To keep the frozen v1.0 release and build scripts 100% compatible, directory paths, library filenames (`libk31_strata_direct.so`), and environment variables (`K31_STRATA_*`) retain their original internal identifiers.

## License

See [LICENSE](LICENSE).
