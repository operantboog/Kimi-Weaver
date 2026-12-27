# Kimi-Weaver

**Run `Kimi-K3.1-Pro-616E-IQ2_XXS-M12S` (1.93T parameters) on a single workstation — reading 4K prompts at ~720 tok/s, writing at ~21–30 tok/s, with 164K context and zero swap.**

**Weaver** is a custom multi-GPU inference engine for single-socket **ASRock Rack ROMED8-2T** workstations (AMD EPYC 7543, 512 GB DDR4-3200 ECC RAM, 4× unshared PCIe 4.0 ×16 GPUs). This repository contains **only clean, finished release builds** — no scratch development files or messy history.

---

## 1. Choose Your Engine Version

Both versions run the **exact same model pack** (`Kimi-K3.1-Pro-616E-IQ2_XXS-M12S`) and require **0 B swap** (swap turned off).

| Engine Release | Your GPUs | Total VRAM | Reading Speed *(5K cold / follow-up)* | Writing Speed *(canary / reasoning)* | Max Context | Status | Go To |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **`Weaver v0.11-ampere`** | 2× RTX 3090 Ti + 2× RTX 3090 *(all 24 GB)* | **96 GB** | `95.7 / 80.7 tok/s` | `13.4–17.6 tok/s` | `139,264` | **Frozen & verified** *(passed 131K+ gate)* | [**`ampere/`**](ampere/) · [Setup Guide](ampere/docs/ampere-v1.0-frozen.md) |
| **`Weaver v0.15-blackwell`** | 1× RTX PRO 6000 Max-Q *(96 GB)* + 3× RTX 3090-class *(24 GB)* | **168 GB** | **`192.1 / 176.8 tok/s`** *(`213.8` raw 4K)* | **`25.1–28.1 tok/s`** *(`31.8` reasoning)* | **`163,840`** | **Live-verified** *(canary & partial quality verified)* | [**`blackwell/`**](blackwell/) · [Setup Guide](blackwell/docs/blackwell-v1.0.md) |
| **`Weaver v0.16-blackwell`** *(newest)* | Same cards as v0.15 | **168 GB** | **`716–727 tok/s`** raw 4K *(v0.15 in the same test: `202–219`)* | **`20.8–29.5 tok/s`** *(v0.15 in the same test: `17.4–24.0`)* | **`163,840`** | **Live-verified** *(speed, image, 155K prompt)* | [Changes and build](blackwell/docs/blackwell-v0.16.md) |

*(Prior milestone: `Weaver v0.14-blackwell` was the first `-ub 2048` blended Blackwell release at `152.7 / 107.3 tok/s` prefill and `23.9–29.0 tok/s` decode; `v0.15-blackwell` adds `-ub 4096`, overlapped CE prefill DMA, chunked peer reduction, 10× faster raw checkpoints, and automatic shared-FFN dispatch.)*

---

## 2. Where to Get the Model Pack

Because the weights are **~488 GB**, they are **not** stored inside this Git repository. Both **`Weaver v0.11-ampere`** and **`Weaver v0.15-blackwell`** load the **exact same three GGUF assets** from one local folder:

| Asset Name | Approx. Size | What It Actually Is |
| :--- | :---: | :--- |
| **`Kimi-K3.1-Pro-616E-IQ2_XXS-M12S`** *(47 shards)* | `~488.4 GiB` | **616E** (616 of 896 routed experts retained; `1.93T` of the original `2.8T` [Moonshot AI](https://huggingface.co/moonshotai) model), **`IQ2_XXS`** (~2-bit quant), **`M12S`** (12-stripe saliency-ordered Matryoshka layout) |
| **`DSpark-Q8_0`** *(5-layer GGUF)* | `~1 GB` | Fast speculative draft model that predicts up to 6 upcoming tokens per step |
| **`mmproj-F16`** *(FP16 GGUF)* | `~1 GB` | Multimodal vision projector |

**Quick setup tips:**
- Place all 47 shards, `DSpark-Q8_0`, and `mmproj-F16` in one directory on a fast NVMe drive (~500 GB free).
- **Auto-generated index:** On `Weaver v0.15-blackwell`, `blackwell/kimi-strata-direct/scripts/generate_source_index.py` scans the 47 shard headers in ~1 second to build the local `source-index.tsv` map needed for direct pinned DMA.
- **Linux host prerequisites:** Turn off swap (`sudo swapoff -a` / comment out `/swapfile` in `/etc/fstab`), keep `>= 19 GiB` free host RAM, set `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and enable `NVreg_EnablePCIERelaxedOrderingMode=1` in `/etc/modprobe.d/`.

---

## 3. How Weaver Works (In Plain English)

Kimi K3.1 Pro is a **Mixture-of-Experts** model: for every word it reads or writes, it only wakes up **16 of 616** specialist experts per layer.

- **Hot experts live in VRAM:** Weaver keeps the most-used experts pinned directly on your GPUs (~48/layer on `v0.11-ampere`, **~108–127/layer** on `v0.14`/`v0.15-blackwell`, reaching **~90% cache hit rate** during writing).
- **Cold experts live in pinned RAM (`DirectStore`):** Remaining experts sit in contiguous 2 MiB-aligned page-locked RAM (`276` regions) and stream over all four PCIe 4.0 ×16 links at **~102 GB/s** aggregate with **0 B bounce copies**.
- **Built-in safety gate:** Every run is wrapped by `scripts/gpu_lease_gate.py`, which enforces `>= 512 MiB` free VRAM per GPU, `>= 19 GiB` free host RAM, `0 B` swap, and verified teardown.

---

## 4. What's Inside This Repo

```text
Kimi-Weaver/
├── README.md                  # You are here
├── ROADMAP.md                 # Plain-English prompt-reading (prefill) roadmap & completed wins
├── LICENSE                    # Repository license
├── ampere/                    # Weaver v0.11-ampere (4× 24 GB SM86, 96 GB VRAM)
│   ├── docs/ampere-v1.0-frozen.md
│   ├── kimi-strata-direct/    # Engine source, build script, launcher & tests
│   └── scripts/               # gpu_lease_gate.py & roofline tools
└── blackwell/                 # Weaver v0.15-blackwell (1× PRO 6000 + 3× SM86, 168 GB VRAM)
    ├── docs/blackwell-v1.0.md # Full setup guide, canary numbers & binary SHA-256s
    ├── docs/                  # Embedding placement, fusion & MXFP8/AOT audits
    ├── kimi-strata-direct/    # Dual-arch engine (sm_86;120a), patches, launcher & ub4096 profile
    └── scripts/               # gpu_lease_gate.py & pre-publish release_audit.py
```

---

## 5. Origin & Attribution

**Weaver** is built on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) as its host server, GGUF loader, and `ggml-cuda` runtime, and originally evolved from the `Strata` (`1ed3763`) plugin architecture with extensive custom engineering for 4-GPU Kimi K3.1 Pro serving (`DirectStore` 2 MiB THP cold pool, Matryoshka-12S mixed-width VRAM arena, adaptive `wreuse` prefetch, asymmetric multi-GPU scheduling, overlapped CE prefill DMA & chunked peer reduction, zero-spill IMMA/KDA/residual-mix/prefix-cache kernels, `DSpark` aged-calibration draft governor, and live `/dev/shm` knob tuning).

To keep all builds and scripts 100% compatible, directory paths, library filenames (`libk31_strata_direct.so`), and environment variables (`K31_STRATA_*`) retain their original internal identifiers.

## License

See [LICENSE](LICENSE).
