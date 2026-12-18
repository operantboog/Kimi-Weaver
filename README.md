# Kimi-Weaver

**Run a 1.93-trillion-parameter AI model on a single workstation — at up to ~29–31 words per second, with full 164K context and zero swap.**

**Weaver** is a custom multi-GPU inference engine for running **Kimi K3.1 Pro** on a single-socket **ASRock Rack ROMED8-2T** (AMD EPYC 7543, 512 GB DDR4-3200 ECC RAM) with four GPUs on separate PCIe 4.0 ×16 slots. This repository holds **only clean, finished release builds** — no scratch development files or messy history.

---

## 1. Choose Your Engine Version

Both versions run the **exact same Kimi K3.1 Pro model files** and require **0 B swap** (swap turned off).

| Version | Your GPUs | Total VRAM | Reading Speed *(5K cold / follow-up)* | Writing Speed *(canary / burst)* | Max Context | Status | Go To |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **4× Ampere** *(v1.0)* | 2× RTX 3090 Ti + 2× RTX 3090 *(all 24 GB)* | **96 GB** | `95.7 / 80.7 tok/s` | `13.4–17.6 tok/s` | `139,264` | **Frozen & verified** *(passed 131K+ gate)* | [**`ampere/`**](ampere/) · [Setup Guide](ampere/docs/ampere-v1.0-frozen.md) |
| **Blended Blackwell + Ampere** *(v1.0)* | 1× RTX PRO 6000 Max-Q *(96 GB)* + 3× RTX 3090-class *(24 GB)* | **168 GB** | **`152.7 / 107.3 tok/s`** | **`23.9–29.0 tok/s`** *(`31.1` reasoning)* | **`163,840`** | **Live-verified (`stage-k14`)** *(quality sweep running)* | [**`blackwell/`**](blackwell/) · [Setup Guide](blackwell/docs/blackwell-v1.0.md) |

---

## 2. Where to Get the Model Files

Because the model weights are **~488 GB**, they are **not** stored inside this Git repository. Both the **Ampere** and **Blended Blackwell** builds use the **exact same model pack** in one folder:

| File(s) | Approx. Size | Role |
| :--- | :---: | :--- |
| **Kimi K3.1 Pro 616-Expert Matryoshka-12S GGUF (`IQ2_XXS`)** *(47 shards)* | `~488 GB` | The main 1.93T model (base model: [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai)) |
| **`DSpark` draft model (`Q8_0`, 5-layer GGUF)** | `~1 GB` | Fast "helper" model that guesses upcoming words so Weaver writes faster |
| **Multimodal projector (`mmproj`, FP16 GGUF)** | `~1 GB` | Lets the model view images |

**Tips for setting up the model folder:**
- Store all 47 shards, the `DSpark` draft file, and `mmproj` together in one directory on a fast NVMe SSD (with ~500 GB free).
- **Index file (`source-index.tsv`):** On the Blended Blackwell build, `blackwell/kimi-strata-direct/scripts/generate_source_index.py` automatically scans the 47 shard headers in ~1 second and generates the local `source-index.tsv` map Weaver needs for direct pinned DMA (zero manual setup).
- **Host RAM rule:** Turn off swap (`sudo swapoff -a` / comment out `/swapfile` in `/etc/fstab`) and keep at least **19 GB** of free RAM for the operating system.

---

## 3. How It Works (In Plain English)

Kimi K3.1 Pro is a **Mixture-of-Experts** model: for every word it reads or writes, it only wakes up **16 out of 616** specialist "experts."

- **Hot experts live on your GPUs (VRAM):** Weaver keeps your most-used experts pinned directly in GPU memory (~48/layer on 4× Ampere; **~127/layer** on Blended Blackwell, with **90–91%** cache hit rate during writing).
- **Cold experts live in pinned RAM (`DirectStore`):** The remaining experts sit in contiguous, page-locked system RAM and stream over all four PCIe 4.0 ×16 links at **~102 GB/s** total with **0 B bounce copies**.
- **Built-in safety gate:** Every launch runs inside `scripts/gpu_lease_gate.py`, which checks that every GPU stays above `512 MiB` free, the system keeps `>= 19 GiB` free RAM, and swap stays at `0 B` — cleanly shutting down if any floor is ever breached.

---

## 4. What's Inside This Repo

```text
Kimi-Weaver/
├── README.md                  # You are here
├── ROADMAP.md                 # Plain-English roadmap for faster prompt reading (prefill)
├── LICENSE                    # Repository license
├── ampere/                    # Frozen 4× 24 GB Ampere (96 GB, sm_86) release
│   ├── docs/ampere-v1.0-frozen.md
│   ├── kimi-strata-direct/    # Engine source, build script, launcher & tests
│   └── scripts/               # gpu_lease_gate.py & roofline tools
└── blackwell/                 # Blended 1× PRO 6000 (96 GB) + 3× Ampere (168 GB, sm_86;120a) release
    ├── docs/blackwell-v1.0.md
    ├── kimi-strata-direct/    # Engine source, dual-arch build, self-contained launcher & source-index generator
    └── scripts/               # gpu_lease_gate.py & pre-publish release_audit.py
```

---

## 5. What's Next

Prompt writing is already **2.16× faster** on Blended Blackwell (`~29–31 tok/s`). The next big frontier is **faster prompt reading (prefill)** — see [**ROADMAP.md**](ROADMAP.md) for a plain-English breakdown of the 5 highest-leverage ideas.

---

## 6. Origin & Attribution

**Weaver** is built on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) as its host server, GGUF loader, and `ggml-cuda` runtime, and originally evolved from the `Strata` (`1ed3763`) plugin architecture with extensive custom engineering for 4-GPU Kimi K3.1 Pro serving (`DirectStore` 2 MiB THP cold pool, Matryoshka-12S mixed-width VRAM arena, adaptive `wreuse` prefetch, asymmetric multi-GPU scheduling, zero-spill IMMA/KDA/residual-mix/shared-FFN/prefix-cache kernels, `DSpark` aged-calibration draft governor, and live `/dev/shm` knob tuning).

To keep all frozen builds and scripts 100% compatible, directory paths, library filenames (`libk31_strata_direct.so`), and environment variables (`K31_STRATA_*`) retain their original internal identifiers.

## License

See [LICENSE](LICENSE).
