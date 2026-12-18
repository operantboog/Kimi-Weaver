# Weaver Prefill (Prompt-Reading) Speed Roadmap

On the blended **168 GB Blackwell + Ampere** rig (`stage-k14`), Weaver already writes at **~24–31 tokens/sec** (with a **90–91%** cache hit rate) and reads new prompts at **~153 tokens/sec** (`182–195 tokens/sec` raw per 2,048-token chunk, `107 tokens/sec` on cached follow-ups).

This page explains **why reading is slower than writing** in plain English, and ranks the **5 best ways to make reading much faster** next.

---

## The Plain-English Bottleneck

Imagine your 4 GPUs as **4 chefs** in a kitchen, and Kimi's 616 experts as **616 giant cookbooks**. About **127** favorite cookbooks sit right on the kitchen counter (VRAM); the other **~489** (`~360–392 GB`) sit in the pantry down the hall (RAM).

- **Writing is fast (`~29–31 tok/s`)** because the chefs only cook **1–4 words at a time** — 91% of the cookbooks they need are already on the counter.
- **Reading is slower (`~153 tok/s`)** because we hand the chefs **2,048 words at once** (`-ub 2048`). Across 2,048 words, *almost every single one of the 616 cookbooks* is needed by at least one word. So for **every 2,048-word chunk**, runners have to haul the entire pantry down the hallway (PCIe 4.0) to the kitchen — and then haul it **all over again** for the next 2,048 words.

**Measured baseline (`stage-k14`, `-ub 2048`):**
- Hauling `~360 GB` across four PCIe 4.0 ×16 links (`~102 GB/s` total) takes **`~3.6 s`** → theoretical hallway ceiling of **`~570 tok/s`** at `-ub 2048`.
- Actual `stage-k14` timing per 2,048-token chunk: **`10.5–11.25 s`** (`182–195 tok/s` raw) **plus `2.3–2.6 s`** synchronously saving a `526 MB` prefix-cache checkpoint after each chunk (lowering effective cold reading to `152.7 tok/s`).
- We are currently using only **~27–34%** of the PCIe hallway's ceiling — leaving massive headroom even without new hardware.

---

## Ranked Improvement Ideas

| Priority | Idea | Plain-English Summary | Potential Gain | Risk / Quality Impact | Status |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **Larger reading chunks (`-ub 4096` / `8192`)** | Haul the pantry **once per 4,096 words** instead of once per 2,048 — literally cuts hallway trips in half (doubling the PCIe ceiling from `~570` to `~1,140 tok/s`). The backend already supports up to `8192` via `K31_STRATA_MAX_PREFILL`; only the old 96 GB launcher guard blocks `ub4096`. | **High (~1.4–2.0×)** | **None** (exact same math; just needs slightly more VRAM scratchpad on `CUDA0–2`) | Planned next |
| **2** | **Better DMA/compute overlap + async checkpoints** | Keep runners carrying cookbook #2 while chefs compute cookbook #1 inside `phase=grouped` (`k31_strata_backend.cu:6011`), eliminating the ~7 s of stalls/sync per 2,048-token chunk. Also make the **`2.4 s` prefix-cache checkpoint save** asynchronous or spaced wider (e.g., every 4,096–8,192 tokens) instead of pausing every chunk. | **High (~1.5–2.5×)** | **None** (100% lossless) | Planned next |
| **3** | **Finer follow-up bookmarks (tail-chunk handling)** | Currently Weaver saves bookmarks on a 2,048-token grid. A 2,423-token follow-up leaves a **375-token leftover** that still triggers a full `~9 s` pantry haul. Using finer bookmarks (`K31_KDA_PREFIX_SPLIT_UBATCH=1`) or running tiny leftover tails on the CPU cuts multi-turn follow-up latency dramatically. | **Medium (2–3× faster short follow-ups)** | **None** | Backlog |
| **4** | **Tune Matryoshka prefill width** | Each expert has 12 "pages" (stripes) of detail. `stage-k14` already runs `K31_STRATA_PREFILL_MATRY=1` (`full_width=0`); systematically tuning the stripe width for lower-priority routed experts during prefill can cut cold bytes further. | **Medium (~1.2–1.5×)** | **Low–Medium** (must verify long-context needle retrieval quality) | Backlog |
| **5** | **Native Blackwell `FP4` prefill / additional VRAM** | Use Blackwell's native 4-bit math for prefill compute, or add a second 96 GB GPU to shrink the cold pantry in RAM permanently. | **High (long-term)** | **Hardware / major lift** | Future |
