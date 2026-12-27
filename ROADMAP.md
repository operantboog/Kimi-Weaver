# Weaver Prefill (Prompt-Reading) Speed Roadmap

On the blended **168 GB Blackwell + Ampere** rig, **`Weaver v0.15-blackwell`** now reads prompts at **`192.1 tok/s` cold** (**`213.8 tok/s` raw** per 4,096-token chunk) and **`176.8 tok/s` on cached follow-ups** — **2.0–2.2× faster** than `Weaver v0.11-ampere` (`95.7 / 80.7 tok/s`) and **+26% cold / +65% cached** over `Weaver v0.14-blackwell` (`152.7 / 107.3 tok/s`) — while writing at **`25.1–28.1 tok/s`** (**`31.8 tok/s`** reasoning).

This page explains **why reading is slower than writing** in plain English, tracks what just shipped in **`v0.15-blackwell`**, and lists the remaining ideas for future work.

---

> **Update, v0.16-blackwell:** 4,096-token prompts now read at 716–727 tok/s. See [what changed](blackwell/docs/blackwell-v0.16.md). The text below describes v0.15.

## The Plain-English Bottleneck

Imagine your 4 GPUs as **4 chefs** in a kitchen, and the 616 experts in `Kimi-K3.1-Pro-616E-IQ2_XXS-M12S` as **616 giant cookbooks**. About **108–127** favorite cookbooks sit right on the kitchen counter (VRAM); the remaining **~490–508** (`~392–406 GiB`) sit in the pantry down the hall (pinned RAM).

- **Writing is fast (`~25–32 tok/s`)** because the chefs only cook **1–6 words at a time** — ~90% of the cookbooks they need are already on the counter.
- **Reading is slower (`~192–214 tok/s`)** because we hand the chefs thousands of words at once. Across a large chunk, *almost every single one of the 616 cookbooks* gets requested by at least one word, so runners have to haul the entire pantry down the PCIe 4.0 hallway (~102 GB/s total) once per chunk.

---

## Improvement Tracker

| Priority | Idea | Plain-English Summary | Measured / Expected Impact | Risk / Quality Impact | Status |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | **Larger reading chunks (`-ub 4096`) + wider checkpoint spacing** | Haul the pantry **once per 4,096 words** instead of once per 2,048, cutting hallway trips in half (`env-blackwell-pro6000-k14-ub4096.sh`, `K31_PREFIX_CKPT_MIN_STEP=8192`). | **Measured:** `152.7 → 192.1 tok/s` cold (**+26%**), `107.3 → 176.8 tok/s` cached (**+65%**), `213.8 tok/s` raw 4K chunk | **None** (`1,086–1,126 MiB` free on all 4 GPUs) | **Shipped in `v0.15-blackwell`** |
| **2** | **DMA/compute overlap + chunked peer AR + fast raw checkpoints** | Overlap CE H2D copies with compute (`K31_STRATA_PREFILL_OVERLAP=1`), chunk 4-GPU peer reductions (`K31_STRATA_PREFILL_CHUNKED_AR=1`), and disable single-threaded KDA checkpoint compression (`K31_KDA_STATE_CODEC=0`). | **Measured:** checkpoint save dropped **`2.42 s → 0.25 s` (~10× faster!)**; combined with Idea 1 pushed cached follow-ups to **`176.8 tok/s`** | **None** (100% lossless) | **Shipped in `v0.15-blackwell`** |
| **3** | **Finer follow-up bookmarks (tail-chunk handling)** | Avoid triggering a full pantry haul for tiny leftover tails after a cached prefix (`K31_KDA_PREFIX_SPLIT_UBATCH=1` or CPU tail handling). | **Medium** (faster short multi-turn follow-ups) | **None** | Backlog |
| **4** | **Tune Matryoshka prefill width** | `v0.14`/`v0.15` already run `K31_STRATA_PREFILL_MATRY=1` (`full_width=0`); systematically tuning stripe width for lower-priority routed experts can cut cold bytes further. | **Medium (~1.2–1.5×)** | **Low–Medium** (requires long-context needle verification) | Backlog |
| **5** | **Native Blackwell `MXFP8`/`FP4` prefill or `-ub 8192`** | Standalone `SM120a` `MXFP8` microbenchmark (`bench_sm120_mxfp8_prefill.cu`) is staged in `blackwell/` for future Blackwell-only prefill kernels; `-ub 8192` is also wired as opt-in for larger-VRAM rigs. | **High (long-term)** | **Hardware / major lift** | Staged probe / Future |
