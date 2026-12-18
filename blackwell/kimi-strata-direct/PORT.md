# Weaver — Direct-Store Port Notes *(originally `Strata v12`)*

The isolated SM86 plugin built in 19.47 seconds with GPUs hidden. All 10 emitted kernels had zero stack and spills. The plugin loaded successfully and exported the same 12 Strata ABI symbols as the original. Both original runtime hashes still match. The live branch remains pending the Chimera speed decision and host admission.

## Source and launch boundaries

- The backend fork derives from `/var/tmp/wp6-s1-strata/k31_hybrid_engine/k31_strata_backend.cu` at Strata `1ed3763`. The candidate lives alongside copied headers in [the backend source directory](csrc/). [The build script](scripts/build.sh) links the original llama.cpp `b80ec40d` GGML ABI, `ggml-base`, CUDA runtime, cuBLAS, dl, and pthread.
- The [isolated launcher](scripts/launch.sh) retains the existing model, profile, and llama-server and selects this plugin. It opts into `K31_STRATA_DIRECT_COLD_INDEX` and defaults to `K31_STRATA_DMA_MODE=sm_uint4`. The compiled plugin keeps the original host-store path when the direct index is unset.
- The locally generated source index (`source-index.tsv`) has the 276 data ranges from the existing sealed ABI21 manifest. The plugin verifies each loaded tensor's mapped file device, inode, and byte offset against the index before using the store. It requires the 92-layer, 616-expert Matryoshka layout and the four-GPU mixed arena.

## What the adapter changes

The adapter exposes the registered HugeColdStore slabs through the existing `ExpertHostDesc` and borrowed `PinSpan` records. The current uint4 gather reads those pointers into the existing staging or persistent slots. The adapter skips the legacy GGUF pin sweep, including its deferred third-slab pass, and leaves the route scoring, stripe scheduling, CPU work rules, cache admission policy, and GPU output reduction in their current code paths.

The cold table excludes full-width seeds. Those particular experts stay in their original full-width VRAM slots so an evicted expert can never lose its backing. Partial-width cache slots remain eligible for the incumbent CRF promotion. Full-width adaptive vacancies would need host copies for their original seed experts and a fresh RAM admission calculation. Seed uploads still use Strata's existing transient host bounce where a seed comes from the unpinned GGUF mapping.

The retained GGML graph split is load-bearing. Its Strata custom operation reads back logits and quantized inputs and synchronizes events before CPU route/promotion and output accumulation. Capturing that path end to end would need a device routing/promotion implementation and a device accumulation replacement in addition to mapped copying. The current staged port preserves the custom-op ABI and its existing graph boundary.

## Host feasibility

The observed regular mixed arena has 2,752 full-width seed slots. With that set fixed, the direct payload is 459,160,289,280 B, or 427.626 GiB before slab padding. Anonymous initialization needs at least 491.626 GiB available before up to 0.539 GiB of padding. That includes the explicit 60 GiB floor and the store's 4 GiB driver allowance.

The previous regular run measured 411.404 GiB of legacy registrations and reached a minimum 62.192 GiB live headroom. This direct payload would add roughly 16.22 GiB before padding, so the stock regular split may fail the host floor. Actual Speed slot placement and startup availability determine admission. The candidate enforces the floor before faulting the full arena. Live parity, cold-read, and speed measurements remain pending.

The original run kept `offline.json`, `ptxas.log` and `exported-abi.txt` in its local build directory. They are outside this repository.

## Guarded fallback controller

[The live controller](scripts/live-arm.sh) runs the frozen D01–D06 messages and validators under the four-card lease. The server startup allowance is 2,400 seconds, and measured requests have no overall deadline. It samples host headroom and swap, uses private `/dev/shm` runner state, and requires a <500 MiB post-attempt GPU census. The lease receipt carries upstream PCIe AER samples and the service exit. The benchmark keeps the original 8,192-token context. Increasing it to 128K would consume capacity ahead of this gate.

The mixed arm keeps the stock mixed capacities. If the cold-store initializer rejects its RAM admission and the GPUs drain, the controller retries a compact placement in the same lease. Compact reuses the same per-rank reserved VRAM budget. Each layer keeps one least-frequent full-width seed mutable, with its original bytes in the host store. In the observed Regular capacity this yields 4,028 fixed experts, 92 mutable full-width slots, a 417.507 GiB payload, and minimum anonymous admission of 481.507 GiB before slab padding. This reduces the projected host requirement by 10.120 GiB. The 60 GiB free-memory floor and original model bytes apply to both arms.

For direct Speed qualification after the Chimera decision:

```bash
/var/tmp/romed8-post-reboot.h1uc3p6I/direct-read-report/strata-direct/live-arm.sh   /var/tmp/romed8-post-reboot.h1uc3p6I/direct-read-report/strata-direct/live-speed   --mode speed --placement auto --tokens 128
```

Select `--placement compact` to run only the compact geometry, or `--backend stock` for the original binary control. The controller mock verified both the RAM-refusal retry and the post-registration stop. The compact plan fixture passed ASan/UBSan.

## Resident-aware registration and VRAM entry check

The port now uses the same resident-aware registration logic as the 276-region Kimi canary. Before registering a populated anonymous or huge-page region, it charges incremental host metadata instead of charging the resident payload again. Reused tmpfs regions retain the full fault-in charge. After each registration it verifies the 60 GiB host floor and releases all prior registrations on failure. Strata keeps its own `strata616.cold` backing and `strata616.cold.json` manifest. The default `/mnt/k31-cold` is absent on this host, so normal initialization selects the anonymous path.

The direct plugin checks physical free VRAM before loading the host store. Kimi measured page-table consumption close to 768 MiB per rank, so Strata admits with 800 MiB of page-table reserve in addition to the required free VRAM. It measures the physical floor again after mapping. The stock 8K launcher's per-rank arena reserves already exceed these requirements. Compact preserves exactly the same arena budgets.

| CUDA rank | Existing arena reserve | Before registration required | After registration required | Existing reserve less entry requirement |
| --- | ---: | ---: | ---: | ---: |
| 0 | 6,100 MiB | 2,600 MiB | 1,800 MiB | 3,500 MiB |
| 1 | 2,800 MiB | 1,312 MiB | 512 MiB | 1,488 MiB |
| 2 | 3,500 MiB | 1,312 MiB | 512 MiB | 2,188 MiB |
| 3 | 6,800 MiB | 1,312 MiB | 512 MiB | 5,488 MiB |

The table records the port as it was made. Two of its figures are no longer what a served load uses. `launch.sh` refuses to serve without `K31_GPU_HEADLESS=1`. With it, and with `K31_STRATA_FABLE_K1=1` set by the caller, rank 0 has the same entry requirement as the other ranks, 1,312 MiB before registration and 512 MiB after: no card has a display reserve ([card memory rule](../docs/measurement.md#card-memory-rule)). The host floor is 19 GiB, not 60 ([host memory rule](../docs/measurement.md#host-memory-rule)). The first and last columns are reserve policy 1 of `launch.sh`, which is still the default and still gives these values. Policy 2 (`K31_STRATA_RESERVE_POLICY=2`, opt-in) is 2,120 / 2,160 / 3,350 / 5,800 MiB from measured use up to 139,264 cells, and the launcher accepts it only with Fable mode, the headless marker and the draft model on rank 3 ([README](README.md)). The engine's entry requirement is unchanged: without Fable mode rank 0 still needs 2,600 MiB before registration and 1,800 MiB after. `k31_strata_fable.hpp` names the two parts of the uniform requirement, the 512 MiB safety floor and the 800 MiB registration reserve, as a second policy that equals the original whenever the engine reads the load as headless. 

The right-hand column is budget arithmetic. The two CUDA memory probes will establish actual free VRAM with the Speed model loaded. Both phases appear in the runner's `registration_vram` field. A host-floor stop during registration ends the arm after teardown. Compact remains available for initial RAM admission refusals. Its 417.507 GiB payload is a projection from the recorded Regular capacity and includes one mutable full-width seed per layer. Measure the actual Speed plan and preserve the host floor through initialization.

The refreshed DSO rebuilt in 18.89 s with GPUs hidden. All 10 SM86 functions reported zero stack, local memory and spills and all 12 stock ABI names match. The offline runner (local log `offline-runner.log`) verified the rebuilt DSO, source index, untouched stock SHA-256 values and frozen validators. No Strata GPU lease was acquired for this recheck.
