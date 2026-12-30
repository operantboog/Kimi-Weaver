# Weaver v0.16-blackwell

Same model pack, cards and context sizes as [v0.15](blackwell-v1.0.md). Prompt reading is about 3.3 times faster and writing about 22% faster.

## Measured, installed launchers, same prompts

| Measure | v0.15 | v0.16 |
|---|---|---|
| 4,096-token prompts, third to sixth after start | 202 to 219 tok/s | 716 to 727 tok/s |
| First 4,096-token prompt after start | 211 tok/s | 628 tok/s with a saved preload table, about 400 without |
| Writing, 12 everyday prompts, up to 400 tokens each | 20.1 tok/s (17.4 to 24.0) | 24.5 tok/s (20.8 to 29.5) |
| Writing, 4 prompts, server sampling | 19.3 tok/s | 22.9 tok/s |
| Lowest free memory on a card | 1,008 MiB | 814 MiB |

- One start per version at 139,264 context. v0.16 was faster on all 16 writing prompts. An earlier test with two starts of each gave +210% reading and +28% writing.
- At 163,840 context, v0.16 read a 155,000-token prompt at 441 tok/s and described a test image correctly. No run used swap.
- These writing prompts differ from the v0.15 canary (25.1 to 28.1 tok/s), so compare only within this table. No prompt here reached 30 tok/s; highly repetitive output can pass 45.

## What changed

- All dense layers run on the PRO 6000. The three 24 GB cards hold only experts.
- Prefill groups expert work by width, uses more preload slots, and lets only the Ampere cards exchange sums directly.
- In decode, shared experts run beside the routed ones, the cards are launched in parallel, and the residual-mix kernel is split.
- The engine can save which expert widths it needs (`K31_STRATA_PREFILL_SEEN_FILE=path`), so the first prompts after a restart preload well. A missing or damaged file is ignored.

Every switch is off when unset.

## Output checks

- Prompt reading: the first token's probabilities were bit-equal to v0.15 on 12 prompts of 37 to 8,192 tokens.
- Writing: shared-expert overlap and parallel launch were bit-equal in a repeatable test mode with two fused kernels disabled. The split kernel was bit-equal in its own tests.
- Served text can differ from v0.15. In both versions, writing depends on which experts are already on a card, so a strict comparison of served output does not pass.
- The saved preload table has no exactness run of its own. It only chooses what to load early.

## Build

From the repository root, the end-to-end builder applies `base-patches/0001..0009`, the `v0.15` + `v0.16` `llama.cpp` and engine patches, builds `llama-server`, and compiles `libk31_strata_direct.so` with zero register spills verified:

```bash
./scripts/build-from-source.sh --target blackwell
```

Manual patch order (automated by the script above):
1. Engine: start from `csrc/`, then apply, in order, `kimi-cold-bw-scale-gpu3`, `kimi-enq-fusion`, `kimi-prefill-overlap`, `kimi-prefill-chunked-ar` (these four are v0.15),
   `kimi-dense-blackwell-engine` and `kimi-prefill-seen-table`. `kimi-dense-blackwell-engine` already contains `kimi-prefill-wide`; do not apply both.
2. llama.cpp: on the v0.15 tree, apply `kimi-res-mix-split` (copy `csrc/k31_res_mix_split.cuh` into `ggml/src/ggml-cuda`) and `kimi-shexp-overlap`.
3. Settings: `scripts/env-blackwell-pro6000-v0.16.sh`, used in place of the v0.15 profile.

`tests/test_v016_release.py` checks the engine patch order and the settings. `scripts/launch.sh` has not been run with this profile; the numbers above come from a local launcher with the same settings.
