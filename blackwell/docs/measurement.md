# How to read the measurements

[Overview](../README.md) · [Experiment history](field-notes.md) · [Calculator and data dictionary](../review/README.md)

## Workstation and clocks

The test machine has a 32-core EPYC 7543, eight DDR4-3200 channels, 503.5 GiB of usable RAM and four 24 GB Ampere cards on separate PCIe 4.0 ×16 links. Two cards are RTX 3090 Ti and two are RTX 3090. There is no NVLink. One model serves one request at a time. Host memory bandwidth and four-link copy bandwidth come from different tests. Adding the peaks would overstate what the hardware can do when the CPU and GPUs read the same memory.

```text
                      resident experts in VRAM
                               |
draft rows -> attention -> route choices -> expert outputs -> verify -> committed tokens
                               |
                    missing weights from RAM
                       over four PCIe links
```

### Host memory rule

Keep 19 GiB (20.4 GB) of host memory available (`MemAvailable`) while a model is loaded. Everything above that is for the models. The machine's owner set this on 12 December 2026: the desktop session that shares the machine gets 20 to 25 GB, and 19 GiB is the smallest whole GiB in that range. It replaces the 60 GiB floor and the 52 and 48 GiB screens that earlier runs and studies used. Swap stays off. Card memory has its own rule, below.

The rule covers budgets as well as guards. Budget the 19 GiB allowance once. Charge known pending allocations separately and honor any stricter requirement of the active client or registered run. The Kimi serving path carries it in four places: the cold store's guard in `kimi-strata-direct/csrc/chimera_v13_cold_store.hpp`, the monitor in `kimi-strata-direct/scripts/run.py`, `live-arm.sh`, and the default of the shared `scripts/gpu_lease_gate.py`. `run.py` also passes it to the engine as `K31_STRATA_MIN_LIVE_AVAIL_GIB` and `K31_STRATA_MIN_UNPINNED_GIB`, the memory the engine leaves available and unpinned when it registers host memory. Runs up to 12 December 2026 had 60 and the launcher's 76 there. Set the variables to repeat one of them, and say so in the report.

On 12 December the machine had about 485 GiB available before a load, and a Kimi load takes about 427 GiB. The 60 GiB floors could then no longer be met, and two loads stopped at them after more than twenty minutes each. The 11 December run had started with 489.6 GiB and had 62.2 GiB left at its lowest point.

`run.py` states the pin cap, `K31_STRATA_PIN_GIB` (427), which is the launcher's default on this machine. Without it a start with less than 478 GiB available falls back to the launcher's 400 and registers less. The served 616-expert pack registers about 443 GB and stays under the cap. By the fit study in `review/kimi-896-fit`, so does the cold pool of its exclusive 896-expert layout, whose additional experts live on the cards only. Host records for experts that live on the cards need the cap raised. That is an unmeasured proposal: load once with the cap raised, read the launcher's `[Pin budget]` line, the engine's `Registration budget` line if it prints one and the lowest `MemAvailable` of the run, and keep the values at which the lowest point stays above the rule.

The engine's own cap on the expert payload it keeps in host memory, `max_cold_payload` in `kimi-strata-direct/csrc/k31_strata_fable.hpp`, equals that pin cap. It was 418 GiB until 12 December 2026, when it refused a load at a context of 131,072: the larger cache and compute buffers and the launcher's context allowance left 3,614 static slots on the cards against 4,735 at 8,192, about 9 GiB of experts moved to the host, and the payload passed 418 GiB while host memory and every card had room. A fixed line under the pin cap held memory back that the rule gives to the models. With the cap at 427 GiB the same load completed the same evening. The plan packed 452,871,585,792 bytes (421.8 GiB) with 3,522 frozen records, and 452,603,289,600 bytes were registered in 276 spans with no `Registration budget` line, under `[Pin budget] load=mmap live_floor=19 GiB reserve=19 GiB cap=427 GiB Normal_floor=10240 MiB`. `MemAvailable` went from 485.5 GiB to 47.5 GiB at its lowest point, and the cards kept 1,962, 2,460, 1,720 and 2,324 MiB free by rank during the prompts. After the release every card was back at 1 MiB with 486.2 GiB available. The six short prompts of the panel (the longest has 334 tokens) then ran at 21.92 decoder tokens per second against 23.22 at 8,192 from the same panel, and one of them ended early on a format error at 320 tokens. That is one load with short prompts: it shows that the context can be allocated and what it costs in rate when the context is nearly empty. It is not a test of a long prompt and not a quality result.

A run made under another floor should say which. Results recorded under the 60 GiB floor stay valid: a lower floor does not change what a run that passed did.

### Card memory rule

No card on this machine is a display card. All four are for inference only, and their full capacity is to be used. The machine's owner set this on 12 December 2026, after a run had been stopped for the older rule that kept 1,800 MiB free on the card at PCI bus 46:00.0. That rule dates from the time that card drove the monitor, and it is withdrawn for every engine, launcher and monitor.

What the machine showed on the same evening, read-only: `display_active` is Disabled on all four cards, each card has 1 MiB in use at idle and no process on it, the X server runs on the dummy driver with the NVIDIA devices ignored, and the only connected output is on the board's own ASPEED VGA. Nothing of the desktop holds memory on a card or can take any.

What a run keeps instead is one floor for every card, the 512 MiB that the engines already used for a card without a display. It is an engineering margin against an allocation failing in the middle of a request. It is not owed to anything else, so it is open to measurement like any other reserve. The Kimi serving path has in fact run this way since before 11 December: `launch.sh` refuses to serve without `K31_GPU_HEADLESS=1`, and with the served profile (`FABLE_K1=1`) `minimum_free` in `kimi-strata-direct/csrc/k31_strata_fable.hpp` is then 512 MiB on every rank. The 1,800 MiB branch that remains in that function for rank 0 cannot be reached by a served run. The live run of 11 December printed 1,320 MiB free on that card after registration.

The rule covers reserves as well as guards, as the host memory rule does. The launcher's reserves on the four cards (2,152, 2,700, 3,144 and 6,200 MiB by rank for the served Kimi profile) were sized with a display card in mind and before anyone sampled the cards during a request. Two loads of 12 December sampled them once a second: at an 8,192-cell context the lowest free memory during the prompts was 1,082, 1,596, 850 and 1,454 MiB by rank. So about 5 GiB is free at the peak, about 3 GiB of it above the floor. Giving that to expert slots or to context is an unmeasured proposal, because a different arena changes which experts are resident and with them the routing bonus and the output. The test: load once with each reserve lowered to its measured peak use plus the floor and a 128 MiB margin, sample each card once a second, and compare slots, rate and the quality gates with the unchanged profile.

Records of earlier runs that state 1,800 MiB of display headroom stay as they are. They describe what those runs kept.

The bottleneck is the time to finish the last rank and rejoin the other work. Drafting multiple candidates can amortize a weight read across several tokens. The traffic charge is for the union of requested weights, including rejected rows. Only committed output earns credit.

* **Decoder rate in the archived tables** divides total generated tokens by the sum of server decode times. For [new comparisons](serving-objective.md#keep-the-clocks-distinct) count delivered post-seed commitments, including reasoning consumed by the native client, on both clocks, with each committed token credited once across checkpoint replay.
* **Request rate** uses the sum of client wall times on a loaded server, including prompt processing. Neither clock includes loading the model or running the answer validators.
* **Time to a verified answer** also counts failures, retries and validation. This is the clock we want in the next comparison of different models. It is not recorded in the current panel.
* The six fixed tasks cover strongly connected components, a SIMD ring buffer, an eigenvalue and determinant problem, tool orchestration, a SQL root cause and consistent hashing. Kimi ran to completion. The paired Ergo free-generation comparison had a cap of 512 per case.

The v11b arithmetic is 9,309 / 503.64848 = 18.483 decoder tok/s and 9,309 / 536.415 = 17.354 request tok/s. Delivering the same number of tokens at 20 request tok/s requires saving 70.965 seconds. Removing all 19.225 seconds attributed to neural drafts in the trace cannot close that gap alone.

On Ergo, the fixed-packet target ratio is the mean time of two control passes divided by one candidate time, (1371.612 + 1316.531) / (2 × 1129.263) = 1.1902. The shadow pass checks arithmetic and stays outside the ratio. The test used seven forced packets. A ratio of 1.1902 corresponds to 15.98% less target time. The free-running tests changed outputs and lengths.

## Three quality questions

| Question | Comparator | What the answer leaves open |
| --- | --- | --- |
| Does a runtime change preserve its target? | Same inputs, same pack, ordinary decoding versus speculative verification, including real rejections | How faithful the pack is to the larger reference |
| Did compression change the next-token distribution? | Teacher-first full-vocabulary KL and top-1 agreement under fixed histories | What the model will do after its own choices change the history |
| Does the answer work? | Fixed executables, tool outcomes and blind held-out tasks | General capability beyond the tested workload |

For KL, score a known history under the reference distribution P and a candidate Q. At each scored position compute `sum_v P(v) × (log P(v) − log Q(v))` in nats. Divide the summed result by the scored position count. The reference comes first. Top-1 agreement counts equal most-likely tokens. Negative log likelihood uses the next token in the text. A lower KL is useful evidence. The project's 0.05-nat screen alone cannot establish comparable task quality.

We resample whole documents within each domain and use the same draws for both members of a paired comparison. Each bootstrap draw divides by its own number of scored positions. We report the 2.5th and 97.5th percentiles. The intervals describe variation over this document set. Repeated use of a panel during development, calibration choices and different machines add uncertainty they cannot measure.

### Kimi

The reference is [yetalabs/Kimi-K3.1-Pro-abliterated at 0911ef07](https://huggingface.co/yetalabs/Kimi-K3.1-Pro-abliterated/tree/0911ef07). It is a modified release with MXFP4 weights. There is no comparison to an original unquantized Kimi checkpoint here.

The full-depth study scored 92,147 positions in 56 documents covering chat, code, prose and technical text. An extra 256 local positions remain outside these estimates. An independent fixed-feed runtime audit compared 256 choices on archived continuations. There we retained teacher top tokens and grouped the remainder into a tail. The resulting divergence is a lower bound. The selected v11b policy matched 222/256, with grouped KL 0.14085. v11c matched 225/256 with 0.14978. The full-width local controls matched 221/256 and 223/256. Each selected policy matched its own local control on 245/256.

The candidate layout stores 336 experts at twelve stripes and 560 at six per layer. At 709,632 bytes per stripe this costs `92 × (336 × 12 + 560 × 6) × 709632 = 482,595,176,448` bytes. The placement model assigned 39,052,468,224 of those bytes to VRAM. The rest competes with the trunk, runtime, pinned allocations and kernel memory. This is a plan, with no full export or native qualification.

The four-layer study used the output head after layers 0 through 3 with its own truncated teacher. It compares allocations at equal bytes. Gate and Up kept 924 bytes per row by assigning 3, 5 and 6 blocks to the high, middle and low precision formats. Down assigned 7, 7 and 14 groups of 128 output rows and kept 236,544 bytes per stripe. Rotating into the principal directions of the shared projections made those allocations meaningful. A slower mixed decoder can erase a gain at equal byte count.

The 616-expert timing pack, the source-precision 616-ID counterfactual, and the proposed compressed 896-ID store are three different configurations. The layer-streamed studies used BF16 hidden states and floating-point operations. They omit native Q8 activation effects and the precise serving policy.

### Ergo

The full-depth diagnostic compares [Amazon-FMR/Ergo-bf16 at 173c7520](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/173c7520) against candidates using the same deployed output head. The teacher uses its own reference head. The control combines IQ2_XXS Up with Q2_K Down through layer 24 and Q3_K Down in layers 25–63. Related weight sources are [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb) and [antirez/ergo-gguf](https://huggingface.co/antirez/ergo-gguf/tree/6d4d3445). The 154 documents cover 197,781 positions including 24,767 tool positions.

The worker failed after writing the score tensor because the finalization code had no import for `hashlib`. All 64 layers finished. Independent checks verified the worker digests and exact agreement with the earlier per-position teacher and control scores. The original judge never issued a passing receipt. The component comparisons help choose an experiment and carry no release authority.

The local rank-16 study used a different, teacher-forced path. Q3 Down was active only at layer 25. We sampled four experts each in layers 1 and 25 using 48 separate calibration transcripts. Fit used 24 documents, selection 12 and holdout 12, evenly divided between tool and ordinary transcripts. All eight experts saw the same documents within a split. No document crossed splits or matched a frozen evaluation document. There were 984 held-out expert rows at 824 distinct document positions.

For the common correction, let X contain the fit inputs, weighted so experts have equal mass and the two domains have equal mass within each expert. Inside a domain the weights are proportional to the square of each router coefficient. Form S from the leading 16 eigenvectors of the uncentered weighted input second moment. For expert e store `B_e = Sᵀ (W_reference,e − W_served,e)`. Both S and B are stored as BF16.

```text
x [8192] ----> served Up ---------------------------------> z [4096]
    |                                                         |
    +--------> shared S [8192,16] -> B_e [16,4096] -> delta --+
                                                              |
                            adjust only active amplitudes -> squared ReLU -> fixed Down -> RMS
```

Positive amplitudes are bounded between one eighth and four times the original. The primary test preserves the original positive features, preventing new Down column requests at fixed inputs. One basis costs 262,144 bytes per layer, with 131,072 bytes per expert. Logical storage for all layers would be 2,130,444,288 bytes before replication. The eight-expert example can be replicated in about 1.50 MiB per GPU including its directory and temporary space. Replicating the whole bank would exceed the display card's measured spare capacity. A different mapping needs a new traffic and timing measurement.

The error is the relative L2 distance between normalized expert outputs, weighted by the squared router coefficients. The reference replaces only Up and holds Down, the input, normalization and routes fixed. Recovery is `1 − sqrt(corrected SSE / served SSE)` on matched rows. This excludes cross-expert cancellation and later layers.

To leave selection, both tool and ordinary errors had to improve by at least 1%. On holdout each needed at least 25% recovery with a paired 95% upper endpoint below zero for the L2 change. No packet could add Down traffic, and missed reference feature energy could not increase beyond numerical tolerance. The pooled table includes all eight selection decisions. Selecting only the four experts that passed holdout would bias the estimate.

## What an outside evaluation should require

1. Freeze the pack digest, resident map, start-up bandwidth calibration, prompt renderer, sampling policy and version of each validator. Keep the live teacher, same-pack control and quantization study labeled separately.
2. Repeat fixed-input target timing in alternating order. Compare ordinary and speculative output for the same corrected target, exercise genuine rejection and rollback, and check cold 4,096-token prefill before long-context tests.
3. Time full answers on fresh prompts with matched tool access, reasoning allowance and stop policy. Report solved tasks, failed calls, timeouts, first token, completion latency and output tokens. Pair each challenger with all three [installed reference profiles](serving-objective.md). The earlier Qwen Q5 and two-model comparison cannot supply the Q8 or GLM outcomes.
4. Log per-rank bytes, packet widths, accepted tokens, worst-rank wait, free memory on each card, host swap and PCIe errors. Hold the [card memory floor](#card-memory-rule) on every GPU (no card drives a display), require zero swap and release all four cards after the test.

## Reading behind the experiments

[QERA at ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/21718991f6acf19a42376b5c7a8668c5-Abstract-Conference.html) motivates optimizing the effect of quantization error on actual inputs. Our shared sixteen-direction constraint and fixed feature mask are local choices. [Preserve-Then-Quantize at ICML 2026](https://proceedings.mlr.press/v306/cho26e.html) distinguishes protecting dominant directions during compression from repairing them afterward. [vExpert at NeurIPS 2026](https://neurips.cc/media/neurips-2026/Slides/155312.pdf) discusses storage and load balancing in distributed inference. We charge the workstation's shared PCIe links explicitly and use only local timings in our comparisons.
