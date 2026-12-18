# Weaver Decode Engine (`kimi-strata-direct/`)

**Weaver** (internal directory `kimi-strata-direct`, built on `llama.cpp` `b80ec40d` and evolved from `Strata 1ed3763`) is the primary decode backend for **`Kimi-K3.1-Pro-616E-IQ2_XXS-M12S`** (`1.93T` MoE, 616 routed experts/layer, top-16) on the `ROMED8-2T` 4-GPU + 8-CCD EPYC workstation.

It pairs a standalone `sm_86` CUDA + Zen 3 AVX2 dynamic library (`libk31_strata_direct.so`, loaded into `llama.cpp` `b80ec40d`) with `HugeColdStore` (`2 MiB`-aligned `MAP_ANONYMOUS` THP slabs registered once via `cudaHostRegisterMapped | cudaHostRegisterPortable`), 12-slice saliency-sorted Matryoshka `IQ2_XXS` cold experts, a session-LRU dynamic VRAM cache, and an online acceptance-driven speculative draft governor (`libstrata-draft.so`).

## Measured Performance on `ROMED8-2T` (`2026-12-10`, Zero Swap)

| Arm | Context | Token Cap | Weighted Decode (`D01..D06`) | Mean Step Latency | Committed Tokens / Step | Draft Acceptance | Host Swap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Strata-Direct Speed (Fixed 2/6 Drafts)** | `8,192` | `128` (`<think>`) | `22.08 tok/s` | `149.3 ms` | `3.30` | `465 / 646` (`71.98%`) | `0 KiB` |
| **Strata-Direct Speed (Adaptive Governor)** | `8,192` | `128` (`<think>`) | **`23.27 tok/s`** | **`140.6 ms`** | **`3.27`** | `522 / 1006` (`51.89%`) | `0 KiB` |
| **Strata v12 Regular (Control)** | `8,192` | `128` (`<think>`) | `13.36 tok/s` (`17.44` D03 peak) | `187-273 ms` | `2.39-3.88` | `51 / 60` on full 60-task panel | `0 KiB` |

Note: `kimi-strata-direct` Speed uses steered `<think>` routing (`route_prior` + trimmed Matryoshka cold stripes) and requires a 60-task quality score alongside Regular (`51 / 60`) before production sign-off.

## A context of 131,072 (`2026-12-12`)

Three loads of the same six-prompt panel with a 512-token cap, the served 616 pack, one slot, the stage trace on, host reserve 19 GiB and a floor of 512 MiB free on every card. The first is the 8,192 control (arm U of the wait capture below). Reserves and slots are by server rank 0 to 3.

| | 8,192 | 131,072, reserves raised | 131,072, three reserves at measured use |
|---|---:|---:|---:|
| Card reserves, MiB | 2,152 / 2,700 / 3,144 / 6,200 | 3,016 / 3,564 / 4,008 / 7,064 | 3,016 / 1,744 / 2,928 / 5,380 |
| Static slots | 1,351 / 1,346 / 1,341 / 697 = 4,735 | 1,096 / 1,071 / 1,057 / 390 = 3,614 | 1,096 / 1,295 / 1,190 / 598 = 4,179 |
| Registered in host memory, GiB | 412.63 | 421.52 | 417.04 |
| Lowest `MemAvailable`, GiB | 58.7 (arm T, same registration) | 47.45 | 52.81 |
| Lowest free by card during the prompts, MiB | 1,082 / 1,596 / 850 / 1,454 | 1,962 / 2,460 / 1,720 / 2,324 | 1,952 / 628 / 630 / 624 |
| Outputs | 2,699 | 2,496 | 2,682 |
| Decoder tokens per second | 23.22 | 21.92 | 23.03 |
| Draft acceptance | 0.633 | 0.616 | 0.645 |

What the three loads say:

- **The context fits.** At 131,072 the attention and indexer caches take 4,224 MiB over the four cards (264 at 8,192) and the compute buffers 3,188 MiB (1,508). That is 5,640 MiB more, 695 expert slots. The experts that lose their slot go to host memory, which holds them: 47 to 53 GiB stayed available against the 19 GiB rule.
- **The launcher's context allowance is not needed.** `launch.sh` adds `(context - 32768) x 9 / 1024` MiB to every card's reserve, 864 MiB at 131,072. The caches and buffers are already allocated when the arena is sized, so the allowance only left memory idle: the second column kept 1.7 to 2.5 GiB free on every card. The reserve a card needs, read as its reserve less what stayed free above 640 MiB, is the same at both contexts within 16 MiB: about 1,710 / 1,745 / 2,935 / 5,390 MiB by rank.
- **`launch.sh` has two versioned reserve policies for four ranks, chosen with `K31_STRATA_RESERVE_POLICY`.** Policy 1, the default, is the original: 6,100 / 2,800 / 3,500 / 6,800 MiB plus the context allowance, unchanged so that an earlier load reproduces exactly. Policy 2 is opt-in and follows the reading above: 2,120 / 2,160 / 3,350 / 5,800 MiB by rank with no context allowance, the measured need plus room for 1,024 MiB free, twice the 512 MiB floor, because no prompt near the context has been measured. The launcher refuses policy 2 outside the conditions it was measured in. It needs the engine's uniform 512 MiB floor, which the engine applies only when the caller has set `K31_STRATA_FABLE_K1=1` together with `K31_GPU_HEADLESS=1` and the teardown marker. Without Fable mode the engine asks 2,600 MiB of rank 0 before registration and 1,800 MiB after, more than policy 2 leaves there, and the launcher never sets that mode itself. It also needs the draft model on its default rank 3 and a context of at most 139,264 cells. Outside those two the caller gives all four reserves, which should come from a memory check in that configuration with both models loaded, or uses policy 1: a 196,608 run needs its own simultaneous check, whatever the allowance. A `K31_STRATA_RESERVE_GPU<n>_MB` given by the caller wins under either policy, so the measured profile below is unchanged. Each must be a whole number of MiB from 512 to 24,576 or the launcher stops. The engine holds back at least 1,024 MiB of a card from the arena whatever smaller reserve it is given, so the `[GPU Reserves]` line prints the effective arena reserve beside the value given. That is a different quantity from the 512 MiB that must stay free on a card. The line also carries the policy, the context, the draft rank and the Fable setting. Three ranks have policy 1 only. `live-arm.sh` starts the launcher in a transient unit, which does not inherit the calling shell, so it passes the policy selector and the four reserves by name and nothing else. The arena reserve is not the engine's free-memory floor: the engine checks its own floor and its registration reserve (800 MiB more until the host store is registered) before and after registration, and `k31_strata_fable.hpp` names the two parts separately beside the original function. Policy 2 has not been run through `launch.sh` on the reference machine: `tests/test_launch_reserves.py` checks the arithmetic, the refusals and what reaches the launcher through `live-arm.sh`, and the first load with it should read the lows by card against the floor.
- **With the reserves at measured use, the rate at 131,072 is within 1% of the rate at 8,192.** The second column lost 1.30 tokens per second to 1,121 fewer slots, seen as more time in the hot and cold expert stages while the dense part and routing did not move. The third column gave 565 slots back on ranks 1 to 3 and measured 23.03. Rank 0 was left as it was in that load and has about 160 more slots to give.

Limits:

- **No prompt came near the context.** The longest prompt of the panel has 334 tokens. These loads show that the context can be allocated, what it costs in memory, and the rate while it is nearly empty. A prompt that fills it has not run, and the memory a card needs for a moment during such a prompt is not in the lows above. With the third column's reserves the cards have about 115 MiB above their floor.
- 131,072 here is the cell count of the slot. A request with 131,072 tokens of input and room for its answer needs a larger slot (`review/lab-serve-kimi-context` counts 139,264 cells), which is 264 MiB more cache.
- One load per column. The output tokens differ between all three (issue 9), and a different arena changes placement and so the routed work. This is a memory and rate measurement, not a quality result.
- In the second column one prompt ended at 320 tokens with `finish_reason` `invalid_format`: the model opened a tool section in a request that declared no tools, and the server's format parser rejected the answer. The same rejection occurred on one prompt of the 11 December live run and of arm T at 8,192. It does not come from the context size, and it is a failed answer in each of those runs.

The loads were launched by the reference machine's own copy of the runner. The same settings through the scripts here, not run in this exact form:

```bash
K31_STRATA_RESERVE_GPU0_MB=3016 K31_STRATA_RESERVE_GPU1_MB=1744 \
K31_STRATA_RESERVE_GPU2_MB=2928 K31_STRATA_RESERVE_GPU3_MB=5380 \
    kimi-strata-direct/scripts/live-arm.sh <out> --context 131072 --tokens 512   # with the usual arguments
```

A load states the limits it ran under in one engine line, `[K31-Strata DIRECT FLOORS]`: the host memory floor handed to the cold store, the payload cap (0 when none applies), whether the load is headless, and the free-memory floor of rank 0 and of the other cards. `run.py` copies it into its receipt as `engine_floors`.

## Directory Layout

- `csrc/k31_strata_backend.{cu,h}`: Core 4-GPU `sm_86` MoE dispatch plugin, mixed static/dynamic Matryoshka VRAM arena, and in-graph PCIe cold-slice DMA.
- `csrc/chimera_v13_cold_store.hpp`: Resident-aware `2 MiB` THP anonymous cold-expert allocator and 276-region `cudaHostRegister` manager (`417.5 GiB` compact payload, `>= 19 GiB` free host RAM guard; see the host memory rule in `docs/measurement.md`).
- `csrc/k31_prefill_3tier_csr.cuh`, `csrc/k31_mixed_arena.h`, `csrc/k31_host_budget.h`, `csrc/speedfirst_state_vault.hpp`, `csrc/iq2_xxs_tables.cuh`: Supporting arena, prefill CSR, and `IQ2_XXS` codebook headers.
- `draft/`: Online speculative draft-depth governor (`speculative.cpp`, `phase-estimates.hpp`) and 64-gram prompt-suffix lookup (`k31_strata_prompt_lookup.hpp`).
- `patches/`: Clean git diffs against the `Strata 1ed3763` plugin (`strata-direct-store.patch`) and `llama.cpp` `common/speculative.cpp` (`order08-adaptive-draft.patch`).
- `scripts/`: Reproducible hidden-GPU builder (`build.sh`, `0` register spills across all 10 `sm_86` kernels) and guarded 4-GPU lease runners (`live-arm.sh`, `run.py`), and `compare-placement.py`, which compares the routing, placement and expert output bits of two runs from their demand traces and can refuse incomplete evidence, and `stage-trace.py`, which reads the stage lines of a run (below).
- `scripts/launch.sh` needs no fixed directory. `SCRIPT_DIR` is `K31_SCRIPT_DIR`, else the directory above `scripts/`, so a checkout starts it directly. `scripts/k31_cpu_affinity.py` gives its `K31_WORK_CPU_LIST`. `K31_STRATA_LIB` defaults to `scripts/libk31_strata_direct.so` from `build.sh`. When `K31_STRATA_DIRECT_COLD_INDEX` is unset, `scripts/generate_source_index.py` rewrites `scripts/source-index.tsv` from the 47 shard headers of `MODEL_DIR` at each launch. Both defaults stay beside `launch.sh` when `K31_SCRIPT_DIR` names a deploy directory. `scripts/env-blackwell-pro6000-k14.sh` is the stage-K14 profile for the RTX PRO 6000 at rank 3 (`set -a; . it; set +a`, then `launch.sh`). `scripts/env-blackwell-pro6000-k14-ub4096.sh` is the same profile at `-ub 4096` (opt-in `K31_ALLOW_LARGE_UBATCH=1`) with checkpoints spaced to 8192 tokens; `review/kimi-launch-sm120` has its budget.
- `tests/`: CPU/ASan placement, resident-store, draft-governor and exact-sum unit fixtures (`tests/run-host.sh` runs the ones that need no files), plus `exact-sum-cuda.cu`, a one-minute device check that needs no model.
- `REPRODUCIBLE.md`: Five default-off switches that pin the startup copy calibration, stop the CPU share from following measured times, keep experts off the CPU teams, sum expert outputs in fixed point and add an output digest to the trace, with the box tests still to run.
- `PORT.md`: Host memory admission math and per-rank VRAM reserve tables.

## Where the time of a decode pass goes

With `K31_STRATA_FABLE_STAGE_TRACE=1` the backend writes one `[STRATA-FABLE-TARGET]` line per decode pass: its rows, the span of the 92 routed layers, and that span split into routing and planning, hot experts, cold experts and everything else. `scripts/stage-trace.py` turns a log of those lines into two tables.

```bash
python3 kimi-strata-direct/scripts/stage-trace.py server.log --skip 8 --outputs-per-pass 1=1 3=1.9 7=3.3
```

The first table gives the median of each stage per row count, with its share of the span. The second fits `time = per_pass + per_row x rows` over all passes, for the span and for each stage. `per_pass` is what a pass pays however few rows it carries, so it is the part of the fixed time per output that lies inside the routed layers, and the stage with the largest `per_pass` is where to look first. `--outputs-per-pass` takes the mean committed tokens of a pass at each row count and adds milliseconds per output; the values above are placeholders.

Reading it:

- The span stops at the last routed layer. The output head, sampling, the drafter and the server loop are outside it, so the fixed time per output in the clock model is larger than `per_pass`.
- `dense_shared_io` is a remainder: the span less the three routed stages. It holds attention, the shared expert, the dense layers and waiting between layers. The reader says so when the remainder was clamped at zero.
- `cold_compute` holds the wait for cold copies as well as arithmetic. `copy_overlapped` runs under the other stages and is not added to them.
- The fit needs at least two row counts. One ordinary run is enough when its passes carry different numbers of rows; separate runs capped at 1, 3 and 7 rows give the fit more leverage.
- The trace turns on timing events on every card, so compare runs that all have it on.

### What the host thread waits for

`K31_STRATA_WAIT_TRACE=1` turns the stage trace on and adds a second line per pass, `[STRATA-WAITS]`. It splits the same span along the host thread, which is the thread that walks the graph, routes on the CPU and collects the four cards. The reader prints it as a second section.

| Field | What it is |
|---|---|
| `host_outside` | The host's time between two routed layers: the graph walk that issues the dense kernels, and the crossings from one card to the next. The cards can run during it. |
| `in_ready` | Issuing the kernel and copies that bring a layer's input and routing scores to the host, then the spin until they are there. |
| `out_consumed` | The spin until the previous layer's output has been copied back to the cards. |
| `route`, `pin_copy`, `enqueue` | Routing and the plan on the CPU, host copies into pinned staging, and issuing every card's copies and kernels. |
| `cpu_join`, `gpu_join`, `fold` | The wait for the CPU teams, the spin for each card in rank order until it has finished, and the rest of the join: adding each card's output on the host as soon as it has finished. The host waits for a card, folds it, then waits for the next, so the last two alternate. |

These nine add up to the span, and `dense_shared_io = host_outside + in_ready + out_consumed`. The reader says so when a log does not keep that sum.

Three more readings say who sets the pace:

- `dense_tail` is the part of the `in_ready` spin that the card spent on dense work it had been given before the layer, after the host had issued everything and could only wait. `in_copy_gpu` is the card's own time for the input's kernel and copies, from its timers, and the tail is the spin less that. `dense_tail_layers` counts the layers with a tail above 0.010 ms. When that is most of the 92 layers, the card sets the pace of the dense part, and the gain is in the kernels. When it is few, the card had run dry before the host came back, the host's graph walk sets the pace, and the gain is in issuing fewer, larger kernels.
- `held_ms` and `last_layers`, by card, are the time a layer waited for that one card after every other card had finished, and in how many layers. `last_cold_layers` says in how many of those layers the late card had a cold copy. This is the reading for "one card holds up the other three".
- `idle_card_ms` is the card time spent finished while another card of the same layer still ran. A plan that balanced the cards perfectly would bring it to zero.
- `cross_ms` and `cross_layers` are the part of `host_outside` spent in the gaps before a routed layer whose input is on another card than the layer before, and how many such layers a pass has. A gap runs from the end of one routed layer to the entry of the next, so it holds the dense kernels issued in between as well as the move to the next card. The reader prints the time per crossing beside the time per other gap.
- `join_blocked` counts the cards that had not finished when their turn came in rank order, out of `card_layers` cards with work.
- A card's finish, for the three readings above, is the host's clock when it issued the card's first event plus the card's own time from that event to its last. `seen_late_ms` checks that: over the cards the host waited for, it is when the host saw the card finished, less that finish. It should be small against `held_ms` and `idle_card_ms`; when it is not, the two clocks disagree and the per-card readings are not to be used.

Limits of the wait trace:

- It does not change how the host collects the cards: with and without it the host waits for them in rank order and folds each as soon as it has finished. In that loop it adds clock readings on the host and no call to the driver. Before each routed layer it adds one event on the owner card and one reading of that card's timer, and the input's event keeps time. So the timings can change a little: the box test below runs one arm without it for that.
- A dense tail says that the card had work left at that moment. It does not say that the card was busy all the time before it, so it is no substitute for the busy fraction from Nsight Systems. It tells which of the two cases a profile should expect.
- The card timers behind `in_copy_gpu` are the same CUDA event timers the stage trace uses. NVIDIA documents them as approximate on a stream.
- In the prefill path (more than 8 rows) neither trace prints.

### What the box measured (12 December 2026)

Two runs of the six-prompt panel from one build of `2c8caca`, 512-token cap, 8,192 context, both models loaded, host reserve 19 GiB, 512 MiB kept free on every card. Arm T had the wait trace on: 2,679 tokens at 20.90 tokens per second. Arm U had the stage trace alone: 2,699 tokens at 23.22. Every one of arm T's 753 passes printed both lines, and `dense_shared_io = host_outside + in_ready + out_consumed` held on all 753 within 0.001 ms.

Medians per pass in arm T, in milliseconds, by rows in the pass:

| Rows in the pass (passes) | 1 (1) | 3 (293) | 5 (194) | 7 (265) |
|---|---:|---:|---:|---:|
| Span | 109.8 | 118.9 | 152.0 | 176.9 |
| `dense_shared_io` | 74.8 | 57.3 | 63.8 | 65.9 |
| of it `in_ready` | 28.8 | 54.3 | 59.3 | 62.0 |
| of it `host_outside` | 46.0 | 2.7 | 4.2 | 3.4 |
| `dense_tail` | 26.4 | 51.3 | 56.6 | 59.3 |
| `hot_moe` | 30.3 | 45.4 | 58.0 | 70.9 |
| `cold_compute` | 3.3 | 11.2 | 20.2 | 28.8 |
| `gpu_join` | 21.9 | 32.3 | 37.8 | 45.9 |
| `cpu_join` | 0.9 | 8.8 | 21.6 | 30.2 |

The fit over arm T's passes is a span of 83.0 ms a pass plus 14.8 ms a row, and for `dense_shared_io` 54.6 ms a pass plus 2.1 ms a row. The one-row column is a single pass.

What it says:

- The dense part is the card's own work. `dense_tail` is nonzero on 92 of 92 layers at every width and is more than nine tenths of `in_ready`: when the host comes to fetch a layer's input, the card that owns the layer is still on the dense work it was given, about 0.6 ms a layer. The host does nothing but wait, and so do the other three cards.
- It is not the host's graph walk (`host_outside` is 3 to 4 ms a pass), not the move from card to card (3.0 crossings a pass at 0.3 to 0.7 ms each), and not late polling (`seen_late_ms` 0.7 to 0.8 ms a pass).
- No single card holds up the others in the expert join: the card that finishes last holds the rest for 1.2 to 3.7 ms a pass, rank 2 most often (38 to 41 of 92 layers). The cards that are not last are idle 36 to 38 ms a pass in all, which is the imbalance of the expert plan.
- The part that grows with the width is expert work. At seven rows the host waits 45.9 ms for the cards' experts and 30.2 ms for the CPU experts.

Limits of this capture:

- **Arm T is a diagnostic run, not a speed.** Its rate is 10% under arm U's, and the bar set for the wait trace before the run was a rate within 2% of the control. The two arms also did different work: their tokens part within the first sixteen positions of every prompt (issue 9), their call counts differ, and five calls of arm U's second request ran with an effective draft prior of zero. So the 10% is not the tracer's cost. At equal width arm T's median span is 4.3, 9.8 and 13.2 ms above arm U's at 3, 5 and 7 rows (3.7 to 8.0%), nearly all of it in `cold_compute`, with `dense_shared_io` and routing unchanged. Read the times above as upper figures, and leave the wait trace off for any run whose rate is reported.
- One run of each arm, one prompt panel, one context size.
- The raw logs stay on the machine. Only these aggregates are recorded here.

To repeat it, from one build and with both models loaded:

```bash
K31_STRATA_FABLE_STAGE_TRACE=1 python3 kimi-strata-direct/scripts/run.py   # the usual arguments
K31_STRATA_WAIT_TRACE=1 python3 kimi-strata-direct/scripts/run.py          # the same arguments
python3 kimi-strata-direct/scripts/stage-trace.py server.log --skip 8      # on the second run's log
```

The reader is also checked on synthetic lines (`tests/test_stage_trace.py`), and the two lines' arithmetic on the host (`tests/fable-k1-fixture.cpp`).
