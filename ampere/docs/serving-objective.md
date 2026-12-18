# Choosing a local Kimi or Ergo build

**Decision for new work, 14 December 2026.** Aim for the most capable assistant on the installed four-card workstation at a sustained **14–25 committed decode tokens/s** for one interactive user. A faster build gets no extra credit for going past the range. Prefer better completed work at 17–18 to a weaker result at 23–25. A rate above 25 is useful too if quality holds.

Each challenger must earn three separate paired wins in local use. The incumbents are DeepSeek V4.1 Flash 1017, GLM 5.3 Flash and Qwen 3.8 Flash Next Q8 with the original BF16 lookup and DFlash2. Register the exact installed profiles. An average across the three cannot establish all three wins. Keep failures, interruptions, incompletes and outstanding human judgments visible. Hosted runs have a separate purpose. Archived Q5 comparisons remain historical.

## Which rules govern which decision?

| Decision | Evidence needed | Consequence |
|---|---|---|
| Is an idea worth investigating? | Account for host and per-card peak memory, selected bytes, actual misses, slowest rank, yield, fidelity, tool errors and uncertainty. | A poor forecast can stop the exact schedule tested. Reopen it when a measured mechanism changes. |
| Does a change preserve its claimed target? | Use the correct weight and router controls, identical inputs, reference arithmetic, natural and forced routes, rejection, rollback and real client continuity. | Stop the affected path when an invariant fails. Speed cannot pay for incorrect implementation. |
| Did a registered experiment pass? | Run the original code and checks in order with the original thresholds, workload, clock, rollback and review. | The original result stands. Only a prospective experiment can ask a different question. |
| Is it useful enough to select? | Sustained service, 131,072 retained original input tokens plus actual tool history, reasoning and reply, six separate practical comparisons across both challengers and all applicable qualification evidence. | A short run or a proxy does not establish a product win. Report contradictions between practical evidence and a frozen rule before proposing a replacement. |

### Keep the clocks distinct

For new measurements sum the **committed output delivered after the seed**, including reasoning the native client consumes across requests. Divide by summed native decode seconds for decode rate and separately by summed loaded-service request wall seconds for request rate. State coverage, first-token time, boot, prompt length and cold versus warm state. Report whole-task time, calls and retries. Keep processing time for rejected rows, replay and hidden work. Do not count a tentative prefix twice. Distinguish the number of executed rows, sampled outputs, accepted proposals and actual deliveries. A prompt-derived seed and suppressed output cannot improve the numerator. Preserve historical reports with their original definitions.

At 14, 20 and 25 committed tokens/s the entire system has about **71.43, 50 and 40 ms** respectively per committed token. These are budgets for the full path. Compare counterfactuals at fixed work for attribution, then compare native adaptive scheduling and generated trajectories for product decisions. A faster component may change speculation, memory pressure or throughput elsewhere.

### Separate physical requirements from experiment choices

* Keep the [workstation requirements](measurement.md#host-memory-rule), including all four independent 512 MiB free floors, host availability, zero swap, exclusive leases, health monitoring, safe rollback and checked teardown. A run can have a stricter bound. The ASPEED device drives the display. Older display allowances describe old calculations only.
* For unchanged incumbent references use the installed kernels. Record any existing spill findings without modifying the reference engine. For Kimi and Ergo engineering keep static byte accounting and the registered compiler checks, including zero spills. Record stack, spill loads, spill stores and register counts separately. Check offline correctness and applicable sanitizers, then pass a short speed and quality canary before full or long work. Confirm actual cleanup below 500 MiB used per card.
* Distinguish a cache reserve already charged to the allocator from a new live allocation. Measure before subtracting the same context-dependent cost again. Price every rank and the draft simultaneously. A logical slot length does not prove retained input after a real tool turn.
* A steady-state swap event and a file read are separate measurements. A zero-read experiment still fails on a positive read. Report the attribution and impact separately without changing its verdict.
* The 616-expert Kimi pack, a particular draft schedule, a 16K Ergo fixture and any single quantization format are controls for defined comparisons. Additional research can preserve all 896 identities, use different encoded widths or move experts without changing selection. State the intervention. Never hide new arithmetic behind a placement change.
* Keep original KL and agreement gates. Treat fidelity to the released model, implementation correctness and blind task outcomes separately. A reference discrepancy must be resolved before causal claims. Calibration inputs, development comparisons, untouched confirmation and blind tasks have distinct roles.

## Interpreting older screens

A case stopped at a historical 20 tok/s threshold stays stopped. It can justify a new quality experiment within today's range. Existing limits on context, bytes, precision, slots and duration continue to govern the specific experiments that registered them. A new target requires a named profile and fresh evidence. Never carry an earlier pass across a change of model, runtime, tokenizer, precision or scoring method.

[Historical weights decision](quality-decision.md) · [Measurement record](measurement.md) · [Context calculations](context-and-weights.md) · [Review fixtures](../review/README.md)
