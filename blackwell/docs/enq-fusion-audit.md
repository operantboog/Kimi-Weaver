# Stage K14 decode audit

**Keep both proposed fusions off.** Across 585 existing 920-call windows
through call 4,000,000 with reported mean misses of 4.0–5.0, median
`in_wait` was 597.0 µs per layer (48.2% median share) and `enq` was
153.2 µs. These are host intervals. No new device runs.

| Decision | Action | Evidence |
|---|---|---|
| Enable now | Neither switch | Zero spills alone cannot establish speed or parity. |
| `K31_LATENT_ROUTER_FUSED` | Keep 0 | At width 5, pre + post cost 215.524 µs versus 96.108 µs automatic. The router still emits 616 logits. |
| `K31_DSA_QKV_FUSED` | Keep 0 | At width 5, 417.280 µs versus 162.412 µs automatic. Five projections become one cooperative kernel plus four deferred D2D copies. |
| 1. Reduce input wait | Test shared FFN fallback on SM86 first | Before the custom MoE op, the active shared kernel cost 218.752 µs versus 106.484 µs automatic at width 5. Keep SiTU enabled. |
| 2. Reduce enqueue work | Stage `kimi-enq-fusion.patch` separately | Skip 4 or 3 unused event records in the examples below. No waits or launches removed. |

Times in the table are historical single-card SM86 paired graph medians,
eight batches of four replays. The original fused headers match the deployed
headers byte for byte. All three also lost at widths 1, 3 and 7. At width 5 the
fused outputs differed from automatic dispatch. These are isolated group
costs. Actual match rates, overlap and SM120a performance remain unknown.

## Installed images and graph safety

Audit base `eb802fd`. Replaying the deployed compile command
with CUDA 13.5.37 and `-Xptxas -v` reproduced both installed cubins exactly.
Library SHA-256 starts with `acb2b03a1ec8216e`. All 48 entries had zero
spill stores and loads. `cuobjdump` confirmed zero stack and local bytes.

| Image | Cubin SHA-256 prefix | Latent registers, 16 entries | DSA registers, 8 entries |
|---|---|---:|---:|
| SM86 | `52dbeea3343499fa` | 42–128 | 48–128 |
| SM120a | `5394db2f0f76f7d1` | 40–48 | 40–56 |

The deployed evaluator admits both architectures. The base DSA stitch
admits SM86 only. Both require cooperative launch support and a matching
graph. Real GGML host fixtures passed widths 1–8 under native, ASan/UBSan
and TSan. Separate shape checks rejected 9, 2048 and 4096 for both latent
directions and DSA. A small final prefill chunk can still match. Neither
uses context length. Peak requested scratch is 64,512 B latent pre,
32,256 B post and 526,336 B DSA, independent of KV length. The recorded
163840 context and 2048 microbatch used both switches off. Device fit,
capture and parity at either microbatch remain unverified.

In `ggml_cuda_graph_evaluate_and_capture`, only the six-projection KDA
stitch among these switches vetoes replay. Leave it off. Latent consumes
adjacent routed projections or RMS, scale and up. It leaves shared FFN,
SiTU, residual mix, KDA tail and replay eligible. DSA runs after replay
but before the other matchers. Between indexer key and attention gate,
its pending plan dispatches intervening nodes individually. `build_dsa_layer` excludes
those five patterns in this span. Interleaving could suppress later matches.
Check per-fusion hits and replay separately.

## Calls per layer

Static count from `forward_chunk`, between `t_copy` and `t_enq`. Assume
four active hot ranks, one hot batch each, unified staging, warm aligned
mapped spans, one `sm_uint4` gather per cold wave, profiling on and tracing
off. The 0.08 CPU share above two misses rounds to zero at M=4 or 5.
Let V count successful single-chunk hot v3 ranks (0–4). Other ranks use
the three-kernel fallback. These are modeled balanced placements.

| Enqueue work | M=4 (1,1,1,1) | M=5 (2,1,1,1) |
|---|---:|---:|
| Get/set device | 9 | 9 |
| Clear, metadata H2D, result D2H, v3 status D2H | 12 + V | 12 + V |
| Record events including 8 transfer timestamps | 24 | 25 |
| Stream waits | 8 | 10 |
| Last-error checks | 4 + 3V | 5 + 3V |
| **Non-launch calls before adaptive work** | **57 + 4V** | **61 + 4V** |
| **Launches, hot + cold + gather** | **12 + 12 + 4 = 28** | **12 + 15 + 5 = 32** |

Each compute batch runs gate/up/SiTU, Q8 and down. A rank with two or
more misses runs two cold waves. Each extra 16-expert v3 chunk adds three
launches and three checks. Seam copies and placement change the totals.
Metadata already uses one packed H2D per rank.

That gives **85–101 or 93–109 submissions and checks** before prefetch.
Adaptive prefetch is live inside `enq`. Add one query per pending rank,
one sync per capacity stall, and, if issuing, two device save/restore calls,
one set per expert, one H2D per submitted span and three event operations
per issuing rank. M alone cannot determine this count.

Outside `enq`, warm single-owner `forward_cuda_tp` adds 25 non-launch calls
at minimum (including six successful event queries) and one Q8 launch.
Each unsuccessful poll adds a call. `in_wait` covers queued dense work,
Q8, two D2H copies (30,688 B at width 5) and prior output consumption.
Use `K31_STRATA_WAIT_TRACE` to separate these before attributing savings.
Moving top-k to the device would also require matching the host sigmoid,
bias, natural and residency-adjusted rankings, tie order and normalization.

## Staging and rollback

The patch targets the backend source directory. Only literal
`K31_STRATA_PRUNE_DECODE_EVENTS=1` at startup opts in. One miss stays on
the DMA stream, so wave zero has no waiter. Hot-only ranks have no
cross-stream metadata reader. Prompt and two-wave paths are unchanged.
Apply/reverse checks passed on base and staged copies. Both compiled
with 214 zero-spill entries each. Extracted guards passed 1,584 host
cases per copy under ASan/UBSan and TSan. All 214 staged kernel text sections
matched the installed backend. Two unrelated base checks remain red,
a stale input-wait digest and a 16,384 versus 4,096 cache-slot mismatch.

Test one change at a time with matched widths, routing, output quality
and end-to-end timing. The shared flag is global, so isolating SM86 on a
mixed host needs a device guard. Keep defaults pending a short canary.
Restore the original build and settings on failure.
