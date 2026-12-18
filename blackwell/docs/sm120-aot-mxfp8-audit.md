# Prefix saves, SM120 prefill and decode capture

**Offline finding.** Remove the synchronous target encoder from grid saves first.
The staged encoder alone reproduces a multi-second pause on synthetic data.
The dense decode path already supports CUDA graph replay between routed ops.
Neither a live speedup nor a replay rate has been measured here.

## A. Where the pause occurs

Stage-k14 uses the stage-k13 server build. Its startup record shows a 2,048-token
grid, 5,120 MiB checkpoint budget, restore verification enabled and the KDA
codec enabled at rank 0 with **one thread**. The first two saves took about
2.425 and 2.265 s for 501.68 and 502.34 MiB. Across all 118 saves the median
was 2.115 s and the 10th to 90th percentiles were 2.095 to 2.187 s. Median
stored size was 500.26 MiB. These intervals run from the preceding cached-token
message to the save message matched by slot, task and token count. They include
intervening server work. Dividing stored bytes by this interval understates
transfer throughput.

1. In `server-context.cpp`, `create_checkpoint` budgets raw partial target and
   draft sizes before eviction. The size writer counts tensor bytes. It copies
   no tensors. The checkpoint goes into RAM. Slot-file persistence is separate.
2. In `common.cpp`, `update_tgt` resizes a no-init vector. In
   `llama-context.cpp`, `llama_state_seq_get_data_ext` synchronizes the context
   and the host writer batches tensor reads via `ggml_backend_tensor_get_n`.
   Both the CUDA batch copy and fallback finish before return. A new checkpoint
   must own a consistent snapshot before the next prefill mutates the state.
3. `k31_kdaw::encode` divides the target into 64 KiB frames.
   `k31_state::detail::predict` still codes the residual against zero **before**
   checking the rank limit. Rank zero skips the pivot sweep. Residual coding,
   frame allocations, copies, CRCs and final assembly still run synchronously.
   Even a losing compression attempt processes every frame. The printed size
   includes the stored target, draft and speculative state.
4. `g_k31pc.verify` reads back and compares on **restore only**. Disabling it
   saves no time here.

### Offline isolation

The stage reported 624.23 MiB of recurrent buffers. As a size proxy, use
624 MiB of synthetic FP32 words, seed 42, unsigned 32-bit recurrence
`u = 1664525*u + 1013904223`, each updated word interpreted as signed and
multiplied by 2^-36. Three trials used the staged C++17 wire header at O3,
rank zero, automatic CPU dispatch and four allowed CPUs. Each trial copied
to fresh uninitialized storage, then encoded the same bytes with one and four
threads. Timers excluded generation and destruction of the returned container.

| CPU operation | Median seconds | Range in seconds |
| --- | ---: | ---: |
| Allocate and copy | 0.0685 | 0.0662–0.0735 |
| Encode, one thread | 2.5997 | 2.4731–2.8657 |
| Encode, four threads | 1.4987 | 1.1748–1.6089 |

Both encodes produced 538,469,723 bytes. The codec is the strongest explanation
for the pause. This test isolates CPU work and cannot partition live D2H,
synchronization or allocation costs. `K31_KDA_STATE_CODEC_THREADS` already
accepts 1 through 64. Four threads still leave a substantial stall.

A second test exercised the patched `create_checkpoint` body and the staged
target writer with the same synthetic input, the no-init allocator, a host
memcpy stand-in for the tensor read and no draft. In three calls per arm,
the median fell from **2.915 s to 64.2 ms**. All six stored targets recovered
byte for byte. The fast path retained 654,311,424 bytes. These are CPU
measurements. Neither device synchronization nor PCIe is simulated.

### Activation and rollback

Apply `kimi-fast-ckpt.patch` to an isolated server tree after the prefix and
codec patches. Check with `git apply --check "$PATCH"` before `git apply "$PATCH"`.
Rebuild that candidate separately. Keep the prefix fix, codec and verification
enabled. Set `K31_PREFIX_CKPT_ASYNC=1` before startup. Only the exact value
`1` selects the fast path. **The switch bypasses compression for grid saves.**
There is no asynchronous device read or background worker. The server writes
directly into the owned raw target buffer using the preflight byte count,
checks the write, then saves draft and speculative state as before. The
existing raw fallback and packed reader support mixed restores. Keep the
codec enabled to read old packed slots. Raw pages lack the codec's frame
checksums. Retain the restore check.

Expect to save the encoder time, plausibly around two seconds per save.
For example, 624 MiB at an assumed aggregate 10 GiB/s takes 61 ms before
other overhead. The remaining pause is unmeasured. At 624 MiB per raw save
a 5,120 MiB budget fits eight instead of ten at 502 MiB, before other state.
Watch the actual eviction count, hit distance and re-prefill cost.

On an authorized short canary, pair identical grid crossings with the switch
unset and set. Compare full save intervals, the diagnostic raw target timer,
stored bytes, evictions, restore hits and exact continuation. Stop on mismatch,
budget failure or regression. Roll back by restarting with the switch unset.
Reverse the source patch with `git apply -R "$PATCH"` in the isolated tree.

## B. Isolated prefill probe

Use CUDA 13.5 and the tests directory as the working directory. Build offline
with a single architecture-specific cubin target. Inspect every ptxas record.

```sh
export CUDA_VISIBLE_DEVICES=""
taskset -c 48-51 nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a \
  -Xptxas=-v,-warn-spills bench_sm120_mxfp8_prefill.cu -lcublasLt -o probe
taskset -c 48-51 g++ -x c++ -std=c++17 -I"$(dirname "$(command -v nvcc)")/../include" \
  -DHOST_CHECK bench_sm120_mxfp8_prefill.cu -o host-check
taskset -c 48-51 ./host-check
```

The two weight expanders and activation packer compiled with 17, 18 and 16
registers respectively, zero stack and zero spill loads or stores. This
covers the probe kernels only. A CPU cross-check against the staged ggml
dequantizer matched all 14,680,064 synthetic weights exactly. All 458,752
weight scale exponents agreed with a log2 reference. Maximum explicit device storage is 143,116,416
bytes including tables and 32 MiB workspace. Host input and result vectors
peak at 49,922,048 bytes. Allow separately for library and context overhead.

**Future hardware step only.** After offline gates, lease, idle isolation and
verification of PCI ordering, confirm the fourth GPU is SM120. Preserve the
512 MiB free floor on every card, host reserve and zero SSD swap. Run once
with a five-second wall limit. A timeout is inconclusive. Stop on any error,
release the lease after cleanup and verify all four cards below 500 MiB used.

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 taskset -c 48-51 timeout 5s ./probe
```

Only logical device zero is used after masking. The executable requires that
mask, ordering, one visible device and capability 12.0. It rejects a missing
cuBLASLt algorithm. Both arms use identical synthetic 66-byte IQ2_XXS blocks,
FP16 activations, TN GEMM, FP32 compute and FP16 output. MXFP8 packs E4M3
weights and activations with a separate UE8M0 scale per 32 K elements using
the cuBLASLt 128-by-4 tiled scale layout. The kernel rounds weights to the
control precision in registers. No FP16 weight matrix is read by the MX arm.

For M = 256, 512 and 2048, K = 7168 and N = 2048, compare mean CUDA event
times over 20 alternating pairs after two warmups per arm. Preparation includes
weight expansion every time and activation packing for MXFP8. Transfers from
host, setup, algorithm selection and validation are outside timing. Inspect
**total** speedup alongside GEMM time and full-output relative L2 error.
The probe also checks finite outputs and 16 CPU dot products per arm per
shape against their respective precision, with absolute tolerance
`0.002 * (1 + abs(reference))`. A GEMM win that disappears after preparation
does not justify per-call conversion. The requested shapes are synthetic.
The staged routed implementation uses width 3584 and intermediate size 3072.
This probe measures neither grouped routing nor model quality.

## C. Decode CUDA graph boundary

The stage-k14 build has `GGML_CUDA_GRAPHS=ON`, runtime `USE_GRAPHS=1` and
a registered native `GGML_OP_MAP_CUSTOM3` hook. The linked CUDA backend
exports `ggml_cuda_k31_graph_captures` and `ggml_cuda_k31_graph_replays`.
The saved log reports ggml graph reuse, which cannot establish CUDA replay
counts. No per-decode CUDA counter deltas were recorded.

* In `ggml-cuda.cu`, `ggml_backend_cuda_graph_compute` checks compatibility
  and waits for stable properties on a repeat call. A four-entry shape ring
  can retain different widths. Changes can reset warmup. A synchronizing
  `MUL_MAT_ID` fallback, pool debugging or the presence of
  `GGML_CUDA_DISABLE_GRAPHS` can prevent capture.
* `ggml_cuda_graph_evaluate_and_capture` ends the current chunk at a recognized
  Strata op, dispatches it eagerly, records its node index and resumes capture.
  Replay walks this schedule, alternating `cudaGraphLaunch` with fresh
  custom-op calls. This is capture of the eligible dense regions.
* In `k31_strata_backend.cu`, the short decode path quantizes input to Q8,
  copies logits and Q8 data to pinned host buffers, records `ev_in_ready`,
  polls that event and checks `ev_out_consumed` for participating ranks.
  `in_wait` spans submission, outstanding dense work, readback and output
  buffer reuse waits. It cannot all be recovered as launch overhead.
  The host then routes experts and schedules work across four GPUs based
  on current inputs and residency. Replaying captured launches would skip
  those host decisions. Polling a captured event also needs actual execution.

First measure capture and replay counter deltas during isolated fixed-width
decode, correlate CUDA launches with the target splits, and use
`K31_STRATA_WAIT_TRACE=1` to separate input readiness from output reuse.
Counters cover the process, including other graphs. A fixed shape alone
cannot remove the host dependency. Extending a dense chunk through input
packing and readback would require stable buffer addresses and event ordering
with polling outside capture. A full layer would additionally require
replay-safe routing, bounded work queues and explicit cross-rank dependencies.
