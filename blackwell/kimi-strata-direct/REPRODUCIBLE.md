# Reproducible placement and expert sums

Status: compiled and host-tested. The isolated device sum has been run on the box by two other contributors and matched the host (see "Verified on hardware"). **The engine itself has not been run with these switches.** Every claim about the live engine below is a proposal until the box tests at the end have been run. All five switches are off by default, and with them off the float kernels keep their register counts (64, 80 and 70) and the engine takes the same code paths as before.

## What varies between two starts today

The field notes record two processes with the same prompts and full-width settings agreeing on 250 of 256 fixed next-token decisions, with the first differing allocation in layer 1. Reading the backend, five inputs to placement or to the output bits are not functions of the request:

| Input | Where | Effect |
| --- | --- | --- |
| Host-to-device copy calibration | `calibrate_h2d()`, read by `cold_copy_finish()` | Timed at every start. The fitted rate, overhead and jitter choose the rank that receives each cold expert, so they also choose the slot it is promoted into. |
| CPU share feedback | `dyn_cpu_share_`, adjusted from `sync_us` and `cpu_exec_us` after each layer | Moves experts between the CPU teams and the GPUs. `launch.sh` turns it on (`K31_STRATA_AUTO_SHARE=1`) in every mode except `speed` and `regular`, so exact mode uses it. |
| CPU lane in prefill | scheduler in `forward_prefill_grouped` | A cold expert goes to the CPU teams whenever the cost model says they finish before the best rank, whatever `K31_STRATA_CPU_SHARE` is. The comparison reads the copy calibration, and the CPU kernels sum in a different order from the GPU kernel. Found in review of this change. |
| Slot count per rank | `cudaMemGetInfo` at start | Already pinnable with `K31_STRATA_MATCH_ARENA_BYTES=1` and `K31_STRATA_ARENA_GPU<n>_SLOTS`. |
| Order of the expert sum | `atomicAdd` in `strata_multi_expert_imma_kernel`, then the host adds ranks in rank order | The hot stream and the first cold wave run at the same time and add into the same buffer. Float addition is not associative, so the low bits depend on which stream got there first and on which rank held which expert. |

Outside exact mode the first four also change routing, because the route prior, the tail skip and the hot width all read residency.

## Switches

**`K31_STRATA_H2D_CALIBRATION=<file>`** If the file does not exist, the start measures as usual and writes it. If it exists, the start loads it and times nothing. Values are stored as hexadecimal floats, so the loaded table is bit-identical to the measured one. Both paths log a digest of the table. A file for a different rank count or different PCI addresses stops the start with a message; delete the file to measure again.

**`K31_STRATA_PIN_PLACEMENT=1`** Turns the CPU share feedback off, including through the live knobs file, so the share is the configured `K31_STRATA_CPU_SHARE`. Logs one line saying whether the calibration and the slot counts are pinned too, and one `seed digest` line once every layer has been seeded. Two starts that seeded the same experts into the same slots log the same digest.

**`K31_STRATA_EXACT_SUM=1`** Expert rows are summed in 64-bit fixed point with the binary point at 2^-36 (`csrc/k31_exact_sum.h`). Integer addition is associative, so the total is the same for every rank split, slot order and stream timing, and it is rounded to float once on the host. A term of magnitude 2^-12 or more converts without rounding, so for such terms the result is the correctly rounded exact sum. A term outside ±2^22, or not finite, is clamped and counted, and the count is logged.

**`K31_STRATA_GPU_EXPERTS_ONLY=1`** The CPU teams take no expert, in decode or in prefill. `K31_STRATA_CPU_SHARE=0` is not enough for this: it empties the decode split, but the prefill scheduler sends a cold expert to the CPU teams whenever its cost model says they finish first, whatever the share. The switch sets the share to 0, turns the feedback off, removes the CPU branch of the prefill scheduler, and cannot be undone through the live knobs file. It stops the start if there is no GPU. One fallback remains in decode: a pass with more cold experts than staging slots (32 per rank) sends the rest to the CPU teams. Four ranks hold the 128 experts an eight-token pass can route, so this needs fewer visible ranks or a restricted cold mask. If it happens the log says `NOT GPU only`, the trace shows rank -1, and `compare-placement.py --qualify` refuses the run.

**`K31_STRATA_TRACE_OUTPUT_DIGEST=1`** With `K31_STRATA_DEMAND_TRACE`, adds one `O` line per layer block with a digest of the bits the block returned (`bits_digest` in `csrc/k31_exact_sum.h`). The routing hash in the `B` line covers expert ids and widths, not the router coefficients or the summed output, so this is the line that shows whether two runs produced the same expert output. It hashes every output row on the host, so leave it off when the trace is used for timings.

Limits of the exact sum:

- It covers experts computed on a GPU. Experts given to the CPU teams are still summed in float inside each team, and the CPU kernels add stripes in a different order from the GPU kernel, so an expert that moves between CPU and GPU can still change low bits. For a placement-independent result run with `K31_STRATA_GPU_EXPERTS_ONLY=1`. Without it, the first layer that uses the CPU teams logs one `EXACT-SUM` line saying so.
- It needs 8 bytes per output cell instead of 4: 112 MiB of device memory and of pinned host memory per rank at the default `K31_STRATA_MAX_PREFILL=4096`. The buffers are allocated before the arena is sized, so the arena shrinks by about 13 slots per rank unless the slot counts are frozen.
- The host converts every cell once per layer. Expect a few milliseconds per decode pass and a visibly slower prefill. This is a validation mode, not a serving mode.

## Tests that ran here

- `tests/run-host.sh`: all host fixtures under AddressSanitizer and UndefinedBehaviorSanitizer, and the 14 tests of the comparison tool on synthetic traces, including every kind of missing evidence that `--qualify` must refuse. `exact-sum-fixture` checks 4,000 random cases of 2 to 16 terms under 12 orders and rank splits each. The fixed-point result has identical bits every time and equals the correctly rounded exact sum. The float sum changed with order in 3,337 of the 4,000 cases and with the rank split in 3,271 (g++ 13.3; the counts move by a few with the compiler, because the random terms do). Eight threads racing on shared cells reproduce the host reference in 20 of 20 rounds. A saved calibration table reloads bit for bit and seven kinds of damaged file are refused. The output digest changes under 2,000 single-bit changes, a swap of two cells, a shorter row and a signed zero.
- `nvcc` 12.9, `-arch=sm_86`, with the flags of `scripts/build.sh`: the backend compiles, and all 13 kernels report 0 bytes of stack frame and spill. The three float instantiations of the down kernel keep 64, 80 and 70 registers. The fixed-point instantiations use 72, 80 and 72. A reviewer reports that revision `bfcf0cb` also compiles against the installed CUDA 13.5 on the box with no spill; the two switches added after that revision have only been compiled here.

## Verified on hardware

Only the isolated accumulator, not the engine. Both runs were made by other contributors on the box and are reported on the pull request, with `tests/exact-sum-cuda.cu` unmodified from commit `a34528f`:

| Device | CUDA | Rounds | Fixed-point sums that differ from the host | Float result differs from round 0 | Report |
| --- | --- | ---: | ---: | --- | --- |
| RTX 3090 | 13.5.37 | 800 (four fresh processes) | 0 | 199 of 199 later rounds in each process | [comment](https://github.com/operantboog/romed8-moe-inference/pull/10#issuecomment-7657360061) |
| RTX 3090 Ti | not stated | 200 | 0 | 199 of 199 later rounds | [comment](https://github.com/operantboog/romed8-moe-inference/pull/10#issuecomment-7657450204) |

The kernel compiled to 13 registers with no spill in both reports. This is separate from the 256-decision test below and does not stand in for it.

## Tests to run on the box

`scripts/build.sh` compiles from its own `candidate/` directory, so copy `k31_exact_sum.h` and `k31_h2d_calibration.h` there together with the backend source.

Every run below is a fresh process with its own `K31_STRATA_DEMAND_TRACE=<new file>`, running the 256-decision fixed-feed comparison. Tests 2 to 4 also set

```
K31_STRATA_TRACE_OUTPUT_DIGEST=1
K31_STRATA_TRACE_PREFILL_BLOCKS=8
```

### What the launcher has to keep

`scripts/run.py` starts from the caller's environment and then sets its own values on top. Read against these tests:

| Setting | What `run.py` does | Needed here |
| --- | --- | --- |
| The five switches, `K31_STRATA_MATCH_ARENA_BYTES`, `K31_STRATA_ARENA_GPU<n>_SLOTS` | Passes the caller's values through, and so does `launch.sh` | Nothing |
| `K31_STRATA_DEMAND_TRACE` | Sets it to `<out>/<placement>/demand.tsv` | Nothing. Each start gets a new file |
| `K31_STRATA_TRACE_VERIFY_BLOCKS` | Sets 8192 | Nothing |
| `K31_STRATA_TRACE_PREFILL_BLOCKS` | Sets 0, over the caller's value | Has to be above 0. `--qualify` refuses a trace without prefill blocks |

So one line of `launch_env` has to read the caller's value. `run.py` is left unchanged in this revision, because it is the harness behind recorded runs and cannot be run in a session without the box:

```python
"K31_STRATA_TRACE_PREFILL_BLOCKS": os.environ.get("K31_STRATA_TRACE_PREFILL_BLOCKS", "0"),
```

Memory: the exact sum adds 112 MiB of device memory and 112 MiB of pinned host memory per rank, taken before the arena is sized. A start whose frozen slot count is larger than what the measured arena allows stops with `measured arena allows ... slots, frozen budget needs ...`. So take the slot counts for a test from a first start that already has the same switches, never from a start without the exact sum, and in test 4 lower the counts instead of raising them. Nothing else here changes host memory, and the two starts of a pair run one after the other.

### One pair, step by step

```bash
# both starts of tests 2 and 3
export K31_STRATA_PIN_PLACEMENT=1
export K31_STRATA_H2D_CALIBRATION=/var/tmp/k31-h2d-calibration.txt   # must not exist before the first start
export K31_STRATA_MATCH_ARENA_BYTES=1
export K31_STRATA_TRACE_OUTPUT_DIGEST=1 K31_STRATA_TRACE_PREFILL_BLOCKS=8
# test 3 only
export K31_STRATA_EXACT_SUM=1 K31_STRATA_GPU_EXPERTS_ONLY=1

# first start into exact-a/, fixed feed, stop. Then give the second start the same slot counts:
export $(python3 kimi-strata-direct/scripts/compare-placement.py --slot-env exact-a/server.log)

# second start into exact-b/, fixed feed, stop. Then:
python3 kimi-strata-direct/scripts/compare-placement.py exact-a/demand.tsv exact-b/demand.tsv \
    --logs exact-a/server.log exact-b/server.log --qualify
```

`--slot-env` prints `K31_STRATA_MATCH_ARENA_BYTES=1` and one `K31_STRATA_ARENA_GPU<n>_SLOTS=<count>` per rank from the first start's `slot_budget=` lines. It exits with status 2 if the log has none, which means the first start ran without `K31_STRATA_MATCH_ARENA_BYTES=1`.

1. **Default pair, the baseline.** Two starts with the usual settings.

   ```
   python3 kimi-strata-direct/scripts/compare-placement.py default-a/demand.tsv default-b/demand.tsv --logs default-a/server.log default-b/server.log
   ```

   The tool ignores timings. It reports the digests and slot budgets from the logs, the number of layer blocks whose routing differs, the number with the same routing but a different placement, the number with the same routing and placement but different output bits, and the first block of each kind. Nothing has to pass here. Record the counts, the first differing block of each kind, and the number of agreeing decisions.

2. **Pinned pair.** Two starts that add

   ```
   K31_STRATA_PIN_PLACEMENT=1
   K31_STRATA_H2D_CALIBRATION=/var/tmp/k31-h2d-calibration.txt
   K31_STRATA_MATCH_ARENA_BYTES=1
   ```

   The second start also sets `K31_STRATA_ARENA_GPU<n>_SLOTS` to the first one's `slot_budget=` values, which `compare-placement.py --slot-env <first log>` prints. Pass: the same command on this pair reports 0 blocks with different routing and 0 with different placement, both logs show the same calibration digest and seed digest, and the second start logged `H2D calibration loaded`. The output bits are still summed in float here, so the count of blocks with the same routing and placement but different output bits is a measurement, not a pass condition: it is the size of the effect the exact sum removes, in the engine. If routing or placement still differs, the first block the tool names is the next input to pin.

3. **Pinned pair with the exact sum, the qualifying test.** Repeat test 2 in exact mode with

   ```
   K31_STRATA_EXACT_SUM=1
   K31_STRATA_GPU_EXPERTS_ONLY=1
   ```

   ```
   python3 kimi-strata-direct/scripts/compare-placement.py exact-a/demand.tsv exact-b/demand.tsv --logs exact-a/server.log exact-b/server.log --qualify
   ```

   Pass: `RESULT: QUALIFIED for routing, placement and output bits`, exit status 0, and no `EXACT-SUM` line in either log. Exit status 2 means the evidence is incomplete in at least one run, and the tool lists what is missing: a digest or a slot budget line in a log, prefill or verify blocks, a layer of a pass, a routing hash, placement or output digest of a block, or an expert on the CPU teams. It refuses these even when both runs lack the same thing.

   The trace covers the routed experts only. Compare the logits of the 256 decisions separately: they must be identical too, and a match in the trace does not show that, because attention, the dense layers and the final projection are outside it.

4. **Changed slot counts.** Repeat one start of test 3 with different `K31_STRATA_ARENA_GPU<n>_SLOTS`, and compare it with a start of test 3:

   ```
   python3 kimi-strata-direct/scripts/compare-placement.py exact-a/demand.tsv exact-slots/demand.tsv --logs exact-a/server.log exact-slots/server.log --qualify --allow-placement
   ```

   Pass: `RESULT: QUALIFIED for routing and output bits`, with a nonzero count of blocks placed differently, and identical logits. This is the property the planned cache experiments need when they require matching expert outputs under a different cache.

5. **Cost.** Record decode tokens per second and prefill tokens per second with each switch on and off, same prompt, same cap, with the usual run metadata. Pinning, the saved calibration and the GPU-only switch should cost little in decode; the GPU-only switch can slow prefill, because it removes a lane. The exact sum and the output digest have a cost and it should be written down.
