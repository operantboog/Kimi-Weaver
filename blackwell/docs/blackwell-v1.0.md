# Weaver — Blended Blackwell + Ampere v1.0 (`1× RTX PRO 6000 + 3× RTX 3090-class`)

**Status: live-verified canary (`stage-k14`, `0` spills on `sm_86` and `sm_120a`); full quality sweep currently running.**

This release brings **Weaver** from four 24 GB Ampere cards (96 GB total) to a blended **168 GB** rig. One 96 GB Blackwell card (RTX PRO 6000 Max-Q) takes rank 3 (`CUDA3`) and holds most of the layers and hot experts (`7,056` of `11,687` full-width slots). Three 24 GB Ampere cards keep ranks 0 to 2. The four-card Ampere release stays frozen under [`ampere/`](../../ampere/).

## Target hardware

| Part | Release configuration |
| --- | --- |
| Motherboard | ASRock Rack ROMED8-2T |
| CPU | AMD EPYC 7543, 32 cores |
| Host memory | 512 GiB DDR4-3200 ECC. Swap is off. |
| GPU rank 3 | 1x NVIDIA RTX PRO 6000 Blackwell Max-Q, 96 GB, `sm_120a`, 325 W |
| GPU ranks 0 to 2 | 2x RTX 3090 Ti and 1x RTX 3090, 24 GB each, `sm_86`, power limit 225 W each |
| Total VRAM | 168 GB |

The engine numbers the cards by PCI bus order. The 96 GB card must be the fourth card, `CUDA3`, because the
tensor split, the reserves and the slot plan give rank 3 the largest share. The planned split is
`-ts 12,12,13,63` ([stage-k13 budget](../review/kimi-stage-k13-sm120-budget/README.md)).

## Setup

Run each step once on a new machine. Steps 1 and 2 need root. No step downloads model weights.

### 1. Pin the card order

CUDA can number cards in a different order from `nvidia-smi`. Two settings stop that:

1. **Bus order.** `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes CUDA count cards in PCI bus order. The launcher sets it
   and refuses any other value.
2. **UUID pinning.** List the four cards by UUID, in rank order, with the 96 GB card last. CUDA then numbers
   them in that order, whatever slot they sit in. When `CUDA_VISIBLE_DEVICES` is unset, the launcher reads the
   list from `K31_GUARD_CUDA_UUIDS` and exports it as `CUDA_VISIBLE_DEVICES`. It refuses to start without one.

Find the UUIDs on your own machine:

```bash
nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,uuid --format=csv
```

Then set the list. The values below are placeholders. Never commit your real UUIDs.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export K31_GUARD_CUDA_UUIDS="GPU-<rank0-uuid>,GPU-<rank1-uuid>,GPU-<rank2-uuid>,GPU-<pro6000-uuid>"
```

Check the result before you load a model. `CUDA3` must report about 96 GB and compute capability 12.0. The
other three must report 24 GB and 8.6. The read-only audit
`kimi-strata-direct/scripts/kimi-device-order-audit.py` checks that every launcher pins the bus order.

Set the Ampere power limit once per boot, for example with `nvidia-smi -i <bus id> -pl 225` for each 3090-class
card. Keep the 96 GB card at 325 W.

### 2. Turn swap off

The cold expert store pins about 410 to 427 GiB of host memory. If the kernel swaps any of it, decode speed
falls apart and the run is not comparable. Turn swap off and keep it off:

```bash
sudo swapoff -a
swapon --show          # prints nothing when swap is off
```

Also remove or comment out the swap entries in `/etc/fstab`, and disable any swap file or zram device, so that
swap stays off after a reboot. Keep at least 19 GiB of host memory available after the store is pinned
([host memory rule](measurement.md#host-memory-rule)). The launcher also wants
`/sys/kernel/mm/transparent_hugepage/shmem_enabled` set to `always`.

### 3. Build for both architectures

One build must run on both card families. Build real `sm_86` and `sm_120a` images and no PTX, so that no card
compiles kernels at load time:

```bash
export K31_CUDA_ARCHS='86;120a'
CUDA_VISIBLE_DEVICES="" kimi-strata-direct/scripts/build.sh
```

`build.sh` hides the GPUs while it builds. The launcher passes the same `K31_CUDA_ARCHS` to the llama.cpp
build. Use the bare `86;120a` form: the launcher shares the list between CMake and nvcc, and a CMake-only
spelling such as `86-real` breaks nvcc. The [dual-architecture audit](../review/kimi-sm120-dual-arch-audit/README.md)
used CUDA 13.5.

**The release build must have zero register spills.** Check the ptxas log that `build.sh` writes for the
Strata library:

```bash
grep -cE '[1-9][0-9]* bytes spill (stores|loads)' kimi-strata-direct/scripts/ptxas.log   # must print 0
```

The [dual-architecture audit](../review/kimi-sm120-dual-arch-audit/README.md) runs the same count over the
staged ggml build (`check.py --logs`). It found two FP32 residual-mix kernels that spill on `sm_120` without
the [residual-mix patch](../kimi-strata-direct/patches/kimi-res-mix-sm120-launch-bounds.patch). Any nonzero
count means a kernel spills and the build is not the release build.

At launch, `K31_VERIFY_FATBIN_ARCHS=86,120` makes the launcher run `cuobjdump --list-elf` on the ggml CUDA
library and on the Strata library. Each must hold a real `sm_86` and `sm_120a` cubin. PTX alone fails.

### 4. Generate `source-index.tsv`

The direct cold store reads expert weights straight from the model files. `source-index.tsv` tells the plugin
where each routed expert tensor lives. It has one row for each of the 92 routed layers and each of the gate, up
and down tensors, 276 rows in all. Each row gives the layer, the tensor (0 gate, 1 up, 2 down), the byte offset,
the byte count and the file path. The plugin checks every loaded tensor's file, device, inode and offset against
the index and refuses to use the store on any mismatch.

Generate it from the model's forge manifest with `kimi-strata-direct/scripts/generate_source_index.py` (run it
with `--help` for its arguments). Write it next to the model, not into the repository, because it holds local
file paths. Point the launcher at it with `K31_STRATA_DIRECT_COLD_INDEX`. Regenerate it whenever the model files
move or are rewritten.

### 5. Launch

The launcher is `kimi-strata-direct/scripts/launch.sh`. The release settings live in
`kimi-strata-direct/scripts/env-blackwell-pro6000-k14.sh`: the tensor split, context, batch sizes, per-card
reserves and arena slots for this rig. Load the env file into the environment, then start the launcher:

```bash
set -a
. kimi-strata-direct/scripts/env-blackwell-pro6000-k14.sh
set +a
export K31_GPU_TEARDOWN_MARKER=<path the caller removes on teardown>
kimi-strata-direct/scripts/launch.sh --regular
```

The modes are `--exact`, `--regular` (the default), `--speed` and `--boost`. A serving launch needs
`K31_GPU_HEADLESS=1` and a teardown marker set by the caller. Use `--print-ram-defaults-only` or
`--check-layout-only` to check the configuration without loading the model. The server listens on port 8084 by
default and the proxy on 8085.

## Live tuning through `/dev/shm`

At startup the launcher writes the mode's values to two files. The engine reads them again while it serves, so a
change takes effect without a restart. Always write a new file and rename it into place. The engine can read a
half-written file.

```bash
printf '%s\n' "$NEW_LINE" > /dev/shm/.k31_knobs.tmp && mv -f /dev/shm/.k31_knobs.tmp /dev/shm/k31_knobs
```

### `/dev/shm/k31_knobs` (routing and CPU work)

The Strata backend reads this file at the start of every forward pass. It holds one line of space-separated
values in this order. The launcher writes the first 13.

| # | Field | Range | Regular default | Effect |
| ---: | --- | --- | --- | --- |
| 1 | `threads` | 4 to the core limit | launcher's spin-pool size | CPU worker threads. Out of range is ignored. |
| 2 | `cpu_share` | 0 to 1 | mode default | Share of cold expert work done on the CPU. Forced to 0 when only GPUs run experts. |
| 3 | `route_prior` | 0 to 0.092 | 0.07 | Router bonus for experts already on a GPU. See below. |
| 4 | `tail_min_k` | 1 to 32 | 16 | Fewest experts kept before low-weight experts may be skipped. |
| 5 | `tail_max_frac` | 0 to 0.5 | 0.000 | Largest routing weight that may be skipped. 0 skips nothing. |
| 6 | `auto_share` | 0 or 1 | mode default | Let the engine move `cpu_share` itself. Off with a pinned placement. |
| 7 | `draft_only` | 0 or 1 | 0 | Apply the approximations to draft positions only. |
| 8 | `pure_gpu_max_m` | 0 to 128 | 2 | Largest batch that skips the CPU path. |
| 9 | `nta_prefetch` | 0 or 1 | 0 | Non-temporal prefetch of cold weights. |
| 10 | `decode_top_k` | 1 to 16 | 16 | Experts used per token while decoding. |
| 11 | `max_cold_experts` | 0 to 128 | 0 | Cap on cold experts per step. 0 means no cap. |
| 12 | `max_cold_per_tok` | 0 to 16 | 16 | Cap on cold experts per token. |
| 13 | `hot_partial` | 0 or 1 | 0 | Accept a partly resident expert as hot. |
| 14 | `diagnostics` | 0 or 1 | off | Optional. Turns profiling output on. |

Speed mode starts from `route_prior` 0.085, `decode_top_k` 12, `max_cold_experts` 8, `max_cold_per_tok` 3 and
`hot_partial` 1.

#### `route_prior`: exact versus regular

Before the engine picks the top experts for a token, it adds `route_prior` to the router score of every expert
that is already in GPU memory. The weights it then applies still come from the unbiased router probabilities.

- **`route_prior=0.00` (exact routing).** Every token uses the experts the model's own router picks. The output
  matches the reference routing. More experts come from host memory, so each step moves more bytes over PCIe
  and decode is slower.
- **`route_prior=0.05` to `0.07` (regular).** Resident experts win close calls, so fewer experts come from host
  memory and decode is faster. Some tokens use a different expert set than the reference, so answers can
  change. Regular mode starts at 0.07. Lower values keep more tokens on the reference routing and give back
  part of the speed.

Measure quality again after you change it. With the Fable K1 load (`K31_STRATA_FABLE_K1=1`) the engine caps the
value at 0.092. `--exact` mode sets `K31_STRATA_FORCE_EXACT_DECODE=1`, which ignores `route_prior`. A loop
alarm also forces it to 0 until the alarm clears. If `K31_STRATA_FABLE_PHASE_FILE` is set, its decode phase
overrides `route_prior`, `decode_top_k` and the cold caps.

### `/dev/shm/k31_dspark_knobs` (speculative drafting)

The draft policy reads this file at every draft call. One line, eight values:

| # | Field | Regular default | Effect |
| ---: | --- | --- | --- |
| 1 | `p_min` | 0.0300 | Lowest per-token draft probability to keep drafting. |
| 2 | `cum_p_min` | 0.0650 | Lowest cumulative probability of the drafted run. |
| 3 | `moe_cost_ratio` | 0.15 | Cost of one verified token relative to a full step. Higher drafts less. |
| 4 | `phase_adapt` | 0 | Adapt the draft length to the thinking or answer phase. 0 is off. |
| 5 | `think_margin` | 0.25 | Read for format compatibility. This tree's draft policy does not use it. |
| 6 | `think_max_k` | 6 | Longest draft inside `<think>`. Clamped to 0 to 6 and rounded down to an even number. |
| 7 | `ngram_skip_think` | 1 | 0 keeps n-gram drafts inside `<think>`. 1 and 2 are the two skip modes. |
| 8 | `answer_max_k` | 6 | Longest draft in the answer. Must be 0, 2, 4 or 6. |

`think_max_k` changes only when the line has at least six values, and `answer_max_k` only with all eight.
Speed mode starts from `moe_cost_ratio` 0.12, `think_max_k` 6 and `answer_max_k` 4. Exact mode uses
`think_max_k` 2.

A third file, `/dev/shm/k31_matry_knobs`, sets the Matryoshka stripe schedule. This release does not change it.

## Stage-k14 canary results

Measured on `stage-k14` (`main @ eb802fd` + `kimi-cold-bw-scale-gpu3.patch`), `-ts 12,12,13,63`, `-c 163840`, `-ub 2048`, `DirectStore` (`48` mutable full-width seeds/layer, `276` spans, `0 B` bounce), `K31_STRATA_COLD_BALANCE=1`, `K31_STRATA_HETERO_HOT_BW=1`, `K31_ENABLE_SPARSE_Q8_MLA=1`, `K31_SHARED_FFN_Q6K_FUSED=1`, `K31_RES_MIX_FUSED=1`, `K31_KDA_6PROJ_FUSED=0`, `K31_STRATA_RESERVE_GPU3_MB=7000`, `0 B` swap:

| Measure | `--regular` (`prior=0.07`) | Notes |
| --- | ---: | --- |
| Turn 1 prefill (cold, 5,081 tok) | **`152.65 tok/s`** | `182–195 tok/s` raw per 2,048-tok chunk + `~2.4 s` checkpoint save |
| Turn 2 prefill (cached, +2,423 tok) | **`107.31 tok/s`** | `4,096` tokens reused from prefix cache |
| Turn 1 decode (192 tok) | **`23.92 tok/s`** | `length` stop at `max_tokens=192` |
| Turn 2 decode (136 tok) | **`28.97 tok/s`** | Clean stop; **2.16×** the 4× Ampere baseline (`13.41 tok/s`) |
| Reasoning sanity (`17 × 23`) | **`31.06 tok/s`** | Returned exact `391` |
| Hot-cache hit rate / misses/layer | **`90.0–91.2%`** (`4.2–5.1`) | `2.2–2.7 GB/step` PCIe H2D, `0 B` bounce, `0.0 µs` `pin_cp` |
| Context length (cells) | **`163,840`** | Fits `148K+` in-prompt multi-turn workloads |
| Post-canary VRAM used, `CUDA0 / 1 / 2` (MiB) | `22,750 / 22,938 / 23,134` | 24 GB Ampere cards |
| Post-canary VRAM used, `CUDA3` (MiB) | `96,032` | 96 GB PRO 6000 Max-Q (`7,056` hot slots) |
| Post-canary free VRAM, `CUDA0 / 1 / 2 / 3` (MiB) | `1,416 / 1,228 / 1,044 / 1,310` | All ranks >2× the `512 MiB` safety floor |
| Host `MemAvailable` after pin (GiB) | **`76 GiB`** (`80 GiB` idle) | `>= 19 GiB` required (`392.0 GiB` cold store packed) |
| Swap used | **`0 B`** | `MemorySwapMax=0`, host swap disabled |
| Register spills in the release build | **`0`** | `107/107 sm_86` + `107/107 sm_120a` (`0` PTX) |

## Release artifacts

| Artifact | SHA-256 |
| --- | --- |
| `llama-server` (`86;120a`) | `0e44a8940224e6004ca1c738c968f70cc3b9b5813e6891f90201e1540d3745e9` |
| `libk31_strata_direct.so` (`86;120a`, `stage-k14`) | `5c8690fad3c2c265dc5bace0e3f983a9094a01422035f7baae71af8f5ab4637c` |
| `source-index.tsv` (generated locally, not published) | Run `kimi-strata-direct/scripts/generate_source_index.py` |
| `env-blackwell-pro6000-k14.sh` | Included in `blackwell/kimi-strata-direct/scripts/` |
| `llama.cpp` base revision | `b80ec40d090c71399d9eb42eed17f4575ddef97c` |

## Before you publish

Run the release audit on the candidate repository:

```bash
python3 -B scripts/release_audit.py --require-single-commit --require-denylist <candidate-repo>
```

It fails if the candidate has more than one commit, a commit identity outside the GitHub noreply addresses, a
real email address, a home-directory path, a GPU UUID, an API key or token, a private or Tailscale address, a
personal or private benchmark name, or a shell or Python file that does not parse. Keep the denylist of names in
a file outside every repository, by default `~/.config/release-audit/denylist.txt`, or pass
`--deny-file`. The audit refuses a denylist inside the candidate. Run `python3 -B scripts/release_audit.py --help`
for the file format and the allowlist for regex detector lines.

The audit's own tests run offline with no GPU:

```bash
CUDA_VISIBLE_DEVICES="" python3 -B scripts/test_release_audit.py
```

## Known limits

- The adaptive cache and override limit are now **16,384 slots per rank** (up from 4,096/8,192), and `K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER` accepts up to **64** (48 active in `stage-k14`).
- Keep `K31_KDA_6PROJ_FUSED=0` when `K31_KDA_REPLAY_CONV_FUSED=1` is enabled (enabling `KDA_6PROJ` disables the replay convolution fusion).
- Prefill speed is still constrained by `-ub 2048` and synchronous `~2.4 s` prefix-cache checkpoint saves between chunks; see [ROADMAP.md](../../ROADMAP.md) for the planned next-step improvements.
- The `stage-k14` full multi-task quality sweep is currently running (task 1 completed at full score in 9m 30s).

## Rollback

Remove the four-card UUID list and the env file, and use the frozen [`ampere/`](../../ampere/) release (`K31_CUDA_ARCHS=86`) on four 24 GB cards.
