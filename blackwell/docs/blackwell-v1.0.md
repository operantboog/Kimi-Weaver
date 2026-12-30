# Weaver v0.15-blackwell — Blended Blackwell + Ampere (`1× RTX PRO 6000 + 3× RTX 3090-class`)

**Status: live-verified (`stage-k15`, `109/109` kernels per arch, `0` spills on `sm_86` and `sm_120a`; canary and partial multi-domain quality verified).**

This release brings **Weaver** for **`Kimi-K3.1-Pro-616E-IQ2_XXS-M12S`** (+ `DSpark-Q8_0` + `mmproj-F16`) from four 24 GB Ampere cards (96 GB total) to a blended **168 GB** rig. One 96 GB Blackwell card (RTX PRO 6000 Max-Q) takes rank 3 (`CUDA3`) and holds most of the layers and hot experts (`6,535` of `9,958` full-width slots at `-ub 4096`, or `7,056` of `11,687` at `-ub 2048`). Three 24 GB Ampere cards keep ranks 0 to 2. The frozen four-card Ampere release (`Weaver v0.11-ampere`) lives under [`ampere/`](../../ampere/).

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
`-ts 12,12,13,63` (configured in `kimi-strata-direct/scripts/env-blackwell-pro6000-k14-ub4096.sh`).

## Setup

Run each step once on a new machine. Steps 1 and 2 need root. No step downloads model weights. Also apply the
[recommended driver setting](#recommended-linux-driver-setting-pcie-relaxed-ordering) once. It needs root and a
reboot.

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

One build must run on both card families. From the repository root, run the end-to-end builder (clones `llama.cpp` at `b80ec40d`, applies `base-patches/0001..0009` + the Blackwell patch stack + `csrc/` headers, builds `llama-server`, and compiles `libk31_strata_direct.so` with real `sm_86` and `sm_120a` cubins and zero PTX):

```bash
# Weaver v0.15-blackwell (use --target blackwell for v0.16)
./scripts/build-from-source.sh --target blackwell-v015
```

To rebuild only `libk31_strata_direct.so` against an existing patched `llama.cpp` tree:

```bash
export K31_CUDA_ARCHS='86;120a'
CUDA_VISIBLE_DEVICES="" LLAMA_SRC=<path-to-patched-llama-cpp> blackwell/kimi-strata-direct/scripts/build.sh
```

`build.sh` hides the GPUs while it builds. The launcher passes the same `K31_CUDA_ARCHS` to the llama.cpp
build. Use the bare `86;120a` form: the launcher shares the list between CMake and nvcc, and a CMake-only
spelling such as `86-real` breaks nvcc. The dual-architecture audit used CUDA 13.5.

**The release build must have zero register spills.** Check the ptxas log that `build.sh` writes for the
Strata library:

```bash
grep -cE '[1-9][0-9]* bytes spill (stores|loads)' kimi-strata-direct/scripts/ptxas.log   # must print 0
```

The dual-architecture audit runs the same count over the staged ggml build (`check.py --logs`). It found two FP32 residual-mix kernels that spill on `sm_120` without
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

The launcher is `kimi-strata-direct/scripts/launch.sh`. The `v0.15` release settings (`-ub 4096`) live in
`kimi-strata-direct/scripts/env-blackwell-pro6000-k14-ub4096.sh` (with the earlier `v0.14` `-ub 2048` profile in
`env-blackwell-pro6000-k14.sh`): the tensor split, context, batch sizes, per-card reserves and arena slots for this
rig. Load the env file into the environment, then start the launcher:

```bash
set -a
. kimi-strata-direct/scripts/env-blackwell-pro6000-k14-ub4096.sh
set +a
export K31_GPU_TEARDOWN_MARKER=<path the caller removes on teardown>
kimi-strata-direct/scripts/launch.sh --regular
```

The modes are `--exact`, `--regular` (the default), `--speed` and `--boost`. A serving launch needs
`K31_GPU_HEADLESS=1` and a teardown marker set by the caller. Use `--print-ram-defaults-only` or
`--check-layout-only` to check the configuration without loading the model. The server listens on port 8084 by
default and the proxy on 8085.

## Recommended Linux Driver Setting (PCIe Relaxed Ordering)

The NVIDIA kernel module can set the PCIe Relaxed Ordering attribute on the writes that the GPU starts. The
attribute lets the host's root complex complete those writes out of order. The module does this only when
`NVreg_EnablePCIERelaxedOrderingMode=1`. On EPYC hosts the setting is expected to raise PCIe Gen4 and Gen5
throughput for peer-to-peer collectives and host-to-device copies. This repository has not yet measured the
gain on this rig. The setting is recommended, not required: the launcher does not check it.

Check the live value. It must print `1`:

```bash
grep EnablePCIERelaxedOrderingMode /proc/driver/nvidia/params
```

The bring-up preflight (`kimi-strata-direct/scripts/kimi-pro5000-preflight.sh`) reads the same file. It gives a
WARN with the fix when the value is not `1`. It never fails on this check.

To turn the setting on, put one line in `/etc/modprobe.d/nvidia-relaxed-ordering.conf`, then reboot:

```bash
echo 'options nvidia NVreg_EnablePCIERelaxedOrderingMode=1' | sudo tee /etc/modprobe.d/nvidia-relaxed-ordering.conf
```

If the initramfs loads the nvidia module, run `sudo update-initramfs -u` before the reboot. After the reboot,
run the `grep` again and run the preflight. The root ports must also allow Relaxed Ordering. `sudo lspci -vvv`
shows `RlxdOrd+` in each card's `DevCtl` line when they do.

To undo the setting, delete the file and reboot. Undo it at once if new AER counts or NVRM Xid lines appear
after the change, and report them.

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

## Canary results (`Weaver v0.14-blackwell` vs. `Weaver v0.15-blackwell`)

Measured on **`Kimi-K3.1-Pro-616E-IQ2_XXS-M12S`** (+ `DSpark-Q8_0` + `mmproj-F16`) with `-ts 12,12,13,63`, `-c 163840`, `DirectStore` (`48` mutable full-width seeds/layer, `276` spans, `0 B` bounce), `K31_STRATA_COLD_BALANCE=1`, `K31_STRATA_HETERO_HOT_BW=1`, `K31_ENABLE_SPARSE_Q8_MLA=1`, `K31_RES_MIX_FUSED=1`, `K31_KDA_6PROJ_FUSED=0`, `prior=0.07`, `0 B` swap:

| Measure | `Weaver v0.14-blackwell` (`-ub 2048`) | **`Weaver v0.15-blackwell` (`-ub 4096`)** | Notes |
| --- | ---: | ---: | --- |
| Cold boot time | `32m 19s` | **`25m 02s`** | 7 min faster |
| Turn 1 prefill (cold, 5,081 tok) | `152.65 tok/s` | **`192.12 tok/s`** | **`213.77 tok/s`** raw 4K chunk; **2.0×** `v0.11-ampere` |
| Turn 2 prefill (cached, +2,423 tok) | `107.31 tok/s` | **`176.83 tok/s`** | **+65%** over v0.14; **2.2×** `v0.11-ampere` |
| Prefix-cache checkpoint save | `~2.42 s` (codec on) | **`0.25 s`** (`KDA_CODEC=0`) | **~10× faster** raw snapshot (`696 MB`) |
| Turn 1 decode (192 tok) | `23.92 tok/s` | **`25.05 tok/s`** | `length` stop at `max_tokens=192` |
| Turn 2 decode (136–192 tok) | `28.97 tok/s` | **`28.06 tok/s`** | **2.1×** `v0.11-ampere` (`13.41 tok/s`) |
| Reasoning sanity (`17 × 23`) | `31.06 tok/s` | **`31.75 tok/s`** | Exact `391` |
| Hot-cache hit rate (`M` misses/L) | `90.0–91.2%` (`4.2–5.1`) | **`89.1–89.5%`** (`4.9–5.4`) | `2.6–2.7 GB/step`, `0 B` bounce, `0.0 µs` `pin_cp` |
| Drafted / emitted per step | `5.36 / 3.80` | **`5.60 / 4.32`** | All 6 draft positions accepting |
| Hot slots (`CUDA0 / 1 / 2 / 3`) | `11,687` (`7,056` on `CUDA3`) | `9,958` (`6,535` on `CUDA3`) | `-ub 4096` compute buffer reserve |
| Post-canary free VRAM (`CUDA0–3`, MiB) | `1,416 / 1,228 / 1,044 / 1,310` | **`1,124 / 1,124 / 1,126 / 1,086`** | Balanced across all 4 cards (>2× `512 MiB` floor) |
| Host `MemAvailable` after pin (GiB) | `76 GiB` | **`60 GiB`** | `>= 19 GiB` required (`405.5 GiB` cold store) |
| Swap used | `0 B` | **`0 B`** | `MemorySwapMax=0`, host swap disabled |
| Register spills (`sm_86` / `sm_120a`) | `0` (`107/107`) | **`0` (`109/109`)** | `0` PTX |

## Release artifacts

| Artifact | SHA-256 |
| --- | --- |
| `llama-server` (`86;120a`) | `0e44a8940224e6004ca1c738c968f70cc3b9b5813e6891f90201e1540d3745e9` |
| `libk31_strata_direct.so` (`Weaver v0.15-blackwell`, `86;120a`) | `1a5458b3bed6234cd7d784df19fd8d61d420156dcd4cf08366d1d05373bde763` |
| `libk31_strata_direct.so` (`Weaver v0.14-blackwell`, `86;120a`) | `5c8690fad3c2c265dc5bace0e3f983a9094a01422035f7baae71af8f5ab4637c` |
| `source-index.tsv` (generated locally, not published) | Run `kimi-strata-direct/scripts/generate_source_index.py` |
| `env-blackwell-pro6000-k14-ub4096.sh` (`v0.15` profile) | Included in `blackwell/kimi-strata-direct/scripts/` |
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

- The adaptive cache and override limit are **16,384 slots per rank**, and `K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER` accepts up to **64** (`48` active in `v0.14` and `v0.15`).
- Keep `K31_KDA_6PROJ_FUSED=0` (preserves `K31_KDA_REPLAY_CONV_FUSED=1`), `K31_SHARED_FFN_Q6K_FUSED=0`, `K31_LATENT_ROUTER_FUSED=0`, and `K31_DSA_QKV_FUSED=0` (see `docs/enq-fusion-audit.md`).
- Keep `K31_KDA_STATE_CODEC=0` on 512 GiB hosts for **~10× faster** (`0.25 s` vs `2.42 s`) raw prefix-cache checkpoints (see `docs/sm120-aot-mxfp8-audit.md`).
- `token_embd.weight` (`918.75 MiB`) is already in host RAM (`CPU_Mapped`); keep `output.weight` on `CUDA3` (see `docs/embedding-placement.md`).

## Rollback

Remove the four-card UUID list and env file, and use the frozen [`ampere/`](../../ampere/) release (`Weaver v0.11-ampere`, `K31_CUDA_ARCHS=86`) on four 24 GB cards.
