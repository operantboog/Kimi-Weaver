# RTX PRO 6000 / PRO 5000 bring-up preflight

The rig changes from 4x 24 GB SM86 cards to one RTX PRO Blackwell card (SM 12.0) plus 2x RTX 3090 Ti and
1x RTX 3090. The PRO card replaces the 3090 on bus C1, so it takes the GPU 3 role: the DFlash draft, the
widest reserve and the largest hot arena.

Two cards are accepted (`--expected-gpu`, default `auto` takes whichever one the inventory shows):

| Profile | Card | Memory | SMs | Usable `memory.total` (A) |
|---|---|---|---|---|
| `pro6000` (primary) | RTX PRO 6000 Blackwell, Max-Q or Workstation | 96 GB | 188 | about 91.7 GiB (93,901 MiB) with ECC on, 95.5 GiB (97,792 MiB) with ECC off |
| `pro5000` (secondary) | RTX PRO 5000 Blackwell | 72 GB | | 72 GiB (73,728 MiB) nominal; no ECC reference yet |

The usable totals are planning values until a card is captured. nvidia-smi cannot report the SM count, so
the 188 SMs are recorded, not checked. The file names keep `pro5000` so that existing commands still work.
For the full slot, VRAM and cold-store table at 139,264 / 163,840 / 196,608 cells and `-ub 1024` / `2048`
with the PRO 6000 tensor split, see `review/kimi-stage-k13-sm120-budget/`.

Labels: (A) is a plan or an estimate, (B) is read from the code, (C) is measured on the rig.

## Why CUDA_DEVICE_ORDER matters now

CUDA numbers devices `FASTEST_FIRST` unless `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set (B, CUDA documentation).
On four identical-class cards the two orders agreed closely enough. With the PRO 5000 in the rig, the fastest
card becomes CUDA0. A numeric `CUDA_VISIBLE_DEVICES` then no longer means the nvidia-smi index. Every per-rank
setting lands on the wrong card: the reserves, the tensor split, the projector on CUDA2 and the draft on GPU 3.

This change pins the order in every repository launcher that starts GPU work:

| File | Change |
|---|---|
| `kimi-strata-direct/scripts/launch.sh` | `K31 DEVICE-ORDER PIN` fragment: refuse another order, then `export CUDA_DEVICE_ORDER=PCI_BUS_ID` |
| `kimi-strata-direct/scripts/live-arm.sh` | `--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID` on the systemd-run unit |
| `scripts/gpu_lease_gate.py` | `child_env()` pins the order for the leased child, and refuses another order |
| `review/kimi-dense-trunk-sm86-speed-fix/run.sh` | the same guard and export |

`kimi-device-order-audit.py` finds a GPU launcher without the pin. Run it with `--require ''` to fail on any
launcher in the repository. `ergo-llama/` is not audited and was not changed. The overnight supervisor
script lives outside the repository; it already sets `PCI_BUS_ID` with `CUDA_VISIBLE_DEVICES=0,1,2,3` (C, read
from the script). Set the pin in any other shell or unit that starts CUDA work.

## Usage

```bash
kimi-strata-direct/scripts/kimi-pro5000-preflight.sh --capture /var/tmp/pro5000-preflight --fatbin build/bin/libggml-cuda.so --json /var/tmp/pro5000-preflight/report.json --env-out /var/tmp/pro5000-preflight/plan.env.sh
```

`--capture DIR` runs `nvidia-smi` (inventory query, `-q -d MEMORY`, `topo -m`, `topo -p2p r`, `topo -p2p w`),
copies the sysfs `aer_dev_*` counters, saves the kernel log since boot (`dmesg --ctime`, or `journalctl -k -b`
when dmesg is restricted) as `dmesg.txt`, copies `/proc/driver/nvidia/params` as `nvidia_params.txt`, lists the
fatbins with `cuobjdump --list-elf`, then checks the folder.
It opens no CUDA context and allocates nothing. It is safe beside a running server.
`--from DIR` checks a captured folder with no GPU access at all. The unit tests use this path.
The wrapper records the caller's `CUDA_DEVICE_ORDER`, then pins `PCI_BUS_ID` and empties
`CUDA_VISIBLE_DEVICES` for itself. The exit code is 1 if any check fails.

Options: `--expected-gpu auto|pro6000|pro5000`, `--buses 01 46 81 C1`, `--gpu3-bus C1`, `--default-power-cap-w 250`,
`--power-cap C1=300` (a PRO 6000 Max-Q runs at up to 300 W; the Workstation card needs its limit set first),
`--ctx 163840`, `--projector-on-pro`, `--skip-repo-audit`.

## Checks

| Check | FAIL when |
|---|---|
| `CUDA_DEVICE_ORDER` in the caller | set to anything other than `PCI_BUS_ID` (unset is a WARN) |
| repository launchers pin `PCI_BUS_ID` | the audit finds an unpinned GPU launcher |
| nvidia-smi inventory | the query failed or returned no rows |
| PCI bus to rank mapping | the indices 0..3 are not on buses 01, 46, 81, C1 |
| no other PRO card than the expected one | a PRO card of the other profile is also present |
| the RTX PRO 6000 / 5000 holds the GPU 3 role | it is not on bus C1 at rank 3, or there is not exactly one |
| RTX PRO 6000 is SM 12.0 with about 96 GB | another compute capability, or under 90 GiB (PRO 5000: under 64 GiB) |
| RTX PRO card ECC mode and usable memory | WARN only: `memory.total` is more than 1 GiB from the profile's value for the ECC mode it reports |
| the other cards are 24 GB SM 8.6 | anything else, or not three of them |
| one driver for all cards | more than one driver version |
| BAR1 on each bus | BAR1 is missing, smaller than the card, or under 128 GiB on the PRO 5000 |
| `nvidia-smi topo -m` covers every pair | a pair is missing (a `SYS` link is a WARN) |
| P2P read and write on every pair | any ordered pair is not `OK` |
| AER on each bus | a nonfatal or fatal count is above 0 (correctable counts are a WARN) |
| kernel log: no NVRM Xid | any `NVRM: Xid` line since boot (unreadable log is a WARN; a folder without `dmesg.txt` is a SKIP) |
| kernel log: gpu_unlock lines | WARN only: every `gpu_unlock` line is listed for review before the first load |
| PCIe Relaxed Ordering in the nvidia driver | WARN only: `EnablePCIERelaxedOrderingMode` is not `1`, missing, or the params file was unreadable. The detail gives the fix (below). A folder without `nvidia_params.txt` is a SKIP |
| power limit on each bus | the enforced limit is above the cap (250 W by default) |
| fatbin has sm_86 and sm_120 | a listed library has no SM86 or no SM120 cubin (no PTX JIT on the new card) |
| VRAM budget at `-c 163840` | a projected low free is under 512 MiB, a reserve is above 24,576 MiB, or the payload is over the cap |

ECC mode and PCIe link width are recorded; a link below its maximum width is a WARN. An ECC mode change
takes a reboot, and it moves the usable memory by about 3.8 GiB on the PRO 6000: plan with the mode the card
will serve with.

The Relaxed Ordering fix is one line in a new file, then a reboot:

```bash
echo 'options nvidia NVreg_EnablePCIERelaxedOrderingMode=1' | sudo tee /etc/modprobe.d/nvidia-relaxed-ordering.conf
```

If the initramfs loads the nvidia module, run `sudo update-initramfs -u` before the reboot. See
[the release document](../../docs/blackwell-v1.0.md#recommended-linux-driver-setting-pcie-relaxed-ordering).

## VRAM budget at -c 163840 (A)

The model starts from the 139,264-cell run with the draft on GPU 3 at reserve 6150 (C,
`review/kimi-stage-k12-stack-check/budget.json` and `review/kimi-k11-hetero-band-audit/analysis.json`).
At 139,264 cells, with no cushions and a 24 GB card at rank 3, it reproduces the measured arena and low free
values exactly. The unit test holds that.

The scaling is conservative:

- KV and compute buffers grow with the context. The compute buffers are taken to grow too, which is an upper bound.
- What each card used out of its reserve (reserve minus lowest free) scales by the same factor of 1.1765.
- Each 24 GB card keeps 100 MiB above the 512 MiB floor. The PRO 5000 keeps 1,024 MiB, because the SM120
  context, cuBLAS workspace and lazy modules are not measured yet.
- The PRO 5000 carries what the 3090 at rank 3 carried outside its arena. That is the model share, KV,
  recurrent state, compute and context. The extra 48 GB all goes to the hot arena.

| Rank | Card | Reserve MiB (now) | Hot slots (now) | Projected low free MiB |
|---|---|---|---|---|
| 0 | 3090 Ti, bus 01 | 2,750 (2,750) | 976 (1,029) | 1,602 |
| 1 | 3090 Ti, bus 46 | 1,800 (1,650) | 1,121 (1,198) | 614 |
| 2 | 3090, bus 81, projector | 3,210 (3,040) | 983 (1,065) | 619 |
| 3 | PRO 5000, bus C1, draft | 7,960 (6,150) | 6,152 (389) | 1,546 |

The total is 9,232 hot slots, 5,551 more than today, and 5,763 more on the PRO 5000 alone. That is inside the
brief's estimate of about 5,000 to 6,000 extra slots. The estimated frozen-full count is 7,233, so the cold
payload is about 392 GiB against the 427 GiB cap (B). That leaves a margin of about 4,400 records.

With `--projector-on-pro`, the projector's 1,210 MiB moves from GPU 2 to GPU 3. The reserves become
2,750 / 1,800 / 2,000 / 9,170 and the slots become 976 / 1,121 / 1,132 / 6,003, with the same total.
`launch.sh` hardcodes `MMPROJ_DEVICE=CUDA2` for four ranks, so this needs a launcher change first.

The plan uses the live `memory.total` of the PRO 5000 when one is captured. Each MiB below 73,728 costs GPU 3
about 0.12 slots. `--env-out` writes the plan as an env file. Nothing sources it. It sets the four reserves,
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CTX_PER_AGENT=163840`, `UBATCH_SIZE=1024`, `K31_STRATA_TIER_B_STRIPES=6`,
Fable K1 and policy 2. It does not set `K31_STRATA_HETERO_SLOT_PLAN`.

## Gaps this change does not close

1. **Slot plans cap a rank at 4,096 slots (B).** `kMaxRankSlots` in `k31_hetero_slot_override.hpp` allows
   4,096, and GPU 3 plans about 6,000. The PRO 5000 must run the uniform arena with no slot plan until
   `csrc/` raises the cap. The preflight warns about this.
2. **The projector cannot move yet (B).** `MMPROJ_DEVICE` is fixed to CUDA2 for four ranks.
3. **The ub1024 prefill profile stops at 139,264 cells (B).** `K31_PREFILL_PROFILE=ub1024` refuses a larger
   context unless `K31_STRATA_PAYLOAD_CAP_FROM_PIN=1`. The env file uses `UBATCH_SIZE=1024` directly.
   Policy 2 refuses more than 139,264 cells unless all four reserves are given; the env file gives them.
4. **SM120 kernels are not verified here.** The SM120 dual-architecture audit is a separate package. The fatbin
   check only confirms that real SM120 images exist.
5. **The PRO 5000 cushion is a guess (A).** Replace the 1,024 MiB with the measured low free from the first
   134K gate on the new card, the same way the 6150 floor was set.

## Bring-up order

1. Power off. Swap the 3090 on bus C1 for the PRO 5000. Keep the other three cards in place.
2. Boot. Confirm Above 4G decoding and Resizable BAR are on in the BIOS.
3. Run the preflight with `--capture`. Fix every FAIL. Read every WARN.
4. Build with `sm_86` and `sm_120` real images. For the Strata backend that is
   `K31_CUDA_ARCHS="86;120a" kimi-strata-direct/scripts/build.sh` (or `86;120`); `DRY_RUN=1` prints the nvcc
   command without running it. Each entry becomes `-gencode arch=compute_<a>,code=sm_<a>`, with no PTX.
   Run the preflight again with `--fatbin` on the built libraries.
5. Run the SM120 audit and the engine canaries on the new card before any long run.
6. Start at today's context and reserves with the draft on GPU 3. Then raise the context to 163,840 with the
   planned reserves, and record the lowest free per card at READY, after Phase 1 and after the 134K gate.

## Post-boot verification

Do both before any long run on the new card.

1. **The adaptive cache is live.** Read the server log for the line
   `[K31-Strata ADAPTIVE] layer 1: live`. The engine prints it once, at the first MoE layer
   (`k31_strata_backend.cu`). `inert` or `lost` means the inherited rule is in charge. The usual cause on the
   large card is `kMaxSlots`: the adaptive wire holds at most 4,096 packed slots a rank
   (`k31_adaptive_cache_policy.hpp`, the same cap as a slot plan's `kMaxRankSlots`). A full PRO 6000 arena at
   rank 3 holds far more than that, so the K13 env files freeze rank 3 at 2,048 full records
   (`K31_STRATA_MATCH_ARENA_BYTES=1`, `K31_STRATA_ARENA_GPU3_SLOTS=2048`). At `TIER_B=6` a full record packs
   into at most two slots, so 2,048 full records stay within 4,096 packed slots. If the log does not say
   `live`, stop and read the reason in the brackets before you go on.
2. **A one-minute boundary parity canary.** Start the server with `K31_STRATA_EXACT_SUM=1` and `-ub 2048`
   (`review/kimi-stage-k13-sm120-budget/k13-pro6000-maxq-96g-parity-smoke.env.sh`). Send four prompts whose
   MoE batches hold `n_tok` = 1, 8, 9 and 16 tokens, then one prompt longer than 2,048 tokens. Each answer must
   match the same prompt on the reference build token for token at temperature 0.
   - `K31_MAX_TOK` is 8 (`k31_strata_backend.cu`): 8 is the last batch the short-prefill MMA path takes, and
     9 is the first that goes to the prefill path. 1 and 16 bracket the two sides. A mismatch at 8 or 9 is a
     seam fault on the new architecture.
   - Watch the log for a GPU that exceeds 256 hot tiles in one layer. The backend then waits before it
     reuses the pinned prefetch buffer (`k31_strata_backend.cu`, the hot-tile dispatch). A stall there shows
     as a long first-token time on the long prompt; record the prefill rate and compare it with the
     same prompt at `-ub 1024`.
