# env-blackwell-pro6000-k14-ub4096.sh: stage-K14 with 4096-token prefill microbatches, for 2x RTX 3090 Ti + RTX 3090
# (Ampere, SM86) and an RTX PRO 6000 Max-Q 96 GB (Blackwell, SM120) at rank 3, -ts 12,12,13,63, -c 163840, -ub 4096.
#
# Use, from a checkout, as env-blackwell-pro6000-k14.sh:
#   set -a; . kimi-strata-direct/scripts/env-blackwell-pro6000-k14-ub4096.sh; set +a
#   K31_GUARD_CUDA_UUIDS=... K31_GPU_TEARDOWN_MARKER=... kimi-strata-direct/scripts/launch.sh --regular
# It is env-blackwell-pro6000-k14.sh with the changes marked "ub4096" below; the caller supplies the same three
# values (K31_GUARD_CUDA_UUIDS, K31_GPU_TEARDOWN_MARKER and, without build.sh's output, K31_STRATA_LIB).
# Label (A): a plan from review/kimi-launch-sm120/ub_budget.py, which is calibrated on the stage-K14 run at
# -ub 2048 (C). No load has run at -ub 4096 yet.

# CUDA ranks follow the PCI bus (launch.sh refuses any other order). The supervisor gives the verified UUIDs
# in that order; placeholders only, never real UUIDs in this file:
#   K31_GUARD_CUDA_UUIDS=GPU-<rank0-3090Ti>,GPU-<rank1-3090Ti>,GPU-<rank2-3090>,GPU-<rank3-PRO6000>
CUDA_DEVICE_ORDER=PCI_BUS_ID

# Shape. ub4096: the profile sets -ub 4096 and -b 4096 (llama runs min(-b, -ub)) and keeps the draft at
# --spec-draft-n-ubatch 256. launch.sh opens ub4096 only with K31_ALLOW_LARGE_UBATCH=1 or the four reserves
# under policy 2 below; this file gives both.
TENSOR_SPLIT=12,12,13,63
CTX_PER_AGENT=163840
UBATCH_SIZE=4096
BATCH_SIZE=4096
K31_PREFILL_PROFILE=ub4096
K31_ALLOW_LARGE_UBATCH=1
K31_STRATA_MAX_PREFILL=4096

# Projector and DSpark draft on the PRO 6000.
K31_MMPROJ_DEVICE=CUDA3
K31_DRAFT_DEVICE=CUDA3

# Mixed arena and the direct cold store. ub4096: 48 mutable full seeds a layer, as served at -ub 2048 (the
# engine's cap is 64 since the DirectStore change). Projected DirectStore 405.6 GiB of the 428 GiB cap.
K31_STRATA_MIXED_ARENA=1
K31_STRATA_TIER_B_STRIPES=6
K31_STRATA_DIRECT_FULL_SEEDS=1
K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER=48

# CPU share and routing prior.
K31_STRATA_AUTO_SHARE=0
K31_STRATA_CPU_SHARE=0.08
K31_STRATA_ROUTE_PRIOR=0.07

# Kernels and transfer.
K31_ENABLE_SPARSE_Q8_MLA=1
K31_RES_MIX_FUSED=1
K31_STRATA_PREFILL_DMA_CE=1
K31_STRATA_COLD_BALANCE=1
K31_STRATA_HETERO_HOT_BW=1

# Arena reserves, policy 2, all four given. ub4096: the launcher's ub4096 floors. Compute buffers grow by
# 3,160 / 3,249 / 3,305 / 3,855 MiB over -ub 2048, so the hot arena loses about 1,718 slots (11,687 -> 9,969),
# and the reserves keep a projected 1,000 MiB free on every card after the first prefill.
K31_STRATA_RESERVE_POLICY=2
K31_STRATA_RESERVE_GPU0_MB=2190
K31_STRATA_RESERVE_GPU1_MB=2220
K31_STRATA_RESERVE_GPU2_MB=2220
K31_STRATA_RESERVE_GPU3_MB=7380
K31_STRATA_FABLE_K1=1
K31_GPU_HEADLESS=1

# DSpark draft policy. In --regular mode launch.sh forces THINK 6, ANSWER 6 and MOE 0.15, the same values.
LLAMA_DSPARK_PHASE_ADAPT=0
LLAMA_DSPARK_THINK_MAX_K=6
LLAMA_DSPARK_ANSWER_MAX_K=6
LLAMA_DSPARK_MOE_COST_RATIO=0.15

# Host pin, cold payload cap, state codec and caches. The ub4096 profile requires the cap from the pin.
K31_STRATA_PAYLOAD_CAP_FROM_PIN=1
K31_STRATA_PIN_GIB=428
K31_KDA_STATE_CODEC=1
K31_STRATA_ADAPTIVE_CACHE=1
K31_STRATA_ADAPTIVE_PREFETCH=1
K31_STRATA_HOT_IQ2_V3=1

# Prefix checkpoints. ub4096: the #152 grid is -ub (4096), so a checkpoint can land only every 4096 tokens;
# a step of 8192 keeps every other one, plus the last grid point below each prompt's end, which is the one a
# follow-up turn restores. Each checkpoint is a synchronous copy of about 502 MiB (2.1 s median at stage-K14).
K31_PREFIX_CKPT_MIN_STEP=8192

# ---- v0.16 additions (2026-12-26). Each switch is off when unset. ----
# Dense layers all on the PRO 6000; the three 24 GB cards hold experts only. Overrides TENSOR_SPLIT above.
TENSOR_SPLIT=0,0,0,1
# Prefill: cards share experts by width, more preload slots, only the Ampere cards exchange sums directly.
K31_STRATA_PREFILL_WIDE=1
K31_STRATA_PREFILL_PREFETCH_SLOTS=120
K31_STRATA_PREFILL_PREFETCH_SLOTS_SM120=150
K31_STRATA_PREFILL_SM120_SPEED=1.4
K31_STRATA_PREFILL_ISLAND_AR=1
K31_STRATA_PREFILL_GPU_ONLY=1
# Decode: shared experts run beside the routed ones; cards are launched in parallel; split residual-mix kernel.
K31_STRATA_SHEXP_OVERLAP=1
K31_STRATA_PARALLEL_LAUNCH=1
K31_RES_MIX_SPLIT=1
