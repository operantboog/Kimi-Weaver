# env-blackwell-pro6000-k14.sh: stage-K14 serving profile for 2x RTX 3090 Ti + RTX 3090 (Ampere, SM86) and an
# RTX PRO 6000 Max-Q 96 GB (Blackwell, SM120) at rank 3, -ts 12,12,13,63, -c 163840, -ub 2048.
#
# Use, from a checkout (launch.sh finds its own scripts/ directory; no /var/tmp path is needed):
#   set -a; . kimi-strata-direct/scripts/env-blackwell-pro6000-k14.sh; set +a
#   K31_GUARD_CUDA_UUIDS=... K31_GPU_TEARDOWN_MARKER=... kimi-strata-direct/scripts/launch.sh --regular
# The caller still supplies K31_GUARD_CUDA_UUIDS and K31_GPU_TEARDOWN_MARKER, and K31_STRATA_LIB unless
# scripts/build.sh has written scripts/libk31_strata_direct.so. K31_STRATA_DIRECT_COLD_INDEX is left unset
# so launch.sh regenerates it from the model's shard headers (scripts/generate_source_index.py).
# Label (A): a plan. None of these values has served on the RTX PRO 6000 yet.

# CUDA ranks follow the PCI bus (launch.sh refuses any other order). The supervisor gives the verified UUIDs
# in that order; placeholders only, never real UUIDs in this file:
#   K31_GUARD_CUDA_UUIDS=GPU-<rank0-3090Ti>,GPU-<rank1-3090Ti>,GPU-<rank2-3090>,GPU-<rank3-PRO6000>
CUDA_DEVICE_ORDER=PCI_BUS_ID

# Shape. launch.sh passes -b 2048 itself; BATCH_SIZE records it for the tools that read it.
TENSOR_SPLIT=12,12,13,63
CTX_PER_AGENT=163840
UBATCH_SIZE=2048
BATCH_SIZE=2048

# Projector and DSpark draft on the PRO 6000.
K31_MMPROJ_DEVICE=CUDA3
K31_DRAFT_DEVICE=CUDA3

# Mixed arena and the direct cold store.
K31_STRATA_MIXED_ARENA=1
K31_STRATA_TIER_B_STRIPES=6
K31_STRATA_DIRECT_FULL_SEEDS=1
# Raise to 32-48 once Astra 1 lands. The current engine reads 1 to 4 and takes any other value as 1.
K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER=4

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

# Arena reserves, policy 2. All four are given, so policy 2's 139,264-cell limit does not apply.
# Policy 2 also needs Fable mode and the headless marker (launch.sh refuses it without them); the teardown
# marker stays with the caller.
K31_STRATA_RESERVE_POLICY=2
K31_STRATA_RESERVE_GPU0_MB=2350
K31_STRATA_RESERVE_GPU1_MB=2190
K31_STRATA_RESERVE_GPU2_MB=2000
K31_STRATA_RESERVE_GPU3_MB=7000
K31_STRATA_FABLE_K1=1
K31_GPU_HEADLESS=1

# DSpark draft policy. In --regular mode launch.sh forces THINK 6, ANSWER 6 and MOE 0.15, the same values.
LLAMA_DSPARK_PHASE_ADAPT=0
LLAMA_DSPARK_THINK_MAX_K=6
LLAMA_DSPARK_ANSWER_MAX_K=6
LLAMA_DSPARK_MOE_COST_RATIO=0.15

# Host pin, cold payload cap, state codec and caches.
K31_STRATA_PAYLOAD_CAP_FROM_PIN=1
K31_STRATA_PIN_GIB=428
K31_KDA_STATE_CODEC=1
K31_STRATA_ADAPTIVE_CACHE=1
K31_STRATA_ADAPTIVE_PREFETCH=1
K31_STRATA_HOT_IQ2_V3=1
