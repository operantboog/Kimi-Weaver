#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_tensor ggml_tensor;

// In-process ABI mirrored in patch 0007. The callee copies the packet synchronously.
// Row 0 is the committed anchor (both probabilities 1), followed by the draft rows.
// step_prob is conditional on prefix survival; unused rows and flags are zero.
struct k31_draft_conf_packet {
    uint64_t process_nonce;
    uint64_t verify_gen;
    uint32_t owner_tid;
    int32_t slot_id;
    int32_t n_rows;
    uint32_t flags;
    float cum_prob[8];
    float step_prob[8];
};

struct k31_draft_conf_stats {
    uint64_t published;
    uint64_t layer_consumed;
    uint64_t rejected_disabled;
    uint64_t rejected_tid;
    uint64_t rejected_shape;
    uint64_t rejected_stale;
    uint64_t complete_92l_steps;
};

void k31_strata_publish_draft_conf(const struct k31_draft_conf_packet * pkt);
void k31_strata_clear_draft_conf(uint64_t process_nonce, int32_t slot_id);
void k31_strata_get_draft_conf_stats(struct k31_draft_conf_stats * out);

// Prompt and verify share the same argument layout. The graph binds its phase by magic.
#ifdef __cplusplus
static constexpr uint64_t K31_STRATA_ABI_MAGIC_V10 = 0x4b3331535452563aULL; // "K31STRV:"
static constexpr uint64_t K31_STRATA_ABI_MAGIC_V12_PROMPT = 0x4b3331535452563cULL;
#else
#include <stdbool.h>
#define K31_STRATA_ABI_MAGIC_V10 UINT64_C(0x4b3331535452563a)
#define K31_STRATA_ABI_MAGIC_V12_PROMPT UINT64_C(0x4b3331535452563c)
#endif

struct k31_strata_layer_args {
    uint64_t            abi_magic;
    int32_t             il;
    int32_t             n_expert;
    int32_t             n_expert_used;
    float               situ_beta;
    float               situ_linear_beta;
    float               weights_scale;
    int32_t             weights_norm;
    const ggml_tensor * gate_exps;
    const ggml_tensor * up_exps;
    const ggml_tensor * down_exps;
    const ggml_tensor * exp_probs_b;
};

// Returns true if K31_STRATA_MOE=1 is enabled and tensors match Kimi K3.1 IQ2_XXS LatentMoE layout
bool k31_strata_is_enabled(
    const ggml_tensor * gate_exps,
    const ggml_tensor * up_exps,
    const ggml_tensor * down_exps);

// CPU ggml_custom3_op_t callback (also serves as ABI callback identity for ggml-cuda):
// dst = [3584, n_tokens], a = routed_in [3584, n_tokens],
// b = logits [616, n_seq_tokens, n_seqs], c = exp_probs_b [616]
void k31_strata_moe_custom_op(
    ggml_tensor       * dst,
    const ggml_tensor * routed_in,
    const ggml_tensor * logits,
    const ggml_tensor * exp_probs_b,
    int                 ith,
    int                 nth,
    void              * userdata);

// Pure-GPU CUDA backend custom-op entrypoint (invoked directly by ggml-cuda on cuda_ctx.device / stream):
bool k31_strata_moe_cuda_op(
    int           owner_dev,
    void        * owner_stream,
    ggml_tensor * dst);

// WP4-S6 lockstep multi-rank Tensor-Parallel CUDA custom-op entrypoint:
bool k31_strata_moe_cuda_tp_op(
    int                  n_ranks,
    const int          * phys_devs,
    void * const       * streams,
    ggml_tensor * const* dsts);

// Explicit test-only reset & knob/telemetry hooks:
uint64_t k31_strata_get_prof_calls(void);
void     k31_strata_reset_for_test(void);
void     k31_strata_reload_knobs_for_test(void);
int      k31_strata_last_cpu_misses_for_test(void);
int      k31_strata_last_gpu_misses_for_test(void);

#ifdef __cplusplus
}
#endif
