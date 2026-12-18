#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "k31_res_mix_cpu.hpp"

// Graph-level matcher and plan builder for Kimi-K3.1 cross-layer residual attention
// (src/models/kimi-k31.cpp:314-355, res_mix).
//
// Supports both:
//   1. Cached-norm path (LLAMA_KIMI_FAST_RES_NORM=1, 15 nodes: 3-node sc_src prefix + 12-node tail)
//   2. Uncached-norm path (16 nodes: 4-node sc_src prefix starting at RMS_NORM + 12-node tail)
// And both node schedules:
//   - Contiguous (sc_cur_rms immediately follows sc_src_2d)
//   - Split (sc_src prefix hoisted before cur's producer subgraph by ggml_build_forward_expand,
//     with intervening-write non-overlap verified against src, src_norm, and score_w)
// And both tail orderings:
//   - GGML DFS post-order:     v_src -> p_src -> hc_pre -> v_cur -> p_cur -> mul_cur -> out
//   - Source-declaration order: v_src -> p_src -> v_cur -> p_cur -> hc_pre -> mul_cur -> out
namespace k31_resmix {

constexpr int kMaxSplitSpan = 4096;

enum class FallbackReason : int {
    none = 0,
    not_candidate,
    topology,
    op_param,
    probs_output,
    external_use,
    type,
    shape,
    stride_align,
    device,
    alias,
    intervening_overlap,
    pending_full,
};

struct Match {
    const ggml_tensor * src          = nullptr;
    const ggml_tensor * src_norm     = nullptr;
    const ggml_tensor * cur          = nullptr;
    const ggml_tensor * score_w      = nullptr;
    ggml_tensor *       out          = nullptr;
    float               eps          = 0.0f;
    int                 prefix_idx   = -1;
    int                 prefix_len   = 0;
    int                 tail_idx     = -1;
    bool                is_bf16      = false;
    bool                is_split     = false;
    bool                has_src_norm = false;
};

namespace plan_detail {

inline bool no_extra_srcs(const ggml_tensor * t, int used_count) {
    for (int j = used_count; j < GGML_MAX_SRC; ++j) {
        if (t->src[j] != nullptr) {
            return false;
        }
    }
    return true;
}

inline bool is_pure_view_op(ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

inline bool has_shape(const ggml_tensor * t, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
    return t != nullptr && t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && t->ne[3] == n3;
}

inline bool make_span(const ggml_tensor * t, detail::Span & out) {
    if (!t || !t->data) {
        return false;
    }
    const size_t bytes = ggml_nbytes(t);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(t->data);
    if (bytes == 0u || addr > (std::numeric_limits<uintptr_t>::max)() - bytes) {
        return false;
    }
    out = detail::Span{addr, addr + bytes, false};
    return true;
}

inline bool tensor_overlaps_any(const ggml_tensor * t, const detail::Span * spans, int n_spans) {
    detail::Span s{};
    if (!make_span(t, s)) {
        return false;
    }
    for (int i = 0; i < n_spans; ++i) {
        if (detail::spans_overlap(s, spans[i])) {
            return true;
        }
    }
    return false;
}

inline bool on_device(const ggml_tensor * t, ggml_backend_buffer_type_t device) {
    return t != nullptr && t->data != nullptr && t->buffer != nullptr && t->buffer->buft == device;
}

} // namespace plan_detail

template <typename T>
inline bool build_plan(const Match & m, uint32_t * error_buf, Plan<T> & p) {
    static_assert(std::is_same<T, float>::value || std::is_same<T, uint16_t>::value,
                  "k31_resmix::Plan<T> supports float (FP32) and uint16_t (BF16) only");
    if (!m.src || !m.cur || !m.score_w || !m.out || !error_buf) {
        return false;
    }
    const size_t elem = sizeof(T);
    p = Plan<T>{};
    p.src            = static_cast<const T *>(m.src->data);
    p.src_norm       = m.src_norm ? static_cast<const T *>(m.src_norm->data) : nullptr;
    p.cur            = static_cast<const T *>(m.cur->data);
    p.score_w        = static_cast<const float *>(m.score_w->data);
    p.out            = static_cast<T *>(m.out->data);
    p.error          = error_buf;
    p.src_bytes      = ggml_nbytes(m.src);
    p.src_norm_bytes = m.src_norm ? ggml_nbytes(m.src_norm) : 0u;
    p.cur_bytes      = ggml_nbytes(m.cur);
    p.score_w_bytes  = ggml_nbytes(m.score_w);
    p.out_bytes      = ggml_nbytes(m.out);
    p.error_bytes    = static_cast<size_t>(m.cur->ne[1]) * sizeof(uint32_t);
    p.src_s1         = m.src->nb[1] / elem;
    p.src_s2         = m.src->nb[2] / elem;
    p.src_norm_s1    = m.src_norm ? (m.src_norm->nb[1] / elem) : 0u;
    p.src_norm_s2    = m.src_norm ? (m.src_norm->nb[2] / elem) : 0u;
    p.cur_s1         = m.cur->nb[1] / elem;
    p.out_s1         = m.out->nb[1] / elem;
    p.eps            = m.eps;
    p.cols           = static_cast<int>(m.cur->ne[0]);
    p.depth          = static_cast<int>(m.src->ne[1]);
    p.width          = static_cast<int>(m.cur->ne[1]);
    return valid(p);
}

inline bool match_subgraph(const ggml_cgraph *        cgraph,
                           int                        prefix_idx,
                           ggml_backend_buffer_type_t device,
                           Match &                    match_out,
                           FallbackReason &           reason) {
    match_out = Match{};
    reason    = FallbackReason::not_candidate;

    if (!cgraph || prefix_idx < 0 || prefix_idx >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * first = cgraph->nodes[prefix_idx];
    if (!first) {
        return false;
    }

    const bool has_rms_src = (first->op == GGML_OP_RMS_NORM);
    if (!has_rms_src && first->op != GGML_OP_MUL) {
        return false;
    }

    const int prefix_len = has_rms_src ? 4 : 3;
    if (prefix_idx + prefix_len + 12 > cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * rms_src    = has_rms_src ? cgraph->nodes[prefix_idx] : nullptr;
    const ggml_tensor * sc_src_mul = cgraph->nodes[prefix_idx + (has_rms_src ? 1 : 0)];
    const ggml_tensor * sc_src_sum = cgraph->nodes[prefix_idx + (has_rms_src ? 2 : 1)];
    const ggml_tensor * sc_src_2d  = cgraph->nodes[prefix_idx + (has_rms_src ? 3 : 2)];

    if (!sc_src_mul || !sc_src_sum || !sc_src_2d ||
        sc_src_mul->op != GGML_OP_MUL ||
        sc_src_sum->op != GGML_OP_SUM_ROWS ||
        sc_src_2d->op  != GGML_OP_RESHAPE) {
        return false;
    }

    if (sc_src_sum->src[0] != sc_src_mul || !plan_detail::no_extra_srcs(sc_src_sum, 1) ||
        sc_src_2d->src[0]  != sc_src_sum || !plan_detail::no_extra_srcs(sc_src_2d, 1) ||
        !plan_detail::no_extra_srcs(sc_src_mul, 2)) {
        return false;
    }
    if (has_rms_src &&
        (sc_src_mul->src[0] != rms_src && sc_src_mul->src[1] != rms_src)) {
        return false;
    }

    // Locate the downstream CONCAT(sc_src_2d, sc_cur_sum) node: contiguous first, then split.
    int concat_idx = -1;
    const int contig_concat = prefix_idx + prefix_len + 3;
    if (contig_concat + 9 <= cgraph->n_nodes &&
        cgraph->nodes[contig_concat] &&
        cgraph->nodes[contig_concat]->op == GGML_OP_CONCAT &&
        cgraph->nodes[contig_concat]->src[0] == sc_src_2d) {
        concat_idx = contig_concat;
    } else {
        int scan_end = prefix_idx + prefix_len + 3 + kMaxSplitSpan;
        if (scan_end > cgraph->n_nodes - 8) {
            scan_end = cgraph->n_nodes - 8;
        }
        for (int c = contig_concat + 1; c < scan_end; ++c) {
            const ggml_tensor * cand = cgraph->nodes[c];
            if (cand && cand->op == GGML_OP_CONCAT && cand->src[0] == sc_src_2d) {
                concat_idx = c;
                break;
            }
        }
    }

    if (concat_idx < 0) {
        return false;
    }

    const int tail_idx = concat_idx - 3;
    if (tail_idx < prefix_idx + prefix_len || tail_idx + 12 > cgraph->n_nodes) {
        reason = FallbackReason::topology;
        return false;
    }

    ggml_tensor * const * nd = cgraph->nodes + tail_idx;
    for (int k = 0; k < 12; ++k) {
        if (!nd[k]) {
            reason = FallbackReason::topology;
            return false;
        }
    }

    const ggml_tensor * sc_cur_rms = nd[0];
    const ggml_tensor * sc_cur_mul = nd[1];
    const ggml_tensor * sc_cur_sum = nd[2];
    const ggml_tensor * scores     = nd[3];
    const ggml_tensor * probs      = nd[4];
    const ggml_tensor * v_src      = nd[5];
    const ggml_tensor * p_src      = nd[6];
    const ggml_tensor * hc_pre     = nullptr;
    const ggml_tensor * v_cur      = nullptr;
    const ggml_tensor * p_cur      = nullptr;
    const ggml_tensor * mul_cur    = nd[10];
    ggml_tensor *       out        = nd[11];

    // If SOFT_MAX is not immediately after CONCAT, this is not a Kimi res_mix graph.
    if (probs->op != GGML_OP_SOFT_MAX) {
        return false;
    }

    reason = FallbackReason::topology;

    if (sc_cur_rms->op != GGML_OP_RMS_NORM ||
        sc_cur_mul->op != GGML_OP_MUL ||
        sc_cur_sum->op != GGML_OP_SUM_ROWS ||
        scores->op     != GGML_OP_CONCAT ||
        v_src->op      != GGML_OP_VIEW ||
        p_src->op      != GGML_OP_CONT ||
        mul_cur->op    != GGML_OP_MUL ||
        out->op        != GGML_OP_ADD) {
        return false;
    }

    if (nd[7]->op == GGML_OP_DSV4_HC_PRE && nd[8]->op == GGML_OP_VIEW && nd[9]->op == GGML_OP_CONT) {
        hc_pre = nd[7];
        v_cur  = nd[8];
        p_cur  = nd[9];
    } else if (nd[7]->op == GGML_OP_VIEW && nd[8]->op == GGML_OP_CONT && nd[9]->op == GGML_OP_DSV4_HC_PRE) {
        v_cur  = nd[7];
        p_cur  = nd[8];
        hc_pre = nd[9];
    } else {
        return false;
    }

    // Verify all internal edges and extract external inputs.
    if (!sc_cur_rms->src[0] || !plan_detail::no_extra_srcs(sc_cur_rms, 1) ||
        !plan_detail::no_extra_srcs(sc_cur_mul, 2) ||
        sc_cur_sum->src[0] != sc_cur_mul || !plan_detail::no_extra_srcs(sc_cur_sum, 1) ||
        scores->src[0] != sc_src_2d || scores->src[1] != sc_cur_sum || !plan_detail::no_extra_srcs(scores, 2) ||
        probs->src[0] != scores ||
        v_src->src[0] != probs || !plan_detail::no_extra_srcs(v_src, 1) ||
        p_src->src[0] != v_src || !plan_detail::no_extra_srcs(p_src, 1) ||
        v_cur->src[0] != probs || !plan_detail::no_extra_srcs(v_cur, 1) ||
        p_cur->src[0] != v_cur || !plan_detail::no_extra_srcs(p_cur, 1) ||
        !hc_pre->src[0] || hc_pre->src[1] != p_src || !plan_detail::no_extra_srcs(hc_pre, 2) ||
        !plan_detail::no_extra_srcs(mul_cur, 2) ||
        !plan_detail::no_extra_srcs(out, 2)) {
        return false;
    }

    const ggml_tensor * cur = sc_cur_rms->src[0];
    const ggml_tensor * src = hc_pre->src[0];

    const ggml_tensor * score_w = nullptr;
    if (sc_cur_mul->src[0] == sc_cur_rms) {
        score_w = sc_cur_mul->src[1];
    } else if (sc_cur_mul->src[1] == sc_cur_rms) {
        score_w = sc_cur_mul->src[0];
    } else {
        return false;
    }
    if (!score_w) {
        return false;
    }

    const ggml_tensor * sc_src_in = nullptr;
    if (sc_src_mul->src[0] == score_w) {
        sc_src_in = sc_src_mul->src[1];
    } else if (sc_src_mul->src[1] == score_w) {
        sc_src_in = sc_src_mul->src[0];
    } else {
        return false;
    }
    if (!sc_src_in) {
        return false;
    }

    const ggml_tensor * src_norm = nullptr;
    if (has_rms_src) {
        if (sc_src_in != rms_src || !plan_detail::no_extra_srcs(rms_src, 1) || rms_src->src[0] != src) {
            return false;
        }
    } else {
        src_norm = sc_src_in;
    }

    if (!((mul_cur->src[0] == cur && mul_cur->src[1] == p_cur) ||
          (mul_cur->src[0] == p_cur && mul_cur->src[1] == cur))) {
        return false;
    }
    if (!((out->src[0] == hc_pre && out->src[1] == mul_cur) ||
          (out->src[0] == mul_cur && out->src[1] == hc_pre))) {
        return false;
    }

    // Preserve cb(probs, "res_probs", il) debug hooks when probs is marked as an output tensor.
    if ((probs->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        reason = FallbackReason::probs_output;
        return false;
    }

    // Verify op_params, non-inplace semantics, and view slices.
    if (probs->src[1] != nullptr || probs->src[2] != nullptr || !plan_detail::no_extra_srcs(probs, 1) ||
        ggml_get_op_params_i32(scores, 0) != 0 ||
        ggml_get_op_params_f32(probs, 0) != 1.0f ||
        ggml_get_op_params_f32(probs, 1) != 0.0f ||
        ggml_get_op_params_f32(hc_pre, 0) != 1.0f ||
        ggml_get_op_params_i32(hc_pre, 1) != 0 ||
        sc_src_2d->view_offs != 0u ||
        sc_src_mul->view_src != nullptr ||
        sc_cur_rms->view_src != nullptr ||
        sc_cur_mul->view_src != nullptr ||
        probs->view_src != nullptr ||
        mul_cur->view_src != nullptr ||
        out->view_src != nullptr || out->view_offs != 0u ||
        (has_rms_src && rms_src->view_src != nullptr)) {
        reason = FallbackReason::op_param;
        return false;
    }

    const float eps = ggml_get_op_params_f32(sc_cur_rms, 0);
    if (!std::isfinite(eps) || eps < 0.0f) {
        reason = FallbackReason::op_param;
        return false;
    }
    if (has_rms_src && ggml_get_op_params_f32(rms_src, 0) != eps) {
        reason = FallbackReason::op_param;
        return false;
    }

    const int64_t K = src->ne[1];
    if (K < 1 || K > kMaxDepth) {
        reason = FallbackReason::shape;
        return false;
    }

    if (v_src->view_src != probs || v_src->view_offs != 0u ||
        v_src->nb[0] != probs->nb[0] || v_src->nb[1] != probs->nb[1] ||
        v_cur->view_src != probs || v_cur->view_offs != probs->nb[0] * static_cast<size_t>(K) ||
        v_cur->nb[0] != probs->nb[0] || v_cur->nb[1] != probs->nb[1]) {
        reason = FallbackReason::op_param;
        return false;
    }

    // Verify all subgraph nodes have compute flags and no external consumers of intermediates.
    int     idxs[16];
    ggml_op ops[16];
    int     n_sub = 0;
    for (int k = 0; k < prefix_len; ++k) {
        idxs[n_sub] = prefix_idx + k;
        ops[n_sub]  = cgraph->nodes[prefix_idx + k]->op;
        ++n_sub;
    }
    for (int k = 0; k < 12; ++k) {
        idxs[n_sub] = tail_idx + k;
        ops[n_sub]  = cgraph->nodes[tail_idx + k]->op;
        ++n_sub;
    }
    const int out_idx = tail_idx + 11;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, &out_idx, 1)) {
        reason = FallbackReason::external_use;
        return false;
    }

    // Verify data types.
    if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_BF16) {
        reason = FallbackReason::type;
        return false;
    }
    const bool is_bf16 = (src->type == GGML_TYPE_BF16);
    if (cur->type != src->type || out->type != src->type ||
        (src_norm && src_norm->type != src->type) ||
        score_w->type != GGML_TYPE_F32 ||
        sc_src_sum->type != GGML_TYPE_F32 || sc_src_2d->type != GGML_TYPE_F32 ||
        sc_cur_sum->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 ||
        probs->type != GGML_TYPE_F32 || v_src->type != GGML_TYPE_F32 ||
        p_src->type != GGML_TYPE_F32 || v_cur->type != GGML_TYPE_F32 ||
        p_cur->type != GGML_TYPE_F32) {
        reason = FallbackReason::type;
        return false;
    }
    if (!is_bf16) {
        if ((rms_src && rms_src->type != GGML_TYPE_F32) ||
            sc_src_mul->type != GGML_TYPE_F32 || sc_cur_rms->type != GGML_TYPE_F32 ||
            sc_cur_mul->type != GGML_TYPE_F32 || hc_pre->type != GGML_TYPE_F32 ||
            mul_cur->type != GGML_TYPE_F32) {
            reason = FallbackReason::type;
            return false;
        }
    }

    // Verify shapes.
    const int64_t D = cur->ne[0];
    const int64_t W = cur->ne[1];
    if (D < 4 || D > kMaxEmbd || (D % 4) != 0 || W < 1 || W > kMaxTokens) {
        reason = FallbackReason::shape;
        return false;
    }
    if (!plan_detail::has_shape(src, D, K, W, 1) ||
        (src_norm && !plan_detail::has_shape(src_norm, D, K, W, 1)) ||
        !plan_detail::has_shape(cur, D, W, 1, 1) ||
        !plan_detail::has_shape(out, D, W, 1, 1) ||
        !plan_detail::has_shape(score_w, D, 1, 1, 1) ||
        !plan_detail::has_shape(sc_src_sum, 1, K, W, 1) ||
        !plan_detail::has_shape(sc_src_2d, K, W, 1, 1) ||
        !plan_detail::has_shape(sc_cur_sum, 1, W, 1, 1) ||
        !plan_detail::has_shape(scores, K + 1, W, 1, 1) ||
        !plan_detail::has_shape(probs, K + 1, W, 1, 1) ||
        !plan_detail::has_shape(v_src, K, W, 1, 1) ||
        !plan_detail::has_shape(p_src, K, W, 1, 1) ||
        !plan_detail::has_shape(v_cur, 1, W, 1, 1) ||
        !plan_detail::has_shape(p_cur, 1, W, 1, 1) ||
        !plan_detail::has_shape(hc_pre, D, W, 1, 1) ||
        !plan_detail::has_shape(mul_cur, D, W, 1, 1)) {
        reason = FallbackReason::shape;
        return false;
    }

    // Verify CUDA device residency and non-null data pointers.
    if (!plan_detail::on_device(src, device) ||
        (src_norm && !plan_detail::on_device(src_norm, device)) ||
        !plan_detail::on_device(cur, device) ||
        !plan_detail::on_device(score_w, device) ||
        !plan_detail::on_device(out, device)) {
        reason = FallbackReason::device;
        return false;
    }

    // Verify contiguity, strides, and vector pointer alignment.
    const size_t elem      = is_bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t vec_bytes = 4u * elem;
    auto aligned = [](const void * ptr, size_t a) {
        return (reinterpret_cast<uintptr_t>(ptr) % a) == 0u;
    };
    if (!ggml_is_contiguous(score_w) || !ggml_is_contiguous(probs) ||
        src->nb[0] != elem || (src->nb[1] % vec_bytes) != 0u || (src->nb[2] % vec_bytes) != 0u ||
        (src_norm && (src_norm->nb[0] != elem || (src_norm->nb[1] % vec_bytes) != 0u ||
                      (src_norm->nb[2] % vec_bytes) != 0u)) ||
        cur->nb[0] != elem || (cur->nb[1] % vec_bytes) != 0u ||
        out->nb[0] != elem || (out->nb[1] % vec_bytes) != 0u ||
        !aligned(src->data, vec_bytes) ||
        (src_norm && !aligned(src_norm->data, vec_bytes)) ||
        !aligned(cur->data, vec_bytes) ||
        !aligned(out->data, vec_bytes) ||
        !aligned(score_w->data, 16u)) {
        reason = FallbackReason::stride_align;
        return false;
    }

    // Verify output does not alias any read tensor and Plan<T> passes full validation.
    detail::Span read_spans[4];
    int n_read = 0;
    if (!plan_detail::make_span(src, read_spans[n_read++]) ||
        (src_norm && !plan_detail::make_span(src_norm, read_spans[n_read++])) ||
        !plan_detail::make_span(score_w, read_spans[n_read++])) {
        reason = FallbackReason::alias;
        return false;
    }
    const int n_split_protected = n_read;
    if (!plan_detail::make_span(cur, read_spans[n_read++])) {
        reason = FallbackReason::alias;
        return false;
    }
    if (plan_detail::tensor_overlaps_any(out, read_spans, n_read)) {
        reason = FallbackReason::alias;
        return false;
    }

    // For split schedules (prefix hoisted before cur's producer subgraph), ensure no intervening
    // writer overwrites src, src_norm, or score_w before the fused kernel launches at tail_idx.
    const bool is_split = (tail_idx > prefix_idx + prefix_len);
    if (is_split) {
        for (int k = prefix_idx + prefix_len; k < tail_idx; ++k) {
            const ggml_tensor * mid = cgraph->nodes[k];
            if (!mid || mid->op == GGML_OP_NONE || plan_detail::is_pure_view_op(mid->op)) {
                continue;
            }
            if (plan_detail::tensor_overlaps_any(mid, read_spans, n_split_protected)) {
                reason = FallbackReason::intervening_overlap;
                return false;
            }
            if (mid->view_src &&
                plan_detail::tensor_overlaps_any(mid->view_src, read_spans, n_split_protected)) {
                reason = FallbackReason::intervening_overlap;
                return false;
            }
        }
    }

    Match m{};
    m.src          = src;
    m.src_norm     = src_norm;
    m.cur          = cur;
    m.score_w      = score_w;
    m.out          = out;
    m.eps          = eps;
    m.prefix_idx   = prefix_idx;
    m.prefix_len   = prefix_len;
    m.tail_idx     = tail_idx;
    m.is_bf16      = is_bf16;
    m.is_split     = is_split;
    m.has_src_norm = (src_norm != nullptr);

    // Validate Plan<T> invariants against a synthetic non-overlapping aligned status address.
    // Real device error_buf is validated again by build_plan() before launch.
    alignas(16) uint32_t dummy_err[kMaxTokens]{};
    const bool plan_ok = is_bf16
        ? [&]() { PlanBF16 p{}; return build_plan(m, dummy_err, p); }()
        : [&]() { PlanF32  p{}; return build_plan(m, dummy_err, p); }();
    if (!plan_ok) {
        reason = FallbackReason::alias;
        return false;
    }

    match_out = m;
    reason    = FallbackReason::none;
    return true;
}

} // namespace k31_resmix
