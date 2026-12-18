#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include "k31_situ_cpu.hpp"

// Host-testable graph matcher and buffer validator for Kimi K3.1 SiTU fusion.
// Strictly default-off: requires literal K31_SITU_FUSED=1.
// Matches both:
//   - 9-node Kimi viewless SiTU chain (after pre-expanding gate and up)
//   - 10-node legacy Inkling 2 SiTU chain (with GGML_OP_VIEW at slot i + 5)
namespace k31_situ {

struct Match {
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    ggml_tensor       * dst  = nullptr;
    int                 idxs[9]{};
    int                 node_count      = 0;
    bool                has_up_view     = false;
    bool                use_kimi_kernel = false;
    float               beta            = 0.0f;
    float               linear_beta     = 0.0f;
    float               s[4]{};
    float               b[4]{};
};

struct Plan {
    Match match{};
    Job   job{};
    bool  contiguous = false;
};

inline bool canonical_kimi_params(
        const float s[4], const float b[4],
        float & beta, float & linear_beta) {
    for (int k = 0; k < 4; ++k) {
        if (!std::isfinite(s[k]) || !std::isfinite(b[k]) || b[k] != 0.0f) {
            return false;
        }
    }
    if (s[1] <= 0.0f || s[3] <= 0.0f) {
        return false;
    }
    const float inv_beta = 1.0f / s[1];
    const float inv_lin  = 1.0f / s[3];
    if (!std::isfinite(inv_beta) || !std::isfinite(inv_lin)) {
        return false;
    }
    if (s[0] != inv_beta || s[2] != inv_lin) {
        return false;
    }
    beta        = s[1];
    linear_beta = s[3];
    return true;
}

// Topology + parameter + subgraph-exclusivity matcher (valid both before and after
// graph allocation, so it can be shared between alloc-dep setup and execution).
inline bool match_topology(Match & out, const ggml_cgraph * cgraph, int i, const char * flag) {
    if (enabled(flag) != 1 || !cgraph || !cgraph->nodes || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }
    if (!cgraph->nodes[i] || cgraph->nodes[i]->op != GGML_OP_SCALE) {
        return false;
    }

    const bool has_up_view = (i + 5 < cgraph->n_nodes && cgraph->nodes[i + 5] &&
                              cgraph->nodes[i + 5]->op == GGML_OP_VIEW);
    const int u0 = has_up_view ? 6 : 5;
    const int n  = has_up_view ? 10 : 9;
    if (i + n > cgraph->n_nodes) {
        return false;
    }

    static constexpr ggml_op ops_ext[9] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    const int idxs[9] = {
        i, i + 1, i + 2, i + 3, i + 4,
        i + u0, i + u0 + 1, i + u0 + 2, i + u0 + 3,
    };

    for (int k = 0; k < 9; ++k) {
        const ggml_tensor * t = cgraph->nodes[idxs[k]];
        if (!t || t->op != ops_ext[k]) {
            return false;
        }
    }

    ggml_tensor ** nd   = cgraph->nodes + i;
    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = has_up_view ? nd[5] : nd[u0]->src[0];
    ggml_tensor       * dst  = nd[n - 1];
    if (!gate || !up || !dst) {
        return false;
    }

    for (int k = 0; k < 9; ++k) {
        if (gate == cgraph->nodes[idxs[k]] || up == cgraph->nodes[idxs[k]]) {
            return false;
        }
    }

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1])      != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(nd[3])      != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[u0 + 1]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0]      != nd[0] ||
        nd[2]->src[0]      != nd[1] ||
        nd[3]->src[0]      != gate ||
        !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[u0]->src[0]     != up ||
        nd[u0 + 1]->src[0] != nd[u0] ||
        nd[u0 + 2]->src[0] != nd[u0 + 1] ||
        !is_mul_of(dst, nd[4], nd[u0 + 2])) {
        return false;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, dst) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    for (int d = 0; d < 4; ++d) {
        if (gate->ne[d] <= 0) {
            return false;
        }
    }
    for (int d = 1; d < 4; ++d) {
        if ((gate->nb[d] % sizeof(float)) != 0 || (up->nb[d] % sizeof(float)) != 0) {
            return false;
        }
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0],      0),
        ggml_get_op_params_f32(nd[2],      0),
        ggml_get_op_params_f32(nd[u0],     0),
        ggml_get_op_params_f32(nd[u0 + 2], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0],      1),
        ggml_get_op_params_f32(nd[2],      1),
        ggml_get_op_params_f32(nd[u0],     1),
        ggml_get_op_params_f32(nd[u0 + 2], 1),
    };
    for (int k = 0; k < 4; ++k) {
        if (!std::isfinite(s[k]) || !std::isfinite(b[k])) {
            return false;
        }
    }

    float beta        = 0.0f;
    float linear_beta = 0.0f;
    const bool kimi_params = canonical_kimi_params(s, b, beta, linear_beta);
    if (!has_up_view && !kimi_params) {
        return false;
    }

    const int out_idx = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out_idx, 1)) {
        return false;
    }

    Match m{};
    m.gate            = gate;
    m.up              = up;
    m.dst             = dst;
    for (int k = 0; k < 9; ++k) {
        m.idxs[k] = idxs[k];
    }
    m.node_count      = n;
    m.has_up_view     = has_up_view;
    m.use_kimi_kernel = kimi_params;
    m.beta            = beta;
    m.linear_beta     = linear_beta;
    for (int k = 0; k < 4; ++k) {
        m.s[k] = s[k];
        m.b[k] = b[k];
    }
    out = m;
    return true;
}

// Full runtime collector: checks topology, allocated pointers, stride bounds,
// and explicit dst/input anti-aliasing via k31_situ::valid().
inline bool collect(Plan & out, const ggml_cgraph * cgraph, int i, const char * flag) {
    Match m{};
    if (!match_topology(m, cgraph, i, flag)) {
        return false;
    }
    if (!m.gate->data || !m.up->data || !m.dst->data) {
        return false;
    }

    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    int64_t g_s[3]{}, u_s[3]{};
    for (int d = 0; d < 3; ++d) {
        const uint64_t gs = static_cast<uint64_t>(m.gate->nb[d + 1] / sizeof(float));
        const uint64_t us = static_cast<uint64_t>(m.up->nb[d + 1] / sizeof(float));
        if (gs > max_i64 || us > max_i64) {
            return false;
        }
        g_s[d] = static_cast<int64_t>(gs);
        u_s[d] = static_cast<int64_t>(us);
    }

    size_t g_need = 0, u_need = 0;
    if (!detail::strided_span_bytes(
            m.gate->ne[0], m.gate->ne[1], m.gate->ne[2], m.gate->ne[3],
            g_s[0], g_s[1], g_s[2], g_need) ||
        !detail::strided_span_bytes(
            m.up->ne[0], m.up->ne[1], m.up->ne[2], m.up->ne[3],
            u_s[0], u_s[1], u_s[2], u_need)) {
        return false;
    }

    uint64_t r12 = 0, nrows = 0, n_total = 0, d_need_u64 = 0;
    if (!detail::mul_u64_checked(static_cast<uint64_t>(m.dst->ne[1]), static_cast<uint64_t>(m.dst->ne[2]), r12) ||
        !detail::mul_u64_checked(r12, static_cast<uint64_t>(m.dst->ne[3]), nrows) ||
        !detail::mul_u64_checked(nrows, static_cast<uint64_t>(m.dst->ne[0]), n_total) ||
        !detail::mul_u64_checked(n_total, sizeof(float), d_need_u64) ||
        d_need_u64 > std::numeric_limits<size_t>::max()) {
        return false;
    }

    Job j{};
    j.gate        = static_cast<const float *>(m.gate->data);
    j.up          = static_cast<const float *>(m.up->data);
    j.dst         = static_cast<float *>(m.dst->data);
    j.ne0         = m.gate->ne[0];
    j.ne1         = m.gate->ne[1];
    j.ne2         = m.gate->ne[2];
    j.ne3         = m.gate->ne[3];
    j.g_s1        = g_s[0];
    j.g_s2        = g_s[1];
    j.g_s3        = g_s[2];
    j.u_s1        = u_s[0];
    j.u_s2        = u_s[1];
    j.u_s3        = u_s[2];
    j.gate_bytes  = g_need;
    j.up_bytes    = u_need;
    j.dst_bytes   = static_cast<size_t>(d_need_u64);
    j.beta        = m.use_kimi_kernel ? m.beta : DEFAULT_BETA;
    j.linear_beta = m.use_kimi_kernel ? m.linear_beta : DEFAULT_LINEAR_BETA;

    if (!valid(j)) {
        return false;
    }

    const bool contig = is_contiguous(j);
    if ((!m.use_kimi_kernel || !contig) &&
        (j.ne0 > 0x7fffffffll || j.ne1 > 0x7fffffffll || j.ne2 > 0x7fffffffll)) {
        return false;
    }

    Plan p{};
    p.match      = m;
    p.job        = j;
    p.contiguous = contig;
    out = p;
    return true;
}

}  // namespace k31_situ
