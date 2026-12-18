#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "k31_latent_router_cpu.hpp"

// Include after ggml-impl and ggml-backend-impl (or host test stand-ins).
namespace k31_latent {

constexpr float rms_eps = 1.e-5f;

inline int enabled(const char *s) {
    if (!s || !std::strcmp(s, "0")) return 0;
    return !std::strcmp(s, "1") ? 1 : -1;
}

inline size_t pack_blocks(int width, bool post) {
    return size_t(post ? latent / 32 : full / 32) * size_t(width);
}

using T = ggml_tensor;

inline const float *read_f32(const T *x) { return static_cast<const float *>(x->data); }
inline const Q6 *read_q6(const T *x) { return static_cast<const Q6 *>(x->data); }
inline float *write_f32(T *x) { return static_cast<float *>(x->data); }

inline int layer(const T *x, const char *suffix) {
    if (!x || x->op != GGML_OP_NONE || x->view_src ||
        (x->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 ||
        std::strncmp(x->name, "blk.", 4) != 0) {
        return -1;
    }
    const char *p = x->name + 4;
    if (*p < '0' || *p > '9' || (*p == '0' && p[1] != '.')) {
        return -1;
    }
    int n = 0;
    while (*p >= '0' && *p <= '9') {
        n = n * 10 + (*p++ - '0');
        if (n >= 93) return -1;
    }
    return std::strcmp(p, suffix) == 0 ? n : -1;
}

inline bool disjoint_spans(const void *const *ptr, const size_t *len, int count) {
    for (int i = 0; i < count; ++i) {
        const auto a = uintptr_t(ptr[i]);
        if (!a || (a % 16) != 0 || len[i] == 0 || a + len[i] <= a) {
            return false;
        }
        for (int h = 0; h < i; ++h) {
            const auto b = uintptr_t(ptr[h]);
            if (a < b + len[h] && b < a + len[i]) {
                return false;
            }
        }
    }
    return true;
}

struct Match {
    int skip = 0;
    int layer_idx = -1;
    Job job{};

    bool bind(Q8 *pack) {
        if (!pack || job.width < 1 || job.width > 8) return false;
        job.pack = pack;
        job.pack_bytes = pack_blocks(job.width, job.post) * sizeof(Q8);
        return valid(job);
    }
};

struct Graph {
    const ggml_cgraph *graph;
    ggml_backend_buffer_type_t device;
    int start;

    T *at(int k) const {
        return k >= 0 && k < graph->n_nodes - start ? graph->nodes[start + k] : nullptr;
    }

    bool tensor(const T *x, int64_t n0, int64_t n1, ggml_type type, size_t expected_bytes) const {
        return x && x->type == type &&
               x->ne[0] == n0 && x->ne[1] == n1 && x->ne[2] == 1 && x->ne[3] == 1 &&
               x->data && (uintptr_t(x->data) % 16) == 0 &&
               ggml_is_contiguous(x) &&
               ggml_nbytes(x) == expected_bytes &&
               device && x->buffer && x->buffer->buft == device;
    }

    bool node(int k, ggml_op op, const T *a, const T *b, bool is_output) const {
        const T *t = at(k);
        if (!t || !a || t->op != op || t->src[0] != a || t->src[1] != b ||
            !(t->flags & GGML_TENSOR_FLAG_COMPUTE) || t->view_src) {
            return false;
        }
        for (int s = 2; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) return false;
        }
        if (!is_output && ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                           ggml_node_get_use_count(graph, start + k) != 1)) {
            return false;
        }
        return true;
    }

    static bool mul_mat_params_ok(const T *mm, bool allow_src1_f32) {
        const int32_t acc = mm->op_params[0];
        if (acc != 0 && acc != int32_t(GGML_PREC_F32)) return false;
        if (mm->op_params[1] != 0 || mm->op_params[2] != 0) return false;
        const int32_t src1_prec = mm->op_params[3];
        if (src1_prec != 0 && !(allow_src1_f32 && src1_prec == int32_t(GGML_PREC_F32))) {
            return false;
        }
        for (int p = 4; p < int(sizeof(mm->op_params) / sizeof(mm->op_params[0])); ++p) {
            if (mm->op_params[p] != 0) return false;
        }
        return true;
    }

    bool match_pre(Match &m) const {
        T *down = at(0);
        T *gate = at(1);
        if (!down || !gate) return false;
        const T *w_down = down->src[0];
        const T *x = down->src[1];
        const T *w_gate = gate->src[0];
        const int l = layer(w_down, ".ffn_routed_down.weight");
        if (l < 0 || layer(w_gate, ".ffn_gate_inp.weight") != l ||
            !x || gate->src[1] != x || x->ne[1] < 1 || x->ne[1] > 8) {
            return false;
        }
        const int w = int(x->ne[1]);
        const size_t x_bytes = size_t(4) * size_t(full) * size_t(w);
        const size_t out_bytes = size_t(4) * size_t(latent) * size_t(w);
        const size_t log_bytes = size_t(4) * size_t(experts) * size_t(w);
        if (!node(0, GGML_OP_MUL_MAT, w_down, x, true) ||
            !node(1, GGML_OP_MUL_MAT, w_gate, x, true) ||
            !mul_mat_params_ok(down, false) ||
            !mul_mat_params_ok(gate, true) ||
            !tensor(x, full, w, GGML_TYPE_F32, x_bytes) ||
            !tensor(w_down, full, latent, GGML_TYPE_Q6_K, matrix_bytes) ||
            !tensor(w_gate, full, experts, GGML_TYPE_F32, router_bytes) ||
            !tensor(down, latent, w, GGML_TYPE_F32, out_bytes) ||
            !tensor(gate, experts, w, GGML_TYPE_F32, log_bytes)) {
            return false;
        }
        const void *ptr[] = {x->data, w_down->data, w_gate->data, down->data, gate->data};
        const size_t len[] = {x_bytes, matrix_bytes, router_bytes, out_bytes, log_bytes};
        if (!disjoint_spans(ptr, len, 5)) return false;

        m = Match{};
        m.skip = 1;
        m.layer_idx = l;
        m.job = Job{
            w, false,
            read_f32(x), read_q6(w_down), read_f32(w_gate),
            write_f32(down), write_f32(gate), nullptr,
            x_bytes, matrix_bytes, router_bytes, out_bytes, log_bytes, 0
        };
        return true;
    }

    bool match_post(Match &m) const {
        T *rms = at(0);
        T *mul = at(1);
        T *up = at(2);
        if (!rms || !mul || !up) return false;
        const T *x = rms->src[0];
        const T *norm_w = mul->src[1];
        const T *w_up = up->src[0];
        const int l = layer(norm_w, ".ffn_routed_norm.weight");
        if (l < 0 || layer(w_up, ".ffn_routed_up.weight") != l ||
            !x || x->ne[1] < 1 || x->ne[1] > 8) {
            return false;
        }
        const int w = int(x->ne[1]);
        const size_t x_bytes = size_t(4) * size_t(latent) * size_t(w);
        const size_t norm_bytes = size_t(4) * size_t(latent);
        const size_t out_bytes = size_t(4) * size_t(full) * size_t(w);
        if (!node(0, GGML_OP_RMS_NORM, x, nullptr, false) ||
            ggml_get_op_params_f32(rms, 0) != rms_eps ||
            !node(1, GGML_OP_MUL, rms, norm_w, false) ||
            !node(2, GGML_OP_MUL_MAT, w_up, mul, true) ||
            !mul_mat_params_ok(up, false) ||
            !tensor(x, latent, w, GGML_TYPE_F32, x_bytes) ||
            !tensor(rms, latent, w, GGML_TYPE_F32, x_bytes) ||
            !tensor(norm_w, latent, 1, GGML_TYPE_F32, norm_bytes) ||
            !tensor(mul, latent, w, GGML_TYPE_F32, x_bytes) ||
            !tensor(w_up, latent, full, GGML_TYPE_Q6_K, matrix_bytes) ||
            !tensor(up, full, w, GGML_TYPE_F32, out_bytes)) {
            return false;
        }
        const void *ptr[] = {x->data, w_up->data, norm_w->data, up->data};
        const size_t len[] = {x_bytes, matrix_bytes, norm_bytes, out_bytes};
        if (!disjoint_spans(ptr, len, 4)) return false;

        m = Match{};
        m.skip = 2;
        m.layer_idx = l;
        m.job = Job{
            w, true,
            read_f32(x), read_q6(w_up), read_f32(norm_w),
            write_f32(up), nullptr, nullptr,
            x_bytes, matrix_bytes, norm_bytes, out_bytes, 0, 0
        };
        return true;
    }

    bool match(Match &m) const {
        const T *first = at(0);
        if (!first) return false;
        switch (first->op) {
            case GGML_OP_MUL_MAT: return match_pre(m);
            case GGML_OP_RMS_NORM: return match_post(m);
            default: return false;
        }
    }
};

} // namespace k31_latent
