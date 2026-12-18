#pragma once
#include "k31-kda-6proj-probe.hpp"
#include "k31_kda_6proj_cpu.hpp"

namespace k31_kda6 {
// GGML may recycle output storage between sites. Only the first projection
// writes directly. The other five become visible in graph order.
constexpr size_t stage_bytes = 8 * total * sizeof(float);
constexpr size_t workspace = stage_bytes + 8 * groups * sizeof(Q8) + sizeof(unsigned);
static_assert(workspace == 1644548);

struct Plan {
    Job job{};
    int index[sites]{};
    int site[sites]{};
    int next = sites;

    bool pending() const { return next < sites; }

    bool bind(void *base) {
        auto *p = static_cast<unsigned char *>(base);
        if (!p) return false;
        for (int s = 0; s < sites; ++s) {
            if (s != site[0]) job.view[s].y = reinterpret_cast<float *>(p);
            p += job.view[s].output_bytes;
        }
        job.scratch = reinterpret_cast<Q8 *>(static_cast<unsigned char *>(base) + stage_bytes);
        job.scratch_bytes = job.width * groups * sizeof(Q8);
        job.error = reinterpret_cast<unsigned *>(job.scratch + job.width * groups);
        return valid(job);
    }
};

// Require identical producers, allowing the exact reshape chain used by
// ssm_g. Address equality alone cannot distinguish recycled activations.
inline const ggml_tensor * producer(const ggml_tensor *x) {
    while (x && x->op == GGML_OP_RESHAPE) {
        if (x->view_offs || !x->src[0] || x->data != x->src[0]->data) return nullptr;
        x = x->src[0];
    }
    return x;
}

inline bool matrix(const ggml_tensor *t, ggml_type type, int n, int m,
                   ggml_backend_buffer_type_t device) {
    return t && t->data && t->type == type && t->ne[0] == n && t->ne[1] == m &&
           t->ne[2] == 1 && t->ne[3] == 1 && t->buffer && t->buffer->buft == device &&
           ggml_is_contiguous(t);
}

inline bool collect(Plan &out, const ggml_cgraph *graph, int first,
                    ggml_backend_buffer_type_t device) {
    using namespace k31_kda_6proj_probe;
    Plan p{};
    const ggml_tensor *root = nullptr;
    int layer = -1, count = 0;
    for (int i = first; i < graph->n_nodes; ++i) {
        const auto *y = graph->nodes[i];
        if (y->op == GGML_OP_CUSTOM || y->op == GGML_OP_MAP_CUSTOM3) return false;
        const auto *w = y->src[0];
        int l;
        k31_kda_6proj_probe::Site id;
        if (y->op != GGML_OP_MUL_MAT || !w || !match_weight_name(w->name, l, id)) {
            if (!count) return false;
            continue;
        }
        const auto *x = y->src[1];
        const int s = int(id);
        if (!x || x->ne[1] < 1 || x->ne[1] > 8 || p.job.view[s].w ||
            !(y->flags & GGML_TENSOR_FLAG_COMPUTE) || y->view_src || y->op_params[0] ||
            w->op != GGML_OP_NONE || !matrix(w, GGML_TYPE_Q4_K, K, rows[s], device) ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !matrix(x, GGML_TYPE_F32, K, x->ne[1], device) ||
            !matrix(y, GGML_TYPE_F32, rows[s], x->ne[1], device)) return false;
        for (int j = 2; j < GGML_MAX_SRC; ++j) if (y->src[j]) return false;
        if (!count) {
            root = producer(x);
            layer = l;
            p.job.x = static_cast<const float *>(x->data);
            p.job.input_bytes = ggml_nbytes(x);
            p.job.width = int(x->ne[1]);
            p.job.cols = K;
        }
        if (!root || root != producer(x) || layer != l || p.job.x != x->data ||
            p.job.width != x->ne[1]) return false;
        p.job.view[s] = {static_cast<const Q4 *>(w->data), static_cast<float *>(y->data),
                         ggml_nbytes(w), ggml_nbytes(y), rows[s]};
        p.index[count] = i;
        p.site[count++] = s;
        if (count == sites) {
            p.next = 1;
            out = p;
            return true;
        }
    }
    return false;
}
} // namespace k31_kda6
