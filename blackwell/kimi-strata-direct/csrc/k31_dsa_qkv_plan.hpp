#pragma once
#include "k31_dsa_qkv_cpu.hpp"

namespace k31_dsa {
constexpr size_t stage = (total-nk)*8*sizeof(float);
constexpr size_t workspace = stage + K/32*8*sizeof(Q8);
static_assert(workspace == 526336);
constexpr int order[] = {Key,Q,KV,Score,Gate};
constexpr const char *suffix[] = {".attn_q_a.weight",".attn_kv_a_mqa.weight",".attn_gate.weight",
                                  ".indexer.attn_k.weight",".indexer.proj.weight"};

inline int identify(const char *name, int &layer) {
    if (strncmp(name,"blk.",4)) return -1;
    const char *p = name+4;
    int l = 0;
    if (*p == '0') return -1;
    while (*p >= '0' && *p <= '9') {
        l = l*10 + *p++ - '0';
        if (l > 92) return -1;
    }
    if (l != 92 && l%4 != 3) return -1;
    for (int i = 0; i < Count; ++i)
        if (!strcmp(p,suffix[i])) { layer = l; return i; }
    return -1;
}

inline bool matrix(const ggml_tensor *t, ggml_type type, int n, int m,
                   ggml_backend_buffer_type_t device) {
    return t && t->type == type && t->ne[0] == n && t->ne[1] == m &&
           t->ne[2] == 1 && t->ne[3] == 1 && t->data && !(uintptr_t(t->data)%16) &&
           t->buffer && t->buffer->buft == device && ggml_is_contiguous(t);
}

struct Plan {
    Job job{};
    int index[Count]{};
    int next = Count;
    bool pending() const { return next < Count; }

    bool bind(unsigned char *p) {
        if (!p || uintptr_t(p)%16 || uintptr_t(p) > UINTPTR_MAX-workspace) return false;
        for (int s = 0; s < Count; ++s) {
            const auto a = uintptr_t(job.out[s]);
            if (a < uintptr_t(p)+workspace && uintptr_t(p) < a+job.output_bytes[s]) return false;
        }
        job.pack = reinterpret_cast<Q8 *>(p+stage);
        job.pack_bytes = job.width*K/32*sizeof(Q8);
        for (int s = 0; s < Count; ++s) if (s != Key) {
            job.out[s] = reinterpret_cast<float *>(p);
            p += job.output_bytes[s];
        }
        return valid(job);
    }
};

// Require the actual cache-first DFS. Interleaved q_b depends on qr and
// must stay in the graph. A future output may reuse a dead graph address.
inline bool collect(Plan &out, const ggml_cgraph *g, int start, ggml_backend_buffer_type_t device) {
    Plan p;
    const ggml_tensor *root = nullptr;
    int layer = -1, count = 0;
    for (int i = start; i < g->n_nodes; ++i) {
        const auto *y = g->nodes[i];
        if (y->op == GGML_OP_CUSTOM || y->op == GGML_OP_MAP_CUSTOM1 ||
            y->op == GGML_OP_MAP_CUSTOM2 || y->op == GGML_OP_MAP_CUSTOM3) return false;
        const auto *w = y->src[0];
        int l = -1;
        int s = y->op == GGML_OP_MUL_MAT && w ? identify(w->name,l) : -1;
        if (s < 0) {
            if (!count) return false;
            continue;
        }
        const auto *x = y->src[1];
        if (s != order[count] || !x || x->ne[1] < 1 || x->ne[1] > 8 ||
            !(y->flags & GGML_TENSOR_FLAG_COMPUTE) || y->view_src ||
            w->op != GGML_OP_NONE || w->view_src || !matrix(x,GGML_TYPE_F32,K,x->ne[1],device) ||
            !matrix(w,s < Key ? GGML_TYPE_Q6_K : s == Key ? GGML_TYPE_BF16 : GGML_TYPE_F32,K,rows[s],device) ||
            !matrix(y,GGML_TYPE_F32,rows[s],x->ne[1],device) ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
        for (int a : y->op_params) if (a) return false;
        for (int a = 2; a < GGML_MAX_SRC; ++a) if (y->src[a]) return false;
        if (!count) {
            root = x;
            layer = l;
            p.job.width = int(x->ne[1]);
            p.job.x = (const float *)x->data;
            p.job.input_bytes = ggml_nbytes(x);
        }
        if (x != root || l != layer) return false;
        p.job.weight[s] = w->data;
        p.job.weight_bytes[s] = ggml_nbytes(w);
        p.job.output_bytes[s] = ggml_nbytes(y);
        p.job.out[s] = (float *)y->data;
        p.index[count++] = i;
        if (count == Count) {
            // Never allow publication to overwrite any immutable matrix or the shared input.
            for (int a = 0; a < Count; ++a) {
                uintptr_t dst = uintptr_t(p.job.out[a]);
                size_t bytes = p.job.output_bytes[a];
                if (dst+bytes <= dst) return false;
                for (int b = 0; b <= Count; ++b) {
                    uintptr_t src = uintptr_t(b == Count ? (const void *)p.job.x : p.job.weight[b]);
                    size_t len = b == Count ? p.job.input_bytes : p.job.weight_bytes[b];
                    if (dst < src+len && src < dst+bytes) return false;
                }
            }
            p.next = 1;
            out = p;
            return true;
        }
    }
    return false;
}
} // namespace k31_dsa
