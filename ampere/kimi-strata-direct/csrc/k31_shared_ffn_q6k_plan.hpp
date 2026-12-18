#pragma once
#include "k31_shared_ffn_q6k_cpu.hpp"

namespace k31_shexp {
inline int layer(const ggml_tensor *w, const char *suffix) {
    if (!w || strncmp(w->name,"blk.",4) || w->name[4] == '0') return -1;
    const char *p = w->name+4;
    int n = 0;
    while (*p >= '0' && *p <= '9') {
        n = n*10 + *p++ - '0';
        if (n > 92) return -1;
    }
    return n && !strcmp(p,suffix) ? n : -1;
}

inline bool matrix(const ggml_tensor *x, ggml_type type, int cols, int rows,
                   ggml_backend_buffer_type_t device) {
    return x && x->type == type && x->ne[0] == cols && x->ne[1] == rows &&
           x->ne[2] == 1 && x->ne[3] == 1 && x->data && !(uintptr_t(x->data)%16) &&
           x->buffer && x->buffer->buft == device && ggml_is_contiguous(x);
}

// Normal DFS expands up after gate*sigmoid. The existing SiTU option
// explicitly expands gate and up first. Never mutate the graph to match.
constexpr int span = 11;
inline bool match(Job &job, const ggml_cgraph *graph, int start, ggml_backend_buffer_type_t device) {
    if (!graph || !device || start < 0 || start > graph->n_nodes-span) return false;
    auto n = graph->nodes+start;
    if (n[0]->op != GGML_OP_MUL_MAT) return false;
    auto gate = n[0]->src[0], x = n[0]->src[1];
    int il = layer(gate,".ffn_gate_shexp.weight");
    if (il < 1 || !x || x->ne[1] < 1 || x->ne[1] > 8 ||
        !matrix(x,GGML_TYPE_F32,K,x->ne[1],device)) return false;
    int width = int(x->ne[1]);
    int u = n[1]->op == GGML_OP_MUL_MAT ? 1 : 6;
    auto up = n[u]->src[0];
    if (n[u]->op != GGML_OP_MUL_MAT || n[u]->src[1] != x ||
        layer(up,".ffn_up_shexp.weight") != il) return false;
    for (auto a : {gate,up}) {
        if (!matrix(a,GGML_TYPE_Q6_K,K,N,device) || a->op != GGML_OP_NONE || a->view_src ||
            ggml_backend_buffer_get_usage(a->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    }
    int idx[span];
    ggml_op ops[span];
    for (int i = 0; i < span; ++i) {
        auto t = n[i];
        if (t->view_src || !matrix(t,GGML_TYPE_F32,N,width,device)) return false;
        if (i == 0 || i == u)
            for (int p : t->op_params) if (p) return false;
        for (int s = 2; s < GGML_MAX_SRC; ++s) if (t->src[s]) return false;
        idx[i] = start+i;
        ops[i] = t->op;
    }
    auto scale = [&](int at, int from, float factor) {
        auto t = n[at];
        return t->op == GGML_OP_SCALE && t->src[0] == n[from] && !t->src[1] &&
               ggml_get_op_params_f32(t,0) == factor && ggml_get_op_params_f32(t,1) == 0.f;
    };
    auto unary = [&](int at, int from, ggml_unary_op op) {
        auto t = n[at];
        return t->op == GGML_OP_UNARY && t->src[0] == n[from] && !t->src[1] && ggml_get_unary_op(t) == op;
    };
    auto mul = [&](int at, int a, int b) {
        return n[at]->op == GGML_OP_MUL && n[at]->src[0] == n[a] && n[at]->src[1] == n[b];
    };
    int a = u == 1 ? 2 : 1;
    if (!scale(a,0,0.25f) || !unary(a+1,a,GGML_UNARY_OP_TANH) || !scale(a+2,a+1,4.f) ||
        !unary(a+3,0,GGML_UNARY_OP_SIGMOID) || !mul(a+4,a+2,a+3) ||
        !scale(7,u,1.f/25.f) || !unary(8,7,GGML_UNARY_OP_TANH) ||
        !scale(9,8,25.f) || !mul(10,a+4,9)) return false;
    if (!ggml_can_fuse_subgraph_ext(graph,idx,span,ops,idx+10,1)) return false;
    job = {width,(const float *)x->data,(const Q6 *)gate->data,(const Q6 *)up->data,
           nullptr,(float *)n[10]->data,ggml_nbytes(x),ggml_nbytes(gate),ggml_nbytes(up),
           width*K/32*sizeof(Q8),ggml_nbytes(n[10])};
    return true;
}
} // namespace k31_shexp
