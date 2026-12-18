#pragma once
#include <cstring>
#include <initializer_list>
#include "k31_kda_tail_cpu.hpp"

// Include after ggml-impl, ggml-backend-impl and the six-projection plan.
namespace k31_tail {
inline int enabled(const char *s) {
    if (!s || !std::strcmp(s,"0")) return 0;
    return !std::strcmp(s,"1") ? 1 : -1;
}

using T = ggml_tensor;
inline const float *read(const T *x) { return static_cast<const float *>(x->data); }
inline float *write(T *x) { return static_cast<float *>(x->data); }

// Graph-level alias fence. Since #34030 the allocator can compute a node into
// the buffer of a view parent, so a fused write may land on a source that the
// launched work still reads. Ranges come from the tensors (data plus
// ggml_nbytes), not from job pointers and counts. As in res_mix and situ, any
// overlap falls back to stock GGML, with one exception from the kernels'
// contract: a write may cover exactly the range of a source that the writing
// thread reads at the same index before it writes (#34089 accepts sources
// read in full on the same grounds). Partial overlap always falls back.
struct Bytes {
    uintptr_t lo = 0, hi = 0;
    bool ok() const { return lo && hi > lo; }
};

inline Bytes bytes(const T *x) {
    if (!x || !x->data) return {};
    const size_t n = ggml_nbytes(x);
    const uintptr_t lo = reinterpret_cast<uintptr_t>(x->data);
    if (!n || lo > UINTPTR_MAX - n) return {};
    return {lo, lo + n};
}

enum class Alias { none, same, partial };
inline Alias relate(Bytes a, Bytes b) {
    if (a.hi <= b.lo || b.hi <= a.lo) return Alias::none;
    return a.lo == b.lo && a.hi == b.hi ? Alias::same : Alias::partial;
}

// A source of the launched work. `same` marks a source read only at the index
// being written, before the write, by the thread that writes it.
struct Read {
    const T *x;
    bool same = false;
};

inline bool fence(const T *w, std::initializer_list<Read> reads) {
    const Bytes out = bytes(w);
    if (!out.ok()) return false;
    for (const Read &r : reads) {
        const Bytes in = bytes(r.x);
        if (!in.ok()) return false;
        const Alias a = relate(out, in);
        if (a == Alias::partial || (a == Alias::same && !r.same)) return false;
    }
    return true;
}

inline int layer(const T *x, const char *suffix) {
    if (!x || x->op != GGML_OP_NONE || std::strncmp(x->name,"blk.",4)) return -1;
    const char *p = x->name+4;
    if (*p < '0' || *p > '9' || (*p == '0' && p[1] != '.')) return -1;
    int n = 0;
    while (*p >= '0' && *p <= '9') {
        n = n*10 + (*p++ - '0');
        if (n >= 93) return -1;
    }
    return std::strcmp(p,suffix) ? -1 : n;
}

struct Match {
    int skip = 0;
    bool consume = false;
    T *project = nullptr;
    // Set when the topology matched but the alias fence dropped a write.
    bool alias = false;
    Decay decay_job{};
    Norm norm_job{};
};

struct Graph {
    const ggml_cgraph *graph;
    ggml_backend_buffer_type_t device;
    const k31_kda6::Plan *plan;
    int start;

    T *at(int k) const {
        return k >= 0 && k < graph->n_nodes-start ? graph->nodes[start+k] : nullptr;
    }
    bool tensor(const T *x, int d, int h=1, int w=1, ggml_type type=GGML_TYPE_F32) const {
        return x && x->type == type && x->ne[0] == d && x->ne[1] == h && x->ne[2] == w &&
               x->ne[3] == 1 && x->data && !(uintptr_t(x->data)%16) && ggml_is_contiguous(x) &&
               device && x->buffer && x->buffer->buft == device;
    }
    bool node(int k, ggml_op op, const T *a, const T *b=nullptr, bool output=false) const {
        auto t = at(k);
        if (!t || !a || t->op != op || t->src[0] != a || t->src[1] != b ||
            !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) return false;
        for (int s = 2; s < GGML_MAX_SRC; ++s) if (t->src[s]) return false;
        if (!output && ((t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                        ggml_node_get_use_count(graph,start+k) != 1)) return false;
        if (op == GGML_OP_RESHAPE)
            return t->view_src && !t->view_offs && t->data == a->data && ggml_is_contiguous(a);
        return !t->view_src;
    }
    bool scale(int k, float f, bool output) const {
        return node(k,GGML_OP_SCALE,at(k-1),nullptr,output) &&
               ggml_get_op_params_f32(at(k),0) == f && ggml_get_op_params_f32(at(k),1) == 0.f;
    }
    bool sigmoid(int k, bool output=false) const {
        return node(k,GGML_OP_UNARY,at(k-1),nullptr,output) &&
               ggml_get_unary_op(at(k)) == GGML_UNARY_OP_SIGMOID;
    }
    int pending() const { return plan && plan->pending() ? plan->index[plan->next]-start : graph->n_nodes; }
    const float *staged(int offset, int site, int w) const {
        if (!plan || !plan->pending() || pending() != offset || plan->site[plan->next] != site ||
            plan->job.width != w) return nullptr;
        const auto &v = plan->job.view[site];
        return v.output_bytes == sizeof(float)*w*k31_kda6::rows[site] ? v.y : nullptr;
    }
    bool decay_match(Match &m) const {
        if (!at(6) || pending() <= 6) return false;
        const auto fb = at(0)->src[0], dt = at(0)->src[1], a = at(2)->src[0];
        const int l = layer(dt,".ssm_dt.bias");
        if (l < 0 || layer(a,".ssm_a") != l || !fb || fb->op != GGML_OP_MUL_MAT ||
            layer(fb->src[0],".ssm_f_b.weight") != l || fb->ne[1] < 1 || fb->ne[1] > 8) return false;
        const int w = int(fb->ne[1]);
        if (!tensor(fb,inner,w) || !tensor(dt,inner) || !tensor(a,heads) ||
            !node(0,GGML_OP_ADD,fb,dt) || !tensor(at(0),inner,w) ||
            !node(1,GGML_OP_RESHAPE,at(0)) || !node(2,GGML_OP_RESHAPE,a) || !tensor(at(2),1,heads) ||
            !node(3,GGML_OP_MUL,at(1),at(2)) || !scale(4,-1.f,false) || !sigmoid(5) ||
            !scale(6,bound,true)) return false;
        for (int k : {1,3,4,5,6}) if (!tensor(at(k),dim,heads,w)) return false;
        // Each decay thread reads fb at the index it writes. dt and a are
        // read by every token, so g1 must not touch them.
        if (!fence(at(6),{{fb,true},{dt},{a}})) {
            m.alias = true;
            return false;
        }
        Decay d{w,read(fb),read(dt),read(a),write(at(6))};
        if (!valid(d)) return false;
        m.skip = 6;
        // The beta projection follows g1 in DFS. Only a validated pending
        // private copy can supply beta early. The g1 reshape is metadata only.
        const float *beta = staged(8,k31_kda6::beta,w);
        if (beta && at(10) && node(7,GGML_OP_RESHAPE,at(6),nullptr,true) && tensor(at(7),dim,heads,w) &&
            node(8,GGML_OP_MUL_MAT,at(8)->src[0],at(8)->src[1]) &&
            layer(at(8)->src[0],".ssm_beta.weight") == l && tensor(at(8),heads,w) &&
            node(9,GGML_OP_RESHAPE,at(8)) && tensor(at(9),1,heads,w) &&
            sigmoid(10,true) && tensor(at(10),1,heads,w)) {
            Decay both{w,d.fb,d.dt,d.a,d.g1,beta,write(at(10))};
            // The probabilities are a second write of the same launch.
            // On overlap keep the decay alone and leave beta to GGML.
            if (!fence(at(10),{{fb},{dt},{a},{at(6)}})) m.alias = true;
            else if (valid(both)) {
                d = both;
                m.consume = true;
                m.skip = 10;
            }
        }
        m.decay_job = d;
        return true;
    }
    bool post(Match &m) const {
        if (!at(10)) return false;
        auto scan = at(0)->src[0], weight = at(3)->src[1], mm = at(6);
        const int l = layer(weight,".ssm_norm.weight");
        if (l < 0 || layer(mm->src[0],".ssm_g.weight") != l || !scan ||
            scan->ne[2] < 1 || scan->ne[2] > 8) return false;
        const int w = int(scan->ne[2]);
        if (!tensor(scan,dim,heads,w) || !node(0,GGML_OP_CONT,scan) ||
            !node(1,GGML_OP_RESHAPE,at(0)) || !node(2,GGML_OP_RMS_NORM,at(1)) ||
            ggml_get_op_params_f32(at(2),0) != epsilon || !tensor(weight,dim) ||
            !node(3,GGML_OP_MUL,at(2),weight) ||
            !node(4,GGML_OP_RESHAPE,at(4)->src[0]) || !tensor(at(4)->src[0],7168,w) ||
            !tensor(at(4),7168,w) || !node(5,GGML_OP_RESHAPE,at(4)) || !tensor(at(5),7168,w) ||
            !node(6,GGML_OP_MUL_MAT,mm->src[0],at(5)) || !tensor(mm,inner,w) ||
            !tensor(mm->src[0],7168,inner,1,GGML_TYPE_Q4_K) ||
            !node(7,GGML_OP_RESHAPE,mm) || !sigmoid(8) || !node(9,GGML_OP_MUL,at(3),at(8)) ||
            !node(10,GGML_OP_CONT,at(9),nullptr,true) || !tensor(at(10),inner,w)) return false;
        for (int k : {0,1,2,3,7,8,9}) if (!tensor(at(k),dim,heads,w)) return false;
        const float *g = staged(6,k31_kda6::g,w);
        if (!g) {
            // No #156 copy. Execute the original projection in place only
            // if its write cannot recycle the scan before the fused read.
            Span writer(read(mm),inner*w);
            if (pending() <= 10 || !writer.ok()) return false;
            // GGML's mul_mat reads its activation while it writes, so the
            // projection must be separate from it and from the fused reads.
            // The quantized weight is a model leaf that is never recycled.
            if (!writer.separate({read(scan),inner*w}) || !writer.separate({read(weight),dim}) ||
                !fence(mm,{{scan},{weight},{at(5)}})) {
                m.alias = true;
                return false;
            }
            m.project = mm;
            g = read(mm);
        } else m.consume = true;
        // A lane reads scan and g at the index it writes, after the row sum.
        if (!(m.project ? fence(at(10),{{scan,true},{weight},{mm,true}})
                        : fence(at(10),{{scan,true},{weight}}))) {
            m.alias = true;
            return false;
        }
        m.norm_job = {w,read(scan),write(at(10)),read(weight),g};
        m.skip = 10;
        return valid(m.norm_job);
    }
    bool l2(Match &m) const {
        auto x = at(0)->src[0];
        if (!x || !at(1) || pending() <= 1 || x->ne[2] < 1 || x->ne[2] > 8 ||
            (std::strncmp(x->name,"kda_q_conv-",11) && std::strncmp(x->name,"kda_k_conv-",11))) return false;
        const int w = int(x->ne[2]);
        if (!tensor(x,dim,heads,w) || !tensor(at(0),dim,heads,w) || !tensor(at(1),dim,heads,w) ||
            !node(0,GGML_OP_RMS_NORM,x) || ggml_get_op_params_f32(at(0),0) != epsilon/dim ||
            !scale(1,0x1.6a09e6p-4f,true)) return false;
        if (!fence(at(1),{{x,true}})) {
            m.alias = true;
            return false;
        }
        m.norm_job = {w,read(x),write(at(1))};
        m.skip = 1;
        return valid(m.norm_job);
    }
    bool match(Match &m) const {
        if (!at(0)) return false;
        switch (at(0)->op) {
            case GGML_OP_ADD: return decay_match(m);
            case GGML_OP_CONT: return post(m);
            case GGML_OP_RMS_NORM: return l2(m);
            default: return false;
        }
    }
};
} // namespace k31_tail
