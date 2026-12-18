#pragma once

// Adapted from #191. Same per-channel arithmetic and commit order.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

// One projection at a time. No lifetime extension across the Q/K/V matmuls.
// F32, one sequence, rs_replay, one in-place [12288,11] history slice.
// Input, weights, indices, output and slice are mutually disjoint.
namespace k31_replay {
constexpr int channels = 96 * 128;
constexpr int history = 3 + 8;
struct Job {
    float *cache;
    const int32_t *cols;  // device rs_rep_cols, three entries
    const float *x;       // [channels,W]
    const float *taps;    // [4,channels]
    float *y;             // [channels,W]
};

template<int W>
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
void channel(Job j, int i) {
    static_assert(W >= 1 && W <= 8);
    // The graph supplies n_rep + {0,1,2}. No lane reads another lane's
    // channel, even when the old and new windows overlap.
    float a = j.cache[j.cols[0]*channels+i];
    float b = j.cache[j.cols[1]*channels+i];
    float c = j.cache[j.cols[2]*channels+i];
    if constexpr (W > 1) {
        j.cache[i] = a;
        j.cache[channels+i] = b;
        j.cache[2*channels+i] = c;
    }
#ifdef __CUDA_ARCH__
    const float4 f = reinterpret_cast<const float4 *>(j.taps)[i];
    const float w0 = f.x, w1 = f.y, w2 = f.z, w3 = f.w;
#pragma unroll
#else
    const float *f = j.taps + 4*i;
    const float w0 = f[0], w1 = f[1], w2 = f[2], w3 = f[3];
#endif
    for (int t = 0; t < W; ++t) {
        const float d = j.x[t*channels+i];
        // Preserve ssm_conv_f32 tap order and the zero bias addition.
        float z = fmaf(a,w0,0.f);
        z = fmaf(b,w1,z);
        z = fmaf(c,w2,z);
        z = fmaf(d,w3,z) + 0.f;
        j.y[t*channels+i] = z / (1.f + expf(-z));
        if constexpr (W > 1) j.cache[(3+t)*channels+i] = d;
        a = b;
        b = c;
        c = d;
    }
    if constexpr (W == 1) {
        j.cache[i] = a;
        j.cache[channels+i] = b;
        j.cache[2*channels+i] = c;
    }
}

#ifdef __CUDACC__
template<int W> __global__ void replay_conv(Job j) {
    // Device-resident indices can change on graph replay. A violated
    // producer contract must stop the stream before indexing the slice.
    if (unsigned(j.cols[0]) > 8 || j.cols[1] != j.cols[0]+1 || j.cols[2] != j.cols[0]+2) {
        asm volatile("trap;");
        return;
    }
    channel<W>(j, blockIdx.x*blockDim.x + threadIdx.x);
}

inline cudaError_t launch(Job j, int width, cudaStream_t stream) {
    if (!j.cache || !j.cols || !j.x || !j.taps || !j.y ||
        (reinterpret_cast<uintptr_t>(j.taps) & 15)) return cudaErrorInvalidValue;
    constexpr int block = 64;
    static_assert(channels % block == 0);
    switch (width) {
        case 1: replay_conv<1><<<channels/block,block,0,stream>>>(j); break;
        case 2: replay_conv<2><<<channels/block,block,0,stream>>>(j); break;
        case 3: replay_conv<3><<<channels/block,block,0,stream>>>(j); break;
        case 4: replay_conv<4><<<channels/block,block,0,stream>>>(j); break;
        case 5: replay_conv<5><<<channels/block,block,0,stream>>>(j); break;
        case 6: replay_conv<6><<<channels/block,block,0,stream>>>(j); break;
        case 7: replay_conv<7><<<channels/block,block,0,stream>>>(j); break;
        case 8: replay_conv<8><<<channels/block,block,0,stream>>>(j); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
#endif
} // namespace k31_replay

namespace k31_replay {
inline int enabled(const char *s) {
    if (!s || !std::strcmp(s,"0")) return 0;
    return !std::strcmp(s,"1") ? 1 : -1;
}

#ifndef K31_REPLAY_ARITHMETIC_ONLY
// Include after ggml-impl and ggml-backend-impl. The graph keeps CONCAT
// alive through CONT. Reuse its first W columns until that point. Never
// publish into a future output allocation at the earlier history update.
using Tensor = ggml_tensor;
struct Match {
    Tensor *projection = nullptr;
    Job job{};
    int width = 0, copy = -1, cont = -1, silu = -1;
};

inline bool distinct(const void *a, size_t n, const void *b, size_t m) {
    const auto x = uintptr_t(a), y = uintptr_t(b);
    return x && y && x <= UINTPTR_MAX-n && y <= UINTPTR_MAX-m && (x+n <= y || y+m <= x);
}

inline bool columns(const char *name) {
    if (!std::strcmp(name,"rs_rep_cols")) return true;
    // Scheduler split copies are named CUDA<device>#rs_rep_cols#<copy>.
    if (std::strncmp(name,"CUDA",4)) return false;
    const char *p = name+4;
    if (*p < '0' || *p > '9') return false;
    while (*p >= '0' && *p <= '9') ++p;
    constexpr char part[] = "#rs_rep_cols#";
    if (std::strncmp(p,part,sizeof(part)-1)) return false;
    p += sizeof(part)-1;
    return *p >= '0' && *p <= '9' && !p[1];
}

struct Graph {
    const ggml_cgraph *g;
    ggml_backend_buffer_type_t device;
    Tensor *at(int i) const {
        return i >= 0 && i < g->n_nodes ? g->nodes[i] : nullptr;
    }
    bool local(const Tensor *t) const {
        return t && t->buffer && device && t->buffer->buft == device &&
               t->data && !(uintptr_t(t->data) & 3);
    }
    bool shape(const Tensor *t, int x, int y, ggml_type type=GGML_TYPE_F32) const {
        return local(t) && t->type == type && t->ne[0] == x && t->ne[1] == y &&
               t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
    }
    bool node(int i, ggml_op op, Tensor *a, Tensor *b, int uses) const {
        auto t = at(i);
        if (!local(t) || t->op != op || !a || t->src[0] != a || t->src[1] != b ||
            !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) return false;
        for (int j=2; j<GGML_MAX_SRC; ++j) if (t->src[j]) return false;
        return uses < 0 || (!(t->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_node_get_use_count(g,i) == uses);
    }
    bool reshape(int i, Tensor *src) const {
        return node(i,GGML_OP_RESHAPE,src,nullptr,1) && at(i)->view_src &&
               at(i)->data == src->data && !at(i)->view_offs;
    }
    bool candidate(int i) const {
        auto t = at(i);
        return t && t->op == GGML_OP_GET_ROWS && t->src[0] &&
               t->src[0]->ne[0] == channels && t->src[0]->ne[1] == history;
    }
    bool match(int i, Match &m) const {
        if (!candidate(i)) return false;
        auto get = at(i), hist = get->src[0], cols = get->src[1];
        if (!shape(hist,channels,history) || hist->op != GGML_OP_VIEW || !hist->view_src ||
            !shape(cols,3,1,GGML_TYPE_I32) || !columns(cols->name) ||
            !node(i,GGML_OP_GET_ROWS,hist,cols,1) || !shape(get,channels,3) || get->view_src)
            return false;

        // DFS first visits the gather, then the projected X branch.
        auto mm = at(i+1), x = at(i+2), cat = at(i+3);
        if (!mm || !local(mm->src[0]) || !local(mm->src[1]) || mm->ne[1]<1 || mm->ne[1]>8 ||
            !node(i+1,GGML_OP_MUL_MAT,mm->src[0],mm->src[1],1) || mm->view_src ||
            !reshape(i+2,mm) || !node(i+3,GGML_OP_CONCAT,get,x,2) || cat->view_src ||
            ggml_get_op_params_i32(cat,0) != 1) return false;
        const int w = int(mm->ne[1]), n = w==1 ? 3 : 3+w;
        if (mm->src[0]->op != GGML_OP_NONE || mm->src[0]->ne[0] != 7168 ||
            mm->src[0]->ne[1] != channels || !shape(mm->src[1],7168,w) ||
            !shape(mm,channels,w) || !shape(x,channels,w) || !shape(cat,channels,3+w))
            return false;

        // Only the tail view, the destination reshape/view and CPY.
        const int cp = i+7;
        auto tail = at(cp-3), rows = at(cp-2), dst = at(cp-1);
        if (!node(cp-3,GGML_OP_VIEW,cat,nullptr,1) || !shape(tail,channels,n) ||
            !tail->view_src || tail->view_src != cat ||
            uintptr_t(tail->data) != uintptr_t(cat->data)+size_t(3+w-n)*channels*4 ||
            !local(rows) || rows->op != GGML_OP_RESHAPE || rows->view_src != hist->view_src ||
            rows->ne[0] != channels || rows->ne[1] != 3*history || rows->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(rows) || !node(cp-1,GGML_OP_VIEW,rows,nullptr,1) ||
            !shape(dst,channels,n) || dst->view_src != hist->view_src || dst->data != hist->data ||
            !node(cp,GGML_OP_CPY,tail,dst,0) || at(cp)->data != dst->data ||
            !shape(at(cp),channels,n) || at(cp)->view_src != dst->view_src) return false;

        // The three histories may be committed before any output is consumed.
        // Find the exact second user by identity, within the same graph split.
        int tr = cp+1;
        for (; tr < g->n_nodes && tr <= cp+128; ++tr) {
            auto t = at(tr);
            if (t->op == GGML_OP_TRANSPOSE && t->src[0] == cat) break;
            if (t->op == GGML_OP_CUSTOM || t->op == GGML_OP_MAP_CUSTOM3) return false;
        }
        if (tr > cp+128 || !node(tr,GGML_OP_TRANSPOSE,cat,nullptr,1)) return false;
        auto trans = at(tr), cont = at(tr+1), taps = at(tr+2), conv = at(tr+3);
        auto flat = at(tr+4), y = at(tr+5), out = at(tr+6);
        if (trans->view_src != cat || trans->data != cat->data ||
            trans->type != GGML_TYPE_F32 || trans->ne[0] != 3+w || trans->ne[1] != channels ||
            trans->ne[2] != 1 || trans->ne[3] != 1 || trans->nb[0] != channels*4 || trans->nb[1] != 4 ||
            !node(tr+1,GGML_OP_CONT,trans,nullptr,1) || !shape(cont,3+w,channels) || cont->view_src ||
            !shape(taps,4,channels) || !reshape(tr+2,taps->src[0]) ||
            !node(tr+3,GGML_OP_SSM_CONV,cont,taps,1) || !shape(conv,channels,w) || conv->view_src ||
            !reshape(tr+4,conv) || !shape(flat,channels,w) ||
            !node(tr+5,GGML_OP_UNARY,flat,nullptr,-1) || !shape(y,channels,w) || y->view_src ||
            ggml_get_unary_op(y) != GGML_UNARY_OP_SILU ||
            !local(out) || out->op != GGML_OP_RESHAPE || out->src[0] != y ||
            out->data != y->data || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
            out->ne[0]!=128 || out->ne[1]!=96 || out->ne[2]!=w || out->ne[3]!=1) return false;

        auto wt = taps->src[0];
        if (!local(wt) || wt->op != GGML_OP_NONE || wt->type != GGML_TYPE_F32 ||
            wt->ne[0] != 4 || wt->ne[1] != 1 || wt->ne[2] != channels || wt->ne[3] != 1 ||
            !ggml_is_contiguous(wt) || wt->view_src || (uintptr_t(taps->data)&15) ||
            ggml_backend_buffer_get_usage(wt->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !local(hist->view_src) || hist->view_src->type != GGML_TYPE_F32 ||
            hist->view_src->ne[0] != 3*history*channels || !ggml_is_contiguous(hist->view_src))
            return false;
        constexpr size_t plane = size_t(channels)*history*4;
        const size_t off = hist->view_offs;
        if (dst->view_offs != off || off%plane || off+plane < off || off+plane > ggml_nbytes(hist->view_src) ||
            uintptr_t(hist->data) != uintptr_t(hist->view_src->data)+off) return false;
        const char site = "qkv"[(off/plane)%3];
        char expected[64];
        int layer = -1;
        if (std::sscanf(wt->name,"blk.%2d.",&layer)!=1 || layer<0 || layer>=93) return false;
        std::snprintf(expected,sizeof(expected),"blk.%d.ssm_conv1d_%c.weight",layer,site);
        if (std::strcmp(wt->name,expected)) return false;
        std::snprintf(expected,sizeof(expected),"blk.%d.attn_%c.weight",layer,site);
        if (std::strcmp(mm->src[0]->name,expected)) return false;
        std::snprintf(expected,sizeof(expected),"kda_%c_conv-%d",site,layer);
        if (std::strcmp(out->name,expected)) return false;

        const void *ptr[] = {hist->data,cols->data,x->data,taps->data,cat->data};
        const size_t bytes[] = {plane,12,size_t(w)*channels*4,channels*16,ggml_nbytes(cat)};
        for (int a=0; a<5; ++a) for (int b=0; b<a; ++b)
            if (!distinct(ptr[a],bytes[a],ptr[b],bytes[b])) return false;
        // y may reuse the original X or CONCAT allocation at the later site.
        if (!distinct(y->data,bytes[2],hist->data,plane) ||
            !distinct(y->data,bytes[2],taps->data,bytes[3]) ||
            !distinct(y->data,bytes[2],cols->data,12) ||
            (y->data != cat->data && !distinct(y->data,bytes[2],cat->data,bytes[2]))) return false;

        m = {mm,{static_cast<float *>(hist->data),static_cast<const int32_t *>(cols->data),
                 static_cast<const float *>(x->data),static_cast<const float *>(taps->data),
                 static_cast<float *>(cat->data)},w,cp,tr+1,tr+5};
        return true;
    }
};

#ifdef __CUDACC__
inline bool selected() {
    static const int flag = enabled(std::getenv("K31_KDA_REPLAY_CONV_FUSED"));
    GGML_ASSERT(flag >= 0);
    return flag == 1;
}

struct Stats {
    std::atomic<uint64_t> hits{0}, fallbacks{0};
    ~Stats() {
        std::fprintf(stderr,"K31_KDA_REPLAY_CONV_FUSED submissions hits=%llu fallbacks=%llu\n",
                     (unsigned long long)hits.load(),(unsigned long long)fallbacks.load());
    }
};
struct Stitch {
    Match pending[3]{};

    int visit(ggml_backend_cuda_context &ctx, ggml_cgraph *g, int i, bool eligible) {
        Graph graph{g,ggml_backend_cuda_buffer_type(ctx.device)};
        if (graph.at(i)->op == GGML_OP_CONT) {
            for (auto &m : pending) if (m.cont == i) {
                auto dst = graph.at(m.silu)->data;
                if (dst != m.job.y)
                    CUDA_CHECK(cudaMemcpyAsync(dst,m.job.y,size_t(m.width)*channels*4,
                                               cudaMemcpyDeviceToDevice,ctx.stream()));
                const int skip = m.silu-i;
                m = {};
                return skip;
            }
        }
        if (!graph.candidate(i)) return 0;
        static Stats stats;
        if (eligible) {
            for (auto &m : pending) if (m.cont < 0) {
                if (!graph.match(i,m)) break;
                // Only this stock projection executes between GET_ROWS
                // and CONCAT. No node before it consumes the gather.
                const bool ok = ggml_cuda_compute_forward(ctx,m.projection);
                GGML_ASSERT(ok);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(launch(m.job,m.width,ctx.stream()));
                ++stats.hits;
                return m.copy-i;
            }
        }
        ++stats.fallbacks;
        return 0;
    }
    void finish() const {
        for (const auto &m : pending) GGML_ASSERT(m.cont < 0);
    }
};
#endif
#endif
} // namespace k31_replay
