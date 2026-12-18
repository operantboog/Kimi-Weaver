// Standalone only. Define INWAIT_HOST for the portable arithmetic fixture.
// Define INWAIT_GRAPH as well to check the actual stage graph without CUDA.
#include "../csrc/k31_inwait_candidates.cuh"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace k31_inwait;
constexpr int plane = channels*history;
using Floats = std::vector<float>;

static Floats input(int n, uint32_t seed) {
    Floats x(n);
    for (float &f : x) {
        seed = 1664525u*seed + 1013904223u;
        f = (int(seed >> 8) - 8388608) * 0x1p-22f;
    }
    return x;
}

#if !defined(INWAIT_HOST) || defined(INWAIT_GRAPH)
#include "ggml.h"
#include "ggml-impl.h"

// Same DFS roots as delta-net-base.cpp::build_conv_state_replay followed
// by kimi-k31.cpp::build_kda_conv1d. Middle slice gives two guard planes.
struct Control {
    ggml_context *ctx = ggml_init({1u << 20, nullptr, true});
    ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_tensor *cache, *cols, *x, *taps, *y;
    ~Control() { ggml_free(ctx); }
    explicit Control(int w) {
        const int n = w == 1 ? 3 : 3+w;
        cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3*plane, 1);
        cols = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 1);
        x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, channels, w, 1);
        taps = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 1, channels);
        auto h = ggml_reshape_4d(ctx, cache, channels, history, 3, 1);
        auto old = ggml_view_3d(ctx, h, channels, history, 1, h->nb[1], h->nb[3], h->nb[2]);
        auto cat = ggml_concat(ctx, ggml_get_rows(ctx, old, cols), x, 1);
        auto trans = ggml_cont(ctx, ggml_transpose(ctx, cat));
        auto tail = ggml_view_3d(ctx, cat, channels, n, 1, cat->nb[1], cat->nb[2], (w+3-n)*cat->nb[1]);
        auto rows = ggml_reshape_3d(ctx, cache, channels, 3*history, 1);
        auto dst = ggml_view_3d(ctx, rows, channels, n, 1, rows->nb[1], rows->nb[2], plane*sizeof(float));
        ggml_build_forward_expand(graph, ggml_cpy(ctx, tail, dst));
        auto conv = ggml_ssm_conv(ctx, trans, ggml_reshape_2d(ctx, taps, 4, channels));
        y = ggml_silu(ctx, ggml_reshape_2d(ctx, conv, channels, w));
        ggml_build_forward_expand(graph, ggml_reshape_4d(ctx, y, 128, 96, w, 1));
        const ggml_op ops[] = {GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CPY,
                               GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY};
        int k = 0;
        for (int i = 0; i < graph->n_nodes; ++i) {
            auto op = graph->nodes[i]->op;
            if (op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_TRANSPOSE) continue;
            GGML_ASSERT(k < 6 && op == ops[k]);
            ++k;
        }
        GGML_ASSERT(k == 6 && ggml_nelements(y) == channels*w);
        GGML_ASSERT(dst->view_src == cache && dst->view_offs == plane*sizeof(float));
    }
};
#endif

#ifdef INWAIT_HOST
template<int W> static void verify() {
#ifdef INWAIT_GRAPH
    Control graph(W);
#endif
    auto taps = input(4*channels,17);
    auto x = input(W*channels,57);
    auto cache = input(3*plane,91), expected = cache;
    Floats cat((3+W)*channels), out(W*channels);
    for (int r : {0,1,2,3,4,5,6,7,8,0}) {
        int32_t cols[] = {r,r+1,r+2};
        // Independent materialization: gather, concatenate, copy tail, then
        // evaluate each convolution window without rolling registers.
        std::copy_n(expected.data()+plane+r*channels,3*channels,cat.data());
        std::copy(x.begin(),x.end(),cat.begin()+3*channels);
        std::copy(cat.begin()+(W == 1 ? channels : 0),cat.end(),expected.begin()+plane);
        std::fill(out.begin(),out.end(),NAN);
        Job j{cache.data()+plane,cols,x.data(),taps.data(),out.data()};
        for (int i = 0; i < channels; ++i) channel<W>(j,i);
        assert(!memcmp(cache.data(),expected.data(),cache.size()*sizeof(float)));
        for (int i = 0; i < W*channels; ++i) {
            float z = 0;
            for (int k = 0; k < 4; ++k) z = fmaf(cat[i+k*channels],taps[4*(i%channels)+k],z);
            z += 0.f;
            float ref = z/(1.f+expf(-z));
            assert(std::isfinite(out[i]) && !memcmp(&ref,&out[i],sizeof(ref)));
        }
    }
}
int main() {
    verify<1>(); verify<3>(); verify<5>(); verify<7>();
    puts("PASS in-place replay and SiLU, four widths, ten transitions each");
}
#else
#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"

static bool measure(ggml_backend_t backend, int w) {
    Control g(w);
    auto stream = static_cast<ggml_backend_cuda_context *>(backend->context)->stream();
    auto buf = ggml_backend_alloc_ctx_tensors(g.ctx,backend);
    GGML_ASSERT(buf && ggml_backend_buffer_get_size(buf) <= 8u<<20);
    auto put = [](ggml_tensor *t, const void *data) { ggml_backend_tensor_set(t,data,0,ggml_nbytes(t)); };
    auto cache = input(3*plane,91);
    auto reset = [&](int r) {
        int32_t cols[] = {r,r+1,r+2};
        put(g.cache,cache.data());
        put(g.cols,cols);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    put(g.x,input(w*channels,57).data());
    put(g.taps,input(4*channels,17).data());
    const Job job{(float *)g.cache->data+plane,(int32_t *)g.cols->data,(float *)g.x->data,
                  (float *)g.taps->data,(float *)g.y->data};
    auto emit = [&](int arm) {
        if (arm) CUDA_CHECK(launch(job,w,stream));
        else GGML_ASSERT(ggml_backend_graph_compute_async(backend,g.graph) == GGML_STATUS_SUCCESS);
        CUDA_CHECK(cudaGetLastError());
    };
    reset(2);
    emit(0);
    emit(1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraphExec_t graph[2]{};
    int kernels[2]{}, copies[2]{};
    for (int a : {0,1}) {
        cudaGraph_t raw;
        CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeRelaxed));
        emit(a);
        CUDA_CHECK(cudaStreamEndCapture(stream,&raw));
        size_t n = 0;
        CUDA_CHECK(cudaGraphGetNodes(raw,nullptr,&n));
        std::vector<cudaGraphNode_t> nodes(n);
        CUDA_CHECK(cudaGraphGetNodes(raw,nodes.data(),&n));
        for (auto node : nodes) {
            cudaGraphNodeType type;
            CUDA_CHECK(cudaGraphNodeGetType(node,&type));
            kernels[a] += type == cudaGraphNodeTypeKernel;
            copies[a] += type == cudaGraphNodeTypeMemcpy;
        }
        GGML_ASSERT(a ? kernels[a] == 1 && copies[a] == 0 : kernels[a] >= 4);
        CUDA_CHECK(cudaGraphInstantiate(&graph[a],raw,0));
        CUDA_CHECK(cudaGraphDestroy(raw));
        for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(graph[a],stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    // Read every output, including both adjacent cache planes and unused tail.
    size_t diff_y = 0, diff_state = 0;
    float max_error = 0;
    Floats ref(3*plane+w*channels), got(ref.size());
    for (int r = 0; r <= 8; ++r) {
        for (int a : {0,1}) {
            reset(r);
            CUDA_CHECK(cudaMemsetAsync(g.y->data,0xff,ggml_nbytes(g.y),stream));
            CUDA_CHECK(cudaGraphLaunch(graph[a],stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            auto &v = a ? got : ref;
            ggml_backend_tensor_get(g.cache,v.data(),0,ggml_nbytes(g.cache));
            ggml_backend_tensor_get(g.y,v.data()+3*plane,0,ggml_nbytes(g.y));
        }
        for (size_t i = 0; i < ref.size(); ++i) {
            GGML_ASSERT(std::isfinite(ref[i]) && std::isfinite(got[i]));
            if (memcmp(&ref[i],&got[i],sizeof(float))) {
                ++(i < 3*plane ? diff_state : diff_y);
                max_error = std::max(max_error,std::abs(ref[i]-got[i]));
            }
        }
    }
    constexpr int rounds = 16, repeats = 32;
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    std::array<float,rounds> us[2];
    for (int r = 0; r < rounds; ++r) {
        for (int a : {r%2,1-r%2}) {
            reset(r%9);
            CUDA_CHECK(cudaEventRecord(begin,stream));
            for (int n = 0; n < repeats; ++n) CUDA_CHECK(cudaGraphLaunch(graph[a],stream));
            CUDA_CHECK(cudaEventRecord(end,stream));
            CUDA_CHECK(cudaEventSynchronize(end));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms,begin,end));
            us[a][r] = ms*1000.f/repeats;
            GGML_ASSERT(std::isfinite(us[a][r]) && us[a][r] > 0);
        }
    }
    int faster = 0;
    for (int r = 0; r < rounds; ++r) faster += us[1][r] < us[0][r];
    float med[2];
    for (int a : {0,1}) {
        std::sort(us[a].begin(),us[a].end());
        med[a] = (us[a][7]+us[a][8])*0.5f;
        CUDA_CHECK(cudaGraphExecDestroy(graph[a]));
    }
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    ggml_backend_buffer_free(buf);
    bool win = !diff_state && !diff_y && med[1] < med[0];
    printf("conv W=%d kernels=%d/%d copies=%d/%d ggml_us=%.4f fused_us=%.4f faster=%d/16 "
           "diff_y=%zu diff_cache=%zu max_abs=%g gross_207_ms=%.4f %s\n",
           w,kernels[0],kernels[1],copies[0],copies[1],med[0],med[1],faster,
           diff_y,diff_state,max_error,0.207f*(med[0]-med[1]),win?"STRICT_WIN":"KEEP_OFF");
    return win;
}

int main(int argc, char **argv) {
    const char *mask = getenv("CUDA_VISIBLE_DEVICES");
    if (argc != 2 || strcmp(argv[1],"--lease-a4") || !mask || !*mask || strchr(mask,',')) return 64;
    setvbuf(stdout,nullptr,_IOLBF,0);
    setenv("GGML_CUDA_DISABLE_GRAPHS","1",1); // outer captures only
    unsetenv("GGML_CUDA_DISABLE_FUSION");
    for (auto name : {"K31_SITU_FUSED","K31_RES_MIX_FUSED","K31_KDA_TAIL_FUSED"}) setenv(name,"1",1);
    for (auto name : {"K31_KDA_6PROJ_FUSED","K31_LATENT_ROUTER_FUSED","K31_DSA_QKV_FUSED",
                      "K31_SHARED_FFN_Q6K_FUSED","K31_KDA_6PROJ_PROBE"}) unsetenv(name);
    int count;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    GGML_ASSERT(count == 1);
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p,0));
    GGML_ASSERT((p.major == 8 && p.minor == 6 && p.multiProcessorCount == 84 && strstr(p.name,"3090 Ti")) ||
                (p.major == 12 && p.minor == 0));
    size_t free_bytes,total;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes,&total));
    GGML_ASSERT(free_bytes >= (1536ull<<20));
    printf("A4 %s SM%d%d one branch, median of 16 x 32 replays\n",p.name,p.major,p.minor);
    auto backend = ggml_backend_cuda_init(0);
    GGML_ASSERT(backend);
    int wins = 0;
    for (int w : {1,3,5,7}) wins += measure(backend,w);
    ggml_backend_free(backend);
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("A4_DONE strict_wins=%d/4\n",wins);
    return wins == 4 ? 0 : 2;
}
#endif
