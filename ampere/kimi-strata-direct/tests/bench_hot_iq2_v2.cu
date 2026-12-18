// Build this file twice (g++ for the independent #153 references, nvcc
// for main and the *actual* backend kernels). See the stitch review check.py.
#ifdef __CUDACC__
#include "../csrc/k31_strata_backend.cu"
#else
#include "../csrc/k31_hot_iq2_v2_stitch.hpp"
#endif
#include <array>
#include <cstdio>
#include <stdexcept>

namespace hot_bench {
using namespace k31_hot_v2;
constexpr int experts = 16, max_w = 8, samples = 51, warmup = 5;
constexpr size_t weight_bytes = experts*size_t(expert);
constexpr int probes = max_w*256;
constexpr float beta = 4.f, linear = 25.f;

struct Probe { float g, u, weight; };
struct Activation { float tanh_g, exp_g, situ; };
struct Reference {
    float values[max_w*dim];
    long long fixed[max_w*dim+1];
};

inline void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct Input {
    std::vector<uint8_t> arena = std::vector<uint8_t>(weight_bytes);
    int ids[experts];
    int8_t q[max_w*dim];
    float scales[max_w*blocks];
    float weights[experts*max_w];

    void fill() {
        uint32_t seed=0x8631;
        auto next = [&]() {
            seed ^= seed<<13;
            seed ^= seed>>17;
            seed ^= seed<<5;
            return seed;
        };
        for (size_t a=0; a<weight_bytes; a+=matrix) {
            for (int i=0; i<payload; i+=4) {
                const uint32_t bits=next();
                std::memcpy(&arena[a+i],&bits,4);
            }
            for (int i=0; i<dim; ++i) {
                const uint16_t half_bits=0x1000+(next()&1023);
                std::memcpy(&arena[a+payload+2*i],&half_bits,2);
            }
        }
        for (auto& x : q) x=int(next()%255)-127;
        for (auto& x : scales) x=float(8+next()%9)/4096;
        for (int e=0; e<experts; ++e) ids[e]=e;
    }

    // All widths are prefixes of the same tokens, with the same 16 experts
    // and normalized, token-dependent weights. Repack to the actual W stride.
    void pack(int w) {
        for (int e=0; e<experts; ++e)
            for (int t=0; t<w; ++t)
                weights[e*w+t]=float(1+(e+3*t)%experts)/136.f;
    }
};

void reference(Input&, bool, bool, Reference&);
void projections(const Input&, Probe*);

#ifndef __CUDACC__
void reference(Input& a, bool exact, bool avx, Reference& ref) {
    a.pack(max_w);
    constexpr size_t n=experts*max_w, cells=max_w*dim;
    Metadata m{max_w,max_w,experts,experts,beta,linear,
               {a.ids,experts},{},{},{},{a.weights,n},{}};
    std::vector<int8_t> q(n*inter);
    std::vector<float> d(n*stripes);
    unsigned error=0;
    Buffers b{{a.arena.data(),weight_bytes},{a.q,cells},{a.scales,max_w*blocks},
              {q.data(),q.size()},{d.data(),d.size()},{},{},{&error,1}};
    if (exact) b.fixed={ref.fixed,cells+1};
    else b.out={ref.values,cells};
    check(avx ? forward<true>(m,b) : forward<false>(m,b),"host reference rejected input");
    if (exact) {
        check(!ref.fixed[0],"host clamp");
        k31_exact_sum::finish(ref.values,ref.fixed+1,cells);
    }
}

// First stripe of expert zero. Feed identical projection values to both
// math libraries so quantization and floating atomic order cannot confound it.
void projections(const Input& a, Probe* p) {
    for (int i=0; i<probes; ++i) {
        int t=i/256, row=i%256;
        float g[4]{},u[4]{};
        for (int k=0; k<blocks; ++k) {
            int j=t*blocks+k, r=row*blocks+k;
            g[k%4]=term<false>(g[k%4],a.arena.data(),r,a.q+j*256,a.scales[j]);
            u[k%4]=term<false>(u[k%4],a.arena.data()+matrix,r,a.q+j*256,a.scales[j]);
        }
        p[i]={fold(g),fold(u),a.weights[t]};
    }
}
#endif

inline Activation host_math(Probe a) {
    float h=std::tanh(a.g/beta), e=std::exp(-a.g);
    return {h,e,a.weight*(beta*h*(1.f/(1.f+e)))*(linear*std::tanh(a.u/linear))};
}

struct Error {
    double absolute=0, relative=0;
    uint32_t ulp=0;
    static uint32_t ordered(float x) {
        uint32_t bits;
        std::memcpy(&bits,&x,sizeof x);
        return bits>>31 ? 0x80000000u-(bits&0x7fffffffu) : bits+0x80000000u;
    }
    void add(float got, float ref) {
        check(std::isfinite(got) && std::isfinite(ref),"nonfinite measurement");
        const double diff=std::abs(double(got)-ref);
        absolute=std::max(absolute,diff);
        relative=std::max(relative,ref ? diff/std::abs(double(ref)) :
                          (diff ? std::numeric_limits<double>::infinity() : 0.));
        const auto a=ordered(got), b=ordered(ref);
        ulp=std::max(ulp,std::max(a,b)-std::min(a,b));
    }
    void print(const char* label) const {
        std::printf(" %s_max_abs=%.9g %s_max_rel=%.9g %s_max_ulp=%u",label,absolute,label,relative,label,ulp);
    }
};

#ifdef __CUDACC__
__global__ void math_probe(const Probe* p, Activation* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=probes) return;
    Probe a=p[i];
    float h=tanhf(a.g/beta), e=__expf(-a.g);
    out[i]={h,e,a.weight*(beta*h*(1.f/(1.f+e)))*(linear*tanhf(a.u/linear))};
}

template<class T> struct Device {
    T* ptr=nullptr;
    explicit Device(size_t n) { K31_CUDA_CHECK(cudaMalloc(&ptr,n*sizeof(T))); }
    Device(const Device&)=delete;
    ~Device() { K31_CUDA_CHECK(cudaFree(ptr)); }
    void upload(const T* host,size_t n) {
        K31_CUDA_CHECK(cudaMemcpy(ptr,host,n*sizeof(T),cudaMemcpyHostToDevice));
    }
    void read(T* host,size_t n) {
        K31_CUDA_CHECK(cudaMemcpy(host,ptr,n*sizeof(T),cudaMemcpyDeviceToHost));
    }
};

struct Timing {
    std::array<float,samples> us{};
    void print() {
        std::sort(us.begin(),us.end());
        float med=us[samples/2], p95=us[(95*samples+99)/100-1];
        check(med>0 && std::isfinite(p95),"invalid CUDA event duration");
        std::printf(" median_us_pass=%.4f p95_us_pass=%.4f median_ms_61=%.5f p95_ms_61=%.5f"
                    " effective_GB_s=%.3f",med,p95,med*.061,p95*.061,weight_bytes/(med*1000.));
    }
};

struct Bench {
    static constexpr size_t cells=max_w*dim, routes=max_w*max_batch;
    Device<uint8_t> arena{weight_bytes};
    Device<DecodeMetaBlob> meta{1};
    Device<float> gate{experts*max_w*inter}, scales{routes*stripes}, out{cells};
    Device<int8_t> codes{routes*inter};
    Device<unsigned long long> fixed{cells+1};
    Device<Probe> probes_in{probes};
    Device<Activation> activations{probes};
    cudaEvent_t start{}, stop{};
    GpuWorkerCtx ctx{};
    DecodeMetaBlob host{};
    Probe inputs[probes];
    Activation actual[probes];
    int sms;

    Bench(Input& a,int sm_count) : sms(sm_count) {
        uint8_t masks[128][8];
        for (int i=0; i<128; ++i)
            for (int j=0; j<8; ++j) masks[i][j]=((K31_KSIGNS_IQ2XS[i]>>j)&1) ? 255 : 0;
        K31_CUDA_CHECK(cudaMemcpyToSymbol(c_strata_iq2xxs_grid,K31_IQ2XXS_GRID,sizeof K31_IQ2XXS_GRID));
        K31_CUDA_CHECK(cudaMemcpyToSymbol(c_strata_ksigns_mask32,masks,sizeof masks));
        arena.upload(a.arena.data(),weight_bytes);
        std::copy_n(a.q,cells,host.xq);
        std::copy_n(a.scales,max_w*blocks,host.xd);
        std::copy_n(a.ids,experts,host.slots_hot);
        ctx.d_arena=arena.ptr;
        ctx.d_meta=meta.ptr;
        ctx.d_gate_hot=gate.ptr;
        ctx.d_hq_hot=codes.ptr;
        ctx.d_hd_hot=scales.ptr;
        ctx.d_out_hot=out.ptr;
        K31_CUDA_CHECK(cudaEventCreate(&start));
        K31_CUDA_CHECK(cudaEventCreate(&stop));
        a.pack(max_w);
        projections(a,inputs);
        probes_in.upload(inputs,probes);
        math_probe<<<max_w,256>>>(probes_in.ptr,activations.ptr);
        K31_CUDA_CHECK(cudaGetLastError());
        activations.read(actual,probes);
    }
    ~Bench() {
        K31_CUDA_CHECK(cudaEventDestroy(start));
        K31_CUDA_CHECK(cudaEventDestroy(stop));
    }

    void run(Input& a,int w,bool exact,const Reference& scalar,const Reference& avx) {
        a.pack(w);
        const int n=w*dim;
        std::copy_n(a.weights,experts*w,host.w_hot);
        meta.upload(&host,1);
        ctx.d_out_fix=exact ? fixed.ptr : nullptr;
        Buffers b{{arena.ptr,weight_bytes},{meta.ptr->xq,cells},{meta.ptr->xd,max_w*blocks},
                  {codes.ptr,routes*inter},{scales.ptr,routes*stripes},{},{},{&meta.ptr->hot_v2_error,1}};
        if (exact) b.fixed={reinterpret_cast<long long*>(fixed.ptr),cells+1};
        else b.out={out.ptr,cells};
        stitch::Rank rank;
        Plan plan{};
        check(rank.bind(1,8,6,sms,b,experts) &&
              rank.plan({true,w,experts,experts,beta,linear,a.ids,nullptr,nullptr,a.weights},plan),
              "invalid device plan");

        // Both versions see the same stream, weights, inputs and output
        // addresses. Keep clamp/error words sticky through all repetitions.
        K31_CUDA_CHECK(cudaMemset(fixed.ptr,0,sizeof(long long)));
        Timing timing[2]{};
        auto pass = [&](int v, int i) {
            if (exact) K31_CUDA_CHECK(cudaMemsetAsync(fixed.ptr+1,0,n*sizeof(long long)));
            else K31_CUDA_CHECK(cudaMemsetAsync(out.ptr,0,n*sizeof(float)));
            K31_CUDA_CHECK(cudaEventRecord(start));
            if (!v) matry_v1(ctx,experts,w,beta,linear,meta.ptr->slots_hot,meta.ptr->w_hot,nullptr,nullptr);
            else K31_CUDA_CHECK(stitch::enqueue(plan,sms,nullptr));
            K31_CUDA_CHECK(cudaGetLastError());
            K31_CUDA_CHECK(cudaEventRecord(stop));
            K31_CUDA_CHECK(cudaEventSynchronize(stop));
            if (i>=0) {
                float ms;
                K31_CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
                timing[v].us[i]=ms*1000.f;
            }
        };
        for (int i=-warmup; i<samples; ++i) {
            pass(i&1,i);
            pass(1-(i&1),i);
        }

        Error th,ex,si;
        for (int i=0; i<256*w; ++i) {
            auto h=host_math(inputs[i]);
            th.add(actual[i].tanh_g,h.tanh_g);
            ex.add(actual[i].exp_g,h.exp_g);
            si.add(actual[i].situ,h.situ);
        }
        const char* mode=exact ? "EXACT_SUM" : "FP32";
        std::printf("math W=%d mode=%s probes=%d",w,mode,256*w);
        th.print("tanhf"); ex.print("__expf"); si.print("situ");
        std::puts("");

        Reference gpu[2]{};
        std::vector<int8_t> q[2];
        std::vector<float> d[2];
        for (int v=0; v<2; ++v) {
            // Poison inactive storage between untimed parity passes to
            // catch stale cross-version scratch reads.
            K31_CUDA_CHECK(cudaMemset(codes.ptr,v?0x55:0xaa,experts*w*inter));
            K31_CUDA_CHECK(cudaMemset(scales.ptr,0xff,experts*w*stripes*sizeof(float)));
            pass(v,-1);
            unsigned mask=0;
            K31_CUDA_CHECK(cudaMemcpy(&mask,b.error.p,sizeof mask,cudaMemcpyDeviceToHost));
            unsigned long long clamps=0;
            if (exact) {
                fixed.read(reinterpret_cast<unsigned long long*>(gpu[v].fixed),n+1);
                clamps=gpu[v].fixed[0];
                k31_exact_sum::finish(gpu[v].values,gpu[v].fixed+1,n);
            } else out.read(gpu[v].values,n);
            std::printf("W=%d mode=%s v%d v2_error_mask=0x%x pair_clamps=%llu",w,mode,v+1,mask,clamps);
            timing[v].print();
            if (mask || clamps) {
                std::puts(" INVALID");
                throw std::runtime_error("sticky device error or clamp");
            }
            Error s,f;
            for (int i=0; i<n; ++i) {
                s.add(gpu[v].values[i],scalar.values[i]);
                f.add(gpu[v].values[i],avx.values[i]);
            }
            s.print("scalar"); f.print("avx2");
            std::puts("");
            q[v].resize(experts*w*inter);
            d[v].resize(experts*w*stripes);
            codes.read(q[v].data(),q[v].size());
            scales.read(d[v].data(),d[v].size());
        }
        Error pair;
        for (int i=0; i<n; ++i) pair.add(gpu[1].values[i],gpu[0].values[i]);
        std::printf("pair W=%d mode=%s",w,mode);
        pair.print("v2_vs_v1");
        const bool same_q=q[0]==q[1] && d[0]==d[1];
        const bool same_sum=!exact || !std::memcmp(gpu[0].fixed+1,gpu[1].fixed+1,n*sizeof(long long));
        std::printf(" same_q8=%d fixed_mismatch=%d\n",int(same_q),!same_sum);
        std::fflush(stdout);
        check(same_q && same_sum,"paired device parity mismatch");
    }
};

int run_bench() {
    check(enabled()==1,"set K31_STRATA_HOT_IQ2_V2=1 under the coordinator lease");
    int count=0;
    K31_CUDA_CHECK(cudaGetDeviceCount(&count));
    check(count==1,"expose exactly one leased device");
    cudaDeviceProp props{};
    K31_CUDA_CHECK(cudaGetDeviceProperties(&props,0));
    check(props.major==8 && props.minor==6 && props.multiProcessorCount>0,"SM86 required");
    std::printf("device=%s SMs=%d seed=0x8631 experts=%d logical_bytes=%zu warmup=%d samples=%d\n",
                props.name,props.multiProcessorCount,experts,weight_bytes,warmup,samples);
    Input a;
    a.fill();
    Bench bench(a,props.multiProcessorCount);
    for (bool exact : {false,true}) {
        Reference scalar{},avx{};
        reference(a,exact,false,scalar);
        reference(a,exact,true,avx);
        check(!std::memcmp(&scalar,&avx,sizeof scalar),"scalar / AVX2 disagreement");
        for (int w : {1,2,4,6,8}) bench.run(a,w,exact,scalar,avx);
    }
    return 0;
}
#endif
} // namespace hot_bench

#ifdef __CUDACC__
int main() try {
    return hot_bench::run_bench();
} catch (const std::exception& e) {
    std::fprintf(stderr,"bench_hot_iq2_v2: %s\n",e.what());
    return 1;
}
#endif
