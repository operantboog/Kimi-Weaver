// Standalone H3. Host build exercises the real CSR and continuation policy.
// CUDA build uses backend excerpts generated in a temporary include directory.
#include "../csrc/k31_prefill_3tier_csr.cuh"
#include "../csrc/k31_mixed_arena.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace k31_prefill;
static_assert(kMaxAssignments == 131072 && kMaxExperts == 640 && kStripeBytes == 709632);
constexpr int dim = 3584, inter = 3072, banks = 2, slots = 16, capacity = 128;
constexpr size_t bytes = 12 * kStripeBytes;
static void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", msg);
        std::exit(1);
    }
}

struct Meta {
    int slot[capacity], width[capacity], map[capacity*8];
    float weight[capacity*8];
    void put(int i, int s, int w, int n, const int* ids, const float* weights) {
        require(i >= 0 && i < capacity && s >= 0 && s < 32 && n > 0 && n <= 8, "tile");
        slot[i] = s;
        width[i] = w;
        for (int j=0; j<8; ++j) {
            map[8*i+j] = j<n ? ids[j] : -1;
            weight[8*i+j] = j<n ? weights[j] : 0.f;
        }
    }
};

// Four 16-expert waves, close to B*K/E tokens per expert. Unique destinations
// within a wave keep FP32 scatter order deterministic across both transports.
constexpr int waves = 4;
static int make_meta(Meta& m, int B, int wave) {
    const int count = (B*16+615)/616;
    require(count*slots <= B && slots*((count+7)/8) <= capacity, "probe shape");
    int nt = 0;
    for (int e=0; e<slots; ++e) {
        for (int t=0; t<count; t+=8) {
            int ids[8];
            float weights[8];
            for (int j=0; j<8; ++j) {
                ids[j] = (wave*count*slots + e*count + t+j) % B;
                weights[j] = (e+1)/256.f;
            }
            m.put(nt++, (wave%banks)*slots+e, 12, std::min(8,count-t), ids, weights);
        }
    }
    return nt;
}

#ifndef __CUDACC__
#include <thread>
#include "../csrc/k31_strata_fable.hpp"
#include "../csrc/chimera_v13_cold_store.hpp"

// Replay only the packing and layout calculations. No backing store or index.
static void admission() {
    using Store=k31_chimera::HugeColdStore;
    constexpr size_t cap=k31_strata_fable::max_cold_payload;
    static_assert(bytes==3*Store::model_slab_record_bytes);
    constexpr size_t needed=92*616-cap/bytes;
    require(needed==2831 && (92*616-2976)*bytes==457252798464ULL &&
            (92*616-2550)*bytes==460880437248ULL, "payload boundary");
    struct Layer {
        std::array<Store::Source,3> slab;
        std::array<unsigned,616> widths{};
        unsigned resident_width(unsigned e) const { return widths.at(e); }
    };
    std::vector<Layer> layers(92);
    constexpr int budgets[] = {1029,1198,1065,544};
    uint32_t counts[616]{};
    int frozen=0;
    for (int il=1; il<=92; ++il) {
        auto& layer=layers[il-1];
        for (auto& src:layer.slab) src={"synthetic",0,616*Store::model_slab_record_bytes};
        std::vector<int> stripes;
        for (int r=0; r<4; ++r) {
            int g=(r+il-1)%4;
            stripes.push_back(k31_mixed_arena::layer_budget(budgets[g],il,g,92));
        }
        auto seeds=k31_mixed_arena::pack(counts,616,stripes,8,{192,0});
        int mutable_id=-1;
        for (const auto& rank:seeds) for (auto seed:rank) {
            require(seed.stripes==12 && !layer.widths.at(seed.expert), "full seed");
            layer.widths[seed.expert]=12;
            mutable_id=std::max(mutable_id,seed.expert);
            ++frozen;
        }
        layer.widths.at(mutable_id)=0;
        --frozen;
    }
    auto plan=Store::make_layout(layers);
    require(frozen==3744 && plan.payload_bytes==450712829952ULL && plan.payload_bytes<=cap,
            "full seed projection");
    std::printf("full seed replay: frozen=%d payload=%zu mapping=%zu cap=%zu\n",
                frozen,plan.payload_bytes,plan.mapping_bytes,cap);
}

static void fixture(int B, int E, int K, bool concentrated, bool exact) {
    auto ptr = std::make_unique<FlatCsr>();
    auto& c = *ptr;
    constexpr int sched[] = {12,12,8,8,6,6,6,6,4,4,4,4,3,3,3,3};
    require(B <= kMaxAssignments/K, "chunk");
    std::vector<int> maxima(E);
    for (int t=0; t<B; ++t) for (int k=0; k<K; ++k) {
        int i = t*K+k, e = (k + (concentrated ? 0 : 37*t)) % E;
        c.routed_expert[i] = e;
        c.routed_weight[i] = float(i+1);
        c.routed_width[i] = sched[std::min(k,15)];
        maxima[e] = std::max(maxima[e], exact ? 12 : int(c.routed_width[i]));
    }
    c.build(E,B,K,exact);
    require(c.offset[E] == B*K && c.assignments == B*K, "offset sentinel");
    ColdSlots policy;
    int resident[32], last[32];
    std::fill_n(resident,32,-1);
    std::fill_n(last,32,-1);
    std::vector<int> seen(B*K);
    int cpu=0, wave=0, off=0, uploads=0, e=0, tiles=0, active=0;
    uint64_t uploaded=0, wanted=0;
    for (int i=0; i<E; ++i) {
        require(c.max_width[i] == maxima[i] && c.count[i] <= B, "prefix/count");
        wanted += maxima[i]*kStripeBytes;
        active += c.count[i] != 0;
        cpu = c.append_cpu_tasks(i,cpu);
    }
    while (e<E) {
        const int bank=wave%2;
        std::array<bool,32> used{};
        int nt=0, fresh=0;
        Meta meta{};
        while (e<E && nt<capacity) {
            if (!c.count[e]) { ++e; continue; }
            int s = policy.acquire(bank,off!=0,used);
            if (s<0) break;
            require(s<32 && !used[s], "slot alias");
            used[s] = true;
            if (!off) {
                require(s/16==bank && ++fresh<=16, "bank");
                require(policy.last_read_bank[s] == last[s], "last reader");
                resident[s]=e;
                ++uploads;
                uploaded += c.max_width[e]*kStripeBytes;
            }
            require(resident[s]==e, "continuation");
            last[s]=bank;
            while (off<c.count[e] && nt<capacity) {
                auto t=c.tile(e,off);
                require(t.begin==c.offset[e]+off && t.begin+t.count<=c.offset[e+1], "bounds");
                auto u=c.cpu_tasks[tiles++];
                require(t.expert==u.expert && t.begin==u.begin && t.count==u.count && t.width==u.width, "CPU");
                meta.put(nt,s,t.width,t.count,&c.token[t.begin],&c.weight[t.begin]);
                for (int j=0; j<8; ++j) {
                    int a=nt*8+j, row=meta.map[a], i=int(meta.weight[a])-1;
                    if (j>=t.count) require(row==-1 && i==-1, "padding");
                    else require(i>=0 && i<B*K && i/K==row && c.routed_expert[i]==e &&
                                 (exact ? 12 : c.routed_width[i])==t.width && !seen[i]++, "route");
                }
                ++nt;
                off+=t.count;
            }
            policy.finish(s,off<c.count[e]);
            if (off==c.count[e]) { ++e; off=0; }
        }
        require(nt || e==E, "progress");
        for (int s=0; s<32; ++s) if (used[s]) policy.last_read_bank[s]=bank;
        ++wave;
    }
    require(cpu==tiles && uploads==active && uploaded==wanted &&
            std::count(seen.begin(),seen.end(),1)==B*K, "coverage");
    if (concentrated && exact) require(tiles==K*((B+7)/8), "skew");
}

int main() {
    admission();
    std::vector<std::thread> workers;
    for (int B : {9, 255, 256, 512, 1023, 1024, 1025, 2048, 2049, 4095, 4096, 8192})
    {
        for (bool skew : {false,true}) for (bool exact : {false,true})
            workers.emplace_back(fixture,B,616,16,skew,exact);
        for (auto& worker : workers) worker.join();
        workers.clear();
    }
    fixture(4096,640,32,false,false);
    fixture(kMaxAssignments/640,640,640,true,true);
    require(k31_mixed_arena::reusable_prefix(73,74,8,12)==8 &&
            k31_mixed_arena::reusable_prefix(74,74,8,12)==0, "suffix gate");
    for (int B : {1024,2048}) for (int w=0; w<waves; ++w) {
        Meta m{};
        int nt = make_meta(m,B,w);
        std::vector<int> count(B);
        for (int i=0; i<nt*8; ++i) {
            int t = m.map[i];
            require(t==-1 ? m.weight[i]==0 : (t>=0 && t<B && !count[t]++), "scatter");
        }
        require(std::count(count.begin(),count.end(),1)==slots*((B*16+615)/616), "probe rows");
    }
    std::printf("50 CSR cases passed, FlatCsr=%zu, Meta=%zu\n",sizeof(FlatCsr),sizeof(Meta));
}
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../csrc/iq2_xxs_tables.cuh"
#include "../csrc/k31_exact_sum.h"
#include "h3_backend.inc"
static_assert(K31_EXP_BYTES==bytes && K31_DIM==dim && K31_INTER==inter &&
              K31_MAX_TOK==8 && K31_MAX_BATCH_EXP==2*capacity && K31_STAGING_SLOTS==2*slots);

static void check(cudaError_t err) {
    require(err==cudaSuccess,cudaGetErrorString(err));
}

template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p,n*sizeof(T))); }
    ~Buffer() { check(cudaFree(p)); }
    void upload(const std::vector<T>& v) {
        check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
};

struct Event {
    cudaEvent_t e;
    Event() { check(cudaEventCreate(&e)); }
    ~Event() { check(cudaEventDestroy(e)); }
    void mark(cudaStream_t s) { check(cudaEventRecord(e,s)); }
    void wait(cudaStream_t s) { check(cudaStreamWaitEvent(s,e,0)); }
    float since(const Event& a) const {
        float ms=0;
        check(cudaEventElapsedTime(&ms,a.e,e));
        require(std::isfinite(ms) && ms>0, "timer");
        return ms;
    }
};

constexpr int maxB = 2048;
constexpr size_t slab = slots*bytes, cells = maxB*dim;
struct Pipeline {
    Buffer<uint8_t> stage{banks*slab};
    Buffer<int8_t> xq{cells}, hq{capacity*8*inter};
    Buffer<float> xd{cells/256}, gate{capacity*8*inter}, hd{capacity*8*inter/256}, out{cells};
    Buffer<Meta> meta{waves};
    cudaStream_t dma, compute;
    Event start, before[waves], ready[waves], begin[waves], done[waves];
    uint8_t *host=nullptr, *mapped=nullptr;
    int nt[waves]{};

    Pipeline() {
        check(cudaStreamCreateWithFlags(&dma,cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));
        check(cudaHostAlloc(&host,waves*slab,cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&mapped,host,0));
        uint32_t seed=123;
        auto next=[&]() { seed=1664525u*seed+1013904223u; return seed; };
        for (size_t base=0; base<waves*slab; base+=K31_STRIPE_SUBMAT_BYTES) {
            for (size_t i=0; i<K31_STRIPE_SUBMAT_QS; i+=4) {
                uint32_t word=next();
                std::memcpy(host+base+i,&word,4);
            }
            for (int i=0; i<dim; ++i) {
                uint16_t scale=0x1000+(next()>>22);
                std::memcpy(host+base+K31_STRIPE_SUBMAT_QS+2*i,&scale,2);
            }
        }
        std::vector<int8_t> q(cells);
        for (auto& a:q) a=int(next()%255)-127;
        xq.upload(q);
        xd.upload(std::vector<float>(cells/256,1.f/512));
        uint8_t masks[128][8];
        for (int i=0;i<128;++i) for (int j=0;j<8;++j)
            masks[i][j]=((K31_KSIGNS_IQ2XS[i]>>j)&1)?255:0;
        check(cudaMemcpyToSymbol(c_strata_iq2xxs_grid,K31_IQ2XXS_GRID,sizeof K31_IQ2XXS_GRID));
        check(cudaMemcpyToSymbol(c_strata_ksigns_mask32,masks,sizeof masks));
    }
    ~Pipeline() {
        check(cudaFreeHost(host));
        check(cudaStreamDestroy(dma));
        check(cudaStreamDestroy(compute));
    }

    void prepare(int B) {
        std::vector<Meta> v(waves);
        for (int w=0; w<waves; ++w) nt[w]=make_meta(v[w],B,w);
        meta.upload(v);
        check(cudaDeviceSynchronize());
    }

    void upload(int w, bool ce) {
        auto dst = stage.p + (w%banks)*slab;
        DmaGatherBatch batch{};
        // DirectStore has three slab-major source ranges per expert.
        constexpr size_t chunk = bytes/3;
        static_assert(3*slots <= DmaGatherBatch::capacity && chunk%sizeof(uint4)==0);
        for (int i=0; i<slots; ++i) for (int j=0; j<3; ++j) {
            size_t offset = w*slab+(j*slots+i)*chunk;
            auto target = dst+i*bytes+j*chunk;
            if (ce) {
                check(cudaMemcpyAsync(target,host+offset,chunk,cudaMemcpyHostToDevice,dma));
            } else {
                constexpr unsigned vectors=chunk/sizeof(uint4);
                constexpr unsigned tile=DmaGatherBatch::vectors_per_tile;
                batch.tiles+=(vectors+tile-1)/tile;
                batch.copies[batch.count++]={reinterpret_cast<const uint4*>(mapped+offset),
                    reinterpret_cast<uint4*>(target),vectors,batch.tiles};
            }
        }
        if (!ce) strata_dma_gather_uint4<<<48,256,0,dma>>>(batch);
        check(cudaGetLastError());
    }

    void consume(int w) {
        int n=nt[w];
        Meta* m=meta.p+w;
        strata_fused_gate_up_situ_imma_kernel<4,false,true><<<dim3(192,n),128,0,compute>>>(
            stage.p,bytes,m->slot,m->map,m->weight,n,inter,dim,xq.p,xd.p,8,7.f,7.f,gate.p,m->width);
        strata_quantize_q8_kernel<<<n*8*12,256,0,compute>>>(gate.p,n,8,inter,hq.p,hd.p,m->width);
        strata_multi_expert_imma_kernel<4,false,true,false><<<dim3(224,n),128,0,compute>>>(
            stage.p,bytes,2*K31_GATE_BYTES,m->slot,m->map,n,dim,inter,hq.p,hd.p,true,8,true,out.p,m->width);
        check(cudaGetLastError());
    }

    void run(int B, bool ce, int trial, std::vector<float>& result) {
        check(cudaMemsetAsync(out.p,0,result.size()*sizeof(float),dma));
        check(cudaMemsetAsync(stage.p,0,banks*slab,dma));
        start.mark(dma);
        for (int w=0; w<waves; ++w) {
            if (w>=banks) done[w-banks].wait(dma);
            before[w].mark(dma);
            upload(w,ce);
            ready[w].mark(dma);
            ready[w].wait(compute);
            begin[w].mark(compute);
            consume(w);
            done[w].mark(compute);
        }
        check(cudaEventSynchronize(done[waves-1].e));
        float wall=done[waves-1].since(start), copy=0, math=0;
        for (int w=0; w<waves; ++w) {
            copy+=ready[w].since(before[w]);
            math+=done[w].since(begin[w]);
        }
        check(cudaMemcpy(result.data(),out.p,result.size()*sizeof(float),cudaMemcpyDeviceToHost));
        if (trial>=0) std::printf("B=%d trial=%d mode=%s bytes=%zu copy_ms=%.4f math_ms=%.4f span_ms=%.4f\n",
            B,trial,ce?"ce":"sm",waves*slab,copy,math,wall);
    }
};

int main(int argc, char** argv) {
    require(argc==2 && !std::strcmp(argv[1],"--lead-a5"), "requires --lead-a5");
    int count=0;
    check(cudaGetDeviceCount(&count));
    require(count==1,"isolate one leased device");
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p,0));
    require(((p.major==8 && p.minor==6) || (p.major==12 && p.minor==0)) && p.canMapHostMemory,
            "requires SM86 or SM120 with host memory mapping");
    size_t free=0,total=0;
    check(cudaMemGetInfo(&free,&total));
    require(free>=(1024ull<<20),"need 512 MiB budget plus floor");
    Pipeline pipeline;
    check(cudaMemGetInfo(&free,&total));
    require(free>=(512ull<<20),"floor after allocation");
    for (int B : {1024,2048}) {
        pipeline.prepare(B);
        std::vector<float> ref(B*dim), test(ref.size());
        for (int trial=-1; trial<4; ++trial) {
            bool first_ce=trial>=0 && trial%2;
            pipeline.run(B,first_ce,trial,first_ce?test:ref);
            pipeline.run(B,!first_ce,trial,first_ce?ref:test);
            bool nonzero=false;
            for (float f:ref) {
                require(std::isfinite(f),"nonfinite");
                nonzero |= f!=0;
            }
            require(nonzero && !std::memcmp(ref.data(),test.data(),ref.size()*sizeof(float)), "FP32 parity");
        }
        std::printf("B=%d finite bitwise parity PASS\n",B);
    }
}
#endif
