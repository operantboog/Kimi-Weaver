// Reuse the checked matry_v1 control, synthetic inputs and RAII buffers.
// Only the entry point below is callable as the standalone program.
#define main unused_v3_entry
#include "bench_hot_iq2_v3_vs_v1.cu"
#undef main
#include "../csrc/k31_hot_iq2_imma_v4_sm86.cuh"

namespace mixed {
using namespace bench;
struct Layout {
    int ids[experts], limits[experts], widths[experts*max_w];
    uint64_t offsets[experts];
    float wt[experts*max_w];
    size_t used=0;

    Layout(int w,bool partial) {
        const int sizes[]={12,8,6,4,3};
        for (int i=0;i<experts;++i) {
            offsets[i]=used;
            used+=sizes[i%5]*size_t(stripe);
        }
        for (int e=0;e<experts;++e) {
            ids[e]=(e*7+3)%experts;
            limits[e]=sizes[ids[e]%5];
            for (int t=0;t<w;++t) {
                int j=e*w+t;
                widths[j]=partial?std::min(limits[e],sizes[(e+t)%5]):limits[e];
                wt[j]=partial && (e+3*t)%7==0?0.f:float(1+(e+3*t)%experts)/136.f;
            }
        }
    }
};

struct Probe : Bench {
    Device<uint64_t> offsets{experts};
    Device<int> widths{routes};
    void compare(int w,bool partial,bool exact) {
        const int n=w*dim, et=experts*w;
        Layout l(w,partial);
        slots.upload(l.ids,experts);
        limits.upload(l.limits,experts);
        weights.upload(l.wt,et);
        widths.upload(l.widths,et);
        offsets.upload(l.offsets,experts);
        ctx.d_slot_byte_offsets=offsets.p;
        ctx.d_out_fix=exact?fixed.p:nullptr;
        k31_hot_v2::Metadata meta{w,w,experts,experts,beta,linear,{l.ids,experts},{},
            {l.limits,experts},{l.widths,routes},{l.wt,routes},{l.offsets,experts}};
        k31_hot_v2::Buffers buffers{{arena.p,l.used},{in.p->xq,cells},{in.p->xd,max_w*blocks},
            {hq.p,routes*inter},{hd.p,routes*stripes},{},{},{error.p,1}};
        if (exact) buffers.fixed={reinterpret_cast<long long*>(fixed.p),cells+1};
        else buffers.out={out.p,cells};
        k31_hot_v2::Plan plan{};
        require(k31_hot_v2::prepare(meta,buffers,plan),"plan rejected");
        check(cudaMemset(error.p,0,sizeof(unsigned)));
        check(cudaMemset(fixed.p,0,sizeof(unsigned long long)));
        Samples us[2]{}, ratios{};
        auto pass=[&](int v,int trial) {
            if (exact) check(cudaMemsetAsync(fixed.p+1,0,n*sizeof(unsigned long long)));
            else check(cudaMemsetAsync(out.p,0,n*sizeof(float)));
            check(cudaEventRecord(start));
            if (v) check(k31_hot_v4::enqueue(plan,gate.p,nullptr));
            else matry_v1(ctx,experts,w,beta,linear,slots.p,weights.p,
                          limits.p,partial?widths.p:nullptr);
            check(cudaGetLastError());
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            if (trial>=0) {
                float ms;
                check(cudaEventElapsedTime(&ms,start,stop));
                require(ms>0 && std::isfinite(ms),"invalid duration");
                us[v][trial]=double(ms)*1000;
            }
        };
        // Check every active element before timing. Inactive scratch has
        // distinct poison to expose missing writes and cross-arm reuse.
        Snapshot snap[2];
        for (int v=0;v<2;++v) {
            check(cudaMemset(gate.p,0xff,et*inter*sizeof(float)));
            check(cudaMemset(hq.p,v?0x55:0xaa,et*inter));
            check(cudaMemset(hd.p,0xff,et*stripes*sizeof(float)));
            pass(v,-1);
            auto& s=snap[v];
            s.gate=gate.read(et*inter); s.hq=hq.read(et*inter); s.hd=hd.read(et*stripes);
            if (exact) {
                s.fixed=fixed.read(n+1);
                s.out.resize(n);
                std::vector<long long> signed_sum(n);
                std::memcpy(signed_sum.data(),s.fixed.data()+1,n*sizeof(long long));
                k31_exact_sum::finish(s.out.data(),signed_sum.data(),n);
            } else s.out=out.read(n);
        }
        auto& a=snap[0]; auto& b=snap[1];
        Comparison act, scale, final;
        int qdiff=0, fdiff=0;
        for (int i=0;i<et;++i) for (int k=0;k<l.limits[i/w];++k) {
            int j=i*stripes+k;
            const bool masked=partial && k>=l.widths[i];
            scale.add(masked?0.f:a.hd[j],b.hd[j]);
            for (int u=256*j;u<256*(j+1);++u) {
                act.add(a.gate[u],b.gate[u]);
                qdiff+=(masked?0:a.hq[u])!=b.hq[u];
            }
        }
        for (int i=0;i<n;++i) {
            final.add(a.out[i],b.out[i]);
            if (exact) fdiff+=a.fixed[i+1]!=b.fixed[i+1];
        }
        const bool valid=std::any_of(a.out.begin(),a.out.end(),[](float f){return f!=0.f;})
                         && act.valid(true) && scale.valid(true) && !qdiff && !fdiff && final.valid(exact)
                         && !error.read(1)[0] && !fixed.read(1)[0];
        if (valid) {
            for (int i=-warmup;i<trials;++i) {
                const int first=(i+warmup)%2;
                pass(first,i); pass(1-first,i);
                if (i>=0) ratios[i]=us[0][i]/us[1][i];
            }
        }
        const unsigned flags=error.read(1)[0];
        const auto clamps=fixed.read(1)[0];
        const bool ok=valid && !flags && !clamps;
        std::printf("W=%d partial=%d mode=%s max_abs_err=%.17g nonfinite=%d gate_bits_diff=%d"
                    " scale_bits_diff=%d q8_diff=%d out_bits_diff=%d fixed_diff=%d flags=%u clamps=%llu",
                    w,int(partial),exact?"EXACT_SUM":"FP32",final.max_abs_err,
                    final.nonfinite+act.nonfinite+scale.nonfinite,act.different,scale.different,
                    qdiff,final.different,fdiff,flags,clamps);
        if (ok) {
            const double v1=median(us[0]),v4=median(us[1]);
            std::printf(" v1_us=%.9g v4_us=%.9g speedup=%.17g median_pair_speedup=%.17g\n",
                        v1,v4,v1/v4,median(ratios));
        } else std::puts(" INVALID");
        std::fflush(stdout);
        require(ok,"parity, finite or clamp check failed");
    }
};

int run() {
    const auto* visible=std::getenv("CUDA_VISIBLE_DEVICES");
    if (visible && !*visible) { std::puts("SKIP GPU disabled"); return 0; }
    const auto* opt=std::getenv("K31_HOT_IQ2_V4_LEASE");
    require(visible && opt && !std::strcmp(opt,"1"),"requires explicit Lead lease and device");
    const auto begin=std::chrono::steady_clock::now();
    int devices=0;
    check(cudaGetDeviceCount(&devices));
    require(devices==1,"expose one leased device");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    require((prop.major==8 && prop.minor==6) || (prop.major==12 && prop.minor==0),
            "requires SM86 or SM120");
    std::printf("device=%s SMs=%d seed=0x8631 experts=%d warmup_pairs=%d trial_pairs=%d\n",
                prop.name,prop.multiProcessorCount,experts,warmup,trials);
    {
        Probe test;
        for (bool s:{false,true}) for (int w=1;w<=8;++w) for (bool exact:{false,true}) {
            require(std::chrono::steady_clock::now()-begin<std::chrono::seconds(13),"lease time budget");
            test.compare(w,s,exact);
        }
    }
    check(cudaDeviceReset());
    std::puts("PASS 32 pairs");
    return 0;
}
} // namespace mixed

int main() try {
    return mixed::run();
} catch (const std::exception& e) {
    std::fprintf(stderr,"hot IQ2 v4: %s\n",e.what());
    return 1;
}
