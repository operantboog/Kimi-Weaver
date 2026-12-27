// Prefill expert chain: engine v1 (control) vs k31_prefill_wide. Synthetic data.
#include <nvml.h>
#include <memory>
#include <map>
#include <string>
#include <numeric>
#include <unistd.h>
#include <time.h>
#define main unused_entry
#include "../../kimi-strata-direct/tests/bench_hot_iq2_v3_vs_v1.cu"
#undef main
#include "../../kimi-strata-direct/csrc/k31_prefill_wide.cuh"
#ifndef GU_NT
#define GU_NT 4
#endif
#ifndef GU_RW
#define GU_RW 16
#endif
#ifndef GU_JOINT
#define GU_JOINT 0
#endif
#ifndef GU_MB
#define GU_MB 2
#endif
#ifndef DN_NT
#define DN_NT 4
#endif
#ifndef DN_RW
#define DN_RW 4
#endif
#ifndef DN_MB
#define DN_MB 4
#endif
#ifndef DG
#define DG 2
#endif
#ifndef DEPTH
#define DEPTH 3
#endif
using namespace bench;
namespace pw=k31_prefill_wide;
static const int counts_big[16]={420,260,190,150,120,100,85,72,61,52,43,36,28,20,12,5};
static const int counts_small[16]={9,1,17,33,8,7,2,31,32,3,5,1,4,6,2,1};
struct Monitor {
    nvmlDevice_t dev{}; unsigned long long t0=0;
    explicit Monitor(const char* bus) {
        require(nvmlInit_v2()==NVML_SUCCESS && nvmlDeviceGetHandleByPciBusId_v2(bus,&dev)==NVML_SUCCESS,"nvml");
    }
    void begin() { timespec t; clock_gettime(CLOCK_REALTIME,&t); t0=t.tv_sec*1000000ull+t.tv_nsec/1000; }
    int foreign() {   // max SM util of any other process since begin()
        unsigned n=0; nvmlDeviceGetProcessUtilization(dev,nullptr,&n,t0);
        std::vector<nvmlProcessUtilizationSample_t> s(n+8); n=s.size();
        if (nvmlDeviceGetProcessUtilization(dev,s.data(),&n,t0)!=NVML_SUCCESS) return 0;
        int m=0; for (unsigned i=0;i<n;++i) if (s[i].pid!=unsigned(getpid())) m=std::max(m,int(s[i].smUtil));
        return m;
    }
};
int main(int argc,char** argv) try {
    std::string regime="shallow", dump; int mutant=0, reps=9; bool small=false, thin=false, lpt=false, warm=false;
    for (int i=1;i<argc;++i) { std::string a=argv[i];
        if (a=="--regime") regime=argv[++i]; else if (a=="--dump") dump=argv[++i];
        else if (a=="--mutant") mutant=atoi(argv[++i]); else if (a=="--reps") reps=atoi(argv[++i]);
        else if (a=="--small") small=true; else if (a=="--thin") thin=true; else if (a=="--lpt") lpt=true; else if (a=="--warm") warm=true; }
    cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop,0));
    char bus[32]; check(cudaDeviceGetPCIBusId(bus,32,0));
    require(!strcmp(bus,"0000:81:00.0")||!strcmp(bus,"0000:C1:00.0"),"refusing: not an allowed lab card");
    size_t fr,tt; check(cudaMemGetInfo(&fr,&tt)); require(fr>(4ull<<30),"too little headroom");
    const bool bw=prop.major==12;
    Random rng;
    const int* counts=small||thin?counts_small:counts_big;
    const int T=small?64:4096, E=16;
    static const int S0[16]={12,12,8,8,6,6,6,6,4,4,4,4,3,3,3,3}, S1[16]={12,12,12,12,12,12,12,12,6,6,6,6,6,6,6,6};
    // batch-local assignments, width-descending per expert
    std::vector<int> tok,width; std::vector<float> wt; std::vector<pw::Job> jobs(E);
    std::vector<uint32_t> gu,dn;
    std::vector<int> slots1,stripes1,tmap1,where1; std::vector<float> w1;  // v1 tiles
    for (int e=0;e<E;++e) {
        std::vector<int> w(counts[e]); for (auto& x:w) { int r=rng.next()%16; x=regime=="full"?12:regime=="deep"?S1[r]:S0[r]; }
        std::sort(w.rbegin(),w.rend());
        auto& j=jobs[e]; j={}; j.offset=size_t((e*7+3)%E)*stripes*stripe; j.begin=tok.size(); j.count=counts[e];
        std::vector<int> perm(T); std::iota(perm.begin(),perm.end(),0);
        for (int i=0;i<counts[e];++i) { std::swap(perm[i],perm[i+rng.next()%(T-i)]);
            tok.push_back(perm[i]); width.push_back(w[i]); wt.push_back((rng.next()%64)?float(1+rng.next()%100)/400.f:0.f);
            for (int s=0;s<w[i];++s) ++j.active[s]; }
        for (int i=0;i<counts[e];) { int n=1; while (n<8&&i+n<counts[e]&&w[i+n]==w[i]) ++n;
            slots1.push_back((e*7+3)%E); stripes1.push_back(w[i]);
            for (int k=0;k<8;++k) { bool v=k<n; tmap1.push_back(v?tok[j.begin+i+k]:-1); w1.push_back(v?wt[j.begin+i+k]:0.f);
                if (v) where1.push_back(int(slots1.size()-1)*8+k); }
            i+=n; }
        for (int s=0;s<12;++s) for (int c=0;c*8*GU_NT<j.active[s];++c) gu.push_back(e|s<<8|c<<12);
        for (int c=0;c*8*DN_NT<j.count;++c) dn.push_back(e|c<<12);
    }
    if (lpt) {
        auto gc=[&](uint32_t i){ int left=jobs[i&255].active[(i>>8)&15]-int(i>>12)*8*GU_NT; return (std::min(left,8*GU_NT)+7)/8; };
        auto dc=[&](uint32_t i){ int c=0; for (int s=0;s<12;++s) { int left=jobs[i&255].active[s]-int(i>>12)*8*DN_NT; if (left>0) c+=2+(std::min(left,8*DN_NT)+7)/8; } return c; };
        std::stable_sort(gu.begin(),gu.end(),[&](uint32_t x,uint32_t y){return gc(x)>gc(y);});
        std::stable_sort(dn.begin(),dn.end(),[&](uint32_t x,uint32_t y){return dc(x)>dc(y);});
    }
    const int A=tok.size(), nt=slots1.size();
    long tile_work=0, need=0; for (int s:stripes1) tile_work+=8*s; for (int w:width) need+=w;
    std::vector<uint8_t> data(bytes);
    for (size_t off=0;off<bytes;off+=matrix) {
        for (int i=0;i<payload;i+=4) { uint32_t u=rng.next(); memcpy(&data[off+i],&u,4); }
        for (int i=0;i<dim;++i) { uint16_t d=0x1000+(rng.next()&1023); memcpy(&data[off+payload+2*i],&d,2); } }
    std::vector<int8_t> x(size_t(T)*dim); for (auto& a:x) a=int(rng.next()%255)-127;
    std::vector<float> xd(T*14); for (auto& d:xd) d=float(8+rng.next()%9)/4096;
    Device<uint8_t> arena(bytes); arena.upload(data.data(),bytes);
    Device<int8_t> dxq(x.size()); dxq.upload(x.data(),x.size()); Device<float> dxd(xd.size()); dxd.upload(xd.data(),xd.size());
    Device<int> dslots(nt),dstr(nt),dtmap(nt*8),dtok(A); Device<float> dw1(nt*8),dwt(A);
    dslots.upload(slots1.data(),nt); dstr.upload(stripes1.data(),nt); dtmap.upload(tmap1.data(),nt*8); dw1.upload(w1.data(),nt*8);
    dtok.upload(tok.data(),A); dwt.upload(wt.data(),A);
    Device<pw::Job> djobs(E); djobs.upload(jobs.data(),E);
    Device<uint32_t> dgu(gu.size()),ddn(dn.size()); dgu.upload(gu.data(),gu.size()); ddn.upload(dn.data(),dn.size());
    Device<float> gate(size_t(nt)*8*inter),hd1(nt*96),hd2(A*12),out(size_t(T)*dim);
    Device<int8_t> hq1(size_t(nt)*8*inter),hq2(size_t(A)*inter);
    Device<unsigned long long> fixed(size_t(T)*dim+1);
    const size_t flush_n=(bw?384ull:32ull)<<20; Device<uint8_t> flush(flush_n);
    uint8_t masks[128][8]; for (int i=0;i<128;++i) for (int j=0;j<8;++j) masks[i][j]=((K31_KSIGNS_IQ2XS[i]>>j)&1)?255:0;
    check(cudaMemcpyToSymbol(c_strata_iq2xxs_grid,K31_IQ2XXS_GRID,sizeof K31_IQ2XXS_GRID));
    check(cudaMemcpyToSymbol(c_strata_ksigns_mask32,masks,sizeof masks));
    cudaEvent_t ev[4]; for (auto& e:ev) check(cudaEventCreate(&e));
    GpuWorkerCtx ctx{};
    pw::Args a{arena.p,dxq.p,dxd.p,djobs.p,dgu.p,ddn.p,dtok.p,dwt.p,hq2.p,hd2.p,out.p,fixed.p,beta,linear};
#ifdef K31_LAB_MUTANTS
    a.mutant=mutant;
#else
    require(!mutant,"build with K31_LAB_MUTANTS");
#endif
#ifdef ENGINE
    auto wave=std::make_unique<pw::Wave>(); Device<pw::Wave> dwave(1);
    std::vector<int> t1(tmap1); require(pw::pack(slots1.data(),stripes1.data(),t1.data(),w1.data(),nt,
        [](int slot){ return uint64_t(slot)*stripes*stripe; },*wave),"pack");
    require(wave->n_tokens==A && !memcmp(wave->token,tok.data(),A*4) && !memcmp(wave->weight,wt.data(),A*4),"pack order");
    require(wave->n_gu==int(gu.size()) && !memcmp(wave->gu,gu.data(),gu.size()*4),"pack items");
    dwave.upload(wave.get(),1); check(pw::setup(prop.major,prop.minor));
#endif
    auto run=[&](int v,bool exact,double* us) {
        if (exact) check(cudaMemsetAsync(fixed.p,0,(size_t(T)*dim+1)*8)); else check(cudaMemsetAsync(out.p,0,size_t(T)*dim*4));
        if (!warm) check(cudaMemsetAsync(flush.p,v+1,flush_n));
        ctx.d_out_fix=exact?fixed.p:nullptr;
        check(cudaEventRecord(ev[0]));
        if (!v) {
            strata_fused_gate_up_situ_imma_kernel<4,false,true><<<dim3(192,nt),128>>>(arena.p,K31_EXP_BYTES,dslots.p,dtmap.p,dw1.p,
                nt,inter,dim,dxq.p,dxd.p,8,beta,linear,gate.p,dstr.p,nullptr,nullptr);
            strata_quantize_q8_kernel<<<nt*96,256>>>(gate.p,nt,8,inter,hq1.p,hd1.p,dstr.p);
            check(cudaEventRecord(ev[1]));
            K31_LAUNCH_DOWN(false,true,ctx,dim3(224,nt),nullptr,arena.p,K31_EXP_BYTES,K31_GATE_BYTES+K31_UP_BYTES,dslots.p,dtmap.p,
                nt,dim,inter,hq1.p,hd1.p,true,8,true,out.p,dstr.p,nullptr,nullptr,ctx.d_out_fix);
        } else {
#ifdef ENGINE
            auto args=a; if (exact) args.out=nullptr; else args.fixed=nullptr;
            check(pw::launch(args,*wave,dwave.p,bw,nullptr,[&]{ check(cudaEventRecord(ev[1])); }));
#else
#ifdef ASYNC
            pw::detail::gate_up_w<GU_NT,DG><<<gu.size(),512,sizeof(pw::detail::Arena<GU_NT,2,DG>)>>>(a);
#elif defined(STAGED)
            pw::detail::gate_up_s<GU_NT,DEPTH><<<gu.size(),512>>>(a);
#else
            pw::detail::gate_up<GU_NT,GU_RW,GU_JOINT,GU_MB><<<gu.size(),32*GU_RW>>>(a);
#endif
            check(cudaEventRecord(ev[1]));
            const dim3 g((224+DN_RW-1)/DN_RW,dn.size());
#ifdef ASYNC
            const size_t ds=sizeof(pw::detail::Arena<DN_NT,1,DEPTH>);
            if (exact) pw::detail::down_w<DN_NT,DEPTH,true><<<g,512,ds>>>(a);
            else pw::detail::down_w<DN_NT,DEPTH,false><<<g,512,ds>>>(a);
#elif defined(STAGED)
            if (exact) pw::detail::down_s<DN_NT,DN_RW,DEPTH,true,DN_MB><<<g,32*DN_RW>>>(a);
            else pw::detail::down_s<DN_NT,DN_RW,DEPTH,false,DN_MB><<<g,32*DN_RW>>>(a);
#else
            if (exact) pw::detail::down<DN_NT,DN_RW,true,DN_MB><<<g,32*DN_RW>>>(a);
            else pw::detail::down<DN_NT,DN_RW,false,DN_MB><<<g,32*DN_RW>>>(a);
#endif
#endif
        }
        check(cudaGetLastError()); check(cudaEventRecord(ev[2])); check(cudaEventSynchronize(ev[2]));
        if (us) for (int i=0;i<3;++i) { float ms; check(cudaEventElapsedTime(&ms,ev[i==1],ev[i==0?1:2])); us[i]=ms*1e3; }
    };
#ifdef ASYNC
    static_assert(GU_NT==DN_NT && DN_RW==16);
    check((pw::detail::allow<GU_NT,DG,DEPTH>()));
#endif
    // correctness
    auto finish=[&]{ auto f=fixed.read(size_t(T)*dim+1); std::vector<float> o(size_t(T)*dim);
        k31_exact_sum::finish(o.data(),reinterpret_cast<long long*>(f.data()+1),o.size()); return std::make_pair(f,o); };
    check(cudaMemset(hq2.p,0x55,size_t(A)*inter)); check(cudaMemset(hd2.p,0xff,A*48));   // NaN poison
    run(0,true,nullptr); auto r0=finish(); auto q0=hq1.read(size_t(nt)*8*inter); auto s0=hd1.read(nt*96);
    run(1,true,nullptr); auto r1=finish(); auto q1=hq2.read(size_t(A)*inter); auto s1=hd2.read(A*12);
    long fd=0,qd=0,sd=0; double sq=0;
    for (size_t i=0;i<r0.first.size();++i) fd+=r0.first[i]!=r1.first[i];
    for (float f:r0.second) sq+=double(f)*f;
    for (int i=0;i<A;++i) for (int s=0;s<width[i];++s) { int z=where1[i]; sd+=memcmp(&s0[z*12+s],&s1[i*12+s],4)!=0;
        for (int b=0;b<256;++b) qd+=q0[size_t(z)*inter+s*256+b]!=q1[size_t(i)*inter+s*256+b]; }
    if (!dump.empty()) {
        auto put=[&](std::string n,const std::vector<float>& v){ FILE* f=fopen((dump+n).c_str(),"wb"); fwrite(v.data(),4,v.size(),f); fclose(f); };
        for (int i=1;i<=20;++i) { run(1,true,nullptr); put(".r"+std::to_string(i)+".f32",finish().second); }
#ifdef K31_LAB_MUTANTS
        for (int i=1;i<=6;++i) { a.mutant=i; run(1,true,nullptr); put(".m"+std::to_string(i)+".f32",finish().second); }
        a.mutant=0;
#endif
        FILE* f=fopen((dump+".ref.f32").c_str(),"wb"); fwrite(r0.second.data(),4,r0.second.size(),f); fclose(f);
        f=fopen((dump+".new.f32").c_str(),"wb"); fwrite(r1.second.data(),4,r1.second.size(),f); fclose(f); }
    printf("card=%s regime=%s assign=%d v1_tiles=%d v1_fill=%.3f gu_items=%zu dn_items=%zu rms=%.4g fixed_diff=%ld hq_diff=%ld hd_diff=%ld clamps=%llu\n",
        bus,regime.c_str(),A,nt,double(need)/tile_work,gu.size(),dn.size(),std::sqrt(sq/r0.second.size()),fd,qd,sd,r1.first[0]);
    if (fd||qd||sd) { puts("MISMATCH"); if (!mutant) return 1; }
    if (mutant||reps<=0) return 0;
    Monitor mon(bus); mon.begin();
    std::vector<double> t[2][3]; unsigned clk[2]={},pw_[2]={}; int n[2]={};
    for (int r=-2;r<reps;++r) for (int o=0;o<2;++o) { int v=o^(r&1); double us[3];
        run(v,false,us); if (r>=0) for (int i=0;i<3;++i) t[v][i].push_back(us[i]); }
    for (int v=0;v<2;++v) { // sustained clocks: loop ~150 ms untimed
        for (int i=0;i<12;++i) { run(v,false,nullptr); unsigned c,p; if (i>3&&!nvmlDeviceGetClockInfo(mon.dev,NVML_CLOCK_SM,&c)&&!nvmlDeviceGetPowerUsage(mon.dev,&p)) { clk[v]+=c; pw_[v]+=p/1000; ++n[v]; } } }
    const int foreign=mon.foreign();
    auto med=[](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    const double gb=0; (void)gb; const char* nm[3]={"gu+q","down","chain"};
    for (int i=0;i<3;++i) { std::vector<double> ra; for (int r=0;r<reps;++r) ra.push_back(t[0][i][r]/t[1][i][r]);
        auto m=std::minmax_element(ra.begin(),ra.end());
        printf("  %-6s v1=%9.1f us wide=%9.1f us  x%.3f [%.3f..%.3f]\n",nm[i],med(t[0][i]),med(t[1][i]),med(ra),*m.first,*m.second); }
    printf("  L2=%s sm_mhz v1=%u wide=%u watts v1=%u wide=%u foreign_sm_util=%d%s\n",warm?"WARM":"COLD",clk[0]/std::max(1,n[0]),clk[1]/std::max(1,n[1]),
        pw_[0]/std::max(1,n[0]),pw_[1]/std::max(1,n[1]),foreign,foreign?"  INCONCLUSIVE":"");
} catch (const std::exception& e) { fprintf(stderr,"bench: %s\n",e.what()); return 2; }
