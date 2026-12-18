#include "k31_hot_iq2_v2_cpu.hpp"
#include <array>
#include <cstdio>
#include <random>
#include <thread>

using namespace k31_hot_v2;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); std::abort(); } } while (0)
template<class T> View<T> view(std::vector<T>& a) { return {a.data(),a.size()}; }
template<class T> bool same(const std::vector<T>& a,const std::vector<T>& b) {
    return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(T))==0;
}
struct Data {
    std::vector<uint8_t> arena=std::vector<uint8_t>(expert+stripe+64);
    alignas(16) int8_t q[dim*8];
    float d[blocks*8];
    Data() {
        std::mt19937 rng(86);
        for (auto& i:q) i=int(rng()%256)-128;
        for (auto& i:d) i=float(1+rng()%101)*0.000013f;
        for (int s=0;s<13;++s) for (int m=0;m<3;++m) {
            uint8_t* mat=arena.data()+64+s*709632+m*236544;
            for (int i=0;i<3584;++i) {
                // One dense stripe and a sparse multi-stripe bank. Exercise
                // all four reduction buckets and both edges of a row tile.
                int row=m==2?i:i/14;
                if (s<12 && row!=0 && row!=15 && row!=16 && row!=255 && row!=3583) continue;
                for (int k=0;k<64;++k) mat[64*i+k]=uint8_t(rng());
                uint16_t bits=uint16_t(0x0c00+(rng()%1536));
                std::memcpy(mat+229376+2*i,&bits,2);
            }
        }
    }
};
struct Result {
    std::vector<int8_t> q;
    std::vector<float> d,fp;
    std::vector<long long> fix;
    unsigned error=99;
    explicit Result(int n): q(n*inter,42),d(n*12,-1),fp(8*dim),fix(8*dim+1) {}
    Buffers bind(const Data& a,bool exact) {
        return {{a.arena.data(),a.arena.size()},{a.q,dim*8},{a.d,blocks*8},view(q),view(d),
                exact?View<float>{}:view(fp),exact?view(fix):View<long long>{},{&error,1}};
    }
    void compare(const Result& r,bool exact) const {
        CHECK(!error && same(q,r.q) && same(d,r.d));
        CHECK(exact ? same(fix,r.fix) : same(fp,r.fp));
    }
};

// Independently walk the split payload / half tables in backend row order.
// 32 lanes own 4 bytes each in both K halves, with one odd multiplier per 32.
float refblock(const uint8_t* a,int i,const int8_t* q,float d,float acc) {
    uint16_t bits;
    std::memcpy(&bits,a+229376+2*i,2);
    if (!bits) return acc;
    int sum=0;
    for (int ib=0;ib<8;++ib) {
        uint64_t pack;
        std::memcpy(&pack,a+64*i+8*ib,8);
        int dot=0;
        for (int k=0;k<32;++k) {
            int j=k/8, h=k%8;
            int sign=K31_KSIGNS_IQ2XS[(pack>>(32+7*j))&127];
            int w=(K31_IQ2XXS_GRID[(pack>>(8*j))&255]>>(8*h))&255;
            dot+=q[ib*32+k]*((sign&(1<<h))?-w:w);
        }
        sum+=dot*(2*int(pack>>60)+1);
    }
    return std::fma(float(sum),(_cvtsh_ss(bits)*0.125f)*d,acc);
}
Result oracle(const Data& a,const Metadata& m) {
    Result r(m.w*m.count);
    for (int e=0;e<m.count;++e) for (int t=0;t<m.w;++t) {
        int et=e*m.w+t, src=m.tok_map.p?m.tok_map.p[e*8+t]:t;
        int ns=m.exp_stripes.p?m.exp_stripes.p[e]:12;
        if (m.token_stripes.p) ns=std::min(ns,m.token_stripes.p[et]);
        if (src<0 || !m.weights.p[et]) continue;
        const int slot=m.slot_ids.p[e];
        const auto* base=a.arena.data()+(m.slot_byte_offsets.p?m.slot_byte_offsets.p[slot]:slot*8515584);
        float v[256];
        for (int s=0;s<ns;++s) {
            float mx=0;
            for (int row=0;row<256;++row) {
                float gu[2]{};
                for (int j=0;j<2;++j) for (int warp=0;warp<4;++warp) {
                    float acc=0;
                    for (int k=warp;k<14;k+=4)
                        acc=refblock(base+s*709632+j*236544,row*14+k,
                                     a.q+src*3584+256*k,a.d[src*14+k],acc);
                    gu[j]+=acc;
                }
                float g=gu[0],u=gu[1];
                float act=m.beta*std::tanh(g/m.beta)*(1.f/(1.f+std::exp(-g)));
                if (m.linear>0) u=m.linear*std::tanh(u/m.linear);
                v[row]=m.weights.p[et]*act*u;
                mx=std::max(mx,std::fabs(v[row]));
            }
            float scale=mx/127.f;
            r.d[et*12+s]=scale;
            for (int k=0;k<256;++k)
                r.q[et*3072+s*256+k]=int8_t(std::clamp(std::lrint(v[k]*(scale?1.f/scale:0.f)),-127L,127L));
        }
        for (int row=0;row<3584;++row) {
            float total=0;
            for (int warp=0;warp<4;++warp) {
                float acc=0;
                for (int s=warp;s<ns;s+=4)
                    acc=refblock(base+s*709632+473088,row,r.q.data()+3072*et+256*s,r.d[et*12+s],acc);
                total+=acc;
            }
            int index=src*3584+row;
            r.fp[index]+=total;
            auto term=k31_exact_sum::to_fixed(total);
            r.fix[0]+=term.clamped;
            r.fix[index+1]+=term.fixed;
        }
    }
    return r;
}
void parity(const Data& a,const Metadata& m) {
    Result ref=oracle(a,m);
    for (bool exact:{false,true}) {
        Result scalar(m.count*m.w),vec(m.count*m.w);
        CHECK(forward<false>(m,scalar.bind(a,exact)));
        CHECK(forward<true>(m,vec.bind(a,exact)));
        scalar.compare(ref,exact);
        vec.compare(ref,exact);
    }
}
void sweep(const Data& a,int w) {
    int slot=1, map[8], width[8];
    uint64_t offsets[]={64+expert,64};
    float weight[8];
    for (int s=1;s<=12;++s) for (int k=1;k<=12;++k) {
        for (int i=0;i<8;++i) {
            map[i]=-1; width[i]=k; weight[i]=0.75f;
        }
        int active=(k+s)%w;
        map[active]=(s+3*k)%8;
        Metadata m{w,8,1,2,3.25f,k%2?1.5f:0.f,{&slot,1},{map,8},{&s,1},{width,8},{weight,8},{offsets,2}};
        parity(a,m);
    }
}
void controls(Data& a) {
    CHECK(parse(nullptr)==0 && parse("0")==0 && parse("1")==1);
    for (const char* bad:{""," 1","01","2","0 ","yes","1\n","-1","+1"}) CHECK(parse(bad)==-1);
    CHECK(!unsetenv("K31_STRATA_HOT_IQ2_V2") && enabled()==0);
    CHECK(!setenv("K31_STRATA_HOT_IQ2_V2","1",1) && enabled()==1);
    CHECK(!setenv("K31_STRATA_HOT_IQ2_V2","yes",1) && enabled()==-1);
    CHECK(!setenv("K31_STRATA_HOT_IQ2_V2","0",1) && enabled()==0);
    constexpr auto lut=tables();
    for (int g=0;g<256;++g) for (int si=0;si<128;++si) for (int h=0;h<2;++h) {
        auto mask=lut.sign[h][si], bits=(lut.grid[h][g]^mask)+(mask&0x01010101u);
        for (int j=0;j<4;++j) {
            int k=j+4*h, mag=(K31_IQ2XXS_GRID[g]>>(8*k))&255;
            CHECK(int8_t(bits>>(8*j))==((K31_KSIGNS_IQ2XS[si]>>k)&1?-mag:mag));
        }
    }
    float v[256]={127.f,0.5f,1.5f,2.5f,-1.5f,-2.5f};
    int8_t codes[256];
    float d;
    CHECK(quantize(v,codes,d) && d==1 && codes[1]==0 && codes[2]==2 && codes[3]==2 &&
          codes[4]==-2 && codes[5]==-2);
    v[0]=INFINITY;
    CHECK(!quantize(v,codes,d));
    int ids[]={1,0}, s[]={12,1}, map[16], widths[16];
    float weights[16];
    uint64_t offsets[]={64+expert,64};
    for (int i=0;i<16;++i) {
        map[i]=7-i%8; weights[i]=(i-3)*0.13f; widths[i]=i<8?i+1:1;
    }
    widths[3]=0;
    Metadata m{8,8,2,2,2.f,1.f,{ids,2},{map,16},{s,2},{widths,16},{weights,16},{offsets,2}};
    parity(a,m);
    auto ref=oracle(a,m);
    CHECK(std::count_if(ref.fp.begin(),ref.fp.end(),[](float f){return f!=0;})>dim);
    m.tok_map={}; m.token_stripes={};
    parity(a,m);
    m.count=1; m.w=1; m.exp_stripes={};
    weights[0]=1.f;
    parity(a,m);
    Result r(1);
    Buffers b=r.bind(a,false);
    Plan p{};
    CHECK(prepare(m,b,p));
    auto reject=[&](Metadata bad,Buffers buf) {
        CHECK(!forward<false>(bad,buf) && !forward<true>(bad,buf));
    };
    for (int i:{0,9,-1}) { auto bad=m; bad.w=i; reject(bad,b); }
    for (int i:{0,13,-1}) { auto bad=m; bad.exp_stripes={&i,1}; reject(bad,b);
        bad=m; bad.token_stripes={&i,1}; reject(bad,b); }
    for (int i:{-2,8}) { auto bad=m; bad.tok_map={map,8}; map[0]=i; reject(bad,b); }
    for (int i:{-1,2}) { auto bad=m; bad.slot_ids={&i,1}; reject(bad,b); }
    for (uint64_t off:{uint64_t(1),uint64_t(128+stripe),UINT64_MAX-15}) {
        offsets[1]=off; reject(m,b);
    }
    offsets[1]=64;
    auto bad=m; bad.slot_byte_offsets.n=1; reject(bad,b);
    bad=m; bad.weights={}; reject(bad,b);
    bad=m; bad.beta=0; reject(bad,b);
    bad=m; bad.linear=NAN; reject(bad,b);
    bad=m; bad.count=257; reject(bad,b);
    bad=m; bad.tok_map={map,1}; reject(bad,b);
    auto z=b; z.hq.n--; reject(m,z);
    z=b; z.arena.n=expert+63; reject(m,z);
    z=b; z.xd.n--; reject(m,z);
    z=b; z.hd.p=reinterpret_cast<float*>(z.hq.p); reject(m,z);
    z=b; z.hq.p++; reject(m,z);
    z=b; z.error={}; reject(m,z);
    z=b; z.xq.n=SIZE_MAX; reject(m,z);
    z=b; z.fixed=view(r.fix); reject(m,z);
    z=r.bind(a,true); z.fixed.n--; reject(m,z);
    z=b; z.out.n--; reject(m,z);
    z=b; z.hq.p=const_cast<int8_t*>(b.xq.p)+4; reject(m,z);
    weights[0]=NAN; reject(m,b); weights[0]=1.f;
    float old=a.d[0]; a.d[0]=INFINITY; reject(m,b); a.d[0]=old;
    for (int j=0;j<3;++j) {
        auto& high=a.arena[64+11*stripe+j*matrix+payload+1];
        auto save=high; high=0x7e; reject(m,b); high=save;
    }
    bad=m; bad.count=2; bad.exp_stripes={s,2}; offsets[0]=64+stripe;
    Result pair(2); reject(bad,pair.bind(a,true));
    offsets[0]=64+expert;
    // Fixed stride, a real nonzero slot and no offsets.
    bad=m; bad.slot_byte_offsets={}; int one=1; bad.exp_stripes={&one,1};
    auto fixed_stride=b; fixed_stride.arena={a.arena.data()+64,expert+stripe};
    CHECK(prepare(bad,fixed_stride,p) && p.routes[0].offset==expert);
    CHECK(forward<true>(bad,fixed_stride));
    auto packed=bad;
    packed.slot_byte_offsets={offsets,2};
    ids[0]=0;
    r.compare(oracle(a,packed),false);
    weights[0]=1.e12f;
    CHECK(oracle(a,packed).fix[0]>0);
    parity(a,packed);
    weights[0]=1;
    ids[0]=1;

    // Seventeen terms in the same original token must be rejected even
    // when they arrive via different columns of packed experts.
    int repeat[24]{}, slot3[]={0,1,2}, prefix[]={1,1,1};
    uint64_t start[]={64,64+stripe,64+2*stripe};
    float routed[24]{};
    std::fill_n(routed,16,1.f);
    Metadata grouped{8,1,3,3,3.f,0.f,{slot3,3},{repeat,24},{prefix,3},{},{routed,24},{start,3}};
    Result group(24);
    CHECK(prepare(grouped,group.bind(a,true),p));
    routed[16]=1;
    reject(grouped,group.bind(a,true));
}
void coverage() {
    // Validate tile ownership and the two m16n8k32 A/B register halves.
    for (int w=1;w<=8;++w) for (int rows:{64,256}) {
        std::vector<int> count(rows*w);
        for (int thread=0;thread<rows*2;++thread) {
            int lane=thread%32, g=lane/4, q=lane%4;
            for (int h=0;h<2;++h) {
                const int j=(q>>1)+2*h;
                CHECK(j*8+(q&1)*4==16*h+4*q);
                for (int k=0;k<2;++k) if (2*q+k<w)
                    ++count[(2*q+k)*rows+16*(thread/32)+g+8*h];
            }
        }
        CHECK(std::all_of(count.begin(),count.end(),[](int n){return n==1;}));
    }
    for (int sms:{82,84}) for (int n:{1,6,12,17,256}) for (int tiles:{12,56}) {
        const int grid=std::min(n*tiles,(tiles==12?2:8)*sms);
        std::vector<int> jobs(n*tiles);
        for (int cta=0;cta<grid;++cta) for (int i=cta;i<n*tiles;i+=grid) ++jobs[i];
        CHECK(std::all_of(jobs.begin(),jobs.end(),[](int n){return n==1;}));
    }
}
int main() {
    coverage();
    Data a;
    controls(a);
    std::array<std::thread,4> team;
    for (int i=0;i<4;++i) team[i]=std::thread([&,i]{sweep(a,i+1); sweep(a,i+5);});
    for (auto& t:team) t.join();
    std::puts("PASS 1152 width pairs x 2 sum modes, dense + sparse, 65536 LUT halves, negatives, 4 threads");
}
