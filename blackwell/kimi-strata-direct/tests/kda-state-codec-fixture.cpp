#include "k31_kda_state_codec.hpp"
#include <atomic>
#include <cstdlib>
#include <iterator>
#ifdef NDEBUG
#error Fixture requires active assertions
#endif
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>

using namespace k31_state;
using Block=detail::Words;
using Clock=std::chrono::steady_clock;
enum Kind { zeros, rank1, decay8, recurrent, dense, arbitrary, specials, subnormals, kinds };
constexpr const char *names[]={"zero","rank1","decay8","recurrent","dense","arbitrary","special","subnormal"};

static Block sample(int kind,unsigned seed) {
    Block x{};
    std::mt19937 rng(seed);
    auto rnd=[&] { return (int(rng()%65536)-32768)/32768.f; };
    if (kind==decay8 || kind==recurrent) {
        // Synthetic gated delta updates. Per-channel decay, L2 keys, beta
        // in (0,1) and a correction from the previous projected state.
        detail::Matrix s{};
        for (int t=0;t<(kind==decay8?8:192);++t) {
            float key[side], decay[side], sum=0;
            for (size_t j=0;j<side;++j) {
                key[j]=rnd();
                sum+=key[j]*key[j];
                decay[j]=kind==decay8?.65f+.1f*rnd():.96f+.03f*rnd();
            }
            for (auto &v:key) v/=std::sqrt(sum+1.e-5f);
            float beta=.5f+.4f*rnd();
            for (size_t i=0;i<side;++i) {
                float *row=s.data()+i*side, proj=0;
                for (size_t j=0;j<side;++j) {
                    row[j]*=decay[j];
                    proj+=key[j]*row[j];
                }
                float delta=beta*(rnd()-proj);
                for (size_t j=0;j<side;++j) row[j]+=key[j]*delta;
            }
        }
        std::memcpy(x.data(),s.data(),bytes);
        return x;
    }
    constexpr uint32_t special[]={0,0x80000000,1,0x80000001,0x007fffff,0x00800000,
        0x7f800000,0xff800000,0x7fc12345,0xffc00003,0x7f800001,0xffffffff,0x7f7fffff};
    for (size_t i=0;i<cells;++i) {
        switch (kind) {
        case zeros: break;
        case rank1: x[i]=detail::bits(float((i/side+1)*(i%side+1))); break;
        case dense: x[i]=detail::bits(rnd()+rnd()*.00013f); break;
        case arbitrary: x[i]=rng(); break;
        case specials: x[i]=special[i%std::size(special)]; break;
        case subnormals: x[i]=rng()&0x807fffffu; break;
        default: std::abort();
        }
    }
    return x;
}

static void roundtrip(const Block &x,const Bytes &f) {
    assert(f.size()<=max_frame);
    for (Path mode : {Path::scalar,Path::automatic}) {
        Block out;
        std::memset(out.data(),0xff,bytes);
        assert(decode(f.data(),f.size(),out.data(),bytes,mode));
        assert(!std::memcmp(out.data(),x.data(),bytes));
    }
}
static void reject(Bytes f,bool seal=false) {
    if (seal) detail::put(f.data()+20,detail::Engine(Path::automatic).wire(f.data(),f.size()));
    Block dst;
    dst.fill(0x77777777);
    const Block initial=dst;
    assert(!decode(f.data(),f.size(),dst.data(),bytes));
    assert(dst==initial);
}
static void malformed(const Bytes &good) {
    for (size_t i=0;i<header;++i) {
        auto f=good;
        f[i]^=128;
        reject(f,i<20);
    }
    for (size_t i=header;i<good.size();i+=137) {
        auto f=good;
        f[i]^=1;
        reject(f);
    }
    for (size_t n : {size_t(0),header-1,header,good.size()-1}) {
        auto f=good;
        f.resize(n);
        if (n>=header) detail::put(f.data()+12,uint32_t(n-header));
        reject(f,n>=header);
    }
    Bytes f=good;
    f.push_back(0);
    detail::put(f.data()+12,uint32_t(f.size()-header));
    reject(f,true);
    f.resize(max_frame+1);
    reject(f);
    Block dst{};
    assert(!decode(nullptr,good.size(),dst.data(),bytes));
    assert(!decode(good.data(),good.size(),nullptr,bytes));
    assert(!decode(good.data(),good.size(),dst.data(),bytes-1));
    assert(!encode(nullptr,bytes,f) && !encode(dst.data(),bytes-1,f));
    assert(!encode(dst.data(),bytes,f,Path::automatic,65));
}
static void planes() {
    // Empty, truncated and overflowing packets and a missing dictionary escape.
    for (Bytes bad : {Bytes{},Bytes{0},Bytes{1,127},Bytes{1,255},Bytes{2,1},
                      Bytes(14,255),Bytes(258,255)}) {
        if (bad.size()==14) bad[0]=2;
        if (bad.size()==258) { bad[0]=1; bad[1]=254; }
        const uint8_t *p=bad.data();
        detail::Plane plane{};
        assert(!detail::unpack(p,p+bad.size(),plane));
    }
    // Include escape sequences crossing an octet at every two-bit offset.
    std::mt19937 r(733);
    for (unsigned symbols : {1u,2u,7u,13u,256u}) {
        detail::Plane x,y;
        for (auto &v:x) v=uint8_t(r()%symbols);
        for (size_t i=0;i<x.size();i+=233) x[i]=255;
        Bytes b;
        detail::pack(b,x);
        const uint8_t *p=b.data();
        assert(detail::unpack(p,p+b.size(),y));
        assert(x==y && p==b.data()+b.size());
    }
}
static void verify() {
    planes();
    for (int k=0;k<kinds;++k) {
        auto x=sample(k,17);
        Bytes a,b;
        assert(encode(x.data(),bytes,a,Path::scalar));
        assert(encode(x.data(),bytes,b));
        assert(a==b);
        roundtrip(x,a);
        if (k==arbitrary) {
            assert(!a[5] && a.size()==max_frame);
            malformed(a);
        }
        if (k==zeros || k==rank1 || k==decay8) {
            assert(a[5]);
            if (k!=zeros) assert(a[6]>0);
            malformed(a);
            Bytes f=a;
            f[header]=255;
            reject(f,true);
            if (a[6]>1) {
                f=a;
                f[header+1021]=f[header];
                reject(f,true);
            }
            if (a[6]) {
                f=a;
                detail::put(f.data()+header+1,0x7fc00001);
                reject(f,true);
            }
        }
    }
    // Sparse input exercises skipped pivot columns and row swaps.
    Block x{};
    for (size_t i=0;i<64;++i)
        for (size_t j=0;j<side;++j)
            x[(127-i)*side+j]=detail::bits(float(i==j));
    for (unsigned cap : {0u,3u,16u,64u}) {
        Bytes f;
        assert(encode(x.data(),bytes,f,Path::automatic,cap));
        assert(f[6]<=cap);
        roundtrip(x,f);
    }
    // Force every decoder pivot, independent of the encoder's size heuristic.
    Bytes f(header);
    std::memcpy(f.data(),"K31S",4);
    f[4]=f[5]=1;
    f[6]=64;
    f[8]=f[9]=128;
    f[10]=4;
    for (unsigned k=0;k<64;++k) {
        auto pos=f.size();
        f.resize(pos+1+4*(255-k));
        f[pos]=uint8_t(127-k);
        detail::put(f.data()+pos+1+4*(127-k+k),detail::bits(1.f));
    }
    detail::Plane empty{};
    for (int i=0;i<4;++i) detail::pack(f,empty);
    detail::Engine e(Path::automatic);
    detail::put(f.data()+12,uint32_t(f.size()-header));
    detail::put(f.data()+16,~e.crc(reinterpret_cast<const uint8_t*>(x.data()),bytes));
    detail::put(f.data()+20,e.wire(f.data(),f.size()));
    roundtrip(x,f);
    auto decay=sample(decay8,2);
    assert(encode(decay.data(),bytes,f));
    int rounding=std::fegetround();
    std::fesetround(FE_DOWNWARD);
    roundtrip(decay,f);
    assert(std::fegetround()==FE_DOWNWARD);
    std::fesetround(rounding);
    // Mixed exponents and special payloads, varied predictor budgets.
    std::mt19937 rng(719);
    for (unsigned trial=0;trial<24;++trial) {
        Block m{};
        for (auto &u:m) {
            u=rng()&0x807fffffu;
            u|=(rng()%(trial%2?185:5))<<23;
        }
        if (trial%3==0) m[trial]=0x7f800001u;
        Bytes a,b;
        unsigned cap=trial%9;
        assert(encode(m.data(),bytes,a,Path::scalar,cap));
        assert(encode(m.data(),bytes,b,Path::automatic,cap));
        assert(a==b);
        roundtrip(m,b);
    }
    // Multiple independent encoders and decoders sharing immutable input.
    std::thread workers[4];
    for (auto &w:workers) w=std::thread([&] {
        Bytes local;
        assert(encode(decay.data(),bytes,local));
        assert(local==f);
        roundtrip(decay,local);
    });
    for (auto &w:workers) w.join();
    std::puts("scalar/automatic, corruption and concurrent round trips passed");
}

template<class F> static double rate(int threads,int reps,F job) {
    std::vector<std::thread> pool;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    for (int t=0;t<threads;++t) pool.emplace_back([&,t] {
        ++ready;
        while (!go.load()) std::this_thread::yield();
        for (int i=0;i<reps;++i) job(t,i);
    });
    while (ready.load()!=threads) std::this_thread::yield();
    auto start=Clock::now();
    go=true;
    for (auto &w:pool) w.join();
    return threads*reps*bytes/1e6/std::chrono::duration<double>(Clock::now()-start).count();
}
static void bench() {
    constexpr int batch=16, reps=96;
    std::printf("accelerated=%d, decimal MB/s per wall second\n",accelerated());
    for (int k=rank1;k<kinds;++k) {
        std::vector<Block> x(batch), dst(4);
        std::vector<Bytes> frames(batch), tmp(4);
        for (int i=0;i<batch;++i) x[i]=sample(k,42+i);
        for (unsigned cap : {0u,64u}) {
            size_t total=0, ranks=0;
            for (int i=0;i<batch;++i) {
                assert(encode(x[i].data(),bytes,frames[i],Path::automatic,cap));
                roundtrip(x[i],frames[i]);
                total+=frames[i].size();
                ranks+=frames[i][6];
            }
            for (int n : {1,2,4}) {
                double enc=rate(n,reps,[&](int t,int i) {
                    assert(encode(x[(i+t)%batch].data(),bytes,tmp[t],Path::automatic,cap));
                });
                double dec=rate(n,reps,[&](int t,int i) {
                    const auto &frame=frames[(i+t)%batch];
                    assert(decode(frame.data(),frame.size(),dst[t].data(),bytes));
                });
                std::printf("%-10s cap=%2u threads=%d mean_bytes=%.2f ratio=%.5f rank=%.2f enc=%.1f dec=%.1f\n",
                    names[k],cap,n,double(total)/batch,double(bytes*batch)/total,double(ranks)/batch,enc,dec);
                std::fflush(stdout);
            }
        }
    }
}
int main(int argc,char **argv) {
    verify();
    if (argc==2 && !std::strcmp(argv[1],"--bench")) bench();
}
