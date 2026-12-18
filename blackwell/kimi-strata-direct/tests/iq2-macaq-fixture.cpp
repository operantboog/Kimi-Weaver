#include "k31_iq2_macaq_solver.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
using namespace k31_mqr;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failure line %d\n",__LINE__); std::abort(); } } while (0)

void roundtrip(std::vector<Byte>& rec) {
    std::mt19937 rng(314);
    for (auto& b:rec) b=Byte(rng());
    auto copy=rec;
    for (int code=0;code<128;++code)
        CHECK(K31_KSIGNS_IQ2XS[code]==(code|(__builtin_parity(code)<<7)));
    for (auto p:{gate,up,down}) for (int i=0;i<rows(p);++i) {
        Row r(rec.data(),rec.size(),p,i);
        for (int b=0;b<cols(p)/256;++b) {
            int stripe_id=p==down ? b : i/256;
            int index=p==down ? i : (i%256)*14+b;
            auto offset=(3*stripe_id+p)*236544;
            auto loc=locate(p,i,b);
            CHECK(loc.body==offset+64*index && loc.scale==offset+229376+2*index);
            for (int j=0;j<32;++j) rec[loc.body+8*(j/4)+j%4]^=255;
        }
        r.commit(rec.data());
    }
    CHECK(copy==rec);
    auto loc=locate(down,H-1,11);
    for (int i=0;i<66;++i) {
        auto b=unpack(rec.data(),loc);
        b[i]^=1;
        bool ok=true;
        try { repack(rec.data(),loc,b); } catch (const std::invalid_argument&) { ok=false; }
        CHECK(ok==(i>=2 && (i-2)%8<4));
    }
    bool failed=false;
    try { Row bad(rec.data(),rec.size()-1,gate,0); } catch (...) { failed=true; }
    CHECK(failed);
}
void compare(const std::vector<Byte>& rec,Projection p,int row,int seed) {
    std::mt19937 rng(seed);
    int k=cols(p);
    Row a(rec.data(),rec.size(),p,row);
    for (Block& b:a.data) {
        b[0]=0; b[1]=0x20;
    }
    Row b=a,original=a;
    constexpr int n=33;
    Byte widths[n];
    std::vector<float> x(n*k),target(k);
    for (auto& w:widths) w=1+rng()%12;
    for (auto& v:x) v=(int(rng()%201)-100)*.001f;
    for (auto& v:target) v=(int(rng()%201)-100)*.0002f;
    Samples s{n,x.data(),widths};
    auto ref=solve<false>(a,s,target.data(),2,3);
    auto simd=solve<true>(b,s,target.data(),2,3);
    CHECK(ref.before==simd.before && ref.after==simd.after && ref.after<ref.before);
    CHECK(ref.edits==simd.edits && ref.edits>0 && ref.passes>=1);
    CHECK(!std::memcmp(a.data.data(),b.data.data(),a.data.size()*66));
    Row rare=original;
    CHECK(!solve<true>(rare,s,target.data(),n+1,2).edits && original.data==rare.data);
    CHECK(!solve<true>(rare,{0,nullptr,nullptr},target.data(),1,2).edits);
    widths[0]=13;
    bool failed=false;
    try { solve<true>(rare,s,target.data(),1,2); } catch (...) { failed=true; }
    CHECK(failed);
}
void tail() {
    std::vector<Byte> rec(expert);
    rec[locate(down,0,0).scale+1]=0x30; // d=1/8, grid zero gives 1/8
    Row a(rec.data(),expert,down,0);
    std::vector<float> x(I),target(I);
    x[0]=x[256]=1;
    target[0]=.125f;
    target[256]=35.f/64;
    Byte width=1;
    Samples s{1,x.data(),&width};
    auto v=solve<true>(a,s,target.data(),1,2);
    CHECK(v.before>0 && !v.after && v.edits==1 && v.skipped_blocks==11);
    CHECK(a.data[0][2]!=0 && a.data[1][2]==0);
    auto best=a.data;
    CHECK(!solve<true>(a,s,target.data(),1,2).edits && a.data==best);
}
int main() {
    std::vector<Byte> rec(expert);
    roundtrip(rec);
    tail();
    std::thread t([&]{compare(rec,gate,42,12);});
    compare(rec,up,260,13);
    compare(rec,down,3583,14);
    t.join();
    std::puts("PASS 129024 blocks, frozen metadata, sparse widths, tail, AVX/scalar parity");
}
