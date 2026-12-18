#include "k31_late_all3_cpu.hpp"
#include "k31_late_all3_sidecar.hpp"
#include <cstdio>
#include <random>
#include <thread>
using namespace k31_la;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failure line %d\n",__LINE__); std::abort(); } } while (0)

void control() {
    uint64_t v;
    CHECK(!add(UINT64_MAX,1,v) && !mul(UINT64_MAX,2,v));
    Options o;
    CHECK(options(nullptr,nullptr,nullptr,o) && options("off",nullptr,nullptr,o));
    CHECK(!options("off","62","x",o) && !options(nullptr,nullptr,"x",o));
    for (auto bad : {"","061","61","93","+62"," 62","62 ","0x40","6a","9223372036854775808"})
        CHECK(!options("q2_q2_q3",bad,"x",o));
    for (auto bad : {"","Q3_Q3_Q3","q3","1","on","q2_q2_q3 "})
        CHECK(!options(bad,"62","x",o));
    for (auto name : {"q2_q2_q3","q2_q2_mxfp4","q3_q3_q3"}) {
        CHECK(!options(name,nullptr,"x",o) && !options(name,"62","",o));
        CHECK(options(name,"62","x",o) && o.first==62 && o.profile!=off);
        CHECK(options(name,"92","x",o) && o.first==92);
        Sidecar bank;
        CHECK(!bank.open(o,1) && !bank.record(62,0));
    }
}
void test(Profile p,bool full) {
    std::mt19937 rng(31);
    std::vector<Byte> rec(bytes(p));
    for (auto& b:rec) b=rng();
    auto b=rec.data();
    for (int m=0;m<3;++m) {
        if (m==2 && p==q2_q2_mxfp4) {
            for (int r=0;r<H;++r,b+=1632) std::memset(b+I/2,119,I/32);
        } else {
            int size=m==2 || p==q3_q3_q3 ? 110 : 84;
            for (int j=0;j<blocks;++j,b+=size) {
                b[size-2]=0; b[size-1]=12;
                if (size==84) { b[80]=0; b[81]=16; }
            }
        }
    }
    CHECK(b==rec.data()+rec.size() && scales(rec.data(),p));
    std::vector<float> x(8*H),ref(8*H),fp(8*H);
    for (auto& f:x) f=(int(rng()%101)-50)*0.001f;
    float wt[]={.25f,-.125f,0,.5f,.25f,.31f,.33f,.1f};
    Scratch s{};
    Batch<false> control{rec.data(),rec.size(),x.data(),wt,ref.data(),8,1};
    CHECK(valid(p,control,&s));
    auto invalid=control;
    --invalid.length;
    CHECK(!valid(p,invalid,&s));
    invalid=control; invalid.sum=x.data();
    CHECK(!valid(p,invalid,&s));
    invalid=control; invalid.width=9;
    CHECK(!valid(p,invalid,&s));
    float a[8],c[8];
    auto scalar=p==q3_q3_q3 ? project<false,true> : project<false,false>;
    auto fast=p==q3_q3_q3 ? project<true,true> : project<true,false>;
    scalar(rec.data(),x.data(),H,8,a);
    fast(rec.data(),x.data(),H,8,c);
    CHECK(!std::memcmp(a,c,sizeof a));
    if (!full && p!=q2_q2_q3) return;
    CHECK(forward<false>(p,control,&s));
    CHECK(std::any_of(ref.begin(),ref.end(),[](float v){return v!=0;}));
    CHECK(std::all_of(ref.begin()+2*H,ref.begin()+3*H,[](float v){return v==0;}));
    for (int w=1;w<=(full?8:1);++w) {
        std::vector<Cell<true>> cells(2+w*H);
        cells.back()=42;
        Batch<true> exact{rec.data(),rec.size(),x.data(),wt,cells.data(),w,17};
        CHECK(!valid(p,exact,&s));
        exact.terms=16;
        std::fill(fp.begin(),fp.end(),0);
        Batch<false> normal{rec.data(),rec.size(),x.data(),wt,fp.data(),w,1};
        CHECK(forward(p,normal,&s) && forward(p,exact,&s));
        CHECK(!std::memcmp(fp.data(),ref.data(),w*H*4));
        CHECK(cells.front()==0 && cells.back()==42);
        for (int i=0;i<w*H;++i)
            CHECK(cells[i+1]==Cell<true>(k31_exact_sum::to_fixed(ref[i]).fixed));
    }
}
int main(int argc,char**) {
    control();
    for (Profile p:{q2_q2_q3,q2_q2_mxfp4,q3_q3_q3}) test(p,argc>1);
    std::puts(argc>1 ? "PASS all profiles, widths 1-8, float and exact" : "PASS bounds and row controls");
}
