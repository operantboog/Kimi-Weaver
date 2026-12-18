#include "../csrc/k31_mul1_cpu.hpp"
#include "../csrc/k31_mul1_sidecar.hpp"
#include <cstdio>
#include <random>

using namespace k31_mul1;
namespace sc = k31_mul1_sidecar;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr,"KMUL failed line %d\n",__LINE__); std::exit(1); } } while (0)

static void negatives() {
    sc::Options o;
    CHECK(sc::options(nullptr,nullptr,nullptr,o) && !o.path);
    CHECK(sc::options("off",nullptr,nullptr,o) && !o.path);
    CHECK(sc::options("l1_30","30","bank",o) && o.config.end==30);
    CHECK(sc::options("rings","92","bank",o));
    CHECK(!sc::options("off",nullptr,"",o) && !o.path);
    CHECK(!sc::options("off","1",nullptr,o));
    CHECK(!sc::options(nullptr,nullptr,"bank",o));
    CHECK(!sc::options("l1_30",nullptr,"bank",o));
    CHECK(!sc::options("l1_30","30",nullptr,o));
    CHECK(!sc::options("rings","1","",o));
    for (auto last: {"0","-1","1x"," 2","31","01",""})
        CHECK(!sc::options("l1_30",last,"bank",o));
    uint64_t n=1;
    CHECK(!sc::add_u64(UINT64_MAX,1,n) && n==1);
    CHECK(!sc::mul_u64(UINT64_MAX,2,n) && n==1);
    sc::Sidecar s;
    CHECK(!s.open(".",616) && !s.record(1,0).p);
    sc::FileHeader h{};
    std::memcpy(h.tag,"K31MUL01",8);
    h.version=h.start_layer=h.mode=1;
    h.header_bytes=sizeof h;
    h.end_layer=30;
    h.n_experts=616;
    h.bands[0]={2,2,3};
    h.payload_bytes=89756620800ull;
    h.total_file_bytes=h.payload_bytes+sizeof h;
    CHECK(sc::shape(h,h.total_file_bytes));
    ++h.n_experts;
    CHECK(!sc::shape(h,h.total_file_bytes));
    h.n_experts=896;
    h.mode=2;
    h.end_layer=92;
    h.bands[0]={2,2,2};
    h.bands[1]={2,2,3};
    h.bands[2]={3,3,4};
    h.payload_bytes=896ull*(30*4168832ull+31*4856960ull+31*6921344ull);
    h.total_file_bytes=h.payload_bytes+sizeof h;
    CHECK(sc::shape(h,h.total_file_bytes));
    h.bands[2]={3,3,3};
    CHECK(!sc::shape(h,h.total_file_bytes));
}

template<bool Exact>
static void parity(int rows,Rates r,unsigned layer) {
    auto h=layout(r);
    std::mt19937 rng(42+rows);
    std::vector<Word> bytes(h.bytes/4);
    for (auto& word:bytes) word=rng();
    auto p=reinterpret_cast<Byte*>(bytes.data());
    std::memcpy(p,&h,sizeof h);
    for (auto m:{h.gate,h.up,h.down}) for (Word j=m.suh;j<m.suh+2*(H+I);j+=2) {
        p[j]=Byte(rng());
        p[j+1]=(rng()&1) ? 0x30 : 0xb0;
    }
    Config config{layer==1 && r.down==3 ? Mode::l1_30 : Mode::rings,layer};
    Span rec{p,h.bytes};
    const size_t cells=rows*H;
    std::vector<float> x(cells),wt(rows);
    for (auto& a:x) a=(int(rng()%513)-256)*0.001f;
    for (int j=0;j<rows;++j) wt[j]=j==2 ? 0.f : 0.2f*(j+1);
    std::vector<Cell<Exact>> out(cells+Exact),ref(out);
    Batch<Exact> b{config,layer,rec,x.data(),wt.data(),out.data(),cells,wt.size(),out.size()};
    CHECK(k31_mul1_cpu::forward(b,rows,r));
    for (int row=0;row<rows;) {
        int w=(rows-row-1)|1;
        size_t m=w*H;
        std::vector<Cell<Exact>> part(m+Exact);
        Batch<Exact> a{config,layer,rec,x.data()+row*H,wt.data()+row,part.data(),m,size_t(w),part.size()};
        CHECK(k31_mul1::forward(a,w,r));
        if constexpr (Exact) ref[0]+=part[0];
        std::copy_n(part.data()+Exact,m,ref.data()+row*H+Exact);
        row+=w;
    }
    CHECK(!std::memcmp(ref.data(),out.data(),out.size()*sizeof(out[0])));
    CHECK(std::any_of(out.begin()+Exact,out.end(),[](auto x){return x!=0;}));
    CHECK(!k31_mul1_cpu::forward(b,0,r) && !k31_mul1_cpu::forward(b,9,r));
    b.router=b.x;
    CHECK(!k31_mul1_cpu::forward(b,rows,r));
    b.router=wt.data();
    for (Byte c:{0x7c,0x7f,0xfc}) {
        p[h.down.svh]=0;
        p[h.down.svh+1]=c;
        CHECK(!k31_mul1_cpu::forward(b,rows,r));
    }
    CHECK(out==ref);
}

int main(int argc,char**) {
    negatives();
    if (argc==1) {
        parity<true>(1,{2,2,3},1);
        parity<false>(2,{2,2,2},1);
    } else {
        for (int w=1;w<=8;++w) {
            Rates r=w<=2 ? Rates{2,2,2} : w<=4 ? Rates{2,2,3} :
                    w<=6 ? Rates{2,2,4} : Rates{3,3,4};
            unsigned l=w<=4 ? 1 : 62;
            parity<false>(w,r,l);
            parity<true>(w,r,l);
        }
    }
    std::puts("KMUL scalar/host parity and negative controls passed");
}
