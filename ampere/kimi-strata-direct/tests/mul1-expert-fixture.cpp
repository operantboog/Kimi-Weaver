#include "../csrc/k31_mul1_expert.cuh"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <thread>

using namespace k31_mul1;
using std::vector;
static int checks = 0;
#define CHECK(test) do { ++checks; if (!(test)) { \
    std::fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#test); std::exit(1); } } while (0)

static Word random_word() {
    static Word x = 0x193031;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static double fp16(unsigned bits) {
    int e = (bits >> 10) & 31;
    int m = (bits & 1023) + (e ? 1024 : 0);
    return std::ldexp(bits & 32768 ? -m : m, (e ? e : 1)-25);
}
static double book[65536];
static unsigned le(const Byte* p) { return p[0] + 256u*p[1]; }

// Direct Sylvester matrix multiply, independent of butterfly order.
static void had(double* x) {
    double dst[128]{};
    for (int j = 0; j < 128; ++j) {
        for (int k = 0; k < 128; ++k)
            dst[j] += __builtin_parity(k & j) ? -x[k] : x[k];
        dst[j] /= std::sqrt(128.);
    }
    std::copy_n(dst,128,x);
}

// Serial shift register seeded from the last little-endian word.
// The physical stream advances MSB first, independently for each tile.
static void decode(const Byte* src, unsigned rate, double* t) {
    unsigned s = le(src+16*rate-4);
    int bit = 0;
    for (int j = 0; j < 256; ++j) {
        int width = rate == 3 ? 1+(j%2) : int(rate/2);
        while (width--) {
            unsigned b = src[4*(bit/32)+3-(bit/8)%4];
            s = (2*s + ((b >> (7-bit%8)) & 1)) & 65535;
            ++bit;
        }
        int row = (j/8%4)*2 + j%2 + (j%4 >= 2 ? 8 : 0);
        int col = j/32 + (j%8 >= 4 ? 8 : 0);
        t[16*row+col] = book[s];
    }
}
static vector<double> reference(const Byte* p, int k, int n, int rate, int w,
                                vector<double> x) {
    auto su = p + k*n*rate/16;
    auto sv = su + 2*k;
    vector<double> y(w*n);
    for (int j = 0; j < w*k; ++j) x[j] *= fp16(le(su+2*(j%k)));
    for (int j = 0; j < w*k; j += 128) had(&x[j]);
    for (auto& v : x) v = double(static_cast<_Float16>(v));
    for (int a = 0; a < k; a += 16)
        for (int b = 0; b < n; b += 16) {
            double t[256];
            decode(p,rate,t);
            p += 16*rate;
            for (int r = 0; r < w; ++r)
                for (int i = 0; i < 16; ++i)
                    for (int j = 0; j < 16; ++j)
                        y[r*n+b+j] += x[r*k+a+i]*t[i*16+j];
        }
    for (int j = 0; j < w*n; j += 128) had(&y[j]);
    for (int j = 0; j < w*n; ++j) y[j] *= fp16(le(sv+2*(j%n)));
    return y;
}
static vector<double> oracle(const Byte* p, Rates r, const vector<float>& x,
                             const vector<float>& wt) {
    int w = int(wt.size());
    p += 128;
    auto a = reference(p,H,I,r.gate,w,{x.begin(),x.end()});
    p += H*I*r.gate/16+2*(H+I);
    auto b = reference(p,H,I,r.up,w,{x.begin(),x.end()});
    p += H*I*r.up/16+2*(H+I);
    for (int j = 0; j < w*I; ++j)
        a[j] = wt[j/I]*100.*std::tanh(a[j]/4.)*std::tanh(b[j]/25.)/(1.+std::exp(-a[j]));
    return reference(p,I,H,r.down,w,a);
}

static void primitives() {
    for (Word i = 0; i < 65536; ++i) {
        Word q = Word(uint64_t(i)*0x83dcd12d);
        double sum = 1024;
        for (int j = 0; j < 4; ++j) { sum += q%256; q /= 256; }
        book[i] = double(static_cast<_Float16>(sum*fp16(0x1eee)+fp16(0xc931)));
        CHECK(book[i] == weight(i));
    }
    for (int rate : {2,3,4}) {
        for (int b = 0; b < 128*rate; ++b) {
            Byte bytes[64]{};
            bytes[b/8] = Byte(1u << (b%8));
            float t[256];
            double ref[256];
            detail::tile(bytes,rate,t);
            decode(bytes,rate,ref);
            CHECK(std::equal(t,t+256,ref));
        }
    }
    float x[B], y[B];
    double ref[B], dot = 0, after = 0;
    for (int i = 0; i < B; ++i) {
        ref[i] = x[i] = float(int(random_word()%255)-127)/128;
        y[i] = float(int(random_word()%255)-127)/128;
        dot += double(x[i])*y[i];
    }
    fwht(x);
    fwht(y);
    had(ref);
    for (int i = 0; i < B; ++i) {
        CHECK(std::abs(ref[i]-x[i]) < 2e-7);
        after += double(x[i])*y[i];
    }
    CHECK(std::abs(dot-after) < 2e-6);
    fwht(x);
    had(ref);
    for (int i = 0; i < B; ++i) CHECK(std::abs(ref[i]-x[i]) < 5e-7);
    CHECK(situ(100,500,1) == 100);
    CHECK(std::abs(situ(8,50,1)-92.9035f) < 0.001f);
    CHECK(situ(-100,50,1) == 0);
    CHECK(situ(0,50,1) == 0);
    long long bad[2]{};
    accumulate<true>(bad,0,INFINITY);
    CHECK(bad[0] == 1 && bad[1] == k31_exact_sum::kTermLimitFixed);
}

static void negative() {
    Config c;
    CHECK(parse(nullptr,nullptr,c) && c.mode == Mode::off);
    CHECK(parse("off",nullptr,c) && c.mode == Mode::off);
    CHECK(!parse("off","",c) && !parse(nullptr,"1",c));
    CHECK(parse("rings",nullptr,c) && c.end == 92);
    CHECK(parse("l1_30","30",c) && c.allows(30,{2,2,3}) && !c.allows(31,{2,2,3}));
    CHECK(parse("rings","61",c) && c.allows(61,{2,2,3}) && !c.allows(62,{2,2,4}));
    CHECK(!c.allows(0,{2,2,2}) && !c.allows(30,{2,2,3}) && !c.allows(31,{2,2,2}));
    for (auto s : {"","OFF","L1_30","rings "," rings","1","on","ring"})
        CHECK(!parse(s,nullptr,c) && c.mode == Mode::off);
    for (auto s : {"","00","01","0","-1","+1"," 1","1 ","1\n","1.0","0x1","\xff",
                   "\xd9\xa1","93","4294967297","18446744073709551617"})
        CHECK(!parse("rings",s,c) && c.mode == Mode::off);
    CHECK(!parse("l1_30","31",c));
    CHECK(!supported({2,3,4}) && !supported({3,3,3}) && !supported({4,4,4}));
    size_t off = 0;
    Rates r{2,2,3};
    CHECK(offset(128,1,r,128+2*4856960,off) && off == 128+4856960);
    CHECK(!offset(128,1,r,127+2*4856960,off));
    CHECK(!offset(0,SIZE_MAX,r,SIZE_MAX,off));
    CHECK(!offset(SIZE_MAX-127,0,r,SIZE_MAX,off));
    CHECK(!offset(1,0,r,SIZE_MAX,off) && !offset(0,0,{},SIZE_MAX,off));
    CHECK(off == 128+4856960);
}

static void stress(Span rec, Header h) {
    const auto p = static_cast<const Byte*>(rec.p);
    std::atomic<bool> ok{true};
    vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) threads.emplace_back([&] {
        if (!valid(rec,h)) ok = false;
        for (int j = 0; j < 256; ++j) {
            float t[256];
            double ref[256];
            auto src = p + h.down.codes + j*16*h.rates.down;
            detail::tile(src,h.rates.down,t);
            decode(src,h.rates.down,ref);
            if (!std::equal(t,t+256,ref)) ok = false;
        }
    });
    for (auto& t : threads) t.join();
    CHECK(ok.load());
}

static void geometry(Batch<false> b, Rates r, vector<Byte>& rec) {
    Header h = layout(r);
    CHECK(valid(b.record,h));
    for (int i = 0; i < 32; ++i) {
        rec[4*i] ^= 1;
        CHECK(!forward(b,1,r));
        rec[4*i] ^= 1;
    }
    Byte keep = rec[h.down.svh+1];
    rec[h.down.svh+1] = 0x7c;
    CHECK(!forward(b,1,r));
    rec[h.down.svh+1] = keep;
    for (int w : {-1,0,2,4,6,8,9}) CHECK(!forward(b,w,r));
    auto bad = b;
    --bad.record.bytes;
    CHECK(!forward(bad,1,r));
    bad = b;
    bad.record.p = rec.data()+1;
    CHECK(!forward(bad,1,r));
    bad = b;
    bad.router = b.x;
    CHECK(!forward(bad,1,r));
    bad = b;
    bad.x = nullptr;
    CHECK(!forward(bad,1,r));
    bad = b;
    bad.config = {};
    CHECK(!forward(bad,1,r));
    bad = b;
    --bad.sum_count;
    CHECK(!forward(bad,1,r));
    bad = b;
    ++bad.x_count;
    CHECK(!forward(bad,1,r));
    bad = b;
    bad.router_count = 0;
    CHECK(!forward(bad,1,r));
    vector<Word> work(scratch_words(1));
    CHECK(buffers(b,1,r,work.data(),work.size()));
    CHECK(!buffers(b,1,r,work.data(),work.size()-1));
    CHECK(!buffers(b,1,r,reinterpret_cast<Word*>(b.sum),work.size()));
    CHECK(std::all_of(b.sum,b.sum+H,[](float a){ return a == 0; }));
}

static double worst = 0;
static void exercise(Rates r, unsigned layer, int index, vector<float>& term) {
    Header h = layout(r);
    vector<Byte> rec(h.bytes);
    std::memcpy(rec.data(),&h,sizeof h);
    for (auto m : {h.gate,h.up,h.down}) {
        for (Word j = m.codes; j < m.suh; ++j) rec[j] = Byte(random_word());
        // Signed, nonuniform scales. Keep each linear map near unit RMS.
        for (Word j = m.suh; j < m.suh+2*(H+I); j += 2) {
            unsigned v = (j < m.svh ? 0x3000u : 0x2e00u) + random_word()%512;
            if (random_word() & 1) v |= 32768;
            rec[j] = Byte(v);
            rec[j+1] = Byte(v >> 8);
        }
    }
    Span record{rec.data(),rec.size()};
    stress(record,h);
    Config c;
    CHECK(parse(index == 1 ? "l1_30" : "rings",nullptr,c));
    vector<float> x(7*H), wt{.75f,-.5f,0,.375f,.625f,.125f,.25f};
    for (auto& v : x) v = float(int(random_word()%1024)-512)/512;
    auto ref = oracle(rec.data(),r,x,wt);
    for (int w : {1,3,5,7}) {
        size_t n = w*H;
        // Exact-size inputs expose any padded-row reads to ASan.
        vector<float> in(x.begin(),x.begin()+n), router(wt.begin(),wt.begin()+w);
        vector<float> out(8*H+2,12345.f);
        std::fill_n(out.data()+1,n,0.f);
        Batch<false> b{c,layer,record,in.data(),router.data(),out.data()+1,n,size_t(w),n};
        if (w == 1) geometry(b,r,rec);
        CHECK(forward(b,w,r));
        CHECK(out.front() == 12345 && std::all_of(out.begin()+1+n,out.end(),
              [](float a){ return a == 12345; }));
        double err = 0, power = 0;
        for (size_t j = 0; j < n; ++j) {
            double d = ref[j]-out[j+1];
            err += d*d;
            power += ref[j]*ref[j];
        }
        double rel = std::sqrt(err/power);
        CHECK(power > 0 && rel < 0.0005);
        worst = std::max(worst,rel);
        if (w >= 3) CHECK(std::all_of(out.begin()+1+2*H,out.begin()+1+3*H,
                                      [](float v){ return v == 0; }));
        if (w == 7) term.assign(out.begin()+1,out.begin()+1+n);
        if (w == 2*index+1) {
            vector<long long> exact(8*H+3,-777);
            std::fill_n(exact.data()+1,n+1,0LL);
            Batch<true> e{c,layer,record,in.data(),router.data(),exact.data()+1,n,size_t(w),n+1};
            CHECK(forward(e,w,r));
            CHECK(exact[0] == -777 && exact[1] == 0);
            CHECK(std::all_of(exact.begin()+2+n,exact.end(),[](long long a){ return a == -777; }));
            for (size_t j = 0; j < n; ++j)
                CHECK(exact[2+j] == k31_exact_sum::to_fixed(out[1+j]).fixed);
        }
    }
}

template<int W, int K>
static void operands() {
    vector<Word> x(W*K/2);
    for (Word i = 0; i < x.size(); ++i) x[i] = i+1;
    bool ok = true;
    for (int tk = 0; tk < K/16; ++tk)
        for (int row = 0; row < 8; ++row)
            for (int pair = 0; pair < 8; ++pair) {
                Word got = detail::activation<W,K>(x.data(),4*row+pair%4,tk,pair/4);
                Word expected = row < W ? (row*K+16*tk)/2 + pair+1 : 0;
                if (got != expected) ok = false;
            }
    CHECK(ok);
}

static void schedule() {
    operands<1,H>(); operands<3,H>(); operands<5,H>(); operands<7,H>();
    operands<1,I>(); operands<3,I>(); operands<5,I>(); operands<7,I>();
    std::array<int,8*B> hits{};
    for (int t = 0; t < 256; ++t)
        for (int reg : {0,1,2,3})
            ++hits.at(detail::shared_base(t%32,t/32) + (reg%2)*B + (reg/2)*8);
    CHECK(std::all_of(hits.begin(),hits.end(),[](int v){ return v == 1; }));
    for (int d = 1; d < B; d *= 2) {
        hits.fill(0);
        for (int t = 0; t < 512; ++t) {
            int j = detail::butterfly(t,d);
            if (j/B != (j+d)/B || (j & d)) std::abort();
            ++hits.at(j);
            ++hits.at(j+d);
        }
        CHECK(std::all_of(hits.begin(),hits.end(),[](int v){ return v == 1; }));
    }
    CHECK(!scratch_words(-1) && !scratch_words(8) && !scratch_words(INT32_MAX));
}

int main() {
    schedule();
    primitives();
    negative();
    vector<float> terms[4];
    exercise({2,2,2},1,0,terms[0]);
    exercise({2,2,3},30,1,terms[1]);
    exercise({2,2,4},62,2,terms[2]);
    exercise({3,3,4},92,3,terms[3]);
    int order[] = {0,1,2}, permutations = 0;
    vector<long long> first;
    do {
        vector<long long> sum(1+7*H);
        for (int e : order)
            for (size_t j = 0; j < terms[e].size(); ++j) accumulate<true>(sum.data(),j,terms[e][j]);
        if (!permutations++) first = sum;
        CHECK(sum[0] == 0 && sum == first);
    } while (std::next_permutation(order,order+3));
    CHECK(permutations == 6);
    std::printf("PASS %d checks, 0 failed, 16 FP32, 4 exact, 6 permutations, max rel-L2 %.9g\n",
                checks,worst);
}
