#include "k31_kda_6proj_cpu.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
using namespace k31_kda6;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "failed line %d\n", __LINE__); std::abort(); } } while (0)

// Independent contiguous GGML decode. Exact dyadic inputs below keep the
// complete integer numerator representable, even before cancellation.
static double oracle(const Q4 *w, const Q8 *x) {
    double out = 0;
    for (int b = 0; b < blocks; ++b) {
        const Q4 &a = w[b];
        const uint8_t *s = a.scales;
        for (int i = 0; i < 8; ++i) {
            const int d = i < 4 ? s[i]%64 : s[i+4]%16 + 16*(s[i-4]/64);
            const int m = i < 4 ? s[i+4]%64 : s[i+4]/16 + 16*(s[i]/64);
            const auto &u = x[8*b+i];
            for (int l = 0; l < 32; ++l) {
                int byte = a.qs[32*(i/2)+l];
                int n = (i%2) ? byte/16 : byte%16;
                out += (fp(a.d)*d*n - fp(a.m)*m) * double(fp(u.d)) * u.qs[l];
            }
        }
    }
    return out;
}

static void parity(int seed) {
    std::mt19937 rng(seed);
    Q4 w[blocks]{};
    Q8 x[groups]{};
    for (int rep = 0; rep < 64; ++rep) {
        for (auto &a : w) {
            a.d = half_bits(rep < 32 ? 0.125f : float(rng()%1000)/723);
            a.m = half_bits(rep < 32 ? 0.25f : float(rng()%1000)/817);
            for (auto &s : a.scales) s = uint8_t(rng());
            for (auto &n : a.qs) n = uint8_t(rng());
        }
        for (auto &u : x) {
            float input[32];
            for (float &f : input) f = (int(rng()%255)-127) / 27.f;
            CHECK(quantize(input, u));
            if (rep < 32) {
                u.d = half_bits(0.5f);
                for (auto &z : u.qs) z = int8_t(int(rng()%5)-2);
            }
        }
        float a, b;
        CHECK(dot<false>(w,x,a) && dot<true>(w,x,b));
        CHECK(std::memcmp(&a,&b,4) == 0);
        if (rep < 32) CHECK(a == oracle(w,x));
    }
    float y = 17;
    w[blocks-1].m = 0x7c00;
    CHECK(!dot<true>(w,x,y) && y == 17);
    w[blocks-1].d = 0x7e00;
    CHECK(!dot<false>(w,x,y) && y == 17);
}

int main() {
    CHECK(enabled(nullptr)==0 && enabled("0")==0 && enabled("1")==1);
    for (auto bad : {"", "01", "-1", " 1", "yes"}) CHECK(enabled(bad)==-1);
    float z[32]{};
    Q8 u{};
    CHECK(quantize(z,u) && !u.d && !u.s);
    z[0]=127; z[1]=0.5f; z[2]=-0.5f;
    CHECK(quantize(z,u) && u.qs[0]==127 && u.qs[1]==1 && u.qs[2]==-1 &&
          u.d==0x3c00 && u.s==half_bits(127));
    for (float bad : {NAN, INFINITY, -INFINITY, 1e30f}) {
        z[31]=bad;
        CHECK(!quantize(z,u));
    }
    std::vector<Q4> weights(total*blocks);
    std::vector<float> output(total*8), input(K*8);
    std::vector<Q8> scratch(groups*8);
    unsigned error = 0;
    Job j{};
    j.cols = K;
    j.x = input.data(); j.input_bytes = K*8*4;
    j.error = &error;
    j.scratch = scratch.data(); j.scratch_bytes = groups*8*sizeof(Q8);
    int base = 0;
    for (int i = 0; i < sites; ++i) {
        j.view[i] = {weights.data()+base*blocks, output.data()+base*8,
                     rows[i]*blocks*sizeof(Q4), rows[i]*8*sizeof(float), rows[i]};
        base += rows[i];
    }
    CHECK(base == total);
    for (int width = 1; width <= 8; ++width) {
        j.width = width;
        CHECK(valid(j));
        for (int t = 0; t < width; ++t) {
            int flat = 0;
            for (int s = 0; s < sites; ++s)
                for (int r = 0; r < rows[s]; ++r) {
                    int off = flat++;
                    CHECK(split(off)==s && off==r);
                    j.view[s].y[t*rows[s]+off] = float(t*total+flat);
                }
            CHECK(flat==total);
        }
    }
    for (int i = 0; i < sites; ++i) {
        Job bad = j; --bad.view[i].n; CHECK(!valid(bad));
        bad = j; --bad.view[i].weight_bytes; CHECK(!valid(bad));
        bad = j; --bad.view[i].output_bytes; CHECK(!valid(bad));
        bad = j; bad.view[i].y = j.view[(i+1)%sites].y+1; CHECK(!valid(bad));
    }
    for (int n : {0, K-256, K-1, K+1}) { Job bad=j; bad.cols=n; CHECK(!valid(bad)); }
    for (int n : {0,9}) { Job bad=j; bad.width=n; CHECK(!valid(bad)); }
    Job bad=j; bad.x++; CHECK(!valid(bad));
    bad=j; --bad.scratch_bytes; CHECK(!valid(bad));
    bad=j; bad.x=nullptr; CHECK(!valid(bad));
    bad=j; bad.error=reinterpret_cast<unsigned *>(UINTPTR_MAX-3); CHECK(!valid(bad));
    bad=j; bad.x=j.view[0].y; CHECK(!valid(bad));
    std::thread worker(parity, 14);
    parity(17);
    worker.join();
    std::puts("KDA6 OK, W=1..8, all rows, 128 scalar/AVX2 pairs, 64 exact GGML dots");
}
