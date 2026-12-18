#include "k31_kda_tail_cpu.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using namespace k31_tail;
using V = std::vector<float>;
static void equal(const V &x, const V &y) {
    assert(x.size() == y.size() && !std::memcmp(x.data(), y.data(), x.size()*4));
}

static void test(int w) {
    int n = w*inner, m = w*heads;
    V x(n), dt(inner), a(heads), beta(m), g(n), weight(dim);
    V y(n+4,42), z(n+4,42), b(m), p(m);
    unsigned state = 100+w;
    for (V *v : {&x,&dt,&a,&beta,&g,&weight})
        for (auto &f : *v) {
            state = 1664525*state + 1013904223;
            f = (int(state >> 8)-8388608)*0x1.1bcp-21f;
        }
    for (int i = 0; i < dim; ++i) x[i] = 0;
    x[dim] = 1.e-8f;
    g[dim] = -1000;
    g[dim+1] = beta[0] = 1000;
    beta[1] = -1000;
    Decay d{w,x.data(),dt.data(),a.data(),y.data(),beta.data(),b.data()};
    assert(reference<false>(d));
    d.g1 = z.data(); d.prob = p.data();
    assert(reference<true>(d));
    equal(y,z); equal(b,p);
    assert(p[0] == 1 && p[1] == 0);
    for (int i = 0; i < n; ++i) {
        float u = (x[i]+dt[i%inner])*a[(i/dim)%heads];
        assert(y[i] == -5.f*(1.f/(1.f+std::exp(u))));
    }
    d.prob = nullptr;
    assert(!valid(d));
    d.beta = nullptr;
    V alias(x);
    d.fb = d.g1 = alias.data();
    assert(reference<true>(d) && !std::memcmp(alias.data(),y.data(),4*n));
    d.g1 += 4;
    assert(!valid(d));
    d.g1 = dt.data();
    assert(!valid(d));
    d.g1 = z.data(); d.a = nullptr;
    assert(!valid(d));

    for (bool post : {false,true}) {
        Norm j{w,x.data(),y.data(),post ? weight.data() : nullptr,post ? g.data() : nullptr};
        assert(reference<false>(j));
        j.out = z.data();
        assert(reference<true>(j));
        equal(y,z);
        assert(z[n] == 42 && z[n+3] == 42);
        for (int r = 0; r < m; ++r) {
            double sum = 0;
            for (int i = r*dim; i < (r+1)*dim; ++i) sum += double(x[i])*x[i];
            for (int i = r*dim; i < (r+1)*dim; ++i) {
                double ref = post ? x[i]/std::sqrt(sum/128+1.e-5)*weight[i%128]/(1+std::exp(-double(g[i])))
                                  : x[i]/std::sqrt(sum+1.e-5);
                assert(std::abs(ref-z[i]) <= 8.e-7*(1+std::abs(ref)));
            }
        }
        alias = x;
        j.x = j.out = alias.data();
        assert(reference<true>(j) && !std::memcmp(alias.data(),z.data(),4*n));
        j.out += 1;
        assert(!valid(j));
        j.out += 3;
        assert(!valid(j));
        j.out = z.data(); j.width = 9;
        assert(!valid(j));
        j.width = 0;
        assert(!valid(j));
        j.width = w; j.gate = g.data(); j.weight = nullptr;
        assert(!valid(j));
    }
    x[0] = NAN;
    assert(reference<true>(Norm{w,x.data(),z.data()}) && std::isnan(z[127]));
}

int main() {
    std::thread t([] { for (int w = 1; w <= 8; w += 2) test(w); });
    for (int w = 2; w <= 8; w += 2) test(w);
    t.join();
    std::puts("W=1..8 scalar/AVX2/FMA bitwise PASS (1330560 FP32 results)");
}
