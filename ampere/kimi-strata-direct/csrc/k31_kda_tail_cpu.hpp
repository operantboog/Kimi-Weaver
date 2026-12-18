#pragma once
#include <cmath>
#include <cstdint>
#ifndef __CUDACC__
#include <initializer_list>
#include <immintrin.h>
#endif

namespace k31_tail {
constexpr int dim = 128, heads = 96, inner = dim * heads;
constexpr float epsilon = 1.e-5f, bound = -5.f;

struct Decay {
    int width;
    const float *fb, *dt, *a;
    float *g1;
    // Both null when beta is still pending in the graph.
    const float *beta = nullptr;
    float *prob = nullptr;
};

struct Norm {
    int width;
    const float *x;
    float *out;
    // Null pair selects Q/K L2. Otherwise apply the learned weight and g2.
    const float *weight = nullptr, *gate = nullptr;
};

struct Span {
    uintptr_t lo, hi;
    Span(const float *p, int count) : lo(reinterpret_cast<uintptr_t>(p)), hi(lo + count*sizeof(float)) {}
    bool ok() const { return lo && !(lo % 16) && hi > lo; }
    bool separate(Span b) const { return hi <= b.lo || b.hi <= lo; }
    bool compatible(Span b) const { return (lo == b.lo && hi == b.hi) || separate(b); }
};

inline bool valid(Decay j) {
    if (j.width < 1 || j.width > 8) return false;
    const int n = j.width * inner, m = j.width * heads;
    Span x(j.fb,n), dt(j.dt,inner), a(j.a,heads), y(j.g1,n);
    if (!x.ok() || !dt.ok() || !a.ok() || !y.ok() || !y.compatible(x) ||
        !y.separate(dt) || !y.separate(a)) return false;
    if (!j.beta && !j.prob) return true;
    Span b(j.beta,m), p(j.prob,m);
    return b.ok() && p.ok() && p.compatible(b) && p.separate(x) && p.separate(dt) &&
           p.separate(a) && p.separate(y) && y.separate(b);
}

inline bool valid(Norm j) {
    if (j.width < 1 || j.width > 8) return false;
    const int n = j.width * inner;
    Span x(j.x,n), y(j.out,n);
    if (!x.ok() || !y.ok() || !y.compatible(x)) return false;
    if (!j.weight && !j.gate) return true;
    Span w(j.weight,dim), g(j.gate,n);
    return w.ok() && g.ok() && y.separate(w) && y.compatible(g);
}

#ifndef __CUDACC__
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

template<bool Vec> bool reference(Decay j) {
    if (!valid(j)) return false;
    for (int r = 0; r < heads*j.width; ++r) {
        const int h = r % heads;
        if (j.beta) j.prob[r] = sigmoid(j.beta[r]);
        for (int c = 0; c < dim; c += 8) {
            const float *x = j.fb + r*dim+c, *b = j.dt + h*dim+c;
            float *y = j.g1 + r*dim+c;
            if constexpr (Vec) {
                float t[8];
                __m256 z = _mm256_add_ps(_mm256_loadu_ps(x), _mm256_loadu_ps(b));
                _mm256_storeu_ps(t, _mm256_mul_ps(z, _mm256_set1_ps(j.a[h])));
                for (float &v : t) v = sigmoid(-v);
                _mm256_storeu_ps(y, _mm256_fmadd_ps(_mm256_set1_ps(bound),
                                 _mm256_loadu_ps(t), _mm256_setzero_ps()));
            } else {
                for (int i = 0; i < 8; ++i)
                    y[i] = std::fma(bound, sigmoid(-((x[i]+b[i])*j.a[h])), 0.f);
            }
        }
    }
    return true;
}

// Four adjacent columns per lane, then the descending XOR butterfly.
// Stage PTX rounds y*y first, then contracts x, z, w in that order.
// Only lane zero is needed on the host. Do not reassociate the row sum.
template<bool Vec> inline float squares(const float *x) {
    float s[32];
    if constexpr (Vec) {
        const __m256i idx = _mm256_setr_epi32(0,4,8,12,16,20,24,28);
        for (int i = 0; i < 32; i += 8) {
            __m256 a = _mm256_i32gather_ps(x+4*i+1, idx, 4);
            __m256 v = _mm256_mul_ps(a,a);
            for (int k : {0,2,3}) {
                a = _mm256_i32gather_ps(x+4*i+k, idx, 4);
                v = _mm256_fmadd_ps(a,a,v);
            }
            _mm256_storeu_ps(s+i,v);
        }
    } else {
        for (int i = 0; i < 32; ++i, x += 4) {
            s[i] = x[1]*x[1];
            for (int k : {0,2,3}) s[i] = std::fma(x[k],x[k],s[i]);
        }
    }
    for (int d = 16; d; d /= 2)
        for (int i = 0; i < d; ++i) s[i] += s[i+d];
    return s[0];
}

template<bool Vec> bool reference(Norm j) {
    if (!valid(j)) return false;
    const float scale = 1.f/std::sqrt(float(dim));
    for (int r = 0; r < heads*j.width; ++r) {
        const float *x = j.x + dim*r;
        const float inv = 1.f/std::sqrt(squares<Vec>(x)/dim + (j.gate ? epsilon : epsilon/dim));
        for (int c = 0; c < dim; c += 8) {
            int p = dim*r+c;
            if constexpr (Vec) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x+c), _mm256_set1_ps(inv));
                if (j.gate) {
                    float g[8];
                    for (int k = 0; k < 8; ++k) g[k] = sigmoid(j.gate[p+k]);
                    v = _mm256_mul_ps(_mm256_mul_ps(v,_mm256_loadu_ps(j.weight+c)),_mm256_loadu_ps(g));
                } else v = _mm256_mul_ps(v, _mm256_set1_ps(scale));
                _mm256_storeu_ps(j.out+p, v);
            } else {
                for (int k = 0; k < 8; ++k) {
                    float v = x[c+k]*inv;
                    j.out[p+k] = j.gate ? (v*j.weight[c+k])*sigmoid(j.gate[p+k]) : v*scale;
                }
            }
        }
    }
    return true;
}
#endif
} // namespace k31_tail
