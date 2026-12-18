// Standalone KMUL v1 expert. No backend registration or implicit enablement.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define K31_M1_HD __host__ __device__ __forceinline__
#else
#define K31_M1_HD inline
#endif
#include "k31_exact_sum.h"

namespace k31_mul1 {
using Word = std::uint32_t;
using Byte = unsigned char;
constexpr int H = 3584, I = 3072, B = 128;
constexpr Word magic = 0x4c554d4b;
struct Rates { Word gate, up, down; };
struct Matrix { Word codes, suh, svh; };
struct Header {
    Word tag, version, hidden, intermediate;
    Rates rates;
    Word bytes;
    Matrix gate, up, down;
    Word reserved[15];
};
static_assert(sizeof(Header) == 128 && sizeof(Matrix) == 12);
static_assert(H % B == 0 && I % B == 0 && sizeof(float) == 4);

// KMUL v1 implicitly fixes normalized H128 on both sides of each matrix.
K31_M1_HD constexpr bool supported(Rates r) {
    return r.gate == r.up && ((r.gate == 2 && r.down >= 2 && r.down <= 4) ||
                              (r.gate == 3 && r.down == 4));
}
constexpr Matrix matrix(Word at, Word rate, Word k) {
    Word su = at + (H * I / 16) * rate;
    return {at, su, su + 2 * k};
}
constexpr Header layout(Rates r) {
    if (!supported(r)) return {};
    auto g = matrix(sizeof(Header), r.gate, H);
    auto u = matrix(g.svh + 2 * I, r.up, H);
    auto d = matrix(u.svh + 2 * I, r.down, I);
    return {magic, 1, H, I, r, d.svh + 2 * H, g, u, d, {}};
}
static_assert(layout({2,2,2}).bytes == 4168832);
static_assert(layout({2,2,3}).bytes == 4856960);
static_assert(layout({2,2,4}).bytes == 5545088);
static_assert(layout({3,3,4}).bytes == 6921344);

// Homogeneous run inside a possibly mixed bank. Leave offset intact on error.
inline bool offset(size_t start, size_t index, Rates r, size_t extent, size_t& out) {
    const size_t n = layout(r).bytes;
    if (!n || start % 128 || start > extent || index >= (extent - start) / n) return false;
    out = start + index * n;
    return true;
}

enum class Mode { off, l1_30, rings };
struct Config {
    Mode mode = Mode::off;
    unsigned end = 0;
    bool allows(unsigned layer, Rates r) const {
        if (!layer || layer > end || !supported(r)) return false;
        if (mode == Mode::l1_30) return end <= 30 && r.gate == 2 && r.down == 3;
        if (mode != Mode::rings || end > 92) return false;
        if (layer <= 30) return r.down == 2;
        if (layer <= 61) return r.down == 3;
        return r.down == 4;
    }
};
inline bool parse(const char* mode, const char* last, Config& out) {
    out = {};
    if (!mode || !std::strcmp(mode, "off")) return !last;
    bool early = !std::strcmp(mode, "l1_30");
    if (!early && std::strcmp(mode, "rings")) return false;
    const unsigned limit = early ? 30 : 92;
    unsigned end = limit;
    if (last) {
        if (*last < '1' || *last > '9') return false;
        end = 0;
        for (; *last; ++last) {
            if (*last < '0' || *last > '9') return false;
            end = end * 10 + unsigned(*last - '0');
            if (end > limit) return false;
        }
    }
    out = {early ? Mode::l1_30 : Mode::rings, end};
    return true;
}
inline bool environment(Config& out) {
    return parse(std::getenv("K31_STRATA_MUL1_COMPACT_MODE"),
                 std::getenv("K31_STRATA_MUL1_END_LAYER"), out);
}

struct Span { const void* p; size_t bytes; };
inline bool disjoint(const Span* s, int count) {
    for (int i = 0; i < count; ++i) {
        auto a = reinterpret_cast<uintptr_t>(s[i].p);
        if (!a || a % 4 || !s[i].bytes || s[i].bytes > UINTPTR_MAX - a) return false;
        for (int j = 0; j < i; ++j) {
            auto b = reinterpret_cast<uintptr_t>(s[j].p);
            if (a < b + s[j].bytes && b < a + s[i].bytes) return false;
        }
    }
    return true;
}
inline bool valid(Span record, const Header& h) {
    const auto canonical = layout(h.rates);
    if (std::memcmp(&h, &canonical, sizeof h)) return false;
    const Word one = 1;
    if (*reinterpret_cast<const Byte*>(&one) != 1 || !disjoint(&record, 1) ||
        record.bytes != h.bytes || !h.bytes || std::memcmp(record.p, &h, sizeof h)) return false;
    auto p = static_cast<const Byte*>(record.p);
    for (auto m : {h.gate, h.up, h.down}) {
        for (Word i = m.suh; i < m.suh + 2 * (H + I); i += 2)
            if ((p[i+1] & 0x7c) == 0x7c) return false;
    }
    return true;
}

K31_M1_HD float situ(float g, float u, float wt) {
    if (wt == 0.f) return 0.f;
    float a = 4.f * tanhf(g / 4.f) * (1.f / (1.f + expf(-g)));
    return wt * a * (25.f * tanhf(u / 25.f));
}
K31_M1_HD float affine(Word sum) { return float(sum) * 0x1.bb8p-8f - 0x1.bap1f; }
K31_M1_HD Word state(Word group, unsigned rate, unsigned i) {
    return (group >> (4 * rate - (i + 1) * rate / 2)) & 65535u;
}
constexpr float norm = 0.08838834764831844055f;
inline float half_value(const Byte* p) {
#ifdef __CUDACC__
    __half v;
#else
    _Float16 v;
#endif
    std::memcpy(&v, p, 2);
    return float(v);
}
inline float rounded(float x) {
#ifdef __CUDACC__
    return __half2float(__float2half_rn(x));
#else
    return float(static_cast<_Float16>(x));
#endif
}
inline float weight(Word s) {
    Word q = s * 0x83dcd12du;
    return rounded(affine((q & 255) + ((q >> 8) & 255) + ((q >> 16) & 255) + (q >> 24)));
}
inline void fwht(float* x) {
    for (int d = 1; d < B; d *= 2)
        for (int i = 0; i < B; i += 2*d)
            for (int j = i; j < i+d; ++j) {
                float a = x[j], b = x[j+d];
                x[j] = a + b;
                x[j+d] = a - b;
            }
    for (int i = 0; i < B; ++i) x[i] *= norm;
}

namespace detail {
// Trusted tile view after record validation. Local words avoid unaligned loads.
inline void tile(const Byte* p, unsigned rate, float* dst) {
    Word w[16];
    std::memcpy(w, p, rate * 16);
    for (unsigned lane = 0; lane < 32; ++lane) {
        unsigned end = (lane + 1) * (4 * rate);
        unsigned lo = (end - 1) / 32, hi = lo ? lo - 1 : 4 * rate - 1;
        Word group = Word(((uint64_t(w[hi]) << 32) | w[lo]) >> ((0u - end) & 31));
        for (unsigned i = 0; i < 8; ++i) {
            unsigned k = 2 * (lane % 4) + (i & 1) + 4 * (i & 2);
            unsigned n = lane / 4 + 2 * (i & 4);
            dst[16*k+n] = weight(state(group, rate, i));
        }
    }
}

inline bool project(const Byte* p, Matrix m, unsigned rate, int rows, int k, int n,
                    const float* x, float* y) {
    std::vector<float> a(rows*k);
    for (int r = 0; r < rows; ++r) {
        float* row = a.data() + r*k;
        for (int j = 0; j < k; ++j) row[j] = x[r*k+j] * half_value(p + m.suh + 2*j);
        for (int j = 0; j < k; j += B) fwht(row+j);
        for (int j = 0; j < k; ++j) {
            if (!(std::fabs(row[j]) < 65520.f)) return false;
            row[j] = rounded(row[j]);
        }
    }
    for (int j = 0; j < rows*n; ++j) y[j] = 0;
    for (int tk = 0; tk < k/16; ++tk)
        for (int tn = 0; tn < n/16; ++tn) {
            float t[256];
            tile(p + m.codes + (tk*(n/16)+tn)*16*rate, rate, t);
            for (int r = 0; r < rows; ++r) {
                float* dst = y + r*n + tn*16;
                for (int i = 0; i < 16; ++i) {
                    float v = a[r*k + tk*16+i];
                    for (int j = 0; j < 16; ++j) dst[j] += t[16*i+j]*v;
                }
            }
        }
    for (int r = 0; r < rows; ++r) {
        float* row = y + r*n;
        for (int j = 0; j < n; j += B) fwht(row+j);
        for (int j = 0; j < n; ++j) {
            row[j] *= half_value(p + m.svh + 2*j);
            if (!std::isfinite(row[j])) return false;
        }
    }
    return true;
}
} // namespace detail

template<bool Exact> using Cell = std::conditional_t<Exact, long long, float>;
template<bool Exact> struct Batch {
    Config config;
    unsigned layer;
    Span record;
    const float *x, *router;
    Cell<Exact>* sum;
    size_t x_count, router_count, sum_count;
    bool accepts(int w, Rates r) const {
        if ((w != 1 && w != 3 && w != 5 && w != 7) || !config.allows(layer, r) ||
            record.bytes != layout(r).bytes || x_count != size_t(w*H) ||
            router_count != size_t(w) || sum_count != x_count + Exact ||
            reinterpret_cast<uintptr_t>(sum) % sizeof(*sum)) return false;
        Span spans[] = {record, {x,x_count*4}, {router,router_count*4}, {sum,sum_count*sizeof(*sum)}};
        return disjoint(spans, 4);
    }
};

template<bool Exact>
inline void accumulate(Cell<Exact>* sum, size_t j, float v) {
    if constexpr (Exact) {
        auto t = k31_exact_sum::to_fixed(v);
        sum[0] += t.clamped;
        sum[1+j] += t.fixed;
    } else sum[j] += v;
}

template<bool Exact>
inline bool forward(const Batch<Exact>& b, int w, Rates r) {
    auto h = layout(r);
    if (!b.accepts(w,r) || !valid(b.record,h)) return false;
    for (int j = 0; j < w; ++j) if (!std::isfinite(b.router[j])) return false;
    auto p = static_cast<const Byte*>(b.record.p);
    std::vector<float> g(w*I), u(w*I), y(w*H);
    if (!detail::project(p,h.gate,r.gate,w,H,I,b.x,g.data()) ||
        !detail::project(p,h.up,r.up,w,H,I,b.x,u.data())) return false;
    for (int j = 0; j < w*I; ++j) g[j] = situ(g[j],u[j],b.router[j/I]);
    if (!detail::project(p,h.down,r.down,w,I,H,g.data(),y.data())) return false;
    for (int j = 0; j < w*H; ++j) accumulate<Exact>(b.sum,j,y[j]);
    return true;
}

constexpr size_t scratch_words(int w) {
    return (w == 1 || w == 3 || w == 5 || w == 7) ? size_t(w) * (2*H + I) / 2 + 1 : 0;
}
template<bool Exact>
inline bool buffers(const Batch<Exact>& b, int w, Rates r, Word* scratch, size_t count) {
    if (!b.accepts(w,r) || count != scratch_words(w)) return false;
    Span spans[] = {b.record, {b.x,b.x_count*4}, {b.router,b.router_count*4},
                    {b.sum,b.sum_count*sizeof(*b.sum)}, {scratch,count*4}};
    return disjoint(spans, 5);
}

namespace detail {
// Shared with the CPU schedule checks. Return before forming a padded-row address.
template<int W, int K>
K31_M1_HD Word activation(const Word* x, int lane, int tk, int part) {
    if (lane/4 >= W) return 0;
    return x[(lane/4)*(K/2) + 8*tk + lane%4 + 4*part];
}
K31_M1_HD int shared_base(int lane, int warp) {
    return 2*(lane%4)*B + 16*warp + lane/4;
}
K31_M1_HD int butterfly(int t, int d) { return 2*t - (t & (d-1)); }
} // namespace detail

#ifdef __CUDACC__
namespace detail {
__device__ __forceinline__ Word coefficient(Word s) {
    Word sum = __dp4a(s * 0x83dcd12du, 0x01010101u, 0u);
    return __half_as_ushort(__float2half_rn(affine(sum)));
}
template<int R>
__device__ __forceinline__ Word fragment(Word group, int i) {
    return coefficient(state(group,R,i)) | (coefficient(state(group,R,i+1)) << 16);
}

// Eight warps own consecutive 16-column tiles. Write all 8 shared rows,
// even when operand B zero-pads the last lanes.
template<int W, int R, int K, int N>
__device__ __forceinline__ void product(const Word* codes, const Word* x, float* y) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int tn = blockIdx.x * 8 + warp;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    constexpr int words = 4*R;
    int end = (lane+1)*words, lo = (end-1)/32;
    #pragma unroll 1
    for (int tk = 0; tk < K/16; ++tk) {
        Word v = lane < words ? codes[(tk*(N/16)+tn)*words+lane] : 0;
        Word low = __shfl_sync(0xffffffffu,v,lo);
        Word high = __shfl_sync(0xffffffffu,v,(lo+words-1)%words);
        Word group = __funnelshift_r(low,high,(-end)&31);
        Word b0 = activation<W,K>(x,lane,tk,0);
        Word b1 = activation<W,K>(x,lane,tk,1);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(fragment<R>(group,0)), "r"(fragment<R>(group,4)),
                       "r"(fragment<R>(group,2)), "r"(fragment<R>(group,6)),
                       "r"(b0), "r"(b1));
    }
    int j = shared_base(lane,warp);
    y[j] = d0;
    y[j+B] = d1;
    y[j+8] = d2;
    y[j+B+8] = d3;
}

// 512 disjoint butterflies per step. Pair indices never cross a row.
__device__ __forceinline__ void transform(float* y) {
    __syncthreads();
    #pragma unroll
    for (int d = 1; d < B; d *= 2) {
        #pragma unroll
        for (int j = 0; j < 512; j += 256) {
            int i = butterfly(int(threadIdx.x)+j,d);
            float a = y[i], b = y[i+d];
            y[i] = a+b;
            y[i+d] = a-b;
        }
        __syncthreads();
    }
}
__device__ __forceinline__ float scale(const Word* rec, Word byte, int j) {
    Word v = rec[byte/4 + j/2];
    return __half2float(__ushort_as_half(static_cast<unsigned short>(v >> (16*(j&1)))));
}
template<int W, int K>
__device__ __forceinline__ void pack(float* y, Word* x, int base, Word* error) {
    transform(y);
    for (int j = threadIdx.x; j < W*B/2; j += 256) {
        float a = y[2*j]*norm, b = y[2*j+1]*norm;
        Word pair = Word(__half_as_ushort(__float2half_rn(a))) |
                   (Word(__half_as_ushort(__float2half_rn(b))) << 16);
        if ((pair & 0x7c00u) == 0x7c00u || (pair & 0x7c000000u) == 0x7c000000u)
            atomicExch(error,1u);
        x[(j/64)*(K/2)+base/2+j%64] = pair;
    }
}
} // namespace detail

// Same symbol, three stream-ordered grids. No cross-block polling.
// header is passed by value from launch(), never read from pageable host memory.
template<int W, int RateGate2, int RateUp2, int RateDown2, bool ExactSum>
__global__ __launch_bounds__(256,4)
void k31_mul1_expert_forward_kernel(const Word* rec, Header header, const float* x,
                                    const float* router, Cell<ExactSum>* sum,
                                    Word* work, unsigned phase) {
    static_assert(W == 1 || W == 3 || W == 5 || W == 7);
    static_assert(supported({RateGate2,RateUp2,RateDown2}));
    if (!rec || !x || !router || !sum || !work || phase > 2 || blockDim.x != 256 ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1 ||
        gridDim.x != (phase == 0 ? 2*H/B : phase == 1 ? I/B : H/B)) return;
    __shared__ float g[8*B], u[8*B];
    Word* up = work + W*H/2;
    Word* down = up + W*H/2;
    Word* error = down + W*I/2;
    int base = blockIdx.x*B;
    if (phase == 0) {
        // Validate the actual device header without taking a kernel parameter's
        // address (which would materialize a thread-local copy).
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if (rec[0] != magic || rec[1] != 1 || rec[2] != H || rec[3] != I ||
                rec[4] != RateGate2 || rec[5] != RateUp2 || rec[6] != RateDown2 ||
                rec[7] != header.bytes ||
                rec[8] != header.gate.codes || rec[9] != header.gate.suh || rec[10] != header.gate.svh ||
                rec[11] != header.up.codes || rec[12] != header.up.suh || rec[13] != header.up.svh ||
                rec[14] != header.down.codes || rec[15] != header.down.suh || rec[16] != header.down.svh)
                atomicExch(error,1u);
            for (int j = 17; j < 32; ++j) if (rec[j]) atomicExch(error,1u);
        }
        bool second = base >= H;
        if (second) base -= H;
        Word su = second ? header.up.suh : header.gate.suh;
        for (int j = threadIdx.x; j < 8*B; j += 256) {
            int c = base + j%B;
            g[j] = j < W*B ? x[(j/B)*H+c] * detail::scale(rec,su,c) : 0.f;
        }
        detail::pack<W,H>(g,second ? up : work,base,error);
    } else if (phase == 1) {
        detail::product<W,RateGate2,H,I>(rec+header.gate.codes/4,work,g);
        detail::product<W,RateUp2,H,I>(rec+header.up.codes/4,up,u);
        detail::transform(g);
        detail::transform(u);
        for (int j = threadIdx.x; j < 8*B; j += 256) {
            int c = base + j%B;
            float a = g[j]*norm * detail::scale(rec,header.gate.svh,c);
            float b = u[j]*norm * detail::scale(rec,header.up.svh,c);
            float wt = j < W*B ? router[j/B] : 0.f;
            if (!isfinite(a) || !isfinite(b) || !isfinite(wt)) atomicExch(error,1u);
            g[j] = situ(a,b,wt) * detail::scale(rec,header.down.suh,c);
        }
        detail::pack<W,I>(g,down,base,error);
    } else {
        __shared__ Word invalid;
        if (threadIdx.x == 0) invalid = atomicOr(error,0u) & 1u;
        __syncthreads();
        if (invalid) return;
        detail::product<W,RateDown2,I,H>(rec+header.down.codes/4,down,g);
        detail::transform(g);
        for (int j = threadIdx.x; j < W*B; j += 256) {
            int c = base + j%B, out = (j/B)*H+c;
            float v = g[j]*norm * detail::scale(rec,header.down.svh,c);
            if (!isfinite(v)) atomicOr(error,2u);
            if constexpr (ExactSum)
                k31_exact_sum::add_term(reinterpret_cast<unsigned long long*>(sum),out,v);
            else atomicAdd(sum+out,v);
        }
    }
}

template<int W, int G, int U, int D, bool Exact>
inline cudaError_t launch(const Batch<Exact>& b, Word* scratch, size_t count, cudaStream_t stream) {
    constexpr Rates r{G,U,D};
    if (!buffers(b,W,r,scratch,count)) return cudaErrorInvalidValue;
    auto err = cudaMemsetAsync(scratch+count-1,0,sizeof(Word),stream);
    for (unsigned phase = 0; phase < 3 && err == cudaSuccess; ++phase) {
        unsigned blocks = phase == 0 ? 2*H/B : phase == 1 ? I/B : H/B;
        k31_mul1_expert_forward_kernel<W,G,U,D,Exact><<<blocks,256,0,stream>>>(
            static_cast<const Word*>(b.record.p),layout(r),b.x,b.router,b.sum,scratch,phase);
        err = cudaGetLastError();
    }
    return err;
}

// Call after successful enqueue, before reusing scratch. On any failure discard
// the complete accumulation, including contributions from concurrent experts.
inline cudaError_t finish(const Word* scratch, size_t count, cudaStream_t stream) {
    if (!scratch || (count != scratch_words(1) && count != scratch_words(3) &&
        count != scratch_words(5) && count != scratch_words(7))) return cudaErrorInvalidValue;
    Word error = 0;
    auto err = cudaMemcpyAsync(&error,scratch+count-1,sizeof error,cudaMemcpyDeviceToHost,stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;
    return error ? cudaErrorInvalidValue : cudaSuccess;
}
#endif
} // namespace k31_mul1
#undef K31_M1_HD
