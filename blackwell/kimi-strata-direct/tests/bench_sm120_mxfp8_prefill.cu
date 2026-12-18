// Offline build and isolated run instructions in sm120-aot-mxfp8-audit.md.
#include "../csrc/iq2_xxs_tables.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 1200 || (!defined(__CUDA_ARCH_FEAT_SM120_ALL) && __CUDA_ARCH_SPECIFIC__ != 1200))
#error Build for sm_120a only
#endif

namespace {
constexpr int K = 7168, N = 2048, max_m = 2048;
constexpr size_t workspace_bytes = 32u << 20;
struct Block {
    half d;
    uint16_t qs[32];
};
static_assert(sizeof(Block) == 66 && K % 256 == 0 && N % 128 == 0);
using FP8 = __nv_fp8_e4m3;

void require(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

// cuBLASLt VEC32 UE8M0. Each 128-row by 4-scale tile is 32 x 4 x 4 bytes.
__host__ __device__ int scale_index(int row, int group) {
    return ((row / 128) * (K / 128) + group / 4) * 512
         + (row % 32) * 16 + (row % 128) / 32 * 4 + group % 4;
}

// One 32-value group has four grid indices, four 7-bit sign indices and a scale nibble.
__host__ __device__ float unpack(const Block &b, int i, const uint64_t *grid, const uint8_t *signs) {
    const uint16_t *q = b.qs + (i / 32) * 4;
    const int octet = i / 8 % 4;
    const unsigned code = (q[octet / 2] >> (8 * (octet % 2))) & 255;
    const unsigned hi = q[2] | (unsigned(q[3]) << 16);
    const int mag = (grid[code] >> (8 * (i % 8))) & 255;
    const int mask = signs[(hi >> (7 * octet)) & 127];
    return __half2float(b.d) * (0.5f + (hi >> 28)) * 0.25f * ((mask >> (i % 8)) & 1 ? -mag : mag);
}

// Bounded, finite synthetic inputs. Unit scale for an all-zero group.
__host__ __device__ int exponent(float peak) {
    if (peak == 0) return 0;
    int e;
    const float f = frexpf(peak, &e);
    return e - 9 + (f > 0.875f);
}

void self_test() {
    std::vector<bool> used(N * K / 32);
    for (int r = 0; r < N; ++r) {
        for (int i = 0; i < K / 32; ++i) {
            const int j = scale_index(r, i);
            require(unsigned(j) < used.size() && !used[j], "invalid scale layout");
            used[j] = true;
        }
    }
    require(scale_index(32, 0) == 4 && scale_index(1, 3) == 19 &&
            scale_index(128, 4) == 29184, "unexpected scale tile order");
    require(exponent(0) == 0 && exponent(448) == 0 && exponent(449) == 1 &&
            exponent(112) == -2, "incorrect UE8M0 exponent");
    Block b{};
    b.d = __float2half(1);
    b.qs[0] = 1;
    b.qs[2] = 1;
    b.qs[31] = 0xf000;
    auto w = [&](int i) { return unpack(b, i, K31_IQ2XXS_GRID, K31_KSIGNS_IQ2XS); };
    require(w(0) == -43.f/8 && w(1) == 1 && w(7) == -1 && w(8) == 1 &&
            w(255) == 31, "incorrect IQ2_XXS unpack");
}
} // namespace

#ifdef HOST_CHECK
int main() { self_test(); }
#else
#include <cublasLt.h>
#include <cuda_runtime.h>

namespace {
void check(cudaError_t rc, int line) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(rc));
        std::exit(1);
    }
}
void check(cublasStatus_t rc, int line) {
    if (rc != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLASLt line %d: status %d\n", line, int(rc));
        std::exit(1);
    }
}
#define CHECK(call) check((call), __LINE__)

__device__ uint64_t grid_table[256];
__device__ uint8_t sign_table[128];

// One full warp owns each K group. All requested shapes tile exactly.
__device__ void pack(float v, int i, FP8 *out, uint8_t *sf) {
    float peak = fabsf(v);
    for (int s = 16; s; s /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, s));
    const int e = exponent(peak);
    if (i % 32 == 0) sf[scale_index(i / K, i % K / 32)] = uint8_t(e + 127);
    out[i] = FP8(v * __int_as_float((127 - e) << 23));
}

template<bool mx>
__global__ void expand(const Block *src, void *out, uint8_t *sf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const half v = __float2half(unpack(src[i / 256], i % 256, grid_table, sign_table));
    if constexpr (mx) pack(__half2float(v), i, static_cast<FP8 *>(out), sf);
    else static_cast<half *>(out)[i] = v;
}

__global__ void quantize_x(const half *x, FP8 *out, uint8_t *sf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    pack(__half2float(x[i]), i, out, sf);
}

template<class T> struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t count) { CHECK(cudaMalloc(&p, count * sizeof(T))); }
    Buffer(const Buffer &) = delete;
    ~Buffer() { CHECK(cudaFree(p)); }
};

// Column-major W^T X = [N,M], equivalent to row-major X W^T = [M,N].
struct Plan {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    cublasLtMatmulHeuristicResult_t choice{};
    Plan(cublasLtHandle_t lt, int m, uint8_t *sa = nullptr, uint8_t *sb = nullptr) {
        CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t trans = CUBLAS_OP_T;
        CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        const auto type = sa ? CUDA_R_8F_E4M3 : CUDA_R_16F;
        if (sa) {
            auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            for (auto attr : {CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_DESC_B_SCALE_MODE})
                CHECK(cublasLtMatmulDescSetAttribute(op, attr, &mode, sizeof(mode)));
            CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)));
            CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
        }
        CHECK(cublasLtMatrixLayoutCreate(&a, type, K, N, K));
        CHECK(cublasLtMatrixLayoutCreate(&b, type, K, m, K));
        CHECK(cublasLtMatrixLayoutCreate(&c, CUDA_R_16F, N, m, N));
        cublasLtMatmulPreference_t pref;
        CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &workspace_bytes, sizeof(workspace_bytes)));
        int count = 0;
        CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 1, &choice, &count));
        CHECK(cublasLtMatmulPreferenceDestroy(pref));
        require(count == 1 && choice.state == CUBLAS_STATUS_SUCCESS && choice.workspaceSize <= workspace_bytes,
                sa ? "No MXFP8 algorithm" : "No FP16 algorithm");
    }
    ~Plan() {
        for (auto layout : {a,b,c}) CHECK(cublasLtMatrixLayoutDestroy(layout));
        CHECK(cublasLtMatmulDescDestroy(op));
    }
    void run(cublasLtHandle_t lt, void *w, void *x, half *y, void *work, cudaStream_t stream) {
        const float alpha = 1, beta = 0;
        CHECK(cublasLtMatmul(lt, op, &alpha, w, a, x, b, &beta, y, c, y, c,
                             &choice.algo, work, workspace_bytes, stream));
    }
};

// Recompute selected dots from the host sources, without the device scale layout.
double dot(const Block *w, const half *x, bool mx) {
    double sum = 0;
    for (int k = 0; k < K; k += 32) {
        float a[32], b[32], pa = 0, pb = 0;
        for (int j = 0; j < 32; ++j) {
            a[j] = __half2float(__float2half(unpack(w[k/256], k%256+j, K31_IQ2XXS_GRID, K31_KSIGNS_IQ2XS)));
            b[j] = __half2float(x[k+j]);
            pa = std::max(pa, std::abs(a[j]));
            pb = std::max(pb, std::abs(b[j]));
        }
        auto scale = [](float peak) { return peak ? std::exp2(std::ceil(std::log2(peak / 448.0))) : 1.0; };
        const float sa = scale(pa), sb = scale(pb);
        for (int j = 0; j < 32; ++j) {
            if (mx) {
                a[j] = float(FP8(a[j]/sa)) * sa;
                b[j] = float(FP8(b[j]/sb)) * sb;
            }
            sum += double(a[j]) * b[j];
        }
    }
    return sum;
}

double validate(int m, const std::vector<Block> &w, const std::vector<half> &x,
                const std::vector<half> &ref, const std::vector<half> &test) {
    double power = 0, error = 0;
    for (int i = 0; i < m*N; ++i) {
        const double y = __half2float(ref[i]), z = __half2float(test[i]);
        power += y*y;
        error += (y-z)*(y-z);
    }
    require(power > 0 && std::isfinite(power) && std::isfinite(error), "invalid GEMM output");
    for (int i = 0; i < 16; ++i) {
        const int r = (m-1)*i/15, c = (i*719+31)%N;
        for (bool mx : {false, true}) {
            const double want = dot(&w[c*(K/256)], &x[r*K], mx);
            const double got = __half2float((mx ? test : ref)[r*N+c]);
            require(std::abs(got-want) <= 0.002 * (1+std::abs(want)), "sample dot mismatch");
        }
    }
    return std::sqrt(error / power);
}

struct Times {
    float prep = 0, gemm = 0, total = 0;
};

void probe(cublasLtHandle_t lt, cudaStream_t stream, const std::vector<Block> &w, const std::vector<half> &x) {
    Buffer<Block> iq(w.size());
    Buffer<half> x16(x.size()), w16(N*K), out16(max_m*N), out8(max_m*N);
    Buffer<FP8> x8(x.size()), w8(N*K);
    Buffer<uint8_t> sw(N*K/32), sx(max_m*K/32), work(workspace_bytes);
    CHECK(cudaMemcpyToSymbol(grid_table, K31_IQ2XXS_GRID, sizeof(K31_IQ2XXS_GRID)));
    CHECK(cudaMemcpyToSymbol(sign_table, K31_KSIGNS_IQ2XS, sizeof(K31_KSIGNS_IQ2XS)));
    CHECK(cudaMemcpy(iq.p, w.data(), w.size()*sizeof(Block), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x16.p, x.data(), x.size()*sizeof(half), cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t begin, middle, end;
    for (auto *event : {&begin,&middle,&end}) CHECK(cudaEventCreate(event));
    constexpr int repeats = 20;
    for (int m : {256, 512, 2048}) {
        Plan fp(lt, m), mx(lt, m, sw.p, sx.p);
        Times times[2]{};
        for (int it = -2; it < repeats; ++it) {
            for (int p = 0; p < 2; ++p) {
                const int which = p ^ ((it+2) % 2);
                CHECK(cudaEventRecord(begin, stream));
                if (which) {
                    expand<true><<<N*K/256,256,0,stream>>>(iq.p, w8.p, sw.p);
                    quantize_x<<<m*K/256,256,0,stream>>>(x16.p, x8.p, sx.p);
                } else {
                    expand<false><<<N*K/256,256,0,stream>>>(iq.p, w16.p, nullptr);
                }
                CHECK(cudaGetLastError());
                CHECK(cudaEventRecord(middle, stream));
                if (which) mx.run(lt, w8.p, x8.p, out8.p, work.p, stream);
                else fp.run(lt, w16.p, x16.p, out16.p, work.p, stream);
                CHECK(cudaEventRecord(end, stream));
                CHECK(cudaEventSynchronize(end));
                if (it < 0) continue;
                auto elapsed = [](cudaEvent_t a, cudaEvent_t b) {
                    float ms;
                    CHECK(cudaEventElapsedTime(&ms, a, b));
                    require(ms > 0 && std::isfinite(ms), "invalid timing");
                    return ms;
                };
                times[which].prep += elapsed(begin, middle);
                times[which].gemm += elapsed(middle, end);
                times[which].total += elapsed(begin, end);
            }
        }
        std::vector<half> ref(m*N), test(m*N);
        CHECK(cudaMemcpy(ref.data(), out16.p, m*N*sizeof(half), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(test.data(), out8.p, m*N*sizeof(half), cudaMemcpyDeviceToHost));
        const double relative = validate(m, w, x, ref, test);
        for (int p : {0,1}) {
            const auto &t = times[p];
            std::printf("M=%d K=%d N=%d %s prep_ms=%.4f gemm_ms=%.4f total_ms=%.4f\n",
                        m,K,N,p ? "MXFP8" : "FP16",t.prep/repeats,t.gemm/repeats,t.total/repeats);
        }
        std::printf("M=%d total_speedup=%.3f relative_L2=%.6f\n", m,times[0].total/times[1].total,relative);
    }
    for (auto event : {begin,middle,end}) CHECK(cudaEventDestroy(event));
}
} // namespace

int main() {
    const char *visible = std::getenv("CUDA_VISIBLE_DEVICES");
    const char *order = std::getenv("CUDA_DEVICE_ORDER");
    require(visible && !std::strcmp(visible,"3") && order && !std::strcmp(order,"PCI_BUS_ID"),
            "Requires isolated PCI-ordered CUDA3");
    self_test();
    int count = 0;
    CHECK(cudaGetDeviceCount(&count));
    require(count == 1, "expected one visible device");
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    require(prop.major == 12 && prop.minor == 0, "requires SM120");
    CHECK(cudaSetDevice(0)); // CUDA3 is remapped by visibility.
    cublasLtHandle_t lt;
    cudaStream_t stream;
    CHECK(cublasLtCreate(&lt));
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    uint32_t seed = 42;
    auto next = [&] { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
    std::vector<Block> w(N*K/256);
    std::vector<half> x(max_m*K);
    for (auto &block : w) {
        block.d = __float2half(float(1 + next()%16) / 65536);
        for (auto &q : block.qs) q = uint16_t(next());
    }
    for (size_t i = 0; i < x.size(); ++i) {
        const float range = float(1 << (next()%5));
        for (int j = 0; j < 32; ++j, ++i)
            x[i] = __float2half((int(next() & 65535)-32768) * (range/524288));
    }
    probe(lt, stream, w, x);
    CHECK(cudaStreamDestroy(stream));
    CHECK(cublasLtDestroy(lt));
}
#endif
