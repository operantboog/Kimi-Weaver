// Build this file twice with review/kimi-draft-rope-131k-probe/check.py.
// Only the fast object gets -use_fast_math. No CUDA headers in the host test.
#include <cmath>
constexpr int first = 65536, last = 131072, pairs = 32;
constexpr int count = (last - first + 1) * pairs;
struct alignas(8) Phase { float c, s; };
static_assert(sizeof(Phase) == 8 && count == 2097184);

#ifndef HOST_TEST
#include <cuda_runtime.h>
#ifdef FAST_OBJECT
#define KERNEL phase_fast
#define LAUNCH launch_fast
#else
#define KERNEL phase_strict
#define LAUNCH launch_strict
#endif
extern "C" __global__ void KERNEL(const float *theta, Phase *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float x = theta[i];
        out[i] = {cosf(x), sinf(x)};
    }
}

void LAUNCH(const float *theta, Phase *out) {
    KERNEL<<<(count + 255) / 256, 256>>>(theta, out);
}
#endif

#ifndef FAST_OBJECT
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

static std::vector<float> angles() {
    std::vector<float> theta(count);
    const float scale = powf(10000.f, -2.f / (2 * pairs));
    for (int j = 0; j < pairs; ++j) {
        const float freq = powf(scale, float(j));
        for (int pos = first; pos <= last; ++pos)
            theta[(pos - first) * pairs + j] = pos * freq;
    }
    return theta;
}

struct Peak {
    double value = -1;
    int index = 0;
    void add(double v, int i) {
        if (v > value) { value = v; index = i; }
    }
    void print(const char *name) const {
        std::printf(" %s=%.12g pos=%d pair=%d", name, value, first + index / pairs, index % pairs);
    }
};

struct Errors {
    Peak absolute, relative;
    void add(float fast, float ref, int i) {
        require(std::isfinite(fast) && std::isfinite(ref), "nonfinite phase");
        const double diff = std::abs(double(fast) - ref);
        absolute.add(diff, i);
        relative.add(ref == 0 ? (fast == 0 ? 0.0 : INFINITY) : diff / std::abs(double(ref)), i);
    }
    void print(const char *range, const char *op) const {
        std::printf("%s %s", range, op);
        absolute.print("max_abs");
        relative.print("max_rel");
        std::puts("");
    }
};

struct Scan {
    Errors cosine, sine, end_cosine, end_sine;
    void add(Phase fast, Phase ref, int i) {
        cosine.add(fast.c, ref.c, i);
        sine.add(fast.s, ref.s, i);
        if (i >= count - pairs) {
            end_cosine.add(fast.c, ref.c, i);
            end_sine.add(fast.s, ref.s, i);
        }
    }
};

static double median(std::vector<double> v) {
    require(!v.empty(), "empty sample");
    std::sort(v.begin(), v.end());
    return (v[(v.size()-1)/2] + v[v.size()/2]) * 0.5;
}

struct Times {
    std::vector<double> fast, strict, delta;
    void add(double a, double b) {
        require(a > 0 && b > 0 && std::isfinite(a) && std::isfinite(b), "bad CUDA timing");
        fast.push_back(a);
        strict.push_back(b);
        delta.push_back(b - a);
    }
};

#ifdef HOST_TEST
int main() {
    auto theta = angles();
    Scan scan;
    for (int i = 0; i < count; ++i) {
        const float x = theta[i];
        require(x > 0 && std::isfinite(x), "invalid angle");
        if (i % pairs == 0) require(x == first + i / pairs, "position");
        else require(x < theta[i-1], "frequency order");
        const Phase ref = {cosf(x), sinf(x)};
        // Exercise both reductions, with distinct interior and endpoint extrema.
        Phase test = ref;
        if (i == 7) test.c += 1;
        if (i == count - 1) test.s -= 0.5f;
        scan.add(test, ref, i);
    }
    require(scan.cosine.absolute.index == 7 && scan.end_cosine.absolute.value == 0 &&
            scan.sine.absolute.index == count - 1 &&
            std::abs(scan.end_sine.absolute.value - 0.5) < 1e-7, "scan");
    Errors e;
    e.add(0.75f, 0.5f, 1);
    e.add(0.25f, 0.0625f, 2);
    e.add(0, 0, 3);
    require(e.absolute.index == 1 && e.relative.index == 2 && e.relative.value == 3, "relative");
    e.add(1, 0, 4);
    require(std::isinf(e.relative.value), "zero reference");
    bool rejected = false;
    try { e.add(NAN, 1, 5); } catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "NaN accepted");
    Times t;
    t.add(1, 7); t.add(9, 10); t.add(10, 5); t.add(30, 31);
    require(median(t.delta) == 1 && median(t.fast) == 9.5 && median(t.strict) == 8.5, "paired median");
    std::printf("host OK positions=%d angles=%d synthetic errors only\n", last-first+1, count);
}
#else
void launch_fast(const float *, Phase *);
#define CUDA(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); std::exit(1); } } while (0)

int main(int argc, char **argv) {
    if (argc != 2 || std::string(argv[1]) != "--run") {
        std::fprintf(stderr, "Lead only: pass --run under a single-card lease\n");
        return 2;
    }
    int devices = 0;
    CUDA(cudaGetDeviceCount(&devices));
    require(devices == 1, "expose exactly one leased device");
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    require((prop.major == 8 && prop.minor == 6) || (prop.major == 12 && prop.minor == 0),
            "requires SM86 or SM120");
    auto theta = angles();
    std::vector<Phase> fast(count), strict(count);
    float *x;
    Phase *a, *b;
    constexpr size_t bytes = count * sizeof(Phase);
    CUDA(cudaMalloc(&x, count * sizeof(float)));
    CUDA(cudaMalloc(&a, bytes));
    CUDA(cudaMalloc(&b, bytes));
    CUDA(cudaMemcpy(x, theta.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA(cudaMemset(a, 0xff, bytes));
    CUDA(cudaMemset(b, 0xff, bytes));
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    constexpr int batch = 32, rounds = 32;
    auto time_us = [&](auto launch, Phase *out) {
        CUDA(cudaEventRecord(start));
        for (int j = 0; j < batch; ++j) launch(x, out);
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, stop));
        return 1000.0 * ms / batch;
    };
    Times times;
    for (int r = -2; r < rounds; ++r) {
        double fa, st;
        if (r % 2 == 0) {
            fa = time_us(launch_fast, a);
            st = time_us(launch_strict, b);
        } else {
            st = time_us(launch_strict, b);
            fa = time_us(launch_fast, a);
        }
        if (r >= 0) times.add(fa, st);
    }
    CUDA(cudaMemcpy(fast.data(), a, bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(strict.data(), b, bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaEventDestroy(start));
    CUDA(cudaFree(b));
    CUDA(cudaFree(a));
    CUDA(cudaFree(x));
    Scan scan;
    for (int i = 0; i < count; ++i) {
        scan.add(fast[i], strict[i], i);
        // Catch a wrong reference object or indexing before reporting a comparison.
        require(std::abs(strict[i].c - std::cos(double(theta[i]))) < 1e-6 &&
                std::abs(strict[i].s - std::sin(double(theta[i]))) < 1e-6, "strict control mismatch");
    }
    std::printf("sm_%d%d positions=%d..%d pairs=%d angles=%d\n", prop.major, prop.minor, first, last, pairs, count);
    scan.cosine.print("sweep", "cos");
    scan.sine.print("sweep", "sin");
    scan.end_cosine.print("endpoint", "cos");
    scan.end_sine.print("endpoint", "sin");
    std::printf("rounds=%d batch=%d median_us fast=%.6f strict=%.6f paired_strict_minus_fast=%.6f\n",
                rounds, batch, median(times.fast), median(times.strict), median(times.delta));
}
#endif
#endif
