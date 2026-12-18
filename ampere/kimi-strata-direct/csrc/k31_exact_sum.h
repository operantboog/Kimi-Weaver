// Order-independent accumulation of expert outputs.
//
// The decode and prefill kernels add every routed expert's output row into one
// buffer per GPU rank with a float atomicAdd, from the hot and the cold stream
// at once, and the host then adds the ranks in rank order. Float addition is
// not associative, so the low bits of a layer's output depend on which rank
// held which expert and on which stream finished first.
//
// This header replaces the running float sum by a 64-bit fixed-point sum with a
// fixed binary point. Integer addition is associative and commutative, so the
// total is the same for every partition, slot order and stream timing. The
// only rounding is the last conversion back to float, done once on the host.
//
// The same inline functions compile for the host and for CUDA, so the host
// fixture in tests/exact-sum-fixture.cpp exercises the code the kernel runs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define K31_XS_FN __host__ __device__ inline
#else
#define K31_XS_FN inline
#endif

namespace k31_exact_sum {

// One unit of the accumulator is 2^-36. A float term of magnitude 2^-12 or more
// has no bits below that, so it converts without rounding.
constexpr int kFracBits = 36;
constexpr float kScale = 68719476736.0f;      // 2^36
constexpr float kInvScale = 1.0f / 68719476736.0f;
// A scaled term is kept inside +-2^58, which is +-2^22 (4,194,304) as a float.
// Sixteen such terms cannot overflow 64 bits.
constexpr float kTermLimit = 288230376151711744.0f; // 2^58
constexpr long long kTermLimitFixed = 1LL << 58;
constexpr int kMaxTermsWithoutOverflow = 16;

// Cell 0 of a rank buffer counts terms that were clamped or were not finite.
// The sums start at cell 1.
constexpr size_t kHeaderCells = 1;

struct Term {
    long long fixed;
    bool clamped; // outside the range, or NaN (stored as 0)
};

// Round to nearest, ties to even, without the rounding mode or an intrinsic, so
// the host and the device cannot disagree.
K31_XS_FN Term to_fixed(float value) {
    Term term{0, false};
    const float scaled = value * kScale; // exact: a power of two, or it overflows to infinity
    if (!(scaled == scaled)) {           // NaN
        term.clamped = true;
        return term;
    }
    if (scaled >= kTermLimit) {
        term.fixed = kTermLimitFixed;
        term.clamped = true;
        return term;
    }
    if (scaled <= -kTermLimit) {
        term.fixed = -kTermLimitFixed;
        term.clamped = true;
        return term;
    }
    long long whole = (long long)scaled;             // truncates toward zero, in range
    const float rest = scaled - (float)whole;        // exact; zero once |scaled| >= 2^24
    if (rest > 0.5f || (rest == 0.5f && (whole & 1))) whole += 1;
    else if (rest < -0.5f || (rest == -0.5f && (whole & 1))) whole -= 1;
    term.fixed = whole;
    return term;
}

// The single rounding step. The cast rounds to nearest even in the default
// rounding mode; the multiplication by a power of two is exact.
inline float to_float(long long sum) {
    return (float)sum * kInvScale;
}

// Host reduction of one rank buffer (or any partial sum) into the total.
inline void add_cells(long long* total, const long long* part, size_t count) {
    for (size_t i = 0; i < count; ++i) total[i] += part[i];
}

// Folds a float partial sum (the CPU teams' result) into the total. Returns the
// number of clamped terms.
inline size_t add_floats(long long* total, const float* part, size_t count) {
    size_t clamped = 0;
    for (size_t i = 0; i < count; ++i) {
        const Term term = to_fixed(part[i]);
        total[i] += term.fixed;
        clamped += term.clamped;
    }
    return clamped;
}

inline void finish(float* out, const long long* total, size_t count) {
    for (size_t i = 0; i < count; ++i) out[i] = to_float(total[i]);
}

// A digest of the bits of a float array, for comparing the output of two runs
// without storing it. It reads the bits, so +0 and -0 differ and two arrays
// that compare equal as floats but not as bits get different digests. Not a
// cryptographic hash.
inline uint64_t bits_digest(const float* values, size_t count) {
    uint64_t digest = UINT64_C(0x9e3779b97f4a7c15) ^ (uint64_t)count;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, values + i, sizeof bits);
        digest = (digest ^ bits) * UINT64_C(0xff51afd7ed558ccd);
        digest ^= digest >> 29;
    }
    return digest;
}

#if defined(__CUDACC__)
// Device side of the sum. `cells` is the rank buffer including its header.
__device__ inline void add_term(unsigned long long* cells, size_t index, float value) {
    const Term term = to_fixed(value);
    atomicAdd(cells + kHeaderCells + index, (unsigned long long)term.fixed);
    if (term.clamped) atomicAdd(cells, 1ULL);
}
#endif

} // namespace k31_exact_sum
