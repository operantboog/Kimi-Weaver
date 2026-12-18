// Standalone SM86 MXFP4 (OCP E2M1 + UE8M0, 136 B / 256 weights) Down projection
// dequant-GEMV kernel, host reference (FP32 and k31_exact_sum fixed-point),
// layer format table with strict decimal-only default-off env parser, and
// host-testable 2-slot double-buffered copy/compute overlap staging ring.
//
// Dual host + CUDA header: compiles cleanly under both g++ (host-only) and
// nvcc -arch=sm_86 (CUDA device).
#pragma once

#include "k31_exact_sum.h"

#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define K31_MXFP4_FN __host__ __device__ __forceinline__
#else
#define K31_MXFP4_FN inline
#endif

namespace k31_mxfp4_down {

// ============================================================================
// 1. Exact Kimi K31 Down Geometry & OCP MXFP4 Byte Constants
// ============================================================================

constexpr int    kDim                    = 3584;  // Down output rows
constexpr int    kInter                  = 3072;  // Down input cols (reduction dim)
constexpr int    kMoeLayers              = 92;    // MoE layers 1..92
constexpr int    kStagingSlots           = 32;    // Cold-miss / prefill staging slots per rank
constexpr int    kDefaultMxfp4StartLayer = 62;    // L62..L92 (31 late layers)
constexpr int    kMaxActiveTokens        = 8;     // tok_map stride per expert (matches strata_multi_expert_imma_kernel)

// OCP MXFP4 (E2M1 + UE8M0) block geometry:
//   32 elements/sub-block = 1 B UE8M0 shared exponent + 16 B packed E2M1 nibbles = 17 B/32
//   8 sub-blocks = 256 elements = 136 B/256
constexpr int    kSubBlockElems          = 32;
constexpr size_t kSubBlockScaleBytes     = 1;
constexpr size_t kSubBlockCodeBytes      = 16;
constexpr size_t kSubBlockBytes          = kSubBlockScaleBytes + kSubBlockCodeBytes; // 17 B
constexpr int    kSuperBlockSubBlocks    = 8;
constexpr int    kSuperBlockElems        = kSuperBlockSubBlocks * kSubBlockElems;    // 256
constexpr size_t kSuperBlockBytes        = kSuperBlockSubBlocks * kSubBlockBytes;    // 136 B

constexpr int    kDownSuperBlocksPerRow  = kInter / kSuperBlockElems;                // 12
constexpr int    kDownSubBlocksPerRow    = kInter / kSubBlockElems;                  // 96
constexpr int    kDownMatSuperBlocks     = kDim * kDownSuperBlocksPerRow;            // 43,008
constexpr int    kDownMatSubBlocks       = kDim * kDownSubBlocksPerRow;              // 344,064

constexpr size_t kIq2SuperBlockBytes     = 66;
constexpr size_t kQ4kSuperBlockBytes     = 144;

constexpr size_t kDownIq2Bytes           = static_cast<size_t>(kDownMatSuperBlocks) * kIq2SuperBlockBytes; // 2,838,528 B
constexpr size_t kDownMxfp4RowCodeBytes  = static_cast<size_t>(kDownSubBlocksPerRow) * kSubBlockCodeBytes; // 1,536 B
constexpr size_t kDownMxfp4RowScaleBytes = static_cast<size_t>(kDownSubBlocksPerRow) * kSubBlockScaleBytes;// 96 B
constexpr size_t kDownMxfp4RowBytes      = kDownMxfp4RowCodeBytes + kDownMxfp4RowScaleBytes;               // 1,632 B
constexpr size_t kDownMxfp4Bytes         = static_cast<size_t>(kDim) * kDownMxfp4RowBytes;                 // 5,849,088 B
constexpr size_t kDownQ4kBytes           = static_cast<size_t>(kDownMatSuperBlocks) * kQ4kSuperBlockBytes; // 6,193,152 B
constexpr size_t kDownMxfp4DeltaBytes    = kDownMxfp4Bytes - kDownIq2Bytes;                                // 3,010,560 B
constexpr size_t kStagingDeltaBytesPerRank = static_cast<size_t>(kStagingSlots) * kDownMxfp4DeltaBytes;    // 96,337,920 B (91.875 MiB)

constexpr size_t kGateIq2Bytes           = kDownIq2Bytes;                                                  // 2,838,528 B
constexpr size_t kUpIq2Bytes             = kDownIq2Bytes;                                                  // 2,838,528 B
constexpr size_t kExpertIq2Bytes         = kGateIq2Bytes + kUpIq2Bytes + kDownIq2Bytes;                    // 8,515,584 B
constexpr size_t kExpertMxfp4DownBytes   = kGateIq2Bytes + kUpIq2Bytes + kDownMxfp4Bytes;                  // 11,526,144 B

static_assert(kSubBlockBytes == 17, "OCP MXFP4 sub-block must be 17 B / 32 weights");
static_assert(kSuperBlockBytes == 136, "OCP MXFP4 super-block must be 136 B / 256 weights");
static_assert(kDownMatSuperBlocks == 43008, "Kimi Down matrix must have 43,008 blocks of 256");
static_assert(kDownIq2Bytes == 2838528ULL, "Kimi IQ2_XXS Down must be 2,838,528 B");
static_assert(kDownMxfp4RowBytes == 1632ULL && (kDownMxfp4RowBytes % 16ULL) == 0ULL,
              "MXFP4 Down row must be 1,632 B and 16-byte aligned");
static_assert(kDownMxfp4Bytes == 5849088ULL && (kDownMxfp4Bytes % 16ULL) == 0ULL,
              "Kimi MXFP4 Down must be 5,849,088 B and 16-byte aligned");
static_assert(kDownMxfp4Bytes == static_cast<size_t>(kDownMatSuperBlocks) * kSuperBlockBytes,
              "Row-split MXFP4 Down must match 43,008 * 136 B with zero padding");
static_assert(kDownMxfp4Bytes < kDownQ4kBytes && (kDownQ4kBytes - kDownMxfp4Bytes) == 344064ULL,
              "MXFP4 136 B/256 strictly dominates Q4_K 144 B/256 by 344,064 B/mat");
static_assert(kDownMxfp4DeltaBytes == 3010560ULL, "Per-matrix MXFP4 vs IQ2_XXS delta must be 3,010,560 B");
static_assert(kStagingDeltaBytesPerRank == 96337920ULL,
              "32-slot incremental MXFP4 Down staging tax must be 96,337,920 B (91.875 MiB)");

// ============================================================================
// 2. Canonical OCP MXFP4 Wire Blocks & 16B-Aligned Row-Split Kernel Layout
// ============================================================================

// Canonical OCP MXFP4 32-element block (17 B: 1 B UE8M0 + 16 B packed E2M1 nibbles).
// Byte j holds element 2*j in low nibble [3:0] and element 2*j + 1 in high nibble [7:4].
struct Mxfp4SubBlock32 {
    uint8_t e8m0;
    uint8_t qs[kSubBlockCodeBytes];
};
static_assert(sizeof(Mxfp4SubBlock32) == 17, "Mxfp4SubBlock32 must be 17 bytes");

// Canonical 256-element super-block (8 * 17 = 136 B).
struct Mxfp4SuperBlock256 {
    Mxfp4SubBlock32 sub[kSuperBlockSubBlocks];
};
static_assert(sizeof(Mxfp4SuperBlock256) == 136, "Mxfp4SuperBlock256 must be 136 bytes");

// 16B-aligned row-split Down layout (exact 1,632 B/row = 12 * 136 B, zero padding).
// Every 32-element sub-block's 16 B of nibbles is 16B-aligned for coalesced
// uint32_t/uint4 GPU loads and uint4 DMA gather.
struct alignas(16) Mxfp4DownRow {
    uint8_t qs[kDownMxfp4RowCodeBytes];    // [96][16] = 1,536 B
    uint8_t e8m0[kDownMxfp4RowScaleBytes]; // [96]     = 96 B
};
static_assert(sizeof(Mxfp4DownRow) == kDownMxfp4RowBytes, "Mxfp4DownRow must be 1,632 bytes");
static_assert(offsetof(Mxfp4DownRow, qs) == 0, "qs must start at offset 0");
static_assert(offsetof(Mxfp4DownRow, e8m0) == kDownMxfp4RowCodeBytes, "e8m0 must start at offset 1536");

// Lossless bijection between canonical 12 * Mxfp4SuperBlock256 and 16B-aligned Mxfp4DownRow.
inline void pack_row_from_superblocks(const Mxfp4SuperBlock256* superblocks, Mxfp4DownRow* dst_row) {
    for (int xb = 0; xb < kDownSuperBlocksPerRow; ++xb) {
        for (int s = 0; s < kSuperBlockSubBlocks; ++s) {
            const int sb = xb * kSuperBlockSubBlocks + s;
            dst_row->e8m0[sb] = superblocks[xb].sub[s].e8m0;
            std::memcpy(dst_row->qs + static_cast<size_t>(sb) * kSubBlockCodeBytes,
                        superblocks[xb].sub[s].qs, kSubBlockCodeBytes);
        }
    }
}

inline void unpack_row_to_superblocks(const Mxfp4DownRow* src_row, Mxfp4SuperBlock256* superblocks) {
    for (int xb = 0; xb < kDownSuperBlocksPerRow; ++xb) {
        for (int s = 0; s < kSuperBlockSubBlocks; ++s) {
            const int sb = xb * kSuperBlockSubBlocks + s;
            superblocks[xb].sub[s].e8m0 = src_row->e8m0[sb];
            std::memcpy(superblocks[xb].sub[s].qs,
                        src_row->qs + static_cast<size_t>(sb) * kSubBlockCodeBytes,
                        kSubBlockCodeBytes);
        }
    }
}

inline void pack_matrix_from_superblocks(const Mxfp4SuperBlock256* superblocks,
                                         Mxfp4DownRow* dst_rows,
                                         int rows = kDim) {
    for (int r = 0; r < rows; ++r) {
        pack_row_from_superblocks(superblocks + static_cast<size_t>(r) * kDownSuperBlocksPerRow,
                                  dst_rows + r);
    }
}

inline void unpack_matrix_to_superblocks(const Mxfp4DownRow* src_rows,
                                         Mxfp4SuperBlock256* superblocks,
                                         int rows = kDim) {
    for (int r = 0; r < rows; ++r) {
        unpack_row_to_superblocks(src_rows + r,
                                  superblocks + static_cast<size_t>(r) * kDownSuperBlocksPerRow);
    }
}

// General row byte layout for arbitrary cols (multiple of 32) used in compact unit tests.
K31_MXFP4_FN size_t row_code_bytes(int cols) {
    return static_cast<size_t>(cols / 2);
}

K31_MXFP4_FN size_t row_scale_bytes(int cols) {
    return static_cast<size_t>(cols / kSubBlockElems);
}

K31_MXFP4_FN size_t row_total_bytes(int cols) {
    return row_code_bytes(cols) + row_scale_bytes(cols);
}

// ============================================================================
// 3. Exact OCP MXFP4 E2M1 + UE8M0 Decoders (Bit-Identical Host & Device)
// ============================================================================

K31_MXFP4_FN float u32_bits_to_f32(uint32_t bits) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

K31_MXFP4_FN uint32_t f32_to_u32_bits(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
#endif
}

// OCP MXFP4 E2M1 nibble decode:
//   nibble[3]   = sign (0 -> +, 1 -> -)
//   nibble[2:0] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
// Pure register-only ALU bit mapping (zero shared/local/constant LUT traffic,
// zero register spills on SM86, exact IEEE-754 signed zero for nibble 0x8).
K31_MXFP4_FN float e2m1_to_f32(uint8_t nibble) {
    const uint32_t n = static_cast<uint32_t>(nibble) & 0xFu;
    const uint32_t u = n & 7u;
    const uint32_t mag_bits = (u == 0u) ? 0u
                            : ((u == 1u) ? 0x3F000000u
                                         : (0x3F000000u + (u << 22)));
    const uint32_t sign_bit = (n & 8u) << 28;
    return u32_bits_to_f32(sign_bit | mag_bits);
}

K31_MXFP4_FN bool is_ue8m0_nan(uint8_t e8m0) {
    return e8m0 == 0xFFu;
}

K31_MXFP4_FN bool is_ue8m0_subnormal(uint8_t e8m0) {
    return e8m0 == 0x00u;
}

// OCP MX v1.0 UE8M0 scale decode (matches ergo-llama/ggml/src/ggml-cpu/ergo-down-col.cpp):
//   e8m0 == 0x00 -> 2^-127 (0x00400000, exact IEEE-754 subnormal)
//   1 <= e <= 254 -> 2^(e - 127) (e << 23, exact IEEE-754 normal power of two)
//   e8m0 == 0xFF -> quiet NaN (0x7FC00000, guarded so 0xFF never becomes +Inf)
K31_MXFP4_FN float ue8m0_to_f32(uint8_t e8m0) {
    uint32_t bits = static_cast<uint32_t>(e8m0) << 23;
    if (e8m0 == 0u || e8m0 == 255u) {
        bits |= 0x00400000u;
    }
    return u32_bits_to_f32(bits);
}

K31_MXFP4_FN float dequant_mxfp4_elem(uint8_t nibble, uint8_t e8m0) {
    return e2m1_to_f32(nibble) * ue8m0_to_f32(e8m0);
}

// ============================================================================
// 4. Host Reference Implementations (FP32 & k31_exact_sum Fixed-Point)
// ============================================================================

// Single-expert row-split MXFP4 Down matrix-vector product for W active tokens.
// `mat` points to `rows` consecutive rows, each laid out as [qs(cols/2) | e8m0(cols/32)].
// `x` has shape [W, cols] (row-major by token), `out` has shape [W, rows].
inline void mxfp4_down_matvec_f32(const uint8_t* mat,
                                  int rows,
                                  int cols,
                                  const float* x,
                                  int W,
                                  float* out,
                                  bool accumulate = false) {
    const size_t r_qs = row_code_bytes(cols);
    const size_t r_bytes = row_total_bytes(cols);
    const int n_sb = cols / kSubBlockElems;

    for (int t = 0; t < W; ++t) {
        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(cols);
        float* yt = out + static_cast<size_t>(t) * static_cast<size_t>(rows);
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row_ptr = mat + static_cast<size_t>(r) * r_bytes;
            const uint8_t* qs = row_ptr;
            const uint8_t* scales = row_ptr + r_qs;
            float acc = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                const float scale = ue8m0_to_f32(scales[sb]);
                const uint8_t* sq = qs + static_cast<size_t>(sb) * kSubBlockCodeBytes;
                const float* sx = xt + static_cast<size_t>(sb) * kSubBlockElems;
                float sub_dot = 0.0f;
                for (int b = 0; b < static_cast<int>(kSubBlockCodeBytes); ++b) {
                    const uint8_t packed = sq[b];
                    const float w0 = e2m1_to_f32(packed & 0x0Fu);
                    const float w1 = e2m1_to_f32((packed >> 4) & 0x0Fu);
                    sub_dot += w0 * sx[2 * b + 0] + w1 * sx[2 * b + 1];
                }
                acc += sub_dot * scale;
            }
            if (accumulate) {
                yt[r] += acc;
            } else {
                yt[r] = acc;
            }
        }
    }
}

// Multi-expert host FP32 reference matching the CUDA dispatch interface.
// Supports W in {1, 3, 5, 7} (or any 1 <= W <= kMaxActiveTokens), optional
// variable-size `slot_byte_offsets`, optional `tok_map` ([n_exp * 8], -1 = pad),
// `per_exp_act`, and `accumulate_atomic` semantics.
inline void mxfp4_down_ref_f32(const uint8_t* arena,
                               size_t exp_stride,
                               size_t mat_offset,
                               const int* slot_ids,
                               const int* tok_map,
                               int n_exp,
                               int rows,
                               int cols,
                               const float* x,
                               bool per_exp_act,
                               int W,
                               bool accumulate_output,
                               float* out,
                               const uint64_t* slot_byte_offsets = nullptr,
                               const int* exp_stripes = nullptr) {
    const size_t r_qs = row_code_bytes(cols);
    const size_t r_bytes = row_total_bytes(cols);
    const int n_sb_full = cols / kSubBlockElems;

    for (int e = 0; e < n_exp; ++e) {
        const int slot = slot_ids[e];
        const size_t base_off = slot_byte_offsets
                                    ? static_cast<size_t>(slot_byte_offsets[slot])
                                    : static_cast<size_t>(slot) * exp_stride;
        const uint8_t* mat = arena + base_off + mat_offset;
        const float* x_exp = per_exp_act ? (x + static_cast<size_t>(e) * static_cast<size_t>(W) * cols) : x;
        int n_sb = n_sb_full;
        if (exp_stripes != nullptr) {
            const int lim_sb = exp_stripes[e] * kSuperBlockSubBlocks;
            if (lim_sb < n_sb) n_sb = (lim_sb > 0) ? lim_sb : 0;
        }

        for (int t = 0; t < W; ++t) {
            int src_t = t;
            int dst_t = t;
            if (tok_map != nullptr) {
                const int mapped = tok_map[e * kMaxActiveTokens + t];
                if (mapped < 0) continue;
                dst_t = mapped;
                if (!per_exp_act) src_t = mapped;
            }
            const float* xt = x_exp + static_cast<size_t>(src_t) * static_cast<size_t>(cols);
            for (int r = 0; r < rows; ++r) {
                const uint8_t* row_ptr = mat + static_cast<size_t>(r) * r_bytes;
                const uint8_t* qs = row_ptr;
                const uint8_t* scales = row_ptr + r_qs;
                float acc = 0.0f;
                for (int sb = 0; sb < n_sb; ++sb) {
                    const float scale = ue8m0_to_f32(scales[sb]);
                    const uint8_t* sq = qs + static_cast<size_t>(sb) * kSubBlockCodeBytes;
                    const float* sx = xt + static_cast<size_t>(sb) * kSubBlockElems;
                    float sub_dot = 0.0f;
                    for (int b = 0; b < static_cast<int>(kSubBlockCodeBytes); ++b) {
                        const uint8_t packed = sq[b];
                        const float w0 = e2m1_to_f32(packed & 0x0Fu);
                        const float w1 = e2m1_to_f32((packed >> 4) & 0x0Fu);
                        sub_dot += w0 * sx[2 * b + 0] + w1 * sx[2 * b + 1];
                    }
                    acc += sub_dot * scale;
                }
                if (accumulate_output) {
                    out[static_cast<size_t>(dst_t) * static_cast<size_t>(rows) + static_cast<size_t>(r)] += acc;
                } else {
                    out[(static_cast<size_t>(e) * static_cast<size_t>(W) + static_cast<size_t>(t)) *
                            static_cast<size_t>(rows) +
                        static_cast<size_t>(r)] = acc;
                }
            }
        }
    }
}

// Multi-expert host fixed-point exact-sum reference using k31_exact_sum.h.
// `out_fix` must have `k31_exact_sum::kHeaderCells + total_out_tokens * rows` cells,
// zero-initialized by the caller. Cell 0 counts clamped / non-finite terms; cells
// [1 .. total_out_tokens * rows] hold associative 64-bit fixed-point sums.
inline void mxfp4_down_ref_exact_sum(const uint8_t* arena,
                                     size_t exp_stride,
                                     size_t mat_offset,
                                     const int* slot_ids,
                                     const int* tok_map,
                                     int n_exp,
                                     int rows,
                                     int cols,
                                     const float* x,
                                     bool per_exp_act,
                                     int W,
                                     long long* out_fix,
                                     const uint64_t* slot_byte_offsets = nullptr,
                                     const int* exp_stripes = nullptr) {
    const size_t r_qs = row_code_bytes(cols);
    const size_t r_bytes = row_total_bytes(cols);
    const int n_sb_full = cols / kSubBlockElems;

    for (int e = 0; e < n_exp; ++e) {
        const int slot = slot_ids[e];
        const size_t base_off = slot_byte_offsets
                                    ? static_cast<size_t>(slot_byte_offsets[slot])
                                    : static_cast<size_t>(slot) * exp_stride;
        const uint8_t* mat = arena + base_off + mat_offset;
        const float* x_exp = per_exp_act ? (x + static_cast<size_t>(e) * static_cast<size_t>(W) * cols) : x;
        int n_sb = n_sb_full;
        if (exp_stripes != nullptr) {
            const int lim_sb = exp_stripes[e] * kSuperBlockSubBlocks;
            if (lim_sb < n_sb) n_sb = (lim_sb > 0) ? lim_sb : 0;
        }

        for (int t = 0; t < W; ++t) {
            int src_t = t;
            int dst_t = t;
            if (tok_map != nullptr) {
                const int mapped = tok_map[e * kMaxActiveTokens + t];
                if (mapped < 0) continue;
                dst_t = mapped;
                if (!per_exp_act) src_t = mapped;
            }
            const float* xt = x_exp + static_cast<size_t>(src_t) * static_cast<size_t>(cols);
            for (int r = 0; r < rows; ++r) {
                const uint8_t* row_ptr = mat + static_cast<size_t>(r) * r_bytes;
                const uint8_t* qs = row_ptr;
                const uint8_t* scales = row_ptr + r_qs;
                float acc = 0.0f;
                for (int sb = 0; sb < n_sb; ++sb) {
                    const float scale = ue8m0_to_f32(scales[sb]);
                    const uint8_t* sq = qs + static_cast<size_t>(sb) * kSubBlockCodeBytes;
                    const float* sx = xt + static_cast<size_t>(sb) * kSubBlockElems;
                    float sub_dot = 0.0f;
                    for (int b = 0; b < static_cast<int>(kSubBlockCodeBytes); ++b) {
                        const uint8_t packed = sq[b];
                        const float w0 = e2m1_to_f32(packed & 0x0Fu);
                        const float w1 = e2m1_to_f32((packed >> 4) & 0x0Fu);
                        sub_dot += w0 * sx[2 * b + 0] + w1 * sx[2 * b + 1];
                    }
                    acc += sub_dot * scale;
                }
                const k31_exact_sum::Term term = k31_exact_sum::to_fixed(acc);
                const size_t cell = static_cast<size_t>(dst_t) * static_cast<size_t>(rows) + static_cast<size_t>(r);
                out_fix[k31_exact_sum::kHeaderCells + cell] += term.fixed;
                if (term.clamped) out_fix[0] += 1;
            }
        }
    }
}

// ============================================================================
// 5. SM86 CUDA Kernel: k31_mxfp4_down_gemv_kernel<int W, bool ExactSum>
// ============================================================================

#if defined(__CUDACC__)

// 4 warps (128 threads) per CTA -> 4 output rows per CTA, grid = dim3((rows + 3) / 4, n_exp).
// Each tile covers 256 input columns (8 MX sub-blocks of 32 elements):
//   - Activations for all W active tokens are cooperatively staged into shared memory
//     with coalesced uint4/float4 (128-bit) loads, padded to 3 float4s per 8-element
//     lane chunk for zero bank conflicts on LDS.128.
//   - Each warp loads 32 * uint32_t = 128 B (1 coalesced cache line) of packed E2M1
//     nibbles + 8 UE8M0 scales, decodes each weight ONCE across all W tokens, accumulates
//     sub-block dot products before applying UE8M0 scale, and reduces across the warp
//     via __shfl_down_sync.
//   - Compile-time W in {1, 3, 5, 7} keeps acc[W] strictly in registers:
//     0 B stack, 0 B spill stores, 0 B spill loads, <= 64 registers on SM86.
template <int W, bool ExactSum>
__global__ void k31_mxfp4_down_gemv_kernel(const uint8_t* __restrict__ arena,
                                           size_t exp_stride,
                                           size_t mat_offset,
                                           const int* __restrict__ slot_ids,
                                           const int* __restrict__ tok_map,
                                           int n_exp,
                                           int rows,
                                           int cols,
                                           const float* __restrict__ x,
                                           bool per_exp_act,
                                           int n_tok,
                                           bool accumulate_atomic,
                                           float* __restrict__ out,
                                           const int* __restrict__ exp_stripes = nullptr,
                                           const uint64_t* __restrict__ slot_byte_offsets = nullptr,
                                           unsigned long long* __restrict__ out_fix = nullptr) {
    static_assert(W == 1 || W == 3 || W == 5 || W == 7,
                  "k31_mxfp4_down_gemv_kernel supports W in {1, 3, 5, 7}");

    // 32 lane-chunks * 3 float4s (2 active + 1 pad) = 96 float4s per token -> zero LDS.128 bank conflicts.
    __shared__ float4 s_x4[W][96];
    __shared__ int    s_src_tok[W];

    const int exp_idx = static_cast<int>(blockIdx.y);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int row     = static_cast<int>(blockIdx.x) * 4 + warp_id;

    if (exp_idx >= n_exp) return;

    if (static_cast<int>(threadIdx.x) < W) {
        const int t = static_cast<int>(threadIdx.x);
        int st = -1;
        if (t < n_tok) {
            if (tok_map != nullptr) {
                const int mapped = __ldg(tok_map + exp_idx * kMaxActiveTokens + t);
                st = per_exp_act ? ((mapped >= 0) ? t : -1) : mapped;
            } else {
                st = t;
            }
        }
        s_src_tok[t] = st;
    }

    const int slot = __ldg(slot_ids + exp_idx);
    const size_t exp_off = (slot_byte_offsets != nullptr)
                               ? static_cast<size_t>(__ldg(slot_byte_offsets + slot))
                               : static_cast<size_t>(slot) * exp_stride;
    const uint8_t* mat_base = arena + exp_off + mat_offset;

    const size_t r_qs    = static_cast<size_t>(cols >> 1);
    const size_t r_bytes = r_qs + static_cast<size_t>(cols >> 5);
    const bool row_valid = (row < rows);
    const uint8_t* row_ptr   = row_valid ? (mat_base + static_cast<size_t>(row) * r_bytes) : mat_base;
    const uint32_t* row_qs32 = reinterpret_cast<const uint32_t*>(row_ptr);
    const uint8_t* row_e8m0  = row_ptr + r_qs;

    const int n_tiles     = cols >> 8; // 256 elements per tile (12 tiles for K=3072)
    const int n_tiles_lim = (exp_stripes != nullptr) ? min(n_tiles, __ldg(exp_stripes + exp_idx)) : n_tiles;

    const float* x_exp = per_exp_act
                             ? (x + static_cast<size_t>(exp_idx) * static_cast<size_t>(n_tok) * static_cast<size_t>(cols))
                             : x;

    __syncthreads();

    float acc[W];
#pragma unroll
    for (int t = 0; t < W; ++t) {
        acc[t] = 0.0f;
    }

    const int sb_in_tile = lane >> 2; // 0..7 (4 lanes per 32-element sub-block)

    for (int tile = 0; tile < n_tiles_lim; ++tile) {
        // Stage W * 64 float4s (256 floats/token) using coalesced 128-bit loads across 128 threads.
        const int tile_f4_off = tile * 64;
        if (threadIdx.x < 64u) {
            const int f4_idx = static_cast<int>(threadIdx.x);
            const int smem_idx = (f4_idx >> 1) * 3 + (f4_idx & 1);
#pragma unroll
            for (int t = 0; t < W; ++t) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int st = s_src_tok[t];
                if (st >= 0) {
                    const float4* x_row4 = reinterpret_cast<const float4*>(
                        x_exp + static_cast<size_t>(st) * static_cast<size_t>(cols));
                    v = __ldg(x_row4 + tile_f4_off + f4_idx);
                }
                s_x4[t][smem_idx] = v;
            }
        }
        __syncthreads();

        if (row_valid) {
            const uint32_t packed = __ldg(row_qs32 + tile * 32 + lane);
            const float scale = ue8m0_to_f32(__ldg(row_e8m0 + tile * 8 + sb_in_tile));

            // Decode all 8 E2M1 weights once per lane and reuse across all W tokens.
            const float w0 = e2m1_to_f32(static_cast<uint8_t>(packed & 0xFu));
            const float w1 = e2m1_to_f32(static_cast<uint8_t>((packed >> 4) & 0xFu));
            const float w2 = e2m1_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFu));
            const float w3 = e2m1_to_f32(static_cast<uint8_t>((packed >> 12) & 0xFu));
            const float w4 = e2m1_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFu));
            const float w5 = e2m1_to_f32(static_cast<uint8_t>((packed >> 20) & 0xFu));
            const float w6 = e2m1_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFu));
            const float w7 = e2m1_to_f32(static_cast<uint8_t>((packed >> 28) & 0xFu));

            const int smem_base = lane * 3;
#pragma unroll
            for (int t = 0; t < W; ++t) {
                const float4 x0 = s_x4[t][smem_base + 0];
                const float4 x1 = s_x4[t][smem_base + 1];
                float dot = w0 * x0.x;
                dot = fmaf(w1, x0.y, dot);
                dot = fmaf(w2, x0.z, dot);
                dot = fmaf(w3, x0.w, dot);
                dot = fmaf(w4, x1.x, dot);
                dot = fmaf(w5, x1.y, dot);
                dot = fmaf(w6, x1.z, dot);
                dot = fmaf(w7, x1.w, dot);
                acc[t] = fmaf(dot, scale, acc[t]);
            }
        }
        __syncthreads();
    }

    if (!row_valid) return;

    // Warp-level tree reduction via __shfl_down_sync.
#pragma unroll
    for (int t = 0; t < W; ++t) {
        float sum = acc[t];
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 16);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 8);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);

        if (lane == 0 && t < n_tok) {
            const int dt = (tok_map != nullptr) ? __ldg(tok_map + exp_idx * kMaxActiveTokens + t) : t;
            if (dt >= 0) {
                if (accumulate_atomic) {
                    const size_t cell = static_cast<size_t>(dt) * static_cast<size_t>(rows) + static_cast<size_t>(row);
                    if constexpr (ExactSum) {
                        k31_exact_sum::add_term(out_fix, cell, sum);
                    } else {
                        atomicAdd(out + cell, sum);
                    }
                } else {
                    const size_t cell =
                        (static_cast<size_t>(exp_idx) * static_cast<size_t>(n_tok) + static_cast<size_t>(t)) *
                            static_cast<size_t>(rows) +
                        static_cast<size_t>(row);
                    if constexpr (ExactSum) {
                        k31_exact_sum::add_term(out_fix, cell, sum);
                    } else {
                        out[cell] = sum;
                    }
                }
            }
        }
    }
}

#endif // defined(__CUDACC__)

// ============================================================================
// 6. LayerDownFormatTable, Strict Decimal-Only Env Parser & Decoupled Slot Map
// ============================================================================

enum class DownFormat : uint8_t {
    kIq2Xxs = 0,
    kMxfp4  = 1,
};

inline size_t down_bytes_for_format(DownFormat fmt) {
    return (fmt == DownFormat::kMxfp4) ? kDownMxfp4Bytes : kDownIq2Bytes;
}

inline size_t expert_bytes_for_format(DownFormat fmt) {
    return (fmt == DownFormat::kMxfp4) ? kExpertMxfp4DownBytes : kExpertIq2Bytes;
}

struct MixedDownEnvConfig {
    bool        enabled     = false; // Default OFF
    bool        valid       = true;
    int         start_layer = kMoeLayers + 1; // 93 => all layers IQ2_XXS when disabled
    const char* error_var   = nullptr;
    const char* error_msg   = nullptr;
};

// Strict canonical unsigned decimal parser:
//   - Accepts ONLY non-empty ASCII digits '0'..'9'.
//   - Rejects leading zeros (except single "0"), signs (+/-), whitespace, hex/octal, overflow.
inline bool parse_strict_decimal_int(const char* s, int min_val, int max_val, int* out_val) {
    if (s == nullptr || *s == '\0') return false;
    if (s[0] == '0' && s[1] != '\0') return false;
    int64_t acc = 0;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        acc = acc * 10 + static_cast<int64_t>(*p - '0');
        if (acc > static_cast<int64_t>(max_val)) return false;
    }
    if (acc < static_cast<int64_t>(min_val) || acc > static_cast<int64_t>(max_val)) return false;
    *out_val = static_cast<int>(acc);
    return true;
}

// Thread-safe dependency-injected environment parser.
// Env vars:
//   - K31_STRATA_MIXED_DOWN_FORMAT      = unset | "off" | "mxfp4" (default OFF)
//   - K31_STRATA_MIXED_DOWN_START_LAYER = decimal in [1, 92] (default 62 when mxfp4;
//                                         REJECTED fail-closed if set while format is OFF!)
template <typename EnvLookup>
inline MixedDownEnvConfig parse_mixed_down_env_with(EnvLookup&& lookup) {
    MixedDownEnvConfig cfg{};
    const char* fmt_val   = lookup("K31_STRATA_MIXED_DOWN_FORMAT");
    const char* start_val = lookup("K31_STRATA_MIXED_DOWN_START_LAYER");

    if (fmt_val == nullptr || std::strcmp(fmt_val, "off") == 0) {
        if (start_val != nullptr) {
            cfg.enabled   = false;
            cfg.valid     = false;
            cfg.error_var = "K31_STRATA_MIXED_DOWN_START_LAYER";
            cfg.error_msg = "auxiliary start layer flag rejected while K31_STRATA_MIXED_DOWN_FORMAT is off";
            return cfg;
        }
        cfg.enabled     = false;
        cfg.valid       = true;
        cfg.start_layer = kMoeLayers + 1;
        return cfg;
    }

    if (std::strcmp(fmt_val, "mxfp4") != 0) {
        cfg.enabled   = false;
        cfg.valid     = false;
        cfg.error_var = "K31_STRATA_MIXED_DOWN_FORMAT";
        cfg.error_msg = "expected 'off' or 'mxfp4'";
        return cfg;
    }

    int start_layer = kDefaultMxfp4StartLayer;
    if (start_val != nullptr) {
        if (!parse_strict_decimal_int(start_val, 1, kMoeLayers, &start_layer)) {
            cfg.enabled   = false;
            cfg.valid     = false;
            cfg.error_var = "K31_STRATA_MIXED_DOWN_START_LAYER";
            cfg.error_msg = "expected strict decimal integer in [1, 92]";
            return cfg;
        }
    }

    cfg.enabled     = true;
    cfg.valid       = true;
    cfg.start_layer = start_layer;
    return cfg;
}

inline MixedDownEnvConfig parse_mixed_down_env() {
    return parse_mixed_down_env_with([](const char* name) noexcept -> const char* {
        return std::getenv(name);
    });
}

// Per-layer Down format table for all 92 Kimi MoE layers (1-indexed: il in [1, 92]).
struct LayerDownFormatTable {
    std::array<DownFormat, kMoeLayers> formats{};
    bool enabled = false;
    int  start_layer = kMoeLayers + 1;

    static LayerDownFormatTable make_all_iq2() {
        LayerDownFormatTable t;
        t.formats.fill(DownFormat::kIq2Xxs);
        t.enabled = false;
        t.start_layer = kMoeLayers + 1;
        return t;
    }

    static bool from_config(const MixedDownEnvConfig& cfg, LayerDownFormatTable* out) {
        if (!out) return false;
        *out = make_all_iq2();
        if (!cfg.valid) return false;
        if (!cfg.enabled) return true;
        if (cfg.start_layer < 1 || cfg.start_layer > kMoeLayers) return false;
        out->enabled = true;
        out->start_layer = cfg.start_layer;
        for (int il = cfg.start_layer; il <= kMoeLayers; ++il) {
            out->formats[static_cast<size_t>(il - 1)] = DownFormat::kMxfp4;
        }
        return true;
    }

    bool valid_layer(int il) const {
        return il >= 1 && il <= kMoeLayers;
    }

    DownFormat format_for_layer(int il) const {
        if (!valid_layer(il)) return DownFormat::kIq2Xxs;
        return formats[static_cast<size_t>(il - 1)];
    }

    size_t down_bytes_for_layer(int il) const {
        if (!valid_layer(il)) return 0;
        return down_bytes_for_format(format_for_layer(il));
    }

    size_t expert_bytes_for_layer(int il) const {
        if (!valid_layer(il)) return 0;
        return expert_bytes_for_format(format_for_layer(il));
    }

    int mxfp4_layer_count() const {
        int n = 0;
        for (DownFormat f : formats) {
            if (f == DownFormat::kMxfp4) ++n;
        }
        return n;
    }

    int iq2_layer_count() const {
        return kMoeLayers - mxfp4_layer_count();
    }

    size_t max_down_bytes() const {
        return (mxfp4_layer_count() > 0) ? kDownMxfp4Bytes : kDownIq2Bytes;
    }

    size_t staging_delta_bytes_per_rank(int staging_slots = kStagingSlots) const {
        if (staging_slots <= 0 || mxfp4_layer_count() == 0) return 0;
        return static_cast<size_t>(staging_slots) * kDownMxfp4DeltaBytes;
    }

    size_t staging_total_down_bytes_per_rank(int staging_slots = kStagingSlots) const {
        if (staging_slots <= 0) return 0;
        return static_cast<size_t>(staging_slots) * max_down_bytes();
    }

    uint64_t total_model_down_delta_bytes(int experts_per_layer = 616) const {
        return static_cast<uint64_t>(mxfp4_layer_count()) *
               static_cast<uint64_t>(experts_per_layer) *
               static_cast<uint64_t>(kDownMxfp4DeltaBytes);
    }
};

// Decoupled logical membership mask vs physical variable-size slot descriptor.
// Guarantees zero routing drift: logical residency (`is_resident`, `logical_membership_digest`)
// is invariant to Down format choice, while physical byte offsets adapt cleanly to
// variable-size IQ2_XXS (2,838,528 B) vs MXFP4 (5,849,088 B) records.
struct DepthSkewedSlotDescriptor {
    struct LogicalEntry {
        int layer_id  = 0; // 1..92
        int expert_id = 0;
    };

    std::vector<LogicalEntry> logical_entries;
    std::vector<DownFormat>   slot_formats;
    std::vector<uint64_t>     slot_byte_offsets;
    std::vector<size_t>       slot_bytes;
    size_t                    hot_down_bytes     = 0;
    size_t                    staging_down_bytes = 0;
    size_t                    arena_down_bytes   = 0;

    static DepthSkewedSlotDescriptor build(const std::vector<LogicalEntry>& entries,
                                           const LayerDownFormatTable& table,
                                           int staging_slots = kStagingSlots,
                                           size_t alignment = 16) {
        DepthSkewedSlotDescriptor d;
        d.logical_entries = entries;
        const size_t n_hot = entries.size();
        const size_t n_stage = (staging_slots > 0) ? static_cast<size_t>(staging_slots) : 0;
        const size_t total_slots = n_hot + n_stage;

        d.slot_formats.resize(total_slots, DownFormat::kIq2Xxs);
        d.slot_byte_offsets.resize(total_slots, 0);
        d.slot_bytes.resize(total_slots, 0);

        auto align_up = [alignment](size_t v) -> size_t {
            if (alignment <= 1) return v;
            return ((v + alignment - 1) / alignment) * alignment;
        };

        size_t cursor = 0;
        for (size_t s = 0; s < n_hot; ++s) {
            const DownFormat fmt = table.format_for_layer(entries[s].layer_id);
            const size_t sz = down_bytes_for_format(fmt);
            cursor = align_up(cursor);
            d.slot_formats[s] = fmt;
            d.slot_byte_offsets[s] = static_cast<uint64_t>(cursor);
            d.slot_bytes[s] = sz;
            cursor += sz;
        }
        d.hot_down_bytes = cursor;

        const DownFormat stage_fmt =
            (table.mxfp4_layer_count() > 0) ? DownFormat::kMxfp4 : DownFormat::kIq2Xxs;
        const size_t stage_sz = down_bytes_for_format(stage_fmt);
        for (size_t k = 0; k < n_stage; ++k) {
            const size_t s = n_hot + k;
            cursor = align_up(cursor);
            d.slot_formats[s] = stage_fmt;
            d.slot_byte_offsets[s] = static_cast<uint64_t>(cursor);
            d.slot_bytes[s] = stage_sz;
            cursor += stage_sz;
        }
        d.arena_down_bytes = cursor;
        d.staging_down_bytes = d.arena_down_bytes - d.hot_down_bytes;
        return d;
    }

    int find_logical_slot(int layer_id, int expert_id) const {
        for (size_t s = 0; s < logical_entries.size(); ++s) {
            if (logical_entries[s].layer_id == layer_id &&
                logical_entries[s].expert_id == expert_id) {
                return static_cast<int>(s);
            }
        }
        return -1;
    }

    bool is_resident(int layer_id, int expert_id) const {
        return find_logical_slot(layer_id, expert_id) >= 0;
    }

    // FNV-1a digest of logical membership ONLY (independent of format / physical offsets).
    uint64_t logical_membership_digest() const {
        uint64_t h = UINT64_C(14695981039346656037);
        for (const auto& e : logical_entries) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(e.layer_id));
            h *= UINT64_C(1099511628211);
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(e.expert_id));
            h *= UINT64_C(1099511628211);
        }
        return h;
    }
};

// ============================================================================
// 7. Host-Testable 2-Slot Double-Buffered Ping-Pong Overlap Ring (TSan-Safe)
// ============================================================================

// Models the 2-slot copy/compute pipeline:
//   slot 0: copy 0 -> compute 0 ---> copy 2 -> compute 2
//   slot 1:           copy 1 -> compute 1 ---> copy 3 -> compute 3
//
// Invariants enforced under lock + condition variables:
//   1. Strict slot state machine: Free -> Copying -> Ready -> Computing -> Free.
//   2. Monotonic group IDs (0, 1, 2, ...), ping-pong mapped to slot = group_id & 1.
//   3. A copy of group g cannot overwrite slot (g & 1) until compute of group (g - 2)
//      has completed and released the slot.
//   4. Compute of group g cannot read slot (g & 1) until copy of group g has committed.
//   5. Payload bytes must fit inside `slot_capacity_bytes` (fail-closed rejection).
class OverlapStageRing {
public:
    enum class SlotState : uint8_t {
        kFree      = 0,
        kCopying   = 1,
        kReady     = 2,
        kComputing = 3,
    };

    struct SlotMeta {
        SlotState  state         = SlotState::kFree;
        int        group_id      = -1;
        int        layer_id      = 0;
        DownFormat format        = DownFormat::kIq2Xxs;
        size_t     payload_bytes = 0;
    };

    struct Stats {
        uint64_t copy_started      = 0;
        uint64_t copy_committed    = 0;
        uint64_t compute_started   = 0;
        uint64_t compute_completed = 0;
        uint64_t overlap_events    = 0;
        uint64_t hazard_violations = 0;
    };

    explicit OverlapStageRing(size_t slot_capacity_bytes)
        : slot_capacity_(slot_capacity_bytes) {
        buffers_[0].assign(slot_capacity_, 0);
        buffers_[1].assign(slot_capacity_, 0);
    }

    size_t slot_capacity_bytes() const noexcept { return slot_capacity_; }

    // Exclusive buffer pointer while caller owns the slot in kCopying (write)
    // or kComputing (read). Disjoint backing vectors guarantee zero aliasing.
    uint8_t* slot_buffer(int slot) { return buffers_[static_cast<size_t>(slot & 1)].data(); }
    const uint8_t* slot_buffer(int slot) const { return buffers_[static_cast<size_t>(slot & 1)].data(); }

    // Blocking producer acquire for `group_id`. Returns slot index (0 or 1), or -1 on error/abort.
    int acquire_for_copy(int group_id, int layer_id, DownFormat fmt, size_t payload_bytes) {
        std::unique_lock<std::mutex> lk(mu_);
        if (aborted_ || group_id != next_copy_group_ || payload_bytes > slot_capacity_ ||
            layer_id < 1 || layer_id > kMoeLayers) {
            ++stats_.hazard_violations;
            return -1;
        }
        const int slot = group_id & 1;
        cv_.wait(lk, [&]() { return aborted_ || slots_[slot].state == SlotState::kFree; });
        if (aborted_) return -1;

        slots_[slot].state         = SlotState::kCopying;
        slots_[slot].group_id      = group_id;
        slots_[slot].layer_id      = layer_id;
        slots_[slot].format        = fmt;
        slots_[slot].payload_bytes = payload_bytes;
        ++next_copy_group_;
        ++stats_.copy_started;
        if (slots_[slot ^ 1].state == SlotState::kComputing) {
            ++stats_.overlap_events;
        }
        return slot;
    }

    // Non-blocking producer acquire (useful for deterministic state-machine hazard tests).
    int try_acquire_for_copy(int group_id, int layer_id, DownFormat fmt, size_t payload_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (aborted_ || group_id != next_copy_group_ || payload_bytes > slot_capacity_ ||
            layer_id < 1 || layer_id > kMoeLayers) {
            ++stats_.hazard_violations;
            return -1;
        }
        const int slot = group_id & 1;
        if (slots_[slot].state != SlotState::kFree) {
            return -1;
        }
        slots_[slot].state         = SlotState::kCopying;
        slots_[slot].group_id      = group_id;
        slots_[slot].layer_id      = layer_id;
        slots_[slot].format        = fmt;
        slots_[slot].payload_bytes = payload_bytes;
        ++next_copy_group_;
        ++stats_.copy_started;
        if (slots_[slot ^ 1].state == SlotState::kComputing) {
            ++stats_.overlap_events;
        }
        return slot;
    }

    bool commit_copy(int slot, int group_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if ((slot != 0 && slot != 1) ||
            slots_[slot].state != SlotState::kCopying ||
            slots_[slot].group_id != group_id) {
            ++stats_.hazard_violations;
            return false;
        }
        slots_[slot].state = SlotState::kReady;
        ++stats_.copy_committed;
        cv_.notify_all();
        return true;
    }

    // Blocking consumer acquire for `group_id`. Returns slot index (0 or 1), or -1 on error/abort.
    int acquire_for_compute(int group_id, SlotMeta* out_meta = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        if (aborted_ || group_id != next_compute_group_) {
            ++stats_.hazard_violations;
            return -1;
        }
        const int slot = group_id & 1;
        cv_.wait(lk, [&]() {
            return aborted_ ||
                   (slots_[slot].state == SlotState::kReady && slots_[slot].group_id == group_id);
        });
        if (aborted_) return -1;

        slots_[slot].state = SlotState::kComputing;
        ++next_compute_group_;
        ++stats_.compute_started;
        if (slots_[slot ^ 1].state == SlotState::kCopying) {
            ++stats_.overlap_events;
        }
        if (out_meta != nullptr) {
            *out_meta = slots_[slot];
        }
        return slot;
    }

    // Non-blocking consumer acquire.
    int try_acquire_for_compute(int group_id, SlotMeta* out_meta = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (aborted_ || group_id != next_compute_group_) {
            ++stats_.hazard_violations;
            return -1;
        }
        const int slot = group_id & 1;
        if (slots_[slot].state != SlotState::kReady || slots_[slot].group_id != group_id) {
            return -1;
        }
        slots_[slot].state = SlotState::kComputing;
        ++next_compute_group_;
        ++stats_.compute_started;
        if (slots_[slot ^ 1].state == SlotState::kCopying) {
            ++stats_.overlap_events;
        }
        if (out_meta != nullptr) {
            *out_meta = slots_[slot];
        }
        return slot;
    }

    bool release_after_compute(int slot, int group_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if ((slot != 0 && slot != 1) ||
            slots_[slot].state != SlotState::kComputing ||
            slots_[slot].group_id != group_id) {
            ++stats_.hazard_violations;
            return false;
        }
        slots_[slot].state         = SlotState::kFree;
        slots_[slot].group_id      = -1;
        slots_[slot].payload_bytes = 0;
        ++stats_.compute_completed;
        cv_.notify_all();
        return true;
    }

    void abort() {
        std::lock_guard<std::mutex> lk(mu_);
        aborted_ = true;
        cv_.notify_all();
    }

    bool reset() {
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_[0].state != SlotState::kFree || slots_[1].state != SlotState::kFree) {
            return false;
        }
        aborted_ = false;
        next_copy_group_ = 0;
        next_compute_group_ = 0;
        stats_ = Stats{};
        return true;
    }

    Stats snapshot_stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    SlotState slot_state(int slot) const {
        std::lock_guard<std::mutex> lk(mu_);
        return slots_[static_cast<size_t>(slot & 1)].state;
    }

private:
    size_t                              slot_capacity_ = 0;
    std::array<std::vector<uint8_t>, 2> buffers_{};
    mutable std::mutex                  mu_;
    std::condition_variable             cv_;
    std::array<SlotMeta, 2>             slots_{};
    int                                 next_copy_group_ = 0;
    int                                 next_compute_group_ = 0;
    bool                                aborted_ = false;
    Stats                               stats_{};
};

} // namespace k31_mxfp4_down
