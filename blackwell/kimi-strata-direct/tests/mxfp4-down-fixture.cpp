// Host unit, parity, env-parser, byte-accounting, and multi-thread TSan stress
// fixture for kimi-strata-direct/csrc/k31_mxfp4_down.cuh.
// CPU-only (no GPU required, no model weights, no private paths).

#include "k31_mxfp4_down.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

namespace {

using namespace k31_mxfp4_down;

std::atomic<int> g_checks{0};
std::atomic<int> g_failed{0};

void check(bool cond, const char* msg) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        g_failed.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += UINT64_C(0x9E3779B97F4A7C15));
        z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
        return z ^ (z >> 31);
    }
    uint8_t next_u8() { return static_cast<uint8_t>(next() & 0xFFu); }
    float next_sym_f32() {
        // Uniform in [-1.5, 1.5] with clean binary fractions.
        const int32_t q = static_cast<int32_t>(next() % 3073u) - 1536;
        return static_cast<float>(q) * (1.0f / 1024.0f);
    }
};

// Independent scalar OCP MXFP4 reference (does not call header decoders).
double indep_e2m1(uint8_t nibble) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = kMag[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

double indep_ue8m0(uint8_t e) {
    if (e == 255u) return std::numeric_limits<double>::quiet_NaN();
    return std::ldexp(1.0, static_cast<int>(e) - 127);
}

// Independent scalar matvec over canonical Mxfp4SuperBlock256 layout.
std::vector<double> indep_superblock_matvec_f64(const Mxfp4SuperBlock256* sbs,
                                                int rows,
                                                int cols,
                                                const float* x,
                                                int W) {
    const int n_xb = cols / 256;
    std::vector<double> out(static_cast<size_t>(W) * static_cast<size_t>(rows), 0.0);
    for (int t = 0; t < W; ++t) {
        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(cols);
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int xb = 0; xb < n_xb; ++xb) {
                const Mxfp4SuperBlock256& blk = sbs[static_cast<size_t>(r) * n_xb + xb];
                for (int s = 0; s < 8; ++s) {
                    const double scale = indep_ue8m0(blk.sub[s].e8m0);
                    double sub_dot = 0.0;
                    const int col0 = xb * 256 + s * 32;
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t byte = blk.sub[s].qs[b];
                        sub_dot += indep_e2m1(byte & 0x0Fu) * static_cast<double>(xt[col0 + 2 * b + 0]);
                        sub_dot += indep_e2m1((byte >> 4) & 0x0Fu) * static_cast<double>(xt[col0 + 2 * b + 1]);
                    }
                    acc += sub_dot * scale;
                }
            }
            out[static_cast<size_t>(t) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = acc;
        }
    }
    return out;
}

// Host mirror of the CUDA warp/lane reduction order (4 lanes/sub-block, 32-lane tree sum).
void warp_order_mirror_f32(const uint8_t* mat,
                           int rows,
                           int cols,
                           const float* x,
                           int W,
                           float* out) {
    const size_t r_qs = row_code_bytes(cols);
    const size_t r_bytes = row_total_bytes(cols);
    const int n_tiles = cols / 256;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row_ptr = mat + static_cast<size_t>(r) * r_bytes;
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(row_ptr);
        const uint8_t* e8m0 = row_ptr + r_qs;
        for (int t = 0; t < W; ++t) {
            const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(cols);
            float lane_acc[32]{};
            for (int lane = 0; lane < 32; ++lane) {
                float acc = 0.0f;
                const int sb_in_tile = lane >> 2;
                for (int tile = 0; tile < n_tiles; ++tile) {
                    const uint32_t packed = qs32[tile * 32 + lane];
                    const float scale = ue8m0_to_f32(e8m0[tile * 8 + sb_in_tile]);
                    const int col0 = tile * 256 + lane * 8;
                    float dot = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        const float w = e2m1_to_f32(static_cast<uint8_t>((packed >> (4 * k)) & 0xFu));
                        dot = std::fmaf(w, xt[col0 + k], dot);
                    }
                    acc = std::fmaf(dot, scale, acc);
                }
                lane_acc[lane] = acc;
            }
            for (int offset = 16; offset >= 1; offset >>= 1) {
                for (int l = 0; l < offset; ++l) {
                    lane_acc[l] += lane_acc[l + offset];
                }
            }
            out[static_cast<size_t>(t) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = lane_acc[0];
        }
    }
}

void test_e2m1_and_ue8m0_exhaustive() {
    static constexpr float kExpectedE2M1[16] = {
        +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (int n = 0; n < 16; ++n) {
        const float got = e2m1_to_f32(static_cast<uint8_t>(n));
        check(f32_to_u32_bits(got) == f32_to_u32_bits(kExpectedE2M1[n]),
              "e2m1_to_f32 bit-exact match for all 16 nibbles");
        check(static_cast<double>(got) == indep_e2m1(static_cast<uint8_t>(n)),
              "e2m1_to_f32 matches independent scalar table");
    }

    // Check all 256 UE8M0 exponents.
    for (int e = 0; e < 256; ++e) {
        const uint8_t eb = static_cast<uint8_t>(e);
        const float got = ue8m0_to_f32(eb);
        if (e == 255) {
            check(is_ue8m0_nan(eb), "e8m0=255 flagged as NaN");
            check(!is_ue8m0_subnormal(eb), "e8m0=255 not subnormal");
            check(std::isnan(got) && !std::isinf(got), "e8m0=255 produces quiet NaN, never +Inf");
            check(f32_to_u32_bits(got) == 0x7FC00000u, "e8m0=255 canonical quiet NaN bits");
        } else if (e == 0) {
            check(is_ue8m0_subnormal(eb) && !is_ue8m0_nan(eb), "e8m0=0 flagged as subnormal");
            check(f32_to_u32_bits(got) == 0x00400000u, "e8m0=0 exact 2^-127 subnormal bits");
            check(got == std::ldexp(1.0f, -127), "e8m0=0 equals ldexp(1, -127)");
        } else {
            check(!is_ue8m0_nan(eb) && !is_ue8m0_subnormal(eb), "1<=e<=254 normal");
            check(f32_to_u32_bits(got) == (static_cast<uint32_t>(e) << 23),
                  "1<=e<=254 exact IEEE-754 power-of-two bits");
            check(got == std::ldexp(1.0f, e - 127), "1<=e<=254 equals ldexp(1, e-127)");
        }
    }

    // Cross-product: all 16 nibbles x edge UE8M0 {0, 1, 127, 254, 255}.
    static constexpr uint8_t kEdgeExps[5] = {0u, 1u, 127u, 254u, 255u};
    for (uint8_t e : kEdgeExps) {
        for (uint8_t n = 0; n < 16u; ++n) {
            const float v = dequant_mxfp4_elem(n, e);
            if (e == 255u) {
                check(std::isnan(v), "e8m0=255 poisons every E2M1 nibble (including +/-0) to NaN");
            } else if (e == 254u) {
                const uint8_t mag = n & 7u;
                if (mag == 0u) {
                    check(v == 0.0f && !std::isnan(v), "e8m0=254 * +/-0 == 0");
                } else if (mag <= 3u) {
                    // 0.5, 1.0, 1.5 * 2^127 are finite FP32 values.
                    check(std::isfinite(v) && static_cast<double>(v) == indep_e2m1(n) * indep_ue8m0(e),
                          "e8m0=254 finite magnitudes match exact double product");
                } else {
                    // >= 2.0 * 2^127 = 2^128 overflows FP32 to +/-Inf in direct element dequant.
                    check(std::isinf(v) && (std::signbit(v) == ((n & 8u) != 0)),
                          "e8m0=254 >= 2.0 overflows element dequant with exact sign");
                }
            } else {
                const double ref = indep_e2m1(n) * indep_ue8m0(e);
                check(std::isfinite(v) && v == static_cast<float>(ref),
                      "edge UE8M0 {0, 1, 127} x E2M1 matches exact double reference");
            }
        }
    }

    // Verify dot-before-scale prevents premature overflow at e8m0=254 when |x| is small.
    {
        std::vector<uint8_t> mat(row_total_bytes(32), 0);
        std::memset(mat.data(), 0x77, 16); // all 32 weights = +6.0
        mat[16] = 254u;                    // scale = 2^127
        std::vector<float> x(32, std::ldexp(1.0f, -10)); // 32 * 6 * 2^-10 = 0.1875 -> * 2^127 finite!
        float out = 0.0f;
        mxfp4_down_matvec_f32(mat.data(), 1, 32, x.data(), 1, &out, false);
        const float expected = 0.1875f * std::ldexp(1.0f, 127);
        check(std::isfinite(out) && out == expected,
              "dot-before-scale stays exact and finite at e8m0=254 with small activations");
    }
}

void test_geometry_and_bijection() {
    check(kSubBlockBytes == 17u, "17 B/32 sub-block");
    check(kSuperBlockBytes == 136u, "136 B/256 super-block");
    check(kDownMatSuperBlocks == 43008, "43,008 super-blocks per Kimi Down matrix");
    check(kDownIq2Bytes == 2838528u, "2,838,528 B IQ2_XXS Down");
    check(kDownMxfp4RowBytes == 1632u, "1,632 B MXFP4 Down row");
    check(kDownMxfp4Bytes == 5849088u, "5,849,088 B MXFP4 Down");
    check(kDownQ4kBytes == 6193152u, "6,193,152 B Q4_K Down");
    check(kDownMxfp4DeltaBytes == 3010560u, "3,010,560 B/mat MXFP4 vs IQ2_XXS delta");
    check(kStagingDeltaBytesPerRank == 96337920u, "96,337,920 B (91.875 MiB) 32-slot staging tax/rank");
    const double delta_mib = static_cast<double>(kStagingDeltaBytesPerRank) / (1024.0 * 1024.0);
    check(std::fabs(delta_mib - 91.875) < 1e-12, "exact 91.875 MiB/rank (~+91.9 MiB/rank)");

    // Full Kimi row-width (K=3072 -> 12 super-blocks = 96 sub-blocks) pack/unpack round-trip.
    SplitMix64 rng(UINT64_C(0x51A1E5001360256));
    constexpr int kTestRows = 8;
    std::vector<Mxfp4SuperBlock256> orig(static_cast<size_t>(kTestRows) * kDownSuperBlocksPerRow);
    for (auto& sb : orig) {
        for (int s = 0; s < 8; ++s) {
            sb.sub[s].e8m0 = static_cast<uint8_t>(118 + (rng.next() % 19)); // 2^-9 .. 2^+9
            for (int b = 0; b < 16; ++b) sb.sub[s].qs[b] = rng.next_u8();
        }
    }

    std::vector<Mxfp4DownRow> packed(kTestRows);
    std::vector<Mxfp4SuperBlock256> roundtrip(orig.size());
    pack_matrix_from_superblocks(orig.data(), packed.data(), kTestRows);
    unpack_matrix_to_superblocks(packed.data(), roundtrip.data(), kTestRows);
    check(std::memcmp(orig.data(), roundtrip.data(), orig.size() * sizeof(Mxfp4SuperBlock256)) == 0,
          "full K=3072 pack/unpack bijection is bit-exact");

    // Exact 0-ULP indexing check on dyadic inputs (no rounding possible): verifies zero lane/nibble bugs.
    {
        std::vector<Mxfp4SuperBlock256> exact_sbs(kDownSuperBlocksPerRow);
        for (int xb = 0; xb < kDownSuperBlocksPerRow; ++xb) {
            for (int s = 0; s < 8; ++s) {
                exact_sbs[xb].sub[s].e8m0 = static_cast<uint8_t>(125 + ((xb + s) % 5)); // 2^-2 .. 2^+2
                for (int b = 0; b < 16; ++b) {
                    const uint8_t lo = static_cast<uint8_t>((xb + s + 2 * b) & 15);
                    const uint8_t hi = static_cast<uint8_t>((xb + s + 2 * b + 1) & 15);
                    exact_sbs[xb].sub[s].qs[b] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
        Mxfp4DownRow exact_row{};
        pack_row_from_superblocks(exact_sbs.data(), &exact_row);
        std::vector<float> exact_x(kInter, 0.0f);
        for (int k = 0; k < kInter; ++k) {
            // Exact binary values in {-1, -0.5, +0.5, +1}, sparse so exact integer sums fit in 24-bit mantissa.
            exact_x[k] = ((k % 17) == 0) ? (((k / 17) & 1) ? -0.5f : 1.0f) : 0.0f;
        }
        float out_ref = 0.0f, out_warp = 0.0f;
        mxfp4_down_matvec_f32(reinterpret_cast<const uint8_t*>(&exact_row), 1, kInter, exact_x.data(), 1, &out_ref, false);
        warp_order_mirror_f32(reinterpret_cast<const uint8_t*>(&exact_row), 1, kInter, exact_x.data(), 1, &out_warp);
        const auto exact_indep = indep_superblock_matvec_f64(exact_sbs.data(), 1, kInter, exact_x.data(), 1);
        check(static_cast<double>(out_ref) == exact_indep[0],
              "exact dyadic K=3072 host ref has 0.0 error vs independent OCP reader");
        check(static_cast<double>(out_warp) == exact_indep[0],
              "exact dyadic K=3072 CUDA warp-order mirror has 0.0 error vs independent OCP reader");
    }

    // Verify K=3072 matvec parity across W in {1, 3, 5, 7} vs independent super-block reader and warp mirror.
    for (int W : {1, 3, 5, 7}) {
        std::vector<float> x(static_cast<size_t>(W) * kInter);
        for (float& v : x) v = rng.next_sym_f32();
        std::vector<float> got_ref(static_cast<size_t>(W) * kTestRows, 0.0f);
        std::vector<float> got_warp(static_cast<size_t>(W) * kTestRows, 0.0f);
        mxfp4_down_matvec_f32(reinterpret_cast<const uint8_t*>(packed.data()),
                              kTestRows, kInter, x.data(), W, got_ref.data(), false);
        warp_order_mirror_f32(reinterpret_cast<const uint8_t*>(packed.data()),
                              kTestRows, kInter, x.data(), W, got_warp.data());
        const auto indep = indep_superblock_matvec_f64(orig.data(), kTestRows, kInter, x.data(), W);
        double sse_ref = 0.0, sse_warp = 0.0, ref_energy = 0.0;
        double max_rel_ref = 0.0, max_rel_warp = 0.0;
        for (size_t i = 0; i < indep.size(); ++i) {
            const double dr = static_cast<double>(got_ref[i]) - indep[i];
            const double dw = static_cast<double>(got_warp[i]) - indep[i];
            sse_ref += dr * dr;
            sse_warp += dw * dw;
            ref_energy += indep[i] * indep[i];
            const double denom = std::max(1.0, std::fabs(indep[i]));
            max_rel_ref = std::max(max_rel_ref, std::fabs(dr) / denom);
            max_rel_warp = std::max(max_rel_warp, std::fabs(dw) / denom);
        }
        const double rel_l2_ref = std::sqrt(sse_ref / std::max(1e-30, ref_energy));
        const double rel_l2_warp = std::sqrt(sse_warp / std::max(1e-30, ref_energy));
        check(rel_l2_ref < 1e-6 && max_rel_ref < 5e-5,
              "K=3072 host ref matches independent f64 OCP reader (rel L2 < 1e-6, max rel < 5e-5)");
        check(rel_l2_warp < 1e-6 && max_rel_warp < 5e-5,
              "K=3072 CUDA warp-order mirror matches independent f64 OCP reader (rel L2 < 1e-6, max rel < 5e-5)");
    }
}

void test_multi_expert_and_exact_sum_parity() {
    SplitMix64 rng(UINT64_C(0xE8AC750112345678));
    constexpr int kRows = 16;
    constexpr int kCols = 512; // 2 super-blocks (16 sub-blocks)
    constexpr int kExperts = 6;
    const size_t r_bytes = row_total_bytes(kCols);
    const size_t mat_bytes = static_cast<size_t>(kRows) * r_bytes;

    // Build an arena with variable-size slot byte offsets (non-uniform gaps to verify offset table).
    std::vector<uint64_t> slot_offsets(kExperts);
    size_t cursor = 64; // non-zero base offset
    for (int e = 0; e < kExperts; ++e) {
        slot_offsets[e] = static_cast<uint64_t>(cursor);
        cursor += mat_bytes + static_cast<size_t>((e + 1) * 32); // extra gap per slot
    }
    std::vector<uint8_t> arena(cursor, 0xA5);

    std::vector<std::vector<Mxfp4SuperBlock256>> orig_sbs(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        const int n_xb = kCols / 256;
        orig_sbs[e].resize(static_cast<size_t>(kRows) * n_xb);
        uint8_t* dst = arena.data() + slot_offsets[e];
        for (int r = 0; r < kRows; ++r) {
            uint8_t* row_qs = dst + static_cast<size_t>(r) * r_bytes;
            uint8_t* row_sc = row_qs + row_code_bytes(kCols);
            for (int xb = 0; xb < n_xb; ++xb) {
                auto& sb = orig_sbs[e][static_cast<size_t>(r) * n_xb + xb];
                for (int s = 0; s < 8; ++s) {
                    const uint8_t exp_b = static_cast<uint8_t>(122 + (rng.next() % 11)); // 2^-5..2^+5
                    sb.sub[s].e8m0 = exp_b;
                    row_sc[xb * 8 + s] = exp_b;
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t q = rng.next_u8();
                        sb.sub[s].qs[b] = q;
                        row_qs[(xb * 8 + s) * 16 + b] = q;
                    }
                }
            }
        }
    }

    for (int W : {1, 3, 5, 7}) {
        std::vector<float> x(static_cast<size_t>(W) * kCols);
        for (float& v : x) v = rng.next_sym_f32();

        std::vector<int> slots = {0, 1, 2, 3, 4, 5};
        std::vector<float> out_f32(static_cast<size_t>(W) * kRows, 0.0f);
        mxfp4_down_ref_f32(arena.data(), 0, 0, slots.data(), nullptr,
                           kExperts, kRows, kCols, x.data(), false, W, true,
                           out_f32.data(), slot_offsets.data());

        // Independent sum over experts.
        std::vector<double> indep_sum(static_cast<size_t>(W) * kRows, 0.0);
        for (int e = 0; e < kExperts; ++e) {
            const auto part = indep_superblock_matvec_f64(orig_sbs[e].data(), kRows, kCols, x.data(), W);
            for (size_t i = 0; i < part.size(); ++i) indep_sum[i] += part[i];
        }
        double sse = 0.0, energy = 0.0, max_rel = 0.0;
        for (size_t i = 0; i < indep_sum.size(); ++i) {
            const double diff = static_cast<double>(out_f32[i]) - indep_sum[i];
            sse += diff * diff;
            energy += indep_sum[i] * indep_sum[i];
            const double denom = std::max(1.0, std::fabs(indep_sum[i]));
            max_rel = std::max(max_rel, std::fabs(diff) / denom);
        }
        const double rel_l2 = std::sqrt(sse / std::max(1e-30, energy));
        check(rel_l2 < 1e-6 && max_rel < 5e-5,
              "multi-expert f32 ref matches independent sum across W in {1,3,5,7}");

        // Exact-sum permutation invariance across 6 distinct expert orderings.
        const size_t fix_cells = k31_exact_sum::kHeaderCells + static_cast<size_t>(W) * kRows;
        uint64_t baseline_digest = 0;
        std::vector<float> baseline_out(static_cast<size_t>(W) * kRows, 0.0f);
        const std::array<std::array<int, kExperts>, 6> perms{{
            {0, 1, 2, 3, 4, 5},
            {5, 4, 3, 2, 1, 0},
            {2, 0, 5, 1, 4, 3},
            {3, 5, 0, 4, 2, 1},
            {1, 3, 5, 0, 2, 4},
            {4, 2, 1, 5, 3, 0},
        }};
        for (size_t p = 0; p < perms.size(); ++p) {
            std::vector<long long> fix(fix_cells, 0);
            mxfp4_down_ref_exact_sum(arena.data(), 0, 0, perms[p].data(), nullptr,
                                     kExperts, kRows, kCols, x.data(), false, W,
                                     fix.data(), slot_offsets.data());
            check(fix[0] == 0, "exact-sum has zero clamped/NaN terms on finite inputs");
            std::vector<float> finished(static_cast<size_t>(W) * kRows, 0.0f);
            k31_exact_sum::finish(finished.data(), fix.data() + k31_exact_sum::kHeaderCells, finished.size());
            const uint64_t digest = k31_exact_sum::bits_digest(finished.data(), finished.size());
            if (p == 0) {
                baseline_digest = digest;
                baseline_out = finished;
            } else {
                check(digest == baseline_digest, "exact-sum bits_digest is strictly permutation-invariant");
                check(std::memcmp(finished.data(), baseline_out.data(), finished.size() * sizeof(float)) == 0,
                      "exact-sum finished floats are bit-identical across permutations");
            }
        }
        // Check exact-sum vs independent f64 sum parity.
        double sse_xs = 0.0, max_rel_xs = 0.0;
        for (size_t i = 0; i < indep_sum.size(); ++i) {
            const double diff = static_cast<double>(baseline_out[i]) - indep_sum[i];
            sse_xs += diff * diff;
            const double denom = std::max(1.0, std::fabs(indep_sum[i]));
            max_rel_xs = std::max(max_rel_xs, std::fabs(diff) / denom);
        }
        const double rel_l2_xs = std::sqrt(sse_xs / std::max(1e-30, energy));
        check(rel_l2_xs < 1e-6 && max_rel_xs < 5e-5,
              "exact-sum output matches independent f64 reference (rel L2 < 1e-6, max rel < 5e-5)");
    }

    // Sparse tok_map + per_exp_act + exp_stripes check.
    {
        constexpr int W = 3;
        constexpr int kOutToks = 5;
        std::vector<float> x_per_exp(static_cast<size_t>(2) * W * kCols);
        for (float& v : x_per_exp) v = rng.next_sym_f32();
        std::array<int, 2> slots = {0, 1};
        std::array<int, 2 * kMaxActiveTokens> tok_map{};
        tok_map.fill(-1);
        tok_map[0 * kMaxActiveTokens + 0] = 4;
        tok_map[0 * kMaxActiveTokens + 1] = -1;
        tok_map[0 * kMaxActiveTokens + 2] = 1;
        tok_map[1 * kMaxActiveTokens + 0] = 1;
        tok_map[1 * kMaxActiveTokens + 1] = 2;
        tok_map[1 * kMaxActiveTokens + 2] = -1;
        std::array<int, 2> stripes = {1, 2}; // expert 0 uses 1 super-block (256 cols), expert 1 uses 2 (512 cols)

        std::vector<float> out_f32(static_cast<size_t>(kOutToks) * kRows, 0.0f);
        std::vector<long long> out_fix(k31_exact_sum::kHeaderCells + static_cast<size_t>(kOutToks) * kRows, 0);
        mxfp4_down_ref_f32(arena.data(), 0, 0, slots.data(), tok_map.data(),
                           2, kRows, kCols, x_per_exp.data(), true, W, true,
                           out_f32.data(), slot_offsets.data(), stripes.data());
        mxfp4_down_ref_exact_sum(arena.data(), 0, 0, slots.data(), tok_map.data(),
                                 2, kRows, kCols, x_per_exp.data(), true, W,
                                 out_fix.data(), slot_offsets.data(), stripes.data());
        check(out_fix[0] == 0, "sparse tok_map exact-sum zero clamps");
        // Token 0 and token 3 were untouched -> must remain exact 0.
        for (int r = 0; r < kRows; ++r) {
            check(out_f32[0 * kRows + r] == 0.0f && out_f32[3 * kRows + r] == 0.0f,
                  "untouched dst tokens stay zero");
            check(out_fix[k31_exact_sum::kHeaderCells + 0 * kRows + r] == 0 &&
                      out_fix[k31_exact_sum::kHeaderCells + 3 * kRows + r] == 0,
                  "untouched dst exact-sum cells stay zero");
        }
        std::vector<float> xs_out(static_cast<size_t>(kOutToks) * kRows, 0.0f);
        k31_exact_sum::finish(xs_out.data(), out_fix.data() + k31_exact_sum::kHeaderCells, xs_out.size());
        for (size_t i = 0; i < xs_out.size(); ++i) {
            const float denom = std::max(1.0f, std::fabs(out_f32[i]));
            check(std::fabs(xs_out[i] - out_f32[i]) / denom < 1e-6f,
                  "sparse tok_map + per_exp_act + exp_stripes f32/exact-sum parity");
        }
    }

    // NaN / 0xFF UE8M0 guard in exact-sum: inject 0xFF into row 3 of slot 0.
    {
        std::vector<uint8_t> poisoned = arena;
        uint8_t* row3_scales = poisoned.data() + slot_offsets[0] + 3 * r_bytes + row_code_bytes(kCols);
        row3_scales[0] = 0xFFu;
        std::vector<float> x(kCols, 1.0f);
        int slot0 = 0;
        std::vector<long long> fix(k31_exact_sum::kHeaderCells + kRows, 0);
        mxfp4_down_ref_exact_sum(poisoned.data(), 0, 0, &slot0, nullptr,
                                 1, kRows, kCols, x.data(), false, 1,
                                 fix.data(), slot_offsets.data());
        check(fix[0] == 1, "0xFF UE8M0 scale triggers exact-sum NaN clamp counter on poisoned row");
        check(fix[k31_exact_sum::kHeaderCells + 3] == 0, "poisoned NaN row adds 0 to fixed-point cell");
    }
}

struct EnvPair {
    const char* key;
    const char* val;
};

template <size_t N>
MixedDownEnvConfig parse_env_pairs(const std::array<EnvPair, N>& pairs) {
    return parse_mixed_down_env_with([&](const char* name) noexcept -> const char* {
        for (const auto& p : pairs) {
            if (p.key != nullptr && std::strcmp(p.key, name) == 0) return p.val;
        }
        return nullptr;
    });
}

void test_env_parser_and_layer_format_table() {
    // 1. Default OFF when completely unset.
    {
        const auto cfg = parse_mixed_down_env_with([](const char*) noexcept -> const char* { return nullptr; });
        check(!cfg.enabled && cfg.valid && cfg.error_var == nullptr, "unset env defaults OFF and valid");
        LayerDownFormatTable tbl;
        check(LayerDownFormatTable::from_config(cfg, &tbl), "table builds from default OFF config");
        check(!tbl.enabled && tbl.iq2_layer_count() == 92 && tbl.mxfp4_layer_count() == 0,
              "default OFF maps all 92 layers to IQ2_XXS");
        check(tbl.staging_delta_bytes_per_rank() == 0u, "default OFF adds 0 staging bytes");
        check(tbl.down_bytes_for_layer(0) == 0u && tbl.down_bytes_for_layer(93) == 0u,
              "out-of-range layer IDs return 0 bytes");
        for (int il = 1; il <= kMoeLayers; ++il) {
            check(tbl.format_for_layer(il) == DownFormat::kIq2Xxs &&
                      tbl.down_bytes_for_layer(il) == kDownIq2Bytes,
                  "all 92 layers IQ2_XXS when OFF");
        }
    }

    // 2. Explicit "off" without auxiliary flags is valid and disabled.
    {
        const std::array<EnvPair, 1> env{{{"K31_STRATA_MIXED_DOWN_FORMAT", "off"}}};
        const auto cfg = parse_env_pairs(env);
        check(!cfg.enabled && cfg.valid && cfg.error_var == nullptr, "explicit 'off' is valid and disabled");
    }

    // 3. Fail-closed rejection of auxiliary START_LAYER when format is unset or "off".
    for (const char* fmt : {static_cast<const char*>(nullptr), "off"}) {
        for (const char* aux : {"62", "1", "92", "", "garbage"}) {
            const std::array<EnvPair, 2> env{{
                {"K31_STRATA_MIXED_DOWN_FORMAT", fmt},
                {"K31_STRATA_MIXED_DOWN_START_LAYER", aux},
            }};
            const auto cfg = parse_env_pairs(env);
            check(!cfg.enabled && !cfg.valid && cfg.error_var != nullptr &&
                      std::strcmp(cfg.error_var, "K31_STRATA_MIXED_DOWN_START_LAYER") == 0,
                  "auxiliary start layer flag fails closed while format is OFF");
            LayerDownFormatTable tbl;
            check(!LayerDownFormatTable::from_config(cfg, &tbl), "table rejects invalid config");
        }
    }

    // 4. Fail-closed rejection of malformed FORMAT values.
    const std::array<const char*, 12> bad_formats{{
        "", " ", "OFF", "MXFP4", " off", "off ", " mxfp4", "mxfp4 ", "q4_k", "0", "1", "true"
    }};
    for (const char* bad : bad_formats) {
        const std::array<EnvPair, 1> env{{{"K31_STRATA_MIXED_DOWN_FORMAT", bad}}};
        const auto cfg = parse_env_pairs(env);
        check(!cfg.enabled && !cfg.valid && cfg.error_var != nullptr &&
                  std::strcmp(cfg.error_var, "K31_STRATA_MIXED_DOWN_FORMAT") == 0,
              "malformed K31_STRATA_MIXED_DOWN_FORMAT fails closed");
    }

    // 5. Valid "mxfp4" with default start layer = 62 (L62..L92 -> 31 MXFP4 layers, 61 IQ2 layers).
    {
        const std::array<EnvPair, 1> env{{{"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"}}};
        const auto cfg = parse_env_pairs(env);
        check(cfg.enabled && cfg.valid && cfg.start_layer == 62 && cfg.error_var == nullptr,
              "mxfp4 defaults to start_layer=62");
        LayerDownFormatTable tbl;
        check(LayerDownFormatTable::from_config(cfg, &tbl), "table builds for default L62..92 mxfp4");
        check(tbl.iq2_layer_count() == 61 && tbl.mxfp4_layer_count() == 31,
              "L62..92 splits 92 layers into 61 IQ2 + 31 MXFP4");
        for (int il = 1; il <= 61; ++il) {
            check(tbl.format_for_layer(il) == DownFormat::kIq2Xxs &&
                      tbl.down_bytes_for_layer(il) == 2838528u,
                  "L1..61 stay IQ2_XXS");
        }
        for (int il = 62; il <= 92; ++il) {
            check(tbl.format_for_layer(il) == DownFormat::kMxfp4 &&
                      tbl.down_bytes_for_layer(il) == 5849088u,
                  "L62..92 switch to MXFP4");
        }
        check(tbl.staging_delta_bytes_per_rank(32) == 96337920u,
              "32-slot staging delta is exact 96,337,920 B (+91.875 MiB/rank)");
        check(tbl.staging_total_down_bytes_per_rank(32) == 32ULL * 5849088ULL,
              "32-slot total MXFP4 Down staging is 187,170,816 B");
        check(tbl.total_model_down_delta_bytes(616) == 31ULL * 616ULL * 3010560ULL,
              "exact 31-layer model Down delta bytes across 616 experts");
    }

    // 6. Valid boundary start layers "1" and "92".
    {
        const std::array<EnvPair, 2> e1{{
            {"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"},
            {"K31_STRATA_MIXED_DOWN_START_LAYER", "1"},
        }};
        LayerDownFormatTable t1;
        const auto c1 = parse_env_pairs(e1);
        check(c1.enabled && c1.valid && c1.start_layer == 1 && LayerDownFormatTable::from_config(c1, &t1),
              "start_layer=1 accepted");
        check(t1.mxfp4_layer_count() == 92 && t1.iq2_layer_count() == 0, "start_layer=1 -> all 92 MXFP4");

        const std::array<EnvPair, 2> e92{{
            {"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"},
            {"K31_STRATA_MIXED_DOWN_START_LAYER", "92"},
        }};
        LayerDownFormatTable t92;
        const auto c92 = parse_env_pairs(e92);
        check(c92.enabled && c92.valid && c92.start_layer == 92 && LayerDownFormatTable::from_config(c92, &t92),
              "start_layer=92 accepted");
        check(t92.mxfp4_layer_count() == 1 && t92.iq2_layer_count() == 91, "start_layer=92 -> 1 MXFP4");
    }

    // 7. Reject every non-canonical / out-of-range decimal START_LAYER fail-closed.
    const std::array<const char*, 16> bad_layers{{
        "", " ", "0", "93", "100", "-1", "+62", " 62", "62 ", "062", "00", "01",
        "0x3e", "62.0", "62x", "99999999999999999999999999"
    }};
    for (const char* bad : bad_layers) {
        const std::array<EnvPair, 2> env{{
            {"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"},
            {"K31_STRATA_MIXED_DOWN_START_LAYER", bad},
        }};
        const auto cfg = parse_env_pairs(env);
        check(!cfg.enabled && !cfg.valid && cfg.error_var != nullptr &&
                  std::strcmp(cfg.error_var, "K31_STRATA_MIXED_DOWN_START_LAYER") == 0,
              "malformed or out-of-range START_LAYER fails closed");
    }

    // 8. Decoupled logical membership vs physical variable-size slot index (zero routing drift).
    {
        std::vector<DepthSkewedSlotDescriptor::LogicalEntry> hot_entries;
        for (int il = 1; il <= kMoeLayers; ++il) {
            hot_entries.push_back({il, (il * 7) % 616});
            hot_entries.push_back({il, (il * 13 + 5) % 616});
        }
        const auto tbl_off = LayerDownFormatTable::make_all_iq2();
        LayerDownFormatTable tbl_mx;
        const std::array<EnvPair, 1> env{{{"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"}}};
        check(LayerDownFormatTable::from_config(parse_env_pairs(env), &tbl_mx), "build L62..92 table");

        const auto d_off = DepthSkewedSlotDescriptor::build(hot_entries, tbl_off, kStagingSlots, 16);
        const auto d_mx  = DepthSkewedSlotDescriptor::build(hot_entries, tbl_mx, kStagingSlots, 16);

        check(d_off.logical_membership_digest() == d_mx.logical_membership_digest(),
              "logical membership digest is bit-identical across IQ2 vs MXFP4 (zero routing drift)");
        for (const auto& e : hot_entries) {
            check(d_off.find_logical_slot(e.layer_id, e.expert_id) ==
                      d_mx.find_logical_slot(e.layer_id, e.expert_id),
                  "logical slot index unchanged by Down format switch");
            check(d_off.is_resident(e.layer_id, e.expert_id) && d_mx.is_resident(e.layer_id, e.expert_id),
                  "residency mask invariant");
        }
        check(!d_mx.is_resident(1, 615), "absent expert remains non-resident");

        // Verify physical non-overlap, 16-byte alignment, and exact byte accounting.
        for (size_t s = 0; s < d_mx.slot_byte_offsets.size(); ++s) {
            check((d_mx.slot_byte_offsets[s] % 16ULL) == 0ULL, "every physical slot 16-byte aligned");
            if (s + 1 < d_mx.slot_byte_offsets.size()) {
                check(d_mx.slot_byte_offsets[s] + d_mx.slot_bytes[s] <= d_mx.slot_byte_offsets[s + 1],
                      "physical slots are strictly non-overlapping");
            }
        }
        check(d_mx.staging_down_bytes - d_off.staging_down_bytes == kStagingDeltaBytesPerRank,
              "staging arena byte delta matches exact 96,337,920 B (+91.875 MiB/rank)");
        check(d_mx.hot_down_bytes - d_off.hot_down_bytes == 31ULL * 2ULL * kDownMxfp4DeltaBytes,
              "hot arena byte delta matches exact 31 late layers * 2 hot experts * 3,010,560 B");
    }
}

void test_overlap_ring_hazards_and_tsan_stress() {
    // 1. Deterministic single-threaded state machine & hazard checks.
    {
        OverlapStageRing ring(4096);
        // Oversized payload fails closed.
        check(ring.try_acquire_for_copy(0, 62, DownFormat::kMxfp4, 4097) == -1,
              "reject payload exceeding slot capacity");
        // Out-of-range layer fails closed.
        check(ring.try_acquire_for_copy(0, 0, DownFormat::kMxfp4, 128) == -1,
              "reject layer 0");
        check(ring.try_acquire_for_copy(0, 93, DownFormat::kMxfp4, 128) == -1,
              "reject layer 93");
        // Out-of-order group fails closed.
        check(ring.try_acquire_for_copy(1, 62, DownFormat::kMxfp4, 128) == -1,
              "reject non-monotonic group_id");
        // Compute before copy fails.
        check(ring.try_acquire_for_compute(0) == -1, "reject compute before copy ready");
        check(!ring.commit_copy(0, 0), "reject commit on free slot");
        check(!ring.release_after_compute(0, 0), "reject release on free slot");

        // Clean ping-pong lifecycle with overlap.
        check(ring.reset(), "reset succeeds when both slots free");
        const int s0 = ring.try_acquire_for_copy(0, 62, DownFormat::kMxfp4, 256);
        check(s0 == 0 && ring.slot_state(0) == OverlapStageRing::SlotState::kCopying, "g=0 acquires slot 0");
        check(ring.commit_copy(s0, 0) && ring.slot_state(0) == OverlapStageRing::SlotState::kReady,
              "g=0 commits slot 0");

        const int c0 = ring.try_acquire_for_compute(0);
        check(c0 == 0 && ring.slot_state(0) == OverlapStageRing::SlotState::kComputing, "g=0 enters compute");
        // While g=0 computes in slot 0, g=1 copies into slot 1 simultaneously!
        const int s1 = ring.try_acquire_for_copy(1, 63, DownFormat::kMxfp4, 512);
        check(s1 == 1 && ring.slot_state(1) == OverlapStageRing::SlotState::kCopying,
              "g=1 overlaps copy on slot 1 while g=0 computes on slot 0");
        check(ring.snapshot_stats().overlap_events >= 1, "overlap event recorded");
        // While slot 0 is still computing, g=2 MUST NOT overwrite slot 0.
        check(ring.commit_copy(s1, 1), "g=1 commits slot 1");
        check(ring.try_acquire_for_copy(2, 64, DownFormat::kMxfp4, 256) == -1,
              "g=2 blocked while g=0 still occupies slot 0");
        // Reset must refuse while slots are busy.
        check(!ring.reset(), "reset refused while slots active");

        // Release g=0 -> now g=2 can acquire slot 0 while g=1 computes on slot 1!
        check(ring.release_after_compute(c0, 0), "g=0 releases slot 0");
        const int c1 = ring.try_acquire_for_compute(1);
        check(c1 == 1, "g=1 enters compute on slot 1");
        const int s2 = ring.try_acquire_for_copy(2, 64, DownFormat::kMxfp4, 256);
        check(s2 == 0, "g=2 reuses freed slot 0 while g=1 computes");
        check(ring.commit_copy(s2, 2), "g=2 commits slot 0");
        check(ring.release_after_compute(c1, 1), "g=1 releases slot 1");
        const int c2 = ring.try_acquire_for_compute(2);
        check(c2 == 0, "g=2 enters compute on slot 0");
        check(ring.release_after_compute(c2, 2), "g=2 releases slot 0");
        const auto st = ring.snapshot_stats();
        check(st.copy_started == 3 && st.copy_committed == 3 &&
                  st.compute_started == 3 && st.compute_completed == 3 &&
                  st.hazard_violations == 0,
              "clean ping-pong lifecycle stats match exact counts with zero hazards");
    }

    // 2. Multi-thread TSan stress test: producer copies real MXFP4 payloads into
    //    slot (g & 1) while consumer executes mxfp4_down_matvec_f32 on slot ((g-1) & 1).
    {
        constexpr int kGroups = 96;
        constexpr int kRows = 16;
        constexpr int kCols = 256;
        constexpr int W = 7;
        const size_t payload_bytes = static_cast<size_t>(kRows) * row_total_bytes(kCols); // 16 * 136 = 2,176 B

        SplitMix64 rng(UINT64_C(0x75A40123456789AB));
        std::vector<float> x(static_cast<size_t>(W) * kCols);
        for (float& v : x) v = rng.next_sym_f32();

        // Pre-generate deterministic payloads and golden digests per group.
        std::vector<std::vector<uint8_t>> payloads(kGroups, std::vector<uint8_t>(payload_bytes));
        std::vector<uint64_t> expected_digests(kGroups, 0);
        for (int g = 0; g < kGroups; ++g) {
            const size_t r_bytes = row_total_bytes(kCols);
            for (int r = 0; r < kRows; ++r) {
                uint8_t* row_qs = payloads[g].data() + static_cast<size_t>(r) * r_bytes;
                uint8_t* row_sc = row_qs + row_code_bytes(kCols);
                for (size_t i = 0; i < row_code_bytes(kCols); ++i) row_qs[i] = rng.next_u8();
                for (size_t i = 0; i < row_scale_bytes(kCols); ++i) {
                    row_sc[i] = static_cast<uint8_t>(120 + (rng.next() % 15));
                }
            }
            std::vector<float> ref(static_cast<size_t>(W) * kRows, 0.0f);
            mxfp4_down_matvec_f32(payloads[g].data(), kRows, kCols, x.data(), W, ref.data(), false);
            expected_digests[g] = k31_exact_sum::bits_digest(ref.data(), ref.size());
        }

        OverlapStageRing ring(payload_bytes);
        std::atomic<bool> producer_ok{true};
        std::atomic<bool> consumer_ok{true};

        std::thread producer([&]() {
            for (int g = 0; g < kGroups; ++g) {
                const int layer = (g % kMoeLayers) + 1;
                const DownFormat fmt = (layer >= kDefaultMxfp4StartLayer)
                                           ? DownFormat::kMxfp4
                                           : DownFormat::kIq2Xxs;
                const int slot = ring.acquire_for_copy(g, layer, fmt, payload_bytes);
                if (slot != (g & 1)) {
                    producer_ok.store(false, std::memory_order_relaxed);
                    ring.abort();
                    return;
                }
                std::memcpy(ring.slot_buffer(slot), payloads[g].data(), payload_bytes);
                if (!ring.commit_copy(slot, g)) {
                    producer_ok.store(false, std::memory_order_relaxed);
                    ring.abort();
                    return;
                }
            }
        });

        std::thread consumer([&]() {
            std::vector<float> out(static_cast<size_t>(W) * kRows, 0.0f);
            for (int g = 0; g < kGroups; ++g) {
                OverlapStageRing::SlotMeta meta{};
                const int slot = ring.acquire_for_compute(g, &meta);
                if (slot != (g & 1) || meta.group_id != g || meta.payload_bytes != payload_bytes) {
                    consumer_ok.store(false, std::memory_order_relaxed);
                    ring.abort();
                    return;
                }
                mxfp4_down_matvec_f32(ring.slot_buffer(slot), kRows, kCols, x.data(), W, out.data(), false);
                const uint64_t digest = k31_exact_sum::bits_digest(out.data(), out.size());
                if (digest != expected_digests[g]) {
                    consumer_ok.store(false, std::memory_order_relaxed);
                    ring.abort();
                    return;
                }
                if (!ring.release_after_compute(slot, g)) {
                    consumer_ok.store(false, std::memory_order_relaxed);
                    ring.abort();
                    return;
                }
            }
        });

        producer.join();
        consumer.join();

        check(producer_ok.load(), "TSan stress producer completed all 96 groups cleanly");
        check(consumer_ok.load(), "TSan stress consumer verified bit-exact MXFP4 digest for all 96 groups");
        const auto stats = ring.snapshot_stats();
        check(stats.copy_started == kGroups && stats.copy_committed == kGroups &&
                  stats.compute_started == kGroups && stats.compute_completed == kGroups &&
                  stats.hazard_violations == 0,
              "TSan stress ring ended with exact group counts and zero hazard violations");
        check(ring.slot_state(0) == OverlapStageRing::SlotState::kFree &&
                  ring.slot_state(1) == OverlapStageRing::SlotState::kFree,
              "both staging slots return to kFree after stress run");
    }
}

} // namespace

int main() {
    test_e2m1_and_ue8m0_exhaustive();
    test_geometry_and_bijection();
    test_multi_expert_and_exact_sum_parity();
    test_env_parser_and_layer_format_table();
    test_overlap_ring_hazards_and_tsan_stress();
    std::printf("%d checks, %d failed\n", g_checks.load(), g_failed.load());
    return g_failed.load() == 0 ? 0 : 1;
}
