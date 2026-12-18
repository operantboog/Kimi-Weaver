// Standalone SM86/SM120 control and candidate. No engine build or model required.
#include "../csrc/k31_hot_iq2_imma_v3.cuh"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#ifdef __CUDACC__
// Verbatim v1 excerpts, checked against k31_strata_backend.cu at build time.
// The context only needs the pointer fields read by matry_v1.
struct Inputs { int8_t xq[8*3584]; float xd[8*14]; };
struct GpuWorkerCtx {
    cudaStream_t hot_stream{};
    uint8_t* d_arena{};
    Inputs* d_meta{};
    float *d_gate_hot{}, *d_hd_hot{}, *d_out_hot{};
    int8_t* d_hq_hot{};
    uint64_t* d_slot_byte_offsets{};
    unsigned long long* d_out_fix{};
};

static constexpr int    K31_DIM           = 3584;
static constexpr int    K31_INTER         = 3072;

static constexpr int    K31_MAT_BLKS      = K31_INTER * (K31_DIM / 256); // 43,008 blocks (3072*14 == 3584*12)
static_assert(K31_DIM * (K31_INTER / 256) == K31_MAT_BLKS, "gate/up and down block counts must match");
static constexpr size_t K31_GATE_BYTES    = (size_t)K31_MAT_BLKS * 66;   // 2,838,528 B
static constexpr size_t K31_UP_BYTES      = (size_t)K31_MAT_BLKS * 66;   // 2,838,528 B
static constexpr size_t K31_DOWN_BYTES    = (size_t)K31_MAT_BLKS * 66;   // 2,838,528 B
static constexpr size_t K31_EXP_BYTES     = K31_GATE_BYTES + K31_UP_BYTES + K31_DOWN_BYTES; // 8,515,584 B

// v11 Concept A: 12-Stripe (256-neuron) Self-Contained Option-1A Matryoshka Prefix Geometry
// Each 256-neuron stripe holds [gate_qs(229376B) | gate_d(7168B) | up_qs(229376B) | up_d(7168B) | down_qs(229376B) | down_d(7168B)]
// = 709,632 B/stripe; 4 stripes = 2,838,528 B == K31_GATE_BYTES (zero GGUF tensor shape changes: 4+4+4 stripes across gate/up/down!)
static constexpr size_t K31_STRIPE_SUBMAT_QS    = 256ULL * (K31_DIM / 256) * 64ULL; // 229,376 B (64B-aligned)
static constexpr size_t K31_STRIPE_SUBMAT_DTAB  = 256ULL * (K31_DIM / 256) * 2ULL;  //   7,168 B (64B-aligned)
static constexpr size_t K31_STRIPE_SUBMAT_BYTES = K31_STRIPE_SUBMAT_QS + K31_STRIPE_SUBMAT_DTAB; // 236,544 B
static constexpr size_t K31_STRIPE_BYTES        = 3ULL * K31_STRIPE_SUBMAT_BYTES;   // 709,632 B
static_assert(4ULL * K31_STRIPE_BYTES == K31_GATE_BYTES, "4 Matryoshka stripes must equal one GGUF submatrix");
static_assert(12ULL * K31_STRIPE_BYTES == K31_EXP_BYTES, "12 Matryoshka stripes must equal K31_EXP_BYTES");

__constant__ uint64_t c_strata_iq2xxs_grid[256];
__constant__ uint32_t c_strata_ksigns_mask32[256];

__device__ __forceinline__ uint32_t strata_load_u32_align2(const uint8_t* p) {
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(u16) | ((uint32_t)__ldg(u16 + 1) << 16);
}

// ============================================================================
// GPU Kernel 2A: Fused Gate + Up + Kimi K3.1 SiTU Multi-Expert SM86/SM89 IMMA
//   - Loads xq/xd ONCE per k=32 tile and executes both Gate & Up m16n8k32 MMAs
//   - Applies wt * situ(gate, up, beta, lin_beta) directly in Warp 0 epilogue
//   - Uses only 7 KiB shared memory/CTA (full SM86/SM89 occupancy) and eliminates
//     d_up_hot/d_up_cold + up to 736 separate kernel launches per 92-layer pass!
// ============================================================================
template <int KS_WARPS = 4, bool RAW_IQ2 = false, bool MATRY_12S = false>
__global__ void strata_fused_gate_up_situ_imma_kernel(
    const uint8_t* __restrict__ arena, size_t exp_stride,
    const int* __restrict__ slot_ids,
    const int* __restrict__ tok_map,     // optional [n_exp * 8], -1 = pad
    const float* __restrict__ weights,   // [n_exp * n_tok]
    int n_exp, int inter, int cols,
    const int8_t* __restrict__ xq, const float* __restrict__ xd,
    int n_tok, float situ_beta, float situ_lin_beta,
    float* __restrict__ act_out,
    const int* __restrict__ exp_stripes = nullptr,
    const int* __restrict__ token_stripes = nullptr,
    const uint64_t* __restrict__ slot_byte_offsets = nullptr) {
    __shared__ uint32_t s_grid32[512];
    __shared__ uint32_t s_sign32[256];
    __shared__ float    s_partial[2][KS_WARPS][16][8];

    const int exp_idx   = blockIdx.y;
    const int tile_row  = blockIdx.x * 16;
    const int max_inter = (exp_stripes != nullptr && exp_idx < n_exp) ? (exp_stripes[exp_idx] * 256) : inter;
    if (exp_idx >= n_exp || tile_row >= max_inter) return;

    for (int i = threadIdx.x; i < 128; i += blockDim.x) ((uint4*)s_grid32)[i] = ((const uint4*)c_strata_iq2xxs_grid)[i];
    for (int i = threadIdx.x; i < 64; i += blockDim.x)  ((uint4*)s_sign32)[i] = ((const uint4*)c_strata_ksigns_mask32)[i];
    __syncthreads();

    const int slot = slot_ids[exp_idx];
    const uint8_t* w_gate = arena + (MATRY_12S && slot_byte_offsets ? slot_byte_offsets[slot] : (size_t)slot * exp_stride);
    const uint8_t* w_up   = w_gate + K31_GATE_BYTES;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g_id    = lane >> 2;
    const int q       = lane & 3;
    const int hf      = q & 1, l0 = q >> 1, l1 = 2 + (q >> 1);
    const int ra      = tile_row + g_id, rb = tile_row + g_id + 8;
    const int nb      = cols >> 8;
    const __half* d_tab_g = (RAW_IQ2 || MATRY_12S) ? nullptr : (const __half*)(w_gate + (size_t)inter * nb * 64);
    const __half* d_tab_u = (RAW_IQ2 || MATRY_12S) ? nullptr : (const __half*)(w_up   + (size_t)inter * nb * 64);

    int src_tok_g  = g_id;
    bool valid     = (g_id < n_tok);
    int src_tok_q0 = 2 * q + 0;
    int src_tok_q1 = 2 * q + 1;
    bool valid_q0  = (src_tok_q0 < n_tok);
    bool valid_q1  = (src_tok_q1 < n_tok);

    if (tok_map != nullptr) {
        const int* tmap = tok_map + exp_idx * 8;
        src_tok_g  = valid    ? tmap[g_id]      : -1;
        src_tok_q0 = valid_q0 ? tmap[2 * q + 0] : -1;
        src_tok_q1 = valid_q1 ? tmap[2 * q + 1] : -1;
        valid      = (src_tok_g >= 0);
        valid_q0   = (src_tok_q0 >= 0);
        valid_q1   = (src_tok_q1 >= 0);
    }

    float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
    float acc_u[4] = {0.f, 0.f, 0.f, 0.f};

    auto dec = [&](uint32_t g_idx, uint32_t s_idx, int l) -> uint32_t {
        uint32_t gi = (g_idx >> (8 * l)) & 255u, si = (s_idx >> (7 * l)) & 127u;
        uint32_t w = s_grid32[2 * gi + hf], mk = s_sign32[2 * si + hf];
        return (w ^ mk) + (mk & 0x01010101u);
    };

    for (int xb = warp_id; xb < nb; xb += KS_WARPS) {
        float fa_g, fb_g, fa_u, fb_u;
        const uint8_t *pa_g, *pb_g, *pa_u, *pb_u;
        if constexpr (RAW_IQ2) {
            pa_g = w_gate + ((size_t)ra * nb + xb) * 66;
            pb_g = w_gate + ((size_t)rb * nb + xb) * 66;
            pa_u = w_up   + ((size_t)ra * nb + xb) * 66;
            pb_u = w_up   + ((size_t)rb * nb + xb) * 66;
            fa_g = __half2float(__ldg((const __half*)pa_g)) * 0.125f;
            fb_g = __half2float(__ldg((const __half*)pb_g)) * 0.125f;
            fa_u = __half2float(__ldg((const __half*)pa_u)) * 0.125f;
            fb_u = __half2float(__ldg((const __half*)pb_u)) * 0.125f;
        } else if constexpr (MATRY_12S) {
            const int sb = tile_row >> 8;
            const int lra = ra & 255, lrb = rb & 255;
            const uint8_t* w_sb  = w_gate + (size_t)sb * K31_STRIPE_BYTES;
            const uint8_t* sg_qs = w_sb;
            const __half*  sg_dt = (const __half*)(sg_qs + K31_STRIPE_SUBMAT_QS);
            const uint8_t* su_qs = w_sb + K31_STRIPE_SUBMAT_BYTES;
            const __half*  su_dt = (const __half*)(su_qs + K31_STRIPE_SUBMAT_QS);
            pa_g = sg_qs + ((size_t)lra * nb + xb) * 64;
            pb_g = sg_qs + ((size_t)lrb * nb + xb) * 64;
            pa_u = su_qs + ((size_t)lra * nb + xb) * 64;
            pb_u = su_qs + ((size_t)lrb * nb + xb) * 64;
            fa_g = __half2float(__ldg(&sg_dt[(size_t)lra * nb + xb])) * 0.125f;
            fb_g = __half2float(__ldg(&sg_dt[(size_t)lrb * nb + xb])) * 0.125f;
            fa_u = __half2float(__ldg(&su_dt[(size_t)lra * nb + xb])) * 0.125f;
            fb_u = __half2float(__ldg(&su_dt[(size_t)lrb * nb + xb])) * 0.125f;
        } else {
            pa_g = w_gate + ((size_t)ra * nb + xb) * 64;
            pb_g = w_gate + ((size_t)rb * nb + xb) * 64;
            pa_u = w_up   + ((size_t)ra * nb + xb) * 64;
            pb_u = w_up   + ((size_t)rb * nb + xb) * 64;
            fa_g = __half2float(__ldg(&d_tab_g[(size_t)ra * nb + xb])) * 0.125f;
            fb_g = __half2float(__ldg(&d_tab_g[(size_t)rb * nb + xb])) * 0.125f;
            fa_u = __half2float(__ldg(&d_tab_u[(size_t)ra * nb + xb])) * 0.125f;
            fb_u = __half2float(__ldg(&d_tab_u[(size_t)rb * nb + xb])) * 0.125f;
        }
        const float dx0 = valid_q0 ? xd[(size_t)src_tok_q0 * nb + xb] : 0.f;
        const float dx1 = valid_q1 ? xd[(size_t)src_tok_q1 * nb + xb] : 0.f;
        int isum_g[4] = {0, 0, 0, 0};
        int isum_u[4] = {0, 0, 0, 0};

        if constexpr (RAW_IQ2) {
            #ifdef __CUDA_ARCH__
            #pragma unroll
            #endif
            for (int ib = 0; ib < 8; ++ib) {
                int b0 = 0, b1 = 0;
                if (valid) {
                    const int8_t* xp = xq + (size_t)src_tok_g * cols + xb * 256 + ib * 32;
                    b0 = __ldg((const int*)(xp + 4 * q));
                    b1 = __ldg((const int*)(xp + 16 + 4 * q));
                }
                {
                    uint32_t ga = strata_load_u32_align2(pa_g + 2 + 8 * ib);
                    uint32_t sa = strata_load_u32_align2(pa_g + 6 + 8 * ib);
                    uint32_t gb = strata_load_u32_align2(pb_g + 2 + 8 * ib);
                    uint32_t sb = strata_load_u32_align2(pb_g + 6 + 8 * ib);
                    int cg[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(cg[0]), "+r"(cg[1]), "+r"(cg[2]), "+r"(cg[3])
                        : "r"(dec(ga, sa, l0)), "r"(dec(gb, sb, l0)), "r"(dec(ga, sa, l1)), "r"(dec(gb, sb, l1)), "r"(b0), "r"(b1)
                    );
                    int la = 2 * (int)(sa >> 28) + 1, lb = 2 * (int)(sb >> 28) + 1;
                    isum_g[0] += la * cg[0]; isum_g[1] += la * cg[1];
                    isum_g[2] += lb * cg[2]; isum_g[3] += lb * cg[3];
                }
                {
                    uint32_t ua = strata_load_u32_align2(pa_u + 2 + 8 * ib);
                    uint32_t sa = strata_load_u32_align2(pa_u + 6 + 8 * ib);
                    uint32_t ub = strata_load_u32_align2(pb_u + 2 + 8 * ib);
                    uint32_t sb = strata_load_u32_align2(pb_u + 6 + 8 * ib);
                    int cu[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(cu[0]), "+r"(cu[1]), "+r"(cu[2]), "+r"(cu[3])
                        : "r"(dec(ua, sa, l0)), "r"(dec(ub, sb, l0)), "r"(dec(ua, sa, l1)), "r"(dec(ub, sb, l1)), "r"(b0), "r"(b1)
                    );
                    int la = 2 * (int)(sa >> 28) + 1, lb = 2 * (int)(sb >> 28) + 1;
                    isum_u[0] += la * cu[0]; isum_u[1] += la * cu[1];
                    isum_u[2] += lb * cu[2]; isum_u[3] += lb * cu[3];
                }
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                int b0_pair[2] = {0, 0}, b1_pair[2] = {0, 0};
                if (valid) {
                    const int8_t* xp0 = xq + (size_t)src_tok_g * cols + xb * 256 + (2 * h) * 32;
                    b0_pair[0] = __ldg((const int*)(xp0 + 4 * q));
                    b1_pair[0] = __ldg((const int*)(xp0 + 16 + 4 * q));
                    b0_pair[1] = __ldg((const int*)(xp0 + 32 + 4 * q));
                    b1_pair[1] = __ldg((const int*)(xp0 + 48 + 4 * q));
                }
                {
                    uint4 Ag = __ldg((const uint4*)pa_g + h);
                    uint4 Bg = __ldg((const uint4*)pb_g + h);
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        uint32_t ga = e ? Ag.z : Ag.x, sa = e ? Ag.w : Ag.y;
                        uint32_t gb = e ? Bg.z : Bg.x, sb = e ? Bg.w : Bg.y;
                        int cg[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(cg[0]), "+r"(cg[1]), "+r"(cg[2]), "+r"(cg[3])
                            : "r"(dec(ga, sa, l0)), "r"(dec(gb, sb, l0)), "r"(dec(ga, sa, l1)), "r"(dec(gb, sb, l1)), "r"(b0_pair[e]), "r"(b1_pair[e])
                        );
                        int la = 2 * (int)(sa >> 28) + 1, lb = 2 * (int)(sb >> 28) + 1;
                        isum_g[0] += la * cg[0]; isum_g[1] += la * cg[1];
                        isum_g[2] += lb * cg[2]; isum_g[3] += lb * cg[3];
                    }
                }
                {
                    uint4 Au = __ldg((const uint4*)pa_u + h);
                    uint4 Bu = __ldg((const uint4*)pb_u + h);
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        uint32_t ua = e ? Au.z : Au.x, sa = e ? Au.w : Au.y;
                        uint32_t ub = e ? Bu.z : Bu.x, sb = e ? Bu.w : Bu.y;
                        int cu[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(cu[0]), "+r"(cu[1]), "+r"(cu[2]), "+r"(cu[3])
                            : "r"(dec(ua, sa, l0)), "r"(dec(ub, sb, l0)), "r"(dec(ua, sa, l1)), "r"(dec(ub, sb, l1)), "r"(b0_pair[e]), "r"(b1_pair[e])
                        );
                        int la = 2 * (int)(sa >> 28) + 1, lb = 2 * (int)(sb >> 28) + 1;
                        isum_u[0] += la * cu[0]; isum_u[1] += la * cu[1];
                        isum_u[2] += lb * cu[2]; isum_u[3] += lb * cu[3];
                    }
                }
            }
        }
        acc_g[0] += fa_g * dx0 * (float)isum_g[0]; acc_g[1] += fa_g * dx1 * (float)isum_g[1];
        acc_g[2] += fb_g * dx0 * (float)isum_g[2]; acc_g[3] += fb_g * dx1 * (float)isum_g[3];
        acc_u[0] += fa_u * dx0 * (float)isum_u[0]; acc_u[1] += fa_u * dx1 * (float)isum_u[1];
        acc_u[2] += fb_u * dx0 * (float)isum_u[2]; acc_u[3] += fb_u * dx1 * (float)isum_u[3];
    }

    s_partial[0][warp_id][g_id][2 * q + 0]     = acc_g[0];
    s_partial[0][warp_id][g_id][2 * q + 1]     = acc_g[1];
    s_partial[0][warp_id][g_id + 8][2 * q + 0] = acc_g[2];
    s_partial[0][warp_id][g_id + 8][2 * q + 1] = acc_g[3];
    s_partial[1][warp_id][g_id][2 * q + 0]     = acc_u[0];
    s_partial[1][warp_id][g_id][2 * q + 1]     = acc_u[1];
    s_partial[1][warp_id][g_id + 8][2 * q + 0] = acc_u[2];
    s_partial[1][warp_id][g_id + 8][2 * q + 1] = acc_u[3];
    __syncthreads();

    if (warp_id == 0) {
        for (int idx = lane; idx < 16 * n_tok; idx += 32) {
            const int t = idx / 16, r = idx % 16;
            const size_t et = (size_t)exp_idx * n_tok + t;
            const float wt = weights[et];
            float v = 0.0f;
            if (wt != 0.0f && (!token_stripes || (tile_row >> 8) < token_stripes[et])) {
                float g = 0.f, u = 0.f;
                #pragma unroll
                for (int w = 0; w < KS_WARPS; ++w) {
                    g += s_partial[0][w][r][t];
                    u += s_partial[1][w][r][t];
                }
                float a = situ_beta * tanhf(g / situ_beta) * (1.0f / (1.0f + __expf(-g)));
                if (situ_lin_beta > 0.0f) {
                    u = situ_lin_beta * tanhf(u / situ_lin_beta);
                }
                v = wt * a * u;
            }
            act_out[et * inter + tile_row + r] = v;
        }
    }
}

// ============================================================================
// GPU Kernel 2B: Multi-Expert SM86/SM89 INT8 Tensor Core mma.sync (Down Projection)
// ============================================================================
template <int KS_WARPS = 4, bool RAW_IQ2 = false, bool MATRY_12S = false, bool EXACT_SUM = false>
__global__ void strata_multi_expert_imma_kernel(const uint8_t* __restrict__ arena, size_t exp_stride,
                                                size_t mat_offset, const int* __restrict__ slot_ids,
                                                const int* __restrict__ tok_map, // optional [n_exp * 8], -1 = pad
                                                int n_exp, int rows, int cols,
                                                const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                bool per_exp_act, int n_tok, bool accumulate_atomic,
                                                float* __restrict__ out,
                                                const int* __restrict__ exp_stripes = nullptr,
    const int* __restrict__ token_stripes = nullptr,
    const uint64_t* __restrict__ slot_byte_offsets = nullptr,
    // EXACT_SUM instantiation only: rows are summed here in fixed point and `out` is left alone.
    unsigned long long* __restrict__ out_fix = nullptr) {
    __shared__ uint32_t s_grid32[512];
    __shared__ uint32_t s_sign32[256];
    __shared__ float    s_partial[KS_WARPS][16][8];

    const int exp_idx  = blockIdx.y;
    const int tile_row = blockIdx.x * 16;
    if (exp_idx >= n_exp || tile_row >= rows) return;

    for (int i = threadIdx.x; i < 128; i += blockDim.x) ((uint4*)s_grid32)[i] = ((const uint4*)c_strata_iq2xxs_grid)[i];
    for (int i = threadIdx.x; i < 64; i += blockDim.x)  ((uint4*)s_sign32)[i] = ((const uint4*)c_strata_ksigns_mask32)[i];
    __syncthreads();

    const int slot = slot_ids[exp_idx];
    const uint8_t* w_exp  = arena + (MATRY_12S && slot_byte_offsets ? slot_byte_offsets[slot] : (size_t)slot * exp_stride);
    const uint8_t* w_base = w_exp + mat_offset;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g_id    = lane >> 2;
    const int q       = lane & 3;
    const int hf      = q & 1, l0 = q >> 1, l1 = 2 + (q >> 1);
    const int ra      = tile_row + g_id, rb = tile_row + g_id + 8;
    const int nb      = cols >> 8;
    const int nb_lim  = (exp_stripes != nullptr) ? min(nb, exp_stripes[exp_idx]) : nb;
    const __half* d_tab = (RAW_IQ2 || MATRY_12S) ? nullptr : (const __half*)(w_base + (size_t)rows * nb * 64);

    int src_tok_g = g_id;
    bool valid = (g_id < n_tok);
    int src_tok_q0 = 2 * q + 0;
    int src_tok_q1 = 2 * q + 1;
    bool valid_q0 = (src_tok_q0 < n_tok);
    bool valid_q1 = (src_tok_q1 < n_tok);

    if (tok_map != nullptr && !per_exp_act) {
        const int* tmap = tok_map + exp_idx * 8;
        src_tok_g  = valid    ? tmap[g_id]       : -1;
        src_tok_q0 = valid_q0 ? tmap[2 * q + 0]  : -1;
        src_tok_q1 = valid_q1 ? tmap[2 * q + 1]  : -1;
        valid      = (src_tok_g >= 0);
        valid_q0   = (src_tok_q0 >= 0);
        valid_q1   = (src_tok_q1 >= 0);
    }

    const int8_t* xq_base = per_exp_act ? (xq + (size_t)exp_idx * n_tok * cols) : xq;
    const float*  xd_base = per_exp_act ? (xd + (size_t)exp_idx * n_tok * nb)   : xd;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int xb = warp_id; xb < nb_lim; xb += KS_WARPS) {
        float fa, fb;
        const uint8_t* pa;
        const uint8_t* pb;
        if constexpr (RAW_IQ2) {
            pa = w_base + ((size_t)ra * nb + xb) * 66;
            pb = w_base + ((size_t)rb * nb + xb) * 66;
            fa = __half2float(__ldg((const __half*)pa)) * 0.125f;
            fb = __half2float(__ldg((const __half*)pb)) * 0.125f;
        } else if constexpr (MATRY_12S) {
            const uint8_t* sd_qs = w_exp + (size_t)xb * K31_STRIPE_BYTES + 2ULL * K31_STRIPE_SUBMAT_BYTES;
            const __half*  sd_dt = (const __half*)(sd_qs + K31_STRIPE_SUBMAT_QS);
            pa = sd_qs + (size_t)ra * 64;
            pb = sd_qs + (size_t)rb * 64;
            fa = __half2float(__ldg(&sd_dt[ra])) * 0.125f;
            fb = __half2float(__ldg(&sd_dt[rb])) * 0.125f;
        } else {
            pa = w_base + ((size_t)ra * nb + xb) * 64;
            pb = w_base + ((size_t)rb * nb + xb) * 64;
            fa = __half2float(__ldg(&d_tab[(size_t)ra * nb + xb])) * 0.125f;
            fb = __half2float(__ldg(&d_tab[(size_t)rb * nb + xb])) * 0.125f;
        }
        const int* widths = token_stripes ? token_stripes + exp_idx * n_tok : nullptr;
        const bool use_g = valid && (!widths || xb < widths[g_id]);
        float dx0 = valid_q0 && (!widths || xb < widths[2 * q]) ? xd_base[(size_t)src_tok_q0 * nb + xb] : 0.f;
        float dx1 = valid_q1 && (!widths || xb < widths[2 * q + 1]) ? xd_base[(size_t)src_tok_q1 * nb + xb] : 0.f;
        int isum[4] = {0, 0, 0, 0};

        auto dec = [&](uint32_t g_idx, uint32_t s_idx, int l) -> uint32_t {
            uint32_t gi = (g_idx >> (8 * l)) & 255u, si = (s_idx >> (7 * l)) & 127u;
            uint32_t w = s_grid32[2 * gi + hf], mk = s_sign32[2 * si + hf];
            return (w ^ mk) + (mk & 0x01010101u);
        };

        if constexpr (RAW_IQ2) {
            #ifdef __CUDA_ARCH__
            #pragma unroll
            #endif
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t ga = strata_load_u32_align2(pa + 2 + 8 * ib);
                uint32_t sa = strata_load_u32_align2(pa + 6 + 8 * ib);
                uint32_t gb = strata_load_u32_align2(pb + 2 + 8 * ib);
                uint32_t sb = strata_load_u32_align2(pb + 6 + 8 * ib);
                int b0 = 0, b1 = 0;
                if (use_g) {
                    const int8_t* xp = xq_base + (size_t)src_tok_g * cols + xb * 256 + ib * 32;
                    b0 = __ldg((const int*)(xp + 4 * q));
                    b1 = __ldg((const int*)(xp + 16 + 4 * q));
                }
                int c[4] = {0, 0, 0, 0};
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                    : "r"(dec(ga, sa, l0)), "r"(dec(gb, sb, l0)), "r"(dec(ga, sa, l1)), "r"(dec(gb, sb, l1)), "r"(b0), "r"(b1)
                );
                int la = 2 * (int)(sa >> 28) + 1, lb = 2 * (int)(sb >> 28) + 1;
                isum[0] += la * c[0]; isum[1] += la * c[1];
                isum[2] += lb * c[2]; isum[3] += lb * c[3];
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                uint4 A = __ldg((const uint4*)pa + h);
                uint4 B = __ldg((const uint4*)pb + h);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int ib = 2 * h + e;
                    uint32_t ga = e ? A.z : A.x, sa = e ? A.w : A.y;
                    uint32_t gb = e ? B.z : B.x, sb = e ? B.w : B.y;
                    int b0 = 0, b1 = 0;
                    if (use_g) {
                        const int8_t* xp = xq_base + (size_t)src_tok_g * cols + xb * 256 + ib * 32;
                        b0 = __ldg((const int*)(xp + 4 * q));
                        b1 = __ldg((const int*)(xp + 16 + 4 * q));
                    }
                    int c[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                        : "r"(dec(ga, sa, l0)), "r"(dec(gb, sb, l0)), "r"(dec(ga, sa, l1)), "r"(dec(gb, sb, l1)), "r"(b0), "r"(b1)
                    );
                    int la = 2 * (int)(sa >> 28) + 1, lb = 2 * (int)(sb >> 28) + 1;
                    isum[0] += la * c[0]; isum[1] += la * c[1];
                    isum[2] += lb * c[2]; isum[3] += lb * c[3];
                }
            }
        }
        acc[0] += fa * dx0 * (float)isum[0]; acc[1] += fa * dx1 * (float)isum[1];
        acc[2] += fb * dx0 * (float)isum[2]; acc[3] += fb * dx1 * (float)isum[3];
    }

    s_partial[warp_id][g_id][2 * q + 0]     = acc[0];
    s_partial[warp_id][g_id][2 * q + 1]     = acc[1];
    s_partial[warp_id][g_id + 8][2 * q + 0] = acc[2];
    s_partial[warp_id][g_id + 8][2 * q + 1] = acc[3];
    __syncthreads();

    if (warp_id == 0) {
        for (int idx = lane; idx < 16 * n_tok; idx += 32) {
            int t = idx / 16, r = idx % 16;
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < KS_WARPS; ++w) s += s_partial[w][r][t];
            if (accumulate_atomic) {
                int dst_t = (tok_map != nullptr) ? tok_map[exp_idx * 8 + t] : t;
                if (dst_t >= 0) {
                    const size_t cell = (size_t)dst_t * rows + tile_row + r;
                    if (EXACT_SUM) k31_exact_sum::add_term(out_fix, cell, s);
                    else atomicAdd(&out[cell], s);
                }
            } else {
                out[((size_t)exp_idx * n_tok + t) * rows + tile_row + r] = s;
            }
        }
    }
}

// Launches the down projection of one rank. With K31_STRATA_EXACT_SUM the rank has fixed-point
// cells and the EXACT_SUM instantiation adds into them; otherwise the float kernel runs as before.
// The last argument is always the rank's d_out_fix.
#define K31_LAUNCH_DOWN(RAW_IQ2, MATRY_12S, ctx, grid, stream, ...)                                                \
    do {                                                                                                           \
        if ((ctx).d_out_fix) {                                                                                     \
            strata_multi_expert_imma_kernel<4, RAW_IQ2, MATRY_12S, true><<<grid, 128, 0, stream>>>(__VA_ARGS__);   \
        } else {                                                                                                   \
            strata_multi_expert_imma_kernel<4, RAW_IQ2, MATRY_12S, false><<<grid, 128, 0, stream>>>(__VA_ARGS__);  \
        }                                                                                                          \
    } while (0)

__global__ void strata_quantize_q8_kernel(const float* __restrict__ act_in,
                                          int n_exp, int n_tok, int inter,
                                          int8_t* __restrict__ hq, float* __restrict__ hd,
                                          const int* __restrict__ exp_stripes = nullptr,
    const int* __restrict__ token_stripes = nullptr) {
    const int blk_id = blockIdx.x;
    const int nb     = inter >> 8;
    const int b      = blk_id % nb;
    const int et     = blk_id / nb;
    if (et >= n_exp * n_tok) return;
    if (exp_stripes != nullptr && b >= exp_stripes[et / n_tok]) return;
    if (token_stripes && b >= token_stripes[et]) return;

    const size_t idx = (size_t)et * inter + b * 256 + threadIdx.x;
    const float  v   = act_in[idx];

    __shared__ float s_amax[8];
    float av = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) av = fmaxf(av, __shfl_down_sync(0xffffffffu, av, off));
    if ((threadIdx.x & 31) == 0) s_amax[threadIdx.x >> 5] = av;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = s_amax[threadIdx.x];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffu, m, off));
        if (threadIdx.x == 0) { s_amax[0] = m; hd[(size_t)et * nb + b] = m / 127.0f; }
    }
    __syncthreads();
    float d  = s_amax[0] / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    hq[idx]  = (int8_t)max(-127, min(127, __float2int_rn(v * id)));
}

static void matry_v1(GpuWorkerCtx& ctx, int count, int w, float beta, float linear,
                     const int* slots, const float* weights, const int* limits, const int* widths) {
    auto st = ctx.hot_stream;
    strata_fused_gate_up_situ_imma_kernel<4, false, true><<<dim3(K31_INTER/16,count),128,0,st>>>(
        ctx.d_arena,K31_EXP_BYTES,slots,nullptr,weights,count,K31_INTER,K31_DIM,
        ctx.d_meta->xq,ctx.d_meta->xd,w,beta,linear,ctx.d_gate_hot,limits,widths,ctx.d_slot_byte_offsets);
    strata_quantize_q8_kernel<<<count*w*(K31_INTER/256),256,0,st>>>(
        ctx.d_gate_hot,count,w,K31_INTER,ctx.d_hq_hot,ctx.d_hd_hot,limits,widths);
    K31_LAUNCH_DOWN(false,true,ctx,dim3(K31_DIM/16,count),st,
        ctx.d_arena,K31_EXP_BYTES,K31_GATE_BYTES+K31_UP_BYTES,slots,nullptr,count,K31_DIM,K31_INTER,
        ctx.d_hq_hot,ctx.d_hd_hot,true,w,true,ctx.d_out_hot,limits,widths,ctx.d_slot_byte_offsets,ctx.d_out_fix);
}

#endif

namespace bench {
using namespace k31_hot_v3;
constexpr int experts=16, max_w=8, warmup=4, trials=24;
constexpr size_t bytes=size_t(experts)*stripes*stripe;
constexpr float beta=4.f, linear=25.f;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Random {
    uint32_t seed=0x8631;
    uint32_t next() {
        seed^=seed<<13;
        seed^=seed>>17;
        seed^=seed<<5;
        return seed;
    }
};

struct Comparison {
    double max_abs_err=0;
    int nonfinite=0, different=0;
    void add(float a,float b) {
        if (!std::isfinite(a) || !std::isfinite(b)) { ++nonfinite; return; }
        max_abs_err=std::max(max_abs_err,std::abs(double(a)-b));
        different+=std::memcmp(&a,&b,sizeof(float))!=0;
    }
    bool valid(bool exact) const {
        return !nonfinite && max_abs_err<=1e-4 && (!exact || !different);
    }
};

using Samples=std::array<double,trials>;
double median(Samples a) {
    std::sort(a.begin(),a.end());
    return (a[trials/2-1]+a[trials/2])/2;
}

#ifndef __CUDACC__
// Portable check of the actual device decoder, the two lane permutations
// and the reduction order. No SIMD extensions or CUDA headers required.
int run() {
    constexpr auto lut=make_tables();
    for (unsigned a=0;a<256;++a) for (unsigned s=0;s<128;++s)
        for (int j=0;j<4;++j) for (int h=0;h<2;++h) {
            auto z=decode(lut.grid,lut.signs,a<<(8*j),s<<(7*j),h,j);
            for (int b=0;b<4;++b) {
                const int i=4*h+b;
                int x=(K31_IQ2XXS_GRID[a]>>(8*i))&255;
                if ((K31_KSIGNS_IQ2XS[s]>>i)&1) x=-x;
                require(uint8_t(z>>(8*b))==uint8_t(x),"signed decode");
            }
        }
    // Compare the packed byte addresses for both halves of every
    // IMMA row pair with a flat enumeration of all three matrices.
    for (int count:{4,8,12}) for (int s=0;s<count;++s) for (int i=0;i<dim;++i) {
        const int r=s*256+i/14, k=i%14;
        for (int m=0;m<3;++m) {
            const int row=m==2?i:r, base=(row/16)*16, upper=(row%16)/8;
            const int a=m==2?matrix_offset<false>(base,s):matrix_offset<true>(base,k)+m*matrix;
            const int b=m==2?weight_row<false>(base+row%8,s)+upper*8:
                             weight_row<true>(base+row%8,k)+upper*8*14;
            const int expected=(3*s+m)*236544;
            require(a+64*b==expected+64*i && a+payload+2*b==expected+229376+2*i,
                    "Matryoshka address");
        }
    }
    Random rng;
    for (int w=1;w<=8;++w) for (int kmax : {4,8,12,14}) {
        float terms[14][16][8], partial[4][128]={};
        for (auto& k:terms) for (auto& r:k) for (float& v:r)
            v=float(int(rng.next()%2001)-1000)/251;
        for (int i=0;i<4;i+=(w==1?2:1)) {
            bool bank[32]={};
            for (int lane=0;lane<32;++lane) {
                int row=lane/4+8*(i/2), col=2*(lane%4)+(i%2);
                int slot=k31_hot_v3::index(row,col);
                require(slot>=0 && slot<128 && !bank[slot%32],"store bank collision");
                bank[slot%32]=true;
                if (col<w) for (int k=0;k<kmax;++k) partial[k%4][slot]+=terms[k][row][col];
            }
        }
        bool bank[32]={};
        for (int tid=0;tid<w*16;++tid) {
            if (!(tid%32)) std::fill_n(bank,32,false);
            int r=tid%16, t=tid/16, slot=k31_hot_v3::index(r,t);
            require(!bank[slot%32],"load bank collision");
            bank[slot%32]=true;
            float ref=0, got=0;
            for (int warp=0;warp<4;++warp) {
                float acc=0;
                for (int k=warp;k<kmax;k+=4) acc+=terms[k][r][t];
                ref+=acc;
                got+=partial[warp][slot];
            }
            require(ref==got,"partial reduction");
        }
    }
    Comparison err;
    err.add(0,0.00009f);
    require(err.valid(false) && !err.valid(true),"bit mismatch");
    err.add(0,0.00011f);
    require(!err.valid(false),"tolerance");
    err={};
    err.add(NAN,0); err.add(0,INFINITY);
    require(!err.valid(false) && err.nonfinite==2,"nonfinite");
    Samples samples{};
    for (int i=0;i<trials;++i) samples[i]=trials-i;
    require(median(samples)==(trials+1)*.5,"median");
    std::puts("PASS exhaustive signed LUT, stripe offsets, 32 reduction layouts, bank map and reporting");
    return 0;
}
#else
void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p,n*sizeof(T))); }
    Device(const Device&)=delete;
    ~Device() { cudaFree(p); }
    void upload(const T* a,size_t n) { check(cudaMemcpy(p,a,n*sizeof(T),cudaMemcpyHostToDevice)); }
    std::vector<T> read(size_t n) {
        std::vector<T> a(n);
        check(cudaMemcpy(a.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        return a;
    }
};

struct Snapshot {
    std::vector<float> gate, hd, out;
    std::vector<int8_t> hq;
    std::vector<unsigned long long> fixed;
};

struct Bench {
    static constexpr size_t routes=experts*max_w, cells=max_w*dim;
    Device<uint8_t> arena{bytes};
    Device<Inputs> in{1};
    Device<int> slots{experts}, limits{experts};
    Device<float> weights{routes}, gate{routes*inter}, hd{routes*stripes}, out{cells};
    Device<int8_t> hq{routes*inter};
    Device<unsigned long long> fixed{cells+1};
    Device<unsigned> error{1};
    cudaEvent_t start{}, stop{};
    GpuWorkerCtx ctx{};

    Bench() {
        // Same xorshift sequence, dimensions and normalized weights as Lease A.
        Random rng;
        std::vector<uint8_t> data(bytes);
        for (size_t off=0;off<bytes;off+=matrix) {
            for (int i=0;i<payload;i+=4) {
                uint32_t u=rng.next();
                std::memcpy(&data[off+i],&u,4);
            }
            for (int i=0;i<dim;++i) {
                uint16_t d=0x1000+(rng.next()&1023);
                std::memcpy(&data[off+payload+2*i],&d,2);
            }
        }
        arena.upload(data.data(),bytes);
        Inputs x{};
        for (auto& a:x.xq) a=int(rng.next()%255)-127;
        for (auto& d:x.xd) d=float(8+rng.next()%9)/4096;
        in.upload(&x,1);
        int ids[experts];
        for (int i=0;i<experts;++i) ids[i]=i;
        slots.upload(ids,experts);
        uint8_t masks[128][8];
        for (int i=0;i<128;++i) for (int j=0;j<8;++j)
            masks[i][j]=((K31_KSIGNS_IQ2XS[i]>>j)&1)?255:0;
        check(cudaMemcpyToSymbol(c_strata_iq2xxs_grid,K31_IQ2XXS_GRID,sizeof K31_IQ2XXS_GRID));
        check(cudaMemcpyToSymbol(c_strata_ksigns_mask32,masks,sizeof masks));
        ctx.d_arena=arena.p; ctx.d_meta=in.p; ctx.d_gate_hot=gate.p;
        ctx.d_hq_hot=hq.p; ctx.d_hd_hot=hd.p; ctx.d_out_hot=out.p;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
    }
    ~Bench() { cudaEventDestroy(start); cudaEventDestroy(stop); }

    void compare(int w,int limit,bool exact) {
        const int n=w*dim, et=experts*w;
        int prefix[experts];
        float wt[routes];
        for (int e=0;e<experts;++e) {
            prefix[e]=limit;
            for (int t=0;t<w;++t) wt[e*w+t]=float(1+(e+3*t)%experts)/136.f;
        }
        limits.upload(prefix,experts);
        weights.upload(wt,et);
        ctx.d_out_fix=exact?fixed.p:nullptr;
        Args args{arena.p,slots.p,weights.p,in.p->xq,in.p->xd,gate.p,hq.p,hd.p,
                  exact?nullptr:out.p,ctx.d_out_fix,error.p,beta,linear,w,limit};
        check(cudaMemset(error.p,0,sizeof(unsigned)));
        check(cudaMemset(fixed.p,0,sizeof(unsigned long long)));
        Samples us[2]{}, ratios{};
        auto pass=[&](int v,int trial) {
            if (exact) check(cudaMemsetAsync(fixed.p+1,0,n*sizeof(unsigned long long)));
            else check(cudaMemsetAsync(out.p,0,n*sizeof(float)));
            check(cudaEventRecord(start));
            if (v) check(enqueue(args,experts,nullptr));
            else matry_v1(ctx,experts,w,beta,linear,slots.p,weights.p,
                          limit==stripes?nullptr:limits.p,nullptr);
            check(cudaGetLastError());
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            if (trial>=0) {
                float ms;
                check(cudaEventElapsedTime(&ms,start,stop));
                require(ms>0 && std::isfinite(ms),"invalid duration");
                us[v][trial]=double(ms)*1000;
            }
        };
        // Check every active element before timing. Inactive scratch has
        // distinct poison to expose missing writes and cross-arm reuse.
        Snapshot snap[2];
        for (int v=0;v<2;++v) {
            check(cudaMemset(gate.p,0xff,et*inter*sizeof(float)));
            check(cudaMemset(hq.p,v?0x55:0xaa,et*inter));
            check(cudaMemset(hd.p,0xff,et*stripes*sizeof(float)));
            pass(v,-1);
            auto& s=snap[v];
            s.gate=gate.read(et*inter); s.hq=hq.read(et*inter); s.hd=hd.read(et*stripes);
            if (exact) {
                s.fixed=fixed.read(n+1);
                s.out.resize(n);
                std::vector<long long> signed_sum(n);
                std::memcpy(signed_sum.data(),s.fixed.data()+1,n*sizeof(long long));
                k31_exact_sum::finish(s.out.data(),signed_sum.data(),n);
            } else s.out=out.read(n);
        }
        auto& a=snap[0]; auto& b=snap[1];
        Comparison act, scale, final;
        int qdiff=0, fdiff=0;
        for (int i=0;i<et;++i) for (int k=0;k<limit;++k) {
            int j=i*stripes+k;
            scale.add(a.hd[j],b.hd[j]);
            for (int u=256*j;u<256*(j+1);++u) {
                act.add(a.gate[u],b.gate[u]);
                qdiff+=a.hq[u]!=b.hq[u];
            }
        }
        for (int i=0;i<n;++i) {
            final.add(a.out[i],b.out[i]);
            if (exact) fdiff+=a.fixed[i+1]!=b.fixed[i+1];
        }
        const bool valid=act.valid(true) && scale.valid(true) && !qdiff && !fdiff && final.valid(exact)
                         && !error.read(1)[0] && !fixed.read(1)[0];
        if (valid) {
            for (int i=-warmup;i<trials;++i) {
                const int first=(i+warmup)%2;
                pass(first,i); pass(1-first,i);
                if (i>=0) ratios[i]=us[0][i]/us[1][i];
            }
        }
        const unsigned flags=error.read(1)[0];
        const auto clamps=fixed.read(1)[0];
        const bool ok=valid && !flags && !clamps;
        std::printf("W=%d stripes=%d mode=%s max_abs_err=%.17g nonfinite=%d gate_bits_diff=%d"
                    " scale_bits_diff=%d q8_diff=%d out_bits_diff=%d fixed_diff=%d flags=%u clamps=%llu",
                    w,limit,exact?"EXACT_SUM":"FP32",final.max_abs_err,
                    final.nonfinite+act.nonfinite+scale.nonfinite,act.different,scale.different,
                    qdiff,final.different,fdiff,flags,clamps);
        if (ok) {
            const double v1=median(us[0]),v3=median(us[1]);
            std::printf(" v1_us=%.9g v3_us=%.9g speedup=%.17g median_pair_speedup=%.17g\n",
                        v1,v3,v1/v3,median(ratios));
        } else std::puts(" INVALID");
        std::fflush(stdout);
        require(ok,"parity, finite or clamp check failed");
    }
};

int run() {
    const auto* visible=std::getenv("CUDA_VISIBLE_DEVICES");
    if (visible && !*visible) { std::puts("SKIP GPU disabled"); return 0; }
    const auto* opt=std::getenv("K31_HOT_IQ2_V3_LEASE");
    require(visible && opt && !std::strcmp(opt,"1"),"requires explicit Lead lease and device");
    const auto begin=std::chrono::steady_clock::now();
    int devices=0;
    check(cudaGetDeviceCount(&devices));
    require(devices==1,"expose one leased device");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,0));
    require((prop.major==8 && prop.minor==6) || (prop.major==12 && prop.minor==0),
            "requires SM86 or SM120");
    std::printf("device=%s SMs=%d seed=0x8631 experts=%d warmup_pairs=%d trial_pairs=%d\n",
                prop.name,prop.multiProcessorCount,experts,warmup,trials);
    {
        Bench test;
        for (int s:{4,8,12}) for (int w=1;w<=8;++w) for (bool exact:{false,true}) {
            require(std::chrono::steady_clock::now()-begin<std::chrono::seconds(13),"lease time budget");
            test.compare(w,s,exact);
        }
    }
    check(cudaDeviceReset());
    std::puts("PASS 48 pairs");
    return 0;
}
#endif
} // namespace bench

int main() try {
    return bench::run();
} catch (const std::exception& e) {
    std::fprintf(stderr,"hot IQ2 v3: %s\n",e.what());
    return 1;
}
