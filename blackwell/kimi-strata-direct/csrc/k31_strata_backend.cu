// k31_strata_backend.cu (v10 — 616E Option-1A In-Place Pre-Swizzled Host Experts + Unified Zero-Repack Arena
// + Interleaved Pure-GPU CUDA Custom-Op Hook + Dedicated 28-Worker Async SpinPool + Fused Gate+Up+SiTU IMMA)
//
// Drop-in Multi-GPU SM86/SM89 INT8 Tensor Core IQ2_XXS + Zen 3 BMI2 AVX2
// LatentMoE Engine for llama.cpp (kimi-k31.cpp & ggml-cuda.cu).

#include "k31_strata_backend.h"
#include "iq2_xxs_tables.cuh"
#include "k31_prefill_3tier_csr.cuh"
#include "k31_mixed_arena.h"
#include "k31_hetero_slot_override.hpp"
#include "k31_exact_sum.h"
#include "k31_h2d_calibration.h"
#include "k31_strata_fable.hpp"
#include "k31_mxfp4_down.cuh"
#include "k31_mxfp4_sidecar.hpp"
#include "k31_mul1_sidecar.hpp"
#include "k31_mul1_cpu.hpp"
#include "k31_late_all3_loader.hpp"
#include "k31_hot_iq2_v2_stitch.hpp"
#include "k31_hot_iq2_imma_v3.cuh"
#include "k31_hot_iq2_imma_v4_sm86.cuh"
#include "ggml.h"
#include "ggml-backend.h"

#include <dlfcn.h>

static inline bool k31_buffer_is_direct_host(ggml_backend_buffer_t buf) {
    if (buf == nullptr || !ggml_backend_buffer_is_host(buf)) return false;
    using is_meta_fn_t = bool (*)(ggml_backend_buffer_t);
    static const is_meta_fn_t is_meta_fn = reinterpret_cast<is_meta_fn_t>(
        dlsym(RTLD_DEFAULT, "ggml_backend_buffer_is_meta"));
    return !(is_meta_fn && is_meta_fn(buf));
}

struct k31_ggml_map_custom3_op_params {
    ggml_custom3_op_t fun;
    int               n_tasks;
    void            * userdata;
};
static_assert(sizeof(k31_ggml_map_custom3_op_params) <= GGML_MAX_OP_PARAMS, "op_params fit check");

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <fcntl.h>

#include <algorithm>
#include "k31_host_budget.h"
#include <iomanip>
#include <filesystem>
#include <memory>
#include "chimera_v13_cold_store.hpp"
#include <array>
#include <bitset>
#include <cerrno>
#include <atomic>
#include <fstream>
#include <sstream>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "k31_cold_dispatch_balancer.hpp"

// ---- k31_cold_balance_wire: begin ----
// Engine wiring of k31_cold_dispatch_balancer.hpp for decode and verify cold misses. Default off.
//   K31_STRATA_COLD_BALANCE=1       4-rank straggler balancing (the replay's "balanced" mode).
//   K31_STRATA_COLD_CPU_OVERFLOW=1  balancing plus the inverted CPU overflow (the replay's "cpu"
//                                   mode). Inert under K31_STRATA_EXACT_SUM=1 or
//                                   K31_STRATA_GPU_EXPERTS_ONLY=1, where the CPU teams' float sum
//                                   would break placement independence; balancing still runs.
// Unset, empty or "0" leaves every inherited line in charge. Any other value stops the worker at
// start-up. Host-only C++17 that needs nothing above it but the balancer header:
// review/kimi-cold-balance-backend-wire/check.py extracts this block verbatim and tests it.
#include <cstring>
namespace k31_cold_balance_wire {
namespace cb = k31_cold_balance;

constexpr int kCpuCap = 24;                     // records the CPU teams take a layer, every cause
constexpr uint64_t kHotBps = 900000000000ull;   // (A) resident record read rate, as in the replay

enum class Mode : uint8_t { Off = 0, Balanced = 1, Cpu = 2 };

struct Knobs {
    Mode mode = Mode::Off;
    bool overflow_suppressed = false;   // CPU overflow asked for, refused by the exact-sum rule
};

// Unset or "" or "0" gives 0, "1" gives 1, anything else -1.
inline int parse_switch(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return 0;
    if (raw[1] != '\0') return -1;
    return raw[0] == '0' ? 0 : raw[0] == '1' ? 1 : -1;
}

// cpu_locked: K31_STRATA_EXACT_SUM=1 or K31_STRATA_GPU_EXPERTS_ONLY=1.
inline bool parse_knobs(const char* balance, const char* overflow, bool cpu_locked, Knobs* out,
                        const char** why) {
    const int b = parse_switch(balance);
    const int o = parse_switch(overflow);
    if (b < 0) { *why = "K31_STRATA_COLD_BALANCE must be unset, 0 or 1"; return false; }
    if (o < 0) { *why = "K31_STRATA_COLD_CPU_OVERFLOW must be unset, 0 or 1"; return false; }
    Knobs k;
    if (o == 1 && !cpu_locked) {
        k.mode = Mode::Cpu;
    } else if (o == 1 || b == 1) {
        k.mode = Mode::Balanced;
        k.overflow_suppressed = o == 1;
    }
    *out = k;
    return true;
}

inline const char* mode_name(Mode m) {
    return m == Mode::Cpu ? "cpu" : m == Mode::Balanced ? "balanced" : "off";
}

// One GPU-bound cold miss as the engine sees it after its CPU share is taken.
struct Item {
    uint16_t expert = 0;
    uint8_t tokens = 1;          // verify positions that chose the expert, 1..8
    uint8_t stripes = 12;        // stripes uploaded when a resident prefix is reused, 1..full_stripes
    uint8_t full_stripes = 12;   // stripes uploaded without the prefix, 1..12
    int8_t prefix_rank = -1;     // rank whose resident prefix the upload extends, or -1
    bool gpu_only = false;       // a promotion or a request wider than its resident copy
};

struct Layer {
    uint64_t base_ns[cb::kRanks] = {0, 0, 0, 0};   // hot work already queued on each rank
    uint64_t link_Bps[cb::kRanks] = {cb::kDefaultLinkBps, cb::kDefaultLinkBps, cb::kDefaultLinkBps,
                                     cb::kDefaultLinkBps};
    uint64_t cpu_Bps = cb::kDefaultCpuBps;
    uint64_t cpu_base_ns = 0;                        // the inherited CPU share of this layer
    int cpu_items = 0;                               // records in that share
    int slots_free[cb::kRanks] = {32, 32, 32, 32};   // staging slots left on each rank
};

struct Result {
    int8_t site[cb::kMaxItems];       // rank 0..3 or cb::kCpu, by input index
    bool use_prefix[cb::kMaxItems];   // the upload extends the resident prefix on its rank
    uint64_t finish_ns[cb::kSites];
    uint64_t makespan_ns;
    uint16_t items[cb::kSites];
    uint16_t moved;       // GPU items placed away from their planning owner
    uint16_t respilled;   // items re-placed because their rank had no staging slot left
    uint64_t digest;      // the balancer's plan digest, before any re-placement
    const char* why;      // set when plan() refuses
};

// Decimal B/s estimates for resident reads only. Keep measured copy rates separate.
inline uint64_t hot_bps(const char* name, bool scale) {
    if (!scale || !name) return kHotBps;
    if (std::strstr(name, "RTX PRO 6000 Blackwell")) return 1792000000000ull;
    if (std::strstr(name, "RTX 3090 Ti")) return 1008000000000ull;
    if (std::strstr(name, "RTX 3090")) return 936000000000ull;
    return kHotBps;
}

inline uint64_t hot_ns(int stripes, uint64_t bps = kHotBps) {
    return cb::transfer_ns(uint64_t(stripes) * cb::kStripeB, bps);
}

// Six arguments, so no caller passes one on the stack; a refusal says why in out->why.
inline bool plan(const Knobs& k, int layer, const Item* it, int n, const Layer& L, Result* out) {
    if (out == nullptr) return false;
    const char** why = &out->why;
    out->why = nullptr;
    if (k.mode == Mode::Off) { *why = "the cold balance wire is off"; return false; }
    if (it == nullptr || n < 1 || n > cb::kMaxItems) {
        *why = "a layer has between 1 and 128 GPU-bound misses";
        return false;
    }
    if (L.cpu_items < 0 || L.cpu_items > cb::kMaxItems) { *why = "the CPU share is out of range"; return false; }
    for (int r = 0; r < cb::kRanks; ++r) {
        if (L.slots_free[r] < 0 || L.slots_free[r] > cb::kMaxItems) {
            *why = "a slot count is out of range";
            return false;
        }
    }
    cb::Miss m[cb::kMaxItems];
    int kept[cb::kRanks] = {0, 0, 0, 0};
    for (int i = 0; i < n; ++i) {
        const Item& x = it[i];
        if (x.tokens < 1 || x.tokens > 8) { *why = "a miss needs between 1 and 8 positions"; return false; }
        if (x.full_stripes < 1 || x.full_stripes > cb::kStripes || x.stripes < 1 || x.stripes > x.full_stripes) {
            *why = "a miss reads between 1 and 12 stripes";
            return false;
        }
        if (x.prefix_rank < -1 || x.prefix_rank >= cb::kRanks) { *why = "no such prefix rank"; return false; }
        // A reused prefix pins the miss to its rank while that rank has a slot for it.
        const bool keep = x.prefix_rank >= 0 && kept[x.prefix_rank] < L.slots_free[x.prefix_rank];
        if (keep) ++kept[x.prefix_rank];
        out->use_prefix[i] = keep;
        m[i].expert = x.expert;
        m[i].tokens = uint8_t(x.gpu_only && x.tokens < 2 ? 2 : x.tokens);   // read only by the CPU gate
        m[i].stripes = keep ? x.stripes : x.full_stripes;
        m[i].owner = uint8_t(keep ? x.prefix_rank : cb::owner_of(layer, x.expert));
        m[i].admissible = keep || x.tokens >= 2;
    }
    cb::Params p;
    p.mode = k.mode == Mode::Cpu ? cb::Mode::BalancedCpu : cb::Mode::Balanced;
    for (int r = 0; r < cb::kRanks; ++r) {
        p.link_Bps[r] = L.link_Bps[r];
        p.base_ns[r] = L.base_ns[r];
    }
    p.cpu_Bps = L.cpu_Bps;
    p.cpu_base_ns = L.cpu_base_ns;
    p.cpu_max_items = L.cpu_items >= kCpuCap ? 0 : kCpuCap - L.cpu_items;
    cb::Plan P;
    if (!cb::plan_layer(p, layer, m, n, &P, why)) return false;

    // Staging slots: a rank holds at most slots_free records. Excess items leave a full rank,
    // highest input index first, for the non-full rank that finishes them first (ties: the lower
    // rank), or for the CPU teams when every rank is full, as the inherited loop does.
    uint64_t fin[cb::kSites];
    int used[cb::kRanks] = {0, 0, 0, 0};
    for (int s = 0; s < cb::kSites; ++s) fin[s] = P.finish_ns[s];
    for (int i = 0; i < n; ++i) {
        out->site[i] = P.site[i];
        if (P.site[i] < cb::kRanks) ++used[P.site[i]];
    }
    out->respilled = 0;
    for (int i = n - 1; i >= 0; --i) {
        const int r = out->site[i];
        if (r >= cb::kRanks || used[r] <= L.slots_free[r] || out->use_prefix[i]) continue;
        const uint64_t bytes = uint64_t(m[i].stripes) * cb::kStripeB;
        fin[r] -= cb::transfer_ns(bytes, L.link_Bps[r]);
        --used[r];
        int best = cb::kCpu;
        uint64_t best_t = 0;
        for (int g = 0; g < cb::kRanks; ++g) {
            if (used[g] >= L.slots_free[g]) continue;
            const uint64_t t = fin[g] + cb::transfer_ns(bytes, L.link_Bps[g]);
            if (best == cb::kCpu || t < best_t) { best = g; best_t = t; }
        }
        if (best == cb::kCpu) best_t = fin[cb::kCpu] + cb::transfer_ns(bytes, L.cpu_Bps);
        else ++used[best];
        fin[best] = best_t;
        out->site[i] = int8_t(best);
        ++out->respilled;
    }
    out->makespan_ns = 0;
    out->moved = 0;
    for (int s = 0; s < cb::kSites; ++s) {
        out->finish_ns[s] = fin[s];
        out->items[s] = 0;
        if (fin[s] > out->makespan_ns) out->makespan_ns = fin[s];
    }
    for (int i = 0; i < n; ++i) {
        ++out->items[out->site[i]];
        if (out->site[i] < cb::kRanks && out->site[i] != m[i].owner) ++out->moved;
    }
    out->digest = P.digest;
    return true;
}

} // namespace k31_cold_balance_wire
// ---- k31_cold_balance_wire: end ----
#include "k31_adaptive_cache_runtime.hpp"

// ---- k31_adaptive_cache_wire: begin ----
// Engine wiring of k31_adaptive_cache_runtime.hpp (#192) for decode and verify layers. Default off.
//   K31_STRATA_ADAPTIVE_CACHE=1     the adapter picks every promotion victim of the layers it
//                                   handles; those layers drop the CRF floor and the
//                                   one-promotion cap
//   K31_STRATA_ADAPTIVE_PREFETCH=1  plus L -> L+1 copies from the previous step's reads
//                                   (needs K31_STRATA_ADAPTIVE_CACHE=1)
//   K31_STRATA_ADAPTIVE_POLICY      unset | lru | pacer | specmd | wreuse
// Unset or "0" leaves every inherited line in charge and allocates nothing. Any other value stops
// the worker at start-up. Host-only C++17 that needs nothing above it but the runtime header:
// review/kimi-adaptive-cache-backend-wire/check.py extracts this block verbatim and tests it.
//
// Invariant: while the wire is live, the arena changes only through the adapter. A layer the
// adapter does not handle (a prompt, a chunk, more than 8 rows) promotes nothing on a rank the
// adapter holds. A layer the engine seeds or invalidates (lazily, the first time a decode step
// reaches it) is re-synced from the arena before the next layer the adapter handles. A rank the
// runtime degraded goes back to the inherited rule (sticky). Any disagreement between the mirror
// and the arena, or re-seeds past the caps below, put every rank back (sticky).
namespace k31_adaptive_cache_wire {
namespace acr = k31_adaptive_cache_runtime;

constexpr int kRanks = acr::kRanks;
constexpr int kPending = 2 * acr::kMaxPrefetch;   // copies a rank may have in flight
constexpr uint32_t kResyncSteps = 64;             // steps that may re-sync a layer before the wire gives up

inline bool parse(const char* cache, const char* prefetch, const char* policy, acr::Switches* out,
                  const char** why) {
    *out = acr::parse_switches(cache, prefetch, policy);
    if (out->status != acr::Status::kRefused) return true;
    *why = out->why;
    return false;
}

inline const char* policy_name(acr::Policy p) {
    return p == acr::Policy::Lru ? "lru" : p == acr::Policy::Pacer ? "pacer" :
           p == acr::Policy::SpecMd ? "specmd" : "wreuse";
}

// The arena as the backend keeps it. Per-expert rows are `stride` experts wide, indexed by layer.
struct Arena {
    int16_t* cache_gpu = nullptr;      // [layer][expert]: rank, or -1
    int16_t* cache_slot = nullptr;     // [layer][expert]: slot, or -1
    uint8_t* resident = nullptr;       // [layer][expert]: resident stripes
    int stride = 0;
    int ranks = 0;
    int16_t* slot_exp[kRanks] = {};    // [slot]: expert, or -1
    int16_t* slot_il[kRanks] = {};     // [slot]: layer, or -1
    int* fill[kRanks] = {};            // [layer]: filled slots from the start of the layer's range
    const int* beg[kRanks] = {};       // [layer]
    const int* end[kRanks] = {};       // [layer]
    const int* width[kRanks] = {};     // [slot]: stripes, or null when every slot holds 12
    int slots[kRanks] = {};
};

inline int slot_width(const Arena& A, int g, int slot) { return A.width[g] ? A.width[g][slot] : 12; }

typedef bool (*FixedFn)(const void* ctx, int layer, int expert);   // a frozen full-width record

struct Totals {
    uint64_t layers = 0;        // layers the adapter handled
    uint64_t held = 0;          // layers it did not handle while it held the arena: no promotion
    uint64_t narrow = 0;        // victims narrower than the miss: the miss streamed once
    uint64_t issued = 0;        // copies the engine issued
    uint64_t cancelled = 0;     // copies the engine could not issue: given back to the adapter
    uint64_t landed = 0;        // copies seen landed (copy_done)
    uint64_t waits = 0;         // times the host had to wait for copies before issuing more
    uint64_t resyncs = 0;       // layers re-entered from the arena after the engine re-seeded them
    uint64_t resync_records = 0;   // records those re-syncs entered
    uint64_t resync_steps = 0;  // steps that re-synced at least one layer
};

enum class State : uint8_t { kWaiting = 0, kLive = 1, kInert = 2, kLost = 3 };

struct Wire {
    acr::Runtime rt;                   // about 2 MB: the Wire lives on the heap, made at start-up
    acr::Switches sw;
    State state = State::kWaiting;
    const char* why = "waiting for the first decode layer";
    bool reported = true;              // the last state change has been logged
    bool open = false;
    int open_il = 0;
    int last_il = 0;
    bool stepped = false;
    uint32_t step = 0;
    int pend[kRanks][kPending];
    int pend_n[kRanks] = {0, 0, 0, 0};
    Totals t;
    // set by start(): what a re-sync needs to read the arena as start() did
    FixedFn fixed = nullptr;
    const void* fixed_ctx = nullptr;
    int layers = 0;
    int experts = 0;
    // layers the engine re-seeded or invalidated since the last layer the adapter handled
    uint8_t dirty[acr::kLayers + 1] = {};
    int dirty_n = 0;
    bool resynced = false;
    uint32_t resync_step = 0;
    int resync_in_step = 0;

    bool live() const { return state == State::kLive; }
    // The adapter decides this rank's promotions: live and the rank not degraded.
    bool holds(int g) const { return live() && g >= 0 && g < kRanks && !rt.degraded(g); }
    bool prefetch() const { return sw.prefetch; }

    void stop(State s, const char* reason) {
        if (state == State::kInert || state == State::kLost) return;
        state = s;
        why = reason;
        reported = false;
        open = false;
    }
    void lose(const char* reason) { if (live()) stop(State::kLost, reason); }
    // The engine is about to seed or invalidate layer il behind the adapter (the caller has let
    // every issued copy land). The layer is re-entered from the arena at the next begin(). Before
    // start() nothing is needed (start reads the arena); inside an open layer it is a broken
    // invariant.
    void residency_changed(int il) {
        if (!live() || il < 1 || il > layers) return;
        if (open) { lose("the engine changed the arena inside an open layer"); return; }
        if (!dirty[il]) { dirty[il] = 1; ++dirty_n; }
    }

    // Checks rank g's records of layer il in the arena as start() does, and enters them with
    // enter(slot, expert). False (and the reason) when the arena is not one the adapter can mirror.
    template <class Enter>
    bool read_layer(const Arena& A, int g, int il, Enter enter, const char** reason) const {
        const int lb = A.beg[g][il], le = A.end[g][il], f = A.fill[g][il];
        if (f < 0 || f > le - lb) { *reason = "a layer's fill is outside its range"; return false; }
        for (int slot = lb; slot < le; ++slot) {
            const int e = A.slot_exp[g][slot];
            if (slot >= lb + f) {
                if (e >= 0) { *reason = "a filled slot lies past its layer's fill"; return false; }
                continue;
            }
            const size_t row = size_t(il) * size_t(A.stride);
            if (e < 0 || e >= experts || A.slot_il[g][slot] != il || A.cache_gpu[row + size_t(e)] != g ||
                A.cache_slot[row + size_t(e)] != slot) {
                *reason = "the arena's slot table and expert maps disagree";
                return false;
            }
            if (!enter(slot, e)) return false;
        }
        return true;
    }

    // Re-enters every dirty layer from the arena: each rank forgets its records of the layer
    // (copies in flight and the predictions that named its slots included), then takes what the
    // arena holds now. Caps: in one step at most two re-syncs a layer (invalidated, then seeded
    // again, as after a full reset), and at most kResyncSteps steps that re-sync. False: lost.
    bool resync(const Arena& A) {
        if (!resynced || resync_step != step) {
            resynced = true;
            resync_step = step;
            resync_in_step = 0;
            if (++t.resync_steps > kResyncSteps) { lose("the engine keeps re-seeding layers"); return false; }
        }
        resync_in_step += dirty_n;
        if (resync_in_step > 2 * layers) { lose("the engine re-seeded more layers in one step than a full reset does"); return false; }
        const char* w = nullptr;
        for (int il = 1; il <= layers; ++il) {
            if (!dirty[il]) continue;
            dirty[il] = 0;
            for (int g = 0; g < kRanks; ++g)
                if (!rt.clear_layer(g, il, &w)) { lose(w); return false; }
            for (int g = 0; g < kRanks; ++g) {
                if (rt.degraded(g)) continue;
                const auto enter = [&](int slot, int e) {
                    if (!rt.resync(g, slot, il, e, fixed(fixed_ctx, il, e), &w)) return false;
                    ++t.resync_records;
                    return true;
                };
                if (!read_layer(A, g, il, enter, &w)) { lose(w); return false; }
            }
            ++t.resyncs;
        }
        dirty_n = 0;
        return true;
    }

    // Once, at the first layer the adapter could handle: geometry from the engine's ranges,
    // seeds from the arena. Any refusal leaves the wire inert and the inherited rule in charge.
    bool start(const Arena& A, int n_layers, int n_experts, FixedFn fixed_fn, const void* ctx) {
        if (state != State::kWaiting) return live();
        const char* w = nullptr;
        if (A.ranks != kRanks) { stop(State::kInert, "the adapter needs four CUDA ranks"); return false; }
        if (n_layers < 1 || n_layers > acr::kLayers) { stop(State::kInert, "the layer count is out of range"); return false; }
        uint32_t arena[kRanks];
        for (int g = 0; g < kRanks; ++g) arena[g] = A.slots[g] < 0 ? 0u : uint32_t(A.slots[g]);
        acr::Geometry geo;
        if (!acr::make_ranges(A.beg, A.end, n_layers, arena, &geo, &w)) { stop(State::kInert, w); return false; }
        acr::Config c = acr::config_for(sw);
        c.experts = n_experts;
        if (!rt.init(c, geo, &w)) { stop(State::kInert, w); return false; }
        fixed = fixed_fn;
        fixed_ctx = ctx;
        layers = n_layers;
        experts = n_experts;
        for (int g = 0; g < kRanks; ++g) {
            for (int il = 1; il <= layers; ++il) {
                const auto enter = [&](int slot, int e) { return rt.seed(g, slot, il, e, fixed(ctx, il, e), &w); };
                if (!read_layer(A, g, il, enter, &w)) { stop(State::kInert, w); return false; }
            }
        }
        state = State::kLive;
        why = "ok";
        reported = false;
        return true;
    }

    // Opens a layer on every rank, after re-syncing any layer the engine re-seeded. exps[i] and
    // mask[i] (verify rows of the expert, bit t for row t) for the layer's n distinct experts, any
    // order. False: the adapter does not handle the layer.
    bool begin(const Arena& A, int il, const int* exps, const uint8_t* mask, int n) {
        open = false;
        if (!live() || n < 0 || n > acr::kMaxDemand) return false;
        acr::Demand d[acr::kMaxDemand];
        for (int i = 0; i < n; ++i) {
            if (exps[i] < 0 || exps[i] >= acr::kMaxExperts || mask[i] == 0) return false;
            int j = i;
            for (; j > 0 && int(d[j - 1].expert) > exps[i]; --j) d[j] = d[j - 1];
            d[j].expert = uint16_t(exps[i]);
            d[j].mask = mask[i];
        }
        for (int i = 1; i < n; ++i)
            if (d[i].expert == d[i - 1].expert) return false;
        if (stepped && il <= last_il) ++step;
        stepped = true;
        last_il = il;
        if (dirty_n && !resync(A)) return false;
        const char* w = nullptr;
        for (int g = 0; g < kRanks; ++g) (void)rt.begin_layer(g, step, il, d, n, &w);   // a refusal degrades g
        open = true;
        open_il = il;
        ++t.layers;
        return true;
    }

    // A resident record read on rank g (a hit, or a miss for the stripes past a resident prefix).
    void hit(int g, int il, int e, int tokens) {
        if (open && il == open_il) (void)rt.hit(g, il, e, tokens);
    }

    // The promotion slot for a miss on rank g: a slot of the layer's range, -1 (stream once), or
    // acr::kInherit (the caller runs the inherited rule). Changes nothing in the adapter.
    int victim(const Arena& A, int g, int il, int e, int tokens, int stripes) {
        if (!holds(g) || !open || il != open_il) return acr::kInherit;
        const int v = rt.victim(g, il, e, tokens);
        if (v == acr::kBypass) return -1;
        if (v < 0) return acr::kInherit;
        const int32_t k = rt.rank[g].key[v];
        const int old = A.slot_exp[g][v];
        const bool agree = k < 0 ? (old < 0 && v == A.beg[g][il] + A.fill[g][il])
                                 : (old == int(k % acr::kMaxExperts) && A.slot_il[g][v] == il);
        if (!agree) { lose("the adapter's slot table disagrees with the arena"); return acr::kInherit; }
        if (slot_width(A, g, v) < stripes) { ++t.narrow; return -1; }
        return v;
    }

    // Commits a miss placed on rank g: slot is the victim() answer, or -1 when not promoted.
    void miss(int g, int il, int e, int tokens, int slot) {
        if (open && il == open_il) (void)rt.miss(g, il, e, tokens, slot >= 0 ? slot : acr::kBypass);
    }
    // A miss the CPU teams read: no slot, counted on the expert's #180 owner.
    void cpu_miss(int il, int e, int tokens) { miss(acr::owner_of(acr::Owner::Hash, il, e), il, e, tokens, -1); }

    // Closes rank g's layer. Writes the copies to issue for the next layer to out (at least
    // acr::kMaxPrefetch entries) and returns their number.
    int close(int g, acr::Copy* out) {
        if (!open) return 0;
        const int n = rt.end_layer(g, nullptr, 0, out, acr::kMaxPrefetch);
        return n < 0 ? 0 : n;
    }
    void end() { open = false; }

    // Places rank g's copies c[0..n) in the arena tables in their order while the engine can issue
    // them (can[i]), then gives the rest back to the adapter, last first, so every give-back finds
    // the slot as the copy found it. Returns k: the caller enqueues c[0..k), whose records the
    // tables now hold.
    int place(const Arena& A, int g, const acr::Copy* c, int n, const bool* can) {
        if (!holds(g)) return 0;
        int k = 0;
        for (; k < n; ++k) {
            const acr::Copy& x = c[k];
            const int old = A.slot_exp[g][x.slot];
            const size_t row = size_t(x.layer) * size_t(A.stride);
            const size_t at = row + size_t(x.expert);
            if (A.cache_gpu[at] >= 0 || (old >= 0 && A.slot_il[g][x.slot] != x.layer)) {
                lose("a copy names a record or slot the arena does not match");
                return k;
            }
            if (!can[k] || pend_n[g] >= kPending || (old < 0 && x.slot != A.beg[g][x.layer] + A.fill[g][x.layer])) break;
            if (old < 0) {
                ++A.fill[g][x.layer];
            } else {
                A.cache_gpu[row + size_t(old)] = -1;
                A.cache_slot[row + size_t(old)] = -1;
                A.resident[row + size_t(old)] = 0;
            }
            A.slot_exp[g][x.slot] = int16_t(x.expert);
            A.slot_il[g][x.slot] = int16_t(x.layer);
            A.cache_gpu[at] = int16_t(g);
            A.cache_slot[at] = int16_t(x.slot);
            A.resident[at] = uint8_t(slot_width(A, g, x.slot));
            pend[g][pend_n[g]++] = x.slot;
            ++t.issued;
        }
        // A copy never displaces a record installed earlier in the same batch (the runtime pins
        // it), so the record each one displaced is still the arena's.
        for (int j = n - 1; j >= k; --j) {
            if (!rt.cancel_copy(g, c[j], A.slot_exp[g][c[j].slot])) { lose("a copy could not be given back"); break; }
            ++t.cancelled;
        }
        return k;
    }

    int pending(int g) const { return pend_n[g]; }
    // Every copy issued on rank g so far has landed: their slots may be evicted again.
    void landed(int g) {
        for (int i = 0; i < pend_n[g]; ++i) rt.copy_done(g, pend[g][i]);
        t.landed += uint64_t(pend_n[g]);
        pend_n[g] = 0;
    }

    // One shutdown line, without the prefix.
    int summary(char* buf, size_t len) const {
        acr::Counters s;
        uint64_t fallbacks = 0;
        int degraded = 0;
        const char* first = "none";
        for (int g = 0; g < kRanks; ++g) {
            const acr::Counters& c = rt.counters(g);
            s.hits += c.hits; s.misses += c.misses; s.admitted += c.admitted; s.bypass += c.bypass;
            s.evictions += c.evictions; s.thrash += c.thrash; s.pf_issued += c.pf_issued;
            s.pf_useful += c.pf_useful; s.pf_pollution += c.pf_pollution; s.pf_dropped += c.pf_dropped;
            s.pf_gated += c.pf_gated; s.pf_already += c.pf_already;
            fallbacks += rt.fallbacks(g);
            if (rt.degraded(g)) { if (!degraded) first = rt.degraded_why(g); ++degraded; }
        }
        const char* st = state == State::kLive ? "live" : state == State::kLost ? "lost" :
                         state == State::kInert ? "inert" : "waiting";
        return snprintf(buf, len,
                        "state=%s layers=%llu held=%llu hits=%llu misses=%llu admitted=%llu bypass=%llu "
                        "evictions=%llu thrash=%llu narrow=%llu prefetch_issued=%llu prefetch_hits=%llu "
                        "prefetch_unused=%llu prefetch_cancelled=%llu prefetch_dropped=%llu prefetch_gated=%llu "
                        "prefetch_resident=%llu prefetch_waits=%llu resyncs=%llu resync_records=%llu resync_steps=%llu "
                        "degraded_ranks=%d fallbacks=%llu why=%s/%s",
                        st, (unsigned long long)t.layers, (unsigned long long)t.held, (unsigned long long)s.hits,
                        (unsigned long long)s.misses, (unsigned long long)s.admitted, (unsigned long long)s.bypass,
                        (unsigned long long)s.evictions, (unsigned long long)s.thrash, (unsigned long long)t.narrow,
                        (unsigned long long)s.pf_issued, (unsigned long long)s.pf_useful,
                        (unsigned long long)s.pf_pollution, (unsigned long long)t.cancelled,
                        (unsigned long long)s.pf_dropped, (unsigned long long)s.pf_gated,
                        (unsigned long long)s.pf_already, (unsigned long long)t.waits, (unsigned long long)t.resyncs,
                        (unsigned long long)t.resync_records, (unsigned long long)t.resync_steps, degraded,
                        (unsigned long long)fallbacks, why, first);
    }
};

} // namespace k31_adaptive_cache_wire
// ---- k31_adaptive_cache_wire: end ----

#define K31_CUDA_CHECK(call)                                                             \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            fprintf(stderr, "[K31-Strata] CUDA error at %s:%d: %s\n", __FILE__, __LINE__,\
                    cudaGetErrorString(err__));                                          \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

static constexpr int    K31_DIM           = 3584;
static constexpr int    K31_INTER         = 3072;
static constexpr int    K31_MAX_LAYERS    = 96;
static constexpr int    K31_MAX_EXPS      = 1024;
static constexpr int    K31_MAX_TOK       = 8;     // MMA m16n8k32 N-tile width (supports up to 8 verify tokens!)
static constexpr int    K31_STAGING_SLOTS = 32;    // Cold-miss / prefill raw staging slots per GPU
static constexpr int    K31_MAX_BATCH_EXP = 256;   // Max expert dispatches per GPU launch
static constexpr int    K31_MAX_THREADS   = 64;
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

static constexpr int K31_MOE_LAYERS = 92;

struct K31DraftConfidence {
    std::mutex mutex;
    k31_draft_conf_packet packet{};
    k31_draft_conf_stats stats{};
    uint64_t process_nonce = 0;
    uint64_t last_gen = 0;
    std::bitset<K31_MOE_LAYERS> layers;
    std::atomic<bool> active{false};
};

static K31DraftConfidence k31_conf;

static uint32_t k31_owner_tid() {
    return uint32_t(syscall(SYS_gettid));
}

extern "C" void k31_strata_publish_draft_conf(const k31_draft_conf_packet* pkt) {
    auto& state = k31_conf;
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (!pkt || pkt->n_rows < 2 || pkt->n_rows > K31_MAX_TOK || pkt->slot_id < 0) {
        ++state.stats.rejected_shape;
        return;
    }
    if (pkt->owner_tid != k31_owner_tid()) {
        ++state.stats.rejected_tid;
        return;
    }
    if (pkt->process_nonce == 0 || (state.process_nonce && pkt->process_nonce != state.process_nonce) ||
        pkt->verify_gen <= state.last_gen || state.active.load(std::memory_order_relaxed)) {
        ++state.stats.rejected_stale;
        return;
    }
    float prev = 1.0f;
    for (int t = 0; t < pkt->n_rows; ++t) {
        const float cum = pkt->cum_prob[t], step = pkt->step_prob[t];
        if (!(cum >= 0.0f && cum <= prev && step >= 0.0f && step <= 1.0f) ||
            (t == 0 && (cum != 1.0f || step != 1.0f))) {
            ++state.stats.rejected_shape;
            return;
        }
        prev = cum;
    }
    state.process_nonce = pkt->process_nonce;
    state.last_gen = pkt->verify_gen;
    state.packet = *pkt;
    state.layers.reset();
    ++state.stats.published;
    state.active.store(true, std::memory_order_release);
}

extern "C" void k31_strata_clear_draft_conf(uint64_t process_nonce, int32_t slot_id) {
    auto& state = k31_conf;
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (state.active.load(std::memory_order_relaxed) && state.process_nonce == process_nonce &&
        state.packet.slot_id == slot_id && state.packet.owner_tid == k31_owner_tid()) {
        static const bool log_stats = [] {
            const char* value = std::getenv("K31_STRATA_DRAFT_CONF_STATS");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (log_stats) {
            fprintf(stderr, "[K31-Strata v12] draft confidence verify_gen=%llu slot=%d tid=%u rows=%d layers=%zu "
                            "published=%llu layer_consumed=%llu complete_92l_steps=%llu "
                            "rejected_disabled=%llu rejected_tid=%llu rejected_shape=%llu rejected_stale=%llu\n",
                    (unsigned long long)state.packet.verify_gen, state.packet.slot_id, state.packet.owner_tid,
                    state.packet.n_rows, state.layers.count(), (unsigned long long)state.stats.published,
                    (unsigned long long)state.stats.layer_consumed, (unsigned long long)state.stats.complete_92l_steps,
                    (unsigned long long)state.stats.rejected_disabled, (unsigned long long)state.stats.rejected_tid,
                    (unsigned long long)state.stats.rejected_shape, (unsigned long long)state.stats.rejected_stale);
        }
        state.active.store(false, std::memory_order_release);
        state.packet = {};
        state.layers.reset();
    }
}

extern "C" void k31_strata_get_draft_conf_stats(k31_draft_conf_stats* out) {
    if (!out) return;
    const std::lock_guard<std::mutex> lock(k31_conf.mutex);
    *out = k31_conf.stats;
}

static bool k31_verify_confidence(bool enabled, int il, int rows, k31_draft_conf_packet& packet) {
    auto& state = k31_conf;
    if (!state.active.load(std::memory_order_acquire)) return false;
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.active.load(std::memory_order_relaxed)) return false;
    if (!enabled) {
        ++state.stats.rejected_disabled;
        return false;
    }
    if (state.packet.owner_tid != k31_owner_tid()) {
        ++state.stats.rejected_tid;
        return false;
    }
    if (state.packet.n_rows != rows || il < 1 || il > K31_MOE_LAYERS) {
        ++state.stats.rejected_shape;
        return false;
    }
    if (state.packet.process_nonce != state.process_nonce || state.packet.verify_gen != state.last_gen ||
        state.layers.test(il - 1)) {
        ++state.stats.rejected_stale;
        return false;
    }
    packet = state.packet;
    state.layers.set(il - 1);
    ++state.stats.layer_consumed;
    if (state.layers.all()) ++state.stats.complete_92l_steps;
    return true;
}

static int k31_conf_stripe_cap(int stripes) {
    return std::min(stripes, std::max(2, stripes / 2));
}

static std::vector<int> k31_seed_hits_per_byte(const uint32_t* hits, const size_t* bytes, int count,
                                               int quota, size_t budget) {
    std::vector<int> order(count);
    for (int e = 0; e < count; ++e) order[e] = e;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const auto left = double(hits[a]) * bytes[b];
        const auto right = double(hits[b]) * bytes[a];
        return left != right ? left > right : a < b;
    });
    std::vector<int> seeds;
    seeds.reserve(quota);
    for (int e : order) {
        if (int(seeds.size()) == quota) break;
        if (bytes[e] > budget) continue;
        budget -= bytes[e];
        seeds.push_back(e);
    }
    return seeds;
}

alignas(64) static uint64_t g_strata_iq2_signed_lut[256 * 128];
__constant__ uint64_t c_strata_iq2xxs_grid[256];
__constant__ uint32_t c_strata_ksigns_mask32[256];

static inline float strata_fp16_to_fp32(uint16_t h) { return _cvtsh_ss(h); }
static inline float strata_hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// ============================================================================
// < 1 ULP AVX2 FMA Vectorized exp / sigmoid / tanh (replaces 9,216 scalar libm calls/expert!)
// ============================================================================
static inline __m256 strata_fast_exp_avx2(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-87.3f), _mm256_min_ps(_mm256_set1_ps(88.3f), x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1    = _mm256_set1_ps(0.693359375f);
    const __m256 c2    = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, c1, x);
    x = _mm256_fnmadd_ps(fx, c2, x);

    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));

    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

static inline __m256 strata_fast_sigmoid_avx2(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 en = strata_fast_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), x));
    return _mm256_div_ps(one, _mm256_add_ps(one, en));
}

static inline __m256 strata_fast_tanh_avx2(__m256 x) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 ax = _mm256_andnot_ps(sign_mask, x);
    const __m256 sgn = _mm256_and_ps(sign_mask, x);
    // [7/6] Pade rational for |x| <= 2.5 (< 0.1 ULP, zero cancellation at 0)
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 num = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(1.0f), x2, _mm256_set1_ps(378.0f)), x2, _mm256_set1_ps(17325.0f)), x2, _mm256_set1_ps(135135.0f));
    __m256 den = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(28.0f), x2, _mm256_set1_ps(3150.0f)), x2, _mm256_set1_ps(62370.0f)), x2, _mm256_set1_ps(135135.0f));
    __m256 pade = _mm256_mul_ps(x, _mm256_div_ps(num, den));
    // Exact 1 - 2/(exp(2|x|) + 1) for |x| > 2.5 (< 1 ULP, clamped cleanly to +-1)
    __m256 e2x = strata_fast_exp_avx2(_mm256_mul_ps(_mm256_set1_ps(2.0f), _mm256_min_ps(ax, _mm256_set1_ps(12.0f))));
    __m256 large = _mm256_or_ps(sgn, _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e2x, _mm256_set1_ps(1.0f)))));
    return _mm256_blendv_ps(pade, large, _mm256_cmp_ps(ax, _mm256_set1_ps(2.5f), _CMP_GT_OQ));
}

// Non-temporal AVX2 streaming copy into 32B/64B-aligned pinned host memory (fallback path only)
static inline void strata_nt_memcpy_avx2(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t len) {
    size_t i = 0;
    while (i < len && (((uintptr_t)(dst + i)) & 31u) != 0) {
        dst[i] = src[i];
        ++i;
    }
    for (; i + 128 <= len; i += 128) {
        __m256i v0 = _mm256_loadu_si256((const __m256i*)(src + i + 0));
        __m256i v1 = _mm256_loadu_si256((const __m256i*)(src + i + 32));
        __m256i v2 = _mm256_loadu_si256((const __m256i*)(src + i + 64));
        __m256i v3 = _mm256_loadu_si256((const __m256i*)(src + i + 96));
        _mm256_stream_si256((__m256i*)(dst + i + 0),  v0);
        _mm256_stream_si256((__m256i*)(dst + i + 32), v1);
        _mm256_stream_si256((__m256i*)(dst + i + 64), v2);
        _mm256_stream_si256((__m256i*)(dst + i + 96), v3);
    }
    for (; i < len; ++i) {
        dst[i] = src[i];
    }
    _mm_sfence();
}

// ============================================================================
// GPU Kernel 1: Batched Single-Launch IQ2_XXS Repacker (repacks M promoted experts in 1 launch!)
// ============================================================================
struct RepackPair { int stg_idx; int dst_slot; };

__global__ void strata_repack_batch_kernel(const uint8_t* __restrict__ raw_stage_base,
                                           uint8_t* __restrict__ arena_base,
                                           const RepackPair* __restrict__ pairs,
                                           int n_pairs) {
    const int pair_mat = blockIdx.y; // 0 .. 3*n_pairs - 1
    const int p_idx    = pair_mat / 3;
    const int m_idx    = pair_mat % 3;
    if (p_idx >= n_pairs) return;

    const RepackPair pr = pairs[p_idx];
    const size_t mat_off = (m_idx == 0) ? 0 : ((m_idx == 1) ? K31_GATE_BYTES : (K31_GATE_BYTES + K31_UP_BYTES));
    const int rows = (m_idx < 2) ? K31_INTER : K31_DIM;
    const int nb   = (m_idx < 2) ? (K31_DIM / 256) : (K31_INTER / 256);
    const int total_blks = rows * nb;

    const uint8_t* src_raw = raw_stage_base + (size_t)pr.stg_idx * K31_EXP_BYTES + mat_off;
    uint8_t*       dst_rep = arena_base     + (size_t)pr.dst_slot * K31_EXP_BYTES + mat_off;
    uint16_t*      d_dst   = (uint16_t*)(dst_rep + (size_t)total_blks * 64);

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_blks; idx += blockDim.x * gridDim.x) {
        const uint16_t* s16 = (const uint16_t*)(src_raw + (size_t)idx * 66);
        d_dst[idx] = __ldg(s16);
        uint32_t* d32 = (uint32_t*)(dst_rep + (size_t)idx * 64);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint32_t lo = __ldg(s16 + 1 + 2 * k + 0);
            uint32_t hi = __ldg(s16 + 1 + 2 * k + 1);
            d32[k] = lo | (hi << 16);
        }
    }
}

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

// Default-off MXFP4 Down projection launcher (active only when K31_STRATA_MIXED_DOWN_FORMAT=mxfp4
// and layer >= start_layer). Instantiates W in {1, 3, 5, 7} x ExactSum in {false, true}.
// Handles n_tok in [1, 8] without modifying Gate/Up or routing; for n_tok == 8, executes a
// primary W=7 pass for tokens 0..6 plus a W=1 tail pass for token 7.
template <bool ExactSum>
static inline void launch_mxfp4_down_exact(const uint8_t* d_mxfp4_arena,
                                           const int* d_slot_ids,
                                           const int* d_tok_map,
                                           const int* d_tok7_map,
                                           int n_exp,
                                           const float* d_act,
                                           int n_tok,
                                           float* d_out,
                                           const int* d_exp_stripes,
                                           unsigned long long* d_out_fix,
                                           cudaStream_t stream) {
    if (n_exp <= 0 || n_tok <= 0 || n_tok > K31_MAX_TOK) return;
    const dim3 grid((K31_DIM + 3) / 4, n_exp);
    const int primary_w = k31_mxfp4_sidecar::mxfp4_primary_width(n_tok);
    if (primary_w == 1) {
        k31_mxfp4_down::k31_mxfp4_down_gemv_kernel<1, ExactSum><<<grid, 128, 0, stream>>>(
            d_mxfp4_arena, k31_mxfp4_down::kDownMxfp4Bytes, 0, d_slot_ids, d_tok_map,
            n_exp, K31_DIM, K31_INTER, d_act, true, n_tok, true, d_out,
            d_exp_stripes, nullptr, d_out_fix);
    } else if (primary_w == 3) {
        k31_mxfp4_down::k31_mxfp4_down_gemv_kernel<3, ExactSum><<<grid, 128, 0, stream>>>(
            d_mxfp4_arena, k31_mxfp4_down::kDownMxfp4Bytes, 0, d_slot_ids, d_tok_map,
            n_exp, K31_DIM, K31_INTER, d_act, true, n_tok, true, d_out,
            d_exp_stripes, nullptr, d_out_fix);
    } else if (primary_w == 5) {
        k31_mxfp4_down::k31_mxfp4_down_gemv_kernel<5, ExactSum><<<grid, 128, 0, stream>>>(
            d_mxfp4_arena, k31_mxfp4_down::kDownMxfp4Bytes, 0, d_slot_ids, d_tok_map,
            n_exp, K31_DIM, K31_INTER, d_act, true, n_tok, true, d_out,
            d_exp_stripes, nullptr, d_out_fix);
    } else {
        k31_mxfp4_down::k31_mxfp4_down_gemv_kernel<7, ExactSum><<<grid, 128, 0, stream>>>(
            d_mxfp4_arena, k31_mxfp4_down::kDownMxfp4Bytes, 0, d_slot_ids, d_tok_map,
            n_exp, K31_DIM, K31_INTER, d_act, true, n_tok, true, d_out,
            d_exp_stripes, nullptr, d_out_fix);
        if (k31_mxfp4_sidecar::mxfp4_needs_tok7_tail(n_tok)) {
            const int* tail_tmap = d_tok_map ? (d_tok_map + 7) : d_tok7_map;
            k31_mxfp4_down::k31_mxfp4_down_gemv_kernel<1, ExactSum><<<grid, 128, 0, stream>>>(
                d_mxfp4_arena, k31_mxfp4_down::kDownMxfp4Bytes, 0, d_slot_ids, tail_tmap,
                n_exp, K31_DIM, K31_INTER, d_act + static_cast<size_t>(7) * K31_INTER,
                true, n_tok, true, d_out, d_exp_stripes, nullptr, d_out_fix);
        }
    }
}

static inline void launch_mxfp4_down_dispatch(const uint8_t* d_mxfp4_arena,
                                              const int* d_slot_ids,
                                              const int* d_tok_map,
                                              const int* d_tok7_map,
                                              int n_exp,
                                              const float* d_act,
                                              int n_tok,
                                              float* d_out,
                                              const int* d_exp_stripes,
                                              unsigned long long* d_out_fix,
                                              cudaStream_t stream) {
    if (d_out_fix != nullptr) {
        launch_mxfp4_down_exact<true>(d_mxfp4_arena, d_slot_ids, d_tok_map, d_tok7_map,
                                      n_exp, d_act, n_tok, d_out, d_exp_stripes, d_out_fix, stream);
    } else {
        launch_mxfp4_down_exact<false>(d_mxfp4_arena, d_slot_ids, d_tok_map, d_tok7_map,
                                       n_exp, d_act, n_tok, d_out, d_exp_stripes, nullptr, stream);
    }
}

static inline void strata_cpu_down_mxfp4(const uint8_t* mat,
                                         int exp_s,
                                         int d0,
                                         int d1,
                                         const float* h_buf,
                                         int m_tok,
                                         float* dn_buf) {
    const int n_sb = std::clamp(exp_s, 0, k31_mxfp4_down::kDownSuperBlocksPerRow) *
                     k31_mxfp4_down::kSuperBlockSubBlocks;
    for (int m = 0; m < m_tok; ++m) {
        const float* xm = h_buf + static_cast<size_t>(m) * K31_INTER;
        float* ym = dn_buf + static_cast<size_t>(m) * K31_DIM;
        for (int r = d0; r < d1; ++r) {
            const uint8_t* row_ptr = mat + static_cast<size_t>(r) * k31_mxfp4_down::kDownMxfp4RowBytes;
            const uint8_t* qs = row_ptr;
            const uint8_t* scales = row_ptr + k31_mxfp4_down::kDownMxfp4RowCodeBytes;
            float acc = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                const float scale = k31_mxfp4_down::ue8m0_to_f32(scales[sb]);
                const uint8_t* sq = qs + static_cast<size_t>(sb) * k31_mxfp4_down::kSubBlockCodeBytes;
                const float* sx = xm + static_cast<size_t>(sb) * k31_mxfp4_down::kSubBlockElems;
                float sub_dot = 0.0f;
                for (int b = 0; b < static_cast<int>(k31_mxfp4_down::kSubBlockCodeBytes); ++b) {
                    const uint8_t packed = sq[b];
                    sub_dot += k31_mxfp4_down::e2m1_to_f32(packed & 0x0Fu) * sx[2 * b + 0] +
                               k31_mxfp4_down::e2m1_to_f32((packed >> 4) & 0x0Fu) * sx[2 * b + 1];
                }
                acc += sub_dot * scale;
            }
            ym[r] = acc;
        }
    }
}

// ============================================================================
// GPU Kernel 3: Fast 256-Wide Block Q8 Quantize of Pre-Weighted SiTU Activations
// ============================================================================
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

__global__ void strata_vec_add_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        dst[i] += src[i];
    }
}

// ============================================================================
// Zen 3 AVX2 + 3-Cycle Hardware BMI2 _pdep_u64 CPU Expert Kernels
// ============================================================================
static void strata_quantize_act_avx2(const float* x, int n_tok, int cols, int8_t* q_out, float* d_out) {
    const int n_blk = cols >> 8;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int t = 0; t < n_tok; ++t) {
        const float* xt = x + (size_t)t * cols;
        for (int b = 0; b < n_blk; ++b) {
            const float* xb = xt + b * 256;
            __m256 vmax = _mm256_setzero_ps();
            for (int i = 0; i < 256; i += 8) vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i)));
            __m128 hi = _mm256_extractf128_ps(vmax, 1);
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            float amax = _mm_cvtss_f32(m4), d = amax / 127.0f, id = (d > 0.f) ? (1.f / d) : 0.f;
            d_out[t * n_blk + b] = d;
            __m256 vid = _mm256_set1_ps(id);
            int8_t* qb = q_out + (size_t)t * cols + b * 256;
            for (int i = 0; i < 256; i += 32) {
                __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 0),  vid));
                __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 8),  vid));
                __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 16), vid));
                __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 24), vid));
                __m256i pb = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
                _mm256_storeu_si256((__m256i*)(qb + i), _mm256_permutevar8x32_epi32(pb, perm_idx));
            }
        }
    }
}

static void strata_situ_avx2(const float* g_in, const float* u_in, float wt,
                             float situ_beta, float situ_lin_beta,
                             int r_beg, int r_end, float* h_out) {
    const __m256 vwt       = _mm256_set1_ps(wt);
    const __m256 vbeta     = _mm256_set1_ps(situ_beta);
    const __m256 vinv_beta = _mm256_set1_ps(1.0f / situ_beta);
    const bool   has_lin   = (situ_lin_beta > 0.0f);
    const __m256 vlin      = _mm256_set1_ps(situ_lin_beta);
    const __m256 vinv_lin  = has_lin ? _mm256_set1_ps(1.0f / situ_lin_beta) : _mm256_setzero_ps();

    int r = r_beg;
    for (; r + 8 <= r_end; r += 8) {
        __m256 gv  = _mm256_loadu_ps(g_in + r);
        __m256 uv  = _mm256_loadu_ps(u_in + r);
        __m256 tg  = strata_fast_tanh_avx2(_mm256_mul_ps(gv, vinv_beta));
        __m256 sg  = strata_fast_sigmoid_avx2(gv);
        __m256 act = _mm256_mul_ps(_mm256_mul_ps(vbeta, tg), sg);
        if (has_lin) {
            uv = _mm256_mul_ps(vlin, strata_fast_tanh_avx2(_mm256_mul_ps(uv, vinv_lin)));
        }
        _mm256_storeu_ps(h_out + r, _mm256_mul_ps(vwt, _mm256_mul_ps(act, uv)));
    }
    for (; r < r_end; ++r) {
        float gv = g_in[r], uv = u_in[r];
        float a = situ_beta * std::tanh(gv / situ_beta) * (1.0f / (1.0f + std::exp(-gv)));
        if (has_lin) uv = situ_lin_beta * std::tanh(uv / situ_lin_beta);
        h_out[r] = wt * a * uv;
    }
}

static inline void strata_vec_acc_avx2(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

static void strata_cpu_matvec_raw_iq2(const uint8_t* w_raw, int r_beg, int r_end, int cols,
                                      const int8_t* xq, const float* xd, int n_tok,
                                      float* out, int out_stride, bool accumulate, bool use_pdep,
                                      bool nta_prefetch = false) {
    const int n_blk = cols >> 8;
    const size_t rb = (size_t)n_blk * 66;
    const uint64_t* sg_t = g_strata_iq2_signed_lut;

    for (int r = r_beg; r < r_end; ++r) {
        const uint8_t* rp = w_raw + (size_t)r * rb;
        if (r + 2 < r_end) {
            if (nta_prefetch) {
                _mm_prefetch((const char*)(rp + 2 * rb), _MM_HINT_NTA);
            } else {
                _mm_prefetch((const char*)(rp + 2 * rb), _MM_HINT_T0);
            }
        }
        __m256 acc[K31_MAX_TOK];
        for (int j = 0; j < n_tok; ++j) acc[j] = _mm256_setzero_ps();

        for (int blk = 0; blk < n_blk; ++blk) {
            const uint8_t* p = rp + 66 * blk;
            __m256i tot[K31_MAX_TOK];
            for (int j = 0; j < n_tok; ++j) tot[j] = _mm256_setzero_si256();

            #ifdef __CUDA_ARCH__
            #pragma unroll
            #endif
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t g32, sg32;
                std::memcpy(&g32,  p + 2 + 8 * ib, 4);
                std::memcpy(&sg32, p + 6 + 8 * ib, 4);
                __m256i aw, wv;
                if (use_pdep) {
                    // Zen 3 BMI2 compact 2.1 KiB L1d-resident decode (avoids 256 KiB signed-LUT L1d/L2 thrashing across 24 threads!)
                    aw = _mm256_set_epi64x(
                        (int64_t)K31_IQ2XXS_GRID[(g32 >> 24) & 255u],
                        (int64_t)K31_IQ2XXS_GRID[(g32 >> 16) & 255u],
                        (int64_t)K31_IQ2XXS_GRID[(g32 >>  8) & 255u],
                        (int64_t)K31_IQ2XXS_GRID[(g32 >>  0) & 255u]);
                    const __m256i neg = _mm256_set_epi64x(
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >> 21) & 127u], 0x8080808080808080ULL),
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >> 14) & 127u], 0x8080808080808080ULL),
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >>  7) & 127u], 0x8080808080808080ULL),
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >>  0) & 127u], 0x8080808080808080ULL));
                    wv = _mm256_blendv_epi8(aw, _mm256_sub_epi8(_mm256_setzero_si256(), aw), neg);
                } else {
                    uint64_t g = g32, sg = sg32;
                    uint64_t ix = (((g >> 0) & 255ULL) << 7)   | (((sg >> 0) & 127ULL) << 0)  |
                                  (((g >> 8) & 255ULL) << 23)  | (((sg >> 7) & 127ULL) << 16) |
                                  (((g >> 16) & 255ULL) << 39) | (((sg >> 14) & 127ULL) << 32)|
                                  (((g >> 24) & 255ULL) << 55) | (((sg >> 21) & 127ULL) << 48);
                    __m128i lo = _mm_set_epi64x((int64_t)sg_t[(uint16_t)(ix >> 16)], (int64_t)sg_t[(uint16_t)(ix >> 0)]);
                    __m128i hi = _mm_set_epi64x((int64_t)sg_t[(uint16_t)(ix >> 48)], (int64_t)sg_t[(uint16_t)(ix >> 32)]);
                    wv = _mm256_set_m128i(hi, lo);
                    aw = _mm256_abs_epi8(wv);
                }
                __m256i ls = _mm256_set1_epi16((int16_t)(2 * (sg32 >> 28) + 1));

                for (int j = 0; j < n_tok; ++j) {
                    __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + (size_t)j * cols + 256 * blk + 32 * ib));
                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wv)), ls));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            __m256 dw = _mm256_set1_ps(strata_fp16_to_fp32(dh) * 0.125f);
            for (int j = 0; j < n_tok; ++j) {
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_mul_ps(dw, _mm256_set1_ps(xd[j * n_blk + blk])), acc[j]);
            }
        }
        if (accumulate) {
            for (int j = 0; j < n_tok; ++j) out[(size_t)j * out_stride + r] += strata_hsum256_ps(acc[j]);
        } else {
            for (int j = 0; j < n_tok; ++j) out[(size_t)j * out_stride + r] = strata_hsum256_ps(acc[j]);
        }
    }
}

// ============================================================================
// v10 Pillar #1: Option 1A Matrix-Local Swizzler & Swizzled AVX2/BMI2 Matvec
//   Matrix format (2,838,528 B): [43,008 x 64-byte payload | 43,008 x 2-byte FP16 scale]
//   Byte-for-byte identical to hot VRAM cache (d_arena)!
// ============================================================================
static inline void strata_swizzle_matrix_opt1a_slice(uint8_t* __restrict__ dst_rep,
                                                     const uint8_t* __restrict__ src_raw,
                                                     int b_beg, int b_end) {
    uint16_t* d_dst = reinterpret_cast<uint16_t*>(dst_rep + (size_t)K31_MAT_BLKS * 64);
    for (int idx = b_beg; idx < b_end; ++idx) {
        const uint8_t* s = src_raw + (size_t)idx * 66;
        uint16_t dh;
        std::memcpy(&dh, s, 2);
        d_dst[idx] = dh;
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 2));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 34));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_rep + (size_t)idx * 64 + 0),  v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_rep + (size_t)idx * 64 + 32), v1);
    }
}

static void strata_cpu_matvec_swizzled_opt1a(const uint8_t* w_swiz, int total_rows, int r_beg, int r_end, int cols,
                                             const int8_t* xq, const float* xd, int n_tok,
                                             float* out, int out_stride, int out_row_base,
                                             bool accumulate, bool use_pdep, bool nta_prefetch = false,
                                             int xq_stride = 0, int xd_stride = 0) {
    const int n_blk = cols >> 8;
    const size_t xq_st = (xq_stride > 0) ? (size_t)xq_stride : (size_t)cols;
    const int    xd_st = (xd_stride > 0) ? xd_stride : n_blk;
    const size_t rb = (size_t)n_blk * 64;
    const uint16_t* d_tab = reinterpret_cast<const uint16_t*>(w_swiz + (size_t)total_rows * rb);
    const uint64_t* sg_t  = g_strata_iq2_signed_lut;

    for (int r = r_beg; r < r_end; ++r) {
        const uint8_t*  rp = w_swiz + (size_t)r * rb;
        const uint16_t* dp = d_tab  + (size_t)r * n_blk;
        if (r + 2 < r_end) {
            if (nta_prefetch) {
                _mm_prefetch((const char*)(rp + 2 * rb), _MM_HINT_NTA);
            } else {
                _mm_prefetch((const char*)(rp + 2 * rb), _MM_HINT_T0);
            }
        }
        __m256 acc[K31_MAX_TOK];
        for (int j = 0; j < n_tok; ++j) acc[j] = _mm256_setzero_ps();

        for (int blk = 0; blk < n_blk; ++blk) {
            const uint8_t* p = rp + 64 * blk;
            __m256i tot[K31_MAX_TOK];
            for (int j = 0; j < n_tok; ++j) tot[j] = _mm256_setzero_si256();

            for (int ib = 0; ib < 8; ++ib) {
                uint32_t g32, sg32;
                std::memcpy(&g32,  p + 8 * ib + 0, 4);
                std::memcpy(&sg32, p + 8 * ib + 4, 4);
                __m256i aw, wv;
                if (use_pdep) {
                    // Zen 3 BMI2 compact 2.1 KiB L1d-resident decode (avoids 256 KiB signed-LUT L1d/L2 thrashing across 24 threads!)
                    aw = _mm256_set_epi64x(
                        (int64_t)K31_IQ2XXS_GRID[(g32 >> 24) & 255u],
                        (int64_t)K31_IQ2XXS_GRID[(g32 >> 16) & 255u],
                        (int64_t)K31_IQ2XXS_GRID[(g32 >>  8) & 255u],
                        (int64_t)K31_IQ2XXS_GRID[(g32 >>  0) & 255u]);
                    const __m256i neg = _mm256_set_epi64x(
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >> 21) & 127u], 0x8080808080808080ULL),
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >> 14) & 127u], 0x8080808080808080ULL),
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >>  7) & 127u], 0x8080808080808080ULL),
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >>  0) & 127u], 0x8080808080808080ULL));
                    wv = _mm256_blendv_epi8(aw, _mm256_sub_epi8(_mm256_setzero_si256(), aw), neg);
                } else {
                    uint64_t g = g32, sg = sg32;
                    uint64_t ix = (((g >> 0) & 255ULL) << 7)   | (((sg >> 0) & 127ULL) << 0)  |
                                  (((g >> 8) & 255ULL) << 23)  | (((sg >> 7) & 127ULL) << 16) |
                                  (((g >> 16) & 255ULL) << 39) | (((sg >> 14) & 127ULL) << 32)|
                                  (((g >> 24) & 255ULL) << 55) | (((sg >> 21) & 127ULL) << 48);
                    __m128i lo = _mm_set_epi64x((int64_t)sg_t[(uint16_t)(ix >> 16)], (int64_t)sg_t[(uint16_t)(ix >> 0)]);
                    __m128i hi = _mm_set_epi64x((int64_t)sg_t[(uint16_t)(ix >> 48)], (int64_t)sg_t[(uint16_t)(ix >> 32)]);
                    wv = _mm256_set_m128i(hi, lo);
                    aw = _mm256_abs_epi8(wv);
                }
                __m256i ls = _mm256_set1_epi16((int16_t)(2 * (sg32 >> 28) + 1));

                for (int j = 0; j < n_tok; ++j) {
                    __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + (size_t)j * xq_st + 256 * blk + 32 * ib));
                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wv)), ls));
                }
            }
            const uint16_t dh = dp[blk];
            __m256 dw = _mm256_set1_ps(strata_fp16_to_fp32(dh) * 0.125f);
            for (int j = 0; j < n_tok; ++j) {
                acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]), _mm256_mul_ps(dw, _mm256_set1_ps(xd[j * xd_st + blk])), acc[j]);
            }
        }
        const int out_r = r - out_row_base;
        if (accumulate) {
            for (int j = 0; j < n_tok; ++j) out[(size_t)j * out_stride + out_r] += strata_hsum256_ps(acc[j]);
        } else {
            for (int j = 0; j < n_tok; ++j) out[(size_t)j * out_stride + out_r] = strata_hsum256_ps(acc[j]);
        }
    }
}

// One 256-value down stripe. Only integer accumulators stay live during decode.
// The conversion, FP32 scale multiply, FMA from zero and horizontal sum match
// strata_cpu_matvec_swizzled_opt1a with cols=256 exactly.
template<int M>
static void strata_cpu_down_stripe(const uint8_t* w_swiz, int r_beg, int r_end,
                                   const int8_t* xq, const float* xd, float* out,
                                   bool accumulate, bool use_pdep, bool nta_prefetch) {
    const uint16_t* d_tab = reinterpret_cast<const uint16_t*>(w_swiz + (size_t)K31_DIM * 64);
    const uint64_t* sg_t = g_strata_iq2_signed_lut;
    for (int r = r_beg; r < r_end; ++r) {
        const uint8_t* p = w_swiz + (size_t)r * 64;
        if (r + 2 < r_end) {
            if (nta_prefetch) _mm_prefetch((const char*)(p + 128), _MM_HINT_NTA);
            else              _mm_prefetch((const char*)(p + 128), _MM_HINT_T0);
        }
        __m256i tot[M];
        for (int j = 0; j < M; ++j) tot[j] = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ++ib) {
                uint32_t g32, sg32;
                std::memcpy(&g32,  p + 8 * ib + 0, 4);
                std::memcpy(&sg32, p + 8 * ib + 4, 4);
                __m256i aw, wv;
                if (use_pdep) {
                    // Zen 3 BMI2 compact 2.1 KiB L1d-resident decode (avoids 256 KiB signed-LUT L1d/L2 thrashing across 24 threads!)
                    aw = _mm256_set_epi64x(
                        (int64_t)K31_IQ2XXS_GRID[(g32 >> 24) & 255u],
                        (int64_t)K31_IQ2XXS_GRID[(g32 >> 16) & 255u],
                        (int64_t)K31_IQ2XXS_GRID[(g32 >>  8) & 255u],
                        (int64_t)K31_IQ2XXS_GRID[(g32 >>  0) & 255u]);
                    const __m256i neg = _mm256_set_epi64x(
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >> 21) & 127u], 0x8080808080808080ULL),
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >> 14) & 127u], 0x8080808080808080ULL),
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >>  7) & 127u], 0x8080808080808080ULL),
                        (int64_t)_pdep_u64((uint64_t)K31_KSIGNS_IQ2XS[(sg32 >>  0) & 127u], 0x8080808080808080ULL));
                    wv = _mm256_blendv_epi8(aw, _mm256_sub_epi8(_mm256_setzero_si256(), aw), neg);
                } else {
                    uint64_t g = g32, sg = sg32;
                    uint64_t ix = (((g >> 0) & 255ULL) << 7)   | (((sg >> 0) & 127ULL) << 0)  |
                                  (((g >> 8) & 255ULL) << 23)  | (((sg >> 7) & 127ULL) << 16) |
                                  (((g >> 16) & 255ULL) << 39) | (((sg >> 14) & 127ULL) << 32)|
                                  (((g >> 24) & 255ULL) << 55) | (((sg >> 21) & 127ULL) << 48);
                    __m128i lo = _mm_set_epi64x((int64_t)sg_t[(uint16_t)(ix >> 16)], (int64_t)sg_t[(uint16_t)(ix >> 0)]);
                    __m128i hi = _mm_set_epi64x((int64_t)sg_t[(uint16_t)(ix >> 48)], (int64_t)sg_t[(uint16_t)(ix >> 32)]);
                    wv = _mm256_set_m128i(hi, lo);
                    aw = _mm256_abs_epi8(wv);
                }
                __m256i ls = _mm256_set1_epi16((int16_t)(2 * (sg32 >> 28) + 1));

                for (int j = 0; j < M; ++j) {
                    __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + (size_t)j * K31_INTER + 32 * ib));
                    tot[j] = _mm256_add_epi32(tot[j], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(xv, wv)), ls));
                }
        }
        const __m256 dw = _mm256_set1_ps(strata_fp16_to_fp32(d_tab[r]) * 0.125f);
        for (int j = 0; j < M; ++j) {
            const __m256 acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot[j]),
                _mm256_mul_ps(dw, _mm256_set1_ps(xd[j * (K31_INTER / 256)])), _mm256_setzero_ps());
            const float v = strata_hsum256_ps(acc);
            if (accumulate) out[(size_t)j * K31_DIM + r] += v;
            else            out[(size_t)j * K31_DIM + r]  = v;
        }
    }
}

template<int M>
static void strata_cpu_down_matryoshka_m(const uint8_t* gp, const uint8_t* up, const uint8_t* dp,
                                         int stripes, int d0, int d1, const int8_t* hq,
                                         const float* hd, float* out, bool pdep, bool nta) {
    for (int sb = 0; sb < stripes; ++sb) {
        const uint8_t* slab = (sb < 4) ? gp : ((sb < 8) ? up : dp);
        const uint8_t* sd = slab + (size_t)(sb & 3) * K31_STRIPE_BYTES + 2ULL * K31_STRIPE_SUBMAT_BYTES;
        strata_cpu_down_stripe<M>(sd, d0, d1, hq + sb * 256, hd + sb, out, sb > 0, pdep, nta);
    }
}

static void strata_cpu_down_matryoshka(const uint8_t* gp, const uint8_t* up, const uint8_t* dp,
                                      int stripes, int d0, int d1, const int8_t* hq,
                                      const float* hd, int m_tok, float* out, bool pdep, bool nta) {
    // Preserve 3072-byte activation and 12-FP32-scale token strides.
    static_assert(K31_MAX_TOK == 8 && K31_INTER == 3072, "cold stripe dispatch geometry");
    switch (m_tok) {
        case 1: strata_cpu_down_matryoshka_m<1>(gp, up, dp, stripes, d0, d1, hq, hd, out, pdep, nta); break;
        case 2: strata_cpu_down_matryoshka_m<2>(gp, up, dp, stripes, d0, d1, hq, hd, out, pdep, nta); break;
        case 3: strata_cpu_down_matryoshka_m<3>(gp, up, dp, stripes, d0, d1, hq, hd, out, pdep, nta); break;
        case 4: strata_cpu_down_matryoshka_m<4>(gp, up, dp, stripes, d0, d1, hq, hd, out, pdep, nta); break;
        case 5: strata_cpu_down_matryoshka_m<5>(gp, up, dp, stripes, d0, d1, hq, hd, out, pdep, nta); break;
        case 6: strata_cpu_down_matryoshka_m<6>(gp, up, dp, stripes, d0, d1, hq, hd, out, pdep, nta); break;
        case 7: strata_cpu_down_matryoshka_m<7>(gp, up, dp, stripes, d0, d1, hq, hd, out, pdep, nta); break;
        case 8: strata_cpu_down_matryoshka_m<8>(gp, up, dp, stripes, d0, d1, hq, hd, out, pdep, nta); break;
        default: std::abort();
    }
}

// ============================================================================
// Dedicated N-Worker Lock-Free Per-Physical-Core Pinned Spin-Worker Pool (v9)
//   - Spawns all N dedicated workers [0..N-1] pinned permanently to physical cores
//     so the llama.cpp caller thread stays on its own core (28..31) with ZERO
//     pthread_setaffinity_np syscalls and ZERO Team-0 barrier delay!
//   - Supports start_async() + join_async() so all 28 Zen 3 cores execute CPU
//     cold experts concurrently while the caller thread enqueues 4-GPU CUDA work!
// ============================================================================
class PinnedSpinPool {
public:
    using TaskFn = void (*)(int tid, int nth, void* ctx);

    static inline uint64_t now_ns() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static std::vector<int> parse_cpu_list_str(const char* s) {
        std::vector<int> out;
        if (!s) return out;
        const char* p = s;
        while (*p) {
            while (*p && (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n' || *p == '\r')) ++p;
            if (!*p || *p < '0' || *p > '9') break;
            char* end1 = nullptr;
            long a = std::strtol(p, &end1, 10);
            p = end1;
            long b = a;
            if (*p == '-') {
                ++p;
                char* end2 = nullptr;
                b = std::strtol(p, &end2, 10);
                p = end2;
            }
            for (long c = a; c <= b; ++c) {
                if (c >= 0 && c < CPU_SETSIZE) out.push_back((int)c);
            }
        }
        return out;
    }

    static std::vector<int> read_cpu_list_file(const char* path) {
        FILE* f = std::fopen(path, "r");
        if (!f) return {};
        char buf[4096] = {0};
        size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        buf[n] = '\0';
        return parse_cpu_list_str(buf);
    }

    static int physical_core_leader(int cpu) {
        char path[160];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        auto sibs = read_cpu_list_file(path);
        if (sibs.empty()) return cpu;
        int mn = sibs[0];
        for (int s : sibs) mn = std::min(mn, s);
        return mn;
    }

    static int cpu_l3_cache_id(int cpu) {
        char path[160];
        int pkg = 0;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        if (FILE* fp = std::fopen(path, "r")) {
            if (std::fscanf(fp, "%d", &pkg) != 1 || pkg < 0) pkg = 0;
            std::fclose(fp);
        }
        int l3 = 0;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/id", cpu);
        if (FILE* f = std::fopen(path, "r")) {
            if (std::fscanf(f, "%d", &l3) != 1 || l3 < 0) l3 = 0;
            std::fclose(f);
            return (pkg << 16) | (l3 & 0xFFFF);
        }
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/die_id", cpu);
        if (FILE* f2 = std::fopen(path, "r")) {
            if (std::fscanf(f2, "%d", &l3) != 1 || l3 < 0) l3 = 0;
            std::fclose(f2);
            return (pkg << 16) | (l3 & 0xFFFF);
        }
        return (pkg << 16);
    }

    struct CcdTopology {
        int                           total_phys        = 0;
        int                           n_ccds            = 0;
        int                           min_cores_per_ccd = 0;
        std::vector<int>              l3_ids;
        std::vector<std::vector<int>> ccd_cores;
    };

    static std::vector<int> discover_effective_cgroup_cpus() {
        // The launching mask is captured before llama.cpp pins its control callers.
        auto cg_cpus = read_cpu_list_file("/sys/devices/system/cpu/online");
        std::ifstream membership("/proc/self/cgroup");
        for (std::string line; std::getline(membership, line);) {
            const size_t first = line.find(':');
            const size_t sep = line.find(':', first + 1);
            if (sep == std::string::npos) continue;
            const std::string controllers = "," + line.substr(first + 1, sep - first - 1) + ",";
            const bool v2 = controllers == ",,";
            if (!v2 && controllers.find(",cpuset,") == std::string::npos) continue;
            const std::string root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/cpuset";
            std::string path = root + line.substr(sep + 1);
            while (path.size() >= root.size()) {
                auto effective = read_cpu_list_file((path + (v2 ? "/cpuset.cpus.effective" : "/cpuset.effective_cpus")).c_str());
                if (!v2 && effective.empty()) effective = read_cpu_list_file((path + "/cpuset.cpus").c_str());
                if (!effective.empty()) {
                    cg_cpus.erase(std::remove_if(cg_cpus.begin(), cg_cpus.end(), [&](int cpu) {
                        return std::find(effective.begin(), effective.end(), cpu) == effective.end();
                    }), cg_cpus.end());
                    break;
                }
                if (path == root) {
                    cg_cpus.clear();
                    break;
                }
                path.resize(path.rfind('/'));
            }
        }
        auto protected_cpu = [](int cpu) { return cpu == 27 || cpu == 31 || cpu == 59 || cpu == 63; };
        std::vector<int> inherited;
        if (const char* launch_mask = std::getenv("K31_WORK_CPU_LIST")) {
            inherited = parse_cpu_list_str(launch_mask);
        } else {
            cpu_set_t initial;
            CPU_ZERO(&initial);
            if (sched_getaffinity(getpid(), sizeof(initial), &initial) == 0) {
                for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &initial)) inherited.push_back(c);
            }
        }
        const bool desktop_only = !inherited.empty() && std::all_of(inherited.begin(), inherited.end(), protected_cpu);
        cg_cpus.erase(std::remove_if(cg_cpus.begin(), cg_cpus.end(), [&](int cpu) {
            return cpu > 62 || protected_cpu(cpu) ||
                   (!desktop_only && std::find(inherited.begin(), inherited.end(), cpu) == inherited.end());
        }), cg_cpus.end());
        const char* fn = std::getenv("K31_STRATA_FORCE_NODE");
        if (!fn || !*fn) fn = std::getenv("K31_FORCE_SINGLE_SOCKET_NODE");
        if (fn && *fn) {
            int fnode = std::atoi(fn);
            if (fnode >= 0) {
                char npath[160];
                std::snprintf(npath, sizeof(npath), "/sys/devices/system/node/node%d/cpulist", fnode);
                std::vector<int> node_cpus = read_cpu_list_file(npath);
                if (!node_cpus.empty()) {
                    std::vector<bool> allow(CPU_SETSIZE, false);
                    for (int nc : node_cpus) if (nc >= 0 && nc < CPU_SETSIZE) allow[nc] = true;
                    std::vector<int> inter;
                    for (int c : cg_cpus) if (c >= 0 && c < CPU_SETSIZE && allow[c]) inter.push_back(c);
                    cg_cpus = std::move(inter);
                }
            }
        }
        return cg_cpus;
    }

    static CcdTopology probe_ccd_topology(const cpu_set_t* caller_mask = nullptr) {
        CcdTopology topo;
        std::vector<int> cg_cpus = discover_effective_cgroup_cpus();
        std::vector<bool> seen_phys_leader(CPU_SETSIZE, false);
        std::vector<std::pair<int, std::vector<int>>> buckets; // (l3_id, cores)

        // Two passes: non-caller physical cores first within every L3 CCD, then caller physical cores.
        for (int pass = 0; pass < 2; ++pass) {
            for (int c : cg_cpus) {
                if (c < 0 || c >= CPU_SETSIZE) continue;
                const bool in_caller = (caller_mask != nullptr) && CPU_ISSET(c, caller_mask);
                if ((pass == 0 && in_caller) || (pass == 1 && !in_caller)) continue;
                int leader = physical_core_leader(c);
                if (leader >= 0 && leader < CPU_SETSIZE && !seen_phys_leader[leader]) {
                    seen_phys_leader[leader] = true;
                    int l3 = cpu_l3_cache_id(leader);
                    size_t bi = 0;
                    while (bi < buckets.size() && buckets[bi].first != l3) ++bi;
                    if (bi == buckets.size()) buckets.push_back({l3, {}});
                    buckets[bi].second.push_back(c);
                    topo.total_phys++;
                }
            }
        }
        std::sort(buckets.begin(), buckets.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        topo.n_ccds = (int)buckets.size();
        topo.min_cores_per_ccd = topo.n_ccds > 0 ? (int)buckets[0].second.size() : 0;
        for (auto& kv : buckets) {
            topo.min_cores_per_ccd = std::min(topo.min_cores_per_ccd, (int)kv.second.size());
            topo.l3_ids.push_back(kv.first);
            topo.ccd_cores.push_back(std::move(kv.second));
        }
        return topo;
    }

    static int default_spin_threads_for_host() {
        CcdTopology topo = probe_ccd_topology(nullptr);
        // WP4-S4: On single-socket 8-CCD 32-core EPYC 7543, use 3 physical cores/CCD (= 24 SpinPool cores)
        // and reserve 1 physical core/CCD (= 8 control/OS/CUDA cores) to preserve all 8 L3/UMC paths with zero contention.
        if (topo.n_ccds == 8 && topo.min_cores_per_ccd >= 3) {
            return 24;
        }
        if (topo.total_phys > 0 && topo.total_phys < 28) {
            int reserve = (topo.n_ccds >= 2) ? topo.n_ccds : 1;
            return std::clamp(topo.total_phys - reserve, 1, K31_MAX_THREADS);
        }
        return 28;
    }

    void init(int n_threads, int base_phys_core = 0, int dual_numa_offset = 0) {
        n_threads_ = std::clamp(n_threads, 1, K31_MAX_THREADS);
        stop_.store(false, std::memory_order_relaxed);
        epoch_.store(0, std::memory_order_relaxed);
        done_cnt_.store(0, std::memory_order_relaxed);
        act_done_cnt_.store(0, std::memory_order_relaxed);
        in_flight_ = false;
        ccd_grouped_ = false;
        ccd_team_size_ = (n_threads_ >= 8 && (n_threads_ % 4 == 0)) ? 4 : 1;

        base_core_ = base_phys_core;
        dual_numa_offset_ = dual_numa_offset;
        explicit_cores_.clear();
        if (const char* cl = std::getenv("K31_STRATA_CORE_LIST"); cl && *cl) {
            explicit_cores_ = parse_cpu_list_str(cl);
        }

        std::array<bool, CPU_SETSIZE> eligible{};
        for (int cpu : discover_effective_cgroup_cpus()) {
            if (cpu >= 0 && cpu < CPU_SETSIZE) eligible[cpu] = true;
        }

        // Record calling thread's affinity ONLY to de-prioritize caller CPUs (e.g. 28-31 or 1/CCD control mask)
        cpu_set_t caller_mask;
        CPU_ZERO(&caller_mask);
        const bool have_caller_mask = (sched_getaffinity(0, sizeof(cpu_set_t), &caller_mask) == 0);
        CcdTopology topo = probe_ccd_topology(have_caller_mask ? &caller_mask : nullptr);

        std::vector<int> fallback_phys_cores;
        fallback_phys_cores.reserve(topo.total_phys);
        for (const auto& cc : topo.ccd_cores) {
            for (int c : cc) fallback_phys_cores.push_back(c);
        }

        std::vector<int> ccd_pref_cores;
        if ((int)explicit_cores_.size() >= n_threads_) {
            // Detect whether explicit K31_STRATA_CORE_LIST is contiguous per-(pkg, L3) CCD teams of size k in {4, 3, 2}
            for (int k : {4, 3, 2}) {
                if (n_threads_ >= k && (n_threads_ % k) == 0) {
                    bool ok = true;
                    for (int g = 0; g < n_threads_ / k && ok; ++g) {
                        int l3_0 = cpu_l3_cache_id(physical_core_leader(explicit_cores_[g * k]));
                        for (int j = 1; j < k; ++j) {
                            if (cpu_l3_cache_id(physical_core_leader(explicit_cores_[g * k + j])) != l3_0) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (ok) {
                        ccd_grouped_ = true;
                        ccd_team_size_ = k;
                        ccd_pref_cores.assign(explicit_cores_.begin(), explicit_cores_.begin() + n_threads_);
                        break;
                    }
                }
            }
        } else if (explicit_cores_.empty() && dual_numa_offset_ == 0 && base_core_ == 0 && topo.n_ccds >= 2 &&
                   (n_threads_ % topo.n_ccds == 0) && (n_threads_ / topo.n_ccds) <= topo.min_cores_per_ccd) {
            const int per_ccd = n_threads_ / topo.n_ccds;
            ccd_pref_cores.reserve(n_threads_);
            for (int ci = 0; ci < topo.n_ccds; ++ci) {
                for (int k = 0; k < per_ccd; ++k) {
                    ccd_pref_cores.push_back(topo.ccd_cores[ci][k]);
                }
            }
            ccd_grouped_ = true;
            if (per_ccd <= 4)          ccd_team_size_ = per_ccd;
            else if (per_ccd % 4 == 0) ccd_team_size_ = 4;
            else if (per_ccd % 3 == 0) ccd_team_size_ = 3;
            else                       ccd_team_size_ = 1;
        }

        struct alignas(64) ClaimedCore : std::atomic<bool> {};
        auto claimed_phys = std::make_unique<ClaimedCore[]>(CPU_SETSIZE);
        for (int i = 0; i < CPU_SETSIZE; ++i) claimed_phys[i].store(false, std::memory_order_relaxed);
        std::vector<int> actual_cores(n_threads_, -1);
        alignas(64) std::atomic<int> pin_ok_cnt{0};
        alignas(64) std::atomic<int> remapped_cnt{0};

        workers_.reserve(n_threads_);
        for (int t = 0; t < n_threads_; ++t) {
            const int pref_core = !ccd_pref_cores.empty() ? ccd_pref_cores[t] : core_for_tid(t);
            workers_.emplace_back([this, t, pref_core, &fallback_phys_cores, &claimed_phys, &actual_cores, &pin_ok_cnt, &remapped_cnt, &eligible]() {
                int chosen = -1;
                if (pref_core >= 0 && pref_core < CPU_SETSIZE && eligible[pref_core]) {
                    int pleader = physical_core_leader(pref_core);
                    if (pleader >= 0 && pleader < CPU_SETSIZE &&
                        !claimed_phys[pleader].exchange(true, std::memory_order_acq_rel)) {
                        if (pin_current_thread(pref_core)) {
                            chosen = pref_core;
                        } else {
                            claimed_phys[pleader].store(false, std::memory_order_release);
                        }
                    }
                }
                if (chosen < 0) {
                    for (int fc : fallback_phys_cores) {
                        int fleader = physical_core_leader(fc);
                        if (fleader >= 0 && fleader < CPU_SETSIZE &&
                            !claimed_phys[fleader].exchange(true, std::memory_order_acq_rel)) {
                            if (pin_current_thread(fc)) {
                                chosen = fc;
                                remapped_cnt.fetch_add(1, std::memory_order_relaxed);
                                break;
                            } else {
                                claimed_phys[fleader].store(false, std::memory_order_release);
                            }
                        }
                    }
                }
                actual_cores[t] = chosen;
                if (chosen >= 0) {
                    pin_ok_cnt.fetch_add(1, std::memory_order_relaxed);
                }
                uint64_t seen = 0;
                while (true) {
                    uint64_t cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) {
                        if (stop_.load(std::memory_order_relaxed)) return;
                        seen = cur;
                        const int act = active_nth_;
                        if (t < act) {
                            fn_(t, act, ctx_);
                            if (act_done_cnt_.fetch_add(1, std::memory_order_acq_rel) + 1 == act) {
                                t_done_ns_.store(now_ns(), std::memory_order_relaxed);
                            }
                        }
                        done_cnt_.fetch_add(1, std::memory_order_release);
                    } else {
                        _mm_pause();
                    }
                }
            });
        }
        // Brief barrier via a no-op warmup job so pin_ok_cnt & actual_cores are settled and workers are hot in L1i!
        run([](int, int, void*) {}, nullptr, n_threads_);
        if (pin_ok_cnt.load() != n_threads_) {
            fprintf(stderr,
                    "[K31-Strata v9 FATAL] SpinPool pinned only %d/%d workers to distinct physical cores (cgroup_phys=%zu)! Refusing to wrap spin-threads.\n",
                    pin_ok_cnt.load(), n_threads_, fallback_phys_cores.size());
            std::abort();
        }
        fprintf(stderr,
                "[K31-Strata v11] Dedicated SpinPool: %d/%d workers pinned to distinct physical cores "
                "(first=%d, last=%d, ccds=%d, ccd_grouped=%d, intra_ccd_team=%d, cgroup_phys=%zu, remapped=%d)\n",
                pin_ok_cnt.load(), n_threads_, actual_cores.front(), actual_cores.back(),
                topo.n_ccds, (int)ccd_grouped_, ccd_team_size_, fallback_phys_cores.size(), remapped_cnt.load());
    }

    ~PinnedSpinPool() {
        if (!workers_.empty()) {
            if (in_flight_) {
                (void)join_async();
            }
            stop_.store(true, std::memory_order_relaxed);
            epoch_.fetch_add(1, std::memory_order_release);
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
        }
    }

    static bool pin_current_thread(int phys_core) {
        if (phys_core < 0 || phys_core >= CPU_SETSIZE) return false;
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(phys_core, &cs);
        return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cs) == 0;
    }

    int core_for_tid(int tid) const {
        if (tid >= 0 && (size_t)tid < explicit_cores_.size()) {
            return explicit_cores_[(size_t)tid];
        }
        if (dual_numa_offset_ > 0) {
            // Alternate 4-core CCD teams across NUMA Node 0 and NUMA Node 1 so any subset of active_nth_ stays balanced!
            int team = tid / 4;
            int lane = tid % 4;
            int node = team & 1;
            int local_team = team >> 1;
            return (node ? dual_numa_offset_ : base_core_) + local_team * 4 + lane;
        }
        return base_core_ + tid;
    }

    void start_async(TaskFn fn, void* ctx, int active_nth = -1) {
        if (in_flight_) {
            (void)join_async();
        }
        active_nth_ = (active_nth > 0 && active_nth <= n_threads_) ? active_nth : n_threads_;
        fn_  = fn;
        ctx_ = ctx;
        act_done_cnt_.store(0, std::memory_order_relaxed);
        done_cnt_.store(0, std::memory_order_relaxed);
        const uint64_t t0 = now_ns();
        t_start_ns_.store(t0, std::memory_order_relaxed);
        t_done_ns_.store(t0, std::memory_order_relaxed);
        in_flight_ = true;
        epoch_.fetch_add(1, std::memory_order_release);
    }

    // Joins all N dedicated workers and returns actual active-worker execution time in microseconds.
    double join_async() {
        if (!in_flight_) return 0.0;
        const int target = n_threads_;
        while (done_cnt_.load(std::memory_order_acquire) < target) {
            _mm_pause();
        }
        in_flight_ = false;
        const uint64_t t0 = t_start_ns_.load(std::memory_order_relaxed);
        const uint64_t t1 = t_done_ns_.load(std::memory_order_relaxed);
        return (t1 > t0) ? (double)(t1 - t0) * 1e-3 : 0.0;
    }

    void run(TaskFn fn, void* ctx, int active_nth = -1) {
        start_async(fn, ctx, active_nth);
        (void)join_async();
    }

    int num_threads() const { return n_threads_; }

    int ccd_team_size(int active_nth) const {
        if (ccd_grouped_) {
            return (ccd_team_size_ > 1 && active_nth >= ccd_team_size_ && (active_nth % ccd_team_size_) == 0)
                ? ccd_team_size_
                : 1;
        }
        return (active_nth >= 8 && (active_nth % 4 == 0)) ? 4 : 1;
    }

private:
    int                      n_threads_        = 1;
    int                      active_nth_       = 1;
    int                      base_core_        = 0;
    int                      dual_numa_offset_ = 0;
    std::vector<int>         explicit_cores_;
    bool                     ccd_grouped_      = false;
    int                      ccd_team_size_    = 1;
    bool                     in_flight_        = false;
    TaskFn                   fn_               = nullptr;
    void*                    ctx_              = nullptr;
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<bool>     stop_{false};
    alignas(64) std::atomic<int>      act_done_cnt_{0};
    alignas(64) std::atomic<int>      done_cnt_{0};
    alignas(64) std::atomic<uint64_t> t_start_ns_{0};
    alignas(64) std::atomic<uint64_t> t_done_ns_{0};
    alignas(64) std::vector<std::thread> workers_;
};

// ============================================================================
// Compact-Prefix Decode Metadata Slab (xq placed last so H2D transfers ONLY
// offsetof(DecodeMetaBlob, xq) + n_tok * K31_DIM active bytes!)
// ============================================================================
struct alignas(64) DecodeMetaBlob {
    float      xd[K31_MAX_TOK * (K31_DIM / 256)];
    int        slots_hot[K31_MAX_BATCH_EXP];
    int        stripes_hot[K31_MAX_BATCH_EXP];
    int        width_hot[K31_MAX_BATCH_EXP * K31_MAX_TOK];
    float      w_hot[K31_MAX_BATCH_EXP * K31_MAX_TOK];
    int        slots_cold[K31_STAGING_SLOTS];
    int        stripes_cold[K31_STAGING_SLOTS];
    int        width_cold[K31_STAGING_SLOTS * K31_MAX_TOK];
    float      w_cold[K31_STAGING_SLOTS * K31_MAX_TOK];
    RepackPair repack_pairs[K31_STAGING_SLOTS];
    int8_t     xq[K31_MAX_TOK * K31_DIM];
    unsigned   hot_v2_error; // beyond active H2D prefix, sticky for rank lifetime
};

struct alignas(64) PrefillWavePinned {
    int   slots[K31_MAX_BATCH_EXP];
    int   stripes[K31_MAX_BATCH_EXP];
    int   tmap[K31_MAX_BATCH_EXP * 8];
    float w[K31_MAX_BATCH_EXP * 8];
};

struct alignas(64) OwnerInQ8Blob {
    float  xd[K31_MAX_TOK * (K31_DIM / 256)];
    int8_t xq[K31_MAX_TOK * K31_DIM];
};

struct alignas(64) OwnerInReadback {
    float          logits[K31_MAX_TOK * K31_MAX_EXPS];
    OwnerInQ8Blob  q8;
    float          probe_id7168[K31_MAX_TOK * 7168];
};

struct DmaSubmissionStats {
    uint64_t memcpy_calls = 0;
    uint64_t gather_launches = 0;
    uint64_t seam_splits = 0;
};

static void submit_dma_copy(void* dst, const void* src, size_t bytes, cudaStream_t stream,
                            DmaSubmissionStats* stats) {
    K31_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    if (stats) ++stats->memcpy_calls;
}

// Descriptors are passed by value so each stream launch owns immutable metadata.
struct DmaGatherBatch {
    static constexpr int capacity = 96;
    static constexpr int vectors_per_tile = 256 * 4;
    struct Copy {
        const uint4* source;
        uint4* destination;
        unsigned vectors;
        unsigned end_tile;
    };
    Copy copies[capacity];
    int count = 0;
    unsigned tiles = 0;
};
static_assert(sizeof(DmaGatherBatch) < 4096);

__global__ void strata_dma_gather_uint4(DmaGatherBatch batch) {
    int copy = 0;
    for (unsigned tile = blockIdx.x; tile < batch.tiles; tile += gridDim.x) {
        while (tile >= batch.copies[copy].end_tile) ++copy;
        const auto& span = batch.copies[copy];
        const unsigned first = copy == 0 ? 0 : batch.copies[copy - 1].end_tile;
        const unsigned base = (tile - first) * DmaGatherBatch::vectors_per_tile + threadIdx.x;
#pragma unroll
        for (unsigned lane = 0; lane < 4; ++lane) {
            const unsigned index = base + lane * blockDim.x;
            if (index < span.vectors) span.destination[index] = span.source[index];
        }
    }
}

static void flush_dma_gather(DmaGatherBatch& batch, cudaStream_t stream, DmaSubmissionStats* stats = nullptr) {
    if (batch.count == 0) return;
    strata_dma_gather_uint4<<<48, 256, 0, stream>>>(batch);
    K31_CUDA_CHECK(cudaGetLastError());
    if (stats) ++stats->gather_launches;
    batch.count = 0;
    batch.tiles = 0;
}

static void queue_dma_gather(DmaGatherBatch& batch, const uint8_t* mapped,
                             const uint8_t* host, uint8_t* gpu, size_t len, cudaStream_t st, DmaSubmissionStats* stats) {
    constexpr size_t align = sizeof(uint4);
    const auto source_address = reinterpret_cast<uintptr_t>(mapped);
    const auto gpu_address = reinterpret_cast<uintptr_t>(gpu);
    if (!mapped || (source_address % align) != (gpu_address % align)) {
        flush_dma_gather(batch, st, stats);
        submit_dma_copy(gpu, host, len, st, stats);
        return;
    }
    const size_t head = std::min(len, (align - source_address % align) % align);
    if (head) submit_dma_copy(gpu, host, head, st, stats);
    const unsigned vectors = (len - head) / align;
    if (vectors) {
        if (batch.count == DmaGatherBatch::capacity) flush_dma_gather(batch, st, stats);
        batch.tiles += (vectors + DmaGatherBatch::vectors_per_tile - 1) / DmaGatherBatch::vectors_per_tile;
        batch.copies[batch.count++] = {
            reinterpret_cast<const uint4*>(mapped + head), reinterpret_cast<uint4*>(gpu + head), vectors, batch.tiles
        };
    }
    const size_t tail = head + vectors * align;
    if (tail < len) submit_dma_copy(gpu + tail, host + tail, len - tail, st, stats);
}

struct ExpertHostSeg {
    ggml_backend_buffer_t buf     = nullptr;
    const uint8_t*        ptr     = nullptr;
    size_t                len     = 0;
    size_t                dst_off = 0;
    bool                  pinned  = false;
};

struct ExpertHostDesc {
    int            n_segs     = 0;
    bool           all_pinned = false;
    ExpertHostSeg  segs[3];
    const uint8_t* gate_ptr   = nullptr;
    const uint8_t* up_ptr     = nullptr;
    const uint8_t* down_ptr   = nullptr;
    bool initial_seed = false;
};

struct LayerLayoutState {
    bool                  initialized    = false;
    bool                  swizzled       = false;
    bool                  matryoshka_12s = false;
    bool                  any_unpinned   = false;
    bool                  prefix_pin_complete = false;
    int                   n_exp          = 0;
    const void*           gate_base   = nullptr;
    const void*           up_base     = nullptr;
    const void*           down_base   = nullptr;
    ggml_backend_buffer_t gate_buf    = nullptr;
    ggml_backend_buffer_t up_buf      = nullptr;
    ggml_backend_buffer_t down_buf    = nullptr;
};

namespace k31_seed_interleave {

// Multi-rank Bresenham. Accumulate each quota and charge the winner one
// full round. Ties follow input rank order. Keep uploads batched per rank.
static std::vector<std::vector<int>> distribute(const std::vector<int>& order,
                                                const std::vector<int>& quota) {
    std::vector<std::vector<int>> assigned(quota.size());
    std::vector<int> credit(quota.size());
    int total = 0;
    for (int slots : quota) total += slots;
    for (int expert : order) {
        int best = -1;
        for (int g = 0; g < int(quota.size()); ++g) {
            if (int(assigned[g].size()) >= quota[g]) continue;
            credit[g] += quota[g];
            if (best < 0 || credit[g] > credit[best]) best = g;
        }
        GGML_ASSERT(best >= 0);
        credit[best] -= total;
        assigned[best].push_back(expert);
    }
    return assigned;
}

// Mixed arenas commit slot identities before DirectStore builds its index.
// Reassign only within a tier, preserving every physical width and rank budget.
static void mixed(std::vector<std::vector<k31_mixed_arena::Seed>>& seeds,
                  const uint32_t* counts, int prefix) {
    for (int width : {k31_mixed_arena::full_width, prefix}) {
        std::vector<int> order, quota(seeds.size());
        for (size_t g = 0; g < seeds.size(); ++g) {
            for (const auto& seed : seeds[g]) {
                if (seed.stripes != width) continue;
                order.push_back(seed.expert);
                ++quota[g];
            }
        }
        std::sort(order.begin(), order.end(), [counts](int a, int b) {
            return counts[a] == counts[b] ? a < b : counts[a] > counts[b];
        });
        const auto assigned = distribute(order, quota);
        for (size_t g = 0; g < seeds.size(); ++g) {
            size_t i = 0;
            for (auto& seed : seeds[g])
                if (seed.stripes == width) seed.expert = assigned[g][i++];
        }
    }
}

} // namespace k31_seed_interleave

// ============================================================================
// Tri-Stream Multi-GPU Disjoint Cache + Per-Layer Fair CRF Partition Context
//   - hot_stream:  Immediate SM86/SM89 IMMA on cached repacked VRAM experts
//   - dma_stream:  Uninterrupted 4-Link PCIe Gen 4 x16 Copy-Engine H2D transfers
//   - cold_stream: Pipelined 2-wave cold IMMA overlapping Wave-0 compute with Wave-1 DMA!
// ============================================================================
struct GpuWorkerCtx {
    // Only one variant can own the rank planner, error word and counters.
    bool hot_v3 = false;
    decltype(&k31_hot_v4::enqueue) hot_v4 = nullptr;
    k31_hot_v2::stitch::Rank hot_v2;
    uint64_t hot_read_bps = k31_cold_balance_wire::kHotBps;
    int          dev_id = 0;
    cudaStream_t hot_stream  = nullptr;
    cudaStream_t dma_stream  = nullptr;
    cudaStream_t cold_stream = nullptr;
    cudaEvent_t  ev_meta_ready   = nullptr;
    cudaEvent_t  ev_hot_done     = nullptr;
    cudaEvent_t  ev_cold_w0      = nullptr;
    cudaEvent_t  ev_cold_w1      = nullptr;
    cudaEvent_t  ev_h2d_begin    = nullptr;
    cudaEvent_t  ev_h2d_end      = nullptr;
    cudaEvent_t  ev_trace_begin  = nullptr;
    cudaEvent_t  ev_in_begin     = nullptr;   // K31_STRATA_WAIT_TRACE=1 only
    cudaEvent_t  ev_trace_hot    = nullptr;
    cudaEvent_t  ev_repack_done  = nullptr;
    cudaEvent_t  ev_done         = nullptr;
    cudaEvent_t  ev_in_ready     = nullptr;
    cudaEvent_t  ev_out_consumed = nullptr;
    cudaEvent_t  ev_pref_dma[2]  = {nullptr, nullptr};
    cudaEvent_t  ev_pref_cmp[2]  = {nullptr, nullptr};
    cudaEvent_t  ev_adaptive_pf  = nullptr;   // K31_STRATA_ADAPTIVE_PREFETCH=1 only: the last L -> L+1 copy

    int          n_cache_slots = 0;
    int          layer_beg[K31_MAX_LAYERS]  = {0};
    int          layer_end[K31_MAX_LAYERS]  = {0};
    int          layer_fill[K31_MAX_LAYERS] = {0};
    std::vector<int16_t> slot_il;
    std::vector<int16_t> slot_exp;

    // Unified VRAM arena: [0 .. n_cache_slots - 1] persistent hot cache + [n_cache_slots .. +K31_STAGING_SLOTS - 1] cold staging!
    uint8_t*           d_arena = nullptr;
    uint8_t*           d_raw_stage = nullptr;
    uint64_t*          d_slot_byte_offsets = nullptr;
    std::vector<uint64_t> slot_byte_offsets;
    std::vector<int>   slot_widths;
    std::vector<int>   slot_seeds;

    uint8_t* arena_slot(int slot) const {
        return d_arena + (slot_byte_offsets.empty() ? size_t(slot) * K31_EXP_BYTES : slot_byte_offsets[slot]);
    }

    int slot_width(int slot) const {
        return slot_widths.empty() ? 12 : slot_widths[slot];
    }
    uint8_t*           h_raw_pinned = nullptr;  // [K31_STAGING_SLOTS] * K31_EXP_BYTES (fallback staging if unpinned)
    DecodeMetaBlob*    h_meta_pinned = nullptr;
    DecodeMetaBlob*    d_meta = nullptr;
    PrefillWavePinned* h_pref_pinned = nullptr;      // Per-GPU pinned hot prefill metadata
    PrefillWavePinned* h_pref_cold_pinned = nullptr; // Per-GPU 2-bank ping-pong cold prefill metadata

    // v10 Pillar #2: Owner-GPU fast Q8_1 input quantize + logits readback + output staging
    OwnerInQ8Blob*     d_in_q8 = nullptr;
    OwnerInReadback*   h_in_rb_pinned = nullptr;
    float*             h_final_out_pinned = nullptr; // [K31_MAX_TOK * K31_DIM]

    // Prefill activation / routing buffers
    int8_t*      d_xq = nullptr;             // [max_prefill_tok * K31_DIM]
    float*       d_xd = nullptr;             // [max_prefill_tok * (K31_DIM / 256)]
    int*         d_slots = nullptr;          // [K31_MAX_BATCH_EXP]
    int*         d_tok_map = nullptr;        // [K31_MAX_BATCH_EXP * 8]
    float*       d_weights = nullptr;        // [K31_MAX_BATCH_EXP * 8]
    int*         d_cold_slots = nullptr;     // [K31_MAX_BATCH_EXP] (2-bank ping-pong [0..127] | [128..255])
    int*         d_cold_tok_map = nullptr;   // [K31_MAX_BATCH_EXP * 8]
    float*       d_cold_weights = nullptr;   // [K31_MAX_BATCH_EXP * 8]
    int*         d_hot_pref_stripes = nullptr; // Separate lifetime from cold metadata.
    int*         d_pref_stripes = nullptr;   // [K31_MAX_BATCH_EXP]
    RepackPair*  d_repack_pairs = nullptr;   // [K31_STAGING_SLOTS]

    // Separate Hot vs Cold intermediate & output scratch (d_up_hot/d_up_cold/d_out_cold freed by fused Gate+Up+SiTU!)
    float*       d_gate_hot = nullptr;       // [K31_MAX_BATCH_EXP * 8 * K31_INTER] (fused SiTU activation buffer)
    int8_t*      d_hq_hot   = nullptr;
    float*       d_hd_hot   = nullptr;
    float*       d_out_hot  = nullptr;       // [max_prefill_tok * K31_DIM]

    float*       d_gate_cold = nullptr;      // [K31_STAGING_SLOTS * 8 * K31_INTER] (fused SiTU activation buffer)
    int8_t*      d_hq_cold   = nullptr;
    float*       d_hd_cold   = nullptr;

    float*       h_out_pinned = nullptr;     // [max_prefill_tok * K31_DIM]

    // K31_STRATA_EXACT_SUM=1 only: fixed-point sums, one header cell then [max_prefill_tok * K31_DIM].
    unsigned long long* d_out_fix = nullptr;
    long long*          h_out_fix = nullptr;

    // K31_STRATA_MIXED_DOWN_FORMAT=mxfp4 only (default nullptr / 0 B allocated):
    // [K31_STAGING_SLOTS] * kDownMxfp4Bytes; [0..15] for hot_stream, [16..31] for cold/dma stream.
    uint8_t* d_mxfp4_down_stage     = nullptr;
    int*     d_mxfp4_identity_slots = nullptr;
    int*     d_mxfp4_tok7_map       = nullptr;
};

static_assert(K31_MAX_TOK == 8 && K31_MAX_BATCH_EXP == k31_hot_v2::max_batch &&
              K31_EXP_BYTES == k31_hot_v2::expert && K31_STRIPE_BYTES == k31_hot_v2::stripe &&
              K31_DIM == k31_hot_v2::dim && K31_INTER == k31_hot_v2::inter);

static int hot_variant(const char* v2, const char* v3, const char* v4 = nullptr) {
    const int a = k31_hot_v2::parse(v2), b = k31_hot_v2::parse(v3), c = k31_hot_v2::parse(v4);
    if (a < 0 || b < 0 || c < 0 || a + b + c > 1) return -1;
    return c ? 4 : b ? 3 : a ? 2 : 1;
}

// #190 reads slot * full expert pitch, even in a mixed arena. Validate
// actual addresses, not just capacities. Zero weights publish zero Q8.
static int hot_v3_prefix(const k31_hot_v2::Plan& p, const int* slots) {
    if (p.count < 1 || p.count > k31_hot_v2::max_batch || p.w < 1 || p.w > 8) return 0;
    int prefix = 0;
    for (int i = 0; i < p.count; ++i) {
        const auto& r = p.routes[i];
        if (r.offset != size_t(slots[i]) * k31_hot_v2::expert) return 0;
        for (int t = 0; t < p.w; ++t) {
            if (!r.weight[t]) continue;
            if (!prefix) prefix = r.width[t];
            if (prefix != r.width[t]) return 0;
        }
    }
    if (prefix != 4 && prefix != 8 && prefix != 12) return 0;
    for (int i = 0; i < p.count; ++i)
        if (p.routes[i].limit < prefix) return 0;
    return prefix;
}

static void bind_hot(GpuWorkerCtx& ctx, size_t hot_bytes, int variant) {
    ctx.hot_v3 = variant == 3;
    ctx.hot_v4 = variant == 4 ? &k31_hot_v4::enqueue : nullptr;
    if (variant == 1 || !hot_bytes) return;
    cudaDeviceProp props{};
    K31_CUDA_CHECK(cudaGetDeviceProperties(&props, ctx.dev_id));
    constexpr size_t cells = K31_MAX_TOK*K31_DIM, routes = K31_MAX_BATCH_EXP*K31_MAX_TOK;
    auto* meta = ctx.d_meta;
    k31_hot_v2::Buffers b{
        {ctx.d_arena,hot_bytes}, {meta->xq,cells}, {meta->xd,cells/256},
        {ctx.d_hq_hot,routes*K31_INTER}, {ctx.d_hd_hot,routes*K31_INTER/256},
        {}, {}, {&meta->hot_v2_error,1}};
    if (ctx.d_out_fix) b.fixed = {reinterpret_cast<long long*>(ctx.d_out_fix),cells+1};
    else b.out = {ctx.d_out_hot,cells};
    const auto& widths = ctx.slot_widths;
    const auto& offsets = ctx.slot_byte_offsets;
    if (ctx.hot_v2.bind(1, props.major, props.minor, props.multiProcessorCount, b, ctx.n_cache_slots,
                        {widths.empty() ? nullptr : widths.data(),widths.size()},
                        {offsets.empty() ? nullptr : offsets.data(),offsets.size()})) {
        K31_CUDA_CHECK(cudaMemsetAsync(b.error.p,0,sizeof(unsigned),ctx.hot_stream));
    }
}

// No driver queries or allocation here. The backend owns all cudaMalloc spans.
// A successful enqueue is provisional until the existing rank completion event.
static bool try_hot_iq2(GpuWorkerCtx& ctx, const k31_strata_layer_args& args, int n_hot,
                       int w, bool eligible, bool limits, bool partial,
                       cudaError_t (*v4)(const k31_hot_v2::Plan&, float*, decltype(ctx.hot_stream)) = nullptr) {
    auto& rank = ctx.hot_v2;
    if (!rank.sms || !eligible || rank.v2_error_mask) return false;
    if (v4 && (n_hot > 16 || !ctx.d_gate_hot)) return false;
    const auto iq2 = [](const ggml_tensor* t) { return t && t->type == GGML_TYPE_IQ2_XXS; };
    auto* m = ctx.h_meta_pinned;
    k31_hot_v2::Plan plan{};
    if (!rank.plan({iq2(args.gate_exps) && iq2(args.up_exps) && iq2(args.down_exps),
                    w,n_hot,args.n_expert_used,args.situ_beta,args.situ_linear_beta,
                    m->slots_hot,limits ? m->stripes_hot : nullptr,
                    partial ? m->width_hot : nullptr,m->w_hot}, plan)) return false;
    cudaError_t status;
    if (v4) {
        // The validated plan carries physical offsets and per-token widths.
        status = v4(plan,ctx.d_gate_hot,ctx.hot_stream);
    } else if (ctx.hot_v3) {
        const int prefix = hot_v3_prefix(plan,m->slots_hot);
        if (!prefix) return false;
        auto* d = ctx.d_meta;
        // The stream serializes scratch reuse. Down accumulates into the same
        // FP32 or exact sum, so only a rejection of the first launch can replay v1.
        constexpr int chunk = 16;
        status = cudaSuccess;
        for (int off = 0; off < n_hot; off += chunk) {
            status = k31_hot_v3::enqueue({plan.arena, d->slots_hot + off, d->w_hot + off * w,
                plan.xq,plan.xd,ctx.d_gate_hot,plan.hq,plan.hd,plan.out,ctx.d_out_fix,plan.error,
                plan.beta,plan.linear,w,prefix},std::min(chunk, n_hot - off),ctx.hot_stream);
            if (status != cudaSuccess) {
                if (off > 0) K31_CUDA_CHECK(status);
                break;
            }
        }
    } else {
        status = k31_hot_v2::stitch::enqueue(plan,rank.sms,ctx.hot_stream);
    }
    if (status != cudaSuccess) {
        // A rejected launch has not contributed anything to Down. Do not
        // swallow asynchronous execution faults or reuse a poisoned context.
        if (status != cudaErrorInvalidConfiguration && status != cudaErrorLaunchOutOfResources &&
            status != cudaErrorInvalidDeviceFunction) K31_CUDA_CHECK(status);
        rank.v2_error_mask |= k31_hot_v2::stitch::Rank::launch_error;
        return false;
    }
    K31_CUDA_CHECK(cudaMemcpyAsync(&m->hot_v2_error,plan.error,sizeof(unsigned),
                                   cudaMemcpyDeviceToHost,ctx.hot_stream));
    return true;
}

// Shared v1 sequence for an ordinary hot dispatch and for replay of either
// part of a failed rank. Cold staging is still resident at the rank join.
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

struct CopyJob { uint8_t* dst; const uint8_t* src; size_t len; };

struct alignas(64) CcdTeamScratch {
    alignas(64) std::atomic<int> bar{0};
    alignas(64) float  h_buf[K31_MAX_TOK * K31_INTER];
    alignas(64) float  dn_buf[K31_MAX_TOK * K31_DIM];
    alignas(64) float  out_accum[K31_MAX_TOK * K31_DIM];
    alignas(64) int8_t hq[K31_MAX_TOK * K31_INTER];
    alignas(64) float  hd[K31_MAX_TOK * (K31_INTER / 256)];
    // Each lane owns complete scale cache lines. Lane 0 gathers the compact ABI.
    alignas(64) float  hd_lane[4][K31_MAX_TOK * (K31_INTER / 256)];
    alignas(64) int8_t xq_sub[K31_MAX_TOK * K31_DIM];
    alignas(64) float  xd_sub[K31_MAX_TOK * (K31_DIM / 256)];
    int   act_j[K31_MAX_TOK];
    float act_w[K31_MAX_TOK];
    int   m_tok = 0;
    int   claimed_idx = 0;
};

// Scale writers never share a cache line. The compact hd array keeps its 12-block stride.
static void strata_quantize_team_blocks(CcdTeamScratch* S, int m_tok, int stripes, int lane, int team_sz) {
    const int total = m_tok * stripes;
    for (int qb = lane; qb < total; qb += team_sz) {
        const int m = qb / stripes;
        const int sb = qb % stripes;
        strata_quantize_act_avx2(S->h_buf + (size_t)m * K31_INTER + sb * 256, 1, 256,
                                 S->hq + (size_t)m * K31_INTER + sb * 256,
                                 S->hd_lane[lane] + m * (K31_INTER / 256) + sb);
    }
}

// Call after a team barrier, then publish with a second team barrier before down.
static void strata_gather_team_scales(CcdTeamScratch* S, int m_tok, int stripes, int lane, int team_sz) {
    if (lane != 0) return;
    for (int m = 0; m < m_tok; ++m) {
        for (int sb = 0; sb < stripes; ++sb) {
            const int owner = (m * stripes + sb) % team_sz;
            const int ix = m * (K31_INTER / 256) + sb;
            S->hd[ix] = S->hd_lane[owner][ix];
        }
    }
}

static_assert(alignof(CcdTeamScratch) == 64, "team scratch cache line alignment");
static_assert(sizeof(((CcdTeamScratch*)nullptr)->hd_lane[0]) % 64 == 0, "lane scale stride");
static_assert(offsetof(CcdTeamScratch, h_buf) >= 64, "barrier must own a cache line");
static_assert(offsetof(CcdTeamScratch, hd_lane) % 64 == 0, "lane scales must be aligned");

struct RoutingProfileFileV1 {
    uint32_t magic;   // 'K31P' = 0x5031334b
    uint32_t version; // 1
    float    crf[K31_MAX_LAYERS][K31_MAX_EXPS];
};

struct RoutingProfileFileV2 {
    uint32_t magic;   // 'K32P' = 0x5032334b (clean decode-only profile + unsteered anchor counts)
    uint32_t version; // 2
    float    crf[K31_MAX_LAYERS][K31_MAX_EXPS];
    uint32_t raw_decode_counts[K31_MAX_LAYERS][K31_MAX_EXPS];
};

struct RouteProbeRec {
    int32_t step;
    int32_t il;
    int32_t K;
    int32_t n_exp;
    int32_t n_tok;
    float   identity[K31_MAX_TOK * 7168];
    float   logits[K31_MAX_TOK * 616];
    float   bias[616];
    uint8_t hot[616];
};

class K31StrataRuntime {
public:
    static K31StrataRuntime& instance() {
        static K31StrataRuntime inst;
        return inst;
    }

    void ensure_initialized() {
        std::call_once(init_flag_, [&]() { this->init(); });
    }

    // ------------------------------------------------------------------------
    // Page-Aligned Sliced Host Buffer Registration (Eliminates tensor-boundary
    // page overlap & unlocks 100% Zero-Copy 4-Link PCIe Gen 4 x16 DMA!)
    // ------------------------------------------------------------------------
    struct PinSpan {
        uintptr_t end;
        bool owned;
        mutable std::array<const uint8_t*, 8> mapped{};
        mutable unsigned mapped_checked = 0;
        bool allow_sm_dma = true;
        bool read_only = false;
    };

    // Keep physical registrations distinct for mapped alias lookup and fallback.
    using PinSpans = std::map<uintptr_t, PinSpan>;

    PinSpans::const_iterator pin_span_at(uintptr_t addr) const {
        auto it = pin_spans_.upper_bound(addr);
        if (it == pin_spans_.begin()) return pin_spans_.end();
        --it;
        return addr < it->second.end ? it : pin_spans_.end();
    }

    bool range_is_pinned(const void* ptr, size_t len) const {
        uintptr_t pos = reinterpret_cast<uintptr_t>(ptr);
        if (len > UINTPTR_MAX - pos) return false;
        const uintptr_t end = pos + len;
        for (auto it = pin_span_at(pos); pos < end; ++it) {
            if (it == pin_spans_.end() || it->first > pos) return false;
            pos = it->second.end;
        }
        return true;
    }

    const uint8_t* mapped_pin_span(PinSpans::const_iterator it, int rank) const {
        auto& span = it->second;
        if (!span.allow_sm_dma) return nullptr;
        if (!(span.mapped_checked & (1u << rank))) {
            void* mapped = nullptr;
            if (cudaHostGetDevicePointer(&mapped, reinterpret_cast<void*>(it->first), 0) != cudaSuccess) {
                cudaGetLastError();
                mapped = nullptr;
            }
            span.mapped[rank] = static_cast<const uint8_t*>(mapped);
            span.mapped_checked |= 1u << rank;
        }
        return span.mapped[rank];
    }

    DmaSubmissionStats* dma_stats() const {
        return pin_decode_telemetry_ ? &dma_stats_ : nullptr;
    }

    void dma_h2d_zc(void* dst, const void* src, size_t len, cudaStream_t st,
                    DmaGatherBatch* batch, int rank) const {
        auto* stats = dma_stats();
        const auto* source = static_cast<const uint8_t*>(src);
        auto* destination = static_cast<uint8_t*>(dst);
        auto it = pin_span_at(reinterpret_cast<uintptr_t>(source));
        while (len > 0) {
            const uintptr_t pos = reinterpret_cast<uintptr_t>(source);
            GGML_ASSERT(it != pin_spans_.end() && it->first <= pos && pos < it->second.end);
            const size_t first_chunk = std::min(len, size_t(it->second.end - pos));
            const auto* base = batch ? mapped_pin_span(it, rank) : nullptr;
            const auto* mapped = base ? base + (pos - it->first) : nullptr;
            size_t chunk = first_chunk;
            auto next = std::next(it);
            if (coalesce_seams_) {
                while (chunk < len && next != pin_spans_.end() && next->first == pos + chunk) {
                    if (next->second.owned != it->second.owned ||
                        next->second.read_only != it->second.read_only) break;
                    if (batch) {
                        const auto* next_mapped = mapped_pin_span(next, rank);
                        if (mapped ? reinterpret_cast<uintptr_t>(next_mapped) !=
                                     reinterpret_cast<uintptr_t>(mapped) + chunk : next_mapped != nullptr) break;
                    }
                    if (!mapped && ce_seam_rejected_[rank]) break;
                    chunk = std::min(len, size_t(next->second.end - pos));
                    ++next;
                }
            }
            if (mapped) {
                queue_dma_gather(*batch, mapped, source, destination, chunk, st, stats);
            } else {
                if (batch) flush_dma_gather(*batch, st, stats);
                if (chunk != first_chunk) {
                    const auto err = cudaMemcpyAsync(destination, source, chunk, cudaMemcpyHostToDevice, st);
                    if (err == cudaErrorInvalidValue) {
                        cudaGetLastError();
                        ce_seam_rejected_[rank] = true;
                        chunk = first_chunk;
                        next = std::next(it);
                        submit_dma_copy(destination, source, chunk, st, stats);
                    } else {
                        K31_CUDA_CHECK(err);
                        if (stats) ++stats->memcpy_calls;
                    }
                } else {
                    submit_dma_copy(destination, source, chunk, st, stats);
                }
            }
            if (stats && chunk < len) ++stats->seam_splits;
            destination += chunk;
            source += chunk;
            len -= chunk;
            it = next;
        }
    }

    static void reclaim_file_cache_for_registration(size_t page, size_t normal_before,
                                                     const k31_host_budget::Budget& before) {
#ifdef SYS_memfd_secret
        constexpr size_t step = size_t(256) << 20;
        constexpr size_t max_bytes = size_t(5) << 30;
        constexpr size_t available_floor = size_t(22) << 30;
        // Fault unmovable scratch so pressure reaches Normal's non-CMA allocator.
        // Movable anonymous pages can be placed in CMA without waking reclaim here.
        const int fd = int(syscall(SYS_memfd_secret, O_CLOEXEC));
        if (fd < 0) {
            fprintf(stderr, "[K31-Strata v12] Registration cache trim: memfd_secret unavailable\n");
            return;
        }
        void* scratch = MAP_FAILED;
        if (ftruncate(fd, max_bytes) == 0) {
            scratch = mmap(nullptr, max_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        }
        close(fd);
        if (scratch == MAP_FAILED) {
            fprintf(stderr, "[K31-Strata v12] Registration cache trim: scratch mapping unavailable\n");
            return;
        }
        auto* data = static_cast<volatile uint8_t*>(scratch);
        size_t touched = 0;
        while (touched < max_bytes && k31_host_budget::read().available > available_floor + step) {
            for (size_t offset = touched; offset < touched + step; offset += page) data[offset] = 1;
            touched += step;
        }
        munmap(scratch, max_bytes);
        const auto after = k31_host_budget::read();
        const size_t normal_after = k31_host_budget::normal_non_cma_headroom();
        constexpr double gib = double(1ULL << 30);
        fprintf(stderr, "[K31-Strata v12] Registration cache trim: touched %.2f GiB, Inactive(file) %.3f -> %.3f GiB, "
                        "Normal non-CMA above high %.3f -> %.3f GiB, MemAvailable %.3f -> %.3f GiB\n",
                touched / gib, before.inactive_file / gib, after.inactive_file / gib,
                normal_before / gib, normal_after / gib, before.available / gib, after.available / gib);
#else
        (void)page;
        (void)normal_before;
        (void)before;
#endif
    }

    struct HostMapping {
        uintptr_t begin, end;
        bool private_rw, file_read_only, file_shared;
        uint64_t file_offset, inode;
        unsigned dev_major, dev_minor;
        std::string pathname;
    };

    static std::vector<HostMapping> host_mappings() {
        std::vector<HostMapping> mappings;
        std::ifstream maps("/proc/self/maps");
        std::string line;
        while (std::getline(maps, line)) {
            unsigned long long lo, hi, offset, inode;
            unsigned dev_major, dev_minor;
            int path_start = 0;
            char perms[5];
            if (std::sscanf(line.c_str(), "%llx-%llx %4s %llx %x:%x %llu %n",
                            &lo, &hi, perms, &offset, &dev_major, &dev_minor, &inode, &path_start) != 7) continue;
            const bool private_rw = std::strcmp(perms, "rw-p") == 0;
            const bool file_read_only = inode != 0 &&
                (std::strcmp(perms, "r--p") == 0 || std::strcmp(perms, "r--s") == 0);
            mappings.push_back({uintptr_t(lo), uintptr_t(hi), private_rw, file_read_only, perms[3] == 's',
                                offset, inode, dev_major, dev_minor, line.substr(path_start)});
        }
        return mappings;
    }

    static int open_mapped_gguf(const HostMapping& mapping, uintptr_t pos) {
        const auto& path = mapping.pathname;
        if (path.size() < 5 || path.compare(path.size() - 5, 5, ".gguf") != 0) return -1;
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            fprintf(stderr, "[K31-Strata] Cannot reopen mapped GGUF: %s: %s\n", path.c_str(), strerror(errno));
            return -1;
        }
        struct stat st{};
        const uint64_t offset = mapping.file_offset + (pos - mapping.begin);
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || uint64_t(st.st_ino) != mapping.inode ||
            major(st.st_dev) != mapping.dev_major || minor(st.st_dev) != mapping.dev_minor ||
            offset >= uint64_t(st.st_size)) {
            close(fd);
            fprintf(stderr, "[K31-Strata] GGUF mapping identity changed: %s\n", path.c_str());
            return -1;
        }
        return fd;
    }


    using DirectStore = k31_chimera::HugeColdStore;
    struct DirectLayer {
        std::array<DirectStore::Source, 3> slab;
        std::vector<uint8_t> widths;
        unsigned resident_width(unsigned expert) const { return widths.at(expert); }
    };

    static const char* direct_store_index() {
        const char* value = std::getenv("K31_STRATA_DIRECT_COLD_INDEX");
        return value && *value ? value : nullptr;
    }

    static bool direct_full_seed_plan() {
        return direct_store_index() && env_int("K31_STRATA_DIRECT_FULL_SEEDS", 0, 0, 1) != 0;
    }

    std::vector<DirectLayer> direct_store_sources(const char* index, int n_experts, size_t mutable_per_layer) {
        std::ifstream input(index);
        if (!input) throw std::runtime_error("open Strata direct source index");
        if (n_experts <= 0 || n_experts > K31_MAX_EXPS)
            throw std::runtime_error("Strata direct source expert count out of range");
        std::vector<DirectLayer> result(K31_MOE_LAYERS);
        for (auto& layer : result) layer.widths.assign(size_t(n_experts), 0);
        const size_t expected_slab_bytes = size_t(n_experts) * K31_GATE_BYTES;
        size_t records = 0;
        for (int il = 0, slab = 0; input >> il >> slab;) {
            if (il < 1 || il > K31_MOE_LAYERS || slab < 0 || slab >= 3)
                throw std::runtime_error("Strata direct source index coordinate");
            auto& source = result[il - 1].slab[slab];
            if (!source.path.empty() || !(input >> source.offset >> source.bytes >> std::quoted(source.path)) ||
                source.path.empty() || source.bytes != expected_slab_bytes)
                throw std::runtime_error("Malformed Strata direct source index record");
            ++records;
        }
        if (!input.eof() || records != K31_MOE_LAYERS * 3)
            throw std::runtime_error("Incomplete Strata direct source index");

        for (int il = 1; il <= K31_MOE_LAYERS; ++il) {
            auto& widths = result[il - 1].widths;
            if (mul1_active(il, n_experts) || late_active(il, n_experts)) {
                // DirectStore omits width-12 entries. No IQ2 access or promotion
                // is possible here, since the entire layer dispatches from a separate bank.
                std::fill(widths.begin(), widths.end(), uint8_t(12));
                continue;
            }
            if (!mixed_arena_) {
                // Uniform full-width arena (including unpruned 896E non-Matryoshka models):
                // all VRAM slots are evictable, so every expert keeps host backing in DirectStore.
                continue;
            }
            std::vector<int> full_seeds;
            for (int g = 0; g < n_gpus_; ++g) {
                const auto& ctx = gpus_[g];
                for (int slot = ctx.layer_beg[il]; slot < ctx.layer_end[il]; ++slot) {
                    if (ctx.slot_width(slot) == 12 && slot < int(ctx.slot_seeds.size())) {
                        const int expert = ctx.slot_seeds[slot];
                        if (expert < 0 || expert >= n_experts || widths[expert])
                            throw std::runtime_error("Strata direct full-width seed");
                        widths[expert] = 12;
                        full_seeds.push_back(expert);
                    }
                }
            }
            if (mutable_per_layer) {
                const auto mutable_count = std::min(full_seeds.size(), mutable_per_layer);
                std::partial_sort(full_seeds.begin(), full_seeds.begin() + mutable_count, full_seeds.end(),
                    [&](int a, int b) {
                        const auto* frequency = raw_decode_counts_[il];
                        return frequency[a] != frequency[b] ? frequency[a] < frequency[b] : a > b;
                    });
                for (size_t i = 0; i < mutable_count; ++i) widths[full_seeds[i]] = 0;
            }
        }
        return result;
    }

    static void check_direct_source(const DirectStore::Source& source, const void* ptr,
                                    const std::vector<HostMapping>& mappings) {
        const uintptr_t pos = reinterpret_cast<uintptr_t>(ptr);
        const auto at = std::find_if(mappings.begin(), mappings.end(), [&](const auto& map) {
            return pos >= map.begin && pos < map.end;
        });
        struct stat st{};
        if (at == mappings.end() || !at->inode || source.bytes > at->end - pos ||
            source.offset != at->file_offset + pos - at->begin || stat(source.path.c_str(), &st) != 0 ||
            !S_ISREG(st.st_mode) || uint64_t(st.st_ino) != at->inode ||
            major(st.st_dev) != at->dev_major || minor(st.st_dev) != at->dev_minor)
            throw std::runtime_error("Strata direct source does not match the mapped GGUF tensor");
    }

    bool direct_headless() const {
        const char* display = std::getenv("K31_GPU_HEADLESS");
        return fable_k1_ && display && std::strcmp(display, "1") == 0 && std::getenv("K31_GPU_TEARDOWN_MARKER");
    }

    void check_direct_vram(bool registered) const {
        const char* phase = registered ? "registered" : "admission";
        const bool headless = direct_headless();
        int previous_device = 0;
        const auto check_cuda = [](cudaError_t result, const char* operation) {
            if (result != cudaSuccess)
                throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
        };
        check_cuda(cudaGetDevice(&previous_device), "get device before Strata direct VRAM check");
        try {
            for (const auto& gpu : gpus_) {
                size_t free = 0, total = 0;
                const size_t required = k31_mxfp4_sidecar::effective_minimum_free(
                    gpu.dev_id, headless, registered, card_floor_v2_);
                check_cuda(cudaSetDevice(gpu.dev_id), "set device for Strata direct VRAM check");
                check_cuda(cudaMemGetInfo(&free, &total), "Strata direct free device memory");
                fprintf(stderr, "[K31-Strata DIRECT VRAM] phase=%s rank=%d free_bytes=%zu required_bytes=%zu\n",
                        phase, gpu.dev_id, free, required);
                if (free < required)
                    throw std::runtime_error("Strata direct GPU " + std::to_string(gpu.dev_id) +
                                             " VRAM below " + phase + " requirement");
            }
            check_cuda(cudaSetDevice(previous_device), "restore device after Strata direct VRAM check");
        } catch (...) {
            cudaSetDevice(previous_device);
            throw;
        }
    }

    void ensure_direct_store(const char* index, int il, const k31_strata_layer_args& args,
                             const std::vector<HostMapping>& mappings) {
        const int E = args.n_expert;
        size_t mutable_per_layer = 0;
        if (!direct_cold_store_) {
            if (direct_full_seed_plan())
                mutable_per_layer = env_int("K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER", 1, 1, 64);
            direct_sources_ = direct_store_sources(index, E, mutable_per_layer);
        }
        const auto& layer = direct_sources_.at(il - 1);
        check_direct_source(layer.slab[0], args.gate_exps->data, mappings);
        check_direct_source(layer.slab[1], args.up_exps->data, mappings);
        check_direct_source(layer.slab[2], args.down_exps->data, mappings);
        if (direct_cold_store_) return;

        check_direct_vram(false);
        auto layout = DirectStore::make_layout(direct_sources_, {K31_MOE_LAYERS, unsigned(E), K31_GATE_BYTES});
        const size_t bytes = layout.mapping_bytes;
        // Preserve uncapped legacy non-K1 loads, but never admit an expanded plan without a cap.
        const bool capped = fable_k1_ || mutable_per_layer > 4;
        const size_t payload_cap = capped ? k31_strata_fable::max_cold_payload : size_t(0);
        if (capped && layout.payload_bytes > payload_cap)
            throw std::runtime_error("Strata direct store payload of " + std::to_string(layout.payload_bytes) +
                                     " bytes exceeds the cap of " +
                                     std::to_string(payload_cap) + " bytes");
        const size_t replaced = (mul1_ ? size_t(mul1_->config.end) * size_t(E) : 0) +
            (late_ ? size_t(93-late_->bank.header().first) * size_t(E) : 0);
        const size_t frozen = size_t(K31_MOE_LAYERS) * size_t(E) - replaced - layout.payload_bytes / K31_EXP_BYTES;
        fprintf(stderr, "[K31-Strata DIRECT PLAN] experts=%d full_seed_plan=%d frozen_full=%zu packed_bytes=%zu available_bytes=%zu\n",
                E, int(direct_full_seed_plan()), frozen, bytes, k31_host_budget::read().available);
        auto options = DirectStore::default_options();
        options.manifest = "/var/tmp/k31-coldstore/strata" + std::to_string(E) + ".cold.json";
        // Every memory limit this load runs under, in one line and from the built library, so that
        // a run log states its own limits. A payload cap of 0 means that no cap applies.
        if (mul1_) {
            options.backing_directory /= "kmul";
            options.manifest += ".kmul";
            fprintf(stderr, "[K31-Strata KMUL] replaced=%zu mmap_bytes=%llu staging_per_rank=%zu\n",
                    replaced, (unsigned long long)mul1_->bank.header().total_file_bytes, Compact::bytes);
        }
        if (late_) {
            options.backing_directory /= "late-all3";
            options.manifest += ".late-all3";
        }
        if (mqr_) {
            // Never modify a persistent tmpfs/hugetlbfs cache or its seal.
            options.backing_directory.clear();
            options.manifest += ".mqr";
        }
        const bool headless = direct_headless();
        fprintf(stderr, "[K31-Strata DIRECT FLOORS] host_available_floor_bytes=%zu payload_cap_bytes=%zu "
                        "headless=%d card_free_floor_bytes_rank0=%zu card_free_floor_bytes_other=%zu\n",
                options.min_free_bytes, payload_cap, int(headless),
                k31_mxfp4_sidecar::effective_minimum_free(0, headless, true, card_floor_v2_),
                k31_mxfp4_sidecar::effective_minimum_free(1, headless, true, card_floor_v2_));
        auto store = std::make_unique<DirectStore>(std::move(layout), options);
        if (mqr_) {
            for (int l=1;l<=K31_MOE_LAYERS;++l) if (mqr_->active(l)) {
                for (int e=0;e<616;++e) if (mqr_->contains(l,e)) {
                    int slot=store->cold_offset(l-1,e);
                    if (slot<0) continue; // fixed full seeds use their private upload buffer
                    size_t off=size_t(slot)*K31_GATE_BYTES;
                    mqr_->install(l,e,store->host(l-1,0)+off,store->host(l-1,1)+off,
                                  store->host(l-1,2)+off,store->backing());
                }
            }
        }
        store->register_devices();
        check_direct_vram(true);
        PinSpans borrowed;
        for (unsigned l = 0; l < K31_MOE_LAYERS; ++l) {
            const size_t count = std::count_if(direct_sources_[l].widths.begin(), direct_sources_[l].widths.end(),
                                               [](auto width) { return width != 12; });
            if (!count) continue;
            for (unsigned slab = 0; slab < 3; ++slab) {
                const auto base = reinterpret_cast<uintptr_t>(store->host(l, slab));
                auto span = PinSpan{base + count * K31_GATE_BYTES, false};
                span.mapped_checked = (1u << n_gpus_) - 1;
                for (int rank = 0; rank < n_gpus_; ++rank)
                    span.mapped[rank] = store->device(gpus_[rank].dev_id, l, slab);
                borrowed.emplace(base, span);
            }
        }
        // This path replaces the legacy GGUF registrations for every routed layer.
        GGML_ASSERT(pin_spans_.empty());
        pin_spans_.swap(borrowed);
        pinned_bytes_total_ = store->registration_bytes();
        direct_cold_store_ = std::move(store);
        fprintf(stderr, "[K31-Strata DIRECT] frozen_full=%zu packed_bytes=%zu register_bytes=%zu\n",
                frozen, bytes, pinned_bytes_total_);
    }

    bool direct_fixed(int il, int expert) const {
        return direct_cold_store_ && direct_cold_store_->cold_offset(il - 1, expert) < 0;
    }

    // ---- K31_STRATA_ADAPTIVE_CACHE / _PREFETCH (k31_adaptive_cache_wire); adaptive_ is null when off ----
    // The engine is about to seed or invalidate layer il. Lets every copy the adapter issued land
    // first, so no copy writes a slot after the engine refills it, then marks the layer for a
    // re-sync from the arena before the next layer the adapter handles.
    void adaptive_residency_changed(int il) {
        k31_adaptive_cache_wire::Wire& w = *adaptive_;
        for (int g = 0; g < k31_adaptive_cache_wire::kRanks && g < n_gpus_; ++g) {
            if (!w.pending(g)) continue;
            K31_CUDA_CHECK(cudaEventSynchronize(gpus_[g].ev_adaptive_pf));
            w.landed(g);
        }
        w.residency_changed(il);
    }

    // Starts the adapter on the first decode or verify layer, logs each change of its state once,
    // and opens this layer on it. True: the adapter handles the layer (tokens[u] is set).
    bool adaptive_begin(int il, int E, bool prompt, int seq_tok_offset, int n_tok, int U, const int* uniq_exps,
                        int (*requested_width)[K31_MAX_TOK], const bool* initially_hot, uint8_t* tokens) {
        namespace acw = k31_adaptive_cache_wire;
        acw::Wire& w = *adaptive_;
        const bool decode = !prompt && seq_tok_offset == 0 && n_tok >= 1 && n_tok <= K31_MAX_TOK;
        if (decode && w.state == acw::State::kWaiting) {
            acw::Arena& A = adaptive_arena_;
            A = acw::Arena{};
            A.cache_gpu = &cache_gpu_[0][0];
            A.cache_slot = &cache_slot_[0][0];
            A.resident = &resident_stripes_[0][0];
            A.stride = K31_MAX_EXPS;
            A.ranks = n_gpus_;
            for (int g = 0; g < n_gpus_ && g < acw::kRanks; ++g) {
                auto& ctx = gpus_[g];
                const bool sized = ctx.slot_exp.size() == size_t(ctx.n_cache_slots) &&
                                   ctx.slot_il.size() == size_t(ctx.n_cache_slots) &&
                                   (ctx.slot_widths.empty() || ctx.slot_widths.size() >= size_t(ctx.n_cache_slots));
                if (!sized) A.ranks = 0;   // refused by start()
                A.slot_exp[g] = ctx.slot_exp.data();
                A.slot_il[g] = ctx.slot_il.data();
                A.fill[g] = ctx.layer_fill;
                A.beg[g] = ctx.layer_beg;
                A.end[g] = ctx.layer_end;
                A.width[g] = ctx.slot_widths.empty() ? nullptr : ctx.slot_widths.data();
                A.slots[g] = ctx.n_cache_slots;
            }
            const auto fixed = [](const void* self, int layer, int expert) {
                return static_cast<const K31StrataRuntime*>(self)->direct_fixed(layer, expert);
            };
            if (w.start(A, K31_MOE_LAYERS, E, fixed, this) && w.prefetch()) {
                int prev_dev = 0;
                K31_CUDA_CHECK(cudaGetDevice(&prev_dev));
                for (int g = 0; g < acw::kRanks; ++g) {
                    K31_CUDA_CHECK(cudaSetDevice(gpus_[g].dev_id));
                    K31_CUDA_CHECK(cudaEventCreateWithFlags(&gpus_[g].ev_adaptive_pf, cudaEventDisableTiming));
                }
                K31_CUDA_CHECK(cudaSetDevice(prev_dev));
            }
        }
        if (!w.reported) {
            w.reported = true;
            fprintf(stderr, "[K31-Strata ADAPTIVE] layer %d: %s (%s)\n", il,
                    w.live() ? "live" : w.state == acw::State::kLost ? "lost: every rank back on the inherited rule"
                                                                    : "inert: the inherited rule stays in charge", w.why);
        }
        if (!w.live()) return false;
        uint8_t mask[K31_MAX_EXPS];
        for (int u = 0; u < U; ++u) {
            unsigned m = 0;
            for (int t = 0; t < n_tok; ++t) m |= unsigned(requested_width[u][t] > 0) << t;
            if (m == 0) m = 1;   // kept by a row whose stripe width rounds to zero: still one read
            mask[u] = uint8_t(m);
            tokens[u] = uint8_t(__builtin_popcount(m));
        }
        if (!decode || !w.begin(adaptive_arena_, il, uniq_exps, mask, U)) { ++w.t.held; return false; }
        for (int u = 0; u < U; ++u) {
            const int e = uniq_exps[u];
            if (initially_hot[e]) w.hit(cache_gpu_[il][e], il, e, tokens[u]);
        }
        return true;
    }

    // The inherited promotion test without the CRF floor; a frozen full-width record never moves.
    bool adaptive_promotable(int il, int u, const int* uniq_exps, const bool* initially_hot, bool use_conf,
                             const float* expert_conf) const {
        const int e = uniq_exps[u];
        return !straggler_pack_ && !(mixed_arena_ && initially_hot[e]) && !direct_fixed(il, e) &&
               (!use_conf || draft_conf_promo_min_ == 0.0f || expert_conf[u] >= draft_conf_promo_min_);
    }

    // A copy into a slot of `layer` can go straight from registered host memory to the arena.
    bool adaptive_can_copy(int layer, int E, int expert, int stripes) const {
        const auto& ls = layer_layout_[layer];
        if (!ls.initialized || !(ls.swizzled || ls.matryoshka_12s) || !layer_seeded_[layer]) return false;
        if (late_active(layer, E) || mul1_active(layer, E) || direct_fixed(layer, expert)) return false;
        if (stripes < 1 || stripes > 12 || (!ls.matryoshka_12s && stripes != 12)) return false;
        return expert_range_is_pinned(layer_exp_desc_[layer][expert], 0, size_t(stripes) * K31_STRIPE_BYTES);
    }

    // Closes the layer on every rank. With prefetch on, settles the copies of the layer before and
    // enqueues this layer's L -> L+1 copies on each rank's DMA stream, behind this layer's own
    // copies; the rank's hot and cold streams wait for them before any later kernel.
    void adaptive_close(int il, int E) {
        namespace acw = k31_adaptive_cache_wire;
        namespace acr = k31_adaptive_cache_runtime;
        acw::Wire& w = *adaptive_;
        acr::Copy copies[acr::kMaxPrefetch];
        int prev_dev = 0;
        bool switched = false;
        for (int g = 0; g < acw::kRanks; ++g) {
            auto& ctx = gpus_[g];
            if (w.pending(g)) {
                cudaError_t q = cudaEventQuery(ctx.ev_adaptive_pf);
                if (q == cudaErrorNotReady && w.pending(g) + acr::kMaxPrefetch > acw::kPending) {
                    ++w.t.waits;
                    q = cudaEventSynchronize(ctx.ev_adaptive_pf);
                }
                if (q == cudaSuccess) w.landed(g);
                else if (q != cudaErrorNotReady) K31_CUDA_CHECK(q);
            }
            const int n = w.close(g, copies);
            bool can[acr::kMaxPrefetch];
            for (int i = 0; i < n; ++i)
                can[i] = adaptive_can_copy(copies[i].layer, E, copies[i].expert, ctx.slot_width(copies[i].slot));
            const int issued = n ? w.place(adaptive_arena_, g, copies, n, can) : 0;
            for (int i = 0; i < issued; ++i) {
                const acr::Copy& c = copies[i];
                if (!switched) {
                    K31_CUDA_CHECK(cudaGetDevice(&prev_dev));
                    switched = true;
                }
                K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                upload_expert_h2d(layer_exp_desc_[c.layer][c.expert], ctx.arena_slot(c.slot), nullptr,
                                  ctx.dma_stream, ctx.slot_width(c.slot));
            }
            if (issued) {
                K31_CUDA_CHECK(cudaEventRecord(ctx.ev_adaptive_pf, ctx.dma_stream));
                K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.hot_stream, ctx.ev_adaptive_pf, 0));
                K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_adaptive_pf, 0));
            }
        }
        w.end();
        if (switched) K31_CUDA_CHECK(cudaSetDevice(prev_dev));
        (void)il;
    }

    static size_t reclaim_gguf_cache(const HostMapping& mapping, uintptr_t pos, size_t len, size_t page) {
        void* ptr = reinterpret_cast<void*>(pos);
        std::vector<unsigned char> resident(len / page);
        if (mincore(ptr, len, resident.data()) != 0) return 0;
        const size_t cached = page * std::count_if(resident.begin(), resident.end(), [](auto flags) { return flags & 1; });
        if (!cached) return 0;
        const int fd = open_mapped_gguf(mapping, pos);
        if (fd < 0) return 0;
        // Drop read-only shared PTEs first so fadvise can evict the clean pages.
        const off_t offset = mapping.file_offset + (pos - mapping.begin);
        const bool advised = madvise(ptr, len, MADV_DONTNEED) == 0 &&
            posix_fadvise(fd, offset, len, POSIX_FADV_DONTNEED) == 0;
        close(fd);
        return advised ? cached : 0;
    }

    size_t reclaim_unpinned_gguf_cache(const std::vector<HostMapping>& mappings, const HostMapping& active,
                                      uintptr_t pos, size_t page, size_t normal_floor) const {
        constexpr size_t max_span = size_t(4) << 30;
        constexpr size_t limit = size_t(24) << 30;
        const size_t target = normal_floor + (size_t(5) << 30);
        const auto release = [&](const HostMapping& vma, uintptr_t start) -> size_t {
            if (!vma.file_read_only || !vma.file_shared || vma.pathname.size() < 5 ||
                vma.pathname.compare(vma.pathname.size() - 5, 5, ".gguf") != 0) return 0;
            auto last_pin = pin_spans_.lower_bound(vma.end);
            if (last_pin != pin_spans_.begin()) start = std::max(start, std::prev(last_pin)->second.end);
            if (start >= vma.end) return 0;
            const size_t bytes = std::min(max_span, size_t(vma.end - start));
            return reclaim_gguf_cache(vma, vma.end - bytes, bytes, page);
        };
        size_t advised = release(active, pos);
        size_t normal = k31_host_budget::normal_non_cma_headroom();
        for (const auto& vma : mappings) {
            if (advised >= limit || normal >= target) break;
            if (vma.begin == active.begin) continue;
            const size_t cached = release(vma, vma.begin);
            if (cached) {
                advised += cached;
                normal = k31_host_budget::normal_non_cma_headroom();
            }
        }
        return advised;
    }

    static cudaError_t register_cow_span(uintptr_t pos, size_t len, const HostMapping& mapping, unsigned flags) {
        const int fd = open_mapped_gguf(mapping, pos);
        if (fd < 0) return cudaErrorOperatingSystem;
        void* ptr = reinterpret_cast<void*>(pos);
        const off_t file_off = mapping.file_offset + (pos - mapping.begin);
        cudaError_t err = cudaErrorOperatingSystem;
        if (mmap(ptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, fd, file_off) == ptr) {
            // Register writable private pages so CUDA can fault them in without modifying the GGUF.
            (void)madvise(ptr, len, MADV_HUGEPAGE);
            err = cudaHostRegister(ptr, len, flags);
        } else {
            fprintf(stderr, "[K31-Strata] In-place GGUF COW mmap failed: %s\n", strerror(errno));
        }
        if (err == cudaSuccess) {
            (void)posix_fadvise(fd, file_off, len, POSIX_FADV_DONTNEED);
        } else if (mmap(ptr, len, PROT_READ, MAP_SHARED | MAP_FIXED, fd, file_off) != ptr) {
            fprintf(stderr, "[K31-Strata FATAL] Failed to restore GGUF after COW registration failure: %s\n", strerror(errno));
            std::abort();
        }
        close(fd);
        return err;
    }

    cudaError_t register_pin_span(uintptr_t pos, size_t len, const HostMapping& mapping) {
        if (pos < mapping.begin || pos >= mapping.end || len > mapping.end - pos) return cudaErrorInvalidValue;
        void* ptr = reinterpret_cast<void*>(pos);
        bool read_only = mapping.file_read_only;
        bool cow = read_only && !pin_read_only_supported_;
        const unsigned flags = cudaHostRegisterPortable | (read_only ? cudaHostRegisterReadOnly : 0);
        bool mapped = (sm_dma_ || auto_dma_) && (!read_only || allow_read_only_sm_dma_);
        auto err = cow ? cudaErrorNotSupported : cudaHostRegister(ptr, len, flags | (mapped ? cudaHostRegisterMapped : 0));
        if (!cow && read_only && mapped && err == cudaErrorInvalidValue) {
            cudaGetLastError();
            err = cudaHostRegister(ptr, len, flags);
            if (err == cudaSuccess) {
                mapped = allow_read_only_sm_dma_ = false;
                fprintf(stderr, "[K31-Strata v12] Read-only registration uses copy-engine DMA (mapped registration rejected)\n");
            }
        }
        if (read_only && err == cudaErrorNotSupported) {
            cudaGetLastError();
            pin_read_only_supported_ = false;
            cow = true;
            read_only = false;
            mapped = sm_dma_ || auto_dma_;
            err = register_cow_span(pos, len, mapping, cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0));
        }
        if (err == cudaSuccess) {
            PinSpan span{pos + len, true};
            span.allow_sm_dma = mapped;
            span.read_only = read_only;
            pin_spans_.emplace(pos, span);
            pinned_bytes_total_ += len;
            if (read_only) pinned_read_only_bytes_ += len;
            if (cow) pinned_cow_bytes_ += len;
        }
        return err;
    }

    void register_cold_intervals(int il, int E, int first_slab, int last_slab) {
        const long page_size = sysconf(_SC_PAGESIZE);
        if (!pin_supported_ || page_size <= 0 || (pin_cap_bytes_ && pinned_bytes_total_ >= pin_cap_bytes_)) return;
        const uintptr_t page = uintptr_t(page_size);
        const uintptr_t mask = page - 1;
        std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
        ranges.reserve(3 * E);
        for (int e = 0; e < E; ++e) {
            const auto& desc = layer_exp_desc_[il][e];
            if (desc.initial_seed) continue;
            for (int i = 0; i < desc.n_segs; ++i) {
                const auto& seg = desc.segs[i];
                const size_t begin_off = std::max(seg.dst_off, first_slab * K31_GATE_BYTES);
                const size_t end_off = std::min(seg.dst_off + seg.len, last_slab * K31_GATE_BYTES);
                if (begin_off >= end_off) continue;
                const uintptr_t pos = reinterpret_cast<uintptr_t>(seg.ptr);
                if (seg.len > UINTPTR_MAX - pos || mask > UINTPTR_MAX - pos - seg.len) continue;
                ranges.emplace_back((pos + begin_off - seg.dst_off) & ~mask,
                                    (pos + end_off - seg.dst_off + mask) & ~mask);
            }
        }
        std::sort(ranges.begin(), ranges.end());
        const auto mappings = host_mappings();
        auto mapping = mappings.begin();
        const auto gib = [](const char* name, int fallback, int minimum) {
            const char* env = std::getenv(name);
            return size_t(env ? std::max(minimum, std::atoi(env)) : fallback) << 30;
        };
        const size_t reserve = gib("K31_STRATA_MIN_UNPINNED_GIB", 76, 16);
        const size_t live_floor = gib("K31_STRATA_MIN_LIVE_AVAIL_GIB", 24, 8);
        const size_t normal_floor = size_t(env_int("K31_STRATA_MIN_NORMAL_MIB", 2048, 1024, 32768)) << 20;
        constexpr size_t slice = size_t(512) << 20;
        constexpr size_t reclaim_limit = size_t(8) << 30;
        bool reclaimed_gguf_cache = false;
        for (size_t i = 0; i < ranges.size(); ++i) {
            auto [pos, end] = ranges[i];
            while (i + 1 < ranges.size() && ranges[i + 1].first <= end) {
                end = std::max(end, ranges[++i].second);
            }
            while (pos < end) {
                auto covering = pin_span_at(pos);
                if (covering != pin_spans_.end()) {
                    pos = covering->second.end;
                    continue;
                }
                auto next = pin_spans_.lower_bound(pos);
                while (mapping != mappings.end() && mapping->end <= pos) ++mapping;
                if (mapping == mappings.end()) return;
                if (pos < mapping->begin) {
                    pos = mapping->begin;
                    continue;
                }
                const bool read_only = mapping->file_read_only;
                if ((!read_only && !mapping->private_rw) ||
                    (read_only && pin_read_only_failed_)) {
                    pos = mapping->end;
                    continue;
                }
                const uintptr_t limit = std::min({end, mapping->end,
                    next == pin_spans_.end() ? end : next->first});
                auto host = k31_host_budget::read();
                size_t cap = host.total > reserve ? host.total - reserve : 0;
                if (pin_cap_bytes_ > 0) cap = std::min(cap, pin_cap_bytes_);
                cap = cap > pinned_bytes_total_ ? cap - pinned_bytes_total_ : 0;
                size_t normal = k31_host_budget::normal_non_cma_headroom();
                if (cap && read_only && mapping->file_shared && !pin_read_only_supported_ &&
                    !reclaimed_gguf_cache &&
                    normal <= normal_floor + slice + slice / 4 && host.inactive_file > reclaim_limit) {
                    reclaimed_gguf_cache = true;
                    const size_t bytes = reclaim_unpinned_gguf_cache(mappings, *mapping, pos, page, normal_floor);
                    host = k31_host_budget::read();
                    const size_t normal_after = k31_host_budget::normal_non_cma_headroom();
                    fprintf(stderr, "[K31-Strata v12] GGUF cache trim: resident advised %.3f GiB, Normal %.3f -> %.3f GiB\n",
                            double(bytes) / (1ULL << 30), double(normal) / (1ULL << 30), double(normal_after) / (1ULL << 30));
                    normal = normal_after;
                }
                if (!trimmed_pinning_cache_ && normal <= normal_floor + slice + slice / 4 &&
                    host.inactive_file > (size_t(6) << 30) && host.available > (size_t(22) << 30) &&
                    env_int("K31_STRATA_TRIM_PINNING_CACHE", 0, 0, 1) != 0) {
                    trimmed_pinning_cache_ = true;
                    reclaim_file_cache_for_registration(page, normal, host);
                    host = k31_host_budget::read();
                    normal = k31_host_budget::normal_non_cma_headroom();
                }
                lowest_normal_headroom_ = std::min(lowest_normal_headroom_, normal);
                lowest_live_headroom_ = std::min(lowest_live_headroom_, host.available);
                const size_t host_payload = k31_host_budget::registration_payload_limit(host.available, live_floor);
                const size_t normal_payload = k31_host_budget::registration_payload_limit(normal, normal_floor);
                const size_t chunk = read_only && !pinned_read_only_bytes_ && !pinned_cow_bytes_ ? size_t(4) << 20 : slice;
                const size_t len = std::min({size_t(limit - pos), cap, chunk, host_payload, normal_payload}) & ~mask;
                if (!len || !k31_host_budget::can_register(host.available, live_floor, len) ||
                    !k31_host_budget::can_register(normal, normal_floor, len)) {
                    if (!logged_ram_guard_) {
                        logged_ram_guard_ = true;
                        fprintf(stderr, "[K31-Strata v12] Registration budget: pinned %.2f GiB, available %.2f GiB, Normal non-CMA above high %.2f GiB\n",
                                double(pinned_bytes_total_) / (1ULL << 30), double(host.available) / (1ULL << 30), double(normal) / (1ULL << 30));
                    }
                    return;
                }
                const auto err = register_pin_span(pos, len, *mapping);
                if (err != cudaSuccess) {
                    cudaGetLastError();
                    // Count RW and RO failures separately; a rejected mmap must not disable DIO registration.
                    int& failures = pin_fail_count_[read_only];
                    if (++failures <= 2) {
                        fprintf(stderr, "[K31-Strata v12] Layer %d %s cold registration failed (%zu bytes): %s\n",
                                il, read_only ? "read-only" : "private RW", len, cudaGetErrorString(err));
                    }
                    if (read_only && !pinned_read_only_bytes_ && !pinned_cow_bytes_ && failures >= 2) pin_read_only_failed_ = true;
                    if (!read_only && !pinned_bytes_total_ && failures >= 2) pin_supported_ = false;
                    return;
                }
                pos += len;
            }
        }
    }

    bool expert_range_is_pinned(const ExpertHostDesc& desc, size_t first, size_t last) const {
        if (desc.all_pinned) return true;
        for (int s = 0; s < desc.n_segs && desc.segs[s].dst_off < last; ++s) {
            const auto& seg = desc.segs[s];
            const auto copy = k31_mixed_arena::intersect_copy_range(seg.dst_off, seg.len, first, last);
            if (copy.length && !seg.pinned &&
                !range_is_pinned(seg.ptr + (copy.offset - seg.dst_off), copy.length)) return false;
        }
        return true;
    }

    bool prefix_is_pinned(const ExpertHostDesc& desc, size_t max_bytes) const {
        return expert_range_is_pinned(desc, 0, max_bytes);
    }

    void stage_expert_range(const ExpertHostDesc& desc, uint8_t* dst, int first_stripe,
                            int last_stripe, std::vector<CopyJob>& jobs) const {
        const size_t first = size_t(first_stripe) * K31_STRIPE_BYTES;
        const size_t last = size_t(last_stripe) * K31_STRIPE_BYTES;
        if (expert_range_is_pinned(desc, first, last)) return;
        for (int s = 0; s < desc.n_segs && desc.segs[s].dst_off < last; ++s) {
            const auto& seg = desc.segs[s];
            const auto copy = k31_mixed_arena::intersect_copy_range(seg.dst_off, seg.len, first, last);
            if (copy.length) {
                jobs.push_back({dst + copy.offset, seg.ptr + (copy.offset - seg.dst_off), copy.length});
            }
        }
    }

    int resident_prefix_width(int il, int e, int requested) const {
        if (!suffix_fetch_ || cache_gpu_[il][e] < 0 || cache_slot_[il][e] < 0) return 0;
        return k31_mixed_arena::reusable_prefix(il, matry_deep_min_il_, resident_stripes_[il][e], requested);
    }

    void upload_expert_h2d(const ExpertHostDesc& desc, uint8_t* gpu_dst,
                           const uint8_t* staged_pinned_src, cudaStream_t st, int n_stripes,
                           DmaGatherBatch* batch = nullptr, int rank = 0, int stage_prefix = 0) const {
        const size_t first = size_t(stage_prefix) * K31_STRIPE_BYTES;
        const size_t last = size_t(n_stripes) * K31_STRIPE_BYTES;
        auto* stats = dma_stats();
        if (!expert_range_is_pinned(desc, first, last)) {
            if (batch && (coalesce_seams_ || auto_dma_)) flush_dma_gather(*batch, st, stats);
            submit_dma_copy(gpu_dst + first, staged_pinned_src + first, last - first, st, stats);
            return;
        }
        for (int s = 0; s < desc.n_segs && desc.segs[s].dst_off < last; ++s) {
            const auto& seg = desc.segs[s];
            const auto copy = k31_mixed_arena::intersect_copy_range(seg.dst_off, seg.len, first, last);
            if (!copy.length) continue;
            const auto* src = seg.ptr + (copy.offset - seg.dst_off);
            size_t bytes = copy.length;
            if (coalesce_seams_) {
                while (s + 1 < desc.n_segs && copy.offset + bytes < last) {
                    const auto& next = desc.segs[s + 1];
                    if (next.dst_off != copy.offset + bytes ||
                        reinterpret_cast<uintptr_t>(next.ptr) != reinterpret_cast<uintptr_t>(src) + bytes) break;
                    bytes += std::min(next.len, last - next.dst_off);
                    ++s;
                }
            }
            dma_h2d_zc(gpu_dst + copy.offset, src, bytes, st, batch, rank);
        }
    }

    void upload_expert_staging(const GpuWorkerCtx& ctx, const ExpertHostDesc& desc, uint8_t* dst,
                               const uint8_t* bounce, int requested, int resident_slot, int prefix,
                               DmaGatherBatch& batch, int rank, bool force_ce = false) const {
        if (prefix) {
            GGML_ASSERT(resident_slot >= 0 && ctx.slot_width(resident_slot) == prefix);
            K31_CUDA_CHECK(cudaMemcpyAsync(dst, ctx.arena_slot(resident_slot),
                                          size_t(prefix) * K31_STRIPE_BYTES, cudaMemcpyDeviceToDevice,
                                          ctx.dma_stream));
        }
        // A null batch sends each pinned span through async H2D on the same DMA stream.
        auto* gather = force_ce ? nullptr : demand_dma_batch(batch, requested - prefix, ctx.dma_stream);
        upload_expert_h2d(desc, dst, bounce, ctx.dma_stream, requested, gather, rank, prefix);
    }

    DmaGatherBatch* demand_dma_batch(DmaGatherBatch& batch, int stripes, cudaStream_t stream) const {
        if (sm_dma_ || (auto_dma_ && stripes <= auto_sm_max_stripes_)) return &batch;
        if (auto_dma_) flush_dma_gather(batch, stream, dma_stats());
        return nullptr;
    }

    const float* get_or_load_layer_bias(int il, const ggml_tensor* exp_probs_b, int E) {
        ensure_initialized();
        if (!exp_probs_b || !exp_probs_b->data || il < 0 || il >= K31_MAX_LAYERS) return nullptr;
        if (k31_buffer_is_direct_host(exp_probs_b->buffer)) {
            return (const float*)exp_probs_b->data;
        }
        if (bias_cached_tensor_[il] == exp_probs_b &&
            bias_cached_buf_[il]    == exp_probs_b->buffer &&
            bias_cached_ptr_[il]    == exp_probs_b->data &&
            bias_cached_len_[il]    == E) {
            return bias_host_cache_[il];
        }
        std::lock_guard<std::mutex> lk(layer_layout_mtx_);
        if (bias_cached_tensor_[il] == exp_probs_b &&
            bias_cached_buf_[il]    == exp_probs_b->buffer &&
            bias_cached_ptr_[il]    == exp_probs_b->data &&
            bias_cached_len_[il]    == E) {
            return bias_host_cache_[il];
        }
        int prev_dev = 0;
        if (n_gpus_ > 0) cudaGetDevice(&prev_dev);
        ggml_backend_tensor_get(exp_probs_b, bias_host_cache_[il], 0, (size_t)E * sizeof(float));
        if (n_gpus_ > 0) K31_CUDA_CHECK(cudaSetDevice(prev_dev));
        bias_cached_len_[il]    = E;
        bias_cached_ptr_[il]    = exp_probs_b->data;
        bias_cached_buf_[il]    = exp_probs_b->buffer;
        bias_cached_tensor_[il] = exp_probs_b;
        return bias_host_cache_[il];
    }

    void invalidate_layer_cache_unlocked(int il) {
        if (adaptive_) adaptive_residency_changed(il);
        layer_seeded_[il] = false;
        for (int e = 0; e < K31_MAX_EXPS; ++e) {
            cache_gpu_[il][e]  = -1;
            cache_slot_[il][e] = -1;
            resident_stripes_[il][e] = 0;
        }
        for (int g = 0; g < n_gpus_; ++g) {
            auto& ctx = gpus_[g];
            ctx.layer_fill[il] = 0;
            for (int s = ctx.layer_beg[il]; s < ctx.layer_end[il]; ++s) {
                ctx.slot_il[s]  = -1;
                ctx.slot_exp[s] = -1;
            }
        }
    }

    static bool is_host_range_private_rw(const std::vector<HostMapping>& mappings, const void* ptr, size_t len) {
        uintptr_t pos = reinterpret_cast<uintptr_t>(ptr);
        if (!ptr || !len || len > UINTPTR_MAX - pos) return false;
        const uintptr_t end = pos + len;
        for (const auto& mapping : mappings) {
            if (mapping.end <= pos) continue;
            if (mapping.begin > pos || !mapping.private_rw) return false;
            pos = mapping.end;
            if (pos >= end) return true;
        }
        return false;
    }

    void report_layer_pins(int il, LayerLayoutState& layer) {
        int covered[3] = {}, cold = 0;
        for (int e = 0; e < layer.n_exp; ++e) {
            auto& desc = layer_exp_desc_[il][e];
            desc.all_pinned = true;
            for (int i = 0; i < desc.n_segs; ++i) {
                auto& seg = desc.segs[i];
                seg.pinned = range_is_pinned(seg.ptr, seg.len);
                desc.all_pinned &= seg.pinned;
            }
            if (desc.initial_seed) continue;
            ++cold;
            for (int slab = 0; slab < 3; ++slab) {
                covered[slab] += prefix_is_pinned(desc, (slab + 1) * K31_GATE_BYTES);
            }
        }
        layer.any_unpinned = covered[2] != cold;
        layer.prefix_pin_complete = covered[1] == cold;
        constexpr double gib = double(1ULL << 30);
        fprintf(stderr, "[K31-Strata v12] Layer %d cold pin coverage %d/%d (4s=%d 8s=%d 12s=%d), "
                        "seeds=%d, registered=%.3f GiB (read-only=%.3f GiB, cow_mmap=%.3f GiB, %zu spans), "
                        "pinned_bytes_total=%zu pinned_read_only_bytes=%zu pinned_cow_bytes=%zu, min Normal=%.3f GiB, min live=%.3f GiB\n",
                il, covered[2], cold, covered[0], covered[1], covered[2], layer.n_exp - cold,
                pinned_bytes_total_ / gib, pinned_read_only_bytes_ / gib, pinned_cow_bytes_ / gib, pin_spans_.size(),
                pinned_bytes_total_, pinned_read_only_bytes_, pinned_cow_bytes_,
                lowest_normal_headroom_ == SIZE_MAX ? 0.0 : lowest_normal_headroom_ / gib,
                lowest_live_headroom_ == SIZE_MAX ? 0.0 : lowest_live_headroom_ / gib);
    }

    int num_gpus() {
        ensure_initialized();
        return n_gpus_;
    }

    uint64_t prof_calls() {
        ensure_initialized();
        return prof_calls_;
    }

    void reset_for_test() {
        ensure_initialized();
        std::lock_guard<std::mutex> lk(layer_layout_mtx_);
        int prev_dev = 0;
        if (n_gpus_ > 0) {
            cudaGetDevice(&prev_dev);
            for (int g = 0; g < n_gpus_; ++g) {
                K31_CUDA_CHECK(cudaSetDevice(gpus_[g].dev_id));
                K31_CUDA_CHECK(cudaDeviceSynchronize());
            }
            K31_CUDA_CHECK(cudaSetDevice(prev_dev));
            for (const auto& [base, span] : pin_spans_) {
                if (span.owned) (void)cudaHostUnregister(reinterpret_cast<void*>(base));
            }
            cudaGetLastError();
        }
        pin_spans_.clear();
        direct_cold_store_.reset();
        direct_sources_.clear();
        mqr_copies_.clear();
        pinned_bytes_total_ = pinned_read_only_bytes_ = pinned_cow_bytes_ = 0;
        lowest_normal_headroom_ = lowest_live_headroom_ = SIZE_MAX;
        pin_fail_count_ = {};
        pin_read_only_failed_ = false;
        allow_read_only_sm_dma_ = true;
        deferred_slab_layers_.reset();
        logged_ram_guard_   = false;
        trimmed_pinning_cache_ = false;
        pin_supported_      = (n_gpus_ > 0);
        loop_exact_alarm_   = false;
        prof_calls_         = 0;
        pin_decode_calls_ = pin_decode_direct_ = pin_decode_bounce_ = pin_decode_seed_ = 0;
        pin_decode_requests_ = pin_decode_bounce_requests_ = 0;
        pin_steered_hits_ = pin_steered_routes_ = pin_natural_hits_ = pin_natural_routes_ = 0;
        pin_decode_copy_us_ = 0.0;
        dma_stats_ = {};
        ce_seam_rejected_ = {};
        for (int il = 0; il < K31_MAX_LAYERS; ++il) {
            invalidate_layer_cache_unlocked(il);
            layer_layout_[il]       = LayerLayoutState{};
            layer_clock_[il]        = 0;
            prefill_tok_acc_[il]    = 0;
            bias_cached_ptr_[il]    = nullptr;
            bias_cached_buf_[il]    = nullptr;
            bias_cached_tensor_[il] = nullptr;
            bias_cached_len_[il]    = 0;
            for (int e = 0; e < K31_MAX_EXPS; ++e) {
                layer_exp_desc_[il][e]    = ExpertHostDesc{};
                crf_[il][e]               = 0.0f;
                raw_decode_counts_[il][e] = 0;
                last_use_[il][e]          = 0;
            }
        }
        swizzled_layers_cnt_ = 0;
        swizzled_total_ms_   = 0.0;
    }

    // ------------------------------------------------------------------------
    // v10 Pillar #1: Once-per-Storage-Instance In-Place Permutation Cycle +
    // Option-1A Matrix Swizzler (2.71 MiB peak scratch RAM across 616 experts!)
    // ------------------------------------------------------------------------
    const LayerLayoutState& ensure_layer_host_layout(int il, const k31_strata_layer_args& args, const float* bias) {
        const auto& cur = layer_layout_[il];
        if (cur.initialized &&
            cur.n_exp     == args.n_expert &&
            cur.gate_base == args.gate_exps->data &&
            cur.up_base   == args.up_exps->data &&
            cur.down_base == args.down_exps->data &&
            cur.gate_buf  == args.gate_exps->buffer &&
            cur.up_buf    == args.up_exps->buffer &&
            cur.down_buf  == args.down_exps->buffer) {
            return cur;
        }

        std::lock_guard<std::mutex> lk(layer_layout_mtx_);
        auto& st = layer_layout_[il];
        if (st.initialized &&
            st.n_exp     == args.n_expert &&
            st.gate_base == args.gate_exps->data &&
            st.up_base   == args.up_exps->data &&
            st.down_base == args.down_exps->data &&
            st.gate_buf  == args.gate_exps->buffer &&
            st.up_buf    == args.up_exps->buffer &&
            st.down_buf  == args.down_exps->buffer) {
            return st;
        }

        if (st.initialized) {
            fprintf(stderr,
                    "[K31-Strata v10 FATAL] Target storage replacement on layer %d without process restart or k31_strata_reset_for_test(); refusing to alias/re-swizzle.\n",
                    il);
            std::abort();
        }

        const int E = args.n_expert;
        if (mxfp4_down_active_for_layer(il) && mxfp4_sidecar_.n_experts() != static_cast<uint32_t>(E)) {
            fprintf(stderr,
                    "[K31-Strata FATAL] MXFP4 Down sidecar n_experts=%u does not match layer %d n_expert=%d\n",
                    mxfp4_sidecar_.n_experts(), il, E);
            std::abort();
        }

        uint8_t* g_base = (uint8_t*)args.gate_exps->data;
        uint8_t* u_base = (uint8_t*)args.up_exps->data;
        uint8_t* d_base = (uint8_t*)args.down_exps->data;
        const size_t g_bytes = (size_t)E * K31_GATE_BYTES;
        const size_t u_bytes = (size_t)E * K31_UP_BYTES;
        const size_t d_bytes = (size_t)E * K31_DOWN_BYTES;

        auto non_overlapping = [](const uint8_t* a, size_t alen, const uint8_t* b, size_t blen) -> bool {
            const uintptr_t a0 = (uintptr_t)a, a1 = a0 + alen;
            const uintptr_t b0 = (uintptr_t)b, b1 = b0 + blen;
            return a1 <= b0 || b1 <= a0;
        };

        const bool strides_ok =
            args.gate_exps->view_src == nullptr && args.up_exps->view_src == nullptr && args.down_exps->view_src == nullptr &&
            args.gate_exps->nb[0] == 66 && args.gate_exps->nb[1] == (size_t)(K31_DIM   / 256) * 66 && args.gate_exps->nb[2] == K31_GATE_BYTES &&
            args.up_exps->nb[0]   == 66 && args.up_exps->nb[1]   == (size_t)(K31_DIM   / 256) * 66 && args.up_exps->nb[2]   == K31_UP_BYTES &&
            args.down_exps->nb[0] == 66 && args.down_exps->nb[1] == (size_t)(K31_INTER / 256) * 66 && args.down_exps->nb[2] == K31_DOWN_BYTES &&
            k31_buffer_is_direct_host(args.gate_exps->buffer) &&
            k31_buffer_is_direct_host(args.up_exps->buffer) &&
            k31_buffer_is_direct_host(args.down_exps->buffer) &&
            non_overlapping(g_base, g_bytes, u_base, u_bytes) &&
            non_overlapping(g_base, g_bytes, d_base, d_bytes) &&
            non_overlapping(u_base, u_bytes, d_base, d_bytes);

        const char* direct = direct_store_index();
        const auto mappings = strides_ok && (swizzle_host_ || direct) ? host_mappings() : std::vector<HostMapping>{};
        const bool writable_ok =
            is_host_range_private_rw(mappings, g_base, g_bytes) &&
            is_host_range_private_rw(mappings, u_base, u_bytes) &&
            is_host_range_private_rw(mappings, d_base, d_bytes);
        if (swizzle_host_ && strides_ok && !writable_ok && il <= 1) {
            fprintf(stderr,
                    "[K31-Strata v10 WARN] Layer %d expert storage is read-only or shared (e.g. PROT_READ mmap); falling back safely to non-swizzled RAW_IQ2 path.\n",
                    il);
        }

        const bool is_matry12   = matryoshka_12s_env_ && strides_ok;
        if (mixed_arena_ && (!is_matry12 || il < 1 || il > K31_MOE_LAYERS)) {
            fprintf(stderr, "[K31-Strata] Mixed arena requires the 92-layer 616-expert Matryoshka-12S layout\n");
            std::abort();
        }
        if (direct) {
            const bool layout_ok = (is_matry12 && mixed_arena_) || (!is_matry12 && !mixed_arena_);
            if (!layout_ok || E <= 0 || E > K31_MAX_EXPS || n_gpus_ < 1 || il < 1 || il > K31_MOE_LAYERS)
                throw std::runtime_error("Strata direct cold store requires either Matryoshka-12S with mixed arena or full-width non-Matryoshka IQ2_XXS with K31_STRATA_MIXED_ARENA=0");
            ensure_direct_store(direct, il, args, mappings);
        }
        const bool patched = mqr_ && mqr_->active(il);
        if (patched && (!is_matry12 || E!=616))
            throw std::runtime_error("MQR requires 616 contiguous MATRY_12S experts");
        const bool do_transpose = !direct && !patched && swizzle_host_ && strides_ok && writable_ok;
        const bool do_swizzle   = !is_matry12 && do_transpose;
        const auto seeds = layer_seed_order(il, E, bias);
        bool seeded[K31_MAX_EXPS] = {};
        for (int e : seeds) seeded[e] = true;
        int host_order[K31_MAX_EXPS];
        int host_pos[K31_MAX_EXPS];
        if (do_transpose) {
            // Pack previously separate cold runs into a single logical host prefix.
            // Seed residency and promotion continue to use the original expert IDs.
            int cold_pos = 0;
            int seed_pos = E - int(seeds.size());
            for (int e = 0; e < E; ++e) {
                const int pos = seeded[e] ? seed_pos++ : cold_pos++;
                host_order[pos] = e;
                host_pos[e] = pos;
            }
            auto t_sw0 = std::chrono::steady_clock::now();
            const int n_mat = 3 * E;
            std::vector<uint8_t> visited((size_t)n_mat, 0);
            if (!swizzle_scratch_) {
                swizzle_scratch_ = static_cast<uint8_t*>(std::aligned_alloc(64, K31_GATE_BYTES));
            }
            uint8_t* tmp_raw = swizzle_scratch_;

            auto slot_ptr = [&](int s) -> uint8_t* {
                if (s < E)     return g_base + (size_t)s * K31_GATE_BYTES;
                if (s < 2 * E) return u_base + (size_t)(s - E) * K31_UP_BYTES;
                return d_base + (size_t)(s - 2 * E) * K31_DOWN_BYTES;
            };
            auto src_of = [&](int d) -> int {
                return (d % 3) * E + host_order[d / 3];
            };
            auto run_swizzle = [&](uint8_t* dst_m, const uint8_t* src_m) {
                struct SwizCtx { uint8_t* dst; const uint8_t* src; } sctx{dst_m, src_m};
                pool_.run([](int tid, int nth, void* p) {
                    auto* c = static_cast<SwizCtx*>(p);
                    int b0 = (K31_MAT_BLKS * tid) / nth;
                    int b1 = (K31_MAT_BLKS * (tid + 1)) / nth;
                    if (b1 > b0) strata_swizzle_matrix_opt1a_slice(c->dst, c->src, b0, b1);
                }, &sctx, cpu_threads_);
            };
            auto run_copy = [&](uint8_t* dst_m, const uint8_t* src_m) {
                struct CpCtx { uint8_t* dst; const uint8_t* src; } cctx{dst_m, src_m};
                pool_.run([](int tid, int nth, void* p) {
                    auto* c = static_cast<CpCtx*>(p);
                    size_t chunk = ((K31_GATE_BYTES + (size_t)nth - 1) / (size_t)nth + 63u) & ~((size_t)63u);
                    size_t off   = (size_t)tid * chunk;
                    if (off < K31_GATE_BYTES) {
                        std::memcpy(c->dst + off, c->src + off, std::min(chunk, K31_GATE_BYTES - off));
                    }
                }, &cctx, cpu_threads_);
            };
            auto run_xfer = [&](uint8_t* dst_m, const uint8_t* src_m) {
                if (is_matry12) run_copy(dst_m, src_m);
                else            run_swizzle(dst_m, src_m);
            };

            for (int d0 = 0; d0 < n_mat; ++d0) {
                if (visited[d0]) continue;
                int s0 = src_of(d0);
                if (s0 == d0) {
                    if (!is_matry12) {
                        run_copy(tmp_raw, slot_ptr(d0));
                        run_swizzle(slot_ptr(d0), tmp_raw);
                    }
                    visited[d0] = 1;
                    continue;
                }
                run_copy(tmp_raw, slot_ptr(d0));
                int cur_d = d0;
                while (true) {
                    int nxt_s = src_of(cur_d);
                    visited[cur_d] = 1;
                    if (nxt_s == d0) {
                        run_xfer(slot_ptr(cur_d), tmp_raw);
                        break;
                    }
                    run_xfer(slot_ptr(cur_d), slot_ptr(nxt_s));
                    cur_d = nxt_s;
                }
            }
            swizzled_layers_cnt_++;
            double sw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sw0).count();
            swizzled_total_ms_ += sw_ms;
            if (swizzled_layers_cnt_ == 1 || swizzled_layers_cnt_ == 92) {
                fprintf(stderr,
                        "[K31-Strata v11] In-place %s layer %d (%d experts, %.1f ms, cumulative=%d layers / %.2f s, scratch=2.71 MiB)\n",
                        is_matry12 ? "Matryoshka-12S contiguous-slab transposed" : "Option-1A pre-swizzled",
                        il, E, sw_ms, swizzled_layers_cnt_, swizzled_total_ms_ / 1000.0);
                if (swizzled_layers_cnt_ >= 92 && swizzle_scratch_) {
                    std::free(swizzle_scratch_);
                    swizzle_scratch_ = nullptr;
                }
            }
        }

        auto slot_buf_and_ptr = [&](int s, ggml_backend_buffer_t& obuf, const uint8_t*& optr) {
            if (s < E)     { obuf = args.gate_exps->buffer; optr = g_base + (size_t)s * K31_GATE_BYTES; return; }
            if (s < 2 * E) { obuf = args.up_exps->buffer;   optr = u_base + (size_t)(s - E) * K31_UP_BYTES; return; }
            obuf = args.down_exps->buffer;
            optr = d_base + (size_t)(s - 2 * E) * K31_DOWN_BYTES;
        };

        for (int e = 0; e < E; ++e) {
            ExpertHostDesc& desc = layer_exp_desc_[il][e];
            desc = {};
            if (direct && !direct_fixed(il, e)) {
                const size_t offset = size_t(direct_cold_store_->cold_offset(il - 1, e)) * K31_GATE_BYTES;
                desc.gate_ptr = direct_cold_store_->host(il - 1, 0) + offset;
                desc.up_ptr   = direct_cold_store_->host(il - 1, 1) + offset;
                desc.down_ptr = direct_cold_store_->host(il - 1, 2) + offset;
                desc.n_segs = 3;
                desc.segs[0] = {args.gate_exps->buffer, desc.gate_ptr, K31_GATE_BYTES, 0, true};
                desc.segs[1] = {args.up_exps->buffer, desc.up_ptr, K31_UP_BYTES, K31_GATE_BYTES, true};
                desc.segs[2] = {args.down_exps->buffer, desc.down_ptr, K31_DOWN_BYTES,
                                K31_GATE_BYTES + K31_UP_BYTES, true};
            } else if (do_transpose) {
                ggml_backend_buffer_t mbuf[3];
                const uint8_t*        mptr[3];
                for (int m = 0; m < 3; ++m) {
                    slot_buf_and_ptr(3 * host_pos[e] + m, mbuf[m], mptr[m]);
                }
                desc.gate_ptr = mptr[0];
                desc.up_ptr   = mptr[1];
                desc.down_ptr = mptr[2];
                for (int m = 0; m < 3; ++m) {
                    const size_t doff = (size_t)m * K31_GATE_BYTES;
                    if (desc.n_segs > 0) {
                        auto& prev = desc.segs[desc.n_segs - 1];
                        if (prev.buf == mbuf[m] && prev.ptr + prev.len == mptr[m]) {
                            prev.len += K31_GATE_BYTES;
                            continue;
                        }
                    }
                    desc.segs[desc.n_segs++] = {mbuf[m], mptr[m], K31_GATE_BYTES, doff, false};
                }
            } else {
                const uint8_t* gp = g_base + (size_t)e * args.gate_exps->nb[2];
                const uint8_t* up = u_base + (size_t)e * args.up_exps->nb[2];
                const uint8_t* dp = d_base + (size_t)e * args.down_exps->nb[2];
                if (!direct && patched && mqr_->contains(il,e)) {
                    if (!k31_host_budget::can_register(k31_host_budget::read().available,
                            DirectStore::minimum_free_bytes,K31_EXP_BYTES))
                        throw std::runtime_error("host floor prevents MQR copy");
                    auto copy=std::make_unique<uint8_t[]>(K31_EXP_BYTES);
                    if (mqr_->materialize(il,e,gp,up,dp,copy.get())) {
                        gp=copy.get();
                        up=gp+K31_GATE_BYTES;
                        dp=up+K31_UP_BYTES;
                        mqr_copies_.push_back(std::move(copy));
                    }
                }
                desc.gate_ptr = gp;
                desc.up_ptr   = up;
                desc.down_ptr = dp;
                desc.n_segs   = 3;
                desc.segs[0]  = {args.gate_exps->buffer, gp, K31_GATE_BYTES, 0,                             false};
                desc.segs[1]  = {args.up_exps->buffer,   up, K31_UP_BYTES,   K31_GATE_BYTES,                false};
                desc.segs[2]  = {args.down_exps->buffer, dp, K31_DOWN_BYTES, K31_GATE_BYTES + K31_UP_BYTES, false};
            }
        }
        for (int e : seeds) layer_exp_desc_[il][e].initial_seed = true;
        const bool priority_pin = !direct && pin_supported_ && is_matry12 && !do_transpose && E == 616 &&
            il >= 1 && il <= K31_MOE_LAYERS &&
            env_int("K31_STRATA_STRIPE_PRIORITY_PIN", !pin_cap_bytes_ || pin_cap_bytes_ < (440ULL << 30), 0, 1);
        // Register each layer's 8-stripe prefixes on first use. Reserve the third
        // slabs until the last MoE layer has installed its descriptors.
        if (!direct) register_cold_intervals(il, E, 0, priority_pin ? 2 : 3);

        st.n_exp        = E;
        st.gate_base    = args.gate_exps->data;
        st.up_base      = args.up_exps->data;
        st.down_base    = args.down_exps->data;
        st.gate_buf     = args.gate_exps->buffer;
        st.up_buf       = args.up_exps->buffer;
        st.down_buf     = args.down_exps->buffer;
        st.swizzled       = do_swizzle;
        st.matryoshka_12s = is_matry12;
        st.initialized  = true;
        report_layer_pins(il, st);
        if (priority_pin) {
            deferred_slab_layers_.set(il - 1);
            if (deferred_slab_layers_.all()) {
                // Early layers can hit the budget while the GGUF cache is still resident.
                // Finish any missing prefixes before admitting a third slab.
                for (int l = 1; l <= K31_MOE_LAYERS; ++l) {
                    if (!layer_layout_[l].prefix_pin_complete) {
                        register_cold_intervals(l, layer_layout_[l].n_exp, 0, 2);
                    }
                }
                const int deep = std::clamp(matry_deep_min_il_, 1, K31_MOE_LAYERS + 1);
                for (int l = deep; l <= K31_MOE_LAYERS; ++l) {
                    register_cold_intervals(l, layer_layout_[l].n_exp, 2, 3);
                }
                for (int l = 1; l < deep; ++l) {
                    register_cold_intervals(l, layer_layout_[l].n_exp, 2, 3);
                }
                const size_t normal = k31_host_budget::normal_non_cma_headroom();
                const size_t available = k31_host_budget::read().available;
                lowest_normal_headroom_ = std::min(lowest_normal_headroom_, normal);
                lowest_live_headroom_ = std::min(lowest_live_headroom_, available);
                for (int l = 1; l <= K31_MOE_LAYERS; ++l) report_layer_pins(l, layer_layout_[l]);
            }
        }
        seed_layer_cache_once(il, seeds, st);
        return st;
    }

    // ------------------------------------------------------------------------
    // Bias + Profile Pre-Seeding of Per-Layer Fair VRAM Quota (~48 Hot Experts/Layer!)
    // Executed ONCE per layer on first sight (~1.1 ms/layer over 4x PCIe -> 100% warm cache from Token 1!)
    // ------------------------------------------------------------------------
    std::vector<int> layer_seed_order(int il, int E, const float* bias) const {
        if (il <= 0 || il >= K31_MAX_LAYERS) return {};
        int quota = 0;
        for (int g = 0; g < n_gpus_; ++g) quota += gpus_[g].layer_end[il] - gpus_[g].layer_beg[il];
        quota = std::min(quota, E);
        if (quota == 0) return {};
        if (mixed_arena_) {
            std::vector<int> order;
            for (const auto& ctx : gpus_) {
                for (int slot = ctx.layer_beg[il]; slot < ctx.layer_end[il]; ++slot) {
                    const int expert = ctx.slot_seeds[slot];
                    GGML_ASSERT(expert >= 0 && expert < E);
                    order.push_back(expert);
                }
            }
            return order;
        }
        std::vector<int> order(E);
        if (seed_byte_efficiency_ &&
            std::any_of(raw_decode_counts_[il], raw_decode_counts_[il] + E, [](uint32_t n) { return n != 0; })) {
            // The uniform arena reserves a full expert per slot.
            size_t resident_bytes[K31_MAX_EXPS];
            std::fill_n(resident_bytes, E, K31_EXP_BYTES);
            return k31_seed_hits_per_byte(raw_decode_counts_[il], resident_bytes, E, quota, quota * K31_EXP_BYTES);
        }
        for (int e = 0; e < E; ++e) order[e] = e;
        std::partial_sort(order.begin(), order.begin() + quota, order.end(), [&](int a, int b) {
            const float sa = crf_[il][a] * 100.0f + (bias ? bias[a] : 0.0f);
            const float sb = crf_[il][b] * 100.0f + (bias ? bias[b] : 0.0f);
            return sa != sb ? sa > sb : a < b;
        });
        order.resize(quota);
        return order;
    }

    void seed_layer_cache_once(int il, const std::vector<int>& order, const LayerLayoutState& lstate) {
        if (layer_seeded_[il]) return;
        layer_seeded_[il] = true;
        if (adaptive_) adaptive_residency_changed(il);
        seed_digest_[il] = 0;
        const SeedDigestReport report_seeds{this};
        const int quota = int(order.size());
        if (quota == 0) return;

        if (seed_byte_efficiency_ && !mixed_arena_) {
            double natural_total = 0, steered_total = 0, natural_seeded = 0, steered_seeded = 0;
            for (int e = 0; e < lstate.n_exp; ++e) {
                natural_total += raw_decode_counts_[il][e];
                steered_total += crf_[il][e];
            }
            for (int e : order) {
                natural_seeded += raw_decode_counts_[il][e];
                steered_seeded += crf_[il][e];
            }
            const double gib = double(quota * K31_EXP_BYTES) / (1ULL << 30);
            fprintf(stderr, "[K31-Strata] Layer %d seed %.3f GiB natural-potential/GiB=%.5f "
                            "steered-CRF-potential/GiB=%.5f (zero when profile absent)\n",
                    il, gib, natural_total > 0 ? natural_seeded / natural_total / gib : 0.0,
                    steered_total > 0 ? steered_seeded / steered_total / gib : 0.0);
        }

        int prev_dev = 0;
        cudaGetDevice(&prev_dev);

        std::vector<std::vector<int>> interleaved;
        if (hetero_interleave_ && !mixed_arena_) {
            std::vector<int> slots;
            for (const auto& ctx : gpus_) slots.push_back(ctx.layer_end[il] - ctx.layer_beg[il]);
            interleaved = k31_seed_interleave::distribute(order, slots);
        }
        int rank = 0;
        while (rank < quota) {
            bool progressed = false;
            for (int g = 0; g < n_gpus_ && rank < quota; ++g) {
                auto& ctx = gpus_[g];
                const int cap = interleaved.empty() ? ctx.layer_end[il] - ctx.layer_beg[il]
                                                    : int(interleaved[g].size());
                int rem = cap - ctx.layer_fill[il];
                if (rem <= 0) continue;
                int batch = std::min({rem, K31_STAGING_SLOTS, quota - rank});
                if (batch <= 0) continue;
                progressed = true;

                K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                for (int b = 0; b < batch; ++b) {
                    int dst_slot = ctx.layer_beg[il] + ctx.layer_fill[il]++;
                    const int e = mixed_arena_ ? ctx.slot_seeds[dst_slot] :
                                  interleaved.empty() ? order[rank] :
                                  interleaved[g][dst_slot - ctx.layer_beg[il]];
                    ++rank;
                    const int stripes = ctx.slot_width(dst_slot);
                    resident_stripes_[il][e] = stripes;
                    ctx.slot_il[dst_slot]  = (int16_t)il;
                    ctx.slot_exp[dst_slot] = (int16_t)e;
                    cache_gpu_[il][e]      = (int16_t)g;
                    cache_slot_[il][e]     = (int16_t)dst_slot;
                    seed_digest_[il] += seed_hash(il, e, g, dst_slot, stripes);
                    if (crf_[il][e] < 2.0f) crf_[il][e] = 2.0f; // initial warm grace
                    last_use_[il][e] = layer_clock_[il];

                    const auto& desc = layer_exp_desc_[il][e];
                    uint8_t* p_dst = ctx.h_raw_pinned + (size_t)b * K31_EXP_BYTES;
                    if (mqr_ && direct_fixed(il,e) && mqr_->contains(il,e)) {
                        if (stripes!=12 || !lstate.matryoshka_12s) std::abort();
                        mqr_->materialize(il,e,desc.gate_ptr,desc.up_ptr,desc.down_ptr,p_dst);
                        K31_CUDA_CHECK(cudaMemcpyAsync(ctx.arena_slot(dst_slot),p_dst,K31_EXP_BYTES,
                                                       cudaMemcpyHostToDevice,ctx.dma_stream));
                        continue;
                    }
                    if (!desc.all_pinned) {
                        const size_t bytes = size_t(stripes) * K31_STRIPE_BYTES;
                        for (int s = 0; s < desc.n_segs && desc.segs[s].dst_off < bytes; ++s) {
                            const auto& seg = desc.segs[s];
                            std::memcpy(p_dst + seg.dst_off, seg.ptr, std::min(seg.len, bytes - seg.dst_off));
                        }
                    }
                    if (lstate.swizzled || lstate.matryoshka_12s) {
                        // Direct burst upload straight into persistent hot cache slot (0 repack kernel)!
                        upload_expert_h2d(desc, ctx.arena_slot(dst_slot), p_dst, ctx.dma_stream, stripes);
                    } else {
                        ctx.h_meta_pinned->repack_pairs[b] = {b, dst_slot};
                        upload_expert_h2d(desc, ctx.d_raw_stage + (size_t)b * K31_EXP_BYTES, p_dst, ctx.dma_stream, 12);
                    }
                }
                if (!lstate.swizzled && !lstate.matryoshka_12s) {
                    K31_CUDA_CHECK(cudaMemcpyAsync(ctx.d_repack_pairs, ctx.h_meta_pinned->repack_pairs, (size_t)batch * sizeof(RepackPair), cudaMemcpyHostToDevice, ctx.dma_stream));
                    strata_repack_batch_kernel<<<dim3(168, batch * 3), 256, 0, ctx.dma_stream>>>(ctx.d_raw_stage, ctx.d_arena, ctx.d_repack_pairs, batch);
                }
                K31_CUDA_CHECK(cudaStreamSynchronize(ctx.dma_stream));
            }
            if (!progressed) break;
        }
        K31_CUDA_CHECK(cudaSetDevice(prev_dev));
    }

    inline float decayed_crf(int il, int e) const {
        int64_t age = layer_clock_[il] - last_use_[il][e];
        if (age <= 0) return crf_[il][e];
        if (age >= 2048) return 0.0f;
        return crf_[il][e] * std::exp2(-(float)age * (1.0f / 128.0f));
    }

    static int env_int(const char* name, int fallback, int low, int high) {
        const char* raw = std::getenv(name);
        if (!raw || !*raw) return fallback;
        char* end = nullptr;
        const long n = std::strtol(raw, &end, 10);
        return *end == '\0' && n >= low && n <= high ? int(n) : fallback;
    }

    static float env_prefill_prior() {
        const char* raw = std::getenv("K31_STRATA_PREFILL_PRIOR");
        if (!raw || !*raw) return 0.0f;
        char* end = nullptr;
        const float f = std::strtof(raw, &end);
        return *end == '\0' && f >= 0.0f && f <= 1.0f ? f : 0.0f;
    }

    void reload_live_knobs() {
        // Optional zero-restart live tuning file:
        // Format: "threads cpu_share route_prior tail_min_k tail_max_frac auto_share draft_only pure_gpu_max_m [nta_prefetch]"
        if (FILE* fp = std::fopen("/dev/shm/k31_knobs", "r")) {
            int thr = cpu_threads_, tmin = tail_skip_min_k_, auto_s = auto_share_ ? 1 : 0;
            int d_only = draft_only_approx_ ? 1 : 0, pgm = pure_gpu_max_m_, nta = nta_prefetch_ ? 1 : 0;
            float csh = cpu_share_, rp = route_prior_, tmax = tail_skip_max_frac_;
            int top = 16, batch_cold = 0, tok_cold = 16, hot = 0, diagnostics = 0;
            int n = std::fscanf(fp, "%d %f %f %d %f %d %d %d %d %d %d %d %d %d",
                               &thr, &csh, &rp, &tmin, &tmax, &auto_s, &d_only, &pgm, &nta,
                               &top, &batch_cold, &tok_cold, &hot, &diagnostics);
            if (n >= 1 && thr >= 4 && thr <= max_cpu_threads_) cpu_threads_ = thr;
            if (n >= 2) cpu_share_ = gpu_experts_only_ ? 0.0f : std::clamp(csh, 0.0f, 1.0f);
            if (n >= 3) route_prior_ = k31_strata_fable::route_prior(rp, fable_k1_);
            if (n >= 4) tail_skip_min_k_ = std::clamp(tmin, 1, 32);
            if (n >= 5) tail_skip_max_frac_ = std::clamp(tmax, 0.0f, 0.5f);
            if (n >= 6) auto_share_ = (auto_s != 0) && !pin_placement_ && !gpu_experts_only_;
            if (n >= 7) draft_only_approx_ = (d_only != 0);
            if (n >= 8) pure_gpu_max_m_ = std::clamp(pgm, 0, 128);
            if (n >= 9) nta_prefetch_ = (nta != 0);
            decode_top_k_ = n >= 10 && top >= 1 && top <= 16 ? top : env_int("K31_STRATA_DECODE_TOP_K", 16, 1, 16);
            max_cold_experts_ = n >= 11 && batch_cold >= 0 && batch_cold <= 128 ? batch_cold : env_int("K31_STRATA_MAX_COLD_EXPERTS", 0, 0, 128);
            max_cold_per_tok_ = n >= 12 && tok_cold >= 0 && tok_cold <= 16 ? tok_cold : env_int("K31_STRATA_MAX_COLD_PER_TOK", 16, 0, 16);
            hot_partial_ = n >= 13 && (hot == 0 || hot == 1) ? hot != 0 : env_int("K31_STRATA_HOT_PARTIAL", 0, 0, 1) != 0;
            prof_enabled_ = n >= 14 && (diagnostics == 0 || diagnostics == 1) ? diagnostics != 0 :
                env_int("LLAMA_SPEC_PROF", 0, 0, 1) != 0;
            std::fclose(fp);
        } else if (FILE* fp2 = std::fopen("/dev/shm/k31_threads", "r")) {
            int dyn_t = 0;
            if (std::fscanf(fp2, "%d", &dyn_t) == 1 && dyn_t >= 4 && dyn_t <= max_cpu_threads_) {
                cpu_threads_ = dyn_t;
            }
            std::fclose(fp2);
        }
        loop_exact_alarm_ = false;
        if (FILE* lfp = std::fopen("/dev/shm/k31_loop_alarm", "r")) {
            int al = 0;
            if (std::fscanf(lfp, "%d", &al) == 1 && al != 0) {
                loop_exact_alarm_ = true;
            }
            std::fclose(lfp);
        }
        // Optional zero-restart Matryoshka schedule tuning:
        // Format: "deep_min_il s0..s15 [d0..d15] [matry_draft_only] [prefill_matry]"
        if (FILE* mfp = std::fopen("/dev/shm/k31_matry_knobs", "r")) {
            int d_il = matry_deep_min_il_;
            int ts[34] = {0};
            float prefill_prior = 0.0f;
            int nf = std::fscanf(
                mfp,
                "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d "
                "%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %f",
                &d_il,
                &ts[0], &ts[1], &ts[2], &ts[3], &ts[4], &ts[5], &ts[6], &ts[7],
                &ts[8], &ts[9], &ts[10], &ts[11], &ts[12], &ts[13], &ts[14], &ts[15],
                &ts[16], &ts[17], &ts[18], &ts[19], &ts[20], &ts[21], &ts[22], &ts[23],
                &ts[24], &ts[25], &ts[26], &ts[27], &ts[28], &ts[29], &ts[30], &ts[31],
                &ts[32], &ts[33], &prefill_prior);
            if (nf >= 17) {
                matry_deep_min_il_ = std::clamp(d_il, 0, 96);
                for (int k = 0; k < 16; ++k) matry_sched_[k] = std::clamp(ts[k], 1, 12);
            }
            if (nf >= 33) {
                for (int k = 0; k < 16; ++k) matry_deep_sched_[k] = std::clamp(ts[16 + k], 1, 12);
            }
            if (nf >= 34) {
                matry_draft_only_ = (ts[32] != 0);
            }
            if (!freeze_prefill_ && nf >= 35) {
                prefill_matry_ = (ts[33] != 0);
            } else if (!freeze_prefill_ && nf >= 17) {
                const char* env_pm = std::getenv("K31_STRATA_PREFILL_MATRY");
                prefill_matry_ = env_pm && std::atoi(env_pm) != 0;
            }
            if (!freeze_prefill_) {
                prefill_prior_ = nf >= 36 && prefill_prior >= 0.0f && prefill_prior <= 1.0f
                    ? prefill_prior : env_prefill_prior();
            }
            std::fclose(mfp);
        }
    }

    void apply_fable_decode_phase() {
        if (fable_phase_file_.empty()) return;
        char value[24] = {};
        if (FILE* fp = std::fopen(fable_phase_file_.c_str(), "r")) {
            const int read = std::fscanf(fp, "%23s", value);
            std::fclose(fp);
            if (read != 1) return;
        }
        const auto phase = k31_strata_fable::decode_phase(value);
        if (phase.name.empty()) return;
        route_prior_ = phase.prior;
        decode_top_k_ = phase.top_k;
        max_cold_experts_ = phase.max_cold;
        max_cold_per_tok_ = phase.max_cold_per_token;
        hot_partial_ = phase.partial;
        std::copy(phase.early_stripes.begin(), phase.early_stripes.end(), matry_sched_);
        if (fable_phase_name_ != phase.name) {
            fable_phase_name_ = phase.name;
            fprintf(stderr, "[STRATA-FABLE-PHASE] mode=%s prior=%.4f top_k=%d cold_max=%d "
                            "cold_per_token=%d partial=%d prefill_common=1 arena_common=1\n",
                    fable_phase_name_.data(), route_prior_, decode_top_k_, max_cold_experts_,
                    max_cold_per_tok_, int(hot_partial_));
        }
    }

    bool begin_demand_trace(int il, bool prompt, int chunks = 1) {
        if (!demand_trace_) return false;
        if (il == 1) {
            demand_trace_block_ += demand_trace_chunks_;
            demand_trace_chunks_ = chunks;
            if (!demand_prompt_path_.empty()) {
                demand_trace_active_ = false;
                if (FILE* fp = std::fopen(demand_prompt_path_.c_str(), "r")) {
                    char name[128]{};
                    if (std::fscanf(fp, "%127[A-Za-z0-9_.-]", name) == 1) {
                        if (demand_prompt_ != name) {
                            demand_prefill_blocks_ = 0;
                            demand_verify_blocks_ = 0;
                            demand_prompt_ = name;
                        }
                        demand_trace_active_ = true;
                    }
                    std::fclose(fp);
                }
                if (!demand_trace_active_) return false;
            }
            demand_trace_active_ = prompt ? (demand_prefill_blocks_++ < demand_prefill_limit_)
                                          : (demand_verify_blocks_++ < demand_verify_limit_);
        }
        return demand_trace_active_;
    }

    struct StragglerLayer {
        std::vector<k31_mixed_arena::StragglerBlock> blocks;
        std::vector<k31_mixed_arena::StragglerDemand> demands;
    };

    std::vector<StragglerLayer> load_straggler_training() const {
        struct TraceDemand {
            int expert, rank, stripes;
            size_t host, local;
        };
        struct MeasuredBlock {
            int layer;
            k31_mixed_arena::StragglerBlock cost;
            std::array<double, 8> copy_ms{};
            std::array<size_t, 8> host_bytes{};
            std::vector<TraceDemand> demand;
        };
        std::ifstream source(straggler_trace_path_);
        std::vector<MeasuredBlock> measured;
        std::vector<TraceDemand> pending;
        std::array<double, 8> total_copy_ms{};
        std::array<size_t, 8> total_host_bytes{};
        std::array<double, 8> local_ms_per_stripe{};
        const auto fail = [&] {
            fprintf(stderr, "[WP6-S1] Invalid or incomplete training trace: %s\n", straggler_trace_path_.c_str());
            std::abort();
        };
        if (!source) fail();
        std::string line, prompt, phase;
        uint64_t block = 0, pending_block = 0;
        int il = 0, pending_layer = 0;
        while (std::getline(source, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream row(line);
            char kind = 0;
            if (!(row >> kind)) continue;
            if (kind == 'R') {
                int rank = -1;
                double local_ms = 0;
                if (!(row >> rank >> local_ms) || rank < 0 || rank >= n_gpus_ ||
                    !std::isfinite(local_ms) || local_ms <= 0) fail();
                local_ms_per_stripe[rank] = local_ms;
                continue;
            }
            if (!(row >> prompt >> phase >> block >> il)) fail();
            if (prompt.compare(0, 6, "train.") != 0 || phase != "verify") continue;
            if (il < 1 || il > K31_MOE_LAYERS) fail();
            if (!pending.empty() && (pending_block != block || pending_layer != il)) fail();
            if (kind == 'D') {
                TraceDemand demand{};
                int resident_rank = -1, resident_width = 0;
                size_t peer = 0;
                if (!(row >> demand.expert >> demand.rank >> resident_rank >> resident_width >>
                      demand.stripes >> demand.host >> demand.local >> peer) ||
                    demand.expert < 0 || demand.expert >= K31_MAX_EXPS || demand.rank < -1 ||
                    demand.rank >= n_gpus_ || demand.stripes < 1 || demand.stripes > 12 ||
                    demand.host + demand.local > 12 * K31_STRIPE_BYTES || peer) fail();
                pending_block = block;
                pending_layer = il;
                pending.push_back(demand);
            } else if (kind == 'B') {
                MeasuredBlock result{};
                result.layer = il;
                std::string route;
                size_t pinned = 0;
                double cpu_us = 0;
                if (!(row >> route >> cpu_us >> pinned) || !std::isfinite(cpu_us) || cpu_us < 0) fail();
                result.cost.cpu_ms = cpu_us / 1000.0;
                result.demand.swap(pending);
                for (const auto& d : result.demand) {
                    if (d.rank >= 0) result.host_bytes[d.rank] += d.host;
                }
                for (int g = 0; g < n_gpus_; ++g) {
                    auto& finish = result.cost.finish_ms[g];
                    auto& hot = result.cost.hidden_floor_ms[g];
                    auto& copy = result.copy_ms[g];
                    if (!(row >> finish >> copy >> hot) || !std::isfinite(finish) || finish < 0 ||
                        !std::isfinite(hot) || hot < 0 || !std::isfinite(copy) || copy < 0) fail();
                    if (result.host_bytes[g] && copy > 0) {
                        total_host_bytes[g] += result.host_bytes[g];
                        total_copy_ms[g] += copy;
                    }
                }
                measured.push_back(std::move(result));
            } else {
                fail();
            }
        }
        if (!pending.empty() || measured.empty()) fail();
        for (int g = 0; g < n_gpus_; ++g) {
            if (!total_host_bytes[g] || !local_ms_per_stripe[g]) fail();
        }

        std::vector<StragglerLayer> training(K31_MOE_LAYERS + 1);
        for (auto& block : measured) {
            auto& layer = training[block.layer];
            const size_t index = layer.blocks.size();
            for (const auto& demand : block.demand) {
                const int g = demand.rank;
                // CPU execution remains a measured critical-path floor. No saving is
                // claimed for migrating a CPU-only occurrence onto an untested link.
                if (g < 0) continue;
                const double host_ms_per_byte = block.host_bytes[g] && block.copy_ms[g] > 0
                    ? block.copy_ms[g] / block.host_bytes[g] : total_copy_ms[g] / total_host_bytes[g];
                const double local_ms = local_ms_per_stripe[g];
                const double baseline_ms = demand.host * host_ms_per_byte +
                    double(demand.local) / K31_STRIPE_BYTES * local_ms;
                k31_mixed_arena::StragglerDemand sample{
                    index, demand.expert, g, demand.stripes, host_ms_per_byte * K31_STRIPE_BYTES, local_ms,
                };
                // Model an initially empty arena, rebasing the measured completion
                // time by the copies that its observed resident entries avoided.
                block.cost.finish_ms[g] += k31_mixed_arena::staging_ms(sample, 0) - baseline_ms;
                layer.demands.push_back(sample);
            }
            for (int g = 0; g < n_gpus_; ++g) {
                block.cost.finish_ms[g] = std::max(block.cost.finish_ms[g], block.cost.hidden_floor_ms[g]);
            }
            layer.blocks.push_back(block.cost);
        }
        for (int il = 1; il <= K31_MOE_LAYERS; ++il) {
            if (training[il].blocks.empty()) fail();
        }
        fprintf(stderr, "[WP6-S1] Loaded %zu measured verification layer blocks for frozen placement.\n",
                measured.size());
        return training;
    }

    void calibrate_trace_local_copy(GpuWorkerCtx& ctx, int rank) const {
        constexpr int stripes = 8;
        constexpr int trials = 16;
        const size_t bytes = size_t(stripes) * K31_STRIPE_BYTES;
        K31_CUDA_CHECK(cudaMemsetAsync(ctx.d_raw_stage, 0, bytes, ctx.dma_stream));
        K31_CUDA_CHECK(cudaEventRecord(ctx.ev_h2d_begin, ctx.dma_stream));
        for (int trial = 0; trial < trials; ++trial) {
            K31_CUDA_CHECK(cudaMemcpyAsync(ctx.d_raw_stage + K31_EXP_BYTES, ctx.d_raw_stage, bytes,
                                          cudaMemcpyDeviceToDevice, ctx.dma_stream));
        }
        K31_CUDA_CHECK(cudaEventRecord(ctx.ev_h2d_end, ctx.dma_stream));
        K31_CUDA_CHECK(cudaEventSynchronize(ctx.ev_h2d_end));
        float ms = 0.0f;
        K31_CUDA_CHECK(cudaEventElapsedTime(&ms, ctx.ev_h2d_begin, ctx.ev_h2d_end));
        fprintf(demand_trace_, "R\t%d\t%.9f\n", rank, double(ms) / (trials * stripes));
    }

    static uint64_t trace_route(uint64_t prior, int token, int expert, int stripes) {
        const uint64_t item = (uint64_t(token) << 24) | (uint64_t(expert) << 8) | uint64_t(stripes);
        return (prior ^ item) * UINT64_C(1099511628211);
    }

    void trace_demand(int il, int chunk, bool prompt, int expert, int gpu, int requested,
                      int h2d_stripes, int local_stripes, int served = 0) const {
        // Expert IDs index the 616E GGUF route table before layer-local slab permutation.
        fprintf(demand_trace_, "D\t%s\t%s\t%llu\t%d\t%d\t%d\t%d\t%d\t%d\t%zu\t%zu\t0\t%d\n",
                demand_prompt_.c_str(), prompt ? "prefill" : "verify",
                (unsigned long long)(demand_trace_block_ + chunk), il, expert, gpu,
                cache_gpu_[il][expert], int(resident_stripes_[il][expert]), requested,
                size_t(h2d_stripes) * K31_STRIPE_BYTES, size_t(local_stripes) * K31_STRIPE_BYTES,
                served ? served : requested);
    }

    void trace_block(int il, int chunk, bool prompt, uint64_t route_hash, double cpu_us,
                     const float* finish_ms, const float* copy_ms, const float* hot_ms) const {
        fprintf(demand_trace_, "B\t%s\t%s\t%llu\t%d\t%016llx\t%.6f\t%zu",
                demand_prompt_.c_str(), prompt ? "prefill" : "verify",
                (unsigned long long)(demand_trace_block_ + chunk), il,
                (unsigned long long)route_hash, cpu_us, pinned_bytes_total_);
        for (int g = 0; g < n_gpus_; ++g) {
            fprintf(demand_trace_, "\t%.6f\t%.6f\t%.6f", finish_ms[g], copy_ms[g], hot_ms[g]);
        }
        fputc('\n', demand_trace_);
        if (il == K31_MOE_LAYERS) fflush(demand_trace_);
    }

    // K31_STRATA_TRACE_OUTPUT_DIGEST=1 only: a digest of the bits this layer block returns, so two
    // runs can be compared for output bits as well as routing and placement.
    void trace_output(int il, int chunk, bool prompt, const float* out, int rows) const {
        if (!trace_output_digest_) return;
        fprintf(demand_trace_, "O\t%s\t%s\t%llu\t%d\t%d\t%016llx\n",
                demand_prompt_.c_str(), prompt ? "prefill" : "verify",
                (unsigned long long)(demand_trace_block_ + chunk), il, rows,
                (unsigned long long)k31_exact_sum::bits_digest(out, (size_t)rows * K31_DIM));
    }

    // ------------------------------------------------------------------------
    // Fast Decode & Speculative Verify Path (1 <= n_tok <= 8)
    // ------------------------------------------------------------------------
    void forward_chunk(const k31_strata_layer_args& args,
                       const float* routed_in, const float* logits, const float* bias,
                       int n_tok, float* dst_out,
                       int seq_len = 0, int seq_tok_offset = 0,
                       bool force_exact = false,
                       const int8_t* pre_xq = nullptr, const float* pre_xd = nullptr,
                       double in_wait_us = 0.0,
                       const float* probe_id7168 = nullptr,
                       const k31_strata_fable::EntryWaits* entry_waits = nullptr) {
        ensure_initialized();
        auto t_start = std::chrono::steady_clock::now();

        const int il = args.il;
        if (il == 1 && seq_tok_offset == 0) {
            reload_live_knobs();
            if (args.abi_magic != K31_STRATA_ABI_MAGIC_V12_PROMPT) apply_fable_decode_phase();
        }

        const int  E = args.n_expert;
        const int  K = args.n_expert_used;
        const bool late = late_active(il, E);
        const bool compact = mul1_active(il, E) || late;
        // Sidecars own complete experts. Never swizzle, seed or pin their IQ2 aliases here.
        const auto& lstate = compact ? layer_layout_[il] : ensure_layer_host_layout(il, args, bias);
        if (seq_tok_offset == 0) layer_clock_[il]++;

        // 1. Vectorized AVX2 Sigmoid + Unsteered Natural Telemetry + Strata Cache-Conditioned Routing
        int   uniq_exps[K31_MAX_EXPS];
        int   uniq_stripes[K31_MAX_EXPS];
        int   requested_width[K31_MAX_EXPS][K31_MAX_TOK];
        const bool prompt = args.abi_magic == K31_STRATA_ABI_MAGIC_V12_PROMPT;
        const bool trace = seq_tok_offset == 0 && begin_demand_trace(il, prompt);
        const bool stage_trace = fable_stage_trace_ && n_gpus_ > 0 && !prompt && seq_tok_offset == 0;
        const bool wait_trace = stage_trace && wait_trace_;
        const bool time_events = trace || stage_trace;
        float min_prior = std::numeric_limits<float>::max();
        float max_prior = 0.0f;
        uint64_t route_hash = UINT64_C(14695981039346656037);
        force_exact |= force_exact_decode_ && !prompt;
        const bool partial = lstate.matryoshka_12s && (hot_partial_ || match_request_width_) &&
                             !prompt && !force_exact && !loop_exact_alarm_;
        const bool hot_width_metadata = partial || mixed_arena_;
        k31_draft_conf_packet confidence_packet{};
        const bool eligible_conf = draft_conf_enabled_ && n_gpus_ > 0 && !prompt && !force_exact &&
                                   !loop_exact_alarm_ && seq_tok_offset == 0;
        const bool use_conf = k31_verify_confidence(eligible_conf, il, n_tok, confidence_packet);
        const bool order_dma = use_conf && draft_conf_wave_order_ != 0;
#ifdef K31_STRATA_DMA_TEST
        test_cold_dma_.clear();
#endif
        bool initially_hot[K31_MAX_EXPS];
        for (int e = 0; e < E; ++e) initially_hot[e] = cache_gpu_[il][e] >= 0;
        int admitted_cold = 0;
        int cap_overrides = 0;
        double dropped_mass = 0.0;
        float uniq_w[K31_MAX_EXPS][K31_MAX_TOK];
        int   uniq_pos_of[K31_MAX_EXPS];
        uint8_t nat_seen[K31_MAX_EXPS];
        uint8_t nat_max_width[K31_MAX_EXPS]{};
        std::memset(uniq_pos_of, -1, sizeof(int) * E);
        std::memset(nat_seen, 0, sizeof(uint8_t) * E);
        int   U = 0;
        int   nat_U = 0;
        int   nat_hits = 0;

        if (probe_id7168 != nullptr && route_probe_fp_ != nullptr && route_probe_steps_ < 64 && E <= 616 && n_tok <= K31_MAX_TOK) {
            std::lock_guard<std::mutex> plk(layer_layout_mtx_);
            if (route_probe_fp_ != nullptr && route_probe_steps_ < 64) {
                auto rec = std::make_unique<RouteProbeRec>();
                rec->step  = route_probe_steps_;
                rec->il    = il;
                rec->K     = K;
                rec->n_exp = E;
                rec->n_tok = n_tok;
                std::memcpy(rec->identity, probe_id7168, (size_t)n_tok * 7168 * sizeof(float));
                for (int t = 0; t < n_tok; ++t) {
                    std::memcpy(rec->logits + (size_t)t * 616, logits + (size_t)t * E, (size_t)E * sizeof(float));
                }
                if (bias) std::memcpy(rec->bias, bias, (size_t)E * sizeof(float));
                for (int e = 0; e < E; ++e) rec->hot[e] = (cache_gpu_[il][e] >= 0) ? 1u : 0u;
                (void)std::fwrite(rec.get(), sizeof(RouteProbeRec), 1, route_probe_fp_);
                if (il == 83) {
                    route_probe_steps_++;
                    std::fflush(route_probe_fp_);
                    if (route_probe_steps_ >= 64) {
                        std::fclose(route_probe_fp_);
                        route_probe_fp_ = nullptr;
                        fprintf(stderr, "[K31-Strata v10.1] Completed 64-step Route-Ahead probe capture -> %s\n", route_probe_path_.c_str());
                    }
                }
            }
        }

        alignas(32) float probs[K31_MAX_EXPS];
        alignas(32) float scores[K31_MAX_EXPS];
        int               idx[K31_MAX_EXPS];

        for (int t = 0; t < n_tok; ++t) {
            const float* lt = logits + (size_t)t * E;
            const int pos_in_seq    = (seq_len > 0) ? ((seq_tok_offset + t) % seq_len) : (seq_tok_offset + t);
            const bool apply_approx = (!force_exact) && (!loop_exact_alarm_) && ((!draft_only_approx_) || (pos_in_seq > 0));
            const bool approx_decode = apply_approx && !prompt;
            const float eff_prior = prompt
                ? (!force_exact && !loop_exact_alarm_ ? prefill_prior_ : 0.0f)
                : (approx_decode ? route_prior_ : 0.0f);
            if (stage_trace) {
                min_prior = std::min(min_prior, eff_prior);
                max_prior = std::max(max_prior, eff_prior);
            }

            int e = 0;
            for (; !prompt && !force_exact && e + 8 <= E; e += 8) {
                __m256 p = strata_fast_sigmoid_avx2(_mm256_loadu_ps(lt + e));
                _mm256_store_ps(probs + e, p);
                __m256 b = bias ? _mm256_loadu_ps(bias + e) : _mm256_setzero_ps();
                _mm256_store_ps(scores + e, _mm256_add_ps(p, b));
            }
            for (; e < E; ++e) {
                float p = 1.0f / (1.0f + std::exp(-lt[e]));
                probs[e]  = p;
                scores[e] = p + (bias ? bias[e] : 0.0f);
            }
            for (int j = 0; j < E; ++j) {
                if (!std::isfinite(scores[j])) { probs[j] = 0.0f; scores[j] = -1e9f; }
                idx[j] = j;
            }

            const int* rank_sched = il >= matry_deep_min_il_ ? matry_deep_sched_ : matry_sched_;
            const bool apply_matry = lstate.matryoshka_12s && !force_exact && !loop_exact_alarm_ &&
                                     (prompt ? prefill_matry_ : (!matry_draft_only_ || pos_in_seq > 0));
            const auto route_width = [&](int rank) {
                return apply_matry ? rank_sched[std::clamp(rank, 0, 15)] : 12;
            };

            // Record exact unsteered top-K BEFORE adding residency prior (clean natural hit rate + committed anchor counts)
            std::partial_sort(idx, idx + K, idx + E, [&](int a, int b) {
                return scores[a] != scores[b] ? (scores[a] > scores[b]) : (a < b);
            });
            int natural_exps[32];
            std::copy_n(idx, K, natural_exps);
            for (int k = 0; k < K; ++k) {
                const int nex = idx[k];
                if (!prompt && pos_in_seq == 0) {
                    raw_decode_counts_[il][nex]++;
                }
                if (!nat_seen[nex]) {
                    nat_seen[nex] = 1;
                    nat_U++;
                    if (!mixed_arena_ && cache_gpu_[il][nex] >= 0) nat_hits++;
                }
                if (mixed_arena_) {
                    nat_max_width[nex] = std::max(nat_max_width[nex], uint8_t(route_width(k)));
                }
            }

            if (eff_prior > 0.0f) {
                for (int j = 0; j < E; ++j) {
                    if (cache_gpu_[il][j] >= 0) scores[j] += eff_prior;
                    idx[j] = j;
                }
                std::partial_sort(idx, idx + K, idx + E, [&](int a, int b) {
                    return scores[a] != scores[b] ? (scores[a] > scores[b]) : (a < b);
                });
            }

            // Unbiased router probabilities normalized over selected experts (Strata route_prior contract!)
            float wsum = 0.0f;
            for (int k = 0; k < K; ++k) wsum += probs[idx[k]];
            float inv_raw = 1.0f / std::max(wsum, 6.103515625e-5f);

            int   kept_exps[32];
            int   kept_ranks[32];
            int   n_kept = 0;
            float kept_sum = 0.0f;
            float skipped_frac = 0.0f;
            const bool can_tail_skip = approx_decode && (tail_skip_min_k_ < K) && (tail_skip_max_frac_ > 0.0f);

            int token_cold = 0;
            const int top_k = approx_decode ? std::min(K, decode_top_k_) : K;
            for (int k = 0; k < top_k; ++k) {
                int ex = idx[k];
                const bool cold = !initially_hot[ex] ||
                    (mixed_arena_ && !k31_mixed_arena::covers(resident_stripes_[il][ex], route_width(k)));
                const bool new_cold = cold && uniq_pos_of[ex] < 0;
                const float frac = probs[ex] * inv_raw;
                if (can_tail_skip && k >= tail_skip_min_k_ && new_cold) {
                    if (skipped_frac + frac <= tail_skip_max_frac_) {
                        skipped_frac += frac;
                        continue; // Prune tiny cold RAM miss in tail rank within cumulative mass cap!
                    }
                }
                if (approx_decode && cold) {
                    const bool over = token_cold >= max_cold_per_tok_ ||
                        (new_cold && max_cold_experts_ > 0 && admitted_cold >= max_cold_experts_);
                    if (over && k >= 2) continue;
                    cap_overrides += over;
                    token_cold++;
                    admitted_cold += new_cold;
                }
                kept_ranks[n_kept]  = k;
                kept_exps[n_kept++] = ex;
                kept_sum += probs[ex];
            }

            if (prof_enabled_ && approx_decode) {
                float natural_sum = 0.0f, dropped_sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    const int ex = natural_exps[k];
                    natural_sum += probs[ex];
                    if (std::find(kept_exps, kept_exps + n_kept, ex) == kept_exps + n_kept) dropped_sum += probs[ex];
                }
                dropped_mass += dropped_sum / std::max(natural_sum, 6.103515625e-5f);
            }
            float inv_sum = args.weights_norm ? (1.0f / std::max(kept_sum, 6.103515625e-5f)) : 1.0f;
            float wscale  = (args.weights_scale != 0.0f) ? args.weights_scale : 1.0f;
            for (int k = 0; k < n_kept; ++k) {
                int ex = kept_exps[k];
                float w = probs[ex] * inv_sum * wscale;
                const int req_s = route_width(kept_ranks[k]);
                if (trace) route_hash = trace_route(route_hash, t, ex, req_s);
                int pos = uniq_pos_of[ex];
                if (pos < 0) {
                    pos = U++;
                    uniq_exps[pos]    = ex;
                    uniq_stripes[pos] = req_s;
                    uniq_pos_of[ex]   = pos;
                    std::memset(uniq_w[pos], 0, sizeof(float) * K31_MAX_TOK);
                    std::fill_n(requested_width[pos], n_tok, 0);
                } else if (req_s > uniq_stripes[pos]) {
                    uniq_stripes[pos] = req_s; // Multi-token batch union width: max_t s(e, t)
                }
                uniq_w[pos][t] += w;
                requested_width[pos][t] = req_s;
            }
        }

        if (mixed_arena_) {
            for (int e = 0; e < E; ++e) {
                nat_hits += k31_mixed_arena::covers(resident_stripes_[il][e], nat_max_width[e]);
            }
        }

        if (late) {
            if (late_->exact) dispatch_late<true>(il,n_tok,K,routed_in,U,uniq_exps,uniq_w,dst_out);
            else dispatch_late<false>(il,n_tok,K,routed_in,U,uniq_exps,uniq_w,dst_out);
            return;
        }
        if (compact) {
            if (!routed_in || n_tok < 1 || n_tok > K31_MAX_TOK ||
                (mul1_->exact && K > k31_exact_sum::kMaxTermsWithoutOverflow)) std::abort();
            if (mul1_->exact) dispatch_mul1<true>(il, n_tok, routed_in, U, uniq_exps, uniq_w, dst_out);
            else dispatch_mul1<false>(il, n_tok, routed_in, U, uniq_exps, uniq_w, dst_out);
            return;
        }

        // 2. Quantize routed_in [3584, n_tok] once on host if not already quantized on GPU by #2 CUDA hook
        alignas(64) int8_t xq_local[K31_MAX_TOK * K31_DIM];
        alignas(64) float  xd_local[K31_MAX_TOK * (K31_DIM / 256)];
        const int8_t* xq = pre_xq;
        const float*  xd = pre_xd;
        if (!xq || !xd) {
            strata_quantize_act_avx2(routed_in, n_tok, K31_DIM, xq_local, xd_local);
            xq = xq_local;
            xd = xd_local;
        }

        // K31_STRATA_ADAPTIVE_CACHE (k31_adaptive_cache_wire): the adapter opens this layer and
        // records its resident reads. Off: adaptive_ is null and nothing below changes.
        uint8_t acr_tokens[K31_MAX_EXPS];
        const bool acr_call = adaptive_ && adaptive_begin(il, E, prompt, seq_tok_offset, n_tok, U, uniq_exps,
                                                         requested_width, initially_hot, acr_tokens);

        // 3. Partition U unique experts into 4-GPU Hot Hits vs Cold Misses + Per-Layer Decayed CRF Promotion
        struct HotTask  { int slot; int u_idx; };
        struct ColdTask {
            int exp_id;
            int stg_idx;
            int u_idx;
            int promote_slot;
            int upload_stripes;
            int resident_slot;
            int prefix_stripes;
        };
        std::vector<HotTask>  gpu_hot[8];
        std::vector<ColdTask> gpu_cold[8];
        std::vector<int>      cold_u_indices;
        float expert_conf[K31_MAX_EXPS];
        float dma_priority[K31_MAX_EXPS];
        bool tail_only[K31_MAX_EXPS];
        int n_hits = 0;

        for (int u = 0; u < U; ++u) {
            int e = uniq_exps[u];
            float new_crf = decayed_crf(il, e) + 1.0f;
            crf_[il][e]      = new_crf;
            last_use_[il][e] = layer_clock_[il];

            int16_t cg = cache_gpu_[il][e];
            int16_t cs = cache_slot_[il][e];
            if (cg >= 0 && cs >= 0 &&
                (!mixed_arena_ || k31_mixed_arena::covers(resident_stripes_[il][e], uniq_stripes[u]))) {
                gpu_hot[cg].push_back({cs, u});
                n_hits++;
            } else {
                cold_u_indices.push_back(u);
                if (use_conf) {
                    float confidence = 0.0f;
                    float mass = 0.0f;
                    float expected_mass = 0.0f;
                    bool tail = true;
                    for (int t = 0; t < n_tok; ++t) {
                        if (requested_width[u][t] == 0) continue;
                        confidence = std::max(confidence, confidence_packet.cum_prob[t]);
                        mass += uniq_w[u][t];
                        expected_mass += confidence_packet.step_prob[t] * uniq_w[u][t];
                        tail &= t >= 3;
                    }
                    expert_conf[u] = confidence;
                    dma_priority[u] = draft_conf_wave_order_ == 1 ? expected_mass : confidence * mass;
                    tail_only[u] = tail;
                }
            }
        }

        const auto wider_than_resident = [&](int u) {
            return mixed_arena_ && initially_hot[uniq_exps[u]] &&
                   !k31_mixed_arena::covers(resident_stripes_[il][uniq_exps[u]], uniq_stripes[u]);
        };
        const auto scale_cold = [&](int u) {
            return use_conf && draft_conf_stripe_scale_ && partial &&
                   !wider_than_resident(u) && tail_only[u] && expert_conf[u] < 0.25f;
        };
        const auto can_promote = [&](int u) {
            return !straggler_pack_ && !(mixed_arena_ && initially_hot[uniq_exps[u]]) &&
                   crf_[il][uniq_exps[u]] >= promote_min_crf_ &&
                   (!use_conf || draft_conf_promo_min_ == 0.0f || expert_conf[u] >= draft_conf_promo_min_);
        };
        // /boost 1A: Partition cold misses between CPU SpinPool (smallest non-promotion misses) and 4 GPUs (LPT stripe-balanced!)
        std::sort(cold_u_indices.begin(), cold_u_indices.end(), [&](int ua, int ub) {
            const int ea = uniq_exps[ua], eb = uniq_exps[ub];
            const bool pa = can_promote(ua);
            const bool pb = can_promote(ub);
            if (pa != pb) return pa < pb;
            const int sa = lstate.matryoshka_12s ? uniq_stripes[ua] : 12;
            const int sb = lstate.matryoshka_12s ? uniq_stripes[ub] : 12;
            if (sa != sb) return sa < sb;
            return crf_[il][ea] < crf_[il][eb];
        });

        const int M = (int)cold_u_indices.size();
        std::vector<int> cpu_u_list;
        cpu_u_list.reserve(M);
        int stage_used[8]    = {0};
        size_t stage_bytes[8] = {0};
        int prom_done[8]     = {0};

        // Unified Hot/Cold + CPU/4-GPU Routing
        int q_cpu = 0;
        const int eff_pgm = pure_gpu_max_m_;
        if (n_gpus_ == 0 || (!auto_share_ && cpu_share_ >= 0.999f && pure_gpu_max_m_ == 0 && cpu_threads_ >= 4)) {
            q_cpu = M; // Explicit 100% Pure-CPU mode across all n_tok!
        } else if (M > eff_pgm && cpu_threads_ >= 4) {
            float use_sh = auto_share_ ? dyn_cpu_share_ : ((n_tok == 1) ? cpu_share_ : (cpu_share_ * 0.78f));
            q_cpu = std::clamp((int)std::lround((M - eff_pgm) * use_sh), 0, M);
        }
        if (gpu_experts_only_) q_cpu = 0;
        if (mixed_arena_ && n_gpus_ > 0 && q_cpu > 0 && q_cpu < M) {
            const auto first_wide = std::stable_partition(cold_u_indices.begin(), cold_u_indices.end(),
                [&](int u) { return !wider_than_resident(u); });
            q_cpu = std::min(q_cpu, int(first_wide - cold_u_indices.begin()));
        }
        for (int i = 0; i < q_cpu; ++i) cpu_u_list.push_back(cold_u_indices[i]);

        // Assign promotions and wider requests first, then balance their bytes across ranks.
        if (M - q_cpu > 1) {
            std::sort(cold_u_indices.begin() + q_cpu, cold_u_indices.end(), [&](int ua, int ub) {
                const int ea = uniq_exps[ua], eb = uniq_exps[ub];
                const bool prefix_a = resident_prefix_width(il, ea, uniq_stripes[ua]) > 0;
                const bool prefix_b = resident_prefix_width(il, eb, uniq_stripes[ub]) > 0;
                if (prefix_a != prefix_b) return prefix_a;
                const bool pa = can_promote(ua);
                const bool pb = can_promote(ub);
                if (pa != pb) return pa > pb;
                const int sa = lstate.matryoshka_12s ? uniq_stripes[ua] : 12;
                const int sb = lstate.matryoshka_12s ? uniq_stripes[ub] : 12;
                if (sa != sb) return sa > sb;
                return crf_[il][ea] > crf_[il][eb];
            });
        }

        // K31_STRATA_COLD_BALANCE / K31_STRATA_COLD_CPU_OVERFLOW: place this layer's GPU-bound misses
        // with the #181 balancer. Off, a prompt, other than four ranks or a refused plan: the
        // inherited loop below places every miss, as before.
        k31_cold_balance_wire::Result cold_plan;
        bool cold_planned = false;
        if (cold_balance_.mode != k31_cold_balance_wire::Mode::Off && !prompt &&
            n_gpus_ == k31_cold_balance::kRanks && M - q_cpu > 0) {
            namespace cbw = k31_cold_balance_wire;
            const int n_items = M - q_cpu;
            const char* why = "a layer has more than 128 GPU-bound misses";
            if (n_items <= k31_cold_balance::kMaxItems) {
                cbw::Item items[k31_cold_balance::kMaxItems];
                cbw::Layer lay;
                for (int k = 0; k < n_items; ++k) {
                    const int u = cold_u_indices[q_cpu + k];
                    const int e = uniq_exps[u];
                    // The same width and prefix the loop below computes for this miss.
                    const int width = !lstate.matryoshka_12s ? 12 :
                                      (scale_cold(u) ? k31_conf_stripe_cap(uniq_stripes[u]) : uniq_stripes[u]);
                    const int prefix = resident_prefix_width(il, e, width);
                    int tokens = 0;
                    for (int t = 0; t < n_tok; ++t) tokens += requested_width[u][t] > 0;
                    auto& x = items[k];
                    x.expert = uint16_t(e);
                    x.tokens = uint8_t(std::clamp(tokens, 1, 8));
                    x.full_stripes = uint8_t(width);
                    x.stripes = uint8_t(std::max(1, width - prefix));
                    x.prefix_rank = int8_t(prefix ? cache_gpu_[il][e] : -1);
                    x.gpu_only = can_promote(u) || wider_than_resident(u);
                }
                for (int g = 0; g < k31_cold_balance::kRanks; ++g) {
                    for (const auto& h : gpu_hot[g])
                        lay.base_ns[g] += cbw::hot_ns(lstate.matryoshka_12s ? uniq_stripes[h.u_idx] : 12,
                                                       gpus_[g].hot_read_bps);
                    const double bps = h2d_solo_[g].bytes_per_ns * 1e9;
                    if (bps >= 1.0 && bps <= double(k31_cold_balance::kMaxBps)) lay.link_Bps[g] = uint64_t(bps + 0.5);
                    lay.slots_free[g] = K31_STAGING_SLOTS - stage_used[g];
                }
                for (int k = 0; k < q_cpu; ++k) {
                    const int s = lstate.matryoshka_12s ? uniq_stripes[cold_u_indices[k]] : 12;
                    lay.cpu_base_ns += k31_cold_balance::transfer_ns(uint64_t(s) * k31_cold_balance::kStripeB, lay.cpu_Bps);
                }
                lay.cpu_items = q_cpu;
                cold_planned = cbw::plan(cold_balance_, il, items, n_items, lay, &cold_plan);
                if (!cold_planned) why = cold_plan.why;
            }
            if (!cold_planned && cold_balance_refused_.fetch_add(1, std::memory_order_relaxed) == 0)
                fprintf(stderr, "[K31-Strata COLD-BALANCE] layer %d left to the inherited placement: %s\n", il, why);
        }

        // Vary the starting rank across layers even when each layer fills every rank.
        unsigned next_gpu = q_cpu < M ? cold_tie_cursor_.fetch_add(1, std::memory_order_relaxed) % n_gpus_ : 0;
        int active_ranks = 0;
        for (int i = q_cpu; i < M; ++i) {
            int u = cold_u_indices[i];
            int e = uniq_exps[u];
            float my_crf = crf_[il][e];

            auto promotion_slot = [&](int g) {
                if (adaptive_ && adaptive_->holds(g)) {
                    // The adapter's victim, with no CRF floor and no one-promotion cap. A layer it
                    // does not handle promotes nothing on this rank, so its mirror stays exact.
                    if (!acr_call || !adaptive_promotable(il, u, uniq_exps, initially_hot, use_conf, expert_conf))
                        return -1;
                    const int v = adaptive_->victim(adaptive_arena_, g, il, e, acr_tokens[u], uniq_stripes[u]);
                    if (v != k31_adaptive_cache_runtime::kInherit) return v;
                }
                if (prom_done[g] >= 1 || !can_promote(u)) return -1;
                const auto& ctx = gpus_[g];
                const int lb = ctx.layer_beg[il], le = ctx.layer_end[il];
                const int first_free = lb + ctx.layer_fill[il];
                if (first_free < le && ctx.slot_width(first_free) >= uniq_stripes[u]) return first_free;
                int victim = -1;
                float victim_crf = my_crf - promote_margin_;
                for (int slot = lb; slot < le; ++slot) {
                    if (ctx.slot_width(slot) < uniq_stripes[u]) continue;
                    const int e0 = ctx.slot_exp[slot];
                    if (e0 < 0 || uniq_pos_of[e0] >= 0 || direct_fixed(il, e0)) continue;
                    const float crf = decayed_crf(il, e0);
                    if (crf < victim_crf) {
                        victim_crf = crf;
                        victim = slot;
                    }
                }
                return victim;
            };

            int fastest = -1;
            int slots[8];
            double finishes[8];
            double jitters[8];
            const bool cap_width = scale_cold(u);
            const int cold_width = !lstate.matryoshka_12s ? 12 :
                                   (cap_width ? k31_conf_stripe_cap(uniq_stripes[u]) : uniq_stripes[u]);
            const int prefix = resident_prefix_width(il, e, cold_width);
            const int owner = prefix ? cache_gpu_[il][e] : -1;
            const bool use_prefix = cold_planned ? cold_plan.use_prefix[i - q_cpu]
                                                 : prefix && stage_used[owner] < K31_STAGING_SLOTS;
            if (cold_planned) {
                const int site = cold_plan.site[i - q_cpu];
                if (site >= n_gpus_) { cpu_u_list.push_back(u); continue; }
                if (stage_used[site] >= K31_STAGING_SLOTS || (use_prefix && site != owner)) std::abort();
                slots[site] = promotion_slot(site);
                fastest = site;
            }
            for (int g = 0; !cold_planned && g < n_gpus_; ++g) {
                if (stage_used[g] >= K31_STAGING_SLOTS || (use_prefix && g != owner)) continue;
                slots[g] = promotion_slot(g);
                const size_t candidate = (slots[g] >= 0 ? gpus_[g].slot_width(slots[g]) :
                                          cold_width - (use_prefix ? prefix : 0)) * K31_STRIPE_BYTES;
                const bool all_busy = n_gpus_ > 1 && active_ranks + (stage_used[g] == 0) == n_gpus_;
                const auto score = cold_copy_finish(g, candidate, stage_bytes, stage_used, all_busy);
                finishes[g] = score.finish_ns;
                jitters[g] = score.jitter_ns;
                if (fastest < 0 || finishes[g] < finishes[fastest]) fastest = g;
            }
            if (fastest < 0) { cpu_u_list.push_back(u); continue; }

            if (cap_width) {
                uniq_stripes[u] = cold_width;
                for (int t = 0; t < n_tok; ++t) requested_width[u][t] = k31_conf_stripe_cap(requested_width[u][t]);
            }
            int best_g = fastest;
            for (int offset = 0; !cold_planned && offset < n_gpus_; ++offset) {
                const int g = (next_gpu + offset) % n_gpus_;
                if (stage_used[g] >= K31_STAGING_SLOTS || (use_prefix && g != owner)) continue;
                if (finishes[g] > finishes[fastest] + std::max(jitters[g], jitters[fastest])) continue;
                best_g = g;
                break;
            }
            next_gpu = (best_g + 1) % n_gpus_;
            const int prom_slot = slots[best_g];
            if (acr_call && !initially_hot[e]) adaptive_->miss(best_g, il, e, acr_tokens[u], prom_slot);

            const int stg = stage_used[best_g]++;
            active_ranks += stg == 0;
            auto& gctx = gpus_[best_g];
            if (prom_slot >= 0) {
                const int first_free = gctx.layer_beg[il] + gctx.layer_fill[il];
                if (prom_slot == first_free && first_free < gctx.layer_end[il]) {
                    gctx.layer_fill[il]++;
                } else {
                    const int old_e = gctx.slot_exp[prom_slot];
                    cache_gpu_[il][old_e] = cache_slot_[il][old_e] = -1;
                    resident_stripes_[il][old_e] = 0;
                }
                prom_done[best_g]++;
            }
            const int up_s = prom_slot >= 0 ? gctx.slot_width(prom_slot) : cold_width;
            const int reused = use_prefix ? prefix : 0;
            stage_bytes[best_g] += (up_s - reused) * K31_STRIPE_BYTES;
            gpu_cold[best_g].push_back({e, stg, u, prom_slot, up_s,
                                       use_prefix ? cache_slot_[il][e] : -1, reused});
        }

        if (acr_call) {
            for (int u : cpu_u_list)
                if (!initially_hot[uniq_exps[u]]) adaptive_->cpu_miss(il, uniq_exps[u], acr_tokens[u]);
        }
        if (cold_planned) {
            cold_balance_layers_.fetch_add(1, std::memory_order_relaxed);
            cold_balance_moved_.fetch_add(cold_plan.moved, std::memory_order_relaxed);
            cold_balance_cpu_.fetch_add(cold_plan.items[k31_cold_balance::kCpu], std::memory_order_relaxed);
            cold_balance_respilled_.fetch_add(cold_plan.respilled, std::memory_order_relaxed);
        }
        auto t_route = std::chrono::steady_clock::now();
        last_cpu_misses_.store((int)cpu_u_list.size(), std::memory_order_relaxed);
        note_cpu_experts(il, cpu_u_list.size()); // after the loop: a rank with no staging slot left also falls back
        int tot_gpu_cold = 0;
        for (int g = 0; g < n_gpus_; ++g) tot_gpu_cold += (int)gpu_cold[g].size();
        last_gpu_misses_.store(tot_gpu_cold, std::memory_order_relaxed);

        // 4A. Per-expert unpinned fallback staging copy (0.0 us for every pinned expert even inside cutoff layer!)
        const ExpertHostDesc* exp_descs = layer_exp_desc_[il];
        double pin_copy_us = 0.0;
        {
            std::vector<CopyJob> cjobs;
            for (int g = 0; g < n_gpus_; ++g) {
                for (const auto& ct : gpu_cold[g]) {
                    uint8_t* p_dst = gpus_[g].h_raw_pinned + (size_t)ct.stg_idx * K31_EXP_BYTES;
                    stage_expert_range(exp_descs[ct.exp_id], p_dst, ct.prefix_stripes, ct.upload_stripes, cjobs);
                }
            }
            if (!cjobs.empty()) {
                const auto start_copy = std::chrono::steady_clock::now();
                struct CopyCtx { const CopyJob* jobs; int n; } cctx{cjobs.data(), (int)cjobs.size()};
                pool_.run([](int tid, int nth, void* p) {
                    auto* c = static_cast<CopyCtx*>(p);
                    const int total_slices = c->n * 11;
                    for (int s = tid; s < total_slices; s += nth) {
                        int j = s / 11, sub = s % 11;
                        size_t chunk = ((c->jobs[j].len + 10) / 11 + 63u) & ~((size_t)63u);
                        size_t off = (size_t)sub * chunk;
                        if (off < c->jobs[j].len) {
                            strata_nt_memcpy_avx2(c->jobs[j].dst + off, c->jobs[j].src + off, std::min(chunk, c->jobs[j].len - off));
                        }
                    }
                }, &cctx, cpu_threads_);
                pin_copy_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start_copy).count();
            }
        }

        auto t_copy = std::chrono::steady_clock::now();

        // 4B. Launch Dedicated CCD-Grouped Zen 3 SpinPool ASYNCHRONOUSLY BEFORE 4-GPU CUDA Enqueue!
        //     (Started strictly AFTER t_copy so unpinned fallback staging never races on pool_!)
        const int team_sz = pool_.ccd_team_size(cpu_threads_);
        const int n_teams = cpu_threads_ / team_sz;
        alignas(64) std::atomic<int> next_team_exp{0};

        const bool use_mxfp4_down = mxfp4_down_active_for_layer(il);
        struct TeamExpCtx {
            CcdTeamScratch* const* teams;
            std::atomic<int>* next_exp;
            int team_sz;
            const int* cpu_u;
            int n_cpu_u;
            const int* uniq_exps;
            const int* uniq_stripes;
            const float (*uniq_w)[K31_MAX_TOK];
            const int (*requested_width)[K31_MAX_TOK];
            const ExpertHostDesc* exp_descs;
            bool swizzled;
            bool matry12;
            const int8_t* xq;
            const float* xd;
            int n_tok;
            float situ_beta, situ_lin_beta;
            bool pdep;
            bool nta;
            const k31_mxfp4_sidecar::Mxfp4DownSidecar* mxfp4_sidecar;
            int il;
        } ectx{
            teams_.data(), &next_team_exp, team_sz, cpu_u_list.data(), (int)cpu_u_list.size(),
            uniq_exps, uniq_stripes, uniq_w, partial ? requested_width : nullptr, exp_descs, lstate.swizzled, lstate.matryoshka_12s,
            xq, xd, n_tok,
            args.situ_beta, args.situ_linear_beta, has_fast_pdep_, nta_prefetch_,
            use_mxfp4_down ? &mxfp4_sidecar_ : nullptr, il
        };

        if (!cpu_u_list.empty()) {
            for (int tm = 0; tm < n_teams; ++tm) {
                teams_[tm]->bar.store(0, std::memory_order_relaxed);
            }
            pool_.start_async([](int tid, int nth, void* p) {
                (void)nth;
                auto* c = static_cast<TeamExpCtx*>(p);
                const int tsz  = c->team_sz;
                const int tm   = tid / tsz;
                const int lane = tid % tsz;
                CcdTeamScratch* S = c->teams[tm];

                // 64-byte (16-float) cache-line aligned intra-CCD output slices eliminate false sharing for any team_sz (including team_sz=3)!
                const int d0 = (((K31_DIM >> 4) * lane) / tsz) << 4;
                const int d1 = (lane + 1 == tsz) ? K31_DIM : ((((K31_DIM >> 4) * (lane + 1)) / tsz) << 4);
                for (int j = 0; j < c->n_tok; ++j) {
                    std::memset(S->out_accum + (size_t)j * K31_DIM + d0, 0, (size_t)(d1 - d0) * sizeof(float));
                }

                auto team_sync = [&](int& step) {
                    if (tsz <= 1) return;
                    step += tsz;
                    S->bar.fetch_add(1, std::memory_order_acq_rel);
                    while (S->bar.load(std::memory_order_acquire) < step) _mm_pause();
                };

                alignas(64) float g_strip[K31_MAX_TOK * 8];
                alignas(64) float u_strip[K31_MAX_TOK * 8];
                constexpr size_t kGateRowBytes = (size_t)(K31_DIM / 256) * 66;

                int step = 0;
                while (true) {
                    if (lane == 0) {
                        int claimed = c->next_exp->fetch_add(1, std::memory_order_relaxed);
                        S->claimed_idx = claimed;
                        if (claimed < c->n_cpu_u) {
                            int u = c->cpu_u[claimed];
                            int m_tok = 0;
                            for (int j = 0; j < c->n_tok; ++j) {
                                if (c->uniq_w[u][j] != 0.0f) {
                                    S->act_j[m_tok] = j;
                                    S->act_w[m_tok] = c->uniq_w[u][j];
                                    m_tok++;
                                }
                            }
                            S->m_tok = m_tok;
                            if (m_tok > 0 && m_tok < c->n_tok) {
                                for (int m = 0; m < m_tok; ++m) {
                                    int j = S->act_j[m];
                                    std::memcpy(S->xq_sub + (size_t)m * K31_DIM, c->xq + (size_t)j * K31_DIM, K31_DIM);
                                    std::memcpy(S->xd_sub + (size_t)m * (K31_DIM / 256), c->xd + (size_t)j * (K31_DIM / 256), (K31_DIM / 256) * sizeof(float));
                                }
                            }
                        }
                    }
                    team_sync(step);
                    int idx_c = S->claimed_idx;
                    if (idx_c >= c->n_cpu_u) break;
                    int m_tok = S->m_tok;
                    if (m_tok == 0) { team_sync(step); continue; }

                    int u = c->cpu_u[idx_c];
                    int e = c->uniq_exps[u];
                    const int exp_s     = c->matry12 ? c->uniq_stripes[u] : 12;
                    const int exp_inter = exp_s * 256;
                    const int mr0       = (((exp_inter >> 4) * lane) / tsz) << 4;
                    const int mr1       = (lane + 1 == tsz) ? exp_inter : ((((exp_inter >> 4) * (lane + 1)) / tsz) << 4);
                    const uint8_t* gp = c->exp_descs[e].gate_ptr;
                    const uint8_t* up = c->exp_descs[e].up_ptr;
                    const uint8_t* dp = c->exp_descs[e].down_ptr;
                    const int8_t* use_xq = (m_tok < c->n_tok) ? S->xq_sub : c->xq;
                    const float*  use_xd = (m_tok < c->n_tok) ? S->xd_sub : c->xd;

                    // L1d-friendly 8-row strip-mining balanced evenly across active_inter (all 4 CCD lanes active even at s=3!)
                    for (int rb = mr0; rb < mr1; rb += 8) {
                        const int r_len = std::min(8, mr1 - rb);
                        if (c->matry12) {
                            const int sb  = rb >> 8;
                            const int lrb = rb & 255;
                            const uint8_t* slab = (sb < 4) ? gp : ((sb < 8) ? up : dp);
                            const uint8_t* w_sb = slab + (size_t)(sb & 3) * K31_STRIPE_BYTES;
                            strata_cpu_matvec_swizzled_opt1a(w_sb, 256, lrb, lrb + r_len, K31_DIM, use_xq, use_xd, m_tok, g_strip, 8, lrb, false, c->pdep, c->nta);
                            strata_cpu_matvec_swizzled_opt1a(w_sb + K31_STRIPE_SUBMAT_BYTES, 256, lrb, lrb + r_len, K31_DIM, use_xq, use_xd, m_tok, u_strip, 8, lrb, false, c->pdep, c->nta);
                        } else if (c->swizzled) {
                            strata_cpu_matvec_swizzled_opt1a(gp, K31_INTER, rb, rb + r_len, K31_DIM, use_xq, use_xd, m_tok, g_strip, 8, rb, false, c->pdep, c->nta);
                            strata_cpu_matvec_swizzled_opt1a(up, K31_INTER, rb, rb + r_len, K31_DIM, use_xq, use_xd, m_tok, u_strip, 8, rb, false, c->pdep, c->nta);
                        } else {
                            const size_t row_off = (size_t)rb * kGateRowBytes;
                            strata_cpu_matvec_raw_iq2(gp + row_off, 0, r_len, K31_DIM, use_xq, use_xd, m_tok, g_strip, 8, false, c->pdep, c->nta);
                            strata_cpu_matvec_raw_iq2(up + row_off, 0, r_len, K31_DIM, use_xq, use_xd, m_tok, u_strip, 8, false, c->pdep, c->nta);
                        }
                        for (int m = 0; m < m_tok; ++m) {
                            if (c->requested_width && rb >= 256 * c->requested_width[u][S->act_j[m]]) {
                                std::fill_n(S->h_buf + (size_t)m * K31_INTER + rb, r_len, 0.0f);
                                continue;
                            }
                            strata_situ_avx2(g_strip + m * 8, u_strip + m * 8,
                                             S->act_w[m], c->situ_beta, c->situ_lin_beta, 0, r_len,
                                             S->h_buf + (size_t)m * K31_INTER + rb);
                        }
                    }
                    team_sync(step);

                    if (c->mxfp4_sidecar != nullptr) {
                        const uint8_t* mxfp4_mat = c->mxfp4_sidecar->expert_ptr(c->il, e);
                        if (!mxfp4_mat) {
                            fprintf(stderr, "[K31-Strata FATAL] MXFP4 Down sidecar CPU lookup failed for layer=%d expert=%d\n",
                                    c->il, e);
                            std::abort();
                        }
                        strata_cpu_down_mxfp4(mxfp4_mat, exp_s, d0, d1, S->h_buf, m_tok, S->dn_buf);
                    } else {
                        strata_quantize_team_blocks(S, m_tok, exp_s, lane, tsz);
                        team_sync(step);
                        strata_gather_team_scales(S, m_tok, exp_s, lane, tsz);
                        team_sync(step);

                        if (c->matry12) {
                            strata_cpu_down_matryoshka(gp, up, dp, exp_s, d0, d1,
                                                       S->hq, S->hd, m_tok, S->dn_buf, c->pdep, c->nta);
                        } else if (c->swizzled) {
                            strata_cpu_matvec_swizzled_opt1a(dp, K31_DIM, d0, d1, K31_INTER, S->hq, S->hd, m_tok, S->dn_buf, K31_DIM, 0, false, c->pdep, c->nta);
                        } else {
                            strata_cpu_matvec_raw_iq2(dp, d0, d1, K31_INTER, S->hq, S->hd, m_tok, S->dn_buf, K31_DIM, false, c->pdep, c->nta);
                        }
                    }
                    for (int m = 0; m < m_tok; ++m) {
                        strata_vec_acc_avx2(S->out_accum + (size_t)S->act_j[m] * K31_DIM + d0,
                                            S->dn_buf + (size_t)m * K31_DIM + d0, d1 - d0);
                    }
                    team_sync(step);
                }
            }, &ectx, cpu_threads_);
        }

        // 4C. Tri-Stream Fused IMMA Launch on All 4 GPUs (runs concurrently with Zen 3 SpinPool!):
        std::memset(dst_out, 0, (size_t)n_tok * K31_DIM * sizeof(float));
        int prev_dev = 0;
        if (n_gpus_ > 0) cudaGetDevice(&prev_dev);
        bool pending_hot[8]{};
        const size_t meta_active_bytes = offsetof(DecodeMetaBlob, xq) + (size_t)n_tok * K31_DIM;
        const bool unified_cold_arena = lstate.swizzled || lstate.matryoshka_12s;
        const auto cold_slot = [&](const GpuWorkerCtx& ctx, const ColdTask& ct) {
            if (!unified_cold_arena) return ct.stg_idx;
            return ct.promote_slot >= 0 ? ct.promote_slot : ctx.n_cache_slots + ct.stg_idx;
        };
        // Keep compute metadata and reduction in assignment order. Only the DMA
        // indices are sorted. Wave 0 becomes ready when its last dependency is uploaded.
        int dma_order[8][K31_STAGING_SLOTS];
        int dma_wave_end[8] = {};
        for (int g = 0; g < n_gpus_; ++g) {
            const int count = int(gpu_cold[g].size());
            for (int k = 0; k < count; ++k) dma_order[g][k] = k;
            if (order_dma) {
                std::stable_sort(dma_order[g], dma_order[g] + count, [&](int a, int b) {
                    return dma_priority[gpu_cold[g][a].u_idx] > dma_priority[gpu_cold[g][b].u_idx];
                });
            }
            const int compute_wave_end = std::max(1, count / 2);
            for (int k = 0; k < count; ++k) {
                if (dma_order[g][k] < compute_wave_end) dma_wave_end[g] = k + 1;
            }
        }
        const auto enqueue_cold_dma = [&](int g, int k_beg, int k_end, [[maybe_unused]] int wave) {
            const auto& ctx = gpus_[g];
            DmaGatherBatch batch{};
            for (int k = k_beg; k < k_end; ++k) {
                const auto& ct = gpu_cold[g][dma_order[g][k]];
#ifdef K31_STRATA_DMA_TEST
                test_cold_dma_.push_back({g, wave, ct.exp_id, ct.promote_slot, ct.upload_stripes, ct.stg_idx, ct.prefix_stripes});
#endif
                const uint8_t* src = ctx.h_raw_pinned + (size_t)ct.stg_idx * K31_EXP_BYTES;
                const int slot = cold_slot(ctx, ct);
                uint8_t* dst = unified_cold_arena ? ctx.arena_slot(slot) : ctx.d_raw_stage + size_t(slot) * K31_EXP_BYTES;
                // ev_done joins the final consumer before the next layer can recycle staging or residency.
                upload_expert_staging(ctx, exp_descs[ct.exp_id], dst, src, ct.upload_stripes,
                                      ct.resident_slot, ct.prefix_stripes, batch, g);
                if (order_dma) flush_dma_gather(batch, ctx.dma_stream, dma_stats());
            }
            flush_dma_gather(batch, ctx.dma_stream, dma_stats());
        };

        // K31_STRATA_WAIT_TRACE=1 only: the host's clock when it issued each card's first event.
        double wait_issue_ms[k31_strata_fable::max_cards]{};
        if (time_events) {
            for (int g = 0; g < n_gpus_; ++g) {
                if (gpu_hot[g].empty() && gpu_cold[g].empty()) continue;
                auto& ctx = gpus_[g];
                K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                K31_CUDA_CHECK(cudaEventRecord(ctx.ev_trace_begin, ctx.hot_stream));
                if (wait_trace) {
                    wait_issue_ms[g] = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_copy).count();
                }
                K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.dma_stream, ctx.ev_trace_begin, 0));
            }
        }
        const bool time_transfer = prof_enabled_ || time_events;
        // Submit the first copy wave on every rank before enqueuing any rank's
        // compute kernels. Independent copy engines can start together.
        for (int g = 0; g < n_gpus_; ++g) {
            const int n_cold = int(gpu_cold[g].size());
            if (!n_cold) continue;
            auto& ctx = gpus_[g];
            K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
            if (time_transfer) K31_CUDA_CHECK(cudaEventRecord(ctx.ev_h2d_begin, ctx.dma_stream));
            enqueue_cold_dma(g, 0, dma_wave_end[g], 0);
            K31_CUDA_CHECK(cudaEventRecord(ctx.ev_cold_w0, ctx.dma_stream));
            if (dma_wave_end[g] == n_cold && time_transfer) {
                K31_CUDA_CHECK(cudaEventRecord(ctx.ev_h2d_end, ctx.dma_stream));
            }
        }

        for (int g = 0; g < n_gpus_; ++g) {
            const int n_hot  = (int)gpu_hot[g].size();
            const int n_cold = (int)gpu_cold[g].size();
            if (n_hot == 0 && n_cold == 0) continue;

            auto& ctx = gpus_[g];
            K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));

            DecodeMetaBlob* hm = ctx.h_meta_pinned;
            std::memcpy(hm->xd, xd, (size_t)n_tok * (K31_DIM / 256) * sizeof(float));
            std::memcpy(hm->xq, xq, (size_t)n_tok * K31_DIM);

            for (int k = 0; k < n_hot; ++k) {
                const int u = gpu_hot[g][k].u_idx;
                hm->slots_hot[k] = gpu_hot[g][k].slot;
                if (hot_width_metadata) {
                    const bool prefix = ctx.slot_width(hm->slots_hot[k]) < 12;
                    hm->stripes_hot[k] = partial || prefix ? uniq_stripes[u] : 12;
                    if (partial) std::copy_n(requested_width[u], n_tok, hm->width_hot + k * n_tok);
                }
                std::copy_n(uniq_w[u], n_tok, hm->w_hot + k * n_tok);
            }
            int n_prom = 0;
            for (int k = 0; k < n_cold; ++k) {
                const int u = gpu_cold[g][k].u_idx;
                hm->stripes_cold[k] = uniq_stripes[u];
                if (partial) std::copy_n(requested_width[u], n_tok, hm->width_cold + k * n_tok);
                const auto& ct = gpu_cold[g][k];
                hm->slots_cold[k] = cold_slot(ctx, ct);
                if (!unified_cold_arena && ct.promote_slot >= 0) {
                    hm->repack_pairs[n_prom++] = {ct.stg_idx, ct.promote_slot};
                }
                for (int t = 0; t < n_tok; ++t) hm->w_cold[k * n_tok + t] = uniq_w[gpu_cold[g][k].u_idx][t];
            }

            clear_rank_output(ctx, n_tok, ctx.hot_stream);
            K31_CUDA_CHECK(cudaMemcpyAsync(ctx.d_meta, hm, meta_active_bytes, cudaMemcpyHostToDevice, ctx.hot_stream));
            K31_CUDA_CHECK(cudaEventRecord(ctx.ev_meta_ready, ctx.hot_stream));

            pending_hot[g] = n_hot > 0 && try_hot_iq2(ctx,args,n_hot,n_tok,
                !prompt && lstate.matryoshka_12s && !use_mxfp4_down,hot_width_metadata,partial,ctx.hot_v4);
            if (n_hot > 0 && !pending_hot[g]) {
                ctx.hot_v2.finish(false,0,false);
                if (lstate.matryoshka_12s) {
                    const int* hot_stripes = hot_width_metadata ? ctx.d_meta->stripes_hot : nullptr;
                    const int* hot_width = partial ? ctx.d_meta->width_hot : nullptr;
                    if (use_mxfp4_down) {
                        strata_fused_gate_up_situ_imma_kernel<4, false, true><<<dim3(K31_INTER / 16, n_hot), 128, 0, ctx.hot_stream>>>(
                            ctx.d_arena, K31_EXP_BYTES, ctx.d_meta->slots_hot, nullptr, ctx.d_meta->w_hot,
                            n_hot, K31_INTER, K31_DIM, ctx.d_meta->xq, ctx.d_meta->xd,
                            n_tok, args.situ_beta, args.situ_linear_beta, ctx.d_gate_hot, hot_stripes, hot_width, ctx.d_slot_byte_offsets);
                        int hot_exp_ids[K31_MAX_BATCH_EXP];
                        for (int k = 0; k < n_hot; ++k) hot_exp_ids[k] = uniq_exps[gpu_hot[g][k].u_idx];
                        dispatch_mxfp4_down_chunked(ctx, il, hot_exp_ids, n_hot, 0, K31_STAGING_SLOTS / 2,
                                                    ctx.d_gate_hot, n_tok, nullptr, hot_stripes, ctx.hot_stream);
                    } else {
                        matry_v1(ctx,n_hot,n_tok,args.situ_beta,args.situ_linear_beta,
                                 ctx.d_meta->slots_hot,ctx.d_meta->w_hot,hot_stripes,hot_width);
                    }
                } else {
                    strata_fused_gate_up_situ_imma_kernel<4, false, false><<<dim3(K31_INTER / 16, n_hot), 128, 0, ctx.hot_stream>>>(
                        ctx.d_arena, K31_EXP_BYTES, ctx.d_meta->slots_hot, nullptr, ctx.d_meta->w_hot,
                        n_hot, K31_INTER, K31_DIM, ctx.d_meta->xq, ctx.d_meta->xd,
                        n_tok, args.situ_beta, args.situ_linear_beta, ctx.d_gate_hot, nullptr);
                    if (use_mxfp4_down) {
                        int hot_exp_ids[K31_MAX_BATCH_EXP];
                        for (int k = 0; k < n_hot; ++k) hot_exp_ids[k] = uniq_exps[gpu_hot[g][k].u_idx];
                        dispatch_mxfp4_down_chunked(ctx, il, hot_exp_ids, n_hot, 0, K31_STAGING_SLOTS / 2,
                                                    ctx.d_gate_hot, n_tok, nullptr, nullptr, ctx.hot_stream);
                    } else {
                        strata_quantize_q8_kernel<<<n_hot * n_tok * (K31_INTER / 256), 256, 0, ctx.hot_stream>>>(
                            ctx.d_gate_hot, n_hot, n_tok, K31_INTER, ctx.d_hq_hot, ctx.d_hd_hot);
                        K31_LAUNCH_DOWN(false, false, ctx, dim3(K31_DIM / 16, n_hot), ctx.hot_stream,
                            ctx.d_arena, K31_EXP_BYTES, K31_GATE_BYTES + K31_UP_BYTES, ctx.d_meta->slots_hot, nullptr, n_hot, K31_DIM, K31_INTER,
                            ctx.d_hq_hot, ctx.d_hd_hot, true, n_tok, true, ctx.d_out_hot, nullptr, nullptr, nullptr, ctx.d_out_fix);
                    }
                }
            }

            if (time_events) K31_CUDA_CHECK(cudaEventRecord(ctx.ev_trace_hot, ctx.hot_stream));
            if (n_cold > 0) {
                if (n_hot > 0) {
                    K31_CUDA_CHECK(cudaEventRecord(ctx.ev_hot_done, ctx.hot_stream));
                }

                auto launch_cold_imma = [&](int offset, int count,
                                            float* d_g_buf, int8_t* d_hq_buf, float* d_hd_buf, cudaStream_t st) {
                    const int* d_slot_ptr = ctx.d_meta->slots_cold + offset;
                    const int* d_stripe_ptr = ctx.d_meta->stripes_cold + offset;
                    const float* d_w_ptr = ctx.d_meta->w_cold + offset * n_tok;
                    const int* d_width = partial ? ctx.d_meta->width_cold + offset * n_tok : nullptr;
                    if (lstate.matryoshka_12s) {
                        strata_fused_gate_up_situ_imma_kernel<4, false, true><<<dim3(K31_INTER / 16, count), 128, 0, st>>>(
                            ctx.d_arena, K31_EXP_BYTES, d_slot_ptr, nullptr, d_w_ptr,
                            count, K31_INTER, K31_DIM, ctx.d_meta->xq, ctx.d_meta->xd,
                            n_tok, args.situ_beta, args.situ_linear_beta, d_g_buf, d_stripe_ptr, d_width, ctx.d_slot_byte_offsets);
                        if (use_mxfp4_down) {
                            int cold_exp_ids[K31_STAGING_SLOTS];
                            for (int k = 0; k < count; ++k) cold_exp_ids[k] = gpu_cold[g][offset + k].exp_id;
                            dispatch_mxfp4_down_chunked(ctx, il, cold_exp_ids, count, K31_STAGING_SLOTS / 2, K31_STAGING_SLOTS / 2,
                                                        d_g_buf, n_tok, nullptr, d_stripe_ptr, st);
                        } else {
                            strata_quantize_q8_kernel<<<count * n_tok * (K31_INTER / 256), 256, 0, st>>>(
                                d_g_buf, count, n_tok, K31_INTER, d_hq_buf, d_hd_buf, d_stripe_ptr, d_width);
                            K31_LAUNCH_DOWN(false, true, ctx, dim3(K31_DIM / 16, count), st,
                                ctx.d_arena, K31_EXP_BYTES, K31_GATE_BYTES + K31_UP_BYTES, d_slot_ptr, nullptr, count, K31_DIM, K31_INTER,
                                d_hq_buf, d_hd_buf, true, n_tok, true, ctx.d_out_hot, d_stripe_ptr, d_width, ctx.d_slot_byte_offsets, ctx.d_out_fix);
                        }
                    } else if (lstate.swizzled) {
                        strata_fused_gate_up_situ_imma_kernel<4, false, false><<<dim3(K31_INTER / 16, count), 128, 0, st>>>(
                            ctx.d_arena, K31_EXP_BYTES, d_slot_ptr, nullptr, d_w_ptr,
                            count, K31_INTER, K31_DIM, ctx.d_meta->xq, ctx.d_meta->xd,
                            n_tok, args.situ_beta, args.situ_linear_beta, d_g_buf, nullptr);
                        if (use_mxfp4_down) {
                            int cold_exp_ids[K31_STAGING_SLOTS];
                            for (int k = 0; k < count; ++k) cold_exp_ids[k] = gpu_cold[g][offset + k].exp_id;
                            dispatch_mxfp4_down_chunked(ctx, il, cold_exp_ids, count, K31_STAGING_SLOTS / 2, K31_STAGING_SLOTS / 2,
                                                        d_g_buf, n_tok, nullptr, nullptr, st);
                        } else {
                            strata_quantize_q8_kernel<<<count * n_tok * (K31_INTER / 256), 256, 0, st>>>(
                                d_g_buf, count, n_tok, K31_INTER, d_hq_buf, d_hd_buf);
                            K31_LAUNCH_DOWN(false, false, ctx, dim3(K31_DIM / 16, count), st,
                                ctx.d_arena, K31_EXP_BYTES, K31_GATE_BYTES + K31_UP_BYTES, d_slot_ptr, nullptr, count, K31_DIM, K31_INTER,
                                d_hq_buf, d_hd_buf, true, n_tok, true, ctx.d_out_hot, nullptr, nullptr, nullptr, ctx.d_out_fix);
                        }
                    } else {
                        strata_fused_gate_up_situ_imma_kernel<4, true, false><<<dim3(K31_INTER / 16, count), 128, 0, st>>>(
                            ctx.d_raw_stage, K31_EXP_BYTES, d_slot_ptr, nullptr, d_w_ptr,
                            count, K31_INTER, K31_DIM, ctx.d_meta->xq, ctx.d_meta->xd,
                            n_tok, args.situ_beta, args.situ_linear_beta, d_g_buf, nullptr);
                        if (use_mxfp4_down) {
                            int cold_exp_ids[K31_STAGING_SLOTS];
                            for (int k = 0; k < count; ++k) cold_exp_ids[k] = gpu_cold[g][offset + k].exp_id;
                            dispatch_mxfp4_down_chunked(ctx, il, cold_exp_ids, count, K31_STAGING_SLOTS / 2, K31_STAGING_SLOTS / 2,
                                                        d_g_buf, n_tok, nullptr, nullptr, st);
                        } else {
                            strata_quantize_q8_kernel<<<count * n_tok * (K31_INTER / 256), 256, 0, st>>>(
                                d_g_buf, count, n_tok, K31_INTER, d_hq_buf, d_hd_buf);
                            K31_LAUNCH_DOWN(true, false, ctx, dim3(K31_DIM / 16, count), st,
                                ctx.d_raw_stage, K31_EXP_BYTES, K31_GATE_BYTES + K31_UP_BYTES, d_slot_ptr, nullptr, count, K31_DIM, K31_INTER,
                                d_hq_buf, d_hd_buf, true, n_tok, true, ctx.d_out_hot, nullptr, nullptr, nullptr, ctx.d_out_fix);
                        }
                    }
                };

                if (n_cold >= 2) {
                    const int w0 = n_cold >> 1;
                    const int w1 = n_cold - w0;
                    if (dma_wave_end[g] < n_cold) {
                        enqueue_cold_dma(g, dma_wave_end[g], n_cold, 1);
                        if (time_transfer) K31_CUDA_CHECK(cudaEventRecord(ctx.ev_h2d_end, ctx.dma_stream));
                    }
                    K31_CUDA_CHECK(cudaEventRecord(ctx.ev_cold_w1, ctx.dma_stream));

                    if (n_prom > 0) {
                        K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.dma_stream, ctx.ev_meta_ready, 0));
                        strata_repack_batch_kernel<<<dim3(168, n_prom * 3), 256, 0, ctx.dma_stream>>>(
                            ctx.d_raw_stage, ctx.d_arena, ctx.d_meta->repack_pairs, n_prom);
                        K31_CUDA_CHECK(cudaEventRecord(ctx.ev_repack_done, ctx.dma_stream));
                    }

                    // Wave 0 compute overlaps Wave 1 PCIe Copy-Engine DMA on cold_stream!
                    K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_meta_ready, 0));
                    K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_cold_w0, 0));
                    launch_cold_imma(0, w0,
                                     ctx.d_gate_cold, ctx.d_hq_cold, ctx.d_hd_cold, ctx.cold_stream);

                    // Wave 1 compute into disjoint cold scratch slice
                    const size_t act_off = (size_t)w0 * n_tok * K31_INTER;
                    const size_t hd_off  = (size_t)w0 * n_tok * (K31_INTER / 256);
                    K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_cold_w1, 0));
                    launch_cold_imma(w0, w1,
                                     ctx.d_gate_cold + act_off, ctx.d_hq_cold + act_off, ctx.d_hd_cold + hd_off, ctx.cold_stream);

                    if (n_hot > 0) {
                        K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_hot_done, 0));
                    }
                    if (n_prom > 0) {
                        K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_repack_done, 0));
                    }
                    fetch_rank_output(ctx, n_tok, ctx.cold_stream);
                    K31_CUDA_CHECK(cudaEventRecord(ctx.ev_done, ctx.cold_stream));
                } else {
                    K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.dma_stream, ctx.ev_meta_ready, 0));
                    launch_cold_imma(0, n_cold,
                                     ctx.d_gate_cold, ctx.d_hq_cold, ctx.d_hd_cold, ctx.dma_stream);

                    if (n_prom > 0) {
                        strata_repack_batch_kernel<<<dim3(168, n_prom * 3), 256, 0, ctx.dma_stream>>>(
                            ctx.d_raw_stage, ctx.d_arena, ctx.d_meta->repack_pairs, n_prom);
                    }
                    if (n_hot > 0) {
                        K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.dma_stream, ctx.ev_hot_done, 0));
                    }
                    fetch_rank_output(ctx, n_tok, ctx.dma_stream);
                    K31_CUDA_CHECK(cudaEventRecord(ctx.ev_done, ctx.dma_stream));
                }
            } else {
                fetch_rank_output(ctx, n_tok, ctx.hot_stream);
                K31_CUDA_CHECK(cudaEventRecord(ctx.ev_done, ctx.hot_stream));
            }
        }

        // K31_STRATA_ADAPTIVE_CACHE: close the layer on the adapter and, with
        // K31_STRATA_ADAPTIVE_PREFETCH=1, enqueue its L -> L+1 copies behind this layer's DMA.
        if (acr_call) adaptive_close(il, E);

        auto t_enq = std::chrono::steady_clock::now();

        // 5. Join Async 28-Core SpinPool & Sum Intra-CCD Team Accumulators
        double cpu_exec_us = 0.0;
        if (!cpu_u_list.empty()) {
            cpu_exec_us = pool_.join_async();
            for (int tm = 0; tm < n_teams; ++tm) {
                strata_vec_acc_avx2(dst_out, teams_[tm]->out_accum, n_tok * K31_DIM);
            }
        }

        auto t_cpu = std::chrono::steady_clock::now();

        float trace_finish_ms[8]{};
        float trace_copy_ms[8]{};
        float trace_hot_ms[8]{};
        begin_exact_output(n_tok);
        // K31_STRATA_WAIT_TRACE=1 only. The loop below is the one every build runs: it waits for
        // the cards in rank order and folds each one as soon as it has finished. The trace reads
        // the host's clock around each wait and takes a card's finish from the card's own timer,
        // so it adds no call to the driver here and changes neither the order nor the output bits.
        double wait_done_ms[k31_strata_fable::max_cards]{};
        bool wait_active[k31_strata_fable::max_cards]{};
        int wait_blocked = 0;
        double wait_spin_ms = 0;
        double wait_seen_late_ms = 0;
        // 6. Low-latency user-space PCIe status-word event spin-wait (eliminates 368 OS futex sleeps/step!)
        for (int g = 0; g < n_gpus_; ++g) {
            const int n_hot  = (int)gpu_hot[g].size();
            const int n_cold = (int)gpu_cold[g].size();
            if (n_hot == 0 && n_cold == 0) continue;
            K31_CUDA_CHECK(cudaSetDevice(gpus_[g].dev_id));
            const auto t_wait = wait_trace ? std::chrono::steady_clock::now() : t_cpu;
            bool waited = false;
            while (true) {
                cudaError_t q = cudaEventQuery(gpus_[g].ev_done);
                if (q == cudaSuccess) break;
                if (q != cudaErrorNotReady) K31_CUDA_CHECK(q);
                waited = true;
                _mm_pause();
            }
            auto& rank = gpus_[g];
            if (pending_hot[g] && !rank.hot_v2.finish(true,rank.h_meta_pinned->hot_v2_error,
                                                     rank.h_out_fix && rank.h_out_fix[0])) {
                // Both streams atomically added to the same rank. Discard it
                // entirely, then replay once before any promotion or host add.
                const int version = rank.hot_v4 ? 4 : rank.hot_v3 ? 3 : 2;
                fprintf(stderr,"[K31 hot v%d] rank=%d layer=%d v%d_error_mask=0x%x replay=v1\n",
                        version,g,il,version,rank.hot_v2.v2_error_mask);
                auto* m = rank.d_meta;
                clear_rank_output(rank,n_tok,rank.hot_stream);
                matry_v1(rank,n_hot,n_tok,args.situ_beta,args.situ_linear_beta,m->slots_hot,m->w_hot,
                         hot_width_metadata ? m->stripes_hot : nullptr,partial ? m->width_hot : nullptr);
                if (n_cold)
                    matry_v1(rank,n_cold,n_tok,args.situ_beta,args.situ_linear_beta,m->slots_cold,
                             m->w_cold,m->stripes_cold,partial ? m->width_cold : nullptr);
                fetch_rank_output(rank,n_tok,rank.hot_stream);
                K31_CUDA_CHECK(cudaEventRecord(rank.ev_done,rank.hot_stream));
                K31_CUDA_CHECK(cudaEventSynchronize(rank.ev_done));
            }
            const auto t_seen = wait_trace ? std::chrono::steady_clock::now() : t_cpu;
            if (time_transfer && n_cold > 0) {
                K31_CUDA_CHECK(cudaEventElapsedTime(&trace_copy_ms[g], gpus_[g].ev_h2d_begin, gpus_[g].ev_h2d_end));
                if (prof_enabled_) {
                    prof_h2d_ms_[g] += trace_copy_ms[g];
                    prof_h2d_bytes_[g] += stage_bytes[g];
                }
            }
            if (time_events) {
                const auto& ctx = gpus_[g];
                K31_CUDA_CHECK(cudaEventElapsedTime(&trace_finish_ms[g], ctx.ev_trace_begin, ctx.ev_done));
                K31_CUDA_CHECK(cudaEventElapsedTime(&trace_hot_ms[g], ctx.ev_trace_begin, ctx.ev_trace_hot));
            }
            if (wait_trace) {
                using Ms = std::chrono::duration<double, std::milli>;
                wait_active[g] = true;
                wait_done_ms[g] = wait_issue_ms[g] + trace_finish_ms[g];
                wait_spin_ms += Ms(t_seen - t_wait).count();
                if (waited) {
                    ++wait_blocked;
                    wait_seen_late_ms += Ms(t_seen - t_copy).count() - wait_done_ms[g];
                }
            }
            if (trace) {
                const auto& ctx = gpus_[g];
                for (const auto& hot : gpu_hot[g]) {
                    const int u = hot.u_idx;
                    const int width = partial || ctx.slot_width(hot.slot) < 12 ? uniq_stripes[u] : 12;
                    trace_demand(il, 0, prompt, uniq_exps[u], g, uniq_stripes[u], 0, 0, width);
                }
                for (const auto& cold : gpu_cold[g]) {
                    trace_demand(il, 0, prompt, cold.exp_id, g, uniq_stripes[cold.u_idx],
                                 cold.upload_stripes - cold.prefix_stripes, cold.prefix_stripes);
                }
            }
            for (const auto& cold : gpu_cold[g]) {
                if (cold.promote_slot < 0) continue;
                gpus_[g].slot_il[cold.promote_slot] = (int16_t)il;
                gpus_[g].slot_exp[cold.promote_slot] = (int16_t)cold.exp_id;
                cache_gpu_[il][cold.exp_id] = (int16_t)g;
                cache_slot_[il][cold.exp_id] = (int16_t)cold.promote_slot;
                resident_stripes_[il][cold.exp_id] = cold.upload_stripes;
            }
            add_rank_output(gpus_[g], dst_out, n_tok);
        }
        if (n_gpus_ > 0) K31_CUDA_CHECK(cudaSetDevice(prev_dev));
        finish_exact_output(dst_out, n_tok);

        auto t_end = std::chrono::steady_clock::now();
        if (trace) {
            for (int u : cpu_u_list) trace_demand(il, 0, prompt, uniq_exps[u], -1, uniq_stripes[u], 0, 0);
            trace_block(il, 0, prompt, route_hash, cpu_exec_us, trace_finish_ms, trace_copy_ms, trace_hot_ms);
            trace_output(il, 0, prompt, dst_out, n_tok);
        }
        if (stage_trace) {
            using Clock = std::chrono::steady_clock;
            using Ms = std::chrono::duration<double, std::milli>;
            thread_local Clock::time_point step_start;
            thread_local k31_strata_fable::TargetStages step;
            thread_local k31_strata_fable::HostWaits waits;
            thread_local Clock::time_point prev_end;
            thread_local int prev_owner = -1;
            if (il == 1) {
                step = {};
                waits = {};
                step_start = t_start - std::chrono::duration_cast<Clock::duration>(Ms(in_wait_us / 1000.0));
            }
            if (step.layers == il - 1) {
                step.add(Ms(t_end - t_route).count(), Ms(t_route - t_start).count(),
                    *std::max_element(trace_hot_ms, trace_hot_ms + n_gpus_),
                    *std::max_element(trace_copy_ms, trace_copy_ms + n_gpus_), min_prior, max_prior);
                if (wait_trace) {
                    // Without the caller's split, the whole wait before the layer counts as input.
                    k31_strata_fable::EntryWaits entry;
                    if (entry_waits) entry = *entry_waits;
                    else entry.in_ready_us = in_wait_us;
                    if (il > 1 && entry.owner >= 0 && prev_owner >= 0 && entry.owner != prev_owner) {
                        waits.cross(Ms(t_start - prev_end).count() - in_wait_us / 1000.0);
                    }
                    prev_end = t_end;
                    prev_owner = entry.owner;
                    const auto order = k31_strata_fable::join_order(wait_done_ms, wait_active, n_gpus_);
                    waits.add(entry, Ms(t_route - t_start).count(), Ms(t_copy - t_route).count(),
                        Ms(t_enq - t_copy).count(), Ms(t_cpu - t_enq).count(), wait_spin_ms,
                        Ms(t_end - t_cpu).count() - wait_spin_ms, wait_blocked, order,
                        order.last_card >= 0 && !gpu_cold[order.last_card].empty(), wait_seen_late_ms);
                }
                if (il == K31_MOE_LAYERS) {
                    step.span_ms = Ms(t_end - step_start).count();
                    fprintf(stderr, "[STRATA-FABLE-TARGET] rows=%d layers=%d span_ms=%.3f dense_shared_io_ms=%.3f "
                                    "router_plan_ms=%.3f hot_moe_attributed_ms=%.3f cold_compute_attributed_ms=%.3f "
                                    "copy_overlapped_ms=%.3f prior_min=%.4f prior_max=%.4f\n",
                            n_tok, step.layers, step.span_ms, step.outside_routed_moe_ms(),
                            step.router_ms, step.hot_ms, step.cold_ms, step.copy_overlap_ms,
                            step.min_prior, step.max_prior);
                    if (wait_trace) {
                        char held[160], last[96];
                        int held_n = 0, last_n = 0;
                        for (int g = 0; g < n_gpus_; ++g) {
                            held_n += snprintf(held + held_n, sizeof(held) - held_n, "%s%.3f", g ? "/" : "", waits.held_ms[g]);
                            last_n += snprintf(last + last_n, sizeof(last) - last_n, "%s%d", g ? "/" : "", waits.last_layers[g]);
                        }
                        fprintf(stderr, "[STRATA-WAITS] rows=%d layers=%d span_ms=%.3f host_outside_ms=%.3f "
                                        "in_ready_ms=%.3f out_consumed_ms=%.3f route_ms=%.3f pin_copy_ms=%.3f "
                                        "enqueue_ms=%.3f cpu_join_ms=%.3f gpu_join_ms=%.3f fold_ms=%.3f "
                                        "in_copy_gpu_ms=%.3f dense_tail_ms=%.3f dense_tail_layers=%d "
                                        "out_blocked=%d join_blocked=%d card_layers=%d "
                                        "idle_card_ms=%.3f seen_late_ms=%.3f cross_ms=%.3f cross_layers=%d "
                                        "held_ms=%s last_layers=%s last_cold_layers=%d\n",
                                n_tok, waits.layers, step.span_ms, waits.outside_ms(step.span_ms),
                                waits.in_ready_ms, waits.out_consumed_ms, waits.route_ms, waits.pin_copy_ms,
                                waits.enqueue_ms, waits.cpu_join_ms, waits.gpu_join_ms, waits.fold_ms,
                                waits.in_copy_gpu_ms, waits.dense_tail_ms, waits.dense_tail_layers,
                                waits.out_blocked, waits.join_blocked, waits.card_layers,
                                waits.idle_card_ms, waits.seen_late_ms, waits.cross_ms, waits.cross_layers,
                                held, last, waits.last_cold_layers);
                    }
                }
            }
        }
        const double enq_us  = std::chrono::duration<double, std::micro>(t_enq - t_copy).count();
        const double sync_us = std::chrono::duration<double, std::micro>(t_end - t_cpu).count();

        // Overlap-aware closed-loop auto-balancer: accounts for ~25-40 us 4-GPU sync+accum baseline when GPUs are already idle!
        if (pin_copy_us == 0.0 && auto_share_ && M >= 6) {
            if (sync_us > 95.0 && dyn_cpu_share_ < 0.75f) {
                dyn_cpu_share_ = std::min(0.75f, dyn_cpu_share_ + 0.005f);
            } else if (sync_us < 65.0 && cpu_exec_us > enq_us + 80.0 && dyn_cpu_share_ > 0.04f) {
                dyn_cpu_share_ = std::max(0.04f, dyn_cpu_share_ - 0.008f);
            }
        }

        uint64_t call_zc_b  = 0;
        uint64_t call_stg_b = 0;
        uint64_t call_seed_b = 0;
        uint64_t call_bounce_requests = 0;
        uint64_t call_cpu_b = 0;
        for (int cu : cpu_u_list) {
            call_cpu_b += (uint64_t)(lstate.matryoshka_12s ? uniq_stripes[cu] : 12) * K31_STRIPE_BYTES;
        }
        for (int g = 0; g < n_gpus_; ++g) {
            for (const auto& ct : gpu_cold[g]) {
                const size_t first = size_t(ct.prefix_stripes) * K31_STRIPE_BYTES;
                const size_t last = size_t(ct.upload_stripes) * K31_STRIPE_BYTES;
                const uint64_t tr_b = last - first;
                const auto& desc = exp_descs[ct.exp_id];
                if (expert_range_is_pinned(desc, first, last)) {
                    call_zc_b += tr_b;
                } else {
                    call_stg_b += tr_b;
                    ++call_bounce_requests;
                    if (desc.initial_seed) call_seed_b += tr_b;
                }
            }
        }

        if (pin_decode_telemetry_ && !prompt) {
            ++pin_decode_calls_;
            pin_decode_direct_ += call_zc_b;
            pin_decode_bounce_ += call_stg_b;
            pin_decode_seed_ += call_seed_b;
            pin_decode_requests_ += tot_gpu_cold;
            pin_decode_bounce_requests_ += call_bounce_requests;
            pin_decode_copy_us_ += pin_copy_us;
            pin_steered_hits_ += n_hits;
            pin_steered_routes_ += U;
            pin_natural_hits_ += nat_hits;
            pin_natural_routes_ += nat_U;
            if (pin_decode_calls_ % 920 == 0) {
                fprintf(stderr, "[K31-Strata v12] decode pin calls=%llu direct=%llu bytes bounce=%llu bytes "
                                "(%.2f%% of GPU cold bytes; seed=%llu) requests=%llu bounce_requests=%llu "
                                "mean pin_cp=%.2f us/layer dma_calls_submitted=%llu "
                                "memcpy_async_calls=%llu sm_gather_launches=%llu seam_splits=%llu "
                                "steered_hits=%llu/%llu natural_hits=%llu/%llu\n",
                        (unsigned long long)pin_decode_calls_, (unsigned long long)pin_decode_direct_,
                        (unsigned long long)pin_decode_bounce_,
                        100.0 * pin_decode_bounce_ / std::max<uint64_t>(1, pin_decode_direct_ + pin_decode_bounce_),
                        (unsigned long long)pin_decode_seed_, (unsigned long long)pin_decode_requests_,
                        (unsigned long long)pin_decode_bounce_requests_, pin_decode_copy_us_ / pin_decode_calls_,
                        (unsigned long long)(dma_stats_.memcpy_calls + dma_stats_.gather_launches),
                        (unsigned long long)dma_stats_.memcpy_calls, (unsigned long long)dma_stats_.gather_launches,
                        (unsigned long long)dma_stats_.seam_splits,
                        (unsigned long long)pin_steered_hits_, (unsigned long long)pin_steered_routes_,
                        (unsigned long long)pin_natural_hits_, (unsigned long long)pin_natural_routes_);
            }
        }
        if (prof_enabled_) {
            prof_seed_bounce_b_ += call_seed_b;
            prof_removed_mass_ += dropped_mass;
            prof_cap_overrides_ += cap_overrides;
            prof_route_tokens_ += n_tok;
        }
        if (prof_enabled_ && il == 1) {
            fprintf(stderr, "[K31-Strata v12] phase=%s tokens=%d top=%d prior=%.4f partial=%d cap_overrides=%d dropped_mass=%.4f\n",
                    prompt ? "prompt" : "verify", n_tok, prompt || force_exact ? K : std::min(K, decode_top_k_),
                    prompt ? prefill_prior_ : route_prior_, int(partial), cap_overrides, dropped_mass / n_tok);
        }
        record_prof(
            in_wait_us,
            std::chrono::duration<double, std::micro>(t_route - t_start).count(),
            pin_copy_us,
            enq_us,
            cpu_exec_us, sync_us,
            in_wait_us + std::chrono::duration<double, std::micro>(t_end - t_start).count(),
            U, n_hits, M, nat_U, nat_hits, call_zc_b, call_stg_b, call_cpu_b
        );
    }

    // ------------------------------------------------------------------------
    // 4,096-Token Expert-Grouped Batched Prefill Path (/boost v11):
    //   - Zero-malloc exact-width CSR grouping; 4/8/12 tiers and exact legacy-width fallback
    //   - Async hot_stream IMMA overlapped with cold PCIe DMA & 24-core CCD SpinPool sparse-tail co-execution
    //   - Retained cold prefix slots, independent ping-pong metadata, calibrated byte/tile LPT costs
    // ------------------------------------------------------------------------
    void forward_prefill_grouped(const k31_strata_layer_args& args,
                                 const float* routed_in, const float* logits, const float* bias,
                                 int total_tok, float* dst_out,
                                 bool cuda_io = false, int owner_g = -1, cudaStream_t owner_stream = nullptr,
                                 int tp_n_ranks = 1, const int* tp_rank_gs = nullptr,
                                 cudaStream_t const* tp_streams = nullptr, float* const* tp_dsts = nullptr,
                                 bool force_exact = false) {
        ensure_initialized();
        const int il = args.il;
        if (mul1_active(il, args.n_expert) || late_active(il, args.n_expert)) {
            // Reuse the short router for bounded FP32 chunks, including grouped prefill.
            std::vector<float> x, scores, out;
            if (cuda_io) {
                x.resize(K31_MAX_TOK*K31_DIM);
                scores.resize(K31_MAX_TOK*args.n_expert);
                out.resize(x.size());
            }
            for (int b = 0; b < total_tok; b += K31_MAX_TOK) {
                int rows = std::min(K31_MAX_TOK, total_tok-b);
                auto src = routed_in + size_t(b)*K31_DIM;
                auto logit = logits + size_t(b)*args.n_expert;
                auto dst = dst_out + size_t(b)*K31_DIM;
                if (cuda_io) {
                    K31_CUDA_CHECK(cudaSetDevice(gpus_[owner_g].dev_id));
                    K31_CUDA_CHECK(cudaMemcpyAsync(x.data(), src, rows*K31_DIM*sizeof(float), cudaMemcpyDeviceToHost, owner_stream));
                    K31_CUDA_CHECK(cudaMemcpyAsync(scores.data(), logit, rows*args.n_expert*sizeof(float), cudaMemcpyDeviceToHost, owner_stream));
                    K31_CUDA_CHECK(cudaStreamSynchronize(owner_stream));
                    src = x.data();
                    logit = scores.data();
                    dst = out.data();
                }
                forward_chunk(args, src, logit, bias, rows, dst, total_tok, b, force_exact);
                if (cuda_io) for (int r=0; r<tp_n_ranks; ++r) {
                    K31_CUDA_CHECK(cudaSetDevice(gpus_[tp_rank_gs[r]].dev_id));
                    K31_CUDA_CHECK(cudaMemcpyAsync(tp_dsts[r]+size_t(b)*K31_DIM, dst, rows*K31_DIM*sizeof(float),
                                                   cudaMemcpyHostToDevice, tp_streams[r]));
                    K31_CUDA_CHECK(cudaStreamSynchronize(tp_streams[r]));
                }
            }
            return;
        }
        if (il == 1) reload_live_knobs();

        const int  E = args.n_expert;
        const int  K = args.n_expert_used;
        const auto& lstate = ensure_layer_host_layout(il, args, bias);
        prefill_tok_acc_[il] += total_tok;
        if (prefill_tok_acc_[il] >= 8192) {
            layer_clock_[il]     += prefill_tok_acc_[il] / 8192;
            prefill_tok_acc_[il] %= 8192;
        }

        if (cuda_io) {
            ensure_prefill_cuda_buffers();
        }

        const ExpertHostDesc* exp_descs = layer_exp_desc_[il];
        const bool apply_pref_approx = !force_exact && !loop_exact_alarm_;
        const float eff_prior        = apply_pref_approx ? prefill_prior_ : 0.0f;
        const bool apply_pref_matry  = lstate.matryoshka_12s && !force_exact && !loop_exact_alarm_ && prefill_matry_;
        const int* rank_sched        = (il >= matry_deep_min_il_) ? matry_deep_sched_ : matry_sched_;
        if (prof_enabled_ && il == 1) {
            fprintf(stderr, "[K31-Strata v12] phase=grouped tokens=%d top=%d prior=%.4f full_width=%d\n",
                    total_tok, K, eff_prior, int(!apply_pref_matry));
        }

        thread_local k31_prefill::FlatCsr csr;
        auto& tok_ids = csr.routed_expert;
        auto& tok_ws = csr.routed_weight;
        auto& tok_stripes = csr.routed_width;
        auto& csr_tok = csr.token;
        auto& csr_w = csr.weight;
        thread_local std::vector<int8_t> xq_vec;
        thread_local std::vector<float> xd_vec;
        if (E <= 0 || E > K31_MAX_EXPS || K <= 0 || K > E) std::abort();
        const int chunk_limit = std::min(max_prefill_tok_, k31_prefill::kMaxAssignments / K);
        const bool trace = begin_demand_trace(il, true, (total_tok + chunk_limit - 1) / chunk_limit);
        const auto pref_cost = k31_prefill::CostModel::from_env();

        for (int b0 = 0; b0 < total_tok; b0 += chunk_limit) {
            const int B = std::min(chunk_limit, total_tok - b0);
            const float* l_sub = nullptr;
            float*       y_sub = nullptr;
            const int8_t* xq_ptr = nullptr;
            const float*  xd_ptr = nullptr;

            if (cuda_io) {
                auto& octx = gpus_[owner_g];
                K31_CUDA_CHECK(cudaSetDevice(octx.dev_id));
                strata_quantize_q8_kernel<<<B * (K31_DIM / 256), 256, 0, owner_stream>>>(
                    routed_in + (size_t)b0 * K31_DIM, 1, B, K31_DIM, octx.d_xq, octx.d_xd);
                K31_CUDA_CHECK(cudaMemcpyAsync(pref_xq_pinned_, octx.d_xq, (size_t)B * K31_DIM, cudaMemcpyDeviceToHost, owner_stream));
                K31_CUDA_CHECK(cudaMemcpyAsync(pref_xd_pinned_, octx.d_xd, (size_t)B * (K31_DIM / 256) * sizeof(float), cudaMemcpyDeviceToHost, owner_stream));
                K31_CUDA_CHECK(cudaMemcpyAsync(pref_logits_pinned_, logits + (size_t)b0 * E, (size_t)B * E * sizeof(float), cudaMemcpyDeviceToHost, owner_stream));
                K31_CUDA_CHECK(cudaStreamSynchronize(owner_stream));
                xq_ptr = pref_xq_pinned_;
                xd_ptr = pref_xd_pinned_;
                l_sub  = pref_logits_pinned_;
                y_sub  = pref_out_pinned_;
            } else {
                const float* x_sub = routed_in + (size_t)b0 * K31_DIM;
                l_sub = logits  + (size_t)b0 * E;
                y_sub = dst_out + (size_t)b0 * K31_DIM;
                xq_vec.resize((size_t)B * K31_DIM);
                xd_vec.resize((size_t)B * (K31_DIM / 256));
                struct QCtx { const float* x; int B; int8_t* xq; float* xd; } qctx{x_sub, B, xq_vec.data(), xd_vec.data()};
                pool_.run([](int tid, int nth, void* p) {
                    auto* q = static_cast<QCtx*>(p);
                    int t0 = (q->B * tid) / nth, t1 = (q->B * (tid + 1)) / nth;
                    if (t1 > t0) {
                        strata_quantize_act_avx2(q->x + (size_t)t0 * K31_DIM, t1 - t0, K31_DIM,
                                                 q->xq + (size_t)t0 * K31_DIM, q->xd + (size_t)t0 * (K31_DIM / 256));
                    }
                }, &qctx, cpu_threads_);
                xq_ptr = xq_vec.data();
                xd_ptr = xd_vec.data();
            }
            std::memset(y_sub, 0, (size_t)B * K31_DIM * sizeof(float));

            // 2. Parallel router top-K per token across all physical cores!
            struct RCtx {
                const float* l_sub; const float* bias; const int16_t* cache_gpu_row;
                int B, E, K, weights_norm;
                float weights_scale, eff_prior;
                bool apply_matry;
                bool native_scores;
                const int* rank_sched;
                int* tok_ids; float* tok_ws; uint8_t* tok_stripes;
            } rctx{
                l_sub, bias, cache_gpu_[il], B, E, K, args.weights_norm,
                args.weights_scale, eff_prior, apply_pref_matry, eff_prior == 0.0f && !apply_pref_matry, rank_sched,
                tok_ids.data(), tok_ws.data(), tok_stripes.data()
            };

            pool_.run([](int tid, int nth, void* p) {
                auto* r = static_cast<RCtx*>(p);
                int t0 = (r->B * tid) / nth, t1 = (r->B * (tid + 1)) / nth;
                alignas(32) float probs[K31_MAX_EXPS];
                alignas(32) float scores[K31_MAX_EXPS];
                int idx[K31_MAX_EXPS];
                for (int t = t0; t < t1; ++t) {
                    const float* lt = r->l_sub + (size_t)t * r->E;
                    int e = 0;
                    for (; !r->native_scores && e + 8 <= r->E; e += 8) {
                        __m256 pv = strata_fast_sigmoid_avx2(_mm256_loadu_ps(lt + e));
                        _mm256_store_ps(probs + e, pv);
                        __m256 bv = r->bias ? _mm256_loadu_ps(r->bias + e) : _mm256_setzero_ps();
                        _mm256_store_ps(scores + e, _mm256_add_ps(pv, bv));
                    }
                    for (; e < r->E; ++e) {
                        float pv = 1.0f / (1.0f + std::exp(-lt[e]));
                        probs[e] = pv; scores[e] = pv + (r->bias ? r->bias[e] : 0.0f);
                    }
                    for (int j = 0; j < r->E; ++j) {
                        if (!std::isfinite(scores[j])) { probs[j] = 0.0f; scores[j] = -1e9f; }
                        else if (r->eff_prior > 0.0f && r->cache_gpu_row[j] >= 0) { scores[j] += r->eff_prior; }
                        idx[j] = j;
                    }
                    std::partial_sort(idx, idx + r->K, idx + r->E, [&](int a, int b) {
                        return scores[a] != scores[b] ? (scores[a] > scores[b]) : (a < b);
                    });
                    float wsum = 0.0f;
                    for (int k = 0; k < r->K; ++k) wsum += probs[idx[k]];
                    float inv_sum = r->weights_norm ? (1.0f / std::max(wsum, 6.103515625e-5f)) : 1.0f;
                    float wscale  = (r->weights_scale != 0.0f) ? r->weights_scale : 1.0f;
                    for (int k = 0; k < r->K; ++k) {
                        int ex = idx[k];
                        const size_t oi = (size_t)t * r->K + k;
                        r->tok_ids[oi]     = ex;
                        r->tok_ws[oi]      = probs[ex] * inv_sum * wscale;
                        r->tok_stripes[oi] = (uint8_t)(r->apply_matry ? r->rank_sched[std::clamp(k, 0, 15)] : 12);
                    }
                }
            }, &rctx, cpu_threads_);

            // Exact-width CSR: no 8-token tile can cross a tier boundary.
            csr.build(E, B, K, !apply_pref_matry);
            const int* exp_cnt = csr.count.data();
            const int* exp_off = csr.offset.data();
            const int* exp_req_stripes = csr.max_width.data();
            const int* exp_tile_stripes = csr.tile_stripes.data();

            // 3. Separate Cached Hot Experts vs Sparse CPU Cold Co-Execution vs LPT Stripe-Balanced 4-GPU Cold Streaming
            thread_local std::vector<int> gpu_hot_exps[8];
            thread_local std::vector<int> gpu_cold_exps[8];
            thread_local std::vector<int> cold_cands;
            thread_local std::vector<int> cpu_cold_exps;
            for (int g = 0; g < 8; ++g) {
                gpu_hot_exps[g].clear();
                gpu_cold_exps[g].clear();
            }
            cold_cands.clear();
            cpu_cold_exps.clear();
            if (cold_cands.capacity() < (size_t)E) cold_cands.reserve(E);
            for (int e = 0; e < E; ++e) {
                if (exp_cnt[e] <= 0) continue;
                if (prefill_updates_crf_) {
                    float boost = std::min(4.0f, 0.25f * (float)exp_cnt[e]);
                    crf_[il][e]      = decayed_crf(il, e) + boost;
                    last_use_[il][e] = layer_clock_[il];
                }

                int cg = cache_gpu_[il][e];
                if (cg >= 0 && cache_slot_[il][e] >= 0 &&
                    (!mixed_arena_ || k31_mixed_arena::covers(resident_stripes_[il][e], exp_req_stripes[e]))) {
                    gpu_hot_exps[cg].push_back(e);
                } else {
                    cold_cands.push_back(e);
                }
            }

            // LPT scheduling uses one prefix transfer plus exact homogeneous
            // compute tiles. CPU/GPU calibration is injectable from measured runs.
            std::sort(cold_cands.begin(), cold_cands.end(), [&](int a, int b) {
                const double ca = pref_cost.gpu_cost(exp_req_stripes[a], exp_tile_stripes[a]);
                const double cb = pref_cost.gpu_cost(exp_req_stripes[b], exp_tile_stripes[b]);
                return ca != cb ? ca > cb : a < b;
            });
            double pref_gpu_load[8] = {};
            for (int g = 0; g < n_gpus_; ++g)
                for (int e : gpu_hot_exps[g])
                    pref_gpu_load[g] += exp_tile_stripes[e] * pref_cost.gpu_us_per_tile_stripe;
            double pref_cpu_load = 0;
            size_t pref_bytes[8] = {};
            int pref_copies[8] = {};
            const int sched_teams = std::max(1, cpu_threads_ / pool_.ccd_team_size(cpu_threads_));
            std::array<int, K31_MAX_EXPS> pref_prefix{};
            for (int e : cold_cands) {
                int best_g = -1;
                double best_finish = 1e300;
                const int visible_mask = (1 << n_gpus_) - 1;
                const int cold_mask = (cold_dma_gpu_mask_ & visible_mask) ? cold_dma_gpu_mask_ & visible_mask : visible_mask;
                const int prefix = resident_prefix_width(il, e, exp_req_stripes[e]);
                const int owner = prefix ? cache_gpu_[il][e] : -1;
                if (prefix && (cold_mask & (1 << owner))) pref_prefix[e] = prefix;
                const int eligible = pref_prefix[e] ? 1 << owner : cold_mask;
                const size_t candidate = ((lstate.matryoshka_12s ? exp_req_stripes[e] : 12) - pref_prefix[e]) *
                                         K31_STRIPE_BYTES;
                const double compute = exp_tile_stripes[e] * pref_cost.gpu_us_per_tile_stripe;
                for (int g = 0; g < n_gpus_; ++g) {
                    if (!(eligible & (1 << g))) continue;
                    bool all_busy = n_gpus_ > 1;
                    for (int rank = 0; rank < n_gpus_; ++rank) all_busy &= rank == g || pref_copies[rank] > 0;
                    const auto copy = cold_copy_finish(g, candidate, pref_bytes, pref_copies, all_busy);
                    const double finish = pref_gpu_load[g] + compute + copy.finish_ns / 1000.0;
                    if (best_g < 0 || finish < best_finish) { best_finish = finish; best_g = g; }
                }
                const double cpu_finish = pref_cpu_load + pref_cost.cpu_cost(exp_tile_stripes[e]) / sched_teams;
                const bool wider_than_resident = mixed_arena_ && resident_stripes_[il][e] > 0 &&
                    !k31_mixed_arena::covers(resident_stripes_[il][e], exp_req_stripes[e]);
                if (n_gpus_ == 0 || (!gpu_experts_only_ && !wider_than_resident && !lstate.any_unpinned &&
                                     cpu_threads_ >= 3 && cpu_finish < best_finish)) {
                    cpu_cold_exps.push_back(e);
                    pref_cpu_load = cpu_finish;
                } else {
                    gpu_cold_exps[best_g].push_back(e);
                    pref_gpu_load[best_g] += compute;
                    pref_bytes[best_g] += candidate;
                    ++pref_copies[best_g];
                }
            }
            int n_cpu_tasks = 0;
            for (int e : cpu_cold_exps) n_cpu_tasks = csr.append_cpu_tasks(e, n_cpu_tasks);
            note_cpu_experts(il, cpu_cold_exps.size());
            if (trace) {
                const int chunk = b0 / chunk_limit;
                uint64_t route_hash = UINT64_C(14695981039346656037);
                for (int t = 0; t < B; ++t) {
                    for (int k = 0; k < K; ++k) {
                        const size_t assignment = size_t(t) * K + k;
                        route_hash = trace_route(route_hash, t, tok_ids[assignment], tok_stripes[assignment]);
                    }
                }
                for (int g = 0; g < n_gpus_; ++g) {
                    for (int e : gpu_hot_exps[g]) trace_demand(il, chunk, true, e, g, exp_req_stripes[e], 0, 0);
                    for (int e : gpu_cold_exps[g]) {
                        const int width = lstate.matryoshka_12s ? exp_req_stripes[e] : 12;
                        trace_demand(il, chunk, true, e, g, width, width - pref_prefix[e], pref_prefix[e]);
                    }
                }
                for (int e : cpu_cold_exps) trace_demand(il, chunk, true, e, -1, exp_req_stripes[e], 0, 0);
                const float unmeasured[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
                trace_block(il, chunk, true, route_hash, -1, unmeasured, unmeasured, unmeasured);
            }

            // Launch async 24-core CCD SpinPool co-execution for sparse cold tail experts (0 PCIe bytes, runs during GPU DMA+IMMA!)
            const int pref_team_sz = pool_.ccd_team_size(cpu_threads_);
            const int pref_n_teams = cpu_threads_ / pref_team_sz;
            alignas(64) std::atomic<int> next_pref_cpu_exp{0};
            struct alignas(64) PaddedLaneLock {
                std::atomic_flag flag = ATOMIC_FLAG_INIT;
            };
            PaddedLaneLock lane_locks[16];
            const bool use_mxfp4_down = mxfp4_down_active_for_layer(il);
            struct PrefCpuCtx {
                CcdTeamScratch* const* teams;
                std::atomic<int>* next_exp;
                PaddedLaneLock* lane_locks;
                int team_sz;
                const k31_prefill::Tile* tasks;
                int n_cpu_tasks;
                const int* csr_tok;
                const float* csr_w;
                const ExpertHostDesc* exp_descs;
                bool swizzled;
                bool matry12;
                const int8_t* xq;
                const float* xd;
                float* y_sub;
                float situ_beta, situ_lin_beta;
                bool pdep;
                bool nta;
                const k31_mxfp4_sidecar::Mxfp4DownSidecar* mxfp4_sidecar;
                int il;
            } pcpu_ctx{
                teams_.data(), &next_pref_cpu_exp, lane_locks, pref_team_sz,
                csr.cpu_tasks.data(), n_cpu_tasks, csr_tok.data(), csr_w.data(),
                exp_descs, lstate.swizzled, lstate.matryoshka_12s,
                xq_ptr, xd_ptr, y_sub, args.situ_beta, args.situ_linear_beta, has_fast_pdep_, nta_prefetch_,
                use_mxfp4_down ? &mxfp4_sidecar_ : nullptr, il
            };

            if (!cpu_cold_exps.empty()) {
                for (int tm = 0; tm < pref_n_teams; ++tm) {
                    teams_[tm]->bar.store(0, std::memory_order_relaxed);
                }
                pool_.start_async([](int tid, int nth, void* p) {
                    (void)nth;
                    auto* c = static_cast<PrefCpuCtx*>(p);
                    const int tsz  = c->team_sz;
                    const int tm   = tid / tsz;
                    const int lane = tid % tsz;
                    CcdTeamScratch* S = c->teams[tm];

                    const int d0 = (((K31_DIM >> 4) * lane) / tsz) << 4;
                    const int d1 = (lane + 1 == tsz) ? K31_DIM : ((((K31_DIM >> 4) * (lane + 1)) / tsz) << 4);

                    auto team_sync = [&](int& step) {
                        if (tsz <= 1) return;
                        step += tsz;
                        S->bar.fetch_add(1, std::memory_order_acq_rel);
                        while (S->bar.load(std::memory_order_acquire) < step) _mm_pause();
                    };

                    alignas(64) float g_strip[K31_MAX_TOK * 8];
                    alignas(64) float u_strip[K31_MAX_TOK * 8];
                    constexpr size_t kGateRowBytes = (size_t)(K31_DIM / 256) * 66;

                    int step = 0;
                    while (true) {
                        if (lane == 0) {
                            int claimed = c->next_exp->fetch_add(1, std::memory_order_relaxed);
                            S->claimed_idx = claimed;
                            if (claimed < c->n_cpu_tasks) {
                                const auto task = c->tasks[claimed];
                                const int beg = task.begin;
                                const int m_tok = task.count;
                                S->m_tok = m_tok;
                                for (int m = 0; m < m_tok; ++m) {
                                    const int j = c->csr_tok[beg + m];
                                    S->act_j[m] = j;
                                    S->act_w[m] = c->csr_w[beg + m];
                                    std::memcpy(S->xq_sub + (size_t)m * K31_DIM, c->xq + (size_t)j * K31_DIM, K31_DIM);
                                    std::memcpy(S->xd_sub + (size_t)m * (K31_DIM / 256), c->xd + (size_t)j * (K31_DIM / 256), (K31_DIM / 256) * sizeof(float));
                                }
                            }
                        }
                        team_sync(step);
                        const int idx_c = S->claimed_idx;
                        if (idx_c >= c->n_cpu_tasks) break;
                        const int m_tok = S->m_tok;
                        if (m_tok <= 0) { team_sync(step); continue; }

                        const int e         = c->tasks[idx_c].expert;
                        const int exp_s     = c->matry12 ? c->tasks[idx_c].width : 12;
                        const int exp_inter = exp_s * 256;
                        const int mr0       = (((exp_inter >> 4) * lane) / tsz) << 4;
                        const int mr1       = (lane + 1 == tsz) ? exp_inter : ((((exp_inter >> 4) * (lane + 1)) / tsz) << 4);
                        const uint8_t* gp   = c->exp_descs[e].gate_ptr;
                        const uint8_t* up   = c->exp_descs[e].up_ptr;
                        const uint8_t* dp   = c->exp_descs[e].down_ptr;

                        for (int rb = mr0; rb < mr1; rb += 8) {
                            const int r_len = std::min(8, mr1 - rb);
                            if (c->matry12) {
                                const int sb  = rb >> 8;
                                const int lrb = rb & 255;
                                const uint8_t* slab = (sb < 4) ? gp : ((sb < 8) ? up : dp);
                                const uint8_t* w_sb = slab + (size_t)(sb & 3) * K31_STRIPE_BYTES;
                                strata_cpu_matvec_swizzled_opt1a(w_sb, 256, lrb, lrb + r_len, K31_DIM, S->xq_sub, S->xd_sub, m_tok, g_strip, 8, lrb, false, c->pdep, c->nta);
                                strata_cpu_matvec_swizzled_opt1a(w_sb + K31_STRIPE_SUBMAT_BYTES, 256, lrb, lrb + r_len, K31_DIM, S->xq_sub, S->xd_sub, m_tok, u_strip, 8, lrb, false, c->pdep, c->nta);
                            } else if (c->swizzled) {
                                strata_cpu_matvec_swizzled_opt1a(gp, K31_INTER, rb, rb + r_len, K31_DIM, S->xq_sub, S->xd_sub, m_tok, g_strip, 8, rb, false, c->pdep, c->nta);
                                strata_cpu_matvec_swizzled_opt1a(up, K31_INTER, rb, rb + r_len, K31_DIM, S->xq_sub, S->xd_sub, m_tok, u_strip, 8, rb, false, c->pdep, c->nta);
                            } else {
                                const size_t row_off = (size_t)rb * kGateRowBytes;
                                strata_cpu_matvec_raw_iq2(gp + row_off, 0, r_len, K31_DIM, S->xq_sub, S->xd_sub, m_tok, g_strip, 8, false, c->pdep, c->nta);
                                strata_cpu_matvec_raw_iq2(up + row_off, 0, r_len, K31_DIM, S->xq_sub, S->xd_sub, m_tok, u_strip, 8, false, c->pdep, c->nta);
                            }
                            for (int m = 0; m < m_tok; ++m) {
                                strata_situ_avx2(g_strip + m * 8, u_strip + m * 8,
                                                 S->act_w[m], c->situ_beta, c->situ_lin_beta, 0, r_len,
                                                 S->h_buf + (size_t)m * K31_INTER + rb);
                            }
                        }
                        team_sync(step);

                        if (c->mxfp4_sidecar != nullptr) {
                            const uint8_t* mxfp4_mat = c->mxfp4_sidecar->expert_ptr(c->il, e);
                            if (!mxfp4_mat) {
                                fprintf(stderr, "[K31-Strata FATAL] MXFP4 Down sidecar prefill CPU lookup failed for layer=%d expert=%d\n",
                                        c->il, e);
                                std::abort();
                            }
                            strata_cpu_down_mxfp4(mxfp4_mat, exp_s, d0, d1, S->h_buf, m_tok, S->dn_buf);
                        } else {
                            strata_quantize_team_blocks(S, m_tok, exp_s, lane, tsz);
                            team_sync(step);
                            strata_gather_team_scales(S, m_tok, exp_s, lane, tsz);
                            team_sync(step);

                            if (c->matry12) {
                                strata_cpu_down_matryoshka(gp, up, dp, exp_s, d0, d1,
                                                           S->hq, S->hd, m_tok, S->dn_buf, c->pdep, c->nta);
                            } else if (c->swizzled) {
                                strata_cpu_matvec_swizzled_opt1a(dp, K31_DIM, d0, d1, K31_INTER, S->hq, S->hd, m_tok, S->dn_buf, K31_DIM, 0, false, c->pdep, c->nta);
                            } else {
                                strata_cpu_matvec_raw_iq2(dp, d0, d1, K31_INTER, S->hq, S->hd, m_tok, S->dn_buf, K31_DIM, false, c->pdep, c->nta);
                            }
                        }
                        while (c->lane_locks[lane].flag.test_and_set(std::memory_order_acquire)) _mm_pause();
                        for (int m = 0; m < m_tok; ++m) {
                            strata_vec_acc_avx2(c->y_sub + (size_t)S->act_j[m] * K31_DIM + d0,
                                                S->dn_buf + (size_t)m * K31_DIM + d0, d1 - d0);
                        }
                        c->lane_locks[lane].flag.clear(std::memory_order_release);
                        team_sync(step);
                    }
                }, &pcpu_ctx, cpu_threads_);
            }

            int prev_dev = 0;
            if (n_gpus_ > 0) cudaGetDevice(&prev_dev);
            for (int g = 0; g < n_gpus_; ++g) {
                if (gpu_hot_exps[g].empty() && gpu_cold_exps[g].empty()) continue;
                auto& ctx = gpus_[g];
                K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                if (!(cuda_io && g == owner_g)) {
                    K31_CUDA_CHECK(cudaMemcpyAsync(ctx.d_xq, xq_ptr, (size_t)B * K31_DIM, cudaMemcpyHostToDevice, ctx.hot_stream));
                    K31_CUDA_CHECK(cudaMemcpyAsync(ctx.d_xd, xd_ptr, (size_t)B * (K31_DIM / 256) * sizeof(float), cudaMemcpyHostToDevice, ctx.hot_stream));
                }
                clear_rank_output(ctx, B, ctx.hot_stream);
                K31_CUDA_CHECK(cudaEventRecord(ctx.ev_meta_ready, ctx.hot_stream));
            }

            // 3A. Enqueue Cached Hot Experts on ctx.hot_stream WITHOUT blocking cold PCIe DMA!
            size_t hot_cur[8]     = {0};
            int    hot_tok_off[8] = {0};
            bool   had_hot[8]     = {false};
            int    hot_wave_iter  = 0;
            while (true) {
                bool any_hot = false;
                for (int g = 0; g < n_gpus_; ++g) {
                    if (hot_cur[g] >= gpu_hot_exps[g].size()) continue;
                    auto& ctx = gpus_[g];
                    if (hot_wave_iter > 0) {
                        // Only if a single GPU exceeded 256 hot tiles (>2048 hot hits), wait before reusing h_pref_pinned
                        K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                        K31_CUDA_CHECK(cudaStreamSynchronize(ctx.hot_stream));
                    }
                    PrefillWavePinned* hp = ctx.h_pref_pinned;
                    int hot_tile_exp[K31_MAX_BATCH_EXP];
                    int nt = 0;

                    while (hot_cur[g] < gpu_hot_exps[g].size()) {
                        const int e   = gpu_hot_exps[g][hot_cur[g]];
                        const int beg = exp_off[e];
                        const int cnt = exp_cnt[e];
                        if (nt >= K31_MAX_BATCH_EXP) break;

                        const int slot = cache_slot_[il][e];
                        int off = hot_tok_off[g];
                        while (off < cnt && nt < K31_MAX_BATCH_EXP) {
                            const auto tile = csr.tile(e, off);
                            int ti = nt++;
                            hot_tile_exp[ti] = e;
                            hp->slots[ti] = slot;
                            hp->stripes[ti] = tile.width;
                            for (int k = 0; k < 8; ++k) {
                                if (k < tile.count) {
                                    hp->tmap[ti * 8 + k] = csr_tok[beg + off + k];
                                    hp->w[ti * 8 + k]    = csr_w[beg + off + k];
                                } else {
                                    hp->tmap[ti * 8 + k] = -1;
                                    hp->w[ti * 8 + k]    = 0.0f;
                                }
                            }
                            off += tile.count;
                        }
                        if (off >= cnt) {
                            hot_cur[g]++;
                            hot_tok_off[g] = 0;
                        } else {
                            hot_tok_off[g] = off;
                            break;
                        }
                    }
                    if (nt == 0) continue;
                    any_hot = true;
                    had_hot[g] = true;
                    K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                    K31_CUDA_CHECK(cudaMemcpyAsync(ctx.d_slots,   hp->slots, (size_t)nt * sizeof(int), cudaMemcpyHostToDevice, ctx.hot_stream));
                    K31_CUDA_CHECK(cudaMemcpyAsync(ctx.d_tok_map, hp->tmap,  (size_t)nt * 8 * sizeof(int), cudaMemcpyHostToDevice, ctx.hot_stream));
                    K31_CUDA_CHECK(cudaMemcpyAsync(ctx.d_weights, hp->w,     (size_t)nt * 8 * sizeof(float), cudaMemcpyHostToDevice, ctx.hot_stream));

                    if (lstate.matryoshka_12s) {
                        K31_CUDA_CHECK(cudaMemcpyAsync(ctx.d_hot_pref_stripes, hp->stripes, (size_t)nt * sizeof(int), cudaMemcpyHostToDevice, ctx.hot_stream));
                        strata_fused_gate_up_situ_imma_kernel<4, false, true><<<dim3(K31_INTER / 16, nt), 128, 0, ctx.hot_stream>>>(
                            ctx.d_arena, K31_EXP_BYTES, ctx.d_slots, ctx.d_tok_map, ctx.d_weights,
                            nt, K31_INTER, K31_DIM, ctx.d_xq, ctx.d_xd,
                            8, args.situ_beta, args.situ_linear_beta, ctx.d_gate_hot, ctx.d_hot_pref_stripes, nullptr, ctx.d_slot_byte_offsets);
                        if (use_mxfp4_down) {
                            dispatch_mxfp4_down_chunked(ctx, il, hot_tile_exp, nt, 0, K31_STAGING_SLOTS / 2,
                                                        ctx.d_gate_hot, 8, ctx.d_tok_map, ctx.d_hot_pref_stripes, ctx.hot_stream);
                        } else {
                            strata_quantize_q8_kernel<<<nt * 8 * (K31_INTER / 256), 256, 0, ctx.hot_stream>>>(
                                ctx.d_gate_hot, nt, 8, K31_INTER, ctx.d_hq_hot, ctx.d_hd_hot, ctx.d_hot_pref_stripes);
                            K31_LAUNCH_DOWN(false, true, ctx, dim3(K31_DIM / 16, nt), ctx.hot_stream,
                                ctx.d_arena, K31_EXP_BYTES, K31_GATE_BYTES + K31_UP_BYTES, ctx.d_slots, ctx.d_tok_map, nt, K31_DIM, K31_INTER, ctx.d_hq_hot, ctx.d_hd_hot, true, 8, true, ctx.d_out_hot, ctx.d_hot_pref_stripes, nullptr, ctx.d_slot_byte_offsets, ctx.d_out_fix);
                        }
                    } else {
                        strata_fused_gate_up_situ_imma_kernel<4, false, false><<<dim3(K31_INTER / 16, nt), 128, 0, ctx.hot_stream>>>(
                            ctx.d_arena, K31_EXP_BYTES, ctx.d_slots, ctx.d_tok_map, ctx.d_weights,
                            nt, K31_INTER, K31_DIM, ctx.d_xq, ctx.d_xd,
                            8, args.situ_beta, args.situ_linear_beta, ctx.d_gate_hot, nullptr);
                        if (use_mxfp4_down) {
                            dispatch_mxfp4_down_chunked(ctx, il, hot_tile_exp, nt, 0, K31_STAGING_SLOTS / 2,
                                                        ctx.d_gate_hot, 8, ctx.d_tok_map, nullptr, ctx.hot_stream);
                        } else {
                            strata_quantize_q8_kernel<<<nt * 8 * (K31_INTER / 256), 256, 0, ctx.hot_stream>>>(
                                ctx.d_gate_hot, nt, 8, K31_INTER, ctx.d_hq_hot, ctx.d_hd_hot);
                            K31_LAUNCH_DOWN(false, false, ctx, dim3(K31_DIM / 16, nt), ctx.hot_stream,
                                ctx.d_arena, K31_EXP_BYTES, K31_GATE_BYTES + K31_UP_BYTES, ctx.d_slots, ctx.d_tok_map, nt, K31_DIM, K31_INTER, ctx.d_hq_hot, ctx.d_hd_hot, true, 8, true, ctx.d_out_hot, nullptr, nullptr, nullptr, ctx.d_out_fix);
                        }
                    }
                }
                if (!any_hot) break;
                hot_wave_iter++;
                bool more_hot = false;
                for (int g = 0; g < n_gpus_; ++g) {
                    if (hot_cur[g] < gpu_hot_exps[g].size()) { more_hot = true; break; }
                }
                if (!more_hot) break;
            }
            for (int g = 0; g < n_gpus_; ++g) {
                if (had_hot[g]) {
                    K31_CUDA_CHECK(cudaSetDevice(gpus_[g].dev_id));
                    K31_CUDA_CHECK(cudaEventRecord(gpus_[g].ev_hot_done, gpus_[g].hot_stream));
                }
            }

            // 3B. Stream Cold Experts via 2-Bank (16+16 Slot) Ping-Pong dma_stream / cold_stream Overlap!
            constexpr int kBankStg   = K31_STAGING_SLOTS / 2; // 16 experts per bank
            constexpr int kBankTiles = K31_MAX_BATCH_EXP / 2; // 128 tiles per bank
            size_t cold_cur[8]     = {0};
            int    cold_tok_off[8] = {0};
            int    cold_waves[8]   = {0};
            int    wave_idx        = 0;
            k31_prefill::ColdSlots cold_slots[8];

            while (true) {
                const int bank      = wave_idx & 1;
                const int tile_base = bank * kBankTiles;
                bool any_cold = false;
                thread_local std::vector<CopyJob> cjobs;
                cjobs.clear();

                struct ColdWave {
                    int n_tiles   = 0;
                    int n_uploads = 0;
                    struct Up { int stg; int exp_id; int stripes; };
                    Up uploads[kBankStg];
                    int tile_exp[kBankTiles];
                    std::array<bool, K31_STAGING_SLOTS> used{};
                };
                ColdWave wave[8];

                for (int g = 0; g < n_gpus_; ++g) {
                    if (cold_cur[g] >= gpu_cold_exps[g].size()) continue;
                    auto& ctx = gpus_[g];
                    if (cold_waves[g] >= 2) {
                        // Ensure dma_stream finished reading host bank (wave_idx - 2) before overwriting h_pref_cold_pinned[bank]
                        K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                        while (true) {
                            cudaError_t q = cudaEventQuery(ctx.ev_pref_dma[bank]);
                            if (q == cudaSuccess) break;
                            if (q != cudaErrorNotReady) K31_CUDA_CHECK(q);
                            _mm_pause();
                        }
                    }
                    PrefillWavePinned* hp = ctx.h_pref_cold_pinned;
                    while (cold_cur[g] < gpu_cold_exps[g].size()) {
                        const int e   = gpu_cold_exps[g][cold_cur[g]];
                        const int beg = exp_off[e];
                        const int cnt = exp_cnt[e];
                        if (wave[g].n_tiles >= kBankTiles) break;
                        const bool continuation = cold_tok_off[g] != 0;
                        const int stg = cold_slots[g].acquire(bank, continuation, wave[g].used);
                        if (stg < 0) break;
                        wave[g].used[stg] = true;
                        any_cold = true;
                        const int up_stripes = lstate.matryoshka_12s ? exp_req_stripes[e] : 12;
                        if (!continuation) {
                            wave[g].uploads[wave[g].n_uploads++] = {stg, e, up_stripes};
                            uint8_t* p_dst = ctx.h_raw_pinned + (size_t)stg * K31_EXP_BYTES;
                            stage_expert_range(exp_descs[e], p_dst, pref_prefix[e], up_stripes, cjobs);
                        }

                        int off = cold_tok_off[g];
                        while (off < cnt && wave[g].n_tiles < kBankTiles) {
                            const auto tile = csr.tile(e, off);
                            const int ti     = wave[g].n_tiles++;
                            wave[g].tile_exp[ti] = e;
                            const int dst_ti = tile_base + ti;
                            const int tile_s = tile.width;
                            hp->slots[dst_ti]   = stg;
                            hp->stripes[dst_ti] = tile_s;
                            for (int k = 0; k < 8; ++k) {
                                if (k < tile.count) {
                                    hp->tmap[dst_ti * 8 + k] = csr_tok[beg + off + k];
                                    hp->w[dst_ti * 8 + k]    = csr_w[beg + off + k];
                                } else {
                                    hp->tmap[dst_ti * 8 + k] = -1;
                                    hp->w[dst_ti * 8 + k]    = 0.0f;
                                }
                            }
                            off += tile.count;
                        }
                        cold_slots[g].finish(stg, off < cnt);
                        if (off >= cnt) {
                            cold_cur[g]++;
                            cold_tok_off[g] = 0;
                        } else {
                            cold_tok_off[g] = off;
                            break;
                        }
                    }
                }
                if (!any_cold) break;

                if (!cjobs.empty()) {
                    // Safe: cpu_cold_exps is strictly empty whenever lstate.any_unpinned is true.
                    struct CopyCtx { const CopyJob* jobs; int n; } cctx{cjobs.data(), (int)cjobs.size()};
                    pool_.run([](int tid, int nth, void* p) {
                        auto* c = static_cast<CopyCtx*>(p);
                        const int total_slices = c->n * 4;
                        for (int s = tid; s < total_slices; s += nth) {
                            int j = s / 4, sub = s % 4;
                            size_t chunk = ((c->jobs[j].len + 3) / 4 + 63u) & ~((size_t)63u);
                            size_t off = (size_t)sub * chunk;
                            if (off < c->jobs[j].len) {
                                strata_nt_memcpy_avx2(c->jobs[j].dst + off, c->jobs[j].src + off, std::min(chunk, c->jobs[j].len - off));
                            }
                        }
                    }, &cctx, cpu_threads_);
                }

                for (int g = 0; g < n_gpus_; ++g) {
                    const int nt = wave[g].n_tiles;
                    if (nt == 0) continue;
                    auto& ctx = gpus_[g];
                    PrefillWavePinned* hp = ctx.h_pref_cold_pinned;
                    K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));

                    // Wait until cold_stream finished reading this bank in wave_idx - 2 before overwriting d_raw_stage[bank]
                    K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.dma_stream, ctx.ev_pref_cmp[bank], 0));
                    DmaGatherBatch batch{};
                    for (int ui = 0; ui < wave[g].n_uploads; ++ui) {
                        const auto& up = wave[g].uploads[ui];
                        const int read_bank = cold_slots[g].last_read_bank[up.stg];
                        if (read_bank >= 0) K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.dma_stream, ctx.ev_pref_cmp[read_bank], 0));
                        uint8_t* raw_dst = ctx.d_raw_stage + (size_t)up.stg * K31_EXP_BYTES;
                        const uint8_t* p_src = ctx.h_raw_pinned + (size_t)up.stg * K31_EXP_BYTES;
                        // The previous bank's compute event also protects replayed multi-wave experts.
                        upload_expert_staging(ctx, exp_descs[up.exp_id], raw_dst, p_src, up.stripes,
                                              cache_slot_[il][up.exp_id], pref_prefix[up.exp_id], batch, g, prefill_dma_ce_);
                    }
                    flush_dma_gather(batch, ctx.dma_stream, dma_stats());
                    int*   d_slot_ptr   = ctx.d_cold_slots   + tile_base;
                    int*   d_stripe_ptr = ctx.d_pref_stripes + tile_base;
                    int*   d_tmap_ptr   = ctx.d_cold_tok_map + tile_base * 8;
                    float* d_w_ptr      = ctx.d_cold_weights + tile_base * 8;
                    K31_CUDA_CHECK(cudaMemcpyAsync(d_slot_ptr,   hp->slots   + tile_base, (size_t)nt * sizeof(int), cudaMemcpyHostToDevice, ctx.dma_stream));
                    if (lstate.matryoshka_12s) {
                        K31_CUDA_CHECK(cudaMemcpyAsync(d_stripe_ptr, hp->stripes + tile_base, (size_t)nt * sizeof(int), cudaMemcpyHostToDevice, ctx.dma_stream));
                    }
                    K31_CUDA_CHECK(cudaMemcpyAsync(d_tmap_ptr,   hp->tmap    + tile_base * 8, (size_t)nt * 8 * sizeof(int), cudaMemcpyHostToDevice, ctx.dma_stream));
                    K31_CUDA_CHECK(cudaMemcpyAsync(d_w_ptr,      hp->w       + tile_base * 8, (size_t)nt * 8 * sizeof(float), cudaMemcpyHostToDevice, ctx.dma_stream));
                    K31_CUDA_CHECK(cudaEventRecord(ctx.ev_pref_dma[bank], ctx.dma_stream));

                    if (cold_waves[g] == 0) {
                        K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_meta_ready, 0));
                    }
                    K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_pref_dma[bank], 0));

                    // Dedicated ctx.d_gate_cold / ctx.d_hq_cold / ctx.d_hd_cold allows cold_stream IMMA to overlap hot_stream IMMA!
                    if (lstate.matryoshka_12s) {
                        strata_fused_gate_up_situ_imma_kernel<4, false, true><<<dim3(K31_INTER / 16, nt), 128, 0, ctx.cold_stream>>>(
                            ctx.d_raw_stage, K31_EXP_BYTES, d_slot_ptr, d_tmap_ptr, d_w_ptr,
                            nt, K31_INTER, K31_DIM, ctx.d_xq, ctx.d_xd,
                            8, args.situ_beta, args.situ_linear_beta, ctx.d_gate_cold, d_stripe_ptr);
                        if (use_mxfp4_down) {
                            dispatch_mxfp4_down_chunked(ctx, il, wave[g].tile_exp, nt, K31_STAGING_SLOTS / 2, K31_STAGING_SLOTS / 2,
                                                        ctx.d_gate_cold, 8, d_tmap_ptr, d_stripe_ptr, ctx.cold_stream);
                        } else {
                            strata_quantize_q8_kernel<<<nt * 8 * (K31_INTER / 256), 256, 0, ctx.cold_stream>>>(
                                ctx.d_gate_cold, nt, 8, K31_INTER, ctx.d_hq_cold, ctx.d_hd_cold, d_stripe_ptr);
                            K31_LAUNCH_DOWN(false, true, ctx, dim3(K31_DIM / 16, nt), ctx.cold_stream,
                                ctx.d_raw_stage, K31_EXP_BYTES, K31_GATE_BYTES + K31_UP_BYTES, d_slot_ptr, d_tmap_ptr, nt, K31_DIM, K31_INTER,
                                ctx.d_hq_cold, ctx.d_hd_cold, true, 8, true, ctx.d_out_hot, d_stripe_ptr, nullptr, nullptr, ctx.d_out_fix);
                        }
                    } else if (lstate.swizzled) {
                        strata_fused_gate_up_situ_imma_kernel<4, false, false><<<dim3(K31_INTER / 16, nt), 128, 0, ctx.cold_stream>>>(
                            ctx.d_raw_stage, K31_EXP_BYTES, d_slot_ptr, d_tmap_ptr, d_w_ptr,
                            nt, K31_INTER, K31_DIM, ctx.d_xq, ctx.d_xd,
                            8, args.situ_beta, args.situ_linear_beta, ctx.d_gate_cold, nullptr);
                        if (use_mxfp4_down) {
                            dispatch_mxfp4_down_chunked(ctx, il, wave[g].tile_exp, nt, K31_STAGING_SLOTS / 2, K31_STAGING_SLOTS / 2,
                                                        ctx.d_gate_cold, 8, d_tmap_ptr, nullptr, ctx.cold_stream);
                        } else {
                            strata_quantize_q8_kernel<<<nt * 8 * (K31_INTER / 256), 256, 0, ctx.cold_stream>>>(
                                ctx.d_gate_cold, nt, 8, K31_INTER, ctx.d_hq_cold, ctx.d_hd_cold);
                            K31_LAUNCH_DOWN(false, false, ctx, dim3(K31_DIM / 16, nt), ctx.cold_stream,
                                ctx.d_raw_stage, K31_EXP_BYTES, K31_GATE_BYTES + K31_UP_BYTES, d_slot_ptr, d_tmap_ptr, nt, K31_DIM, K31_INTER,
                                ctx.d_hq_cold, ctx.d_hd_cold, true, 8, true, ctx.d_out_hot, nullptr, nullptr, nullptr, ctx.d_out_fix);
                        }
                    } else {
                        strata_fused_gate_up_situ_imma_kernel<4, true, false><<<dim3(K31_INTER / 16, nt), 128, 0, ctx.cold_stream>>>(
                            ctx.d_raw_stage, K31_EXP_BYTES, d_slot_ptr, d_tmap_ptr, d_w_ptr,
                            nt, K31_INTER, K31_DIM, ctx.d_xq, ctx.d_xd,
                            8, args.situ_beta, args.situ_linear_beta, ctx.d_gate_cold, nullptr);
                        if (use_mxfp4_down) {
                            dispatch_mxfp4_down_chunked(ctx, il, wave[g].tile_exp, nt, K31_STAGING_SLOTS / 2, K31_STAGING_SLOTS / 2,
                                                        ctx.d_gate_cold, 8, d_tmap_ptr, nullptr, ctx.cold_stream);
                        } else {
                            strata_quantize_q8_kernel<<<nt * 8 * (K31_INTER / 256), 256, 0, ctx.cold_stream>>>(
                                ctx.d_gate_cold, nt, 8, K31_INTER, ctx.d_hq_cold, ctx.d_hd_cold);
                            K31_LAUNCH_DOWN(true, false, ctx, dim3(K31_DIM / 16, nt), ctx.cold_stream,
                                ctx.d_raw_stage, K31_EXP_BYTES, K31_GATE_BYTES + K31_UP_BYTES, d_slot_ptr, d_tmap_ptr, nt, K31_DIM, K31_INTER,
                                ctx.d_hq_cold, ctx.d_hd_cold, true, 8, true, ctx.d_out_hot, nullptr, nullptr, nullptr, ctx.d_out_fix);
                        }
                    }
                    K31_CUDA_CHECK(cudaEventRecord(ctx.ev_pref_cmp[bank], ctx.cold_stream));
                    for (int stg = 0; stg < K31_STAGING_SLOTS; ++stg)
                        if (wave[g].used[stg]) cold_slots[g].last_read_bank[stg] = bank;
                    cold_waves[g]++;
                }
                wave_idx++;
            }

            // Enqueue ALL 4 GPUs' D2H output transfers concurrently before joining SpinPool & GPUs!
            for (int g = 0; g < n_gpus_; ++g) {
                if (!had_hot[g] && cold_waves[g] == 0) continue;
                auto& ctx = gpus_[g];
                K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                if (cold_waves[g] > 0 && had_hot[g]) {
                    K31_CUDA_CHECK(cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_hot_done, 0));
                }
                cudaStream_t fin_st = (cold_waves[g] > 0) ? ctx.cold_stream : ctx.hot_stream;
                fetch_rank_output(ctx, B, fin_st);
                K31_CUDA_CHECK(cudaEventRecord(ctx.ev_done, fin_st));
            }
            if (!cpu_cold_exps.empty()) {
                (void)pool_.join_async();
            }
            begin_exact_output(B);
            for (int g = 0; g < n_gpus_; ++g) {
                if (!had_hot[g] && cold_waves[g] == 0) continue;
                K31_CUDA_CHECK(cudaSetDevice(gpus_[g].dev_id));
                while (true) {
                    cudaError_t q = cudaEventQuery(gpus_[g].ev_done);
                    if (q == cudaSuccess) break;
                    if (q != cudaErrorNotReady) K31_CUDA_CHECK(q);
                    _mm_pause();
                }
                add_rank_output(gpus_[g], y_sub, B);
            }
            finish_exact_output(y_sub, B);
            if (trace) trace_output(il, b0 / chunk_limit, true, y_sub, B);
            if (cuda_io) {
                if (tp_n_ranks > 1 && tp_rank_gs && tp_streams && tp_dsts) {
                    for (int r = 0; r < tp_n_ranks; ++r) {
                        K31_CUDA_CHECK(cudaSetDevice(gpus_[tp_rank_gs[r]].dev_id));
                        K31_CUDA_CHECK(cudaMemcpyAsync(tp_dsts[r] + (size_t)b0 * K31_DIM, y_sub, (size_t)B * K31_DIM * sizeof(float), cudaMemcpyHostToDevice, tp_streams[r]));
                    }
                    for (int r = 0; r < tp_n_ranks; ++r) {
                        K31_CUDA_CHECK(cudaSetDevice(gpus_[tp_rank_gs[r]].dev_id));
                        K31_CUDA_CHECK(cudaStreamSynchronize(tp_streams[r]));
                    }
                } else {
                    K31_CUDA_CHECK(cudaSetDevice(gpus_[owner_g].dev_id));
                    K31_CUDA_CHECK(cudaMemcpyAsync(dst_out + (size_t)b0 * K31_DIM, y_sub, (size_t)B * K31_DIM * sizeof(float), cudaMemcpyHostToDevice, owner_stream));
                    K31_CUDA_CHECK(cudaStreamSynchronize(owner_stream));
                }
            }
            if (n_gpus_ > 0) K31_CUDA_CHECK(cudaSetDevice(prev_dev));
        }
    }

    // ------------------------------------------------------------------------
    // WP4-S6: Lockstep Multi-Rank Tensor-Parallel CUDA Stream Custom-Op Dispatcher
    // ------------------------------------------------------------------------
    bool forward_cuda_tp(int n_ranks, const int* phys_devs, cudaStream_t const* streams, ggml_tensor* const* dsts) {
        ensure_initialized();
        if (n_ranks <= 0 || n_ranks > 8 || !phys_devs || !streams || !dsts || n_gpus_ <= 0) return false;

        int rank_gs[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        float* d_ys[8] = {nullptr};
        for (int r = 0; r < n_ranks; ++r) {
            if (!dsts[r]) return false;
            for (int g = 0; g < n_gpus_; ++g) {
                if (gpus_[g].dev_id == phys_devs[r]) { rank_gs[r] = g; break; }
            }
            if (rank_gs[r] < 0) return false;
            d_ys[r] = (float*)dsts[r]->data;
        }

        ggml_tensor* dst0      = dsts[0];
        const int    owner_g   = rank_gs[0];
        const int    phys_dev0 = phys_devs[0];
        cudaStream_t stream0   = streams[0];

        k31_ggml_map_custom3_op_params p{};
        std::memcpy(&p, dst0->op_params, sizeof(p));
        const auto* args = static_cast<const k31_strata_layer_args*>(p.userdata);
        const ggml_tensor* routed_in   = dst0->src[0];
        const ggml_tensor* logits      = dst0->src[1];
        const ggml_tensor* s2          = dst0->src[2];
        const ggml_tensor* probe_id_t  = (s2 && s2->ne[0] == 7168) ? s2 : nullptr;
        const ggml_tensor* exp_probs_b = (s2 && !probe_id_t) ? s2 : (args ? args->exp_probs_b : nullptr);

        if (!args || (args->abi_magic != K31_STRATA_ABI_MAGIC_V10 && args->abi_magic != K31_STRATA_ABI_MAGIC_V12_PROMPT) ||
            !routed_in || !logits ||
            args->il < 0 || args->il >= K31_MAX_LAYERS ||
            args->n_expert <= 0 || args->n_expert > K31_MAX_EXPS ||
            args->n_expert_used <= 0 || args->n_expert_used > 32 || args->n_expert_used > args->n_expert ||
            routed_in->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32 || dst0->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(routed_in) || !ggml_is_contiguous(logits) || !ggml_is_contiguous(dst0) ||
            (probe_id_t && (probe_id_t->type != GGML_TYPE_F32 || !ggml_is_contiguous(probe_id_t))) ||
            (exp_probs_b && (exp_probs_b->type != GGML_TYPE_F32 || !ggml_is_contiguous(exp_probs_b)))) {
            return false;
        }
        for (int r = 1; r < n_ranks; ++r) {
            if (dsts[r]->type != GGML_TYPE_F32 || !ggml_is_contiguous(dsts[r]) ||
                dsts[r]->ne[0] != dst0->ne[0] || dsts[r]->ne[1] != dst0->ne[1]) {
                return false;
            }
        }

        const int total_tok = (int)routed_in->ne[1];
        if (total_tok <= 0) return true;

        int prev_dev = 0;
        cudaGetDevice(&prev_dev);

        const float* b_in = get_or_load_layer_bias(args->il, exp_probs_b, args->n_expert);
        const float* d_x  = (const float*)routed_in->data;
        const float* d_l  = (const float*)logits->data;

        const bool multi_seq = (logits->ne[2] > 1 && (int)(logits->ne[1] * logits->ne[2]) == total_tok);
        const int  n_seq_tok = multi_seq ? (int)logits->ne[1] : total_tok;
        const int  n_seqs    = multi_seq ? (int)logits->ne[2] : 1;

        if (!mul1_active(args->il, args->n_expert) && total_tok <= K31_MAX_TOK &&
            !late_active(args->il, args->n_expert)) {
            auto t_w0 = std::chrono::steady_clock::now();
            auto& octx = gpus_[owner_g];
            K31_CUDA_CHECK(cudaSetDevice(phys_dev0));

            // Under K31_STRATA_WAIT_TRACE=1 the stream reaches this event when the dense work
            // issued before the layer has finished, so the card's own time for the input's
            // kernel and copies can be told apart from the wait for that dense work.
            if (wait_trace_) K31_CUDA_CHECK(cudaEventRecord(octx.ev_in_begin, stream0));
            strata_quantize_q8_kernel<<<total_tok * (K31_DIM / 256), 256, 0, stream0>>>(
                d_x, 1, total_tok, K31_DIM, octx.d_in_q8->xq, octx.d_in_q8->xd);
            const bool do_probe = (probe_id_t != nullptr && route_probe_fp_ != nullptr && route_probe_steps_ < 64 && !multi_seq);
            const size_t q8_active_bytes = offsetof(OwnerInQ8Blob, xq) + (size_t)total_tok * K31_DIM;
            K31_CUDA_CHECK(cudaMemcpyAsync(octx.h_in_rb_pinned->logits, d_l, (size_t)total_tok * args->n_expert * sizeof(float), cudaMemcpyDeviceToHost, stream0));
            K31_CUDA_CHECK(cudaMemcpyAsync(&octx.h_in_rb_pinned->q8, octx.d_in_q8, q8_active_bytes, cudaMemcpyDeviceToHost, stream0));
            if (do_probe) {
                K31_CUDA_CHECK(cudaMemcpyAsync(octx.h_in_rb_pinned->probe_id7168, probe_id_t->data, (size_t)total_tok * 7168 * sizeof(float), cudaMemcpyDeviceToHost, stream0));
            }
            K31_CUDA_CHECK(cudaEventRecord(octx.ev_in_ready, stream0));

            // Read only under K31_STRATA_WAIT_TRACE=1.
            k31_strata_fable::EntryWaits entry_waits;
            entry_waits.owner = owner_g;
            const auto t_issued = wait_trace_ ? std::chrono::steady_clock::now() : t_w0;
            while (true) {
                cudaError_t q = cudaEventQuery(octx.ev_in_ready);
                if (q == cudaSuccess) break;
                if (q != cudaErrorNotReady) K31_CUDA_CHECK(q);
                _mm_pause();
            }
            const auto t_w1 = wait_trace_ ? std::chrono::steady_clock::now() : t_w0;
            if (wait_trace_) {
                float in_copy_ms = 0.0f;
                K31_CUDA_CHECK(cudaEventElapsedTime(&in_copy_ms, octx.ev_in_begin, octx.ev_in_ready));
                entry_waits.in_copy_gpu_us = 1000.0 * in_copy_ms;
                entry_waits.in_spin_us = std::chrono::duration<double, std::micro>(t_w1 - t_issued).count();
            }
            for (int r = 0; r < n_ranks; ++r) {
                K31_CUDA_CHECK(cudaSetDevice(phys_devs[r]));
                for (bool first_look = true;; first_look = false) {
                    cudaError_t q = cudaEventQuery(gpus_[rank_gs[r]].ev_out_consumed);
                    if (q == cudaSuccess) break;
                    if (q != cudaErrorNotReady) K31_CUDA_CHECK(q);
                    entry_waits.out_blocked += first_look;
                    _mm_pause();
                }
            }
            const auto t_w2 = std::chrono::steady_clock::now();
            const double in_wait_us = std::chrono::duration<double, std::micro>(t_w2 - t_w0).count();
            entry_waits.in_ready_us = std::chrono::duration<double, std::micro>(t_w1 - t_w0).count();
            entry_waits.out_consumed_us = in_wait_us - entry_waits.in_ready_us;

            if (multi_seq) {
                for (int s = 0; s < n_seqs; ++s) {
                    const int off = s * n_seq_tok;
                    forward_chunk(
                        *args, nullptr,
                        octx.h_in_rb_pinned->logits + (size_t)off * args->n_expert,
                        b_in, n_seq_tok,
                        octx.h_final_out_pinned + (size_t)off * K31_DIM,
                        n_seq_tok, off, /*force_exact=*/true,
                        octx.h_in_rb_pinned->q8.xq + (size_t)off * K31_DIM,
                        octx.h_in_rb_pinned->q8.xd + (size_t)off * (K31_DIM / 256),
                        s == 0 ? in_wait_us : 0.0,
                        nullptr,
                        s == 0 && wait_trace_ ? &entry_waits : nullptr);
                }
            } else {
                forward_chunk(
                    *args, nullptr,
                    octx.h_in_rb_pinned->logits,
                    b_in, total_tok,
                    octx.h_final_out_pinned,
                    n_seq_tok, 0, /*force_exact=*/false,
                    octx.h_in_rb_pinned->q8.xq,
                    octx.h_in_rb_pinned->q8.xd,
                    in_wait_us,
                    do_probe ? octx.h_in_rb_pinned->probe_id7168 : nullptr,
                    wait_trace_ ? &entry_waits : nullptr);
            }

            const size_t out_bytes = (size_t)total_tok * K31_DIM * sizeof(float);
            for (int r = 0; r < n_ranks; ++r) {
                K31_CUDA_CHECK(cudaSetDevice(phys_devs[r]));
                K31_CUDA_CHECK(cudaMemcpyAsync(d_ys[r], octx.h_final_out_pinned, out_bytes, cudaMemcpyHostToDevice, streams[r]));
                K31_CUDA_CHECK(cudaEventRecord(gpus_[rank_gs[r]].ev_out_consumed, streams[r]));
            }
            K31_CUDA_CHECK(cudaSetDevice(prev_dev));
            return true;
        }

        forward_prefill_grouped(*args, d_x, d_l, b_in, total_tok, d_ys[0], /*cuda_io=*/true, owner_g, stream0,
                                n_ranks, rank_gs, streams, d_ys, /*force_exact=*/multi_seq);
        K31_CUDA_CHECK(cudaSetDevice(prev_dev));
        return true;
    }

    // ------------------------------------------------------------------------
    // v10 Pillar #2: Pure-GPU CUDA Stream Custom-Op Dispatcher (TP1 single-owner)
    // ------------------------------------------------------------------------
    bool forward_cuda(int phys_dev, cudaStream_t owner_stream, ggml_tensor* dst) {
        return forward_cuda_tp(1, &phys_dev, &owner_stream, &dst);
    }

private:
    std::once_flag init_flag_;
    std::mutex     layer_layout_mtx_;
#ifdef K31_STRATA_DMA_TEST
    friend void test_gather_registrations();
    friend void test_confidence_dma();
    friend void test_read_only_mmap();
    friend void test_cow_gguf(const char*, const char*);
    friend void test_straggler_trace_training_split();
    friend void test_mixed_residency();
#endif
    PinSpans pin_spans_;
    std::vector<DirectLayer> direct_sources_;
    std::unique_ptr<DirectStore> direct_cold_store_;
    size_t pin_cap_bytes_      = 0;
    size_t pinned_bytes_total_ = 0;
    size_t lowest_normal_headroom_ = SIZE_MAX;
    std::array<int, 2> pin_fail_count_{};
    size_t pinned_read_only_bytes_ = 0;
    size_t pinned_cow_bytes_ = 0;
    size_t lowest_live_headroom_ = SIZE_MAX;
    std::bitset<K31_MOE_LAYERS> deferred_slab_layers_;
    bool pin_read_only_supported_ = false;
    bool pin_read_only_failed_ = false;
    bool allow_read_only_sm_dma_ = true;
    bool   logged_ram_guard_   = false;
    bool   trimmed_pinning_cache_ = false;

    PinnedSpinPool pool_;
    int   n_gpus_             = 0;
    struct H2dTiming {
        double overhead_ns = 0;
        double bytes_per_ns = 0;
        double jitter_ns = 0;

        double queued_ns(size_t bytes, int copies) const {
            return copies * overhead_ns + bytes / bytes_per_ns;
        }
    };
    H2dTiming h2d_solo_[8];
    H2dTiming h2d_all_[8];
    H2dTiming h2d_all_wall_;
    struct HostBridgeGroup {
        std::vector<int> ranks;
        H2dTiming per_rank[8];
        H2dTiming wall;
    };
    std::vector<HostBridgeGroup> shared_bridges_;
    bool sm_dma_ = false;
    bool auto_dma_ = false;
    bool prefill_dma_ce_ = false;
    int auto_sm_max_stripes_ = 6;
    bool coalesce_seams_ = false;
    mutable std::array<bool, 8> ce_seam_rejected_{};
    mutable DmaSubmissionStats dma_stats_{};
    std::atomic<unsigned> cold_tie_cursor_{0};
    // K31_STRATA_COLD_BALANCE / K31_STRATA_COLD_CPU_OVERFLOW (k31_cold_balance_wire). Off by default.
    k31_cold_balance_wire::Knobs cold_balance_{};
    std::atomic<uint64_t> cold_balance_layers_{0}, cold_balance_moved_{0}, cold_balance_cpu_{0},
                          cold_balance_respilled_{0}, cold_balance_refused_{0};
    // K31_STRATA_ADAPTIVE_CACHE / _PREFETCH / _POLICY (k31_adaptive_cache_wire). Null when off.
    std::unique_ptr<k31_adaptive_cache_wire::Wire> adaptive_;
    k31_adaptive_cache_wire::Arena adaptive_arena_{};

    // ---- Reproducible placement (all off unless the named variable is set) ----
    // K31_STRATA_PIN_PLACEMENT=1: the CPU share stops following measured times.
    bool pin_placement_ = false;
    // K31_STRATA_EXACT_SUM=1: expert rows are summed in fixed point (k31_exact_sum.h).
    std::vector<long long> exact_total_;      // empty when the switch is off
    uint64_t exact_sum_clamped_ = 0;
    uint64_t exact_sum_reported_ = 0;
    bool cpu_experts_noted_ = false;
    // K31_STRATA_GPU_EXPERTS_ONLY=1: the CPU teams take no expert in decode or in prefill.
    bool gpu_experts_only_ = false;
    // K31_STRATA_TRACE_OUTPUT_DIGEST=1: the demand trace gains one `O` line per layer block.
    bool trace_output_digest_ = false;
    // Which expert was seeded into which slot, per layer, for comparing two starts.
    uint64_t seed_digest_[K31_MAX_LAYERS] = {};
    bool seed_digest_logged_ = false;

    static uint64_t seed_hash(int il, int expert, int rank, int slot, int stripes) {
        uint64_t x = (uint64_t(il) << 48) ^ (uint64_t(expert) << 32) ^ (uint64_t(rank) << 24) ^
                     (uint64_t(slot) << 4) ^ uint64_t(stripes);
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
        return x ^ (x >> 33);
    }

    // Logs one line once every layer has been seeded. The sum does not depend on seeding order.
    struct SeedDigestReport {
        K31StrataRuntime* self;
        ~SeedDigestReport() {
            if (!self->pin_placement_ || self->seed_digest_logged_) return;
            uint64_t total = 0;
            for (int il = 1; il <= K31_MOE_LAYERS; ++il) {
                if (!self->layer_seeded_[il]) return;
                total += self->seed_digest_[il];
            }
            self->seed_digest_logged_ = true;
            fprintf(stderr, "[K31-Strata PIN] seed digest %016llx (%d layers)\n", (unsigned long long)total, K31_MOE_LAYERS);
        }
    };

    static size_t exact_cells(int rows) { return k31_exact_sum::kHeaderCells + (size_t)rows * K31_DIM; }

    // The CPU teams sum in float with their own order, so an expert they take is outside the
    // fixed-point sum. Say so once instead of letting an exact-sum run look placement independent.
    // With the GPU-only switch the one way left is decode running out of staging slots on every rank.
    void note_cpu_experts(int il, size_t count) {
        if (count == 0 || cpu_experts_noted_) return;
        if (gpu_experts_only_) {
            fprintf(stderr, "[K31-Strata PIN] layer %d: %zu experts went to the CPU teams because no rank had a staging "
                            "slot left; this run is NOT GPU only\n", il, count);
        } else if (!exact_total_.empty()) {
            fprintf(stderr, "[K31-Strata EXACT-SUM] layer %d ran %zu experts on the CPU teams; the result is independent "
                            "of placement only with K31_STRATA_GPU_EXPERTS_ONLY=1\n", il, count);
        } else {
            return;
        }
        cpu_experts_noted_ = true;
    }

    // Zero one rank's accumulator: the float rows, or the fixed-point cells with their header.
    void clear_rank_output(const GpuWorkerCtx& ctx, int rows, cudaStream_t stream) const {
        if (ctx.d_out_fix) {
            K31_CUDA_CHECK(cudaMemsetAsync(ctx.d_out_fix, 0, exact_cells(rows) * sizeof(unsigned long long), stream));
        } else {
            K31_CUDA_CHECK(cudaMemsetAsync(ctx.d_out_hot, 0, (size_t)rows * K31_DIM * sizeof(float), stream));
        }
    }

    void fetch_rank_output(const GpuWorkerCtx& ctx, int rows, cudaStream_t stream) const {
        if (ctx.d_out_fix) {
            K31_CUDA_CHECK(cudaMemcpyAsync(ctx.h_out_fix, ctx.d_out_fix, exact_cells(rows) * sizeof(long long),
                                           cudaMemcpyDeviceToHost, stream));
        } else {
            K31_CUDA_CHECK(cudaMemcpyAsync(ctx.h_out_pinned, ctx.d_out_hot, (size_t)rows * K31_DIM * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
        }
    }

    void begin_exact_output(int rows) {
        if (!exact_total_.empty()) std::fill_n(exact_total_.data(), (size_t)rows * K31_DIM, 0LL);
    }

    void add_rank_output(const GpuWorkerCtx& ctx, float* dst, int rows) {
        if (!ctx.h_out_fix) {
            strata_vec_acc_avx2(dst, ctx.h_out_pinned, rows * K31_DIM);
            return;
        }
        exact_sum_clamped_ += (uint64_t)ctx.h_out_fix[0];
        k31_exact_sum::add_cells(exact_total_.data(), ctx.h_out_fix + k31_exact_sum::kHeaderCells, (size_t)rows * K31_DIM);
    }

    // `dst` holds the CPU teams' float sum (or zeros). Fold it in and round once.
    void finish_exact_output(float* dst, int rows) {
        if (exact_total_.empty()) return;
        const size_t n = (size_t)rows * K31_DIM;
        exact_sum_clamped_ += k31_exact_sum::add_floats(exact_total_.data(), dst, n);
        k31_exact_sum::finish(dst, exact_total_.data(), n);
        if (exact_sum_clamped_ != 0 && exact_sum_clamped_ >= 2 * exact_sum_reported_) {
            exact_sum_reported_ = exact_sum_clamped_;
            fprintf(stderr, "[K31-Strata EXACT-SUM] %llu expert terms so far were not finite or lay outside +-2^22; "
                            "those sums are clamped, not exact\n", (unsigned long long)exact_sum_clamped_);
        }
    }
    int   max_cpu_threads_    = 56;
    int   cpu_threads_        = 28;
    int   max_prefill_tok_    = 4096;
    float cpu_share_          = 0.38f;
    float dyn_cpu_share_      = 0.35f;
    bool  auto_share_         = true;
    float route_prior_        = 0.0f;
    float prefill_prior_      = 0.0f;
    int decode_top_k_        = 16;
    int max_cold_experts_    = 0;
    int max_cold_per_tok_    = 16;
    bool hot_partial_        = false;
    int   tail_skip_min_k_    = 16;
    float tail_skip_max_frac_ = 0.0f;
    bool  draft_only_approx_  = false;
    int   pure_gpu_max_m_     = 4;
    bool  nta_prefetch_       = false;
    bool  swizzle_host_        = true;
    bool  matryoshka_12s_env_  = false;
    bool  matry_draft_only_    = false;
    bool  prefill_matry_       = false;
    bool  freeze_prefill_      = false;
    bool  force_exact_decode_  = false;
    int   matry_deep_min_il_   = 74; // Real-weight 6-layer pilot: L>=72 has flat saliency, keep conservative
    int   matry_sched_[16]      = { 12, 12, 6, 6, 6, 6, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3 };
    int   matry_deep_sched_[16] = { 12, 12, 12, 12, 12, 12, 12, 12, 6, 6, 6, 6, 6, 6, 6, 6 };
    bool  prefill_updates_crf_ = false;
    float promote_min_crf_     = 6.0f; // WP4-S4: hysteresis floor stops transient cold experts thrashing VRAM cache
    float promote_margin_      = 2.0f; // WP4-S4: require >= +2.0 CRF advantage over victim before eviction
    bool  loop_exact_alarm_    = false;
    bool  draft_conf_enabled_  = false;
    bool  draft_conf_stripe_scale_ = false;
    int   draft_conf_wave_order_ = 0;
    float draft_conf_promo_min_ = 0.0f;
    bool  seed_byte_efficiency_ = false;
    bool  mixed_arena_ = false;
    bool  suffix_fetch_ = false;
    bool  match_request_width_ = false;
    bool  hetero_interleave_ = false;
    bool  straggler_pack_ = false;
    bool  fixed_arena_bytes_ = false;
    std::string straggler_trace_path_;
    FILE* demand_trace_ = nullptr;
    std::string demand_prompt_path_;
    std::string demand_prompt_ = "unspecified";
    uint64_t demand_trace_block_ = 0;
    int demand_trace_chunks_ = 0;
    int demand_verify_blocks_ = 0;
    int demand_prefill_blocks_ = 0;
    int demand_verify_limit_ = 0;
    int demand_prefill_limit_ = 0;
    bool demand_trace_active_ = false;
    int   tier_b_stripes_ = 6;
    int   cold_dma_gpu_mask_   = 0xFF;
    bool  save_profile_        = true;
    std::string profile_path_     = "/workspace/k31_routing_profile.bin";
    std::string route_probe_path_;
    FILE*       route_probe_fp_    = nullptr;
    int         route_probe_steps_ = 0;

    bool has_fast_pdep_ = true;
    bool pin_supported_ = true;
    bool layer_seeded_[K31_MAX_LAYERS]       = {false};
    int64_t layer_clock_[K31_MAX_LAYERS]     = {0};
    int64_t prefill_tok_acc_[K31_MAX_LAYERS] = {0};

    LayerLayoutState layer_layout_[K31_MAX_LAYERS];
    ExpertHostDesc   layer_exp_desc_[K31_MAX_LAYERS][K31_MAX_EXPS];
    uint8_t*         swizzle_scratch_     = nullptr;
    int              swizzled_layers_cnt_ = 0;
    double           swizzled_total_ms_   = 0.0;

    alignas(64) float     bias_host_cache_[K31_MAX_LAYERS][K31_MAX_EXPS];
    const void*           bias_cached_ptr_[K31_MAX_LAYERS]    = {nullptr};
    ggml_backend_buffer_t bias_cached_buf_[K31_MAX_LAYERS]    = {nullptr};
    const ggml_tensor*    bias_cached_tensor_[K31_MAX_LAYERS] = {nullptr};
    int                   bias_cached_len_[K31_MAX_LAYERS]    = {0};

    bool    pref_cuda_alloc_    = false;
    int8_t* pref_xq_pinned_     = nullptr;
    float*  pref_xd_pinned_     = nullptr;
    float*  pref_logits_pinned_ = nullptr;
    float*  pref_out_pinned_    = nullptr;

    std::vector<GpuWorkerCtx>    gpus_;
    std::vector<CcdTeamScratch*> teams_;
    int16_t  cache_gpu_[K31_MAX_LAYERS][K31_MAX_EXPS];
    int16_t  cache_slot_[K31_MAX_LAYERS][K31_MAX_EXPS];
    uint8_t  resident_stripes_[K31_MAX_LAYERS][K31_MAX_EXPS]{};
    float    crf_[K31_MAX_LAYERS][K31_MAX_EXPS];
    uint32_t raw_decode_counts_[K31_MAX_LAYERS][K31_MAX_EXPS];
    int64_t  last_use_[K31_MAX_LAYERS][K31_MAX_EXPS];

    // Live microsecond & traffic profiler accumulators
    uint64_t prof_calls_ = 0;
    bool prof_enabled_ = false;
    double prof_h2d_ms_[8] = {};
    uint64_t prof_h2d_bytes_[8] = {};
    double prof_removed_mass_ = 0.0;
    uint64_t prof_cap_overrides_ = 0;
    uint64_t prof_route_tokens_ = 0;
    uint64_t prof_window_calls_ = 0;
    double   prof_inw_ = 0, prof_route_ = 0, prof_copy_ = 0, prof_enq_ = 0, prof_cpu_ = 0, prof_sync_ = 0, prof_tot_ = 0;
    uint64_t prof_u_ = 0, prof_hits_ = 0, prof_misses_ = 0, prof_nat_u_ = 0, prof_nat_hits_ = 0;
    uint64_t pin_steered_hits_ = 0, pin_steered_routes_ = 0;
    uint64_t pin_natural_hits_ = 0, pin_natural_routes_ = 0;
    bool pin_decode_telemetry_ = false;
    bool fable_k1_ = false;
    bool fable_stage_trace_ = false;
    bool wait_trace_ = false;
    bool card_floor_v2_ = false;
    std::unique_ptr<k31_stitch::Late> late_;
    std::unique_ptr<k31_stitch::Delta> mqr_;
    // Non-direct GGUF mappings may be read-only. Own only touched experts.
    std::vector<std::unique_ptr<uint8_t[]>> mqr_copies_;

    bool late_active(int il,int experts) const {
        return late_ && late_->active(il,experts);
    }

    template<bool Exact>
    void dispatch_late(int il,int rows,int terms,const float* input,int count,const int* ids,
                       const float weights[][K31_MAX_TOK],float* output) {
        using namespace k31_la;
        if (!input || !output || rows<1 || rows>K31_MAX_TOK || terms<1 ||
            (Exact && terms>k31_exact_sum::kMaxTermsWithoutOverflow)) std::abort();
        const int cpu = n_gpus_ == 0 ? count : gpu_experts_only_ || cpu_threads_ < 4 ? 0 :
            std::clamp(int(std::lround(std::max(0,count-pure_gpu_max_m_)*
                (auto_share_ ? dyn_cpu_share_ : cpu_share_))),0,count);
        last_cpu_misses_.store(cpu, std::memory_order_relaxed);
        last_gpu_misses_.store(count-cpu, std::memory_order_relaxed);
        const int ranks=std::min(n_gpus_,count-cpu);
        const size_t cells=size_t(rows)*H, n=bytes(late_->profile);
        std::vector<Cell<Exact>> sum(cells+Exact);
        for (size_t j=0;j<cells;++j) if (!std::isfinite(input[j])) std::abort();
        int prev=0;
        if (ranks) K31_CUDA_CHECK(cudaGetDevice(&prev));
        for (int g=0;g<ranks;++g) {
            auto& ctx=gpus_[g];
            K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
            if (bool(ctx.d_out_fix)!=Exact) std::abort();
            clear_rank_output(ctx,rows,ctx.hot_stream);
            K31_CUDA_CHECK(cudaMemcpyAsync(late_->stage[g]+n,input,cells*sizeof(float),
                                           cudaMemcpyHostToDevice,ctx.hot_stream));
        }
        // Each rank reuses one record and one scratch in FIFO stream order.
        // Enqueue device work before handling the private CPU contribution.
        for (int u=cpu;u<count;++u) {
            int g=(u-cpu)%ranks;
            auto& ctx=gpus_[g];
            auto stream=ctx.hot_stream;
            K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
            auto rec=late_->bank.record(il,ids[u]);
            if (!rec) std::abort();
            for (int t=0;t<rows;++t) if (!std::isfinite(weights[u][t])) std::abort();
            auto base=late_->stage[g];
            auto dx=reinterpret_cast<float*>(base+n);
            auto dw=dx+K31_MAX_TOK*H;
            auto work=reinterpret_cast<Scratch*>(dw+K31_MAX_TOK);
            Cell<Exact>* out;
            if constexpr (Exact) out=ctx.d_out_fix;
            else out=ctx.d_out_hot;
            K31_CUDA_CHECK(cudaMemcpyAsync(base,rec,n,cudaMemcpyHostToDevice,stream));
            K31_CUDA_CHECK(cudaMemcpyAsync(dw,weights[u],rows*sizeof(float),cudaMemcpyHostToDevice,stream));
            Batch<Exact> batch{base,n,dx,dw,out,rows,terms};
            switch (late_->profile) {
                case q2_q2_q3: K31_CUDA_CHECK(k31_stitch::launch<q2_q2_q3>(batch,work,stream)); break;
                case q2_q2_mxfp4: K31_CUDA_CHECK(k31_stitch::launch<q2_q2_mxfp4>(batch,work,stream)); break;
                case q3_q3_q3: K31_CUDA_CHECK(k31_stitch::launch<q3_q3_q3>(batch,work,stream)); break;
                default: std::abort();
            }
        }
        if (cpu) {
            auto scratch=std::make_unique<Scratch>();
            for (int u=0;u<cpu;++u) {
                Batch<Exact> batch{late_->bank.record(il,ids[u]),n,input,weights[u],sum.data(),rows,terms};
                if (!k31_la::forward<false>(late_->profile,batch,scratch.get())) std::abort();
            }
        }
        for (int g=0;g<ranks;++g) {
            auto& ctx=gpus_[g];
            K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
            fetch_rank_output(ctx,rows,ctx.hot_stream);
            K31_CUDA_CHECK(cudaStreamSynchronize(ctx.hot_stream));
            for (size_t i=0;i<sum.size();++i) {
                if constexpr (Exact) sum[i]+=static_cast<unsigned long long>(ctx.h_out_fix[i]);
                else sum[i]+=ctx.h_out_pinned[i];
            }
        }
        if (ranks) K31_CUDA_CHECK(cudaSetDevice(prev));
        if constexpr (Exact) {
            if (sum[0]) std::abort();
            for (size_t i=0;i<cells;++i) {
                long long signed_cell;
                std::memcpy(&signed_cell,&sum[i+1],sizeof signed_cell);
                output[i]=k31_exact_sum::to_float(signed_cell);
            }
        } else std::copy_n(sum.data(),cells,output);
        for (size_t i=0;i<cells;++i) if (!std::isfinite(output[i])) std::abort();
    }

    struct Compact {
        k31_mul1_sidecar::Sidecar bank;
        k31_mul1::Config config;
        bool exact = false;
        uint8_t* stage[8]{};
        static constexpr size_t bytes = k31_mul1::layout({2,2,3}).bytes +
            4*(7*(K31_DIM+1)+k31_mul1::scratch_words(7));
    };
    std::unique_ptr<Compact> mul1_;

    bool mul1_active(int il, int experts) const {
        if (!mul1_) return false;
        if (il < 1 || il > K31_MOE_LAYERS || unsigned(experts) != mul1_->bank.header().n_experts)
            std::abort();
        return unsigned(il) <= mul1_->config.end;
    }

    template<bool Exact>
    void dispatch_mul1(int il, int rows, const float* input, int count, const int* ids,
                       const float weights[][K31_MAX_TOK], float* output) {
        using namespace k31_mul1;
        constexpr Rates rates{2,2,3};
        const int cpu = n_gpus_ == 0 ? count : gpu_experts_only_ || cpu_threads_ < 4 ? 0 :
            std::clamp(int(std::lround(std::max(0,count-pure_gpu_max_m_)*
                (auto_share_ ? dyn_cpu_share_ : cpu_share_))),0,count);
        last_cpu_misses_.store(cpu, std::memory_order_relaxed);
        last_gpu_misses_.store(count-cpu, std::memory_order_relaxed);
        int prev = 0;
        if (n_gpus_) K31_CUDA_CHECK(cudaGetDevice(&prev));
        // Even widths are two independent sums (odd prefix and one row).
        // Each has its own fixed-point header. Never alias a preceding output row.
        for (int first=0; first<rows;) {
            const int w = (rows-first-1) | 1;
            const size_t cells = size_t(w)*H;
            auto x = input + size_t(first)*H;
            auto y = output + size_t(first)*H;
            std::vector<Cell<Exact>> sum(cells+Exact);
            const int ranks = std::min(n_gpus_,count-cpu);
            for (int g=0; g<ranks; ++g) {
                auto& ctx = gpus_[g];
                K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                clear_rank_output(ctx,w,ctx.hot_stream);
                auto dx = mul1_->stage[g]+layout(rates).bytes;
                K31_CUDA_CHECK(cudaMemcpyAsync(dx,x,cells*sizeof(float),cudaMemcpyHostToDevice,ctx.hot_stream));
            }
            for (int u=0; u<count; ++u) {
                Span rec = mul1_->bank.record(il,ids[u]);
                if (!rec.p) std::abort();
                auto router = weights[u]+first;
                if (u < cpu) {
                    Batch<Exact> b{mul1_->config,unsigned(il),rec,x,router,sum.data(),cells,size_t(w),sum.size()};
                    if (!k31_mul1_cpu::forward(b,w,rates)) std::abort();
                    continue;
                }
                const int g = (u-cpu)%ranks;
                auto& ctx = gpus_[g];
                auto stream = ctx.hot_stream;
                K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                auto base = mul1_->stage[g];
                auto dx = reinterpret_cast<float*>(base+rec.bytes);
                auto dw = dx+7*H;
                auto work = reinterpret_cast<Word*>(dw+7);
                auto out = reinterpret_cast<Cell<Exact>*>(Exact ? static_cast<void*>(ctx.d_out_fix)
                                                                : static_cast<void*>(ctx.d_out_hot));
                K31_CUDA_CHECK(cudaMemcpyAsync(base,rec.p,rec.bytes,cudaMemcpyHostToDevice,stream));
                K31_CUDA_CHECK(cudaMemcpyAsync(dw,router,w*sizeof(float),cudaMemcpyHostToDevice,stream));
                Batch<Exact> b{mul1_->config,unsigned(il),{base,rec.bytes},dx,dw,out,cells,size_t(w),sum.size()};
                const auto words = scratch_words(w);
                cudaError_t err = w==1 ? launch<1,2,2,3,Exact>(b,work,words,stream) :
                                  w==3 ? launch<3,2,2,3,Exact>(b,work,words,stream) :
                                  w==5 ? launch<5,2,2,3,Exact>(b,work,words,stream) :
                                         launch<7,2,2,3,Exact>(b,work,words,stream);
                K31_CUDA_CHECK(err);
                K31_CUDA_CHECK(k31_mul1::finish(work,words,stream));
            }
            for (int g=0; g<ranks; ++g) {
                auto& ctx = gpus_[g];
                K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                fetch_rank_output(ctx,w,ctx.hot_stream);
                K31_CUDA_CHECK(cudaStreamSynchronize(ctx.hot_stream));
                if constexpr (Exact) k31_exact_sum::add_cells(sum.data(),ctx.h_out_fix,sum.size());
                else for (size_t i=0;i<cells;++i) sum[i]+=ctx.h_out_pinned[i];
            }
            if constexpr (Exact) {
                if (sum[0]) std::abort();
                k31_exact_sum::finish(y,sum.data()+1,cells);
            } else std::copy_n(sum.data(),cells,y);
            for (size_t j=0;j<cells;++j) if (!std::isfinite(y[j])) std::abort();
            first+=w;
        }
        if (n_gpus_) K31_CUDA_CHECK(cudaSetDevice(prev));
    }

    bool mixed_down_enabled_ = false;
    k31_mxfp4_down::LayerDownFormatTable down_format_table_ = k31_mxfp4_down::LayerDownFormatTable::make_all_iq2();
    k31_mxfp4_sidecar::Mxfp4DownSidecar  mxfp4_sidecar_;

    bool mxfp4_down_active_for_layer(int il) const noexcept {
        return mixed_down_enabled_ &&
               down_format_table_.format_for_layer(il) == k31_mxfp4_down::DownFormat::kMxfp4;
    }

    void dispatch_mxfp4_down_chunked(const GpuWorkerCtx& ctx,
                                     int il,
                                     const int* host_exp_ids,
                                     int count,
                                     int slot_base,
                                     int slot_cap,
                                     const float* d_act,
                                     int n_tok,
                                     const int* d_tok_map,
                                     const int* d_exp_stripes,
                                     cudaStream_t stream) const {
        for (int base = 0; base < count; base += slot_cap) {
            const int chunk = std::min(slot_cap, count - base);
            for (int i = 0; i < chunk; ++i) {
                const int exp_id = host_exp_ids[base + i];
                const uint8_t* src = mxfp4_sidecar_.expert_ptr(il, exp_id);
                if (!src) {
                    fprintf(stderr, "[K31-Strata FATAL] MXFP4 Down sidecar lookup failed for layer=%d expert=%d\n",
                            il, exp_id);
                    std::abort();
                }
                uint8_t* dst = ctx.d_mxfp4_down_stage +
                               static_cast<size_t>(slot_base + i) * k31_mxfp4_down::kDownMxfp4Bytes;
                K31_CUDA_CHECK(cudaMemcpyAsync(dst, src, k31_mxfp4_down::kDownMxfp4Bytes,
                                               cudaMemcpyHostToDevice, stream));
            }
            const float* d_act_chunk = d_act + static_cast<size_t>(base) * static_cast<size_t>(n_tok) * K31_INTER;
            const int* d_tmap_chunk = d_tok_map ? (d_tok_map + static_cast<size_t>(base) * 8u) : nullptr;
            const int* d_stripes_chunk = d_exp_stripes ? (d_exp_stripes + base) : nullptr;
            launch_mxfp4_down_dispatch(ctx.d_mxfp4_down_stage,
                                       ctx.d_mxfp4_identity_slots + slot_base,
                                       d_tmap_chunk,
                                       ctx.d_mxfp4_tok7_map,
                                       chunk,
                                       d_act_chunk,
                                       n_tok,
                                       ctx.d_out_hot,
                                       d_stripes_chunk,
                                       ctx.d_out_fix,
                                       stream);
        }
    }

    void free_mxfp4_down_resources() noexcept {
        for (auto& ctx : gpus_) {
            if (!ctx.d_mxfp4_down_stage && !ctx.d_mxfp4_identity_slots && !ctx.d_mxfp4_tok7_map) continue;
            (void)cudaSetDevice(ctx.dev_id);
            if (ctx.d_mxfp4_down_stage) {
                (void)cudaFree(ctx.d_mxfp4_down_stage);
                ctx.d_mxfp4_down_stage = nullptr;
            }
            if (ctx.d_mxfp4_identity_slots) {
                (void)cudaFree(ctx.d_mxfp4_identity_slots);
                ctx.d_mxfp4_identity_slots = nullptr;
            }
            if (ctx.d_mxfp4_tok7_map) {
                (void)cudaFree(ctx.d_mxfp4_tok7_map);
                ctx.d_mxfp4_tok7_map = nullptr;
            }
        }
        (void)cudaGetLastError();
        mxfp4_sidecar_.close();
        mixed_down_enabled_ = false;
    }

public:
    ~K31StrataRuntime() {
        if (adaptive_) {
            char line[640];
            adaptive_->summary(line, sizeof(line));
            fprintf(stderr, "[K31-Strata ADAPTIVE] %s\n", line);
        }
        if (cold_balance_.mode != k31_cold_balance_wire::Mode::Off)
            fprintf(stderr, "[K31-Strata COLD-BALANCE] layers=%llu moved=%llu cpu_overflow=%llu respilled=%llu refused=%llu\n",
                    (unsigned long long)cold_balance_layers_.load(), (unsigned long long)cold_balance_moved_.load(),
                    (unsigned long long)cold_balance_cpu_.load(), (unsigned long long)cold_balance_respilled_.load(),
                    (unsigned long long)cold_balance_refused_.load());
        for (const auto& ctx : gpus_) {
            const auto& v = ctx.hot_v2;
            if (ctx.hot_v4)
                fprintf(stderr,"[K31 hot v4] rank=%d v4_hits=%llu v4_fallbacks=%llu v4_error_mask=0x%x\n",
                        ctx.dev_id,(unsigned long long)v.v2_hits,(unsigned long long)v.v2_fallbacks,v.v2_error_mask);
            else if (ctx.hot_v3)
                fprintf(stderr,"[K31 hot v3] rank=%d v3_hits=%llu v3_fallbacks=%llu v3_error_mask=0x%x\n",
                        ctx.dev_id,(unsigned long long)v.v2_hits,(unsigned long long)v.v2_fallbacks,v.v2_error_mask);
            else if (v.v2_hits || v.v2_fallbacks)
                fprintf(stderr,"[K31 hot v2] rank=%d v2_hits=%llu v2_fallbacks=%llu v2_error_mask=0x%x\n",
                        ctx.dev_id,(unsigned long long)v.v2_hits,(unsigned long long)v.v2_fallbacks,v.v2_error_mask);
        }
        if (late_) for (auto& ctx : gpus_) {
            if (auto stage=late_->stage[ctx.dev_id]) {
                (void)cudaSetDevice(ctx.dev_id);
                (void)cudaFree(stage);
            }
        }
        if (mul1_) for (auto& ctx : gpus_) {
            if (auto stage = mul1_->stage[ctx.dev_id]) {
                (void)cudaSetDevice(ctx.dev_id);
                (void)cudaFree(stage);
            }
        }
        free_mxfp4_down_resources();
    }

private:
    std::string fable_phase_file_;
    std::string_view fable_phase_name_;
    uint64_t pin_decode_calls_ = 0, pin_decode_direct_ = 0, pin_decode_bounce_ = 0, pin_decode_seed_ = 0;
    uint64_t pin_decode_requests_ = 0, pin_decode_bounce_requests_ = 0;
    double pin_decode_copy_us_ = 0.0;
    uint64_t prof_zc_b_ = 0, prof_stg_b_ = 0, prof_cpu_b_ = 0, prof_seed_bounce_b_ = 0;
    std::atomic<int> last_cpu_misses_{0};
    std::atomic<int> last_gpu_misses_{0};

public:
#ifdef K31_STRATA_DMA_TEST
    struct TestColdDma {
        int rank, wave, expert, promotion, stripes, stage, prefix_stripes;
    };
    std::vector<TestColdDma> test_cold_dma_;
#endif
    void reload_knobs_for_test() { ensure_initialized(); reload_live_knobs(); }
    int  last_cpu_misses() const { return last_cpu_misses_.load(std::memory_order_relaxed); }
    int  last_gpu_misses() const { return last_gpu_misses_.load(std::memory_order_relaxed); }

private:

    struct H2dScore {
        double finish_ns;
        double jitter_ns;
    };

    H2dScore cold_copy_finish(int gpu, size_t candidate, const size_t* bytes, const int* copies, bool all_busy) const {
        H2dScore score{};
        auto include = [&](const H2dTiming& timing, size_t queued_bytes, int queued_copies) {
            score.finish_ns = std::max(score.finish_ns, timing.queued_ns(queued_bytes, queued_copies));
            score.jitter_ns = std::max(score.jitter_ns, timing.jitter_ns);
        };
        if (all_busy) {
            size_t total_bytes = 0;
            int longest_queue = 0;
            for (int g = 0; g < n_gpus_; ++g) {
                const size_t queued_bytes = bytes[g] + (g == gpu ? candidate : 0);
                const int queued_copies = copies[g] + (g == gpu);
                include(h2d_all_[g], queued_bytes, queued_copies);
                total_bytes += queued_bytes;
                longest_queue = std::max(longest_queue, queued_copies);
            }
            include(h2d_all_wall_, total_bytes, longest_queue);
        } else {
            for (int g = 0; g < n_gpus_; ++g) {
                const size_t queued_bytes = bytes[g] + (g == gpu ? candidate : 0);
                if (queued_bytes > 0) include(h2d_solo_[g], queued_bytes, copies[g] + (g == gpu));
            }
        }
        for (const auto& bridge : shared_bridges_) {
            size_t shared_bytes = 0;
            int longest_queue = 0;
            int active = 0;
            for (int g : bridge.ranks) {
                const size_t queued_bytes = bytes[g] + (g == gpu ? candidate : 0);
                if (!queued_bytes) continue;
                shared_bytes += queued_bytes;
                longest_queue = std::max(longest_queue, copies[g] + (g == gpu));
                ++active;
            }
            if (active < 2) continue;
            for (int g : bridge.ranks) {
                const size_t queued_bytes = bytes[g] + (g == gpu ? candidate : 0);
                if (queued_bytes) include(bridge.per_rank[g], queued_bytes, copies[g] + (g == gpu));
            }
            include(bridge.wall, shared_bytes, longest_queue);
        }
        if (!(cold_dma_gpu_mask_ & (1 << gpu))) {
            score.finish_ns += h2d_solo_[gpu].queued_ns(K31_EXP_BYTES, 1);
        }
        return score;
    }

    static constexpr int h2d_widths_[] = {1, 4, 12};
    static constexpr int h2d_samples_ = 9;
    using H2dSamples = double[3][h2d_samples_];

    static H2dTiming fit_h2d_timing(H2dSamples& samples, int n_ranks, double (&rates)[3]) {
        double bytes[3], medians[3];
        double mean_bytes = 0, mean_ns = 0, jitter_ns = 0;
        for (int w = 0; w < 3; ++w) {
            auto& values = samples[w];
            std::sort(values, values + h2d_samples_);
            bytes[w] = h2d_widths_[w] * K31_STRIPE_BYTES * n_ranks;
            medians[w] = values[h2d_samples_ / 2];
            GGML_ASSERT(std::isfinite(medians[w]) && medians[w] > 0);
            rates[w] = bytes[w] / medians[w];
            mean_bytes += bytes[w] / 3;
            mean_ns += medians[w] / 3;
            for (double& value : values) value = std::abs(value - medians[w]);
            std::sort(values, values + h2d_samples_);
            jitter_ns = std::max(jitter_ns, values[h2d_samples_ / 2]);
        }
        double variance = 0, covariance = 0;
        for (int w = 0; w < 3; ++w) {
            const double centered_bytes = bytes[w] - mean_bytes;
            variance += centered_bytes * centered_bytes;
            covariance += centered_bytes * (medians[w] - mean_ns);
        }
        const double ns_per_byte = covariance / variance;
        const double overhead_ns = mean_ns - ns_per_byte * mean_bytes;
        if (ns_per_byte > 0 && overhead_ns >= 0) return {overhead_ns, 1 / ns_per_byte, jitter_ns};
        return {0, rates[2], jitter_ns};
    }

    struct H2dBuffers {
        uint8_t* host = nullptr;
        uint8_t* device = nullptr;
    };

    static void report_h2d_memory(const char* label, int rank, const void* ptr) {
        const auto address = reinterpret_cast<uintptr_t>(ptr);
        uintptr_t base = 0;
        for (const auto& m : host_mappings()) {
            if (address >= m.begin && address < m.end) {
                base = m.begin;
                break;
            }
        }
        std::ifstream maps("/proc/self/numa_maps");
        std::string line;
        while (std::getline(maps, line)) {
            unsigned long long start;
            if (std::sscanf(line.c_str(), "%llx", &start) == 1 && start == base) {
                fprintf(stderr, "[K31-Strata v12] H2D %s CUDA%d CPU %d NUMA mapping: %s\n",
                        label, rank, sched_getcpu(), line.c_str());
                return;
            }
        }
        fprintf(stderr, "[K31-Strata v12] H2D %s CUDA%d CPU %d NUMA mapping unavailable\n",
                label, rank, sched_getcpu());
    }

    void calibrate_h2d_group(const char* mode, const int* ranks, int n_ranks, const char (&bdfs)[8][32],
                             H2dTiming* per_rank, H2dTiming* aggregate,
                             const H2dBuffers* fresh = nullptr) {
        constexpr int copies = 8; // Same workload as the standalone Round 37 PCIe harness.
        H2dSamples rank_ns[8] = {}, wall_ns = {};
        for (int w = 0; w < 3; ++w) {
            const size_t bytes = h2d_widths_[w] * K31_STRIPE_BYTES;
            for (int sample = -2; sample < h2d_samples_; ++sample) {
                const int first = (sample + 2 + w) % n_ranks;
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < n_ranks; ++i) {
                    const int g = ranks[(first + i) % n_ranks];
                    const auto& ctx = gpus_[g];
                    const auto buffers = fresh ? fresh[g] : H2dBuffers{ctx.h_raw_pinned, ctx.d_raw_stage};
                    K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                    K31_CUDA_CHECK(cudaEventRecord(ctx.ev_h2d_begin, ctx.dma_stream));
                    for (int copy = 0; copy < copies; ++copy) {
                        K31_CUDA_CHECK(cudaMemcpyAsync(buffers.device, buffers.host, bytes,
                                                      cudaMemcpyHostToDevice, ctx.dma_stream));
                    }
                    K31_CUDA_CHECK(cudaEventRecord(ctx.ev_h2d_end, ctx.dma_stream));
                }
                for (int i = 0; i < n_ranks; ++i) {
                    K31_CUDA_CHECK(cudaEventSynchronize(gpus_[ranks[i]].ev_h2d_end));
                }
                const auto end = std::chrono::steady_clock::now();
                if (sample < 0) continue; // Warm-up for each width and group.
                wall_ns[w][sample] = std::chrono::duration<double, std::nano>(end - start).count() / copies;
                for (int i = 0; i < n_ranks; ++i) {
                    auto& ctx = gpus_[ranks[i]];
                    K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
                    float elapsed_ms = 0;
                    K31_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ctx.ev_h2d_begin, ctx.ev_h2d_end));
                    rank_ns[i][w][sample] = elapsed_ms * 1e6 / copies;
                }
            }
        }
        for (int i = 0; i < n_ranks; ++i) {
            const int g = ranks[i];
            double rates[3];
            const auto timing = fit_h2d_timing(rank_ns[i], 1, rates);
            per_rank[g] = timing;
            fprintf(stderr, "[K31-Strata v12] H2D %s CUDA%d PCI %s median GB/s (1/4/12 stripes) %.2f/%.2f/%.2f; fit %.2f GB/s, overhead %.2f us, jitter %.2f us\n",
                    mode, g, bdfs[g], rates[0], rates[1], rates[2], timing.bytes_per_ns,
                    timing.overhead_ns / 1e3, timing.jitter_ns / 1e3);
        }
        if (aggregate) {
            double rates[3];
            *aggregate = fit_h2d_timing(wall_ns, n_ranks, rates);
            fprintf(stderr, "[K31-Strata v12] H2D %s wall median GB/s (1/4/12 stripes) %.2f/%.2f/%.2f\n",
                    mode, rates[0], rates[1], rates[2]);
        }
    }

    void calibrate_h2d() {
        const bool scale_hot = k31_cold_balance_wire::parse_switch(std::getenv("K31_STRATA_HETERO_HOT_BW")) == 1;
        char bdfs[8][32] = {};
        int ranks[8];
        bool ambiguous = false;
        std::map<std::string, std::vector<int>> bridges;
        for (int g = 0; g < n_gpus_; ++g) {
            ranks[g] = g;
            const int dev = gpus_[g].dev_id;
            K31_CUDA_CHECK(cudaDeviceGetPCIBusId(bdfs[g], sizeof(bdfs[g]), dev));
            cudaDeviceProp props{};
            K31_CUDA_CHECK(cudaGetDeviceProperties(&props, dev));
            gpus_[g].hot_read_bps = k31_cold_balance_wire::hot_bps(props.name, scale_hot);
            char uuid[37];
            size_t pos = 0;
            for (size_t i = 0; i < sizeof(props.uuid.bytes); ++i) {
                if (i == 4 || i == 6 || i == 8 || i == 10) uuid[pos++] = '-';
                std::snprintf(uuid + pos, sizeof(uuid) - pos, "%02x", (unsigned char)props.uuid.bytes[i]);
                pos += 2;
            }
            unsigned domain, bus, device, function;
            std::string chain, bridge;
            if (std::sscanf(bdfs[g], "%x:%x:%x.%x", &domain, &bus, &device, &function) == 4) {
                char path[128];
                std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.%x", domain, bus, device, function);
                if (char* resolved = realpath(path, nullptr)) {
                    chain = resolved;
                    std::free(resolved);
                    const std::string prefix = "/sys/devices/pci";
                    if (chain.compare(0, prefix.size(), prefix) == 0 && chain.size() > 23 &&
                        chain[20] == ':' && chain[23] == '/') {
                        bridge = chain.substr(13, 10);
                        bridges[bridge].push_back(g);
                    }
                }
            }
            ambiguous |= bridge.empty();
            fprintf(stderr, "[K31-Strata v12] CUDA%d GPU-%s PCI %s host bridge %s via %s\n", g, uuid, bdfs[g],
                    bridge.empty() ? "unknown" : bridge.c_str(), chain.empty() ? "unknown" : chain.c_str());
            K31_CUDA_CHECK(cudaSetDevice(dev));
            // Drain this rank's initialization work and fault the exact source bytes
            // before any event or wall timing begins.
            K31_CUDA_CHECK(cudaDeviceSynchronize());
            std::memset(gpus_[g].h_raw_pinned, 17 + g, K31_EXP_BYTES);
            report_h2d_memory("staging", g, gpus_[g].h_raw_pinned);
        }
        const char* saved_table = std::getenv("K31_STRATA_H2D_CALIBRATION");
        if (saved_table && !*saved_table) saved_table = nullptr;
        if (saved_table && load_h2d_calibration(saved_table, bdfs)) return;
        for (int g = 0; g < n_gpus_; ++g) {
            calibrate_h2d_group("staging solo", &ranks[g], 1, bdfs, h2d_solo_, nullptr);
        }
        for (const auto& entry : bridges) {
            if (entry.second.size() < 2) continue;
            HostBridgeGroup group{};
            group.ranks = entry.second;
            calibrate_h2d_group(entry.first.c_str(), group.ranks.data(), group.ranks.size(), bdfs, group.per_rank, &group.wall);
            shared_bridges_.push_back(std::move(group));
        }
        if (ambiguous) {
            for (int a = 0; a < n_gpus_; ++a) {
                for (int b = a + 1; b < n_gpus_; ++b) {
                    HostBridgeGroup pair{};
                    pair.ranks = {a, b};
                    calibrate_h2d_group("topology fallback pair", pair.ranks.data(), 2, bdfs, pair.per_rank, &pair.wall);
                    if (pair.wall.bytes_per_ns < 0.85 * (h2d_solo_[a].bytes_per_ns + h2d_solo_[b].bytes_per_ns)) {
                        shared_bridges_.push_back(std::move(pair));
                    }
                }
            }
        }
        if (n_gpus_ > 1) {
            calibrate_h2d_group("staging all ranks", ranks, n_gpus_, bdfs, h2d_all_, &h2d_all_wall_);
        }
        if (n_gpus_ > 1 && env_int("K31_STRATA_H2D_COMPARE_FRESH", 0, 0, 1)) {
            H2dBuffers fresh[8];
            H2dTiming per_rank[8], wall;
            constexpr size_t bulk = 64ULL << 20; // Same allocation size as the standalone harness.
            for (int g = 0; g < n_gpus_; ++g) {
                K31_CUDA_CHECK(cudaSetDevice(gpus_[g].dev_id));
                K31_CUDA_CHECK(cudaHostAlloc(&fresh[g].host, bulk, cudaHostAllocPortable));
                std::memset(fresh[g].host, 17 + g, bulk);
                K31_CUDA_CHECK(cudaMalloc(&fresh[g].device, bulk));
                report_h2d_memory("fresh", g, fresh[g].host);
            }
            calibrate_h2d_group("fresh all ranks", ranks, n_gpus_, bdfs, per_rank, &wall, fresh);
            for (int g = 0; g < n_gpus_; ++g) {
                K31_CUDA_CHECK(cudaSetDevice(gpus_[g].dev_id));
                K31_CUDA_CHECK(cudaFree(fresh[g].device));
                K31_CUDA_CHECK(cudaFreeHost(fresh[g].host));
            }
            calibrate_h2d_group("staging retest all ranks", ranks, n_gpus_, bdfs, h2d_all_, &h2d_all_wall_);
        }
        if (saved_table) save_h2d_calibration(saved_table, bdfs);
    }

    static k31_h2d_calibration::Timing to_saved(const H2dTiming& t) {
        return {t.overhead_ns, t.bytes_per_ns, t.jitter_ns};
    }
    static H2dTiming from_saved(const k31_h2d_calibration::Timing& t) {
        H2dTiming timing;
        timing.overhead_ns = t.overhead_ns;
        timing.bytes_per_ns = t.bytes_per_ns;
        timing.jitter_ns = t.jitter_ns;
        return timing;
    }

    // Installs a saved table and returns true, or returns false when there is no file yet.
    // A table that does not fit this start stops it: measuring again without saying so
    // would bring back the variation the file is there to remove.
    bool load_h2d_calibration(const char* path, const char (&bdfs)[8][32]) {
        std::string text, error;
        if (!k31_h2d_calibration::read_file(path, text)) return false;
        k31_h2d_calibration::Table table;
        bool ok = k31_h2d_calibration::parse(text, table, error);
        if (ok && table.n_ranks != n_gpus_) {
            ok = false;
            error = "it holds " + std::to_string(table.n_ranks) + " ranks, this start has " + std::to_string(n_gpus_);
        }
        for (int g = 0; ok && g < n_gpus_; ++g) {
            if (table.pci[g] != (bdfs[g][0] ? bdfs[g] : "-")) {
                ok = false;
                error = "CUDA" + std::to_string(g) + " was at PCI " + table.pci[g] + ", now " + bdfs[g];
            }
        }
        if (!ok) {
            fprintf(stderr, "[K31-Strata FATAL] K31_STRATA_H2D_CALIBRATION=%s does not fit this start: %s. "
                            "Delete the file to measure again.\n", path, error.c_str());
            std::abort();
        }
        for (int g = 0; g < n_gpus_; ++g) {
            h2d_solo_[g] = from_saved(table.solo[g]);
            h2d_all_[g] = from_saved(table.all[g]);
        }
        h2d_all_wall_ = from_saved(table.all_wall);
        shared_bridges_.clear();
        for (const auto& saved : table.bridges) {
            HostBridgeGroup group{};
            group.ranks = saved.ranks;
            for (int g : saved.ranks) group.per_rank[g] = from_saved(saved.per_rank[g]);
            group.wall = from_saved(saved.wall);
            shared_bridges_.push_back(std::move(group));
        }
        fprintf(stderr, "[K31-Strata v12] H2D calibration loaded from %s, digest %016llx; no copies were timed\n",
                path, (unsigned long long)k31_h2d_calibration::digest(text));
        return true;
    }

    void save_h2d_calibration(const char* path, const char (&bdfs)[8][32]) const {
        k31_h2d_calibration::Table table;
        table.n_ranks = n_gpus_;
        for (int g = 0; g < n_gpus_; ++g) {
            table.pci[g] = bdfs[g];
            table.solo[g] = to_saved(h2d_solo_[g]);
            table.all[g] = to_saved(h2d_all_[g]);
        }
        table.all_wall = to_saved(h2d_all_wall_);
        for (const auto& group : shared_bridges_) {
            k31_h2d_calibration::Bridge bridge;
            bridge.ranks = group.ranks;
            for (int g : group.ranks) bridge.per_rank[g] = to_saved(group.per_rank[g]);
            bridge.wall = to_saved(group.wall);
            table.bridges.push_back(std::move(bridge));
        }
        const std::string text = k31_h2d_calibration::serialize(table);
        if (!k31_h2d_calibration::write_file(path, text)) {
            fprintf(stderr, "[K31-Strata WARN] could not write K31_STRATA_H2D_CALIBRATION=%s; this start used a fresh measurement\n", path);
            return;
        }
        fprintf(stderr, "[K31-Strata v12] H2D calibration measured and saved to %s, digest %016llx\n",
                path, (unsigned long long)k31_h2d_calibration::digest(text));
    }

    void ensure_prefill_cuda_buffers() {
        if (pref_cuda_alloc_) return;
        std::lock_guard<std::mutex> lk(layer_layout_mtx_);
        if (pref_cuda_alloc_) return;
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        K31_CUDA_CHECK(cudaSetDevice(gpus_[0].dev_id));
        K31_CUDA_CHECK(cudaHostAlloc(&pref_xq_pinned_,     (size_t)max_prefill_tok_ * K31_DIM, cudaHostAllocPortable));
        K31_CUDA_CHECK(cudaHostAlloc(&pref_xd_pinned_,     (size_t)max_prefill_tok_ * (K31_DIM / 256) * sizeof(float), cudaHostAllocPortable));
        K31_CUDA_CHECK(cudaHostAlloc(&pref_logits_pinned_, (size_t)max_prefill_tok_ * K31_MAX_EXPS * sizeof(float), cudaHostAllocPortable));
        K31_CUDA_CHECK(cudaHostAlloc(&pref_out_pinned_,    (size_t)max_prefill_tok_ * K31_DIM * sizeof(float), cudaHostAllocPortable));
        K31_CUDA_CHECK(cudaSetDevice(prev_dev));
        pref_cuda_alloc_ = true;
    }

    void save_routing_profile() {
        if (!save_profile_ || profile_path_.empty()) return;
        std::string tmp = profile_path_ + ".tmp";
        if (FILE* fp = std::fopen(tmp.c_str(), "wb")) {
            auto pf = std::make_unique<RoutingProfileFileV2>();
            pf->magic   = 0x5032334bu;
            pf->version = 2u;
            for (int il = 0; il < K31_MAX_LAYERS; ++il) {
                for (int e = 0; e < K31_MAX_EXPS; ++e) {
                    pf->crf[il][e]               = decayed_crf(il, e);
                    pf->raw_decode_counts[il][e] = raw_decode_counts_[il][e];
                }
            }
            if (std::fwrite(pf.get(), sizeof(RoutingProfileFileV2), 1, fp) == 1) {
                std::fclose(fp);
                std::rename(tmp.c_str(), profile_path_.c_str());
                return;
            }
            std::fclose(fp);
        }
    }

    void record_prof(double inw, double r, double cp, double eq, double cpu, double sy, double tot,
                     int U, int hits, int M, int nat_U, int nat_hits,
                     uint64_t zc_b, uint64_t stg_b, uint64_t cpu_b) {
        prof_calls_++;
        if (save_profile_ && prof_calls_ % 4600 == 0) save_routing_profile();
        if (!prof_enabled_) return;
        ++prof_window_calls_;
        prof_inw_ += inw; prof_route_ += r; prof_copy_ += cp; prof_enq_ += eq; prof_cpu_ += cpu; prof_sync_ += sy; prof_tot_ += tot;
        prof_u_ += U; prof_hits_ += hits; prof_misses_ += M;
        prof_nat_u_ += nat_U; prof_nat_hits_ += nat_hits;
        prof_zc_b_ += zc_b; prof_stg_b_ += stg_b; prof_cpu_b_ += cpu_b;
        if (prof_window_calls_ % 920 == 0) {
            double n = 920.0;
            double steps = 10.0; // 920 layer calls = 10 92-layer verification steps
            fprintf(stderr,
                    "[K31-Strata-v10.1] calls=%llu | layer_avg=%.1f us (in_wait=%.1f, route=%.1f, pin_cp=%.1f, enq=%.1f, cpu_exec=%.1f, gpu_wait=%.1f) | "
                    "moe_92L=%.2f ms | hit=%.1f%% nat_hit=%.1f%% (U=%.1f, M=%.1f) | step_MB=(zc=%.0f stg=%.0f cpu=%.0f) | q_cpu=%.2f prior=%.3f tail=%d/%.3f alarm=%d\n",
                    (unsigned long long)prof_calls_, prof_tot_ / n, prof_inw_ / n, prof_route_ / n, prof_copy_ / n,
                    prof_enq_ / n, prof_cpu_ / n, prof_sync_ / n, (prof_tot_ / n) * 92.0 / 1000.0,
                    100.0 * (double)prof_hits_ / std::max<uint64_t>(1, prof_u_),
                    100.0 * (double)prof_nat_hits_ / std::max<uint64_t>(1, prof_nat_u_),
                    (double)prof_u_ / n, (double)prof_misses_ / n,
                    (double)prof_zc_b_ / (steps * 1e6), (double)prof_stg_b_ / (steps * 1e6), (double)prof_cpu_b_ / (steps * 1e6),
                    auto_share_ ? dyn_cpu_share_ : cpu_share_, loop_exact_alarm_ ? 0.0f : route_prior_,
                    tail_skip_min_k_, loop_exact_alarm_ ? 0.0f : tail_skip_max_frac_, (int)loop_exact_alarm_);
            prof_inw_ = prof_route_ = prof_copy_ = prof_enq_ = prof_cpu_ = prof_sync_ = prof_tot_ = 0;
            fprintf(stderr, "[K31-Strata v12] pin DMA direct=%llu bytes bounce=%llu bytes (%.2f%% of GPU cold bytes; seed=%llu other=%llu)\n",
                    (unsigned long long)prof_zc_b_, (unsigned long long)prof_stg_b_,
                    100.0 * prof_stg_b_ / std::max<uint64_t>(1, prof_zc_b_ + prof_stg_b_),
                    (unsigned long long)prof_seed_bounce_b_, (unsigned long long)(prof_stg_b_ - prof_seed_bounce_b_));
            fprintf(stderr, "[K31-Strata v12] average natural mass removed=%.6f cap_overrides=%llu\n",
                    prof_removed_mass_ / std::max<uint64_t>(1, prof_route_tokens_),
                    (unsigned long long)prof_cap_overrides_);
            for (int g = 0; g < n_gpus_; ++g) {
                fprintf(stderr, "[K31-Strata v12] CUDA%d cold H2D %.3f MB/step %.3f ms/step\n",
                        g, prof_h2d_bytes_[g] / (steps * 1e6), prof_h2d_ms_[g] / steps);
                prof_h2d_ms_[g] = 0.0;
                prof_h2d_bytes_[g] = 0;
            }
            prof_removed_mass_ = 0.0;
            prof_cap_overrides_ = prof_route_tokens_ = 0;
            prof_seed_bounce_b_ = 0;
            prof_u_ = prof_hits_ = prof_misses_ = prof_nat_u_ = prof_nat_hits_ = 0;
            prof_zc_b_ = prof_stg_b_ = prof_cpu_b_ = 0;
        }
    }

    void init() {
        const int variant = hot_variant(std::getenv("K31_STRATA_HOT_IQ2_V2"),
                                        std::getenv("K31_STRATA_HOT_IQ2_V3"),
                                        std::getenv("K31_STRATA_HOT_IQ2_V4"));
        if (variant < 0) {
            fprintf(stderr,"K31_STRATA_HOT_IQ2_V2, K31_STRATA_HOT_IQ2_V3 and K31_STRATA_HOT_IQ2_V4 require unset/0/1 and are mutually exclusive\n");
            std::abort();
        }
        if (const char* ce = std::getenv("K31_STRATA_PREFILL_DMA_CE")) {
            if (std::strcmp(ce, "0") != 0 && std::strcmp(ce, "1") != 0) {
                fprintf(stderr, "[K31-Strata FATAL] K31_STRATA_PREFILL_DMA_CE must be 0 or 1\n");
                std::abort();
            }
            prefill_dma_ce_ = std::strcmp(ce, "1") == 0;
            if (prefill_dma_ce_) fprintf(stderr, "[K31-Strata v12] Grouped prefill DMA override: ce\n");
        }
        std::memset(cache_gpu_,         -1, sizeof(cache_gpu_));
        std::memset(cache_slot_,        -1, sizeof(cache_slot_));
        std::memset(crf_,                0, sizeof(crf_));
        std::memset(raw_decode_counts_,  0, sizeof(raw_decode_counts_));
        std::memset(last_use_,           0, sizeof(last_use_));
        std::memset(bias_host_cache_,    0, sizeof(bias_host_cache_));
        std::memset(bias_cached_ptr_,    0, sizeof(bias_cached_ptr_));
        std::memset(bias_cached_buf_,    0, sizeof(bias_cached_buf_));
        std::memset(bias_cached_tensor_, 0, sizeof(bias_cached_tensor_));
        std::memset(bias_cached_len_,    0, sizeof(bias_cached_len_));

        for (int gi = 0; gi < 256; ++gi) {
            uint64_t g = K31_IQ2XXS_GRID[gi];
            for (int si = 0; si < 128; ++si) {
                uint8_t sb = K31_KSIGNS_IQ2XS[si], out[8];
                for (int j = 0; j < 8; ++j) {
                    int8_t mag = (int8_t)((g >> (8 * j)) & 0xff);
                    out[j] = (uint8_t)(((sb >> j) & 1) ? -mag : mag);
                }
                std::memcpy(&g_strata_iq2_signed_lut[(gi << 7) | si], out, 8);
            }
        }

        uint32_t smask[256];
        for (int si = 0; si < 128; ++si) {
            uint8_t sb = K31_KSIGNS_IQ2XS[si], m[8];
            for (int j = 0; j < 8; ++j) m[j] = ((sb >> j) & 1) ? 0xff : 0x00;
            std::memcpy(&smask[2 * si + 0], m + 0, 4);
            std::memcpy(&smask[2 * si + 1], m + 4, 4);
        }

        const char* env_thr = std::getenv("K31_STRATA_CPU_THREADS");
        cpu_threads_ = env_thr ? std::clamp(std::atoi(env_thr), 1, K31_MAX_THREADS) : PinnedSpinPool::default_spin_threads_for_host();
        const char* env_max_thr = std::getenv("K31_STRATA_MAX_THREADS");
        max_cpu_threads_ = env_max_thr ? std::clamp(std::atoi(env_max_thr), cpu_threads_, K31_MAX_THREADS) : cpu_threads_;
        const char* env_base = std::getenv("K31_STRATA_BASE_CORE");
        int base_core = env_base ? std::max(0, std::atoi(env_base)) : 0;
        const char* env_dnuma = std::getenv("K31_STRATA_DUAL_NUMA_OFFSET");
        int dual_numa_off = env_dnuma ? std::max(0, std::atoi(env_dnuma)) : 0;
        pool_.init(max_cpu_threads_, base_core, dual_numa_off);
        teams_.resize(K31_MAX_THREADS);
        for (int tm = 0; tm < K31_MAX_THREADS; ++tm) teams_[tm] = new CcdTeamScratch();

        if (const char* env_sh = std::getenv("K31_STRATA_CPU_SHARE")) {
            cpu_share_ = std::clamp(std::strtof(env_sh, nullptr), 0.0f, 1.0f);
            dyn_cpu_share_ = cpu_share_;
        }
        if (const char* env_as = std::getenv("K31_STRATA_AUTO_SHARE")) auto_share_ = (std::atoi(env_as) != 0);
        pin_placement_ = env_int("K31_STRATA_PIN_PLACEMENT", 0, 0, 1) != 0;
        if (pin_placement_) auto_share_ = false; // the CPU share must not follow measured times
        gpu_experts_only_ = env_int("K31_STRATA_GPU_EXPERTS_ONLY", 0, 0, 1) != 0;
        if (gpu_experts_only_) {
            cpu_share_ = dyn_cpu_share_ = 0.0f;
            auto_share_ = false;
        }
        {
            const char* why = nullptr;
            const bool cpu_locked = gpu_experts_only_ || env_int("K31_STRATA_EXACT_SUM", 0, 0, 1) != 0;
            if (!k31_cold_balance_wire::parse_knobs(std::getenv("K31_STRATA_COLD_BALANCE"),
                                                    std::getenv("K31_STRATA_COLD_CPU_OVERFLOW"), cpu_locked,
                                                    &cold_balance_, &why)) {
                fprintf(stderr, "[K31-Strata FATAL] %s\n", why);
                std::abort();
            }
            if (cold_balance_.mode != k31_cold_balance_wire::Mode::Off)
                fprintf(stderr, "[K31-Strata COLD-BALANCE] mode=%s cpu_cap=%d%s\n",
                        k31_cold_balance_wire::mode_name(cold_balance_.mode), k31_cold_balance_wire::kCpuCap,
                        cold_balance_.overflow_suppressed
                            ? " (CPU overflow inert: exact sum or GPU-only experts keep the CPU share fixed)" : "");
        }
        {
            k31_adaptive_cache_runtime::Switches sw;
            const char* why = nullptr;
            if (!k31_adaptive_cache_wire::parse(std::getenv(k31_adaptive_cache_runtime::kEnvCache),
                                                std::getenv(k31_adaptive_cache_runtime::kEnvPrefetch),
                                                std::getenv(k31_adaptive_cache_runtime::kEnvPolicy), &sw, &why)) {
                fprintf(stderr, "[K31-Strata FATAL] %s\n", why);
                std::abort();
            }
            if (sw.status == k31_adaptive_cache_runtime::Status::kOn) {
                adaptive_ = std::make_unique<k31_adaptive_cache_wire::Wire>();
                adaptive_->sw = sw;
                fprintf(stderr, "[K31-Strata ADAPTIVE] cache=1 prefetch=%d policy=%s: starts at the first decode or "
                                "verify layer with four CUDA ranks\n",
                        sw.prefetch ? 1 : 0, k31_adaptive_cache_wire::policy_name(sw.policy));
            }
        }
        prefill_prior_ = env_prefill_prior();
        freeze_prefill_ = env_int("K31_STRATA_FREEZE_PREFILL", 0, 0, 1) != 0;
        force_exact_decode_ = env_int("K31_STRATA_FORCE_EXACT_DECODE", 0, 0, 1) != 0;
        prof_enabled_ = env_int("LLAMA_SPEC_PROF", 0, 0, 1) != 0;
        fable_k1_ = env_int("K31_STRATA_FABLE_K1", 0, 0, 1) != 0;
        fable_stage_trace_ = env_int("K31_STRATA_FABLE_STAGE_TRACE", 0, 0, 1) != 0;
        {
            const auto stitch_cfg = k31_mxfp4_sidecar::parse_backend_stitch_env();
            if (!stitch_cfg.valid) {
                fprintf(stderr, "[K31-Strata FATAL] invalid %s: %s\n",
                        stitch_cfg.error_var ? stitch_cfg.error_var : "MXFP4 stitch env",
                        stitch_cfg.error_msg ? stitch_cfg.error_msg : "validation failed");
                std::abort();
            }
            k31_mul1_sidecar::Options opt;
            if (!k31_mul1_sidecar::environment(opt) || opt.config.mode == k31_mul1::Mode::rings ||
                (stitch_cfg.mixed_down.enabled && unsigned(stitch_cfg.mixed_down.start_layer) <= opt.config.end)) {
                fprintf(stderr, "[K31-Strata FATAL] invalid, overlapping or unsupported KMUL configuration\n");
                std::abort();
            }
            if (opt.path) {
                mul1_ = std::make_unique<Compact>();
                mul1_->config = opt.config;
                mul1_->exact = env_int("K31_STRATA_EXACT_SUM", 0, 0, 1) != 0;
                const auto& h = mul1_->bank.header();
                if (!mul1_->bank.open(opt.path,616) || h.start_layer != 1 || h.end_layer != opt.config.end ||
                    h.mode != unsigned(opt.config.mode)) {
                    fprintf(stderr, "[K31-Strata FATAL] invalid KMUL sidecar or layer range\n");
                    std::abort();
                }
            }
            try {
                const unsigned mx=stitch_cfg.mixed_down.enabled ? stitch_cfg.mixed_down.start_layer : 0;
                const auto flags=k31_stitch::parse(std::getenv,opt.config.end,mx);
                if (flags.late.path) {
                    late_=std::make_unique<k31_stitch::Late>(flags.late,
                        env_int("K31_STRATA_EXACT_SUM",0,0,1)!=0);
                    fprintf(stderr,"[K31-Strata LA301] profile=%u first=%u staging_per_rank=%zu\n",
                            unsigned(late_->profile),late_->bank.header().first,late_->bytes());
                }
                if (flags.delta) {
                    mqr_=std::make_unique<k31_stitch::Delta>(flags,opt.config.end,mx);
                    fprintf(stderr,"[K31-Strata MQR] delta verified, checking experts before use\n");
                }
            } catch (const std::exception& err) {
                fprintf(stderr,"[K31-Strata FATAL] %s\n",err.what());
                std::abort();
            }
            card_floor_v2_ = stitch_cfg.card_floor_v2;
            if (stitch_cfg.mixed_down.enabled) {
                if (!k31_mxfp4_down::LayerDownFormatTable::from_config(stitch_cfg.mixed_down, &down_format_table_)) {
                    fprintf(stderr, "[K31-Strata FATAL] failed to build LayerDownFormatTable for start_layer=%d\n",
                            stitch_cfg.mixed_down.start_layer);
                    std::abort();
                }
                std::string sidecar_err;
                if (!mxfp4_sidecar_.open(stitch_cfg.sidecar_path.c_str(), &sidecar_err, /*require_k31_geometry=*/true)) {
                    fprintf(stderr, "[K31-Strata FATAL] failed to open K31_STRATA_MXFP4_DOWN_SIDECAR: %s\n",
                            sidecar_err.c_str());
                    std::abort();
                }
                if (!mxfp4_sidecar_.matches_layer_range(stitch_cfg.mixed_down.start_layer, K31_MOE_LAYERS)) {
                    fprintf(stderr,
                            "[K31-Strata FATAL] K31_STRATA_MXFP4_DOWN_SIDECAR layer range [%u..%u] does not match [%d..%d]\n",
                            mxfp4_sidecar_.start_layer(), mxfp4_sidecar_.end_layer(),
                            stitch_cfg.mixed_down.start_layer, K31_MOE_LAYERS);
                    std::abort();
                }
                mixed_down_enabled_ = true;
                fprintf(stderr,
                        "[K31-Strata MXFP4-DOWN] enabled layers=%u..%u n_experts=%u staging_bytes_per_rank=%zu\n",
                        mxfp4_sidecar_.start_layer(), mxfp4_sidecar_.end_layer(),
                        mxfp4_sidecar_.n_experts(),
                        static_cast<size_t>(K31_STAGING_SLOTS) * k31_mxfp4_down::kDownMxfp4Bytes);
            }
        }
        // K31_STRATA_WAIT_TRACE=1: a second line per decode pass, with the host thread's waits
        // and which card each layer waited for. It reads the stage trace's events, so it turns
        // that trace on as well.
        wait_trace_ = env_int("K31_STRATA_WAIT_TRACE", 0, 0, 1) != 0;
        if (wait_trace_) fable_stage_trace_ = true;
        if (fable_k1_) {
            if (const char* path = std::getenv("K31_STRATA_FABLE_PHASE_FILE")) fable_phase_file_ = path;
        }
        pin_decode_telemetry_ = env_int("K31_STRATA_PIN_TELEMETRY", 0, 0, 1) != 0;
        decode_top_k_ = env_int("K31_STRATA_DECODE_TOP_K", 16, 1, 16);
        max_cold_experts_ = env_int("K31_STRATA_MAX_COLD_EXPERTS", 0, 0, 128);
        max_cold_per_tok_ = env_int("K31_STRATA_MAX_COLD_PER_TOK", 16, 0, 16);
        hot_partial_ = env_int("K31_STRATA_HOT_PARTIAL", 0, 0, 1) != 0;
        draft_conf_enabled_ = env_int("K31_STRATA_DRAFT_CONF", 0, 0, 1) != 0;
        draft_conf_wave_order_ = env_int("K31_STRATA_CONF_WAVE_ORDER", 0, 0, 2);
        const char* mode = std::getenv("K31_MODE");
        draft_conf_stripe_scale_ = mode && std::strcmp(mode, "speed") == 0 &&
                                  env_int("K31_STRATA_CONF_STRIPE_SCALE", 0, 0, 1) != 0;
        seed_byte_efficiency_ = env_int("K31_STRATA_SEED_BYTE_EFFICIENCY", 0, 0, 1) != 0;
        if (const char* threshold = std::getenv("K31_STRATA_CONF_PROMO_MIN")) {
            char* end = nullptr;
            const float value = std::strtof(threshold, &end);
            if (end != threshold && *end == '\0' && value >= 0.0f && value <= 1.0f) draft_conf_promo_min_ = value;
        }
        if (const char* env_rp = std::getenv("K31_STRATA_ROUTE_PRIOR"))
            route_prior_ = k31_strata_fable::route_prior(std::strtof(env_rp, nullptr), fable_k1_);
        if (const char* env_tk = std::getenv("K31_STRATA_TAIL_SKIP_MIN_K")) tail_skip_min_k_ = std::clamp(std::atoi(env_tk), 1, 32);
        if (const char* env_tf = std::getenv("K31_STRATA_TAIL_SKIP_MAX_FRAC")) tail_skip_max_frac_ = std::clamp(std::strtof(env_tf, nullptr), 0.0f, 0.5f);
        if (const char* env_do = std::getenv("K31_STRATA_DRAFT_ONLY_APPROX")) draft_only_approx_ = (std::atoi(env_do) != 0);
        if (const char* env_pgm = std::getenv("K31_STRATA_PURE_GPU_MAX_M")) pure_gpu_max_m_ = std::clamp(std::atoi(env_pgm), 0, 128);
        if (const char* env_nta = std::getenv("K31_STRATA_NTA_PREFETCH")) nta_prefetch_ = (std::atoi(env_nta) != 0);
        if (const char* env_sw = std::getenv("K31_STRATA_SWIZZLE_HOST")) swizzle_host_ = (std::atoi(env_sw) != 0);
        if (const char* env_m12 = std::getenv("K31_STRATA_MATRYOSHKA_12S")) matryoshka_12s_env_ = (std::atoi(env_m12) != 0);
        if (const char* env_mdo = std::getenv("K31_STRATA_MATRY_DRAFT_ONLY")) matry_draft_only_ = (std::atoi(env_mdo) != 0);
        if (const char* env_pm = std::getenv("K31_STRATA_PREFILL_MATRY")) prefill_matry_ = (std::atoi(env_pm) != 0);
        if (const char* env_md = std::getenv("K31_STRATA_MATRY_DEEP_MIN_IL")) matry_deep_min_il_ = std::clamp(std::atoi(env_md), 0, 96);
        if (const char* env_ms = std::getenv("K31_STRATA_MATRY_SCHED")) {
            int tmp_s[16] = {0};
            if (std::sscanf(env_ms, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
                            &tmp_s[0], &tmp_s[1], &tmp_s[2], &tmp_s[3], &tmp_s[4], &tmp_s[5], &tmp_s[6], &tmp_s[7],
                            &tmp_s[8], &tmp_s[9], &tmp_s[10], &tmp_s[11], &tmp_s[12], &tmp_s[13], &tmp_s[14], &tmp_s[15]) == 16) {
                for (int k = 0; k < 16; ++k) matry_sched_[k] = std::clamp(tmp_s[k], 1, 12);
            }
        }
        if (const char* env_mds = std::getenv("K31_STRATA_MATRY_DEEP_SCHED")) {
            int tmp_ds[16] = {0};
            if (std::sscanf(env_mds, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
                            &tmp_ds[0], &tmp_ds[1], &tmp_ds[2], &tmp_ds[3], &tmp_ds[4], &tmp_ds[5], &tmp_ds[6], &tmp_ds[7],
                            &tmp_ds[8], &tmp_ds[9], &tmp_ds[10], &tmp_ds[11], &tmp_ds[12], &tmp_ds[13], &tmp_ds[14], &tmp_ds[15]) == 16) {
                for (int k = 0; k < 16; ++k) matry_deep_sched_[k] = std::clamp(tmp_ds[k], 1, 12);
            }
        }
        if (const char* env_pf = std::getenv("K31_STRATA_MAX_PREFILL")) max_prefill_tok_ = std::clamp(std::atoi(env_pf), 256, 8192);
        if (const char* env_pg = std::getenv("K31_STRATA_PIN_GIB")) {
            int gib = std::atoi(env_pg);
            if (gib < 0) pin_supported_ = false;
            else if (gib > 0) pin_cap_bytes_ = (size_t)gib << 30;
        }
        if (const char* env_pp = std::getenv("K31_STRATA_PROFILE_PATH")) profile_path_ = env_pp;
        if (const char* env_sp = std::getenv("K31_STRATA_SAVE_PROFILE")) save_profile_ = (std::atoi(env_sp) != 0);
        if (const char* env_pc = std::getenv("K31_STRATA_PREFILL_CRF")) prefill_updates_crf_ = (std::atoi(env_pc) != 0);
        if (const char* env_pmc = std::getenv("K31_STRATA_PROMOTE_MIN_CRF")) {
            promote_min_crf_ = std::max(0.5f, std::strtof(env_pmc, nullptr));
        }
        if (const char* env_pmg = std::getenv("K31_STRATA_PROMOTE_MARGIN")) {
            promote_margin_ = std::max(0.0f, std::strtof(env_pmg, nullptr));
        }
        if (const char* env_rpp = std::getenv("K31_STRATA_ROUTE_PROBE_PATH")) {
            route_probe_path_ = env_rpp;
            if (!route_probe_path_.empty()) {
                route_probe_fp_ = std::fopen(route_probe_path_.c_str(), "wb");
                if (route_probe_fp_) {
                    fprintf(stderr, "[K31-Strata v10.1] Armed 64-step Route-Ahead probe capture -> %s\n", route_probe_path_.c_str());
                }
            }
        }

        if (!profile_path_.empty()) {
            if (FILE* fp = std::fopen(profile_path_.c_str(), "rb")) {
                auto pf2 = std::make_unique<RoutingProfileFileV2>();
                if (std::fread(pf2.get(), sizeof(RoutingProfileFileV2), 1, fp) == 1 &&
                    pf2->magic == 0x5032334bu && pf2->version == 2u) {
                    std::memcpy(crf_, pf2->crf, sizeof(crf_));
                    std::memcpy(raw_decode_counts_, pf2->raw_decode_counts, sizeof(raw_decode_counts_));
                    fprintf(stderr, "[K31-Strata v10.1] Loaded v2 decode-only routing profile: %s\n", profile_path_.c_str());
                } else {
                    const char* env_v1 = std::getenv("K31_STRATA_ALLOW_V1_PROFILE");
                    const bool allow_v1 = (!env_v1 || std::atoi(env_v1) != 0);
                    if (allow_v1) {
                        std::rewind(fp);
                        auto pf1 = std::make_unique<RoutingProfileFileV1>();
                        if (std::fread(pf1.get(), sizeof(RoutingProfileFileV1), 1, fp) == 1 &&
                            pf1->magic == 0x5031334bu && pf1->version == 1u) {
                            std::memcpy(crf_, pf1->crf, sizeof(crf_));
                            fprintf(stderr, "[K31-Strata v10.1] Migrated legacy v1 routing profile (next save writes clean v2): %s\n", profile_path_.c_str());
                        }
                    }
                }
                std::fclose(fp);
            }
        }

        #if defined(__x86_64__)
        has_fast_pdep_ = __builtin_cpu_supports("bmi2") && !__builtin_cpu_is("znver1") && !__builtin_cpu_is("znver2");
        #endif

        const char* env_cpu_only = std::getenv("K31_STRATA_CPU_ONLY");
        if (env_cpu_only && std::atoi(env_cpu_only) != 0) {
            n_gpus_ = 0;
            pin_supported_ = false;
        } else {
            cudaError_t dev_err = cudaGetDeviceCount(&n_gpus_);
            if (dev_err == cudaErrorNoDevice || dev_err == cudaErrorInsufficientDriver) {
                (void)cudaGetLastError();
                n_gpus_ = 0;
                pin_supported_ = false;
            } else {
                K31_CUDA_CHECK(dev_err);
            }
        }
        n_gpus_ = std::clamp(n_gpus_, 0, 8);
        // Parse before the CPU-only return so an explicit request cannot disappear.
        namespace hso = k31_hetero_slot_override;
        hso::Plan slot_plan;
        const auto parsed = hso::from_env(n_gpus_, K31_MOE_LAYERS, slot_plan);
        if (parsed.status == hso::Status::kRefused) {
            fprintf(stderr, "[K31-Strata FATAL] %s: %s\n", hso::kEnvName, parsed.why);
            std::abort();
        }
        if (n_gpus_ == 0) {
            cold_dma_gpu_mask_ = 0;
            fprintf(stderr,
                    "[K31-Strata v11] Initialized CPU-only mode (0 GPUs, SwizzleHost=%d, SpinPool=%d Zen3 cores, pdep=%d)\n",
                    (int)swizzle_host_, cpu_threads_, (int)has_fast_pdep_);
            return;
        }

        if (const char* env_cm = std::getenv("K31_STRATA_COLD_GPU_MASK")) {
            cold_dma_gpu_mask_ = (int)std::strtol(env_cm, nullptr, 0);
        } else {
            int cpu_node = -1;
            for (int nd = 0; nd < 8; ++nd) {
                char pbuf[128];
                std::snprintf(pbuf, sizeof(pbuf), "/sys/devices/system/node/node%d/cpu%d", nd, base_core);
                if (FILE* tf = std::fopen(pbuf, "r")) { std::fclose(tf); cpu_node = nd; break; }
                std::snprintf(pbuf, sizeof(pbuf), "/sys/devices/system/node/node%d/cpu%d/topology/core_id", nd, base_core);
                if (FILE* tf2 = std::fopen(pbuf, "r")) { std::fclose(tf2); cpu_node = nd; break; }
            }
            int local_mask = 0;
            for (int g = 0; g < n_gpus_; ++g) {
                char bus_id[32] = {0};
                if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), g) == cudaSuccess) {
                    for (char& ch : bus_id) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
                    char npath[128];
                    std::snprintf(npath, sizeof(npath), "/sys/bus/pci/devices/%s/numa_node", bus_id);
                    int gnode = -1;
                    if (FILE* nf = std::fopen(npath, "r")) {
                        if (std::fscanf(nf, "%d", &gnode) != 1) gnode = -1;
                        std::fclose(nf);
                    }
                    if (gnode < 0 || cpu_node < 0 || gnode == cpu_node) local_mask |= (1 << g);
                } else {
                    local_mask |= (1 << g);
                }
            }
            cold_dma_gpu_mask_ = (local_mask != 0) ? local_mask : ((1 << n_gpus_) - 1);
        }

        hetero_interleave_ = k31_cold_balance_wire::parse_switch(std::getenv("K31_STRATA_HETERO_INTERLEAVE")) == 1;
        mixed_arena_ = env_int("K31_STRATA_MIXED_ARENA", 0, 0, 1) != 0;
        suffix_fetch_ = mixed_arena_ && env_int("K31_STRATA_SUFFIX_FETCH", 0, 0, 1) != 0;
        match_request_width_ = env_int("K31_STRATA_MATCH_REQUEST_WIDTH", 0, 0, 1) != 0;
        fixed_arena_bytes_ = env_int("K31_STRATA_MATCH_ARENA_BYTES", 0, 0, 1) != 0;
        straggler_pack_ = env_int("K31_STRATA_STRAGGLER_PACK", 0, 0, 1) != 0;
        if (straggler_pack_) {
            if (const char* path = std::getenv("K31_STRATA_STRAGGLER_TRACE")) straggler_trace_path_ = path;
            if (!suffix_fetch_ || straggler_trace_path_.empty()) {
                fprintf(stderr, "[WP6-S1] Straggler packing requires suffix fetch and a measured training trace.\n");
                std::abort();
            }
        }
        if (const char* path = std::getenv("K31_STRATA_DEMAND_TRACE")) {
            demand_trace_ = std::fopen(path, "wx");
            if (!demand_trace_) {
                perror("K31_STRATA_DEMAND_TRACE");
                std::abort();
            }
            demand_verify_limit_ = env_int("K31_STRATA_TRACE_VERIFY_BLOCKS", 256, 1, 1048576);
            demand_prefill_limit_ = env_int("K31_STRATA_TRACE_PREFILL_BLOCKS", 8, 0, 1048576);
            if (const char* prompt = std::getenv("K31_STRATA_TRACE_PROMPT_FILE")) demand_prompt_path_ = prompt;
            if (const char* prompt = std::getenv("K31_STRATA_TRACE_PROMPT")) demand_prompt_ = prompt;
            std::setvbuf(demand_trace_, nullptr, _IOFBF, 1 << 20);
            fputs("# WP6-S1 demand v1; GPU is CUDA rank, expert IDs are 616E GGUF router IDs, expert peer bytes only\n"
                  "# D prompt phase verify_block layer orig_expert_id gpu resident_gpu resident_width requested_width host_bytes device_local_bytes peer_bytes served_width\n"
                  "# B prompt phase verify_block layer route_hash cpu_us pinned_bytes (rank_done_ms copy_ms hot_ms)*\n"
                  "# R gpu device_local_ms_per_stripe\n", demand_trace_);
            trace_output_digest_ = env_int("K31_STRATA_TRACE_OUTPUT_DIGEST", 0, 0, 1) != 0;
            if (trace_output_digest_) fputs("# O prompt phase verify_block layer rows output_bits_digest\n", demand_trace_);
        }
        tier_b_stripes_ = env_int("K31_STRATA_TIER_B_STRIPES", 6, 6, 8);
        if (mixed_arena_ && (!matryoshka_12s_env_ || (tier_b_stripes_ != 6 && tier_b_stripes_ != 8))) {
            fprintf(stderr, "[K31-Strata] Mixed arena requires Matryoshka-12S and a Tier B width of 6 or 8\n");
            std::abort();
        }
        if (slot_plan.on && !mixed_arena_) {
            fprintf(stderr, "[K31-Strata FATAL] %s requires K31_STRATA_MIXED_ARENA=1\n", hso::kEnvName);
            std::abort();
        }
        std::vector<int> full_slots_by_rank(n_gpus_);
        const int arena_guard_slots = env_int("K31_STRATA_ARENA_GUARD_SLOTS", 0, 0, 8);
        const char* env_res = std::getenv("K31_STRATA_RESERVE_MB");
        size_t reserve_mb = env_res ? (size_t)std::atoll(env_res) : 950ULL;
        const char* env_ddev = std::getenv("K31_STRATA_DRAFT_DEV");
        int draft_dev = env_ddev ? std::atoi(env_ddev) : 3;
        const char* env_mb = std::getenv("K31_STRATA_CACHE_MB");
        size_t total_cap_mb = env_mb ? (size_t)std::atoll(env_mb) : 0ULL;

        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        gpus_.resize(n_gpus_);

        size_t total_slots_all = 0;
        size_t total_hot_bytes = 0;
        for (int g = 0; g < n_gpus_; ++g) {
            auto& ctx = gpus_[g];
            ctx.dev_id = g;
            K31_CUDA_CHECK(cudaSetDevice(g));
            if (env_int("K31_STRATA_ALLOC_TELEMETRY", 0, 0, 1)) {
                size_t free = 0, total = 0;
                K31_CUDA_CHECK(cudaMemGetInfo(&free, &total));
                fprintf(stderr, "[WP6-S1] CUDA%d before Strata scratch free_mib=%zu total_mib=%zu\n",
                        g, free >> 20, total >> 20);
            }
            K31_CUDA_CHECK(cudaMemcpyToSymbol(c_strata_iq2xxs_grid, K31_IQ2XXS_GRID, sizeof(K31_IQ2XXS_GRID)));
            K31_CUDA_CHECK(cudaMemcpyToSymbol(c_strata_ksigns_mask32, smask, sizeof(smask)));
            K31_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.hot_stream,  cudaStreamNonBlocking));
            K31_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.dma_stream,  cudaStreamNonBlocking));
            K31_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.cold_stream, cudaStreamNonBlocking));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_meta_ready,   cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_hot_done,     cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_cold_w0,      cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_cold_w1,      cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventCreate(&ctx.ev_h2d_begin));
            K31_CUDA_CHECK(cudaEventCreate(&ctx.ev_h2d_end));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_repack_done,  cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_done, demand_trace_ || fable_stage_trace_ ? cudaEventDefault : cudaEventDisableTiming));
            if (demand_trace_ || fable_stage_trace_) {
                K31_CUDA_CHECK(cudaEventCreate(&ctx.ev_trace_begin));
                K31_CUDA_CHECK(cudaEventCreate(&ctx.ev_trace_hot));
            }
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_in_ready, wait_trace_ ? cudaEventDefault : cudaEventDisableTiming));
            if (wait_trace_) K31_CUDA_CHECK(cudaEventCreate(&ctx.ev_in_begin));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_out_consumed, cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_pref_dma[0],  cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_pref_dma[1],  cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_pref_cmp[0],  cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_pref_cmp[1],  cudaEventDisableTiming));
            K31_CUDA_CHECK(cudaEventRecord(ctx.ev_out_consumed, ctx.hot_stream));
            K31_CUDA_CHECK(cudaEventRecord(ctx.ev_pref_dma[0],  ctx.dma_stream));
            K31_CUDA_CHECK(cudaEventRecord(ctx.ev_pref_dma[1],  ctx.dma_stream));
            K31_CUDA_CHECK(cudaEventRecord(ctx.ev_pref_cmp[0],  ctx.cold_stream));
            K31_CUDA_CHECK(cudaEventRecord(ctx.ev_pref_cmp[1],  ctx.cold_stream));

            size_t stage_b = (size_t)K31_STAGING_SLOTS * K31_EXP_BYTES;
            K31_CUDA_CHECK(cudaHostAlloc(&ctx.h_raw_pinned, stage_b, cudaHostAllocPortable));
            K31_CUDA_CHECK(cudaHostAlloc(&ctx.h_meta_pinned, sizeof(DecodeMetaBlob), cudaHostAllocPortable));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_meta, sizeof(DecodeMetaBlob)));
            K31_CUDA_CHECK(cudaHostAlloc(&ctx.h_pref_pinned, sizeof(PrefillWavePinned), cudaHostAllocPortable));
            K31_CUDA_CHECK(cudaHostAlloc(&ctx.h_pref_cold_pinned, sizeof(PrefillWavePinned), cudaHostAllocPortable));

            K31_CUDA_CHECK(cudaMalloc(&ctx.d_in_q8, sizeof(OwnerInQ8Blob)));
            K31_CUDA_CHECK(cudaHostAlloc(&ctx.h_in_rb_pinned, sizeof(OwnerInReadback), cudaHostAllocPortable));
            K31_CUDA_CHECK(cudaHostAlloc(&ctx.h_final_out_pinned, (size_t)K31_MAX_TOK * K31_DIM * sizeof(float), cudaHostAllocPortable));

            K31_CUDA_CHECK(cudaMalloc(&ctx.d_xq,           (size_t)max_prefill_tok_ * K31_DIM));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_xd,           (size_t)max_prefill_tok_ * (K31_DIM / 256) * sizeof(float)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_slots,        K31_MAX_BATCH_EXP * sizeof(int)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_tok_map,      K31_MAX_BATCH_EXP * 8 * sizeof(int)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_weights,      K31_MAX_BATCH_EXP * 8 * sizeof(float)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_cold_slots,   K31_MAX_BATCH_EXP * sizeof(int)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_cold_tok_map, K31_MAX_BATCH_EXP * 8 * sizeof(int)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_cold_weights, K31_MAX_BATCH_EXP * 8 * sizeof(float)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_pref_stripes, K31_MAX_BATCH_EXP * sizeof(int)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_hot_pref_stripes, K31_MAX_BATCH_EXP * sizeof(int)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_repack_pairs, K31_STAGING_SLOTS * sizeof(RepackPair)));

            K31_CUDA_CHECK(cudaMalloc(&ctx.d_gate_hot,  (size_t)K31_MAX_BATCH_EXP * 8 * K31_INTER * sizeof(float)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_hq_hot,    (size_t)K31_MAX_BATCH_EXP * 8 * K31_INTER * sizeof(int8_t)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_hd_hot,    (size_t)K31_MAX_BATCH_EXP * 8 * (K31_INTER / 256) * sizeof(float)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_out_hot,   (size_t)max_prefill_tok_ * K31_DIM * sizeof(float)));

            constexpr size_t kColdScratchTiles = std::max<size_t>(K31_STAGING_SLOTS, K31_MAX_BATCH_EXP / 2);
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_gate_cold, kColdScratchTiles * 8 * K31_INTER * sizeof(float)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_hq_cold,   kColdScratchTiles * 8 * K31_INTER * sizeof(int8_t)));
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_hd_cold,   kColdScratchTiles * 8 * (K31_INTER / 256) * sizeof(float)));
            K31_CUDA_CHECK(cudaMemset(ctx.d_gate_cold, 0, kColdScratchTiles * 8 * K31_INTER * sizeof(float)));
            K31_CUDA_CHECK(cudaMemset(ctx.d_hq_cold,   0, kColdScratchTiles * 8 * K31_INTER * sizeof(int8_t)));
            K31_CUDA_CHECK(cudaMemset(ctx.d_hd_cold,   0, kColdScratchTiles * 8 * (K31_INTER / 256) * sizeof(float)));

            K31_CUDA_CHECK(cudaHostAlloc(&ctx.h_out_pinned, (size_t)max_prefill_tok_ * K31_DIM * sizeof(float), cudaHostAllocPortable));
            if (env_int("K31_STRATA_EXACT_SUM", 0, 0, 1)) {
                // Allocated before the free-memory reading below, so the arena is sized around it.
                const size_t cells = exact_cells(max_prefill_tok_);
                K31_CUDA_CHECK(cudaMalloc(&ctx.d_out_fix, cells * sizeof(unsigned long long)));
                K31_CUDA_CHECK(cudaHostAlloc(&ctx.h_out_fix, cells * sizeof(long long), cudaHostAllocPortable));
                if (exact_total_.empty()) {
                    exact_total_.assign((size_t)max_prefill_tok_ * K31_DIM, 0);
                    fprintf(stderr, "[K31-Strata EXACT-SUM] fixed-point expert sum on: %.1f MiB of device memory per rank "
                                    "(K31_STRATA_MAX_PREFILL=%d rows)\n", cells * 8.0 / (1 << 20), max_prefill_tok_);
                }
            }
            if (mul1_) K31_CUDA_CHECK(cudaMalloc(&mul1_->stage[g],Compact::bytes));
            if (late_) K31_CUDA_CHECK(cudaMalloc(&late_->stage[g],late_->bytes()));
            if (mixed_down_enabled_) {
                // Allocated before free-memory reading so hot arena sizing accounts for MXFP4 staging.
                const size_t mxfp4_stage_bytes = static_cast<size_t>(K31_STAGING_SLOTS) * k31_mxfp4_down::kDownMxfp4Bytes;
                K31_CUDA_CHECK(cudaMalloc(&ctx.d_mxfp4_down_stage, mxfp4_stage_bytes));
                K31_CUDA_CHECK(cudaMalloc(&ctx.d_mxfp4_identity_slots, K31_STAGING_SLOTS * sizeof(int)));
                K31_CUDA_CHECK(cudaMalloc(&ctx.d_mxfp4_tok7_map, K31_STAGING_SLOTS * 8 * sizeof(int)));
                int id_slots[K31_STAGING_SLOTS];
                int tok7_map[K31_STAGING_SLOTS * 8];
                for (int s = 0; s < K31_STAGING_SLOTS; ++s) {
                    id_slots[s] = s;
                    for (int k = 0; k < 8; ++k) tok7_map[s * 8 + k] = (k == 0) ? 7 : -1;
                }
                K31_CUDA_CHECK(cudaMemcpy(ctx.d_mxfp4_identity_slots, id_slots, sizeof(id_slots), cudaMemcpyHostToDevice));
                K31_CUDA_CHECK(cudaMemcpy(ctx.d_mxfp4_tok7_map, tok7_map, sizeof(tok7_map), cudaMemcpyHostToDevice));
            }

            size_t free_b = 0, tot_b = 0;
            K31_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
            if (const char* env_sim = std::getenv("K31_STRATA_SIM_VRAM_MB")) {
                size_t sim_tot_b = (size_t)std::atoll(env_sim) << 20;
                if (sim_tot_b > 0 && sim_tot_b < tot_b) {
                    size_t used_b = (tot_b > free_b) ? (tot_b - free_b) : 0;
                    free_b = (sim_tot_b > used_b) ? std::min(free_b, sim_tot_b - used_b) : 0;
                }
            }
            // Account for the unified K31_STAGING_SLOTS tail before sizing persistent cache slots!
            free_b = (free_b > stage_b) ? (free_b - stage_b) : 0;

            size_t min_dev_res = 5200ULL;
            if (g == draft_dev) {
                min_dev_res = 8600ULL;
            } else if (g == n_gpus_ - 1) {
                min_dev_res = 6800ULL;
            } else if (g == 0) {
                min_dev_res = 6000ULL;
            }
            size_t gpu_res_mb = std::max<size_t>(reserve_mb, min_dev_res);
            char env_g_key[64];
            std::snprintf(env_g_key, sizeof(env_g_key), "K31_STRATA_RESERVE_GPU%d_MB", g);
            if (const char* env_g_val = std::getenv(env_g_key)) {
                gpu_res_mb = std::max<size_t>((size_t)std::atoll(env_g_val), 1024ULL);
            } else {
                // WP4-S4: Enforce >= 1536 MiB default per-GPU headroom floor so 32K->128K context growth never hits cuBLAS workspace OOM.
                gpu_res_mb = std::max<size_t>(gpu_res_mb, 1536ULL);
            }
            // The plan carries its own per-card reserve, including the 512 MiB floor.
            if (slot_plan.on) gpu_res_mb = slot_plan.reserve_mib[g];
            size_t res_b  = gpu_res_mb << 20;
            size_t safe_b = (free_b > res_b) ? (free_b - res_b) : 0;
            if (env_int("K31_STRATA_ALLOC_TELEMETRY", 0, 0, 1)) {
                fprintf(stderr, "[WP6-S1] CUDA%d before hot arena available_mib=%zu reserve_mib=%zu safe_mib=%zu\n",
                        g, free_b >> 20, gpu_res_mb, safe_b >> 20);
            }
            if (total_cap_mb > 0) {
                safe_b = std::min(safe_b, (total_cap_mb / (size_t)n_gpus_) << 20);
            }
            full_slots_by_rank[g] = int(safe_b / K31_EXP_BYTES);
            if (fixed_arena_bytes_) {
                char key[64];
                std::snprintf(key, sizeof(key), "K31_STRATA_ARENA_GPU%d_SLOTS", g);
                const int planned = env_int(key, -1, -1, hso::kMaxRankSlots);
                if (planned > full_slots_by_rank[g]) {
                    fprintf(stderr, "[WP6-S1] CUDA%d measured arena allows %d slots, frozen budget needs %d.\n",
                            g, full_slots_by_rank[g], planned);
                    std::abort();
                }
                // Reserve a small margin when measuring the first allocation. Replays use that exact budget.
                full_slots_by_rank[g] = planned >= 0 ? planned : std::max(0, full_slots_by_rank[g] - arena_guard_slots);
            }
            if (slot_plan.on) {
                const auto a = hso::admit(slot_plan, g, free_b, K31_EXP_BYTES);
                if (!a.ok) {
                    fprintf(stderr, "[K31-Strata FATAL] %s CUDA%d: %s (need=%zu free=%zu)\n",
                            hso::kEnvName, g, a.why, size_t(a.need_B), free_b);
                    std::abort();
                }
                if (int(a.slots) > full_slots_by_rank[g] ||
                    (fixed_arena_bytes_ && int(a.slots) != full_slots_by_rank[g])) {
                    fprintf(stderr, "[K31-Strata FATAL] %s CUDA%d conflicts with cache cap or frozen budget\n",
                            hso::kEnvName, g);
                    std::abort();
                }
                full_slots_by_rank[g] = int(a.slots);
            }
        }

        const auto training = straggler_pack_ ? load_straggler_training() : std::vector<StragglerLayer>{};
        const auto stripe_budget = [&](int g, int il) {
            return slot_plan.on ? k31_mixed_arena::full_width * hso::layer_slots(slot_plan, g, il)
                                : k31_mixed_arena::layer_budget(full_slots_by_rank[g], il, g, K31_MOE_LAYERS);
        };
        std::vector<int> budgets(n_gpus_);
        std::vector<int> cursors(n_gpus_);
        for (int il = 1; il <= K31_MOE_LAYERS; ++il) {
            // Rotate rank assignment so equally sized GPUs get an even share of top seeds.
            for (int r = 0; r < n_gpus_; ++r) {
                const int g = (r + il - 1) % n_gpus_;
                budgets[r] = stripe_budget(g, il);
            }
            std::vector<std::vector<k31_mixed_arena::Seed>> seeds;
            if (straggler_pack_) {
                for (int g = 0; g < n_gpus_; ++g) {
                    budgets[g] = stripe_budget(g, il);
                }
                const auto& layer = training[il];
                auto ranked = k31_mixed_arena::pack_stragglers(616, budgets,
                    il < std::min(matry_deep_min_il_, 74), layer.blocks, layer.demands);
                seeds.resize(n_gpus_);
                for (int r = 0; r < n_gpus_; ++r) {
                    const int g = (r + il - 1) % n_gpus_;
                    seeds[r] = std::move(ranked[g]);
                }
            } else if (mixed_arena_) {
                const int* schedule = il >= matry_deep_min_il_ ? matry_deep_sched_ : matry_sched_;
                auto value = k31_mixed_arena::demand(schedule, decode_top_k_, tier_b_stripes_,
                    il >= std::min(matry_deep_min_il_, 74) || force_exact_decode_ || matry_draft_only_);
                if (direct_full_seed_plan()) value.prefix = 0;
                seeds = k31_mixed_arena::pack(raw_decode_counts_[il], 616, budgets, tier_b_stripes_, value);
                if (hetero_interleave_) k31_seed_interleave::mixed(seeds, raw_decode_counts_[il], tier_b_stripes_);
            }
            for (int r = 0; r < n_gpus_; ++r) {
                const int g = (r + il - 1) % n_gpus_;
                auto& ctx = gpus_[g];
                ctx.layer_beg[il] = cursors[g];
                if (mixed_arena_) {
                    for (const auto& seed : seeds[r]) {
                        ctx.slot_seeds.push_back(seed.expert);
                        ctx.slot_widths.push_back(seed.stripes);
                    }
                    cursors[g] += int(seeds[r].size());
                } else {
                    cursors[g] += budgets[r] / 12;
                }
                ctx.layer_end[il] = cursors[g];
                if (slot_plan.on) {
                    // Prefix slots can outnumber full records. Check logical ranges and physical stripes.
                    const int beg = ctx.layer_beg[il], end = ctx.layer_end[il];
                    int stripes = 0;
                    for (const auto& seed : seeds[r]) stripes += seed.stripes;
                    if (beg != ctx.layer_end[il - 1] || end < beg || size_t(end) != ctx.slot_widths.size() ||
                        size_t(end) != ctx.slot_seeds.size() || stripes > stripe_budget(g, il)) {
                        fprintf(stderr, "[K31-Strata FATAL] %s CUDA%d invalid layer %d partition\n",
                                hso::kEnvName, g, il);
                        std::abort();
                    }
                }
            }
        }

        for (int g = 0; g < n_gpus_; ++g) {
            auto& ctx = gpus_[g];
            K31_CUDA_CHECK(cudaSetDevice(ctx.dev_id));
            const int cur_s = cursors[g];
            const size_t stage_b = size_t(K31_STAGING_SLOTS) * K31_EXP_BYTES;
            ctx.n_cache_slots = cur_s;
            ctx.slot_il.assign(cur_s, -1);
            ctx.slot_exp.assign(cur_s, -1);
            size_t hot_bytes = size_t(cur_s) * K31_EXP_BYTES;
            size_t arena_bytes = hot_bytes + stage_b;
            if (mixed_arena_) {
                auto layout = k31_mixed_arena::layout(ctx.slot_widths, K31_STRIPE_BYTES, K31_STAGING_SLOTS);
                hot_bytes = layout.hot_bytes;
                arena_bytes = layout.arena_bytes;
                ctx.slot_byte_offsets = std::move(layout.offsets);
                const size_t offset_bytes = ctx.slot_byte_offsets.size() * sizeof(uint64_t);
                K31_CUDA_CHECK(cudaMalloc(&ctx.d_slot_byte_offsets, offset_bytes));
                K31_CUDA_CHECK(cudaMemcpy(ctx.d_slot_byte_offsets, ctx.slot_byte_offsets.data(),
                                          offset_bytes, cudaMemcpyHostToDevice));
                fprintf(stderr, "[K31-Strata] GPU %d mixed arena: uniform_slots=%d full_slots=%zu "
                                "prefix_slots=%zu prefix_stripes=%d hot_bytes=%zu\n",
                        g, full_slots_by_rank[g], size_t(std::count(ctx.slot_widths.begin(), ctx.slot_widths.end(), 12)),
                        size_t(std::count(ctx.slot_widths.begin(), ctx.slot_widths.end(), tier_b_stripes_)),
                        tier_b_stripes_, hot_bytes);
            }
            total_slots_all += ctx.n_cache_slots;
            total_hot_bytes += hot_bytes;
            if (fixed_arena_bytes_) {
                const size_t full_budget_bytes = size_t(full_slots_by_rank[g]) * K31_EXP_BYTES + stage_b;
                GGML_ASSERT(arena_bytes <= full_budget_bytes);
                arena_bytes = full_budget_bytes;
            }
            K31_CUDA_CHECK(cudaMalloc(&ctx.d_arena, arena_bytes));
            if (slot_plan.on) {
                // Include offset storage and allocator rounding in the actual free-floor check.
                size_t remaining = 0, total = 0;
                K31_CUDA_CHECK(cudaMemGetInfo(&remaining, &total));
                if (remaining < (size_t(hso::kFloorMiB) << 20)) {
                    fprintf(stderr, "[K31-Strata FATAL] %s CUDA%d below 512 MiB after arena allocation\n",
                            hso::kEnvName, g);
                    std::abort();
                }
            }
            ctx.d_raw_stage = ctx.d_arena + hot_bytes;
            bind_hot(ctx,hot_bytes,variant);
            if (demand_trace_) calibrate_trace_local_copy(ctx, g);
            if (fixed_arena_bytes_ || straggler_pack_) {
                fprintf(stderr, "[WP6-S1] CUDA%d frozen=%d slot_budget=%d hot_bytes=%zu allocated_bytes=%zu\n",
                        g, int(straggler_pack_), full_slots_by_rank[g], hot_bytes, arena_bytes);
            }

            fprintf(stderr, "[K31-Strata v10] GPU %d: %d unified IMMA cache slots + %d staging (~%d/layer, %.2f GiB VRAM)\n",
                    g, ctx.n_cache_slots, K31_STAGING_SLOTS, ctx.n_cache_slots / K31_MOE_LAYERS,
                    double(hot_bytes) / (1ULL << 30));
        }
        if (slot_plan.on) {
            int planned = 0;
            for (int slots : full_slots_by_rank) planned += slots;
            std::string bands;
            for (int i = 0; i < slot_plan.bands; ++i) {
                if (i) bands += ',';
                bands += std::to_string(slot_plan.band_len[i]);
            }
            fprintf(stderr, "[K31-Strata HETERO-SLOTS] active=1 total_slots=%d bands=%s packed_slots=%zu\n",
                    planned, bands.c_str(), total_slots_all);
        }
        pin_read_only_supported_ = true;
        for (const auto& ctx : gpus_) {
            int supported = 0;
            if (cudaDeviceGetAttribute(&supported, cudaDevAttrHostRegisterReadOnlySupported, ctx.dev_id) != cudaSuccess) {
                cudaGetLastError();
            }
            pin_read_only_supported_ &= supported != 0;
            fprintf(stderr, "[K31-Strata v12] CUDA%d host read-only registration support=%d\n", ctx.dev_id, supported);
        }
        const char* dma_mode = std::getenv("K31_STRATA_DMA_MODE");
        sm_dma_ = dma_mode && std::strcmp(dma_mode, "sm_uint4") == 0;
        auto_dma_ = dma_mode && std::strcmp(dma_mode, "auto") == 0;
        auto_sm_max_stripes_ = env_int("K31_STRATA_AUTO_SM_MAX_STRIPES", 6, 1, 12);
        coalesce_seams_ = env_int("K31_STRATA_COALESCE_SEAMS", 0, 0, 1) != 0;
        if (dma_mode && !sm_dma_ && !auto_dma_ && std::strcmp(dma_mode, "ce") != 0) {
            fprintf(stderr, "[K31-Strata FATAL] K31_STRATA_DMA_MODE must be ce, sm_uint4 or auto\n");
            std::abort();
        }
        fprintf(stderr, "[K31-Strata v12] Demand DMA mode: %s (coalesce=%d auto_sm_max_stripes=%d)\n",
                auto_dma_ ? "auto" : sm_dma_ ? "sm_uint4" : "ce", coalesce_seams_, auto_sm_max_stripes_);
        calibrate_h2d();
        if (gpu_experts_only_) {
            if (n_gpus_ == 0) {
                fprintf(stderr, "[K31-Strata FATAL] K31_STRATA_GPU_EXPERTS_ONLY=1 needs at least one GPU\n");
                std::abort();
            }
            fprintf(stderr, "[K31-Strata PIN] experts on GPU only: the CPU teams take no expert in decode or prefill\n");
        }
        if (pin_placement_) {
            const char* table = std::getenv("K31_STRATA_H2D_CALIBRATION");
            fprintf(stderr, "[K31-Strata PIN] CPU share fixed at %.3f; copy calibration %s; slot counts %s\n", cpu_share_,
                    table && *table ? "saved" : "MEASURED AT THIS START (set K31_STRATA_H2D_CALIBRATION=<file>)",
                    slot_plan.on ? "heterogeneous" : fixed_arena_bytes_ ? "frozen" : "FOLLOW FREE VRAM (set K31_STRATA_MATCH_ARENA_BYTES=1)");
        }
        K31_CUDA_CHECK(cudaSetDevice(prev_dev));
        fprintf(stderr,
                "[K31-Strata v10] Initialized %d GPUs (%zu fair-quota IMMA slots = %.2f GiB VRAM, ~%zu hot experts/layer) | "
                "SwizzleHost=%d + UnifiedArena + SpinPool=%d Zen3 cores (pdep=%d, auto_share=%d, max_prefill=%d, prior=%.3f)\n",
                n_gpus_, total_slots_all, (double)total_hot_bytes / (1024.0 * 1024.0 * 1024.0),
                total_slots_all / 92, (int)swizzle_host_, cpu_threads_, (int)has_fast_pdep_, (int)auto_share_, max_prefill_tok_, route_prior_);
    }
};

extern "C" bool k31_strata_is_enabled(
    const ggml_tensor * gate_exps,
    const ggml_tensor * up_exps,
    const ggml_tensor * down_exps) {
    static const int enabled = []() {
        const char* s = std::getenv("K31_STRATA_MOE");
        return (s && std::atoi(s) != 0) ? 1 : 0;
    }();
    if (!enabled || !gate_exps || !up_exps || !down_exps) return false;
    return gate_exps->type == GGML_TYPE_IQ2_XXS &&
           up_exps->type   == GGML_TYPE_IQ2_XXS &&
           down_exps->type == GGML_TYPE_IQ2_XXS &&
           gate_exps->ne[0] == K31_DIM   && gate_exps->ne[1] == K31_INTER &&
           up_exps->ne[0]   == K31_DIM   && up_exps->ne[1]   == K31_INTER &&
           down_exps->ne[0] == K31_INTER && down_exps->ne[1] == K31_DIM   &&
           gate_exps->ne[2] == up_exps->ne[2] &&
           gate_exps->ne[2] == down_exps->ne[2] &&
           gate_exps->ne[2] > 0 && gate_exps->ne[2] <= K31_MAX_EXPS;
}

extern "C" void k31_strata_moe_custom_op(
    ggml_tensor       * dst,
    const ggml_tensor * routed_in,
    const ggml_tensor * logits,
    const ggml_tensor * exp_probs_b,
    int                 ith,
    int                 nth,
    void              * userdata) {
    (void)nth;
    if (ith != 0) return;
    const auto* args = static_cast<const k31_strata_layer_args*>(userdata);
    const ggml_tensor * probe_id_t  = (exp_probs_b && exp_probs_b->ne[0] == 7168) ? exp_probs_b : nullptr;
    const ggml_tensor * bias_tensor = (exp_probs_b && !probe_id_t) ? exp_probs_b : (args ? args->exp_probs_b : nullptr);
    if (!args || (args->abi_magic != K31_STRATA_ABI_MAGIC_V10 && args->abi_magic != K31_STRATA_ABI_MAGIC_V12_PROMPT) ||
        !dst || !routed_in || !logits ||
        args->il < 0 || args->il >= K31_MAX_LAYERS ||
        args->n_expert <= 0 || args->n_expert > K31_MAX_EXPS ||
        args->n_expert_used <= 0 || args->n_expert_used > 32 || args->n_expert_used > args->n_expert ||
        routed_in->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(routed_in) || !ggml_is_contiguous(logits) || !ggml_is_contiguous(dst) ||
        (bias_tensor && (bias_tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias_tensor)))) {
        fprintf(stderr, "[K31-Strata FATAL] ABI invariant violation at il=%d\n", args ? args->il : -1);
        std::abort();
    }

    const int total_tok = (int)routed_in->ne[1];
    if (total_tok <= 0) return;

    const float* x_in  = (const float*)routed_in->data;
    const float* l_in  = (const float*)logits->data;
    const float* b_in  = K31StrataRuntime::instance().get_or_load_layer_bias(args->il, bias_tensor, args->n_expert);
    float*       y_out = (float*)dst->data;

    const bool multi_seq = (logits->ne[2] > 1 && (int)(logits->ne[1] * logits->ne[2]) == total_tok);
    const int  n_seq_tok = multi_seq ? (int)logits->ne[1] : total_tok;
    const int  n_seqs    = multi_seq ? (int)logits->ne[2] : 1;

    if (total_tok <= K31_MAX_TOK || K31StrataRuntime::instance().num_gpus() == 0) {
        if (multi_seq) {
            for (int s = 0; s < n_seqs; ++s) {
                const int off = s * n_seq_tok;
                for (int c0 = 0; c0 < n_seq_tok; c0 += K31_MAX_TOK) {
                    const int clen = std::min(K31_MAX_TOK, n_seq_tok - c0);
                    K31StrataRuntime::instance().forward_chunk(
                        *args,
                        x_in + (size_t)(off + c0) * K31_DIM,
                        l_in + (size_t)(off + c0) * args->n_expert,
                        b_in,
                        clen,
                        y_out + (size_t)(off + c0) * K31_DIM,
                        n_seq_tok,
                        off + c0,
                        /*force_exact=*/true);
                }
            }
        } else if (total_tok <= K31_MAX_TOK) {
            K31StrataRuntime::instance().forward_chunk(*args, x_in, l_in, b_in, total_tok, y_out, n_seq_tok, 0, false);
        } else {
            for (int c0 = 0; c0 < total_tok; c0 += K31_MAX_TOK) {
                const int clen = std::min(K31_MAX_TOK, total_tok - c0);
                K31StrataRuntime::instance().forward_chunk(
                    *args,
                    x_in + (size_t)c0 * K31_DIM,
                    l_in + (size_t)c0 * args->n_expert,
                    b_in,
                    clen,
                    y_out + (size_t)c0 * K31_DIM,
                    total_tok,
                    c0,
                    /*force_exact=*/true);
            }
        }
        return;
    }

    K31StrataRuntime::instance().forward_prefill_grouped(*args, x_in, l_in, b_in, total_tok, y_out,
                                                         false, -1, nullptr, 1, nullptr, nullptr, nullptr,
                                                         /*force_exact=*/multi_seq);
}

extern "C" bool k31_strata_moe_cuda_op(
    int           owner_dev,
    void        * owner_stream,
    ggml_tensor * dst) {
    if (!dst) return false;
    return K31StrataRuntime::instance().forward_cuda(owner_dev, static_cast<cudaStream_t>(owner_stream), dst);
}

extern "C" bool k31_strata_moe_cuda_tp_op(
    int                  n_ranks,
    const int          * phys_devs,
    void * const       * streams,
    ggml_tensor * const* dsts) {
    if (n_ranks <= 0 || n_ranks > 8 || !phys_devs || !streams || !dsts) return false;
    cudaStream_t cstreams[8] = {nullptr};
    for (int r = 0; r < n_ranks; ++r) {
        cstreams[r] = static_cast<cudaStream_t>(streams[r]);
    }
    return K31StrataRuntime::instance().forward_cuda_tp(n_ranks, phys_devs, cstreams, dsts);
}

extern "C" uint64_t k31_strata_get_prof_calls(void) {
    return K31StrataRuntime::instance().prof_calls();
}

extern "C" void k31_strata_reset_for_test(void) {
    K31StrataRuntime::instance().reset_for_test();
}

extern "C" void k31_strata_reload_knobs_for_test(void) {
    K31StrataRuntime::instance().reload_knobs_for_test();
}

extern "C" int k31_strata_last_cpu_misses_for_test(void) {
    return K31StrataRuntime::instance().last_cpu_misses();
}

extern "C" int k31_strata_last_gpu_misses_for_test(void) {
    return K31StrataRuntime::instance().last_gpu_misses();
}
