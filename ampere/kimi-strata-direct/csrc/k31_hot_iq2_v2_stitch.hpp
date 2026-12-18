#pragma once
#include "k31_hot_iq2_v2_cpu.hpp"
#ifdef __CUDACC__
#include "k31_hot_iq2_v2.cuh"
#endif

namespace k31_hot_v2::stitch {

// One owner per GpuWorkerCtx, like its stream and decode metadata. Only bind
// may allocate. Snapshot the hot part of the arena, excluding staging/slack.
struct Slot {
    size_t offset;
    int capacity;
    uint64_t seen;
};

struct Batch {
    bool matry_iq2;
    int w, count, active_terms;  // global top-K bounds hot + cold + CPU per token
    float beta, linear;
    const int *ids, *limits, *widths;
    const float* weights;
};

struct Rank {
    uint64_t v2_hits = 0, v2_fallbacks = 0;
    unsigned v2_error_mask = 0;
    static constexpr unsigned clamp = 32, launch_error = 64;
    int sms = 0;
    Buffers buffers{};
    std::vector<Slot> slots;
    uint64_t epoch = 0;

    bool bind(int enable, int major, int minor, int sm_count, const Buffers& b,
              int count, View<const int> widths = {}, View<const uint64_t> offsets = {}) {
        sms = 0;
        if (enable != 1 || major != 8 || minor != 6 || sm_count < 1 || sm_count > INT32_MAX/8 ||
            count < 1 || size_t(count) > b.arena.n/stripe) return false;
        Ranges r{};
        constexpr size_t cells = 8*dim, routes = 8*max_batch;
        const bool mixed = widths.p != nullptr;
        if (mixed != (offsets.p != nullptr) ||
            !r.add(widths,count,alignof(int),true) || !r.add(offsets,count,8,true) ||
            !r.add(b.arena,stripe,16) || !r.add(b.xq,cells,4) || !r.add(b.xd,8*blocks) ||
            !r.add(b.hq,routes*inter,4) || !r.add(b.hd,routes*stripes) || !r.add(b.error,1) ||
            (b.fixed.p ? (b.out.p || b.out.n || !r.add(b.fixed,cells+1))
                       : (b.fixed.n || !r.add(b.out,cells)))) return false;

        slots.resize(count);
        size_t cursor = 0;
        // Same two physical tiers as k31_mixed_arena::layout. Check every
        // interval once, including slots not selected by the current layer.
        for (bool full : {true,false}) {
            for (int i=0; i<count; ++i) {
                const int n = mixed ? widths.p[i] : stripes;
                if ((n == stripes) != full) continue;
                if (n < 1 || n > stripes || (mixed && offsets.p[i] != cursor) ||
                    size_t(n)*stripe > b.arena.n-cursor) return false;
                slots[i] = {cursor,n,0};
                cursor += size_t(n)*stripe;
            }
        }
        if (cursor != b.arena.n) return false;
        buffers = b;
        sms = sm_count;
        return true;
    }

    bool plan(const Batch& a, Plan& p) {
        if (!sms || !a.matry_iq2 || v2_error_mask || a.w < 1 || a.w > 8 ||
            a.active_terms < 1 || a.active_terms > k31_exact_sum::kMaxTermsWithoutOverflow ||
            a.count < 1 || a.count > max_batch || !std::isfinite(a.beta) || a.beta <= 0 ||
            !std::isfinite(a.linear) || a.linear < 0) return false;
        Ranges r{};
        const size_t n=a.count;
        if (!r.add(View<const int>{a.ids,n},n) ||
            !r.add(View<const float>{a.weights,n*a.w},n*a.w) ||
            !r.add(View<const int>{a.limits,a.limits?n:0},n,4,true) ||
            !r.add(View<const int>{a.widths,a.widths?n*a.w:0},n*a.w,4,true)) return false;

        if (!++epoch) {
            for (auto& s : slots) s.seen = 0;
            ++epoch;
        }
        int terms[8]{};
        for (int i=0; i<a.count; ++i) {
            const int id = a.ids[i];
            if (id < 0 || size_t(id) >= slots.size()) return false;
            auto& s = slots[id];
            if (s.seen == epoch) return false;
            s.seen = epoch;
            Route& x = p.routes[i];
            x.offset = s.offset;
            x.limit = a.limits ? a.limits[i] : stripes;
            if (x.limit < 1 || x.limit > s.capacity) return false;
            for (int t=0; t<a.w; ++t) {
                const int j = i*a.w+t;
                const float wt = a.weights[j];
                const int width = a.widths ? a.widths[j] : x.limit;
                if (!std::isfinite(wt) || width < 0 || width > stripes ||
                    (wt && (!width || ++terms[t] > a.active_terms))) return false;
                x.src[t] = wt ? t : -1;
                x.width[t] = wt ? std::min(width,x.limit) : 0;
                x.weight[t] = wt;
            }
        }
        p.w = p.tokens = a.w;
        p.count = a.count;
        p.beta = a.beta;
        p.linear = a.linear;
        p.arena = buffers.arena.p;
        p.xq = buffers.xq.p;
        p.xd = buffers.xd.p;
        p.hq = buffers.hq.p;
        p.hd = buffers.hd.p;
        p.out = buffers.out.p;
        p.fixed = buffers.fixed.p;
        p.error = buffers.error.p;
        return true;
    }

    // Exactly one outcome for each hot rank, including rejected plans.
    bool finish(bool attempted, unsigned mask, bool clamped) {
        if (attempted) v2_error_mask |= mask | (clamped ? clamp : 0u);
        if (attempted && !v2_error_mask) { ++v2_hits; return true; }
        ++v2_fallbacks;
        return false;
    }
};

#ifdef __CUDACC__
// Caller owns the shared rank clear and checks the error word after fan-in.
inline cudaError_t enqueue(const Plan& p, int sms, cudaStream_t stream) {
    switch (p.w) {
#define K31_HOT_CASE(W) case W: return device::dispatch<W>(p,sms,stream)
        K31_HOT_CASE(1); K31_HOT_CASE(2); K31_HOT_CASE(3); K31_HOT_CASE(4);
        K31_HOT_CASE(5); K31_HOT_CASE(6); K31_HOT_CASE(7); K31_HOT_CASE(8);
#undef K31_HOT_CASE
        default: return cudaErrorInvalidValue;
    }
}
#endif
} // namespace k31_hot_v2::stitch
