// Kimi K3.1 fungible variable-stride mixed VRAM arena: band-partitioned offset tables, staging
// sized to the schedule's largest record, a logical membership mask held apart from slot
// ownership, and a same-band dynamic cache.
//
// Header-only C++17, host only. NOTHING INCLUDES THIS FILE: it is default off by construction
// and changes no serving path. It includes, read-only, k31_mixed_scheduler.hpp (placement, plans,
// settlement) and k31_mxfp4_down.cuh (OverlapStageRing). It allocates no card memory: an "arena"
// here is offset tables, and in the host tests a plain buffer of the same shape.
//
// What it holds:
//   1. card_budget():   signed bytes free on each card after the hot pools and the staging zone,
//                       with no clamp; the same arithmetic as review/kimi-k1-depth-budget
//   2. place_frozen():  k31_mixed_sched::place() on slot strides, variable or fixed
//   3. build_layout():  for each rank three contiguous band pools, every slot on a 256 B grid at
//                       its own band's stride (slot_byte_offsets, band_pool_ranges)
//   4. LogicalMask:     one bit a (layer, expert), the routing membership. No function below
//                       takes it other than by const reference.
//   5. SameBandCache:   who holds which slot. Frozen slots never change. A dynamic slot is
//                       replaced only by a record of the same band, so no slot ever changes size
//                       and no offset ever moves. Tickets give O(1) cancel.
//   6. Staging:         each rank's two-buffer OverlapStageRing at exactly max_record_B
//   7. rank_timeline(), replay_timeline(): the scheduler's two-buffer timeline of a planned
//                       layer, driven through the sized ring event by event
//   8. execute_layer(): a planned layer run by real threads through the sized rings, with
//                       cancellation that leaves every ring empty and reusable
//
// Labels used by the review package for everything derived from this file:
//   (A) proposed synthetic model.
//   (B) installed engine arithmetic (unverified against installed binary): the 256 B grid, the
//       32 staging slots, the 512 MiB card floor and the ring, all read from source text.
//   (C) measured device evidence: none.
#pragma once

#include "k31_mixed_scheduler.hpp"
#include "k31_mxfp4_down.cuh"

#include <memory>
#include <tuple>

namespace k31_mixed_vram {

namespace sched = k31_mixed_sched;
using Ring = k31_mxfp4_down::OverlapStageRing;
using sched::kBands;
using sched::kLayers;
using sched::kRanks;

constexpr uint64_t kSlotAlign = 256;                              // (B) the arena's slot grid
constexpr int64_t kCardFloorB = 512ll << 20;                      // (B) card free floor, every rank
constexpr int kEngineStagingSlots = k31_mxfp4_down::kStagingSlots; // (B) 32
constexpr int kRingBuffers = 2;                                   // (B) OverlapStageRing
constexpr uint32_t kMaxSlotsPerPool = 1u << 20;
constexpr int64_t kMaxCardBytes = 1ll << 40;
constexpr int kWindow = 16;                                       // slots one admission may examine
static_assert(kEngineStagingSlots == 32, "staging slots a rank");

inline uint64_t stride_of(uint64_t record_B) { return (record_B + kSlotAlign - 1) & ~(kSlotAlign - 1); }

// ---------------------------------------------------------------------------------------------
// 1. Card bytes. `headroom_B` is what a card has above trunk, key-value state, activations and
//    the staging zone of the uniform engine (32 slots of base_stage_record_B), floor included.
struct CardSpec {
    int64_t headroom_B[kRanks] = {0, 0, 0, 0};
    uint64_t base_stage_record_B = 0;
    int stage_slots = kEngineStagingSlots;     // device staging slots a rank, each of the largest record
    int64_t floor_B = kCardFloorB;
};
struct CardBudget {
    uint64_t stage_delta_B = 0;                // bytes a rank's staging zone grows by
    int64_t hot_capacity_B[kRanks] = {0, 0, 0, 0};     // headroom - floor - stage_delta; may be negative
    int64_t hot_B[kRanks] = {0, 0, 0, 0};              // bytes given to hot records
    int64_t card_free_after_B[kRanks] = {0, 0, 0, 0};  // headroom - hot - stage_delta; SIGNED, never clamped
    uint64_t max_record_slots[kRanks] = {0, 0, 0, 0};  // slots a rank has when every slot is max_record_B
    bool floor_ok = false;
    const char* refused = nullptr;
};

inline bool valid_card(const CardSpec& c, const char** why) {
    for (int64_t h : c.headroom_B)
        if (h < -kMaxCardBytes || h > kMaxCardBytes) { *why = "a card's headroom is outside +-2^40 bytes"; return false; }
    if (c.base_stage_record_B == 0 || c.base_stage_record_B > sched::kMaxRecordBytes) { *why = "the base staging record must have between 1 and 2^32 bytes"; return false; }
    if (c.stage_slots < kRingBuffers || c.stage_slots > kEngineStagingSlots) { *why = "device staging slots must be between 2 and 32"; return false; }
    if (c.floor_B < 0 || c.floor_B > kMaxCardBytes) { *why = "the card floor is outside 0..2^40 bytes"; return false; }
    return true;
}

// fixed_hot_B == nullptr: the hot pools take what is left above the floor (never less than 0).
// fixed_hot_B given: the hot pools keep those bytes whatever the staging zone needs.
inline CardBudget card_budget(const CardSpec& c, uint64_t max_record_B, const uint64_t* fixed_hot_B = nullptr) {
    CardBudget b;
    const char* why = nullptr;
    if (!valid_card(c, &why)) { b.refused = why; return b; }
    if (max_record_B == 0 || max_record_B > sched::kMaxRecordBytes) { b.refused = "the largest record must have between 1 and 2^32 bytes"; return b; }
    b.stage_delta_B = uint64_t(c.stage_slots) * (max_record_B > c.base_stage_record_B ? max_record_B - c.base_stage_record_B : 0);
    b.floor_ok = true;
    for (int r = 0; r < kRanks; ++r) {
        if (fixed_hot_B && fixed_hot_B[r] > uint64_t(kMaxCardBytes)) { b = CardBudget(); b.refused = "a fixed hot pool is above 2^40 bytes"; return b; }
        b.hot_capacity_B[r] = c.headroom_B[r] - c.floor_B - int64_t(b.stage_delta_B);
        b.hot_B[r] = fixed_hot_B ? int64_t(fixed_hot_B[r]) : (b.hot_capacity_B[r] > 0 ? b.hot_capacity_B[r] : 0);
        b.card_free_after_B[r] = c.headroom_B[r] - b.hot_B[r] - int64_t(b.stage_delta_B);
        b.max_record_slots[r] = uint64_t(b.hot_B[r]) / max_record_B;
        if (b.card_free_after_B[r] < c.floor_B) b.floor_ok = false;
    }
    if (!b.floor_ok) b.refused = "a card would have less than its floor free";
    return b;
}

// The depth budget prices a fixed-stride arena by the mean record: `slots` slots hold this many
// record bytes when every (layer, expert) is equally likely to be the one in a slot.
inline uint64_t mean_record_payload_B(uint64_t slots, uint64_t active_bank_B, int experts) {
    return slots * active_bank_B / (uint64_t(kLayers) * uint64_t(experts));   // slots < 2^20, bank < 2^40
}

// ---------------------------------------------------------------------------------------------
// 2. Placement of frozen records on slot strides.
using Profile = std::vector<std::vector<uint32_t>>;   // [layer-1][expert]

// "Global p*": the value of holding a record hot is the bytes its misses would move, so each
// count is weighted by its band's stride. place() then orders by (count * stride) / stride.
inline bool byte_weighted(const sched::Schedule& s, const Profile& counts, Profile* out, const char** why) {
    if (!sched::valid_schedule(s, why)) return false;
    if (counts.size() != size_t(kLayers)) { *why = "the profile must have 92 layers"; return false; }
    uint64_t g = 0;
    for (uint64_t b : s.band_bytes) {
        uint64_t x = stride_of(b), y = g;
        while (y != 0) { const uint64_t t = x % y; x = y; y = t; }
        g = x;
    }
    Profile w(counts.size());
    for (int layer = 1; layer <= kLayers; ++layer) {
        const uint64_t unit = stride_of(sched::record_bytes(s, layer)) / g;
        const std::vector<uint32_t>& row = counts[size_t(layer - 1)];
        if (row.size() != size_t(s.experts)) { *why = "a profile layer does not have one count for every expert"; return false; }
        w[size_t(layer - 1)].resize(row.size());
        for (size_t i = 0; i < row.size(); ++i) {
            const uint64_t v = uint64_t(row[i]) * unit;
            if (v > UINT32_MAX) { *why = "a byte-weighted count does not fit 32 bits"; return false; }
            w[size_t(layer - 1)][i] = uint32_t(v);
        }
    }
    *out = std::move(w);
    return true;
}

inline sched::Schedule stride_schedule(const sched::Schedule& s, uint64_t max_record_B, bool fixed_stride) {
    sched::Schedule t = s;
    for (int b = 0; b < kBands; ++b) t.band_bytes[b] = stride_of(fixed_stride ? max_record_B : s.band_bytes[b]);
    return t;
}

// Frozen records for the bytes each rank has left after its dynamic slots. fixed_stride: every
// slot is max_record_B wide, as in the uniform engine's arena.
inline bool place_frozen(const sched::Schedule& s, uint64_t max_record_B, const CardSpec& card, const uint32_t dynamic[kRanks][kBands], const Profile& counts,
                         sched::PlacePolicy policy, bool fixed_stride, sched::Placement* out, const char** why) {
    if (!sched::valid_schedule(s, why)) return false;
    const CardBudget cb = card_budget(card, max_record_B);
    if (cb.refused) { *why = cb.refused; return false; }
    const sched::Schedule t = stride_schedule(s, max_record_B, fixed_stride);
    uint64_t budget[kRanks];
    for (int r = 0; r < kRanks; ++r) {
        uint64_t dyn = 0;
        for (int b = 0; b < kBands; ++b) {
            if (dynamic[r][b] > kMaxSlotsPerPool) { *why = "a pool has more than 2^20 dynamic slots"; return false; }
            dyn += uint64_t(dynamic[r][b]) * t.band_bytes[b];
        }
        if (dyn > uint64_t(cb.hot_B[r])) { *why = "the dynamic slots alone do not fit the rank"; return false; }
        budget[r] = uint64_t(cb.hot_B[r]) - dyn;
    }
    return sched::place(t, budget, counts, policy, out, why);
}

// ---------------------------------------------------------------------------------------------
// 3. The layout.
struct BandPool {
    uint64_t begin_B = 0, end_B = 0, stride_B = 0;
    uint32_t first_slot = 0, slots = 0, frozen = 0;   // slots [first_slot, first_slot + frozen) are frozen, the rest dynamic
};
struct RankLayout {
    BandPool pool[kBands];                     // band_pool_ranges
    std::vector<uint64_t> slot_byte_offsets;   // by slot, every one a multiple of 256
    uint64_t hot_B = 0;                        // bytes of the three pools
    uint64_t record_capacity_B = 0;            // record bytes the slots hold when full
    uint64_t padding_B = 0;                    // hot_B - record_capacity_B: grid rounding only, below 256 B a slot
    int64_t card_free_after_B = 0;             // signed
};
struct ArenaLayout {
    sched::Schedule schedule;                  // true record bytes
    uint64_t max_record_B = 0, stage_delta_B = 0;
    uint64_t ring_buffer_B = 0;                // each of a rank's two overlap buffers
    uint64_t h_raw_pinned_B = 0;               // host pinned fallback staging, all ranks: 4 * 32 * max_record_B
    RankLayout rank[kRanks];
    const char* refused = nullptr;
    int band_of_slot(int r, uint32_t slot) const { return slot < rank[r].pool[1].first_slot ? 0 : slot < rank[r].pool[2].first_slot ? 1 : 2; }
    uint32_t slots(int r) const { return rank[r].pool[2].first_slot + rank[r].pool[2].slots; }
};

// Returns false and sets refused when an argument is not valid or a card would end below its
// floor. On refusal the offset tables are empty; the signed card_free_after_B stays filled so
// that a report can show the breach.
inline bool build_layout(const sched::Schedule& s, uint64_t max_record_B, const uint32_t frozen[kRanks][kBands], const uint32_t dynamic[kRanks][kBands],
                         const CardSpec& card, ArenaLayout* out) {
    *out = ArenaLayout();
    const char* why = nullptr;
    if (!sched::valid_schedule(s, &why) || !valid_card(card, &why)) { out->refused = why; return false; }
    uint64_t largest = 0;
    for (uint64_t b : s.band_bytes) largest = std::max(largest, b);
    if (max_record_B < largest || max_record_B > sched::kMaxRecordBytes) { out->refused = "max_record_B is below the largest band record"; return false; }
    ArenaLayout L;
    L.schedule = s;
    L.max_record_B = max_record_B;
    L.stage_delta_B = uint64_t(card.stage_slots) * (max_record_B > card.base_stage_record_B ? max_record_B - card.base_stage_record_B : 0);
    L.ring_buffer_B = max_record_B;
    L.h_raw_pinned_B = uint64_t(kRanks) * uint64_t(kEngineStagingSlots) * max_record_B;
    bool floor_ok = true;
    for (int r = 0; r < kRanks; ++r) {
        RankLayout& R = L.rank[r];
        uint64_t at = 0;
        uint32_t slot = 0;
        for (int b = 0; b < kBands; ++b) {
            if (frozen[r][b] > kMaxSlotsPerPool || dynamic[r][b] > kMaxSlotsPerPool) { out->refused = "a pool has more than 2^20 slots"; return false; }
            BandPool& P = R.pool[b];
            P.stride_B = stride_of(s.band_bytes[b]);
            P.first_slot = slot;
            P.frozen = frozen[r][b];
            P.slots = frozen[r][b] + dynamic[r][b];
            P.begin_B = at;
            for (uint32_t i = 0; i < P.slots; ++i) R.slot_byte_offsets.push_back(at + uint64_t(i) * P.stride_B);
            at += uint64_t(P.slots) * P.stride_B;          // below 3 * 2^21 * 2^32
            P.end_B = at;
            slot += P.slots;
            R.record_capacity_B += uint64_t(P.slots) * s.band_bytes[b];
        }
        R.hot_B = at;
        R.padding_B = R.hot_B - R.record_capacity_B;
        if (R.hot_B > uint64_t(kMaxCardBytes)) { out->refused = "a rank's pools are above 2^40 bytes"; return false; }
        R.card_free_after_B = card.headroom_B[r] - int64_t(R.hot_B) - int64_t(L.stage_delta_B);
        if (R.card_free_after_B < card.floor_B) floor_ok = false;
    }
    if (!floor_ok) {
        for (RankLayout& R : L.rank) { R.slot_byte_offsets.clear(); for (BandPool& P : R.pool) P = BandPool(); }
        L.refused = "a card would have less than its floor free";
        *out = std::move(L);
        return false;
    }
    *out = std::move(L);
    return true;
}

// An independent second look at a layout: grid, strides, contiguous pools, no gap, no overlap.
inline bool verify_layout(const ArenaLayout& L, const char** why) {
    if (L.refused) { *why = "the layout was refused"; return false; }
    for (int r = 0; r < kRanks; ++r) {
        const RankLayout& R = L.rank[r];
        uint64_t at = 0;
        uint32_t slot = 0;
        for (int b = 0; b < kBands; ++b) {
            const BandPool& P = R.pool[b];
            if (P.stride_B != stride_of(L.schedule.band_bytes[b]) || P.stride_B % kSlotAlign != 0 || P.stride_B < L.schedule.band_bytes[b]) { *why = "a pool's stride is not its band's record on the 256 B grid"; return false; }
            if (P.begin_B != at || P.first_slot != slot || P.frozen > P.slots) { *why = "band pools are not contiguous"; return false; }
            for (uint32_t i = 0; i < P.slots; ++i, ++slot) {
                if (slot >= R.slot_byte_offsets.size() || R.slot_byte_offsets[slot] != at) { *why = "a slot is not where its pool and stride put it"; return false; }
                at += P.stride_B;
            }
            if (P.end_B != at) { *why = "a pool's range is not its slots"; return false; }
        }
        if (R.slot_byte_offsets.size() != slot || R.hot_B != at) { *why = "a rank's table is not its pools"; return false; }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// 4. The logical membership mask: bit (layer, expert) set means the expert is in that layer's
//    routing set. It is 7,084 B for 616 experts and 10,304 B for 896. Physical residency is
//    kept in SameBandCache and nowhere in this mask.
inline uint64_t logical_mask_bytes(int experts) { return (uint64_t(kLayers) * uint64_t(experts) + 7) / 8; }
static_assert((92ull * 616 + 7) / 8 == 7084 && (92ull * 896 + 7) / 8 == 10304, "mask sizes");

struct LogicalMask {
    int experts = 0;
    std::vector<uint8_t> bits;
    explicit LogicalMask(int n = 0, bool all = false) : experts(n), bits(size_t(n > 0 ? logical_mask_bytes(n) : 0), 0) {
        if (all)
            for (int key = 0; key < kLayers * n; ++key) bits[size_t(key) >> 3] = uint8_t(bits[size_t(key) >> 3] | (1u << (key & 7)));
    }
    bool test_key(int key) const { return (bits[size_t(key) >> 3] >> (key & 7)) & 1; }
    bool test(int layer, int expert) const { return test_key((layer - 1) * experts + expert); }
    void set(int layer, int expert, bool on) {
        const int key = (layer - 1) * experts + expert;
        if (on) bits[size_t(key) >> 3] = uint8_t(bits[size_t(key) >> 3] | (1u << (key & 7)));
        else bits[size_t(key) >> 3] = uint8_t(bits[size_t(key) >> 3] & ~(1u << (key & 7)));
    }
};

inline uint64_t bits_changed(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    uint64_t n = a.size() == b.size() ? 0 : 8 * uint64_t(std::max(a.size(), b.size()));
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += uint64_t(sched::popcount8(uint8_t(a[i] ^ b[i])));
    return n;
}

// ---------------------------------------------------------------------------------------------
// 5. Slot ownership and the same-band dynamic cache.
//    A FROZEN record has no cold record (the cold store leaves it out). A DYNAMIC slot holds a
//    copy of a record that the cold store also holds, so evicting it loses nothing and needs no
//    write-back. That is why every dynamic slot costs its bytes twice in host accounting, and
//    why the resident exclusion mask handed to the cold store is the frozen set and nothing else.
enum class SlotState : uint8_t { Empty = 0, Frozen = 1, Resident = 2, Loading = 3 };

struct SlotRef { int rank = -1; uint32_t slot = 0; };

struct Ticket {
    bool live = false, wrote = false;
    int rank = -1;
    uint32_t slot = 0;
    int32_t new_key = -1, old_key = -1;
    uint8_t old_freq = 0;
};

class SameBandCache {
public:
    // Seats every frozen record of `placement` in its rank's pool of its own band, in layer then
    // expert order. Refuses a placement that does not fill the layout's frozen slots exactly, or
    // that holds a record which is not a member of the logical mask.
    bool init(const ArenaLayout& layout, const sched::Placement& placement, const LogicalMask& members, const char** why, uint64_t window_uses = 0) {
        *this = SameBandCache();
        if (!verify_layout(layout, why)) return false;
        const int E = layout.schedule.experts;
        if (placement.experts != E || placement.owner.size() != size_t(kLayers) * size_t(E)) { *why = "the placement is not for this layout"; return false; }
        if (members.experts != E || members.bits.size() != logical_mask_bytes(E)) { *why = "the logical mask is not for this layout"; return false; }
        L_ = layout;
        experts_ = E;
        where_.assign(size_t(kLayers) * size_t(E), -1);
        ghost_.assign(size_t(kLayers) * size_t(E), 0);
        uint32_t seated[kRanks][kBands] = {};
        for (int r = 0; r < kRanks; ++r) {
            const size_t n = L_.slots(r);
            owner_[r].assign(n, -1); state_[r].assign(n, SlotState::Empty); freq_[r].assign(n, 0); pins_[r].assign(n, 0); protect_[r].assign(n, 0);
        }
        for (int key = 0; key < kLayers * E; ++key) {
            const int r = placement.owner[size_t(key)];
            if (r == -1) continue;
            const int band = sched::band_of(key / E + 1);
            if (r < 0 || r >= kRanks) { *why = "the placement names a rank that does not exist"; return false; }
            if (!members.test_key(key)) { *why = "a frozen record is not a member of the logical mask"; return false; }
            const BandPool& P = L_.rank[r].pool[band];
            if (seated[r][band] >= P.frozen) { *why = "the placement has more records than the layout has frozen slots"; return false; }
            const uint32_t slot = P.first_slot + seated[r][band]++;
            owner_[r][slot] = key; state_[r][slot] = SlotState::Frozen;
            where_[size_t(key)] = pack(r, slot);
        }
        for (int r = 0; r < kRanks; ++r)
            for (int b = 0; b < kBands; ++b)
                if (seated[r][b] != L_.rank[r].pool[b].frozen) { *why = "the placement does not fill the layout's frozen slots"; return false; }
        frozen_digest_ = digest(true);
        window_ = window_uses ? window_uses : 4 * uint64_t(kLayers) * uint64_t(E);
        if (window_ < uint64_t(kLayers) * uint64_t(E)) { *why = "the ageing window is shorter than the tables it ages"; return false; }
        ready_ = true;
        return true;
    }

    const ArenaLayout& layout() const { return L_; }
    int key_of(int layer, int expert) const { return (layer - 1) * experts_ + expert; }
    bool valid_id(int layer, int expert) const { return ready_ && layer >= 1 && layer <= kLayers && expert >= 0 && expert < experts_; }

    // Where a record is now, or false. Does not count as a use.
    bool find(int layer, int expert, SlotRef* out) const {
        if (!valid_id(layer, expert)) return false;
        const int32_t w = where_[size_t(key_of(layer, expert))];
        if (w < 0) return false;
        out->rank = w >> 24; out->slot = uint32_t(w & 0xFFFFFF);
        return true;
    }
    bool is_frozen(int layer, int expert) const {
        SlotRef ref;
        return find(layer, expert, &ref) && state_[ref.rank][ref.slot] == SlotState::Frozen;
    }
    // A use of a record by a call: a hit raises the slot's count, a miss raises the record's
    // own count, which is what later lets it displace a colder slot of its band.
    bool touch(int layer, int expert, SlotRef* out) {
        if (!valid_id(layer, expert)) return false;
        const int key = key_of(layer, expert);
        if (++touches_ >= window_) age();
        if (find(layer, expert, out)) {
            uint8_t& f = freq_[out->rank][out->slot];
            if (f != UINT8_MAX) ++f;
            return true;
        }
        if (ghost_[size_t(key)] != UINT8_MAX) ++ghost_[size_t(key)];
        return false;
    }
    bool pin(const SlotRef& ref) {
        if (!valid_ref(ref) || state_[ref.rank][ref.slot] == SlotState::Empty || state_[ref.rank][ref.slot] == SlotState::Loading || pins_[ref.rank][ref.slot] == UINT16_MAX) return false;
        ++pins_[ref.rank][ref.slot];
        return true;
    }
    bool unpin(const SlotRef& ref) {
        if (!valid_ref(ref) || pins_[ref.rank][ref.slot] == 0) return false;
        --pins_[ref.rank][ref.slot];
        return true;
    }
    // A prefetch names a resident record the next calls will need: it cannot be a victim while
    // the epoch is at or below `until_epoch`.
    bool protect(int layer, int expert, uint32_t until_epoch) {
        SlotRef ref;
        if (!find(layer, expert, &ref)) return false;
        protect_[ref.rank][ref.slot] = std::max(protect_[ref.rank][ref.slot], until_epoch);
        return true;
    }

    // Asks for a dynamic slot of `rank` in the band of `layer`. Examines at most kWindow slots
    // from the pool's hand: an empty slot is taken at once; otherwise the least used slot that
    // is neither pinned, protected nor loading is the victim. The record is admitted only when
    // it was missed more often than the victim was used, both counted over the ageing window, so
    // a record used once cannot displace one in use, and equal use never swaps two records.
    // Returns false with a reason and no change of ownership when nothing is admitted.
    bool begin_admit(int rank, int layer, int expert, uint32_t epoch, Ticket* t, const char** why) {
        *t = Ticket();
        if (!valid_id(layer, expert) || rank < 0 || rank >= kRanks) { *why = "no such rank, layer or expert"; return false; }
        const int key = key_of(layer, expert), band = sched::band_of(layer);
        if (where_[size_t(key)] >= 0) { *why = "the record is already resident"; return false; }
        if (loading_.size() > 0 && std::find(loading_.begin(), loading_.end(), key) != loading_.end()) { *why = "the record is already being loaded"; return false; }
        const BandPool& P = L_.rank[rank].pool[band];
        const uint32_t dyn = P.slots - P.frozen;
        if (dyn == 0) { *why = "the rank has no dynamic slot in this band"; return false; }
        uint32_t& hand = hand_[rank][band];
        const uint32_t look = std::min<uint32_t>(dyn, uint32_t(kWindow));
        int64_t best = -1;
        bool empty = false;
        for (uint32_t i = 0; i < look && !empty; ++i) {
            const uint32_t slot = P.first_slot + P.frozen + (hand + i) % dyn;
            const SlotState st = state_[rank][slot];
            if (st == SlotState::Empty) { best = slot; empty = true; break; }
            if (st != SlotState::Resident) continue;
            const bool held = pins_[rank][slot] != 0 || protect_[rank][slot] >= epoch;
            if (!held && (best < 0 || freq_[rank][slot] < freq_[rank][size_t(best)])) best = slot;
        }
        hand = (hand + look) % dyn;
        if (best < 0) { *why = "every slot in the window is pinned, protected or loading"; return false; }
        const uint32_t slot = uint32_t(best);
        if (!empty && ghost_[size_t(key)] <= freq_[rank][slot]) { *why = "the record is not used more than the slot it would take"; return false; }
        t->live = true; t->rank = rank; t->slot = slot; t->new_key = key;
        t->old_key = empty ? -1 : owner_[rank][slot];
        t->old_freq = freq_[rank][slot];
        if (t->old_key >= 0) where_[size_t(t->old_key)] = -1;          // the old record is cold again: its cold record never left
        owner_[rank][slot] = key; state_[rank][slot] = SlotState::Loading; freq_[rank][slot] = 0; protect_[rank][slot] = 0;
        loading_.push_back(key);
        ++admits_begun_;
        return true;
    }
    // Call before the first byte of the new record is written into the slot.
    void mark_written(Ticket* t) { if (t->live) t->wrote = true; }
    bool commit_admit(Ticket* t) {
        if (!live(*t)) return false;
        state_[t->rank][t->slot] = SlotState::Resident;
        freq_[t->rank][t->slot] = ghost_[size_t(t->new_key)];
        ghost_[size_t(t->new_key)] = 0;
        if (t->old_key >= 0) ghost_[size_t(t->old_key)] = t->old_freq;   // the evicted record keeps its count: it competes again on equal terms
        where_[size_t(t->new_key)] = pack(t->rank, t->slot);
        done(t);
        ++admits_committed_;
        return true;
    }
    // O(1). Before any byte was written the old record is put back exactly as it was. After a
    // byte was written the slot is left empty: its old content is gone, and both records are
    // still whole in the cold store.
    bool cancel_admit(Ticket* t) {
        if (!live(*t)) return false;
        if (!t->wrote && t->old_key >= 0) {
            owner_[t->rank][t->slot] = t->old_key; state_[t->rank][t->slot] = SlotState::Resident; freq_[t->rank][t->slot] = t->old_freq;
            where_[size_t(t->old_key)] = pack(t->rank, t->slot);
            ++rollbacks_;
        } else {
            owner_[t->rank][t->slot] = -1; state_[t->rank][t->slot] = SlotState::Empty; freq_[t->rank][t->slot] = 0;
            if (t->old_key >= 0) ghost_[size_t(t->old_key)] = t->old_freq;
            ++invalidations_;
        }
        done(t);
        return true;
    }

    SlotState state(const SlotRef& ref) const { return valid_ref(ref) ? state_[ref.rank][ref.slot] : SlotState::Empty; }
    int32_t owner_key(const SlotRef& ref) const { return valid_ref(ref) ? owner_[ref.rank][ref.slot] : -1; }
    uint8_t freq(const SlotRef& ref) const { return valid_ref(ref) ? freq_[ref.rank][ref.slot] : uint8_t(0); }
    uint64_t admits_begun() const { return admits_begun_; }
    uint64_t admits_committed() const { return admits_committed_; }
    uint64_t rollbacks() const { return rollbacks_; }
    uint64_t invalidations() const { return invalidations_; }
    uint64_t ageing_passes() const { return ageing_passes_; }
    uint64_t window() const { return window_; }
    size_t loading() const { return loading_.size(); }

    // Bytes of every table above: bounded by the slot and expert counts, whatever the traffic.
    uint64_t metadata_bytes() const {
        uint64_t n = uint64_t(where_.size()) * 4 + uint64_t(ghost_.size()) + sizeof hand_;
        for (int r = 0; r < kRanks; ++r) n += uint64_t(owner_[r].size()) * (4 + 1 + 1 + 2 + 4) + uint64_t(L_.rank[r].slot_byte_offsets.size()) * 8;
        return n;
    }

    // The residency a plan should see now: frozen and dynamic residents are hot, the rest cold.
    sched::Placement to_placement() const {
        sched::Placement p;
        p.experts = experts_;
        p.owner.assign(where_.size(), int8_t(-1));
        for (int r = 0; r < kRanks; ++r)
            for (size_t slot = 0; slot < owner_[r].size(); ++slot) {
                if (state_[r][slot] != SlotState::Frozen && state_[r][slot] != SlotState::Resident) continue;
                const int key = owner_[r][slot];
                const int band = sched::band_of(key / experts_ + 1);
                p.owner[size_t(key)] = int8_t(r);
                p.used_bytes[r] += L_.schedule.band_bytes[band];
                ++p.records[r][band];
            }
        return p;
    }
    // Bit (layer, expert) set for every FROZEN record, in the bit order of the cold store's
    // resident exclusion mask. Dynamic residents are not in it.
    std::vector<uint8_t> frozen_bits() const {
        std::vector<uint8_t> bits(size_t(logical_mask_bytes(experts_)), 0);
        for (int r = 0; r < kRanks; ++r)
            for (size_t slot = 0; slot < owner_[r].size(); ++slot)
                if (state_[r][slot] == SlotState::Frozen) { const int key = owner_[r][slot]; bits[size_t(key) >> 3] = uint8_t(bits[size_t(key) >> 3] | (1u << (key & 7))); }
        return bits;
    }
    std::vector<uint8_t> resident_bits() const {   // frozen and dynamic residents
        std::vector<uint8_t> bits(size_t(logical_mask_bytes(experts_)), 0);
        for (size_t key = 0; key < where_.size(); ++key)
            if (where_[key] >= 0) bits[key >> 3] = uint8_t(bits[key >> 3] | (1u << (key & 7)));
        return bits;
    }

    // Everything that must hold after any sequence of calls. O(slots + experts * 92).
    bool check_invariants(const char** why) const {
        if (!ready_) { *why = "the cache is not initialised"; return false; }
        if (!verify_layout(L_, why)) return false;
        std::vector<uint8_t> seen(where_.size(), 0);
        size_t loading = 0;
        for (int r = 0; r < kRanks; ++r) {
            if (owner_[r].size() != L_.slots(r)) { *why = "a rank's tables are not its slots"; return false; }
            for (uint32_t slot = 0; slot < L_.slots(r); ++slot) {
                const SlotState st = state_[r][slot];
                const int32_t key = owner_[r][slot];
                const int band = L_.band_of_slot(r, slot);
                const BandPool& P = L_.rank[r].pool[band];
                const bool frozen_slot = slot < P.first_slot + P.frozen;
                if (frozen_slot != (st == SlotState::Frozen)) { *why = "a frozen slot changed, or a dynamic slot became frozen"; return false; }
                if (st == SlotState::Empty) {
                    if (key != -1 || pins_[r][slot] != 0) { *why = "an empty slot has an owner or a pin"; return false; }
                    continue;
                }
                if (key < 0 || size_t(key) >= where_.size() || seen[size_t(key)]) { *why = "a record is in two slots"; return false; }
                seen[size_t(key)] = 1;
                if (sched::band_of(key / experts_ + 1) != band) { *why = "a slot holds a record of another band"; return false; }
                if (st == SlotState::Loading) {
                    ++loading;
                    if (where_[size_t(key)] != -1 || pins_[r][slot] != 0) { *why = "a loading record is visible or pinned"; return false; }
                } else if (where_[size_t(key)] != pack(r, slot)) { *why = "a record's slot does not point back at it"; return false; }
            }
        }
        for (size_t key = 0; key < where_.size(); ++key)
            if (where_[key] >= 0 && !seen[key]) { *why = "a record points at a slot that does not hold it"; return false; }
        if (loading != loading_.size()) { *why = "the loading list is not the loading slots"; return false; }
        if (digest(true) != frozen_digest_) { *why = "a frozen record moved"; return false; }
        return true;
    }
    // A number that names the whole ownership state (frozen_only: the frozen seats alone).
    uint64_t digest(bool frozen_only = false) const {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (int r = 0; r < kRanks; ++r)
            for (size_t slot = 0; slot < owner_[r].size(); ++slot) {
                if (frozen_only && state_[r][slot] != SlotState::Frozen) continue;
                h = sched::mix64(h ^ (uint64_t(r) << 56) ^ (uint64_t(slot) << 32) ^ uint64_t(uint32_t(owner_[r][slot])));
                if (!frozen_only) h = sched::mix64(h ^ (uint64_t(state_[r][slot]) << 24) ^ (uint64_t(freq_[r][slot]) << 16) ^ uint64_t(pins_[r][slot]) ^ (uint64_t(protect_[r][slot]) << 32));
            }
        if (!frozen_only)
            for (uint8_t g : ghost_) h = sched::mix64(h ^ g);
        return h;
    }

private:
    static int32_t pack(int rank, uint32_t slot) { return int32_t((uint32_t(rank) << 24) | slot); }
    bool valid_ref(const SlotRef& ref) const { return ready_ && ref.rank >= 0 && ref.rank < kRanks && ref.slot < owner_[ref.rank].size(); }
    bool live(const Ticket& t) const {
        return t.live && t.rank >= 0 && t.rank < kRanks && t.slot < owner_[t.rank].size() && state_[t.rank][t.slot] == SlotState::Loading && owner_[t.rank][t.slot] == t.new_key;
    }
    // The window: after `window_` uses every count is halved, so a count says how often a record
    // was used lately and an old burst fades. One pass is O(slots + experts * 92) and comes once
    // a window, which is constant work a use when the window is at least as long as the tables.
    void age() {
        touches_ = 0;
        ++ageing_passes_;
        for (int r = 0; r < kRanks; ++r)
            for (uint8_t& f : freq_[r]) f = uint8_t(f >> 1);
        for (uint8_t& g : ghost_) g = uint8_t(g >> 1);
    }
    void done(Ticket* t) {
        const auto at = std::find(loading_.begin(), loading_.end(), t->new_key);
        if (at != loading_.end()) { *at = loading_.back(); loading_.pop_back(); }
        t->live = false;
    }

    ArenaLayout L_;
    int experts_ = 0;
    bool ready_ = false;
    std::vector<int32_t> owner_[kRanks];      // key held by a slot, or -1
    std::vector<SlotState> state_[kRanks];
    std::vector<uint8_t> freq_[kRanks];
    std::vector<uint16_t> pins_[kRanks];
    std::vector<uint32_t> protect_[kRanks];
    std::vector<int32_t> where_;              // by key: rank << 24 | slot, or -1
    std::vector<uint8_t> ghost_;              // by key: misses since the record was last admitted
    std::vector<int32_t> loading_;            // keys with a live ticket; at most one a staging buffer in practice
    uint32_t hand_[kRanks][kBands] = {};
    uint64_t frozen_digest_ = 0, admits_begun_ = 0, admits_committed_ = 0, rollbacks_ = 0, invalidations_ = 0;
    uint64_t window_ = 0, touches_ = 0, ageing_passes_ = 0;
};

// The decoupling invariant. `sealed` is the logical mask as it was before any physical layout
// existed; `now` is the mask after the layout was built or changed. Zero bits may differ, and
// every record a card holds must be a member. The physical residency of two layouts may differ
// in any number of bits; that number is reported so that a shift of bytes is seen to be real.
struct MaskCheck {
    uint64_t mask_bits_changed = 0;
    uint64_t resident_not_member = 0;
    uint64_t resident_records = 0;
    bool ok = false;
};
inline MaskCheck check_mask_decoupled(const LogicalMask& sealed, const LogicalMask& now, const SameBandCache& cache) {
    MaskCheck c;
    c.mask_bits_changed = sealed.experts == now.experts ? bits_changed(sealed.bits, now.bits) : UINT64_MAX;
    const std::vector<uint8_t> resident = cache.resident_bits();
    if (resident.size() != now.bits.size()) { c.resident_not_member = UINT64_MAX; return c; }
    for (size_t i = 0; i < resident.size(); ++i) {
        c.resident_records += uint64_t(sched::popcount8(resident[i]));
        c.resident_not_member += uint64_t(sched::popcount8(uint8_t(resident[i] & ~now.bits[i])));
    }
    c.ok = c.mask_bits_changed == 0 && c.resident_not_member == 0;
    return c;
}

// ---------------------------------------------------------------------------------------------
// 6. Staging sized to the schedule.
struct RankStaging {
    explicit RankStaging(uint64_t buffer_B) : ring(size_t(buffer_B)) {}
    Ring ring;                       // two buffers of buffer_B each
    std::mutex mu;                   // with cv: wakes the link when a buffer is released, the card when a copy is committed
    std::condition_variable cv;
};
struct Staging {
    uint64_t buffer_B = 0;
    std::unique_ptr<RankStaging> rank[kRanks];
    uint64_t ring_bytes_per_rank() const { return uint64_t(kRingBuffers) * buffer_B; }
};
// buffer_B is the layout's ring_buffer_B, which is the schedule's max_record_B. (A caller may
// pass another size to show what a ring of the wrong size refuses.)
inline void make_staging(uint64_t buffer_B, Staging* out) {
    out->buffer_B = buffer_B;
    for (int r = 0; r < kRanks; ++r) out->rank[r] = std::make_unique<RankStaging>(buffer_B);
}

inline k31_mxfp4_down::DownFormat ring_format(const ArenaLayout& L, int layer) {
    const uint64_t b = sched::record_bytes(L.schedule, layer);
    return b == k31_mxfp4_down::kExpertMxfp4DownBytes ? k31_mxfp4_down::DownFormat::kMxfp4 : k31_mxfp4_down::DownFormat::kIq2Xxs;
}

// ---------------------------------------------------------------------------------------------
// 7. The scheduler's timeline of one rank of a planned layer, and its replay through a ring.
using Timeline = std::vector<std::array<uint64_t, 4>>;   // copy_start, copy_end, compute_start, compute_end

// False when the plan was not priced with these costs (the rebuilt finish time must be the plan's).
inline bool rank_timeline(const sched::Schedule& s, const sched::Costs& c, const sched::LayerCall& call, const sched::LayerPlan& plan, int rank, Timeline* times) {
    if (plan.refused || rank < 0 || rank >= kRanks || plan.jobs.size() != call.act.size() || plan.layer != call.layer) return false;
    const int band = sched::band_of(plan.layer);
    std::vector<uint64_t> copy, comp;
    for (int i : plan.queue[rank]) {
        if (i < 0 || size_t(i) >= plan.jobs.size()) return false;
        if (plan.jobs[size_t(i)].hot) continue;
        copy.push_back(sched::copy_ns_of(c, rank, plan.rec_bytes, plan.gamma_applied));
        comp.push_back(uint64_t(sched::popcount8(call.act[size_t(i)].rows)) * c.dev_row_ns[band]);
    }
    if (plan.rec_bytes != sched::record_bytes(s, plan.layer) || copy.size() != plan.copies[rank]) return false;
    const sched::RankLine line = sched::rank_line(plan.hot_ns[rank], copy, comp, plan.stage_slots, times);
    return line.finish == plan.finish_ns[rank] && line.copy_ns == plan.copy_ns[rank];
}

struct Replay {
    bool accepted = true;            // the ring took every event of the timeline
    uint64_t refused_copies = 0;     // copies the ring would not start
    Ring::Stats stats;
};
// Events in time order on one thread, with the ring's non-blocking calls. At one instant:
// computes end, copies end, copies start, computes start.
inline Replay replay_timeline(Ring* ring, const Timeline& t, int layer, uint64_t payload_B, k31_mxfp4_down::DownFormat format) {
    std::vector<std::tuple<uint64_t, int, int>> ev;
    for (size_t g = 0; g < t.size(); ++g) {
        ev.emplace_back(t[g][3], 0, int(g));
        ev.emplace_back(t[g][1], 1, int(g));
        ev.emplace_back(t[g][0], 2, int(g));
        ev.emplace_back(t[g][2], 3, int(g));
    }
    std::sort(ev.begin(), ev.end());
    Replay out;
    for (const auto& e : ev) {
        const int g = std::get<2>(e);
        bool ok = true;
        switch (std::get<1>(e)) {
            case 0: ok = ring->release_after_compute(g & 1, g); break;
            case 1: ok = ring->commit_copy(g & 1, g); break;
            case 2: ok = ring->try_acquire_for_copy(g, layer, format, size_t(payload_B)) == (g & 1); out.refused_copies += !ok; break;
            default: {
                Ring::SlotMeta meta;
                ok = ring->try_acquire_for_compute(g, &meta) == (g & 1) && meta.group_id == g && meta.layer_id == layer && meta.payload_bytes == size_t(payload_B);
            }
        }
        if (!ok) { out.accepted = false; break; }
    }
    out.stats = ring->snapshot_stats();
    return out;
}

// ---------------------------------------------------------------------------------------------
// 8. A planned layer run by real threads through the sized rings.
using ColdRecordFn = std::function<const uint8_t*(int layer, int expert)>;   // the host cold record, or nullptr

struct ExecControl {
    std::atomic<bool>* cancel = nullptr;   // raised from outside: no expert and no copy starts after it is seen
    int64_t op_budget = -1;                // at most this many experts start, over all sites; -1: no limit
};
struct RingTotals {                        // added up over every layer run
    uint64_t copy_started = 0, copy_committed = 0, compute_started = 0, compute_completed = 0, overlap_events = 0, hazard_violations = 0;
    uint64_t drained = 0;                  // committed copies released without a compute, after a stop
    uint64_t size_refusals = 0;            // layers refused because a record is larger than a ring buffer
    uint64_t rings_left_busy = 0;          // rings that could not be reset after a layer: must stay 0
};

// Runs `plan` with one card thread a rank, one link thread for every rank that copies, and the
// plan's CPU teams. Hot records are read from `arena[rank]` at slot_byte_offsets; cold records
// are copied from the host cold store into the rank's two ring buffers and computed from there.
// Nothing starts unless every hot record is resident where the plan says, every cold record has
// a host record, the plan has two staging buffers and the record fits a ring buffer.
// After a stop the link starts no new copy, the card releases what was committed without
// computing it, and every ring ends empty: reset() succeeds and the next layer reuses it.
inline sched::ExecReport execute_layer(const SameBandCache& cache, const std::vector<std::vector<uint8_t>>& arena, Staging* staging, const sched::LayerCall& call,
                                       const sched::LayerPlan& plan, const ColdRecordFn& cold_record, ExecControl ctl, RingTotals* totals) {
    const ArenaLayout& L = cache.layout();
    const sched::Schedule& s = L.schedule;
    sched::ExecReport rep;
    rep.cpu_teams = plan.cpu_teams;
    rep.stage_slots = plan.stage_slots;
    const char* why = nullptr;
    if (plan.refused) { rep.refused = "the plan was refused"; return rep; }
    if (!sched::valid_call(s, call, &why)) { rep.refused = why; return rep; }
    if (plan.layer != call.layer || plan.width != call.width || plan.jobs.size() != call.act.size() || plan.rec_bytes != sched::record_bytes(s, call.layer)) { rep.refused = "the plan is not for this call"; return rep; }
    if (plan.stage_slots != kRingBuffers) { rep.refused = "the plan was not priced with the ring's two buffers"; return rep; }
    if (plan.cpu_teams < 1 || plan.cpu_teams > sched::kMaxCpuTeams) { rep.refused = "the plan's team count is out of range"; return rep; }
    if (arena.size() != size_t(kRanks) || staging == nullptr) { rep.refused = "the arena does not have four ranks"; return rep; }
    if (plan.rec_bytes > staging->buffer_B) { ++totals->size_refusals; rep.refused = "a record is larger than a ring buffer"; return rep; }
    std::vector<const uint8_t*> bytes(plan.jobs.size(), nullptr);
    {
        std::vector<uint8_t> seen(plan.jobs.size(), 0);
        size_t total = 0;
        for (int site = 0; site <= kRanks; ++site)
            for (size_t k = 0; k < plan.queue[site].size(); ++k, ++total) {
                const int i = plan.queue[site][k];
                if (i < 0 || size_t(i) >= plan.jobs.size() || seen[size_t(i)] || plan.jobs[size_t(i)].site != site || plan.jobs[size_t(i)].seq != int(k)) { rep.refused = "the plan's queues do not name every expert once"; return rep; }
                seen[size_t(i)] = 1;
                const sched::Job& j = plan.jobs[size_t(i)];
                const int expert = call.act[size_t(i)].expert;
                if (j.hot) {
                    SlotRef ref;
                    if (site == kRanks || !cache.find(call.layer, expert, &ref) || ref.rank != site) { rep.refused = "a hot expert is not resident on the rank the plan names"; return rep; }
                    if (arena[size_t(site)].size() < L.rank[site].hot_B) { rep.refused = "a rank's arena is smaller than its layout"; return rep; }
                    bytes[size_t(i)] = arena[size_t(site)].data() + L.rank[site].slot_byte_offsets[ref.slot];
                } else {
                    bytes[size_t(i)] = cold_record ? cold_record(call.layer, expert) : nullptr;
                    if (bytes[size_t(i)] == nullptr) { rep.refused = "a cold expert has no host record"; return rep; }
                }
            }
        if (total != plan.jobs.size()) { rep.refused = "the plan's queues do not name every expert once"; return rep; }
    }
    for (int r = 0; r < kRanks; ++r)
        if (!staging->rank[r] || staging->rank[r]->ring.slot_capacity_bytes() != staging->buffer_B) { rep.refused = "the staging rings are not built"; return rep; }
    rep.result.assign(call.act.size() * size_t(sched::kMaxWidth), 0);
    rep.cpu_started.assign(size_t(plan.cpu_teams), std::vector<int>());
    const size_t rec_bytes = size_t(plan.rec_bytes);
    const k31_mxfp4_down::DownFormat format = ring_format(L, call.layer);
    std::atomic<bool> local_cancel{false};
    std::atomic<bool>& cancel = ctl.cancel ? *ctl.cancel : local_cancel;
    std::atomic<int64_t> budget{ctl.op_budget};
    const bool limited = ctl.op_budget >= 0;
    auto may_start = [&]() {
        if (cancel.load()) return false;
        if (limited && budget.fetch_sub(1) <= 0) { cancel.store(true); return false; }
        return true;
    };
    auto compute = [&](int i, const uint8_t* rec) {
        const sched::Active& a = call.act[size_t(i)];
        for (int j = 0; j < call.width; ++j)
            if ((a.rows >> j) & 1) rep.result[size_t(i) * size_t(sched::kMaxWidth) + size_t(j)] = sched::row_result(rec, rec_bytes, call.layer, a.expert, j);
    };
    std::atomic<uint64_t> cpu_runs{0}, cpu_bytes{0}, drained{0};
    std::vector<std::thread> threads;
    for (int r = 0; r < kRanks; ++r)
        threads.emplace_back([&, r]() {
            RankStaging& st = *staging->rank[r];
            std::vector<int> hot, cold;
            for (int i : plan.queue[r]) (plan.jobs[size_t(i)].hot ? hot : cold).push_back(i);
            int committed = 0;                 // guarded by st.mu
            bool link_done = cold.empty(), stop_link = false;
            std::thread link;
            if (!cold.empty())
                link = std::thread([&]() {
                    for (size_t g = 0; g < cold.size(); ++g) {
                        int slot = -1;
                        {
                            std::unique_lock<std::mutex> lk(st.mu);
                            for (;;) {
                                if (stop_link || cancel.load()) break;
                                slot = st.ring.try_acquire_for_copy(int(g), call.layer, format, rec_bytes);
                                if (slot >= 0) break;
                                st.cv.wait(lk);
                            }
                        }
                        if (slot < 0) break;
                        std::memcpy(st.ring.slot_buffer(slot), bytes[size_t(cold[g])], rec_bytes);   // stands in for the copy over the link
                        rep.copied[r].push_back(cold[g]);
                        ++rep.copies[r];
                        rep.copied_bytes[r] += rec_bytes;
                        std::lock_guard<std::mutex> lk(st.mu);
                        st.ring.commit_copy(slot, int(g));
                        ++committed;
                        st.cv.notify_all();
                    }
                    std::lock_guard<std::mutex> lk(st.mu);
                    link_done = true;
                    st.cv.notify_all();
                });
            bool stopped = false;
            for (int i : hot) {
                if (!may_start()) { stopped = true; break; }
                rep.started[r].push_back(i);
                compute(i, bytes[size_t(i)]);
                ++rep.runs[r];
            }
            for (size_t g = 0; g < cold.size(); ++g) {
                int slot = -1;
                {
                    std::unique_lock<std::mutex> lk(st.mu);
                    if (stopped) { stop_link = true; st.cv.notify_all(); }
                    for (;;) {
                        if (committed > int(g)) { slot = st.ring.try_acquire_for_compute(int(g)); break; }
                        if (link_done) break;
                        st.cv.wait(lk);
                    }
                }
                if (slot < 0) break;           // the link ended before this record
                if (!stopped && !may_start()) {
                    stopped = true;
                    std::lock_guard<std::mutex> lk(st.mu);
                    stop_link = true;
                    st.cv.notify_all();
                }
                if (!stopped) {
                    rep.started[r].push_back(cold[g]);
                    compute(cold[g], st.ring.slot_buffer(slot));
                    ++rep.runs[r];
                } else {
                    drained.fetch_add(1);
                }
                std::lock_guard<std::mutex> lk(st.mu);
                st.ring.release_after_compute(slot, int(g));
                st.cv.notify_all();
            }
            {
                std::lock_guard<std::mutex> lk(st.mu);
                stop_link = true;
                st.cv.notify_all();
            }
            if (link.joinable()) link.join();
        });
    for (int team = 0; team < plan.cpu_teams; ++team)
        threads.emplace_back([&, team]() {
            for (size_t k = size_t(team); k < plan.queue[kRanks].size(); k += size_t(plan.cpu_teams)) {
                if (!may_start()) break;
                const int i = plan.queue[kRanks][k];
                rep.cpu_started[size_t(team)].push_back(i);
                compute(i, bytes[size_t(i)]);          // a team reads the host cold record in place
                cpu_runs.fetch_add(1);
                cpu_bytes.fetch_add(rec_bytes);
            }
        });
    for (std::thread& t : threads) t.join();
    rep.runs[kRanks] = cpu_runs.load();
    rep.cpu_read_bytes = cpu_bytes.load();
    totals->drained += drained.load();
    for (int r = 0; r < kRanks; ++r) {
        Ring& ring = staging->rank[r]->ring;
        const Ring::Stats st = ring.snapshot_stats();
        totals->copy_started += st.copy_started; totals->copy_committed += st.copy_committed;
        totals->compute_started += st.compute_started; totals->compute_completed += st.compute_completed;
        totals->overlap_events += st.overlap_events; totals->hazard_violations += st.hazard_violations;
        if (!ring.reset()) ++totals->rings_left_busy;
    }
    return rep;
}

}  // namespace k31_mixed_vram
