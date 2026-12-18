// Kimi K3.1 heterogeneous band-aware cold store: planner, builder, zero-duplicate replacement,
// fail-closed admission and composite seal.
//
// Standalone, header-only C++17, host only (POSIX). NOTHING INCLUDES THIS FILE: it is default off
// by construction and changes no serving path. It is written for a later backend stitch and is
// exercised only by review/kimi-heterogeneous-cold-arena. It includes no other file of this
// repository, opens no card and has no CUDA call, so nvcc compiles it as plain host code.
//
// What it holds:
//   1. checked integer arithmetic and SHA-256
//   2. schedules: one cold record format a depth band, each record a list of pieces, each piece
//      taken from one source file (the base pack, the early sidecar or the late sidecar)
//   3. plan_store():  one region a layer on a 2 MiB grid, records of that layer's own size,
//                     resident records left out, and a count of every byte read or never read
//   4. admit():       cold_pinned + h_raw_pinned_delta <= pin cap, MemAvailable after >= floor,
//                     used swap == 0, with signed margins and no clamp
//   5. fingerprints and the composite seal over base pack + early sidecar + late sidecar +
//      resident exclusion mask + layout
//   6. Mapping:       anonymous THP, hugetlbfs, or a file (tmpfs in service, a plain file in tests)
//   7. populate():    reads ONLY the pieces a record keeps; a replaced slab is never opened at its
//                     offsets, and every chunk read is dropped from the page cache at once
//   8. ColdStore:     build (seal written last) or reuse (refused on any mismatched component)
//
// Labels used by the review package for everything derived from this file:
//   (A) proposed synthetic model. Plans and margins are arithmetic on stated inputs.
//   (B) installed engine arithmetic (unverified against installed binary): the constants below
//       that repeat chimera_v13_cold_store.hpp, k31_strata_fable.hpp and k31_strata_backend.cu.
//   (C) measured device evidence: none.
#pragma once

#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace k31_hetero_store {

constexpr int kLayers = 92;                              // (B) routed layers, numbered 1..92
constexpr int kBands = 3;                                // layers 1..30, 31..61, 62..92
constexpr int kBandLayers[kBands] = {30, 31, 31};
constexpr int kSources = 3;
constexpr int kMaxParts = 4;
constexpr int kMaxExperts = 4096;
constexpr int kRanks = 4;                                // (B) cards
constexpr int kStagingSlots = 32;                        // (B) K31_STAGING_SLOTS
constexpr int kMaxReaders = 8;                           // (B) reader_count of the uniform store
constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
constexpr uint64_t kRegionAlign = 2 * kMiB;              // (B) cold_store_detail::alignment
constexpr uint64_t kPinCapB = 427 * kGiB;                // (B) k31_strata_fable::max_cold_payload
constexpr uint64_t kDesktopFloorB = 19 * kGiB;           // (B) HugeColdStore::minimum_free_bytes
constexpr uint64_t kIq2SlabB = 2838528;                  // (B) one IQ2_XXS matrix, 12 stripes
constexpr uint64_t kIq2StripeB = kIq2SlabB / 12;         // 236,544 B
constexpr uint64_t kIq2RecordB = 3 * kIq2SlabB;          // (B) K31_EXP_BYTES, 8,515,584 B
constexpr uint64_t kMxfp4DownB = 5849088;                // (B) k31_mxfp4_down::kDownMxfp4Bytes
constexpr uint64_t kMaxRecordBytes = 1ull << 32;
constexpr uint64_t kMaxBytes = 1ull << 50;               // no size or sum in a plan may pass this
constexpr uint64_t kFingerprintSpanB = kMiB;             // (B) fingerprint_bytes of the uniform store
constexpr uint64_t kDefaultChunkB = 4 * kMiB;
static_assert(kIq2RecordB == 8515584 && 2 * kIq2SlabB + kMxfp4DownB == 11526144, "record sizes");
static_assert(kBandLayers[0] + kBandLayers[1] + kBandLayers[2] == kLayers, "bands cover the layers");

inline int band_of(int layer) { return layer <= 30 ? 0 : layer <= 61 ? 1 : 2; }   // layer in 1..92

// ---------------------------------------------------------------------------------------------
// 1. Checked arithmetic and SHA-256.
inline bool add_ok(uint64_t a, uint64_t b, uint64_t* out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}
inline bool mul_ok(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}
inline bool pow2(uint64_t v) { return v != 0 && (v & (v - 1)) == 0; }
inline bool align_up_ok(uint64_t v, uint64_t align, uint64_t* out) {   // align is a power of two
    if (!pow2(align) || v > UINT64_MAX - (align - 1)) return false;
    *out = (v + align - 1) & ~(align - 1);
    return true;
}

using Digest = std::array<uint8_t, 32>;

class Sha256 {
public:
    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        bytes_ += n;
        while (n != 0) {
            const size_t take = n < 64 - used_ ? n : 64 - used_;
            std::memcpy(block_ + used_, p, take);
            used_ += take; p += take; n -= take;
            if (used_ == 64) { compress(block_); used_ = 0; }
        }
    }
    void update_u64(uint64_t v) {   // little endian, 8 bytes
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = uint8_t(v >> (8 * i));
        update(b, 8);
    }
    Digest finish() {
        const uint64_t bits = bytes_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (used_ != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = uint8_t(bits >> (56 - 8 * i));
        update(len, 8);
        Digest out{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) out[size_t(4 * i + j)] = uint8_t(h_[i] >> (24 - 8 * j));
        return out;
    }
    static Digest of(const void* data, size_t n) { Sha256 s; s.update(data, n); return s.finish(); }

private:
    static uint32_t rr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }
    void compress(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
            0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
            0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
            0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
            0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
            0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t a = w[i - 15], b = w[i - 2];
            w[i] = w[i - 16] + (rr(a, 7) ^ rr(a, 18) ^ (a >> 3)) + w[i - 7] + (rr(b, 17) ^ rr(b, 19) ^ (b >> 10));
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t = h + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t u = (rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t; d = c; c = b; b = a; a = t + u;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
    uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t block_[64] = {};
    uint64_t bytes_ = 0;
    size_t used_ = 0;
};

inline std::string hex(const Digest& d) {
    static const char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : d) { out.push_back(digits[b >> 4]); out.push_back(digits[b & 15]); }
    return out;
}
inline bool parse_hex(std::string_view s, Digest* out) {   // exactly 64 lower-case hex digits
    if (s.size() != 64) return false;
    for (size_t i = 0; i < 32; ++i) {
        int v = 0;
        for (size_t j = 0; j < 2; ++j) {
            const char c = s[2 * i + j];
            const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
            if (d < 0) return false;
            v = v * 16 + d;
        }
        (*out)[i] = uint8_t(v);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// 2. Schedules. A cold record is its pieces laid end to end. A piece names the source file it
//    is read from and how many bytes of the source's per-expert span it keeps (a prefix).
enum class Source : uint8_t { BasePack = 0, EarlySidecar = 1, LateSidecar = 2 };

struct Part {
    Source source = Source::BasePack;
    uint64_t take_B = 0;
};
struct BandFormat {
    uint64_t record_B = 0;
    int parts = 0;
    Part part[kMaxParts];
    uint64_t replaced_base_B = 0;    // bytes of the base pack, an expert and layer, this band never reads
    uint64_t kept_unreplaced_B = 0;  // NEGATIVE CONTROL ONLY: replaced bytes held in host memory all the same
};
struct Schedule {
    int experts = 0;
    BandFormat band[kBands];
    uint64_t max_record_B = 0;
};

inline bool valid_schedule(const Schedule& s, const char** why) {
    if (s.experts < 1 || s.experts > kMaxExperts) { *why = "experts a layer must be between 1 and 4096"; return false; }
    uint64_t largest = 0;
    for (const BandFormat& b : s.band) {
        if (b.record_B == 0 || b.record_B > kMaxRecordBytes) { *why = "a record must have between 1 and 2^32 bytes"; return false; }
        if (b.parts < 1 || b.parts > kMaxParts) { *why = "a record must have between 1 and 4 pieces"; return false; }
        uint64_t sum = 0;
        for (int i = 0; i < b.parts; ++i) {
            if (b.part[i].take_B == 0 || b.part[i].take_B > kMaxRecordBytes) { *why = "a piece must have between 1 and 2^32 bytes"; return false; }
            if (b.part[i].source != Source::BasePack && b.part[i].source != Source::EarlySidecar && b.part[i].source != Source::LateSidecar) { *why = "unknown source"; return false; }
            sum += b.part[i].take_B;
        }
        if (sum != b.record_B) { *why = "the pieces of a record do not add up to its size"; return false; }
        if (b.replaced_base_B > kMaxRecordBytes || b.kept_unreplaced_B > kMaxRecordBytes) { *why = "replaced bytes out of range"; return false; }
        if (b.kept_unreplaced_B > 0 && b.replaced_base_B > 0) { *why = "a band cannot both drop and keep its replaced bytes"; return false; }
        largest = largest > b.record_B ? largest : b.record_B;
    }
    if (s.max_record_B < largest || s.max_record_B > kMaxRecordBytes) { *why = "max_record_B is below the largest band record"; return false; }
    return true;
}

inline BandFormat band_of_parts(std::initializer_list<Part> parts, uint64_t replaced_base_B) {
    BandFormat b;
    for (const Part& p : parts) {
        if (b.parts < kMaxParts) b.part[b.parts] = p;
        ++b.parts;
        b.record_B += p.take_B;
    }
    b.replaced_base_B = replaced_base_B;
    return b;
}
inline BandFormat iq2_prefix_band(int stripes) {   // Gate, Up, Down of the base pack, the first `stripes` of 12
    const uint64_t take = kIq2StripeB * uint64_t(stripes);
    return band_of_parts({{Source::BasePack, take}, {Source::BasePack, take}, {Source::BasePack, take}}, 3 * (kIq2SlabB - take));
}
inline BandFormat late_mxfp4_down_band() {   // IQ2 Gate and Up of the base pack, MXFP4 Down of the late sidecar
    return band_of_parts({{Source::BasePack, kIq2SlabB}, {Source::BasePack, kIq2SlabB}, {Source::LateSidecar, kMxfp4DownB}}, kIq2SlabB);
}
inline BandFormat whole_record_band(Source source, uint64_t record_B, uint64_t replaced_base_B) {
    return band_of_parts({{source, record_B}}, replaced_base_B);
}
inline Schedule schedule_of(int experts, const BandFormat& early, const BandFormat& middle, const BandFormat& late) {
    Schedule s;
    s.experts = experts;
    s.band[0] = early; s.band[1] = middle; s.band[2] = late;
    for (const BandFormat& b : s.band) s.max_record_B = s.max_record_B > b.record_B ? s.max_record_B : b.record_B;
    return s;
}
// The five schedules of review/kimi-k1-depth-budget/budget_report.json, by exact bytes.
inline Schedule d616_s3_late_mxfp4_down() {   // 4,856,960 / 8,515,584 / 11,526,144 B
    return schedule_of(616, whole_record_band(Source::EarlySidecar, 4856960, kIq2RecordB), iq2_prefix_band(12), late_mxfp4_down_band());
}
inline Schedule d616_s3_early_iq2(int stripes) {   // 8: 5,677,056 B, 6: 4,257,792 B; then 8,515,584 / 11,526,144 B
    return schedule_of(616, iq2_prefix_band(stripes), iq2_prefix_band(12), late_mxfp4_down_band());
}
inline Schedule d896_m1_speed_rings() {   // 4,168,832 / 4,856,960 / 5,545,088 B, one new 896 pack
    return schedule_of(896, whole_record_band(Source::BasePack, 4168832, 0), whole_record_band(Source::BasePack, 4856960, 0), whole_record_band(Source::BasePack, 5545088, 0));
}
inline Schedule d896_m2_iso_byte_late_all3() {   // 4,168,832 / 4,856,960 / 6,921,344 B, one new 896 pack
    return schedule_of(896, whole_record_band(Source::BasePack, 4168832, 0), whole_record_band(Source::BasePack, 4856960, 0), whole_record_band(Source::BasePack, 6921344, 0));
}
// Negative controls. Both must be refused by admit() on the reference host.
inline Schedule control_unreplaced_late_iq2_down() {   // keeps the old late IQ2 Down slabs in host memory
    Schedule s = d616_s3_late_mxfp4_down();
    s.band[2].replaced_base_B = 0;
    s.band[2].kept_unreplaced_B = kIq2SlabB;
    return s;
}
inline Schedule control_no_early_donor() {   // layers 1..30 stay 12-stripe IQ2
    return schedule_of(616, iq2_prefix_band(12), iq2_prefix_band(12), late_mxfp4_down_band());
}

// Where each piece is in its source: expert e of `layer` has its piece at offset + e * stride.
struct Span { uint64_t offset = 0, stride = 0; };
struct SourceMap {
    std::vector<Span> span = std::vector<Span>(size_t(kLayers) * size_t(kMaxParts));
    Span& at(int layer, int part) { return span[size_t(layer - 1) * size_t(kMaxParts) + size_t(part)]; }
    const Span& at(int layer, int part) const { return span[size_t(layer - 1) * size_t(kMaxParts) + size_t(part)]; }
};

inline bool valid_source_map(const Schedule& s, const SourceMap& m, const uint64_t size_B[kSources], const char** why) {
    if (!valid_schedule(s, why)) return false;
    if (m.span.size() != size_t(kLayers) * size_t(kMaxParts)) { *why = "the source map does not have 92 layers"; return false; }
    for (int layer = 1; layer <= kLayers; ++layer) {
        const BandFormat& b = s.band[band_of(layer)];
        for (int i = 0; i < b.parts; ++i) {
            const Span& sp = m.at(layer, i);
            uint64_t last = 0, end = 0;
            if (sp.stride < b.part[i].take_B) { *why = "a piece is longer than its span in the source"; return false; }
            if (!mul_ok(sp.stride, uint64_t(s.experts - 1), &last) || !add_ok(last, sp.offset, &last) || !add_ok(last, b.part[i].take_B, &end) || end > kMaxBytes) {
                *why = "a source span overflows"; return false;
            }
            if (end > size_B[int(b.part[i].source)]) { *why = "a piece lies beyond the end of its source"; return false; }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// 3. The plan. bit (layer, expert) of the resident mask set: that record is frozen on a card
//    and has NO cold record. This mask says where bytes live. It is not the routing mask.
inline uint64_t mask_bytes(int experts) { return (uint64_t(kLayers) * uint64_t(experts) + 7) / 8; }

struct ResidentMask {
    int experts = 0;
    std::vector<uint8_t> bits;
    explicit ResidentMask(int n = 0) : experts(n), bits(size_t(n > 0 ? mask_bytes(n) : 0), 0) {}
    static size_t index(int experts, int layer, int expert) { return size_t(layer - 1) * size_t(experts) + size_t(expert); }
    bool test(int layer, int expert) const { const size_t i = index(experts, layer, expert); return (bits[i >> 3] >> (i & 7)) & 1; }
    void set(int layer, int expert, bool on) {
        const size_t i = index(experts, layer, expert);
        if (on) bits[i >> 3] = uint8_t(bits[i >> 3] | (1u << (i & 7)));
        else bits[i >> 3] = uint8_t(bits[i >> 3] & ~(1u << (i & 7)));
    }
};

struct LayerRegion {
    uint64_t offset = 0;       // from the start of the mapping, a multiple of the alignment
    uint64_t payload_B = 0;    // cold_count * record_B, plus kept bytes in a negative control
    uint32_t cold_count = 0;
};
struct StorePlan {
    Schedule schedule;
    uint64_t align = 0;
    std::vector<LayerRegion> layer;        // 92
    std::vector<int32_t> cold_index;       // 92 * experts: position of the record in its region, or -1 when resident
    uint64_t cold_records = 0, resident_records = 0;
    uint64_t payload_B = 0;                // bytes of cold records, with kept bytes
    uint64_t mapping_B = 0;                // payload rounded up to the alignment, layer by layer: what is pinned
    uint64_t kept_unreplaced_B = 0;        // of payload_B: bytes a negative control holds beside their replacement
    uint64_t resident_B = 0;               // record bytes left out because they are frozen on a card
    uint64_t read_B[kSources] = {0, 0, 0}; // bytes populate() reads from each source
    uint64_t never_read_base_B[kBands] = {0, 0, 0};   // base pack bytes no step reads: replaced by a sidecar or cut off
    const char* refused = nullptr;
    int32_t index_of(int layer, int expert) const { return cold_index[ResidentMask::index(schedule.experts, layer, expert)]; }
};

inline bool valid_align(uint64_t align) { return pow2(align) && align >= kRegionAlign && align <= kGiB; }

inline bool plan_store(const Schedule& s, const ResidentMask& resident, uint64_t align, StorePlan* out) {
    *out = StorePlan();
    const char* why = nullptr;
    if (!valid_schedule(s, &why)) { out->refused = why; return false; }
    if (!valid_align(align)) { out->refused = "the region alignment must be a power of two between 2 MiB and 1 GiB"; return false; }
    if (resident.experts != s.experts || resident.bits.size() != mask_bytes(s.experts)) { out->refused = "the resident mask is not for this schedule"; return false; }
    const uint64_t used_bits = uint64_t(kLayers) * uint64_t(s.experts);
    if ((used_bits & 7) != 0 && (resident.bits.back() >> (used_bits & 7)) != 0) { out->refused = "the resident mask has bits beyond its last expert"; return false; }
    StorePlan p;
    p.schedule = s;
    p.align = align;
    p.layer.assign(size_t(kLayers), LayerRegion());
    p.cold_index.assign(size_t(kLayers) * size_t(s.experts), -1);
    for (int layer = 1; layer <= kLayers; ++layer) {
        const BandFormat& b = s.band[band_of(layer)];
        LayerRegion& r = p.layer[size_t(layer - 1)];
        for (int e = 0; e < s.experts; ++e) {
            if (resident.test(layer, e)) { ++p.resident_records; p.resident_B += b.record_B; continue; }
            p.cold_index[ResidentMask::index(s.experts, layer, e)] = int32_t(r.cold_count++);
        }
        const uint64_t kept = uint64_t(s.experts) * b.kept_unreplaced_B;
        r.payload_B = uint64_t(r.cold_count) * b.record_B + kept;   // at most 4096 * 2^32 * 2 = 2^45
        r.offset = p.mapping_B;
        uint64_t rounded = 0;
        if (!align_up_ok(r.payload_B, align, &rounded) || p.mapping_B + rounded > kMaxBytes) { out->refused = "the store is too large to be planned"; return false; }
        p.mapping_B += rounded;
        p.payload_B += r.payload_B;
        p.kept_unreplaced_B += kept;
        p.cold_records += r.cold_count;
        for (int i = 0; i < b.parts; ++i) p.read_B[int(b.part[i].source)] += uint64_t(r.cold_count) * b.part[i].take_B;
        p.never_read_base_B[band_of(layer)] += uint64_t(s.experts) * b.replaced_base_B;
    }
    *out = std::move(p);
    return true;
}

// An independent second look at a plan, for a plan that was stored, sent or changed by hand.
inline bool verify_plan(const StorePlan& p, const char** why) {
    if (p.refused) { *why = "the plan was refused"; return false; }
    if (!valid_schedule(p.schedule, why)) return false;
    if (!valid_align(p.align)) { *why = "the plan's alignment is not a power of two between 2 MiB and 1 GiB"; return false; }
    if (p.layer.size() != size_t(kLayers) || p.cold_index.size() != size_t(kLayers) * size_t(p.schedule.experts)) { *why = "the plan does not have 92 layers"; return false; }
    uint64_t next = 0, payload = 0, cold = 0;
    for (int layer = 1; layer <= kLayers; ++layer) {
        const LayerRegion& r = p.layer[size_t(layer - 1)];
        const BandFormat& b = p.schedule.band[band_of(layer)];
        if (r.offset % p.align != 0) { *why = "a region does not start on the alignment grid"; return false; }
        if (r.offset != next) { *why = "regions overlap or leave a gap"; return false; }
        if (r.cold_count > uint32_t(p.schedule.experts)) { *why = "a region holds more records than the layer has experts"; return false; }
        if (r.payload_B != uint64_t(r.cold_count) * b.record_B + uint64_t(p.schedule.experts) * b.kept_unreplaced_B) { *why = "a region's bytes are not its records"; return false; }
        uint32_t seen = 0;
        for (int e = 0; e < p.schedule.experts; ++e) {
            const int32_t at = p.index_of(layer, e);
            if (at == -1) continue;
            if (at != int32_t(seen)) { *why = "a region's records are not numbered in expert order"; return false; }
            ++seen;
        }
        if (seen != r.cold_count) { *why = "a region's record count is not its index"; return false; }
        uint64_t rounded = 0;
        if (!align_up_ok(r.payload_B, p.align, &rounded)) { *why = "a region overflows"; return false; }
        next += rounded; payload += r.payload_B; cold += r.cold_count;
    }
    if (next != p.mapping_B || payload != p.payload_B || cold != p.cold_records || p.mapping_B > kMaxBytes) { *why = "the plan's totals are not its regions"; return false; }
    return true;
}

// The budget's bound on the pinned bytes of a payload: no more than one partial 2 MiB page a layer.
inline uint64_t cold_mapped_upper_B(uint64_t payload_B) { return ((payload_B + uint64_t(kLayers) * (kRegionAlign - 1)) / kRegionAlign) * kRegionAlign; }
// Host pinned fallback staging: 32 slots a rank of the schedule's largest record, and what that
// adds to the staging the uniform engine already pins.
inline uint64_t h_raw_pinned_total_B(uint64_t max_record_B) { return uint64_t(kRanks) * uint64_t(kStagingSlots) * max_record_B; }
inline uint64_t h_raw_pinned_delta_B(uint64_t max_record_B) {
    return uint64_t(kRanks) * uint64_t(kStagingSlots) * (max_record_B > kIq2RecordB ? max_record_B - kIq2RecordB : 0);
}

// ---------------------------------------------------------------------------------------------
// 4. Admission. Every margin is signed and nothing is clamped: a breach shows as a negative.
struct HostFacts {
    uint64_t mem_available_B = 0;
    uint64_t swap_total_B = 0, swap_free_B = 0;
};

// Strict reader of /proc/meminfo text: "Name:   <digits> kB". Each of the three names must
// appear exactly once. Anything else in those three lines refuses the whole text.
inline bool parse_meminfo(std::string_view text, HostFacts* out, const char** why) {
    static const char* const names[3] = {"MemAvailable:", "SwapTotal:", "SwapFree:"};
    uint64_t value[3] = {0, 0, 0};
    int seen[3] = {0, 0, 0};
    while (!text.empty()) {
        const size_t nl = text.find('\n');
        std::string_view line = text.substr(0, nl);
        text = nl == std::string_view::npos ? std::string_view() : text.substr(nl + 1);
        for (int k = 0; k < 3; ++k) {
            const std::string_view name(names[k]);
            if (line.substr(0, name.size()) != name) continue;
            std::string_view rest = line.substr(name.size());
            while (!rest.empty() && rest[0] == ' ') rest.remove_prefix(1);
            uint64_t v = 0;
            size_t digits = 0;
            while (digits < rest.size() && rest[digits] >= '0' && rest[digits] <= '9') {
                if (v > (UINT64_MAX >> 10) / 10) { *why = "a meminfo value is too large"; return false; }
                v = v * 10 + uint64_t(rest[digits] - '0');
                ++digits;
            }
            if (digits == 0 || rest.substr(digits) != " kB" || v > (UINT64_MAX >> 10)) { *why = "a meminfo line is not '<digits> kB'"; return false; }
            value[k] = v << 10;
            ++seen[k];
        }
    }
    if (seen[0] != 1 || seen[1] != 1 || seen[2] != 1) { *why = "meminfo must name MemAvailable, SwapTotal and SwapFree once each"; return false; }
    if (value[2] > value[1]) { *why = "SwapFree is above SwapTotal"; return false; }
    out->mem_available_B = value[0]; out->swap_total_B = value[1]; out->swap_free_B = value[2];
    return true;
}

inline bool read_host_facts(const char* path, HostFacts* out, const char** why) {
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { *why = "cannot open the host memory file"; return false; }
    std::string text;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 || text.size() > (1u << 20)) { ::close(fd); *why = "cannot read the host memory file"; return false; }
        if (n == 0) break;
        text.append(buf, size_t(n));
    }
    ::close(fd);
    return parse_meminfo(text, out, why);
}

struct AdmissionInput {
    uint64_t cold_pinned_B = 0;             // the plan's mapping_B
    uint64_t h_raw_pinned_delta_B = 0;      // staging the schedule pins above what the host already carries
    uint64_t other_pending_B = 0;           // anything else this load will still take from MemAvailable
    HostFacts host;                         // read BEFORE the store takes any byte
    uint64_t pin_cap_B = kPinCapB;
    uint64_t floor_B = kDesktopFloorB;
};
struct Admission {
    bool ok = false;
    int64_t pin_margin_B = 0;               // pin_cap - cold_pinned - h_raw_pinned_delta
    int64_t mem_available_after_B = 0;      // MemAvailable - cold_pinned - h_raw_pinned_delta - other_pending
    int64_t desktop_margin_B = 0;           // mem_available_after - floor
    uint64_t swap_used_B = 0;
    const char* refused = nullptr;          // the FIRST gate that failed; the margins are filled in all the same
};

inline Admission admit(const AdmissionInput& in) {
    Admission a;
    const uint64_t each[6] = {in.cold_pinned_B, in.h_raw_pinned_delta_B, in.other_pending_B, in.host.mem_available_B, in.pin_cap_B, in.floor_B};
    for (uint64_t v : each)
        if (v > kMaxBytes) { a.refused = "an admission input is above 2^50 bytes"; return a; }
    if (in.host.swap_free_B > in.host.swap_total_B) { a.refused = "SwapFree is above SwapTotal"; return a; }
    a.pin_margin_B = int64_t(in.pin_cap_B) - int64_t(in.cold_pinned_B) - int64_t(in.h_raw_pinned_delta_B);
    a.mem_available_after_B = int64_t(in.host.mem_available_B) - int64_t(in.cold_pinned_B) - int64_t(in.h_raw_pinned_delta_B) - int64_t(in.other_pending_B);
    a.desktop_margin_B = a.mem_available_after_B - int64_t(in.floor_B);
    a.swap_used_B = in.host.swap_total_B - in.host.swap_free_B;
    if (in.cold_pinned_B % kRegionAlign != 0) a.refused = "the cold store is not a whole number of 2 MiB pages";
    else if (a.pin_margin_B < 0) a.refused = "cold_pinned + h_raw_pinned_delta is above the pin cap";
    else if (a.desktop_margin_B < 0) a.refused = "MemAvailable after the load would be below the desktop floor";
    else if (a.swap_used_B != 0) a.refused = "swap is in use";
    a.ok = a.refused == nullptr;
    return a;
}

// ---------------------------------------------------------------------------------------------
// 5. Fingerprints and the seal.
struct Fingerprint {
    uint64_t size_B = 0;
    Digest head{}, tail{};      // SHA-256 of the first and of the last MiB (the whole file when shorter)
    Digest declared{};          // a digest the file states about itself (a sidecar header's payload SHA-256); zeros when none
    bool operator==(const Fingerprint& o) const { return size_B == o.size_B && head == o.head && tail == o.tail && declared == o.declared; }
    bool operator!=(const Fingerprint& o) const { return !(*this == o); }
};

inline bool pread_full(int fd, uint8_t* dst, uint64_t n, uint64_t offset) {
    while (n != 0) {
        const ssize_t got = ::pread(fd, dst, size_t(n), off_t(offset));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        dst += got; n -= uint64_t(got); offset += uint64_t(got);
    }
    return true;
}
inline int drop_cache(int fd, uint64_t offset, uint64_t n) {   // whole pages around the range, so nothing of it stays cached
    const uint64_t page = uint64_t(::sysconf(_SC_PAGESIZE));
    const uint64_t first = offset & ~(page - 1), last = (offset + n + page - 1) & ~(page - 1);
    return ::posix_fadvise(fd, off_t(first), off_t(last - first), POSIX_FADV_DONTNEED);
}

inline bool fingerprint_fd(int fd, Fingerprint* out, const char** why) {
    struct stat st;
    if (fd < 0 || ::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) { *why = "a source is not a regular file with bytes"; return false; }
    const uint64_t size = uint64_t(st.st_size), span = size < kFingerprintSpanB ? size : kFingerprintSpanB;
    std::vector<uint8_t> buf(static_cast<size_t>(span), 0);
    Fingerprint f;
    f.size_B = size;
    if (!pread_full(fd, buf.data(), span, 0)) { *why = "cannot read the head of a source"; return false; }
    f.head = Sha256::of(buf.data(), buf.size());
    if (!pread_full(fd, buf.data(), span, size - span)) { *why = "cannot read the tail of a source"; return false; }
    f.tail = Sha256::of(buf.data(), buf.size());
    drop_cache(fd, 0, span);
    drop_cache(fd, size - span, span);
    struct stat again;
    if (::fstat(fd, &again) != 0 || again.st_size != st.st_size || again.st_mtim.tv_sec != st.st_mtim.tv_sec || again.st_mtim.tv_nsec != st.st_mtim.tv_nsec) {
        *why = "a source changed while it was fingerprinted"; return false;
    }
    *out = f;
    return true;
}

// SHA-256 of bytes [offset, offset + n) of a file, read `chunk_B` at a time, each chunk dropped
// from the page cache at once. The head and tail fingerprint does not see a byte changed in the
// middle of a source; a caller that needs that reads the whole payload once with this and holds
// it to the digest the source declares (payload_matches_declared), at the cost of one full read.
inline bool hash_range(int fd, uint64_t offset, uint64_t n, uint64_t chunk_B, Digest* out) {
    uint64_t end = 0;
    if (fd < 0 || chunk_B < 4096 || chunk_B > kGiB || !add_ok(offset, n, &end) || end > kMaxBytes) return false;
    std::vector<uint8_t> buf(static_cast<size_t>(n < chunk_B ? n : chunk_B), 0);
    Sha256 h;
    while (n != 0) {
        const uint64_t take = n < chunk_B ? n : chunk_B;
        if (!pread_full(fd, buf.data(), take, offset)) return false;
        h.update(buf.data(), size_t(take));
        drop_cache(fd, offset, take);
        offset += take; n -= take;
    }
    *out = h.finish();
    return true;
}
inline bool payload_matches_declared(int fd, uint64_t payload_offset, const Fingerprint& fp, uint64_t chunk_B, const char** why) {
    Digest got{};
    if (fp.declared == Digest{}) { *why = "the source declares no payload digest"; return false; }
    if (payload_offset >= fp.size_B || !hash_range(fd, payload_offset, fp.size_B - payload_offset, chunk_B, &got)) { *why = "cannot read a source's payload"; return false; }
    if (got != fp.declared) { *why = "a source's payload does not have the digest it declares"; return false; }
    return true;
}

inline bool source_used(const Schedule& s, Source src) {
    for (const BandFormat& b : s.band)
        for (int i = 0; i < b.parts; ++i)
            if (b.part[i].source == src) return true;
    return false;
}

struct SealParts {
    Digest base{}, early{}, late{}, mask{}, layout{}, composite{};
    bool operator==(const SealParts& o) const { return base == o.base && early == o.early && late == o.late && mask == o.mask && layout == o.layout && composite == o.composite; }
};

inline Digest composite_of(const SealParts& p) {
    static const char tag[] = "K31-HETERO-SEAL-1";
    Sha256 h;
    h.update(tag, sizeof tag);
    for (const Digest* d : {&p.base, &p.early, &p.late, &p.mask, &p.layout}) h.update(d->data(), d->size());
    return h.finish();
}

// The seal covers: each source the schedule reads (size, head, tail, declared digest; a source
// the schedule does not read is sealed as absent), the resident exclusion mask, and the layout
// (formats, alignment, every region, every source span). One changed byte in any of them changes
// its own part and the composite.
inline SealParts make_seal(const StorePlan& p, const ResidentMask& resident, const SourceMap& map, const Fingerprint fp[kSources]) {
    SealParts out;
    Digest* part[kSources] = {&out.base, &out.early, &out.late};
    for (int k = 0; k < kSources; ++k) {
        Sha256 h;
        const uint8_t used = source_used(p.schedule, Source(k)) ? 1 : 0;
        h.update(&used, 1);
        if (used) { h.update_u64(fp[k].size_B); h.update(fp[k].head.data(), 32); h.update(fp[k].tail.data(), 32); h.update(fp[k].declared.data(), 32); }
        *part[k] = h.finish();
    }
    {
        Sha256 h;
        h.update_u64(uint64_t(resident.experts));
        h.update(resident.bits.data(), resident.bits.size());
        out.mask = h.finish();
    }
    {
        Sha256 h;
        h.update_u64(uint64_t(p.schedule.experts)); h.update_u64(p.schedule.max_record_B); h.update_u64(p.align);
        for (const BandFormat& b : p.schedule.band) {
            h.update_u64(b.record_B); h.update_u64(uint64_t(b.parts)); h.update_u64(b.replaced_base_B); h.update_u64(b.kept_unreplaced_B);
            for (int i = 0; i < b.parts; ++i) { h.update_u64(uint64_t(b.part[i].source)); h.update_u64(b.part[i].take_B); }
        }
        for (int layer = 1; layer <= kLayers; ++layer) {
            const LayerRegion& r = p.layer[size_t(layer - 1)];
            h.update_u64(r.offset); h.update_u64(r.payload_B); h.update_u64(r.cold_count);
            const BandFormat& b = p.schedule.band[band_of(layer)];
            for (int i = 0; i < b.parts; ++i) { h.update_u64(map.at(layer, i).offset); h.update_u64(map.at(layer, i).stride); }
        }
        h.update_u64(p.payload_B); h.update_u64(p.mapping_B);
        out.layout = h.finish();
    }
    out.composite = composite_of(out);
    return out;
}

// nullptr when the stored seal is the seal of what is there now; else the first part that differs.
inline const char* seal_mismatch(const SealParts& stored, const SealParts& now) {
    if (stored.base != now.base) return "the base pack is not the one the store was built from";
    if (stored.early != now.early) return "the early sidecar is not the one the store was built from";
    if (stored.late != now.late) return "the late sidecar is not the one the store was built from";
    if (stored.mask != now.mask) return "the resident exclusion mask is not the one the store was built with";
    if (stored.layout != now.layout) return "the layout is not the one the store was built with";
    if (stored.composite != now.composite) return "the composite seal does not match";
    return nullptr;
}

// One line. `backing` names the file the store lives in (device, inode, size, time of last
// write), or "anonymous". It is compared as text and is not part of the composite.
inline std::string seal_text(const SealParts& p, const std::string& backing) {
    return "k31-hetero-seal 1 composite=" + hex(p.composite) + " base=" + hex(p.base) + " early=" + hex(p.early) + " late=" + hex(p.late) +
           " mask=" + hex(p.mask) + " layout=" + hex(p.layout) + " backing=" + backing + "\n";
}
inline bool parse_seal_text(std::string_view text, SealParts* out, std::string* backing, const char** why) {
    static const char* const keys[6] = {" composite=", " base=", " early=", " late=", " mask=", " layout="};
    const std::string_view head("k31-hetero-seal 1");
    if (text.substr(0, head.size()) != head) { *why = "not a seal of this format"; return false; }
    text.remove_prefix(head.size());
    SealParts p;
    Digest* part[6] = {&p.composite, &p.base, &p.early, &p.late, &p.mask, &p.layout};
    for (int k = 0; k < 6; ++k) {
        const std::string_view key(keys[k]);
        if (text.substr(0, key.size()) != key || text.size() < key.size() + 64 || !parse_hex(text.substr(key.size(), 64), part[k])) { *why = "the seal is malformed"; return false; }
        text.remove_prefix(key.size() + 64);
    }
    const std::string_view key(" backing=");
    if (text.substr(0, key.size()) != key || text.size() < key.size() + 2 || text.back() != '\n') { *why = "the seal is malformed"; return false; }
    text.remove_prefix(key.size());
    text.remove_suffix(1);
    for (char c : text)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || c == ':')) { *why = "the seal is malformed"; return false; }
    if (composite_of(p) != p.composite) { *why = "the seal's parts do not give its composite"; return false; }
    *out = p;
    *backing = std::string(text);
    return true;
}

// ---------------------------------------------------------------------------------------------
// 6. The mapping.
enum class Backing : uint8_t {
    AnonymousThp = 0,   // private anonymous memory on a 2 MiB grid, transparent huge pages asked for
    HugeTlbFs = 1,      // a file on a hugetlbfs mount; INTERFACE ONLY here, no host test has such a mount
    File = 2,           // a shared file mapping on a 2 MiB grid: tmpfs in service, a plain file in the host tests
};

class Mapping {
public:
    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { reset(); }
    uint8_t* base() const { return base_; }
    uint64_t bytes() const { return bytes_; }
    bool thp_advised() const { return thp_; }
    void reset() {
        if (base_) ::munmap(base_, size_t(bytes_));
        base_ = nullptr; bytes_ = 0; thp_ = false;
    }
    // `fd` is -1 for AnonymousThp. The file behind `fd` must already have `bytes` bytes.
    bool map(uint64_t bytes, uint64_t align, Backing backing, int fd, bool require_thp, const char** why) {
        reset();
        if (bytes == 0 || bytes > kMaxBytes || !valid_align(align) || bytes % align != 0) { *why = "the mapping is not a whole number of aligned pages"; return false; }
        if ((backing == Backing::AnonymousThp) != (fd < 0)) { *why = "the backing and its file do not go together"; return false; }
        if (backing == Backing::HugeTlbFs) {
            void* got = ::mmap(nullptr, size_t(bytes), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (got == MAP_FAILED) { *why = "cannot map the hugetlbfs file"; return false; }
            if (reinterpret_cast<uintptr_t>(got) % align != 0) { ::munmap(got, size_t(bytes)); *why = "the hugetlbfs mapping is not on the alignment grid"; return false; }
            base_ = static_cast<uint8_t*>(got); bytes_ = bytes;
            return true;
        }
        const uint64_t reserve = bytes + align;
        const int prot = backing == Backing::AnonymousThp ? PROT_READ | PROT_WRITE : PROT_NONE;
        void* got = ::mmap(nullptr, size_t(reserve), prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (got == MAP_FAILED) { *why = "cannot reserve the address range of the store"; return false; }
        const uintptr_t first = reinterpret_cast<uintptr_t>(got);
        const uintptr_t aligned = (first + uintptr_t(align) - 1) & ~(uintptr_t(align) - 1);
        uint8_t* at = reinterpret_cast<uint8_t*>(aligned);
        if (backing == Backing::File && ::mmap(at, size_t(bytes), PROT_READ | PROT_WRITE, MAP_FIXED | MAP_SHARED, fd, 0) == MAP_FAILED) {
            ::munmap(got, size_t(reserve));
            *why = "cannot map the store's file"; return false;
        }
        const uint64_t prefix = uint64_t(aligned - first);
        if (prefix != 0) ::munmap(got, size_t(prefix));
        ::munmap(at + bytes, size_t(align - prefix));
        base_ = at; bytes_ = bytes;
        if (backing == Backing::AnonymousThp) {
            thp_ = ::madvise(base_, size_t(bytes_), MADV_HUGEPAGE) == 0;
            if (!thp_ && require_thp) { reset(); *why = "the host refused transparent huge pages for the store"; return false; }
        }
        return true;
    }

private:
    uint8_t* base_ = nullptr;
    uint64_t bytes_ = 0;
    bool thp_ = false;
};

// ---------------------------------------------------------------------------------------------
// 7. Reading records. A record is assembled from its pieces and from nothing else: the offsets
//    a replaced slab had in the base pack are never passed to a read.
struct SourceFiles {
    int fd[kSources] = {-1, -1, -1};
    Fingerprint expect[kSources];           // what each sidecar must be; checked when check[k] is set
    bool check[kSources] = {false, false, false};
};

using ReadObserver = std::function<void(int source, uint64_t offset, uint64_t bytes)>;   // called from reader threads

struct ReadCounters {
    uint64_t read_B[kSources] = {0, 0, 0};
    uint64_t drop_calls = 0, drop_errors = 0, max_chunk_B = 0;
};

inline bool read_record(const Schedule& s, const SourceMap& map, const SourceFiles& files, int layer, int expert, uint8_t* dst, uint64_t chunk_B,
                        const ReadObserver* observe, ReadCounters* count) {
    const BandFormat& b = s.band[band_of(layer)];
    for (int i = 0; i < b.parts; ++i) {
        const int src = int(b.part[i].source);
        const Span& sp = map.at(layer, i);
        uint64_t offset = sp.offset + uint64_t(expert) * sp.stride;
        for (uint64_t left = b.part[i].take_B; left != 0;) {
            const uint64_t n = left < chunk_B ? left : chunk_B;
            if (!pread_full(files.fd[src], dst, n, offset)) return false;
            if (observe && *observe) (*observe)(src, offset, n);
            ++count->drop_calls;
            count->drop_errors += drop_cache(files.fd[src], offset, n) != 0;
            count->read_B[src] += n;
            count->max_chunk_B = count->max_chunk_B > n ? count->max_chunk_B : n;
            dst += n; offset += n; left -= n;
        }
    }
    return true;
}

using HostProbe = std::function<bool(HostFacts*)>;   // false: the host could not be read

struct PopulateOptions {
    uint64_t chunk_B = kDefaultChunkB;     // most bytes of a source in the page cache for one reader at one time
    int readers = 1;                       // 1..8 threads a layer
    uint64_t floor_B = kDesktopFloorB;
    bool pages_already_counted = false;    // a file-backed store whose blocks were reserved before populate()
    HostProbe probe;                       // empty: /proc/meminfo
    ReadObserver observe;                  // empty: none
};
struct PopulateStats {
    ReadCounters count;
    uint64_t records = 0, layers_done = 0, probes = 0;
    uint64_t min_available_B = UINT64_MAX;
    const char* refused = nullptr;
};

inline bool probe_host(const HostProbe& probe, HostFacts* out) {
    const char* why = nullptr;
    return probe ? probe(out) : read_host_facts("/proc/meminfo", out, &why);
}

// Fills the mapping layer by layer. Before a layer is touched the host must show its bytes, the
// readers' page-cache windows and the floor; after it the floor must still hold and swap must
// be unused. On any refusal the function stops; what it wrote is not sealed and is not a store.
inline bool populate(const StorePlan& p, const SourceMap& map, const SourceFiles& files, uint8_t* base, const PopulateOptions& opt, PopulateStats* stats) {
    *stats = PopulateStats();
    const char* why = nullptr;
    if (!verify_plan(p, &why)) { stats->refused = why; return false; }
    if (p.kept_unreplaced_B != 0) { stats->refused = "a plan that keeps replaced slabs is a negative control and is never built"; return false; }
    if (base == nullptr || reinterpret_cast<uintptr_t>(base) % p.align != 0) { stats->refused = "the mapping is not on the alignment grid"; return false; }
    if (opt.readers < 1 || opt.readers > kMaxReaders || opt.chunk_B < 4096 || opt.chunk_B > kGiB) { stats->refused = "readers must be 1..8 and the chunk between 4096 B and 1 GiB"; return false; }
    uint64_t size_B[kSources] = {0, 0, 0};
    for (int k = 0; k < kSources; ++k) {
        if (!source_used(p.schedule, Source(k))) continue;
        Fingerprint f;
        if (!fingerprint_fd(files.fd[k], &f, &why)) { stats->refused = why; return false; }
        if (files.check[k] && (f.size_B != files.expect[k].size_B || f.head != files.expect[k].head || f.tail != files.expect[k].tail)) {
            stats->refused = k == 0 ? "the base pack does not have the expected fingerprint"
                           : k == 1 ? "the early sidecar does not have the expected fingerprint" : "the late sidecar does not have the expected fingerprint";
            return false;
        }
        size_B[k] = f.size_B;
    }
    if (!valid_source_map(p.schedule, map, size_B, &why)) { stats->refused = why; return false; }
    const uint64_t window = opt.chunk_B * uint64_t(opt.readers);
    for (int layer = 1; layer <= kLayers; ++layer) {
        const LayerRegion& region = p.layer[size_t(layer - 1)];
        if (region.cold_count == 0) { ++stats->layers_done; continue; }
        HostFacts host;
        if (!probe_host(opt.probe, &host)) { stats->refused = "the host's memory could not be read"; return false; }
        ++stats->probes;
        stats->min_available_B = stats->min_available_B < host.mem_available_B ? stats->min_available_B : host.mem_available_B;
        const uint64_t need = opt.floor_B + window + (opt.pages_already_counted ? 0 : region.payload_B);
        if (host.swap_total_B != host.swap_free_B) { stats->refused = "swap is in use"; return false; }
        if (host.mem_available_B < need) { stats->refused = "the next layer and its read window would breach the desktop floor"; return false; }
        std::vector<int> cold;
        cold.reserve(region.cold_count);
        for (int e = 0; e < p.schedule.experts; ++e)
            if (p.index_of(layer, e) >= 0) cold.push_back(e);
        const uint64_t record_B = p.schedule.band[band_of(layer)].record_B;
        const int workers = int(cold.size()) < opt.readers ? int(cold.size()) : opt.readers;
        std::vector<ReadCounters> counts(static_cast<size_t>(workers), ReadCounters());
        std::atomic<bool> failed{false};
        auto work = [&](int w) {
            const size_t begin = cold.size() * size_t(w) / size_t(workers), end = cold.size() * size_t(w + 1) / size_t(workers);
            for (size_t i = begin; i < end && !failed.load(); ++i)
                if (!read_record(p.schedule, map, files, layer, cold[i], base + region.offset + uint64_t(i) * record_B, opt.chunk_B, &opt.observe, &counts[size_t(w)]))
                    failed.store(true);
        };
        std::vector<std::thread> threads;
        for (int w = 1; w < workers; ++w) threads.emplace_back(work, w);
        work(0);
        for (std::thread& t : threads) t.join();
        for (const ReadCounters& c : counts) {
            for (int k = 0; k < kSources; ++k) stats->count.read_B[k] += c.read_B[k];
            stats->count.drop_calls += c.drop_calls; stats->count.drop_errors += c.drop_errors;
            stats->count.max_chunk_B = stats->count.max_chunk_B > c.max_chunk_B ? stats->count.max_chunk_B : c.max_chunk_B;
        }
        if (failed.load()) { stats->refused = "a source could not be read"; return false; }
        stats->records += cold.size();
        if (!probe_host(opt.probe, &host)) { stats->refused = "the host's memory could not be read"; return false; }
        ++stats->probes;
        stats->min_available_B = stats->min_available_B < host.mem_available_B ? stats->min_available_B : host.mem_available_B;
        if (host.swap_total_B != host.swap_free_B) { stats->refused = "swap is in use"; return false; }
        if (host.mem_available_B < opt.floor_B) { stats->refused = "the desktop floor was breached while the store was filled"; return false; }
        ++stats->layers_done;
    }
    for (int k = 0; k < kSources; ++k)
        if (stats->count.read_B[k] != p.read_B[k]) { stats->refused = "the bytes read are not the bytes planned"; return false; }
    return true;
}

// ---------------------------------------------------------------------------------------------
// 8. The store.
inline std::string backing_stamp(int fd) {
    struct stat st;
    if (fd < 0 || ::fstat(fd, &st) != 0) return std::string();
    return std::to_string(uint64_t(st.st_dev)) + ":" + std::to_string(uint64_t(st.st_ino)) + ":" + std::to_string(uint64_t(st.st_size)) + ":" +
           std::to_string(uint64_t(st.st_mtim.tv_sec)) + ":" + std::to_string(uint64_t(st.st_mtim.tv_nsec));
}

inline bool write_file_atomic(const std::string& path, const std::string& text) {
    const std::string tmp = path + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    size_t done = 0;
    while (done < text.size()) {
        const ssize_t n = ::write(fd, text.data() + done, text.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        done += size_t(n);
    }
    const bool ok = done == text.size() && ::fsync(fd) == 0;
    ::close(fd);
    if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); return false; }
    return true;
}
inline bool read_small_file(const std::string& path, std::string* out) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    char buf[1024];
    out->clear();
    for (;;) {
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 || out->size() > 4096) { ::close(fd); return false; }
        if (n == 0) break;
        out->append(buf, size_t(n));
    }
    ::close(fd);
    return true;
}

struct OpenOptions {
    Backing backing = Backing::AnonymousThp;
    std::string backing_path;              // File and HugeTlbFs: the file the store lives in
    std::string seal_path;                 // File and HugeTlbFs: where the seal line is kept; may be empty for AnonymousThp
    bool require_thp = true;
    uint64_t h_raw_pinned_delta_B = 0, other_pending_B = 0;
    uint64_t pin_cap_B = kPinCapB;
    PopulateOptions populate;
};

class ColdStore {
public:
    ColdStore() = default;
    ColdStore(const ColdStore&) = delete;
    ColdStore& operator=(const ColdStore&) = delete;
    ~ColdStore() { close(); }

    // A new store: admission, mapping, fill, and only then the seal. A build that stops early
    // leaves no seal, and a later reuse() refuses what it left.
    bool build(const StorePlan& plan, const ResidentMask& resident, const SourceMap& map, const SourceFiles& files, const OpenOptions& opt) {
        close();
        if (!common(plan, resident, map, files, opt)) return false;
        const bool file = opt.backing != Backing::AnonymousThp;
        if (file) {
            if (opt.backing_path.empty() || opt.seal_path.empty()) return refuse("a file-backed store needs a backing path and a seal path");
            ::unlink(opt.seal_path.c_str());   // whatever was sealed before is no longer what the file holds
            fd_ = ::open(opt.backing_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (fd_ < 0 || ::ftruncate(fd_, off_t(plan.mapping_B)) != 0) return refuse("cannot create the store's file");
        }
        const char* why = nullptr;
        if (!mapping_.map(plan.mapping_B, plan.align, opt.backing, fd_, opt.require_thp, &why)) return refuse(why);
        PopulateOptions pop = opt.populate;
        if (!populate(plan, map, files, mapping_.base(), pop, &stats_)) return refuse(stats_.refused);
        if (file) {
            if (::msync(mapping_.base(), size_t(mapping_.bytes()), MS_SYNC) != 0 || ::fsync(fd_) != 0) return refuse("cannot sync the store's file");
            stamp_ = backing_stamp(fd_);
            if (stamp_.empty() || !write_file_atomic(opt.seal_path, seal_text(seal_, stamp_))) return refuse("cannot write the seal");
        } else {
            stamp_ = "anonymous";
        }
        plan_ = plan;
        open_ = true;
        return true;
    }

    // A warm restart on a file-backed store: nothing is read from the sources but their
    // fingerprints. Refused, with the part named, when any component differs from the seal.
    bool reuse(const StorePlan& plan, const ResidentMask& resident, const SourceMap& map, const SourceFiles& files, const OpenOptions& opt) {
        close();
        if (opt.backing == Backing::AnonymousThp) return refuse("an anonymous store cannot be reused");
        if (opt.backing_path.empty() || opt.seal_path.empty()) return refuse("a file-backed store needs a backing path and a seal path");
        if (!common(plan, resident, map, files, opt)) return false;
        std::string text, stamp;
        SealParts stored;
        const char* why = nullptr;
        if (!read_small_file(opt.seal_path, &text)) return refuse("there is no seal: the store was never completed");
        if (!parse_seal_text(text, &stored, &stamp, &why)) return refuse(why);
        if ((why = seal_mismatch(stored, seal_)) != nullptr) return refuse(why);
        fd_ = ::open(opt.backing_path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
        struct stat st;
        if (fd_ < 0 || ::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) return refuse("the store's file is missing");
        if (uint64_t(st.st_size) != plan.mapping_B || backing_stamp(fd_) != stamp) return refuse("the store's file is not the one that was sealed");
        if (!mapping_.map(plan.mapping_B, plan.align, opt.backing, fd_, opt.require_thp, &why)) return refuse(why);
        stamp_ = stamp;
        plan_ = plan;
        reused_ = true;
        open_ = true;
        return true;
    }

    // The cold record of (layer, expert), or nullptr when the store is closed or the record is resident.
    const uint8_t* record(int layer, int expert) const {
        if (!open_ || layer < 1 || layer > kLayers || expert < 0 || expert >= plan_.schedule.experts) return nullptr;
        const int32_t at = plan_.index_of(layer, expert);
        if (at < 0) return nullptr;
        return mapping_.base() + plan_.layer[size_t(layer - 1)].offset + uint64_t(at) * plan_.schedule.band[band_of(layer)].record_B;
    }
    void close() {
        mapping_.reset();
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1; open_ = false; reused_ = false; refused_ = nullptr;
        stats_ = PopulateStats(); admission_ = Admission(); seal_ = SealParts(); stamp_.clear(); plan_ = StorePlan();
    }
    bool is_open() const { return open_; }
    bool reused() const { return reused_; }
    bool thp_advised() const { return mapping_.thp_advised(); }
    const char* refused() const { return refused_; }
    const SealParts& seal() const { return seal_; }
    const std::string& stamp() const { return stamp_; }
    const PopulateStats& stats() const { return stats_; }
    const Admission& admission() const { return admission_; }
    const StorePlan& plan() const { return plan_; }
    uint64_t pinned_bytes() const { return mapping_.bytes(); }

private:
    bool refuse(const char* why) {
        mapping_.reset();
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1; open_ = false; reused_ = false;
        refused_ = why ? why : "refused";
        return false;
    }
    // Checks that every caller needs: the plan, the fingerprints, the seal of what is there now,
    // and admission against the host as it is before the store takes a byte.
    bool common(const StorePlan& plan, const ResidentMask& resident, const SourceMap& map, const SourceFiles& files, const OpenOptions& opt) {
        const char* why = nullptr;
        if (!verify_plan(plan, &why)) return refuse(why);
        if (plan.kept_unreplaced_B != 0) return refuse("a plan that keeps replaced slabs is a negative control and is never built");
        if (resident.experts != plan.schedule.experts || resident.bits.size() != mask_bytes(plan.schedule.experts)) return refuse("the resident mask is not for this plan");
        for (int layer = 1; layer <= kLayers; ++layer)
            for (int e = 0; e < plan.schedule.experts; ++e)
                if (resident.test(layer, e) != (plan.index_of(layer, e) < 0)) return refuse("the resident mask is not the one the plan was made with");
        Fingerprint fp[kSources];
        uint64_t size_B[kSources] = {0, 0, 0};
        for (int k = 0; k < kSources; ++k) {
            if (!source_used(plan.schedule, Source(k))) continue;
            if (!fingerprint_fd(files.fd[k], &fp[k], &why)) return refuse(why);
            fp[k].declared = files.expect[k].declared;
            if (files.check[k] && fp[k] != files.expect[k])
                return refuse(k == 0 ? "the base pack does not have the expected fingerprint"
                            : k == 1 ? "the early sidecar does not have the expected fingerprint" : "the late sidecar does not have the expected fingerprint");
            size_B[k] = fp[k].size_B;
        }
        if (!valid_source_map(plan.schedule, map, size_B, &why)) return refuse(why);
        seal_ = make_seal(plan, resident, map, fp);
        AdmissionInput in;
        in.cold_pinned_B = plan.mapping_B;
        in.h_raw_pinned_delta_B = opt.h_raw_pinned_delta_B;
        in.other_pending_B = opt.other_pending_B;
        in.pin_cap_B = opt.pin_cap_B;
        in.floor_B = opt.populate.floor_B;
        if (!probe_host(opt.populate.probe, &in.host)) return refuse("the host's memory could not be read");
        admission_ = admit(in);
        if (!admission_.ok) return refuse(admission_.refused);
        return true;
    }

    Mapping mapping_;
    int fd_ = -1;
    bool open_ = false, reused_ = false;
    const char* refused_ = nullptr;
    StorePlan plan_;
    SealParts seal_;
    std::string stamp_;
    PopulateStats stats_;
    Admission admission_;
};

}  // namespace k31_hetero_store
