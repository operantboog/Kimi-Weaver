// Versioned read-only mmap loader, fail-closed validator, and strict backend
// environment parser for the Kimi K31 MXFP4 Down sidecar (L62..L92 default).
//
// Compiles cleanly under both g++ (-std=c++20) and nvcc (-std=c++17 -arch=sm_86)
// with zero GPU dependency for host unit/sanitizer testing.
#pragma once

#include "k31_mxfp4_down.cuh"
#include "k31_strata_fable.hpp"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace k31_mxfp4_sidecar {

// ============================================================================
// 1. Binary Header Layout (4096 B page/uint4-aligned, little-endian, v1)
// ============================================================================

inline constexpr char     kMagic[8]             = {'K', '3', '1', 'M', 'X', 'D', '0', '1'};
inline constexpr uint32_t kFormatVersion        = 1u;
inline constexpr uint32_t kHeaderBytes          = 4096u;
inline constexpr uint32_t kMaxGenericExperts    = 65536u;
inline constexpr uint32_t kK31MaxExperts        = 640u;
inline constexpr uint32_t kK31DefaultExperts    = 616u;
inline constexpr uint32_t kK31DefaultStartLayer = static_cast<uint32_t>(k31_mxfp4_down::kDefaultMxfp4StartLayer);
inline constexpr uint32_t kK31EndLayer          = static_cast<uint32_t>(k31_mxfp4_down::kMoeLayers);

// Exact D616-S3-LateMXFP4Down (L62..L92, 31 layers x 616 experts) byte accounting.
inline constexpr uint64_t kK31LateMxfp4Layers       = 31ULL;
inline constexpr uint64_t kK31LateMxfp4PayloadBytes =
    kK31LateMxfp4Layers * static_cast<uint64_t>(kK31DefaultExperts) *
    static_cast<uint64_t>(k31_mxfp4_down::kDownMxfp4Bytes);
inline constexpr uint64_t kK31LateMxfp4TotalBytes =
    static_cast<uint64_t>(kHeaderBytes) + kK31LateMxfp4PayloadBytes;
inline constexpr uint64_t kK31LateMxfp4DeltaBytes =
    kK31LateMxfp4Layers * static_cast<uint64_t>(kK31DefaultExperts) *
    static_cast<uint64_t>(k31_mxfp4_down::kDownMxfp4DeltaBytes);

static_assert(kK31LateMxfp4PayloadBytes == 111694184448ULL,
              "D616-S3-LateMXFP4Down gross payload must be 111,694,184,448 B (104.023 GiB)");
static_assert(kK31LateMxfp4DeltaBytes == 57489653760ULL,
              "D616-S3-LateMXFP4Down net delta over IQ2_XXS must be 57,489,653,760 B (+53.541 GiB)");
static_assert((kHeaderBytes % 16u) == 0u && (kHeaderBytes % 4096u) == 0u,
              "Sidecar header must be 4096 B page/uint4 aligned");

struct alignas(16) Mxfp4SidecarHeader {
    char     magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t start_layer;
    uint32_t end_layer;
    uint32_t n_experts;
    uint32_t rows;
    uint32_t cols;
    uint32_t flags;
    uint64_t bytes_per_mat;
    uint64_t payload_bytes;
    uint64_t total_file_bytes;
    uint8_t  payload_sha256[32];
    uint8_t  reserved[kHeaderBytes - 96u];
};

static_assert(sizeof(Mxfp4SidecarHeader) == kHeaderBytes, "Mxfp4SidecarHeader must be exactly 4096 bytes");
static_assert(offsetof(Mxfp4SidecarHeader, magic) == 0u, "magic offset");
static_assert(offsetof(Mxfp4SidecarHeader, version) == 8u, "version offset");
static_assert(offsetof(Mxfp4SidecarHeader, header_bytes) == 12u, "header_bytes offset");
static_assert(offsetof(Mxfp4SidecarHeader, start_layer) == 16u, "start_layer offset");
static_assert(offsetof(Mxfp4SidecarHeader, end_layer) == 20u, "end_layer offset");
static_assert(offsetof(Mxfp4SidecarHeader, n_experts) == 24u, "n_experts offset");
static_assert(offsetof(Mxfp4SidecarHeader, rows) == 28u, "rows offset");
static_assert(offsetof(Mxfp4SidecarHeader, cols) == 32u, "cols offset");
static_assert(offsetof(Mxfp4SidecarHeader, flags) == 36u, "flags offset");
static_assert(offsetof(Mxfp4SidecarHeader, bytes_per_mat) == 40u, "bytes_per_mat offset");
static_assert(offsetof(Mxfp4SidecarHeader, payload_bytes) == 48u, "payload_bytes offset");
static_assert(offsetof(Mxfp4SidecarHeader, total_file_bytes) == 56u, "total_file_bytes offset");
static_assert(offsetof(Mxfp4SidecarHeader, payload_sha256) == 64u, "payload_sha256 offset");
static_assert(offsetof(Mxfp4SidecarHeader, reserved) == 96u, "reserved offset");

inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (!out) return false;
    if (a != 0ULL && b > (std::numeric_limits<uint64_t>::max() / a)) return false;
    *out = a * b;
    return true;
}

inline bool add_u64_checked(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (!out) return false;
    if (b > (std::numeric_limits<uint64_t>::max() - a)) return false;
    *out = a + b;
    return true;
}

inline void set_err(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
}

inline bool validate_header(const Mxfp4SidecarHeader& hdr,
                            uint64_t actual_file_bytes,
                            bool require_k31_geometry,
                            std::string* err = nullptr) {
    if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
        set_err(err, "invalid sidecar magic (expected K31MXD01)");
        return false;
    }
    if (hdr.version != kFormatVersion) {
        set_err(err, "unsupported sidecar version (expected 1)");
        return false;
    }
    if (hdr.header_bytes != kHeaderBytes) {
        set_err(err, "invalid sidecar header_bytes (expected 4096)");
        return false;
    }
    if (hdr.flags != 0u) {
        set_err(err, "unsupported non-zero sidecar header flags");
        return false;
    }
    if (hdr.start_layer < 1u || hdr.start_layer > kK31EndLayer ||
        hdr.end_layer < hdr.start_layer || hdr.end_layer > kK31EndLayer) {
        set_err(err, "sidecar layer bounds outside [1, 92] or inverted");
        return false;
    }
    const uint32_t max_exp = require_k31_geometry ? kK31MaxExperts : kMaxGenericExperts;
    if (hdr.n_experts < 1u || hdr.n_experts > max_exp) {
        set_err(err, "sidecar n_experts out of allowed bounds");
        return false;
    }
    if (hdr.rows < 1u || hdr.cols < static_cast<uint32_t>(k31_mxfp4_down::kSubBlockElems) ||
        (hdr.cols % static_cast<uint32_t>(k31_mxfp4_down::kSubBlockElems)) != 0u) {
        set_err(err, "sidecar rows/cols invalid (cols must be positive multiple of 32)");
        return false;
    }

    const uint64_t row_bytes = (static_cast<uint64_t>(hdr.cols) / 2ULL) +
                               (static_cast<uint64_t>(hdr.cols) / 32ULL);
    uint64_t expected_bpm = 0ULL;
    if (!mul_u64_checked(static_cast<uint64_t>(hdr.rows), row_bytes, &expected_bpm) ||
        hdr.bytes_per_mat != expected_bpm) {
        set_err(err, "sidecar bytes_per_mat does not match rows * row_bytes");
        return false;
    }

    if (require_k31_geometry) {
        if (hdr.rows != static_cast<uint32_t>(k31_mxfp4_down::kDim) ||
            hdr.cols != static_cast<uint32_t>(k31_mxfp4_down::kInter) ||
            hdr.bytes_per_mat != static_cast<uint64_t>(k31_mxfp4_down::kDownMxfp4Bytes)) {
            set_err(err, "sidecar geometry does not match Kimi K31 Down (3584x3072, 5849088 B)");
            return false;
        }
    }

    const uint64_t n_layers = static_cast<uint64_t>(hdr.end_layer - hdr.start_layer) + 1ULL;
    uint64_t n_mats = 0ULL;
    uint64_t expected_payload = 0ULL;
    uint64_t expected_total = 0ULL;
    if (!mul_u64_checked(n_layers, static_cast<uint64_t>(hdr.n_experts), &n_mats) ||
        !mul_u64_checked(n_mats, hdr.bytes_per_mat, &expected_payload) ||
        !add_u64_checked(static_cast<uint64_t>(hdr.header_bytes), expected_payload, &expected_total)) {
        set_err(err, "sidecar size arithmetic overflow");
        return false;
    }

    if (hdr.payload_bytes != expected_payload) {
        set_err(err, "sidecar payload_bytes mismatch");
        return false;
    }
    if (hdr.total_file_bytes != expected_total) {
        set_err(err, "sidecar total_file_bytes mismatch");
        return false;
    }
    if (actual_file_bytes != expected_total) {
        set_err(err, "sidecar file size does not match header total_file_bytes");
        return false;
    }
    if (expected_total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        set_err(err, "sidecar file size exceeds address space");
        return false;
    }

    for (size_t i = 0; i < sizeof(hdr.reserved); ++i) {
        if (hdr.reserved[i] != 0u) {
            set_err(err, "sidecar reserved header region contains non-zero bytes");
            return false;
        }
    }
    return true;
}

// ============================================================================
// 2. Read-Only RAII Mxfp4DownSidecar Loader
// ============================================================================

class Mxfp4DownSidecar {
public:
    Mxfp4DownSidecar() noexcept = default;
    ~Mxfp4DownSidecar() noexcept { close(); }

    Mxfp4DownSidecar(const Mxfp4DownSidecar&) = delete;
    Mxfp4DownSidecar& operator=(const Mxfp4DownSidecar&) = delete;

    Mxfp4DownSidecar(Mxfp4DownSidecar&& other) noexcept
        : base_(other.base_),
          mapped_bytes_(other.mapped_bytes_),
          header_(other.header_) {
        other.base_ = nullptr;
        other.mapped_bytes_ = 0;
        std::memset(&other.header_, 0, sizeof(other.header_));
    }

    Mxfp4DownSidecar& operator=(Mxfp4DownSidecar&& other) noexcept {
        if (this != &other) {
            close();
            base_ = other.base_;
            mapped_bytes_ = other.mapped_bytes_;
            header_ = other.header_;
            other.base_ = nullptr;
            other.mapped_bytes_ = 0;
            std::memset(&other.header_, 0, sizeof(other.header_));
        }
        return *this;
    }

    bool open(const char* path, std::string* err = nullptr, bool require_k31_geometry = true) {
        close();
        if (path == nullptr || path[0] == '\0') {
            set_err(err, "sidecar path is null or empty");
            return false;
        }

        const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            set_err(err, std::string("failed to open sidecar read-only: ") + std::strerror(errno));
            return false;
        }

        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            const int saved = errno;
            ::close(fd);
            set_err(err, std::string("failed to stat sidecar: ") + std::strerror(saved));
            return false;
        }
        if (!S_ISREG(st.st_mode)) {
            ::close(fd);
            set_err(err, "sidecar path is not a regular file");
            return false;
        }
        if (st.st_size < static_cast<off_t>(kHeaderBytes)) {
            ::close(fd);
            set_err(err, "sidecar file smaller than 4096-byte header");
            return false;
        }

        Mxfp4SidecarHeader hdr{};
        uint8_t* dst = reinterpret_cast<uint8_t*>(&hdr);
        size_t got = 0;
        while (got < sizeof(hdr)) {
            const ssize_t n = ::read(fd, dst + got, sizeof(hdr) - got);
            if (n < 0) {
                if (errno == EINTR) continue;
                const int saved = errno;
                ::close(fd);
                set_err(err, std::string("failed to read sidecar header: ") + std::strerror(saved));
                return false;
            }
            if (n == 0) {
                ::close(fd);
                set_err(err, "unexpected EOF while reading sidecar header");
                return false;
            }
            got += static_cast<size_t>(n);
        }

        const uint64_t actual_size = static_cast<uint64_t>(st.st_size);
        if (!validate_header(hdr, actual_size, require_k31_geometry, err)) {
            ::close(fd);
            return false;
        }

        void* mapped = ::mmap(nullptr, static_cast<size_t>(actual_size), PROT_READ, MAP_PRIVATE, fd, 0);
        const int mmap_errno = errno;
        ::close(fd);
        if (mapped == MAP_FAILED) {
            set_err(err, std::string("mmap failed for sidecar: ") + std::strerror(mmap_errno));
            return false;
        }

        if (std::memcmp(mapped, &hdr, sizeof(hdr)) != 0) {
            ::munmap(mapped, static_cast<size_t>(actual_size));
            set_err(err, "sidecar header changed during open (TOCTOU mismatch)");
            return false;
        }

        base_ = static_cast<const uint8_t*>(mapped);
        mapped_bytes_ = static_cast<size_t>(actual_size);
        header_ = hdr;
        return true;
    }

    void close() noexcept {
        if (base_ != nullptr) {
            (void)::munmap(const_cast<uint8_t*>(base_), mapped_bytes_);
            base_ = nullptr;
        }
        mapped_bytes_ = 0;
        std::memset(&header_, 0, sizeof(header_));
    }

    bool is_open() const noexcept { return base_ != nullptr; }
    const Mxfp4SidecarHeader& header() const noexcept { return header_; }
    uint32_t start_layer() const noexcept { return header_.start_layer; }
    uint32_t end_layer() const noexcept { return header_.end_layer; }
    uint32_t n_layers() const noexcept {
        return is_open() ? (header_.end_layer - header_.start_layer + 1u) : 0u;
    }
    uint32_t n_experts() const noexcept { return header_.n_experts; }
    uint32_t rows() const noexcept { return header_.rows; }
    uint32_t cols() const noexcept { return header_.cols; }
    uint64_t bytes_per_mat() const noexcept { return header_.bytes_per_mat; }
    uint64_t payload_bytes() const noexcept { return header_.payload_bytes; }
    size_t mapped_bytes() const noexcept { return mapped_bytes_; }

    bool has_layer(int layer) const noexcept {
        if (!is_open() || layer < 1) return false;
        const uint32_t u = static_cast<uint32_t>(layer);
        return u >= header_.start_layer && u <= header_.end_layer;
    }

    bool matches_layer_range(int start_l, int end_l = k31_mxfp4_down::kMoeLayers) const noexcept {
        if (!is_open() || start_l < 1 || end_l < start_l) return false;
        return header_.start_layer == static_cast<uint32_t>(start_l) &&
               header_.end_layer == static_cast<uint32_t>(end_l);
    }

    bool covers_layer_range(int start_l, int end_l = k31_mxfp4_down::kMoeLayers) const noexcept {
        if (!is_open() || start_l < 1 || end_l < start_l) return false;
        return header_.start_layer <= static_cast<uint32_t>(start_l) &&
               header_.end_layer >= static_cast<uint32_t>(end_l);
    }

    bool expert_offset_bytes(int layer, int expert, uint64_t* out_offset) const noexcept {
        if (!is_open() || out_offset == nullptr) return false;
        if (!has_layer(layer) || expert < 0) return false;
        const uint32_t ue = static_cast<uint32_t>(expert);
        if (ue >= header_.n_experts) return false;

        const uint64_t l_idx = static_cast<uint64_t>(static_cast<uint32_t>(layer) - header_.start_layer);
        uint64_t mat_idx = 0ULL;
        uint64_t rel_off = 0ULL;
        uint64_t abs_off = 0ULL;
        uint64_t end_off = 0ULL;
        if (!mul_u64_checked(l_idx, static_cast<uint64_t>(header_.n_experts), &mat_idx) ||
            !add_u64_checked(mat_idx, static_cast<uint64_t>(ue), &mat_idx) ||
            !mul_u64_checked(mat_idx, header_.bytes_per_mat, &rel_off) ||
            !add_u64_checked(static_cast<uint64_t>(header_.header_bytes), rel_off, &abs_off) ||
            !add_u64_checked(abs_off, header_.bytes_per_mat, &end_off) ||
            end_off > static_cast<uint64_t>(mapped_bytes_)) {
            return false;
        }
        *out_offset = abs_off;
        return true;
    }

    const uint8_t* expert_ptr(int layer, int expert) const noexcept {
        uint64_t off = 0ULL;
        if (!expert_offset_bytes(layer, expert, &off)) return nullptr;
        return base_ + static_cast<size_t>(off);
    }

    const uint8_t* payload_data() const noexcept {
        return is_open() ? (base_ + static_cast<size_t>(header_.header_bytes)) : nullptr;
    }

private:
    const uint8_t*     base_         = nullptr;
    size_t             mapped_bytes_ = 0;
    Mxfp4SidecarHeader header_{};
};

// ============================================================================
// 3. Strict Default-Off Backend Stitch Env Parser & Floor/Dispatch Helpers
// ============================================================================

struct BackendStitchEnvConfig {
    k31_mxfp4_down::MixedDownEnvConfig mixed_down{};
    std::string                        sidecar_path;
    bool                               card_floor_v2 = false; // Default OFF
    bool                               valid         = true;
    const char*                        error_var     = nullptr;
    const char*                        error_msg     = nullptr;
};

// Strict boolean 0|1 parser: unset -> false, "0" -> false, "1" -> true; everything else fails closed.
inline bool parse_strict_flag01(const char* raw, bool* out_val) noexcept {
    if (out_val == nullptr) return false;
    if (raw == nullptr) {
        *out_val = false;
        return true;
    }
    if (std::strcmp(raw, "0") == 0) {
        *out_val = false;
        return true;
    }
    if (std::strcmp(raw, "1") == 0) {
        *out_val = true;
        return true;
    }
    return false;
}

template <typename EnvLookup>
inline BackendStitchEnvConfig parse_backend_stitch_env_with(EnvLookup&& lookup) {
    BackendStitchEnvConfig cfg{};

    bool floor_v2 = false;
    if (!parse_strict_flag01(lookup("K31_STRATA_CARD_FLOOR_V2"), &floor_v2)) {
        cfg.valid     = false;
        cfg.error_var = "K31_STRATA_CARD_FLOOR_V2";
        cfg.error_msg = "expected strict '0' or '1'";
        return cfg;
    }
    cfg.card_floor_v2 = floor_v2;

    cfg.mixed_down = k31_mxfp4_down::parse_mixed_down_env_with(lookup);
    if (!cfg.mixed_down.valid) {
        cfg.valid     = false;
        cfg.error_var = cfg.mixed_down.error_var;
        cfg.error_msg = cfg.mixed_down.error_msg;
        return cfg;
    }

    const char* sidecar_val = lookup("K31_STRATA_MXFP4_DOWN_SIDECAR");
    if (!cfg.mixed_down.enabled) {
        if (sidecar_val != nullptr) {
            cfg.valid     = false;
            cfg.error_var = "K31_STRATA_MXFP4_DOWN_SIDECAR";
            cfg.error_msg = "sidecar path rejected while K31_STRATA_MIXED_DOWN_FORMAT is off";
            return cfg;
        }
        return cfg;
    }

    if (sidecar_val == nullptr || sidecar_val[0] == '\0') {
        cfg.valid     = false;
        cfg.error_var = "K31_STRATA_MXFP4_DOWN_SIDECAR";
        cfg.error_msg = "non-empty sidecar path required when K31_STRATA_MIXED_DOWN_FORMAT=mxfp4";
        return cfg;
    }
    cfg.sidecar_path = sidecar_val;
    return cfg;
}

inline BackendStitchEnvConfig parse_backend_stitch_env() {
    return parse_backend_stitch_env_with([](const char* name) noexcept -> const char* {
        return std::getenv(name);
    });
}

// Reserve floor selector: exact legacy minimum_free() when card_floor_v2 is false,
// switching to minimum_free_v2(registered) only when K31_STRATA_CARD_FLOOR_V2=1.
inline constexpr size_t effective_minimum_free(int rank, bool headless, bool registered, bool card_floor_v2) {
    return card_floor_v2
               ? k31_strata_fable::minimum_free_v2(registered)
               : k31_strata_fable::minimum_free(rank, headless, registered);
}

// Kernel template width selection for n_tok in [1, 8]:
//   1 -> W=1, 2..3 -> W=3, 4..5 -> W=5, 6..8 -> W=7 (with W=1 tail pass for token 7 when n_tok==8).
inline constexpr int mxfp4_primary_width(int n_tok) noexcept {
    if (n_tok <= 0 || n_tok > k31_mxfp4_down::kMaxActiveTokens) return 0;
    if (n_tok == 1) return 1;
    if (n_tok <= 3) return 3;
    if (n_tok <= 5) return 5;
    return 7;
}

inline constexpr bool mxfp4_needs_tok7_tail(int n_tok) noexcept {
    return n_tok == k31_mxfp4_down::kMaxActiveTokens;
}

} // namespace k31_mxfp4_sidecar
