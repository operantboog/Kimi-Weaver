// Host ASan+UBSan+TSan fixture for kimi-strata-direct/csrc/k31_mxfp4_sidecar.hpp.
// Verifies binary sidecar mmap/validation, overflow guards, fail-closed env parsing,
// default-off preservation, card-floor-v2 toggle, dispatch width table, and TSan-clean
// concurrent readers. CPU-only (no GPU, no model weights, no private paths).

#include "k31_mxfp4_sidecar.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

using namespace k31_mxfp4_down;
using namespace k31_mxfp4_sidecar;

std::atomic<int> g_checks{0};

void check(bool cond, const char* msg, int line) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(cond) check((cond), #cond, __LINE__)

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        std::string tmpl = "/tmp/k31-mxfp4-stitch-XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* made = ::mkdtemp(buf.data());
        CHECK(made != nullptr);
        path = made;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

Mxfp4SidecarHeader make_valid_header(uint32_t start_layer,
                                     uint32_t end_layer,
                                     uint32_t n_experts,
                                     uint32_t rows,
                                     uint32_t cols) {
    Mxfp4SidecarHeader hdr{};
    std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
    hdr.version      = kFormatVersion;
    hdr.header_bytes = kHeaderBytes;
    hdr.start_layer  = start_layer;
    hdr.end_layer    = end_layer;
    hdr.n_experts    = n_experts;
    hdr.rows         = rows;
    hdr.cols         = cols;
    hdr.flags        = 0u;
    const uint64_t row_b = (static_cast<uint64_t>(cols) / 2ULL) + (static_cast<uint64_t>(cols) / 32ULL);
    hdr.bytes_per_mat    = static_cast<uint64_t>(rows) * row_b;
    const uint64_t n_layers = static_cast<uint64_t>(end_layer - start_layer + 1u);
    hdr.payload_bytes    = n_layers * static_cast<uint64_t>(n_experts) * hdr.bytes_per_mat;
    hdr.total_file_bytes = static_cast<uint64_t>(kHeaderBytes) + hdr.payload_bytes;
    return hdr;
}

uint8_t pattern_byte(uint32_t layer, uint32_t expert, size_t offset, uint32_t cols) {
    const size_t r_bytes = row_total_bytes(static_cast<int>(cols));
    const size_t r_qs    = row_code_bytes(static_cast<int>(cols));
    const size_t in_row  = offset % r_bytes;
    const uint32_t mix   = static_cast<uint32_t>((layer * 131u) ^ (expert * 37u) ^ static_cast<uint32_t>(offset * 17u));
    if (in_row >= r_qs) {
        // Valid UE8M0 normal scale in [124, 131] (2^-3 .. 2^+4), never NaN (0xFF).
        return static_cast<uint8_t>(124u + (mix & 7u));
    }
    return static_cast<uint8_t>(mix & 0xFFu);
}

void write_sidecar_file(const std::filesystem::path& p,
                        const Mxfp4SidecarHeader& hdr,
                        const std::vector<uint8_t>& payload) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    CHECK(ofs.good());
    ofs.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    ofs.flush();
    CHECK(ofs.good());
}

std::vector<uint8_t> build_payload(const Mxfp4SidecarHeader& hdr) {
    std::vector<uint8_t> payload(static_cast<size_t>(hdr.payload_bytes), 0u);
    const uint32_t n_layers = hdr.end_layer - hdr.start_layer + 1u;
    for (uint32_t li = 0; li < n_layers; ++li) {
        const uint32_t layer = hdr.start_layer + li;
        for (uint32_t e = 0; e < hdr.n_experts; ++e) {
            const size_t mat_off = (static_cast<size_t>(li) * hdr.n_experts + e) *
                                   static_cast<size_t>(hdr.bytes_per_mat);
            for (size_t i = 0; i < static_cast<size_t>(hdr.bytes_per_mat); ++i) {
                payload[mat_off + i] = pattern_byte(layer, e, i, hdr.cols);
            }
        }
    }
    return payload;
}

void test_geometry_and_overflow_helpers() {
    CHECK(sizeof(Mxfp4SidecarHeader) == 4096u);
    CHECK(kK31LateMxfp4PayloadBytes == 111694184448ULL);
    CHECK(kK31LateMxfp4TotalBytes == 111694188544ULL);
    CHECK(kK31LateMxfp4DeltaBytes == 57489653760ULL);
    CHECK(kDownMxfp4Bytes == 5849088ULL);

    uint64_t out = 0;
    CHECK(mul_u64_checked(100ULL, 200ULL, &out) && out == 20000ULL);
    CHECK(!mul_u64_checked(std::numeric_limits<uint64_t>::max(), 2ULL, &out));
    CHECK(add_u64_checked(10ULL, 20ULL, &out) && out == 30ULL);
    CHECK(!add_u64_checked(std::numeric_limits<uint64_t>::max(), 1ULL, &out));

    // Dispatch width schedule for n_tok in [-1..10].
    CHECK(mxfp4_primary_width(-1) == 0 && !mxfp4_needs_tok7_tail(-1));
    CHECK(mxfp4_primary_width(0) == 0 && !mxfp4_needs_tok7_tail(0));
    CHECK(mxfp4_primary_width(1) == 1 && !mxfp4_needs_tok7_tail(1));
    CHECK(mxfp4_primary_width(2) == 3 && !mxfp4_needs_tok7_tail(2));
    CHECK(mxfp4_primary_width(3) == 3 && !mxfp4_needs_tok7_tail(3));
    CHECK(mxfp4_primary_width(4) == 5 && !mxfp4_needs_tok7_tail(4));
    CHECK(mxfp4_primary_width(5) == 5 && !mxfp4_needs_tok7_tail(5));
    CHECK(mxfp4_primary_width(6) == 7 && !mxfp4_needs_tok7_tail(6));
    CHECK(mxfp4_primary_width(7) == 7 && !mxfp4_needs_tok7_tail(7));
    CHECK(mxfp4_primary_width(8) == 7 && mxfp4_needs_tok7_tail(8));
    CHECK(mxfp4_primary_width(9) == 0 && !mxfp4_needs_tok7_tail(9));
}

void test_sidecar_roundtrip_and_corruption(const TempDir& td) {
    // 1. Compact multi-layer sidecar (L62..L64, 4 experts, 8x256).
    const auto hdr = make_valid_header(62u, 64u, 4u, 8u, 256u);
    const auto payload = build_payload(hdr);
    const auto good_path = td.path / "compact.bin";
    write_sidecar_file(good_path, hdr, payload);

    Mxfp4DownSidecar sc;
    std::string err;
    // Production K31 geometry check must reject compact 8x256 dimensions.
    CHECK(!sc.open(good_path.c_str(), &err, /*require_k31_geometry=*/true));
    CHECK(!sc.is_open());
    CHECK(!err.empty());

    // Generic geometry mode succeeds.
    err.clear();
    CHECK(sc.open(good_path.c_str(), &err, /*require_k31_geometry=*/false));
    CHECK(sc.is_open());
    CHECK(sc.start_layer() == 62u && sc.end_layer() == 64u && sc.n_layers() == 3u);
    CHECK(sc.n_experts() == 4u && sc.rows() == 8u && sc.cols() == 256u);
    CHECK(sc.bytes_per_mat() == 8ULL * 136ULL);
    CHECK(sc.mapped_bytes() == static_cast<size_t>(hdr.total_file_bytes));
    CHECK(sc.matches_layer_range(62, 64));
    CHECK(!sc.matches_layer_range(62, 92));
    CHECK(!sc.matches_layer_range(63, 64));
    CHECK(sc.covers_layer_range(62, 64));
    CHECK(sc.covers_layer_range(63, 64));
    CHECK(!sc.covers_layer_range(61, 64));

    // Exact pointer lookup & out-of-range nullptr guards.
    CHECK(!sc.has_layer(0) && !sc.has_layer(61) && !sc.has_layer(65) && !sc.has_layer(93));
    CHECK(sc.expert_ptr(61, 0) == nullptr);
    CHECK(sc.expert_ptr(65, 0) == nullptr);
    CHECK(sc.expert_ptr(62, -1) == nullptr);
    CHECK(sc.expert_ptr(62, 4) == nullptr);
    for (int l = 62; l <= 64; ++l) {
        CHECK(sc.has_layer(l));
        for (int e = 0; e < 4; ++e) {
            uint64_t off = 0;
            CHECK(sc.expert_offset_bytes(l, e, &off));
            const uint8_t* ptr = sc.expert_ptr(l, e);
            CHECK(ptr != nullptr);
            const size_t rel = static_cast<size_t>(off - kHeaderBytes);
            CHECK(std::memcmp(ptr, payload.data() + rel, static_cast<size_t>(hdr.bytes_per_mat)) == 0);
        }
    }

    // Move semantics preserve mapping and cleanly empty source.
    Mxfp4DownSidecar moved(std::move(sc));
    CHECK(!sc.is_open() && sc.expert_ptr(62, 0) == nullptr);
    CHECK(moved.is_open() && moved.expert_ptr(62, 0) != nullptr);
    Mxfp4DownSidecar moved2;
    moved2 = std::move(moved);
    CHECK(!moved.is_open() && moved2.is_open());

    // 2. Full K31 production geometry (L92..L92, 1 expert, 3584x3072 = 5,849,088 B + 4096 B).
    {
        const auto k31_hdr = make_valid_header(92u, 92u, 1u, static_cast<uint32_t>(kDim), static_cast<uint32_t>(kInter));
        CHECK(k31_hdr.bytes_per_mat == kDownMxfp4Bytes);
        CHECK(k31_hdr.total_file_bytes == kHeaderBytes + kDownMxfp4Bytes);
        const auto k31_payload = build_payload(k31_hdr);
        const auto k31_path = td.path / "k31_l92_e1.bin";
        write_sidecar_file(k31_path, k31_hdr, k31_payload);

        Mxfp4DownSidecar k31_sc;
        CHECK(k31_sc.open(k31_path.c_str(), &err, /*require_k31_geometry=*/true));
        CHECK(k31_sc.matches_layer_range(92, 92));
        const uint8_t* mat = k31_sc.expert_ptr(92, 0);
        CHECK(mat != nullptr);
        CHECK((reinterpret_cast<uintptr_t>(mat) % 4096u) == 0u);

        // Run actual MXFP4 Down matvec directly on mmap'd K31 matrix.
        std::vector<float> x(static_cast<size_t>(kInter), 0.0f);
        for (int c = 0; c < kInter; ++c) {
            x[static_cast<size_t>(c)] = static_cast<float>((c % 11) - 3) * 0.0625f;
        }
        std::vector<float> y(static_cast<size_t>(kDim), 0.0f);
        mxfp4_down_matvec_f32(mat, kDim, kInter, x.data(), 1, y.data(), false);
        bool any_nonzero = false;
        for (float v : y) {
            CHECK(std::isfinite(v));
            if (v != 0.0f) any_nonzero = true;
        }
        CHECK(any_nonzero);
    }

    // 3. Fail-closed validation checks.
    {
        Mxfp4DownSidecar bad;
        CHECK(!bad.open(nullptr, &err, false));
        CHECK(!bad.open("", &err, false));
        CHECK(!bad.open((td.path / "missing.bin").c_str(), &err, false));
        CHECK(!bad.open(td.path.c_str(), &err, false)); // directory rejected
    }

    // Too small (< 4096 B).
    {
        const auto p = td.path / "short.bin";
        std::ofstream ofs(p, std::ios::binary);
        ofs.write("K31MXD01", 8);
        ofs.close();
        Mxfp4DownSidecar bad;
        CHECK(!bad.open(p.c_str(), &err, false));
    }

    auto expect_bad_hdr = [&](const char* name, auto mutator) {
        auto h = hdr;
        mutator(h);
        const auto p = td.path / name;
        write_sidecar_file(p, h, payload);
        Mxfp4DownSidecar bad;
        CHECK(!bad.open(p.c_str(), &err, false));
        CHECK(!bad.is_open());
    };

    expect_bad_hdr("bad_magic.bin", [](Mxfp4SidecarHeader& h) { h.magic[7] = '2'; });
    expect_bad_hdr("bad_ver.bin", [](Mxfp4SidecarHeader& h) { h.version = 2u; });
    expect_bad_hdr("bad_hdr_sz.bin", [](Mxfp4SidecarHeader& h) { h.header_bytes = 2048u; });
    expect_bad_hdr("bad_flags.bin", [](Mxfp4SidecarHeader& h) { h.flags = 1u; });
    expect_bad_hdr("bad_start0.bin", [](Mxfp4SidecarHeader& h) { h.start_layer = 0u; });
    expect_bad_hdr("bad_end93.bin", [](Mxfp4SidecarHeader& h) { h.end_layer = 93u; });
    expect_bad_hdr("bad_invert.bin", [](Mxfp4SidecarHeader& h) { h.start_layer = 65u; h.end_layer = 64u; });
    expect_bad_hdr("bad_exp0.bin", [](Mxfp4SidecarHeader& h) { h.n_experts = 0u; });
    expect_bad_hdr("bad_rows0.bin", [](Mxfp4SidecarHeader& h) { h.rows = 0u; });
    expect_bad_hdr("bad_cols48.bin", [](Mxfp4SidecarHeader& h) { h.cols = 48u; });
    expect_bad_hdr("bad_bpm.bin", [](Mxfp4SidecarHeader& h) { h.bytes_per_mat += 16ULL; });
    expect_bad_hdr("bad_payload_sz.bin", [](Mxfp4SidecarHeader& h) { h.payload_bytes -= 1ULL; });
    expect_bad_hdr("bad_total_sz.bin", [](Mxfp4SidecarHeader& h) { h.total_file_bytes += 1ULL; });
    expect_bad_hdr("bad_reserved.bin", [](Mxfp4SidecarHeader& h) { h.reserved[1234] = 0xAAu; });

    // Truncated (-1 B) and trailing garbage (+1 B).
    {
        auto trunc_payload = payload;
        trunc_payload.pop_back();
        const auto p = td.path / "trunc.bin";
        write_sidecar_file(p, hdr, trunc_payload);
        Mxfp4DownSidecar bad;
        CHECK(!bad.open(p.c_str(), &err, false));
    }
    {
        auto extra_payload = payload;
        extra_payload.push_back(0u);
        const auto p = td.path / "extra.bin";
        write_sidecar_file(p, hdr, extra_payload);
        Mxfp4DownSidecar bad;
        CHECK(!bad.open(p.c_str(), &err, false));
    }
}

void test_env_parsing_and_floor_v2() {
    auto parse_map = [](const std::map<std::string, std::string>& env) {
        return parse_backend_stitch_env_with([&](const char* key) -> const char* {
            auto it = env.find(key);
            return (it == env.end()) ? nullptr : it->second.c_str();
        });
    };

    // 1. Default-off (nothing set): zero behavior change.
    {
        const auto cfg = parse_map({});
        CHECK(cfg.valid);
        CHECK(!cfg.mixed_down.enabled);
        CHECK(!cfg.card_floor_v2);
        CHECK(cfg.sidecar_path.empty());
    }
    // 2. Explicit off with no companion flags.
    {
        const auto cfg = parse_map({{"K31_STRATA_MIXED_DOWN_FORMAT", "off"}, {"K31_STRATA_CARD_FLOOR_V2", "0"}});
        CHECK(cfg.valid);
        CHECK(!cfg.mixed_down.enabled);
        CHECK(!cfg.card_floor_v2);
    }
    // 3. Fail-closed if auxiliary flags set while format is unset or off.
    {
        const auto c1 = parse_map({{"K31_STRATA_MIXED_DOWN_START_LAYER", "62"}});
        CHECK(!c1.valid && std::strcmp(c1.error_var, "K31_STRATA_MIXED_DOWN_START_LAYER") == 0);
        const auto c2 = parse_map({{"K31_STRATA_MXFP4_DOWN_SIDECAR", "/tmp/sidecar.bin"}});
        CHECK(!c2.valid && std::strcmp(c2.error_var, "K31_STRATA_MXFP4_DOWN_SIDECAR") == 0);
        const auto c3 = parse_map({{"K31_STRATA_MIXED_DOWN_FORMAT", "off"}, {"K31_STRATA_MXFP4_DOWN_SIDECAR", ""}});
        CHECK(!c3.valid && std::strcmp(c3.error_var, "K31_STRATA_MXFP4_DOWN_SIDECAR") == 0);
        const auto c4 = parse_map({{"K31_STRATA_MIXED_DOWN_FORMAT", "off"}, {"K31_STRATA_MIXED_DOWN_START_LAYER", "70"}});
        CHECK(!c4.valid && std::strcmp(c4.error_var, "K31_STRATA_MIXED_DOWN_START_LAYER") == 0);
    }
    // 4. Fail-closed if format=mxfp4 without non-empty sidecar path.
    {
        const auto c1 = parse_map({{"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"}});
        CHECK(!c1.valid && std::strcmp(c1.error_var, "K31_STRATA_MXFP4_DOWN_SIDECAR") == 0);
        const auto c2 = parse_map({{"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"}, {"K31_STRATA_MXFP4_DOWN_SIDECAR", ""}});
        CHECK(!c2.valid && std::strcmp(c2.error_var, "K31_STRATA_MXFP4_DOWN_SIDECAR") == 0);
    }
    // 5. Valid mxfp4 with default and custom start layers.
    {
        const auto c1 = parse_map({
            {"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"},
            {"K31_STRATA_MXFP4_DOWN_SIDECAR", "/tmp/l62_92.bin"},
        });
        CHECK(c1.valid && c1.mixed_down.enabled && c1.mixed_down.start_layer == 62);
        CHECK(c1.sidecar_path == "/tmp/l62_92.bin");
        CHECK(!c1.card_floor_v2);

        LayerDownFormatTable tbl;
        CHECK(LayerDownFormatTable::from_config(c1.mixed_down, &tbl));
        CHECK(tbl.mxfp4_layer_count() == 31 && tbl.iq2_layer_count() == 61);
        CHECK(tbl.format_for_layer(61) == DownFormat::kIq2Xxs);
        CHECK(tbl.format_for_layer(62) == DownFormat::kMxfp4);
        CHECK(tbl.format_for_layer(92) == DownFormat::kMxfp4);

        const auto c2 = parse_map({
            {"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"},
            {"K31_STRATA_MIXED_DOWN_START_LAYER", "1"},
            {"K31_STRATA_MXFP4_DOWN_SIDECAR", "/tmp/l1_92.bin"},
            {"K31_STRATA_CARD_FLOOR_V2", "1"},
        });
        CHECK(c2.valid && c2.mixed_down.enabled && c2.mixed_down.start_layer == 1 && c2.card_floor_v2);
    }
    // 6. Malformed format, start layer, and card_floor_v2 strings fail closed.
    for (const char* bad_fmt : {"", "MXFP4", "mxfp4 ", " mxfp4", "iq2", "1", "true"}) {
        const auto c = parse_map({{"K31_STRATA_MIXED_DOWN_FORMAT", bad_fmt}, {"K31_STRATA_MXFP4_DOWN_SIDECAR", "/tmp/a.bin"}});
        CHECK(!c.valid && std::strcmp(c.error_var, "K31_STRATA_MIXED_DOWN_FORMAT") == 0);
    }
    for (const char* bad_layer : {"", "0", "93", "062", "+62", "-1", " 62", "62 ", "0x3e", "62.0"}) {
        const auto c = parse_map({
            {"K31_STRATA_MIXED_DOWN_FORMAT", "mxfp4"},
            {"K31_STRATA_MIXED_DOWN_START_LAYER", bad_layer},
            {"K31_STRATA_MXFP4_DOWN_SIDECAR", "/tmp/a.bin"},
        });
        CHECK(!c.valid && std::strcmp(c.error_var, "K31_STRATA_MIXED_DOWN_START_LAYER") == 0);
    }
    for (const char* bad_flag : {"", "2", "00", "01", "+1", "-1", " 1", "1 ", "true", "false"}) {
        const auto c = parse_map({{"K31_STRATA_CARD_FLOOR_V2", bad_flag}});
        CHECK(!c.valid && std::strcmp(c.error_var, "K31_STRATA_CARD_FLOOR_V2") == 0);
    }

    // 7. Card floor policy toggle: legacy minimum_free vs minimum_free_v2.
    {
        const auto c_v2 = parse_map({{"K31_STRATA_CARD_FLOOR_V2", "1"}});
        CHECK(c_v2.valid && !c_v2.mixed_down.enabled && c_v2.card_floor_v2);
    }
    for (int rank = 0; rank < 4; ++rank) {
        for (bool headless : {false, true}) {
            for (bool registered : {false, true}) {
                CHECK(effective_minimum_free(rank, headless, registered, false) ==
                      k31_strata_fable::minimum_free(rank, headless, registered));
                CHECK(effective_minimum_free(rank, headless, registered, true) ==
                      k31_strata_fable::minimum_free_v2(registered));
            }
        }
    }
    // Concrete non-headless rank 0 delta check: 2600/1800 MiB legacy vs 1312/512 MiB v2.
    CHECK(effective_minimum_free(0, false, false, false) == 2600ULL * k31_strata_fable::mib);
    CHECK(effective_minimum_free(0, false, true, false) == 1800ULL * k31_strata_fable::mib);
    CHECK(effective_minimum_free(0, false, false, true) == 1312ULL * k31_strata_fable::mib);
    CHECK(effective_minimum_free(0, false, true, true) == 512ULL * k31_strata_fable::mib);
}

void test_tsan_concurrent_readers(const TempDir& td) {
    const auto hdr = make_valid_header(62u, 69u, 8u, 16u, 256u);
    const auto payload = build_payload(hdr);
    const auto path = td.path / "tsan_sidecar.bin";
    write_sidecar_file(path, hdr, payload);

    Mxfp4DownSidecar sc;
    std::string err;
    CHECK(sc.open(path.c_str(), &err, /*require_k31_geometry=*/false));

    std::vector<float> x(256u, 0.25f);
    std::vector<float> ref_y(16u, 0.0f);
    mxfp4_down_matvec_f32(sc.expert_ptr(65, 3), 16, 256, x.data(), 1, ref_y.data(), false);

    constexpr int kThreads = 6;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::vector<float> y(16u, 0.0f);
            for (int iter = 0; iter < 64; ++iter) {
                const int l = 62 + ((tid + iter) % 8);
                const int e = (tid * 3 + iter) % 8;
                const uint8_t* ptr = sc.expert_ptr(l, e);
                CHECK(ptr != nullptr);
                CHECK(ptr[0] == pattern_byte(static_cast<uint32_t>(l), static_cast<uint32_t>(e), 0, 256u));
                if (l == 65 && e == 3) {
                    mxfp4_down_matvec_f32(ptr, 16, 256, x.data(), 1, y.data(), false);
                    for (size_t r = 0; r < y.size(); ++r) {
                        CHECK(y[r] == ref_y[r]);
                    }
                }
                const auto cfg = parse_backend_stitch_env_with([tid](const char* key) -> const char* {
                    if (std::strcmp(key, "K31_STRATA_CARD_FLOOR_V2") == 0) return (tid & 1) ? "1" : "0";
                    return nullptr;
                });
                CHECK(cfg.valid && !cfg.mixed_down.enabled && cfg.card_floor_v2 == ((tid & 1) != 0));
            }
        });
    }
    for (auto& t : workers) t.join();
}

} // namespace

int main() {
    TempDir td;
    test_geometry_and_overflow_helpers();
    test_sidecar_roundtrip_and_corruption(td);
    test_env_parsing_and_floor_v2();
    test_tsan_concurrent_readers(td);
    std::printf("PASS mxfp4-stitch-fixture: checks=%d, failed=0\n", g_checks.load());
    return 0;
}
