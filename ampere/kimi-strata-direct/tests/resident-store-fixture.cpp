#include "chimera_v13_cold_store.hpp"
#include <cassert>
#include <iostream>

using Store = k31_chimera::HugeColdStore;
constexpr size_t rb = 8192, experts = 12, group = rb * experts;
struct SourceLayer {
    std::array<Store::Source, 3> slab;
    std::array<unsigned, experts> widths;
    unsigned resident_width(unsigned index) const { return widths[index]; }
};

int main(int argc, char** argv) {
    assert(argc == 3);
    const std::filesystem::path root(argv[1]), tmpfs(argv[2]);
    std::filesystem::create_directories(root);
    if (!tmpfs.empty()) std::filesystem::create_directories(tmpfs);
    std::vector<uint8_t> bytes(6 * group + 4097);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i / rb * 23 + i % 251);
    const auto source = root / "weights.bin";
    {
        std::ofstream out(source, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        assert(out.good());
    }
    std::vector<SourceLayer> layers(2);
    for (size_t li = 0; li < layers.size(); ++li) {
        layers[li].widths = {12, 8, 0, 0, 12, 0, 8, 0, 0, 12, 0, 0};
        for (size_t slab = 0; slab < 3; ++slab)
            layers[li].slab[slab] = {source.string(), 4097 + (li * 3 + slab) * group, group};
    }
    auto layout = [&] { return Store::make_layout(layers, {2, experts, rb}); };
    assert(layout().mapping_bytes == (12u << 20));
    assert(layout().payload_bytes == 6 * 9 * rb);
    auto check = [&](const Store& store) {
        for (size_t li = 0; li < layers.size(); ++li) for (size_t slab = 0; slab < 3; ++slab) {
            const auto* span = store.host(li, slab);
            assert(span && uintptr_t(span) % (2u << 20) == 0);
            int expected = 0;
            for (size_t e = 0; e < experts; ++e) {
                if (layers[li].widths[e] == 12) { assert(store.cold_offset(li, e) == -1); continue; }
                assert(store.cold_offset(li, e) == expected);
                const auto* original = bytes.data() + layers[li].slab[slab].offset + e * rb;
                assert(std::memcmp(span + expected * rb, original, rb) == 0);
                ++expected;
            }
            assert(expected == 9 && store.device(0, li, slab) == nullptr);
        }
    };
    {
        Store anon(layout(), {root / "absent", root / "anon.json", Store::minimum_free_bytes, true});
        assert(anon.backing() == "anonymous_thp");
        check(anon);
        Store deferred(layout(), {root / "absent", root / "deferred.json", Store::minimum_free_bytes, false});
        assert(deferred.backing() == "anonymous_deferred" && deferred.host(0, 0) == nullptr);
    }
    bool rejected = false;
    try {
        Store unsupported(layout(), {root / "absent", root / "not-written.json", UINT64_MAX, true});
    } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()).find("RAM floor") != std::string::npos;
    }
    assert(rejected);
    if (!tmpfs.empty()) {
        const Store::Options options{tmpfs, root / "shared.json", Store::minimum_free_bytes, true};
        const auto file = tmpfs / "strata616.cold";
        { Store fresh(layout(), options); assert(fresh.backing() == "tmpfs"); check(fresh); }
        const auto stamp = std::filesystem::last_write_time(file);
        { Store reused(layout(), options); check(reused); }
        assert(stamp == std::filesystem::last_write_time(file));
        { std::fstream edit(file, std::ios::in | std::ios::out | std::ios::binary); edit.put(char(0)); }
        { Store rebuilt(layout(), options); check(rebuilt); }
        assert(std::filesystem::remove(file) && std::filesystem::remove(tmpfs));
    }
    std::cout << "cold store fixture PASS\n";
}
