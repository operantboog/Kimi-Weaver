"""Build an isolated Strata backend source with optional HugeColdStore backing."""
import argparse
import json
from pathlib import Path
import re
import shutil

STORE_HELPERS = r"""
    using DirectStore = k31_chimera::HugeColdStore;
    struct DirectLayer {
        std::array<DirectStore::Source, 3> slab;
        std::array<uint8_t, 616> widths{};
        unsigned resident_width(unsigned expert) const { return widths.at(expert); }
    };

    static const char* direct_store_index() {
        const char* value = std::getenv("K31_STRATA_DIRECT_COLD_INDEX");
        return value && *value ? value : nullptr;
    }

    static bool direct_full_seed_plan() {
        return direct_store_index() && env_int("K31_STRATA_DIRECT_FULL_SEEDS", 0, 0, 1) != 0;
    }

    std::vector<DirectLayer> direct_store_sources(const char* index) {
        std::ifstream input(index);
        if (!input) throw std::runtime_error("open Strata direct source index");
        std::vector<DirectLayer> result(K31_MOE_LAYERS);
        size_t records = 0;
        for (int il = 0, slab = 0; input >> il >> slab;) {
            if (il < 1 || il > K31_MOE_LAYERS || slab < 0 || slab >= 3)
                throw std::runtime_error("Strata direct source index coordinate");
            auto& source = result[il - 1].slab[slab];
            if (!source.path.empty() || !(input >> source.offset >> source.bytes >> std::quoted(source.path)) ||
                source.path.empty() || source.bytes != 616 * K31_GATE_BYTES)
                throw std::runtime_error("Malformed Strata direct source index record");
            ++records;
        }
        if (!input.eof() || records != K31_MOE_LAYERS * 3)
            throw std::runtime_error("Incomplete Strata direct source index");

        for (int il = 1; il <= K31_MOE_LAYERS; ++il) {
            auto& widths = result[il - 1].widths;
            std::vector<int> full_seeds;
            for (int g = 0; g < n_gpus_; ++g) {
                const auto& ctx = gpus_[g];
                for (int slot = ctx.layer_beg[il]; slot < ctx.layer_end[il]; ++slot) {
                    if (ctx.slot_width(slot) == 12) {
                        const int expert = ctx.slot_seeds[slot];
                        if (expert < 0 || expert >= 616 || widths[expert])
                            throw std::runtime_error("Strata direct full-width seed");
                        widths[expert] = 12;
                        full_seeds.push_back(expert);
                    }
                }
            }
            if (direct_full_seed_plan()) {
                const auto mutable_count = std::min(full_seeds.size(), size_t(
                    env_int("K31_STRATA_DIRECT_MUTABLE_FULL_PER_LAYER", 1, 1, 4)));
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

    void check_direct_vram(bool registered) const {
        constexpr size_t mib = 1ull << 20;
        constexpr size_t pte_reserve = 800 * mib;
        const char* phase = registered ? "registered" : "admission";
        int previous_device = 0;
        const auto check_cuda = [](cudaError_t result, const char* operation) {
            if (result != cudaSuccess)
                throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
        };
        check_cuda(cudaGetDevice(&previous_device), "get device before Strata direct VRAM check");
        try {
            for (const auto& gpu : gpus_) {
                size_t free = 0, total = 0;
                const size_t floor = (gpu.dev_id == 0 ? 1800u : 512u) * mib;
                const size_t required = floor + (registered ? 0 : pte_reserve);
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
        if (!direct_cold_store_) direct_sources_ = direct_store_sources(index);
        const auto& layer = direct_sources_.at(il - 1);
        check_direct_source(layer.slab[0], args.gate_exps->data, mappings);
        check_direct_source(layer.slab[1], args.up_exps->data, mappings);
        check_direct_source(layer.slab[2], args.down_exps->data, mappings);
        if (direct_cold_store_) return;

        check_direct_vram(false);
        auto layout = DirectStore::make_layout(direct_sources_);
        const size_t bytes = layout.mapping_bytes;
        const size_t frozen = size_t(K31_MOE_LAYERS) * 616 - layout.payload_bytes / K31_EXP_BYTES;
        fprintf(stderr, "[K31-Strata DIRECT PLAN] full_seed_plan=%d frozen_full=%zu packed_bytes=%zu available_bytes=%zu\n",
                int(direct_full_seed_plan()), frozen, bytes, k31_host_budget::read().available);
        auto options = DirectStore::default_options();
        options.manifest = "/var/tmp/k31-coldstore/strata616.cold.json";
        auto store = std::make_unique<DirectStore>(std::move(layout), options);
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
"""

def once(text, needle, replacement):
    found = text.count(needle)
    if found != 1:
        raise ValueError(f"Expected one Strata source anchor, saw {found}: {needle.splitlines()[0]}")
    return text.replace(needle, replacement, 1)


def adapt(text):
    text = once(text, '#include "k31_host_budget.h"',
                '#include "k31_host_budget.h"\n#include <iomanip>\n#include <filesystem>\n#include <memory>\n'
                '#include "chimera_v13_cold_store.hpp"')
    text = once(text, "    static size_t reclaim_gguf_cache(", STORE_HELPERS + "\n    static size_t reclaim_gguf_cache(")
    text = once(text, "    PinSpans pin_spans_;",
                "    PinSpans pin_spans_;\n    std::vector<DirectLayer> direct_sources_;\n"
                "    std::unique_ptr<DirectStore> direct_cold_store_;")
    text = once(text, "        pin_spans_.clear();",
                "        pin_spans_.clear();\n        direct_cold_store_.reset();\n        direct_sources_.clear();")
    text = once(text,
        "        const auto mappings = strides_ok && swizzle_host_ ? host_mappings() : std::vector<HostMapping>{};",
        """        const char* direct = direct_store_index();
        const auto mappings = strides_ok && (swizzle_host_ || direct) ? host_mappings() : std::vector<HostMapping>{};""")
    text = once(text,
        "        const bool do_transpose = swizzle_host_ && strides_ok && writable_ok;",
        """        if (direct) {
            if (!is_matry12 || !mixed_arena_ || E != 616 || n_gpus_ != 4 || il < 1 || il > K31_MOE_LAYERS)
                throw std::runtime_error("Strata direct cold store requires four GPUs and the mixed Matryoshka arena");
            ensure_direct_store(direct, il, args, mappings);
        }
        const bool do_transpose = !direct && swizzle_host_ && strides_ok && writable_ok;""")
    text = once(text,
        "            desc = {};\n            if (do_transpose) {",
        """            desc = {};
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
            } else if (do_transpose) {""")
    text = once(text, "        const bool priority_pin = pin_supported_ &&",
                "        const bool priority_pin = !direct && pin_supported_ &&")
    text = once(text, "        register_cold_intervals(il, E, 0, priority_pin ? 2 : 3);",
                "        if (!direct) register_cold_intervals(il, E, 0, priority_pin ? 2 : 3);")
    text = once(text, "                    if (e0 < 0 || uniq_pos_of[e0] >= 0) continue;",
                "                    if (e0 < 0 || uniq_pos_of[e0] >= 0 || direct_fixed(il, e0)) continue;")
    text = once(text,
        "                const auto value = k31_mixed_arena::demand(schedule, decode_top_k_, tier_b_stripes_,",
        "                auto value = k31_mixed_arena::demand(schedule, decode_top_k_, tier_b_stripes_,")
    text = once(text,
        "                seeds = k31_mixed_arena::pack(raw_decode_counts_[il], 616, budgets, tier_b_stripes_, value);",
        "                if (direct_full_seed_plan()) value.prefix = 0;\n"
        "                seeds = k31_mixed_arena::pack(raw_decode_counts_[il], 616, budgets, tier_b_stripes_, value);")
    return text


def prepare_index(manifest):
    slabs = {"gate": 0, "up": 1, "down": 2}
    rows = {}
    for item in json.loads(manifest.read_text())["expert_refs"]:
        matched = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", item["name"])
        if not matched or item["bytes"] != 616 * 2_838_528 or item["type"] != 16:
            raise ValueError(f"Invalid routed IQ2_XXS tensor {item['name']}")
        layer, name = matched.groups()
        key = int(layer), slabs[name]
        if key in rows:
            raise ValueError(f"Repeated routed IQ2_XXS tensor {key}")
        file = Path(item["path"])
        if item["offset"] < 0 or item["offset"] + item["bytes"] > file.stat().st_size:
            raise ValueError(f"Invalid routed tensor range {item['name']}")
        rows[key] = item
    if set(rows) != {(layer, slab) for layer in range(1, 93) for slab in range(3)}:
        raise ValueError("Expected 92 complete routed layers")
    return "".join(f"{layer}\t{slab}\t{item['offset']}\t{item['bytes']}\t"
                   f"{json.dumps(item['path'], ensure_ascii=False)}\n"
                   for (layer, slab), item in sorted(rows.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strata", type=Path, required=True)
    parser.add_argument("--chimera", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    target = root / "candidate"
    target.mkdir(exist_ok=True)
    for name in ("k31_strata_backend.h", "k31_host_budget.h", "k31_mixed_arena.h",
                 "k31_prefill_3tier_csr.cuh", "iq2_xxs_tables.cuh"):
        shutil.copyfile(args.strata / name, target / name)
    shutil.copyfile(args.chimera / "speedfirst_state_vault.hpp", target / "speedfirst_state_vault.hpp")
    store = (args.chimera / "chimera_v13_cold_store.hpp").read_text()
    (target / "chimera_v13_cold_store.hpp").write_text(
        once(store, 'options.backing_directory / "kimi616e.cold"', 'options.backing_directory / "strata616.cold"'))
    (target / "k31_strata_backend.cu").write_text(adapt((args.strata / "k31_strata_backend.cu").read_text()))
    (root / "source-index.tsv").write_text(prepare_index(args.manifest))


if __name__ == "__main__":
    main()
