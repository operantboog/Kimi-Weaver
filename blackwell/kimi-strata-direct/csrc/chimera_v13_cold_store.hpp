#pragma once
#include "k31_host_budget.h"
#include "speedfirst_state_vault.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <system_error>
#include <utility>
#include <linux/magic.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace k31_chimera {
namespace cold_store_detail {
inline constexpr size_t alignment = 2ull << 20;
inline constexpr size_t fingerprint_bytes = 1ull << 20;
inline constexpr size_t driver_reserve = 4ull << 30;
inline constexpr unsigned reader_count = 8;

inline std::system_error os_error(const std::string& operation) {
    return std::system_error(errno, std::generic_category(), operation);
}

inline size_t align_up(size_t value, size_t alignment_bytes) {
    if (value > SIZE_MAX - (alignment_bytes - 1)) throw std::overflow_error("cold store alignment");
    return (value + alignment_bytes - 1) & ~(alignment_bytes - 1);
}

struct File {
    int fd;
    explicit File(int descriptor) : fd(descriptor) {}
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { if (fd >= 0) close(fd); }
};

struct TemporaryFile {
    std::string path;
    File file;

    static int create(std::string& name) { return mkostemp(name.data(), O_CLOEXEC); }
    explicit TemporaryFile(const std::filesystem::path& name)
        : path(name.string() + ".XXXXXX"), file(create(path)) {}
    ~TemporaryFile() { if (file.fd >= 0 && !path.empty()) unlink(path.c_str()); }

    void publish(const std::filesystem::path& destination) {
        if (rename(path.c_str(), destination.c_str())) throw os_error("publish " + destination.string());
        path.clear();
    }
};

struct Mapping {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { reset(); }
    void reset() {
        if (base) munmap(base, bytes);
        base = nullptr;
        bytes = 0;
    }
    void map(size_t length, int fd, bool huge) {
        if (!length) return;
        if (huge) {
            void* mapped = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (mapped == MAP_FAILED) throw os_error("cold hugetlbfs mmap");
            base = static_cast<uint8_t*>(mapped);
            bytes = length;
            if (uintptr_t(base) % alignment) {
                reset();
                throw std::runtime_error("cold hugetlbfs base alignment");
            }
            return;
        }
        if (length > SIZE_MAX - alignment) throw std::overflow_error("cold mmap size");
        const size_t reservation_bytes = length + alignment;
        const int protection = fd < 0 ? PROT_READ | PROT_WRITE : PROT_NONE;
        void* reservation = mmap(nullptr, reservation_bytes, protection,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (reservation == MAP_FAILED) throw os_error("reserve aligned cold store");
        const auto first = reinterpret_cast<uintptr_t>(reservation);
        auto* aligned = reinterpret_cast<uint8_t*>(align_up(first, alignment));
        if (fd >= 0 && mmap(aligned, length, PROT_READ | PROT_WRITE,
                            MAP_FIXED | MAP_SHARED, fd, 0) == MAP_FAILED) {
            const auto error = os_error("map shared cold store");
            munmap(reservation, reservation_bytes);
            throw error;
        }
        const size_t prefix = uintptr_t(aligned) - first;
        if (prefix) munmap(reservation, prefix);
        munmap(aligned + length, alignment - prefix);
        base = aligned;
        bytes = length;
        if (fd < 0 && madvise(base, bytes, MADV_HUGEPAGE)) {
            const auto error = os_error("enable THP for anonymous cold store");
            reset();
            throw error;
        }
    }
};

inline void pread_all(int fd, uint8_t* output, size_t bytes, uint64_t offset) {
    while (bytes) {
        const auto n = pread(fd, output, bytes, off_t(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) throw os_error("cold shard pread");
        if (n == 0) throw std::runtime_error("short cold shard read");
        output += n;
        bytes -= size_t(n);
        offset += uint64_t(n);
    }
}

inline int drop_cache(int fd, uint64_t offset, size_t bytes) {
    const uint64_t page = size_t(sysconf(_SC_PAGESIZE));
    const auto first = (offset + page - 1) & ~(page - 1);
    const auto end = (offset + bytes) & ~(page - 1);
    return end <= first ? 0 : posix_fadvise(fd, off_t(first), off_t(end - first), POSIX_FADV_DONTNEED);
}

inline std::string digest_hex(const std::array<uint8_t, 32>& bytes) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(bytes.size() * 2);
    for (uint8_t byte : bytes) {
        result.push_back(hex[byte >> 4]);
        result.push_back(hex[byte & 15]);
    }
    return result;
}

inline std::string hash_span(int fd, uint64_t offset, size_t bytes) {
    std::array<uint8_t, 64 * 1024> buffer;
    k31vault::SHA256 hash;
    for (size_t done = 0; done < bytes;) {
        const size_t count = std::min(bytes - done, buffer.size());
        pread_all(fd, buffer.data(), count, offset + done);
        hash.update(buffer.data(), count);
        done += count;
    }
    drop_cache(fd, offset, bytes);
    return digest_hex(hash.finish());
}

inline std::string inode_stamp(const struct stat& st) {
    std::ostringstream out;
    out << st.st_dev << ':' << st.st_ino << ':' << st.st_size << ':'
        << st.st_mtim.tv_sec << ':' << st.st_mtim.tv_nsec << ':'
        << st.st_ctim.tv_sec << ':' << st.st_ctim.tv_nsec;
    return out.str();
}

inline struct stat file_stat(int fd, const std::string& path) {
    struct stat st{};
    if (fd < 0 || fstat(fd, &st)) throw os_error("stat " + path);
    if (!S_ISREG(st.st_mode) || st.st_size <= 0) throw std::runtime_error("invalid cold store file: " + path);
    return st;
}

inline void quote(std::ostream& out, const std::string& value) {
    constexpr char hex[] = "0123456789abcdef";
    out << '"';
    for (unsigned char byte : value) {
        if (byte < 32) out << "\\u00" << hex[byte >> 4] << hex[byte & 15];
        else {
            if (byte == '"' || byte == '\\') out << '\\';
            out << char(byte);
        }
    }
    out << '"';
}

inline void write_atomic(const std::filesystem::path& path, const std::string& contents) {
    TemporaryFile temp(path);
    if (temp.file.fd < 0) throw os_error("create " + path.string());
    for (size_t done = 0; done < contents.size();) {
        const auto n = write(temp.file.fd, contents.data() + done, contents.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw os_error("write " + path.string());
        done += size_t(n);
    }
    if (fsync(temp.file.fd)) throw os_error("sync " + path.string());
    temp.publish(path);
}

inline std::string read_seal(const std::filesystem::path& path) {
    std::ifstream file(path);
    std::string line;
    if (file) std::getline(file, line);
    return line;
}
}

// The source layer and slab indices are zero-based. A width-12 expert has no
// record in the store. Every other expert has its three complete original slabs.
class HugeColdStore {
public:
    static constexpr unsigned model_layers = 92;
    static constexpr unsigned model_experts = 616;
    static constexpr size_t model_slab_record_bytes = 2'838'528;
    // Host memory that must stay available while the store is registered. The machine's owner
    // set this on 12 December 2026: 20 to 25 GB is for the desktop and the rest of the host
    // memory is for the models. 19 GiB (20.4 GB) is the smallest whole GiB in that range.
    // It was 60 GiB before.
    static constexpr size_t minimum_free_bytes = 19ull << 30;
    static_assert(model_layers * 3ull * model_experts * model_slab_record_bytes == 482'595'176'448ull);

    struct Geometry { unsigned layers, experts; size_t record_bytes; };
    struct Source { std::string path; uint64_t offset; size_t bytes; };
    struct Region {
        Source source;
        size_t offset = 0, payload_bytes = 0;
    };
    struct Layer {
        std::array<Region, 3> slab;
        std::vector<uint8_t> widths;
        std::vector<int> cold_offset;
        std::vector<unsigned> cold_indices;
    };
    struct Layout {
        size_t record_bytes = 0, payload_bytes = 0, mapping_bytes = 0;
        std::vector<Layer> layers;
    };
    struct Options {
        std::filesystem::path backing_directory;
        std::filesystem::path manifest;
        size_t min_free_bytes = minimum_free_bytes;
        bool load_anonymous = true;
    };

    template<class Locations>
    static Layout make_layout(const Locations& locations,
                              Geometry geometry = {model_layers, model_experts, model_slab_record_bytes}) {
        using namespace cold_store_detail;
        if (locations.size() != geometry.layers || !geometry.layers || !geometry.experts ||
            !geometry.record_bytes || geometry.record_bytes > INT64_MAX / geometry.experts)
            throw std::invalid_argument("cold store source geometry");
        Layout result;
        result.record_bytes = geometry.record_bytes;
        result.layers.resize(locations.size());
        const size_t source_bytes = geometry.record_bytes * geometry.experts;
        for (size_t layer = 0; layer < locations.size(); ++layer) {
            const auto& location = locations[layer];
            auto& entry = result.layers[layer];
            entry.widths.resize(geometry.experts);
            entry.cold_offset.resize(geometry.experts, -1);
            for (unsigned expert = 0; expert < geometry.experts; ++expert) {
                const unsigned width = location.resident_width(expert);
                if (width != 0 && width != 8 && width != 12) throw std::invalid_argument("invalid cold store resident width");
                entry.widths[expert] = uint8_t(width);
                if (width == 12) continue;
                entry.cold_offset[expert] = int(entry.cold_indices.size());
                entry.cold_indices.push_back(expert);
            }
            for (unsigned slab = 0; slab < entry.slab.size(); ++slab) {
                const auto& source = location.slab[slab];
                if (source.path.empty() || source.path.find('\0') != std::string::npos || source.bytes != source_bytes ||
                    source.offset > uint64_t(INT64_MAX) - source.bytes)
                    throw std::invalid_argument("cold store source slab bounds");
                const size_t payload = entry.cold_indices.size() * geometry.record_bytes;
                entry.slab[slab] = {{source.path, source.offset, source.bytes}, result.mapping_bytes, payload};
                result.payload_bytes = k31vault::add(result.payload_bytes, payload);
                result.mapping_bytes = k31vault::add(result.mapping_bytes, align_up(payload, alignment));
            }
        }
        if (result.mapping_bytes > INT64_MAX) throw std::overflow_error("cold store backing file size");
        return result;
    }

    static Options default_options() {
        const char* backing = std::getenv("K31_COLDSTORE_DIR");
        return {backing && *backing ? backing : "/mnt/k31-cold", "/var/tmp/k31-coldstore/kimi616e.cold.json"};
    }

    explicit HugeColdStore(Layout layout) : HugeColdStore(std::move(layout), default_options()) {}
    HugeColdStore(Layout layout, const Options& options) : layout_(std::move(layout)) {
        using namespace cold_store_detail;
        const auto begin = std::chrono::steady_clock::now();
        min_free_bytes_ = options.min_free_bytes;
        const auto sources = fingerprint_sources(layout_);
        const auto identity = layout_json(layout_, sources);
        std::filesystem::create_directories(options.manifest.parent_path());
        const File lock(open((options.manifest.string() + ".lock").c_str(),
                             O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600));
        if (lock.fd < 0) throw os_error("open cold store build lock");
        int locked;
        do { locked = flock(lock.fd, LOCK_EX); } while (locked && errno == EINTR);
        if (locked) throw os_error("lock cold store build");
        if (!layout_.mapping_bytes) backing_ = "empty";
        else if (!try_persistent(options, identity, sources)) {
            if (options.load_anonymous) {
                require_reserve(layout_.mapping_bytes, "anonymous allocation");
                mapping_.map(layout_.mapping_bytes, -1, false);
                populate(sources, false);
                backing_ = "anonymous_thp";
            } else {
                backing_ = "anonymous_deferred";
            }
        }
        const auto populate_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        write_atomic(options.manifest, "{\"backing\":\"" + backing_ + "\",\"persistent_reused\":" +
                     (reused_ ? "true" : "false") + ",\"layout\":" + identity + "}\n");
        fprintf(stderr, "[K31-COLD-STORE] backing=%s reused=%d payload_bytes=%zu mapping_bytes=%zu "
                "populate_s=%.3f fadvise_errors=%zu manifest=%s\n", backing_.c_str(), int(reused_),
                layout_.payload_bytes, layout_.mapping_bytes, populate_s, fadvise_errors_, options.manifest.c_str());
        device_regions_.resize(layout_.layers.size() * 3);
        pinned_.reserve(device_regions_.size());
    }
    HugeColdStore(const HugeColdStore&) = delete;
    HugeColdStore& operator=(const HugeColdStore&) = delete;
    ~HugeColdStore() {
#ifdef __CUDACC__
        unregister_devices();
#endif
    }

    const uint8_t* host(unsigned layer, unsigned slab) const {
        const auto& region = layout_.layers.at(layer).slab.at(slab);
        return mapping_.base && region.payload_bytes ? mapping_.base + region.offset : nullptr;
    }
    const uint8_t* device(unsigned rank, unsigned layer, unsigned slab) const {
        layout_.layers.at(layer).slab.at(slab);
        return device_regions_.at(size_t(layer) * 3 + slab).at(rank);
    }
    int cold_offset(unsigned layer, unsigned expert) const {
        return layout_.layers.at(layer).cold_offset.at(expert);
    }
    size_t registration_bytes() const { return registration_bytes_; }
    size_t payload_bytes() const { return layout_.payload_bytes; }
    const std::string& backing() const { return backing_; }

#ifdef __CUDACC__
    void register_devices() {
        using namespace cold_store_detail;
        if (!pinned_.empty() || (layout_.mapping_bytes && !mapping_.base))
            throw std::logic_error("invalid cold store registration state");
        const auto start = std::chrono::steady_clock::now();
        const size_t page_bytes = size_t(sysconf(_SC_PAGESIZE));
        // Anonymous pages were already faulted in and cannot swap in the
        // guarded worker. Account for page and driver metadata additional to
        // that resident footprint. Existing tmpfs contents can be nonresident.
        constexpr size_t metadata_reserve = 48ull << 20;
        const bool resident = backing_ == "anonymous_thp" || backing_ == "hugetlbfs" ||
                              (backing_ == "tmpfs" && !reused_);
        size_t minimum_available = std::numeric_limits<size_t>::max();
        int previous_device = 0;
        check_cuda(cudaGetDevice(&previous_device), "cudaGetDevice");
        try {
            for (size_t li = 0; li < layout_.layers.size(); ++li) {
                for (size_t slab = 0; slab < 3; ++slab) {
                    const auto& region = layout_.layers[li].slab[slab];
                    if (!region.payload_bytes) continue;
                    const size_t bytes = align_up(region.payload_bytes, page_bytes);
                    const size_t available = k31_host_budget::read().available;
                    const size_t pending = metadata_reserve + (resident ? 0 : bytes);
                    if (!k31_host_budget::can_register(available, min_free_bytes_, pending))
                        throw std::runtime_error(std::to_string(min_free_bytes_ >> 30) +
                            " GiB host floor prevents registering cold store region " +
                            std::to_string(li) + "/" + std::to_string(slab) + " available=" +
                            std::to_string(available) + " incremental_bytes=" + std::to_string(pending));
                    auto* base = mapping_.base + region.offset;
                    check_cuda(cudaSetDevice(0), "cudaSetDevice(0)");
                    check_cuda(cudaHostRegister(base, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable),
                               "cudaHostRegister cold layer " + std::to_string(li) + "/" + std::to_string(slab));
                    pinned_.push_back(base);
                    registration_bytes_ += bytes;
                    for (int rank = 0; rank < 4; ++rank) {
                        check_cuda(cudaSetDevice(rank), "cudaSetDevice for cold alias");
                        void* alias = nullptr;
                        check_cuda(cudaHostGetDevicePointer(&alias, base, 0), "cudaHostGetDevicePointer cold alias");
                        device_regions_[li * 3 + slab][rank] = static_cast<const uint8_t*>(alias);
                    }
                    const size_t after = k31_host_budget::read().available;
                    minimum_available = std::min(minimum_available, after);
                    if (after < min_free_bytes_)
                        throw std::runtime_error(std::to_string(min_free_bytes_ >> 30) +
                            " GiB host floor after cold registration region " +
                            std::to_string(li) + "/" + std::to_string(slab) + " available=" + std::to_string(after));
                    std::this_thread::sleep_for(std::chrono::milliseconds(3));
                }
            }
            require_reserve(0, "post-registration", 0);
            check_cuda(cudaSetDevice(previous_device), "restore CUDA device after cold registration");
        } catch (...) {
            unregister_devices();
            cudaSetDevice(previous_device);
            throw;
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        fprintf(stderr,"[K31-COLD-REGISTER] regions=%zu registration_bytes=%zu register_s=%.3f sec_per_GiB=%.6f\n",
                pinned_.size(), registration_bytes_, elapsed,
                registration_bytes_ ? elapsed / (double(registration_bytes_) / (1ull << 30)) : 0.0);
        fprintf(stderr, "[K31-COLD-REGISTER] minimum_mem_available_bytes=%zu\n",
                pinned_.empty() ? size_t(0) : minimum_available);
    }
#endif

private:
    using Clock = std::chrono::steady_clock;
    struct Fingerprint {
        uint64_t bytes;
        std::string stamp, first_sha256, last_sha256;
    };
    using Sources = std::map<std::string, Fingerprint>;

    Layout layout_;
    cold_store_detail::Mapping mapping_;
    size_t min_free_bytes_ = 0, registration_bytes_ = 0, fadvise_errors_ = 0;
    std::string backing_;
    bool reused_ = false;
    std::vector<std::array<const uint8_t*, 4>> device_regions_;
    std::vector<void*> pinned_;

    static Sources fingerprint_sources(const Layout& layout) {
        using namespace cold_store_detail;
        Sources sources;
        for (const auto& layer : layout.layers) for (const auto& region : layer.slab) {
            const auto& span = region.source;
            auto existing = sources.find(span.path);
            if (existing == sources.end()) {
                const File file(open(span.path.c_str(), O_RDONLY | O_CLOEXEC));
                const auto before = file_stat(file.fd, span.path);
                const size_t sample = std::min(uint64_t(before.st_size), uint64_t(fingerprint_bytes));
                Fingerprint digest{uint64_t(before.st_size), inode_stamp(before),
                                   hash_span(file.fd, 0, sample), hash_span(file.fd, uint64_t(before.st_size) - sample, sample)};
                if (inode_stamp(file_stat(file.fd, span.path)) != digest.stamp)
                    throw std::runtime_error("cold source changed during fingerprint: " + span.path);
                existing = sources.emplace(span.path, std::move(digest)).first;
            }
            if (span.offset + span.bytes > existing->second.bytes)
                throw std::invalid_argument("cold slab exceeds source: " + span.path);
        }
        return sources;
    }

    static std::string layout_json(const Layout& layout, const Sources& sources) {
        using namespace cold_store_detail;
        k31vault::SHA256 profile;
        for (const auto& layer : layout.layers) profile.update(layer.widths.data(), layer.widths.size());
        std::ostringstream out;
        out << "{\"schema\":1,\"alignment\":" << alignment << ",\"record_bytes\":" << layout.record_bytes
            << ",\"payload_bytes\":" << layout.payload_bytes << ",\"mapping_bytes\":" << layout.mapping_bytes
            << ",\"hot_profile_sha256\":\"" << digest_hex(profile.finish()) << "\",\"layers\":[";
        for (size_t index = 0; index < layout.layers.size(); ++index) {
            const auto& layer = layout.layers[index];
            if (index) out << ',';
            out << "{\"resident_widths\":[";
            for (size_t i = 0; i < layer.widths.size(); ++i) out << (i ? "," : "") << unsigned(layer.widths[i]);
            out << "],\"cold_offset\":[";
            for (size_t i = 0; i < layer.cold_offset.size(); ++i) out << (i ? "," : "") << layer.cold_offset[i];
            out << "],\"regions\":[";
            for (size_t slab = 0; slab < 3; ++slab) {
                const auto& region = layer.slab[slab];
                if (slab) out << ',';
                out << "{\"offset\":" << region.offset << ",\"count\":" << layer.cold_indices.size()
                    << ",\"payload_bytes\":" << region.payload_bytes << ",\"source_offset\":" << region.source.offset
                    << ",\"source_bytes\":" << region.source.bytes << ",\"source\":";
                quote(out, region.source.path);
                out << '}';
            }
            out << "]}";
        }
        out << "],\"sources\":[";
        bool first = true;
        for (const auto& [path, digest] : sources) {
            if (!first) out << ',';
            first = false;
            out << "{\"path\":";
            quote(out, path);
            out << ",\"bytes\":" << digest.bytes << ",\"first_1m_sha256\":\"" << digest.first_sha256
                << "\",\"last_1m_sha256\":\"" << digest.last_sha256 << "\"}";
        }
        out << "]}";
        return out.str();
    }

    void require_reserve(size_t pending, const char* step,
                         size_t extra = cold_store_detail::driver_reserve) const {
        const auto available = k31_host_budget::read().available;
        if (available < min_free_bytes_ || available - min_free_bytes_ < extra ||
            available - min_free_bytes_ - extra < pending)
            throw std::runtime_error(std::string("cold store RAM floor at ") + step +
                                     ": available=" + std::to_string(available) +
                                     " floor=" + std::to_string(min_free_bytes_) +
                                     " pending=" + std::to_string(pending) + " driver=" + std::to_string(extra));
    }

    void populate(const Sources& sources, bool already_allocated) {
        using namespace cold_store_detail;
        const auto start = Clock::now();
        for (size_t li = 0; li < layout_.layers.size(); ++li) {
            const auto& layer = layout_.layers[li];
            for (const auto& region : layer.slab) {
                if (!region.payload_bytes) continue;
                require_reserve(already_allocated ? 0 : region.payload_bytes, "before fault-in");
                const auto& source = region.source;
                const File file(open(source.path.c_str(), O_RDONLY | O_CLOEXEC));
                const auto& expected = sources.at(source.path).stamp;
                if (inode_stamp(file_stat(file.fd, source.path)) != expected)
                    throw std::runtime_error("cold source changed before packing: " + source.path);
                auto* destination = mapping_.base + region.offset;
                const auto& keep = layer.cold_indices;
                const size_t workers = std::min<size_t>(reader_count, keep.size());
                std::atomic<size_t> advice_errors{0};
                std::array<std::exception_ptr, reader_count> errors{};
                std::array<std::thread, reader_count> threads;
                auto read_worker = [&](size_t worker) {
                    try {
                        const size_t end = keep.size() * (worker + 1) / workers;
                        for (size_t first = keep.size() * worker / workers; first < end;) {
                            size_t next = first + 1;
                            while (next < end && keep[next] == keep[next - 1] + 1 && next - first < 4) ++next;
                            const size_t bytes = (next - first) * layout_.record_bytes;
                            const uint64_t offset = source.offset + size_t(keep[first]) * layout_.record_bytes;
                            pread_all(file.fd, destination + first * layout_.record_bytes, bytes, offset);
                            if (drop_cache(file.fd, offset, bytes)) ++advice_errors;
                            first = next;
                        }
                    } catch (...) {
                        errors[worker] = std::current_exception();
                    }
                };
                try {
                    for (size_t w = 0; w < workers; ++w) threads[w] = std::thread(read_worker, w);
                } catch (...) {
                    for (auto& thread : threads) if (thread.joinable()) thread.join();
                    throw;
                }
                for (auto& thread : threads) if (thread.joinable()) thread.join();
                for (const auto& error : errors) if (error) std::rethrow_exception(error);
                fadvise_errors_ += advice_errors.load() + size_t(drop_cache(file.fd, source.offset, source.bytes) != 0);
                if (inode_stamp(file_stat(file.fd, source.path)) != expected)
                    throw std::runtime_error("cold source changed during packing: " + source.path);
                require_reserve(0, "after fault-in");
            }
            if ((li + 1) % 8 == 0 || li + 1 == layout_.layers.size()) {
                fprintf(stderr, "[K31-COLD-STORE] populated_layers=%zu/%zu seconds=%.3f\n", li + 1,
                        layout_.layers.size(), std::chrono::duration<double>(Clock::now() - start).count());
            }
        }
    }

    bool try_persistent(const Options& options, const std::string& identity, const Sources& sources) {
        using namespace cold_store_detail;
        struct statfs fs{};
        if (statfs(options.backing_directory.c_str(), &fs) || access(options.backing_directory.c_str(), W_OK | X_OK)) return false;
        const bool huge = fs.f_type == HUGETLBFS_MAGIC;
        if ((!huge && fs.f_type != TMPFS_MAGIC) || (huge && size_t(fs.f_bsize) != alignment)) return false;
        const size_t n_exp = layout_.layers.empty() ? size_t(model_experts) : layout_.layers[0].widths.size();
        const std::string backing_name = (n_exp > model_experts) ? ("strata" + std::to_string(n_exp) + ".cold") : "strata616.cold";
        const auto path = options.backing_directory / backing_name;
        const auto seal = options.manifest.string() + ".seal";
        const auto layout_digest = digest_hex(k31vault::SHA256::hash(identity.data(), identity.size()));
        const std::string backing = huge ? "hugetlbfs" : "tmpfs";
        {
            const File file(open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW));
            if (file.fd >= 0) {
                struct stat st{};
                if (!fstat(file.fd, &st) && S_ISREG(st.st_mode) &&
                    uint64_t(st.st_size) == layout_.mapping_bytes && read_seal(seal) == layout_digest + " " + inode_stamp(st)) {
                    require_reserve(0, "persistent reuse");
                    try { mapping_.map(layout_.mapping_bytes, file.fd, huge); }
                    catch (const std::system_error&) { return false; }
                    backing_ = backing;
                    reused_ = true;
                    return true;
                }
            }
        }
        struct statvfs space{};
        if (statvfs(options.backing_directory.c_str(), &space)) return false;
        if ((!huge || space.f_blocks) && space.f_bavail < layout_.mapping_bytes / space.f_frsize) return false;
        if (huge) {
            uint64_t free = 0, reserved = 0;
            std::ifstream("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages") >> free;
            std::ifstream("/sys/kernel/mm/hugepages/hugepages-2048kB/resv_hugepages") >> reserved;
            if (free < reserved || free - reserved < layout_.mapping_bytes / alignment) return false;
        }
        require_reserve(huge ? 0 : layout_.mapping_bytes, "new persistent backing");
        TemporaryFile temp(path);
        if (temp.file.fd < 0 || ftruncate(temp.file.fd, off_t(layout_.mapping_bytes))) return false;
        // Reserve the backing blocks before touching shared pages. A sparse
        // tmpfs mapping whose mount fills would otherwise deliver SIGBUS.
        if (fallocate(temp.file.fd, 0, 0, off_t(layout_.mapping_bytes))) {
            fprintf(stderr, "[K31-COLD-STORE] %s reserve failed (%s); using anonymous THP\n",
                    backing.c_str(), std::strerror(errno));
            return false;
        }
        try { mapping_.map(layout_.mapping_bytes, temp.file.fd, huge); }
        catch (const std::system_error&) { return false; }
        populate(sources, true);
        if (msync(mapping_.base, mapping_.bytes, MS_SYNC) || fsync(temp.file.fd)) throw os_error("sync packed cold store");
        temp.publish(path);
        write_atomic(seal, layout_digest + " " + inode_stamp(file_stat(temp.file.fd, path.string())) + "\n");
        backing_ = backing;
        return true;
    }

#ifdef __CUDACC__
    static void check_cuda(cudaError_t result, const std::string& operation) {
        if (result != cudaSuccess) throw std::runtime_error(operation + ": " + cudaGetErrorString(result));
    }
    void unregister_devices() noexcept {
        if (pinned_.empty()) return;
        cudaSetDevice(0);
        for (auto p = pinned_.rbegin(); p != pinned_.rend(); ++p) {
            const auto result = cudaHostUnregister(*p);
            if (result != cudaSuccess) fprintf(stderr, "[K31-COLD-REGISTER] unregister failed: %s\n", cudaGetErrorString(result));
        }
        pinned_.clear();
        registration_bytes_ = 0;
        for (auto& pointers : device_regions_) pointers.fill(nullptr);
    }
#endif
};
}
