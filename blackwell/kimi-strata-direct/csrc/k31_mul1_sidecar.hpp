#pragma once
#include "k31_mul1_expert.cuh"
#include "speedfirst_state_vault.hpp" // portable SHA-256 with SHA-NI dispatch
#include <sys/mman.h>

namespace k31_mul1_sidecar {
using namespace k31_mul1;
struct alignas(16) FileHeader {
    char tag[8];
    Word version, header_bytes, start_layer, end_layer, n_experts, mode;
    Rates bands[3];
    Word padding;
    uint64_t payload_bytes, total_file_bytes;
    Byte payload_sha256[32], reserved[3976];
};
static_assert(sizeof(FileHeader) == 4096 && offsetof(FileHeader,payload_sha256) == 88);
inline bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b && a > UINT64_MAX/b) return false;
    out = a*b;
    return true;
}
inline bool add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > UINT64_MAX-b) return false;
    out = a+b;
    return true;
}
inline Rates rates(const FileHeader& h, Word l) {
    return h.bands[l <= 30 ? 0 : l <= 61 ? 1 : 2];
}
inline bool shape(const FileHeader& h, uint64_t bytes) {
    const Word one = 1;
    if (*reinterpret_cast<const Byte*>(&one) != 1 || std::memcmp(h.tag,"K31MUL01",8) ||
        h.version != 1 || h.header_bytes != sizeof h || !h.start_layer ||
        h.start_layer > h.end_layer || h.end_layer > 92 || !h.n_experts || h.n_experts > 896 ||
        h.padding || h.total_file_bytes != bytes) return false;
    for (Byte b : h.reserved) if (b) return false;
    const Rates early[] = {{2,2,3},{},{}};
    if (h.mode == Word(Mode::l1_30)) {
        if (h.end_layer > 30 || std::memcmp(h.bands,early,sizeof early)) return false;
    } else if (h.mode == Word(Mode::rings)) {
        const Config c{Mode::rings,92};
        if (!c.allows(1,h.bands[0]) || !c.allows(31,h.bands[1]) || !c.allows(62,h.bands[2])) return false;
    } else return false;
    uint64_t size = 0;
    for (Word l=h.start_layer; l<=h.end_layer; ++l) {
        uint64_t run;
        if (!mul_u64(layout(rates(h,l)).bytes,h.n_experts,run) || !add_u64(size,run,size)) return false;
    }
    return size == h.payload_bytes && add_u64(size,sizeof h,size) && size == bytes;
}
struct Options {
    Config config{};
    const char* path = nullptr;
};
inline bool options(const char* mode, const char* end, const char* path, Options& out) {
    out = {};
    Config c;
    if (!parse(mode,end,c)) return false;
    if (c.mode == Mode::off) return !path;
    if (!end || !path || !*path) return false;
    out = {c,path};
    return true;
}
inline bool environment(Options& out) {
    return options(std::getenv("K31_STRATA_MUL1_COMPACT_MODE"),
                   std::getenv("K31_STRATA_MUL1_END_LAYER"),
                   std::getenv("K31_STRATA_MUL1_SIDECAR"),out);
}

// Immutable files only. Writers publish by atomic rename, never truncate a live mapping.
class Sidecar {
    const Byte* data_ = nullptr;
    FileHeader h_{};
    uint64_t base_[93]{};
public:
    Sidecar() = default;
    Sidecar(const Sidecar&) = delete;
    Sidecar& operator=(const Sidecar&) = delete;
    ~Sidecar() { close(); }
    void close() {
        if (data_) ::munmap(const_cast<Byte*>(data_),h_.total_file_bytes);
        data_ = nullptr;
        h_ = {};
    }
    const FileHeader& header() const { return h_; }
    Span record(Word l, Word e) const {
        if (!data_ || l < h_.start_layer || l > h_.end_layer || e >= h_.n_experts) return {};
        const auto spec = layout(rates(h_,l));
        uint64_t off, end;
        if (!mul_u64(spec.bytes,e,off) || !add_u64(base_[l],off,off) ||
            !add_u64(off,spec.bytes,end) || end > h_.total_file_bytes || off % 128) return {};
        Span s{data_+off,spec.bytes};
        return valid(s,spec) ? s : Span{};
    }
    bool open(const char* path, Word expected, bool production = true) {
        close();
        if (!path || !expected || (production && expected != 616 && expected != 896)) return false;
        struct Fd {
            int fd;
            ~Fd() { if (fd >= 0) ::close(fd); }
        } file{::open(path,O_RDONLY|O_CLOEXEC|O_NONBLOCK)};
        struct stat st{}, after{};
        FileHeader h{};
        if (file.fd < 0 || fstat(file.fd,&st) || !S_ISREG(st.st_mode) || st.st_size < 0 ||
            uint64_t(st.st_size) > SIZE_MAX || pread(file.fd,&h,sizeof h,0) != sizeof h ||
            !shape(h,st.st_size) || h.n_experts != expected) return false;
        void* p = mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,file.fd,0);
        if (p == MAP_FAILED) return false;
        data_ = static_cast<const Byte*>(p);
        h_ = h;
        auto fail = [&]() { close(); return false; };
        auto unchanged = [&]() {
            return !fstat(file.fd,&after) && after.st_size == st.st_size &&
                after.st_mtim.tv_sec == st.st_mtim.tv_sec && after.st_mtim.tv_nsec == st.st_mtim.tv_nsec &&
                !std::memcmp(data_,&h,sizeof h);
        };
        if (!unchanged()) return fail();
        k31vault::SHA256 digest;
        uint64_t at = sizeof h;
        for (Word l=h.start_layer; l<=h.end_layer; ++l) {
            base_[l] = at;
            for (Word e=0; e<h.n_experts; ++e) {
                const Span s = record(l,e);
                if (!s.p || !add_u64(at,s.bytes,at)) return fail();
                digest.update(s.p,s.bytes);
            }
            // Keep verification RSS bounded even for a full bank.
            const auto begin = base_[l] & ~uint64_t(4095);
            (void)madvise(const_cast<Byte*>(data_+begin),at-begin,MADV_DONTNEED);
        }
        return (unchanged() && !std::memcmp(digest.finish().data(),h.payload_sha256,32)) || fail();
    }
};
} // namespace k31_mul1_sidecar
