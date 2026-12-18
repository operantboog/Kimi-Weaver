#pragma once
// K31VLT01: bounded-memory, little-endian checkpoint codec. No CUDA dependency.
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace k31vault {
constexpr size_t header_bytes = 128, entry_bytes = 64, chunk_bytes = 1u << 20;
inline void require(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
inline uint64_t add(uint64_t a, uint64_t b) {
    require(b <= std::numeric_limits<uint64_t>::max()-a, "size overflow"); return a+b;
}
inline uint64_t get(const uint8_t* p, unsigned n) {
    uint64_t x=0; for (unsigned i=0;i<n;++i) x |= uint64_t(p[i]) << (8*i); return x;
}
inline void put(uint8_t* p, uint64_t x, unsigned n) {
    for (unsigned i=0;i<n;++i) p[i]=uint8_t(x >> (8*i));
}
class SHA256 {
    uint32_t h_[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint8_t block_[64]{}; uint64_t bytes_=0; size_t used_=0;
    static constexpr uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
    };

    static uint32_t rr(uint32_t x,unsigned n) { return (x>>n)|(x<<(32-n)); }
    void compress_scalar(const uint8_t* p) {
        uint32_t w[64];
        for (int i=0;i<16;++i) w[i]=(uint32_t(p[4*i])<<24)|(uint32_t(p[4*i+1])<<16)|(uint32_t(p[4*i+2])<<8)|p[4*i+3];
        for (int i=16;i<64;++i) {
            uint32_t a=w[i-15],b=w[i-2];
            w[i]=w[i-16]+(rr(a,7)^rr(a,18)^(a>>3))+w[i-7]+(rr(b,17)^rr(b,19)^(b>>10));
        }
        uint32_t a=h_[0],b=h_[1],c=h_[2],d=h_[3],e=h_[4],f=h_[5],g=h_[6],h=h_[7];
        for (int i=0;i<64;++i) {
            uint32_t t=h+(rr(e,6)^rr(e,11)^rr(e,25))+((e&f)^(~e&g))+k[i]+w[i];
            uint32_t u=(rr(a,2)^rr(a,13)^rr(a,22))+((a&b)^(a&c)^(b&c));
            h=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;
        }
        h_[0]+=a;h_[1]+=b;h_[2]+=c;h_[3]+=d;h_[4]+=e;h_[5]+=f;h_[6]+=g;h_[7]+=h;
    }

#if defined(__x86_64__)
    __attribute__((target("sha,ssse3,sse4.1")))
    void compress_sha_ni(const uint8_t* data,size_t blocks) {
        const auto byte_order = _mm_set_epi8(12,13,14,15,8,9,10,11,4,5,6,7,0,1,2,3);
        // SHA256RNDS2 uses ABEF and CDGH state vectors instead of ABCD and EFGH.
        auto abcd = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h_)),0xb1);
        auto efgh = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h_+4)),0x1b);
        auto abef = _mm_alignr_epi8(abcd,efgh,8);
        auto cdgh = _mm_blend_epi16(efgh,abcd,0xf0);
        while (blocks--) {
            const auto previous_abef = abef;
            const auto previous_cdgh = cdgh;
            __m128i words[4];
            for (size_t i=0;i<4;++i) {
                words[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data+16*i)),byte_order);
            }
            for (size_t round=0;round<16;++round) {
                const auto i = round%4;
                if (round>=4) {
                    // The instructions supply the two sigma terms. Align the
                    // prior vectors to add W[t-7] between those operations.
                    const auto first = _mm_sha256msg1_epu32(words[i],words[(i+1)%4]);
                    const auto seven_back = _mm_alignr_epi8(words[(i+3)%4],words[(i+2)%4],4);
                    words[i] = _mm_sha256msg2_epu32(_mm_add_epi32(first,seven_back),words[(i+3)%4]);
                }
                const auto constants = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k+4*round));
                const auto schedule = _mm_add_epi32(words[i],constants);
                cdgh = _mm_sha256rnds2_epu32(cdgh,abef,schedule);
                abef = _mm_sha256rnds2_epu32(abef,cdgh,_mm_shuffle_epi32(schedule,0x0e));
            }
            abef = _mm_add_epi32(abef,previous_abef);
            cdgh = _mm_add_epi32(cdgh,previous_cdgh);
            data += sizeof(block_);
        }
        abef = _mm_shuffle_epi32(abef,0x1b);
        cdgh = _mm_shuffle_epi32(cdgh,0xb1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(h_),_mm_blend_epi16(abef,cdgh,0xf0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(h_+4),_mm_alignr_epi8(cdgh,abef,8));
    }
#endif

    void compress_blocks(const uint8_t* data,size_t blocks) {
#if defined(__x86_64__)
        if (__builtin_cpu_supports("sha") && __builtin_cpu_supports("ssse3") && __builtin_cpu_supports("sse4.1")) {
            compress_sha_ni(data,blocks);
            return;
        }
#endif
        for (size_t i=0;i<blocks;++i) compress_scalar(data+i*sizeof(block_));
    }

public:
    void update(const void* data,size_t n) {
        auto p=static_cast<const uint8_t*>(data); bytes_+=n;
        if (used_ && n) {
            const size_t take=std::min(n,sizeof(block_)-used_);
            std::memcpy(block_+used_,p,take);
            used_+=take;p+=take;n-=take;
            if (used_==sizeof(block_)) { compress_blocks(block_,1);used_=0; }
        }
        if (n>=sizeof(block_)) {
            const auto blocks=n/sizeof(block_);
            compress_blocks(p,blocks);
            p+=blocks*sizeof(block_);n-=blocks*sizeof(block_);
        }
        if (n) {
            std::memcpy(block_,p,n);
            used_=n;
        }
    }
    std::array<uint8_t,32> finish() {
        const uint64_t bits=bytes_*8;
        bytes_+=sizeof(block_)-used_+(used_>=56 ? sizeof(block_) : 0);
        block_[used_++]=0x80;
        if (used_>56) {
            std::fill(block_+used_,block_+sizeof(block_),uint8_t(0));
            compress_blocks(block_,1);
            used_=0;
        }
        std::fill(block_+used_,block_+56,uint8_t(0));
        for (int i=0;i<8;++i) block_[63-i]=uint8_t(bits>>(i*8));
        compress_blocks(block_,1);
        used_=0;
        std::array<uint8_t,32> out{};
        for(int i=0;i<8;++i)for(int j=0;j<4;++j)out[4*i+j]=uint8_t(h_[i]>>(24-8*j));
        return out;
    }
    static std::array<uint8_t,32> hash(const void* p,size_t n) { SHA256 s;s.update(p,n);return s.finish(); }
};
inline uint32_t crc32c_portable(const uint8_t* p,size_t n,uint32_t prior=0) {
    static const auto table=[] { std::array<uint32_t,256> t{};for(unsigned i=0;i<256;++i){uint32_t c=i;
        for(int j=0;j<8;++j){c=(c>>1)^((c&1)?0x82f63b78u:0);}t[i]=c;}return t;}();
    uint32_t c=~prior;while(n--)c=table[(c^*p++)&255]^(c>>8);return ~c;
}
#if defined(__x86_64__)
__attribute__((target("sse4.2"))) inline uint32_t crc32c_hw(const uint8_t* p,size_t n,uint32_t prior) {
    uint64_t c=uint32_t(~prior);while(n>=8){uint64_t x;std::memcpy(&x,p,8);c=_mm_crc32_u64(c,x);p+=8;n-=8;}
    while(n--){c=_mm_crc32_u8(uint32_t(c),*p++);}return ~uint32_t(c);
}
#endif
inline uint32_t crc32c(const uint8_t* p,size_t n,uint32_t prior=0) {
#if defined(__x86_64__)
    if(__builtin_cpu_supports("sse4.2"))return crc32c_hw(p,n,prior);
#endif
    return crc32c_portable(p,n,prior);
}
inline uint32_t gf2_matrix_times(const uint32_t* mat, uint32_t vec) {
    uint32_t sum = 0;
    while (vec) {
        if (vec & 1u) sum ^= *mat;
        vec >>= 1;
        ++mat;
    }
    return sum;
}
inline void gf2_matrix_square(uint32_t* square, const uint32_t* mat) {
    for (int n = 0; n < 32; ++n) square[n] = gf2_matrix_times(mat, mat[n]);
}
inline uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) {
    if (len2 == 0) return crc1;
    uint32_t even[32], odd[32];
    odd[0] = 0x82f63b78u;
    uint32_t row = 1;
    for (int n = 1; n < 32; ++n) {
        odd[n] = row;
        row <<= 1;
    }
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);
    do {
        gf2_matrix_square(even, odd);
        if (len2 & 1u) crc1 = gf2_matrix_times(even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2_matrix_square(odd, even);
        if (len2 & 1u) crc1 = gf2_matrix_times(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0);
    return crc1 ^ crc2;
}
struct Section {
    std::string name; uint32_t rank=0,layer=0,dtype=0;uint64_t size=0;
    bool operator==(const Section& s)const{return name==s.name&&rank==s.rank&&layer==s.layer&&dtype==s.dtype&&size==s.size;}
};
inline void validate(const Section& s) {
    require(!s.name.empty()&&s.name.size()<32&&s.dtype<5&&s.size<=(1ull<<63),"invalid section");
    for(char c:s.name)require((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='.'||c=='-',"invalid name");
}
inline std::vector<uint8_t> manifest(const std::vector<Section>& ss) {
    require(!ss.empty()&&ss.size()<=65536,"invalid section count");
    std::vector<uint8_t> m(ss.size()*entry_bytes,0);uint64_t off=0;
    for(size_t i=0;i<ss.size();++i) {
        auto& s=ss[i];validate(s);
        for(size_t j=0;j<i;++j)require(s.name!=ss[j].name||s.rank!=ss[j].rank||s.layer!=ss[j].layer,"duplicate section");
        auto p=m.data()+i*entry_bytes;std::memcpy(p,s.name.data(),s.name.size());
        put(p+32,s.rank,4);put(p+36,s.layer,4);put(p+40,s.dtype,4);put(p+48,s.size,8);put(p+56,off,8);off=add(off,s.size);
    }return m;
}
inline uint64_t file_size(const std::vector<Section>& ss) {
    uint64_t n=add(header_bytes,manifest(ss).size());for(auto& s:ss)n=add(n,s.size);return n;
}
class Fd {
public:int fd;
    explicit Fd(int f):fd(f){require(f>=0,"checkpoint open failed");}
    ~Fd(){if(fd>=0)::close(fd);}Fd(const Fd&)=delete;Fd& operator=(const Fd&)=delete;
};
inline void io(int fd,void* ptr,size_t n,uint64_t off,bool writing) {
    auto p=static_cast<uint8_t*>(ptr);
    while(n){ssize_t r=writing ? ::pwrite(fd,p,n,off) : ::pread(fd,p,n,off);
        if(r<0&&errno==EINTR){continue;}require(r>0,"checkpoint short I/O");p+=r;n-=size_t(r);off+=uint64_t(r);}
}
using Read = std::function<void(size_t,uint64_t,void*,size_t)>;
using Write = std::function<void(size_t,uint64_t,const void*,size_t)>;
inline uint64_t save(const std::string& path,const std::vector<Section>& ss,uint64_t prefix,uint64_t cap,const Read& read) {
    require(prefix<=(1ull<<63),"invalid prefix");auto m=manifest(ss);uint64_t size=file_size(ss);require(size<=cap,"byte cap exceeded");
    Fd fd(::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600));
    try {
        std::array<uint8_t,header_bytes> h{};io(fd.fd,h.data(),h.size(),0,true);io(fd.fd,m.data(),m.size(),header_bytes,true);
        SHA256 sha;sha.update(m.data(),m.size());uint32_t crc=crc32c(m.data(),m.size());
        std::vector<uint8_t> buffer(chunk_bytes);uint64_t out=header_bytes+m.size();
        for(size_t i=0;i<ss.size();++i)for(uint64_t off=0;off<ss[i].size;){
            size_t n=size_t(std::min<uint64_t>(buffer.size(),ss[i].size-off));read(i,off,buffer.data(),n);
            sha.update(buffer.data(),n);crc=crc32c(buffer.data(),n,crc);io(fd.fd,buffer.data(),n,out,true);off+=n;out+=n;
        }
        std::memcpy(h.data(),"K31VLT01",8);put(h.data()+8,1,4);put(h.data()+12,header_bytes,4);
        put(h.data()+16,m.size(),8);put(h.data()+24,size-header_bytes-m.size(),8);put(h.data()+32,ss.size(),4);
        put(h.data()+40,prefix,8);put(h.data()+48,crc,4);auto body=sha.finish();std::memcpy(h.data()+56,body.data(),32);
        auto hs=SHA256::hash(h.data(),h.size());std::memcpy(h.data()+88,hs.data(),32);io(fd.fd,h.data(),h.size(),0,true);
        require(::fsync(fd.fd)==0,"checkpoint fsync failed");return size;
    }catch(...){::unlink(path.c_str());throw;}
}
struct Inspection {
    uint64_t prefix=0,payload_start=0,size=0;
    std::vector<Section> sections;
    std::vector<uint64_t> offsets;
    SHA256 sha_after_manifest;
    uint32_t crc_after_manifest=0, body_crc=0;
    std::array<uint8_t,32> body_sha{};
};
inline Inspection inspect_structure_fd(int fd,uint64_t cap,const std::vector<Section>* expected=nullptr) {
    struct stat st{};require(::fstat(fd,&st)==0&&S_ISREG(st.st_mode)&&st.st_size>=128&&uint64_t(st.st_size)<=cap,"invalid file length");
    std::array<uint8_t,header_bytes> h{};io(fd,h.data(),h.size(),0,false);
    require(std::memcmp(h.data(),"K31VLT01",8)==0&&get(h.data()+8,4)==1&&get(h.data()+12,4)==128,"invalid header");
    uint64_t ms=get(h.data()+16,8),ps=get(h.data()+24,8),count=get(h.data()+32,4);
    require(count>0&&count<=65536&&ms==count*64&&add(add(128,ms),ps)==uint64_t(st.st_size),"invalid sizes");
    require(get(h.data()+36,4)==0&&get(h.data()+52,4)==0&&get(h.data()+120,8)==0&&get(h.data()+40,8)<=(1ull<<63),"unsupported header flags");
    std::array<uint8_t,32> hs{};std::memcpy(hs.data(),h.data()+88,32);std::memset(h.data()+88,0,32);
    require(SHA256::hash(h.data(),h.size())==hs,"header SHA256 mismatch");
    std::vector<uint8_t> m(ms);io(fd,m.data(),m.size(),128,false);
    Inspection out;out.prefix=get(h.data()+40,8);out.payload_start=128+ms;out.size=st.st_size;
    uint64_t end=0;
    for(size_t i=0;i<count;++i){auto p=m.data()+i*64;size_t len=0;while(len<32&&p[len])++len;require(len<32,"invalid name");
        for(size_t j=len;j<32;++j)require(p[j]==0,"noncanonical name");
        Section s{std::string(reinterpret_cast<char*>(p),len),uint32_t(get(p+32,4)),uint32_t(get(p+36,4)),uint32_t(get(p+40,4)),get(p+48,8)};
        require(get(p+44,4)==0&&get(p+56,8)==end&&s.size<=ps-end,"invalid manifest");
        out.offsets.push_back(end);out.sections.push_back(s);end=add(end,s.size);
    }
    require(end==ps&&manifest(out.sections)==m,"invalid section coverage");
    if(expected)require(*expected==out.sections,"checkpoint layout mismatch");
    out.sha_after_manifest.update(m.data(),m.size());
    out.crc_after_manifest=crc32c(m.data(),m.size());
    out.body_crc=uint32_t(get(h.data()+48,4));
    std::memcpy(out.body_sha.data(),h.data()+56,out.body_sha.size());
    return out;
}
inline Inspection inspect_fd(int fd,uint64_t cap,const std::vector<Section>* expected=nullptr) {
    auto out=inspect_structure_fd(fd,cap,expected);
    auto sha=out.sha_after_manifest;
    auto crc=out.crc_after_manifest;
    std::vector<uint8_t> buf(chunk_bytes);
    for(uint64_t off=out.payload_start;off<out.size;){size_t n=size_t(std::min<uint64_t>(buf.size(),out.size-off));
        io(fd,buf.data(),n,off,false);sha.update(buf.data(),n);crc=crc32c(buf.data(),n,crc);off+=n;}
    require(crc==out.body_crc&&sha.finish()==out.body_sha,"body integrity mismatch");
    return out;
}
inline Inspection inspect(const std::string& path,uint64_t cap,const std::vector<Section>* expected=nullptr){
    Fd fd(::open(path.c_str(),O_RDONLY|O_NOFOLLOW));return inspect_fd(fd.fd,cap,expected);
}
// Caller holds an engine slot mutex. A failed writer must invalidate/reset the
// slot using abort_restore; no request may observe partially restored state.
inline void restore_payload(int fd,const Inspection& info,const Write& write,bool verify_during_restore=false) {
    const uint64_t total_payload = info.size > info.payload_start ? (info.size - info.payload_start) : 0;
    if (verify_during_restore && total_payload > (64ULL << 20) && !std::getenv("K31_VAULT_STRICT_SHA")) {
        constexpr size_t block_bytes = 4ULL << 20;
        constexpr size_t num_slots = 32;
        constexpr size_t num_workers = 8;
        const size_t num_blocks = size_t((total_payload + block_bytes - 1) / block_bytes);

        std::vector<std::vector<uint8_t>> bufs(num_slots);
        for (auto& b : bufs) b.resize(block_bytes);
        std::vector<size_t> slot_len(num_slots, 0);
        std::vector<uint32_t> slot_crc(num_slots, 0);
        std::vector<int64_t> slot_ready(num_slots, -1);
        std::vector<int64_t> slot_consumed(num_slots, -1);

        std::mutex mu;
        std::condition_variable cv_worker, cv_consumer;
        std::atomic<size_t> next_block{0};
        std::atomic<bool> failed{false};
        std::exception_ptr first_err;

        auto worker_fn = [&]() {
            try {
                while (!failed.load(std::memory_order_acquire)) {
                    const size_t b = next_block.fetch_add(1, std::memory_order_relaxed);
                    if (b >= num_blocks) break;
                    const size_t slot = b % num_slots;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_worker.wait(lk, [&]() {
                            return failed.load(std::memory_order_acquire) ||
                                   slot_consumed[slot] + int64_t(num_slots) >= int64_t(b);
                        });
                        if (failed.load(std::memory_order_acquire)) break;
                    }
                    const uint64_t rel_off = uint64_t(b) * block_bytes;
                    const size_t n = size_t(std::min<uint64_t>(block_bytes, total_payload - rel_off));
                    io(fd, bufs[slot].data(), n, info.payload_start + rel_off, false);
                    const uint32_t c = crc32c(bufs[slot].data(), n, 0);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        slot_len[slot] = n;
                        slot_crc[slot] = c;
                        slot_ready[slot] = int64_t(b);
                    }
                    cv_consumer.notify_one();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                if (!first_err) first_err = std::current_exception();
                failed.store(true, std::memory_order_release);
                cv_worker.notify_all();
                cv_consumer.notify_all();
            }
        };

        std::vector<std::thread> workers;
        workers.reserve(num_workers);
        for (size_t t = 0; t < num_workers; ++t) workers.emplace_back(worker_fn);

        uint32_t crc = info.crc_after_manifest;
        size_t sec_idx = 0;
        uint64_t sec_off = 0;
        std::exception_ptr consumer_err;
        try {
            for (size_t b = 0; b < num_blocks; ++b) {
                const size_t slot = b % num_slots;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_consumer.wait(lk, [&]() {
                        return failed.load(std::memory_order_acquire) || slot_ready[slot] == int64_t(b);
                    });
                    if (failed.load(std::memory_order_acquire)) break;
                }
                const size_t n = slot_len[slot];
                crc = crc32c_combine(crc, slot_crc[slot], n);
                size_t pos = 0;
                while (pos < n) {
                    while (sec_idx < info.sections.size() && sec_off >= info.sections[sec_idx].size) {
                        ++sec_idx;
                        sec_off = 0;
                    }
                    require(sec_idx < info.sections.size(), "section cursor overflow");
                    const size_t take = size_t(std::min<uint64_t>(n - pos, info.sections[sec_idx].size - sec_off));
                    write(sec_idx, sec_off, bufs[slot].data() + pos, take);
                    pos += take;
                    sec_off += take;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    slot_consumed[slot] = int64_t(b);
                }
                cv_worker.notify_all();
            }
        } catch (...) {
            consumer_err = std::current_exception();
            failed.store(true, std::memory_order_release);
            cv_worker.notify_all();
        }
        for (auto& w : workers) w.join();
        if (first_err) std::rethrow_exception(first_err);
        if (consumer_err) std::rethrow_exception(consumer_err);
        require(crc == info.body_crc, "body integrity mismatch");
        return;
    }

    std::vector<uint8_t> buf(chunk_bytes);
    auto sha=info.sha_after_manifest;
    auto crc=info.crc_after_manifest;
    for(size_t i=0;i<info.sections.size();++i)for(uint64_t off=0;off<info.sections[i].size;){
        size_t n=size_t(std::min<uint64_t>(buf.size(),info.sections[i].size-off));
        io(fd,buf.data(),n,info.payload_start+info.offsets[i]+off,false);
        if (verify_during_restore) {
            sha.update(buf.data(),n);
            crc=crc32c(buf.data(),n,crc);
        }
        write(i,off,buf.data(),n);
        off+=n;
    }
    if (verify_during_restore) require(crc==info.body_crc&&sha.finish()==info.body_sha,"body integrity mismatch");
}
inline Inspection restore(const std::string& path,uint64_t cap,const std::vector<Section>& expected,
                          const Write& write,const std::function<void()>& abort_restore) {
    Fd fd(::open(path.c_str(),O_RDONLY|O_NOFOLLOW));auto info=inspect_fd(fd.fd,cap,&expected);
    try {restore_payload(fd.fd,info,write);
    }catch(...){abort_restore();throw;}return info;
}
} // namespace k31vault
