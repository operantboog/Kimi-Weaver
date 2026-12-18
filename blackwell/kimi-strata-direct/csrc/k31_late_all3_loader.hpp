#pragma once
#include "k31_late_all3_sidecar.hpp"
#include "k31_late_all3_cpu.hpp"
#include <map>
#include <memory>

namespace k31_stitch {
using Byte = unsigned char;
using Hash = std::array<Byte,32>;
using SHA = k31vault::SHA256;
constexpr size_t slab = 3584*66*4*3, record = slab*3;
constexpr unsigned experts = 616;
static_assert(slab==2838528 && record==8515584);
inline void check(bool valid,const char* why) {
    if (!valid) throw std::runtime_error(why);
}
inline bool enabled(const char* value) {
    if (!value || !std::strcmp(value,"0")) return false;
    check(!std::strcmp(value,"1"),"expected switch 0 or 1");
    return true;
}
inline Hash unhex(const char* text) {
    check(text && std::strlen(text)==64,"missing SHA-256");
    Hash hash{};
    for (int i=0;i<64;++i) {
        char ch=text[i];
        check((ch>='0' && ch<='9') || (ch>='a' && ch<='f'),"expected lowercase digest");
        hash[i/2]=Byte(hash[i/2]*16+(ch>='a' ? ch-'a'+10 : ch-'0'));
    }
    return hash;
}
struct Options {
    k31_la::Options late{};
    const char* delta=nullptr;
    Hash digest{};
};
template<class Get>
Options parse(Get get,unsigned early,unsigned mx) {
    Options o;
    if (enabled(get("K31_STRATA_LATE_ALL3"))) {
        check(k31_la::options(get("K31_STRATA_LATE_ALL3_PROFILE"),
                              get("K31_STRATA_LATE_ALL3_START_LAYER"),
                              get("K31_STRATA_LATE_ALL3_SIDECAR"),o.late) && o.late.path &&
              o.late.first>early && !mx,"invalid or overlapping late-all3 settings");
    }
    if (enabled(get("K31_STRATA_MQR"))) {
        o.delta=get("K31_STRATA_MQR_PATCH");
        check(o.delta && *o.delta && enabled(get("K31_STRATA_MATRYOSHKA_12S")),
              "MQR requires a patch and MATRYOSHKA_12S=1");
        o.digest=unhex(get("K31_STRATA_MQR_SHA256"));
    }
    return o;
}

// The pin is the digest from verify-invariants over the entire K31MQR01 stream
// excluding the final 32 bytes. Keep the descriptor, never a mutable path lookup.
class Delta {
    struct File {
        int fd=-1;
        ~File() { if (fd>=0) ::close(fd); }
    } file_;
    struct stat st_{};
    struct Frame {
        uint64_t at;
        uint32_t edits;
        Hash before,after;
    };
    std::map<unsigned,Frame> layers_[93];
    static uint32_t word(const Byte* p) {
        return uint32_t(p[0]) | uint32_t(p[1])<<8 | uint32_t(p[2])<<16 | uint32_t(p[3])<<24;
    }
    void unchanged() const {
        struct stat now{};
        check(!::fstat(file_.fd,&now) && now.st_size==st_.st_size &&
              now.st_ctim.tv_sec==st_.st_ctim.tv_sec && now.st_ctim.tv_nsec==st_.st_ctim.tv_nsec &&
              now.st_mtim.tv_sec==st_.st_mtim.tv_sec && now.st_mtim.tv_nsec==st_.st_mtim.tv_nsec,
              "MQR file changed");
    }
    void read_at(uint64_t at,Byte* dst,size_t n) const {
        check(at<=uint64_t(st_.st_size) && n<=uint64_t(st_.st_size)-at,"truncated MQR");
        while (n) {
            auto got=::pread(file_.fd,dst,n,off_t(at));
            if (got<0 && errno==EINTR) continue;
            check(got>0,"MQR read");
            at+=got;
            dst+=got;
            n-=got;
        }
    }
    void walk(const Frame& frame,SHA* hash,Byte* out) const {
        Byte buf[6*4096];
        uint32_t last=0;
        for (uint32_t i=0;i<frame.edits;) {
            unsigned n=std::min(4096u,frame.edits-i);
            read_at(frame.at+6ull*i,buf,6*n);
            if (hash) hash->update(buf,6*n);
            for (unsigned j=0;j<n;++j,++i) {
                const Byte* p=buf+6*j;
                uint32_t offset=word(p);
                // 3584 x 64-byte bodies followed by 3584 FP16 bases per plane.
                check(offset<record && (!i || offset>last) && offset%(3584*66)<3584*64 &&
                      offset%8<4 && p[4]!=p[5],"illegal MQR grid edit");
                last=offset;
                if (out) {
                    check(out[offset]==p[4],"MQR old byte");
                    out[offset]=p[5];
                }
            }
        }
    }
public:
    Delta(const Delta&)=delete;
    Delta& operator=(const Delta&)=delete;
    Delta(const Options& o,unsigned early,unsigned mx) {
        check(o.delta,"missing MQR path");
        file_.fd=::open(o.delta,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
        check(file_.fd>=0 && !::fstat(file_.fd,&st_) && S_ISREG(st_.st_mode) &&
              st_.st_size>=52+76+32,"invalid MQR file");
        Byte h[52];
        read_at(0,h,sizeof h);
        unsigned count=word(h+8);
        check(!std::memcmp(h,"K31MQR01",8) && count && count<=92*experts &&
              word(h+12)>0 && word(h+12)<=1048576 && word(h+16)>0 && word(h+16)<=64,
              "invalid MQR header");
        SHA hash;
        hash.update(h,sizeof h);
        uint64_t pos=sizeof h;
        for (unsigned i=0;i<count;++i) {
            Byte b[76];
            read_at(pos,b,sizeof b);
            pos+=sizeof b;
            hash.update(b,sizeof b);
            unsigned l=word(b),e=word(b+4),n=word(b+72);
            check(l>early && l<=92 && (!mx || l<mx) && (!o.late.path || l<o.late.first) &&
                  e<experts && n<=3584*36*32,"MQR coordinate, overlap or extent");
            Frame frame{pos,n,{},{}};
            std::memcpy(frame.before.data(),b+8,32);
            std::memcpy(frame.after.data(),b+40,32);
            check(layers_[l].emplace(e,frame).second,"duplicate MQR expert");
            walk(frame,&hash,nullptr);
            pos+=6ull*n;
        }
        Hash tail;
        check(pos+tail.size()==uint64_t(st_.st_size),"MQR trailing bytes");
        read_at(pos,tail.data(),tail.size());
        check(hash.finish()==tail && tail==o.digest,"MQR digest mismatch");
        unchanged();
    }
    bool active(unsigned l) const { return l>0 && l<=92 && !layers_[l].empty(); }
    bool contains(unsigned l,unsigned e) const { return active(l) && layers_[l].count(e); }
    // Always validate all three physical slabs, including width-truncated experts.
    // No writes to source files or shared persistent mappings.
    bool materialize(unsigned l,unsigned e,const Byte* a,const Byte* b,const Byte* c,Byte* out) const {
        check(contains(l,e) && a && b && c && out,"invalid MQR source");
        const auto& frame=layers_[l].at(e);
        std::memcpy(out,a,slab);
        std::memcpy(out+slab,b,slab);
        std::memcpy(out+2*slab,c,slab);
        check(SHA::hash(out,record)==frame.before,"wrong MQR base expert");
        unchanged();
        walk(frame,nullptr,out);
        unchanged();
        check(SHA::hash(out,record)==frame.after,"wrong MQR patched expert");
        return frame.edits!=0;
    }
    // For a direct store, only the private anonymous cold copy may be changed.
    void install(unsigned l,unsigned e,const Byte* a,const Byte* b,const Byte* c,
                 const std::string& backing) const {
        check(backing=="anonymous_thp","MQR requires private cold storage");
        std::vector<Byte> tmp(record);
        if (!materialize(l,e,a,b,c,tmp.data())) return;
        const Byte* slabs[]={a,b,c};
        for (unsigned j=0;j<3;++j)
            std::memcpy(const_cast<Byte*>(slabs[j]),tmp.data()+j*slab,slab);
    }
};

struct Late {
    k31_la::Sidecar bank;
    k31_la::Profile profile;
    bool exact;
    Byte* stage[8]{};
    explicit Late(k31_la::Options o,bool fixed):profile(o.profile),exact(fixed) {
        check(bank.open(o,experts),"late-all3 bank verification failed");
    }
    size_t bytes() const {
        return size_t(k31_la::bytes(profile))+8*(k31_la::H+1)*sizeof(float)+sizeof(k31_la::Scratch);
    }
    bool active(int layer,int count) const {
        check(layer>=1 && layer<=92 && count==int(experts),"late-all3 model geometry");
        return unsigned(layer)>=bank.header().first;
    }
};
#ifdef __CUDACC__
template<int P,bool E>
cudaError_t launch(const k31_la::Batch<E>& b,k31_la::Scratch* work,cudaStream_t stream) {
    switch (b.width) {
#define K31_LA_WIDTH(W) case W: return k31_la::launch<P,W,E>(b,work,stream);
        K31_LA_WIDTH(1) K31_LA_WIDTH(2) K31_LA_WIDTH(3) K31_LA_WIDTH(4)
        K31_LA_WIDTH(5) K31_LA_WIDTH(6) K31_LA_WIDTH(7) K31_LA_WIDTH(8)
#undef K31_LA_WIDTH
        default: return cudaErrorInvalidValue;
    }
}
#endif
} // namespace k31_stitch
