#pragma once
#include "k31_late_all3_expert.cuh"
#include "speedfirst_state_vault.hpp"
#include <sys/mman.h>

namespace k31_la {
struct alignas(16) Header {
    char magic[8];
    Word version, page, first, last, experts, profile;
    uint64_t payload, total;
    Byte sha[32], reserved[4016];
};
static_assert(sizeof(Header)==4096 && offsetof(Header,sha)==48);
inline bool mul(uint64_t a,uint64_t b,uint64_t& v) {
    if (b && a>UINT64_MAX/b) return false;
    v=a*b;
    return true;
}
inline bool add(uint64_t a,uint64_t b,uint64_t& v) {
    if (a>UINT64_MAX-b) return false;
    v=a+b;
    return true;
}
inline bool shape(const Header& h,uint64_t size) {
    Word one=1;
    if (*reinterpret_cast<Byte*>(&one)!=1 || std::memcmp(h.magic,"K31LA301",8) ||
        h.version!=1 || h.page!=sizeof h || h.first<62 || h.first>h.last || h.last>92 ||
        !h.experts || h.experts>896 || !bytes(Profile(h.profile))) return false;
    for (Byte b:h.reserved) if (b) return false;
    uint64_t n;
    return mul(h.last-h.first+1,h.experts,n) && mul(n,bytes(Profile(h.profile)),n) &&
           n==h.payload && add(n,sizeof h,n) && n==h.total && n==size;
}
struct Options { Profile profile=off; Word first=0; const char* path=nullptr; };
inline bool options(const char* name,const char* start,const char* path,Options& out) {
    out={};
    if (!name || !std::strcmp(name,"off")) return !start && !path;
    if (!start || !path || !*path || std::strlen(start)!=2 ||
        start[0]<'0' || start[0]>'9' || start[1]<'0' || start[1]>'9') return false;
    Word first=10*(start[0]-'0')+start[1]-'0';
    if (first<62 || first>92) return false;
    const char* names[]={"","q2_q2_q3","q2_q2_mxfp4","q3_q3_q3"};
    for (Word i=1;i<=3;++i) if (!std::strcmp(name,names[i])) {
        out={Profile(i),first,path};
        return true;
    }
    return false;
}
inline bool environment(Options& out) {
    return options(std::getenv("K31_STRATA_LATE_ALL3_PROFILE"),
                   std::getenv("K31_STRATA_LATE_ALL3_START_LAYER"),
                   std::getenv("K31_STRATA_LATE_ALL3_SIDECAR"),out);
}
inline bool scales(const Byte* p,Profile f) {
    for (int m=0;m<3;++m) {
        if (m==2 && f==q2_q2_mxfp4) {
            for (int i=0;i<H;++i,p+=1632)
                for (int j=0;j<I/32;++j) {
                    Byte e=p[I/2+j];
                    if (e==255) return false;
                    if (e>=253) for (int l=0;l<32;++l)
                        if (!std::isfinite(k31_mxfp4_down::dequant_mxfp4_elem(
                              p[j*16+l/2]>>(4*(l%2)),e))) return false;
                }
        } else {
            bool q3=m==2 || f==q3_q3_q3;
            for (int j=0;j<blocks;++j,p+=q3?110:84)
                if ((p[q3?109:81]&124)==124 || (!q3 && (p[83]&124)==124)) return false;
        }
    }
    return true;
}
// Admission assumes immutable publications. Never truncate or rewrite a mapped inode.
class Sidecar {
    Header h_{};
    const Byte* base_=nullptr;
public:
    Sidecar()=default;
    Sidecar(const Sidecar&)=delete;
    Sidecar& operator=(const Sidecar&)=delete;
    ~Sidecar() { close(); }
    void close() {
        if (base_) munmap(const_cast<Byte*>(base_),h_.total);
        base_=nullptr;
        h_={};
    }
    const Header& header() const { return h_; }
    const Byte* record(Word l,Word e) const {
        if (!base_ || l<h_.first || l>h_.last || e>=h_.experts) return nullptr;
        uint64_t off,end,n=bytes(Profile(h_.profile));
        if (!mul(l-h_.first,h_.experts,off) || !add(off,e,off) || !mul(off,n,off) ||
            !add(off,sizeof h_,off) || off%16 || !add(off,n,end) || end>h_.total) return nullptr;
        return base_+off;
    }
    bool open(Options opt,Word expected,Word last=92,bool production=true) {
        close();
        if (!opt.path || (production && ((expected!=616 && expected!=896) || last!=92))) return false;
        struct File { int fd; ~File(){ if(fd>=0) ::close(fd); } };
        File file{::open(opt.path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK)};
        struct stat st{};
        Header h{};
        if (file.fd<0 || fstat(file.fd,&st) || !S_ISREG(st.st_mode) || st.st_size<0 ||
            uint64_t(st.st_size)>SIZE_MAX || pread(file.fd,&h,sizeof h,0)!=sizeof h ||
            !shape(h,st.st_size) || h.experts!=expected || h.first!=opt.first ||
            h.last!=last || h.profile!=opt.profile) return false;
        auto same=[&](struct stat a) {
            return a.st_dev==st.st_dev && a.st_ino==st.st_ino && a.st_size==st.st_size &&
                a.st_mtim.tv_sec==st.st_mtim.tv_sec && a.st_mtim.tv_nsec==st.st_mtim.tv_nsec &&
                a.st_ctim.tv_sec==st.st_ctim.tv_sec && a.st_ctim.tv_nsec==st.st_ctim.tv_nsec;
        };
        auto unchanged=[&]() {
            struct stat a{},b{};
            return !fstat(file.fd,&a) && !lstat(opt.path,&b) && same(a) && same(b) &&
                   !std::memcmp(base_,&h,sizeof h);
        };
        void* map=mmap(nullptr,h.total,PROT_READ,MAP_PRIVATE,file.fd,0);
        if (map==MAP_FAILED) return false;
        base_=static_cast<const Byte*>(map);
        h_=h;
        auto fail=[&]() { close(); return false; };
        if (!unchanged()) return fail();
        Header canonical=h;
        std::memset(canonical.sha,0,32);
        k31vault::SHA256 digest;
        digest.update(reinterpret_cast<const Byte*>(&canonical),sizeof h);
        size_t n=bytes(opt.profile);
        for (Word l=h.first;l<=h.last;++l) for (Word e=0;e<expected;++e) {
            auto p=record(l,e);
            if (!p || !scales(p,opt.profile)) return fail();
            digest.update(p,n);
            if (madvise(const_cast<Byte*>(p),n,MADV_DONTNEED)) return fail();
        }
        return (unchanged() && !std::memcmp(digest.finish().data(),h.sha,32)) || fail();
    }
};
} // namespace k31_la
