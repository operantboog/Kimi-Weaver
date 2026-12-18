#pragma once
// One independent 128x128 FP32 block. No cache hooks, model data or device state.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <cfenv>
#include <cstddef>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define K31_CODEC_X86 1
#define K31_CODEC_FAST __attribute__((target("avx2,fma,bmi2,sse4.2")))
#else
#define K31_CODEC_X86 0
#endif

namespace k31_state {
using Bytes = std::vector<uint8_t>;
constexpr size_t side=128, cells=side*side, bytes=cells*4, header=24;
constexpr size_t max_frame=bytes+header;
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
enum class Path { scalar, automatic };
inline bool accelerated() {
#if K31_CODEC_X86
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("sse4.2");
#else
    return false;
#endif
}

namespace detail {
using Words=std::array<uint32_t,cells>;
using Plane=std::array<uint8_t,cells>;
using Matrix=std::array<float,cells>;
using Pair=std::array<float,side*2>;
inline uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u,&f,4);
    return u;
}
inline void put(uint8_t *p,uint32_t x) {
    for (int i=0;i<4;++i) p[i]=uint8_t(x>>(8*i));
}
inline uint32_t get(const uint8_t *p) {
    return p[0] | uint32_t(p[1])<<8 | uint32_t(p[2])<<16 | uint32_t(p[3])<<24;
}

// Prediction must replay with identical rounding even for callers using FTZ.
struct Arithmetic {
    std::fenv_t saved{};
#if K31_CODEC_X86
    unsigned csr=_mm_getcsr();
#endif
    Arithmetic() {
        std::feholdexcept(&saved);
        std::fesetround(FE_TONEAREST);
#if K31_CODEC_X86
        _mm_setcsr(0x1f80);
#endif
    }
    ~Arithmetic() {
        std::fesetenv(&saved);
#if K31_CODEC_X86
        _mm_setcsr(csr);
#endif
    }
};

inline constexpr auto crc_table=[] {
    std::array<uint32_t,256> t{};
    for (uint32_t i=0;i<256;++i) {
        uint32_t v=i;
        for (int j=0;j<8;++j) v=(v>>1)^((0u-(v&1))&0x82f63b78u);
        t[i]=v;
    }
    return t;
}();

#if K31_CODEC_X86
K31_CODEC_FAST inline uint32_t hw_crc(uint32_t c,const uint8_t *p,size_t n) {
    while (n>=8) {
        uint64_t x;
        std::memcpy(&x,p,8);
        c=uint32_t(_mm_crc32_u64(c,x));
        p+=8;
        n-=8;
    }
    while (n--) c=_mm_crc32_u8(c,*p++);
    return c;
}
K31_CODEC_FAST inline void outer(float *p,const float *f) {
    for (size_t i=0;i<side;++i) {
        auto a=_mm256_set1_ps(f[i]);
        for (size_t j=0;j<side;j+=8) {
            auto b=_mm256_loadu_ps(f+side+j);
            _mm256_storeu_ps(p+j,_mm256_fmadd_ps(a,b,_mm256_loadu_ps(p+j)));
        }
        p+=side;
    }
}
// Gather/scatter byte pairs from adjacent uint32s. memcpy permits unaligned spans.
template<bool Pack>
K31_CODEC_FAST inline void transpose(uint32_t *words,uint8_t *plane,int shift) {
    const uint64_t mask=0x000000ff000000ffULL<<shift;
    for (size_t i=0;i<cells;i+=2) {
        uint64_t x;
        std::memcpy(&x,words+i,8);
        uint16_t y;
        if constexpr (Pack) {
            y=uint16_t(_pext_u64(x,mask));
            std::memcpy(plane+i,&y,2);
        } else {
            std::memcpy(&y,plane+i,2);
            x|=_pdep_u64(y,mask);
            std::memcpy(words+i,&x,8);
        }
    }
}
#endif

struct Engine {
    bool fast;
    explicit Engine(Path mode):fast(mode==Path::automatic && accelerated()) {}
    uint32_t crc(const uint8_t *p,size_t n,uint32_t c=~0u) const {
#if K31_CODEC_X86
        if (fast) return hw_crc(c,p,n);
#endif
        while (n--) c=crc_table[(c^*p++)&255]^(c>>8);
        return c;
    }
    uint32_t wire(const uint8_t *p,size_t n) const {
        return ~crc(p+header,n-header,crc(p,20));
    }
    void update(Matrix &p,const Pair &f) const {
#if K31_CODEC_X86
        if (fast) return outer(p.data(),f.data());
#endif
        for (size_t i=0;i<side;++i)
            for (size_t j=0;j<side;++j)
                p[i*side+j]=std::fma(f[i],f[side+j],p[i*side+j]);
    }
    template<bool Pack> void split(Words &w,Plane &p,int shift) const {
#if K31_CODEC_X86
        if (fast) return transpose<Pack>(w.data(),p.data(),shift);
#endif
        for (size_t i=0;i<cells;++i) {
            if constexpr (Pack) p[i]=uint8_t(w[i]>>shift);
            else w[i]|=uint32_t(p[i])<<shift;
        }
    }
};

// Each packet covers 1..128 bytes. High bit set means a repeated byte.
// Plane tag 0 stores raw, 1 packets, 2 a short dictionary plus exceptions.
inline void pack(Bytes &out,const Plane &p) {
    size_t start=out.size();
    out.push_back(1);
    size_t i=0;
    while (i<cells && out.size()-start<=cells) {
        size_t n=1;
        while (n<128 && i+n<cells && p[i+n]==p[i]) ++n;
        if (n>=3) {
            out.push_back(uint8_t(127+n));
            out.push_back(p[i]);
            i+=n;
        } else {
            size_t begin=i++;
            while (i<cells && i-begin<128 &&
                   !(i+2<cells && p[i]==p[i+1] && p[i]==p[i+2])) ++i;
            out.push_back(uint8_t(i-begin-1));
            out.insert(out.end(),p.data()+begin,p.data()+i);
        }
    }
    if (out.size()-start<=cells/4+14) return;
    // Frequent exponent bytes get 2, 4, 6 or 8 bits. Samples only choose
    // the dictionary. Exact encoded size decides whether to retain it.
    std::array<unsigned,256> hist{};
    for (i=0;i<cells;i+=31) ++hist[p[i]];
    if (*std::max_element(hist.begin(),hist.end())>cells/(31*12)) {
        Bytes tmp(13);
        tmp[0]=2;
        std::array<uint16_t,256> code{};
        std::array<unsigned,256> length{};
        for (unsigned j=0;j<256;++j) {
            code[j]=uint16_t(255+(j<<8));
            length[j]=16;
        }
        for (unsigned j=0;j<12;++j) {
            unsigned v=unsigned(std::max_element(hist.begin(),hist.end())-hist.begin());
            if (!hist[v]) break;
            hist[v]=0;
            tmp[1+j]=uint8_t(v);
            unsigned shift=2*(j/3);
            code[v]=uint16_t(((1u<<shift)-1)|((j%3)<<shift));
            length[v]=shift+2;
        }
        unsigned buffer=0, used=0;
        for (auto v:p) {
            buffer|=unsigned(code[v])<<used;
            used+=length[v];
            while (used>=8) {
                tmp.push_back(uint8_t(buffer));
                used-=8;
                buffer>>=8;
            }
        }
        if (used) tmp.push_back(uint8_t(buffer));
        if (tmp.size()<out.size()-start && tmp.size()<=cells) {
            out.resize(start);
            out.insert(out.end(),tmp.begin(),tmp.end());
            return;
        }
    }
    if (out.size()-start>cells) {
        out.resize(start);
        out.push_back(0);
        out.insert(out.end(),p.begin(),p.end());
    }
}

inline bool unpack(const uint8_t *&p,const uint8_t *end,Plane &a) {
    if (p==end) return false;
    unsigned tag=*p++;
    if (tag==0) {
        if (size_t(end-p)<cells) return false;
        std::memcpy(a.data(),p,cells);
        p+=cells;
    } else if (tag==1) {
        for (size_t i=0;i<cells;) {
            if (p==end) return false;
            unsigned h=*p++, n=(h&127)+1;
            if (n>cells-i) return false;
            if (h&128) {
                if (p==end) return false;
                std::memset(a.data()+i,*p++,n);
            } else {
                if (size_t(end-p)<n) return false;
                std::memcpy(a.data()+i,p,n);
                p+=n;
            }
            i+=n;
        }
    } else if (tag==2) {
        if (end-p<12) return false;
        const auto *dict=p;
        p+=12;
        unsigned buffer=0, left=0;
        for (auto &v:a) {
            unsigned slot=0;
            while (slot<12) {
                if (!left) {
                    if (p==end) return false;
                    buffer=*p++;
                    left=8;
                }
                unsigned digit=buffer&3;
                buffer>>=2;
                left-=2;
                if (digit<3) { v=dict[slot+digit]; break; }
                slot+=3;
            }
            if (slot==12) {
                if (p==end) return false;
                buffer|=unsigned(*p++)<<left;
                v=uint8_t(buffer);
                buffer>>=8;
            }
        }
        if (buffer) return false;
    } else return false;
    return true;
}

// Involutive signed-magnitude fold keeps both signs of small values
// near zero, preserving the distinct encodings of +0 and -0.
inline uint32_t fold(uint32_t u) {
    return u^((0u-(u>>31))&0x7fffffffu);
}
// Modular subtraction and zigzag never convert payload bits to signed values.
inline void residual(Bytes &out,const Words &x,const Matrix &pred,Engine e) {
    Words z;
    for (size_t i=0;i<cells;++i) {
        uint32_t d=fold(x[i])-fold(bits(pred[i]));
        z[i]=(d<<1)^(0u-(d>>31));
    }
    Plane p;
    for (int shift=0;shift<32;shift+=8) {
        e.split<true>(z,p,shift);
        pack(out,p);
    }
}

// Column sweep with partial row pivoting. Skip zero columns. The pivot
// row and normalized column are serialized, so decode never solves again.
inline void predict(const Words &x,Bytes &best,unsigned &rank,unsigned limit,Engine e) {
    Matrix pred{};
    Bytes candidate;
    candidate.reserve(bytes*2);
    residual(candidate,x,pred,e);
    if (candidate.size()<best.size()) best=candidate;
    if (!limit || best.size()<=1021) return;
    uint32_t peak=0;
    for (uint32_t u:x) peak=std::max(peak,u&0x7fffffffu);
    // Pure subnormal blocks already have a constant top plane. Keep
    // special payloads entirely out of floating-point operations.
    if (peak<0x00800000u || peak>0x5d800000u) return;
    Matrix input;
    std::memcpy(input.data(),x.data(),bytes);
    Bytes factors;
    factors.reserve(bytes);
    unsigned used=0;
    std::array<bool,side> taken{};
    for (size_t col=0;col<side && used<limit;++col) {
        // Omit the previous pivot rows (zero) and pivot (one).
        size_t cost=1+4*(2*side-used-1);
        if (factors.size()+cost>=best.size()) break;
        size_t row=0;
        float pivot=0;
        Pair f;
        for (size_t i=0;i<side;++i) {
            size_t at=i*side+col;
            f[i]=taken[i]?0.f:input[at]-pred[at];
            if (std::abs(f[i])>std::abs(pivot)) { row=i; pivot=f[i]; }
        }
        if (!pivot) continue;
        taken[row]=true;
        for (size_t j=0;j<side;++j) {
            // Canonicalize omitted entries so replay also matches signed zeros.
            if (taken[j]) f[j]=j==row?1.f:0.f;
            else f[j]/=pivot;
            size_t at=row*side+j;
            f[side+j]=input[at]-pred[at];
            if (std::abs(f[side+j])>0x1p60f) return;
        }
        e.update(pred,f);
        size_t pos=factors.size();
        factors.resize(pos+cost);
        factors[pos++]=uint8_t(row);
        for (size_t j=0;j<2*side;++j) {
            if (j<side && taken[j]) continue;
            put(factors.data()+pos,bits(f[j]));
            pos+=4;
        }
        ++used;
        if ((used&(used-1))==0 || used==limit || col+1==side) {
            // Sample the bit width before paying for four full plane scans.
            // A poor prediction may still improve at the next pivot count.
            unsigned narrow=0;
            for (size_t i=0;i<cells;i+=37) {
                uint32_t d=fold(x[i])-fold(bits(pred[i]));
                narrow+=((d<<1)^(0u-(d>>31)))<0x1000000u;
            }
            if (narrow<cells/(37*2)) continue;
            candidate=factors;
            residual(candidate,x,pred,e);
            if (candidate.size()<best.size()) { rank=used; best=candidate; }
        }
    }
}
} // namespace detail

// Version 1 is little-endian. Fail explicitly on other targets.
inline bool little_endian() {
    const uint16_t one=1;
    return *reinterpret_cast<const unsigned char*>(&one)==1;
}
inline bool encode(const void *src,size_t n,Bytes &frame,Path mode=Path::automatic,
                   unsigned max_rank=64) {
    using namespace detail;
    if (!src || n!=bytes || max_rank>64 || !little_endian()) return false;
    Arithmetic env;
    Engine e(mode);
    Words x;
    std::memcpy(x.data(),src,bytes);
    Bytes best(bytes);
    std::memcpy(best.data(),src,bytes);
    unsigned rank=0;
    predict(x,best,rank,max_rank,e);
    Bytes result(header+best.size());
    auto *p=result.data();
    std::memcpy(p,"K31S",4);
    p[4]=1;
    p[5]=best.size()<bytes;
    p[6]=uint8_t(rank);
    p[7]=0;
    p[8]=p[9]=uint8_t(side);
    p[10]=4;
    p[11]=0;
    put(p+12,uint32_t(best.size()));
    put(p+16,~e.crc(static_cast<const uint8_t*>(src),bytes));
    std::memcpy(p+header,best.data(),best.size());
    put(p+20,e.wire(p,result.size()));
    frame.swap(result);
    return true;
}

// Decode into private bounded storage. Publish only after both CRCs pass.
inline bool decode(const uint8_t *p,size_t n,void *dst,size_t capacity,Path mode=Path::automatic) {
    using namespace detail;
    if (!p || !dst || capacity<bytes || n<header || n>max_frame || !little_endian()) return false;
    Engine e(mode);
    if (std::memcmp(p,"K31S",4) || p[4]!=1 || p[5]>1 || p[6]>64 || p[7] ||
        p[8]!=side || p[9]!=side || p[10]!=4 || p[11] || get(p+12)!=n-header ||
        get(p+20)!=e.wire(p,n)) return false;
    const auto *cur=p+header, *end=p+n;
    Words x{};
    if (!p[5]) {
        if (p[6] || n!=max_frame) return false;
        std::memcpy(x.data(),cur,bytes);
    } else {
        if (n==max_frame) return false;
        Arithmetic env;
        Matrix pred{};
        std::array<bool,side> taken{};
        for (unsigned k=0;k<p[6];++k) {
            if (size_t(end-cur)<1+4*(2*side-k-1)) return false;
            unsigned row=*cur++;
            if (row>=side || taken[row]) return false;
            taken[row]=true;
            Pair f{};
            f[row]=1.f;
            for (size_t j=0;j<2*side;++j) {
                if (j<side && taken[j]) continue;
                uint32_t mag=get(cur)&0x7fffffffu;
                if (mag>(j<side?0x3f800000u:0x5d800000u)) return false;
                std::memcpy(&f[j],cur,4);
                cur+=4;
            }
            e.update(pred,f);
        }
        Plane a;
        for (int shift=0;shift<32;shift+=8) {
            if (!unpack(cur,end,a)) return false;
            e.split<false>(x,a,shift);
        }
        if (cur!=end) return false;
        for (size_t i=0;i<cells;++i)
            x[i]=fold(fold(bits(pred[i]))+((x[i]>>1)^(0u-(x[i]&1))));
    }
    if (~e.crc(reinterpret_cast<const uint8_t*>(x.data()),bytes)!=get(p+16)) return false;
    std::memcpy(dst,x.data(),bytes);
    return true;
}
} // namespace k31_state
#undef K31_CODEC_X86
#ifdef K31_CODEC_FAST
#undef K31_CODEC_FAST
#endif
