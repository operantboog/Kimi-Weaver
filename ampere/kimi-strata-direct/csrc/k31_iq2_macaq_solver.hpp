#pragma once
#include "iq2_xxs_tables.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace k31_mqr {
using Byte=uint8_t;
constexpr int H=3584, I=3072, plane=H*66, stripe=3*plane, expert=12*stripe;
static_assert(stripe==709632 && expert==8515584);
enum Projection : int { gate,up,down };
inline void require(bool ok) {
    if (!ok) throw std::invalid_argument("invalid IQ2 data, extent or solver configuration");
}
inline int cols(Projection p) { return p==down ? I : H; }
inline int rows(Projection p) { return p==down ? H : I; }
struct Location { int body,scale; };
inline Location locate(Projection p,int r,int b) {
    require(p>=gate && p<=down && r>=0 && r<rows(p) && b>=0 && b<cols(p)/256);
    int base=(p==down ? b : r/256)*stripe+int(p)*plane;
    int index=p==down ? r : (r%256)*14+b;
    return {base+64*index,base+64*H+2*index};
}
using Block=std::array<Byte,66>;
inline Block unpack(const Byte* rec,Location loc) {
    Block b;
    std::memcpy(b.data(),rec+loc.scale,2);
    std::memcpy(b.data()+2,rec+loc.body,64);
    return b;
}
inline int code_offset(int slot) { return 2+(slot/4)*8+slot%4; }
inline void repack(Byte* rec,Location loc,const Block& b) {
    require(!std::memcmp(rec+loc.scale,b.data(),2));
    for (int i=0;i<64;i+=8) require(!std::memcmp(rec+loc.body+i+4,b.data()+i+6,4));
    for (int i=0;i<64;i+=8) std::memcpy(rec+loc.body+i,b.data()+i+2,4);
}
inline int magnitude(int code,int j) {
    return int((K31_IQ2XXS_GRID[code]>>(8*j))&255);
}
struct Group {
    float scale;
    Byte signs;
    Group(const Block& b,int slot) {
        _Float16 d;
        uint32_t hi;
        std::memcpy(&d,b.data(),2);
        std::memcpy(&hi,b.data()+6+8*(slot/4),4);
        scale=float(d)*(2*(hi>>28)+1)*0.125f;
        require(std::isfinite(scale));
        signs=K31_KSIGNS_IQ2XS[(hi>>(7*(slot%4)))&127];
    }
    float value(int code,int j) const {
        int m=magnitude(code,j);
        return scale*((signs>>j)&1 ? -m : m);
    }
};
struct Samples {
    int n;
    const float* x; // row-major, Down already includes the router weight once
    const Byte* widths;
    void validate(int k) const {
        require(n>=0 && n<=1048576 && (!n || (x && widths)));
        for (int i=0;i<n;++i) require(widths[i]>=1 && widths[i]<=12);
        for (size_t i=0;i<size_t(n)*k;++i) require(std::isfinite(x[i]));
    }
};
struct Row {
    Projection p;
    int r;
    std::vector<Block> data;
    Row(const Byte* rec,size_t size,Projection proj,int row):p(proj),r(row) {
        require(rec && size==expert);
        for (int i=0;i<cols(p)/256;++i) data.push_back(unpack(rec,locate(p,r,i)));
    }
    bool active(int width,int b) const { return (p==down ? b : r/256)<width; }
    void commit(Byte* rec) const {
        for (int b=0;b<int(data.size());++b) repack(rec,locate(p,r,b),data[b]);
    }
    // Keep the full reference, including omitted Down columns. The native
    // prediction alone is width-masked, independently for each routed token.
    void predict(const Samples& s,const float* target,double* truth,double* pred) const {
        int k=cols(p);
        s.validate(k);
        require(target && (!s.n || (truth && pred)));
        std::vector<float> w(k);
        for (int c=0;c<k;c+=8) {
            const Block& block=data[c/256];
            int slot=c/8%32;
            Group g(block,slot);
            int code=block[code_offset(slot)];
            for (int j=0;j<8;++j) {
                require(std::isfinite(target[c+j]));
                w[c+j]=g.value(code,j);
            }
        }
        for (int i=0;i<s.n;++i) {
            auto x=s.x+size_t(i)*k;
            double a=0,b=0;
            for (int c=0;c<k;++c) {
                a=std::fma(double(x[c]),double(target[c]),a);
                if (active(s.widths[i],c/256)) b=std::fma(double(x[c]),double(w[c]),b);
            }
            truth[i]=a;
            pred[i]=b;
        }
    }
};
inline double norm(const std::vector<double>& v) {
    double acc=0;
    for (double d:v) acc=std::fma(d,d,acc);
    require(std::isfinite(acc));
    return acc;
}
// An 8-column tile of X'Xe and X'X. Build once for each coordinate,
// updating Xe after accepting a whole 8-value code. No dense K by K matrix.
struct Tile {
    double grad[8]{},gram[8][8]{};
    void add(const float* x,double residual) {
        for (int j=0;j<8;++j) {
            grad[j]=std::fma(double(x[j]),residual,grad[j]);
            for (int k=0;k<8;++k) gram[j][k]=std::fma(double(x[j]),double(x[k]),gram[j][k]);
        }
    }
    double score(const double* d) const {
        double v=0;
        for (int j=0;j<8;++j) {
            double t=2*grad[j];
            for (int k=0;k<8;++k) t=std::fma(gram[j][k],d[k],t);
            v=std::fma(t,d[j],v);
        }
        return v;
    }
    template<bool Fast>
    int choose(Group g,int current,int original) const {
        // Candidate zero is always the source. The incumbent wins ties.
        int best=current;
        double loss=0;
        auto consider=[&](int code,double delta) {
            require(std::isfinite(delta));
            if (delta<loss) { loss=delta; best=code; }
        };
        double old[8],d[8];
        for (int j=0;j<8;++j) {
            old[j]=g.value(current,j);
            d[j]=double(g.value(original,j))-old[j];
        }
        consider(original,score(d));
#if defined(__AVX2__) && defined(__FMA__)
        if constexpr (Fast) {
            // SIMD over candidates, with the same FP64 FMA order as scalar.
            for (int c=0;c<256;c+=4) {
                __m256d delta[8];
                for (int j=0;j<8;++j) {
                    auto vals=_mm256_setr_pd(g.value(c,j),g.value(c+1,j),g.value(c+2,j),g.value(c+3,j));
                    delta[j]=_mm256_sub_pd(vals,_mm256_set1_pd(old[j]));
                }
                auto v=_mm256_setzero_pd();
                for (int j=0;j<8;++j) {
                    auto t=_mm256_set1_pd(2*grad[j]);
                    for (int k=0;k<8;++k)
                        t=_mm256_fmadd_pd(_mm256_set1_pd(gram[j][k]),delta[k],t);
                    v=_mm256_fmadd_pd(t,delta[j],v);
                }
                double costs[4];
                _mm256_storeu_pd(costs,v);
                for (int i=0;i<4;++i) consider(c+i,costs[i]);
            }
            return best;
        }
#endif
        for (int c=0;c<256;++c) {
            for (int j=0;j<8;++j) d[j]=double(g.value(c,j))-old[j];
            consider(c,score(d));
        }
        return best;
    }
};
struct Result {
    double before=0,after=0;
    int edits=0,passes=0,skipped_blocks=0;
};
template<bool Fast>
Result solve(Row& row,const Samples& s,const float* target,int minimum,int passes) {
    require(minimum>0 && passes>0 && passes<=64);
    auto source=row.data;
    s.validate(cols(row.p));
    std::vector<double> error(s.n),trial(s.n),truth(s.n);
    auto refresh=[&]() {
        row.predict(s,target,truth.data(),error.data());
        for (int i=0;i<s.n;++i) error[i]-=truth[i];
        return norm(error);
    };
    Result res;
    res.before=res.after=refresh();
    std::vector<int> covered(source.size());
    for (int b=0;b<int(source.size());++b) {
        for (int i=0;i<s.n;++i) covered[b]+=row.active(s.widths[i],b);
        res.skipped_blocks+=(covered[b]<minimum);
    }
    if (s.n<minimum || !res.before) return res;
    for (int pass=0;pass<passes;++pass) {
        auto prior=row.data;
        double loss=res.after;
        for (int b=0;b<int(source.size());++b) {
            if (covered[b]<minimum) continue;
            auto& block=row.data[b];
            for (int slot=0;slot<32 && loss>0;++slot) {
                Group group(block,slot);
                if (!group.scale) continue;
                int off=code_offset(slot),current=block[off];
                auto input=[&](int i) { return s.x+size_t(i)*cols(row.p)+256*b+8*slot; };
                Tile tile;
                for (int i=0;i<s.n;++i)
                    if (row.active(s.widths[i],b)) tile.add(input(i),error[i]);
                int best=tile.choose<Fast>(group,current,source[b][off]);
                if (best==current) continue;
                trial=error;
                for (int i=0;i<s.n;++i) if (row.active(s.widths[i],b)) {
                    for (int j=0;j<8;++j) {
                        double d=double(group.value(best,j))-group.value(current,j);
                        trial[i]=std::fma(double(input(i)[j]),d,trial[i]);
                    }
                }
                double candidate=norm(trial);
                if (candidate<loss) {
                    error.swap(trial);
                    loss=candidate;
                    block[off]=Byte(best);
                }
            }
        }
        // Recompute from packed weights to prevent cumulative roundoff
        // from accepting a regression, even with nearly cancelling dots.
        double checked=refresh();
        if (checked>=res.after) { row.data.swap(prior); break; }
        res.after=checked;
        ++res.passes;
        if (!checked) break;
    }
    for (int b=0;b<int(source.size());++b)
        for (int j=0;j<32;++j)
            res.edits+=source[b][code_offset(j)]!=row.data[b][code_offset(j)];
    return res;
}
} // namespace k31_mqr
