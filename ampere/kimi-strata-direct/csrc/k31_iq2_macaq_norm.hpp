#pragma once
#include "k31_iq2_macaq_solver.hpp"

namespace k31_mqr::preserve {
// An IQ2 slot has one fixed sign mask and a common scale.
// Compare integers before scaling, including when that scale is zero.
inline int energy(int code) {
    int e = 0;
    for (int j = 0; j < 8; ++j) {
        int v = magnitude(code,j);
        e += v*v;
    }
    return e;
}

struct Classes {
    std::array<std::vector<Byte>,256> peers;
    Classes() {
        for (int i=0; i<256; ++i)
            for (int j=0; j<256; ++j)
                if (j!=i && energy(i)==energy(j)) peers[i].push_back(Byte(j));
    }
};

// A constant signed dual offset shifts the fit residual during one sweep.
// Recompute the full packed row and retain the incumbent on ties.
inline Result solve_norm(Row& row, const Samples& s, const float* target,
                         int minimum, int passes, const double* bias=nullptr) {
    static const Classes classes;
    require(minimum>0 && passes>0 && passes<=64);
    const int k=cols(row.p);
    s.validate(k);
    require(!bias || row.p==down);
    auto source=row.data;
    std::vector<double> residual(s.n), truth(s.n), trial(s.n);
    auto refresh=[&] {
        row.predict(s,target,truth.data(),residual.data());
        for (int i=0; i<s.n; ++i)
            residual[i]=(residual[i]-truth[i])+(bias ? bias[i] : 0.);
        return norm(residual);
    };
    Result out;
    out.before=out.after=refresh();
    std::vector<int> covered(source.size());
    for (int b=0; b<k/256; ++b) {
        for (int i=0; i<s.n; ++i) covered[b]+=row.active(s.widths[i],b);
        out.skipped_blocks+=covered[b]<minimum;
    }
    if (s.n<minimum || !out.before) return out;
    for (int pass=0; pass<passes; ++pass) {
        auto saved=row.data;
        double loss=out.after;
        for (int b=0; b<k/256; ++b) {
            if (covered[b]<minimum) continue;
            auto &block=row.data[b];
            for (int slot=0; slot<32 && loss>0; ++slot) {
                const int off=code_offset(slot), current=block[off];
                const auto &peers=classes.peers[current];
                Group g(block,slot);
                if (!g.scale || peers.empty()) continue;
                auto input=[&](int i) { return s.x+size_t(i)*k+b*256+slot*8; };
                Tile tile;
                for (int i=0; i<s.n; ++i)
                    if (row.active(s.widths[i],b)) tile.add(input(i),residual[i]);
                int best=current;
                double gain=0, d[8];
                auto difference=[&](int code) {
                    for (int j=0; j<8; ++j)
                        d[j]=double(g.value(code,j))-g.value(current,j);
                };
                for (int code:peers) {
                    difference(code);
                    double delta=tile.score(d);
                    require(std::isfinite(delta));
                    if (delta<gain) { gain=delta; best=code; }
                }
                if (current==best) continue;
                difference(best);
                trial=residual;
                for (int i=0; i<s.n; ++i) if (row.active(s.widths[i],b))
                    for (int j=0; j<8; ++j)
                        trial[i]=std::fma(double(input(i)[j]),d[j],trial[i]);
                double checked=norm(trial);
                if (checked<loss) {
                    block[off]=Byte(best);
                    residual.swap(trial);
                    loss=checked;
                }
            }
        }
        double checked=refresh();
        if (checked>=out.after) { row.data.swap(saved); break; }
        out.after=checked;
        ++out.passes;
        if (!checked) break;
    }
    for (int b=0; b<k/256; ++b)
        for (int j=0; j<32; ++j) {
            int off=code_offset(j);
            require(energy(source[b][off])==energy(row.data[b][off]));
            out.edits+=source[b][off]!=row.data[b][off];
        }
    return out;
}
} // namespace k31_mqr::preserve
