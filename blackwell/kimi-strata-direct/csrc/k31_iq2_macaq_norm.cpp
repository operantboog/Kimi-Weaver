#include "k31_iq2_macaq_norm.hpp"
using namespace k31_mqr;

// Raw buffers are sized and validated by the offline manifest reader.
extern "C" int norm_fit(Byte *rec, size_t size, int p, int row, int n,
                        const float *x, const Byte *widths, const float *target,
                        int minimum, int passes, const double *bias) try {
    require(p>=gate && p<=down);
    Row r(rec,size,Projection(p),row);
    preserve::solve_norm(r,{n,x,widths},target,minimum,passes,bias);
    r.commit(rec);
    return 0;
} catch (...) { return 1; }

extern "C" int norm_decode(const Byte *rec, size_t size, int p, int row, float *dst) try {
    require(p>=gate && p<=down && dst);
    Row r(rec,size,Projection(p),row);
    for (const auto &b:r.data) for (int i=0; i<32; ++i) {
        Group g(b,i);
        for (int j=0; j<8; ++j) *dst++=g.value(b[code_offset(i)],j);
    }
    return 0;
} catch (...) { return 1; }
