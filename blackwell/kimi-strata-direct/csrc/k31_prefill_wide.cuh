#pragma once
// Wide grouped-prefill expert kernels. Standalone; no backend registration.
//
// v1 decodes every IQ2_XXS weight again for each 8-token tile. Here a warp
// decodes an A fragment once and multiplies it with up to NT eight-token B
// tiles. Tokens arrive sorted by descending width (FlatCsr), so the tokens
// that use stripe s are always a prefix: width tiers can share one tile.
// Bucket order, rounding and the integer path match v1, so Q8 activations and
// EXACT_SUM cells are bit-identical to it.
#include "k31_hot_iq2_imma_v3.cuh"

namespace k31_prefill_wide {
using k31_hot_v3::Tables;
using k31_hot_v3::blocks;
using k31_hot_v3::dim;
using k31_hot_v3::inter;
using k31_hot_v3::matrix;
using k31_hot_v3::payload;
using k31_hot_v3::stripe;
using k31_hot_v3::stripes;

struct Job {
    uint64_t offset;         // expert byte offset in the arena
    int begin, count;        // batch-local token range, width-descending
    uint16_t active[12];     // tokens whose width exceeds stripe s
};
constexpr int max_tiles=256, tile_tokens=8, group=32, max_tokens=max_tiles*tile_tokens;
// One launch's metadata, copied to the device as a block.
struct Wave {
    Job jobs[max_tiles];
    uint32_t gu[max_tiles*stripes], down[max_tiles];
    int token[max_tokens];
    float weight[max_tokens];
    int n_jobs, n_gu, n_down, n_tokens;
};
// Regroups the engine's homogeneous 8-token tiles. Consecutive tiles of one
// slot become one job; FlatCsr already orders them by descending width.
// Returns false, for a caller to stop on, if any invariant does not hold.
template<class Offset>
inline bool pack(const int* slots, const int* widths, const int* tmap, const float* w, int tiles,
                 Offset offset, Wave& o) {
    o.n_jobs=o.n_gu=o.n_down=o.n_tokens=0;
    if (tiles<1 || tiles>max_tiles) return false;
    for (int i=0;i<tiles;) {
        Job& j=o.jobs[o.n_jobs];
        j={};
        j.offset=offset(slots[i]);
        j.begin=o.n_tokens;
        int last=stripes;
        const int slot=slots[i];
        for (;i<tiles && slots[i]==slot;++i) {
            if (widths[i]<1 || widths[i]>last) return false;
            last=widths[i];
            int n=0;
            while (n<tile_tokens && tmap[i*tile_tokens+n]>=0) ++n;
            for (int k=n;k<tile_tokens;++k) if (tmap[i*tile_tokens+k]>=0) return false;
            if (!n) return false;
            for (int k=0;k<n;++k) {
                o.token[o.n_tokens]=tmap[i*tile_tokens+k];
                o.weight[o.n_tokens++]=w[i*tile_tokens+k];
            }
            j.count+=n;
            for (int s=0;s<last;++s) j.active[s]=uint16_t(j.active[s]+n);
        }
        const uint32_t id=o.n_jobs++;
        for (int s=0;s<stripes;++s)
            for (int c=0;c*group<j.active[s];++c) o.gu[o.n_gu++]=id|uint32_t(s)<<8|uint32_t(c)<<12;
        for (int c=0;c*group<j.count;++c) o.down[o.n_down++]=id|uint32_t(c)<<12;
    }
    return true;
}
struct Args {
    const uint8_t* arena;
    const int8_t* xq;        // [token][dim]
    const float* xd;         // [token][blocks]
    const Job* jobs;
    const uint32_t* gu;      // job | stripe<<8 | chunk<<12
    const uint32_t* down;    // job | chunk<<12
    const int* token;        // batch-local index -> token row
    const float* weight;
    int8_t* hq;              // [batch-local][inter]
    float* hd;               // [batch-local][stripes]
    float* out;
    unsigned long long* fixed;
    float beta, linear;
#ifdef K31_LAB_MUTANTS
    int mutant;
#endif
};
#ifdef K31_LAB_MUTANTS
#define K31_PW_MUT(p, n) ((p).mutant == (n))
#else
#define K31_PW_MUT(p, n) false
#endif

#ifdef __CUDACC__
namespace detail {
using k31_hot_v3::decode;
using k31_hot_v3::detail::source;

__device__ __forceinline__ void stage(Tables& lut) {
    for (int i=threadIdx.x;i<128;i+=blockDim.x)
        reinterpret_cast<uint4*>(lut.grid)[i]=__ldg(reinterpret_cast<const uint4*>(source.grid)+i);
    for (int i=threadIdx.x;i<64;i+=blockDim.x)
        reinterpret_cast<uint4*>(lut.signs)[i]=__ldg(reinterpret_cast<const uint4*>(source.signs)+i);
    __syncthreads();
}
struct Frag { uint32_t a0,b0,a1,b1; int la,lb; };
__device__ __forceinline__ Frag fragment(const Tables& lut, uint32_t ga, uint32_t sa,
                                         uint32_t gb, uint32_t sb) {
    const int h=threadIdx.x&1, j=(threadIdx.x>>1)&1;
    return {decode(lut.grid,lut.signs,ga,sa,h,j), decode(lut.grid,lut.signs,gb,sb,h,j),
            decode(lut.grid,lut.signs,ga,sa,h,j+2), decode(lut.grid,lut.signs,gb,sb,h,j+2),
            int(2*(sa>>28)+1), int(2*(sb>>28)+1)};
}
__device__ __forceinline__ void mma(const Frag& f, int x, int y, int* sum) {
    int a,b,c,d;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
        : "r"(f.a0), "r"(f.b0), "r"(f.a1), "r"(f.b1), "r"(x), "r"(y));
    sum[0]+=f.la*a; sum[1]+=f.la*b; sum[2]+=f.lb*c; sum[3]+=f.lb*d;
}
// Lanes writing two token columns, and lanes reading 32 rows, hit distinct banks.
__device__ __forceinline__ int cell(int tok, int row) {
    return tok*256+(row^(8*((tok>>1)&3)));
}

// One K=256 block of P weight matrices times NT token tiles.
template<int P, int NT>
__device__ __forceinline__ void block_dot(const Tables& lut, const uint8_t* const (&mat)[P], int r, int step,
        const int8_t* const (&x)[NT], int nt, const float (&dx)[NT][2], float (&part)[P][NT][4],
        bool skip_scale) {
    int sum[P][NT][4]={};
    #pragma unroll 1
    for (int pair=0;pair<4;++pair) {
        Frag f[P][2];
        #pragma unroll
        for (int m=0;m<P;++m) {
            const uint4* w=reinterpret_cast<const uint4*>(mat[m]+64*r);
            const uint4 lo=__ldg(w+pair), hi=__ldg(w+32*step+pair);
            f[m][0]=fragment(lut,lo.x,lo.y,hi.x,hi.y);
            f[m][1]=fragment(lut,lo.z,lo.w,hi.z,hi.w);
            if (skip_scale && pair==3) f[m][1].la=1;
        }
        #pragma unroll
        for (int n=0;n<NT;++n) {
            if (n>=nt) break;
            const int* xp=reinterpret_cast<const int*>(x[n]+64*pair)+(threadIdx.x&3);
            #pragma unroll
            for (int i=0;i<2;++i) {
                const int u=__ldg(xp+8*i), v=__ldg(xp+8*i+4);
                #pragma unroll
                for (int m=0;m<P;++m) mma(f[m][i],u,v,sum[m][n]);
            }
        }
    }
    #pragma unroll
    for (int m=0;m<P;++m) {
        const __half* d=reinterpret_cast<const __half*>(mat[m]+payload)+r;
        const float a=__half2float(__ldg(d))*0.125f, b=__half2float(__ldg(d+8*step))*0.125f;
        #pragma unroll
        for (int n=0;n<NT;++n) {
            part[m][n][0]=__fmaf_rn(a*dx[n][0],float(sum[m][n][0]),part[m][n][0]);
            part[m][n][1]=__fmaf_rn(a*dx[n][1],float(sum[m][n][1]),part[m][n][1]);
            part[m][n][2]=__fmaf_rn(b*dx[n][0],float(sum[m][n][2]),part[m][n][2]);
            part[m][n][3]=__fmaf_rn(b*dx[n][1],float(sum[m][n][3]),part[m][n][3]);
        }
    }
}

// Gate + Up + SiTU + Q8. A block owns one 256-row stripe of one expert for up
// to 8*NT tokens; RW warps walk its sixteen 16-row tiles.
template<int NT, int RW, bool Joint, int MinBlocks>
__global__ void __launch_bounds__(32*RW,MinBlocks) gate_up(const __grid_constant__ Args p) {
    __shared__ Tables lut;
    __shared__ float act[8*NT*256];
    const uint32_t item=__ldg(p.gu+blockIdx.x);
    const int s=(item>>8)&15, chunk=item>>12;
    const Job& job=p.jobs[item&255];
    const int active=job.active[s], first=job.begin+chunk*8*NT;
    const int cnt=min(8*NT,active-chunk*8*NT), nt=(cnt+7)>>3;
    stage(lut);
    const int warp=threadIdx.x>>5, lane=threadIdx.x&31, g=lane>>2, q=lane&3;
    const uint8_t* base=p.arena+(K31_PW_MUT(p,5)?p.jobs[0].offset:job.offset)+size_t(s)*stripe;
    const int8_t* xb[NT];
    int td[NT][2];
    #pragma unroll
    for (int n=0;n<NT;++n) {
        const int i=8*n+g, c=8*n+2*q;
        auto tok=[&](int j) { return K31_PW_MUT(p,4) ? first+j : __ldg(p.token+first+j); };
        xb[n]=p.xq+size_t(tok(i<cnt?i:0))*dim;
        td[n][0]=c<cnt?tok(c):-1;
        td[n][1]=c+1<cnt?tok(c+1):-1;
    }
    #pragma unroll 1
    for (int tile=warp;tile<16;tile+=RW) {
        const int row=16*tile+g;
        constexpr int P=Joint?2:1;
        #pragma unroll 1
        for (int pass=0;pass<(Joint?1:2);++pass) {
            float total[P][NT][4]={};
            #pragma unroll 1
            for (int bucket=0;bucket<4;++bucket) {
                float part[P][NT][4]={};
                #pragma unroll 1
                for (int k=bucket;k<blocks;k+=4) {
                    const uint8_t* mat[P];
                    const int8_t* x[NT];
                    float dx[NT][2];
                    #pragma unroll
                    for (int m=0;m<P;++m) mat[m]=base+(Joint?m:pass)*matrix;
                    #pragma unroll
                    for (int n=0;n<NT;++n) {
                        x[n]=xb[n]+k*256;
                        dx[n][0]=td[n][0]<0?0.f:__ldg(p.xd+td[n][0]*blocks+k);
                        dx[n][1]=td[n][1]<0?0.f:__ldg(p.xd+td[n][1]*blocks+k);
                    }
                    block_dot<P,NT>(lut,mat,row*blocks+k,blocks,x,nt,dx,part,K31_PW_MUT(p,3));
                }
                #pragma unroll
                for (int m=0;m<P;++m) for (int n=0;n<NT;++n) for (int i=0;i<4;++i)
                    total[m][n][i]=__fadd_rn(total[m][n][i],part[m][n][i]);
            }
            #pragma unroll
            for (int n=0;n<NT;++n) {
                #pragma unroll
                for (int i=0;i<4;++i) {
                    const int t=8*n+2*q+(i&1), at=cell(t,row+8*(i>>1));
                    if (t>=cnt) continue;
                    if (!Joint && !pass) { act[at]=total[0][n][i]; continue; }
                    const float gv=Joint?total[0][n][i]:act[at], wt=__ldg(p.weight+first+t);
                    float u=total[P-1][n][i];
                    float a=p.beta*tanhf(gv/p.beta)*(1.f/(1.f+__expf(-gv)));
                    if (p.linear>0.f) u=p.linear*tanhf(u/p.linear);
                    act[at]=wt!=0.f?wt*a*u:0.f;
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int t=warp;t<cnt;t+=RW) {
        float m=0;
        #pragma unroll
        for (int j=0;j<256;j+=32) m=fmaxf(m,fabsf(act[cell(t,lane+j)]));
        #pragma unroll
        for (int o=16;o;o>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,o));
        const float d=m/127.f, inv=d>0.f?1.f/d:0.f;
        if (!lane) p.hd[(first+t)*stripes+s]=d;
        int8_t* h=p.hq+size_t(first+t)*inter+s*256+lane;
        #pragma unroll
        for (int j=0;j<256;j+=32)
            h[j]=int8_t(max(-127,min(127,__float2int_rn(act[cell(t,lane+j)]*inv))));
    }
}

// Down. No barrier after the table copy: each warp owns 16 rows, reduces its
// four ordered buckets in registers and adds straight into the output.
template<int NT, int RW, bool Exact, int MinBlocks>
__global__ void __launch_bounds__(32*RW,MinBlocks) down(const __grid_constant__ Args p) {
    __shared__ Tables lut;
    const uint32_t item=__ldg(p.down+blockIdx.y);
    const int chunk=item>>12;
    const Job& job=p.jobs[item&255];
    const int rel=chunk*8*NT, first=job.begin+rel;
    const int cnt=min(8*NT,job.count-rel), nt=(cnt+7)>>3;
    stage(lut);
    const int lane=threadIdx.x&31, g=lane>>2, q=lane&3;
    const int row=16*(blockIdx.x*RW+(threadIdx.x>>5))+g;
    if (row>=dim) return;
    const uint8_t* base=p.arena+(K31_PW_MUT(p,5)?p.jobs[0].offset:job.offset)+2*matrix;
    float total[1][NT][4]={};
    #pragma unroll 1
    for (int bucket=0;bucket<4;++bucket) {
        float part[1][NT][4]={};
        #pragma unroll 1
        for (int k=bucket;k<stripes;k+=4) {
            const int live=int(job.active[k])-rel;      // width-descending prefix
            if (live<=0) break;
            const uint8_t* mat[1]={base+size_t(k)*stripe};
            const int8_t* x[NT];
            float dx[NT][2];
            #pragma unroll
            for (int n=0;n<NT;++n) {
                const int i=8*n+g, c=8*n+2*q;
                x[n]=p.hq+size_t(first+(i<cnt?i:0))*inter+k*256;
                const int lim=K31_PW_MUT(p,6)?cnt:live;
                dx[n][0]=c<lim&&c<cnt?__ldg(p.hd+(first+c)*stripes+k):0.f;
                dx[n][1]=c+1<lim&&c+1<cnt?__ldg(p.hd+(first+c+1)*stripes+k):0.f;
            }
            block_dot<1,NT>(lut,mat,row,1,x,min(nt,(live+7)>>3),dx,part,K31_PW_MUT(p,3));
        }
        #pragma unroll
        for (int n=0;n<NT;++n) for (int i=0;i<4;++i)
            total[0][n][i]=__fadd_rn(total[0][n][i],part[0][n][i]);
    }
    if (K31_PW_MUT(p,1) || (K31_PW_MUT(p,2) && row+8>=dim-8)) return;
    #pragma unroll
    for (int n=0;n<NT;++n) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int t=8*n+2*q+(i&1);
            if (t>=cnt) continue;
            const size_t at=size_t(__ldg(p.token+first+t))*dim+row+8*(i>>1);
            if constexpr (Exact) k31_exact_sum::add_term(p.fixed,at,total[0][n][i]);
            else atomicAdd(p.out+at,total[0][n][i]);
        }
    }
}
// ---- Fragment-staged variants -------------------------------------------
// One K=256 activation block is staged once per CTA as [tile][chunk][token]
// of 16-byte chunks. Lane l then reads its B registers for chunk c at byte
// n*2048 + c*128 + 4*l: 32 distinct banks and constant offsets.
template<int NT> struct Stage { uint4 v[NT][16][8]; };

__device__ __forceinline__ void copy16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
        "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template<int N> __device__ __forceinline__ void wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
// Bucket order 0,4,8,..,1,5,9,.. below lim; returns lim or more at the end.
__device__ __forceinline__ int advance(int k, int lim) {
    if (k>=lim) return k;
    if (k+4<lim) return k+4;
    const int b=(k&3)+1;
    return b<4&&b<lim?b:99;
}
template<int NT, class Src>
__device__ __forceinline__ void fill(Stage<NT>& st, int live, Src src) {
    for (int i=threadIdx.x;i<NT*128;i+=blockDim.x) {
        const int t=i>>4, c=i&15;
        if (t<live) copy16(&st.v[t>>3][c][t&7],src(t)+16*c);
    }
}
template<int NT>
__device__ __forceinline__ void staged_dot(const Tables& lut, const uint8_t* mat, int r, int step,
        const Stage<NT>& st, int nt, const float (&dx)[NT][2], float (&part)[NT][4], bool skip_scale) {
    int sum[NT][4]={};
    const int* xp=reinterpret_cast<const int*>(&st)+(threadIdx.x&31);
    const uint4* w=reinterpret_cast<const uint4*>(mat+64*r);
    #pragma unroll 1
    for (int pair=0;pair<4;++pair) {
        const uint4 lo=__ldg(w+pair), hi=__ldg(w+32*step+pair);
        #pragma unroll
        for (int i=0;i<2;++i) {
            Frag f=i?fragment(lut,lo.z,lo.w,hi.z,hi.w):fragment(lut,lo.x,lo.y,hi.x,hi.y);
            if (skip_scale && i && pair==3) f.la=1;
            #pragma unroll
            for (int n=0;n<NT;++n) {
                if (n>=nt) break;
                const int* b=xp+n*512+(4*pair+2*i)*32;
                mma(f,b[0],b[32],sum[n]);
            }
        }
    }
    const __half* d=reinterpret_cast<const __half*>(mat+payload)+r;
    const float a=__half2float(__ldg(d))*0.125f, b=__half2float(__ldg(d+8*step))*0.125f;
    #pragma unroll
    for (int n=0;n<NT;++n) {
        part[n][0]=__fmaf_rn(a*dx[n][0],float(sum[n][0]),part[n][0]);
        part[n][1]=__fmaf_rn(a*dx[n][1],float(sum[n][1]),part[n][1]);
        part[n][2]=__fmaf_rn(b*dx[n][0],float(sum[n][2]),part[n][2]);
        part[n][3]=__fmaf_rn(b*dx[n][1],float(sum[n][3]),part[n][3]);
    }
}
template<int NT>
__device__ __forceinline__ void flush(float (&total)[NT][4], float (&part)[NT][4]) {
    #pragma unroll
    for (int n=0;n<NT;++n) for (int i=0;i<4;++i) {
        total[n][i]=__fadd_rn(total[n][i],part[n][i]);
        part[n][i]=0.f;
    }
}

template<int NT, int Depth>
__global__ void __launch_bounds__(512,1) gate_up_s(const __grid_constant__ Args p) {
    __shared__ Tables lut;
    // The ring is dead before the first activation is written: share the bytes.
    __shared__ union Shared { Stage<NT> ring[Depth]; float act[8*NT*256]; __device__ Shared() {} } sm;
    auto& ring=sm.ring;
    auto& act=sm.act;
    __shared__ float xd[8*NT][16];
    __shared__ int toks[8*NT];
    const uint32_t item=__ldg(p.gu+blockIdx.x);
    const int s=(item>>8)&15, chunk=item>>12;
    const Job& job=p.jobs[item&255];
    const int first=job.begin+chunk*8*NT, cnt=min(8*NT,int(job.active[s])-chunk*8*NT), nt=(cnt+7)>>3;
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31, g=lane>>2, q=lane&3;
    if (tid<cnt) toks[tid]=K31_PW_MUT(p,4)?first+tid:__ldg(p.token+first+tid);
    stage(lut);
    for (int i=tid;i<cnt*16;i+=512)
        xd[i>>4][i&15]=(i&15)<blocks?__ldg(p.xd+toks[i>>4]*blocks+(i&15)):0.f;
    auto src=[&](int k) { return [&p,k](int t) { return p.xq+size_t(toks[t])*dim+k*256; }; };
    int ahead=0;
    #pragma unroll
    for (int d=0;d<Depth-1;++d) {
        fill(ring[d],cnt,src(ahead));
        commit();
        ahead=advance(ahead,blocks);
    }
    const uint8_t* base=p.arena+(K31_PW_MUT(p,5)?p.jobs[0].offset:job.offset)+size_t(s)*stripe;
    const int row=16*warp+g;
    float gt[NT][4]={}, ut[NT][4]={}, gp[NT][4]={}, up[NT][4]={};
    int slot=0;
    #pragma unroll 1
    for (int k=0;k<blocks;) {
        wait<Depth-2>();
        __syncthreads();   // stage k is visible, every warp left the previous one
        const int prev=slot?slot-1:Depth-1;
        if (ahead<blocks) fill(ring[prev],cnt,src(ahead));
        commit();
        ahead=advance(ahead,blocks);
        float dx[NT][2];
        #pragma unroll
        for (int n=0;n<NT;++n) {
            dx[n][0]=8*n+2*q<cnt?xd[8*n+2*q][k]:0.f;
            dx[n][1]=8*n+2*q+1<cnt?xd[8*n+2*q+1][k]:0.f;
        }
        staged_dot<NT>(lut,base,row*blocks+k,blocks,ring[slot],nt,dx,gp,K31_PW_MUT(p,3));
        staged_dot<NT>(lut,base+matrix,row*blocks+k,blocks,ring[slot],nt,dx,up,K31_PW_MUT(p,3));
        const int next=advance(k,blocks);
        if (next!=k+4) { flush(gt,gp); flush(ut,up); }
        k=next;
        slot=slot+1==Depth?0:slot+1;
    }
    __syncthreads();
    #pragma unroll
    for (int n=0;n<NT;++n) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int t=8*n+2*q+(i&1);
            if (t>=cnt) continue;
            const float gv=gt[n][i], wt=__ldg(p.weight+first+t);
            float u=ut[n][i];
            float a=p.beta*tanhf(gv/p.beta)*(1.f/(1.f+__expf(-gv)));
            if (p.linear>0.f) u=p.linear*tanhf(u/p.linear);
            act[cell(t,row+8*(i>>1))]=wt!=0.f?wt*a*u:0.f;
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int t=warp;t<cnt;t+=16) {
        float m=0;
        #pragma unroll
        for (int j=0;j<256;j+=32) m=fmaxf(m,fabsf(act[cell(t,lane+j)]));
        #pragma unroll
        for (int o=16;o;o>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,o));
        const float d=m/127.f, inv=d>0.f?1.f/d:0.f;
        if (!lane) p.hd[(first+t)*stripes+s]=d;
        int8_t* h=p.hq+size_t(first+t)*inter+s*256+lane;
        #pragma unroll
        for (int j=0;j<256;j+=32)
            h[j]=int8_t(max(-127,min(127,__float2int_rn(act[cell(t,lane+j)]*inv))));
    }
}

template<int NT, int RW, int Depth, bool Exact, int MinBlocks>
__global__ void __launch_bounds__(32*RW,MinBlocks) down_s(const __grid_constant__ Args p) {
    __shared__ Tables lut;
    __shared__ Stage<NT> ring[Depth];
    const uint32_t item=__ldg(p.down+blockIdx.y);
    const Job& job=p.jobs[item&255];
    const int rel=int(item>>12)*8*NT, first=job.begin+rel, cnt=min(8*NT,job.count-rel);
    int lim=0;
    while (lim<stripes && int(job.active[lim])>rel) ++lim;
    stage(lut);
    const int lane=threadIdx.x&31, g=lane>>2, q=lane&3;
    const int row=16*(blockIdx.x*RW+(threadIdx.x>>5))+g;
    auto live=[&](int k) { return min(cnt,int(job.active[k])-rel); };
    auto src=[&](int k) { return [&p,first,k](int t) { return p.hq+size_t(first+t)*inter+k*256; }; };
    int ahead=0;
    #pragma unroll
    for (int d=0;d<Depth-1;++d) {
        if (ahead<lim) fill(ring[d],live(ahead),src(ahead));
        commit();
        ahead=advance(ahead,lim);
    }
    const uint8_t* base=p.arena+(K31_PW_MUT(p,5)?p.jobs[0].offset:job.offset)+2*matrix;
    float total[NT][4]={}, part[NT][4]={};
    int slot=0;
    #pragma unroll 1
    for (int k=0;k<lim;) {
        wait<Depth-2>();
        __syncthreads();
        const int prev=slot?slot-1:Depth-1;
        if (ahead<lim) fill(ring[prev],live(ahead),src(ahead));
        commit();
        ahead=advance(ahead,lim);
        const int m=live(k), use=K31_PW_MUT(p,6)?cnt:m;
        if (row<dim) {
            float dx[NT][2];
            #pragma unroll
            for (int n=0;n<NT;++n) {
                const int c=8*n+2*q;
                dx[n][0]=c<use?__ldg(p.hd+(first+c)*stripes+k):0.f;
                dx[n][1]=c+1<use?__ldg(p.hd+(first+c+1)*stripes+k):0.f;
            }
            staged_dot<NT>(lut,base+size_t(k)*stripe,row,1,ring[slot],(use+7)>>3,dx,part,K31_PW_MUT(p,3));
        }
        const int next=advance(k,lim);
        if (next!=k+4) flush(total,part);
        k=next;
        slot=slot+1==Depth?0:slot+1;
    }
    if (row>=dim || K31_PW_MUT(p,1) || (K31_PW_MUT(p,2) && row+8>=dim-8)) return;
    #pragma unroll
    for (int n=0;n<NT;++n) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int t=8*n+2*q+(i&1);
            if (t>=cnt) continue;
            const size_t at=size_t(__ldg(p.token+first+t))*dim+row+8*(i>>1);
            if constexpr (Exact) k31_exact_sum::add_term(p.fixed,at,total[n][i]);
            else atomicAdd(p.out+at,total[n][i]);
        }
    }
}
// ---- All-async variants -------------------------------------------------
// Weights stream through the ring as well, as [warp][proj][pair][half][g]
// 16-byte chunks, so eight distinct chunks per warp read cover all 32 banks.
// Needs up to ~90 KiB of dynamic shared memory: call allow() once per device.
template<int P> struct Weights { uint4 v[16][P][4][2][8]; };
template<int NT, int P, int Depth> struct Arena {
    Tables lut;
    union {
        struct { Weights<P> w[Depth]; Stage<NT> x[Depth]; } ring;
        float act[8*NT*256];
    };
    float xd[8*NT][16];
    int toks[8*NT];
};
// Every lane copies 16-byte chunks of its own warp's 16 rows.
template<int P>
__device__ __forceinline__ void fill_weights(Weights<P>& st, const uint8_t* mat, int row0, int step) {
    const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    #pragma unroll
    for (int m=0;m<P;++m) {
        #pragma unroll
        for (int half=0;half<2;++half) {
            const int g=lane>>2, pair=lane&3;
            copy16(&st.v[warp][m][pair][half][g],mat+m*matrix+64*size_t(row0+(8*half+g)*step)+16*pair);
        }
    }
}
template<int NT, int P>
__device__ __forceinline__ void async_dot(const Tables& lut, const Weights<P>& ws, int m, const __half* d, int step,
        const Stage<NT>& st, int nt, const float (&dx)[NT][2], float (&part)[NT][4], bool skip_scale) {
    int sum[NT][4]={};
    const int g=(threadIdx.x&31)>>2;
    const int* xp=reinterpret_cast<const int*>(&st)+(threadIdx.x&31);
    const auto& w=ws.v[threadIdx.x>>5][m];
    const float a=__half2float(__ldg(d))*0.125f, b=__half2float(__ldg(d+8*step))*0.125f;
    #pragma unroll 1
    for (int pair=0;pair<4;++pair) {
        const uint4 lo=w[pair][0][g], hi=w[pair][1][g];
        #pragma unroll
        for (int i=0;i<2;++i) {
            Frag f=i?fragment(lut,lo.z,lo.w,hi.z,hi.w):fragment(lut,lo.x,lo.y,hi.x,hi.y);
            if (skip_scale && i && pair==3) f.la=1;
            #pragma unroll
            for (int n=0;n<NT;++n) {
                if (n>=nt) break;
                const int* z=xp+n*512+(4*pair+2*i)*32;
                mma(f,z[0],z[32],sum[n]);
            }
        }
    }
    #pragma unroll
    for (int n=0;n<NT;++n) {
        part[n][0]=__fmaf_rn(a*dx[n][0],float(sum[n][0]),part[n][0]);
        part[n][1]=__fmaf_rn(a*dx[n][1],float(sum[n][1]),part[n][1]);
        part[n][2]=__fmaf_rn(b*dx[n][0],float(sum[n][2]),part[n][2]);
        part[n][3]=__fmaf_rn(b*dx[n][1],float(sum[n][3]),part[n][3]);
    }
}
extern __shared__ __align__(16) uint8_t dynamic_arena[];

template<int NT, int Depth>
__global__ void __launch_bounds__(512,1) gate_up_w(const __grid_constant__ Args p) {
#if __CUDA_ARCH__ >= 1200
    auto& sm=*reinterpret_cast<Arena<NT,2,Depth>*>(dynamic_arena);
    const uint32_t item=__ldg(p.gu+blockIdx.x);
    const int s=(item>>8)&15, chunk=item>>12;
    const Job& job=p.jobs[item&255];
    const int first=job.begin+chunk*8*NT, cnt=min(8*NT,int(job.active[s])-chunk*8*NT), nt=(cnt+7)>>3;
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31, g=lane>>2, q=lane&3;
    if (tid<cnt) sm.toks[tid]=K31_PW_MUT(p,4)?first+tid:__ldg(p.token+first+tid);
    stage(sm.lut);
    const uint8_t* base=p.arena+(K31_PW_MUT(p,5)?p.jobs[0].offset:job.offset)+size_t(s)*stripe;
    auto pull=[&](int slot, int k) {
        if (k<blocks) {
            fill(sm.ring.x[slot],cnt,[&](int t) { return p.xq+size_t(sm.toks[t])*dim+k*256; });
            fill_weights<2>(sm.ring.w[slot],base,16*warp*blocks+k,blocks);
        }
        commit();
    };
    int ahead=0;
    #pragma unroll
    for (int d=0;d<Depth-1;++d) { pull(d,ahead); ahead=advance(ahead,blocks); }
    for (int i=tid;i<cnt*16;i+=512)
        sm.xd[i>>4][i&15]=(i&15)<blocks?__ldg(p.xd+sm.toks[i>>4]*blocks+(i&15)):0.f;
    const int row=16*warp+g;
    float gt[NT][4]={}, ut[NT][4]={}, gp[NT][4]={}, up[NT][4]={};
    int slot=0;
    #pragma unroll 1
    for (int k=0;k<blocks;) {
        wait<Depth-2>();
        __syncthreads();
        pull(slot?slot-1:Depth-1,ahead);
        ahead=advance(ahead,blocks);
        float dx[NT][2];
        #pragma unroll
        for (int n=0;n<NT;++n) {
            dx[n][0]=8*n+2*q<cnt?sm.xd[8*n+2*q][k]:0.f;
            dx[n][1]=8*n+2*q+1<cnt?sm.xd[8*n+2*q+1][k]:0.f;
        }
        const __half* d=reinterpret_cast<const __half*>(base+payload)+row*blocks+k;
        async_dot<NT,2>(sm.lut,sm.ring.w[slot],0,d,blocks,sm.ring.x[slot],nt,dx,gp,K31_PW_MUT(p,3));
        async_dot<NT,2>(sm.lut,sm.ring.w[slot],1,d+matrix/2,blocks,sm.ring.x[slot],nt,dx,up,K31_PW_MUT(p,3));
        const int next=advance(k,blocks);
        if (next!=k+4) { flush(gt,gp); flush(ut,up); }
        k=next;
        slot=slot+1==Depth?0:slot+1;
    }
    __syncthreads();   // the ring is dead; act reuses its bytes
    #pragma unroll
    for (int n=0;n<NT;++n) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int t=8*n+2*q+(i&1);
            if (t>=cnt) continue;
            const float gv=gt[n][i], wt=__ldg(p.weight+first+t);
            float u=ut[n][i];
            float a=p.beta*tanhf(gv/p.beta)*(1.f/(1.f+__expf(-gv)));
            if (p.linear>0.f) u=p.linear*tanhf(u/p.linear);
            sm.act[cell(t,row+8*(i>>1))]=wt!=0.f?wt*a*u:0.f;
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int t=warp;t<cnt;t+=16) {
        float m=0;
        #pragma unroll
        for (int j=0;j<256;j+=32) m=fmaxf(m,fabsf(sm.act[cell(t,lane+j)]));
        #pragma unroll
        for (int o=16;o;o>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,o));
        const float d=m/127.f, inv=d>0.f?1.f/d:0.f;
        if (!lane) p.hd[(first+t)*stripes+s]=d;
        int8_t* h=p.hq+size_t(first+t)*inter+s*256+lane;
        #pragma unroll
        for (int j=0;j<256;j+=32)
            h[j]=int8_t(max(-127,min(127,__float2int_rn(sm.act[cell(t,lane+j)]*inv))));
    }
#endif
}

template<int NT, int Depth, bool Exact>
__global__ void __launch_bounds__(512,1) down_w(const __grid_constant__ Args p) {
#if __CUDA_ARCH__ >= 1200
    auto& sm=*reinterpret_cast<Arena<NT,1,Depth>*>(dynamic_arena);
    const uint32_t item=__ldg(p.down+blockIdx.y);
    const Job& job=p.jobs[item&255];
    const int rel=int(item>>12)*8*NT, first=job.begin+rel, cnt=min(8*NT,job.count-rel);
    int lim=0;
    while (lim<stripes && int(job.active[lim])>rel) ++lim;
    stage(sm.lut);
    const int warp=threadIdx.x>>5, lane=threadIdx.x&31, g=lane>>2, q=lane&3;
    const int row0=16*(blockIdx.x*16+warp), row=row0+g;   // dim is a multiple of 256
    const uint8_t* base=p.arena+(K31_PW_MUT(p,5)?p.jobs[0].offset:job.offset)+2*matrix;
    auto live=[&](int k) { return min(cnt,int(job.active[k])-rel); };
    auto pull=[&](int slot, int k) {
        if (k<lim) {
            fill(sm.ring.x[slot],live(k),[&](int t) { return p.hq+size_t(first+t)*inter+k*256; });
            fill_weights<1>(sm.ring.w[slot],base+size_t(k)*stripe,row0,1);
        }
        commit();
    };
    int ahead=0;
    #pragma unroll
    for (int d=0;d<Depth-1;++d) { pull(d,ahead); ahead=advance(ahead,lim); }
    float total[NT][4]={}, part[NT][4]={};
    int slot=0;
    #pragma unroll 1
    for (int k=0;k<lim;) {
        wait<Depth-2>();
        __syncthreads();
        pull(slot?slot-1:Depth-1,ahead);
        ahead=advance(ahead,lim);
        const int m=live(k), use=K31_PW_MUT(p,6)?cnt:m;
        float dx[NT][2];
        #pragma unroll
        for (int n=0;n<NT;++n) {
            const int c=8*n+2*q;
            dx[n][0]=c<use?__ldg(p.hd+(first+c)*stripes+k):0.f;
            dx[n][1]=c+1<use?__ldg(p.hd+(first+c+1)*stripes+k):0.f;
        }
        const __half* d=reinterpret_cast<const __half*>(base+size_t(k)*stripe+payload)+row;
        async_dot<NT,1>(sm.lut,sm.ring.w[slot],0,d,1,sm.ring.x[slot],(use+7)>>3,dx,part,K31_PW_MUT(p,3));
        const int next=advance(k,lim);
        if (next!=k+4) flush(total,part);
        k=next;
        slot=slot+1==Depth?0:slot+1;
    }
    if (K31_PW_MUT(p,1) || (K31_PW_MUT(p,2) && row+8>=dim-8)) return;
    #pragma unroll
    for (int n=0;n<NT;++n) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int t=8*n+2*q+(i&1);
            if (t>=cnt) continue;
            const size_t at=size_t(__ldg(p.token+first+t))*dim+row+8*(i>>1);
            if constexpr (Exact) k31_exact_sum::add_term(p.fixed,at,total[n][i]);
            else atomicAdd(p.out+at,total[n][i]);
        }
    }
#endif
}
template<int NT, int DG, int DD> inline cudaError_t allow() {
    auto set=[](auto* f, size_t n) { return cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,int(n)); };
    if (auto e=set(gate_up_w<NT,DG>,sizeof(Arena<NT,2,DG>))) return e;
    if (auto e=set(down_w<NT,DD,false>,sizeof(Arena<NT,1,DD>))) return e;
    return set(down_w<NT,DD,true>,sizeof(Arena<NT,1,DD>));
}
} // namespace detail

// Once per device, before the first launch. SM120 uses the all-async kernels.
inline cudaError_t setup(int major, int minor) {
    if (major==8 && minor==6) return cudaSuccess;
    if (major!=12 || minor!=0) return cudaErrorInvalidDevice;
    return detail::allow<group/8,2,2>();
}
// `gate_up` and `down` launches for one packed wave whose copy is ordered
// before them on `stream`. `between` lets a caller time the two halves.
template<class Between>
inline cudaError_t launch(Args p, const Wave& host, const Wave* dev, bool sm120, cudaStream_t stream, Between between) {
    if (host.n_jobs<1 || !p.arena || !p.xq || !p.xd || !p.hq || !p.hd || !(p.fixed || p.out)) return cudaErrorInvalidValue;
    p.jobs=dev->jobs; p.gu=dev->gu; p.down=dev->down; p.token=dev->token; p.weight=dev->weight;
    constexpr int NT=group/8;
    using namespace detail;
    if (sm120) gate_up_w<NT,2><<<host.n_gu,512,sizeof(Arena<NT,2,2>),stream>>>(p);
    else gate_up_s<NT,3><<<host.n_gu,512,0,stream>>>(p);
    cudaError_t status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
    between();
    const dim3 grid(dim/256,host.n_down);
    if (sm120) {
        if (p.fixed) down_w<NT,2,true><<<grid,512,sizeof(Arena<NT,1,2>),stream>>>(p);
        else down_w<NT,2,false><<<grid,512,sizeof(Arena<NT,1,2>),stream>>>(p);
    } else {
        if (p.fixed) down_s<NT,16,3,true,1><<<grid,512,0,stream>>>(p);
        else down_s<NT,16,3,false,1><<<grid,512,0,stream>>>(p);
    }
    return cudaGetLastError();
}
#endif
} // namespace k31_prefill_wide
