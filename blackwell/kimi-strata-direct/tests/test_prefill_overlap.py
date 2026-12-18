"""Run the staged grouped scheduler against delayed host events, without CUDA."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches/kimi-prefill-overlap.patch"
BACKEND = "k31_strata_backend.cu"


def between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def host_source(src):
    # Keep the actual scheduling, tile packing, slot ownership and event checks.
    # Replace kernel launches and payload transfers with metadata consumers.
    loop = between(src, "size_t hot_cur[8]", "// Enqueue ALL 4 GPUs")
    hot = between(loop, "if (lstate.matryoshka_12s) {\n                        strata_fused",
                  "                }\n                for (int g = 0; g < n_gpus_; ++g)\n")
    loop = loop.replace(hot, "consume(g, hp, 0, nt, hot_tile_exp, true);\n")
    loop = loop.replace(between(loop, "if (!cjobs.empty())", "const int nt = wave[g].n_tiles;"),
                        "for (int g = 0; g < n_gpus_; ++g) {\n")
    loop = loop.replace(between(loop, "uint8_t* raw_dst", "K31_CUDA_CHECK(cudaEventRecord(ctx.ev_pref_dma"),
                        """
                        assert(ctx.waited[bank]);
                        if (read_bank >= 0) assert(ctx.waited[read_bank]);
                        assert(++uploads[up.exp_id] == 1);
                        ctx.resident[up.stg] = up.exp_id;
                    }
                    ctx.waited[0] = ctx.waited[1] = false;
                    consume(g, hp, tile_base, nt, wave[g].tile_exp, false);
                    """)
    loop = loop.replace(between(loop, "// Dedicated ctx.d_gate_cold",
                                "K31_CUDA_CHECK(cudaEventRecord(ctx.ev_pref_cmp"), "")
    return (PROBE.replace("/*metadata*/", between(src, "struct alignas(64) PrefillWavePinned", "};") + "};")
            .replace("/*switch*/", between(src, 'if (const char* value = std::getenv("K31_STRATA_PREFILL_OVERLAP")',
                                           "std::memset(cache_gpu_"))
            .replace("/*scheduler*/", loop).replace("std::abort();", "return 11;"))


PROBE = r"""
#include "k31_prefill_3tier_csr.cuh"
#include <cstdio>
#include <cstring>
#include <vector>
constexpr int K31_MAX_BATCH_EXP=256, K31_STAGING_SLOTS=32, K31_EXP_BYTES=1;
constexpr int n_gpus_=2, E=616, K=16;
/*metadata*/
struct Event { int delay=0; };
struct Rank {
    PrefillWavePinned h_pref_pinned[2], cold, *h_pref_cold_pinned=&cold;
    uint8_t h_raw_pinned[32];
    int dev_id, hot_stream=1, dma_stream=2, cold_stream=3;
    Event ev_hot_meta[2], ev_hot_done, ev_pref_dma[2], ev_pref_cmp[2], ev_meta_ready;
    int resident[32]{};
    bool waited[2]{};
};
using cudaError_t=int;
constexpr int cudaErrorNotReady=1;
int cudaEventQuery(Event& e) { return e.delay ? (--e.delay, 1) : 0; }
int record(Event& event,int stream,int rank) {
    if (stream!=3) assert(event.delay==0); // Host banks cannot be reused early.
    event.delay=rank ? 1 : 6;
    return 0;
}
#define cudaEventRecord(e,stream) record(e,stream,g)
#define cudaStreamWaitEvent(stream,e,flags) wait_for(ctx,stream,e)
int wait_for(Rank& ctx,int stream,Event& e) {
    if (stream==2) ctx.waited[&e-ctx.ev_pref_cmp]=true;
    else assert(e.delay || &e==&ctx.ev_meta_ready);
    return 0;
}
#define K31_CUDA_CHECK(expr) assert((expr)==0)
#define cudaMemcpyAsync(...) 0
#define cudaSetDevice(dev) 0
#define cudaStreamSynchronize(stream) (++syncs,0)
#define _mm_pause() assert(++spins < 100000)
#define stage_expert_range(...) ((void)p_dst)
struct CopyJob {};
struct DmaGatherBatch {};

void run(int rows, int mode, bool prefill_overlap_) {
    static thread_local k31_prefill::FlatCsr csr;
    std::vector<int> gpu_hot_exps[2], gpu_cold_exps[2];
    Rank gpus_[2]{};
    struct { bool matryoshka_12s; } lstate{true};
    int cache_slot_[1][E], il=0, syncs=0, spins=0, uploads[E]{};
    for (int t=0;t<rows;++t) for (int k=0;k<K;++k) {
        int i=t*K+k;
        // Concentrated experts span both banks. The rest exercise slot limits.
        csr.routed_expert[i]=k<8 ? k : 8+((t*8+k-8)%608);
        csr.routed_width[i]=4*(1+(t+k)%3);
        csr.routed_weight[i]=float(i+1);
    }
    csr.build(E,rows,K,false);
    int tasks=0;
    for (int e=0;e<E;++e) tasks=csr.append_cpu_tasks(e,tasks);
    assert(tasks<=rows*K && csr.assignments==rows*K);
    const auto &csr_tok=csr.token;
    const auto &exp_cnt=csr.count;
    const auto &csr_w=csr.weight;
    const auto &exp_off=csr.offset;
    const auto &exp_req_stripes=csr.max_width;
    for (int e=0;e<E;++e) if (exp_cnt[e]) {
        cache_slot_[0][e]=e;
        bool hot=mode==1 || (mode==0 && (e%4)<2);
        if (hot) gpu_hot_exps[e%2].push_back(e);
        else gpu_cold_exps[e%2].push_back(e);
    }
    assert(gpu_hot_exps[0].size()==gpu_hot_exps[1].size());
    assert(gpu_cold_exps[0].size()==gpu_cold_exps[1].size());
    std::vector<int> seen(rows*K);
    int hot_count=0, hot_rank[2]{}, cold_count[2]{}, first_cold=-1;
    bool independent=false;
    auto consume=[&](int g, PrefillWavePinned* hp,int base,int nt,int* experts,bool hot) {
        if (hot) {
            assert(hp==gpus_[g].h_pref_pinned+(prefill_overlap_ ? hot_rank[g]%2 : 0));
            ++hot_rank[g];
            ++hot_count;
        } else {
            assert(base==(cold_count[g]%2)*128);
            if (first_cold<0) first_cold=hot_count;
            ++cold_count[g];
            independent |= cold_count[1]>cold_count[0];
        }
        for (int j=0;j<nt;++j) {
            int tile=base+j, slot=hp->slots[tile];
            assert((hot ? slot : gpus_[g].resident[slot])==experts[j]);
            for (int k=0;k<8;++k) {
                int a=tile*8+k, t=hp->tmap[a];
                if (t<0) continue;
                int i=int(hp->w[a])-1;
                assert(i>=0 && i<rows*K && i/K==t && ++seen[i]==1);
                assert(csr.routed_expert[i]==experts[j] && csr.routed_width[i]==hp->stripes[tile]);
            }
        }
    };
    /*scheduler*/
    for (int g=0;g<n_gpus_;++g)
        assert(bool(gpus_[g].ev_hot_done.delay)==!gpu_hot_exps[g].empty());
    for (int n:seen) assert(n==1);
    for (auto& list:gpu_cold_exps) for (int e:list) assert(uploads[e]==1);
    if (prefill_overlap_) assert(!syncs);
    if (rows>=4096 && mode==0) {
        assert(prefill_overlap_ ? first_cold<hot_count : first_cold==hot_count);
        assert(independent==prefill_overlap_);
        if (!prefill_overlap_) assert(syncs>0);
    }
}

int main(int argc,char**) {
    bool prefill_dma_ce_=argc>1, prefill_overlap_=false;
    /*switch*/
    for (int rows:{9,2048,4096,8192})
        for (int mode:{0,1,2}) run(rows,mode,prefill_overlap_);
    return prefill_overlap_ ? 10 : 0;
}
"""


class PrefillOverlap(unittest.TestCase):
    def test_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / BACKEND
            shutil.copy(ROOT / "csrc" / BACKEND, src)
            original = src.read_bytes()
            subprocess.run(["git", "apply", "--check", PATCH], cwd=tmp, check=True)
            subprocess.run(["git", "apply", PATCH], cwd=tmp, check=True)
            code = src.read_text()
            self.assertIn("prefill_overlap_ ? 2 : 1", code)
            self.assertLess(code.index("ctx.d_hot_pref_stripes, hp->stripes"),
                            code.index("cudaEventRecord(ctx.ev_hot_meta"))
            self.assertIn("cudaStreamWaitEvent(ctx.cold_stream, ctx.ev_hot_done, 0)",
                          code[code.index("size_t hot_cur[8]"):])
            probe = Path(tmp) / "probe"
            subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", "-O2", "-I", ROOT / "csrc",
                            "-x", "c++", "-", "-o", probe], input=host_source(code),
                           text=True, check=True)
            cases = [(True, None, 0), (True, "0", 0), (False, "1", 0), (True, "1", 10),
                     (True, "", 11), (True, "01", 11)]
            for ce, switch, expected in cases:
                env = dict(os.environ)
                env.pop("K31_STRATA_PREFILL_OVERLAP", None)
                if switch is not None:
                    env["K31_STRATA_PREFILL_OVERLAP"] = switch
                result = subprocess.run([probe] + (["ce"] if ce else []), env=env, timeout=10, capture_output=True)
                self.assertEqual(result.returncode, expected, (ce, switch, result.stderr))
            subprocess.run(["git", "apply", "-R", PATCH], cwd=tmp, check=True)
            self.assertEqual(src.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
