"""Wide grouped prefill: patch stacking, default-off wiring and the host packer. No CUDA."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STACK = ("kimi-cold-bw-scale-gpu3", "kimi-enq-fusion", "kimi-prefill-overlap", "kimi-prefill-chunked-ar",
         "kimi-prefill-wide")

FIXTURE = r"""
#include "k31_prefill_wide.cuh"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>
namespace pw=k31_prefill_wide;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 1; } } while (0)
int main() {
    auto w=std::make_unique<pw::Wave>();
    auto offset=[](int s) { return uint64_t(s)*1000; };
    std::mt19937 rng(7);
    for (int trial=0;trial<400;++trial) {
        std::vector<int> slots,widths,tmap; std::vector<float> wt;
        const int limit=trial%5 ? 1+rng()%256 : 256;
        for (int slot=0;int(slots.size())<limit;++slot) {
            int width=12;
            for (int n=1+rng()%(trial%3?6:60);n-- && int(slots.size())<limit;) {
                width=std::max(1,width-int(rng()%3));
                slots.push_back(slot); widths.push_back(width);
                const int c=1+rng()%8;
                for (int k=0;k<8;++k) { tmap.push_back(k<c?int(rng()%4096):-1); wt.push_back(k<c?float(rng()%97):0); }
            }
        }
        const int nt=slots.size();
        CHECK(pw::pack(slots.data(),widths.data(),tmap.data(),wt.data(),nt,offset,*w));
        // Every (token, stripe) of the tiles is covered exactly once, in order.
        std::vector<int> seen(size_t(w->n_tokens)*12), down(w->n_tokens);
        for (int i=0;i<w->n_gu;++i) {
            const auto& j=w->jobs[w->gu[i]&255]; const int s=(w->gu[i]>>8)&15, c=w->gu[i]>>12;
            CHECK(c*32<j.active[s]);
            for (int t=c*32;t<std::min<int>(j.active[s],c*32+32);++t) ++seen[(j.begin+t)*12+s];
        }
        for (int i=0;i<w->n_down;++i) {
            const auto& j=w->jobs[w->down[i]&255]; const int c=w->down[i]>>12;
            for (int t=c*32;t<std::min(j.count,c*32+32);++t) ++down[j.begin+t];
        }
        int at=0, job=-1, slot=-1;
        for (int i=0;i<nt;++i) {
            if (slots[i]!=slot) { slot=slots[i]; ++job; CHECK(w->jobs[job].offset==offset(slot) && w->jobs[job].begin==at); }
            for (int k=0;k<8 && tmap[i*8+k]>=0;++k,++at) {
                CHECK(w->token[at]==tmap[i*8+k] && w->weight[at]==wt[i*8+k] && down[at]==1);
                for (int s=0;s<12;++s) CHECK(seen[at*12+s]==(s<widths[i]));
            }
        }
        CHECK(at==w->n_tokens && job+1==w->n_jobs);
    }
    int slots[2]={0,0}, widths[2]={4,6}, tmap[16]={}; float wt[16]={};
    CHECK(!pw::pack(slots,widths,tmap,wt,2,offset,*w));             // ascending width
    widths[1]=4; tmap[3]=-1;
    CHECK(!pw::pack(slots,widths,tmap,wt,2,offset,*w));             // hole in a tile
    CHECK(!pw::pack(slots,widths,tmap,wt,0,offset,*w) && !pw::pack(slots,widths,tmap,wt,257,offset,*w));
    std::puts("PASS");
}
"""


class PrefillWide(unittest.TestCase):
    def test_stacks_and_stays_off_by_default(self):
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(ROOT / "csrc/k31_strata_backend.cu", d)
            for name in STACK:
                if name == STACK[-1]:
                    before = Path(d, "k31_strata_backend.cu").read_text()
                subprocess.run(["git", "apply", str(ROOT / f"patches/{name}.patch")], cwd=d, check=True)
            src = Path(d, "k31_strata_backend.cu").read_text()
            self.assertIn("bool prefill_wide_ = false;", src)
            self.assertEqual(src.count("const bool wide = prefill_wide_ && lstate.matryoshka_12s && !use_mxfp4_down;"), 2)
            self.assertEqual(src.count("if (wide) {"), 2)
            self.assertEqual(src.count("} else if (lstate.matryoshka_12s) {"),
                             before.count("} else if (lstate.matryoshka_12s) {") + 2)
            # Packed metadata is copied before the event that frees its host bank.
            for event in ("cudaEventRecord(ctx.ev_hot_meta[bank]", "cudaEventRecord(ctx.ev_pref_dma[bank]"):
                i = src.index(event)
                self.assertIn("if (wide) stage_wide(", src[i - 500:i])
            subprocess.run(["git", "apply", "-R", str(ROOT / f"patches/{STACK[-1]}.patch")], cwd=d, check=True)
            self.assertEqual(Path(d, "k31_strata_backend.cu").read_text(), before)

    def test_packer(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "t.cpp").write_text("#include <algorithm>\n" + FIXTURE)
            subprocess.run(["c++", "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined",
                            "-fno-sanitize-recover=all", "-I", str(ROOT / "csrc"), f"{d}/t.cpp", "-o", f"{d}/t"], check=True)
            subprocess.run([f"{d}/t"], check=True)


if __name__ == "__main__":
    unittest.main()
