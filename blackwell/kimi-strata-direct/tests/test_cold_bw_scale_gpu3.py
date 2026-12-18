"""Apply the optional GPU3 patch in scratch and exercise the actual host planner."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches/kimi-cold-bw-scale-gpu3.patch"

PROBE = r"""
#include <cassert>
#include <initializer_list>
using namespace k31_cold_balance_wire;
int main() {
    Knobs k;
    const char* why = nullptr;
    assert(parse_knobs("1", "0", false, &k, &why));
    assert(parse_gpu3_scale(nullptr, &k) && k.gpu3_scale == 1.0);
    assert(parse_gpu3_scale("", &k) && k.gpu3_scale == 1.0);
    for (auto bad : {"0", "-1", ".249", "1.501", "nan", "inf", "1e999", "1x", "1,2", " 1"})
        assert(!parse_gpu3_scale(bad, &k) && k.gpu3_scale == 1.0);
    for (auto raw : {".25", "1.50", "1.0", "0.94"}) assert(parse_gpu3_scale(raw, &k));

    Layer l;
    l.link_Bps[0] = 26320000000ULL;
    l.link_Bps[1] = l.link_Bps[2] = 26330000000ULL;
    l.link_Bps[3] = 27960000000ULL;
    Item x;
    Result r;
    assert(plan(k, 1, &x, 1, l, &r) && r.site[0] == 3);
    l.scale_gpu3(k.gpu3_scale);
    assert(l.link_Bps[3] == 26282400000ULL && l.link_Bps[0] == 26320000000ULL);
    assert(l.link_Bps[1] == 26330000000ULL && l.link_Bps[2] == 26330000000ULL);
    assert(plan(k, 1, &x, 1, l, &r) && r.site[0] == 1);
    x.prefix_rank = 3;
    x.stripes = 6;
    assert(plan(k, 1, &x, 1, l, &r) && r.site[0] == 3 && r.use_prefix[0]);
    l.link_Bps[3] = 1;
    l.scale_gpu3(.25);
    assert(l.link_Bps[3] == 1);
    l.link_Bps[3] = cb::kMaxBps;
    l.scale_gpu3(1.5);
    assert(l.link_Bps[3] == cb::kMaxBps);
}
"""


class ColdBandwidth(unittest.TestCase):
    def test_staged_planner(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            src = shutil.copy(ROOT / "csrc/k31_strata_backend.cu", tmp)
            subprocess.run(["git", "apply", PATCH], cwd=tmp, check=True)
            text = Path(src).read_text()
            wire = text.split("// ---- k31_cold_balance_wire: begin ----")[1].split(
                "// ---- k31_cold_balance_wire: end ----")[0]
            unit = tmp / "probe.cpp"
            unit.write_text('#include "k31_cold_dispatch_balancer.hpp"\n' + wire + PROBE)
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Werror",
                            "-I", ROOT / "csrc", unit, "-o", tmp / "probe"], check=True)
            subprocess.run([tmp / "probe"], check=True)


if __name__ == "__main__":
    unittest.main()
