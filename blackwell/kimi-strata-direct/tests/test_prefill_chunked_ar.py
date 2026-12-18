"""Apply the staged patch and run its slice planner without CUDA."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches/kimi-prefill-chunked-ar.patch"

PROBE = r"""
template<class Cell>
void check(int tokens, int limit, int owner) {
    using S = k31_prefill_ar::Slice<Cell>;
    size_t cursor = 0;
    for (int b0 = 0; b0 < tokens; b0 += limit) {
        const int B = std::min(limit, tokens - b0);
        int slice = 0;
        for (int first = 0; first < B; first += S::rows, ++slice) {
            const S s(b0, B, first);
            assert(s.src == size_t(first) * K31_DIM && s.dst == cursor);
            assert(s.count > 0 && s.count % K31_DIM == 0 && size_t(s.count) <= S::stride);
            assert(s.src + s.count <= size_t(B) * K31_DIM);
            cursor += s.count;
            assert(cursor <= size_t(tokens) * K31_DIM && s.bank == slice % 2);
            size_t slot = 3 * s.bank;
            for (int g = 0; g < 4; ++g) {
                if (g == owner) continue;
                const size_t begin = s.scratch(g, owner);
                assert(begin == slot * S::stride);
                assert((begin + s.count) * sizeof(Cell) <=
                       size_t(K31_MAX_BATCH_EXP) * 8 * K31_INTER * sizeof(float));
                ++slot;
            }
        }
        assert(cursor == size_t(b0 + B) * K31_DIM);
    }
}

int main() {
    using namespace k31_prefill_ar;
    assert(enabled("1") && !enabled(nullptr));
    for (auto v : {"", "0", "01", "1x", " 1", "2"}) assert(!enabled(v));
    static_assert(Slice<float>::rows == 256 && Slice<long long>::rows == 128);
    for (int n : {1, 255, 256, 257, 375, 985, 2048, 4096})
        for (int limit : {512, 2048, 4096})
            for (int owner = 0; owner < 4; ++owner) {
                check<float>(n, limit, owner);
                check<long long>(n, limit, owner);
            }
}
"""


class ChunkedAR(unittest.TestCase):
    def test_slices(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            src = Path(shutil.copy(ROOT / "csrc/k31_strata_backend.cu", tmp))
            subprocess.run(["git", "apply", "--whitespace=error", PATCH], cwd=tmp, check=True)
            text = src.read_text()
            constants = re.findall(
                r"static constexpr int\s+K31_(?:DIM|INTER|MAX_BATCH_EXP)\s*=\s*\d+;", text)
            self.assertEqual(len(constants), 3)
            start = text.index("namespace k31_prefill_ar {")
            stop = text.index("template<class Cell>\n__global__", start)
            unit = tmp / "probe.cpp"
            unit.write_text("#include <algorithm>\n#include <cassert>\n#include <stddef.h>\n"
                            + "\n".join(constants) + "\n" + text[start:stop] + "}\n" + PROBE)
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Werror",
                            unit, "-o", tmp / "probe"], check=True)
            subprocess.run([tmp / "probe"], check=True)


if __name__ == "__main__":
    unittest.main()
