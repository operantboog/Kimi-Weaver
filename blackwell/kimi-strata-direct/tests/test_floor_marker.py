"""The engine states its memory limits in one log line, and run.py can read that line.

run.py cannot be imported here (it loads a module that only exists on the reference machine),
so the test takes the pattern out of its source text.
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = (ROOT / "csrc/k31_strata_backend.cu").read_text()
RUN = (ROOT / "scripts/run.py").read_text()


def engine_format():
    start = BACKEND.index('"[K31-Strata DIRECT FLOORS]')
    end = BACKEND.index("\\n\"", start)
    pieces = re.findall(r'"((?:[^"\\]|\\.)*)"', BACKEND[start:end + 3])
    return "".join(pieces).replace("\\n", "")


def reader_pattern():
    match = re.search(r"^FLOORS = re\.compile\((.*?)\)\n", RUN, re.S | re.M)
    return re.compile("".join(re.findall(r'r"((?:[^"\\]|\\.)*)"', match.group(1))))


class FloorMarker(unittest.TestCase):
    def test_reader_matches_the_engine_line(self):
        values = iter(("20401094656", "458487758848", "536870912", "536870912"))
        line = re.sub(r"%zu", lambda _: next(values), engine_format()).replace("%d", "1")
        self.assertNotIn("%", line)
        match = reader_pattern().search("noise\n" + line + "\nmore")
        self.assertIsNotNone(match)
        self.assertEqual(tuple(map(int, match.groups())), (20401094656, 458487758848, 1, 536870912, 536870912))

    def test_line_names_every_limit(self):
        text = engine_format()
        for field in ("host_available_floor_bytes", "payload_cap_bytes", "headless",
                      "card_free_floor_bytes_rank0", "card_free_floor_bytes_other"):
            self.assertEqual(text.count(field + "="), 1, field)

    def test_marker_and_check_share_one_headless_reading(self):
        self.assertEqual(BACKEND.count('std::getenv("K31_GPU_HEADLESS")'), 1)
        self.assertGreaterEqual(BACKEND.count("direct_headless()"), 3)

    def test_receipt_field(self):
        self.assertIn('receipt["engine_floors"]', RUN)


if __name__ == "__main__":
    unittest.main()
