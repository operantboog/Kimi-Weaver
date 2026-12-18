#!/usr/bin/env python3
"""Tests for decode_roofline.py. Run: python3 scripts/test_decode_roofline.py"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import decode_roofline as rf


class RooflineTest(unittest.TestCase):
    def test_receipt_rates_reproduce(self):
        # the readout's own headline numbers
        self.assertAlmostEqual(rf.tok_per_s(3.07, 498.59), 6.16, places=2)
        self.assertAlmostEqual(rf.tok_per_s(3.44, 634.29), 5.42, places=2)
        self.assertAlmostEqual(rf.tok_per_s(2.06, 183.7), 11.21, places=2)

    def test_two_point_fit_recovers_line(self):
        floor, slope = rf.two_point_fit((200 + 14 * 20, 200 + 14 * 30), (20, 30))
        self.assertAlmostEqual(floor, 200)
        self.assertAlmostEqual(slope, 14)
        with self.assertRaises(ValueError):
            rf.two_point_fit((1, 2), (5, 5))

    def test_chimera_floor_caps_speed_below_25(self):
        zero_cold = rf.kimi_chimera_scenarios()[-1]
        self.assertEqual(zero_cold.cold_gb, 0.0)
        self.assertGreater(zero_cold.floor_ms, 190)
        self.assertLess(zero_cold.tok_s, 17)

    def test_bd2_fraction(self):
        self.assertAlmostEqual(sum(rf.BD2_EARLY) / 16, 5.125)
        self.assertAlmostEqual(sum(rf.BD2_DEEP) / 16, 7.0)
        self.assertAlmostEqual(rf.BD2_FRACTION, 0.4593, places=3)

    def test_expected_commits(self):
        self.assertAlmostEqual(rf.expected_commits([]), 1.0)
        self.assertAlmostEqual(rf.expected_commits(rf.survival_from_steps([0.5, 0.5])), 1.75)
        with self.assertRaises(ValueError):
            rf.survival_from_steps([1.2])

    def test_implied_acceptance_is_above_the_ratio(self):
        e = rf.ERGO_EXACT
        p = rf.implied_step_acceptance(e["accepted"], e["drafted"], e["steps"])
        self.assertGreater(p, e["accepted"] / e["drafted"])
        self.assertAlmostEqual(p, 0.70, places=2)
        # the function inverts its own forward model
        self.assertAlmostEqual(rf.implied_step_acceptance(75, 200, 100), 0.5, places=3)

    def test_best_depth_matches_brute_force(self):
        import random

        rng = random.Random(5)
        for _ in range(500):
            survival = rf.survival_from_steps([rng.uniform(0.05, 1.0) for _ in range(7)])
            rho = rng.uniform(2, 40)

            def rate(k):
                return rf.expected_commits(survival[:k]) / (rho + k)

            best = max(range(8), key=rate)
            self.assertAlmostEqual(rate(rf.best_draft_depth(survival, rho)), rate(best), places=9)

    def test_need(self):
        self.assertAlmostEqual(rf.step_ms_needed(25, 3.27), 130.8, places=1)


if __name__ == "__main__":
    unittest.main()
