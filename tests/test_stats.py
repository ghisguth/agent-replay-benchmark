"""Unit tests for bench/stats.py: Wilson intervals, exact McNemar, paired bootstrap, sign test, Wilcoxon."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its side effect (test isolation)

from bench import fmt
from bench import stats as S


def median_ratio(pairs):
    """Median of a / b over pairs with non-None values and b > 0, None if empty (a statistic for the bootstrap)."""
    ratios = [a / b for a, b in pairs if a is not None and b is not None and b > 0]
    return fmt.quantile(ratios, 0.5) if ratios else None


class WilsonTests(unittest.TestCase):
    def test_known_values(self):
        lo, hi = S.wilson(5, 10)
        self.assertAlmostEqual(lo, 23.66, places=1)
        self.assertAlmostEqual(hi, 76.34, places=1)

        lo, hi = S.wilson(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 16.11, places=1)

        lo, hi = S.wilson(58, 58)
        self.assertAlmostEqual(lo, 93.80, places=1)
        self.assertEqual(hi, 100.0)

    def test_edge_cases_return_none(self):
        for args in ((0, 0), (1, 0), (-1, 10), (11, 10), (None, 10), (5, None), (5, 10, 0)):
            self.assertIsNone(S.wilson(*args), args)


class McNemarTests(unittest.TestCase):
    def test_exact_hand_computed_values(self):
        self.assertAlmostEqual(S.mcnemar(0, 5), 0.0625, places=6)
        self.assertAlmostEqual(S.mcnemar(5, 0), 0.0625, places=6)
        self.assertAlmostEqual(S.mcnemar(1, 9), 22 / 1024, places=6)  # 0.021484375 -> 0.0215
        self.assertAlmostEqual(S.mcnemar(0, 6), 0.03125, places=6)

    def test_ties_and_invalid(self):
        self.assertEqual(S.mcnemar(0, 0), 1.0)
        self.assertEqual(S.mcnemar(5, 5), 1.0)
        self.assertIsNone(S.mcnemar(-1, 2))
        self.assertIsNone(S.mcnemar(2, None))

    def test_large_counts_no_overflow(self):
        p = S.mcnemar(500, 500)
        self.assertAlmostEqual(p, 1.0, places=6)
        self.assertLess(S.mcnemar(100, 200), 1e-6)


class PairedBootstrapTests(unittest.TestCase):
    def test_deterministic_for_fixed_seed(self):
        pairs = [(10.0 + i, 12.0 + i * 0.5) for i in range(30)]
        a = S.paired_bootstrap(pairs, median_ratio, n=500, seed=0)
        b = S.paired_bootstrap(pairs, median_ratio, n=500, seed=0)
        self.assertEqual(a, b)
        self.assertIsNotNone(a)
        self.assertLessEqual(a[0], a[1])

    def test_identical_pairs_contain_one(self):
        pairs = [(float(i + 1), float(i + 1)) for i in range(20)]
        lo, hi = S.paired_bootstrap(pairs, median_ratio, n=500, seed=0)
        self.assertLessEqual(lo, 1.0)
        self.assertGreaterEqual(hi, 1.0)
        self.assertEqual((lo, hi), (1.0, 1.0))

    def test_shifted_pairs_exclude_one(self):
        pairs = [(20.0 + 0.1 * i, 10.0 + 0.05 * i) for i in range(20)]
        lo, hi = S.paired_bootstrap(pairs, median_ratio, n=500, seed=0)
        self.assertGreater(lo, 1.0)

    def test_edge_cases_return_none(self):
        self.assertIsNone(S.paired_bootstrap([], median_ratio))
        self.assertIsNone(S.paired_bootstrap([(1.0, 1.0)], median_ratio, n=0))
        self.assertIsNone(S.paired_bootstrap([(1.0, 1.0)], lambda _xs: None))
        self.assertIsNone(median_ratio([]))
        self.assertIsNone(S.ratio_of_sums([(1.0, 0.0)]))
        self.assertIsNone(S.ratio_of_medians([]))
        self.assertIsNone(S.ratio_of_medians([(1.0, 0.0)]))
        self.assertIsNone(S.ratio_of_rates([]))
        self.assertIsNone(S.ratio_of_rates([((10.0, 0.0), (10.0, 1.0))]))

    def test_ratio_of_medians_and_rates_and_speed_comparison(self):
        self.assertAlmostEqual(S.ratio_of_medians([(10.0, 5.0), (20.0, 10.0), (30.0, 15.0)]), 2.0)
        self.assertAlmostEqual(S.ratio_of_medians([(10.0, 5.0), (20.0, 10.0), (None, 1.0)]), 15.0 / 7.5)
        self.assertAlmostEqual(S.ratio_of_rates([((100.0, 2.0), (50.0, 2.0)), ((200.0, 4.0), (100.0, 4.0))]), 2.0)
        comp = S.speed_comparison([(20.0, 10.0), (22.0, 10.0), (24.0, 10.0)], stat=S.ratio_of_medians, n=200)
        self.assertTrue(comp["significant"])
        self.assertNotIn("p", comp)
        self.assertAlmostEqual(comp["ratio"], 2.2)


class PairedTests(unittest.TestCase):
    def test_paired_values_excludes_missing_skip_and_mixed_estimates(self):
        this_res = [
            {"id": "R1", "eval_result": "PASS", "native_decode_tps": 20.0},
            {"id": "R2", "eval_result": "PASS", "tokens": 50, "ttft_ms": 100, "total_ms": 1100},  # estimate
            {"id": "R3", "eval_result": "PASS", "native_decode_tps": None},  # missing
            {"id": "R4", "eval_result": "SKIP", "native_decode_tps": 30.0},  # skipped
        ]
        base_res = [
            {"id": "R1", "eval_result": "PASS", "native_decode_tps": 10.0},
            {"id": "R2", "eval_result": "PASS", "native_decode_tps": 25.0},  # native vs R2 estimate
            {"id": "R3", "eval_result": "PASS", "native_decode_tps": 15.0},
            {"id": "R4", "eval_result": "PASS", "native_decode_tps": 15.0},
        ]
        from bench import results as R
        pairs, excluded = S.paired_values(this_res, base_res, R.request_decode_speed)
        self.assertEqual(pairs, [(20.0, 10.0)])
        self.assertEqual(excluded, 2)  # R2 (mixed) and R3 (missing); R4 is SKIP on this side

        # common_pairs yields only common non-SKIP ids; paired_values also handles 2-tuple rate pairs
        common_ids = [t["id"] for t, _ in S.common_pairs(this_res, base_res)]
        self.assertEqual(common_ids, ["R1", "R2", "R3"])
        rate_pairs, rate_excl = S.paired_values(
            [{"id": "R1", "eval_result": "PASS", "tokens": 100, "total_ms": 2000}],
            [{"id": "R1", "eval_result": "PASS", "tokens": 50, "total_ms": 2000}],
            lambda r: ((r["tokens"], r["total_ms"] / 1000.0), True),
        )
        self.assertEqual(rate_pairs, [((100.0, 2.0), (50.0, 2.0))])
        self.assertEqual(rate_excl, 0)


if __name__ == "__main__":
    unittest.main()
