"""Unit tests for bench/stats.py: Wilson intervals, exact McNemar, paired bootstrap, sign/Wilcoxon, depth trends."""

import math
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


class LogisticTrendTests(unittest.TestCase):
    def test_hand_checked_symmetric_example_and_determinism(self):
        xs = [-1.0] * 4 + [0.0] * 4 + [1.0] * 4
        ys = [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0]  # 3/4, 2/4, 1/4
        res = S.logistic_trend(xs, ys)
        self.assertIsNotNone(res)
        self.assertEqual(res, S.logistic_trend(xs, ys))
        self.assertFalse(res["constant"] or res["separated"] or res["single_x"])
        self.assertAlmostEqual(res["b0"], 0.0, places=6)
        self.assertAlmostEqual(res["b1"], -math.log(3.0), places=6)
        self.assertAlmostEqual(res["se_b1"], math.sqrt(2.0 / 3.0), places=6)
        exp_ame = -(125.0 / 6.0) * math.log(3.0)
        exp_se_ame = abs((100.0 / 12.0) * (2.5 - 0.75 * math.log(3.0))) * math.sqrt(2.0 / 3.0)
        exp_half = 1.96 * exp_se_ame
        exp_p = math.erfc(math.log(3.0) * math.sqrt(1.5) / math.sqrt(2.0))
        self.assertAlmostEqual(res["slope"], exp_ame, places=6)
        self.assertAlmostEqual(res["se_slope"], exp_se_ame, places=6)
        self.assertAlmostEqual(res["ci"][0], exp_ame - exp_half, places=6)
        self.assertAlmostEqual(res["ci"][1], exp_ame + exp_half, places=6)
        self.assertAlmostEqual(res["p_min"], 75.0, places=6)
        self.assertAlmostEqual(res["p_max"], 25.0, places=6)
        self.assertAlmostEqual(res["p"], exp_p, places=6)
        self.assertAlmostEqual(res["ll"], 6.0 * math.log(3.0) - 20.0 * math.log(2.0), places=6)
        self.assertFalse(res["significant"])

    def test_asymmetric_score_zero_at_mle(self):
        xs = [0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3, 2.6, 2.9, 3.2, 3.5, 3.8]
        ys = [1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0]
        res = S.logistic_trend(xs, ys)
        self.assertIsNotNone(res)
        mx = sum(xs) / len(xs)
        zs = [x - mx for x in xs]
        g0 = g1 = h00 = h01 = h11 = 0.0
        for z, y in zip(zs, ys):
            p = 1.0 / (1.0 + math.exp(-(res["b0"] + res["b1"] * z)))
            w = p * (1.0 - p)
            g0 += y - p
            g1 += (y - p) * z
            h00 += w
            h01 += w * z
            h11 += w * z * z
        self.assertLess(abs(g0), 1e-8)
        self.assertLess(abs(g1), 1e-8)

        # Delta-method SE matches central finite-difference gradient of AME times H^-1
        def ame_fn(b0, b1):
            tot = 0.0
            for z in zs:
                p = 1.0 / (1.0 + math.exp(-(b0 + b1 * z)))
                tot += p * (1.0 - p)
            return 100.0 * b1 * tot / len(zs)

        eps = 1e-6
        d0 = (ame_fn(res["b0"] + eps, res["b1"]) - ame_fn(res["b0"] - eps, res["b1"])) / (2.0 * eps)
        d1 = (ame_fn(res["b0"], res["b1"] + eps) - ame_fn(res["b0"], res["b1"] - eps)) / (2.0 * eps)
        det = h00 * h11 - h01 * h01
        fd_se = math.sqrt((h11 * d0 * d0 - 2.0 * h01 * d0 * d1 + h00 * d1 * d1) / det)
        self.assertAlmostEqual(res["se_slope"], fd_se, places=6)

    def test_falling_flat_and_constant_series(self):
        # Clear decline with depth -> negative slope, p < 0.05
        xs_fall = [0.4 + 0.1 * i for i in range(40)]
        ys_fall = [1 if i < 20 and i % 5 != 0 else (1 if i >= 20 and i % 6 == 0 else 0) for i in range(40)]
        fall = S.logistic_trend(xs_fall, ys_fall)
        self.assertLess(fall["slope"], 0.0)
        self.assertLess(fall["ci"][1], 0.0)
        self.assertTrue(fall["significant"])
        self.assertLess(fall["p"], 0.05)

        # Alternating balanced outcomes -> flat, not significant
        xs_flat = [float(i) for i in range(40)]
        ys_flat = [i % 2 for i in range(40)]
        flat = S.logistic_trend(xs_flat, ys_flat)
        self.assertFalse(flat["significant"])
        self.assertGreater(flat["p"], 0.5)

        # All ones, all zeros, and single-depth -> no crash, no trend
        for xs_c, ys_c, is_single in (
            ([0.5, 1.5, 2.5, 3.5], [1, 1, 1, 1], False),
            ([0.5, 1.5, 2.5, 3.5], [0, 0, 0, 0], False),
            ([1.5, 1.5, 1.5, 1.5], [1, 0, 1, 0], True),
        ):
            const = S.logistic_trend(xs_c, ys_c)
            self.assertTrue(const["constant"])
            self.assertEqual(const["single_x"], is_single)
            self.assertEqual(const["slope"], 0.0)
            self.assertEqual(const["p"], 1.0)
            self.assertFalse(const["significant"])

    def test_complete_and_quasi_complete_separation(self):
        xs = [float(i) for i in range(10)]
        ys = [1] * 5 + [0] * 5
        sep = S.logistic_trend(xs, ys)
        self.assertTrue(sep["separated"])
        self.assertEqual(sep["direction"], -1)
        self.assertIsNone(sep["slope"])
        self.assertAlmostEqual(sep["ll"], 0.0, places=9)
        self.assertLess(sep["p"], 0.01)
        self.assertTrue(sep["significant"])

        # Quasi-complete separation with tied observations at x=2
        xs_q = [0.0, 1.0, 2.0, 2.0, 3.0, 4.0]
        ys_q = [1, 1, 1, 0, 0, 0]
        qsep = S.logistic_trend(xs_q, ys_q)
        self.assertTrue(qsep["separated"])
        self.assertEqual(qsep["direction"], -1)
        self.assertAlmostEqual(qsep["ll"], 2.0 * math.log(0.5), places=9)
        self.assertLess(qsep["p"], 0.05)

    def test_invalid_inputs_return_none(self):
        for args in (
            ([], []),
            ([1.0], [1]),
            ([1.0, 2.0], [1]),
            ([1.0, 2.0], [0, 2]),
            ([1.0, float("nan")], [0, 1]),
            ([True, False], [0, 1]),
            ([1.0, 2.0], [0, 1], 0),
        ):
            self.assertIsNone(S.logistic_trend(*args), args)


class LogisticTrendDiffTests(unittest.TestCase):
    def test_hand_checked_opposite_slopes_lrt(self):
        xs = [-1.0] * 4 + [0.0] * 4 + [1.0] * 4
        ys_a = [1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0]
        ys_b = [1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0]
        res = S.logistic_trend_diff(xs, ys_a, xs, ys_b)
        exp_lrt = 24.0 * math.log(3.0) - 32.0 * math.log(2.0)
        exp_p = math.erfc(math.sqrt(exp_lrt / 2.0))
        self.assertAlmostEqual(res["lrt"], exp_lrt, places=6)
        self.assertAlmostEqual(res["p"], exp_p, places=6)
        self.assertTrue(res["differs"])

    def test_identical_constant_and_separated_edge_cases(self):
        xs = [0.5 + 0.25 * i for i in range(16)]
        ys_fall = [1] * 8 + [0] * 8
        ys_rise = [0] * 8 + [1] * 8
        ys_all1 = [1] * 16
        ys_flat = [i % 2 for i in range(16)]

        # Identical
        same = S.logistic_trend_diff(xs, ys_flat, xs, ys_flat)
        self.assertEqual((same["lrt"], same["p"], same["differs"]), (0.0, 1.0, False))

        # Both constant
        both_const = S.logistic_trend_diff(xs, ys_all1, xs, [0] * 16)
        self.assertEqual((both_const["lrt"], both_const["p"], both_const["differs"]), (0.0, 1.0, False))

        # One constant vs falling vs flat
        const_vs_fall = S.logistic_trend_diff(xs, ys_fall, xs, ys_all1)
        self.assertTrue(const_vs_fall["differs"])
        self.assertLess(const_vs_fall["p"], 0.001)
        const_vs_flat = S.logistic_trend_diff(xs, ys_flat, xs, ys_all1)
        self.assertFalse(const_vs_flat["differs"])
        self.assertGreater(const_vs_flat["p"], 0.5)

        # Separated same direction vs opposite direction
        sep_same = S.logistic_trend_diff(xs, ys_fall, xs, [1] * 6 + [0] * 10)
        self.assertEqual((sep_same["lrt"], sep_same["p"], sep_same["differs"]), (0.0, 1.0, False))
        sep_opp = S.logistic_trend_diff(xs, ys_fall, xs, ys_rise)
        self.assertTrue(sep_opp["differs"])
        self.assertLess(sep_opp["p"], 0.001)

        # Invalid or single-depth returns None
        self.assertIsNone(S.logistic_trend_diff([1.0, 1.0], [0, 1], xs, ys_flat))
        self.assertIsNone(S.logistic_trend_diff([1.0], [1], xs, ys_flat))


if __name__ == "__main__":
    unittest.main()
