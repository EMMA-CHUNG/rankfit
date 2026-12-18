import unittest
from unittest.mock import patch

import numpy as np

from rankfit import RankFitAnalyzer, screen


def chart(counts):
    y = np.concatenate([np.arange(100) < k for k in counts])
    return np.arange(len(y), 0, -1), y.astype(int)


class TestScreen(unittest.TestCase):
    def test_gate(self):
        x = [4, 3, 2, 1]
        for y in ([0, 0, 1, 1], [0, 1, 1, 0], [1] * 4):
            r = screen({"m": (x, y)}, action_fractions=[0.1]).iloc[0]
            self.assertEqual(r.status, "warning")
            self.assertTrue(np.isnan(r.rankfit_v) and np.isnan(r.events_at_10pct))
            self.assertNotIn("reversed", r.reason)

    def test_sparse(self):
        r = screen({"m": chart(range(9, -1, -1))}).iloc[0]
        self.assertTrue(r.sparse_bins and r.notes)
        self.assertEqual(r.status, "ok")

    def test_no_lift_floor(self):
        r = screen({"m": chart(range(90, 80, -1))}).iloc[0]
        self.assertLess(r.top_lift, 1.1)
        self.assertEqual(r.status, "ok")

    @patch("rankfit.analyzer.violation_pvalue", side_effect=AssertionError)
    @patch.object(RankFitAnalyzer, "_adverse_trend_pvalue", side_effect=AssertionError)
    def test_routing(self, *_):
        data = {"m": chart([90, 70, 71, 50, 40, 30, 20, 15, 10, 5])}
        r = screen(data).iloc[0]
        self.assertEqual(r.status, "flag")
        self.assertEqual(r.n_bumps, 1)
        self.assertAlmostEqual(r.max_bump_pp, 1)
        # One rise of 0.01; falls 0.20 + 0.21 + 3 x 0.10 + 3 x 0.05 = 0.86
        self.assertAlmostEqual(r.violation_penalty, 0.01 / 0.87)
        self.assertEqual(screen(data, priority_bins=1).iloc[0].status, "check")
        quiet = screen(data, min_bump_pp=2).iloc[0]
        self.assertEqual(quiet.status, "ok")
        self.assertEqual(quiet.rankfit_v, r.rankfit_v)
        self.assertEqual(quiet.n_bumps, 1)

    def test_inputs(self):
        later = chart([90, 80, 70, 50, 55, 40, 30, 20, 10, 5])
        rows = screen({"bad": ([1], [2]), "later": later})
        self.assertEqual(rows.status.tolist(), ["error", "check"])

    def test_tied_scores(self):
        x = np.repeat([1, 0], 50)
        r = screen({"t": (x, x)}).iloc[0]
        self.assertEqual(r.n_bins_effective, 2)
        self.assertAlmostEqual(r.top_bin_fraction, 0.5)
