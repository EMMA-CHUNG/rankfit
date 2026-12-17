"""Capacity regression checks. Run with unittest or pytest."""

import unittest

import numpy as np

from rankfit import RankFitAnalyzer, screen


class TestCapacity(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(100, 0, -1)
        self.y = (self.x % 3 == 0).astype(int)
        self.y[1:15] = 1
        self.charts = {"A": (self.x, self.y)}

    def test_baseline(self):
        plain = screen(self.charts)
        rich = screen(self.charts, action_fractions=[0.1])
        self.assertTrue(plain.equals(rich[plain.columns]))

    def test_rounding(self):
        row = screen(self.charts, action_fractions=[0.07, 0.125]).iloc[0]
        self.assertEqual(row.selected_at_7pct, 7)
        self.assertEqual(row["selected_at_12.5pct"], 13)
        self.assertEqual(row.events_at_7pct, self.y[:7].sum())

    def test_exact_metrics(self):
        df = screen(self.charts, action_fractions=[1, 0.2], capacity_detail=True)
        a, b = df.iloc[0], df.iloc[1]
        h = self.y[:20].sum()
        self.assertEqual(a.events, h)
        self.assertAlmostEqual(a.precision, h / 20)
        self.assertAlmostEqual(a.recall, h / self.y.sum())
        self.assertAlmostEqual(a.lift, a.precision / self.y.mean())
        self.assertAlmostEqual(a.f1, 2 * h / (20 + self.y.sum()))
        self.assertEqual(b.added_events, self.y[20:].sum())
        self.assertEqual(b.added_members, 80)
        self.assertEqual(b.marginal_rate, self.y[20:].mean())
        self.assertEqual(b.recall, 1)

    def test_weighted(self):
        w = {0.1: 0.3, 0.2: 0.7}
        row = screen(self.charts, capacity_weights=w).iloc[0]
        expected = 0.3 * self.y[:10].sum() + 0.7 * self.y[:20].sum()
        self.assertAlmostEqual(row.expected_events, expected)

    def test_ties(self):
        self.x[:2] = 101
        row = screen(self.charts, action_fractions=[0.01]).iloc[0]
        self.assertTrue(row.cutoff_tied_at_1pct)
        self.assertEqual(row.events_at_1pct, self.y[0])
        self.assertIn("input order", row.notes)

    def test_empty_increment(self):
        df = screen(self.charts, action_fractions=[0.001, 0.01], capacity_detail=True)
        self.assertEqual(df.iloc[1].added_events, 0)
        self.assertTrue(np.isnan(df.iloc[1].marginal_rate))

    def test_error_is_not_zero(self):
        bad = {"bad": (np.ones(100), self.y)}
        df = screen(bad, capacity_weights={0.1: 1}, capacity_detail=True)
        self.assertEqual(df.iloc[0].status, "warning")
        self.assertTrue(df.events.isna().all() and df.expected_events.isna().all())

    def test_single_class(self):
        row = screen(
            {"zero": (self.x, self.y * 0)}, action_fractions=[0.5], capacity_detail=True
        ).iloc[0]
        self.assertTrue(np.isnan(row.events))
        self.assertTrue(np.isnan(row.recall) and np.isnan(row.lift))

    def test_validate(self):
        for options in [
            dict(action_fractions=f) for f in ([], [0], [1.1], [0.2, 0.2], [np.nan])
        ] + [
            dict(capacity_weights={0.1: 0.9}),
            dict(capacity_weights={0.1: -1, 0.2: 2}),
            dict(capacity_detail=True),
            dict(capacity_weights={0.1: 1}, action_fractions=[0.2]),
        ]:
            with self.assertRaises(ValueError):
                screen(self.charts, **options)

    def test_agrees_with_analyzer(self):
        x = np.arange(5000, 0, -1)
        y = ((x % 5 == 0) | ((x > 3000) & (x % 5 == 1))).astype(int)
        for f in [0.07, 0.11, 0.2061]:
            r = RankFitAnalyzer(10, action_fraction=f).calculate_metrics(x, y)
            row = screen(
                {"M": (x, y)}, action_fractions=[f], capacity_detail=True
            ).iloc[0]
            self.assertEqual(row.selected, r["action_count"])
            self.assertEqual(row.precision, r["precision_at_action"])
