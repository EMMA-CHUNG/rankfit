"""
Unit tests for rankfit.metrics.
"""

import numpy as np
import pytest

from rankfit.metrics import calculate_rankfit_t, calculate_rankfit_v, find_violations

# ── find_violations ──────────────────────────────────────────────────────────


class TestFindViolations:
    def test_perfect_ordering_no_violations(self):
        rates = [0.10, 0.09, 0.08, 0.07, 0.06]
        assert find_violations(rates) == []

    def test_single_violation_detected(self):
        rates = [0.10, 0.08, 0.09, 0.07, 0.06]
        viols = find_violations(rates)
        assert len(viols) == 1
        b_i, b_j, r_i, r_j, mag = viols[0]
        assert b_i == 1
        assert b_j == 2
        assert abs(mag - 0.01) < 1e-9

    def test_catastrophic_violation(self):
        rates = [0.10, 0.03, 0.09, 0.07, 0.06]
        viols = find_violations(rates)
        assert len(viols) == 1
        assert abs(viols[0][4] - 0.06) < 1e-9

    def test_multiple_violations(self):
        rates = [0.10, 0.12, 0.08, 0.11, 0.06]
        viols = find_violations(rates)
        assert len(viols) == 2

    def test_flat_rates_no_violations(self):
        rates = [0.05, 0.05, 0.05]
        assert find_violations(rates) == []


# ── calculate_rankfit_v ───────────────────────────────────────────────────────


class TestRankFitV:
    def test_perfect_ordering_returns_one(self):
        assert calculate_rankfit_v([0.10, 0.09, 0.08, 0.07, 0.06]) == 1.0

    def test_minor_violation(self):
        # rates [10, 8, 9, 7, 6]%: falls 0.02 + 0.02 + 0.01 = 0.05, rise 0.01
        # -> 0.05 / 0.06
        result = calculate_rankfit_v([0.10, 0.08, 0.09, 0.07, 0.06])
        assert abs(result - 0.05 / 0.06) < 1e-9

    def test_catastrophic_violation(self):
        # rates [10, 3, 9, 7, 6]%: falls 0.07 + 0.02 + 0.01 = 0.10, rise 0.06
        result = calculate_rankfit_v([0.10, 0.03, 0.09, 0.07, 0.06])
        expected = 0.10 / 0.16
        assert abs(result - expected) < 1e-9

    def test_zero_range_returns_one(self):
        assert calculate_rankfit_v([0.05, 0.05, 0.05]) == 1.0

    def test_single_bin_returns_one(self):
        assert calculate_rankfit_v([0.10]) == 1.0

    def test_score_never_below_zero(self):
        # Pathological case with huge violations: falls 0.98, rises 1.96
        result = calculate_rankfit_v([0.01, 0.99, 0.01, 0.99])
        assert abs(result - 1 / 3) < 1e-9

    def test_all_rises_returns_zero(self):
        assert calculate_rankfit_v([0.01, 0.02, 0.05, 0.09]) == 0.0

    def test_fine_bins_do_not_collapse_to_zero(self):
        # Regression: a range-based penalty summed noise over many bins until
        # every model scored 0. Falls / (falls + rises) keeps them apart.
        rng = np.random.default_rng(0)
        trend = np.linspace(0.20, 0.01, 100)
        good = np.clip(trend + rng.normal(0, 0.02, 100), 0, 1)
        noisier = np.clip(trend + rng.normal(0, 0.06, 100), 0, 1)
        v_good, v_noisy = calculate_rankfit_v(good), calculate_rankfit_v(noisier)
        assert 0.0 < v_noisy < v_good < 1.0

    def test_given_violations_count_as_rises(self):
        rates = [0.10, 0.08, 0.09, 0.07, 0.06]
        assert calculate_rankfit_v(rates, violations=[]) == 1.0
        assert calculate_rankfit_v(rates, find_violations(rates)) == (
            calculate_rankfit_v(rates)
        )

    def test_decile_example_from_paper(self):
        # D2 (0.90) > D1 (0.80): rise 0.10, falls 0.90 - 0.10 = 0.80
        rates = [0.80, 0.90, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.15, 0.10]
        result = calculate_rankfit_v(rates)
        assert abs(result - 0.80 / 0.90) < 1e-9


# ── calculate_rankfit_t ───────────────────────────────────────────────────────


def _weighted_t(rates):
    """Hand-written top-weighted RankFit-T, independent of scipy: each pair of
    bins (i above j) has weight 1/(i+1) + 1/(j+1); tied rates count as 0."""
    r = np.asarray(rates, dtype=float)
    num = dx = dy = 0.0
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            w = 1 / (i + 1) + 1 / (j + 1)
            s = np.sign(r[i] - r[j])
            num, dx, dy = num + w * s, dx + w, dy + w * (s != 0)
    return 0.5 if dy == 0 else (1 + num / np.sqrt(dx * dy)) / 2


class TestRankFitT:
    def test_perfect_decreasing_returns_one(self):
        result = calculate_rankfit_t([0.10, 0.09, 0.08, 0.07, 0.06])
        assert abs(result - 1.0) < 1e-9

    def test_perfect_increasing_returns_zero(self):
        result = calculate_rankfit_t([0.06, 0.07, 0.08, 0.09, 0.10])
        assert abs(result - 0.0) < 1e-9

    def test_minor_violation_five_bins(self):
        # [10, 8, 9, 7, 6]: one swapped pair (bins 2 and 3), weight 1/2 + 1/3
        rates = [0.10, 0.08, 0.09, 0.07, 0.06]
        result = calculate_rankfit_t(rates)
        assert abs(result - _weighted_t(rates)) < 1e-12
        assert abs(result - 0.90876) < 1e-5

    def test_decile_example_from_paper(self):
        # One swap at the very top (bins 1 and 2), the heaviest pair -> 0.943
        rates = [0.80, 0.90, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.15, 0.10]
        result = calculate_rankfit_t(rates)
        assert abs(result - _weighted_t(rates)) < 1e-12
        assert abs(result - 0.943097) < 1e-6

    def test_swap_at_top_costs_more_than_at_bottom(self):
        base = np.linspace(0.10, 0.01, 10)
        top, bottom = base.copy(), base.copy()
        top[[0, 1]] = top[[1, 0]]
        bottom[[8, 9]] = bottom[[9, 8]]
        t_top, t_bottom = calculate_rankfit_t(top), calculate_rankfit_t(bottom)
        assert t_top < t_bottom < 1.0

    def test_flat_rates_return_half(self):
        assert calculate_rankfit_t([0.05, 0.05, 0.05]) == 0.5

    def test_ties_and_random_rates_match_reference(self):
        rng = np.random.default_rng(1)
        cases = [[0.10, 0.05, 0.02, 0.0, 0.0, 0.0], [0.02, 0.02, 0.03, 0.01]]
        cases += [rng.random(n).round(2) for n in (3, 10, 20, 50) for _ in range(5)]
        cases += [np.round(rng.random(20) * 3) / 10 for _ in range(10)]
        for rates in cases:
            assert abs(calculate_rankfit_t(rates) - _weighted_t(rates)) < 1e-12

    def test_single_bin_returns_one(self):
        assert calculate_rankfit_t([0.10]) == 1.0

    def test_output_always_in_unit_interval(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            rates = rng.random(10).tolist()
            result = calculate_rankfit_t(rates)
            assert 0.0 <= result <= 1.0


class TestVAndTDiffer:
    """V measures the size of wrong-way movement, T the order near the top,
    so the two can point in opposite directions (documented in METHODOLOGY)."""

    SMALL_TOP = [0.200, 0.205, 0.15, 0.11, 0.08, 0.06, 0.04, 0.03, 0.02, 0.01]
    BIG_LATE = [0.200, 0.180, 0.15, 0.11, 0.08, 0.06, 0.02, 0.09, 0.02, 0.01]

    def test_documented_values(self):
        assert round(calculate_rankfit_v(self.SMALL_TOP), 3) == 0.975
        assert round(calculate_rankfit_t(self.SMALL_TOP), 3) == 0.943
        assert round(calculate_rankfit_v(self.BIG_LATE), 3) == 0.788
        assert round(calculate_rankfit_t(self.BIG_LATE), 3) == 0.964

    def test_scores_rank_the_two_charts_oppositely(self):
        assert calculate_rankfit_v(self.SMALL_TOP) > calculate_rankfit_v(self.BIG_LATE)
        assert calculate_rankfit_t(self.SMALL_TOP) < calculate_rankfit_t(self.BIG_LATE)


# ── NaN guards (added in 0.2.1) ───────────────────────────────────────────────


class TestNaNGuards:
    def test_rankfit_v_raises_on_nan(self):
        with pytest.raises(ValueError, match="NaN"):
            calculate_rankfit_v([0.10, np.nan, 0.05])

    def test_rankfit_t_raises_on_nan(self):
        with pytest.raises(ValueError, match="NaN"):
            calculate_rankfit_t([0.10, np.nan, 0.05])


# ── violation_pvalue (added in 0.3.0) ─────────────────────────────────────────


class TestViolationPValue:
    def test_large_clear_violation_is_significant(self):
        from rankfit.metrics import violation_pvalue

        assert violation_pvalue(5, 100, 30, 100) < 0.01

    def test_small_noise_violation_not_significant(self):
        from rankfit.metrics import violation_pvalue

        assert violation_pvalue(1, 3, 2, 3) > 0.05

    def test_empty_bin_returns_one(self):
        from rankfit.metrics import violation_pvalue

        assert violation_pvalue(0, 0, 3, 10) == 1.0

    def test_returns_probability(self):
        from rankfit.metrics import violation_pvalue

        p = violation_pvalue(10, 50, 20, 50)
        assert 0.0 <= p <= 1.0


class TestViolationNamedTuple:
    def test_indexable_and_named(self):
        v = find_violations([0.10, 0.08, 0.09, 0.07, 0.06])[0]
        assert v[0] == v.bin_i == 1
        assert v[4] == v.magnitude
        b_i, b_j, r_i, r_j, mag = v  # unpacking still works
        assert (b_i, b_j) == (1, 2)

    def test_has_typed_tuple_fields(self):
        from rankfit.metrics import Violation

        assert Violation.__annotations__ == {
            "bin_i": int,
            "bin_j": int,
            "rate_i": float,
            "rate_j": float,
            "magnitude": float,
        }


# ── benjamini_hochberg (added in 0.4.0) ──────────────────────────────────────


class TestBenjaminiHochberg:
    def test_empty_input(self):
        from rankfit.metrics import benjamini_hochberg

        assert len(benjamini_hochberg([])) == 0

    def test_single_pvalue_unchanged(self):
        from rankfit.metrics import benjamini_hochberg

        assert abs(benjamini_hochberg([0.03])[0] - 0.03) < 1e-12

    def test_adjusted_at_least_raw(self):
        from rankfit.metrics import benjamini_hochberg

        raw = [0.001, 0.01, 0.04, 0.2, 0.9]
        adj = benjamini_hochberg(raw)
        assert all(a >= r - 1e-12 for a, r in zip(adj, raw))

    def test_known_values(self):
        from rankfit.metrics import benjamini_hochberg

        adj = benjamini_hochberg([0.01, 0.04, 0.03, 0.60])
        expected = [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.60]
        assert np.allclose(adj, expected)

    def test_strong_signal_survives_among_noise(self):
        from rankfit.metrics import benjamini_hochberg

        adj = benjamini_hochberg([0.0001] + [0.9] * 20)
        assert adj[0] < 0.05
        assert all(a > 0.5 for a in adj[1:])
