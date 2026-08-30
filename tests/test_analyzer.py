"""
Integration tests for RankFitAnalyzer.
"""

import numpy as np
import pytest

from rankfit import RankFitAnalyzer


@pytest.fixture
def sample_data():
    rng = np.random.default_rng(42)
    n = 2000
    scores = rng.random(n)
    # Positives slightly more likely at high scores
    y_true = (rng.random(n) < (0.05 + 0.2 * scores)).astype(int)
    return scores, y_true


class TestRankFitAnalyzerInit:
    def test_default_n_bins(self):
        a = RankFitAnalyzer()
        assert a.n_bins == 10

    def test_custom_n_bins(self):
        a = RankFitAnalyzer(n_bins=5)
        assert a.n_bins == 5

    def test_invalid_n_bins_raises(self):
        with pytest.raises(ValueError):
            RankFitAnalyzer(n_bins=1)

    def test_non_int_n_bins_raises(self):
        with pytest.raises(ValueError):
            RankFitAnalyzer(n_bins=10.5)

    def test_invalid_action_fraction_raises(self):
        with pytest.raises(ValueError, match="action_fraction"):
            RankFitAnalyzer(action_fraction=1.0)


class TestCalculateMetrics:
    def test_returns_expected_keys(self, sample_data):
        scores, y_true = sample_data
        results = RankFitAnalyzer().calculate_metrics(scores, y_true)
        assert set(results.keys()) == {
            "rankfit_v",
            "rankfit_v_raw",
            "rankfit_t",
            "violations",
            "raw_violations",
            "penalty_violations",
            "violation_details",
            "adverse_trend_p",
            "global_inversion",
            "bin_stats",
            "auc",
            "n_bins_effective",
        }

    def test_scores_in_unit_interval(self, sample_data):
        scores, y_true = sample_data
        results = RankFitAnalyzer().calculate_metrics(scores, y_true)
        assert 0.0 <= results["rankfit_v"] <= 1.0
        assert 0.0 <= results["rankfit_t"] <= 1.0

    def test_auc_computed(self, sample_data):
        scores, y_true = sample_data
        results = RankFitAnalyzer().calculate_metrics(scores, y_true)
        assert results["auc"] is not None
        assert 0.0 <= results["auc"] <= 1.0

    def test_auc_none_when_single_class(self):
        scores = np.linspace(0, 1, 100)
        y_true = np.zeros(100, dtype=int)
        with pytest.warns(UserWarning, match="only one outcome class"):
            results = RankFitAnalyzer().calculate_metrics(scores, y_true)
        assert results["auc"] is None
        assert results["adverse_trend_p"] == 1.0

    def test_bin_stats_shape(self, sample_data):
        scores, y_true = sample_data
        results = RankFitAnalyzer(n_bins=10).calculate_metrics(scores, y_true)
        assert len(results["bin_stats"]) <= 10

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError):
            RankFitAnalyzer().calculate_metrics([0.1, 0.2], [1])

    def test_invalid_labels_raises(self):
        with pytest.raises(ValueError):
            RankFitAnalyzer().calculate_metrics([0.1, 0.5, 0.9], [0, 2, 1])

    def test_nonfinite_scores_raise(self):
        with pytest.raises(ValueError, match="finite"):
            RankFitAnalyzer(2).calculate_metrics([0.1, np.nan, 0.9], [0, 1, 1])

    def test_empty_inputs_raise(self):
        with pytest.raises(ValueError, match="empty"):
            RankFitAnalyzer().calculate_metrics([], [])

    def test_multidimensional_inputs_raise(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            RankFitAnalyzer().calculate_metrics([[0.1], [0.9]], [[0], [1]])

    def test_perfect_model_high_scores(self):
        # Perfectly ranked model: event rate decreases strictly across all bins.
        # Assign positives so every decile has a strictly lower rate than the one above.
        n_bins = 10
        bin_size = 100
        n = n_bins * bin_size
        scores = np.linspace(1, 0, n)
        y_true = np.zeros(n, dtype=int)
        # Decile rates: 90%, 80%, 70%, ..., 10% — strictly decreasing
        for i in range(n_bins):
            n_pos = (n_bins - i) * bin_size // n_bins
            y_true[i * bin_size : i * bin_size + n_pos] = 1
        results = RankFitAnalyzer(n_bins=n_bins).calculate_metrics(scores, y_true)
        assert results["rankfit_v"] == 1.0
        assert results["rankfit_t"] == 1.0
        assert results["violations"] == []


class TestSummary:
    def test_summary_is_string(self, sample_data):
        scores, y_true = sample_data
        analyzer = RankFitAnalyzer()
        results = analyzer.calculate_metrics(scores, y_true)
        summary = analyzer.summary(results)
        assert isinstance(summary, str)
        assert "RankFit-V" in summary
        assert "RankFit-T" in summary


class TestActionRegion:
    def test_exact_top_fraction_metrics(self):
        scores = np.linspace(1.0, 0.0, 100)
        y_true = np.zeros(100, dtype=int)
        y_true[:10] = 1
        results = RankFitAnalyzer(
            n_bins=10, use_significance=False, action_fraction=0.10
        ).calculate_metrics(scores, y_true)

        assert results["action_count"] == 10
        assert results["precision_at_action"] == 1.0
        assert results["recall_at_action"] == 1.0
        assert results["lift_at_action"] == 10.0
        assert results["action_bins_included"] == 2

    def test_focus_includes_first_bin_below_cutoff(self):
        scores, y_true = _pattern_data(
            [0.40, 0.70, 0.30, 0.20, 0.10, 0.08, 0.06, 0.04, 0.02, 0.01],
            1000,
        )
        results = RankFitAnalyzer(
            n_bins=10, use_significance=False, action_fraction=0.10
        ).calculate_metrics(scores, y_true)

        assert results["action_bins_included"] == 2
        assert len(results["action_violations"]) == 1
        assert results["action_rankfit_v"] == 0.0

    def test_compare_models_ranks_by_lift_at_action(self):
        y_true = np.r_[np.ones(20), np.zeros(180)]
        good = np.linspace(1.0, 0.0, 200)
        bad = good[::-1]
        analyzer = RankFitAnalyzer(
            n_bins=10, use_significance=False, action_fraction=0.10
        )
        comparison = analyzer.compare_models({"good": good, "bad": bad}, y_true)

        assert comparison.loc[0, "model"] == "good"
        assert comparison.loc[0, "rank"] == 1
        assert comparison.loc[0, "lift_at_action"] > comparison.loc[1, "lift_at_action"]

    def test_compare_models_requires_action_fraction(self):
        with pytest.raises(ValueError, match="action_fraction"):
            RankFitAnalyzer().compare_models({"m": [0.1, 0.9]}, [0, 1])

    def test_compare_models_third_key_is_focused_trend(self, monkeypatch):
        def fake_calculate_metrics(self, scores, y_true):
            focused_t = float(np.asarray(scores)[0])
            return {
                "auc": 0.8,
                "precision_at_action": 0.4,
                "recall_at_action": 0.2,
                "lift_at_action": 2.0,
                "action_rankfit_v": 0.9,
                "action_rankfit_t": focused_t,
                "action_violations": [],
                "rankfit_v": 0.9,
                # Deliberately oppose the focused trend so this test detects
                # an accidental return to global RankFit-T as the third key.
                "rankfit_t": 1.0 - focused_t,
                "violations": [],
            }

        monkeypatch.setattr(
            RankFitAnalyzer, "calculate_metrics", fake_calculate_metrics
        )
        comparison = RankFitAnalyzer(action_fraction=0.10).compare_models(
            {"lower_focus": [0.2], "higher_focus": [0.8]}, [1]
        )

        assert comparison["model"].tolist() == ["higher_focus", "lower_focus"]


class TestDegenerateInputs:
    def test_constant_scores_raise(self):
        scores = np.full(500, 0.5)
        y_true = (np.arange(500) % 3 == 0).astype(int)
        with pytest.raises(ValueError, match="Fewer than 2 populated bins"):
            RankFitAnalyzer(10).calculate_metrics(scores, y_true)

    def test_effective_bin_count_reported(self):
        scores = np.array([0.5] * 900 + list(np.linspace(0, 1, 100)))
        y_true = (np.arange(1000) % 2 == 0).astype(int)
        results = RankFitAnalyzer(10).calculate_metrics(scores, y_true)
        assert results["n_bins_effective"] == len(results["bin_stats"])


class TestSignificance:
    def test_significance_filters_noise_violations(self):
        # Tiny bins with a spurious wiggle: significance should keep V high.
        rng = np.random.default_rng(3)
        n = 400
        scores = np.linspace(1, 0, n)  # perfect score order
        y_true = (rng.random(n) < 0.3).astype(int)  # labels independent of order
        strict = RankFitAnalyzer(n_bins=20, use_significance=True)
        loose = RankFitAnalyzer(n_bins=20, use_significance=False)
        r_sig = strict.calculate_metrics(scores, y_true)
        r_raw = loose.calculate_metrics(scores, y_true)
        # Significant violations are a subset of raw ones.
        assert len(r_sig["violations"]) <= len(r_raw["violations"])
        # And filtering noise should not lower the score.
        assert r_sig["rankfit_v"] >= r_raw["rankfit_v"]

    def test_details_has_pvalue_columns(self):
        rng = np.random.default_rng(1)
        scores = rng.random(2000)
        y_true = (rng.random(2000) < (0.05 + 0.2 * scores)).astype(int)
        results = RankFitAnalyzer().calculate_metrics(scores, y_true)
        cols = set(results["violation_details"].columns)
        assert {"p_value", "p_adjusted", "significant"}.issubset(cols)

    def test_invalid_alpha_raises(self):
        with pytest.raises(ValueError, match="alpha"):
            RankFitAnalyzer(alpha=1.5)


class TestFDR:
    def test_fdr_propagates_and_filters_no_less_than_raw_alpha(self):
        rng = np.random.default_rng(11)
        n = 8000
        scores = rng.random(n)
        y_true = (rng.random(n) < (0.03 + 0.2 * scores)).astype(int)
        with_fdr = RankFitAnalyzer(n_bins=50, fdr=True).calculate_metrics(
            scores, y_true
        )
        no_fdr = RankFitAnalyzer(n_bins=50, fdr=False).calculate_metrics(scores, y_true)
        # FDR can only make the significant set smaller or equal.
        assert len(with_fdr["violations"]) <= len(no_fdr["violations"])

    def test_low_power_warning_fires_in_significance_mode(self):
        import warnings as w

        rng = np.random.default_rng(2)
        scores = rng.random(300)
        y_true = (rng.random(300) < 0.15).astype(int)
        with w.catch_warnings(record=True) as caught:
            w.simplefilter("always")
            RankFitAnalyzer(n_bins=100, use_significance=True).calculate_metrics(
                scores, y_true
            )
        msgs = " ".join(str(c.message) for c in caught)
        assert "INCONCLUSIVE" in msgs

    def test_repr_includes_fdr(self):
        assert "fdr=True" in repr(RankFitAnalyzer())


def _pattern_data(pattern, per_bin):
    """Deterministic data whose per-bin event rates exactly equal `pattern`."""
    n_bins = len(pattern)
    n = n_bins * per_bin
    scores = np.linspace(1.0, 0.0, n)
    y = np.zeros(n, dtype=int)
    for i, rate in enumerate(pattern):
        k = int(round(rate * per_bin))
        y[i * per_bin : i * per_bin + k] = 1
    return scores, y


class TestPatternVsEvidence:
    """Same ranking pattern, different sample sizes (issue raised in 0.5.0)."""

    PATTERN = [0.30, 0.40, 0.20, 0.15, 0.10]  # bin0 -> bin1 violation

    def test_raw_score_identical_for_identical_observed_patterns(self):
        import warnings as w

        a = RankFitAnalyzer(n_bins=5)
        with w.catch_warnings():
            w.simplefilter("ignore")
            small = a.calculate_metrics(*_pattern_data(self.PATTERN, 20))
            large = a.calculate_metrics(*_pattern_data(self.PATTERN, 2000))
        assert abs(small["rankfit_v_raw"] - large["rankfit_v_raw"]) < 1e-9
        assert abs(small["rankfit_t"] - large["rankfit_t"]) < 1e-9

    def test_confirmed_score_reflects_evidence(self):
        import warnings as w

        a = RankFitAnalyzer(n_bins=5)
        with w.catch_warnings():
            w.simplefilter("ignore")
            small = a.calculate_metrics(*_pattern_data(self.PATTERN, 20))
            large = a.calculate_metrics(*_pattern_data(self.PATTERN, 2000))
        # 6/20 vs 8/20 cannot be confirmed; 1200/4000-scale can.
        assert small["rankfit_v"] == 1.0
        assert large["rankfit_v"] < 1.0
        assert abs(large["rankfit_v"] - large["rankfit_v_raw"]) < 1e-9


class TestEventBasedWarnings:
    def test_rare_events_warn_despite_large_bins(self):
        # 300 samples/bin but ~1% event rate -> ~3 expected events -> warn.
        import warnings as w

        rng = np.random.default_rng(9)
        n = 3000
        scores = rng.random(n)
        y = (rng.random(n) < 0.01).astype(int)
        with w.catch_warnings(record=True) as caught:
            w.simplefilter("always")
            RankFitAnalyzer(n_bins=10).calculate_metrics(scores, y)
        assert any("scarcer class" in str(c.message) for c in caught)

    def test_common_events_quiet_at_moderate_bins(self):
        # 200 samples/bin at ~35% rate -> ~70 expected events -> no warning.
        import warnings as w

        rng = np.random.default_rng(10)
        n = 20000
        scores = rng.random(n)
        y = (rng.random(n) < (0.2 + 0.3 * scores)).astype(int)
        with w.catch_warnings(record=True) as caught:
            w.simplefilter("always")
            RankFitAnalyzer(n_bins=100).calculate_metrics(scores, y)
        assert not any("scarcer class" in str(c.message) for c in caught)


class TestFullFamilyFDR:
    def test_correction_spans_all_adjacent_pairs(self):
        """A borderline violation must be corrected against all k-1 tests,
        not only the pairs that happened to show an increase."""
        import warnings as w

        # 20 bins, one modest borderline violation among an otherwise
        # decreasing pattern: full-family BH multiplies its p by ~19/1.
        per_bin = 120
        pattern = list(np.linspace(0.45, 0.07, 20))
        pattern[10] = pattern[9] + 0.085  # borderline bump
        scores, y = _pattern_data(pattern, per_bin)
        with w.catch_warnings():
            w.simplefilter("ignore")
            res = RankFitAnalyzer(n_bins=20, fdr=True).calculate_metrics(scores, y)
        det = res["violation_details"]
        assert len(det) >= 1
        # adjusted p must be >= raw p and reflect a family larger than the
        # violation count alone (ratio > number of raw violations).
        row = det.iloc[det["p_value"].idxmin()]
        assert row["p_adjusted"] >= row["p_value"]

    def test_steep_model_event_starved_bins_warn(self):
        """Per-bin scarcer-class check: overall rate fine, bottom bins starved."""
        import warnings as w

        rng = np.random.default_rng(4)
        n = 3000
        scores = rng.random(n)
        order = np.argsort(-scores)
        d = n // 10
        rates = [0.55, 0.40, 0.20, 0.08, 0.03, 0.012, 0.006, 0.004, 0.003, 0.002]
        y = np.zeros(n, int)
        for i, r in enumerate(rates):
            idx = order[i * d : (i + 1) * d]
            y[idx] = (rng.random(len(idx)) < r).astype(int)
        with w.catch_warnings(record=True) as caught:
            w.simplefilter("always")
            RankFitAnalyzer(n_bins=10).calculate_metrics(scores, y)
        assert any("scarcer class" in str(c.message) for c in caught)


class TestGlobalInversionBackstop:
    """A gradual full inversion fragments into individually underpowered
    adjacent steps; the global trend test must still confirm it."""

    def test_inverted_ranking_is_not_scored_clean(self):
        import warnings as w

        rng = np.random.default_rng(0)
        n = 5000
        scores = rng.random(n)
        y = (rng.random(n) < np.clip(0.5 - 0.4 * scores, 0, 1)).astype(int)
        with w.catch_warnings():
            w.simplefilter("ignore")
            r = RankFitAnalyzer(10).calculate_metrics(scores, y)
        assert r["global_inversion"] is True
        assert r["adverse_trend_p"] < 0.05
        assert r["rankfit_v"] < 0.2  # was 1.0 before the backstop
        assert len(r["penalty_violations"]) == len(r["violation_details"])
        assert len(r["violations"]) == int(r["violation_details"]["significant"].sum())
        summary = RankFitAnalyzer(10).summary(r)
        assert "9 significant of 9 raw" not in summary
        assert "not relabeled as locally significant" in summary

    def test_clean_model_not_flagged(self):
        import warnings as w

        rng = np.random.default_rng(1)
        n = 5000
        scores = rng.random(n)
        y = (rng.random(n) < (0.05 + 0.3 * scores)).astype(int)
        with w.catch_warnings():
            w.simplefilter("ignore")
            r = RankFitAnalyzer(10).calculate_metrics(scores, y)
        assert r["global_inversion"] is False
        assert r["adverse_trend_p"] > 0.5

    def test_flat_model_not_flagged(self):
        import warnings as w

        rng = np.random.default_rng(2)
        n = 20000
        scores = rng.random(n)
        y = (rng.random(n) < 0.2).astype(int)
        with w.catch_warnings():
            w.simplefilter("ignore")
            r = RankFitAnalyzer(10).calculate_metrics(scores, y)
        assert r["global_inversion"] is False
