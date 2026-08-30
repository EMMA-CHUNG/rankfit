"""
Main RankFitAnalyzer class.
"""

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.figure
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import roc_auc_score

from .metrics import (
    benjamini_hochberg,
    calculate_rankfit_t,
    calculate_rankfit_v,
    find_violations,
    violation_pvalue,
)
from .visualization import plot_granularity_comparison, plot_ranking_analysis

# Below this many samples in a bin, per-bin event rates are dominated by
# sampling noise and the metrics (RankFit-V especially) become unreliable.
_MIN_BIN_COUNT = 30

# What actually governs noise and test power is the number of events of the
# scarcer class within each bin, not raw bin size: a 300-sample bin at a 1%
# event rate carries only ~3 events. Rule of thumb: >= 5 per bin.
_MIN_SCARCE_EVENTS = 5


class RankFitAnalyzer:
    """
    Analyse the ranking quality of a binary classification model.

    Predictions are binned into equal-frequency (quantile) segments.
    Within each bin the actual event rate is computed and the two RankFit
    metrics assess whether those rates decrease monotonically from the
    highest-scored bin to the lowest-scored bin.

    Parameters
    ----------
    n_bins : int, default=10
        Number of bins. Common choices:

        * ``5``   – Quintiles (small datasets or quick checks)
        * ``10``  – Deciles (recommended default)
        * ``20``  – Vigintiles (detailed analysis)
        * ``100`` – Percentiles (fine-grained; needs enough data — aim for at
                    least ~30 samples per bin, so ~3,000+ rows for percentiles)
    use_significance : bool, default=True
        If True, only adjacent-bin violations that are statistically
        significant (Fisher's exact test, one-sided) count toward RankFit-V.
        This stops sampling noise in small bins from being mistaken for real
        ranking failures. Set False to recover the raw magnitude-only behaviour.
    alpha : float, default=0.05
        Significance level for the violation test. Only used when
        ``use_significance`` is True.
    fdr : bool, default=True
        If True (and ``use_significance`` is True), apply a Benjamini–Hochberg
        false-discovery-rate correction across all adjacent-bin tests before
        thresholding at ``alpha``. At fine granularity (many simultaneous
        tests) this prevents a predictable trickle of chance "significant"
        violations. Standard BH guarantees require independence or suitable
        positive dependence; adjacent-bin tests share bins, so treat the
        adjustment as a practical multiplicity safeguard unless those
        assumptions have been established for the application.
    action_fraction : float, optional
        Fraction of the highest-scored population that can be acted on, such
        as ``0.10`` for the top 10%. When supplied, ``calculate_metrics`` also
        reports precision, recall, and lift at that exact capacity, plus
        focused RankFit diagnostics covering the bins touched by the action
        region and the first adjacent bin below its cutoff.

    Notes
    -----
    Significance filtering trades one failure mode for another when bins are
    tiny: with very few samples per bin the test has little statistical power,
    so a *clean* score is inconclusive rather than reassuring.
    ``calculate_metrics`` warns in this situation.

    Examples
    --------
    >>> import numpy as np
    >>> from rankfit import RankFitAnalyzer
    >>> rng = np.random.default_rng(42)
    >>> y_scores = rng.random(1000)
    >>> y_true   = (rng.random(1000) < 0.1).astype(int)
    >>> analyzer = RankFitAnalyzer(n_bins=10)
    >>> results  = analyzer.calculate_metrics(y_scores, y_true)
    >>> round(results["rankfit_v"], 3)
    1.0
    >>> round(results["rankfit_t"], 3)
    0.408
    """

    def __init__(
        self,
        n_bins: int = 10,
        use_significance: bool = True,
        alpha: float = 0.05,
        fdr: bool = True,
        action_fraction: Optional[float] = None,
    ) -> None:
        if not isinstance(n_bins, int) or n_bins < 2:
            raise ValueError("`n_bins` must be an integer >= 2.")
        if not (0.0 < alpha < 1.0):
            raise ValueError("`alpha` must be in the open interval (0, 1).")
        if action_fraction is not None and not (0.0 < action_fraction < 1.0):
            raise ValueError("`action_fraction` must be between 0 and 1.")
        self.n_bins = n_bins
        self.use_significance = bool(use_significance)
        self.alpha = float(alpha)
        self.fdr = bool(fdr)
        self.action_fraction = (
            None if action_fraction is None else float(action_fraction)
        )

    def __repr__(self) -> str:
        return (
            f"RankFitAnalyzer(n_bins={self.n_bins}, "
            f"use_significance={self.use_significance}, "
            f"alpha={self.alpha}, fdr={self.fdr}, "
            f"action_fraction={self.action_fraction})"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calculate_metrics(
        self,
        y_scores: npt.ArrayLike,
        y_true: npt.ArrayLike,
    ) -> Dict[str, Any]:
        """
        Calculate RankFit-V and RankFit-T for a set of predictions.

        Parameters
        ----------
        y_scores : array-like of shape (n_samples,)
            Model prediction scores or probabilities. Higher values should
            correspond to higher predicted probability of the positive class.
        y_true : array-like of shape (n_samples,)
            Ground-truth binary labels (0 or 1).

        Returns
        -------
        dict with keys:
            ``rankfit_v`` : float
                Violation score (0–1, higher is better). When
                ``use_significance`` is True this counts statistically
                supported local violations, plus any raw
                violation magnitudes penalized after a significant global
                adverse-trend test. Treat it as a diagnostic, not a universal
                deployment threshold.
            ``rankfit_v_raw`` : float
                Violation score over ALL observed violations, ignoring
                significance. This removes the score's dependence on how
                much evidence you have to *confirm* violations — but note
                that observed bin rates are themselves noisier at small
                sample sizes, which biases this score downward (noise
                creates spurious violations). Neither score is directly
                comparable across datasets of very different sizes; for fair
                comparisons, ensure comparable events per bin on both sides.
                Equals ``rankfit_v`` when ``use_significance`` is False.
            ``rankfit_t`` : float
                Trend score (0–1, higher is better). Never
                significance-filtered, but like any statistic of observed
                bin rates it degrades with sampling noise at small n.
            ``violations`` : list of Violation
                Adjacent violations used as locally confirmed findings:
                significant-only when ``use_significance`` is True, otherwise
                all raw violations. This remains separate from a significant
                global adverse trend, which does not make each adjacent pair
                individually significant.
            ``raw_violations`` : list of Violation
                Every observed adjacent rate increase.
            ``penalty_violations`` : list of Violation
                Violations whose magnitudes contribute to ``rankfit_v``. When
                ``global_inversion`` is True, all raw magnitudes are penalized,
                but they are not relabeled as locally significant.
            ``adverse_trend_p`` : float
                One-sided global linear-trend p-value that the event rate
                *increases* with bin index (ranking trends the wrong way).
            ``global_inversion`` : bool
                True when ``adverse_trend_p < alpha`` under significance mode.
                Note: this backstop targets *overall* inversions; a localized
                gradual inversion inside an otherwise-decreasing pattern can
                still go unconfirmed — cross-check ``rankfit_v_raw`` and
                RankFit-T.
            ``violation_details`` : pandas.DataFrame
                Every raw adjacent violation with columns ``bin_i, bin_j,
                rate_i, rate_j, magnitude, p_value, p_adjusted, significant``.
                ``p_adjusted`` is the Benjamini–Hochberg adjusted p-value,
                corrected across ALL ``n_bins - 1`` adjacent-pair tests (not
                just observed violations, which would bias the correction);
                ``significant`` thresholds the adjusted value when ``fdr=True``,
                otherwise the raw one.
            ``bin_stats`` : pandas.DataFrame
                Per-bin statistics with columns
                ``bin, actual_mean, actual_count, actual_pos, score_mean``.
            ``auc`` : float or None
                ROC-AUC score, or ``None`` if only one class is present.
            ``n_bins_effective`` : int
                Number of populated bins actually used (may be < ``n_bins`` if
                scores are tied).

        Raises
        ------
        ValueError
            If ``y_scores`` and ``y_true`` have different lengths, or if
            ``y_true`` contains values other than 0 and 1.
        """
        y_scores = np.asarray(y_scores, dtype=float)
        y_true = np.asarray(y_true, dtype=float)

        self._validate_inputs(y_scores, y_true)

        single_class = len(np.unique(y_true)) == 1
        if single_class:
            warnings.warn(
                "`y_true` contains only one outcome class. AUC is unavailable "
                "and the ranking diagnostics are indeterminate; use an "
                "evaluation sample containing both classes.",
                stacklevel=2,
            )

        df = pd.DataFrame({"score": y_scores, "actual": y_true})
        df["bin"] = self._assign_bins(df["score"])

        bin_stats = (
            df.groupby("bin")
            .agg(
                actual_mean=("actual", "mean"),
                actual_count=("actual", "count"),
                actual_pos=("actual", "sum"),
                score_mean=("score", "mean"),
            )
            .reset_index()
        )

        if len(bin_stats) < 2:
            raise ValueError(
                "Fewer than 2 populated bins were produced. This happens when "
                "scores are constant or nearly constant, so there is no ranking "
                "to assess. Check that `y_scores` actually varies."
            )

        event_rates = bin_stats["actual_mean"].values
        counts = bin_stats["actual_count"].values.astype(int)
        positives = bin_stats["actual_pos"].values.astype(int)
        negatives = counts - positives

        min_count = int(counts.min())
        # Power/noise is governed by the scarcer class WITHIN each bin —
        # a global rate hides event-starved bins in steep models.
        scarce_per_bin = np.minimum(positives, negatives)
        min_scarce = int(scarce_per_bin.min())
        if not single_class and (
            min_count < _MIN_BIN_COUNT or min_scarce < _MIN_SCARCE_EVENTS
        ):
            stats_txt = (
                f"Smallest bin holds {min_count} samples; the thinnest bin "
                f"has only {min_scarce} events of its scarcer class "
                f"({len(bin_stats)} bins)."
            )
            if self.use_significance:
                warnings.warn(
                    f"{stats_txt} Sparse or extreme bin counts can make "
                    f"adjacent comparisons unstable or insensitive, so real "
                    f"violations may go unconfirmed: a clean "
                    f"RankFit-V here is INCONCLUSIVE, not proof of clean "
                    f"ranking. Options: use fewer bins, gather more data, or "
                    f"read `rankfit_v_raw` for the unfiltered ranking pattern.",
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    f"{stats_txt} Sparse or extreme bin counts can make "
                    f"observed rates unstable, so RankFit-V may reflect "
                    f"sampling variation as well as real ranking failures. "
                    f"Options: use fewer bins or gather more data.",
                    stacklevel=2,
                )

        raw_violations = find_violations(event_rates)

        # Significance testing. The test family is ALL adjacent-bin
        # comparisons (k-1 one-sided tests), not just the pairs that happened
        # to show a rate increase — selecting the family after seeing the
        # data would make the FDR correction anti-conservative.
        n_pairs = len(event_rates) - 1
        all_pvals = np.array(
            [
                violation_pvalue(
                    positives[i], counts[i], positives[i + 1], counts[i + 1]
                )
                for i in range(n_pairs)
            ]
        )
        all_adj = benjamini_hochberg(all_pvals) if n_pairs else np.array([])

        details_rows = []
        for v in raw_violations:
            p_raw = float(all_pvals[v.bin_i])
            p_adj = float(all_adj[v.bin_i])
            p_eff = p_adj if self.fdr else p_raw
            details_rows.append(
                (
                    v.bin_i,
                    v.bin_j,
                    v.rate_i,
                    v.rate_j,
                    v.magnitude,
                    p_raw,
                    p_adj,
                    p_eff < self.alpha,
                )
            )
        violation_details = pd.DataFrame(
            details_rows,
            columns=[
                "bin_i",
                "bin_j",
                "rate_i",
                "rate_j",
                "magnitude",
                "p_value",
                "p_adjusted",
                "significant",
            ],
        )

        # Locally confirmed violations: significant-only when enabled.
        if self.use_significance:
            violations = [v for v, row in zip(raw_violations, details_rows) if row[7]]
        else:
            violations = raw_violations

        # Global adverse-trend backstop. Adjacent-pair tests have low power
        # against a GRADUAL inversion: nine small underpowered steps can add
        # up to a fully inverted ranking that no single pair confirms. A
        # global linear-trend test across all samples has high
        # power against exactly that. If the event rate significantly
        # INCREASES with bin index, the raw violations are collectively
        # penalized even where individually underpowered. This is evidence of
        # an overall adverse direction, not proof that every local pair differs.
        adverse_trend_p = self._adverse_trend_pvalue(df)
        global_inversion = self.use_significance and adverse_trend_p < self.alpha
        penalty_violations = raw_violations if global_inversion else violations

        auc = None
        if not single_class:
            auc = float(roc_auc_score(y_true, y_scores))

        results = {
            "rankfit_v": calculate_rankfit_v(event_rates, penalty_violations),
            "rankfit_v_raw": calculate_rankfit_v(event_rates, raw_violations),
            "rankfit_t": calculate_rankfit_t(event_rates),
            "violations": violations,
            "raw_violations": raw_violations,
            "penalty_violations": penalty_violations,
            "violation_details": violation_details,
            "adverse_trend_p": adverse_trend_p,
            "global_inversion": global_inversion,
            "bin_stats": bin_stats,
            "auc": auc,
            "n_bins_effective": len(bin_stats),
        }
        if self.action_fraction is not None:
            results.update(
                self._calculate_action_metrics(
                    y_scores=y_scores,
                    y_true=y_true,
                    bin_stats=bin_stats,
                    penalty_violations=penalty_violations,
                )
            )
        return results

    def _calculate_action_metrics(
        self,
        y_scores: npt.NDArray[np.float64],
        y_true: npt.NDArray[np.float64],
        bin_stats: pd.DataFrame,
        penalty_violations: Sequence[Any],
    ) -> Dict[str, Any]:
        """Calculate exact-capacity metrics and cutoff-focused diagnostics."""
        if self.action_fraction is None:  # pragma: no cover - internal guard
            return {}

        n_action = max(1, int(np.ceil(len(y_scores) * self.action_fraction)))
        order = np.argsort(-y_scores, kind="stable")
        selected = y_true[order[:n_action]]
        positives_total = float(y_true.sum())
        base_rate = float(y_true.mean())
        precision = float(selected.mean())
        recall = float(selected.sum() / positives_total) if positives_total else None
        lift = float(precision / base_rate) if base_rate > 0.0 else None
        cutoff_score = float(y_scores[order[n_action - 1]])
        cutoff_tied = bool(
            n_action < len(y_scores) and y_scores[order[n_action]] == cutoff_score
        )
        if cutoff_tied:
            warnings.warn(
                "The requested action cutoff falls inside a tied score group. "
                "Exact top-fraction metrics depend on how tied records are "
                "ordered; consider evaluating a tie-aware operational policy.",
                stacklevel=3,
            )

        counts = bin_stats["actual_count"].to_numpy(dtype=int)
        cumulative = np.cumsum(counts)
        action_last_bin = int(np.searchsorted(cumulative, n_action, side="left"))
        focus_last_bin = min(action_last_bin + 1, len(bin_stats) - 1)
        focus_rates = bin_stats.loc[:focus_last_bin, "actual_mean"].to_numpy(
            dtype=float
        )
        focused_violations = [
            v for v in penalty_violations if int(v.bin_i) < focus_last_bin
        ]

        return {
            "action_fraction": self.action_fraction,
            "action_count": n_action,
            "action_cutoff_score": cutoff_score,
            "action_cutoff_tied": cutoff_tied,
            "precision_at_action": precision,
            "recall_at_action": recall,
            "lift_at_action": lift,
            "action_rankfit_v": calculate_rankfit_v(focus_rates, focused_violations),
            "action_rankfit_t": calculate_rankfit_t(focus_rates),
            "action_violations": focused_violations,
            "action_bins_included": focus_last_bin + 1,
        }

    @staticmethod
    def _adverse_trend_pvalue(df: pd.DataFrame) -> float:
        """One-sided p-value that the event rate INCREASES with bin index
        (i.e. the ranking trends the wrong way), via the correlation between
        each sample's bin index and its outcome."""
        from scipy.stats import pearsonr

        bins_arr = df["bin"].to_numpy(dtype=float)
        y_arr = df["actual"].to_numpy(dtype=float)
        if np.std(y_arr) == 0.0 or np.std(bins_arr) == 0.0:
            return 1.0
        r, p_two = pearsonr(bins_arr, y_arr)
        if np.isnan(r):
            return 1.0
        return float(p_two / 2.0) if r > 0 else float(1.0 - p_two / 2.0)

    def plot_analysis(
        self,
        results: Mapping[str, Any],
        title: str = "Ranking Quality Analysis",
    ) -> matplotlib.figure.Figure:
        """
        Visualise ranking quality from ``calculate_metrics()`` output.

        Parameters
        ----------
        results : dict
            Output of ``calculate_metrics()``.
        title : str, optional
            Main chart title.

        Returns
        -------
        matplotlib.figure.Figure
        """
        return plot_ranking_analysis(
            results, auc_score=results.get("auc"), title=title, n_bins=self.n_bins
        )

    def summary(self, results: Mapping[str, Any]) -> str:
        """
        Return a human-readable summary string.

        Parameters
        ----------
        results : dict
            Output of ``calculate_metrics()``.

        Returns
        -------
        str
        """
        v = results["rankfit_v"]
        t = results["rankfit_t"]
        auc = results["auc"]
        n_v = len(results["violations"])
        n_eff = results.get("n_bins_effective", self.n_bins)
        n_raw = len(results.get("violation_details", results["violations"]))

        bins_line = f"  Bins        : {n_eff}"
        if n_eff != self.n_bins:
            bins_line += f"  (requested {self.n_bins}; reduced due to tied scores)"

        if self.use_significance:
            correction = ", BH-FDR" if self.fdr else ""
            significance_label = "BH-significant" if self.fdr else "significant"
            viol_line = (
                f"  Violations  : {n_v} {significance_label} "
                f"of {n_raw} raw  (alpha={self.alpha}{correction})"
            )
            if results.get("global_inversion"):
                viol_line += (
                    f"\n  WARNING     : global INVERTED trend "
                    f"(p={results['adverse_trend_p']:.2g}) — RankFit-V "
                    f"penalizes all raw magnitudes; they are not relabeled "
                    f"as locally significant"
                )
        else:
            viol_line = f"  Violations  : {n_v}"

        lines = [
            "=" * 45,
            "  RankFit Summary",
            "=" * 45,
        ]
        if auc is not None:
            lines.append(f"  AUC         : {auc:.4f}")
        lines.append(f"  RankFit-V   : {v:.4f}  ({self._v_label(v)})")
        v_raw = results.get("rankfit_v_raw")
        if v_raw is not None and abs(v_raw - v) > 1e-9:
            lines.append(
                f"  V (pattern) : {v_raw:.4f}  "
                f"(all observed violations, unfiltered)"
            )
        lines += [
            f"  RankFit-T   : {t:.4f}  ({self._t_label(t)})",
            viol_line,
            bins_line,
        ]
        if results.get("action_fraction") is not None:
            pct = 100.0 * results["action_fraction"]
            lift = results.get("lift_at_action")
            recall = results.get("recall_at_action")
            lift_txt = "N/A" if lift is None else f"{lift:.4f}"
            recall_txt = "N/A" if recall is None else f"{recall:.4f}"
            lines += [
                f"  Action area : top {pct:g}% ({results['action_count']} rows)",
                f"  Precision   : {results['precision_at_action']:.4f}",
                f"  Recall      : {recall_txt}",
                f"  Lift        : {lift_txt}",
                f"  Action V    : {results['action_rankfit_v']:.4f}",
                f"  Action T    : {results['action_rankfit_t']:.4f}",
            ]
        lines.append("=" * 45)
        if n_v:
            lines.append("  Violation details:")
            details = results.get("violation_details")
            pmap = {}
            if details is not None and len(details):
                pmap = {
                    (int(r.bin_i), int(r.bin_j)): r.p_value
                    for r in details.itertuples()
                }
            for b_i, b_j, r_i, r_j, mag in results["violations"]:
                p = pmap.get((int(b_i), int(b_j)))
                ptxt = f", p={p:.3g}" if p is not None else ""
                lines.append(
                    f"    Bin {b_i} -> Bin {b_j} : "
                    f"{r_i:.4f} -> {r_j:.4f}  (magnitude {mag:.4f}{ptxt})"
                )
            lines.append("=" * 45)
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _assign_bins(self, scores: pd.Series) -> pd.Series:
        """Assign quantile bins; fall back to equal-width on heavy ties."""
        try:
            bins = pd.qcut(scores, q=self.n_bins, labels=False, duplicates="drop")
            n_produced = int(bins.nunique(dropna=True))
            if n_produced < self.n_bins:
                warnings.warn(
                    f"Requested n_bins={self.n_bins} but only {n_produced} "
                    f"distinct quantile bins could be formed because of tied "
                    f"scores. Results are reported over {n_produced} bins.",
                    stacklevel=3,
                )
        except ValueError:
            warnings.warn(
                "Quantile binning failed (scores are too heavily tied); "
                "falling back to equal-width bins. These are no longer "
                "equal-frequency segments, so bin sizes may be very uneven. "
                "For models with discrete scores, consider using fewer bins.",
                stacklevel=3,
            )
            bins = pd.cut(scores, bins=self.n_bins, labels=False, include_lowest=True)

        # Reverse so that bin 0 = highest scores (most predictive segment)
        return bins.max() - bins

    @staticmethod
    def _validate_inputs(
        y_scores: npt.NDArray[np.float64],
        y_true: npt.NDArray[np.float64],
    ) -> None:
        if y_scores.ndim != 1 or y_true.ndim != 1:
            raise ValueError("`y_scores` and `y_true` must be one-dimensional.")
        if y_scores.size == 0:
            raise ValueError("`y_scores` and `y_true` must not be empty.")
        if len(y_scores) != len(y_true):
            raise ValueError(
                f"`y_scores` and `y_true` must have the same length "
                f"(got {len(y_scores)} and {len(y_true)})."
            )
        if not np.isfinite(y_scores).all():
            raise ValueError("`y_scores` must contain only finite values.")
        if not np.isfinite(y_true).all():
            raise ValueError("`y_true` must contain only finite values.")
        unique = np.unique(y_true)
        if not np.all(np.isin(unique, [0, 1])):
            raise ValueError("`y_true` must contain only binary labels (0 and 1).")

    @staticmethod
    def _v_label(score: float) -> str:
        if score >= 0.95:
            return "No or minimal confirmed penalty"
        if score >= 0.80:
            return "Small confirmed penalty"
        if score >= 0.60:
            return "Moderate confirmed penalty"
        return "Large confirmed penalty"

    @staticmethod
    def _t_label(score: float) -> str:
        if score >= 0.95:
            return "Very strong decreasing trend"
        if score >= 0.80:
            return "Strong decreasing trend"
        if score >= 0.60:
            return "Weak decreasing trend"
        return "Flat, irregular, or adverse trend"

    def compare_granularities(
        self,
        y_scores: npt.ArrayLike,
        y_true: npt.ArrayLike,
        bins: Sequence[int] = (5, 10, 20, 100),
        title: str = "RankFit Across Granularities",
    ) -> Tuple[List[Dict[str, Any]], matplotlib.figure.Figure]:
        """
        Run RankFit at multiple bin sizes and compare the results.

        This is the recommended diagnostic workflow for high-stakes models.
        Coarser bins (e.g. quintiles) can smooth over violations that only
        become visible at finer granularity (e.g. percentiles). Running
        across multiple bin sizes reveals whether violations are localised
        or structural.

        Parameters
        ----------
        y_scores : array-like of shape (n_samples,)
            Model prediction scores or probabilities.
        y_true : array-like of shape (n_samples,)
            Ground-truth binary labels (0 or 1).
        bins : sequence of int, default=(5, 10, 20, 100)
            Bin counts to evaluate. Each must be >= 2.
        title : str, optional
            Main chart title.

        Returns
        -------
        comparison : list of dict
            One entry per bin size, each containing:
            ``n_bins, rankfit_v, rankfit_t, violations, bin_stats, auc``.
        fig : matplotlib.figure.Figure
            Side-by-side visualisation across all granularities.

        Examples
        --------
        >>> import numpy as np
        >>> rng = np.random.default_rng(7)
        >>> y_scores = rng.random(2000)
        >>> y_true = (rng.random(2000) < (0.05 + 0.2 * y_scores)).astype(int)
        >>> analyzer = RankFitAnalyzer()
        >>> comparison, fig = analyzer.compare_granularities(
        ...     y_scores, y_true, bins=[5, 10]
        ... )
        >>> [row["n_bins"] for row in comparison]
        [5, 10]
        >>> fig is not None
        True
        """
        bins = list(bins)
        if len(bins) < 2:
            raise ValueError("`bins` must contain at least 2 values to compare.")
        if any(b < 2 for b in bins):
            raise ValueError("All values in `bins` must be >= 2.")

        y_scores = np.asarray(y_scores, dtype=float)
        y_true = np.asarray(y_true, dtype=float)
        self._validate_inputs(y_scores, y_true)

        comparison = []
        for n in sorted(bins):
            tmp = RankFitAnalyzer(
                n_bins=n,
                use_significance=self.use_significance,
                alpha=self.alpha,
                fdr=self.fdr,
                action_fraction=self.action_fraction,
            )
            results = tmp.calculate_metrics(y_scores, y_true)
            results["n_bins"] = n
            comparison.append(results)

        fig = plot_granularity_comparison(comparison, title=title)
        return comparison, fig

    def compare_models(
        self,
        model_scores: Mapping[str, npt.ArrayLike],
        y_true: npt.ArrayLike,
        action_fraction: Optional[float] = None,
    ) -> pd.DataFrame:
        """Evaluate and rank multiple models at an operational capacity.

        Models are ordered first by lift at the action fraction, then by
        focused RankFit-V, and finally by focused RankFit-T. This keeps the
        business outcome primary while using RankFit as a diagnostic
        tie-breaker rather than an opaque composite.

        Parameters
        ----------
        model_scores : mapping of str to array-like
            Model names mapped to prediction scores for the same observations.
        y_true : array-like of shape (n_samples,)
            Ground-truth binary labels shared by all models.
        action_fraction : float, optional
            Operational capacity. Defaults to the analyzer's configured
            ``action_fraction``.

        Returns
        -------
        pandas.DataFrame
            One row per model, ranked by ``lift_at_action`` and then
            ``action_rankfit_v`` and ``action_rankfit_t`` (all descending).
        """
        if not model_scores:
            raise ValueError("`model_scores` must contain at least one model.")
        fraction = self.action_fraction if action_fraction is None else action_fraction
        if fraction is None:
            raise ValueError(
                "Set `action_fraction` on the analyzer or pass it to "
                "`compare_models`."
            )
        if not (0.0 < float(fraction) < 1.0):
            raise ValueError("`action_fraction` must be between 0 and 1.")

        rows = []
        for model_name, scores in model_scores.items():
            analyzer = RankFitAnalyzer(
                n_bins=self.n_bins,
                use_significance=self.use_significance,
                alpha=self.alpha,
                fdr=self.fdr,
                action_fraction=float(fraction),
            )
            result = analyzer.calculate_metrics(scores, y_true)
            rows.append(
                {
                    "model": str(model_name),
                    "auc": result["auc"],
                    "precision_at_action": result["precision_at_action"],
                    "recall_at_action": result["recall_at_action"],
                    "lift_at_action": result["lift_at_action"],
                    "action_rankfit_v": result["action_rankfit_v"],
                    "action_rankfit_t": result["action_rankfit_t"],
                    "action_violations": len(result["action_violations"]),
                    "rankfit_v": result["rankfit_v"],
                    "rankfit_t": result["rankfit_t"],
                    "confirmed_violations": len(result["violations"]),
                }
            )

        comparison = pd.DataFrame(rows).sort_values(
            ["lift_at_action", "action_rankfit_v", "action_rankfit_t"],
            ascending=[False, False, False],
            na_position="last",
            kind="stable",
        )
        comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
        return comparison.reset_index(drop=True)
