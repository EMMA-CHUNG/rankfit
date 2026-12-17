"""Descriptive batch review of binary lift charts."""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .analyzer import RankFitAnalyzer
from .capacity import _expand_capacity, _plan

_ORDER = {"error": 0, "warning": 1, "flag": 2, "check": 3, "ok": 4}
_FIELDS = (
    "auc rows events event_rate top_lift top_bin_fraction n_bins_effective "
    "min_class_count_per_bin rankfit_v rankfit_t n_bumps max_bump_pp "
    "violation_penalty"
).split()


def screen(
    charts,
    n_bins=10,
    *,
    priority_bins=2,
    min_bump_pp=0.0,
    action_fractions=None,
    capacity_weights=None,
    capacity_detail=False,
):
    """Review named (scores, binary outcomes) pairs using observed rates.

    Only AUC > 0.5 qualifies for review. No minimum lift or significance test.
    A rise from bin i to i+1 receives priority when i <= priority_bins
    (one-based). Set priority_bins=0 to give all rises the same priority.
    min_bump_pp is the minimum positive increase in percentage points for
    review. Counts, the largest bump and V/T always use the unfiltered data.

    Pass fractions in (0, 1] or a mapping of fractions to probabilities.
    capacity_detail=True returns one row per model and capacity. Warnings
    and errors stay visible without a ranking or capacity recommendation.
    """
    if not charts:
        raise ValueError("Provide at least one chart")
    if (
        isinstance(priority_bins, bool)
        or not isinstance(priority_bins, (int, np.integer))
        or priority_bins < 0
    ):
        raise ValueError("priority_bins must be a nonnegative integer")
    if not 0 <= min_bump_pp <= 100:
        raise ValueError("min_bump_pp must be between 0 and 100")
    plan = _plan(action_fractions, capacity_weights)
    if capacity_detail and not plan:
        raise ValueError("capacity_detail requires fractions or weights")
    pairs = {str(name): pair for name, pair in charts.items()}
    if len(pairs) != len(charts):
        raise ValueError("Chart names must be unique after string conversion")
    analyzer = RankFitAnalyzer(n_bins=n_bins, use_significance=False)
    rows = [
        _screen_one(name, pair, analyzer, priority_bins, min_bump_pp)
        for name, pair in pairs.items()
    ]
    table = pd.DataFrame(rows)
    table["_order"] = table.status.map(_ORDER)
    table = table.sort_values(
        ["_order", "max_bump_pp"], ascending=[True, False], kind="stable"
    ).drop(columns="_order")
    table = table.reset_index(drop=True)
    if plan:
        return _expand_capacity(table, pairs, plan, capacity_detail)
    return table


def _screen_one(name, pair, analyzer, priority, threshold):
    row = dict(chart=name, status="error", reason="", notes="", sparse_bins=None)
    row.update(dict.fromkeys(_FIELDS, np.nan))
    try:
        scores, y = pair
        scores = np.asarray(scores, dtype=float)
        y = np.asarray(y, dtype=float)
        analyzer._validate_inputs(scores, y)
        row.update(rows=len(y), events=int(y.sum()), event_rate=float(y.mean()))
        if y.min() == y.max():
            row.update(status="warning", reason="AUC unavailable (one outcome class)")
            return row
        auc = float(roc_auc_score(y, scores))
        row["auc"] = auc
        if auc <= 0.5:
            relation = "below" if auc < 0.5 else "equal to"
            msg = f"Check the model. AUC is {relation} 0.5. Ranking skipped."
            if scores.min() == scores.max():
                msg += " All scores are identical."
            row.update(status="warning", reason=msg)
            return row
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = analyzer.calculate_metrics(scores, y)
    except (TypeError, ValueError, OverflowError) as exc:
        row["reason"] = str(exc)
        return row
    stats = result["bin_stats"]
    counts = stats.actual_count.to_numpy()
    pos = stats.actual_pos.to_numpy()
    bumps = result["raw_violations"]
    row.update(
        sparse_bins=result["sparse_bins"],
        notes=" | ".join(str(w.message) for w in caught),
        top_lift=float(stats.actual_mean.iloc[0] / y.mean()),
        top_bin_fraction=float(counts[0] / len(y)),
        n_bins_effective=len(stats),
        min_class_count_per_bin=int(np.minimum(pos, counts - pos).min()),
        rankfit_v=result["rankfit_v"],
        rankfit_t=result["rankfit_t"],
        violation_penalty=1 - result["rankfit_v"],
        n_bumps=len(bumps),
        max_bump_pp=max((100 * v.magnitude for v in bumps), default=0.0),
    )
    review = [v for v in bumps if round(100 * v.magnitude, 12) >= threshold]
    review.sort(key=lambda v: (v.bin_i >= priority, -v.magnitude))
    if not review:
        row["status"] = "ok"
        return row
    row["status"] = "flag" if review[0].bin_i < priority else "check"
    row["reason"] = " | ".join(
        f"bin {v.bin_j + 1} above bin {v.bin_i + 1} "
        f"({v.rate_i:.2%} to {v.rate_j:.2%}, +{100 * v.magnitude:.4g} pp)"
        for v in review
    )
    return row
