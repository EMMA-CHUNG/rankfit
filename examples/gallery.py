"""Write an interactive lift chart gallery for every model.

Run with python examples/gallery.py after installing RankFit. It writes
gallery.html, a single self-contained file built from
gallery_template.html: one card per model with its lift
chart and metrics, multi-key sorting, filters, a table view and a trade-off
scatter plot. Replace demo_charts() with your own {label: (scores, y)} mapping.

The cutoffs and weights you pass are only the starting scenario. In the page,
change where campaigns stop and every count, sort and chart updates. What-if
cutoffs use a 0.5% grid of the list.

Classification metrics (PPV, NPV, sensitivity, specificity, F1, balanced
accuracy, MCC, accuracy) treat the top X% of scores as predicted events, with
X chosen in the page. PR-AUC is scikit-learn's average precision.
"""

import json
import math
import warnings
from html import escape
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from rankfit import RankFitAnalyzer, screen


def _number(value, digits=6):
    """JSON-safe float: NaN and infinities become None."""
    if value is None:
        return None
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def _suffix(fraction):
    return f"{fraction * 100:g}pct"


GRID = 200  # cumulative counts every 0.5% of the list, for what-if cutoffs

CARD_METRICS = {
    "expected",
    "worst",
    "ev",
    "lift",
    "lost",
    "ppv",
    "npv",
    "sens",
    "spec",
    "f1",
    "bacc",
    "mcc",
    "acc",
    "prauc",
    "auc",
    "v",
    "t",
    "bump",
    "first",
}


def _capture_curve(scores, y):
    """Events among the top ceil(n * g / GRID) scores for g = 1..GRID.

    Uses the same stable highest-first order as RankFit's capacity counts.
    """
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    cumulative = np.asarray(y, dtype=int)[order].cumsum()
    n = len(cumulative)
    ks = [-(-n * g // GRID) for g in range(1, GRID + 1)]
    return [int(cumulative[k - 1]) for k in ks]


def gallery_report(
    charts,
    output="gallery.html",
    n_bins=10,
    *,
    capacity_weights=None,
    action_fractions=None,
    title="Lift chart gallery",
    card_metrics=None,
    extra_cutoff=None,
    **rules,
):
    """Write gallery.html with every chart and return the screening table.

    card_metrics sets what each card shows by default, for example
    ["expected", "ppv", "f1", "auc", "v", "t"]. Per-stop types (ev, lift, lost,
    ppv, npv, sens, spec, f1, bacc, mcc, acc) show one value at every campaign stop,
    in a small table with one column per stop. "lost" (potential additional
    churners) is off by default; it sizes a ranking problem from observed
    outcomes and is not meant for comparing models.
    extra_cutoff adds one more cutoff, such as 0.05, for the per-stop metrics
    without making it a campaign stop. Viewers can change both in the page,
    and their browser remembers their choices.
    """
    if card_metrics is not None:
        unknown = sorted(set(card_metrics) - CARD_METRICS)
        if unknown:
            raise ValueError(
                f"Unknown card_metrics {unknown}; choose from {sorted(CARD_METRICS)}"
            )
        card_metrics = list(card_metrics)
    if extra_cutoff is not None and not 0 < extra_cutoff <= 1:
        raise ValueError("extra_cutoff must be a fraction in (0, 1]")
    charts = {str(k): v for k, v in charts.items()}
    if capacity_weights is None and action_fractions is None:
        action_fractions = [0.10, 0.20]
    report = screen(
        charts,
        n_bins=n_bins,
        capacity_weights=capacity_weights,
        action_fractions=action_fractions,
        **rules,
    )
    cutoffs = sorted(capacity_weights or action_fractions)
    analyzer = RankFitAnalyzer(n_bins=n_bins, use_significance=False)

    models = []
    for row in report.to_dict("records"):
        scores, y = charts[row["chart"]]
        try:
            y = np.asarray(y, dtype=float)
        except (TypeError, ValueError):  # Reported as an error row by screen()
            y = np.array([], dtype=float)
        model = {
            "name": row["chart"],
            "status": row["status"],
            "reason": row["reason"] or "",
            "notes": row["notes"] or "",
            "auc": _number(row.get("auc")),
            "prauc": None,
            "expected": _number(row.get("expected_events")),
            "v": _number(row.get("rankfit_v")),
            "t": _number(row.get("rankfit_t")),
            "max_bump_pp": _number(row.get("max_bump_pp")),
            "n_bumps": _number(row.get("n_bumps")),
            "events": {},
            "lift": {},
            "bins": [],
            "first_rise": None,
            "n": int(len(y)),
            "total": int(y.sum()) if np.isfinite(y).all() else None,
            "curve": None,
        }
        base_rate = float(y.mean()) if len(y) else 0.0
        for c in cutoffs:
            events = _number(row.get(f"events_at_{_suffix(c)}"))
            selected = _number(row.get(f"selected_at_{_suffix(c)}"))
            model["events"][str(c)] = events
            if events is not None and selected and base_rate:
                model["lift"][str(c)] = _number(events / (selected * base_rate))
            else:
                model["lift"][str(c)] = None
        if row["status"] in ("flag", "check", "ok"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # Already in notes
                metrics = analyzer.calculate_metrics(scores, y)
            stats = metrics["bin_stats"]
            rises = {v.bin_j for v in metrics["raw_violations"]}
            model["bins"] = [
                {
                    "lift": _number(rate / base_rate),
                    "rate": _number(rate),
                    "n": int(count),
                    "events": int(pos),
                    "rise": i in rises,
                }
                for i, (rate, count, pos) in enumerate(
                    zip(stats.actual_mean, stats.actual_count, stats.actual_pos)
                )
            ]
            if metrics["raw_violations"]:
                first_rise = min(v.bin_i for v in metrics["raw_violations"])
                model["first_rise"] = first_rise + 1
            model["curve"] = _capture_curve(scores, y)
            pr_auc = average_precision_score(y, np.asarray(scores, dtype=float))
            model["prauc"] = _number(pr_auc)
        models.append(model)

    usable = [m for m in models if m["curve"]]
    same_outcomes = True
    if len({(m["n"], m["total"]) for m in usable}) > 1:
        same_outcomes = False
        warnings.warn(
            "Models have different numbers of members or events, so they were not "
            "scored on the same validation set. Event counts are not comparable "
            "across them; compare rates instead or rebuild on one shared set.",
            stacklevel=2,
        )
    elif usable:
        # Same totals can still hide a different row order or different members.
        ref = np.asarray(charts[usable[0]["name"]][1], dtype=float)
        if any(
            not np.array_equal(ref, np.asarray(charts[m["name"]][1], dtype=float))
            for m in usable[1:]
        ):
            same_outcomes = False
            warnings.warn(
                "Models have the same totals but their outcomes differ row by row, "
                "so rows may not be the same members in the same order. Pass one "
                "shared outcome array, aligned with every model's scores.",
                stacklevel=2,
            )
    first = usable[0] if usable else None
    meta = {
        "title": title,
        "n_bins": n_bins,
        "cutoffs": cutoffs,
        "weights": (
            {str(k): v for k, v in capacity_weights.items()}
            if capacity_weights
            else None
        ),
        "rows": first["n"] if first else 0,
        "base_rate": _number(first["total"] / first["n"]) if first else None,
        "priority_bins": rules.get("priority_bins", 2),
        "grid": GRID,
        "same_outcomes": same_outcomes,
        "card_metrics": card_metrics,
        "extra_cutoff": extra_cutoff,
    }
    payload = json.dumps({"meta": meta, "models": models}, allow_nan=False)
    template = Path(__file__).with_name("gallery_template.html").read_text("utf-8")
    html = template.replace("__TITLE__", escape(title)).replace(
        "__DATA__", payload.replace("</", "<\\/")
    )
    Path(output).write_text(html, encoding="utf-8")
    return report


def demo_charts(n_models=100, members=10_000, churn=0.02, seed=7):
    """Synthetic models that rank one shared validation set. Not real models.

    Every model scores the same members with the same outcomes, as competing
    models on one validation cohort would. Each model's ranking follows a
    decile profile with sampling noise.
    """
    rng = np.random.default_rng(seed)
    per_bin = members // 10
    y = (rng.random(members) < churn).astype(int)  # one shared outcome vector
    churners, stayers = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    charts = {}
    for k in range(n_models):
        steep = rng.uniform(0.15, 0.55)
        profile = np.exp(-steep * np.arange(10))
        kind = k % 10
        if kind in (0, 4):  # early reversal: best group second
            profile[[0, 1]] = profile[[1, 0]]
        elif kind == 2:  # reversal between bins 2 and 3
            profile[[1, 2]] = profile[[2, 1]]
        elif kind == 6:  # later reversal
            profile[[4, 5]] = profile[[5, 4]] * [1.0, 1.25]
        elif kind == 8:  # weak, nearly flat model
            profile = 1 + 0.15 * np.exp(-0.3 * np.arange(10))
        # How this model spreads the shared churners over its deciles.
        counts = rng.multinomial(len(churners), profile / profile.sum())
        while counts.max() > per_bin:  # keep every decile within its size
            over = counts.argmax()
            counts[over] -= 1
            counts[counts.argmin()] += 1
        c_order, s_order = rng.permutation(churners), rng.permutation(stayers)
        ranked, ci, si = [], 0, 0
        for count in counts:
            members_in_bin = np.concatenate(
                [c_order[ci : ci + count], s_order[si : si + per_bin - count]]
            )
            ranked.append(rng.permutation(members_in_bin))
            ci, si = ci + count, si + per_bin - count
        scores = np.empty(members, dtype=float)
        scores[np.concatenate(ranked)] = np.arange(members, 0, -1)
        charts[f"M{k:03d}"] = (scores, y)
    scores, _ = charts["M099"]
    charts["M099"] = (-scores, y)  # reversed score direction
    return charts


if __name__ == "__main__":
    result = gallery_report(demo_charts(), capacity_weights={0.10: 0.30, 0.20: 0.70})
    print(f"Wrote gallery.html with {len(result)} models")
    print(result.status.value_counts().to_string())
