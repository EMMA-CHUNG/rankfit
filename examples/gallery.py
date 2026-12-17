"""Write an interactive lift chart gallery for every model.

Run with python examples/gallery.py after installing RankFit. It writes
gallery.html, a single self-contained file built from
gallery_template.html: one card per model with its lift
chart and metrics, multi-key sorting, filters, a table view and a trade-off
scatter plot. Replace demo_charts() with your own {label: (scores, y)} mapping.
"""

import json
import math
import warnings
from html import escape
from pathlib import Path

import numpy as np

from rankfit import RankFitAnalyzer, screen


def _number(value, digits=6):
    """JSON-safe float: NaN and infinities become None."""
    if value is None:
        return None
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def _suffix(fraction):
    return f"{fraction * 100:g}pct"


def gallery_report(
    charts,
    output="gallery.html",
    n_bins=10,
    *,
    capacity_weights=None,
    action_fractions=None,
    title="Lift chart gallery",
    **rules,
):
    """Write gallery.html with every chart and return the screening table."""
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
        y = np.asarray(y, dtype=float)
        model = {
            "name": row["chart"],
            "status": row["status"],
            "reason": row["reason"] or "",
            "notes": row["notes"] or "",
            "auc": _number(row.get("auc")),
            "expected": _number(row.get("expected_events")),
            "v": _number(row.get("rankfit_v")),
            "t": _number(row.get("rankfit_t")),
            "max_bump_pp": _number(row.get("max_bump_pp")),
            "n_bumps": _number(row.get("n_bumps")),
            "events": {},
            "lift": {},
            "bins": [],
            "first_rise": None,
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
        models.append(model)

    first = next((charts[m["name"]] for m in models), None)
    meta = {
        "title": title,
        "n_bins": n_bins,
        "cutoffs": cutoffs,
        "weights": (
            {str(k): v for k, v in capacity_weights.items()}
            if capacity_weights
            else None
        ),
        "rows": int(len(first[1])) if first is not None else 0,
        "base_rate": _number(np.mean(first[1])) if first is not None else None,
        "priority_bins": rules.get("priority_bins", 2),
    }
    payload = json.dumps({"meta": meta, "models": models}, allow_nan=False)
    template = Path(__file__).with_name("gallery_template.html").read_text("utf-8")
    html = template.replace("__TITLE__", escape(title)).replace(
        "__DATA__", payload.replace("</", "<\\/")
    )
    Path(output).write_text(html, encoding="utf-8")
    return report


def demo_charts(n_models=100, members=10_000, churn=0.02, seed=7):
    """Synthetic decile profiles, sampled with noise. Not real models."""
    rng = np.random.default_rng(seed)
    per_bin = members // 10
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
        rates = profile / profile.mean() * churn
        counts = rng.binomial(per_bin, np.clip(rates, 0, 1))
        y = np.zeros(members, dtype=int)
        for b, count in enumerate(counts):
            y[b * per_bin + rng.choice(per_bin, count, replace=False)] = 1
        scores = np.arange(members, 0, -1, dtype=float)
        charts[f"M{k:03d}"] = (scores, y)
    scores, y = charts["M099"]
    charts["M099"] = (scores[::-1].copy(), y)  # reversed score direction
    return charts


if __name__ == "__main__":
    result = gallery_report(demo_charts(), capacity_weights={0.10: 0.30, 0.20: 0.70})
    print(f"Wrote gallery.html with {len(result)} models")
    print(result.status.value_counts().to_string())
