"""Run with python examples/review.py after installing RankFit."""

import base64
import io
import warnings
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rankfit import RankFitAnalyzer, screen


def review_report(charts, output="review.html", n_bins=10, **rules):
    """Write a standalone HTML review queue. Return all screening results."""
    charts = {str(k): v for k, v in charts.items()}
    results = screen(charts, n_bins=n_bins, **rules)
    unique = results.drop_duplicates("chart")
    queue = unique.loc[unique.status != "ok"]
    analyzer = RankFitAnalyzer(n_bins=n_bins, use_significance=False)
    parts = [
        '<!doctype html><meta charset="utf-8"><title>Lift chart review</title>',
        "<style>body{font:17px system-ui;max-width:1050px;margin:3em auto;"
        "color:#17344a}img{width:100%}h2{border-top:1px solid #ccc;"
        "padding-top:1em}strong{color:#9a421b}</style>",
        "<h1>Lift chart review</h1>",
        f"<p>{len(queue)} of {len(unique)} charts need attention.</p>",
    ]
    for row in queue.itertuples():
        parts.append(f"<h2>{escape(row.chart)} · {row.status}</h2>")
        parts.append(f"<strong>{escape(row.reason)}</strong>")
        if row.notes:
            parts.append(f"<p>{escape(row.notes)}</p>")
        if row.status not in ("flag", "check"):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # Already in notes
            metrics = analyzer.calculate_metrics(*charts[row.chart])
        fig = analyzer.plot_analysis(metrics, title=row.chart)
        try:
            data = io.BytesIO()
            fig.savefig(data, format="png", bbox_inches="tight")
            encoded = base64.b64encode(data.getvalue()).decode("ascii")
            parts.append(f'<img alt="Ranking analysis" src="data:image/png;base64,{encoded}">')
        finally:
            plt.close(fig)
    Path(output).write_text("\n".join(parts), encoding="utf-8")
    return results


def demo_charts():
    """Synthetic outreach response counts per decile, highest scores first."""
    def chart(counts, size=1000):
        scores = np.arange(size * len(counts))[::-1]
        y = np.concatenate([np.arange(size) < count for count in counts])
        return scores, y.astype(int)

    return {
        "Smooth": chart([150, 130, 110, 90, 80, 70, 60, 50, 40, 30]),
        "Local increase": chart([150, 50, 140, 90, 80, 70, 60, 50, 40, 30]),
        "Later increase": chart([180, 130, 100, 90, 70, 80, 60, 50, 40, 30]),
        "Small cohort": chart([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], 50),
        "Constant scores": (np.ones(100), np.arange(100) % 2),
    }


if __name__ == "__main__":
    print(review_report(demo_charts())[["chart", "status", "reason"]].to_string(index=False))
