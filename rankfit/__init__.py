"""
RankFit: Segment-level ranking quality metrics for machine learning models.

RankFit evaluates whether a model produces logically ordered, monotonic rankings
when predictions are grouped into operational segments such as deciles or quintiles.
It complements AUC by detecting local risk-ranking failures that AUC can miss.

Metrics
-------
RankFit-V : Violation score (0–1). The share of the chart's movement that
            goes the right way: falls / (falls + rises) in event rate,
            walking down the bins. Higher is better. 1.0 = no rises.

RankFit-T : Trend score (0–1). How consistently the bins are ordered, using a
            weighted Kendall's tau in which pairs near the top count most.
            Higher is better. 1.0 = perfectly decreasing trend.

Quick start
-----------
>>> import numpy as np
>>> from rankfit import RankFitAnalyzer
>>> y_scores = np.linspace(1.0, 0.0, 200)
>>> y_true = np.r_[np.tile([1, 0], 50), np.tile([1, 0, 0, 0, 0], 20)]
>>> analyzer = RankFitAnalyzer(n_bins=2, use_significance=False)
>>> results = analyzer.calculate_metrics(y_scores, y_true)
>>> results["rankfit_v"]
1.0
>>> results["rankfit_t"]
1.0
"""

from .analyzer import RankFitAnalyzer
from .metrics import (
    Violation,
    benjamini_hochberg,
    calculate_rankfit_t,
    calculate_rankfit_v,
    find_violations,
    violation_pvalue,
)
from .screen import screen
from .visualization import plot_granularity_comparison, plot_ranking_analysis

__version__ = "0.5.0"
__author__ = "Emma Chung"
__email__ = "hsiaoyin.chung@gmail.com"
__license__ = "MIT"

__all__ = [
    "RankFitAnalyzer",
    "screen",
    "calculate_rankfit_v",
    "calculate_rankfit_t",
    "find_violations",
    "violation_pvalue",
    "benjamini_hochberg",
    "Violation",
    "plot_ranking_analysis",
    "plot_granularity_comparison",
]
