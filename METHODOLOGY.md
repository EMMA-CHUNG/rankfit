# How the screen works

Only ROC-AUC above 0.5 is eligible. A lower value alone cannot establish
reversed ranking. A single outcome class makes AUC unavailable.

Group scores by quantile (10 bins by default), highest first. Ties may
reduce the number of populated bins. Compare adjacent observed event
rates. A rise from bin i to i+1 with i at most priority_bins gets priority
(default 2). Later rises get check. A flat pair contributes no rise.
Sparse means any bin has fewer than 30 rows or fewer than 5 of either
class. A zero-event tail can occur in a good ranking. Sparse counts
alone never change the status.

- n_bumps counts adjacent rises. max_bump_pp measures the largest in percentage points.
- RankFit-V is max(0, 1 − sum of positive rises / range of bin rates).
  Flat rates give V = 1. A narrow range can amplify small changes.
- RankFit-T is (1 + Kendall tau-b) / 2 for descending bin priority and
  observed event rates. Flat rates give T = 0.5. T measures ordering,
  regardless of whether the decline is linear.

These are descriptive summaries. Sampling noise can create rises.
No statistical testing runs in screen(). RankFitAnalyzer has an optional
use_significance=True mode for separate analyses.

Capacity uses the first ceiling(n × fraction) rows after stable descending
sort. Expected events are the sum of observed counts times scenario
probabilities. They measure historical coverage, not causal impact.
