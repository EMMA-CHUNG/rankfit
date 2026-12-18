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
- RankFit-V is falls / (falls + rises): walking down the bins, the share of
  all movement in event rate that goes the right way. 1 means no rises, 0.5
  as much rising as falling, 0 only rises. Flat rates have no movement and
  give V = 1; T reports their missing trend. Because it is a share of
  movement rather than a penalty against the rate range, V does not pile up
  to 0 when many fine bins each add sampling noise, so it stays usable at
  50 or 100 bins. Very thin bins still make every score noisy. V weighs
  every step equally by position: it penalizes an upward movement wherever
  it occurs, in proportion to its size. Rises near the top often weigh more
  only because event rates, and so movements, tend to be larger there.
- RankFit-T is (1 + weighted Kendall tau) / 2 between bin position and
  observed event rate, with pairs near the top counting most. Importance is
  fixed by bin position, not by the observed rates: bin k has weight 1/k and
  each pair of bins the sum of its two weights (scipy.stats.weightedtau with
  rank set to the bin position). A swap between bins 1 and 2 therefore
  lowers T far more than the same swap between the last two bins. Ties count
  as neither in order nor out of order. Flat rates give T = 0.5. T measures
  ordering, regardless of whether the decline is linear. In simulations the
  top weighting detected early reversals much better than the unweighted
  tau at 10 to 100 bins, at the cost of reacting less to reversals deep in
  the list.

These are descriptive summaries. Sampling noise can create rises.
No statistical testing runs in screen(). RankFitAnalyzer has an optional
use_significance=True mode for separate analyses.

Capacity uses the first ceiling(n × fraction) rows after stable descending
sort. Expected events are the sum of observed counts times scenario
probabilities. They measure historical coverage, not causal impact.
