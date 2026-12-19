# Changelog

## [0.5.1] - 2026-12-19

- Gallery cards show churners reached, precision and F1 in a small table
  with one column per campaign stop, and a one-line plain-language reason,
  such as "Churn rate rises from decile 5 to 6, outside planned outreach
  capacity (top 20%)". The detailed reason stays in the tooltip.
- "Churners lost to ordering" is renamed "Potential additional churners"
  and is no longer on the cards by default. It remains in the table view,
  the sort and filter menus and the Card metrics menu, with a note that
  it comes from observed outcomes and is not for comparing models.

## [0.5.0] - 2026-12-18

- Added `examples/gallery.py`: an interactive HTML gallery of every model's
  lift chart in one self-contained file. Sort by up to three metrics,
  filter, switch to a table, and compare models on a trade-off plot that
  marks the frontier. Set where campaigns stop and how often; churners
  reached, a break-even between two models, a recommended model with its
  reasons, churners lost to ordering at each stop, and PPV, NPV,
  sensitivity, specificity, F1, balanced accuracy, MCC and accuracy at
  every stop update in the page. Charts show 10 to 100 bars. Viewers'
  settings are remembered; `card_metrics` and `extra_cutoff` set defaults.

- RankFit-V is now falls / (falls + rises) in event rate down the bins,
  replacing max(0, 1 - rises / rate range). The old penalty summed sampling
  noise across bins until almost every model scored 0 at 50 or 100 bins;
  the new share stays comparable from 10 to 100 bins. At 10 bins both rank
  models alike. Values change: a single 0.70 pp rise against 2.65 pp of
  falls now scores 0.791 instead of 0.736.
- RankFit-T is now a top-weighted Kendall's tau: bin k has weight 1/k and
  importance is fixed by bin position, so a swap between bins 1 and 2
  lowers T far more than one between the last two bins. It replaces the
  unweighted tau-b. A single swap of bins 1 and 2 in ten bins now scores
  0.943 instead of 0.978.

## [0.4.0]

- Added `screen()` for batch lift chart review. The default reports every
  observed increase and prioritizes the first two boundaries. Use
  `priority_bins` and `min_bump_pp` to adjust the queue.
- Screening applies no significance tests or minimum lift. The single-model
  analyzer now defaults to descriptive scoring. Set `use_significance=True`
  on RankFitAnalyzer for the optional Fisher and BH analysis.
- AUC at or below 0.5 or unavailable leaves ranking and capacity blank in
  the screening table. Sparse bins alone add a note.
- Report separate rise counts, magnitudes, V/T scores, exact capacity
  counts and probability-weighted coverage. Added reproducible examples.
- Migration from 0.1.0: use `screen()` in place of `compare_models()`.
  Action-region V/T and violation fields were removed. Precision, recall
  and lift at a specified action fraction remain.

## [0.1.0] - 2026-08-29

### Added

- RankFit-V for the magnitude of adjacent event-rate inversions.
- RankFit-T for the overall monotonic trend across ordered score bins.
- Equal-frequency binning with explicit handling of tied and constant scores.
- One-sided Fisher exact tests for adjacent-bin inversions.
- Benjamini-Hochberg adjustment across the complete preplanned adjacent-pair
  family, with explicit dependence caveats.
- A separate one-sided global linear-trend backstop for an overall adverse
  ranking direction.
- Separate raw, locally significant, and penalized violation outputs.
- Event-count and small-bin warnings, including an explicit single-class
  warning.
- ROC-AUC reporting, human-readable summaries, and diagnostic visualizations.
- Comparison of multiple preplanned bin granularities.
- Action-region evaluation through ``action_fraction``, including exact
  Precision, Recall, and Lift at capacity and focused RankFit diagnostics that
  extend through the first bin below the operating cutoff.
- Batch model comparison ordered by operational Lift first and focused
  RankFit-V second, supporting automated review of many candidate models.
- Public API type hints and tuple-compatible named violation records.
- Input validation for empty, multidimensional, non-finite, and non-binary data.
- A tested Python 3.9-3.13 package with GitHub Actions and PyPI build support.

### Notes

- RankFit is a post-hoc ranking diagnostic, not a replacement for AUC,
  Precision@k, Recall@k, Lift@k, calibration, or application-specific utility
  metrics.
- The synthetic demonstration establishes that a high-AUC model can contain a
  local ranking inversion; it does not estimate production prevalence.
