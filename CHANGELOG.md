# Changelog

All notable public changes to RankFit will be documented here.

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
