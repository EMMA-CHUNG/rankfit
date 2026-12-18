"""
Core metric calculations for RankFit.

Both metrics operate on a sequence of event rates, one per ordered bin,
where bin 0 represents the highest-scored segment.
"""

from typing import List, NamedTuple, Optional, Sequence

import numpy as np
import numpy.typing as npt
from scipy import stats


class Violation(NamedTuple):
    """One adjacent ranking inversion.

    Attribute access such as ``violation.magnitude`` is recommended. The object
    remains tuple-compatible, so indexing and unpacking also work.
    """

    bin_i: int
    bin_j: int
    rate_i: float
    rate_j: float
    magnitude: float


def calculate_rankfit_v(
    event_rates: npt.ArrayLike,
    violations: Optional[Sequence[Violation]] = None,
) -> float:
    """
    Calculate RankFit-V (Violation Score).

    The share of the chart's movement that goes the right way. Walking down
    the bins from highest to lowest score, add the sizes of every fall and
    every rise in event rate, then

        V = falls / (falls + rises)  =  1 - rises / (falls + rises)

    Rises are violations: a lower-scored bin with a higher event rate than
    the bin above it. Unlike a range-based penalty, this does not pile up
    to zero when many fine bins each add a little sampling noise, so it
    stays comparable across 10, 20, 50 or 100 bins.

    Parameters
    ----------
    event_rates : array-like of shape (n_bins,)
        Actual event rate for each bin, ordered from highest-scored (index 0)
        to lowest-scored (index n-1).
    violations : list of tuples, optional
        Pre-computed violations as returned by ``find_violations()``.
        If None, violations are computed internally.

    Returns
    -------
    float
        RankFit-V score in [0, 1]. Higher is better.
        1.0 = no rises (including flat rates, which have no movement at all;
        RankFit-T reports their missing trend).
        0.5 = as much rising as falling.
        0.0 = every movement is a rise.

    Notes
    -----
    When ``violations`` is given (for example only the statistically
    significant ones), rises are the magnitudes of those violations and
    falls are still every observed fall.

    Examples
    --------
    >>> calculate_rankfit_v([0.10, 0.09, 0.08, 0.07, 0.06])
    1.0
    >>> round(calculate_rankfit_v([0.10, 0.08, 0.09, 0.07, 0.06]), 4)
    0.8333
    """
    event_rates = np.asarray(event_rates, dtype=float)

    if np.isnan(event_rates).any():
        raise ValueError(
            "`event_rates` contains NaN. This usually means one or more bins "
            "were empty. Remove empty bins or use fewer bins before scoring."
        )

    if len(event_rates) < 2:
        return 1.0

    steps = np.diff(event_rates)
    falls = float(-steps[steps < 0].sum())

    if violations is None:
        violations = find_violations(event_rates)

    rises = float(sum(v[4] for v in violations))
    if falls + rises == 0.0:
        return 1.0
    return falls / (falls + rises)


def calculate_rankfit_t(event_rates: npt.ArrayLike) -> float:
    """
    Calculate RankFit-T (Trend Score).

    Measures how consistently the bins are ordered, with pairs near the top
    counting most. It is (1 + tau) / 2, where tau is the weighted Kendall
    rank correlation (Vigna, 2015; ``scipy.stats.weightedtau``) between bin
    position and event rate. Importance is set by bin position, not by the
    observed rates: bin 1 has weight 1, bin 2 weight 1/2, bin k weight 1/k,
    and each pair of bins is weighted by the sum of its two weights. So a
    swap between bins 1 and 2 lowers T far more than the same swap between
    the last two bins. Tied rates count as neither in order nor out of order.

    The bin position vector is negated so that a perfectly decreasing event
    rate sequence (bin 1 highest) yields tau = +1, i.e. RankFit-T = 1.0.

    Parameters
    ----------
    event_rates : array-like of shape (n_bins,)
        Actual event rate for each bin, ordered from highest-scored (index 0)
        to lowest-scored (index n-1).

    Returns
    -------
    float
        RankFit-T score in [0, 1]. Higher is better.
        1.0 = perfectly decreasing trend.
        0.5 = no discernible trend (including flat rates).
        0.0 = perfectly increasing trend (worst possible).

    Examples
    --------
    >>> calculate_rankfit_t([0.10, 0.09, 0.08, 0.07, 0.06])
    1.0
    >>> rates = [0.80, 0.90, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.15, 0.10]
    >>> round(calculate_rankfit_t(rates), 3)
    0.943
    """
    event_rates = np.asarray(event_rates, dtype=float)

    if np.isnan(event_rates).any():
        raise ValueError(
            "`event_rates` contains NaN. This usually means one or more bins "
            "were empty. Remove empty bins or use fewer bins before scoring."
        )

    if len(event_rates) < 2:
        return 1.0

    if not np.isfinite(event_rates).all():
        raise ValueError("Event rates must be finite")
    if np.all(event_rates == event_rates[0]):
        return 0.5  # flat: no ordering to measure

    # Weighted Kendall tau with importance fixed by bin position (bin 1 first),
    # hyperbolic weights 1 / (position + 1). Count only, no p-values.
    position = np.arange(len(event_rates))
    tau = stats.weightedtau(-position, event_rates, rank=position)[0]

    return float(min(1.0, max(0.0, (tau + 1.0) / 2.0)))


def find_violations(event_rates: npt.ArrayLike) -> List[Violation]:
    """
    Identify all ranking violations in an event rate sequence.

    A violation occurs at position k when ``event_rates[k+1] > event_rates[k]``,
    i.e. a lower-scored bin has a higher event rate than a higher-scored bin.

    Parameters
    ----------
    event_rates : array-like of shape (n_bins,)
        Event rates ordered from highest-scored bin (index 0) to lowest-scored.

    Returns
    -------
    list of Violation
        Each is a ``Violation(bin_i, bin_j, rate_i, rate_j, magnitude)``
        namedtuple where ``bin_i < bin_j`` and ``rate_j > rate_i``. This behaves
        like the old 5-tuple for indexing and unpacking.

    Examples
    --------
    >>> v = find_violations([0.10, 0.08, 0.09, 0.07, 0.06])[0]
    >>> (v.bin_i, v.bin_j, v.rate_i, v.rate_j, round(v.magnitude, 4))
    (1, 2, 0.08, 0.09, 0.01)
    """
    event_rates = np.asarray(event_rates, dtype=float)
    violations = []
    for i in range(len(event_rates) - 1):
        diff = float(event_rates[i + 1] - event_rates[i])
        if diff > 0:
            violations.append(
                Violation(
                    i, i + 1, float(event_rates[i]), float(event_rates[i + 1]), diff
                )
            )
    return violations


def violation_pvalue(
    pos_high: int,
    n_high: int,
    pos_low: int,
    n_low: int,
) -> float:
    """
    One-sided p-value that a lower-scored bin's event rate genuinely exceeds a
    higher-scored bin's, rather than differing by chance.

    Uses Fisher's exact test on the 2x2 table of (positive, negative) counts,
    which is valid for the small per-bin counts that arise at fine granularity
    (where a normal approximation would be unreliable).

    Parameters
    ----------
    pos_high, n_high : int
        Positive count and total count in the higher-scored bin.
    pos_low, n_low : int
        Positive count and total count in the lower-scored bin.

    Returns
    -------
    float
        p-value in [0, 1]. Small values mean the violation is unlikely to be
        noise. Returns 1.0 if either bin is empty.

    Examples
    --------
    >>> round(violation_pvalue(5, 100, 30, 100), 4)   # 5% vs 30%: clearly real
    0.0
    >>> round(violation_pvalue(1, 3, 2, 3), 4)        # 33% vs 67% on 3 each: noise
    0.5
    """
    if n_high <= 0 or n_low <= 0:
        return 1.0
    table = [
        [int(pos_high), int(n_high) - int(pos_high)],
        [int(pos_low), int(n_low) - int(pos_low)],
    ]
    _, p = stats.fisher_exact(table, alternative="less")
    return float(p)


def benjamini_hochberg(
    p_values: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """
    Benjamini–Hochberg adjusted p-values for multiple-comparison control.

    When many adjacent-bin violation tests are run at once (e.g. 99 tests at
    percentile granularity), a raw ``p < alpha`` threshold produces a
    predictable number of false positives by chance alone. The BH procedure
    controls the false discovery rate under the usual independence or positive-
    dependence assumptions. Adjacent-bin tests share observations through a
    common bin, so users requiring formal guarantees under arbitrary dependence
    should consider a more conservative procedure or application-specific
    simulation.

    Parameters
    ----------
    p_values : array-like of shape (m,)
        Raw p-values from ``m`` tests.

    Returns
    -------
    numpy.ndarray of shape (m,)
        Adjusted p-values in the original order, each in [0, 1]. Compare
        these against your significance level.

    Examples
    --------
    >>> import numpy as np
    >>> np.round(benjamini_hochberg([0.01, 0.04, 0.03, 0.60]), 4)
    array([0.04  , 0.0533, 0.0533, 0.6   ])
    """
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    # Enforce monotone non-decreasing adjusted values (from the top down).
    scaled = np.minimum.accumulate(scaled[::-1])[::-1]
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = np.clip(scaled, 0.0, 1.0)
    return adjusted
