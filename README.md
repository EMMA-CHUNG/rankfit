# RankFit

Screen lift charts in batches and open the ones that need attention first.
Supply held-out scores (higher means more likely) and binary outcomes.


## Install RankFit 0.5.1

```sh
python -m pip install rankfit
```

For the article examples and the gallery, download the source ZIP from
[GitHub](https://github.com/EMMA-CHUNG/rankfit), extract it and run the
following from the folder containing pyproject.toml.

```sh
python -m pip install .
python -c "import rankfit; from rankfit import screen; print(rankfit.__version__)"
python examples/article.py
```

The example prints 10 events for Model C at 5% and weighted counts of 389
and 400 for A and B. Run `python examples/triage.py --verify` to reproduce
the simulated review counts in thresholds.csv. The experiment uses 100,000
charts of 10,000 members with 2% prevalence. Each batch of 100 has 16 early
swaps and four later ones. A hit requires finding the planted early boundary.

## Screen your models

Use aligned score arrays and binary outcomes for the same validation members.

```python
from rankfit import screen

charts = {"A": (scores_a, y), "B": (scores_b, y)}
report = screen(charts, capacity_weights={0.10: 0.30, 0.20: 0.70})
print(report[["chart", "status", "reason", "auc", "n_bumps",
              "max_bump_pp", "sparse_bins", "expected_events"]])
```

Run `python examples/review.py` from the source folder for a complete
example. Replace demo_charts() with your mapping to create review.html.
Only flag and check rows get plots. Warnings and errors appear as text.

| Status | Meaning |
|---|---|
| error | Invalid input or unusable bins. Check the reason. |
| warning | AUC is at or below 0.5 or unavailable. Ranking and capacity skipped. |
| flag | Bin 2 exceeds bin 1 or bin 3 exceeds bin 2. Review first. |
| check | An increase occurs only farther down the chart. |
| ok | No increase meets the review rule. |

Bins start at 1, highest scores first. By default every observed increase
counts, including small fluctuations. Set priority_bins=1 for only the
first pair, or 0 to give every increase the same priority. Set min_bump_pp
to a positive percentage-point cutoff to shorten the queue. This changes
routing only. No minimum lift or statistical test is applied by screen().

The table includes rows, events, event_rate, top_lift, top_bin_fraction,
n_bins_effective, min_class_count_per_bin and notes. Sparse bins trigger
a note only. n_bumps counts increases. max_bump_pp gives the largest rise
in percentage points. rankfit_v is falls / (falls + rises) in event rate
down the bins, so violation_penalty (1 minus rankfit_v) is the share of the
chart's movement that goes the wrong way.
rankfit_t describes overall ordering, with pairs of bins near the top
counting most. Keep the two scores separate: V reacts to large rises
anywhere, T to any swap near the top, so a disagreement is worth a look.
Both depend on the number of bins: compare models at the same n_bins, as
finer bins add noise that lowers V (toward 0.5) and T for every model.

## Review every model in a gallery

`examples/gallery.py` writes one self-contained HTML file with every
model's lift chart and metrics. Open it in a browser; no server is needed.

```python
import sys; sys.path.insert(0, "examples")
from gallery import gallery_report

charts = {name: (df[name], df["churned"]) for name in model_columns}
gallery_report(charts, "gallery.html", capacity_weights={0.10: 0.30, 0.20: 0.70})
```

In the page, set where campaigns stop and how often, then sort, filter
and compare. It shows churners reached and a recommended model, the
break-even between two models, classification metrics at every stop,
potential additional churners from better ordering (off the cards by
default), and charts of 10 to 100 bars.
`python examples/gallery.py` builds a demo with 100 synthetic models.
Every model must be scored on the same members in the same row order;
the gallery warns when they are not.

## Compare staffing scenarios

Use action_fractions=[0.10, 0.20] for exact list sizes and observed event
counts, or capacity_weights as above for their probability-weighted average.
Set capacity_detail=True for one row per cutoff with cohort_events,
events on the list, precision, recall, lift, F1 and incremental counts.
Ties at the boundary use input order and are noted. Compare candidates on
the same population and confirm the choice on fresh data. Status sets
review priority. Business decisions remain with the user.

See METHODOLOGY.md for formulas and RELEASE.md for packaging.
