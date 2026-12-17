# Working on RankFit

The goal is to reduce manual lift chart review while keeping reasons auditable.
Read METHODOLOGY.md before changing thresholds. Keep chart-level decisions in
rankfit/screen.py and numerical calculations in rankfit/metrics.py or analyzer.py.
Use synthetic examples only. For changes to status or reason, add a regression
test and update the README and decision rules together.

From the repository root run

```sh
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check rankfit tests
python -m black --check rankfit tests
python examples/review.py
```

Inspect review.html locally and keep generated reports out of commits.
