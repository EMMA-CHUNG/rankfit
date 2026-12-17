"""Run from an installed checkout with python examples/capacity.py."""

import numpy as np

from rankfit import screen

rng = np.random.default_rng(7)
scores = np.arange(20000, 0, -1)
rates = [0.7, 0.24, 0.16, 0.12, 0.08, 0.06, 0.04, 0.02, 0.01, 0.005]
labels = np.concatenate(
    [rng.permutation(np.arange(2000) < int(p * 2000)) for p in rates]
).astype(int)
swapped = scores.copy()
swapped[:4000] = np.roll(scores[:4000], 2000)
charts = {"B": (scores, labels), "D": (swapped, labels)}
weights = {0.10: 0.30, 0.20: 0.70}
summary = screen(charts, capacity_weights=weights)
columns = ["chart", "status", "events_at_10pct", "events_at_20pct", "expected_events"]
print(summary[columns].sort_values("expected_events", ascending=False))
details = screen(charts, capacity_weights=weights, capacity_detail=True)
print(details[["chart", "fraction", "added_events", "marginal_rate", "f1"]])
