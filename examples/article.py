import numpy as np
import pandas as pd

from rankfit import screen

# Synthetic rankings only. Place the events evenly within each decile
# to approximate the expected AUC under random ordering inside the decile.
n = 100_000
y = (np.arange(n) < 1000).astype(int)
def score(positions):
    positive = np.zeros(n, bool)
    positive[positions] = True
    assert positive.sum() == y.sum()
    scores = np.empty(n, int)
    for label in (0, 1):
        scores[y == label] = n - np.flatnonzero(positive == label)
    return scores

def by_decile(counts):
    return score(np.concatenate([
        i * 10_000 + np.floor((np.arange(k) + .5) * 10_000 / k).astype(int)
        for i, k in enumerate(counts)
    ]))

a = by_decile([200,270,170,125,90,60,40,25,15,5])
b = by_decile([260,200,145,110,90,70,50,35,25,15])
c = score(np.r_[0:10,5000:5990])

scores=pd.DataFrame({"A":a,"B":b})

result = screen({"C": (c, y)}, n_bins=20, action_fractions=[0.05])
print(result[["status", "events_at_5pct"]])


charts = {name: (scores[name], y) for name in scores}
report = screen(charts, capacity_weights={0.10: 0.30, 0.20: 0.70})

queue = report[report.status == "flag"]
print(queue[["chart", "reason"]])
print(report[["chart", "status", "expected_events"]])
