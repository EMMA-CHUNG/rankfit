"""Exact top-fraction metrics for nested outreach lists."""

import math
from decimal import Decimal
from numbers import Real
from typing import Mapping

import numpy as np
import pandas as pd


def _count(n, fraction):
    return math.ceil(Decimal(str(fraction)) * n)


def _plan(fractions, weights):
    if fractions is None and weights is None:
        return []
    if weights is not None and not isinstance(weights, Mapping):
        raise ValueError("capacity_weights must map fractions to probabilities")
    try:
        values = list(weights if fractions is None else fractions)
    except TypeError as exc:
        raise ValueError("action_fractions must be a sequence") from exc
    if not values or any(
        isinstance(f, bool) or not isinstance(f, Real) or not 0 < f <= 1 for f in values
    ):
        raise ValueError("Specify at least one finite fraction in (0, 1]")
    if len(set(values)) != len(values):
        raise ValueError("Duplicate action_fractions")
    if weights is not None:
        if set(weights) != set(values) or any(isinstance(f, bool) for f in weights):
            raise ValueError("Weights must cover exactly the requested fractions")
        if any(
            isinstance(w, bool) or not isinstance(w, Real) or not 0 <= w <= 1
            for w in weights.values()
        ) or not math.isclose(math.fsum(weights.values()), 1.0, abs_tol=1e-9):
            raise ValueError("Capacity probabilities must be nonnegative and sum to 1")
    return [
        (float(f), None if weights is None else float(weights[f]))
        for f in sorted(values)
    ]


def _suffix(f):
    return format((Decimal(str(f)) * 100).normalize(), "f") + "pct"


def _capacity_rows(scores, labels, plan):
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    order = np.argsort(-scores, kind="stable")
    cumulative = y[order].cumsum()
    total = int(cumulative[-1])
    n = len(y)
    previous = hits = 0
    for fraction, weight in plan:
        k = _count(n, fraction)
        captured = int(cumulative[k - 1])
        added = k - previous
        gain = captured - hits
        yield dict(
            fraction=fraction,
            weight=weight,
            selected=k,
            events=captured,
            precision=captured / k,
            recall=captured / total if total else np.nan,
            lift=captured * n / (k * total) if total else np.nan,
            f1=2 * captured / (k + total),
            added_members=added,
            added_events=gain,
            marginal_rate=gain / added if added else np.nan,
            cutoff_tied=bool(k < n and scores[order[k - 1]] == scores[order[k]]),
        )
        previous, hits = k, captured


def _expand_capacity(table, pairs, plan, detail):
    """Keep invalid charts visible without giving them a numeric yield."""
    output = []
    for record in table.to_dict("records"):
        pair = pairs[record["chart"]]
        if record["status"] in ("error", "warning"):
            rows = [dict(fraction=f, weight=w) for f, w in plan]
        else:
            rows = list(_capacity_rows(*pair, plan))
            if any(row["cutoff_tied"] for row in rows):
                note = "Tied cutoff uses input order"
                record["notes"] = "; ".join(filter(None, [record["notes"], note]))
        if plan[0][1] is not None:
            record["expected_events"] = math.fsum(
                row["weight"] * row.get("events", np.nan) for row in rows
            )
        if detail:
            record["cohort_events"] = record.pop("events")
            output.extend({**record, **row} for row in rows)
        else:
            for row in rows:
                for key in ("selected", "events", "cutoff_tied"):
                    suffix = _suffix(row["fraction"])
                    record[f"{key}_at_{suffix}"] = row.get(key, np.nan)
            output.append(record)
    result = pd.DataFrame(output)
    if detail:
        for name in (
            "selected",
            "events",
            "precision",
            "recall",
            "lift",
            "f1",
            "added_members",
            "added_events",
            "marginal_rate",
            "cutoff_tied",
        ):
            if name not in result:
                result[name] = np.nan
    return result
