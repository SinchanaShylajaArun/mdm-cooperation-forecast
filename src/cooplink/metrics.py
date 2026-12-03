"""Step 8: ranking metrics per forecast origin (SPEC D15).

All metrics are computed within one origin (one 30-day label window) over all cohort pairs, then averaged
over origins with equal weight ("macro").

- AP: average precision (scikit-learn; tied scores form one threshold).
- ROC-AUC: scikit-learn (ties count half). NaN if the window has only one class.
- Precision@K: share of positives among the K highest-scored pairs. When pairs tie across the K-th place,
  the tied pairs share the remaining slots, so the value is the expected precision under random tie order.
- MRR: for each country i with at least one positive partner, rank every other cohort country j by
  score(i, j). Each positive partner gets rank 1 + (#negatives scored higher) + (#negatives tied) / 2,
  with the other positives of i removed ("filtered"). MRR is the mean of 1/rank over all
  (i, positive partner) cases, so each positive pair is counted once from each side.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def precision_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    if k > len(y):
        raise ValueError(f"k={k} > {len(y)} items")
    kth = np.sort(s)[::-1][k - 1]
    above = s > kth
    tied = s == kth
    slots = k - above.sum()
    expected_hits = y[above].sum() + slots * y[tied].mean()
    return float(expected_hits / k)


def mrr(pairs: pd.Series, y: np.ndarray, s: np.ndarray) -> float:
    """Filtered mean reciprocal rank over both endpoints. ``pairs`` holds 'AAA-BBB' names."""
    ab = pairs.str.split("-", expand=True)
    both = pd.DataFrame({
        "node": np.concatenate([ab[0].to_numpy(), ab[1].to_numpy()]),
        "y": np.concatenate([y, y]),
        "s": np.concatenate([s, s]),
    })
    rr = []
    for _, g in both.groupby("node", sort=False):
        pos = g.loc[g.y == 1, "s"].to_numpy()
        if len(pos) == 0:
            continue
        neg = np.sort(g.loc[g.y == 0, "s"].to_numpy())
        higher = len(neg) - np.searchsorted(neg, pos, side="right")
        tied = np.searchsorted(neg, pos, side="right") - np.searchsorted(neg, pos, side="left")
        rr.extend(1.0 / (1 + higher + tied / 2))
    return float(np.mean(rr)) if rr else float("nan")


def metrics_by_origin(df: pd.DataFrame, score_col: str, ks: tuple[int, ...] = (10, 50, 100)) -> pd.DataFrame:
    """One row of metrics per origin. ``df`` needs columns origin, pair, label and ``score_col``."""
    rows = []
    for origin, g in df.groupby("origin", sort=True):
        y = g["label"].to_numpy().astype(int)
        s = g[score_col].to_numpy().astype(float)
        row = {"origin": origin, "positives": int(y.sum()), "n": len(y),
               "ap": average_precision(y, s), "roc_auc": roc_auc(y, s)}
        for k in ks:
            row[f"p@{k}"] = precision_at_k(y, s, k)
        row["mrr"] = mrr(g["pair"], y, s)
        rows.append(row)
    return pd.DataFrame(rows)
