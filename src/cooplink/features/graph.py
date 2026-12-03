"""Step 5: daily graph features for every cohort pair (SPEC §1.3, D8).

For each day t, the graph G_t has an edge between two countries if they had at least one clean 061 event on
days t-w+1 .. t (w = ``task.graph_window_days``, default 30). Neighbourhoods use **all** countries in the
clean data, not only the cohort, so shared partners outside the cohort still count. For each cohort pair
(i, j) and day t:

    common neighbours  CN  = |N_t(i) ∩ N_t(j)|
    Jaccard            S_J = CN / |N_t(i) ∪ N_t(j)|          (0 when both neighbourhoods are empty)
    pref. attachment   S_PA = |N_t(i)| * |N_t(j)|

Everything on day t uses only events up to and including day t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ("common_neighbors", "jaccard", "preferential_attachment")


def _events_by_day(events: pd.DataFrame, days: pd.DatetimeIndex, idx: dict[str, int]) -> list[np.ndarray]:
    """For each day, an array of (i, j) index rows, one per event (duplicates kept)."""
    ev = events[(events["date"] >= days[0]) & (events["date"] <= days[-1])]
    d = ((ev["date"] - days[0]).dt.days).to_numpy()
    ij = np.stack([ev["country_a"].map(idx).to_numpy(), ev["country_b"].map(idx).to_numpy()], axis=1)
    order = np.argsort(d, kind="stable")
    d, ij = d[order], ij[order]
    bounds = np.searchsorted(d, np.arange(len(days) + 1))
    return [ij[bounds[t]:bounds[t + 1]] for t in range(len(days))]


def rolling_graph_features(
    events: pd.DataFrame,
    days: pd.DatetimeIndex,
    pairs: list[tuple[str, str]],
    window: int,
) -> dict[str, pd.DataFrame]:
    """Return {feature: DataFrame[days x 'AAA-BBB' pairs]} for the given cohort pairs."""
    countries = sorted(set(events["country_a"]) | set(events["country_b"]) | {c for p in pairs for c in p})
    idx = {c: k for k, c in enumerate(countries)}
    per_day = _events_by_day(events, days, idx)
    n = len(countries)

    pi = np.array([idx[a] for a, _ in pairs])
    pj = np.array([idx[b] for _, b in pairs])
    out = {f: np.zeros((len(days), len(pairs)), dtype=np.float32) for f in FEATURES}
    running = np.zeros((n, n), dtype=np.int32)  # events per pair over the trailing window
    for t in range(len(days)):
        np.add.at(running, (per_day[t][:, 0], per_day[t][:, 1]), 1)
        np.add.at(running, (per_day[t][:, 1], per_day[t][:, 0]), 1)
        if t >= window:  # day t-window leaves the window
            old = per_day[t - window]
            np.add.at(running, (old[:, 0], old[:, 1]), -1)
            np.add.at(running, (old[:, 1], old[:, 0]), -1)
        A = (running > 0).astype(np.float32)
        deg = A.sum(axis=1)
        cn = (A[pi] * A[pj]).sum(axis=1)          # shared neighbours of each pair
        union = deg[pi] + deg[pj] - cn
        out["common_neighbors"][t] = cn
        out["jaccard"][t] = np.divide(cn, union, out=np.zeros_like(cn), where=union > 0)
        out["preferential_attachment"][t] = deg[pi] * deg[pj]

    cols = [f"{a}-{b}" for a, b in pairs]
    return {f: pd.DataFrame(v, index=days, columns=cols) for f, v in out.items()}
