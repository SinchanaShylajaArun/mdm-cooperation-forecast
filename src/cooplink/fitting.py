"""The one fitting protocol every learned model uses (SPEC D11), so all comparisons are like for like.

Standardised features -> logistic regression.
- For each C in the grid, fit on the train year and score the validation year; pick C by mean per-origin AP
  (ties -> smaller C, i.e. stronger regularisation).
- Train and validation rows are scored by the train-only model with that C (validation is out of sample;
  train is in-sample, for diagnostics only).
- Test rows are scored by a model refit on train + validation with that C. Test labels are never used.

Ablation (SPEC D12, ``expanding_scores``): with C fixed as above, each origin T of the scored year gets its own
model, fitted on every example whose label window had fully ended by T (origin + horizon <= T).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cooplink.metrics import metrics_by_origin

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


def _fit(X: np.ndarray, y: np.ndarray, C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X, y)


def select_C(examples: pd.DataFrame, X: np.ndarray, grid=C_GRID) -> tuple[float, dict[float, float]]:
    tr = (examples.role == "train").to_numpy()
    va = (examples.role == "validation").to_numpy()
    y = examples["label"].to_numpy()
    ap_by_c = {}
    for C in grid:
        s = _fit(X[tr], y[tr], C).predict_proba(X[va])[:, 1]
        ap_by_c[C] = float(metrics_by_origin(examples[va].assign(score=s), "score", ks=(10,))["ap"].mean())
    best = max(ap_by_c, key=lambda c: (ap_by_c[c], -c))
    return best, ap_by_c


def protocol_scores(examples: pd.DataFrame, X: np.ndarray, grid=C_GRID) -> tuple[pd.Series, float]:
    C, _ = select_C(examples, X, grid)
    y = examples["label"].to_numpy()
    tr = (examples.role == "train").to_numpy()
    te = (examples.role == "test").to_numpy()
    trva = examples.role.isin(["train", "validation"]).to_numpy()

    out = pd.Series(np.nan, index=examples.index)
    out[~te] = _fit(X[tr], y[tr], C).predict_proba(X[~te])[:, 1]
    if te.any():
        out[te] = _fit(X[trva], y[trva], C).predict_proba(X[te])[:, 1]
    return out, C


def expanding_scores(examples: pd.DataFrame, X: np.ndarray, C: float, role: str, horizon: int = 30) -> pd.Series:
    """Walk-forward refit: scores for ``role`` rows only, each origin fitted on all labels matured by then."""
    y = examples["label"].to_numpy()
    origin = examples["origin"].to_numpy()
    out = pd.Series(np.nan, index=examples.index)
    for T in np.unique(origin[(examples.role == role).to_numpy()]):
        fit = origin + np.timedelta64(horizon, "D") <= T
        here = origin == T
        out[here] = _fit(X[fit], y[fit], C).predict_proba(X[here])[:, 1]
    return out
