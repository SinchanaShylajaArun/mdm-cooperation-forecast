"""Step 9: static logistic regression on topological features at the origin (proposal baseline 3).

Features: Jaccard, log1p(common neighbours), log1p(preferential attachment), standardised.
Protocol (SPEC D11):
- fit on train-year examples for each C in the grid; pick C by mean per-origin AP on the validation year;
- validation rows are scored by the train-only model with that C;
- test rows are scored by a model refit on train + validation with that C, then frozen;
- train rows are scored in-sample (for diagnostics only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cooplink.metrics import metrics_by_origin

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)


def topology_matrix(examples: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        examples["jaccard"].to_numpy(float),
        np.log1p(examples["common_neighbors"].to_numpy(float)),
        np.log1p(examples["preferential_attachment"].to_numpy(float)),
    ])


def _fit(X: np.ndarray, y: np.ndarray, C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(X, y)


def select_C(examples: pd.DataFrame) -> tuple[float, dict[float, float]]:
    tr, va = examples[examples.role == "train"], examples[examples.role == "validation"]
    ap_by_c = {}
    for C in C_GRID:
        m = _fit(topology_matrix(tr), tr["label"].to_numpy(), C)
        s = m.predict_proba(topology_matrix(va))[:, 1]
        ap_by_c[C] = float(metrics_by_origin(va.assign(score=s), "score", ks=(10,))["ap"].mean())
    best = max(ap_by_c, key=lambda c: (ap_by_c[c], -c))  # ties -> stronger regularisation
    return best, ap_by_c


def logistic_topology_scores(examples: pd.DataFrame, cfg: dict | None = None) -> pd.Series:
    C, _ = select_C(examples)
    tr = examples.role == "train"
    trva = examples.role.isin(["train", "validation"])
    X = topology_matrix(examples)
    y = examples["label"].to_numpy()

    out = pd.Series(np.nan, index=examples.index)
    m_train = _fit(X[tr.to_numpy()], y[tr.to_numpy()], C)
    not_test = ~(examples.role == "test").to_numpy()
    out[not_test] = m_train.predict_proba(X[not_test])[:, 1]
    is_test = (examples.role == "test").to_numpy()
    if is_test.any():
        m_final = _fit(X[trva.to_numpy()], y[trva.to_numpy()], C)
        out[is_test] = m_final.predict_proba(X[is_test])[:, 1]
    return out
