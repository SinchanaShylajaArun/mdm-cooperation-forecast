"""Step 9: static logistic regression on topological features at the origin (proposal baseline 3).

Features: Jaccard, log1p(common neighbours), log1p(preferential attachment). Fitted with the shared protocol
in ``cooplink.fitting`` (train 2022, C by validation AP, refit on 2022-2023 for test).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cooplink import fitting

C_GRID = fitting.C_GRID


def topology_matrix(examples: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        examples["jaccard"].to_numpy(float),
        np.log1p(examples["common_neighbors"].to_numpy(float)),
        np.log1p(examples["preferential_attachment"].to_numpy(float)),
    ])


def select_C(examples: pd.DataFrame) -> tuple[float, dict[float, float]]:
    return fitting.select_C(examples, topology_matrix(examples))


def logistic_topology_scores(examples: pd.DataFrame, cfg: dict | None = None) -> pd.Series:
    return fitting.protocol_scores(examples, topology_matrix(examples))[0]
