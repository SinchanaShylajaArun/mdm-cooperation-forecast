"""Step 12: map each forecaster's 30-day forecast to P(link in the next 30 days) (SPEC §1.4, D10).

The proposal's P = sigmoid(w' y_hat + b), fitted with the shared protocol in ``cooplink.fitting``.
Features (default "summary"), all log1p of 30-day aggregates of the forecast:
    sum of daily means, sum / max / last-7-day sum of daily medians, sum of q10, sum of q90.
Ablation "full_vector": log1p of the 30 daily medians (the proposal's literal w' y_hat).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cooplink import fitting
from cooplink.models.forecast_inputs import load_forecasts

SUMMARY_FEATURES = ("mean_sum", "med_sum", "med_max", "med_last7", "q10_sum", "q90_sum")


def forecast_features(fc: pd.DataFrame, mode: str = "summary") -> pd.DataFrame:
    med = fc.filter(regex=r"^med_\d+$").to_numpy(float)
    if mode == "full_vector":
        feats = {f"med_{h}": med[:, h] for h in range(med.shape[1])}
    elif mode == "summary":
        feats = {
            "mean_sum": fc.filter(regex=r"^mean_\d+$").to_numpy(float).sum(1),
            "med_sum": med.sum(1),
            "med_max": med.max(1),
            "med_last7": med[:, -7:].sum(1),
            "q10_sum": fc.filter(regex=r"^q10_\d+$").to_numpy(float).sum(1),
            "q90_sum": fc.filter(regex=r"^q90_\d+$").to_numpy(float).sum(1),
        }
    else:
        raise ValueError(f"unknown mapping mode {mode!r}")
    out = pd.DataFrame({k: np.log1p(np.clip(v, 0, None)) for k, v in feats.items()})
    out.insert(0, "pair", fc["pair"].to_numpy())
    out.insert(0, "origin", pd.to_datetime(fc["origin"]).to_numpy())
    return out


def forecast_matrix(examples: pd.DataFrame, forecast_dir: Path, mode: str = "summary") -> np.ndarray:
    """Mapping features for every row of ``examples`` (same order); raises if any origin has no forecast."""
    feats = forecast_features(load_forecasts(forecast_dir), mode)
    merged = examples[["origin", "pair"]].merge(feats, on=["origin", "pair"], how="left", validate="one_to_one")
    cols = [c for c in feats.columns if c not in ("origin", "pair")]
    if merged[cols].isna().any().any():
        missing = merged.loc[merged[cols].isna().any(axis=1), "origin"].drop_duplicates().dt.date.tolist()
        raise ValueError(f"{forecast_dir.name}: no forecasts for origins {missing[:5]}...")
    return merged[cols].to_numpy()


def forecast_model_scores(examples: pd.DataFrame, forecast_dir: Path, mode: str = "summary") -> tuple[pd.Series, float]:
    return fitting.protocol_scores(examples, forecast_matrix(examples, forecast_dir, mode))
