"""Shared input construction and output format for every forecaster (Timestral, ARIMA, Prophet).

For origin T and pair p the count context is the W days T-W+1 .. T (inclusive), so nothing after T is used.
Covariates (Timestral graph variant) are Jaccard and log1p(preferential attachment) on the same W days.

Every forecaster writes one Parquet per origin with columns: origin, pair, and the 30 daily values of the
median, the 0.1 / 0.9 quantiles and the mean (``med_0..med_29``, ``q10_*``, ``q90_*``, ``mean_*``). For
Timestral the mean is the average of its 21 output quantiles. Daily counts are bursty, so the daily median
is often 0 for pairs with many events per month: on train-year origins the sum of medians undercounts
30-day activity by ~2-4x, while the quantile mean ranks pairs better. The forecast-to-probability step
reads only these files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

QUANTILES = {"q10": 0.1, "med": 0.5, "q90": 0.9}


def load_series(cfg: dict, series: str = "counts") -> pd.DataFrame:
    """The daily pair panel a forecaster reads: event counts (main) or NumMentions sums (D5 sensitivity)."""
    from cooplink.config import REPO_ROOT

    key = {"counts": "panel_path", "mentions": "mentions_panel_path"}[series]
    return pd.read_parquet(REPO_ROOT / cfg["pairs"][key])


def context_window(panel: pd.DataFrame, origin: pd.Timestamp, days: int) -> pd.DataFrame:
    """Rows = the ``days`` days ending at ``origin`` (inclusive); raises if the panel is too short."""
    end = panel.index.get_loc(origin)
    start = end - days + 1
    if start < 0:
        raise ValueError(f"origin {origin.date()} needs {days} days of history")
    return panel.iloc[start:end + 1]


def forecast_frame(origin: pd.Timestamp, pairs: list[str], q: dict[str, np.ndarray]) -> pd.DataFrame:
    """Pack {'med'|'q10'|'q90': array (n_pairs, H)} into the shared output format."""
    cols = {"origin": origin, "pair": pairs}
    for name, arr in q.items():
        for h in range(arr.shape[1]):
            cols[f"{name}_{h}"] = arr[:, h].astype(np.float32)
    return pd.DataFrame(cols)


def origin_path(out_dir: Path, origin: pd.Timestamp) -> Path:
    return out_dir / f"{origin.date()}.parquet"


def load_forecasts(out_dir: Path) -> pd.DataFrame:
    files = sorted(out_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no forecasts in {out_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
