"""Step 6: forecast origins, labels and year roles (SPEC D7, D11, D12).

For a role year Y the origins are T_k = (Dec 31 of Y-1) + k * step, k = 0..n-1, with n = floor(365 / step)
(12 for step = 30). The label window of origin T is days T+1 .. T+H; with step >= H the windows of a year do
not overlap and all lie inside Y. Each example is one (origin, cohort pair). Its features use days <= T only.

Usage:
    uv run python -m cooplink.tasks        # writes data/processed/examples.parquet
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cooplink.config import REPO_ROOT, load_config
from cooplink.features.graph import FEATURES, rolling_graph_features

ROLES = ("train", "validation", "test")


def make_origins(splits: dict, horizon: int, step: int) -> pd.DataFrame:
    rows = []
    for role in ROLES:
        year = splits[f"{role}_year"]
        first = pd.Timestamp(year - 1, 12, 31)
        for k in range(365 // step):
            t = first + pd.Timedelta(days=k * step)
            rows.append({
                "origin": t,
                "role": role,
                "year": year,
                "label_start": t + pd.Timedelta(days=1),
                "label_end": t + pd.Timedelta(days=horizon),
            })
    return pd.DataFrame(rows)


def build_examples(
    panel: pd.DataFrame, events: pd.DataFrame, origins: pd.DataFrame, history_days: int, graph_window: int
) -> pd.DataFrame:
    """One row per (origin, pair): label, persistence, recent count and graph features at the origin."""
    pairs = [tuple(c.split("-")) for c in panel.columns]
    graph = rolling_graph_features(events, panel.index, pairs, graph_window)
    csum = panel.cumsum()
    parts = []
    for o in origins.itertuples():
        t = o.origin
        if t - pd.Timedelta(days=history_days) < panel.index[0] or o.label_end > panel.index[-1]:
            raise ValueError(f"origin {t.date()} needs data outside the panel")
        recent = csum.loc[t] - csum.loc[t - pd.Timedelta(days=history_days)]
        future = csum.loc[o.label_end] - csum.loc[t]
        df = pd.DataFrame({
            "origin": t,
            "role": o.role,
            "pair": panel.columns,
            "label": (future > 0).astype("int8").to_numpy(),
            "label_events": future.to_numpy(),
            "recent_count": recent.to_numpy(),
            "persistence": (recent > 0).astype("int8").to_numpy(),
        })
        for f in FEATURES:
            df[f] = graph[f].loc[t].to_numpy()
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    task, pcfg, d = cfg["task"], cfg["pairs"], cfg["data"]

    panel = pd.read_parquet(REPO_ROOT / pcfg["panel_path"])
    events = pd.read_parquet(REPO_ROOT / d["clean_path"])
    origins = make_origins(cfg["splits"], task["horizon_days"], task["origin_step_days"])
    ex = build_examples(panel, events, origins, task["graph_window_days"], task["graph_window_days"])

    out = REPO_ROOT / "data" / "processed" / "examples.parquet"
    ex.to_parquet(out, index=False)
    summary = (
        ex.groupby("role", sort=False)
        .agg(origins=("origin", "nunique"), examples=("label", "size"), positive_rate=("label", "mean"))
        .round(4).reset_index().to_dict(orient="records")
    )
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
