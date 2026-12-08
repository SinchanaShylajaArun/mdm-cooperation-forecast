"""Post-hoc improvement experiments on 2022 (train) and 2023 (validation) ONLY.

The 2024 test year was already scored once, so nothing here may touch it: only train and validation origins
are built, and the data window in configs/improve.yaml ends on 2024-01-01.

Changes tried:
1. longer history      forecaster context of 180 / 365 / 730 days instead of 90
2. weekly forecasting  forecast non-overlapping 7-day totals ending at the origin
3. count features      add log1p(30-day count) and log1p(90-day count) to the logistic layer

ARIMA gets the same changes, and a logistic regression on the counts alone is the control for change 3.

Usage:
    python -m cooplink.improve prepare
    python -m cooplink.improve forecast --model timestral --days 365 [--weekly] [--graph]
    python -m cooplink.improve evaluate
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cooplink import fitting
from cooplink.baselines.logistic_topology import topology_matrix
from cooplink.config import REPO_ROOT, load_config
from cooplink.evaluate import bootstrap_tables
from cooplink.mapping import forecast_matrix
from cooplink.metrics import average_precision, metrics_by_origin
from cooplink.models.forecast_inputs import context_window, forecast_frame, origin_path
from cooplink.tasks import build_examples, make_origins

CONFIG = REPO_ROOT / "configs" / "improve.yaml"
FC_ROOT = REPO_ROOT / "data" / "forecasts" / "improve"
OUT = REPO_ROOT / "outputs" / "improve"
ROLES = ("train", "validation")
C_GRID = (*fitting.C_GRID, 100.0, 1000.0)  # the original grid's top value (10) was being selected
KS = (10, 50, 100, 250, 500)


def dev_origins(cfg: dict) -> pd.DataFrame:
    t = cfg["task"]
    o = make_origins(cfg["splits"], t["horizon_days"], t["origin_step_days"])
    return o[o.role.isin(ROLES)].reset_index(drop=True)


def weekly_totals(window: np.ndarray) -> np.ndarray:
    """(series, days) -> (series, weeks). Weeks end on the last day; a leftover partial week at the start is cut."""
    weeks = window.shape[1] // 7
    return window[:, -weeks * 7:].reshape(len(window), weeks, 7).sum(axis=2)


def week_ends(values: np.ndarray) -> np.ndarray:
    """Last day of each week, aligned with ``weekly_totals`` (time is the final axis)."""
    weeks = values.shape[-1] // 7
    return values[..., -weeks * 7:][..., 6::7]


def weekly_to_daily(values: np.ndarray, horizon: int) -> np.ndarray:
    """Spread each forecast week evenly over its days and keep the first ``horizon`` days."""
    return np.repeat(values / 7.0, 7, axis=1)[:, :horizon]


def count_features(panel: pd.DataFrame, examples: pd.DataFrame, windows=(30, 90)) -> np.ndarray:
    """log1p of each example's event count over each window of days ending at its origin."""
    cols = []
    for days in windows:
        wide = panel.rolling(days, min_periods=days).sum()
        long = wide.loc[examples.origin.unique()].stack()
        v = long.loc[pd.MultiIndex.from_frame(examples[["origin", "pair"]])].to_numpy(float)
        if np.isnan(v).any():
            raise ValueError("not enough history for count features")
        cols.append(np.log1p(v))
    return np.column_stack(cols)


def load_data(cfg: dict):
    panel = pd.read_parquet(REPO_ROOT / cfg["pairs"]["panel_path"])
    events = pd.read_parquet(REPO_ROOT / cfg["data"]["clean_path"])
    return panel, events


def prepare(cfg: dict) -> None:
    panel, events = load_data(cfg)
    w = cfg["task"]["graph_window_days"]
    ex = build_examples(panel, events, dev_origins(cfg), w, w)
    OUT.mkdir(parents=True, exist_ok=True)
    ex.to_parquet(OUT / "examples.parquet", index=False)
    print(ex.groupby("role").label.agg(["size", "mean"]))


def run_name(model: str, days: int, weekly: bool, graph: bool) -> str:
    return f"{model}_{'weekly' if weekly else 'daily'}_{days}" + ("_graph" if graph else "")


def forecast(cfg: dict, model: str, days: int, weekly: bool, graph: bool, batch: int,
             origins: pd.Series | None = None, root: Path = FC_ROOT) -> None:
    if graph and model != "timestral":
        raise SystemExit("graph covariates are only supported for Timestral")
    panel, events = load_data(cfg)
    panel = panel.astype(np.float32)
    h = cfg["task"]["horizon_days"]
    steps = math.ceil(h / 7) if weekly else h
    out_dir = root / run_name(model, days, weekly, graph)
    out_dir.mkdir(parents=True, exist_ok=True)

    forecaster = gfeat = None
    if model == "timestral":
        import torch
        from timestral import TimestralForecaster

        torch.manual_seed(cfg["metrics"]["seed"])
        t = cfg["timestral"]
        forecaster = TimestralForecaster.from_pretrained(t["model_id"], device="cpu", revision=t["revision"])
    if graph:
        from cooplink.features.graph import rolling_graph_features

        pairs = [tuple(c.split("-")) for c in panel.columns]
        gfeat = rolling_graph_features(events, panel.index, pairs, cfg["task"]["graph_window_days"])

    for origin in dev_origins(cfg).origin if origins is None else origins:
        path = origin_path(out_dir, origin)
        if path.exists():
            continue
        t0 = time.time()
        ctx = context_window(panel, origin, days).T.to_numpy(np.float32)
        if weekly:
            ctx = weekly_totals(ctx)
        cov = None
        if graph:
            jac = context_window(gfeat["jaccard"], origin, days).T.to_numpy(np.float32)
            pa = np.log1p(context_window(gfeat["preferential_attachment"], origin, days).T.to_numpy(np.float32))
            cov = np.stack([jac, pa], axis=1)
            if weekly:  # the 30-day graph as it stood at the end of each forecast week
                cov = week_ends(cov)

        if model == "timestral":
            q = _timestral(forecaster, ctx, cov, steps, batch)
        else:
            q = _arima(ctx, steps)
        if weekly:
            q = {k: weekly_to_daily(v, h) for k, v in q.items()}
        tmp = path.with_suffix(".tmp")
        forecast_frame(origin, list(panel.columns), q).to_parquet(tmp, index=False)
        tmp.rename(path)
        print(f"{out_dir.name} {origin.date()} {time.time() - t0:.0f}s", flush=True)


def _timestral(forecaster, ctx, cov, steps, batch) -> dict[str, np.ndarray]:
    """Identical inputs (e.g. all-zero histories) are forecast once and the result is shared."""
    key = ctx if cov is None else np.concatenate([ctx, cov.reshape(len(ctx), -1)], axis=1)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    ctx = ctx[first]
    cov = None if cov is None else cov[first]
    out = {k: [] for k in ("med", "q10", "q90", "mean")}
    for i in range(0, len(ctx), batch):
        kw = {} if cov is None else {"past_covariates": cov[i:i + batch]}
        f = forecaster.forecast(ctx[i:i + batch], steps, **kw)
        n = len(ctx[i:i + batch])
        for name, level in (("med", 0.5), ("q10", 0.1), ("q90", 0.9)):
            out[name].append(np.asarray(f.quantile(level)).reshape(n, steps))
        out["mean"].append(np.asarray(f.quantiles).reshape(n, steps, -1).mean(axis=-1))
    return {k: np.concatenate(v)[inverse.ravel()] for k, v in out.items()}


def _arima(ctx, steps) -> dict[str, np.ndarray]:
    from concurrent.futures import ProcessPoolExecutor

    from cooplink.models.classical import forecast_one

    jobs = [("arima", row.astype(float), steps, None) for row in ctx]
    with ProcessPoolExecutor(max_workers=2) as pool:
        res = list(pool.map(forecast_one, jobs, chunksize=16))
    return {k: np.stack([r[0][k] for r in res]) for k in ("med", "q10", "q90", "mean")}


def evaluate(cfg: dict) -> None:
    ex = pd.read_parquet(OUT / "examples.parquet")
    if set(ex.role) != set(ROLES):
        raise SystemExit("examples must hold train and validation rows only")
    panel, _ = load_data(cfg)
    counts = count_features(panel, ex)
    n_origins = len(dev_origins(cfg))

    long_counts = count_features(panel, ex, (30, 90, 365, 730))  # control with the forecasters' history
    multiscale_counts = np.column_stack([long_counts, count_features(panel, ex, (7, 14, 60))])
    topology = topology_matrix(ex)
    designs = {
        "counts_only_logistic": counts,
        "counts_730_logistic": long_counts,
        "counts_730 +topology": np.column_stack([long_counts, topology]),
        "counts_multiscale": multiscale_counts,
        "counts_multiscale +topology": np.column_stack([multiscale_counts, topology]),
    }
    weekly_graph = run_name("timestral", 730, True, True)
    weekly_arima = run_name("arima", 730, True, False)
    for d in sorted(FC_ROOT.glob("*/")):
        done = len(list(d.glob("*.parquet")))
        if done < n_origins:
            print(f"skipping {d.name}: {done}/{n_origins} origins")
            continue
        X = forecast_matrix(ex, d)
        designs[d.name] = X
        designs[d.name + " +counts"] = np.column_stack([X, counts])
        designs[d.name + " +long_counts"] = np.column_stack([X, long_counts])
        if d.name == weekly_graph:
            designs[d.name + " +multiscale_topology"] = np.column_stack([X, multiscale_counts, topology])
    if weekly_graph in designs and weekly_arima in designs:
        designs["timestral_arima_weekly_730 +multiscale_topology"] = np.column_stack([
            designs[weekly_graph], designs[weekly_arima], multiscale_counts, topology,
        ])

    va = ex.role == "validation"
    per, chosen = [], {}
    scores = {"recent_count": ex.recent_count.astype(float)}
    for name, X in designs.items():
        scores[name], chosen[name] = fitting.protocol_scores(ex, X, C_GRID)
    for name, s in scores.items():
        scored = ex[va].assign(score=s[va])
        origin_metrics = metrics_by_origin(scored, "score", KS).assign(model=name)
        quiet = scored[scored.recent_count.eq(0)]
        quiet_ap = {
            origin: average_precision(group.label.to_numpy(), group.score.to_numpy())
            for origin, group in quiet.groupby("origin")
        }
        origin_metrics["quiet_ap"] = origin_metrics.origin.map(quiet_ap)
        per.append(origin_metrics)
    per = pd.concat(per, ignore_index=True)
    metrics = ["ap", "quiet_ap", "roc_auc", "mrr", "p@100", "p@250"]
    summary = per.groupby("model")[metrics].mean().sort_values("ap", ascending=False)
    summary["C"] = pd.Series(chosen)
    per.to_csv(OUT / "per_origin.csv", index=False)
    summary.round(4).to_csv(OUT / "summary.csv")
    print(summary.round(4).to_string())
    refs = ("timestral_daily_90", "counts_730_logistic", "arima_daily_730",
            weekly_graph + " +long_counts", weekly_arima + " +long_counts")
    for ref in refs:
        if ref in scores:
            _, diff = bootstrap_tables(per, ["ap"], ref, cfg["metrics"]["bootstrap_samples"], cfg["metrics"]["seed"])
            diff.to_csv(OUT / f"paired_vs_{ref}.csv", index=False)
            print(f"\nAP difference vs {ref}:\n{diff.drop(columns='metric').to_string(index=False)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "forecast", "evaluate"])
    ap.add_argument("--model", choices=["timestral", "arima"], default="timestral")
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--weekly", action="store_true")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    cfg = load_config(CONFIG)
    if a.step == "prepare":
        prepare(cfg)
    elif a.step == "forecast":
        forecast(cfg, a.model, a.days, a.weekly, a.graph, a.batch)
    else:
        evaluate(cfg)


if __name__ == "__main__":
    main()
