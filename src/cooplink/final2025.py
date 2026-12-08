"""The one-time 2025 test of the six frozen models (docs/FROZEN_2025.md). Do not edit after freezing.

Fitting uses 2022 + 2023 only, with C fixed below. 2024 is model input (history) for the 2025 origins,
never a fitting or scoring year. Before 2025 is scored, every model must reproduce its frozen 2023 AP.

Usage:
    python -m cooplink.final2025 check            # 2023 reproduction from existing dev forecasts; no 2025
    python -m cooplink.final2025 forecast         # needs the 2020-2025 data (configs/final2025.yaml)
    python -m cooplink.final2025 score --final    # once
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd

from cooplink import improve
from cooplink.config import REPO_ROOT, load_config
from cooplink.evaluate import bootstrap_tables
from cooplink.fitting import _fit
from cooplink.mapping import forecast_matrix
from cooplink.metrics import metrics_by_origin
from cooplink.tasks import build_examples, make_origins

CONFIG = REPO_ROOT / "configs" / "final2025.yaml"
FC = REPO_ROOT / "data" / "forecasts" / "final2025"
OUT = REPO_ROOT / "outputs" / "final2025"
LONG = (30, 90, 365, 730)
TOLERANCE = 0.002

# name: (forecaster run or None, add long counts, C, frozen 2023 AP)
MODELS = {
    "original": ("timestral_daily_90_graph", False, 10.0, 0.7636),
    "improved": ("timestral_weekly_730_graph", False, 1000.0, 0.8497),
    "arima_730": ("arima_daily_730", False, 1.0, 0.8546),
    "counts": (None, True, 100.0, 0.8569),
    "improved_plus_counts": ("timestral_weekly_730_graph", True, 0.1, 0.8606),
    "arima_weekly_plus_counts": ("arima_weekly_730", True, 1000.0, 0.8618),
}
# (model, reference): the comparisons the report is allowed to lead with, on AP.
PRIMARY = (("improved", "original"), ("improved", "counts"), ("improved_plus_counts", "counts"),
           ("arima_weekly_plus_counts", "counts"))
# forecaster run: (model, days, weekly, graph)
RUNS = {
    "timestral_daily_90_graph": ("timestral", 90, False, True),
    "timestral_weekly_730_graph": ("timestral", 730, True, True),
    "arima_daily_730": ("arima", 730, False, False),
    "arima_weekly_730": ("arima", 730, True, False),
}


def design(run, long_counts, ex, panel, root) -> np.ndarray:
    parts = []
    if run:
        parts.append(forecast_matrix(ex, root / run))
    if long_counts:
        parts.append(improve.count_features(panel, ex, LONG))
    return np.column_stack(parts)


def score_role(ex, X, C, fit_roles, role) -> pd.Series:
    fit = ex.role.isin(fit_roles).to_numpy()
    here = (ex.role == role).to_numpy()
    return pd.Series(_fit(X[fit], ex.label.to_numpy()[fit], C).predict_proba(X[here])[:, 1], index=ex.index[here])


def reproduction(ex, panel, root, names) -> bool:
    va = ex[ex.role == "validation"]
    ok = True
    for name in names:
        run, lc, C, frozen = MODELS[name]
        s = score_role(ex, design(run, lc, ex, panel, root), C, ["train"], "validation")
        ap = metrics_by_origin(va.assign(score=s), "score", (10,)).ap.mean()
        good = abs(ap - frozen) <= TOLERANCE
        ok &= good
        print(f"{name:26s} 2023 AP {ap:.4f}  frozen {frozen:.4f}  {'ok' if good else 'MISMATCH'}")
    return ok


def check() -> None:
    cfg = load_config(improve.CONFIG)
    ex = pd.read_parquet(improve.OUT / "examples.parquet")
    panel, _ = improve.load_data(cfg)
    have = [n for n, (run, *_) in MODELS.items() if run is None or (improve.FC_ROOT / run).is_dir()]
    if not reproduction(ex, panel, improve.FC_ROOT, have):
        raise SystemExit("reproduction failed")
    print("not checked (no dev forecasts):", sorted(set(MODELS) - set(have)) or "none")


def final_origins(cfg) -> pd.DataFrame:
    t = cfg["task"]
    return make_origins(cfg["splits"], t["horizon_days"], t["origin_step_days"])


def forecast() -> None:
    cfg = load_config(CONFIG)
    origins = final_origins(cfg).origin
    for run, (model, days, weekly, graph) in RUNS.items():
        dev = improve.FC_ROOT / run
        if dev.is_dir():  # reuse the 2022-2023 forecasts already made
            (FC / run).mkdir(parents=True, exist_ok=True)
            for f in dev.glob("*.parquet"):
                if not (FC / run / f.name).exists():
                    shutil.copy(f, FC / run / f.name)
        improve.forecast(cfg, model, days, weekly, graph, 64, origins=origins, root=FC)


def score(final: bool) -> None:
    if not final:
        raise SystemExit("Refusing to score 2025 without --final.")
    if (OUT / "summary.csv").exists():
        raise SystemExit("2025 has already been scored.")
    cfg = load_config(CONFIG)
    panel, events = improve.load_data(cfg)
    w = cfg["task"]["graph_window_days"]
    ex = build_examples(panel, events, final_origins(cfg), w, w)
    if not reproduction(ex, panel, FC, MODELS):
        raise SystemExit("2023 reproduction failed; 2025 was not scored")
    test = ex[ex.role == "test"]
    ks = tuple(cfg["metrics"]["precision_at_k"])
    per = []
    for name, (run, lc, C, _) in MODELS.items():
        s = score_role(ex, design(run, lc, ex, panel, FC), C, ["train", "validation"], "test")
        per.append(metrics_by_origin(test.assign(score=s), "score", ks).assign(model=name))
    per = pd.concat(per, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    per.to_csv(OUT / "per_origin.csv", index=False)
    metrics = ["ap", "roc_auc", *[f"p@{k}" for k in ks], "mrr"]
    summary = per.groupby("model")[metrics].mean().sort_values("ap", ascending=False)
    summary.round(4).to_csv(OUT / "summary.csv")
    print(summary.round(4).to_string())
    n, seed = cfg["metrics"]["bootstrap_samples"], cfg["metrics"]["seed"]
    rows = []
    for model, ref in PRIMARY:
        _, d = bootstrap_tables(per[per.model.isin([model, ref])], ["ap"], ref, n, seed)
        rows.append(d.assign(reference=ref))
    primary = pd.concat(rows, ignore_index=True)
    primary.to_csv(OUT / "primary_comparisons.csv", index=False)
    print(primary.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["check", "forecast", "score"])
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    {"check": check, "forecast": forecast, "score": lambda: score(a.final)}[a.step]()


if __name__ == "__main__":
    main()
