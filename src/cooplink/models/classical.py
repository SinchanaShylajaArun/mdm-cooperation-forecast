"""Step 11: classical per-pair forecasters, ARIMA and Prophet (proposal baseline 2, SPEC D13).

Both see exactly Timestral's count-only input (the 90 days ending at the origin), forecast 30 days, and write
the shared output format (median, q10, q90, mean per day; see ``forecast_inputs``):

- ARIMA(1,0,1) with a constant (statsmodels). Point forecast = mean = median; q10/q90 from the 80% interval.
- Prophet with weekly seasonality only (90 days is too short for yearly). yhat = mean = median; q10/q90 from
  an 80% uncertainty interval.

Forecasts are clipped at 0. A constant history (e.g. all zeros) is forecast as that constant without fitting;
a fit that raises falls back to the history mean. Both cases are counted in ``<origin>.status.json``.

Usage:
    uv run python -m cooplink.models.classical --model arima
    uv run python -m cooplink.models.classical --model prophet --workers 6
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from cooplink.config import REPO_ROOT, load_config
from cooplink.models.forecast_inputs import context_window, forecast_frame, load_series, origin_path
from cooplink.tasks import make_origins

MODELS = ("arima", "prophet")


def _constant(value: float, h: int) -> dict[str, np.ndarray]:
    v = np.full(h, max(value, 0.0))
    return {"med": v, "q10": v, "q90": v, "mean": v}


def forecast_arima(y: np.ndarray, h: int) -> dict[str, np.ndarray]:
    from statsmodels.tsa.arima.model import ARIMA

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(y, order=(1, 0, 1), trend="c").fit()
        fc = res.get_forecast(h)
        mean = np.asarray(fc.predicted_mean)
        lo, hi = np.asarray(fc.conf_int(alpha=0.2)).T
    return {"med": mean, "q10": lo, "q90": hi, "mean": mean}


def forecast_prophet(y: np.ndarray, h: int, last_day: pd.Timestamp) -> dict[str, np.ndarray]:
    from prophet import Prophet

    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.ERROR)
    ds = pd.date_range(end=last_day, periods=len(y), freq="D")
    m = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False,
                interval_width=0.8, uncertainty_samples=200)
    m.fit(pd.DataFrame({"ds": ds, "y": y}))
    fut = m.predict(pd.DataFrame({"ds": pd.date_range(last_day + pd.Timedelta(days=1), periods=h)}))
    mean = fut["yhat"].to_numpy()
    return {"med": mean, "q10": fut["yhat_lower"].to_numpy(), "q90": fut["yhat_upper"].to_numpy(), "mean": mean}


def forecast_one(args) -> tuple[dict[str, np.ndarray], str]:
    model, y, h, last_day = args
    if np.all(y == y[0]):
        return _constant(float(y[0]), h), "constant"
    try:
        out = forecast_arima(y, h) if model == "arima" else forecast_prophet(y, h, last_day)
        return {k: np.clip(v, 0, None) for k, v in out.items()}, "fitted"
    except Exception:
        return _constant(float(y.mean()), h), "fallback"


def forecast_panel_origin(model, panel, origin, context_days, h, workers):
    ctx = context_window(panel, origin, context_days)
    jobs = [(model, ctx[c].to_numpy(float), h, origin) for c in panel.columns]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(forecast_one, jobs, chunksize=16))
    else:
        results = [forecast_one(j) for j in jobs]
    q = {k: np.stack([r[0][k] for r in results]) for k in ("med", "q10", "q90", "mean")}
    status = pd.Series([r[1] for r in results]).value_counts().to_dict()
    return q, status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--origins", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--series", choices=["counts", "mentions"], default="counts",
                    help="mentions = post-hoc D5 sensitivity (forecast NumMentions sums)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    task = cfg["task"]

    panel = load_series(cfg, args.series).astype(float)
    origins = make_origins(cfg["splits"], task["horizon_days"], task["origin_step_days"])["origin"]
    if args.origins:
        origins = pd.to_datetime(args.origins)
    name = args.model + ("_mentions" if args.series == "mentions" else "")
    out_dir = REPO_ROOT / cfg["paths"]["forecasts"] / name
    out_dir.mkdir(parents=True, exist_ok=True)

    for k, origin in enumerate(origins, 1):
        path = origin_path(out_dir, origin)
        if path.exists():
            continue
        t0 = time.time()
        q, status = forecast_panel_origin(args.model, panel, origin, task["context_days"],
                                          task["horizon_days"], args.workers)
        forecast_frame(origin, list(panel.columns), q).to_parquet(path, index=False)
        path.with_suffix(".status.json").write_text(json.dumps(status))
        print(f"[{name}] {k}/{len(origins)} {origin.date()}: {status} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
