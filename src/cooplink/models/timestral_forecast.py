"""Step 10: zero-shot Timestral forecasts of the next 30 days of each pair's event counts (SPEC §1.4, D9, D17).

Variants:
- count_only:      target = 90 days of counts
- graph:           target = 90 days of counts; past-only covariates = Jaccard and log1p(PA) on the same days
- count_only_119:  ablation; target = 119 days of counts, i.e. all raw history the graph variant's 30-day
                   rolling features indirectly see, so count_only vs graph is not confounded by history length

One Parquet per origin under data/forecasts/timestral_<variant>[_28m][_mentions]/; existing origins are skipped.

Post-hoc ablations (added after the final test run; reported separately, never in the main table):
- ``--size 28M``: Timestral-28M instead of 209M (SPEC D17)
- ``--series mentions``: forecast daily NumMentions sums instead of event counts (SPEC D5)

Usage:
    uv run python -m cooplink.models.timestral_forecast --variant count_only
    uv run python -m cooplink.models.timestral_forecast --variant graph --origins 2023-06-28   # one origin
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cooplink.config import REPO_ROOT, load_config
from cooplink.features.graph import rolling_graph_features
from cooplink.models.forecast_inputs import QUANTILES, context_window, forecast_frame, load_series, origin_path
from cooplink.tasks import make_origins

VARIANTS = ("count_only", "graph", "count_only_119")


def variant_context_days(variant: str, context_days: int, graph_window: int) -> int:
    return context_days + graph_window - 1 if variant == "count_only_119" else context_days


def build_inputs(panel, graph, origin, variant, context_days, graph_window):
    days = variant_context_days(variant, context_days, graph_window)
    ctx = context_window(panel, origin, days).T.to_numpy(np.float32)            # (pairs, days)
    cov = None
    if variant == "graph":
        jac = context_window(graph["jaccard"], origin, days).T.to_numpy(np.float32)
        pa = np.log1p(context_window(graph["preferential_attachment"], origin, days).T.to_numpy(np.float32))
        cov = np.stack([jac, pa], axis=1)                                         # (pairs, 2, days)
    return ctx, cov


def forecast_origin(model, ctx, cov, horizon, batch):
    """Median, 0.1 / 0.9 quantiles, and the mean (average of all output quantiles) per day."""
    out = {k: [] for k in (*QUANTILES, "mean")}
    for i in range(0, len(ctx), batch):
        n = len(ctx[i:i + batch])
        kw = {"past_covariates": cov[i:i + batch]} if cov is not None else {}
        f = model.forecast(ctx[i:i + batch], horizon, **kw)
        for name, q in QUANTILES.items():
            out[name].append(np.asarray(f.quantile(q)).reshape(n, horizon))
        out["mean"].append(np.asarray(f.quantiles).reshape(n, horizon, -1).mean(axis=-1))
    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--origins", nargs="*", help="YYYY-MM-DD origins (default: all train/validation/test)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--size", choices=["209M", "28M"], default="209M")
    ap.add_argument("--series", choices=["counts", "mentions"], default="counts")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    task, tcfg = cfg["task"], cfg["timestral"]

    import torch
    from timestral import TimestralForecaster

    torch.manual_seed(cfg["metrics"]["seed"])
    small = args.size == "28M"
    model = TimestralForecaster.from_pretrained(tcfg["small_model_id" if small else "model_id"], device="cpu",
                                                revision=tcfg["small_revision" if small else "revision"])

    panel = load_series(cfg, args.series).astype(np.float32)
    graph = None
    if args.variant == "graph":
        events = pd.read_parquet(REPO_ROOT / cfg["data"]["clean_path"])
        pairs = [tuple(c.split("-")) for c in panel.columns]
        graph = rolling_graph_features(events, panel.index, pairs, task["graph_window_days"])

    origins = make_origins(cfg["splits"], task["horizon_days"], task["origin_step_days"])["origin"]
    if args.origins:
        origins = pd.to_datetime(args.origins)
    name = f"timestral_{args.variant}" + ("_28m" if small else "") + ("_mentions" if args.series == "mentions" else "")
    out_dir = REPO_ROOT / cfg["paths"]["forecasts"] / name
    out_dir.mkdir(parents=True, exist_ok=True)

    for k, origin in enumerate(origins, 1):
        path = origin_path(out_dir, origin)
        if path.exists():
            continue
        t0 = time.time()
        ctx, cov = build_inputs(panel, graph, origin, args.variant, task["context_days"], task["graph_window_days"])
        q = forecast_origin(model, ctx, cov, task["horizon_days"], args.batch)
        forecast_frame(origin, list(panel.columns), q).to_parquet(path, index=False)
        print(f"[{name}] {k}/{len(origins)} {origin.date()}: {len(ctx)} series in {time.time() - t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
