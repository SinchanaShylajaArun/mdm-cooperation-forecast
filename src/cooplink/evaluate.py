"""Score every model on one split and write per-origin and summary tables.

Leakage guard: by default only the validation year is scored. The test year needs ``--final``, which is
meant to be used once, after every model and every choice is frozen.

Usage:
    uv run python -m cooplink.evaluate                    # validation (2023)
    uv run python -m cooplink.evaluate --split test --final
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cooplink.baselines.heuristics import heuristic_scores
from cooplink.config import REPO_ROOT, load_config
from cooplink.metrics import metrics_by_origin


def all_scores(examples: pd.DataFrame, cfg: dict) -> dict[str, pd.Series]:
    """Every model's score column for every example. Models fitted on earlier years add theirs here."""
    scores = heuristic_scores(examples)
    try:
        from cooplink.baselines.logistic_topology import logistic_topology_scores
    except ImportError:
        pass
    else:
        scores["logistic_topology"] = logistic_topology_scores(examples, cfg)
    scores.update(forecast_scores(examples))
    return scores


FORECAST_MODELS = ("timestral_count_only", "timestral_graph", "timestral_count_only_119", "arima", "prophet")


def forecast_scores(examples: pd.DataFrame, forecast_root: Path | None = None) -> dict[str, pd.Series]:
    """Mapped forecast models whose forecasts cover every origin in ``examples``; others are skipped."""
    from cooplink.mapping import forecast_model_scores

    root = forecast_root or REPO_ROOT / "data" / "forecasts"
    out = {}
    for name in FORECAST_MODELS:
        d = root / name
        if not d.is_dir():
            continue
        try:
            out[name], C = forecast_model_scores(examples, d)
        except ValueError as e:
            print(f"skipping {name}: {e}")
            continue
        print(f"{name}: C = {C}")
    return out


def evaluate(examples: pd.DataFrame, scores: dict[str, pd.Series], role: str, ks: tuple[int, ...]):
    split = examples[examples["role"] == role]
    per_origin = []
    for name, s in scores.items():
        m = metrics_by_origin(split.assign(score=s.loc[split.index]), "score", ks)
        per_origin.append(m.assign(model=name))
    per_origin = pd.concat(per_origin, ignore_index=True)
    metric_cols = ["ap", "roc_auc", *[f"p@{k}" for k in ks], "mrr"]
    summary = (
        per_origin.groupby("model")[metric_cols].mean()
        .sort_values("ap", ascending=False).round(4)
    )
    return per_origin, summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    ap.add_argument("--final", action="store_true", help="required to score the test year")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("Refusing to score the test year without --final. Freeze every choice first.")

    cfg = load_config(args.config) if args.config else load_config()
    examples = pd.read_parquet(REPO_ROOT / "data" / "processed" / "examples.parquet")
    if args.split != "test":
        # Test rows are not even loaded into fitting unless the test year is being scored.
        examples = examples[examples["role"] != "test"]
    scores = all_scores(examples, cfg)
    per_origin, summary = evaluate(examples, scores, args.split, tuple(cfg["metrics"]["precision_at_k"]))

    out = REPO_ROOT / "outputs" / f"results_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    per_origin.to_csv(out / "per_origin.csv", index=False)
    summary.to_csv(out / "summary.csv")
    print(f"Macro averages over {per_origin['origin'].nunique()} origins ({args.split}):")
    print(summary.to_string())


if __name__ == "__main__":
    main()
