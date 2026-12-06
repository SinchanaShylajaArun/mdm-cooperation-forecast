"""Score every model on one split and write per-origin and summary tables.

Leakage guard: by default only the validation year is scored. The test year needs ``--final``, which is
meant to be used once, after every model and every choice is frozen.

Outputs (outputs/results_<split>/):
    per_origin.csv            every metric, per model and origin
    summary.csv               macro averages (main models)
    summary_ci.csv            the same with 95% bootstrap intervals over origins (SPEC D16)
    paired_vs_<ref>.csv       paired bootstrap of (model - reference) for AP, ROC-AUC, MRR
    ablations.csv             full-vector mapping and expanding-window refit (SPEC D10, D12)
    calibration.csv           Brier score per learned model (probabilities only), with the no-skill reference
    reliability.csv           10-bin reliability table per learned model, pooled over origins
    slices.csv                AP / ROC-AUC / P@K within pairs active vs inactive in the last 30 days
    post_hoc.csv              with --post-hoc only: ablations added after the final test run (see POST_HOC);
                              main tables are not touched

Usage:
    uv run python -m cooplink.evaluate                    # validation (2023)
    uv run python -m cooplink.evaluate --split test --final
    uv run python -m cooplink.evaluate --post-hoc [--split test --final]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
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
    scores.update(forecast_scores(examples, REPO_ROOT / cfg["paths"]["forecasts"]))
    return scores


# The proposal's model; every other model is compared against it in the paired bootstrap.
REFERENCE = "timestral_graph"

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


# Ablations: (forecast dir or "logistic_topology", mapping mode, refit scheme).
ABLATIONS = {
    "arima [full vector]": ("arima", "full_vector", "protocol"),
    "timestral_count_only [full vector]": ("timestral_count_only", "full_vector", "protocol"),
    "timestral_graph [full vector]": ("timestral_graph", "full_vector", "protocol"),
    "arima [expanding]": ("arima", "summary", "expanding"),
    "timestral_count_only [expanding]": ("timestral_count_only", "summary", "expanding"),
    "timestral_graph [expanding]": ("timestral_graph", "summary", "expanding"),
    "logistic_topology [expanding]": ("logistic_topology", None, "expanding"),
}


# Added after the final test run, so they cannot have influenced any frozen choice. Each is compared with
# the main-run model it varies (paired bootstrap over origins).
POST_HOC = {
    "timestral_count_only_28m": "timestral_count_only",     # D17: smaller checkpoint
    "timestral_graph_28m": "timestral_graph",
    "timestral_count_only_mentions": "timestral_count_only",  # D5: forecast NumMentions sums
    "arima_mentions": "arima",
}


def post_hoc(examples: pd.DataFrame, role: str, ks: tuple[int, ...], n: int, seed: int, root: Path):
    from cooplink.mapping import forecast_model_scores

    names = [m for m in POST_HOC if (root / m).is_dir()]
    bases = sorted({POST_HOC[m] for m in names})
    scores = {m: forecast_model_scores(examples, root / m)[0] for m in [*names, *bases]}
    per, summary = evaluate(examples, scores, role, ks)
    diffs = []
    for m in names:
        _, d = bootstrap_tables(per[per.model.isin([m, POST_HOC[m]])], ["ap", "roc_auc", "mrr"], POST_HOC[m], n, seed)
        diffs.append(d.rename(columns={"model": "variant"}).assign(compared_with=POST_HOC[m]))
    return summary, pd.concat(diffs, ignore_index=True) if diffs else pd.DataFrame()


# Models whose scores are probabilities (fitted logistic maps); heuristics are rankings only.
PROBABILISTIC = ("logistic_topology", *FORECAST_MODELS)
SLICE_KS = (10, 50, 100)


def diagnostics(examples: pd.DataFrame, scores: dict[str, pd.Series], role: str, bins: int = 10):
    """Calibration (Brier, reliability) and active/inactive slices for one split."""
    split = examples[examples["role"] == role]
    y = split["label"].to_numpy()
    cal, rel = [], []
    for m in (m for m in PROBABILISTIC if m in scores):
        p = scores[m].loc[split.index].to_numpy()
        per = split.assign(p=p).groupby("origin").apply(
            lambda g: pd.Series({"brier": float(np.mean((g.p - g.label) ** 2)),
                                 "ref": float(g.label.mean() * (1 - g.label.mean()))}))
        cal.append({"model": m, "brier": per.brier.mean(), "no_skill_brier": per.ref.mean(),
                    "brier_skill": 1 - per.brier.mean() / per.ref.mean()})
        b = np.minimum((p * bins).astype(int), bins - 1)
        for k in range(bins):
            sel = b == k
            if sel.any():
                rel.append({"model": m, "bin": f"{k / bins:.1f}-{(k + 1) / bins:.1f}", "n": int(sel.sum()),
                            "mean_predicted": float(p[sel].mean()), "observed_rate": float(y[sel].mean())})
    slices = []
    for name, mask in (("active_last_30", split["recent_count"] > 0), ("inactive_last_30", split["recent_count"] == 0)):
        sub = split[mask]
        for m, s in scores.items():
            met = metrics_by_origin(sub.assign(score=s.loc[sub.index]), "score", SLICE_KS).drop(columns="mrr")
            slices.append({"slice": name, "model": m, "pairs_per_origin": float(met.n.mean()),
                           "positive_rate": float((met.positives / met.n).mean()),
                           **met.drop(columns=["origin", "positives", "n"]).mean().to_dict()})
    return (pd.DataFrame(cal).sort_values("brier").round(4), pd.DataFrame(rel).round(4),
            pd.DataFrame(slices).sort_values(["slice", "ap"], ascending=[True, False]).round(4))


def write_diagnostics(examples, scores, role, out: Path) -> None:
    cal, rel, sl = diagnostics(examples, scores, role)
    cal.to_csv(out / "calibration.csv", index=False)
    rel.to_csv(out / "reliability.csv", index=False)
    sl.to_csv(out / "slices.csv", index=False)
    print(f"\nCalibration ({role}):\n{cal.to_string(index=False)}")
    print(f"\nSlices ({role}):\n{sl[['slice', 'model', 'pairs_per_origin', 'positive_rate', 'ap', 'roc_auc']].to_string(index=False)}")


def ablation_scores(examples: pd.DataFrame, role: str, horizon: int, root: Path) -> dict[str, pd.Series]:
    from cooplink import fitting
    from cooplink.baselines.logistic_topology import topology_matrix
    from cooplink.mapping import forecast_matrix

    out = {}
    for name, (src, mode, scheme) in ABLATIONS.items():
        if src == "logistic_topology":
            X = topology_matrix(examples)
        else:
            d = root / src
            if not d.is_dir():
                continue
            X = forecast_matrix(examples, d, mode)
        if scheme == "protocol":
            out[name] = fitting.protocol_scores(examples, X)[0]
        else:
            C, _ = fitting.select_C(examples, X)
            out[name] = fitting.expanding_scores(examples, X, C, role, horizon)
    return out


def bootstrap_tables(per_origin: pd.DataFrame, metrics: list[str], reference: str, n: int, seed: int):
    """Mean and 95% interval over origins per model, and paired (model - reference) differences.

    Origins are resampled with replacement; the same resample is used for every model (paired).
    """
    rng = np.random.default_rng(seed)
    origins = np.sort(per_origin["origin"].unique())
    idx = rng.integers(0, len(origins), (n, len(origins)))
    ci_rows, diff_rows = [], []
    for m in metrics:
        wide = per_origin.pivot(index="origin", columns="model", values=m).loc[origins]
        boots = {c: wide[c].to_numpy()[idx].mean(axis=1) for c in wide.columns}
        for c in wide.columns:
            ci_rows.append({"model": c, "metric": m, "mean": wide[c].mean(),
                            "lo": np.quantile(boots[c], .025), "hi": np.quantile(boots[c], .975)})
            if c != reference and reference in wide:
                d = wide[c].to_numpy() - wide[reference].to_numpy()
                bd = boots[c] - boots[reference]
                diff_rows.append({"model": c, "metric": m, "diff": d.mean(),
                                  "lo": np.quantile(bd, .025), "hi": np.quantile(bd, .975),
                                  "origins_better": int((d > 0).sum()), "origins": len(d)})
    return pd.DataFrame(ci_rows).round(4), pd.DataFrame(diff_rows).round(4)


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
    ap.add_argument("--post-hoc", action="store_true", help="score only the post-hoc ablations (POST_HOC)")
    ap.add_argument("--diagnostics", action="store_true",
                    help="only write calibration, reliability and slice tables (main tables untouched)")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("Refusing to score the test year without --final. Freeze every choice first.")

    cfg = load_config(args.config) if args.config else load_config()
    examples = pd.read_parquet(REPO_ROOT / cfg["paths"]["examples"])
    if args.split != "test":
        # Test rows are not even loaded into fitting unless the test year is being scored.
        examples = examples[examples["role"] != "test"]
    out = REPO_ROOT / cfg["paths"]["outputs"] / f"results_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    mcfg = cfg["metrics"]
    if args.post_hoc:
        summary, diffs = post_hoc(examples, args.split, tuple(mcfg["precision_at_k"]),
                                  mcfg["bootstrap_samples"], mcfg["seed"], REPO_ROOT / cfg["paths"]["forecasts"])
        summary.to_csv(out / "post_hoc.csv")
        diffs.to_csv(out / "post_hoc_paired.csv", index=False)
        print(f"Post-hoc ablations ({args.split}):\n{summary.to_string()}\n")
        print(diffs.to_string(index=False))
        return

    scores = all_scores(examples, cfg)
    write_diagnostics(examples, scores, args.split, out)
    if args.diagnostics:
        return
    per_origin, summary = evaluate(examples, scores, args.split, tuple(cfg["metrics"]["precision_at_k"]))

    per_origin.to_csv(out / "per_origin.csv", index=False)
    summary.to_csv(out / "summary.csv")
    print(f"Macro averages over {per_origin['origin'].nunique()} origins ({args.split}):")
    print(summary.to_string())

    ci, diffs = bootstrap_tables(per_origin, ["ap", "roc_auc", "mrr", "p@100"], REFERENCE,
                                 mcfg["bootstrap_samples"], mcfg["seed"])
    ci.to_csv(out / "summary_ci.csv", index=False)
    diffs.to_csv(out / f"paired_vs_{REFERENCE}.csv", index=False)
    print(f"\nAP difference vs {REFERENCE} (paired bootstrap 95% CI over origins):")
    print(diffs[diffs.metric == "ap"].drop(columns="metric").to_string(index=False))

    abl = ablation_scores(examples, args.split, cfg["task"]["horizon_days"], REPO_ROOT / cfg["paths"]["forecasts"])
    ab_per, ab_sum = evaluate(examples, abl, args.split, tuple(mcfg["precision_at_k"]))
    ab_per.to_csv(out / "ablations_per_origin.csv", index=False)
    ab_sum.to_csv(out / "ablations.csv")
    print("\nAblations:")
    print(ab_sum.to_string())


if __name__ == "__main__":
    main()
