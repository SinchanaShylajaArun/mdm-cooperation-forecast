"""Step 13: report figures from the evaluation outputs of one split.

Reads outputs/results_<split>/ (written by ``cooplink.evaluate``) and writes PNG + PDF figures to
outputs/figures_<split>/:
    ap_ci          AP of every model with its 95% bootstrap interval over origins
    ap_by_origin   AP per origin for the key models
    precision_at_k Precision@K against K for the key models

Usage:
    uv run python -m cooplink.figures                  # validation
    uv run python -m cooplink.figures --split test     # only after the --final evaluation
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from cooplink.config import REPO_ROOT, load_config  # noqa: E402

# Fixed model -> colour (categorical slots 1-5 of the dataviz reference palette, validated for CVD),
# plus a marker so identity never rests on colour alone.
KEY_MODELS = {
    "arima": ("ARIMA", "#257de0", "o"),
    "prophet": ("Prophet", "#f47230", "s"),
    "timestral_count_only": ("Timestral (counts)", "#00b894", "^"),
    "timestral_graph": ("Timestral (+graph)", "#f2a600", "D"),
    "logistic_topology": ("Logistic topology", "#ee7fac", "v"),
}
LABELS = {
    **{k: v[0] for k, v in KEY_MODELS.items()},
    "timestral_count_only_119": "Timestral (counts, 119 d)",
    "recent_count": "Recent count",
    "persistence": "Persistence",
    "common_neighbors": "Common neighbours",
    "preferential_attachment": "Pref. attachment",
    "jaccard": "Jaccard",
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REFERENCE = "timestral_graph"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def ap_ci(ci: pd.DataFrame, split: str):
    d = ci[ci.metric == "ap"].sort_values("mean")
    fig, ax = plt.subplots(figsize=(6, 4))
    y = range(len(d))
    for i, r in enumerate(d.itertuples()):
        c = "#f2a600" if r.model == REFERENCE else "#257de0"
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.plot(r.mean, i, "o", color=c, ms=7, mec="white", mew=1.5)
        ax.text(r.hi + 0.004, i, f"{r.mean:.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(list(y), [LABELS.get(m, m) for m in d.model], fontsize=8, color=INK)
    ax.set_xlabel("Average precision (mean over origins, 95% bootstrap interval)", fontsize=8, color=INK2)
    ax.set_title(f"Average precision by model ({split})", fontsize=10, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    return fig


def ap_by_origin(per: pd.DataFrame, split: str):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for m, (label, c, mk) in KEY_MODELS.items():
        d = per[per.model == m].sort_values("origin")
        ax.plot(d.origin, d.ap, color=c, lw=2, marker=mk, ms=6, mec="white", mew=1, label=label)
    ax.set_ylabel("Average precision", fontsize=8, color=INK2)
    ax.set_title(f"Average precision at each forecast origin ({split})", fontsize=10, color=INK, loc="left")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _style(ax)
    return fig


def precision_at_k(summary: pd.DataFrame, split: str):
    ks = sorted(int(c[2:]) for c in summary.columns if c.startswith("p@"))
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for m, (label, c, mk) in KEY_MODELS.items():
        v = [summary.loc[m, f"p@{k}"] for k in ks]
        ax.plot(ks, v, color=c, lw=2, marker=mk, ms=6, mec="white", mew=1, label=label)
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlabel("K (top-K pairs per origin)", fontsize=8, color=INK2)
    ax.set_ylabel("Precision@K", fontsize=8, color=INK2)
    ax.set_title(f"Precision@K ({split})", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False)
    _style(ax)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    root = REPO_ROOT / cfg["paths"]["outputs"]
    res = root / f"results_{args.split}"
    if not (res / "summary_ci.csv").exists():
        raise SystemExit(f"run `python -m cooplink.evaluate --split {args.split}` first")
    out = root / f"figures_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    per = pd.read_csv(res / "per_origin.csv", parse_dates=["origin"])
    summary = pd.read_csv(res / "summary.csv", index_col="model")
    ci = pd.read_csv(res / "summary_ci.csv")
    for name, fig in [("ap_ci", ap_ci(ci, args.split)), ("ap_by_origin", ap_by_origin(per, args.split)),
                      ("precision_at_k", precision_at_k(summary, args.split))]:
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=200)
        plt.close(fig)
        print(f"wrote {out / name}.png/.pdf")


if __name__ == "__main__":
    main()
