"""Write the report's LaTeX tables from the evaluation outputs (no numbers typed by hand).

Reads outputs/<results_validation|results_test>/ for the chosen config and writes report/tables/<prefix>*.tex.

Usage:
    uv run python scripts/make_tables.py                                      # main (English-only) run
    uv run python scripts/make_tables.py --config configs/translingual.yaml --prefix tl_
    uv run python scripts/make_tables.py --compare configs/translingual.yaml   # English vs English+translated
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cooplink.config import REPO_ROOT, load_config

NAMES = {
    "arima": "ARIMA(1,0,1)",
    "prophet": "Prophet",
    "timestral_count_only_119": "Timestral, counts, 119\\,d$^\\dagger$",
    "timestral_count_only": "Timestral, counts",
    "timestral_graph": "Timestral + graph (proposed)",
    "logistic_topology": "Logistic topology",
    "common_neighbors": "Common neighbours",
    "preferential_attachment": "Pref.\\ attachment",
    "recent_count": "Recent count (30\\,d)",
    "jaccard": "Jaccard",
    "persistence": "Persistence (30\\,d)",
    "timestral_count_only_28m": "Timestral-28M, counts",
    "timestral_graph_28m": "Timestral-28M + graph",
    "timestral_count_only_mentions": "Timestral, counts, mention-weighted",
    "arima_mentions": "ARIMA, mention-weighted",
}


def name(m: str) -> str:
    if " [" in m:
        base, tag = m.split(" [")
        return f"{NAMES.get(base, base)} [{tag.rstrip(']')}]"
    return NAMES.get(m, m.replace("_", "\\_"))


def f3(x) -> str:
    return "--" if pd.isna(x) else f"{x:.3f}"


def signed(x) -> str:
    return "0.000" if abs(x) < 5e-4 else f"{x:+.3f}".replace("-", "$-$")


def bold_max(col: pd.Series) -> list[str]:
    best = col.max()
    return [f"\\textbf{{{f3(v)}}}" if abs(v - best) < 5e-5 else f3(v) for v in col]


def table(body: list[str], cols: str, header: str, caption: str, label: str, size: str = "\\small") -> str:
    return "\n".join([
        "\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
        f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header + " \\\\", "\\midrule", *body,
        "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def main_results(res: Path, split: str) -> str:
    s = pd.read_csv(res / "summary.csv", index_col="model")
    ci = pd.read_csv(res / "summary_ci.csv").query("metric == 'ap'").set_index("model")
    cal = pd.read_csv(res / "calibration.csv").set_index("model") if (res / "calibration.csv").exists() else None
    s = s.sort_values("ap", ascending=False)
    cols = {c: bold_max(s[c]) for c in ["ap", "roc_auc", "p@10", "p@100", "p@500", "mrr"]}
    brier = {}
    if cal is not None:
        best = cal.brier.min()
        brier = {m: (f"\\textbf{{{f3(v)}}}" if v == best else f3(v)) for m, v in cal.brier.items()}
    body = []
    for i, m in enumerate(s.index):
        ap = f"{cols['ap'][i]} {{\\scriptsize[{ci.loc[m, 'lo']:.3f}, {ci.loc[m, 'hi']:.3f}]}}"
        body.append(f"{name(m)} & {ap} & {cols['roc_auc'][i]} & {cols['p@10'][i]} & {cols['p@100'][i]} & "
                    f"{cols['p@500'][i]} & {cols['mrr'][i]} & {brier.get(m, '--')} \\\\")
    year = {"test": "2024 test", "validation": "2023 validation"}[split]
    return table(
        body, "lrrrrrrr",
        "Model & AP [95\\% CI] & ROC-AUC & P@10 & P@100 & P@500 & MRR & Brier",
        f"Results on the {year} year: macro averages over 12 non-overlapping 30-day windows, 1{{,}}225 candidate "
        "pairs each. Brackets: 95\\% bootstrap interval over windows. Brier only for models that output "
        "probabilities. $^\\dagger$Ablation with a longer context. Best value per column in bold.",
        f"tab:results_{split}", size="\\small\\setlength{\\tabcolsep}{4pt}")


def paired(res: Path, split: str) -> str:
    d = pd.read_csv(res / "paired_vs_timestral_graph.csv")
    ap, auc, mrr = (d[d.metric == m].set_index("model") for m in ("ap", "roc_auc", "mrr"))
    body = []
    for m in ap.sort_values("diff", ascending=False).index:
        r = ap.loc[m]
        body.append(f"{name(m)} & {signed(r['diff'])} & [{signed(r.lo)}, {signed(r.hi)}] & "
                    f"{int(r.origins_better)}/{int(r.origins)} & {signed(auc.loc[m, 'diff'])} & "
                    f"{signed(mrr.loc[m, 'diff'])} \\\\")
    return table(
        body, "lrcccc", "Model & $\\Delta$AP & 95\\% CI & Windows better & $\\Delta$ROC-AUC & $\\Delta$MRR",
        "Paired comparison with the proposed model (Timestral + graph covariates) on the 2024 test year. "
        "$\\Delta$ = model $-$ proposed, averaged over windows; the interval resamples windows, paired.",
        f"tab:paired_{split}")


def slices(res: Path, split: str) -> str:
    s = pd.read_csv(res / "slices.csv")
    keep = ["arima", "prophet", "timestral_count_only", "timestral_graph", "logistic_topology",
            "common_neighbors", "preferential_attachment", "recent_count"]
    a = s[s.slice == "active_last_30"].set_index("model").loc[keep]
    i = s[s.slice == "inactive_last_30"].set_index("model").loc[keep]
    ba, bi = bold_max(a.ap), bold_max(i.ap)
    body = [f"{name(m)} & {ba[k]} & {f3(a.loc[m, 'roc_auc'])} & {bi[k]} & {f3(i.loc[m, 'roc_auc'])} \\\\"
            for k, m in enumerate(keep)]
    head = (f"& \\multicolumn{{2}}{{c}}{{Active ({a.pairs_per_origin.iloc[0]:.0f} pairs, "
            f"{a.positive_rate.iloc[0]:.0%} pos.)}} & \\multicolumn{{2}}{{c}}{{Inactive "
            f"({i.pairs_per_origin.iloc[0]:.0f} pairs, {i.positive_rate.iloc[0]:.0%} pos.)}} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nModel & AP & ROC-AUC & AP & ROC-AUC").replace("%", "\\%")
    return table(body, "lcccc", head,
                 "Results within pairs that were active (at least one event) or inactive in the 30 days before "
                 "the origin, 2024 test. Pairs per window and positive rate are averages over windows.",
                 f"tab:slices_{split}")


def ablations(val: Path, test: Path) -> str:
    rows = []
    for res, col in ((val, "val"), (test, "test")):
        a = pd.read_csv(res / "ablations.csv", index_col="model")["ap"].rename(col)
        rows.append(a)
        if (res / "post_hoc.csv").exists():
            rows.append(pd.read_csv(res / "post_hoc.csv", index_col="model")["ap"].rename(col))
    val_ap = pd.concat([r for r in rows if r.name == "val"])
    test_ap = pd.concat([r for r in rows if r.name == "test"])
    main_val = pd.read_csv(val / "summary.csv", index_col="model").ap
    main_test = pd.read_csv(test / "summary.csv", index_col="model").ap
    groups = [
        ("Mapping: full 30-day median vector instead of summaries (D10)", "[full vector]"),
        ("Refit at every origin on all matured labels (D12)", "[expanding]"),
    ]
    body = []
    for title, tag in groups:
        body.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for m in [x for x in test_ap.index if x.endswith(tag)]:
            base = m.split(" [")[0]
            body.append(f"\\quad {NAMES[base]} & {f3(val_ap[m])} & {signed(val_ap[m] - main_val[base])} & "
                        f"{f3(test_ap[m])} & {signed(test_ap[m] - main_test[base])} \\\\")
    from cooplink.evaluate import POST_HOC
    ph = [m for m in POST_HOC if m in test_ap.index]
    if ph:
        body.append("\\multicolumn{5}{l}{\\emph{Post hoc, added after the test run: model size (D17), "
                    "mention weighting (D5)}} \\\\")
        for m in ph:
            base = POST_HOC[m]
            body.append(f"\\quad {NAMES[m]} & {f3(val_ap[m])} & {signed(val_ap[m] - main_val[base])} & "
                        f"{f3(test_ap[m])} & {signed(test_ap[m] - main_test[base])} \\\\")
    return table(body, "lcccc", "Variant & Val AP & $\\Delta$ & Test AP & $\\Delta$",
                 "Ablations. $\\Delta$ is the AP change against the same model in its main configuration "
                 "(Table~\\ref{tab:results_test}). Post-hoc variants changed no frozen choice.",
                 "tab:ablations")


def compare(en: Path, tl: Path) -> str:
    a, b = (pd.read_csv(r / "summary.csv", index_col="model") for r in (en, tl))
    ca, cb = (pd.read_csv(r / "calibration.csv", index_col="model").brier_skill for r in (en, tl))
    pa, pb = (pd.read_csv(r / "paired_vs_timestral_graph.csv").query("metric == 'ap'").set_index("model")
              for r in (en, tl))
    rank_a, rank_b = a.ap.rank(ascending=False), b.ap.rank(ascending=False)
    body = []
    for m in b.sort_values("ap", ascending=False).index:
        win = lambda p: "--" if m not in p.index else f"{int(p.loc[m, 'origins_better'])}/{int(p.loc[m, 'origins'])}"
        bs = lambda c: f3(c[m]) if m in c.index else "--"
        body.append(f"{name(m)} & {f3(a.ap[m])} ({rank_a[m]:.0f}) & {f3(b.ap[m])} ({rank_b[m]:.0f}) & "
                    f"{bs(ca)} & {bs(cb)} & {win(pa)} & {win(pb)} \\\\")
    head = ("& \\multicolumn{2}{c}{AP (rank)} & \\multicolumn{2}{c}{Brier skill} & "
            "\\multicolumn{2}{c}{Windows beating proposed} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
            "Model & English & +Transl. & English & +Transl. & English & +Transl.")
    return table(body, "lcccccc", head,
                 "Main run (English stream) against a full re-run on English plus GDELT's machine-translated "
                 "stream, 2024 test, every modelling choice unchanged. Brier skill is relative to each window's "
                 "base rate. The last two columns count windows in which a model beats Timestral + graph.",
                 "tab:translingual", size="\\small\\setlength{\\tabcolsep}{4pt}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--compare", default=None, help="config of a second run to set against the main one")
    args = ap.parse_args()
    if args.compare:
        other = REPO_ROOT / load_config(args.compare)["paths"]["outputs"] / "results_test"
        main_ = REPO_ROOT / load_config()["paths"]["outputs"] / "results_test"
        (REPO_ROOT / "report" / "tables" / "translingual_compare.tex").write_text(compare(main_, other))
        print("wrote report/tables/translingual_compare.tex")
        return
    cfg = load_config(args.config) if args.config else load_config()
    root = REPO_ROOT / cfg["paths"]["outputs"]
    val, test = root / "results_validation", root / "results_test"
    out = REPO_ROOT / "report" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    files = {"results_validation": main_results(val, "validation")}
    if (test / "summary.csv").exists():
        files |= {"results_test": main_results(test, "test"), "paired_test": paired(test, "test"),
                  "slices_test": slices(test, "test"), "ablations": ablations(val, test)}
    for k, v in files.items():
        (out / f"{args.prefix}{k}.tex").write_text(v)
        print(f"wrote report/tables/{args.prefix}{k}.tex")


if __name__ == "__main__":
    main()
