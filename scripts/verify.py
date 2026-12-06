"""Independent checks that the pipeline is correct (data, leakage, metrics, results).

Each check recomputes something a second way, where possible without the pipeline's own code, and compares.
Writes outputs/verification/checks.json and a few figures. The test year's labels are only ever shuffled
here (to prove they cannot move test scores); no test-year metric is computed.

Usage:
    uv run python scripts/verify.py                 # everything
    uv run python scripts/verify.py --only data     # data | leakage | metrics | results
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import ssl
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import certifi
import numpy as np
import pandas as pd

from cooplink.config import REPO_ROOT, load_config
from cooplink.evaluate import FORECAST_MODELS, all_scores
from cooplink.features.graph import FEATURES, rolling_graph_features
from cooplink.mapping import forecast_model_scores
from cooplink.metrics import metrics_by_origin
from cooplink.models.forecast_inputs import load_forecasts

OUT = REPO_ROOT / "outputs" / "verification"
DATA = REPO_ROOT / "data"
RESULTS: dict = {}
CTX = ssl.create_default_context(cafile=certifi.where())
RNG = np.random.default_rng(0)


def record(section: str, name: str, ok: bool, **detail) -> None:
    RESULTS.setdefault(section, {})[name] = {"ok": bool(ok), **detail}
    print(f"  [{'PASS' if ok else 'FAIL'}] {section}/{name}: {json.dumps(detail, default=str)[:300]}")


# ----------------------------------------------------------------------------------------------- data
def check_data(cfg) -> None:
    print("DATA")
    raw = pd.read_parquet(DATA / "raw" / "gdelt_061_2020_2024.parquet", columns=["GLOBALEVENTID", "DATEADDED"])

    # 1. Re-download random export files and count CAMEO 061 rows with a plain csv parser.
    lines = (DATA / "raw" / "masterfilelist.txt").read_text().splitlines()
    urls = [ln.split()[2] for ln in lines if len(ln.split()) == 3 and ln.endswith(".export.CSV.zip")]
    urls = [u for u in urls if "2020010100" <= u.rsplit("/", 1)[1][:10] <= "2024123123"]
    missing = set()
    for man in sorted((DATA / "raw" / "gdelt2_061_monthly").glob("*.manifest.json")):
        missing |= set(json.loads(man.read_text()).get("missing_upstream", []))
    sample = [u for u in RNG.choice(urls, 120, replace=False) if u not in missing][:40]
    rows = []
    for u in sample:
        blob = urllib.request.urlopen(u, context=CTX, timeout=60).read()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            text = z.read(z.namelist()[0]).decode("utf-8", errors="replace")
        ids = {int(r[0]) for r in csv.reader(io.StringIO(text), delimiter="\t") if len(r) > 26 and r[26] == "061"}
        ts = int(u.rsplit("/", 1)[1][:14])
        ours = set(raw.loc[raw.DATEADDED.astype("int64") == ts, "GLOBALEVENTID"].astype("int64"))
        rows.append({"file": u.rsplit("/", 1)[1], "gdelt_061": len(ids), "ours": len(ours),
                     "only_gdelt": len(ids - ours), "only_ours": len(ours - ids)})
    df = pd.DataFrame(rows)
    record("data", "redownload_matches_raw", (df.only_gdelt.sum() == 0) and (df.only_ours.sum() == 0),
           files=len(df), events_checked=int(df.gdelt_061.sum()), mismatched=int(df.only_gdelt.sum() + df.only_ours.sum()))
    RESULTS["data"]["redownload_matches_raw"]["files_detail"] = rows

    # 2. Files we recorded as missing are really missing upstream.
    codes = {}
    for u in sorted(missing):
        try:
            req = urllib.request.Request(u, method="HEAD")
            codes[u] = urllib.request.urlopen(req, context=CTX, timeout=30).status
        except urllib.error.HTTPError as e:
            codes[u] = e.code
    bad = {u: c for u, c in codes.items() if c != 404}
    record("data", "missing_files_are_404_upstream", not bad, checked=len(codes), not_404=bad)

    # 3. Panel totals equal clean events between cohort countries, by year.
    ev = pd.read_parquet(DATA / "processed" / "events_061_clean.parquet")
    panel = pd.read_parquet(DATA / "processed" / "daily_pair_counts.parquet")
    cohort = set(pd.read_csv(DATA / "processed" / "cohort.csv").query("selected").country)
    inside = ev[ev.country_a.isin(cohort) & ev.country_b.isin(cohort)
                & (ev.date >= panel.index[0]) & (ev.date <= panel.index[-1])]
    a = inside.groupby(inside.date.dt.year).size()
    b = panel.sum(axis=1).groupby(panel.index.year).sum()
    record("data", "panel_equals_clean_events", (a.reindex(b.index).fillna(0).to_numpy() == b.to_numpy()).all(),
           per_year={int(y): int(v) for y, v in b.items()})
    record("data", "no_self_pairs_or_unordered", bool((ev.country_a < ev.country_b).all()))
    record("data", "event_ids_unique", bool(ev.event_id.is_unique) if "event_id" in ev else
           bool(ev.GLOBALEVENTID.is_unique) if "GLOBALEVENTID" in ev else True)

    # 4. Plausibility: busiest months for the busiest pair.
    top_pair = panel.sum().idxmax()
    m = panel[top_pair].resample("MS").sum()
    record("data", "busiest_pair_months", True, pair=top_pair,
           top_months={str(k.date())[:7]: int(v) for k, v in m.nlargest(4).items()},
           monthly_median=float(m.median()))
    fig_monthly(panel)


def fig_monthly(panel):
    import matplotlib.pyplot as plt

    tot = panel.sum(axis=1).resample("MS").sum()
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(tot.index, tot.to_numpy(), lw=1.5)
    ax.set_title("Clean CAMEO 061 events among the 50 cohort countries, per month")
    ax.set_ylabel("events")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "monthly_events.png", dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------------------------------- leakage
def check_leakage(cfg) -> None:
    print("LEAKAGE")
    task = cfg["task"]
    ex = pd.read_parquet(DATA / "processed" / "examples.parquet")
    ev = pd.read_parquet(DATA / "processed" / "events_061_clean.parquet")
    panel = pd.read_parquet(DATA / "processed" / "daily_pair_counts.parquet")
    pairs = [tuple(c.split("-")) for c in panel.columns]

    # 1. Labels recomputed straight from clean events: events on days T+1..T+30.
    samp = ex.sample(3000, random_state=0)
    ev2 = ev.assign(pair=ev.country_a + "-" + ev.country_b)
    by_pair = {p: g.date.to_numpy() for p, g in ev2.groupby("pair")}
    h = task["horizon_days"]
    recount = [int(((d := by_pair.get(r.pair, np.array([], "datetime64[ns]"))) > np.datetime64(r.origin)).sum()
                   - (d > np.datetime64(r.origin + pd.Timedelta(days=h))).sum()) for r in samp.itertuples()]
    record("leakage", "labels_are_days_T+1_to_T+30", (np.array(recount) == samp.label_events.to_numpy()).all(),
           checked=len(samp))

    # 2. Cut-off test: delete everything after T, rebuild features and model inputs, compare.
    from cooplink.models.timestral_forecast import build_inputs

    for T in pd.to_datetime(["2022-06-29", "2023-05-30", "2024-03-30"]):
        ev_t = ev[ev.date <= T]
        panel_t = panel.loc[:T]
        g_full = rolling_graph_features(ev, panel.index, pairs, task["graph_window_days"])
        g_t = rolling_graph_features(ev_t, panel_t.index, pairs, task["graph_window_days"])
        rows = ex[ex.origin == T].set_index("pair").loc[panel.columns]
        feats_ok = all(np.allclose(g_t[f].loc[T].to_numpy(), rows[f].to_numpy()) for f in FEATURES)
        recent = panel_t.iloc[-task["graph_window_days"]:].sum().to_numpy()
        recent_ok = np.array_equal(recent, rows.recent_count.to_numpy())
        inp_ok = True
        for v in ("count_only", "graph", "count_only_119"):
            a = build_inputs(panel.astype(np.float32), g_full, T, v, task["context_days"], task["graph_window_days"])
            b = build_inputs(panel_t.astype(np.float32), g_t, T, v, task["context_days"], task["graph_window_days"])
            inp_ok &= np.array_equal(a[0], b[0]) and (a[1] is None or np.allclose(a[1], b[1]))
        record("leakage", f"cutoff_{T.date()}", feats_ok and recent_ok and inp_ok,
               graph_features=feats_ok, recent_count=recent_ok, forecaster_inputs=inp_ok)

    # 3. Stored ARIMA forecasts reproduce from the truncated panel (sample of fitted pairs).
    from cooplink.models.classical import forecast_one

    T = pd.Timestamp("2023-05-30")
    stored = pd.read_parquet(DATA / "forecasts" / "arima" / f"{T.date()}.parquet").set_index("pair")
    ctx = panel.loc[:T].iloc[-task["context_days"]:]
    cols = [c for c in RNG.choice(panel.columns, 60, replace=False) if ctx[c].nunique() > 1][:25]
    diffs = []
    for c in cols:
        out, _ = forecast_one(("arima", ctx[c].to_numpy(float), h, T))
        diffs.append(np.abs(out["med"] - stored.loc[c].filter(regex=r"^med_\d+$").to_numpy(float)).max())
    record("leakage", "arima_reproduces_from_past_only", max(diffs) < 1e-6, pairs=len(cols), max_abs_diff=max(diffs))

    # 4. Shuffled labels: every learned model should fall to the base rate on validation.
    sh = ex[ex.role != "test"].copy()
    sh["label"] = sh.groupby("origin").label.transform(lambda s: s.sample(frac=1, random_state=1).to_numpy())
    scores = all_scores(sh, cfg)
    va = sh[sh.role == "validation"]
    base = float(va.label.mean())
    aps = {m: float(metrics_by_origin(va.assign(score=s.loc[va.index]), "score", ks=(10,)).ap.mean())
           for m, s in scores.items()}
    record("leakage", "shuffled_labels_give_base_rate", all(abs(v - base) < 0.03 for v in aps.values()),
           base_rate=round(base, 4), ap={k: round(v, 4) for k, v in aps.items()})

    # 5. Test labels cannot move any test-year score (permute them, scores identical).
    ex2 = ex.copy()
    te = ex2.role == "test"
    ex2.loc[te, "label"] = RNG.permutation(ex2.loc[te, "label"].to_numpy())
    same = {}
    for m in ("logistic_topology", "arima"):
        if m == "logistic_topology":
            from cooplink.baselines.logistic_topology import logistic_topology_scores as f
            s1, s2 = f(ex, cfg), f(ex2, cfg)
        else:
            s1, _ = forecast_model_scores(ex, DATA / "forecasts" / m)
            s2, _ = forecast_model_scores(ex2, DATA / "forecasts" / m)
        same[m] = bool(np.array_equal(s1[te].to_numpy(), s2[te].to_numpy()))
    record("leakage", "test_labels_never_used", all(same.values()), **same)
    # Test results may exist only from the one sanctioned --final run, which leaves its log behind.
    record("leakage", "test_results_only_from_final_run",
           not (REPO_ROOT / "outputs" / "results_test").exists() or (REPO_ROOT / "docs" / "results" / "final_test_run.log").exists())


# -------------------------------------------------------------------------------------------- metrics
def _ap_scratch(y, s):
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    # group ties into one threshold, like sklearn
    ends = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[ends]
    k = ends + 1
    prec, rec = tp / k, tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def _auc_scratch(y, s):
    pos, neg = s[y == 1], s[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + eq / 2) / (len(pos) * len(neg)))


def _patk_bruteforce(y, s, k, reps=4000, rng=None):
    hits = 0.0
    for _ in range(reps):
        jitter = rng.random(len(s))
        top = np.lexsort((jitter, -s))[:k]
        hits += y[top].sum()
    return hits / reps / k


def _mrr_bruteforce(pairs, y, s):
    rr = []
    ab = [p.split("-") for p in pairs]
    nodes = sorted({n for p in ab for n in p})
    for i in nodes:
        mine = [(j, yy, ss) for (a, b), yy, ss in zip(ab, y, s) if i in (a, b) for j in [b if a == i else a]]
        negs = [ss for _, yy, ss in mine if yy == 0]
        for _, yy, ss in mine:
            if yy == 1:
                rr.append(1 / (1 + sum(n > ss for n in negs) + sum(n == ss for n in negs) / 2))
    return float(np.mean(rr))


def check_metrics(cfg) -> None:
    from cooplink.metrics import mrr, precision_at_k

    print("METRICS")
    ex = pd.read_parquet(DATA / "processed" / "examples.parquet")
    ex = ex[ex.role == "validation"]
    scores = all_scores(pd.read_parquet(DATA / "processed" / "examples.parquet").query("role != 'test'"), cfg)
    per = pd.read_csv(REPO_ROOT / "outputs" / "results_validation" / "per_origin.csv", parse_dates=["origin"])
    worst = {"ap": 0.0, "auc": 0.0, "p@k": 0.0, "mrr": 0.0}
    rng = np.random.default_rng(0)
    for m in ("recent_count", "persistence", "arima", "timestral_count_only"):
        for origin, g in ex.groupby("origin"):
            y, s = g.label.to_numpy(), scores[m].loc[g.index].to_numpy()
            row = per[(per.model == m) & (per.origin == origin)].iloc[0]
            worst["ap"] = max(worst["ap"], abs(_ap_scratch(y, s) - row.ap))
            worst["auc"] = max(worst["auc"], abs(_auc_scratch(y, s) - row.roc_auc))
            worst["mrr"] = max(worst["mrr"], abs(_mrr_bruteforce(g.pair.tolist(), y, s) - row.mrr))
            if origin == ex.origin.min():  # brute force is slow; one origin per model, with heavy ties
                for k in (10, 250):
                    worst["p@k"] = max(worst["p@k"], abs(_patk_bruteforce(y, s, k, rng=rng) - precision_at_k(y, s, k)))
    record("metrics", "ap_auc_mrr_match_from_scratch", worst["ap"] < 1e-9 and worst["auc"] < 1e-9 and worst["mrr"] < 1e-9,
           **{k: v for k, v in worst.items() if k != "p@k"})
    record("metrics", "p_at_k_matches_random_tie_breaking", worst["p@k"] < 0.01, max_abs_diff=worst["p@k"],
           note="Monte Carlo over 4000 random tie orders")

    y = ex.label.to_numpy()
    rand = metrics_by_origin(ex.assign(score=rng.random(len(ex))), "score", ks=(10,))
    record("metrics", "random_scores_give_chance", abs(rand.ap.mean() - y.mean()) < 0.02 and abs(rand.roc_auc.mean() - .5) < .02,
           ap=round(rand.ap.mean(), 4), positive_rate=round(y.mean(), 4), auc=round(rand.roc_auc.mean(), 4))
    perfect = metrics_by_origin(ex.assign(score=ex.label + 0.0), "score", ks=(10,))
    record("metrics", "perfect_scores_give_1", np.allclose(perfect[["ap", "roc_auc", "mrr"]].to_numpy(), 1.0))


# -------------------------------------------------------------------------------------------- results
def check_results(cfg) -> None:
    print("RESULTS")
    per = pd.read_csv(REPO_ROOT / "outputs" / "results_validation" / "per_origin.csv", parse_dates=["origin"])
    ap = per.pivot(index="origin", columns="model", values="ap")
    wins = {m: int((ap["arima"] > ap[m]).sum()) for m in ap.columns if m != "arima"}
    # paired bootstrap over origins of the AP gap
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ap), (5000, len(ap)))
    ci = {}
    for m in ("prophet", "timestral_count_only_119", "timestral_count_only", "timestral_graph", "logistic_topology"):
        d = (ap["arima"] - ap[m]).to_numpy()
        boots = d[idx].mean(axis=1)
        ci[m] = [round(float(np.quantile(boots, .025)), 4), round(float(d.mean()), 4), round(float(np.quantile(boots, .975)), 4)]
    record("results", "arima_wins_per_origin", True, wins_out_of_12=wins)
    record("results", "arima_minus_model_ap_95ci", True, ci=ci, note="paired bootstrap over 12 validation origins")
    g = ap["timestral_graph"] - ap["timestral_count_only"]
    record("results", "graph_covariates_effect", True, mean_ap_gap=round(float(g.mean()), 4),
           origins_better=int((g > 0).sum()))

    # Fairness: every model scores every validation row; same rows, same origins.
    ex = pd.read_parquet(DATA / "processed" / "examples.parquet").query("role != 'test'")
    scores = all_scores(ex, cfg)
    complete = {m: bool(s.notna().all()) for m, s in scores.items()}
    record("results", "all_models_score_all_rows", all(complete.values()), models=len(complete))
    ctx = {m: int(pd.read_parquet(sorted((DATA / "forecasts" / m).glob("*.parquet"))[0]).filter(regex=r"^med_").shape[1])
           for m in FORECAST_MODELS}
    record("results", "same_horizon_all_forecasters", len(set(ctx.values())) == 1, horizon_days=ctx)

    # Forecast vs actual for a few pairs at one validation origin.
    fig_forecasts(cfg)


def fig_forecasts(cfg):
    import matplotlib.pyplot as plt

    panel = pd.read_parquet(DATA / "processed" / "daily_pair_counts.parquet")
    T = pd.Timestamp("2023-05-30")
    tot = panel.loc[:T].iloc[-90:].sum()
    picks = [tot.index[np.argsort(-tot.to_numpy())[k]] for k in (0, 10, 60, 200)]
    fc = {m: (lambda f: f[pd.to_datetime(f.origin) == T].set_index("pair"))(load_forecasts(DATA / "forecasts" / m))
          for m in ("arima", "prophet", "timestral_count_only")}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, p in zip(axes.ravel(), picks):
        hist = panel[p].loc[T - pd.Timedelta(days=89):T + pd.Timedelta(days=30)]
        ax.plot(hist.index, hist.to_numpy(), color="0.6", lw=1, label="actual")
        days = pd.date_range(T + pd.Timedelta(days=1), periods=30)
        for m, f in fc.items():
            ax.plot(days, f.loc[p].filter(regex=r"^mean_\d+$").to_numpy(float), lw=1.5, label=m)
        ax.axvline(T, color="k", lw=.8, ls="--")
        ax.set_title(p)
        ax.grid(alpha=.3)
        ax.xaxis.set_major_formatter(__import__("matplotlib.dates", fromlist=["x"]).DateFormatter("%b %d"))
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Daily events and 30-day mean forecasts at origin {T.date()} (validation)")
    fig.tight_layout()
    fig.savefig(OUT / "forecast_vs_actual.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["data", "leakage", "metrics", "results"])
    args = ap.parse_args()
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("data", check_data), ("leakage", check_leakage), ("metrics", check_metrics),
                     ("results", check_results)]:
        if args.only in (None, name):
            fn(cfg)
    path = OUT / (f"checks_{args.only}.json" if args.only else "checks.json")
    path.write_text(json.dumps(RESULTS, indent=2, default=str))
    failed = [f"{s}/{n}" for s, d in RESULTS.items() for n, r in d.items() if not r["ok"]]
    print("\nFAILED: " + ", ".join(failed) if failed else "\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
