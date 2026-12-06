import numpy as np
import pandas as pd

from cooplink.evaluate import bootstrap_tables
from cooplink.fitting import expanding_scores


def _examples():
    rng = np.random.default_rng(0)
    rows = []
    for k in range(8):
        origin = pd.Timestamp("2022-01-01") + pd.Timedelta(days=30 * k)
        role = "train" if k < 4 else "test"
        x = rng.normal(size=60)
        rows += [{"origin": origin, "role": role, "pair": f"P{i}", "x": v, "label": int(v + rng.normal(0, .5) > 0)}
                 for i, v in enumerate(x)]
    return pd.DataFrame(rows)


def test_expanding_uses_only_matured_labels():
    ex = _examples()
    X = ex[["x"]].to_numpy()
    s = expanding_scores(ex, X, 1.0, "test")
    assert s[ex.role == "test"].notna().all() and s[ex.role == "train"].isna().all()
    # Scores at an origin must not change when labels at that origin or later are scrambled.
    ex2 = ex.copy()
    late = ex2.origin >= ex2.origin.sort_values().unique()[5]
    ex2.loc[late, "label"] = 1 - ex2.loc[late, "label"]
    s2 = expanding_scores(ex2, X, 1.0, "test")
    first_two = ex.origin.isin(ex.origin.sort_values().unique()[4:6])
    assert np.allclose(s[first_two], s2[first_two])


def test_bootstrap_tables_paired_and_bounded():
    origins = pd.date_range("2023-01-01", periods=12, freq="30D")
    per = pd.concat([
        pd.DataFrame({"origin": origins, "model": "ref", "ap": 0.5}),
        pd.DataFrame({"origin": origins, "model": "better", "ap": 0.5 + np.linspace(0.01, 0.03, 12)}),
    ])
    ci, diff = bootstrap_tables(per, ["ap"], "ref", 500, 0)
    d = diff.iloc[0]
    assert d.model == "better" and d.origins_better == 12 and 0.01 <= d.lo <= d["diff"] <= d.hi <= 0.03
    ref = ci[ci.model == "ref"].iloc[0]
    assert ref["lo"] == ref["hi"] == 0.5


def test_diagnostics_brier_reliability_and_slices():
    from cooplink.evaluate import diagnostics

    origins = pd.to_datetime(["2023-01-01", "2023-01-31"])
    rows = []
    for o in origins:
        for i in range(240):
            rows.append({"origin": o, "role": "validation", "pair": f"A{i:03d}-B{i:03d}",
                         "label": int(i % 2 == 0), "recent_count": int(i < 120)})
    ex = pd.DataFrame(rows)
    perfect = pd.Series(ex.label.astype(float).to_numpy(), index=ex.index)
    cal, rel, sl = diagnostics(ex, {"arima": perfect, "recent_count": ex.recent_count.astype(float)}, "validation")
    assert cal.model.tolist() == ["arima"] and cal.brier.iloc[0] == 0 and cal.brier_skill.iloc[0] == 1
    assert set(rel.bin) == {"0.0-0.1", "0.9-1.0"} and rel.n.sum() == len(ex)
    assert set(sl.slice) == {"active_last_30", "inactive_last_30"}
    assert (sl.loc[sl.model == "arima", "ap"] == 1).all()
