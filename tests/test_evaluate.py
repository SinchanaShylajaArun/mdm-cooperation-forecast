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
