import numpy as np
import pandas as pd

from cooplink.baselines import logistic_topology as lt


def _examples(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for role, year in [("train", 2022), ("validation", 2023), ("test", 2024)]:
        for k in range(3):
            origin = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=30 * k)
            for p in range(60):
                cn = rng.poisson(5)
                rows.append({"origin": origin, "role": role, "pair": f"A{p:02d}-B{p:02d}",
                             "common_neighbors": cn, "jaccard": cn / 20,
                             "preferential_attachment": rng.poisson(50),
                             "label": int(cn + rng.normal(0, 1) > 5)})
    return pd.DataFrame(rows)


def test_scores_every_row_and_learns_planted_signal():
    ex = _examples()
    s = lt.logistic_topology_scores(ex)
    assert s.notna().all() and ((s >= 0) & (s <= 1)).all()
    va = ex.role == "validation"
    corr = np.corrcoef(s[va], ex.loc[va, "common_neighbors"])[0, 1]
    assert corr > 0.8  # label was planted on common neighbours


def test_test_labels_never_influence_validation_scores_or_C():
    ex = _examples()
    flipped = ex.copy()
    flipped.loc[flipped.role == "test", "label"] = 1 - flipped.loc[flipped.role == "test", "label"]
    assert lt.select_C(ex)[0] == lt.select_C(flipped)[0]
    a, b = lt.logistic_topology_scores(ex), lt.logistic_topology_scores(flipped)
    not_test = ex.role != "test"
    assert np.allclose(a[not_test], b[not_test])
    assert np.allclose(a[~not_test], b[~not_test])  # test labels are never used for fitting either
