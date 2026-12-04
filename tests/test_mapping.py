import numpy as np
import pandas as pd
import pytest

from cooplink.mapping import SUMMARY_FEATURES, forecast_features, forecast_model_scores
from cooplink.models.forecast_inputs import forecast_frame


def _fc(origin, pairs, level):
    h = 30
    q = {k: np.repeat(level[:, None], h, axis=1) * f for k, f in
         {"med": 1.0, "q10": 0.5, "q90": 2.0, "mean": 1.2}.items()}
    return forecast_frame(pd.Timestamp(origin), pairs, q)


def test_summary_features_by_hand():
    df = _fc("2023-01-01", ["A-B", "A-C"], np.array([1.0, 0.0]))
    f = forecast_features(df)
    assert list(f.columns) == ["origin", "pair", *SUMMARY_FEATURES]
    row = f.iloc[0]
    assert np.isclose(row.med_sum, np.log1p(30)) and np.isclose(row.med_max, np.log1p(1))
    assert np.isclose(row.med_last7, np.log1p(7)) and np.isclose(row.q90_sum, np.log1p(60))
    assert np.isclose(row.mean_sum, np.log1p(36))
    assert (f.iloc[1][list(SUMMARY_FEATURES)] == 0).all()
    assert forecast_features(df, "full_vector").shape == (2, 2 + 30)
    with pytest.raises(ValueError):
        forecast_features(df, "nope")


def test_forecast_scores_follow_planted_signal_and_need_every_origin(tmp_path):
    rng = np.random.default_rng(0)
    rows, pairs = [], [f"P{i:03d}-Q{i:03d}" for i in range(80)]
    for role, year in [("train", 2022), ("validation", 2023), ("test", 2024)]:
        for k in range(2):
            origin = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=30 * k)
            level = rng.gamma(1.0, 1.0, len(pairs))
            _fc(origin, pairs, level).to_parquet(tmp_path / f"{origin.date()}.parquet")
            rows += [{"origin": origin, "role": role, "pair": p, "label": int(l + rng.normal(0, .3) > 1)}
                     for p, l in zip(pairs, level)]
    ex = pd.DataFrame(rows)
    s, C = forecast_model_scores(ex, tmp_path)
    assert s.notna().all()
    va = ex.role == "validation"
    assert np.corrcoef(s[va], ex.loc[va, "label"])[0, 1] > 0.5

    (tmp_path / "2024-01-31.parquet").unlink()
    with pytest.raises(ValueError, match="no forecasts"):
        forecast_model_scores(ex, tmp_path)
