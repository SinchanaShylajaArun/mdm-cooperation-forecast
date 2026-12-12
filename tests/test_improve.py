import numpy as np
import pandas as pd
import pytest

from cooplink import improve
from cooplink.config import load_config
from cooplink.improve import CONFIG, count_features, dev_origins, week_ends, weekly_to_daily, weekly_totals


def test_weekly_totals_end_on_last_day_and_cut_partial_week():
    window = np.arange(16, dtype=float)[None]  # 2 weeks + 2 leftover days at the start
    assert weekly_totals(window).tolist() == [[sum(range(2, 9)), sum(range(9, 16))]]


def test_weekly_to_daily_keeps_weekly_mass():
    daily = weekly_to_daily(np.array([[7.0, 14.0, 7.0, 7.0, 21.0]]), 30)
    assert daily.shape == (1, 30)
    assert np.isclose(daily.sum(), 1 * 7 + 2 * 7 + 1 * 7 + 1 * 7 + 3 * 2)


def test_count_features_ignore_the_future():
    days = pd.date_range("2022-01-01", periods=130)
    panel = pd.DataFrame({"A-B": np.ones(130), "A-C": np.zeros(130)}, index=days)
    ex = pd.DataFrame({"origin": [days[99], days[99]], "pair": ["A-C", "A-B"]})
    before = count_features(panel, ex)
    panel.iloc[100:] = 1000
    assert np.array_equal(before, count_features(panel, ex))
    assert np.allclose(before, np.log1p([[0, 0], [30, 90]]))


def test_no_test_year_origin_or_label():
    o = dev_origins(load_config(CONFIG))
    assert set(o.role) == {"train", "validation"}
    assert o.label_end.max() < pd.Timestamp("2024-01-01")


def test_week_ends_align_with_weekly_totals():
    assert week_ends(np.arange(16)[None]).tolist() == [[8, 15]]


@pytest.mark.parametrize("with_forecasts", [False, True])
def test_count_and_topology_experiment(tmp_path, monkeypatch, with_forecasts):
    days = pd.date_range("2020-01-01", "2023-01-01")
    pairs = [f"AAA-{i:03d}" for i in range(max(improve.KS))]
    active = np.arange(len(pairs)) >= len(pairs) // 2
    label = np.arange(len(pairs)) % 2
    panel = pd.DataFrame(np.broadcast_to(active.astype(int), (len(days), len(pairs))), index=days, columns=pairs)
    examples = pd.concat([
        pd.DataFrame({"origin": pd.Timestamp(origin), "role": role, "pair": pairs, "label": label,
                      "recent_count": active * 30, "jaccard": label, "common_neighbors": 0,
                      "preferential_attachment": 0})
        for origin, role in (("2021-12-31", "train"), ("2022-12-31", "validation"))
    ], ignore_index=True)
    examples.to_parquet(tmp_path / "examples.parquet")
    forecast_root = tmp_path / "forecasts"
    run = improve.run_name("timestral", 730, True, True)
    if with_forecasts:
        origins = examples[["origin"]].drop_duplicates()
        monkeypatch.setattr(improve, "dev_origins", lambda cfg: origins)
        forecasts = {name: np.zeros((len(pairs), 30)) for name in ("med", "q10", "q90", "mean")}
        for name in (run, improve.run_name("arima", 730, True, False)):
            (forecast_root / name).mkdir(parents=True)
            for origin in origins.origin:
                path = improve.origin_path(forecast_root / name, origin)
                improve.forecast_frame(origin, pairs, forecasts).to_parquet(path)
    monkeypatch.setattr(improve, "OUT", tmp_path)
    monkeypatch.setattr(improve, "FC_ROOT", forecast_root)
    monkeypatch.setattr(improve, "load_data", lambda cfg: (panel, None))

    improve.evaluate(load_config(CONFIG))

    summary = pd.read_csv(tmp_path / "summary.csv", index_col="model")
    baseline = summary.loc["counts_730_logistic"]
    combined = summary.loc["counts_multiscale +topology"]
    assert {"counts_730 +topology", "counts_multiscale"}.issubset(summary.index)
    assert combined["ap"] > baseline["ap"]
    assert combined["quiet_ap"] == 1.0 > baseline["quiet_ap"]
    if with_forecasts:
        assert summary.loc[run + " +multiscale_topology", "quiet_ap"] == 1.0
        stacked = summary.loc["timestral_arima_weekly_730 +multiscale_topology"]
        assert stacked["ap"] == 1.0
        assert stacked["quiet_ap"] == 1.0
