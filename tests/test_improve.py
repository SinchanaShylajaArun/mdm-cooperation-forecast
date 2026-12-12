import numpy as np
import pandas as pd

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
