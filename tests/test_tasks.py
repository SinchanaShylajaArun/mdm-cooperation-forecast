import numpy as np
import pandas as pd
import pytest

from cooplink.tasks import build_examples, make_origins

SPLITS = {"train_year": 2022, "validation_year": 2023, "test_year": 2024}


def test_origins_twelve_per_year_windows_inside_year_and_disjoint():
    o = make_origins(SPLITS, horizon=30, step=30)
    assert o.groupby("role").size().to_dict() == {"test": 12, "train": 12, "validation": 12}
    assert (o["label_start"].dt.year == o["year"]).all()
    assert (o["label_end"].dt.year == o["year"]).all()
    o = o.sort_values("origin").reset_index(drop=True)
    # every label window ends before the next origin's window starts, across years too
    assert (o["label_end"].iloc[:-1].to_numpy() < o["label_start"].iloc[1:].to_numpy()).all()
    # no window of one role reaches the first origin of the next role
    for a, b in [("train", "validation"), ("validation", "test")]:
        assert o.loc[o.role == a, "label_end"].max() <= o.loc[o.role == b, "origin"].min()


def _panel_and_events():
    days = pd.date_range("2021-01-01", "2022-12-31")
    panel = pd.DataFrame(0, index=days, columns=["AAA-BBB"], dtype="int32")
    panel.loc["2021-12-20", "AAA-BBB"] = 2      # inside the 30-day history of origin 2021-12-31
    panel.loc["2022-01-15", "AAA-BBB"] = 1      # inside the first label window
    ev = pd.DataFrame({"date": pd.to_datetime(["2021-12-20", "2021-12-20", "2022-01-15"]),
                       "country_a": "AAA", "country_b": "BBB"})
    return panel, ev


def test_label_and_history_features_use_the_right_days():
    panel, ev = _panel_and_events()
    origins = make_origins({"train_year": 2022, "validation_year": 2023, "test_year": 2024}, 30, 30)
    origins = origins[origins.role == "train"].iloc[:2]
    ex = build_examples(panel, ev, origins, history_days=30, graph_window=30)
    first, second = ex.iloc[0], ex.iloc[1]
    assert first.origin == pd.Timestamp("2021-12-31")
    assert first.label == 1 and first.label_events == 1        # 2022-01-15 is in Jan 1..Jan 30
    assert first.recent_count == 2 and first.persistence == 1  # 2021-12-20 is in Dec 2..Dec 31
    assert second.origin == pd.Timestamp("2022-01-30")
    assert second.label == 0                                   # nothing in Jan 31..Mar 1
    assert second.recent_count == 1                            # only the Jan 15 event is in its history


def test_origin_needing_data_outside_panel_raises():
    panel, ev = _panel_and_events()
    origins = make_origins(SPLITS, 30, 30)  # validation/test need 2023-2024 data
    with pytest.raises(ValueError, match="outside the panel"):
        build_examples(panel, ev, origins, history_days=30, graph_window=30)
