import pandas as pd
import pytest

from cooplink.data.panel import build_panel, pair_name, select_cohort


def _events(rows):
    df = pd.DataFrame(rows, columns=["date", "country_a", "country_b"])
    df["date"] = pd.to_datetime(df["date"])
    return df


EVENTS = _events([
    ("2020-01-01", "CHN", "USA"),
    ("2020-01-01", "CHN", "USA"),
    ("2020-01-02", "FRA", "USA"),
    ("2020-01-03", "CHN", "IND"),
    ("2020-01-03", "BRA", "IND"),   # BRA only in 2020 once
    ("2021-06-01", "BRA", "IND"),   # 2021 activity must not affect the 2020 cohort
    ("2021-06-01", "BRA", "IND"),
    ("2021-06-01", "BRA", "IND"),
])


def test_cohort_uses_selection_year_only_and_breaks_ties_by_code():
    r = select_cohort(EVENTS, 2020, 3)
    # 2020 incidence: USA 3, CHN 3, IND 2, FRA 1, BRA 1
    assert r["country"].tolist() == ["CHN", "USA", "IND", "BRA", "FRA"]
    assert r.loc[r.selected, "country"].tolist() == ["CHN", "USA", "IND"]
    assert r["rank"].tolist() == [1, 2, 3, 4, 5]


def test_cohort_too_large_raises():
    with pytest.raises(ValueError):
        select_cohort(EVENTS, 2020, 10)


def test_panel_has_every_day_and_every_pair_with_zeros():
    panel = build_panel(EVENTS, ["USA", "CHN", "FRA"], "2020-01-01", "2020-01-04")
    assert list(panel.index) == list(pd.date_range("2020-01-01", "2020-01-03"))
    assert list(panel.columns) == ["CHN-FRA", "CHN-USA", "FRA-USA"]  # includes never-active CHN-FRA
    assert panel.loc["2020-01-01", "CHN-USA"] == 2
    assert panel.loc["2020-01-02", "FRA-USA"] == 1
    assert panel["CHN-FRA"].sum() == 0
    # events with a non-cohort country (CHN-IND) are excluded
    assert int(panel.to_numpy().sum()) == 3


def test_panel_end_date_is_exclusive():
    panel = build_panel(EVENTS, ["BRA", "IND"], "2020-01-01", "2021-06-01")
    assert panel.index[-1] == pd.Timestamp("2021-05-31")
    assert panel["BRA-IND"].sum() == 1


def test_pair_name_is_order_free():
    assert pair_name("USA", "CHN") == pair_name("CHN", "USA") == "CHN-USA"


def test_build_panel_weighted_by_mentions():
    from cooplink.data.panel import build_panel

    ev = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02"]),
        "country_a": ["AAA", "AAA", "AAA"], "country_b": ["BBB", "BBB", "CCC"], "NumMentions": [3, 4, 10],
    })
    counts = build_panel(ev, ["AAA", "BBB", "CCC"], "2020-01-01", "2020-01-04")
    weighted = build_panel(ev, ["AAA", "BBB", "CCC"], "2020-01-01", "2020-01-04", weight="NumMentions")
    assert counts.loc["2020-01-01", "AAA-BBB"] == 2 and weighted.loc["2020-01-01", "AAA-BBB"] == 7
    assert weighted.loc["2020-01-02", "AAA-CCC"] == 10 and ((weighted > 0) == (counts > 0)).all().all()
