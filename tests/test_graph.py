import numpy as np
import pandas as pd

from cooplink.features.graph import rolling_graph_features


def _events(rows):
    df = pd.DataFrame(rows, columns=["date", "country_a", "country_b"])
    df["date"] = pd.to_datetime(df["date"])
    return df


DAYS = pd.date_range("2020-01-01", "2020-01-10")


def test_known_small_graph():
    # On day 1: A-C, B-C, B-D. N(A)={C}, N(B)={C,D}.
    ev = _events([("2020-01-01", "A", "C"), ("2020-01-01", "B", "C"), ("2020-01-01", "B", "D")])
    f = rolling_graph_features(ev, DAYS, [("A", "B")], window=3)
    day1 = pd.Timestamp("2020-01-01")
    assert f["common_neighbors"].loc[day1, "A-B"] == 1               # C
    assert np.isclose(f["jaccard"].loc[day1, "A-B"], 1 / 2)          # {C} / {C, D}
    assert f["preferential_attachment"].loc[day1, "A-B"] == 1 * 2


def test_window_expires_edges_after_w_days():
    ev = _events([("2020-01-01", "A", "C"), ("2020-01-01", "B", "C")])
    f = rolling_graph_features(ev, DAYS, [("A", "B")], window=3)
    cn = f["common_neighbors"]["A-B"]
    assert cn.loc["2020-01-03"] == 1          # day 1 is still within days 1..3
    assert cn.loc["2020-01-04"] == 0          # window 2..4 no longer contains day 1


def test_no_future_information():
    ev = _events([("2020-01-05", "A", "C"), ("2020-01-05", "B", "C")])
    f = rolling_graph_features(ev, DAYS, [("A", "B")], window=30)
    assert f["common_neighbors"]["A-B"].loc[:"2020-01-04"].sum() == 0
    assert f["common_neighbors"]["A-B"].loc["2020-01-05"] == 1


def test_neighbours_outside_the_pair_list_count_and_empty_union_is_zero():
    # KEN is not in any requested pair but is a shared neighbour of USA and CHN.
    ev = _events([("2020-01-01", "KEN", "USA"), ("2020-01-01", "CHN", "KEN")])
    f = rolling_graph_features(ev, DAYS, [("CHN", "USA"), ("FRA", "IND")], window=30)
    assert f["common_neighbors"].loc["2020-01-01", "CHN-USA"] == 1
    assert f["jaccard"].loc["2020-01-01", "FRA-IND"] == 0      # both isolated: defined as 0
    assert f["preferential_attachment"].loc["2020-01-01", "FRA-IND"] == 0


def test_direct_link_counts_in_neighbourhoods():
    # If A and B are linked, B is in N(A) and A in N(B); CN excludes them, union includes them.
    ev = _events([("2020-01-01", "A", "B")])
    f = rolling_graph_features(ev, DAYS, [("A", "B")], window=30)
    assert f["common_neighbors"].loc["2020-01-01", "A-B"] == 0
    assert f["jaccard"].loc["2020-01-01", "A-B"] == 0
    assert f["preferential_attachment"].loc["2020-01-01", "A-B"] == 1
