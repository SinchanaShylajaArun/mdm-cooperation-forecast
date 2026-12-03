import pandas as pd
import pytest

from cooplink.data.clean import clean_events, country_codes

COUNTRIES = frozenset({"USA", "CHN", "IND", "FRA"})


def _raw(rows):
    cols = ["GLOBALEVENTID", "SQLDATE", "Actor1CountryCode", "Actor2CountryCode",
            "DATEADDED", "NumMentions", "NumSources"]
    return pd.DataFrame(rows, columns=cols, dtype="string")


def test_drops_blank_regions_and_self_pairs_and_counts_them():
    raw = _raw([
        ["1", "20200101", "USA", "CHN", "20200101001500", "3", "1"],  # kept
        ["2", "20200101", "USA", "",    "20200101001500", "1", "1"],  # blank country
        ["3", "20200101", "EUR", "USA", "20200101001500", "1", "1"],  # region, not a country
        ["4", "20200101", "IND", "IND", "20200101001500", "1", "1"],  # self-pair
    ])
    df, audit = clean_events(raw, COUNTRIES)
    assert df["GLOBALEVENTID"].tolist() == ["1"]
    assert audit["dropped_blank_country"] == 1
    assert audit["dropped_not_a_country"] == 1
    assert audit["not_a_country_codes"] == {"EUR": 1}
    assert audit["dropped_self_pair"] == 1
    assert audit["rows_in"] == 4 and audit["rows_out"] == 1


def test_pairs_are_undirected():
    raw = _raw([
        ["1", "20200101", "USA", "CHN", "20200101001500", "1", "1"],
        ["2", "20200101", "CHN", "USA", "20200101001500", "1", "1"],
    ])
    df, audit = clean_events(raw, COUNTRIES)
    assert set(zip(df.country_a, df.country_b)) == {("CHN", "USA")}
    assert audit["pairs_seen"] == 1


def test_duplicate_event_ids_counted_once():
    raw = _raw([
        ["7", "20200101", "USA", "FRA", "20200101001500", "1", "1"],
        ["7", "20200101", "USA", "FRA", "20200101003000", "1", "1"],
    ])
    df, audit = clean_events(raw, COUNTRIES)
    assert len(df) == 1 and audit["dropped_duplicate_event_id"] == 1


def test_day_comes_from_dateadded_not_sqldate():
    # SQLDATE in 1920, as in GDELT's own early-January-2020 files; DATEADDED is correct.
    raw = _raw([["1", "19200101", "USA", "CHN", "20200102193000", "1", "1"]])
    df, _ = clean_events(raw, COUNTRIES)
    assert df["date"].iloc[0] == pd.Timestamp("2020-01-02")


def test_rejects_malformed_dateadded():
    raw = _raw([["1", "20200101", "USA", "CHN", "2020-01-02", "1", "1"]])
    with pytest.raises(ValueError, match="DATEADDED"):
        clean_events(raw, COUNTRIES)


def test_alias_maps_old_cameo_code_to_iso_before_filtering():
    raw = _raw([["1", "20200101", "TMP", "USA", "20200101001500", "1", "1"]])
    countries = COUNTRIES | {"TLS"}
    df, audit = clean_events(raw, countries, aliases={"TMP": "TLS"})
    assert (df.country_a.iloc[0], df.country_b.iloc[0]) == ("TLS", "USA")
    assert audit["aliased_codes"] == {"TMP": 1}
    df, _ = clean_events(raw, countries)  # without the alias TMP is not a country
    assert df.empty


def test_country_codes_are_iso_plus_extras_minus_excludes():
    codes = country_codes(extra=["KOS"], exclude=["ATA"])
    assert {"USA", "CHN", "KOS"} <= codes
    assert "EUR" not in codes and "AFR" not in codes and "ATA" not in codes
