import pytest

from cooplink.config import load_config
from cooplink.data.extract import COLUMNS, build_query


def test_query_filters_code_and_dateadded_bounds():
    q = build_query(load_config()["data"])
    assert "EventCode = '061'" in q
    assert "DATEADDED >= 20200101000000" in q
    assert "DATEADDED < 20250101000000" in q  # end date is exclusive


def test_partition_window_is_widened_around_dateadded_window():
    q = build_query(load_config()["data"])
    assert "_PARTITIONTIME >= TIMESTAMP('2019-12-31')" in q
    assert "_PARTITIONTIME < TIMESTAMP('2025-01-02')" in q


def test_query_keeps_columns_needed_for_cleaning_and_audit():
    for col in ("GLOBALEVENTID", "SQLDATE", "DATEADDED", "Actor1CountryCode", "Actor2CountryCode"):
        assert col in COLUMNS


def test_rejects_non_numeric_event_code():
    cfg = dict(load_config()["data"], event_code="061' OR '1'='1")
    with pytest.raises(ValueError):
        build_query(cfg)
