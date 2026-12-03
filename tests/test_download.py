import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

from cooplink.data import download as dl


def _row(event_id: str, code: str, dateadded: str = "20200101000000") -> str:
    rec = [""] * dl.EXPORT_NUM_COLUMNS
    rec[0], rec[1], rec[7], rec[17] = event_id, "20191225", "USA", "CHN"
    rec[26], rec[59], rec[60] = code, dateadded, "http://example.com/a"
    return "\t".join(rec)


def _zip(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("20200101000000.export.CSV", text)
    return buf.getvalue()


def test_parse_masterfilelist_keeps_exports_in_window_only():
    base = "http://data.gdeltproject.org/gdeltv2/"
    lines = [
        f"100 AAA {base}20191231234500.export.CSV.zip",   # before window
        f"100 BBB {base}20200101000000.export.CSV.zip",   # first file in window
        f"100 CCC {base}20200101000000.mentions.CSV.zip", # not an export file
        f"100 DDD {base}20241231234500.export.CSV.zip",   # last file in window
        f"100 EEE {base}20250101000000.export.CSV.zip",   # end is exclusive
        "garbage line",
        f"xx FFF {base}20200601000000.export.CSV.zip",    # bad size
    ]
    files = dl.parse_masterfilelist(lines, "2020-01-01", "2025-01-01")
    assert [f.timestamp for f in files] == ["20200101000000", "20241231234500"]
    assert files[0].md5 == "bbb" and files[0].month == "2020-01"


def test_filter_export_zip_keeps_only_event_code_and_needed_columns():
    text = "\n".join([_row("1", "061"), _row("2", "0611"), _row("3", "042"), _row("4", "061")])
    rows = dl.filter_export_zip(_zip(text), "061")
    assert [r[0] for r in rows] == ["1", "4"]  # '0611' must not match '061'
    cols = list(dl.KEEP_COLUMNS)
    assert rows[0][cols.index("Actor2CountryCode")] == "CHN"
    assert rows[0][cols.index("DATEADDED")] == "20200101000000"


def test_filter_export_zip_rejects_wrong_column_count():
    with pytest.raises(ValueError, match="columns"):
        dl.filter_export_zip(_zip("a\tb\tc"), "061")


def test_download_one_checks_md5(monkeypatch):
    blob = _zip(_row("1", "061"))
    monkeypatch.setattr(dl, "fetch", lambda url, timeout=60: blob)
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    good = dl.RemoteFile("u", len(blob), hashlib.md5(blob).hexdigest(), "20200101000000")
    assert len(dl.download_one(good, "061")) == 1
    bad = dl.RemoteFile("u", len(blob), "0" * 32, "20200101000000")
    with pytest.raises(RuntimeError, match="md5"):
        dl.download_one(bad, "061")


def test_404_is_recorded_as_missing_upstream_not_failure(tmp_path, monkeypatch):
    import urllib.error

    blob = _zip(_row("1", "061"))
    ok = dl.RemoteFile("ok", len(blob), hashlib.md5(blob).hexdigest(), "20200101000000")
    gone = dl.RemoteFile("gone", 1, "x", "20200101001500")
    calls = {"gone": 0}

    def fake_fetch(url, timeout=60):
        if url == "gone":
            calls["gone"] += 1
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        return blob

    monkeypatch.setattr(dl, "fetch", fake_fetch)
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    man = dl.download_month("2020-01", [ok, gone], "061", tmp_path, workers=2)
    assert man["complete"] is True
    assert man["missing_upstream"] == ["gone"] and man["failures"] == []
    assert man["files_ok"] == 1
    assert calls["gone"] == 1  # a 404 is not retried
    assert dl.combine(tmp_path, tmp_path / "all.parquet")["missing_upstream"] == ["gone"]


def test_month_manifest_marks_failures_incomplete_and_combine_refuses(tmp_path, monkeypatch):
    blob = _zip(_row("1", "061"))
    ok = dl.RemoteFile("ok", len(blob), hashlib.md5(blob).hexdigest(), "20200101000000")
    broken = dl.RemoteFile("broken", 1, "x", "20200101001500")
    monkeypatch.setattr(dl, "fetch", lambda url, timeout=60: blob)
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)

    man = dl.download_month("2020-01", [ok, broken], "061", tmp_path, workers=2)
    assert man["files_ok"] == 1 and man["rows"] == 1 and man["complete"] is False
    assert not dl.month_is_complete(tmp_path, "2020-01")
    with pytest.raises(RuntimeError, match="2020-01"):
        dl.combine(tmp_path, tmp_path / "all.parquet")

    man = dl.download_month("2020-01", [ok], "061", tmp_path, workers=2)
    assert man["complete"] and dl.month_is_complete(tmp_path, "2020-01")
    summary = dl.combine(tmp_path, tmp_path / "all.parquet")
    assert summary["rows"] == 1
    assert pd.read_parquet(tmp_path / "all.parquet")["GLOBALEVENTID"].tolist() == ["1"]
    assert json.loads((tmp_path / "all.parquet.manifest.json").read_text())["files"] == 1
