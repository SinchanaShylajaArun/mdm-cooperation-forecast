"""Step 1: download GDELT 2.0 event files and keep only CAMEO 061 rows (SPEC D1, D2).

GDELT publishes one zipped, tab-separated export file every 15 minutes. Each file's name is its DATEADDED
timestamp. ``masterfilelist.txt`` lists every file with its size and MD5. We:

1. read the master list and keep the ``.export.CSV.zip`` files whose timestamp is in [start_date, end_date);
2. download them month by month (in parallel), check size and MD5, unzip in memory;
3. keep rows whose EventCode equals the configured code, and only the columns we need;
4. write one Parquet shard per month plus a JSON manifest. A month whose manifest says ``complete`` is skipped
   on the next run, so the download can be stopped and resumed;
5. ``combine`` concatenates the shards into ``data.raw_path``.

Nothing is filtered by country here; cleaning is step 2. All values are kept as strings.

Usage:
    uv run python -m cooplink.data.download --months 2020-01           # one month (quick check)
    uv run python -m cooplink.data.download                            # everything in the config window
    uv run python -m cooplink.data.download --combine                  # merge shards into one Parquet
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import ssl
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import certifi
import pandas as pd

from cooplink.config import REPO_ROOT, load_config

# Zero-based column positions in the GDELT 2.0 event export (61 columns).
EXPORT_NUM_COLUMNS = 61
KEEP_COLUMNS: dict[str, int] = {
    "GLOBALEVENTID": 0,
    "SQLDATE": 1,
    "Actor1Code": 5,
    "Actor1CountryCode": 7,
    "Actor2Code": 15,
    "Actor2CountryCode": 17,
    "IsRootEvent": 25,
    "EventCode": 26,
    "GoldsteinScale": 30,
    "NumMentions": 31,
    "NumSources": 32,
    "NumArticles": 33,
    "AvgTone": 34,
    "DATEADDED": 59,
    "SOURCEURL": 60,
}
EVENT_CODE_COL = KEEP_COLUMNS["EventCode"]

_EXPORT_RE = re.compile(r"/(\d{14})\.(?:translation\.)?export\.CSV\.zip$")
USER_AGENT = "cooplink-research/0.1 (course project)"
# Use certifi's CA bundle: some Python installs (e.g. python.org on macOS) ship without system certificates.
_SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


@dataclass(frozen=True)
class RemoteFile:
    url: str
    size: int
    md5: str
    timestamp: str  # YYYYMMDDHHMMSS, equals DATEADDED of every row in the file

    @property
    def month(self) -> str:
        return f"{self.timestamp[:4]}-{self.timestamp[4:6]}"


# ---------------------------------------------------------------- master list


def parse_masterfilelist(lines: Iterable[str], start_date: str, end_date: str) -> list[RemoteFile]:
    """Keep export files with start_date <= timestamp < end_date. Malformed lines are skipped."""
    lo = date.fromisoformat(start_date).strftime("%Y%m%d") + "000000"
    hi = date.fromisoformat(end_date).strftime("%Y%m%d") + "000000"
    out: dict[str, RemoteFile] = {}
    for line in lines:
        parts = line.split()
        if len(parts) != 3:
            continue
        size, md5, url = parts
        m = _EXPORT_RE.search(url)
        if not m or not size.isdigit():
            continue
        ts = m.group(1)
        if lo <= ts < hi:
            out[ts] = RemoteFile(url=url, size=int(size), md5=md5.lower(), timestamp=ts)
    return [out[k] for k in sorted(out)]


def fetch(url: str, timeout: float = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CONTEXT) as r:
        return r.read()


def load_masterfilelist(url: str, cache: Path, max_age_hours: float = 24) -> list[str]:
    if cache.exists() and (time.time() - cache.stat().st_mtime) < max_age_hours * 3600:
        return cache.read_text().splitlines()
    cache.parent.mkdir(parents=True, exist_ok=True)
    text = fetch(url, timeout=300).decode("utf-8", errors="replace")
    cache.write_text(text)
    return text.splitlines()


# ---------------------------------------------------------------- one file


def filter_export_zip(blob: bytes, event_code: str) -> list[list[str]]:
    """Unzip one export file in memory and return the kept columns of rows with the given event code."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = zf.namelist()
        if len(names) != 1:
            raise ValueError(f"expected one member in zip, got {names}")
        text = zf.read(names[0]).decode("utf-8", errors="replace")

    rows = []
    idx = list(KEEP_COLUMNS.values())
    for rec in csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE):
        if len(rec) != EXPORT_NUM_COLUMNS:
            raise ValueError(f"expected {EXPORT_NUM_COLUMNS} columns, got {len(rec)}")
        if rec[EVENT_CODE_COL] == event_code:
            rows.append([rec[i] for i in idx])
    return rows


class MissingUpstream(Exception):
    """The master list names the file but GDELT's server returns 404: a gap in the source, not our failure."""


def download_one(f: RemoteFile, event_code: str, retries: int = 3) -> list[list[str]]:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            try:
                blob = fetch(f.url)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise MissingUpstream(f.url) from e
                raise
            if len(blob) != f.size:
                raise ValueError(f"size {len(blob)} != listed {f.size}")
            if hashlib.md5(blob).hexdigest() != f.md5:
                raise ValueError("md5 mismatch")
            return filter_export_zip(blob, event_code)
        except MissingUpstream:
            raise
        except Exception as e:  # network errors, bad zips, checksum failures
            last = e
            time.sleep(2**attempt)
    raise RuntimeError(f"{f.url}: {last}")


# ---------------------------------------------------------------- months


def month_paths(shard_dir: Path, month: str) -> tuple[Path, Path]:
    return shard_dir / f"{month}.parquet", shard_dir / f"{month}.manifest.json"


def month_is_complete(shard_dir: Path, month: str) -> bool:
    _, man = month_paths(shard_dir, month)
    return man.exists() and json.loads(man.read_text()).get("complete") is True


def download_month(month: str, files: list[RemoteFile], event_code: str, shard_dir: Path, workers: int) -> dict:
    rows: list[list[str]] = []
    failures: list[str] = []
    missing: list[str] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(download_one, f, event_code): f for f in files}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                rows.extend(fut.result())
            except MissingUpstream as e:
                missing.append(str(e))
            except Exception as e:
                failures.append(str(e))
            if n % 250 == 0 or n == len(files):
                rate = n / max(time.time() - t0, 1e-9)
                print(f"  {month}: {n}/{len(files)} files ({rate:.1f}/s), {len(rows):,} rows, "
                      f"{len(failures)} failed", flush=True)

    df = pd.DataFrame(rows, columns=list(KEEP_COLUMNS), dtype="string")
    df = df.sort_values(["DATEADDED", "GLOBALEVENTID"], kind="stable").reset_index(drop=True)
    shard, man = month_paths(shard_dir, month)
    shard_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(shard, index=False)
    manifest = {
        "month": month,
        "files_listed": len(files),
        "files_ok": len(files) - len(failures) - len(missing),
        "missing_upstream": sorted(missing),
        "failures": sorted(failures),
        "rows": len(df),
        "complete": not failures,
        "written_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    man.write_text(json.dumps(manifest, indent=2))
    return manifest


def stream_source(cfg: dict[str, Any], stream: str) -> tuple[str, Path]:
    """(master list URL, shard folder) of one GDELT stream: 'english' or 'translation'."""
    d = cfg["data"]
    if stream == "english":
        return d["masterfilelist_url"], REPO_ROOT / d["shard_dir"]
    if stream == "translation":
        return d["translation_masterfilelist_url"], REPO_ROOT / d["translation_shard_dir"]
    raise ValueError(f"unknown stream {stream!r}")


def combine(shard_dirs: Path | list[Path], out: Path) -> dict:
    shard_dirs = [shard_dirs] if isinstance(shard_dirs, Path) else shard_dirs
    shards = sorted(p for d in shard_dirs for p in d.glob("*.parquet"))
    manifests = [json.loads(p.with_suffix("").with_suffix(".manifest.json").read_text()) for p in shards]
    incomplete = [m["month"] for m in manifests if not m["complete"]]
    if incomplete:
        raise RuntimeError(f"months with failed downloads, rerun them first: {incomplete}")
    df = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    summary = {
        "shard_dirs": [str(d.relative_to(REPO_ROOT)) if d.is_relative_to(REPO_ROOT) else str(d) for d in shard_dirs],
        "months": sorted({m["month"] for m in manifests}),
        "files": sum(m["files_listed"] for m in manifests),
        "missing_upstream": [u for m in manifests for u in m.get("missing_upstream", [])],
        "rows": len(df),
        "parquet_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "written_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    Path(str(out) + ".manifest.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------- CLI


def run(cfg: dict[str, Any], months: list[str] | None, redo: bool, limit: int | None = None,
        stream: str = "english") -> None:
    d = cfg["data"]
    url, shard_dir = stream_source(cfg, stream)
    lines = load_masterfilelist(url, REPO_ROOT / "data" / "raw" / url.rsplit("/", 1)[1])
    files = parse_masterfilelist(lines, d["start_date"], d["end_date"])
    by_month: dict[str, list[RemoteFile]] = defaultdict(list)
    for f in files:
        by_month[f.month].append(f)

    todo = months or sorted(by_month)
    unknown = [m for m in todo if m not in by_month]
    if unknown:
        raise SystemExit(f"no files listed for months {unknown} (window {d['start_date']}..{d['end_date']})")

    print(f"{len(files):,} export files listed in the window; {len(todo)} month(s) requested.")
    if limit is not None:
        # Test mode: separate folder, so a partial month can never count as complete.
        shard_dir = shard_dir.parent / (shard_dir.name + "_test")
        print(f"Test mode: first {limit} files per month, writing to {shard_dir}")
    for m in todo:
        if limit is None and not redo and month_is_complete(shard_dir, m):
            print(f"{m}: already complete, skipping")
            continue
        t0 = time.time()
        month_files = by_month[m][:limit] if limit is not None else by_month[m]
        man = download_month(m, month_files, d["event_code"], shard_dir, d["download_workers"])
        status = "ok" if man["complete"] else f"{len(man['failures'])} FAILED (rerun to retry)"
        print(f"{m}: {man['files_ok']}/{man['files_listed']} files, {man['rows']:,} rows, "
              f"{time.time() - t0:.0f}s, {status}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", nargs="*", help="YYYY-MM months to fetch (default: every month in the window)")
    ap.add_argument("--redo", action="store_true", help="download months again even if complete")
    ap.add_argument("--combine", action="store_true", help="merge monthly shards into data.raw_path")
    ap.add_argument("--limit", type=int, default=None,
                    help="test mode: only the first N files of each month, written to a separate _test folder")
    ap.add_argument("--stream", choices=["english", "translation"], default="english",
                    help="which GDELT stream to download (translation = GDELT Translingual)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    if args.combine:
        dirs = [stream_source(cfg, s)[1] for s in cfg["data"].get("streams", ["english"])]
        s = combine(dirs, REPO_ROOT / cfg["data"]["raw_path"])
        print(f"Combined {len(dirs)} stream(s), {len(s['months'])} months, {s['rows']:,} rows -> {cfg['data']['raw_path']}")
    else:
        run(cfg, args.months, args.redo, args.limit, args.stream)


if __name__ == "__main__":
    main()
