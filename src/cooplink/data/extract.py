"""Step 1: pull CAMEO 061 events from the GDELT 2.0 BigQuery table (SPEC D1, D2).

The extract is deliberately raw: it filters only by event code and date, and keeps every column later steps
need for cleaning (D3-D5) and auditing. Cleaning happens in ``cooplink.data.clean``.

Usage:
    uv run python -m cooplink.data.extract --project YOUR_GCP_PROJECT --dry-run   # bytes scanned, no cost
    uv run python -m cooplink.data.extract --project YOUR_GCP_PROJECT             # writes the Parquet file
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cooplink.config import REPO_ROOT, load_config

COLUMNS = (
    "GLOBALEVENTID",
    "SQLDATE",
    "DATEADDED",
    "Actor1CountryCode",
    "Actor2CountryCode",
    "Actor1Code",
    "Actor2Code",
    "EventCode",
    "IsRootEvent",
    "NumMentions",
    "NumSources",
    "NumArticles",
    "GoldsteinScale",
    "AvgTone",
    "SOURCEURL",
)

# _PARTITIONTIME is the ingestion day. Widen it by a day on each side so no event near a boundary is lost;
# the exact cut is made on DATEADDED.
PARTITION_SLACK_DAYS = 1


def _dateadded_int(d: str) -> int:
    """'2020-01-01' -> 20200101000000 (DATEADDED is YYYYMMDDHHMMSS in UTC)."""
    return int(date.fromisoformat(d).strftime("%Y%m%d")) * 1_000_000


def build_query(data_cfg: dict[str, Any]) -> str:
    start, end = data_cfg["start_date"], data_cfg["end_date"]
    p_start = date.fromisoformat(start) - timedelta(days=PARTITION_SLACK_DAYS)
    p_end = date.fromisoformat(end) + timedelta(days=PARTITION_SLACK_DAYS)
    code = data_cfg["event_code"]
    if not code.isdigit():
        raise ValueError(f"event_code must be a CAMEO digit string, got {code!r}")
    return (
        f"SELECT {', '.join(COLUMNS)}\n"
        f"FROM `{data_cfg['bigquery_table']}`\n"
        f"WHERE _PARTITIONTIME >= TIMESTAMP('{p_start}')\n"
        f"  AND _PARTITIONTIME < TIMESTAMP('{p_end}')\n"
        f"  AND DATEADDED >= {_dateadded_int(start)}\n"
        f"  AND DATEADDED < {_dateadded_int(end)}\n"
        f"  AND EventCode = '{code}'"
    )


def run(project: str, dry_run: bool, config_path: str | None = None) -> None:
    from google.cloud import bigquery  # imported here so tests don't need credentials

    cfg = load_config(config_path) if config_path else load_config()
    query = build_query(cfg["data"])
    client = bigquery.Client(project=project)

    job = client.query(query, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
    gb = job.total_bytes_processed / 1e9
    print(f"Query will scan {gb:.2f} GB (BigQuery free tier: 1,000 GB per month).")
    if dry_run:
        print(query)
        return

    df = client.query(query).to_dataframe()
    out = REPO_ROOT / cfg["data"]["raw_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    manifest = {
        "query": query,
        "rows": len(df),
        "gb_scanned": round(gb, 3),
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parquet_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    Path(str(out) + ".manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {len(df):,} rows to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="Google Cloud project ID that pays for (free-tier) queries")
    ap.add_argument("--dry-run", action="store_true", help="only report bytes scanned and print the query")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    run(args.project, args.dry_run, args.config)


if __name__ == "__main__":
    main()
