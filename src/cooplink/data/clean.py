"""Step 2: turn raw CAMEO 061 rows into clean, undirected, country-pair events (SPEC D2-D5).

Rules, applied in this order, each one counted in the audit:
0. rename old CAMEO codes to their ISO code (``country_code_aliases``, e.g. TMP -> TLS for East Timor);
1. drop rows where either actor has no country code;
2. drop rows where either code is not a country (regions and blocs such as EUR, AFR, SEA);
3. drop self-pairs (a country cooperating with itself);
4. keep one row per GLOBALEVENTID;
5. the event's day is the UTC day of DATEADDED (when GDELT recorded it), never SQLDATE.

Each event becomes an unordered pair (country_a < country_b alphabetically).

Usage:
    uv run python -m cooplink.data.clean
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pycountry

from cooplink.config import REPO_ROOT, load_config

OUTPUT_COLUMNS = ["GLOBALEVENTID", "date", "country_a", "country_b", "NumMentions", "NumSources", "SQLDATE"]


def country_codes(extra: Iterable[str] = (), exclude: Iterable[str] = ()) -> frozenset[str]:
    iso = {c.alpha_3 for c in pycountry.countries}
    return frozenset((iso | set(extra)) - set(exclude))


def clean_events(
    raw: pd.DataFrame, countries: frozenset[str], aliases: dict[str, str] | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    aliases = aliases or {}
    a1 = raw["Actor1CountryCode"].fillna("").astype(str)
    a2 = raw["Actor2CountryCode"].fillna("").astype(str)
    audit: dict[str, Any] = {"rows_in": len(raw)}
    audit["aliased_codes"] = {
        old: int((a1 == old).sum() + (a2 == old).sum()) for old in aliases if ((a1 == old) | (a2 == old)).any()
    }
    a1, a2 = a1.replace(aliases), a2.replace(aliases)

    blank = (a1 == "") | (a2 == "")
    audit["dropped_blank_country"] = int(blank.sum())

    not_country = ~blank & ~(a1.isin(countries) & a2.isin(countries))
    rejected = Counter(c for c in pd.concat([a1[not_country], a2[not_country]]) if c and c not in countries)
    audit["dropped_not_a_country"] = int(not_country.sum())
    audit["not_a_country_codes"] = dict(rejected.most_common())

    self_pair = ~blank & ~not_country & (a1 == a2)
    audit["dropped_self_pair"] = int(self_pair.sum())

    keep = ~(blank | not_country | self_pair)
    df = raw.loc[keep].copy()
    a1, a2 = a1[keep], a2[keep]
    df["country_a"] = a1.where(a1 < a2, a2)
    df["country_b"] = a2.where(a1 < a2, a1)

    before = len(df)
    df = df.drop_duplicates(subset="GLOBALEVENTID", keep="first")
    audit["dropped_duplicate_event_id"] = before - len(df)

    dateadded = df["DATEADDED"].astype(str)
    if not dateadded.str.fullmatch(r"\d{14}").all():
        raise ValueError("DATEADDED must be YYYYMMDDHHMMSS")
    df["date"] = pd.to_datetime(dateadded.str[:8], format="%Y%m%d")
    for col in ("NumMentions", "NumSources"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    df = df[OUTPUT_COLUMNS].sort_values(["date", "country_a", "country_b", "GLOBALEVENTID"]).reset_index(drop=True)
    audit["rows_out"] = len(df)
    audit["countries_seen"] = int(pd.concat([df["country_a"], df["country_b"]]).nunique())
    audit["pairs_seen"] = int(df[["country_a", "country_b"]].drop_duplicates().shape[0])
    return df, audit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    d = cfg["data"]

    raw = pd.read_parquet(REPO_ROOT / d["raw_path"])
    countries = country_codes(d.get("extra_country_codes", []), d.get("exclude_country_codes", []))
    df, audit = clean_events(raw, countries, d.get("country_code_aliases", {}))

    out = REPO_ROOT / d["clean_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    Path(str(out) + ".audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps({k: v for k, v in audit.items() if k != "not_a_country_codes"}, indent=2))
    print("Most common non-country codes:", list(audit["not_a_country_codes"].items())[:15])


if __name__ == "__main__":
    main()
