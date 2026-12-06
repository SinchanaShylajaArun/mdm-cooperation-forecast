"""Steps 3-4: choose the country cohort (SPEC D6) and build the daily pair-count panel.

Cohort: rank countries by how many clean events they take part in during ``cohort_year`` only
(an event between A and B counts once for A and once for B), break ties by country code, keep the top N.
Nothing after the cohort year influences who is studied.

Panel: one row per calendar day in [start_date, end_date), one column per unordered cohort pair "AAA-BBB"
(all N*(N-1)/2 pairs, including pairs that never interact), values = number of distinct events that day.

Usage:
    uv run python -m cooplink.data.panel
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

from cooplink.config import REPO_ROOT, load_config


def pair_name(a: str, b: str) -> str:
    a, b = sorted((a, b))
    return f"{a}-{b}"


def select_cohort(events: pd.DataFrame, year: int, n: int) -> pd.DataFrame:
    """Return the full ranking for ``year`` with a ``selected`` flag on the top ``n``."""
    ev = events[events["date"].dt.year == year]
    incidence = pd.concat([ev["country_a"], ev["country_b"]]).value_counts()
    ranking = (
        incidence.rename_axis("country").reset_index(name="incidence")
        .sort_values(["incidence", "country"], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )
    if len(ranking) < n:
        raise ValueError(f"only {len(ranking)} countries have events in {year}, cannot pick {n}")
    ranking["rank"] = ranking.index + 1
    ranking["selected"] = ranking["rank"] <= n
    ranking["selection_year"] = year
    return ranking


def build_panel(
    events: pd.DataFrame, cohort: list[str], start_date: str, end_date: str, weight: str | None = None
) -> pd.DataFrame:
    """Days x pairs. Each event counts 1, or its ``weight`` column (e.g. NumMentions) if given."""
    days = pd.date_range(start_date, end_date, freq="D", inclusive="left", name="date")
    pairs = [pair_name(a, b) for a, b in itertools.combinations(sorted(cohort), 2)]

    members = set(cohort)
    ev = events[events["country_a"].isin(members) & events["country_b"].isin(members)]
    ev = ev[(ev["date"] >= days[0]) & (ev["date"] <= days[-1])]
    grouped = ev.assign(pair=ev["country_a"] + "-" + ev["country_b"]).groupby(["date", "pair"])  # a < b already
    counts = (grouped[weight].sum() if weight else grouped.size()).unstack("pair", fill_value=0)
    return counts.reindex(index=days, columns=pairs, fill_value=0).astype("int32")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    d, p = cfg["data"], cfg["pairs"]

    events = pd.read_parquet(REPO_ROOT / d["clean_path"])
    ranking = select_cohort(events, p["cohort_year"], p["cohort_size"])
    cohort_path = REPO_ROOT / p["cohort_path"]
    cohort_path.parent.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(cohort_path, index=False)
    cohort = ranking.loc[ranking["selected"], "country"].tolist()

    panel = build_panel(events, cohort, d["start_date"], d["end_date"])
    panel_path = REPO_ROOT / p["panel_path"]
    panel.to_parquet(panel_path)
    mentions = build_panel(events, cohort, d["start_date"], d["end_date"], weight="NumMentions")
    mentions.to_parquet(REPO_ROOT / p["mentions_panel_path"])

    in_cohort = events["country_a"].isin(cohort) & events["country_b"].isin(cohort)
    summary = {
        "cohort_size": len(cohort),
        "pairs": panel.shape[1],
        "days": panel.shape[0],
        "events_total": len(events),
        "events_within_cohort": int(in_cohort.sum()),
        "events_within_cohort_share": round(float(in_cohort.mean()), 4),
        "panel_total_equals_cohort_events": int(panel.to_numpy().sum()) == int(in_cohort.sum()),
        "pairs_never_active": int((panel.sum() == 0).sum()),
        "share_pair_days_nonzero": round(float((panel.to_numpy() > 0).mean()), 4),
    }
    Path(str(panel_path) + ".summary.json").write_text(json.dumps(summary, indent=2))
    print("Cohort:", ", ".join(cohort))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
