# Data notes (for the report's data section)

Pipeline run on 2026-12-03 with `configs/default.yaml`. Every number below is reproduced by:

```bash
uv run python -m cooplink.data.download            # then --combine
uv run python -m cooplink.data.clean
uv run python -m cooplink.data.panel
```

## Source

| | |
|---|---|
| Source | GDELT 2.0 event export files, 15-minute updates, `data.gdeltproject.org/gdeltv2/` |
| Window | DATEADDED 2020-01-01 00:00 to 2025-01-01 00:00 UTC (exclusive) |
| Files listed in master list | 172,025 |
| Files missing on GDELT's server (HTTP 404) | 91 (0.05%): 1 on 2020-12-14; 83 on 2022-11-10/11 (~20 h outage); 7 on 2023-03-23 (~1.5 h) |
| Every downloaded file | size and MD5 checked against the master list |
| CAMEO 061 rows | 1,332,404 (re-download of the gap months reproduced identical counts) |

GDELT quirk: in early January 2020 most rows carry `SQLDATE` years of 1920 (e.g. `19200101`). We date events by
`DATEADDED` (SPEC D2), which is correct throughout.

## Cleaning (`data/processed/events_061_clean.parquet.audit.json`)

| Step | Rows |
|---|---|
| Raw 061 rows | 1,332,404 |
| Dropped: an actor has no country code | 676,487 (50.8%) |
| Dropped: a code is a region/bloc, not a country | 92,922 (EUR 60,931; AFR 22,090; SEA 6,854; NMR 5,023; others < 1,000) |
| Dropped: same country on both sides | 28,987 |
| Dropped: duplicate GLOBALEVENTID | 0 |
| **Clean country-pair events** | **534,008** |
| Countries / unordered pairs seen | 201 / 6,431 |
| Renamed | TMP → TLS (East Timor), 256 occurrences |

## Cohort choice (SPEC D6)

Countries ranked by 2020 event incidence only. Comparison on 30-day blocks in 2023:

| N | Pairs | Share of clean events covered | Pairs never active 2020–24 | Positive rate | Positive rate among pairs inactive the previous 30 days |
|---|---|---|---|---|---|
| 30 | 435 | 55.5% | 0 | 62.0% | 35.4% |
| **50** | **1,225** | **72.6%** | **59** | **41.1%** | **20.6%** |
| 75 | 2,775 | 84.9% | 431 | 26.1% | 12.9% |
| 100 | 4,950 | 92.7% | 1,342 | 18.0% | 9.0% |

**Chosen: N = 50.** At N = 30 most pairs are positive in any window, so "active last month" nearly solves the
task and inflates ranking metrics. At N = 50 labels are near balanced and one in five quiet pairs starts
cooperating, which is the hard case worth testing. Larger N mostly adds never-active pairs and multiplies
Timestral compute. N = 75 is a candidate robustness check.

Cohort (rank order): CHN, USA, AUS, RUS, GBR, CAN, JPN, IRN, TUR, DEU, VNM, KOR, MEX, FRA, MYS, PAK, ISR, BRA,
SAU, IDN, THA, ITA, TWN, SGP, EGY, NZL, BGD, UKR, ESP, KEN, AZE, NLD, IRL, IND, PHL, IRQ, AFG, BLR, NGA, ARE,
KAZ, UGA, ARG, KHM, CHL, VEN, GRC, QAT, CHE, NOR. Full ranking: `data/processed/cohort.csv`.

## Panel (`data/processed/daily_pair_counts.parquet`)

| | |
|---|---|
| Shape | 1,827 days × 1,225 pairs |
| Events inside the cohort | 387,617 (panel total matches exactly) |
| Pair-days with ≥ 1 event | 5.1% |
| Pairs with no event in 5 years | 59 |
