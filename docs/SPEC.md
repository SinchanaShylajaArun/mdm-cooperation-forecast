# Build spec: decoding the MDM proposal

Course: **Massive Data Mining (MDM)**, Rutgers CS. Group 15: Urvi Desai, Sinchana Arun, Varesh Patel.
Source: `MDMProposal_Group15.pdf` (2 pages). Deliverables: **this codebase** and **a report of our analysis**
(NeurIPS 2026 style).

This file turns the proposal into things we can build and test. Section 1 is what the proposal says.
Section 2 is every place it is vague, with the decision we take by default. Defaults are marked **[D#]**
so they can be changed in one place (`configs/default.yaml`) and cited in the report.

---

## 1. What the proposal commits us to

### 1.1 The task
Predict future links in a temporal knowledge graph of countries:
given the history up to day **T**, predict whether the link (country *i*, *cooperates economically with*,
country *j*) appears within the next **H = 30** days.

### 1.2 Data (§3.1)
- **GDELT 2.0 Event Database**: pre-extracted, CAMEO-coded events `(actor1, event code, actor2, date)`.
- **One relation only**: CAMEO **061** = *Cooperate economically*.
- **Country level**: actors are reduced to their country.
- **Period**: 2020 to 2024.
- For each pair `(i, j)` build a **daily interaction count** series `y_ij(t)`.
- Context window for the forecaster: **W = 90 days** of history, `Y_ij(T) = [y_ij(T−W), …, y_ij(T)]`.

### 1.3 Features (§3.2)
For each day *t*, from the graph snapshot `G_t` with neighbour sets `N_t(·)`:
- **Jaccard**: `S_J(i,j,t) = |N_t(i) ∩ N_t(j)| / |N_t(i) ∪ N_t(j)|`
- **Preferential attachment**: `S_PA(i,j,t) = |N_t(i)| · |N_t(j)|`
- Multivariate input per pair per day: `X_ij(t) = [y_ij(t), S_J(t), S_PA(t)]`

### 1.4 Model (§3.2)
1. **Timestral** (zero-shot, no fine-tuning) forecasts interaction intensity
   `ŷ_ij(T+1 : T+H) = Timestral(X_ij over the last W days)`.
2. A **logistic function** maps the forecast to a probability
   `P(Link_ij = 1) = σ(wᵀ ŷ_ij + b)`, with `w, b` fitted by logistic regression **on validation data**.

### 1.5 Evaluation (§3.3)
- **Strict walk-forward backtest** with **non-overlapping 30-day evaluation windows**.
- **Baselines**
  1. Static topological scores at T: **Jaccard**, **Common Neighbours**
  2. Classical time series: **ARIMA**, **Prophet**
  3. **Static logistic regression** on rolling topological features
- **Metrics**: **ROC-AUC**, **Precision@K**, **MRR**

That is the whole commitment. Everything below is our interpretation.

---

## 2. Gaps in the proposal and our default decisions

| # | Question the proposal leaves open | Default decision | Why |
|---|---|---|---|
| D1 | How do we get GDELT 2.0? | Stream the raw 15-minute export files listed in `data.gdeltproject.org/gdeltv2/masterfilelist.txt` (about 175,000 files, ~28 GB zipped for 2020–2024), check each file's MD5, keep only `EventCode = '061'` rows, and save one Parquet shard per month (resumable). | No cloud account needed, and every file is checksum-verified. Only the filtered rows are stored, so disk use stays small. |
| D2 | Which date is "the day" of an event? | `DATEADDED` (when GDELT recorded it), not `SQLDATE` (claimed event date). | At forecast time T we can only know events GDELT had already added. Using `SQLDATE` leaks: an article published later can backdate an event into the past. `SQLDATE` is also unreliable: in GDELT's own files from early January 2020, most rows have `SQLDATE` in **1920** (e.g. `19200101`); this is gone by mid-January. Verified 2026-12-03 on the raw files `20200102120000` (888 rows dated 1920) vs `20200115120000` (none). |
| D3 | What counts as a country? | `Actor1CountryCode` and `Actor2CountryCode`, both non-empty, both in a list of real countries (drop regional codes such as `EUR`, `AFR`, `SEA`), and different from each other. | CAMEO uses 3-letter codes that include regions and blocs. A self-pair is not a link. |
| D4 | Directed or undirected? | **Undirected**: `(i, j)` and `(j, i)` are the same pair. | Jaccard and PA are symmetric, and "cooperate economically" is about the relationship. |
| D5 | How are repeated records counted? | `y_ij(t)` = number of **distinct `GLOBALEVENTID`s** for the pair on day t. Record `NumMentions` too, for a later sensitivity check. | GDELT often repeats one real event; distinct IDs remove exact duplicates. |
| D6 | Which pairs are candidates? | Countries are the **top N by 2020 activity** (N configurable, start with **N = 50** → 1,225 pairs), chosen from 2020 data only and then frozen. Every pair among them is a candidate, including pairs that never interacted. **Confirmed N = 50 on the real data; the N = 30/50/75/100 comparison is in `docs/DATA_NOTES.md`.** | All ~200 countries give ~20,000 pairs, which is too many for CPU Timestral runs and mostly zeros. Choosing on 2020 only avoids leaking future activity into who gets studied. |
| D7 | What is the label "Link at T+H"? | `Link_ij(T) = 1` if the pair has **≥ 1 event on days T+1 … T+30**, else 0. | "Exactly on day T+30" would be almost always 0 and isn't a useful question. |
| D8 | What is the graph snapshot `G_t`? | Edge between i and j if they had **≥ 1 event in the trailing 30 days** (t−29 … t). | A single day's graph is too sparse for neighbourhood features. |
| D9 | How do Jaccard and PA go into Timestral? | Count series is the **target**; `S_J` and `S_PA` are **past-only covariates** (Timestral supports these natively). Variant without covariates is also run (ablation). Both variants get exactly the **same 90-day context**. | Matches the proposal's `X_ij(t)` and keeps the ablation fair. |
| D10 | What is `ŷ` in `wᵀ ŷ + b`? | Default: the 30-day **median** forecast summarised as `[sum, max, last-7-day sum]` of the forecast, plus the 0.1 and 0.9 quantile sums and the sum of daily means (mean of the quantiles; added because the daily median of a bursty count is usually 0 and undercounts; decided on 2022 train origins only). Ablation: the full 30-dim median vector. Inputs `log1p`-transformed. | 30 correlated weights fitted on a small validation set overfit; the summary is the robust default and the full vector keeps the proposal's literal form. |
| D11 | Train / validation / test split in time? | **2020–2021**: history only (warm-up for features and country selection). **2022**: training for the static logistic baseline. **2023**: validation, chooses every hyperparameter (the maps' regularisation C). **As built:** the maps are fitted on 2022 and refitted on 2022+2023 for the test year, rather than fitted on 2023 alone as the proposal says; fitting and choosing C on the same year would make validation scores optimistic. **2024**: test, never used for any choice. | Walk-forward, no peeking. |
| D12 | What does "walk-forward" mean exactly? | Forecast origins every 30 days (non-overlapping label windows). Each origin uses only data ≤ T. **As built (`cooplink.fitting`):** every learned map (logistic topology and all forecast maps) is fitted on 2022 origins, C is picked by mean per-origin AP on 2023, then refitted on 2022+2023 with that C and frozen for 2024 (main result). Ablation: refit at every 2024 origin on all labels that have fully matured before T (expanding window). | The frozen version is simplest to explain; the expanding version is the strict reading of walk-forward. |
| D13 | ARIMA / Prophet setup? | Fit per pair on the same 90-day count context, forecast 30 days, then the same D10 summary + logistic map as Timestral. **As built:** ARIMA(1,0,1) with a constant, 80% interval; Prophet with weekly seasonality only, 80% interval. A history that is constant (mostly all-zero, 41% of pair-origins) gets a constant forecast. | Same input and same mapping, so the only difference is the forecaster. |
| D14 | Extra sanity baselines? | Add **persistence** (1 if any event in the last 30 days) and **recent count** (events in last 30 days). Clearly labelled as added. | Any model that can't beat "they cooperated last month" isn't useful. Required for an honest report. |
| D15 | How are Precision@K and MRR defined? | **Precision@K**: per origin, rank all candidate pairs by score, fraction of positives in the top K; K ∈ {10, 50, 100, 250, 500} (250 and 500 added after validation showed 10–100 saturate near 1.0 for every model, since ~500 pairs are positive per window; decided before any test scoring). **MRR**: per origin and per country i with at least one positive partner, rank all other candidate countries j by score; mean of 1 / (rank of each true partner), with other true partners filtered out. **Plus average precision**, because positives may be common and ROC-AUC alone can mislead. | The proposal names these metrics but doesn't define them. |
| D16 | Uncertainty? | Report every metric per window, then mean ± a **paired bootstrap** interval over the 2024 windows for the main comparisons. | Windows aren't independent, so we say so and avoid claiming significance. |
| D17 | Which Timestral checkpoint? | `mistralai/Timestral-209M` (as proposed), pinned to the Hugging Face commit hash. Ablation if time allows: 28M. | Reproducibility. Note Timestral was released Oct 2026, after the data; pretraining overlap is unknown and goes in limitations. |

---

## 3. Build order (one commit or PR per step)

Each step ends with something that runs and a test that proves it.

| Step | What | Done when |
|---|---|---|
| 0 | Repo skeleton, config, test runner | `pytest` passes on an empty suite; this spec committed |
| 1 | `data/download.py`: raw GDELT files → monthly 061 shards → `data/raw/gdelt_061_2020_2024.parquet` | Every month's manifest says complete; row counts and file hash saved alongside |
| 2 | `data/clean.py`: country filter, undirected pairs, distinct IDs, `DATEADDED` day | Unit tests on a hand-made fixture (self-pairs dropped, regions dropped, (A,B)=(B,A)) |
| 3 | EDA notebook/script: events per year, per country, pair sparsity | Choose N for D6; record the cohort file |
| 4 | `data/panel.py`: daily pair × day count panel for the cohort | Shape = pairs × days; totals match cleaned data |
| 5 | `features/graph.py`: trailing-30-day graph, Jaccard, CN, PA per pair per day | Tests on a tiny graph with known answers |
| 6 | `labels.py` + `splits.py`: origins, 30-day labels, year roles | Tests: no label window overlaps its own context; no 2024 data used before the test step |
| 7 | `baselines/heuristics.py`: persistence, recent count, Jaccard, CN, PA | Scores for every (origin, pair) |
| 8 | `metrics.py`: AP, ROC-AUC, P@K, MRR | Tests against hand-computed values |
| 9 | `baselines/logistic_topology.py` | Fitted on 2022, evaluated on 2024 |
| 10 | `models/timestral_forecast.py`: count-only and with covariates | Smoke test on 3 pairs; full run cached to disk |
| 11 | `models/arima.py`, `models/prophet.py` | Same output format as step 10 |
| 12 | `mapping.py`: forecast → probability (fit on 2023) | Calibration plot on 2023 |
| 13 | `evaluate.py`: full 2024 backtest, tables and figures | One command reproduces every number in the report |
| 14 | Report (NeurIPS 2026 template + checklist) | PDF builds |

## 4. Repository layout

```
configs/default.yaml      all the [D#] defaults
src/cooplink/             package code
tests/                    pytest
data/                     raw and processed data (git-ignored)
outputs/                  run outputs, figures, tables (git-ignored)
docs/SPEC.md              this file
docs/reference/           summaries of outside material (unverified)
report/                   LaTeX source of the final report (local only, git-ignored)
```
