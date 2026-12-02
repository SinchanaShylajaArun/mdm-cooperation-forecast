# Teammate's Cooperalink report: summary (UNVERIFIED)

> **Status: not trusted.** This summarises a report produced by one teammate's pipeline. We are rebuilding the
> project independently (see `docs/SPEC.md`). The numbers below are kept only so we can compare our own results
> against them at the end. Do not reuse code, numbers or design choices from it without checking them.

**Title:** Forecasting International Economic Cooperation Links in Temporal Event Networks Using GDELT and Timestral
**Course:** Massive Data Mining (MDM), Rutgers CS
**Team (Group 15):** Urvi Desai, Sinchana Arun, Varesh Patel
**Paper format:** NeurIPS 2026 LaTeX style (`neurips_2026.sty`)

> Sources this overview is built from:
> - `MDMProposal_Group15.pdf` (identical to `mdmProposal (2).pdf`): the 2-page proposal
> - `cooperalink-research-report.pdf`: the 12-page results report from the finished pipeline run
> - `MDM_reference.pdf`: the NeurIPS 2026 formatting instructions and paper checklist (template, not project content)

---

## 1. The question in one paragraph

Given the history of news-reported economic cooperation between two countries, can we predict whether they will
have **at least one new economic-cooperation event in the next 30 days**? We treat the world as a graph that
changes every day: countries are nodes, and an edge exists between two countries when GDELT records a
cooperation event between them. Forecasting future edges is **temporal link prediction**. The twist is to use
**Timestral**, a pretrained time-series foundation model, instead of a graph neural network: we turn each country
pair's history into numbers (daily event counts plus graph-structure features) and let Timestral forecast them,
then convert that forecast into a link probability.

## 2. Key concepts

| Term | Meaning here |
|---|---|
| **GDELT 2.0** | A public database of world events extracted from news articles. Each record says *actor 1 did X to actor 2 on day T*. |
| **CAMEO code 061** | GDELT's event code for *"Cooperate economically"*. It is the only relation we use. |
| **Temporal Knowledge Graph (TKG)** | A graph whose edges are (entity, relation, entity, time) facts. Ours: (country, 061, country, day). |
| **Link** (positive label) | A country pair has **≥ 1 distinct GDELT event with exact CAMEO 061** in days T+1 … T+30. |
| **Negative** | A candidate pair with **zero** such events in a fully covered 30-day window. |
| **Forecast origin / cutoff T** | The day we make a prediction from, using only data up to T. |
| **Timestral-209M** | Mistral AI's zero-shot time-series foundation model (released Oct 2026). Takes numeric sequences, outputs point and quantile forecasts. We do **not** fine-tune it. |
| **Jaccard similarity** | Shared neighbours ÷ total neighbours of the two countries (how much their partner sets overlap). |
| **Preferential attachment** | Degree(A) × Degree(B): well-connected countries tend to form more links. |
| **Persistence baseline** | Predict "link" if the pair had any event in the last 30 days. The simplest strong baseline. |

## 3. The pipeline

```
GDELT 2.0 events (2020–2024, BigQuery)
        │  filter: CAMEO 061, country-level actors, drop self-pairs / regional codes
        ▼
Fixed cohort: top-30 countries by 2020 activity  →  435 unordered pairs
        │
        ▼
Per pair, per day:  y = event count,  S_J = Jaccard,  S_PA = pref. attachment
        │  (rolling 30-day graph defines neighbours)
        ▼
Timestral-209M (zero-shot) on the last 90 days  →  forecast of next 30 days of activity
        │
        ▼
Logistic regression (trained on 2023)  maps forecast → P(link in next 30 days)
        │
        ▼
Evaluate on 12 held-out 30-day windows in 2024 (AP, ROC-AUC, P@K, MRR, Brier)
```

Two Timestral variants are compared:
- **`timestral_count_only`**: 90 days of counts only.
- **`timestral_graph`**: counts + Jaccard + preferential attachment (graph features need 119 days of raw history).

### Year roles (leakage control)

| Year | Role |
|---|---|
| 2020 | Pick the 30-country cohort, then freeze it |
| 2021 | Fit the topology logistic baseline |
| 2022 | Choose its regularisation by macro AP, then refit on 2021–22 |
| 2023 | Fit the four forecast-to-probability logistic heads |
| 2024 | Held-out test: 12 windows × 435 pairs = 5,220 scored rows per model |

## 4. Baselines (10 models in total)

1. **Deterministic rules:** binary persistence, recent 30-day count, Jaccard, common neighbours, preferential attachment
2. **Learned topology:** static logistic regression on the topology features
3. **Classical time series:** ARIMA, Prophet
4. **Ours:** Timestral count-only, Timestral + graph

## 5. Results (from the research report, 2024 test year)

| Model | Macro AP | ROC-AUC | Filtered MRR | Brier |
|---|---|---|---|---|
| **ARIMA** | **0.9107** | **0.8409** | **0.6760** | **0.1608** |
| Prophet | 0.8755 | 0.7805 | 0.6282 | 0.1780 |
| Recent count (30 d) | 0.8699 | 0.7902 | 0.6245 | — |
| Static logistic topology | 0.8513 | 0.7468 | 0.5339 | 0.1948 |
| Timestral count-only | 0.8485 | 0.7492 | 0.5702 | 0.2186 |
| Preferential attachment | 0.8340 | 0.7266 | 0.5209 | — |
| **Timestral + graph** | **0.8281** | 0.6905 | 0.5421 | 0.2193 |
| Common neighbours | 0.8231 | 0.7300 | 0.5132 | — |
| Jaccard | 0.7958 | 0.6903 | 0.4691 | — |
| Binary persistence | 0.7607 | 0.7099 | 0.3820 | — |

**What this says, plainly:**
- Timestral + graph beats binary persistence in **all 12** windows (+6.74 pp AP on average, range +3.1 to +10.7 pp).
- But it **loses to Timestral count-only in all 12 windows** (−2.03 pp on average). Adding graph features hurt.
- It ranks **7th of 10**. ARIMA is the best model on every metric, and a simple 30-day count beats both Timestral variants.
- Every model does well on pairs that were active in the last 30 days (AP ≈ 0.89–0.95) and poorly on pairs that were
  inactive (AP ≈ 0.37–0.57). Most of the predictive signal is "pairs that talked recently keep talking".
- Base rate is high: about 63–68% of pairs have a link in any window, so AP numbers should be read against that.

The report's cover headline (+6.74 pp vs persistence) is true but is the most favourable comparison. **The paper
must report the full ranking honestly**: the main finding is a negative / mixed result for the foundation-model
approach on this task.

### Limitations already identified in the report
- GDELT duplicates: several records can describe one real event; "new" records can be about old events.
- The top-30 cohort favours well-reported countries (China and the USA dominate).
- Timestral was released in 2026, after the 2020–2024 data, so pretraining overlap with the test period is unknown.
- The 12 windows share countries and news conditions, so they are not independent; paired differences are descriptive, not significance tests.
- The count-only vs graph comparison is confounded: the graph variant also sees more raw history (119 vs 90 days).

## 6. Where the project differs from the proposal

| Proposal said | What was built |
|---|---|
| All country pairs | Fixed top-30 cohort (435 pairs), chosen on 2020 data |
| Walk-forward backtest with non-overlapping 30-day windows | Fixed year roles (2020 cohort → 2024 test) with 12 non-overlapping 2024 windows |
| Metrics: ROC-AUC, Precision@K, MRR | Added average precision (now the headline metric) and Brier score / reliability |
| Baselines: Jaccard, common neighbours, ARIMA, Prophet, static logistic | Same, plus binary persistence and recent-count (added after TA feedback) |
| Proposal footer says NeurIPS **2023** | Template to use is NeurIPS **2026** |

TA feedback already addressed: define a link, specify candidates, explain negatives, include persistence baseline.

## 7. Reproducing the run (per the report)

```bash
cooperalink run --config config/research.json --input data/input --output outputs/research_top30_final
cooperalink resume --run-id outputs/research_top30_final
cooperalink report --run-id outputs/research_top30_final
```

Recorded environment: Python 3.12.11, macOS arm64, torch 2.15.0, timestral 1.0.0, statsmodels 0.15.0,
prophet 1.5.0, scikit-learn 1.9.1, pandas 3.1.1. The code itself is **not** in this folder yet.

## 8. What the final paper needs (NeurIPS 2026 template)

- At most **9 content pages**; references, appendix and checklist don't count.
- Use `neurips_2026.sty`; anonymous submission unless the course says otherwise (`final` only if told to).
- Tables with `booktabs`, no vertical rules; captions after figures, before tables.
- **Mandatory NeurIPS Paper Checklist** (16 questions, each [Yes]/[No]/[N/A] + 1–2 sentence justification). Missing it means desk rejection.
  Items most relevant to us: limitations (#2), reproducibility (#4), code/data access (#5), statistical significance (#7),
  compute (#8), licences for GDELT and Timestral (#12), LLM usage (#16).

Suggested paper outline:
1. Introduction and motivation
2. Related work (TKG completion, time-series foundation models, link prediction heuristics)
3. Problem definition (link, negatives, cohort, temporal protocol)
4. Method (features, Timestral, forecast-to-probability mapping)
5. Experimental setup (year roles, baselines, metrics)
6. Results (ranking table, per-window paired differences, activity strata, calibration)
7. Discussion: why ARIMA and recent-count win; why graph features hurt
8. Limitations, then references, appendix and checklist

## 9. Open questions for the team

1. **Where is the `cooperalink` code and the `outputs/research_top30_final` run directory?** Needed to remake
   figures, run extra ablations, and fill checklist items #4, #5 and #8.
2. **What is due next and when?** (Final paper, slides, code submission?) The MDM course deadlines and grading rubric aren't in these files.
3. **Anonymous or named submission?** The template defaults to anonymous; the proposal was named.
4. Should we run a fairer count-only vs graph ablation (same 119-day history) to remove the confound in §5?
