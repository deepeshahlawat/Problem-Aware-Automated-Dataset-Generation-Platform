# Problems typed live: stress test and fixes (2026-11-28)

**Why:** in a demo, an examiner can type any problem. Before this work, a problem with no registered file always ended in "no trustable source": the web pipeline never searched the live catalog, and the search terms were built badly ("patient has", "has diabete", "diabete their": zero hits).

**Design:** registered files first (reviewed, trusted); only when none fits the problem is the Hugging Face Hub searched, and the chosen dataset is downloaded as Parquet (a minimal Stage 3). The seven registered examples are unaffected (rows, duplicates, kept columns, leaks and status identical; `eval/results/examples_20261128T090149Z.json`).

## Results: 10 problems never seen before (final code)
| Problem | Outcome | Dataset used | Honest score | Time |
|---|---|---|---|---|
| Diabetes from medical measurements | built | Humayd/Diabetes (Pima) | AUC 0.80 | 24 s |
| Heart disease | built | skrishna/heart_disease_uci | AUC 0.94 | 27 s |
| Telecom churn | built, **flagged "suspiciously perfect"** | a synthetic churn table | AUC 1.00 | 21 s |
| Used-car selling price | built | KTHESAT/usa-used-car-market-cars-com (50k rows) | R² 0.51 | 113 s |
| Medical insurance charges | built | cheyennerobinson/medical_insurance_data | R² 0.85 | 103 s |
| Loan default | built | AnguloM/loan_data | AUC 0.67 | 126 s |
| Employee salary | built | an employee-salary table (200k rows, before the 50k cap) | R² 0.98 | 204 s (not re-timed after the cap) |
| Air quality index of a city | **held for review**: only 28 usable rows | a Delhi AQI table | — | 136 s |
| Crop yield | **asked a question**: "Which crop and region?" | — | — | — |
| House rent in Bangalore | built, **flagged "worse than average"** | kidu14/House_Rent_Dataset, filtered to 881 Bangalore rows | R² −2.72 (one ₹35 lakh/month entry, 250× the median) | 24 s |

Every outcome is honest: 7 built, 2 flagged with an explanation, 1 held, 1 clarification. Language-model cost: under 1 US cent per problem.

## Bugs found by this test (all fixed, all generic, all with regression tests in `tests/test_live_search.py`)
| # | Symptom | Fix |
|---|---|---|
| 1 | Web pipeline never used the live catalog | Hugging Face search as a fallback when no registered file fits |
| 2 | Search terms built from filler words ("has diabete") | Only adjacent content words form phrases; target word first; units and generic words dropped |
| 3 | Text datasets (abstracts, Q&A) crowded out tables | Hub modality tags: text-only datasets dropped, tabular first |
| 4 | A readmission table accepted for "has diabetes" (`diabetesMed` matched) | Strict target check for live sources: the model must judge the column *exactly* the target, not a proxy |
| 5 | Survey yes/no values `0.0`/`1.0` unparseable (194,825 nulls) | Numeric yes/no parsing |
| 6 | `gender` text in a yes/no feature became nulls | Type reconciliation also corrects yes/no features |
| 7 | 207,434 survey respondents removed as "exact duplicates" | Same-source rows compared on all their columns; cross-source matches one-to-one only |
| 8 | Three heart datasets with different target codes merged (score 0.46) | Live datasets are never stacked: the best one is used alone |
| 9 | A 0-4 severity scale accepted for a yes/no question | Target values must fit the question (yes/no → at most two labels) |
| 10 | Loan default analysed with "annual income" as target | Stage 1 consistency check and one corrective re-ask |
| 11 | Synthetic data scored a perfect 1.0 silently | "Suspiciously perfect" warning |
| 12 | Bangalore rows rejected (first sampled rows were Kolkata) | Tables with a city/state column accepted provisionally, then filtered to the region (with old/new names: Bangalore/Bengaluru) |
| 13 | No Parquet export for some datasets | Fall back to the repository's original CSV/Parquet (originals before "cleaned/scaled" files) |
| 14 | Unknown size treated as the 100-row sample | Unknown stays unknown; the validation gate checks the real count |
| 15 | 200k-row downloads took ~5 minutes | Live downloads capped at 50k rows |
| 16 | A negative R² shown without explanation | "Worse than average" warning naming the extreme values |

## Honest limits (say these in a demo)
- Results depend on what open data exists. City-specific or company-specific questions may correctly end in "no suitable open data".
- Live datasets are community uploads: quality varies (synthetic tables, entry errors). The system flags what it can detect, and the two checkpoints let the user inspect the source and the column mapping before building.
- Vague problems ("predict crop yield") get a clarification question, by design.

## Follow-up: forecasting problems and editable specs (same day)
**Problem reported by the user:** *"Develop a data set to predict the Air Quality Index (AQI) of Indian cities using historical pollution data, weather conditions and pollutant concentrations"* ended in "no trustable source", although public daily/hourly AQI tables for Indian cities exist.

**Cause:** the analyst framed it as a forecast (target `next_day_aqi`; features `prev_day_aqi`, `prev_day_no2`, ...), but data sets record same-time columns (`aqi`, `no2`) with a date and a station or city. Nothing matched by name, and the user could not rename anything.

**Fixes:**
| Fix | Where |
|---|---|
| Time-shifted names (`prev_day_x`, `x_prev_day`, `yesterday_x`, `next_day_x`, `tomorrow_x`, `lag1_x`, `next_week_x`, ...) are matched to the base column `x` when the source has a date column; ordinary names such as `previous_campaign_outcome` are not treated as shifts | `stages/temporal_shift.py`, discovery |
| The shifted values are derived after download by an exact time join per station/city (value exactly one day earlier or later), so gaps give missing values, never misaligned rows | `temporal_shift.materialise`, integration |
| The feasibility page says how each column is derived ("derived: no2 1 day earlier per name") | discovery, UI |
| Feature names **and the target name** are editable at the specification checkpoint | API `overrides`, UI |
| When the only blockers are missing required columns, the page offers **"Continue without them"** instead of a dead end | UI |

**Result (the user's exact sentence, through the web UI):** source `ixrbhii/india-aqi-hourly-cams` (hourly CAMS data for Indian monitoring stations); 49,812 rows; `next_day_aqi` = each station's AQI 24 hours later; lagged pollutants per station; honest holdout R² **0.88**, no warnings. The seven registered examples are unchanged (`eval/results/examples_20261128T094705Z.json`).

**Limit:** live downloads are capped at 50,000 rows, so a 2-million-row source contributes its first 50,000 rows (a subset of stations and dates). Raise `hf_max_rows` in `config.py` for a fuller dataset.
