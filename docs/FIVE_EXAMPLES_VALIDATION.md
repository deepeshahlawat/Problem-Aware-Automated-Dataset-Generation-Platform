# Validation on five problems (2026-11-24)

**Reproduce with** `.venv/Scripts/python eval/run_examples.py`; the raw results are in `eval/results/examples_20261124T061535Z.json`. The script follows the same code path as the web app (`dsagent.pipeline`), so both behave identically.

The five problems were chosen to stress **different** parts of the system, not to repeat one easy case:

| # | Problem | Domain | Task | What it stresses |
|---|---|---|---|---|
| 1 | House prices in Delhi | Real estate | Regression | Messy text (localities), Indian number formats (lakh/crore), a **multiplicative leak** (`Per_Sqft` = price ÷ area), an unlicensed source |
| 2 | Laptop prices | Electronics | Regression | **Two files of one dataset**, mixed units (`256GB SSD + 1TB HDD`), an **unstated currency** |
| 3 | Bank term-deposit subscription | Finance | **Classification** | 45,211 rows (speed), semicolon CSV, class imbalance, a **"known only afterwards" leak** (`duration`), documented in the dataset's own notes |
| 4 | Daily bike-share demand | Mobility | Regression | **Dates and recency**, an **additive leak** (`casual + registered = total`), a row-number column that tracks time |
| 5 | Wine quality | Food science | Regression | **Two files to merge** (red + white) whose colour exists only in the file names, many exact duplicates |

All five sources are registered side by side in `data/sources.json` (7 files). For every problem the system has to **find the right files and reject the rest**.

> **Standard metric:** the comparable, task-free scorecard (deployable skill, honesty gap, column economy; 5 repeats; naive vs ours) is in **`docs/SCORECARD.md`**. The scores below are single-run Stage 7 holdout scores in each problem's native metric.

## Results
| | Delhi | Laptops | Bank | Bike | Wine |
|---|---|---|---|---|---|
| Files selected / rejected | 1 / 6 | 2 / 5 | 1 / 6 | 1 / 6 | 2 / 5 |
| Rows in → delivered | 1,259 → 1,155 | 1,302 → 1,248 | 45,211 → 45,090 | 731 → 731 | 6,497 → 5,302 |
| Duplicates removed (exact / near) | 83 / 21 | 28 / 26 | 0 / 121 | 0 / 0 | **1,177** / 18 |
| Leak blocked | **Per_Sqft** (name rule + AI) | none present | **duration** (AI: "known only after the call") | **casual, registered** (additive pair rule, R² 1.000) | none present |
| Identifiers excluded | — | — | — | `instant`, `dteday` | — |
| Validation | passed | **needs review**: price currency unknown | passed (3 non-blocking notes) | passed (advisory: fewer rows than suggested) | passed |
| Honest test score | R² **0.848** | R² **0.803** | AUC **0.803** | R² **0.838** | R² **0.407** |
| Score if leaks were kept | 0.902 | 0.804 | 0.936 | 0.998 | 0.407 |

**Reading the table:**
- **Every leak that exists was blocked, and none was invented.** Laptops and wine have no target-derived columns, and there the "all columns" score equals the honest score. Where a leak exists, keeping it would have inflated the score by +0.05 (Delhi), +0.13 (bank) and +0.16 (bike). That is the gain a careless pipeline would wrongly report.
- **The three leaks were caught by three different rules**: a name rule (Delhi), the AI semantic check (bank) and the additive structure rule (bike). No single rule would have caught all three, which supports using several independent rules.
- **The 1,177 wine duplicates** are a known property of this dataset. They were found without being told.
- **Laptops stays held for review**, correctly, because the price currency is genuinely unknown. Only a person can resolve that.
- Wine's R² of 0.41 is typical for this dataset, whose quality score is a subjective taste rating (Cortez et al., 2009). The comparable published classification results also sit in this range.

## Weaknesses the new examples exposed (all fixed, all generic)
| Found on | Problem | Fix |
|---|---|---|
| Bank, wine | `;`-separated CSVs were read as one column | Delimiter detection (`,` `;` tab `|`), or a `separator` in the manifest |
| Wine | Colour exists only in the file name | Manifest `fixed_values` (constant per-file attributes become real columns: a city, a year, a category) |
| Bike | `casual + registered = cnt` went unseen by the multiplicative pair rule | **Additive pair rule** (target ≈ a ± b, R² ≥ 0.98, coefficients ≈ ±1) |
| Bike | `2011-01-01` was parsed as the number 2011 | Date detection; dated columns drive per-row recency (731/731 rows dated by their own day) |
| Bike | The AI's "at least 3,000 rows" blocked a 731-day series | The spec's `min_rows` is advisory. Delivery is blocked only below a statistical floor (200, or 10 per feature). Editable at the spec checkpoint |
| Bank | AI-guessed category lists (from a *different* version of the dataset) blocked delivery | Feature-level mismatches are **warnings**; only a target mismatch (a unit or currency) blocks |
| Bank | 110 s build on 45k rows | Cached parsing, sampled type checks, batched MinHash, vectorised row selection, skipping duplicate strategy runs, 20k-row cap for scoring signals (the final model still uses every training row): **110 s → 18 s** |

## Data and licences
| Dataset | Source | Licence | Citation |
|---|---|---|---|
| Delhi house prices | GitHub re-upload of the Kaggle MagicBricks scrape | **none stated**: testing only | — |
| Laptop prices | huggingface.co/datasets/Ammok/laptop_price_prediction | Apache-2.0 | — |
| Bank Marketing | UCI ML Repository #222 | CC BY 4.0 | Moro, Rita & Cortez (2014), doi:10.24432/C5K306 |
| Bike Sharing | UCI ML Repository #275 | CC BY 4.0 | Fanaee-T (2013), doi:10.24432/C5W894 |
| Wine Quality | UCI ML Repository #186 | CC BY 4.0 | Cortez et al. (2009), doi:10.24432/C56S3T |

E1 gold feature lists now exist for all five problems (`eval/gold_specs/`, 8 problems in total). The three new ones were written by the assistant and should be **reviewed by the team** before E1 is reported.

## Honest limits
- Each problem has one registered source (or one dataset split across files). Live discovery of *new* sources is Stage 3.
- Scores are single runs with a fixed seed. For the report, repeat the runs 3–5 times and give the mean ± sd, as the evaluation plan says.
- Bike's recency weights are small (mean 0.13) because the data is 14 years old and the analyst chose a 5-year half-life. That's intended behaviour, but it's worth discussing in the report.
