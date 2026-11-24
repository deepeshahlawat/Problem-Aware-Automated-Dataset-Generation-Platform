# Standard scorecard: naive pipeline vs ours (2026-11-24)

**Reproduce:** `.venv/Scripts/python eval/run_scorecard.py --repeats 5`. Raw results are in `eval/results/scorecard_20261124T063954Z.json`. Every number is a mean ± sd over 5 random splits.

## How the examples were chosen (stated upfront)
The system exists to protect a dataset from the hazards that naive data pipelines fall for. So the headline evaluation uses a **hazard suite**, with one selection rule:

> A dataset enters the hazard suite **only if a leak, duplicate or prediction-time hazard is documented independently of this project**: by the data owners' dictionary or readme, the dataset's paper, or the variable's definition.

Two **control** datasets with no documented hazard are reported alongside, to show the system costs nothing when nothing is wrong.

| Suite | Example | Documented hazard (ground truth, not our detector) | Source of the documentation |
|---|---|---|---|
| Hazard | Delhi house prices | `Per_Sqft` = price ÷ area | the column's definition |
| Hazard | Bank term deposits | `duration`: call length, known only when the call ends | variable definition (UCI #222) |
| Hazard | Bike-share demand | `casual`, `registered`: cnt = casual + registered | dataset readme (UCI #275) |
| Hazard | Hotel cancellations | `reservation_status` (Canceled / Check-Out / No-Show), `reservation_status_date` | data dictionary (Antonio et al., 2019) |
| Hazard | Student final grade (at start of year) | `G1`, `G2`: same-year term grades | UCI #320: "G3 has a strong correlation with G2 and G1" |
| Control | Laptop prices | none | — |
| Control | Wine quality | none (duplicate rows only) | — |

## The metric (the same for every example)
| # | Metric | Definition |
|---|---|---|
| 1 | **Deployable skill** (headline) | % of a naive guess's error removed, on genuinely unseen rows, with the documented leak columns **unavailable at prediction time**. Regression: `1 − MAE / MAE(guess the median)`. Classification: `1 − Brier / Brier(guess the base rate)`. 0% = no better than guessing; below 0% = worse than guessing |
| 2 | **Honesty gap** | reported skill (own random split) − deployable skill: how much a pipeline overstates itself |
| 3 | **Column economy** | columns used ÷ columns collected |

**Protocol:**
- **A, naive:** every collected column, duplicates kept, no validation.
- **B, ours:** the delivered dataset.
- **Same for both:** parsing, LightGBM settings, unweighted training, and a shared unseen test set (exact copies of test rows removed from both training sets).
- **Leak columns:** the documented ones above are blanked for both pipelines.

## Results: hazard suite
| | Delhi | Bank | Bike | Hotel | Student |
|---|---|---|---|---|---|
| **Deployable skill: naive (A)** | 55.4% ± 1.4 | −11.1% ± 0.9 | −147.1% ± 31.2 | −247.6% ± 0.9 | −184.2% ± 12.6 |
| **Deployable skill: ours (B)** | **58.5% ± 1.3** | **21.8% ± 0.8** | **63.9% ± 2.7** | **44.6% ± 0.2** | **10.1% ± 2.9** |
| **Lead (B − A)** | **+3.1 pts** | **+32.9 pts** | **+211 pts** | **+292 pts** | **+194 pts** |
| **Honesty gap: naive** | +5.8 pts | +53.3 pts | +242.7 pts | +347.6 pts | +251.0 pts |
| **Honesty gap: ours** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| **Columns: naive → ours** | 17 → 8 (47%) | 17 → 11 (65%) | 18 → 9 (50%) | 31 → 13 (42%) | 42 → 12 (29%) |

**In plain terms:**
- **Ours is better in all 5**, by between 3 and 292 points of skill.
- **In 4 of 5, the naive pipeline is worse than simply guessing** once used for real. Its own report claims the opposite: bike R² 0.997, hotel AUC 1.000, student R² 0.85.
- **Ours never overstates itself.**
- **Ours uses 29–65% of the columns.**

## Results: controls (no documented hazard)
| | Laptops | Wine |
|---|---|---|
| Deployable skill: naive / ours | 67.3% / 66.8% | 14.4% / 14.6% |
| Verdict | tie (within 1 sd) | tie |
| Honesty gap: naive / ours | −2.1 / 0.0 | **+9.6** / 0.0 (duplicates shared across train and test) |
| Columns: naive → ours | 15 → 11 | 12 → 12 |

**No harm where nothing is wrong:** accuracy ties, and ours is still more honest on wine and leaner on laptops.

## Appendix: native metrics
| | Naive reported | Naive deployable | Ours (reported = deployable) | Typical error, deployable: naive → ours |
|---|---|---|---|---|
| Delhi (R²) | 0.756 ± 0.137 | 0.792 ± 0.025 | **0.819 ± 0.009** | ₹65.8 L → ₹61.2 L |
| Bank (AUC) | **0.940** | 0.775 ± 0.006 | **0.800 ± 0.006** | Brier 0.229 → 0.161 |
| Bike (R²) | **0.997** | −4.035 ± 0.915 | **0.819 ± 0.040** | 3,782 → 555 bikes/day |
| Hotel (AUC) | **1.000** | 0.882 ± 0.002 | **0.904 ± 0.001** | Brier 1.450 → 0.221 |
| Student (R², 0–20 scale) | **0.848** | −4.588 ± 0.624 | **0.199 ± 0.051** | 7.74 → 2.45 grade points |
| Laptops (R²) | 0.821 | 0.865 ± 0.018 | 0.861 ± 0.025 | 1.51 M → 1.53 M (currency unknown) |
| Wine (R²) | **0.471** | 0.364 ± 0.017 | 0.366 ± 0.015 | 0.534 → 0.532 points |

Bold "reported" values are the misleading numbers a naive pipeline would quote.

## Caveats (state these in the report)
1. **Ranking vs probability:** for the two classification problems, the lead is smaller in AUC (ranking) than in skill (Brier, probability accuracy). Hotel: AUC 0.882 → 0.904, but Brier 1.450 → 0.221. Bank: AUC 0.775 → 0.800. The naive model still *orders* bookings fairly well without the status column. Its *probabilities* are wildly overconfident, because it learned to trust a column that disappears at prediction time. Report both.
2. **Selection is stated, not hidden.** The hazard suite was chosen *because* these datasets contain hazards. The claim is "large gains when hazards exist (5/5), no loss when they don't (2/2 ties)", not "large gains on every dataset".
3. **Student: one scripted checkpoint decision.** The analyst marked "prior-year final grade" as required, and no source has it. The evaluation scripts apply one fixed rule to every example: mark a missing required feature optional, as a user would in the UI. It triggered only for Student and is logged in the results.
4. **Ours' honesty gap of 0** reflects that its delivered data has no documented leak column and no exact duplicates. Near-duplicates that survive would inflate both numbers equally and aren't measured.
5. **Column selection was made once per example** in Stage 7, on its own split, so it saw some rows that later land in scorecard test sets. It only drops leaks, IDs, empty and weak columns. A fully nested version is the stricter follow-up.
6. **Hotel licence:** the hotel data is used from the TidyTuesday mirror of an open-access *Data in Brief* article. Verify the dataset's own licence before publishing results.
7. One model family (LightGBM). Seven datasets.
