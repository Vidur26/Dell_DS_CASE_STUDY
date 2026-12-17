# Data quality notes: kit end date prediction

These notes cover loading, assessing, cleaning and joining the data. Analysis uses only the five files provided, as the case study requests. To reproduce:

```bash
pip install -r requirements.txt
python src/data_loader.py      # prints the assessment
python src/preprocessing.py    # writes cleaned, joined data to data/processed/ (not in Git)
```

## Result

| Dataset | Raw rows | Final rows | Change |
|---|---|---|---|
| Train | 179,853 | 177,727 | 2,126 rows removed (1.2%) |
| Inference | 12,069 | 12,069 | None; original order kept in `row_id` |

The target is `kit_duration_mins`, the time from `kit_start` to `kit_end`. A predicted kit end date is `kit_start` plus the predicted duration.

## Findings and treatment

| Finding | Evidence | Treatment | Assumption |
|---|---|---|---|
| Dates have no time of day | Every date in every file is midnight | Target is always a whole number of days (multiples of 1,440 minutes) | A1 |
| Kit ends before it starts | 734 train rows, all on five start dates; 562 are on 2025-07-08. `kit_end` is never before `download_date`, which points to an overwritten `kit_start` | Dropped | A2 |
| Early orders are a biased sample | No train order ends before 2025-03-10. The 1,392 orders started earlier average 3.3 days, against 1.4 in the cleaned data | Dropped | A3 |
| Very long durations | 153 rows over 14 days, up to 76 days; many share start and end dates, such as 30 orders from 2025-12-19 to 2026-01-08 | Kept and flagged; capped copy of the target added | A4 |
| Placeholder ship dates | 1900-01-01 in 28 train rows and 1 inference row | Set to missing and flagged | A5 |
| Ship date before kit start | 6,691 raw train rows (3.7%) and 369 inference rows, including the placeholders | Kept; non-placeholder cases flagged | A5 |
| Zero quantity | 4 train rows, with `line_qty` of 6 to 8 | Replaced with `line_qty` | A6 |
| Documented order key is not unique | 10 train pairs share `sales_order_id` + `family_desc`; they differ in `tie_num` | Kept as separate product lines | A7 |
| Missing expected minutes | No match for 24.5% of raw train rows and 19.8% of inference rows; no spelling variants found | Left missing and flagged | A8 |
| Unnamed family in expected minutes | 1 row | Dropped | |
| Calendar site differs from order site | `FCJ` against `KHO` | Joined on date only; calendar site dropped | A9 |
| Capacity has one row per order, not per date | 191,934 rows for 317 dates, identical within a date; 12 rows have no date. A direct join would produce 145 million rows | Reduced to one row per date | A10 |
| Overtime flag contradicts hours | 2025-11-01: 5.5 overtime hours, flag 0 | Flag recalculated from hours | |
| Missing download date | 5 train rows | Left missing and flagged | |
| Zero order amount | 2,049 raw train rows and 100 inference rows | Kept and flagged | |

## Assumptions

- **A1.** Duration can only be learned to the nearest day, although it is expressed in minutes.
- **A2.** The true start of a negative-duration order cannot be recovered. Other orders on the same five dates may also have a wrong start that happens to give a plausible duration; these cannot be identified and remain.
- **A3.** Orders started before 2025-03-10 appear only if they ran long enough to end on or after that date.
- **A4.** Long durations are real delays, not errors. The 14-day limit is the 99.9th percentile. Models may train on the capped target but should be evaluated on the uncapped one.
- **A5.** 1900-01-01 means "missing". Other ship dates before kit start are late or outdated estimates.
- **A6.** An order in production cannot have zero units.
- **A7.** `tie_num` identifies a separate product line within an order.
- **A8.** Missing expected minutes should be imputed inside the modelling folds, if at all.
- **A9.** The calendar describes our factory, and the site code differs because of masking.
- **A10.** Replaced by A16: capacity hours are no longer assumed to be known in advance.

## Points to carry into feature engineering and modelling

1. **Validate by time.** Train starts run to 2026-01-31 and inference runs from 2026-02-03 to 2026-03-07, so a random split would overstate accuracy.
2. **Treat `is_cfi` with caution.** It is 18-30% a month until September 2025, jumps on 2025-10-02 and is 100% from December and throughout inference. This looks like a change in recording, and the column carries no information for inference rows.
3. **Some calendar flags are constant in inference.** `is_holiday`, `is_idc` and `is_eoq` are all 0 there.
4. **Do not multiply `expected_kit_minutes` by quantity.** The dictionary calls it per unit, but average duration barely changes with quantity. Its rank correlation with duration is 0.13 alone and 0.03 after multiplying. `feature_engineering.py` uses it unscaled.
5. **Keep an order's lines together.** Lines of one sales order share the same start and end dates, so splitting them across folds leaks the answer.
6. **Expect unseen products.** 10 inference rows have a `family_desc` that never appears in train.
7. **Exclude target-derived columns.** They are listed in `TARGET_DERIVED_COLS` in `src/config.py`.
8. **Open question on dates.** Saturday is nearly the busiest day for kit starts (35,441, behind only Thursday), Monday is slow (11,556), and several listed holidays fall a day after the US holiday. Dates may be shifted by a day, but the evidence is mixed, so nothing was adjusted.

## Feature engineering: added assumptions

Error figures below come from an untuned diagnostic model on the three time-ordered folds (default set: RMSE 1.481 days, MAE 0.858). Adding a column of random noise moved RMSE by up to 0.003 days in a single fold. Single-group differences are small and often change sign between folds, so they guide the defaults rather than prove them.

- **A11. Expected minutes describe a whole order, not one unit.** They are used unscaled, plus their total. Adding kit minutes x quantity did not help (RMSE +0.002).
- **A12. `order_amt` and `quantity_produced` are order totals repeated on each line.** Both are constant within every order, so summing them would double-count. Total order quantity is summed from `line_qty`, which equals `quantity_produced` for 99.2% of orders; the rest appear to have lines missing from the data.
- **A13. `is_cfi` changed meaning in October 2025.** Its rank correlation with duration was 0.001 before the change. Adding it did not help (RMSE +0.003). Off by default.
- **A14. `est_ship_date` is set before kitting starts.** The share of orders with a ship date before kit start stays at about 3-5% for durations of 0 to 7 days, so there is no sign that it was revised after delays. This cannot be proven from the data. The time to ship date has also drifted, from a median of 12 days in train to 73 in inference.
- **A15. Working days are Monday to Friday, less listed holidays.** The calendar ends on 2026-03-10, so later holidays are not counted.
- **A16. Capacity may be recorded after the fact.** The file only covers dates on which orders started, which suggests it was built from actual activity. Hours mostly follow a fixed pattern by weekday and holiday, so the calendar already carries most of that information. The exceptions, such as overtime on 5 of 46 Mondays, may reflect decisions made on the day. Adding overtime changed RMSE by -0.004 on average, but helped in only one of three folds. Off by default; to include it, use `get_feature_columns("regular_hours", "overtime")`.
- **A17. Fiscal week of quarter and raw family names are off by default.** Each raised average RMSE slightly (+0.007 and +0.006). Train covers less than one year, so fiscal week cannot be separated from one-off events. Family names have hundreds of sparse levels and would need smoothed encoding fitted inside each fold.

## Validation design

| Fold | Train | Validation | Validation rows |
|---|---|---|---|
| 0 | 2025-03-10 to 2025-10-22 | 2025-10-25 to 2025-11-25 | 17,355 |
| 1 | 2025-03-10 to 2025-11-24 | 2025-11-27 to 2025-12-29 | 18,372 |
| 2 | 2025-03-10 to 2025-12-27 | 2025-12-30 to 2026-01-31 | 16,923 |

- Each fold predicts 33 days after a 2-day gap, matching the inference period.
- Splitting on `kit_start` keeps every sales order whole; the code checks this for each fold.
- Orders still open at the cut-off stay in training, as they do in the real files (831 train orders end on or after the first inference date). Removing them would keep only fast orders near the cut-off. In live use those end dates would not be known yet.
- Random folds give R2 0.26 on the same model, against 0.06 on time-ordered folds. The random figure is inflated because orders from the same day land on both sides.
- Features were chosen on these same folds, so their scores are slightly optimistic.

## Modeling: added assumptions

Scores are averages over the three time-ordered folds, using whole-day predictions unless stated.

- **A18. Hyperparameters are fixed, not tuned.** One conservative setting per algorithm, to avoid fitting the validation folds.
- **A19. Tree counts come from early stopping inside the training period.** The last 33 days of each training period decide the count, then the model is refitted on the whole period. The validation fold is never used. Counts vary widely (82, 352 and 43 trees), another sign that the signal is weak.
- **A20. Selection rule.** Among models within 0.01 days of the best MAE, take the lowest RMSE. The rule was set after a first look at the scores, and the same folds are used to choose and to report, so results are slightly optimistic.
- **A21. The submission comes from one model refitted on all training rows** (154 trees), not an average of the fold models, so that it learns from the most recent orders.
- **A22. Predictions are whole days.** `kit_end` is always a date, so durations are rounded and added to `kit_start`. Rounding lowers MAE (0.85 to 0.79 days) and slightly raises RMSE (1.48 to 1.49). If submissions are scored on RMSE alone, unrounded timestamps would do slightly better.

## Modeling: limits to keep in mind

1. **The gain over a weekday median is small.** RMSE improves by 0.058 days (95% interval 0.030 to 0.088). The MAE difference of 0.005 days is not clear (interval from 0.030 better to 0.021 worse). Intervals resample whole start dates.
2. **XGBoost and Ridge are tied.** Both MAE and RMSE intervals include zero.
3. **Long delays are not predicted.** Orders over 14 days are 0.1% of validation rows and are missed by 21 days on average.
4. **Predictions are early on average,** by about 0.24 days.
5. **The ship-date shift adds uncertainty.** Reweighting validation errors to the inference lead-time mix raises MAE from 0.79 to 0.84 and RMSE from 1.50 to 1.63 (pooled over folds). Only 2.5% of validation orders have over 120 days of lead time, against 18% of inference.

## Charts: notes and assumptions

- **A23. Charts add no new modeling.** They use the cleaned data and the same validation predictions as the notebook tables. Error charts use validation orders only, and no chart feeds back into features or model choice. The inference file has no actual end dates, so Figure 5 compares its predictions with actual durations from validation.
- **Different populations.** Figure 2 shows average duration for all 177,727 clean training orders, but error for the 52,650 validation orders.
- **LightGBM in Figure 4** is the version with the lowest MAE (absolute-error loss).
- **Validation contrast in Figure 4** uses the early untuned test model with unrounded predictions. Its R2 (0.06 and 0.26) is not comparable with the selected model's 0.04.
- **Bias in Figure 5** is grouped by actual duration. Some of the pattern is expected for any model, because long orders are by definition those that ran past a typical prediction.
- **Lead times outside 0-180 days** are not drawn in Figure 5 but count in the medians and shares.
