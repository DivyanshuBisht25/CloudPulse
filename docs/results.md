
# CloudPulse Evaluation Results

- **Main dataset:** `ec2_cpu_utilization_77c1ca.csv`
- **Forecast horizon:** 30 minutes (`H = 6` steps × 5 minutes)
- **Persistence MAE:** 15.831628042843233 CPU percentage points

> **Evaluation Note:** The baseline is evaluated only on the development portion (first 85% of the series). The final 15% test portion must remain untouched until Day 10.

## Day 6 – Linear Regression Validation

**Dataset:** ec2_cpu_utilization_77c1ca.csv

**Forecast horizon:** 30 minutes (H = 6 steps × 5 minutes).

**Evaluation:** Day 6 validation partition only. Persistence and Linear Regression were evaluated on identical validation rows.

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Persistence | 5.1875134228187925 | 18.66048801324921 | -0.8608654028573504 |
| Linear Regression | 9.526567828048336 | 13.85933273097951 | -0.026487368602845507 |

**Observations:**
- Persistence achieved lower MAE.
- Linear Regression achieved lower RMSE and a better R2.
- Both models have negative R2 on this validation partition.
- No claim is made that Linear Regression beats Persistence overall.
- These are validation results, not final test results.

**Final test partition:** Untouched. Reserved for Day 10 final evaluation.

## Day 7 — Random Forest Evaluation

**Dataset:** ec2_cpu_utilization_77c1ca.csv

**Forecast horizon:** 30 minutes (H = 6 steps × 5 minutes).

**Evaluation:** Day 7 validation partition only (`n_estimators=100`, `min_samples_leaf=5`, `random_state=42`).

| Max Depth | Training MAE | Validation MAE |
|---:|---:|---:|
| 4 | 17.031 | 8.771 |
| 8 | 14.139 | 8.593 |
| 12 | 12.453 | 8.771 |

**Observations:**
1. Random Forest with `max_depth=8` achieved the lowest validation MAE of 8.593.
2. Depth 4 and depth 12 both achieved validation MAE of 8.771.
3. Increasing depth reduced training MAE, but did not improve validation MAE beyond depth 8.
4. Training MAE was higher than validation MAE for all three configurations; the validation period may be easier to predict, and no definite overfitting is claimed from these results alone.
5. Comparison against Day 6 validation MAE:
   - Persistence: 5.188
   - Linear Regression: 9.527
   - Random Forest (`max_depth=8`): 8.593
   Persistence remains the best model by validation MAE.
6. Depth 8 is recorded as the best Random Forest configuration for now.

**Final test partition:** Untouched. Reserved for Day 10 final evaluation.

## Day 8 — Five-Model Walk-Forward Evaluation

**Dataset:** ec2_cpu_utilization_77c1ca.csv

**Forecast horizon:** 30 minutes (H = 6 steps × 5 minutes).

**Evaluation:** Five-fold chronological walk-forward evaluation (`TimeSeriesSplit(n_splits=5, gap=H)`) on the first 85% development data only (`dev_part`).

| Model | Mean MAE | Standard Deviation |
|---|---:|---:|
| Persistence | 15.205 | 11.497 |
| Linear Regression | 16.211 | 7.899 |
| Random Forest (depth 8) | 17.644 | 11.338 |
| HistGradientBoosting | 17.685 | 10.843 |
| Seasonal | Not evaluated | Not applicable |

**Observations:**
1. Walk-forward evaluation used five chronological folds on the first 85% development data only.
2. The final 15% test portion remained untouched.
3. Seasonal baseline was disabled because the dataset did not satisfy the seasonal applicability condition.
4. Persistence achieved the lowest mean MAE of 15.205 and was the best-performing model.
5. Linear Regression had the lowest standard deviation of 7.899, indicating the most consistent fold performance.
6. Random Forest and HistGradientBoosting did not outperform Persistence.
7. Results are based on five-fold walk-forward evaluation and should not be directly compared with the single holdout validation MAE values recorded on Days 6 and 7.

**Final test partition:** Untouched. Reserved for Day 10 final evaluation.

## Day 9 — Multi-Series Benchmark

**Forecast horizon:** 30 minutes (H = 6 steps × 5 minutes).

**Evaluation:** Mean MAE values across five chronological walk-forward folds (`TimeSeriesSplit(n_splits=5, gap=H)`) on the first 85% development data only (`dev_part`). Displayed values are rounded to three decimals.

| Dataset | Seasonal Used | Persistence | Linear | Forest | HGB | Seasonal | Best Model | Beats Persistence |
|---|---|---:|---:|---:|---:|---:|---|---|
| ec2_cpu_utilization_24ae8d.csv | False | 0.039 | 0.027 | 0.032 | 0.034 | N/A | linear | True |
| ec2_cpu_utilization_53ea38.csv | True | 0.058 | 0.050 | 0.047 | 0.048 | 0.063 | forest | True |
| ec2_cpu_utilization_5f5533.csv | False | 3.757 | 2.099 | 2.998 | 3.093 | N/A | linear | True |
| ec2_cpu_utilization_77c1ca.csv | False | 15.205 | 16.211 | 17.644 | 17.685 | N/A | persistence | False |
| ec2_cpu_utilization_825cc2.csv | False | 2.774 | 2.970 | 4.322 | 4.723 | N/A | persistence | False |
| ec2_cpu_utilization_ac20cd.csv | False | 2.206 | 1.746 | 3.079 | 3.172 | N/A | linear | True |
| ec2_cpu_utilization_c6585a.csv | False | 0.036 | 0.032 | 0.032 | 0.032 | N/A | linear | True |
| ec2_cpu_utilization_fe7f93.csv | False | 5.918 | 5.373 | 6.038 | 6.145 | N/A | linear | True |

**Observations:**
1. All 8 NAB CPU datasets were successfully benchmarked.
2. Each dataset used five chronological walk-forward folds.
3. Every evaluation used only the first 85% development data. The final 15% test portion remained untouched.
4. Seasonal baseline was applicable only to `ec2_cpu_utilization_53ea38.csv`.
5. An ML model outperformed Persistence on 6 of 8 datasets (75%).
6. Persistence remained the best model on the main series `ec2_cpu_utilization_77c1ca.csv` and on `ec2_cpu_utilization_825cc2.csv`.
7. Linear Regression was the best model on five datasets.
8. Random Forest was the best model on one dataset.
9. Do not assume a single model performs best across all CPU time series.
10. MAE values should be compared within each dataset, not directly across datasets, because their scales differ.

**Final test partition:** Untouched. Reserved for Day 10 final evaluation.

## Day 10 — Final Test Evaluation and Retrospective Anomalies

**Dataset:** `ec2_cpu_utilization_77c1ca.csv`

**Model selected:** Linear Regression

**Selection method:** Five-fold walk-forward evaluation on the first 85% development data. Linear Regression was selected as the best candidate among the three ML models: Linear Regression, Random Forest, and HistGradientBoosting.

**Model Selection Note:** Persistence had the lowest overall mean MAE in the Day 8 walk-forward comparison, while the Day 10 evaluation selected Linear Regression as the best ML candidate (`CANDIDATES`). Persistence was retained as a comparison baseline.

### Final Test Metrics

| Metric | Persistence | Linear Regression |
|---|---:|---:|
| MAE | 17.791349917081263 | 17.440838093710752 |
| RMSE | 36.758555181050596 | 26.907762168198797 |
| R2 | -0.904743545766181 | -0.0206452195524216 |

### Anomaly Detection Results

- **Anomaly threshold:** 39.75
- **Flagged observations:** 58
- **Total test observations:** 603
- **Percentage flagged:** approximately 9.6%

### Observations
1. The final 15% test portion was evaluated only once.
2. Model selection used walk-forward results from the first 85% development data.
3. The selected model was fitted on training data only.
4. The anomaly threshold was calculated using validation errors only.
5. Linear Regression outperformed Persistence on final test MAE and RMSE.
6. Linear Regression MAE improvement over Persistence was approximately 2.0%.
7. Linear Regression RMSE improvement over Persistence was approximately 26.8%.
8. Both R2 values were negative: Linear Regression was better than Persistence (`-0.0206` vs `-0.9047`) but still had negative R2.
9. 58 of 603 test observations exceeded the anomaly threshold.
10. These flags are retrospective because they require actual observations to calculate forecasting errors; they are not live alerts.

## Day 10 — Final Evaluation Across Eight NAB Datasets

**Forecast horizon:** 30 minutes (H = 6 steps × 5 minutes).

**Evaluation:** Single final evaluation on each dataset's untouched final 15% test partition (`603` test observations per dataset). Values in the table are rounded to four decimals from the saved `models/<series>_metrics.json` and `models/<series>_test_predictions.csv` artifacts.

| Dataset | Selected ML Model | Persistence MAE | Selected Model MAE | Persistence RMSE | Selected Model RMSE | Persistence R2 | Selected Model R2 | Anomaly Threshold | Flagged / Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ec2_cpu_utilization_24ae8d.csv | linear | 0.0489 | 0.0316 | 0.1824 | 0.1286 | -1.0087 | 0.0016 | 0.2746 | 4 / 603 |
| ec2_cpu_utilization_53ea38.csv | forest | 0.0537 | 0.0418 | 0.0848 | 0.0644 | 0.2182 | 0.5495 | 0.1746 | 3 / 603 |
| ec2_cpu_utilization_5f5533.csv | linear | 1.1348 | 1.0362 | 1.4521 | 1.2550 | -1.2563 | -0.6853 | 7.1979 | 0 / 603 |
| ec2_cpu_utilization_77c1ca.csv | linear | 17.7913 | 17.4408 | 36.7586 | 26.9078 | -0.9047 | -0.0206 | 39.7501 | 58 / 603 |
| ec2_cpu_utilization_825cc2.csv | linear | 2.2157 | 1.9844 | 3.0039 | 2.6853 | -0.0852 | 0.1328 | 6.7516 | 17 / 603 |
| ec2_cpu_utilization_ac20cd.csv | linear | 1.6999 | 3.3684 | 6.9763 | 7.7992 | 0.9371 | 0.9214 | 5.2463 | 30 / 603 |
| ec2_cpu_utilization_c6585a.csv | hgb | 0.0306 | 0.0337 | 0.1202 | 0.0890 | -0.9479 | -0.0681 | 0.2670 | 2 / 603 |
| ec2_cpu_utilization_fe7f93.csv | linear | 6.5588 | 5.2360 | 17.5907 | 12.8441 | -0.9580 | -0.0439 | 40.8261 | 22 / 603 |

### Observations
1. All eight datasets received their final evaluation, with all 24 output files (`.joblib`, `_metrics.json`, and `_test_predictions.csv`) verified in `models/`.
2. Each final 15% test portion (`603` observations) was evaluated once.
3. Model selection used five-fold walk-forward results from the first 85% development data only (`linear` selected on 6 series, `forest` on 1, `hgb` on 1).
4. Selected models were fitted on their respective training portions only.
5. Anomaly thresholds were calculated using validation errors only (`mean + 3.0 * std`).
6. Persistence was retained as the baseline comparison on every dataset.
7. Anomaly flags are retrospective and require actual observations to compute forecasting errors; they are not live alerts.
8. Honest performance comparison:
   - The selected ML model outperformed Persistence on final test MAE on 6 of 8 datasets (`24ae8d`, `53ea38`, `5f5533`, `77c1ca`, `825cc2`, and `fe7f93`).
   - Persistence achieved lower final test MAE on `ec2_cpu_utilization_ac20cd.csv` (`1.6999` vs `3.3684`, and also lower RMSE `6.9763` vs `7.7992` and higher R2 `0.9371` vs `0.9214`) and on `ec2_cpu_utilization_c6585a.csv` (`0.0306` vs `0.0337`, though `hgb` had lower RMSE `0.0890` vs `0.1202`).

## Day 11 — Retrospective Anomaly Comparison with NAB Labels

**Dataset:** `ec2_cpu_utilization_77c1ca.csv`

### Findings
- **Retrospective anomaly threshold:** 39.75 (approximately; exact saved threshold is 39.7501).
- **Flagged test observations:** 58.
- **Total test observations:** 603.
- **Percentage flagged:** approximately 9.6%.
- **NAB label key:** `realAWSCloudwatch/ec2_cpu_utilization_77c1ca.csv` (exists).
- **Total labelled anomaly windows in the full dataset:** 1.
- **Test period:** `2014-04-14 12:10:00` to `2014-04-16 14:20:00`.
- **Labelled windows overlapping the test period:** 0.
- **Labelled windows hit by retrospective flags:** 0.

### Interpretation
- The single NAB-labelled anomaly window was outside the final test period. Therefore, no labelled anomaly windows were available for comparison in the test period.
- Anomaly recall or accuracy is **not** claimed to be zero; these metrics cannot be evaluated when there are zero labelled windows in the test period.
- The 58 flagged observations are retrospective flags based on actual forecasting errors, not live alerts.

## Day 12 — Prediction and Advisory Recommendations

### Implementation Details
1. Implemented `predict_latest()` in `src/models/predict.py`.
2. The function loads the existing saved model from a Joblib bundle.
3. It uses the existing `make_features()` function without generating a forecasting target.
4. It makes a 30-minute-ahead CPU prediction using the newest valid feature row.
5. It checks that the prediction is finite.
6. It raises a `ValueError` when insufficient feature data is available.
7. Implemented `recommend()` in `src/models/recommend.py`.
8. **HIGH** recommendation: current or forecast CPU usage is at least 70%.
9. **LOW** recommendation: both current and forecast CPU usage are below 20%.
10. **NORMAL** recommendation: all other cases.
11. Recommendations are advisory only. The system does not automatically resize AWS resources.

### Verification Results
- `pytest -q`: 8 passed.
- `ruff check src tests scripts app`: All checks passed.
- Existing model files and final test predictions were not modified.
- No AWS resources were created or modified.

## Day 22 — AWS Data Integration and Demo Evaluation

**Dataset:** `data/sample/aws_run.csv` (collected December 16, 2026 from `cloudpulse-load` EC2 instance in `ap-south-1`; AWS infrastructure destroyed after collection).

**Data validation:**
- **Raw / cleaned rows:** 32 observations (0 nulls, 0 duplicate timestamps, strictly monotonic increasing).
- **Columns:** `timestamp, value`.
- **Timestamp span:** `2026-12-16 11:11:00` to `2026-12-16 13:46:00` (5-minute intervals, 2h 35m).
- **CPU value range:** `0.2267%` to `44.1559%` (all within `[0, 100]`).

**Evaluation (`python -m scripts.aws_demo_eval`):**
- **Pre-trained model bundle:** `models/ec2_cpu_utilization_77c1ca.joblib` (`linear`, trained on NAB `ec2_cpu_utilization_77c1ca.csv`; not retrained on AWS data).
- **Evaluation rows after lag/target windowing (`lag_12` + `H = 6`):** 14 rows (`2026-12-16 12:10:00` to `2026-12-16 13:15:00`).

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Persistence | 12.8420 | 16.9046 | -0.5075 |
| Linear Regression (pre-trained NAB) | 12.5838 | 13.8095 | -0.0060 |

**Limitations:**
- 32 raw observations (14 evaluation rows after 12-step lag and 6-step horizon shifts) is too small for train/validation/test splitting or statistically reliable model performance claims.
- Results serve only as an end-to-end demonstration of the pre-trained NAB model on real AWS-collected EC2 CPU data.
