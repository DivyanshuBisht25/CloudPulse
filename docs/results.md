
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
