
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
