# CloudPulse

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)](https://cloudpulse-eukqmmnybgylwx62zd4fwa.streamlit.app)
[![Terraform](https://img.shields.io/badge/Terraform-%3E%3D1.6-7B42BC?logo=terraform&logoColor=white)](infra/main.tf)

**CloudPulse** is an ML-powered cloud infrastructure observability and predictive analytics dashboard. Cloud CPU utilization often spikes unpredictably, making reactive threshold alerts late and manual capacity reviews error-prone. CloudPulse addresses this by forecasting EC2 CPU utilization **30 minutes ahead** (`H = 6` five-minute steps), comparing machine learning models against persistence baselines with chronological walk-forward validation, flagging **retrospective** forecast-error anomalies, and surfacing **advisory-only** scaling recommendations without modifying AWS resources.

**Live Dashboard:** [https://cloudpulse-eukqmmnybgylwx62zd4fwa.streamlit.app](https://cloudpulse-eukqmmnybgylwx62zd4fwa.streamlit.app)

## Project Demo

**Watch the CloudPulse dashboard walkthrough (2 minutes 51 seconds):**

[![Watch the CloudPulse Demo](docs/dashboard_screenshot.png)](https://youtu.be/Id594s4fEnM)

[Watch the CloudPulse Project Demo on YouTube](https://youtu.be/Id594s4fEnM)

### About This Demo

This video provides a walkthrough of CloudPulse and its main features.

**What the video demonstrates:**

1. **Overview - CPU Forecasting:** Displays CPU usage, predicts CPU utilization for the next 30 minutes and provides simple recommendations based on the predicted workload.

2. **Anomaly Analysis:** Identifies unusual historical CPU behaviour by comparing actual CPU values with predicted values. These are retrospective findings, not live alerts.

3. **Model Intelligence:** Compares different forecasting models, including Linear Regression, Random Forest and HistGradientBoosting, against a Persistence baseline. It displays performance measurements such as MAE, RMSE and R-squared.

4. **AWS Run - Small Demo:** Demonstrates the integration of 32 actual CPU observations collected from an AWS EC2 instance using CloudWatch, EventBridge, Lambda and S3.

**Important:** The AWS collection was a one-time experiment completed on December 16, 2026. All 10 Terraform-managed AWS resources were destroyed on the same day.

In AWS Run mode, the Overview uses the AWS-collected CSV. Anomaly Analysis and Model Intelligence continue to use saved historical NAB test predictions and evaluation results.

CloudPulse provides advisory recommendations only. It does not automatically modify or scale AWS resources.

---

## Table of Contents
- [Key Features & Technology Stack](#key-features--technology-stack)
- [Project Demo](#project-demo)
- [Core ML Architecture](#core-ml-architecture)
- [Model Intelligence View](#model-intelligence-view)
- [AWS Data Collection Architecture](#aws-data-collection-architecture)
  - [AWS Experiment Evidence and Reproducibility](#aws-experiment-evidence-and-reproducibility)
- [Model Evaluation Results](#model-evaluation-results)
- [Datasets & Attribution](#datasets--attribution)
- [Local Setup & Execution](#local-setup--execution)
- [Docker Setup](#docker-setup)
- [Testing & Linting](#testing--linting)
- [Limitations & Future Improvements](#limitations--future-improvements)
- [Documentation Index](#documentation-index)

---

## Key Features & Technology Stack

### Dashboard & Pipeline Features
| Component | Purpose | Key Details |
|---|---|---|
| **Overview** tab | Current & 30-min forecast view | Latest CPU, 30-minute forecast, `HIGH` / `NORMAL` / `LOW` advisory badge, 1–14 day CPU history chart, zone summary |
| **Anomaly Analysis** tab | Retrospective error inspection | Compares actual vs. predicted test values, plots validation-derived anomaly threshold (`mean + 3.0 * std`), highlights retrospective flags |
| **Model Intelligence** tab | Model comparison & benchmarks | Displays walk-forward MAE, final test MAE/RMSE/R², and the 8-dataset benchmark summary |
| **Advisory Engine** (`recommend.py`) | Threshold-based guidance | `HIGH` (`>= 70%`), `LOW` (`< 20%`), `NORMAL` (`20%–69.9%`) from `max(current, forecast)` — advisory only |
| **AWS Collector** (`collector.py`) | One-time CloudWatch → S3 export | Lambda function querying 12h of 5-minute EC2 `CPUUtilization` and writing sorted `aws_run.csv` (skips empty responses) |

### Technology Stack
- **Data & ML:** Python 3.12, Pandas, NumPy, Scikit-learn, Joblib
- **Visualization & App:** Streamlit, Matplotlib
- **Cloud & IaC:** AWS (EC2, CloudWatch, EventBridge, Lambda, S3, IAM), Terraform (`>= 1.6`), Boto3
- **Quality & Packaging:** Pytest, Ruff, Docker, GitHub Actions

---

## Core ML Architecture

```mermaid
flowchart LR
    classDef navy fill:#0f172a,stroke:#3b82f6,color:#f8fafc
    classDef teal fill:#0f766e,stroke:#2dd4bf,color:#f0fdfa
    classDef purple fill:#5b21b6,stroke:#a78bfa,color:#f5f3ff
    classDef amber fill:#b45309,stroke:#f59e0b,color:#fffbeb
    classDef green fill:#15803d,stroke:#4ade80,color:#f0fdf4
    classDef grey fill:#334155,stroke:#94a3b8,color:#f8fafc

    subgraph SRC["1. Data Sources & Selection"]
        NAB["8 NAB EC2 CPU CSVs<br/>data/sample/*.csv"]:::teal
        AWSCSV["Optional AWS Demo CSV<br/>data/sample/aws_run.csv"]:::teal
        SELECT["Source Selector<br/>Use AWS if present & >=20 rows;<br/>else fall back to NAB"]:::teal
    end

    subgraph PROC["2. Data Processing (loader.py & features.py)"]
        LOAD["load_and_clean()<br/>parse timestamps, sort, dedup, 0..100"]:::teal
        GRID["to_grid()<br/>5-min mean, ffill limit=3"]:::teal
        FEAT["make_features()<br/>lag 1,2,3,6,12 + rolling 12<br/>mean, std, max; target H=6"]:::teal
    end

    subgraph ML["3. Machine Learning"]
        subgraph DEV["(a) Development & Model Selection (85%)"]
            SPLIT["split() & dev_part()<br/>70/15/15 chronological<br/>6-row leakage gaps"]:::purple
            WF["walk_forward()<br/>5-fold TimeSeriesSplit on 85%<br/>ML candidates: Linear, RF, HGB<br/>Baselines: Persistence, Seasonal (when applicable)"]:::purple
        end
        subgraph TEST["(b) Final Test Evaluation (15% once)"]
            FINAL["final_eval.py<br/>Fit on train, val threshold,<br/>score untouched 15% test<br/>(ML vs Persistence)"]:::purple
        end
        subgraph INFER["(c) Saved-Model Inference & Artifacts"]
            BUNDLE["Saved Model & Metrics<br/>models/*.joblib + _metrics.json"]:::purple
            PREDS_CSV["Saved Test Predictions<br/>models/*_test_predictions.csv<br/>actual, predicted, abs_error"]:::purple
            PRED["predict_latest()<br/>latest row -> t+30 min"]:::purple
        end
    end

    subgraph INTEL["4. Intelligence"]
        FC["30-Min CPU Forecast<br/>(6 x 5-min steps)"]:::green
        ANOM["Retrospective Anomaly Analysis<br/>|actual - predicted| > val abs-error<br/>threshold (mean + 3*std; retrospective)"]:::amber
        ADV["Advisory Recommendation<br/>recommend(): max(current, forecast)<br/>HIGH >=70, LOW <20, else NORMAL<br/>(never modifies AWS)"]:::amber
        METRICS["Model Metrics<br/>MAE, RMSE, R2"]:::green
    end

    subgraph UI["5. Presentation & Deployment"]
        APP["Streamlit Dashboard<br/>Overview | Anomaly Analysis |<br/>Model Intelligence"]:::navy
        DOCKER["Dockerfile<br/>Container image"]:::grey
        CLOUD["Streamlit Community Cloud<br/>Hosted deployment"]:::grey
    end

    NAB --> SELECT
    AWSCSV -.->|"if >=20 cleaned rows"| SELECT
    SELECT --> LOAD --> GRID --> FEAT
    FEAT --> SPLIT --> WF
    WF -.->|"best ML candidate"| FINAL
    FINAL --> BUNDLE
    FINAL --> PREDS_CSV
    FEAT --> PRED
    BUNDLE --> PRED
    PRED --> FC
    BUNDLE --> METRICS
    BUNDLE -.->|"validation error threshold"| ANOM
    PREDS_CSV -->|"actual, predicted, abs_error"| ANOM
    LOAD -->|"latest current CPU"| ADV
    FC --> ADV
    FC --> APP
    ANOM --> APP
    ADV --> APP
    METRICS --> APP
    APP -.->|"packaged into container"| DOCKER
    APP -.->|"deployed to"| CLOUD

    class SRC,PROC,ML,INTEL,UI navy
```

- **Data Processing:** `load_and_clean()` parses timestamps, sorts chronologically, deduplicates, and filters values to `[0, 100]`. `to_grid()` resamples to 5-minute intervals (`ffill(limit=3)`), and `make_features()` builds lags `(1, 2, 3, 6, 12)`, non-centered 12-step rolling `mean`, `std`, and `max`, plus the 30-minute target (`H = 6`).
- **Forecasting & Selection:** Models are split chronologically **70% train / 15% validation / 15% test** with 6-row boundary gaps. Five-fold `TimeSeriesSplit` walk-forward evaluation on the first 85% (`dev_part`) selects the best ML candidate (`LinearRegression`, `RandomForestRegressor` with `max_depth=8`, or `HistGradientBoostingRegressor`), keeping `Persistence` and conditional `Seasonal` as baselines.
- **Retrospective Anomaly Analysis:** Validation absolute errors define the threshold (`mean + 3.0 * std`). Test predictions exceeding this threshold are flagged **retrospectively** (requiring actual observations, not live alerts).
- **Advisory Recommendations:** `recommend()` evaluates `max(current, forecast)` and outputs `HIGH` (`>= 70%`), `LOW` (`< 20%`), or `NORMAL` guidance without automating any cloud changes.

---

## Model Intelligence View

![CloudPulse Model Intelligence](docs/model_intelligence.png)

---

## AWS Data Collection Architecture

```mermaid
flowchart LR
    classDef navy fill:#0f172a,stroke:#3b82f6,color:#f8fafc
    classDef teal fill:#0f766e,stroke:#2dd4bf,color:#f0fdfa
    classDef purple fill:#5b21b6,stroke:#a78bfa,color:#f5f3ff
    classDef amber fill:#b45309,stroke:#f59e0b,color:#fffbeb
    classDef green fill:#15803d,stroke:#4ade80,color:#f0fdf4
    classDef grey fill:#334155,stroke:#94a3b8,color:#f8fafc

    TF["Terraform (infra/main.tf)<br/>Local state; 10 resources<br/>provision & same-day destroy"]:::grey

    subgraph AWS["AWS Cloud (ap-south-1)"]
        EC2["EC2: cloudpulse-load<br/>t3.micro, AL2023, Standard credits<br/>user_data.sh + shutdown -h +270"]:::amber
        CW["Amazon CloudWatch<br/>AWS/EC2 CPUUtilization<br/>Period 300s, Average"]:::teal
        EB["EventBridge Rule<br/>rate(5 minutes)"]:::amber
        IAM["IAM Role: cloudpulse-collector-role<br/>CW read, S3 PutObject (aws_run.csv),<br/>Log Group write"]:::grey
        LAM["Lambda: cloudpulse-collector<br/>Python 3.12, 128 MB, 30s"]:::purple
        LOGS["CloudWatch Logs<br/>/aws/lambda/cloudpulse-collector<br/>(1-day retention)"]:::teal
        S3["Private S3 Bucket<br/>cloudpulse-* (Public Access Blocked)<br/>aws_run.csv (non-empty only)"]:::teal
    end

    subgraph LOCAL["Local CloudPulse Project"]
        CSV["data/sample/aws_run.csv<br/>32 rows (2026-12-16)"]:::green
        EVAL["scripts/aws_demo_eval.py<br/>14 eval rows; Persistence MAE 12.8420<br/>vs NAB-trained Linear model MAE 12.5838"]:::purple
        DASH["app/streamlit_app.py<br/>AWS run (small demo) source"]:::navy
        NOTE["Run Status (Dec 16, 2026):<br/>10 resources created & destroyed same day.<br/>Public IPv4 observed on EC2; likely default-subnet<br/>auto-assign (see docs/aws_cleanup.md)."]:::grey
    end

    TF -.->|"provision / destroy 10 resources"| AWS
    EC2 -->|"5-min CPU metrics"| CW
    EB -.->|"triggers every 5 min"| LAM
    IAM -.->|"execution permissions"| LAM
    LAM -.->|"GetMetricStatistics request"| CW
    CW -->|"returned CPU datapoints"| LAM
    LAM -->|"execution logs"| LOGS
    LAM -->|"PutObject aws_run.csv"| S3
    S3 -->|"manual download"| CSV
    CSV --> EVAL
    CSV --> DASH

    class AWS,LOCAL navy
```

- **One-Time Experiment (Not Continuous Monitoring):** On **December 16, 2026**, 10 Terraform-managed AWS resources were provisioned in `ap-south-1` (`infra/main.tf`), used to collect **32 CPU observations** into `data/sample/aws_run.csv`, and **destroyed on the same day** (`terraform destroy`). There is no live AWS-to-Streamlit connection.
- **Public IPv4 Discrepancy:** Although `infra/main.tf` specifies `associate_public_ip_address = false`, the Terraform destroy state refresh showed that `aws_instance.load` had an assigned public IPv4 address. The likely cause was that `subnet_id` was omitted, allowing the instance to launch into a default subnet with automatic public IPv4 assignment enabled. See [docs/aws_cleanup.md](docs/aws_cleanup.md) for details.

---


### AWS Experiment Evidence and Reproducibility

The AWS integration was tested through an actual, one-time deployment on December 16, 2026. The implementation, collected data, evaluation script and cleanup records are available in this repository.

**Implementation and data evidence:**

- **Infrastructure:** [`infra/main.tf`](infra/main.tf) ? Terraform configuration for the 10 AWS-managed resources in `ap-south-1`.
- **EC2 workload:** [`infra/user_data.sh`](infra/user_data.sh) ? Defines the controlled CPU workload and automatic shutdown safeguard.
- **Metric collector:** [`src/cloud/collector.py`](src/cloud/collector.py) ? Retrieves EC2 `CPUUtilization` metrics from CloudWatch at five-minute intervals and writes non-empty CSV data to S3.
- **Collected AWS data:** [`data/sample/aws_run.csv`](data/sample/aws_run.csv) ? Contains 32 actual timestamped CPU observations collected from the EC2 experiment.
- **ML integration:** [`scripts/aws_demo_eval.py`](scripts/aws_demo_eval.py) ? Evaluates the downloaded AWS data using an existing NAB-trained Linear Regression model against the Persistence baseline.
- **Evaluation results:** The 32 observations produced 14 evaluation rows after feature and forecast-window preparation. Persistence MAE was `12.8420`, while Linear Regression MAE was `12.5838`. This is a small integration demonstration, not statistically reliable model benchmarking.
- **Cleanup verification:** [`docs/aws_cleanup.md`](docs/aws_cleanup.md) ? Documents the successful destruction of all 10 Terraform-managed resources on the same day and the post-destruction resource checks.

**AWS data flow:**

EC2 generates CPU workload -> CloudWatch records CPUUtilization metrics. Every five minutes, EventBridge triggers Lambda. Lambda requests CPU metrics from CloudWatch -> writes `aws_run.csv` to S3 -> the CSV is downloaded into CloudPulse -> ML evaluation.

**Important:** This was a one-time AWS experiment, not a continuously running monitoring service. The collected CSV is preserved locally, and the dashboard does not require active AWS resources to operate.

## Model Evaluation Results

Full experiment logs are recorded in [docs/results.md](docs/results.md).

### 1. Historical NAB Evaluation (`ec2_cpu_utilization_77c1ca.csv`)
- **Day 8 Walk-Forward (5 folds, first 85% development data):** Persistence `15.205 ± 11.497`, Linear Regression `16.211 ± 7.899`, Random Forest (`max_depth=8`) `17.644 ± 11.338`, HistGradientBoosting `17.685 ± 10.843` MAE.
- **Day 10 Final Test (untouched final 15%, 603 observations):**
  - Linear Regression (selected ML candidate): **MAE `17.4408`**, **RMSE `26.9078`**, **R² `-0.0206`**
  - Persistence Baseline: **MAE `17.7913`**, **RMSE `36.7586`**, **R² `-0.9047`**
  - Retrospective Anomaly Threshold: **`39.7501`** (`58 / 603` test observations flagged, ~9.6%)
- **Day 11 NAB Labelled-Window Comparison:** The single NAB-labelled anomaly window in `ec2_cpu_utilization_77c1ca.csv` fell outside the final test period (`2014-04-14 12:10:00` to `2014-04-16 14:20:00`), leaving 0 overlapping labelled windows in the test split.

### 2. Multi-Series Final Test Summary (8 NAB Datasets, 603 Test Rows Each)

| Dataset | Selected ML Model | Persistence MAE | Selected Model MAE | Persistence RMSE | Selected Model RMSE | Flagged / Total |
|---|---|---:|---:|---:|---:|---:|
| `ec2_cpu_utilization_24ae8d.csv` | `linear` | 0.0489 | 0.0316 | 0.1824 | 0.1286 | 4 / 603 |
| `ec2_cpu_utilization_53ea38.csv` | `forest` | 0.0537 | 0.0418 | 0.0848 | 0.0644 | 3 / 603 |
| `ec2_cpu_utilization_5f5533.csv` | `linear` | 1.1348 | 1.0362 | 1.4521 | 1.2550 | 0 / 603 |
| `ec2_cpu_utilization_77c1ca.csv` | `linear` | 17.7913 | 17.4408 | 36.7586 | 26.9078 | 58 / 603 |
| `ec2_cpu_utilization_825cc2.csv` | `linear` | 2.2157 | 1.9844 | 3.0039 | 2.6853 | 17 / 603 |
| `ec2_cpu_utilization_ac20cd.csv` | `linear` | 1.6999 | 3.3684 | 6.9763 | 7.7992 | 30 / 603 |
| `ec2_cpu_utilization_c6585a.csv` | `hgb` | 0.0306 | 0.0337 | 0.1202 | 0.0890 | 2 / 603 |
| `ec2_cpu_utilization_fe7f93.csv` | `linear` | 6.5588 | 5.2360 | 17.5907 | 12.8441 | 22 / 603 |

- Selected ML models achieved lower final test MAE than Persistence on **6 of 8** NAB datasets; Persistence remained better on `ec2_cpu_utilization_ac20cd.csv` and `ec2_cpu_utilization_c6585a.csv`.

### 3. AWS Collection Demonstration (`data/sample/aws_run.csv`, 32 Observations)
- Evaluated separately from the NAB benchmark via `python -m scripts.aws_demo_eval` using the pre-trained `ec2_cpu_utilization_77c1ca` Linear Regression model (not retrained): across **14 windowed rows** (`2026-12-16 12:10:00` to `13:15:00`), Persistence MAE was `12.8420` and Linear Regression MAE was `12.5838`. This small sample demonstrates end-to-end integration only and is not statistically reliable for model benchmarking.

---

## Datasets & Attribution

- **Historical Benchmark Data:** 8 AWS EC2 CPU utilization CSVs (`timestamp,value`, 4,032 rows each at 5-minute intervals) from the **Numenta Anomaly Benchmark (NAB)**.
- **License & Attribution:** Redistributed under the terms in [data/sample/NAB_LICENSE.txt](data/sample/NAB_LICENSE.txt) (Copyright 2014–2024 Numenta Inc., MIT License).
- **AWS Demo Data:** `data/sample/aws_run.csv` (32 rows, `2026-12-16 11:11:00` to `13:46:00`), collected during the one-time AWS run.

---

## Local Setup & Execution

```powershell
# 1. Clone the repository
git clone https://github.com/DivyanshuBisht25/CloudPulse.git
cd CloudPulse

# 2. Create and activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install runtime (and optional dev) dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 4. Launch the Streamlit dashboard
streamlit run app/streamlit_app.py
```

---

## Docker Setup

```powershell
# Build the container image
docker build -t cloudpulse .

# Run the Streamlit app on port 8501
docker run --rm -p 8501:8501 cloudpulse
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Testing & Linting

```powershell
# Run the full test suite (no AWS credentials required; collector tests use fakes)
pytest -q

# Run Ruff lint checks
ruff check src app tests scripts
```

- Test suite: **50 passed** (`pytest -q`).
- Lint check: `ruff check src app tests scripts` passes with 0 errors.

---

## Limitations & Future Improvements

- **Negative R² on volatile series:** Several NAB EC2 CPU series exhibit sudden spikes; while Linear Regression improves MAE and RMSE over Persistence on `ec2_cpu_utilization_77c1ca.csv`, R² remains negative (`-0.0206`).
- **Retrospective anomaly detection:** Error-based flags require actual future CPU observations to compute `|actual - predicted|` and are not real-time alerts.
- **Small AWS sample:** `aws_run.csv` contains 32 observations (14 evaluation rows after feature windowing) and cannot support retraining or statistically valid benchmarking.
- **CPU-only advisory scope:** Recommendations consider CPU utilization only; production sizing also depends on memory, disk, network, and application latency.
- **Future work:** Specify an explicit private `subnet_id` in Terraform to prevent default-subnet public IPv4 assignment, collect a longer multi-day AWS trace, and incorporate memory/network telemetry.

---

## Documentation Index

- [docs/architecture.md](docs/architecture.md) — Core ML and AWS data collection Mermaid diagrams
- [docs/results.md](docs/results.md) — Full Day 4–22 experimental evaluation records
- [docs/aws_cleanup.md](docs/aws_cleanup.md) — December 16, 2026 AWS deployment, cleanup verification, billing snapshot, and public IPv4 discrepancy record
