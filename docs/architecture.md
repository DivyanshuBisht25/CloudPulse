# CloudPulse Architecture

This document presents the two verified architectures of **CloudPulse**: (A) the AWS-independent core ML forecasting and dashboard system, and (B) the one-time AWS data collection experiment used to gather real EC2 CPU metrics.

---

## Diagram A — CloudPulse - Core ML Architecture

*An AWS-independent forecasting application using historical CPU data and pre-trained models.*

CloudPulse selects between one of the 8 historical NAB EC2 CPU datasets and the optional `data/sample/aws_run.csv` file (used only when present with at least 20 cleaned rows; otherwise falling back to the selected NAB dataset), cleans and resamples observations onto a 5-minute time grid, engineers lag and rolling features, and separates offline walk-forward ML candidate selection and one-time final test evaluation from saved-model inference for 30-minute forecasts, retrospective anomaly analysis, and advisory-only recommendations inside the 3-tab Streamlit dashboard.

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

**How to read Diagram A:**
- **Solid arrows (`-->`)** show runtime data, feature, and metric flow; **dashed arrows (`-.->`)** show conditional AWS selection, offline ML candidate selection, container packaging, and hosting.
- **Development/selection (a)** and **one-time final test evaluation (b)** are strictly separated from **saved-model inference (c)**.
- **Anomaly detection is retrospective** (computed from `|actual - predicted|` forecast errors after actual values exist, not live alerts), and **recommendations are advisory only** (`max(current, forecast)`, never modifying cloud resources).

---

## Diagram B — CloudPulse - AWS Data Collection Architecture (one-time experiment)

*Terraform-managed, short-lived EC2 telemetry collection pipeline executed on December 16, 2026 and destroyed the same day.*

As defined in `infra/main.tf`, `infra/user_data.sh`, and `src/cloud/collector.py`, Terraform provisioned 10 AWS resources in `ap-south-1`: a `t3.micro` EC2 instance running controlled burst-and-rest CPU load with a 270-minute backup shutdown timer, an EventBridge 5-minute rule triggering a Python 3.12 Lambda collector under a least-privilege IAM execution role, CloudWatch Logs with 1-day retention, and a private S3 bucket receiving `aws_run.csv` (skipping empty responses). The collected CSV (32 observations) was downloaded locally for Day 22 evaluation (`scripts/aws_demo_eval.py`, 14 windowed rows) and optional dashboard demo display, and all 10 Terraform-managed resources were destroyed on the same day.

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

**How to read Diagram B:**
- **Dashed arrows (`-.->`)** indicate infrastructure lifecycle (`Terraform`), scheduled invocation (`EventBridge`), IAM permissions, and API requests (`GetMetricStatistics`); **solid arrows (`-->`)** show returned metrics, logs, and CSV data flow.
- This is **not** a continuous monitoring service, has **no live AWS-to-Streamlit connection**, and performs **no auto-scaling**.
- Public IPv4 discrepancy and full same-day cleanup/billing records are documented in [docs/aws_cleanup.md](docs/aws_cleanup.md).
