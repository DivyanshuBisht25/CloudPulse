import json

import joblib

from src.data.loader import load_and_clean
from src.features.features import make_features
from src.models.evaluate import score

AWS_PATH = "data/sample/aws_run.csv"
MODEL_PATH = "models/ec2_cpu_utilization_77c1ca.joblib"


def main():
    df = load_and_clean(AWS_PATH)
    d = make_features(df)

    if d.empty:
        raise SystemExit(
            f"Insufficient rows in {AWS_PATH} ({len(df)} cleaned) for lag/target window."
        )

    bundle = joblib.load(MODEL_PATH)
    pred = bundle["model"].predict(d[bundle["features"]])

    results = {
        "dataset": AWS_PATH,
        "model_bundle": MODEL_PATH,
        "cleaned_rows": len(df),
        "eval_rows": len(d),
        "eval_start": str(d.index[0]),
        "eval_end": str(d.index[-1]),
        "persistence": score(d["target"], d["value"]),
        "linear": score(d["target"], pred),
    }

    print(json.dumps(results, indent=2))
    print(
        "Note: 32 raw observations (14 evaluation rows) is a small demo sample "
        "and is not statistically reliable for model selection or retraining."
    )


if __name__ == "__main__":
    main()
