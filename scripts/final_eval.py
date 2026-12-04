import json
import sys

import joblib
import pandas as pd

from src.data.loader import load_and_clean
from src.features.features import dev_part, make_features, split
from src.models.anomaly import flag, threshold
from src.models.evaluate import score, walk_forward
from src.models.registry import CANDIDATES, feature_cols, make_model


if len(sys.argv) != 2:
    raise SystemExit(
        "Usage: python -m scripts.final_eval <dataset_name_without_csv>"
    )

name = sys.argv[1]

d = make_features(
    load_and_clean(f"data/sample/{name}.csv")
)

train, val, test = split(d)
X = feature_cols(train)

# 1. Choose the model using development data only (first 85%).
wf = walk_forward(dev_part(d))
wf_mean = {n: sum(v) / len(v) for n, v in wf.items()}

# Select the best ML candidate, as specified in the roadmap.
best = min(CANDIDATES, key=wf_mean.get)

# 2. Fit using training data only.
# Calculate anomaly threshold using validation errors only.
m = make_model(best).fit(train[X], train["target"])

val_err = (
    val["target"] - m.predict(val[X])
).abs()

thr = threshold(val_err)

# 3. Evaluate the untouched final 15% exactly once.
pred = m.predict(test[X])

test_err = (
    test["target"] - pred
).abs()

flags = flag(test_err, thr)

out = {
    "series": name,
    "chosen": best,
    "walk_forward_mean_MAE": wf_mean,
    "val_MAE": float(val_err.mean()),
    "anomaly_threshold": thr,
    "test": {
        "persistence": score(test["target"], test["value"]),
        best: score(test["target"], pred),
    },
}

with open(f"models/{name}_metrics.json", "w") as f:
    json.dump(out, f, indent=2)

joblib.dump(
    {"model": m, "features": X},
    f"models/{name}.joblib",
    compress=3,
)

pd.DataFrame({
    "target_time": test.index + pd.Timedelta(minutes=30),
    "actual": test["target"].values,
    "predicted": pred,
    "persistence": test["value"].values,
    "abs_error": test_err.values,
    "retrospective_anomaly": flags.values,
}).to_csv(
    f"models/{name}_test_predictions.csv",
    index=False,
)

print(
    "chosen:", best,
    "| anomaly limit:", round(thr, 2),
    "| flagged:", int(flags.sum()), "of", len(flags)
)

print(json.dumps(out["test"], indent=2))
