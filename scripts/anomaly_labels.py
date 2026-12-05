import json
import sys

import pandas as pd


if len(sys.argv) != 2:
    raise SystemExit(
        "Usage: python -m scripts.anomaly_labels <dataset_name_without_csv>"
    )

name = sys.argv[1]

tp = pd.read_csv(
    f"models/{name}_test_predictions.csv",
    parse_dates=["target_time"],
)

with open("../NAB/labels/combined_windows.json", encoding="utf-8") as f:
    labels = json.load(f)

wins = labels.get(f"realAWSCloudwatch/{name}.csv", [])

t0, t1 = tp["target_time"].min(), tp["target_time"].max()

flagged = tp.loc[
    tp["retrospective_anomaly"],
    "target_time",
]

inside = hit = 0

for a, b in wins:
    a, b = pd.Timestamp(a), pd.Timestamp(b)

    if b < t0 or a > t1:
        continue

    inside += 1

    hit += bool(
        ((flagged >= a) & (flagged <= b)).any()
    )

print(
    f"flagged {len(flagged)} of {len(tp)} test points (retrospective)"
)

print(
    f"labelled windows in the test period: {inside}; "
    f"hit by a flag: {hit}"
)
