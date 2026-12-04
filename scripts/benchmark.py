import glob
import os

import pandas as pd

from src.data.loader import load_and_clean
from src.features.features import dev_part, make_features, split
from src.models.evaluate import walk_forward
from src.models.registry import seasonal_applicable

rows = []

for f in sorted(glob.glob("data/sample/*.csv")):
    name = os.path.basename(f)

    if name.startswith("aws_"):
        continue

    d = make_features(load_and_clean(f))

    if len(d) < 2000:
        print("skip (too short):", name)
        continue

    train, _, _ = split(d)

    use_seasonal = seasonal_applicable(train)

    errs = walk_forward(
        dev_part(d),
        use_seasonal=use_seasonal,
    )

    row = {
        "file": name,
        "seasonal_used": use_seasonal,
    }

    for model, vals in errs.items():
        row[model] = round(pd.Series(vals).mean(), 3)

    rows.append(row)

res = pd.DataFrame(rows)

cols = [
    c for c in [
        "persistence",
        "seasonal",
        "linear",
        "forest",
        "hgb",
    ]
    if c in res.columns
]

res["best"] = res[cols].idxmin(axis=1)

res["beats_persistence"] = res["best"] != "persistence"

print(res.to_string(index=False))

print(
    "\nSeries where a model beats persistence:",
    int(res["beats_persistence"].sum()),
    "of",
    len(res),
)

res.to_csv("models/benchmark_walkforward.csv", index=False)
