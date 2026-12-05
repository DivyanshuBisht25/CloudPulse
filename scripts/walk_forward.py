import sys

import pandas as pd

from src.data.loader import load_and_clean
from src.features.features import (
    dev_part,
    make_features,
    split,
)
from src.models.evaluate import walk_forward
from src.models.registry import seasonal_applicable

if len(sys.argv) != 2:
    raise SystemExit(
        "Usage: python -m scripts.walk_forward <dataset_name_without_csv>"
    )

d = make_features(
    load_and_clean(f"data/sample/{sys.argv[1]}.csv")
)

use_seasonal = seasonal_applicable(split(d)[0])

print("seasonal used:", use_seasonal)

for name, vals in walk_forward(
    dev_part(d),
    use_seasonal=use_seasonal,
).items():
    s = pd.Series(vals)
    print(
        f"{name:12s} mean MAE {s.mean():.3f} +/- {s.std():.3f}"
    )
