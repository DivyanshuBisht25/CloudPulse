import math

import joblib
import pandas as pd

from src.features.features import make_features


def predict_latest(df, model_path):
    """Return (time the forecast is for, forecast value) from the newest row."""

    bundle = joblib.load(model_path)

    d = make_features(df, with_target=False)

    if d.empty:
        raise ValueError("need at least 13 five-minute points to forecast")

    row = d.tail(1)

    value = float(
        bundle["model"].predict(row[bundle["features"]])[0]
    )

    if not math.isfinite(value):
        raise ValueError("model returned a non-finite value")

    return row.index[0] + pd.Timedelta(minutes=30), value
