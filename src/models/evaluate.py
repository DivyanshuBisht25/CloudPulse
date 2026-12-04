import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import TimeSeriesSplit

from src.features.features import H
from src.models.registry import (
    CANDIDATES,
    feature_cols,
    make_model,
    seasonal_pred,
)


def score(y, p):
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
    }


def walk_forward(dev, use_seasonal=False, n_splits=5):
    """Five-fold walk-forward evaluation on development data only."""

    X = feature_cols(dev)

    names = (
        ["persistence"]
        + (["seasonal"] if use_seasonal else [])
        + CANDIDATES
    )

    errs = {n: [] for n in names}

    for tr_i, te_i in TimeSeriesSplit(
        n_splits=n_splits,
        gap=H,
    ).split(dev):

        a, b = dev.iloc[tr_i], dev.iloc[te_i]
        y = b["target"]

        errs["persistence"].append(
            mean_absolute_error(y, b["value"])
        )

        if use_seasonal:
            p = seasonal_pred(dev, b.index)
            ok = p.notna()

            errs["seasonal"].append(
                mean_absolute_error(y[ok], p[ok])
                if ok.sum()
                else float("nan")
            )

        for n in CANDIDATES:
            m = make_model(n).fit(a[X], a["target"])
            errs[n].append(
                mean_absolute_error(y, m.predict(b[X]))
            )

    return errs
