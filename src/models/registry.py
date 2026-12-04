import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression

CANDIDATES = ["linear", "forest", "hgb"]


def make_model(name):
    if name == "linear":
        return LinearRegression()

    if name == "forest":
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )

    if name == "hgb":
        return HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        )

    raise ValueError(f"unknown model: {name}")


def feature_cols(d):
    return [c for c in d.columns if c != "target"]


def seasonal_pred(d, idx):
    """Forecast for t+30min using the CPU value at that same clock time yesterday."""
    back = pd.Timedelta(days=1) - pd.Timedelta(minutes=30)
    return d["value"].reindex(idx - back).set_axis(idx)


def seasonal_applicable(train):
    """True only if training data repeats daily (correlation >= 0.3)."""
    s = train["value"]
    past = s.reindex(s.index - pd.Timedelta(days=1)).set_axis(s.index)
    ok = past.notna()

    if ok.sum() < 288:
        return False

    return bool(s[ok].corr(past[ok]) >= 0.3)
