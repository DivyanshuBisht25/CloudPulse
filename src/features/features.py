import pandas as pd

H = 6   # 6 steps x 5 minutes = 30 minutes ahead


def to_grid(df):
    """Put the series on a clean 5-minute grid. Uses past values only."""
    s = df.set_index("timestamp")["value"].sort_index()
    s = s[~s.index.duplicated()].resample("5min").mean()
    return s.ffill(limit=3)


def make_features(df, with_target=True):
    s = to_grid(df)
    d = s.to_frame("value")
    for k in (1, 2, 3, 6, 12):
        d[f"lag_{k}"] = s.shift(k)
    d["mean_12"] = s.rolling(12).mean()
    d["std_12"] = s.rolling(12).std()
    d["max_12"] = s.rolling(12).max()
    if with_target:
        d["target"] = s.shift(-H)
    return d.dropna()


def split(d):
    """70 / 15 / 15 in time order, with H-row gaps so targets never cross a border."""
    a = int(len(d) * 0.70)
    b = int(len(d) * 0.85)
    return d.iloc[: a - H], d.iloc[a : b - H], d.iloc[b:]


def dev_part(d):
    """The first 85 percent (minus the gap). The final 15 percent stays untouched."""
    b = int(len(d) * 0.85)
    return d.iloc[: b - H]
