import pandas as pd


def load_and_clean(path):
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("empty file")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    df = df.drop_duplicates("timestamp")
    df = df[df["value"].between(0, 100)]
    return df.reset_index(drop=True)
