import pandas as pd

from src.data.loader import load_and_clean
from src.features.features import dev_part, make_features, split

F = "data/sample/ec2_cpu_utilization_77c1ca.csv"


def test_future_does_not_change_past():
    df = load_and_clean(F)
    a = make_features(df, with_target=False)
    df2 = df.copy()
    df2.loc[df2.index[-50:], "value"] = 99.0
    b = make_features(df2, with_target=False)
    cut = df["timestamp"].iloc[-50]
    p = a.index[a.index < cut]
    pd.testing.assert_frame_equal(a.loc[p], b.loc[p])


def test_split_order_and_untouched_test():
    d = make_features(load_and_clean(F))
    train, val, test = split(d)
    assert train.index.max() < val.index.min() < test.index.min()
    dev = dev_part(d)
    assert dev.index.max() < test.index.min()
    assert len(dev) + 6 + len(test) == len(d)
