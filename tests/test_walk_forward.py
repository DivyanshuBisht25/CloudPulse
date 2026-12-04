import pandas as pd

from src.data.loader import load_and_clean
from src.features.features import (
    dev_part,
    make_features,
    split,
)
from src.models.evaluate import walk_forward
from src.models.registry import seasonal_pred


F = "data/sample/ec2_cpu_utilization_77c1ca.csv"


def test_walk_forward_uses_5_folds_and_never_the_test_part():
    d = make_features(load_and_clean(F))
    dev = dev_part(d)

    assert dev.index.max() < split(d)[2].index.min()

    errs = walk_forward(dev)

    assert all(len(v) == 5 for v in errs.values())


def test_seasonal_is_the_value_at_the_target_clock_time_yesterday():
    idx = pd.date_range(
        "2026-01-01",
        periods=288 * 3,
        freq="5min",
    )

    d = pd.DataFrame(
        {"value": (idx.hour * 60 + idx.minute) / 14.4},
        index=idx,
    )

    t = idx[298:308]

    p = seasonal_pred(d, t)

    expected = d["value"].reindex(
        t + pd.Timedelta(minutes=30)
    ).values

    assert p.values.tolist() == expected.tolist()
