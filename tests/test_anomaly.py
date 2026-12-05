import pandas as pd

from src.models.anomaly import flag, threshold


def test_threshold_and_flag():
    thr = threshold(pd.Series([1.0, 2.0, 3.0]))

    assert thr == 5.0

    assert flag(
        pd.Series([4.9, 5.1]),
        thr
    ).tolist() == [False, True]
