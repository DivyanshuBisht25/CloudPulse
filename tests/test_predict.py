import math

from src.data.loader import load_and_clean
from src.models.predict import predict_latest


def test_predict_is_finite():
    df = load_and_clean(
        "data/sample/ec2_cpu_utilization_77c1ca.csv"
    )

    when, value = predict_latest(
        df,
        "models/ec2_cpu_utilization_77c1ca.joblib",
    )

    assert math.isfinite(value)
    assert when > df["timestamp"].iloc[-1]
