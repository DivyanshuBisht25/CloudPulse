from src.data.loader import load_and_clean

F = "data/sample/ec2_cpu_utilization_77c1ca.csv"


def test_clean():
    df = load_and_clean(F)
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].is_unique
    assert df["value"].between(0, 100).all()
