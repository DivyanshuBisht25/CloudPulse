import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data.loader import load_and_clean
from src.features.features import make_features, split


train, val, _ = split(
    make_features(
        load_and_clean("data/sample/ec2_cpu_utilization_77c1ca.csv")
    )
)

X = [c for c in train.columns if c != "target"]


def score(y, p):
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": np.sqrt(mean_squared_error(y, p)),
        "R2": r2_score(y, p),
    }


print("persistence", score(val["target"], val["value"]))

m = LinearRegression().fit(train[X], train["target"])

print("linear       ", score(val["target"], m.predict(val[X])))
