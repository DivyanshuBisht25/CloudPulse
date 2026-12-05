from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from src.data.loader import load_and_clean
from src.features.features import make_features, split

train, val, _ = split(
    make_features(
        load_and_clean("data/sample/ec2_cpu_utilization_77c1ca.csv")
    )
)

X = [c for c in train.columns if c != "target"]

for depth in (4, 8, 12):
    m = RandomForestRegressor(
        n_estimators=100,
        max_depth=depth,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ).fit(train[X], train["target"])

    tr = mean_absolute_error(
        train["target"], m.predict(train[X])
    )
    va = mean_absolute_error(
        val["target"], m.predict(val[X])
    )

    print(depth, "train", round(tr, 3), "val", round(va, 3))
