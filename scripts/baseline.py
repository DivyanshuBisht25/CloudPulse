from sklearn.metrics import mean_absolute_error

from src.data.loader import load_and_clean
from src.features.features import H, to_grid


s = to_grid(load_and_clean("data/sample/ec2_cpu_utilization_77c1ca.csv"))
d = s.to_frame("value")
d["target"] = s.shift(-H)
d = d.dropna()

dev = d.iloc[: int(len(d) * 0.85)]  # the last 15% is never touched
check = dev.iloc[int(len(dev) * 0.7) :]

print("persistence MAE:", mean_absolute_error(check["target"], check["value"]))
print(d.head(3))
print(s.head(9))
