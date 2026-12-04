import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

os.makedirs("docs/plots", exist_ok=True)

for f in sorted(glob.glob("data/sample/*.csv")):
    df = pd.read_csv(f, parse_dates=["timestamp"])
    name = os.path.basename(f)
    print(name, len(df))
    plt.figure(figsize=(10, 3))
    plt.plot(df["timestamp"], df["value"])
    plt.title(name)
    plt.savefig(f"docs/plots/{name}.png", dpi=80, bbox_inches="tight")
    plt.close()
