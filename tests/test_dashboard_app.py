"""Focused tests for app/streamlit_app.py.

Runs the real dashboard script with Streamlit's AppTest against the artifacts in
`models/` and `data/sample/`. Series that lack an artifact are skipped, not faked.
"""

import ast
import importlib
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

predict_latest = importlib.import_module("src.models.predict").predict_latest
load_and_clean = importlib.import_module("src.data.loader").load_and_clean
recommend = importlib.import_module("src.models.recommend").recommend

APP = ROOT / "app" / "streamlit_app.py"
MODEL_DIR = ROOT / "models"
SAMPLE_DIR = ROOT / "data" / "sample"


# ---------------------------------------------------------------- helpers
def complete_series():
    out = []
    for metrics in sorted(MODEL_DIR.glob("*_metrics.json")):
        name = metrics.name.removesuffix("_metrics.json")
        needs = [
            SAMPLE_DIR / f"{name}.csv",
            MODEL_DIR / f"{name}.joblib",
            MODEL_DIR / f"{name}_test_predictions.csv",
        ]
        if all(p.is_file() for p in needs):
            out.append(name)
    return out


SERIES = complete_series()


def load_helpers():
    """Execute only the pure helper functions and constants from the app file."""
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    wanted_funcs = {
        "model_label",
        "fmt_ts",
        "format_delta",
        "to_flag",
        "sparkline",
        "esc",
        "_num",
        "performance_notes",
        "selection_notes",
        "to_bool",
        "_load_benchmark",
    }
    wanted_names = {"ML_KEYS", "MODEL_LABELS", "TRUE_TOKENS", "FALSE_TOKENS", "TS_FMT"}
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            take = node.names[0].name in {"html", "math", "pandas"}
        elif isinstance(node, ast.FunctionDef):
            take = node.name in wanted_funcs
            node.decorator_list = []  # drop @st.cache_data so it runs without Streamlit
        elif isinstance(node, ast.Assign):
            take = getattr(node.targets[0], "id", "") in wanted_names
        else:
            take = False
        if take:
            keep.append(node)
    found = {n.name for n in keep if isinstance(n, ast.FunctionDef)}
    missing = sorted(wanted_funcs - found)
    if missing:
        raise RuntimeError(
            f"The app file under test is not the updated CloudPulse dashboard.\n"
            f"  file read: {APP.resolve()}  ({APP.stat().st_size} bytes)\n"
            f"  missing functions: {missing}\n"
            "Copy the updated app/streamlit_app.py over this file, save it, and "
            "rerun pytest from the project root."
        )
    ns = {"Path": Path}  # needed by type annotations in the extracted functions
    code = compile(ast.Module(body=keep, type_ignores=[]), str(APP), "exec")
    exec(code, ns)  # noqa: S102
    return ns


H = load_helpers()


def run_app(series=None, source=None):
    at = AppTest.from_file(str(APP), default_timeout=90)
    at.run()
    if series is not None:
        at.sidebar.selectbox[0].set_value(series).run()
    if source is not None:
        at.sidebar.radio[0].set_value(source).run()
    return at


def all_html(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [w.value for w in at.warning] + [e.value for e in at.error]
    return "\n".join(str(p) for p in parts)


# ---------------------------------------------------------------- recommendation rules
@pytest.mark.parametrize(
    ("current", "forecast", "word"),
    [
        (70.0, 10.0, "HIGH"),
        (10.0, 70.0, "HIGH"),
        (69.9, 69.9, "NORMAL"),
        (19.9, 20.0, "NORMAL"),
        (20.0, 19.0, "NORMAL"),
        (19.9, 19.9, "LOW"),
        (0.0, 0.0, "LOW"),
    ],
)
def test_recommendation_thresholds_unchanged(current, forecast, word):
    assert recommend(current, forecast, high=70, low=20).startswith(word)


# ---------------------------------------------------------------- pure helpers
def test_delta_zero_never_negative_zero():
    text, cls, value = H["format_delta"](50.0, 49.96)  # rounds to -0.0
    assert text == "0.0 pts (no change)"
    assert cls == "flat"
    assert value == 0.0
    assert "-0.0" not in text


def test_delta_signed_values():
    assert H["format_delta"](96.6, 95.0)[0] == "-1.6 pts vs latest"
    assert H["format_delta"](10.0, 11.5)[0] == "+1.5 pts vs latest"
    assert H["format_delta"](10.0, 11.5)[1] == "up"
    assert H["format_delta"](10.0, 8.0)[1] == "down"


def test_delta_matches_the_one_decimal_values_on_the_cards():
    # shown as 37.7% and 38.3%; the unrounded difference (0.52) would print +0.5
    current, forecast = 37.74, 38.26
    assert f"{current:.1f}" == "37.7" and f"{forecast:.1f}" == "38.3"
    assert H["format_delta"](current, forecast)[0] == "+0.6 pts vs latest"


def test_sparkline_fixed_scale_keeps_small_changes_small():
    values = [0.20, 0.21, 0.20, 0.22, 0.20, 0.21]
    auto = H["sparkline"](values, "#fff", "a")
    fixed = H["sparkline"](values, "#fff", "b", lo=0, hi=100)

    def ys(svg):
        d = svg.split('class="cp-spark-line" pathLength="1" d="')[1].split('"')[0]
        return [float(p.split()[-1]) for p in d.replace("M", "").split(" L")]

    assert max(ys(auto)) - min(ys(auto)) > 20  # auto scale exaggerates
    assert max(ys(fixed)) - min(ys(fixed)) < 1  # fixed 0-100 scale does not


def test_flag_parser_accepts_known_and_rejects_unknown():
    ok = pd.Series([True, False, "True", "false", 1, 0, "yes"])
    assert H["to_flag"](ok).tolist() == [True, False, True, False, True, False, True]
    with pytest.raises(ValueError):
        H["to_flag"](pd.Series(["True", "maybe"]))
    with pytest.raises(ValueError):
        H["to_flag"](pd.Series(["True", None]))


def test_fmt_ts_handles_missing():
    assert H["fmt_ts"](pd.NaT) == "N/A"
    assert H["fmt_ts"](pd.Timestamp("2014-04-24 00:35")) == "2014-04-24 00:35"


def test_performance_note_when_model_worse_than_persistence():
    metrics = {
        "chosen": "linear",
        "walk_forward_mean_MAE": {"persistence": 2.206, "linear": 1.746},
        "test": {"persistence": {"MAE": 1.700}, "linear": {"MAE": 3.368}},
    }
    notes = H["performance_notes"](metrics, "linear")
    assert any("higher MAE (3.368" in n and "Persistence (1.700" in n for n in notes)
    assert any("did not carry" in n for n in notes)


def test_performance_note_when_persistence_wins_walk_forward():
    metrics = {
        "walk_forward_mean_MAE": {"persistence": 2.774, "linear": 2.970},
        "test": {"persistence": {"MAE": 2.2}, "linear": {"MAE": 1.98}},
    }
    notes = H["performance_notes"](metrics, "linear")
    assert any("Persistence also had the lower MAE" in n for n in notes)
    assert not any("higher MAE" in n for n in notes)


def test_no_note_when_model_clearly_better():
    metrics = {
        "walk_forward_mean_MAE": {"persistence": 5.9, "linear": 5.3},
        "test": {"persistence": {"MAE": 6.5}, "linear": {"MAE": 5.2}},
    }
    assert H["performance_notes"](metrics, "linear") == []


def test_selection_note_for_rounding_tie_and_none_when_aligned():
    metrics = {
        "walk_forward_mean_MAE": {
            "persistence": 0.03554,
            "linear": 0.032237848777181236,
            "forest": 0.032376418019258606,
            "hgb": 0.03205176297314383,
        }
    }
    notes = H["selection_notes"](metrics, "hgb", "linear")
    assert len(notes) == 1 and "near-tie" in notes[0]
    assert H["selection_notes"](metrics, "hgb", "hgb") == []


def test_selection_note_when_saved_choice_not_lowest():
    metrics = {"walk_forward_mean_MAE": {"linear": 1.0, "forest": 2.0, "hgb": 3.0}}
    notes = H["selection_notes"](metrics, "hgb", "hgb")
    assert notes and "lowest walk-forward MAE" in notes[0]


# ---------------------------------------------------------------- benchmark frame
def test_benchmark_frame_keeps_numeric_nan_internally():
    path = MODEL_DIR / "benchmark_walkforward.csv"
    if not path.is_file():
        pytest.skip("benchmark CSV not available")
    bench = H["_load_benchmark"](path, (0, 0))
    for col in ("persistence", "linear", "forest", "hgb", "change_pct"):
        assert pd.api.types.is_float_dtype(bench[col]), col
    if "seasonal" in bench.columns:  # missing seasonal results stay NaN, not text
        assert pd.api.types.is_float_dtype(bench["seasonal"])
    assert not any(isinstance(v, str) for v in bench["change_pct"])


def test_benchmark_zero_persistence_gives_nan_not_inf(tmp_path):
    csv = tmp_path / "bench.csv"
    csv.write_text(
        "file,persistence,linear,forest,hgb\n"
        "a.csv,0.0,0.1,0.2,0.3\n"
        "b.csv,1.0,0.5,0.6,0.7\n"
    )
    bench = H["_load_benchmark"](csv, (0, 0))
    assert math.isnan(bench.loc[0, "change_pct"])
    assert bench.loc[1, "change_pct"] == pytest.approx(-50.0)
    assert not bench["ml_beats"].iloc[0]  # no division by zero, no false win


# ---------------------------------------------------------------- real artifacts
def test_at_least_one_complete_series_found():
    if not SERIES:
        pytest.skip("no complete series in models/ and data/sample/")


@pytest.mark.skipif(not SERIES, reason="no complete series available")
@pytest.mark.parametrize("series", SERIES)
def test_overview_for_each_series(series):
    at = run_app(series)
    assert not at.exception, [e.value for e in at.exception]
    text = all_html(at)

    assert "Latest Recorded CPU" in text
    assert "Current CPU Utilization" not in text
    assert "Raw observation" in text
    assert "Dashboard Refreshed: " in text and " IST" in text
    assert "-0.0 pts" not in text
    assert "of 100% CPU" in text and "of 100% capacity" not in text
    assert "Target bin" in text

    # the displayed target time must be the one returned by predict_latest()
    df = pd.read_csv(SAMPLE_DIR / f"{series}.csv", parse_dates=["timestamp"])
    clean = load_and_clean(SAMPLE_DIR / f"{series}.csv")
    ts, value = predict_latest(clean, MODEL_DIR / f"{series}.joblib")
    assert f"Target bin {ts:%Y-%m-%d %H:%M}" in text
    bin_ts = ts - pd.Timedelta(minutes=30)
    assert f"the {bin_ts:%H:%M} bin" in text
    assert math.isfinite(value) and len(df) > 0


@pytest.mark.skipif(not SERIES, reason="no complete series available")
@pytest.mark.parametrize("series", SERIES)
def test_anomaly_counts_match_saved_files(series):
    metrics = json.loads((MODEL_DIR / f"{series}_metrics.json").read_text())
    preds = pd.read_csv(MODEL_DIR / f"{series}_test_predictions.csv")
    flagged = int(
        preds["retrospective_anomaly"].astype(str).str.lower().eq("true").sum()
    )
    recount = int((preds["abs_error"] > metrics["anomaly_threshold"]).sum())
    assert flagged == recount  # CSV flags follow the saved threshold

    at = run_app(series)
    text = all_html(at)
    assert f"{flagged / len(preds) * 100:.2f}%" in text
    assert f"{flagged:,}" in text
    assert "Consistency check" not in text
    assert f"{metrics['anomaly_threshold']:.2f} pts" in text


@pytest.mark.skipif(not SERIES, reason="no complete series available")
def test_model_tab_notes_follow_saved_metrics():
    for series in SERIES:
        metrics = json.loads((MODEL_DIR / f"{series}_metrics.json").read_text())
        chosen = metrics["chosen"]
        worse = metrics["test"][chosen]["MAE"] > metrics["test"]["persistence"]["MAE"]
        text = all_html(run_app(series))
        assert ("higher MAE" in text) == worse, series
        assert "R²" in text


@pytest.mark.skipif(not SERIES, reason="no complete series available")
def test_benchmark_counts_and_na_display():
    bench = pd.read_csv(MODEL_DIR / "benchmark_walkforward.csv")
    ml = bench[["linear", "forest", "hgb"]].min(axis=1)
    wins = int((ml < bench["persistence"]).sum())
    at = run_app(SERIES[0])
    text = all_html(at)
    assert f"{wins} of {len(bench)}" in text
    frames = [d.value for d in at.dataframe]
    table = next(f for f in frames if "Best ML vs Persistence" in f.columns)
    assert "None" not in table.astype(str).to_numpy()
    if bench["seasonal"].isna().any():
        assert "N/A" in table["Seasonal (daily)"].tolist()


@pytest.mark.skipif(not SERIES, reason="no complete series available")
def test_aws_source_falls_back_when_csv_missing():
    at = run_app(SERIES[0], source="AWS run (small demo)")
    assert not at.exception
    if not (SAMPLE_DIR / "aws_run.csv").is_file():
        assert any("was not found" in w.value for w in at.warning)
        assert "Latest Recorded CPU" in all_html(at)
