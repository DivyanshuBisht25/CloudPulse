"""CloudPulse - AI-Powered Cloud Observability (premium dashboard)."""

import html
import json
import math
import pickle
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure

# Make `src` importable when launched with `streamlit run app/streamlit_app.py`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loader import load_and_clean
from src.features.features import H
from src.models.predict import predict_latest
from src.models.recommend import recommend

SAMPLE_DIR = ROOT / "data" / "sample"
MODEL_DIR = ROOT / "models"
AWS_CSV = SAMPLE_DIR / "aws_run.csv"
BENCHMARK_CSV = MODEL_DIR / "benchmark_walkforward.csv"
MIN_AWS_ROWS = 20
STEP_MINUTES = 5
FORECAST_MINUTES = STEP_MINUTES * H
HIGH_PCT = 70
LOW_PCT = 20
NAB_SOURCE = "Historical (NAB)"
AWS_SOURCE = "AWS run (small demo)"
EXPECTED_BENCHMARK_WINS = 6  # documented Day 9 result, used only for discrepancy report
EXPECTED_BENCHMARK_TOTAL = 8

STATUS_COLORS = {"HIGH": "#f59e0b", "NORMAL": "#22c55e", "LOW": "#3b82f6"}
MODEL_LABELS = {
    "persistence": "Persistence",
    "linear": "Linear Regression",
    "forest": "Random Forest",
    "hgb": "HistGradientBoosting",
    "seasonal": "Seasonal (daily)",
}
ML_KEYS = ["linear", "forest", "hgb"]
PRED_REQUIRED = {
    "target_time",
    "actual",
    "predicted",
    "abs_error",
    "retrospective_anomaly",
}
TRUE_TOKENS = {"true", "1", "1.0", "t", "yes", "y"}
FALSE_TOKENS = {"false", "0", "0.0", "f", "no", "n"}
TS_FMT = "%Y-%m-%d %H:%M"

# Dashboard refresh clock. India has no daylight saving, so a fixed +05:30 offset is
# an exact fallback if the IANA database is missing (Windows without `tzdata`).
try:
    IST = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:
    IST = timezone(timedelta(hours=5, minutes=30), "IST")

# Chart palette (dark theme, transparent figure so glass panels show through).
C_PANEL = "#0b1426"
C_GRID = "#1e2a44"
C_AXIS = "#334155"
C_TEXT = "#cbd5e1"
C_TITLE = "#f8fafc"
C_BLUE = "#60a5fa"
C_CYAN = "#22d3ee"
C_GREEN = "#34d399"
C_PURPLE = "#a78bfa"
C_AMBER = "#f59e0b"
C_RED = "#ef4444"
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "cloudpulse", ["#0b1a33", "#1d4ed8", "#22d3ee", "#a78bfa", "#f59e0b"]
)

st.set_page_config(page_title="CloudPulse", page_icon="☁️", layout="wide")

CSS = """
<style>
:root {
    --cp-bg: #050b18;
    --cp-panel: rgba(13, 22, 41, 0.62);
    --cp-border: rgba(148, 163, 184, 0.16);
    --cp-text: #e2e8f0;
    --cp-muted: #94a3b8;
    --cp-cyan: #22d3ee;
    --cp-blue: #3b82f6;
    --cp-purple: #a78bfa;
}
.stApp { background: var(--cp-bg); color: var(--cp-text); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding: 1.6rem 1.75rem 3rem !important; max-width: min(100%, 2400px) !important; position: relative; z-index: 1; }
[data-testid="stSidebar"][data-collapsed="false"], [data-testid="stSidebar"][aria-expanded="true"] { width: 260px !important; min-width: 260px !important; max-width: 260px !important; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07101f 0%, #0a1730 100%);
    border-right: 1px solid var(--cp-border);
}
@keyframes cp-fade-in { from { opacity: 0; } to { opacity: 1; } }
@keyframes cp-fade-up { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }
@keyframes cp-pulse { 0%, 100% { box-shadow: 0 0 0 0 rgba(34,211,238,0.55); } 50% { box-shadow: 0 0 0 7px rgba(34,211,238,0); } }
@keyframes cp-glow { 0%, 100% { box-shadow: 0 0 12px -2px var(--glow), 0 10px 28px rgba(0,0,0,0.3); } 50% { box-shadow: 0 0 26px 0 var(--glow), 0 10px 28px rgba(0,0,0,0.3); } }
@keyframes cp-float { 0%, 100% { transform: translate3d(0,0,0) scale(1); } 50% { transform: translate3d(30px,-24px,0) scale(1.08); } }
@keyframes cp-draw { from { stroke-dashoffset: 1; } to { stroke-dashoffset: 0; } }
@keyframes cp-ring { from { stroke-dasharray: 0 164; } }
@keyframes cp-sheen { from { background-position: 0% 50%; } to { background-position: 200% 50%; } }
@keyframes cp-bar { from { width: 0; } }
.cp-orb { position: fixed; border-radius: 50%; filter: blur(90px); opacity: 0.38; pointer-events: none; z-index: 0; animation: cp-float 22s ease-in-out infinite; }
.cp-orb.o1 { width: 460px; height: 460px; top: -140px; left: 8%; background: #1d4ed8; }
.cp-orb.o2 { width: 400px; height: 400px; top: 4%; right: -110px; background: #7c3aed; animation-delay: -7s; }
.cp-orb.o3 { width: 380px; height: 380px; bottom: -150px; left: 38%; background: #0891b2; animation-delay: -13s; opacity: 0.28; }
.cp-hero { position: relative; overflow: hidden; background: linear-gradient(120deg, rgba(14,32,66,0.88) 0%, rgba(20,52,98,0.78) 50%, rgba(55,38,104,0.78) 100%); border: 1px solid rgba(96,165,250,0.28); border-radius: 18px; padding: 1.5rem 1.8rem; margin-bottom: 1.1rem; animation: cp-fade-in 0.7s ease both; backdrop-filter: blur(10px); }
.cp-hero::after { content: ""; position: absolute; inset: 0; background: linear-gradient(100deg, transparent 30%, rgba(103,232,249,0.08) 50%, transparent 70%); background-size: 200% 100%; animation: cp-sheen 9s linear infinite; pointer-events: none; }
.cp-hero-row { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap; position: relative; z-index: 1; }
.cp-brand { display: flex; align-items: center; gap: 0.9rem; }
.cp-logo { width: 52px; height: 52px; flex: none; }
.cp-title { font-size: 2.3rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.05; background: linear-gradient(90deg, #f8fafc 0%, #67e8f9 55%, #a78bfa 100%); -webkit-background-clip: text; background-clip: text; color: transparent; }
.cp-subtitle { color: #93c5fd; font-size: 1.05rem; font-weight: 600; margin-top: 0.2rem; }
.cp-tagline { color: #cbd5e1; font-size: 0.9rem; margin-top: 0.15rem; letter-spacing: 0.02em; }
.cp-caption { color: var(--cp-muted); font-size: 0.8rem; margin-top: 0.7rem; max-width: 780px; position: relative; z-index: 1; }
.cp-pills { display: flex; gap: 0.6rem; flex-wrap: wrap; }
.cp-pill { display: inline-flex; align-items: center; gap: 0.55rem; padding: 0.4rem 0.85rem; border-radius: 999px; border: 1px solid rgba(34,211,238,0.45); background: rgba(34,211,238,0.08); color: #67e8f9; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em; }
.cp-pill.alt { border-color: rgba(167,139,250,0.45); background: rgba(167,139,250,0.08); color: #c4b5fd; }
.cp-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--cp-cyan); animation: cp-pulse 2.6s ease-in-out infinite; }
.cp-card { position: relative; overflow: hidden; background: linear-gradient(160deg, var(--tint), rgba(13,22,41,0.7) 62%); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); border: 1px solid var(--cp-border); border-top: 2px solid var(--accent); border-radius: 16px; padding: 1.05rem 1.2rem 0.9rem; height: 100%; min-height: 168px; box-shadow: 0 10px 28px rgba(0,0,0,0.3); animation: cp-fade-up 0.6s ease both; transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease; }
.cp-card:hover { transform: translateY(-5px); border-color: var(--accent); box-shadow: 0 16px 34px rgba(0,0,0,0.4); }
.cp-card.d1 { animation-delay: 0.08s; } .cp-card.d2 { animation-delay: 0.16s; } .cp-card.d3 { animation-delay: 0.24s; }
.cp-card.glow { --glow: var(--accent); animation: cp-fade-up 0.6s ease both, cp-glow 3.8s ease-in-out 0.8s infinite; }
.cp-card-top { display: flex; justify-content: space-between; align-items: center; }
.cp-label { color: var(--cp-muted); text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.7rem; font-weight: 600; }
.cp-chip { width: 26px; height: 26px; border-radius: 8px; background: linear-gradient(135deg, var(--accent), rgba(255,255,255,0.15)); display: grid; place-items: center; font-size: 0.8rem; color: #fff; }
.cp-value { color: #f8fafc; font-size: 2.05rem; font-weight: 700; margin-top: 0.3rem; line-height: 1.1; }
.cp-value.small { font-size: 1.3rem; padding: 0.5rem 0 0.1rem; }
.cp-sub { color: var(--cp-muted); font-size: 0.78rem; margin-top: 0.3rem; }
.cp-delta { display: inline-block; margin-top: 0.35rem; padding: 0.1rem 0.5rem; border-radius: 999px; font-size: 0.74rem; font-weight: 600; background: rgba(148,163,184,0.12); color: #e2e8f0; }
.cp-delta.up { background: rgba(245,158,11,0.15); color: #fbbf24; }
.cp-delta.down { background: rgba(34,211,238,0.14); color: #67e8f9; }
.cp-visual { margin-top: 0.5rem; }
.cp-visual svg { display: block; width: 100%; }
.cp-spark-line { fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 1; stroke-dashoffset: 0; animation: cp-draw 1.6s ease-out both; }
.cp-ring-arc { animation: cp-ring 1.4s ease-out both; }
.cp-ring-row { display: flex; align-items: center; gap: 0.8rem; margin-top: 0.4rem; }
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--cp-panel); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); border: 1px solid var(--cp-border) !important; border-radius: 16px !important; box-shadow: 0 10px 28px rgba(0,0,0,0.25); transition: border-color 0.25s ease; }
[data-testid="stVerticalBlockBorderWrapper"]:hover { border-color: rgba(103,232,249,0.35) !important; }
.cp-ptitle { color: #f1f5f9; font-weight: 700; font-size: 1.02rem; }
.cp-psub { color: var(--cp-muted); font-size: 0.78rem; margin-bottom: 0.2rem; }
.cp-section { display: flex; align-items: center; gap: 0.6rem; margin: 1.3rem 0 0.7rem; color: #f8fafc; font-size: 1.15rem; font-weight: 700; animation: cp-fade-in 0.6s ease both; }
.cp-section::before { content: ""; width: 4px; height: 1.2em; border-radius: 4px; background: linear-gradient(180deg, #22d3ee, #a78bfa); }
.cp-note { border: 1px solid rgba(167,139,250,0.35); background: rgba(167,139,250,0.09); border-radius: 12px; padding: 0.75rem 1rem; color: #ddd6fe; font-size: 0.88rem; margin: 0.4rem 0 0.9rem; animation: cp-fade-in 0.6s ease both; }
.cp-advice { border-radius: 12px; padding: 0.95rem 1.1rem; border: 1px solid var(--accent); border-left-width: 5px; background: rgba(15,23,42,0.7); transition: background 0.25s ease; --glow: var(--accent); animation: cp-glow 4s ease-in-out infinite; }
.cp-advice:hover { background: rgba(30,41,59,0.85); }
.cp-advice b { color: var(--accent); }
.cp-feed { display: flex; flex-direction: column; gap: 0.55rem; }
.cp-alert { display: flex; justify-content: space-between; align-items: center; gap: 0.6rem; padding: 0.65rem 0.8rem; border-radius: 12px; background: rgba(239,68,68,0.07); border: 1px solid rgba(239,68,68,0.28); animation: cp-fade-up 0.5s ease both; transition: transform 0.2s ease, background 0.2s ease; }
.cp-alert:hover { transform: translateX(4px); background: rgba(239,68,68,0.13); }
.cp-alert-time { color: #fecaca; font-weight: 600; font-size: 0.84rem; }
.cp-alert-body { color: var(--cp-muted); font-size: 0.76rem; margin-top: 0.1rem; }
.cp-badge { background: rgba(239,68,68,0.18); color: #fca5a5; border-radius: 999px; padding: 0.15rem 0.6rem; font-size: 0.76rem; font-weight: 700; white-space: nowrap; }
.cp-stats { display: flex; flex-direction: column; gap: 0.7rem; margin-top: 0.4rem; }
.cp-stat-top { display: flex; justify-content: space-between; color: var(--cp-text); font-size: 0.84rem; }
.cp-stat-top b { color: #f8fafc; }
.cp-track { height: 6px; border-radius: 6px; background: rgba(148,163,184,0.15); margin-top: 0.3rem; overflow: hidden; }
.cp-fill { height: 100%; border-radius: 6px; background: linear-gradient(90deg, #3b82f6, #22d3ee); animation: cp-bar 1.2s ease-out both; }
.cp-chips { display: flex; flex-wrap: wrap; gap: 0.6rem; }
.cp-ctx { padding: 0.5rem 0.85rem; border-radius: 12px; border: 1px solid var(--cp-border); background: rgba(13,22,41,0.6); font-size: 0.82rem; color: var(--cp-text); transition: border-color 0.2s ease, transform 0.2s ease; }
.cp-ctx:hover { border-color: rgba(103,232,249,0.5); transform: translateY(-2px); }
.cp-ctx span { display: block; color: var(--cp-muted); font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.08em; }
.cp-selected { color: #67e8f9; font-weight: 700; }
[data-testid="stSidebarContent"] { padding-left: 0.75rem !important; padding-right: 0.75rem !important; }
[data-testid="stSidebar"] input[role="combobox"] { font-size: 0.85rem !important; }
.cp-gridwrap { container-type: inline-size; }
.cp-grid { display: grid; grid-template-columns: repeat(var(--n, 4), minmax(0, 1fr)); gap: 1rem; grid-auto-rows: 1fr; align-items: stretch; margin-bottom: 0.4rem; }
.cp-logo-s { width: 34px; height: 34px; flex: none; }
.cp-pill.time { letter-spacing: 0.03em; font-weight: 600; font-size: 0.72rem; border-color: rgba(148,163,184,0.35); background: rgba(148,163,184,0.08); color: #cbd5e1; }
.cp-delta.flat { background: rgba(148,163,184,0.12); color: #cbd5e1; }
.cp-ctx.ids span { text-transform: none; letter-spacing: 0.02em; }
.cp-note.warn { border-color: rgba(245,158,11,0.4); background: rgba(245,158,11,0.08); color: #fde68a; }
.cp-side-brand { display: flex; align-items: center; gap: 0.6rem; padding: 0.2rem 0 0.9rem; border-bottom: 1px solid var(--cp-border); margin-bottom: 0.9rem; font-weight: 800; font-size: 1.25rem; color: #f8fafc; }
.cp-side-card { margin-top: 0.8rem; padding: 0.7rem 0.8rem; border-radius: 12px; border: 1px solid var(--cp-border); background: rgba(34,211,238,0.06); color: #cbd5e1; font-size: 0.78rem; }
[data-baseweb="tab-list"] { gap: 0.4rem; border-bottom: 1px solid var(--cp-border); }
[data-baseweb="tab"] { transition: color 0.2s ease, background 0.2s ease; border-radius: 10px 10px 0 0; padding: 0.4rem 1rem; }
[data-baseweb="tab"]:hover { background: rgba(59,130,246,0.14); }
[data-testid="stDataFrame"] { border: 1px solid var(--cp-border); border-radius: 12px; }
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] p, [data-baseweb="tab"][aria-selected="true"], [data-baseweb="tab"][aria-selected="true"] p { color: var(--cp-cyan) !important; }
[data-testid="stTab"] .react-aria-SelectionIndicator, [data-baseweb="tab-highlight"] { background-color: var(--cp-cyan) !important; }
@container (max-width: 880px) { .cp-grid { grid-template-columns: repeat(min(var(--n, 4), 2), minmax(0, 1fr)); } }
@container (max-width: 460px) { .cp-grid { grid-template-columns: 1fr; } }
@media (max-width: 900px) { .cp-title { font-size: 1.7rem; } .cp-value { font-size: 1.6rem; } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
</style>
"""

LOGO_SVG = (
    '<svg class="cp-logo" viewBox="0 0 52 52" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="cpg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#22d3ee"/><stop offset="1" stop-color="#a78bfa"/>'
    "</linearGradient></defs>"
    '<rect x="2" y="2" width="48" height="48" rx="14" fill="rgba(34,211,238,0.08)" '
    'stroke="url(#cpg)" stroke-width="2"/>'
    '<path d="M8 28h8l5-12 8 22 6-16 3 6h6" fill="none" stroke="url(#cpg)" '
    'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def esc(value) -> str:
    """Escape any dynamic text before it is placed inside HTML."""
    return html.escape(str(value), quote=True)


def model_label(key) -> str:
    if not isinstance(key, str) or not key:
        return "N/A"
    return MODEL_LABELS.get(key, key)


def fmt_ts(ts, fmt: str = TS_FMT) -> str:
    """Format a timestamp; a missing one becomes 'N/A' instead of an error."""
    if ts is None or pd.isna(ts):
        return "N/A"
    return pd.Timestamp(ts).strftime(fmt)


def file_stamp(path: Path) -> tuple:
    """(modified-time, size) of a file. Part of every cache key so edits invalidate it."""
    try:
        info = path.stat()
    except OSError:
        return (0, 0)
    return (info.st_mtime_ns, info.st_size)


def format_delta(current: float, forecast: float):
    """Return (text, css class, rounded delta). Never shows a negative zero."""
    # Use the one-decimal values shown on the cards, so the delta always matches them.
    delta_r = round(round(forecast, 1) - round(current, 1), 1)
    if delta_r == 0:  # also true for -0.0
        return "0.0 pts (no change)", "flat", 0.0
    return f"{delta_r:+.1f} pts vs latest", ("up" if delta_r > 0 else "down"), delta_r


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def to_bool(series: pd.Series) -> pd.Series:
    """Robustly turn True/False, 'True'/'False', 1/0 or yes/no into booleans."""
    return series.astype(str).str.strip().str.lower().isin(TRUE_TOKENS)


def to_flag(series: pd.Series) -> pd.Series:
    """Strict boolean parser for anomaly flags: unknown or blank values raise."""
    text = series.astype(str).str.strip().str.lower()
    known = text.isin(TRUE_TOKENS | FALSE_TOKENS)
    if not known.all():
        bad = sorted({str(v) for v in series[~known]})[:5]
        raise ValueError(f"unrecognised values in retrospective_anomaly: {bad}")
    return text.isin(TRUE_TOKENS)


def sparkline(values, color, uid, height=54, max_points=60, lo=None, hi=None) -> str:
    """Inline animated SVG sparkline built from real numeric values.

    By default the vertical range follows the data. Pass lo and hi for a fixed scale.
    """
    vals = [float(v) for v in values if pd.notna(v)]
    if len(vals) < 2:
        return ""
    step = max(1, len(vals) // max_points)
    vals = vals[::step]
    width = 220
    if lo is None or hi is None:
        lo, hi = min(vals), max(vals)
    else:
        vals = [min(max(v, lo), hi) for v in vals]
    span = (hi - lo) or 1.0
    n = len(vals)
    pts = [
        (i * width / (n - 1), height - 5 - (v - lo) / span * (height - 12))
        for i, v in enumerate(vals)
    ]
    line = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
    area = f"{line} L{width} {height} L0 {height} Z"
    gid = f"sg{uid}"
    return (
        f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" '
        f'height="{height}"><defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{color}" stop-opacity="0.45"/>'
        f'<stop offset="1" stop-color="{color}" stop-opacity="0"/></linearGradient></defs>'
        f'<path d="{area}" fill="url(#{gid})"/>'
        f'<path class="cp-spark-line" pathLength="1" d="{line}" stroke="{color}"/></svg>'
    )


def ring(pct, color, label="", size=64, font_size=12) -> str:
    """Animated SVG progress ring (0-100)."""
    pct = max(0.0, min(100.0, float(pct)))
    circumference = 2 * math.pi * 26
    dash = pct / 100 * circumference
    return (
        f'<svg viewBox="0 0 64 64" width="{size}" height="{size}">'
        '<circle cx="32" cy="32" r="26" fill="none" stroke="rgba(148,163,184,0.18)" '
        'stroke-width="6"/>'
        f'<circle class="cp-ring-arc" cx="32" cy="32" r="26" fill="none" '
        f'stroke="{color}" stroke-width="6" stroke-linecap="round" '
        f'stroke-dasharray="{dash:.1f} {circumference:.1f}" '
        'transform="rotate(-90 32 32)"/>'
        f'<text x="32" y="36" text-anchor="middle" font-size="{font_size}" font-weight="700" '
        f'fill="#f8fafc">{esc(label)}</text></svg>'
    )


def kpi_card(
    label,
    value,
    sub="",
    accent="#3b82f6",
    delay=0,
    glow=False,
    small=False,
    visual="",
    delta="",
    delta_cls="",
    glyph="✦",
):
    classes = ["cp-card", f"d{delay}" if delay else "", "glow" if glow else ""]
    value_cls = "cp-value small" if small else "cp-value"
    delta_html = (
        f'<div class="cp-delta {delta_cls}">{esc(delta)}</div>' if delta else ""
    )
    return (
        f'<div class="{" ".join(c for c in classes if c)}" '
        f'style="--accent:{esc(accent)};--tint:{rgba(accent, 0.2)}">'
        f'<div class="cp-card-top"><div class="cp-label">{esc(label)}</div>'
        f'<div class="cp-chip">{esc(glyph)}</div></div>'
        f'<div class="{value_cls}">{esc(value)}</div>'
        f'<div class="cp-sub">{esc(sub)}</div>{delta_html}'
        f'<div class="cp-visual">{visual}</div></div>'
    )


def render_cards(cards):
    """Draw a row of KPI cards in one CSS grid so every card has the same height."""
    st.markdown(
        f'<div class="cp-gridwrap"><div class="cp-grid" style="--n:{len(cards)}">'
        f"{''.join(cards)}</div></div>",
        unsafe_allow_html=True,
    )


def note(text: str, warn: bool = False):
    cls = "cp-note warn" if warn else "cp-note"
    st.markdown(f'<div class="{cls}">{esc(text)}</div>', unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="cp-section">{esc(title)}</div>', unsafe_allow_html=True)


def panel(title: str, sub: str = ""):
    """A glass panel with a title; returns the container to draw into."""
    box = st.container(border=True)
    with box:
        sub_html = f'<div class="cp-psub">{esc(sub)}</div>' if sub else ""
        st.markdown(
            f'<div class="cp-ptitle">{esc(title)}</div>{sub_html}',
            unsafe_allow_html=True,
        )
    return box


def new_axes(figsize=(11, 4.0)):
    fig = Figure(figsize=figsize, facecolor="none")
    ax = fig.subplots()
    ax.set_facecolor("none")
    ax.tick_params(colors=C_TEXT, labelsize=9)
    ax.grid(True, color=C_GRID, linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_AXIS)
    return fig, ax


def time_axis(ax):
    locator = AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))


def finish_fig(fig, ax=None, ncol=None):
    """Tidy the layout and place the legend below the plotting area."""
    handles, labels = ax.get_legend_handles_labels() if ax is not None else ([], [])
    if not handles:
        fig.tight_layout()
        return
    ncol = max(1, min(ncol or len(handles), len(handles)))
    rows = math.ceil(len(handles) / ncol)
    pad = (0.12 + 0.24 * rows) / fig.get_figheight()
    fig.tight_layout(rect=(0, pad, 1, 1))
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=ncol,
        facecolor=C_PANEL,
        edgecolor=C_AXIS,
        labelcolor=C_TEXT,
        fontsize=8.5,
        framealpha=0.85,
    )


def read_json(path: Path):
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def _load_dataset(path: Path, stamp: tuple) -> pd.DataFrame:
    del stamp  # only part of the cache key: a changed file gives a new key
    return load_and_clean(path)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load and clean a dataset. The cache refreshes when the file changes."""
    return _load_dataset(path, file_stamp(path))


@st.cache_data(show_spinner=False)
def _load_metrics(path: Path, stamp: tuple) -> dict:
    del stamp
    data = read_json(path)
    if not isinstance(data, dict):
        raise TypeError("metrics JSON must contain an object")
    return data


def load_metrics(path: Path) -> dict:
    return _load_metrics(path, file_stamp(path))


@st.cache_data(show_spinner=False)
def _load_predictions(path: Path, stamp: tuple) -> pd.DataFrame:
    del stamp
    raw = pd.read_csv(path)
    missing = PRED_REQUIRED - set(raw.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    out = raw.copy()
    out["target_time"] = pd.to_datetime(out["target_time"], errors="coerce")
    for col in ("actual", "predicted", "abs_error"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["retrospective_anomaly"] = to_flag(out["retrospective_anomaly"])
    out = out.dropna(subset=["target_time", "actual", "predicted", "abs_error"])
    return out.sort_values("target_time").reset_index(drop=True)


def load_predictions(path: Path) -> pd.DataFrame:
    """Load the saved test predictions and normalise their column types."""
    return _load_predictions(path, file_stamp(path))


@st.cache_data(show_spinner=False)
def _load_benchmark(path: Path, stamp: tuple) -> pd.DataFrame:
    del stamp
    raw = pd.read_csv(path)
    needed = {"file", "persistence", "linear", "forest", "hgb"}
    missing = needed - set(raw.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    out = raw.copy()
    out["dataset"] = out["file"].astype(str).str.replace(r"\.csv$", "", regex=True)
    for col in ["persistence", *ML_KEYS, "seasonal"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    has_ml = out[ML_KEYS].notna().any(axis=1)
    out["best_ml"] = out.loc[has_ml, ML_KEYS].idxmin(axis=1)
    out["best_ml_mae"] = out[ML_KEYS].min(axis=1)
    comparable = has_ml & out["persistence"].notna()
    out["ml_beats"] = comparable & (out["best_ml_mae"] < out["persistence"])
    # A zero or missing Persistence MAE gives no meaningful percentage: show N/A.
    base = out["persistence"].where(out["persistence"] > 0)
    out["change_pct"] = (out["best_ml_mae"] - base) / base * 100
    if "beats_persistence" in out.columns:
        out["csv_beats"] = to_bool(out["beats_persistence"])
    return out


def load_benchmark(path: Path) -> pd.DataFrame:
    return _load_benchmark(path, file_stamp(path))


@st.cache_data(show_spinner=False)
def cached_forecast(_df, data_path, data_stamp, model_path, model_stamp):
    """Run predict_latest() once per data/model version, not on every widget change.

    `_df` is not hashed (leading underscore); the paths and file stamps identify it.
    """
    forecast_ts_, forecast_value_ = predict_latest(_df, model_path)
    return pd.Timestamp(forecast_ts_), float(forecast_value_)


def find_series():
    """Only list series that have metrics, CSV, model and test predictions."""
    found, partial = [], []
    names = {
        p.name.removesuffix("_metrics.json") for p in MODEL_DIR.glob("*_metrics.json")
    } | {
        p.name.removesuffix("_test_predictions.csv")
        for p in MODEL_DIR.glob("*_test_predictions.csv")
    }
    for name in sorted(names):
        needs = [
            MODEL_DIR / f"{name}_metrics.json",
            SAMPLE_DIR / f"{name}.csv",
            MODEL_DIR / f"{name}.joblib",
            MODEL_DIR / f"{name}_test_predictions.csv",
        ]
        missing = [p.name for p in needs if not p.is_file()]
        if missing:
            partial.append((name, missing))
        else:
            found.append(name)
    return found, partial


def _num(block, *keys):
    """Walk nested dicts and return a finite float, or None."""
    for key in keys:
        if not isinstance(block, dict):
            return None
        block = block.get(key)
    if isinstance(block, bool) or not isinstance(block, (int, float)):
        return None
    return float(block) if math.isfinite(block) else None


def performance_notes(metrics: dict, chosen_key: str):
    """Plain-language notes comparing the selected model with Persistence.

    Uses only numbers stored in the metrics file. Returns a list of strings.
    """
    if chosen_key not in ML_KEYS:
        return []
    name = model_label(chosen_key)
    test_ml = _num(metrics, "test", chosen_key, "MAE")
    test_p = _num(metrics, "test", "persistence", "MAE")
    wf_ml = _num(metrics, "walk_forward_mean_MAE", chosen_key)
    wf_p = _num(metrics, "walk_forward_mean_MAE", "persistence")
    out = []
    test_worse = test_ml is not None and test_p is not None and test_ml > test_p
    if test_worse:
        gap = f" ({(test_ml / test_p - 1) * 100:.1f}% higher)" if test_p > 0 else ""
        out.append(
            f"On the held-out test period, {name} had a higher MAE ({test_ml:.3f} pts) "
            f"than Persistence ({test_p:.3f} pts){gap}. For this series, simply "
            "repeating the latest value was more accurate on the final test period. "
            "The results are shown exactly as saved."
        )
    if wf_ml is not None and wf_p is not None:
        if wf_p < wf_ml:
            out.append(
                f"During walk-forward evaluation, Persistence also had the lower MAE "
                f"({wf_p:.3f} vs {wf_ml:.3f} pts for {name}). Persistence is a "
                "baseline and not one of the selectable ML candidates, so an ML model "
                "is still saved as the best of those candidates."
            )
            if test_ml is not None and test_p is not None and not test_worse:
                out.append(
                    f"On the final test period {name} did score lower than "
                    f"Persistence ({test_ml:.3f} vs {test_p:.3f} pts), but this is one "
                    "test period and the development evidence did not favour it."
                )
        elif test_worse:
            out.append(
                f"In walk-forward evaluation {name} beat Persistence "
                f"({wf_ml:.3f} vs {wf_p:.3f} pts), but that advantage did not carry "
                "over to the final test period."
            )
    return out


def selection_notes(metrics: dict, chosen_key: str, benchmark_best):
    """Explain any difference between the saved choice and other 'best' labels."""
    wf = metrics.get("walk_forward_mean_MAE")
    if not isinstance(wf, dict) or chosen_key not in ML_KEYS:
        return []
    vals = {k: _num(wf, k) for k in ML_KEYS}
    vals = {k: v for k, v in vals.items() if v is not None}
    out = []
    if vals and chosen_key in vals:
        lowest = min(vals, key=vals.get)
        if lowest != chosen_key:
            out.append(
                f"The saved metrics select {model_label(chosen_key)}, but "
                f"{model_label(lowest)} has the lowest walk-forward MAE "
                f"({vals[lowest]:.5f} vs {vals[chosen_key]:.5f}). The saved selection "
                "is shown unchanged."
            )
    if (
        benchmark_best in ML_KEYS
        and benchmark_best != chosen_key
        and benchmark_best in vals
        and chosen_key in vals
    ):
        a, b = benchmark_best, chosen_key
        text = (
            f"The benchmark table lists {model_label(a)} as best for this series, while "
            f"the saved metrics select {model_label(b)}. Full-precision walk-forward "
            f"MAE: {model_label(a)} {vals[a]:.5f}, {model_label(b)} {vals[b]:.5f}. "
        )
        if round(vals[a], 3) == round(vals[b], 3):
            text += (
                "Both round to the same 3-decimal value shown in the benchmark table, "
                "so this is a near-tie rather than a clear difference."
            )
        else:
            text += (
                "The difference is larger than rounding; check the benchmark source."
            )
        out.append(text + " Nothing was retrained or changed.")
    return out


def zone_shares(values: pd.Series) -> dict:
    """Share of observations in the LOW / NORMAL / HIGH zones (real readings)."""
    total = len(values)
    if total == 0:
        return {"LOW": 0.0, "NORMAL": 0.0, "HIGH": 0.0}
    low = float((values < LOW_PCT).sum()) / total * 100
    high = float((values >= HIGH_PCT).sum()) / total * 100
    return {"LOW": low, "NORMAL": 100 - low - high, "HIGH": high}


def flagged_runs(preds: pd.DataFrame):
    """Yield (start, end) timestamps for each consecutive run of flagged rows."""
    flag = preds["retrospective_anomaly"]
    run_id = (flag != flag.shift()).cumsum()
    for _, grp in preds[flag].groupby(run_id[flag]):
        yield grp["target_time"].iloc[0], grp["target_time"].iloc[-1]


def stat_row(label, value, fraction, suffix="%"):
    pct = max(0.0, min(100.0, fraction * 100))
    return (
        f'<div><div class="cp-stat-top"><span>{esc(label)}</span>'
        f"<b>{value:.1f}{esc(suffix)}</b></div>"
        f'<div class="cp-track"><div class="cp-fill" style="width:{pct:.0f}%"></div>'
        "</div></div>"
    )


# --------------------------------------------------------------------------
# Header and background
# --------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
# Time this script run (a dashboard refresh) happened. Not the dataset's timestamps.
refreshed_at = datetime.now(IST)
st.markdown(
    '<div class="cp-orb o1"></div><div class="cp-orb o2"></div><div class="cp-orb o3"></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="cp-hero"><div class="cp-hero-row"><div class="cp-brand">'
    f"{LOGO_SVG}<div>"
    '<div class="cp-title">CloudPulse</div>'
    '<div class="cp-subtitle">AI-Powered Cloud Observability</div>'
    '<div class="cp-tagline">CPU Forecasting &nbsp;|&nbsp; Anomaly Intelligence '
    "&nbsp;|&nbsp; Performance Insights</div></div></div>"
    '<div class="cp-pills"><div class="cp-pill"><span class="cp-dot"></span>'
    'ADVISORY MODE</div><div class="cp-pill alt">HISTORICAL DATA</div>'
    f'<div class="cp-pill time">Dashboard Refreshed: {refreshed_at:%Y-%m-%d %H:%M} IST</div>'
    "</div></div>"
    '<div class="cp-caption">CloudPulse analyses historical CPU utilization and '
    "generates advisory recommendations. It never changes any AWS resource.</div>"
    "</div>",
    unsafe_allow_html=True,
)

series_names, partial_series = find_series()

if not series_names:
    st.error(
        "No complete dataset found. Each series needs a metrics JSON, a `.joblib` "
        "model and a `_test_predictions.csv` in `models/`, plus a CSV in `data/sample/`."
    )
    for name, missing in partial_series:
        st.caption(f"`{name}` is missing: {', '.join(missing)}")
    st.stop()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.markdown(
    f'<div class="cp-side-brand">{LOGO_SVG.replace("cp-logo", "cp-logo-s")}CloudPulse</div>',
    unsafe_allow_html=True,
)
st.sidebar.header("Controls")
series = st.sidebar.selectbox("Dataset (NAB CPU series)", series_names)
source = st.sidebar.radio("Data source", [NAB_SOURCE, AWS_SOURCE])
days = st.sidebar.slider("Historical period (days)", min_value=1, max_value=14, value=7)
st.sidebar.caption(
    f"{len(series_names)} fully supported datasets (metrics, CSV, model and "
    "test predictions found)."
)
if partial_series:
    st.sidebar.warning("Incomplete, hidden: " + ", ".join(n for n, _ in partial_series))
st.sidebar.markdown(
    '<div class="cp-side-card">Advisory only. CloudPulse never modifies AWS '
    "resources or calls AWS APIs.</div>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Load data (AWS demo falls back to NAB when unusable)
# --------------------------------------------------------------------------
df = None
data_path = SAMPLE_DIR / f"{series}.csv"
source_used = NAB_SOURCE

if source == AWS_SOURCE:
    if not AWS_CSV.is_file():
        st.warning(
            "AWS demo file `data/sample/aws_run.csv` was not found. "
            "Showing the selected NAB dataset instead."
        )
    else:
        try:
            aws_df = load_dataset(AWS_CSV)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.warning(
                f"AWS demo file could not be read ({exc}). "
                "Showing the selected NAB dataset instead."
            )
        else:
            if len(aws_df) < MIN_AWS_ROWS:
                st.warning(
                    f"AWS demo file has only {len(aws_df)} cleaned rows "
                    f"(minimum {MIN_AWS_ROWS}). Showing the selected NAB dataset instead."
                )
            else:
                df = aws_df
                data_path = AWS_CSV
                source_used = AWS_SOURCE

if df is None:
    try:
        df = load_dataset(SAMPLE_DIR / f"{series}.csv")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Could not load dataset `{series}`: {exc}")
        st.stop()

if df.empty or not {"timestamp", "value"}.issubset(df.columns):
    st.error("Loaded data must contain non-empty `timestamp` and `value` columns.")
    st.stop()

if source_used == AWS_SOURCE:
    collected_date = df["timestamp"].min().strftime("%Y-%m-%d")
    st.info(
        f"AWS Run (small demo): {len(df)} CPU observations collected on "
        f"{collected_date}. The forecasting model (`{series}`) was trained on "
        "NAB data and has not been separately validated on this small AWS sample."
    )

try:
    metrics = load_metrics(MODEL_DIR / f"{series}_metrics.json")
except (OSError, TypeError, ValueError) as exc:
    st.error(f"Could not read metrics for `{series}`: {exc}")
    st.stop()

chosen_key = str(metrics.get("chosen", ""))
chosen_name = model_label(chosen_key) if chosen_key else "Not recorded"

# --------------------------------------------------------------------------
# Forecast and recommendation
# --------------------------------------------------------------------------
latest_ts = df["timestamp"].iloc[-1]  # raw observation time, kept as in the dataset
current = float(df["value"].iloc[-1])
model_path = MODEL_DIR / f"{series}.joblib"

if not math.isfinite(current):
    st.error("The latest CPU value in the loaded data is not a finite number.")
    st.stop()

try:
    # Target time comes straight from predict_latest(); only the loading is cached.
    forecast_ts, forecast = cached_forecast(
        df, data_path, file_stamp(data_path), model_path, file_stamp(model_path)
    )
except (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    EOFError,
    AttributeError,
    ImportError,
    pickle.UnpicklingError,
) as exc:
    st.error(
        f"Could not generate a forecast ({type(exc).__name__}: {exc}). "
        "The loaded data may be too short for the model's lag features, or the "
        "model file may be missing or unreadable."
    )
    st.stop()

advice_text = str(recommend(current, forecast, high=HIGH_PCT, low=LOW_PCT)).strip()
recommendation = advice_text.split(":", maxsplit=1)[0].strip().upper()

if recommendation not in STATUS_COLORS:
    st.error(f"Unexpected value returned by recommend(): {advice_text!r}")
    st.stop()

accent = STATUS_COLORS[recommendation]
window = df[df["timestamp"] >= latest_ts - pd.Timedelta(days=days)]
# predict_latest() labels the target 30 minutes after the 5-minute bin it used.
bin_ts = forecast_ts - pd.Timedelta(minutes=FORECAST_MINUTES)
delta_text, delta_cls, delta_r = format_delta(current, forecast)

tab_overview, tab_anomaly, tab_models = st.tabs(
    ["Overview", "Anomaly Analysis", "Model Intelligence"]
)

# ==========================================================================
# TAB 1 - Overview
# ==========================================================================
with tab_overview:
    recent = window["value"].tolist() if not window.empty else []
    zones = zone_shares(window["value"]) if not window.empty else {}
    val_mae = metrics.get("val_MAE")
    test_block = metrics.get("test") if isinstance(metrics.get("test"), dict) else {}
    chosen_test = test_block.get(chosen_key, {}) if chosen_key else {}
    test_mae = chosen_test.get("MAE") if isinstance(chosen_test, dict) else None

    model_chips = []
    if isinstance(val_mae, (int, float)):
        model_chips.append(f"Validation MAE {val_mae:.2f} pts")
    if isinstance(test_mae, (int, float)):
        model_chips.append(f"Test MAE {test_mae:.2f} pts")

    render_cards(
        [
            kpi_card(
                "Latest Recorded CPU",
                f"{current:.1f}%",
                f"Raw observation {fmt_ts(latest_ts)}",
                accent="#3b82f6",
                visual=sparkline(recent, "#60a5fa", "cur", lo=0, hi=100),
                glyph="◉",
            ),
            kpi_card(
                "Predicted CPU Utilization",
                f"{forecast:.1f}%",
                f"Target bin {fmt_ts(forecast_ts)} ({FORECAST_MINUTES} min after "
                f"the {fmt_ts(bin_ts, '%H:%M')} bin)",
                accent="#22d3ee",
                delay=1,
                delta=delta_text,
                delta_cls=delta_cls,
                visual=(
                    f'<div class="cp-ring-row">{ring(forecast, "#22d3ee", f"{forecast:.0f}%")}'
                    '<span class="cp-sub">of 100% CPU</span></div>'
                ),
                glyph="◈",
            ),
            kpi_card(
                "Recommendation",
                recommendation,
                f"HIGH if either value >= {HIGH_PCT}%, LOW if both < {LOW_PCT}%",
                accent=accent,
                delay=2,
                glow=True,
                glyph="⚑",
            ),
            kpi_card(
                "Selected ML Model",
                chosen_name,
                " | ".join(model_chips) if model_chips else f"Series {series}",
                accent="#a78bfa",
                delay=3,
                small=True,
                glyph="⚙",
            ),
        ]
    )

    st.caption(
        "Forecasts use 5-minute bins labelled by the bin start. The latest raw "
        f"observation ({fmt_ts(latest_ts, '%H:%M')}) falls in the "
        f"{fmt_ts(bin_ts, '%H:%M')} bin, and the {FORECAST_MINUTES}-minute horizon is "
        "counted from that bin timestamp, so the target bin is "
        f"{fmt_ts(forecast_ts, '%H:%M')}."
    )

    section("CPU Forecasting Intelligence")
    main_col, side_col = st.columns([2, 1])

    with main_col:
        box = panel(
            "Historical CPU utilization",
            f"Last {days} day(s) of measured data with the {HIGH_PCT}% high-utilization line",
        )
        with box:
            if window.empty:
                st.warning(
                    "No observations are available in the selected chart period."
                )
            else:
                fig, ax = new_axes(figsize=(11, 4.3))
                ax.plot(
                    window["timestamp"],
                    window["value"],
                    color=C_CYAN,
                    linewidth=1.4,
                    label="Historical CPU (measured)",
                )
                ax.fill_between(
                    window["timestamp"], window["value"], color=C_CYAN, alpha=0.14
                )
                ax.axhline(
                    HIGH_PCT,
                    color=C_AMBER,
                    linestyle="--",
                    linewidth=1,
                    label=f"High threshold ({HIGH_PCT}%)",
                )
                ax.set_ylim(0, 100)
                ax.set_xlabel("Timestamp", color=C_TEXT)
                ax.set_ylabel("CPU utilization (%)", color=C_TEXT)
                time_axis(ax)
                finish_fig(fig, ax)
                st.pyplot(fig)

    with side_col:
        box = panel("Forecast & advisory", f"{FORECAST_MINUTES}-minute horizon")
        with box:
            numbers = (
                f"Latest recorded CPU is {current:.1f}% and the {FORECAST_MINUTES}-minute "
                f"forecast is {forecast:.1f}%."
            )
            if recommendation == "HIGH":
                detail = (
                    f"At least one value is at or above {HIGH_PCT}%. Consider "
                    "reviewing the workload and available capacity."
                )
            elif recommendation == "LOW":
                detail = (
                    f"Both values are below {LOW_PCT}%. The instance may be "
                    "under-used; consider whether a smaller size would suffice."
                )
            else:
                detail = "Utilization is within the expected operating range."
            st.markdown(
                f'<div class="cp-advice" style="--accent:{accent}">'
                f"<b>{esc(advice_text)}</b><br>{esc(numbers)} {esc(detail)}</div>",
                unsafe_allow_html=True,
            )
            fig2, ax2 = new_axes(figsize=(5.2, 2.9))
            ax2.plot(
                [latest_ts, forecast_ts],
                [current, forecast],
                color=C_PURPLE,
                linewidth=1,
                linestyle=":",
                alpha=0.6,
                zorder=1,
            )
            ax2.scatter(
                [latest_ts],
                [current],
                s=90,
                color=C_BLUE,
                zorder=3,
                label=f"Latest recorded: {current:.1f}%",
            )
            ax2.scatter(
                [forecast_ts],
                [forecast],
                s=110,
                color=C_CYAN,
                marker="D",
                zorder=3,
                label=f"Forecast (target bin): {forecast:.1f}%",
            )
            ax2.axhline(HIGH_PCT, color=C_AMBER, linestyle="--", linewidth=1)
            ax2.set_ylim(0, 100)
            pad = pd.Timedelta(minutes=FORECAST_MINUTES * 0.35)
            ax2.set_xlim(latest_ts - pad, forecast_ts + pad)
            ax2.set_ylabel("CPU (%)", color=C_TEXT)
            ax2.set_xticks([latest_ts, forecast_ts])
            ax2.set_xticklabels(
                [
                    f"{fmt_ts(latest_ts, '%H:%M')}\nlatest",
                    f"{fmt_ts(forecast_ts, '%H:%M')}\ntarget bin",
                ]
            )
            finish_fig(fig2, ax2, ncol=1)
            st.pyplot(fig2)
            st.caption(
                "Only the latest recorded value and the model's forecast are shown. "
                "The dotted line is a visual guide, not intermediate predictions."
            )
            st.caption(
                "CPU-only recommendations are advisory. Check memory, network usage "
                "and application behaviour before making scaling decisions."
            )

    section("Utilization Patterns")
    heat_col, zone_col, stat_col = st.columns([3, 2, 2])

    with heat_col:
        box = panel(
            "Hourly CPU heatmap", "Mean CPU per hour of day across the chart period"
        )
        with box:
            if window.empty:
                st.caption("No data in the selected period.")
            else:
                hourly = window.set_index("timestamp")["value"].resample("1h").mean()
                grid = (
                    hourly.to_frame("cpu")
                    .assign(
                        day=lambda d: d.index.strftime("%m-%d"),
                        hour=lambda d: d.index.hour,
                    )
                    .pivot_table(index="day", columns="hour", values="cpu")
                    .reindex(columns=range(24))
                )
                fig3, ax3 = new_axes(figsize=(7, 3.4))
                ax3.grid(False)
                im = ax3.imshow(
                    grid.to_numpy(),
                    aspect="auto",
                    cmap=HEAT_CMAP,
                    vmin=0,
                    vmax=max(100.0, float(grid.max().max() or 0)),
                )
                ax3.set_yticks(range(len(grid.index)))
                ax3.set_yticklabels(list(grid.index), fontsize=8)
                ax3.set_xticks(range(0, 24, 3))
                ax3.set_xticklabels([f"{h:02d}h" for h in range(0, 24, 3)], fontsize=8)
                for spine in ax3.spines.values():
                    spine.set_visible(False)
                cbar = fig3.colorbar(im, ax=ax3, fraction=0.035, pad=0.02)
                cbar.ax.tick_params(colors=C_TEXT, labelsize=8)
                cbar.outline.set_visible(False)
                fig3.tight_layout()
                st.pyplot(fig3)

    with zone_col:
        box = panel("Time in each zone", "Share of measured readings")
        with box:
            if not zones:
                st.caption("No data in the selected period.")
            else:
                fig4, ax4 = new_axes(figsize=(3.6, 3.4))
                ax4.grid(False)
                for side in ("left", "bottom"):
                    ax4.spines[side].set_visible(False)
                order = ["NORMAL", "HIGH", "LOW"]
                sizes = [max(zones[k], 0.0) for k in order]
                ax4.pie(
                    sizes,
                    colors=[STATUS_COLORS[k] for k in order],
                    startangle=90,
                    counterclock=False,
                    wedgeprops={"width": 0.34, "edgecolor": C_PANEL, "linewidth": 2},
                )
                ax4.text(
                    0,
                    0.06,
                    f"{zones['NORMAL']:.0f}%",
                    ha="center",
                    va="center",
                    color=C_TITLE,
                    fontsize=18,
                    fontweight="bold",
                )
                ax4.text(0, -0.2, "normal", ha="center", color=C_TEXT, fontsize=9)
                fig4.tight_layout()
                st.pyplot(fig4)
                st.caption(
                    f"HIGH >= {HIGH_PCT}%: {zones['HIGH']:.1f}%  |  "
                    f"LOW < {LOW_PCT}%: {zones['LOW']:.1f}%"
                )

    with stat_col:
        box = panel("Window statistics", f"Last {days} day(s), measured CPU")
        with box:
            if window.empty:
                st.caption("No data in the selected period.")
            else:
                vals_w = window["value"]
                rows_html = "".join(
                    [
                        stat_row(
                            "Mean", float(vals_w.mean()), float(vals_w.mean()) / 100
                        ),
                        stat_row(
                            "95th percentile",
                            float(vals_w.quantile(0.95)),
                            float(vals_w.quantile(0.95)) / 100,
                        ),
                        stat_row(
                            "Peak", float(vals_w.max()), float(vals_w.max()) / 100
                        ),
                        stat_row(
                            "Minimum", float(vals_w.min()), float(vals_w.min()) / 100
                        ),
                    ]
                )
                st.markdown(
                    f'<div class="cp-stats">{rows_html}</div>', unsafe_allow_html=True
                )

    section("Data Context")
    if window.empty:
        chart_range = "Not available"
        chart_count = 0
    else:
        chart_count = len(window)
        chart_range = (
            f"{fmt_ts(window['timestamp'].iloc[0])} to "
            f"{fmt_ts(window['timestamp'].iloc[-1])}"
        )
    ctx_items = [
        ("Selected dataset", series),
        ("Active data source", source_used),
        ("Observations loaded", f"{len(df):,}"),
        ("Historical chart period", f"{days} day(s), {chart_count:,} obs"),
        ("Chart range", chart_range),
        ("Forecast model", f"{chosen_name} (models/{series}.joblib)"),
    ]
    st.markdown(
        '<div class="cp-chips">'
        + "".join(
            f'<div class="cp-ctx"><span>{esc(k)}</span>{esc(v)}</div>'
            for k, v in ctx_items
        )
        + "</div>",
        unsafe_allow_html=True,
    )

# ==========================================================================
# TAB 2 - Anomaly Analysis
# ==========================================================================
with tab_anomaly:
    st.markdown(
        '<div class="cp-note"><b>Retrospective anomaly detection:</b> flags are '
        "generated after actual observations become available. This is not a live "
        "alert.</div>",
        unsafe_allow_html=True,
    )

    preds, pred_error = None, None
    try:
        preds = load_predictions(MODEL_DIR / f"{series}_test_predictions.csv")
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        pred_error = str(exc)

    threshold_value = metrics.get("anomaly_threshold")
    try:
        threshold_value = float(threshold_value)
    except (TypeError, ValueError):
        threshold_value = None

    if preds is None or preds.empty:
        st.warning(
            f"Saved test predictions are unavailable for `{series}`. {pred_error or ''}"
        )
    else:
        total = len(preds)
        flagged = int(preds["retrospective_anomaly"].sum())
        pct = flagged / total * 100 if total else 0.0
        hits = preds[preds["retrospective_anomaly"]]
        if threshold_value is not None:
            recount = int((preds["abs_error"] > threshold_value).sum())
            if recount != flagged:
                st.warning(
                    f"Consistency check: the saved CSV flags {flagged} rows, but "
                    f"{recount} rows have an absolute error above the saved threshold "
                    f"({threshold_value:.2f} pts). Showing the CSV flags as saved."
                )
        if source_used == AWS_SOURCE:
            st.caption(
                "This tab always uses the saved NAB test predictions for the "
                "selected series, not the AWS demo data."
            )

        render_cards(
            [
                kpi_card(
                    "Anomaly threshold",
                    f"{threshold_value:.2f} pts"
                    if threshold_value is not None
                    else "n/a",
                    "Absolute error limit: mean + 3 std of validation errors",
                    accent="#a78bfa",
                    glyph="≥",
                ),
                kpi_card(
                    "Flagged observations",
                    f"{flagged:,}",
                    "Absolute error above the limit",
                    accent=C_RED,
                    delay=1,
                    glow=flagged > 0,
                    glyph="!",
                ),
                kpi_card(
                    "Total test observations",
                    f"{total:,}",
                    "Final 15% test period",
                    accent="#3b82f6",
                    delay=2,
                    visual=sparkline(preds["actual"].tolist(), "#60a5fa", "tot"),
                    glyph="Σ",
                ),
                kpi_card(
                    "Percentage flagged",
                    f"{pct:.2f}%",
                    "Flagged / total",
                    accent="#22d3ee",
                    delay=3,
                    visual=(
                        f'<div class="cp-ring-row">{ring(pct, C_RED, f"{pct:.2f}%", font_size=10)}'
                        f'<span class="cp-sub">{flagged:,} of {total:,}</span></div>'
                    ),
                    glyph="%",
                ),
            ]
        )

        section("Actual vs Predicted CPU")
        main_a, feed_a = st.columns([2, 1])
        with main_a:
            box = panel(
                "Test period with retrospective anomalies",
                "Red markers and bands show flagged observations",
            )
            with box:
                fig, ax = new_axes(figsize=(11, 4.6))
                step = preds["target_time"].diff().median()
                half = (step / 2) if pd.notna(step) else pd.Timedelta(minutes=2.5)
                for i, (t0, t1) in enumerate(flagged_runs(preds)):
                    if i >= 200:
                        break
                    ax.axvspan(
                        t0 - half, t1 + half, color=C_RED, alpha=0.16, linewidth=0
                    )
                ax.plot(
                    preds["target_time"],
                    preds["actual"],
                    color=C_CYAN,
                    linewidth=1.3,
                    label="Actual CPU",
                )
                ax.plot(
                    preds["target_time"],
                    preds["predicted"],
                    color=C_PURPLE,
                    linewidth=1.2,
                    linestyle="--",
                    label="Predicted CPU",
                )
                if not hits.empty:
                    ax.scatter(
                        hits["target_time"],
                        hits["actual"],
                        s=150,
                        color=C_RED,
                        alpha=0.12,
                        zorder=3,
                    )
                    ax.scatter(
                        hits["target_time"],
                        hits["actual"],
                        s=60,
                        color=C_RED,
                        alpha=0.3,
                        zorder=3,
                    )
                    ax.scatter(
                        hits["target_time"],
                        hits["actual"],
                        s=18,
                        color=C_RED,
                        zorder=4,
                        label=f"Retrospective anomaly ({len(hits)})",
                    )
                ax.set_ylim(bottom=0)
                ax.set_xlabel("Timestamp", color=C_TEXT)
                ax.set_ylabel("CPU utilization (%)", color=C_TEXT)
                time_axis(ax)
                finish_fig(fig, ax)
                st.pyplot(fig)

        with feed_a:
            box = panel(
                "Top flagged observations", "Largest forecast errors (retrospective)"
            )
            with box:
                if hits.empty:
                    st.caption("No observations were flagged in the test period.")
                else:
                    top = hits.sort_values("abs_error", ascending=False).head(6)
                    items = "".join(
                        '<div class="cp-alert"><div>'
                        f'<div class="cp-alert-time">{row.target_time:%Y-%m-%d %H:%M}</div>'
                        f'<div class="cp-alert-body">Actual {row.actual:.1f}% vs '
                        f"predicted {row.predicted:.1f}%</div></div>"
                        f'<div class="cp-badge">err {row.abs_error:.1f} pts</div></div>'
                        for row in top.itertuples()
                    )
                    st.markdown(
                        f'<div class="cp-feed">{items}</div>', unsafe_allow_html=True
                    )

        section("Anomaly Breakdown")
        hist_a, hour_a, mix_a = st.columns(3)

        with hist_a:
            box = panel(
                "Distribution of forecast errors", "Absolute error vs the threshold"
            )
            with box:
                fig5, ax5 = new_axes(figsize=(4.6, 3.3))
                ax5.hist(preds["abs_error"], bins=40, color=C_PURPLE, alpha=0.85)
                if threshold_value is not None:
                    ax5.axvline(
                        threshold_value,
                        color=C_RED,
                        linestyle="--",
                        linewidth=1.2,
                        label=f"Threshold {threshold_value:.2f}",
                    )
                    right = max(float(preds["abs_error"].max()), threshold_value)
                    ax5.axvspan(threshold_value, right, color=C_RED, alpha=0.15)
                ax5.set_xlabel("Absolute error (CPU pts)", color=C_TEXT)
                ax5.set_ylabel("Observations", color=C_TEXT)
                finish_fig(fig5, ax5)
                st.pyplot(fig5)

        with hour_a:
            box = panel("Flagged by hour of day", "When errors exceed the limit")
            with box:
                if hits.empty:
                    st.caption("No flagged observations to break down.")
                else:
                    by_hour = (
                        hits["target_time"]
                        .dt.hour.value_counts()
                        .reindex(range(24), fill_value=0)
                    )
                    fig6, ax6 = new_axes(figsize=(4.6, 3.3))
                    ax6.bar(
                        by_hour.index,
                        by_hour.values,
                        color=C_RED,
                        alpha=0.85,
                        width=0.7,
                    )
                    ax6.set_xticks(range(0, 24, 4))
                    ax6.set_xlabel("Hour of day", color=C_TEXT)
                    ax6.set_ylabel("Flagged", color=C_TEXT)
                    ax6.grid(axis="x", visible=False)
                    fig6.tight_layout()
                    st.pyplot(fig6)

        with mix_a:
            box = panel("Flagged vs normal", "Share of test observations")
            with box:
                fig7, ax7 = new_axes(figsize=(4.6, 3.3))
                ax7.grid(False)
                for side in ("left", "bottom"):
                    ax7.spines[side].set_visible(False)
                ax7.pie(
                    [max(total - flagged, 0), flagged] if flagged else [1],
                    colors=[C_BLUE, C_RED] if flagged else [C_BLUE],
                    startangle=90,
                    counterclock=False,
                    wedgeprops={"width": 0.34, "edgecolor": C_PANEL, "linewidth": 2},
                )
                ax7.text(
                    0,
                    0.05,
                    f"{pct:.2f}%",
                    ha="center",
                    va="center",
                    color=C_TITLE,
                    fontsize=16,
                    fontweight="bold",
                )
                ax7.text(0, -0.22, "flagged", ha="center", color=C_TEXT, fontsize=9)
                fig7.tight_layout()
                st.pyplot(fig7)

        if series == "ec2_cpu_utilization_77c1ca":
            st.info(
                "Known result for this series: the full NAB dataset contains one "
                "labelled anomaly window, and none overlaps the final test period. "
                "No labelled windows were available there, so recall cannot be "
                "calculated. This is not zero detection accuracy."
            )
            if (flagged, total) != (58, 603):
                st.warning(
                    f"Discrepancy: the saved CSV shows {flagged} flagged of {total}, "
                    "but the documented result is 58 of 603."
                )
        else:
            st.caption(
                "No labelled-anomaly evaluation is shown for this series; flags "
                "are error-based and unlabelled."
            )

# ==========================================================================
# TAB 3 - Model Intelligence
# ==========================================================================
with tab_models:
    wf = metrics.get("walk_forward_mean_MAE")
    test = metrics.get("test")

    bench, bench_error = None, None
    try:
        bench = load_benchmark(BENCHMARK_CSV)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        bench_error = str(exc)
    benchmark_best = None
    if bench is not None and "best" in bench.columns:
        match = bench.loc[bench["dataset"] == series, "best"]
        if not match.empty:
            benchmark_best = str(match.iloc[0])

    section("Model selection (development set)")
    st.caption(
        "Walk-forward MAE is measured on the development data only (first 85%) and "
        "is used to choose the model. It is separate from the final 15% test evaluation."
    )
    if not isinstance(wf, dict) or not wf:
        st.warning(
            "No walk-forward MAE values are stored in this series' metrics file."
        )
    else:
        keys = [k for k in wf if isinstance(wf[k], (int, float))]
        vals = [float(wf[k]) for k in keys]
        labels = [model_label(k) for k in keys]
        colors = [
            C_CYAN if k == chosen_key else (C_PURPLE if k == "persistence" else C_BLUE)
            for k in keys
        ]
        left_m, right_m = st.columns([3, 2])
        with left_m:
            box = panel("Walk-forward mean MAE", f"Series {series} (lower is better)")
            with box:
                fig, ax = new_axes(figsize=(8.5, 3.6))
                bars = ax.bar(labels, vals, color=colors, width=0.55)
                for bar, v in zip(bars, vals):
                    ax.annotate(
                        f"{v:.3f}",
                        (bar.get_x() + bar.get_width() / 2, v),
                        ha="center",
                        va="bottom",
                        color=C_TEXT,
                        fontsize=9,
                        xytext=(0, 3),
                        textcoords="offset points",
                    )
                ax.set_ylabel("MAE (CPU %)", color=C_TEXT)
                ax.grid(axis="x", visible=False)
                ax.margins(y=0.15)
                fig.tight_layout()
                st.pyplot(fig)
        with right_m:
            box = panel("Model performance table", "Selected model highlighted below")
            with box:
                table = pd.DataFrame(
                    {
                        "Model": labels,
                        "Walk-forward MAE": [round(v, 3) for v in vals],
                        "Role": [
                            "Selected ML model"
                            if k == chosen_key
                            else ("Baseline" if k == "persistence" else "Candidate")
                            for k in keys
                        ],
                    }
                )
                st.dataframe(table, hide_index=True)
                st.markdown(
                    f'Selected model: <span class="cp-selected">{esc(chosen_name)}</span>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    "The selected model is the best ML candidate by walk-forward MAE."
                )
        for text in selection_notes(metrics, chosen_key, benchmark_best):
            note(text)

    section("Final test evaluation (held-out 15%)")
    if not isinstance(test, dict) or not test:
        st.warning("No final test metrics are stored for this series.")
    else:
        rows = [
            {
                "Model": model_label(key),
                "MAE": v.get("MAE"),
                "RMSE": v.get("RMSE"),
                "R²": v.get("R2"),
            }
            for key, v in test.items()
            if isinstance(v, dict)
        ]
        if rows:
            test_df = pd.DataFrame(rows).round(3)
            t_left, t_right = st.columns([2, 3])
            with t_left:
                box = panel("Test metrics", "Exactly as saved in the metrics file")
                with box:
                    st.dataframe(test_df, hide_index=True)
                    st.caption(
                        "R² below 0 means the model fits worse than predicting the "
                        "test mean."
                    )
            with t_right:
                box = panel("MAE and RMSE", "Persistence vs the selected model")
                with box:
                    fig8, ax8 = new_axes(figsize=(7.5, 3.2))
                    metric_names = ["MAE", "RMSE"]
                    width = 0.8 / max(len(rows), 1)
                    palette = [C_PURPLE, C_CYAN, C_BLUE, C_GREEN]
                    for i, row in enumerate(rows):
                        xs = [j + i * width for j in range(len(metric_names))]
                        ys = [
                            float(row[m]) if isinstance(row[m], (int, float)) else 0.0
                            for m in metric_names
                        ]
                        bars = ax8.bar(
                            xs,
                            ys,
                            width=width * 0.9,
                            color=palette[i % 4],
                            label=row["Model"],
                        )
                        for b, y in zip(bars, ys):
                            ax8.annotate(
                                f"{y:.1f}",
                                (b.get_x() + b.get_width() / 2, y),
                                ha="center",
                                va="bottom",
                                color=C_TEXT,
                                fontsize=8,
                                xytext=(0, 2),
                                textcoords="offset points",
                            )
                    ax8.set_xticks(
                        [
                            j + width * (len(rows) - 1) / 2
                            for j in range(len(metric_names))
                        ]
                    )
                    ax8.set_xticklabels(metric_names)
                    ax8.grid(axis="x", visible=False)
                    ax8.margins(y=0.18)
                    finish_fig(fig8, ax8)
                    st.pyplot(fig8)
        for text in performance_notes(metrics, chosen_key):
            note(text, warn=True)
        val_mae_m = metrics.get("val_MAE")
        if isinstance(val_mae_m, (int, float)):
            st.caption(f"Validation MAE of the selected model: {val_mae_m:.3f} pts")

    section("Multi-series benchmark")
    if bench is None:
        st.warning(
            f"Benchmark file `models/benchmark_walkforward.csv` unavailable: {bench_error}"
        )

    if bench is not None and not bench.empty:
        n_total = len(bench)
        n_wins = int(bench["ml_beats"].sum())
        render_cards(
            [
                kpi_card(
                    "Datasets benchmarked",
                    f"{n_total}",
                    "From the benchmark CSV",
                    accent="#3b82f6",
                    glyph="▦",
                ),
                kpi_card(
                    "ML beats Persistence",
                    f"{n_wins} of {n_total}",
                    "Best ML MAE below Persistence MAE",
                    accent="#22d3ee",
                    delay=1,
                    glow=True,
                    visual=(
                        f'<div class="cp-ring-row">'
                        f"{ring(n_wins / n_total * 100, C_CYAN, f'{n_wins}/{n_total}')}"
                        '<span class="cp-sub">datasets</span></div>'
                    ),
                    glyph="✓",
                ),
            ]
        )
        if (n_wins, n_total) != (EXPECTED_BENCHMARK_WINS, EXPECTED_BENCHMARK_TOTAL):
            st.warning(
                f"Discrepancy: the CSV gives {n_wins} of {n_total}, but the "
                f"documented Day 9 result is {EXPECTED_BENCHMARK_WINS} of "
                f"{EXPECTED_BENCHMARK_TOTAL}."
            )
        if "csv_beats" in bench.columns and int(bench["csv_beats"].sum()) != n_wins:
            st.warning(
                "The `beats_persistence` column disagrees with the MAE values; "
                "the count above is recomputed from the MAE columns."
            )

        b_left, b_right = st.columns([3, 2])
        with b_left:
            box = panel(
                "Persistence vs ML per dataset",
                "Best ML MAE relative to Persistence within each dataset",
            )
            with box:
                ordered = bench.dropna(subset=["change_pct"]).sort_values("change_pct")
                if ordered.empty:
                    st.caption(
                        "No dataset has a usable Persistence MAE to compare with."
                    )
                else:
                    fig9, ax9 = new_axes(figsize=(8, 3.9))
                    ax9.barh(
                        [
                            d.replace("ec2_cpu_utilization_", "")
                            for d in ordered["dataset"]
                        ],
                        ordered["change_pct"],
                        color=[
                            C_CYAN if v < 0 else C_AMBER for v in ordered["change_pct"]
                        ],
                        height=0.6,
                    )
                    ax9.axvline(0, color=C_TEXT, linewidth=0.8)
                    ax9.set_xlabel(
                        "% change in MAE (negative = ML better)", color=C_TEXT
                    )
                    ax9.grid(axis="y", visible=False)
                    fig9.tight_layout()
                    st.pyplot(fig9)
                    skipped = len(bench) - len(ordered)
                    if skipped:
                        st.caption(
                            f"{skipped} dataset(s) not drawn: Persistence MAE is zero "
                            "or missing, so a percentage change is undefined."
                        )
        with b_right:
            box = panel("Best model per dataset", "From the benchmark results")
            with box:
                best_col = (
                    bench["best"] if "best" in bench.columns else bench["best_ml"]
                )
                chips = "".join(
                    f'<div class="cp-ctx ids"><span>{esc(d.replace("ec2_cpu_utilization_", ""))}</span>'
                    f"{esc(model_label(b))}</div>"
                    for d, b in zip(bench["dataset"], best_col)
                )
                st.markdown(
                    f'<div class="cp-chips">{chips}</div>', unsafe_allow_html=True
                )

        show = bench[["dataset", "persistence", *ML_KEYS]].copy()
        if "seasonal" in bench.columns:
            show["seasonal"] = bench["seasonal"].map(
                lambda v: "N/A" if pd.isna(v) else f"{v:.3f}"
            )
        show["Best model"] = (
            bench["best"].map(model_label)
            if "best" in bench.columns
            else bench["best_ml"].map(model_label)
        )
        show["Best ML vs Persistence"] = bench["change_pct"].map(
            lambda v: "N/A" if pd.isna(v) else f"{v:+.1f}%"
        )
        show["ML beats?"] = bench["ml_beats"].map({True: "Yes", False: "No"})
        show = show.rename(
            columns={k: model_label(k) for k in ["persistence", *ML_KEYS, "seasonal"]}
        )
        show = show.rename(columns={"dataset": "Dataset"})
        st.dataframe(show, hide_index=True)
        st.caption(
            f"{n_wins} of {n_total} is a count of datasets where ML beat Persistence, "
            "not a forecasting accuracy. MAE is compared only within each dataset, "
            "because CPU scales differ between datasets."
        )

st.divider()
st.caption(
    "Data source: historical NAB benchmark CPU series (not live monitoring) unless the "
    "AWS demo is shown above. Models were trained and evaluated on NAB data. CloudPulse "
    "is advisory-only and never changes AWS resources."
)
