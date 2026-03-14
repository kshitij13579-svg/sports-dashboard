"""
utils/helpers.py — Formatters and terminal-style display helpers.
"""

from __future__ import annotations
from datetime import datetime


def fmt_pct(v: float, decimals: int = 2) -> str:
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.{decimals}f}%"


def pnl_color(v: float) -> str:
    """Return terminal CSS colour for a P&L number."""
    if v > 0:
        return "#00d4aa"
    if v < 0:
        return "#ff4757"
    return "#94a3b8"


def rsi_label(rsi: float | None) -> str:
    if rsi is None:
        return "—"
    if rsi >= 70:
        return f"▲ {rsi:.0f}  OVERBOUGHT"
    if rsi <= 30:
        return f"▼ {rsi:.0f}  OVERSOLD"
    return f"● {rsi:.0f}  NEUTRAL"


def utc_fmt(utc_str: str) -> str:
    try:
        dt = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b  %H:%M")
    except Exception:
        return utc_str


def sparkline_html(values: list[float], color: str = "#00d4aa", w: int = 80, h: int = 20) -> str:
    """Inline SVG sparkline for embedding in st.markdown."""
    if not values or len(values) < 2:
        return ""
    mn, mx = min(values), max(values)
    rng = mx - mn or 1
    pts = " ".join(
        f"{i * w / (len(values) - 1)},{h - (v - mn) / rng * h}"
        for i, v in enumerate(values)
    )
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<polyline fill="none" stroke="{color}" stroke-width="1.5" '
        f'points="{pts}"/></svg>'
    )
