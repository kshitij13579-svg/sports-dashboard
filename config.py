"""
config.py — Central configuration & terminal colour palette.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ─────────────────────────────────────────────────────────
ODDS_API_KEY: str = os.getenv("ODDS_API_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

# ── The Odds API ─────────────────────────────────────────────────────
ODDS_BASE_URL = "https://api.the-odds-api.com/v4"
DEFAULT_REGIONS = "us,eu,uk,au"
DEFAULT_MARKETS = "h2h,spreads,totals"
DEFAULT_ODDS_FORMAT = "decimal"

SPORTS_LIST: dict[str, str] = {
    "american_football_nfl": "NFL",
    "basketball_nba": "NBA",
    "soccer_epl": "EPL",
    "icehockey_nhl": "NHL",
    "baseball_mlb": "MLB",
    "mma_mixed_martial_arts": "MMA",
    "soccer_uefa_champs_league": "UCL",
    "soccer_spain_la_liga": "La Liga",
    "tennis_atp_french_open": "Tennis ATP",
    "basketball_euroleague": "Euroleague",
}

# ── Stock defaults ───────────────────────────────────────────────────
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA"]
DEFAULT_PERIOD = "6mo"
DEFAULT_INTERVAL = "1d"

# ── Claude ───────────────────────────────────────────────────────────
CLAUDE_MODEL = "claude-sonnet-4-20250514"

# ── Terminal colour palette (reused in Plotly, CSS, etc.) ────────────
COLORS = {
    "bg":           "#0a0e17",
    "surface":      "#111827",
    "surface_alt":  "#1a2332",
    "border":       "#1e293b",
    "border_light": "#334155",
    "text":         "#e2e8f0",
    "text_dim":     "#94a3b8",
    "text_muted":   "#64748b",
    "accent":       "#00d4aa",
    "accent_dim":   "#00d4aa88",
    "profit":       "#00d4aa",
    "loss":         "#ff4757",
    "warn":         "#f59e0b",
    "info":         "#3b82f6",
    "candle_up":    "#00d4aa",
    "candle_down":  "#ff4757",
    "grid":         "#1e293b",
}

# ── Plotly template ──────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor=COLORS["bg"],
    plot_bgcolor=COLORS["bg"],
    font=dict(family="JetBrains Mono, Fira Code, monospace", color=COLORS["text"], size=11),
    margin=dict(l=50, r=20, t=36, b=30),
    xaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    yaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"]),
    legend=dict(
        orientation="h", y=1.05, x=0,
        bgcolor="rgba(0,0,0,0)", font=dict(size=10),
    ),
)

# ── Auto-refresh intervals (seconds) ────────────────────────────────
ODDS_REFRESH_INTERVAL = 60
STOCK_REFRESH_INTERVAL = 300
