# ⬡ TERMINAL — Sports Betting & Markets Dashboard

A **Bloomberg-terminal-style** Streamlit dashboard combining live sports betting analytics, stock market technicals, portfolio & ROI tracking, and AI-powered insights via Claude.

```
██████╗ ███████╗██████╗ ███╗   ███╗██╗███╗   ██╗ █████╗ ██╗
╚═██╔═╝ ██╔════╝██╔══██╗████╗ ████║██║████╗  ██║██╔══██╗██║
  ██║   █████╗  ██████╔╝██╔████╔██║██║██╔██╗ ██║███████║██║
  ██║   ██╔══╝  ██╔══██╗██║╚██╔╝██║██║██║╚██╗██║██╔══██║██║
  ██║   ███████╗██║  ██║██║ ╚═╝ ██║██║██║ ╚████║██║  ██║███████╗
  ╚═╝   ╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝╚══════╝
```

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)

---

## Tabs

| Tab | Description |
|-----|-------------|
| **◎ OVERVIEW** | Live ticker strip, arbitrage alerts, at-a-glance metrics across all sports & stocks |
| **⚡ ODDS BOARD** | Full odds feed with per-sport filtering, odds movement, arbitrage scanner, auto-refresh |
| **◈ EQUITIES** | Candlestick + Bollinger Bands, RSI, MACD, volume analysis — all interactive Plotly charts |
| **▤ PORTFOLIO** | Track stock positions with live P&L, allocation donut chart, add/remove positions |
| **▥ ROI TRACKER** | Log bets, settle them, track cumulative P&L, win rate, ROI%, and Kelly sizing |
| **◉ AI TERMINAL** | Claude-powered analysis: daily briefs, odds analysis, equity analysis, free-form Q&A, edge calculator |

---

## Architecture

```
sports-stock-dashboard/
├── .streamlit/
│   └── config.toml          # Forced dark theme + monospace font
├── app.py                    # Main entry — all 6 tabs, CSS, auto-refresh
├── config.py                 # API keys, colour palette, Plotly template, constants
├── requirements.txt
├── .env.example
├── .gitignore
├── modules/
│   ├── sports_betting.py     # Odds fetch (cached), arbitrage, edge/Kelly, ROI tracker
│   ├── stock_analysis.py     # yfinance (cached), indicators, terminal charts, portfolio
│   └── ai_insights.py        # Claude API prompts for all analysis modes
└── utils/
    └── helpers.py            # Formatters, colour helpers, sparkline SVG
```

### Performance optimisations

- `@st.cache_data(ttl=55)` on odds (supports 60s auto-refresh without redundant API calls)
- `@st.cache_data(ttl=240)` on stock data (4-minute cache for OHLCV)
- `@st.cache_data(ttl=3600)` on stock info (rarely changes)
- Session-state-backed portfolio & bet log (persist across tab switches)
- Lazy chart rendering — charts only build for the selected ticker

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/<you>/sports-stock-dashboard.git
cd sports-stock-dashboard

# 2. Virtual env
python -m venv venv && source venv/bin/activate

# 3. Install
pip install -r requirements.txt

# 4. API keys
cp .env.example .env
# Edit .env with your keys

# 5. Launch
streamlit run app.py
```

### API Keys

| Key | Source | Cost |
|-----|--------|------|
| `ODDS_API_KEY` | [the-odds-api.com](https://the-odds-api.com) | Free: 500 req/mo |
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) | Pay-per-use |

Both are **optional** — each section degrades gracefully if its key is missing.

---

## GitHub Setup (from scratch)

```bash
cd sports-stock-dashboard
git init
git add .
git commit -m "v2: trading terminal dashboard"

# GitHub CLI
gh repo create sports-stock-dashboard --public --source=. --push

# Or manual
git remote add origin https://github.com/<you>/sports-stock-dashboard.git
git branch -M main
git push -u origin main
```

---

## Deploy to Streamlit Cloud

1. Push to GitHub
2. [share.streamlit.io](https://share.streamlit.io) → New app → select `app.py`
3. Settings → Secrets:
   ```toml
   ODDS_API_KEY = "..."
   ANTHROPIC_API_KEY = "..."
   ```

---

## Daily Pipeline (Automated)

The `pipeline/` module runs independently of Streamlit — pull data, analyse, generate Claude reports, and save JSON.

### Run manually

```bash
# Full run (odds + stocks + Claude report)
python -m pipeline.daily_runner

# Stocks only (no API key needed for odds)
python -m pipeline.daily_runner --no-odds --no-report

# Custom tickers + sports
python -m pipeline.daily_runner --tickers AAPL TSLA NVDA --sports basketball_nba american_football_nfl

# Multiple markets
python -m pipeline.daily_runner --markets h2h,spreads,totals

# Verbose + log to file
python -m pipeline.daily_runner -v --log-dir ./logs
```

### Schedule with cron

```bash
# Daily at 8am UTC
0 8 * * * cd /path/to/sports-stock-dashboard && venv/bin/python -m pipeline.daily_runner >> logs/cron.log 2>&1
```

### Schedule with GitHub Actions

The included `.github/workflows/daily_pipeline.yml` runs the pipeline daily at 08:00 UTC and commits results to the repo. Add your API keys as GitHub Secrets (`ODDS_API_KEY`, `ANTHROPIC_API_KEY`).

### Pipeline outputs (saved to `data/`)

| File | Contents |
|------|----------|
| `analysis_latest.json` | Full analysis: arbs, odds movement, vig, stock stats, signals |
| `report_latest.json` | Claude-generated daily briefing (markdown) |
| `odds_raw_latest.json` | Raw odds records for dashboard consumption |
| `history.json` | Rolling 30-day history for trend charts |
| `report_YYYY-MM-DD.md` | Human-readable daily report |

### Load in the dashboard

```python
from pipeline.dashboard_loader import load_latest_data
data = load_latest_data()
# data["analysis"], data["report"], data["history"], data["stale"]
```

---

## Customisation

Edit `config.py` to change:
- `SPORTS_LIST` — which sports appear in the sidebar
- `DEFAULT_TICKERS` — initial stock watchlist
- `COLORS` — full terminal colour palette
- `PLOTLY_LAYOUT` — shared Plotly chart style
- `ODDS_REFRESH_INTERVAL` — auto-refresh default

---

## Disclaimer

For **educational and informational purposes only**. Not financial or gambling advice. Never risk more than you can afford to lose.

---

## License

MIT
