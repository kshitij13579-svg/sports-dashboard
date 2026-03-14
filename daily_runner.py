#!/usr/bin/env python3
"""
pipeline/daily_runner.py
════════════════════════
Daily automation script. Runs independently of Streamlit.

Usage:
    python -m pipeline.daily_runner                  # default config
    python -m pipeline.daily_runner --tickers AAPL MSFT NVDA
    python -m pipeline.daily_runner --sports nba nfl --markets h2h
    python -m pipeline.daily_runner --output-dir ./data --no-report

Schedule with cron:
    0 8 * * * cd /path/to/sports-stock-dashboard && /path/to/venv/bin/python -m pipeline.daily_runner >> logs/daily.log 2>&1

Or with systemd timer, Windows Task Scheduler, Airflow, GitHub Actions, etc.
"""

from __future__ import annotations
import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime, timezone

# ── Ensure project root is on sys.path ───────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from config import (
    ODDS_API_KEY, ANTHROPIC_API_KEY, SPORTS_LIST,
    DEFAULT_TICKERS, CLAUDE_MODEL,
)
from pipeline.collectors import collect_all_odds, collect_all_stocks
from pipeline.analysis import build_analysis
from pipeline.report_generator import generate_report


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  LOGGING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def setup_logging(verbose: bool = False, log_dir: Path | None = None):
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s  %(levelname)-7s  %(name)s  %(message)s"
    datefmt = "%H:%M:%S"

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        fh = logging.FileHandler(log_dir / f"pipeline_{today}.log")
        fh.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        handlers.append(fh)

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  JSON OUTPUT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def save_json(data: dict, output_dir: Path, filename: str) -> Path:
    """Save JSON with today's timestamp. Also update a 'latest' symlink."""
    output_dir.mkdir(parents=True, exist_ok=True)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dated_path = output_dir / f"{filename}_{today}.json"
    latest_path = output_dir / f"{filename}_latest.json"

    with open(dated_path, "w") as f:
        json.dump(data, f, indent=2, default=str)

    # Also write the latest copy (overwrite)
    with open(latest_path, "w") as f:
        json.dump(data, f, indent=2, default=str)

    return dated_path


def save_report_markdown(report_text: str, output_dir: Path) -> Path:
    """Save the Claude report as a readable .md file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = output_dir / f"report_{today}.md"
    with open(path, "w") as f:
        f.write(report_text)
    return path


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HISTORY MANAGEMENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def append_to_history(new_entry: dict, output_dir: Path, max_days: int = 30):
    """
    Maintain a rolling history JSON that the dashboard can use for
    trend charts (arb count over time, ROI progression, etc.).
    """
    hist_path = output_dir / "history.json"

    if hist_path.exists():
        with open(hist_path) as f:
            history = json.load(f)
    else:
        history = []

    history.append(new_entry)

    # Trim to max_days
    if len(history) > max_days:
        history = history[-max_days:]

    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2, default=str)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MAIN PIPELINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run_pipeline(
    sports: dict[str, str] | None = None,
    tickers: list[str] | None = None,
    markets: str = "h2h",
    stock_period: str = "6mo",
    output_dir: Path = PROJECT_ROOT / "data",
    skip_report: bool = False,
    skip_odds: bool = False,
    skip_stocks: bool = False,
) -> dict:
    """
    Execute the full daily pipeline:
    1. Collect odds
    2. Collect stocks
    3. Run analysis
    4. Generate Claude report
    5. Save JSON outputs
    """
    log = logging.getLogger("pipeline.runner")
    start = time.time()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    log.info("━" * 64)
    log.info(f"  ⬡  DAILY PIPELINE — {today}")
    log.info("━" * 64)

    sports = sports or SPORTS_LIST
    tickers = tickers or DEFAULT_TICKERS

    import pandas as pd

    # ── Step 1: Collect odds ─────────────────────────────────────────
    if skip_odds:
        log.info("[1/5] Odds collection SKIPPED")
        odds_df, odds_meta = pd.DataFrame(), {"skipped": True}
    else:
        log.info("[1/5] Collecting sports betting odds …")
        odds_df, odds_meta = collect_all_odds(sports, ODDS_API_KEY, markets)

    # ── Step 2: Collect stocks ───────────────────────────────────────
    if skip_stocks:
        log.info("[2/5] Stock collection SKIPPED")
        stocks, stock_meta = [], {"skipped": True}
    else:
        log.info("[2/5] Collecting stock market data …")
        stocks, stock_meta = collect_all_stocks(tickers, stock_period)

    # ── Step 3: Run analysis ─────────────────────────────────────────
    log.info("[3/5] Running analysis …")
    analysis = build_analysis(odds_df, odds_meta, stocks, stock_meta)

    # ── Step 4: Generate Claude report ───────────────────────────────
    if skip_report:
        log.info("[4/5] Claude report SKIPPED")
        report = {"status": "skipped"}
    else:
        log.info("[4/5] Generating Claude report …")
        report = generate_report(analysis, ANTHROPIC_API_KEY, CLAUDE_MODEL)
        log.info(f"  Report status: {report.get('status')}")

    # ── Step 5: Save outputs ─────────────────────────────────────────
    log.info("[5/5] Saving outputs …")

    # Main analysis JSON (consumed by the Streamlit dashboard)
    p1 = save_json(analysis, output_dir, "analysis")
    log.info(f"  → {p1}")

    # Report JSON (includes full markdown text)
    p2 = save_json(report, output_dir, "report")
    log.info(f"  → {p2}")

    # Report as readable markdown
    if report.get("full_report"):
        p3 = save_report_markdown(report["full_report"], output_dir)
        log.info(f"  → {p3}")

    # Odds snapshot (raw DataFrame as records for dashboard)
    if not odds_df.empty:
        odds_records = odds_df.to_dict(orient="records")
        p4 = save_json({"odds": odds_records}, output_dir, "odds_raw")
        log.info(f"  → {p4}")

    # History entry for trend tracking
    history_entry = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "events": odds_meta.get("total_events", 0),
        "lines": odds_meta.get("total_lines", 0),
        "arb_count": analysis.get("arbitrage", {}).get("count", 0),
        "arb_profit": analysis.get("arbitrage", {}).get("total_potential_profit", 0),
        "avg_vig": analysis.get("vig_analysis", {}).get("avg_vig", 0),
        "tickers_ok": stock_meta.get("successes", 0),
        "report_status": report.get("status", "unknown"),
    }
    append_to_history(history_entry, output_dir)
    log.info(f"  → {output_dir / 'history.json'} (appended)")

    elapsed = round(time.time() - start, 1)
    log.info("")
    log.info("━" * 64)
    log.info(f"  ✅  Pipeline complete in {elapsed}s")
    log.info(f"  Events: {odds_meta.get('total_events', 0)}")
    log.info(f"  Arbs: {analysis.get('arbitrage', {}).get('count', 0)}")
    log.info(f"  Stocks: {stock_meta.get('successes', 0)}/{len(tickers)}")
    log.info(f"  Report: {report.get('status', 'N/A')}")
    log.info("━" * 64)

    return {
        "elapsed_seconds": elapsed,
        "analysis": analysis,
        "report": report,
        "output_dir": str(output_dir),
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CLI ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    parser = argparse.ArgumentParser(
        description="Daily sports betting & markets pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m pipeline.daily_runner
  python -m pipeline.daily_runner --tickers AAPL TSLA --sports basketball_nba
  python -m pipeline.daily_runner --no-report --output-dir ./data
  python -m pipeline.daily_runner --markets h2h,spreads,totals -v

Schedule with cron (daily at 8am UTC):
  0 8 * * * cd /path/to/project && venv/bin/python -m pipeline.daily_runner
""",
    )
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help=f"Stock tickers (default: {DEFAULT_TICKERS})",
    )
    parser.add_argument(
        "--sports", nargs="+", default=None,
        help="Sport keys from The Odds API (default: all configured)",
    )
    parser.add_argument(
        "--markets", default="h2h",
        help="Comma-separated markets: h2h, spreads, totals (default: h2h)",
    )
    parser.add_argument(
        "--period", default="6mo",
        help="Stock history period (default: 6mo)",
    )
    parser.add_argument(
        "--output-dir", default=str(PROJECT_ROOT / "data"),
        help="Output directory for JSON files (default: ./data)",
    )
    parser.add_argument(
        "--no-report", action="store_true",
        help="Skip Claude AI report generation",
    )
    parser.add_argument(
        "--no-odds", action="store_true",
        help="Skip odds collection",
    )
    parser.add_argument(
        "--no-stocks", action="store_true",
        help="Skip stock collection",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--log-dir", default=None,
        help="Directory for log files (default: console only)",
    )

    args = parser.parse_args()

    # Logging
    log_dir = Path(args.log_dir) if args.log_dir else None
    setup_logging(verbose=args.verbose, log_dir=log_dir)

    # Resolve sports argument
    sports = None
    if args.sports:
        sports = {k: SPORTS_LIST.get(k, k) for k in args.sports if k in SPORTS_LIST}
        if not sports:
            # Try matching by label
            label_to_key = {v.lower(): k for k, v in SPORTS_LIST.items()}
            sports = {label_to_key[s.lower()]: s for s in args.sports if s.lower() in label_to_key}
        if not sports:
            logging.error(f"No valid sports found. Available: {list(SPORTS_LIST.keys())}")
            sys.exit(1)

    # Run
    result = run_pipeline(
        sports=sports,
        tickers=args.tickers,
        markets=args.markets,
        stock_period=args.period,
        output_dir=Path(args.output_dir),
        skip_report=args.no_report,
        skip_odds=args.no_odds,
        skip_stocks=args.no_stocks,
    )

    # Print report to stdout if it was generated
    report = result.get("report", {})
    if report.get("full_report") and report.get("status") != "skipped":
        print("\n" + "═" * 64)
        print("  DAILY REPORT")
        print("═" * 64 + "\n")
        print(report["full_report"])


if __name__ == "__main__":
    main()
