"""
pipeline/collectors.py
──────────────────────
Standalone data collectors for odds and stocks.
No Streamlit dependency — safe for cron / CLI usage.
"""

from __future__ import annotations
import time
import logging
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger("pipeline.collectors")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ODDS COLLECTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def fetch_odds_raw(
    sport_key: str,
    api_key: str,
    base_url: str = "https://api.the-odds-api.com/v4",
    regions: str = "us,eu,uk,au",
    markets: str = "h2h",
    odds_format: str = "decimal",
    retries: int = 3,
    backoff: float = 2.0,
) -> list[dict]:
    """
    Fetch odds for a single sport with retry + exponential backoff.
    Returns raw API JSON list.
    """
    url = f"{base_url}/sports/{sport_key}/odds"
    params = {
        "apiKey": api_key,
        "regions": regions,
        "markets": markets,
        "oddsFormat": odds_format,
    }

    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=15)

            # Rate-limit handling
            remaining = resp.headers.get("x-requests-remaining")
            if remaining is not None:
                log.info(f"  [{sport_key}] API quota remaining: {remaining}")

            resp.raise_for_status()
            data = resp.json()
            log.info(f"  [{sport_key}] Fetched {len(data)} events")
            return data

        except requests.exceptions.HTTPError as e:
            if resp.status_code == 429:
                wait = backoff ** attempt
                log.warning(f"  [{sport_key}] Rate limited. Waiting {wait:.0f}s (attempt {attempt}/{retries})")
                time.sleep(wait)
            elif resp.status_code == 401:
                log.error(f"  [{sport_key}] Invalid API key")
                return []
            else:
                log.error(f"  [{sport_key}] HTTP {resp.status_code}: {e}")
                if attempt < retries:
                    time.sleep(backoff ** attempt)
        except requests.exceptions.RequestException as e:
            log.error(f"  [{sport_key}] Request failed: {e}")
            if attempt < retries:
                time.sleep(backoff ** attempt)

    log.error(f"  [{sport_key}] All {retries} attempts exhausted")
    return []


def collect_all_odds(
    sports: dict[str, str],
    api_key: str,
    markets: str = "h2h",
) -> tuple[pd.DataFrame, dict]:
    """
    Iterate all sports, fetch odds, parse into a unified DataFrame.
    Returns (odds_df, metadata_dict).
    """
    if not api_key:
        log.error("ODDS_API_KEY is not set — skipping odds collection")
        return pd.DataFrame(), {"error": "missing_api_key"}

    all_raw: list[dict] = []
    sport_counts: dict[str, int] = {}

    for sport_key, label in sports.items():
        log.info(f"Fetching odds: {label} ({sport_key})")
        raw = fetch_odds_raw(sport_key, api_key, markets=markets)
        all_raw.extend(raw)
        sport_counts[label] = len(raw)
        time.sleep(0.3)  # Gentle rate limiting

    if not all_raw:
        return pd.DataFrame(), {"sport_counts": sport_counts, "total_events": 0}

    # Parse into DataFrame
    rows = []
    for ev in all_raw:
        base = dict(
            event_id=ev.get("id", ""),
            sport=ev.get("sport_title", ""),
            sport_key=ev.get("sport_key", ""),
            home=ev.get("home_team", ""),
            away=ev.get("away_team", ""),
            commence=ev.get("commence_time", ""),
        )
        for bm in ev.get("bookmakers", []):
            bk = bm.get("title", "")
            last_update = bm.get("last_update", "")
            for mkt in bm.get("markets", []):
                mkt_key = mkt.get("key", "")
                for oc in mkt.get("outcomes", []):
                    price = oc.get("price", 0)
                    rows.append({
                        **base,
                        "bookmaker": bk,
                        "last_update": last_update,
                        "market": mkt_key,
                        "outcome": oc.get("name", ""),
                        "point": oc.get("point"),
                        "odds": price,
                        "impl_prob": round(1 / price, 4) if price > 0 else 0,
                    })

    df = pd.DataFrame(rows)
    meta = {
        "sport_counts": sport_counts,
        "total_events": df["event_id"].nunique(),
        "total_lines": len(df),
        "bookmakers": sorted(df["bookmaker"].unique().tolist()),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    log.info(f"Odds collection complete: {meta['total_events']} events, {meta['total_lines']} lines")
    return df, meta


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STOCK COLLECTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _compute_rsi(series: pd.Series, n: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/n, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/n, min_periods=n).mean()
    return 100 - 100 / (1 + gain / loss)


def fetch_single_stock(
    ticker: str,
    period: str = "6mo",
    interval: str = "1d",
) -> dict[str, Any]:
    """
    Fetch OHLCV data + compute indicators for a single ticker.
    Returns a dict with 'stats' and 'history' (last 60 rows as records).
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)

        if df.empty:
            log.warning(f"  [{ticker}] No data returned")
            return {"ticker": ticker, "error": "no_data"}

        # Indicators
        c = df["Close"]
        df["SMA_20"]  = c.rolling(20).mean()
        df["SMA_50"]  = c.rolling(50).mean()
        df["SMA_200"] = c.rolling(200).mean()
        df["EMA_12"]  = c.ewm(span=12, adjust=False).mean()
        df["EMA_26"]  = c.ewm(span=26, adjust=False).mean()
        df["MACD"]    = df["EMA_12"] - df["EMA_26"]
        df["Signal"]  = df["MACD"].ewm(span=9, adjust=False).mean()
        df["RSI"]     = _compute_rsi(c, 14)
        df["Vol_SMA"] = df["Volume"].rolling(20).mean()
        df["Vol_Rat"] = df["Volume"] / df["Vol_SMA"]

        # Bollinger Bands
        std = c.rolling(20).std()
        df["BB_Upper"] = df["SMA_20"] + 2 * std
        df["BB_Lower"] = df["SMA_20"] - 2 * std

        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
        chg_pct = round((latest["Close"] - prev["Close"]) / prev["Close"] * 100, 2)

        # Fetch company info (cached internally by yfinance)
        info = {}
        try:
            raw_info = stock.info
            info = {
                "name": raw_info.get("shortName", ticker),
                "sector": raw_info.get("sector", ""),
                "market_cap": raw_info.get("marketCap"),
                "pe_ratio": raw_info.get("trailingPE"),
                "dividend_yield": raw_info.get("dividendYield"),
            }
        except Exception:
            info = {"name": ticker}

        stats = {
            "ticker": ticker,
            "price": round(latest["Close"], 2),
            "chg_pct": chg_pct,
            "open": round(latest["Open"], 2),
            "high": round(latest["High"], 2),
            "low": round(latest["Low"], 2),
            "volume": int(latest["Volume"]),
            "rsi": round(latest["RSI"], 1) if pd.notna(latest["RSI"]) else None,
            "sma_20": round(latest["SMA_20"], 2) if pd.notna(latest["SMA_20"]) else None,
            "sma_50": round(latest["SMA_50"], 2) if pd.notna(latest["SMA_50"]) else None,
            "sma_200": round(latest["SMA_200"], 2) if pd.notna(latest["SMA_200"]) else None,
            "macd": round(latest["MACD"], 3) if pd.notna(latest["MACD"]) else None,
            "macd_signal": round(latest["Signal"], 3) if pd.notna(latest["Signal"]) else None,
            "bb_upper": round(latest["BB_Upper"], 2) if pd.notna(latest["BB_Upper"]) else None,
            "bb_lower": round(latest["BB_Lower"], 2) if pd.notna(latest["BB_Lower"]) else None,
            "vol_ratio": round(latest["Vol_Rat"], 2) if pd.notna(latest["Vol_Rat"]) else None,
            **info,
        }

        # 5-day price history for sparklines
        last_5 = c.tail(5).round(2).tolist()

        # Signals
        signals = []
        if stats["rsi"] and stats["rsi"] >= 70:
            signals.append("overbought")
        elif stats["rsi"] and stats["rsi"] <= 30:
            signals.append("oversold")

        if stats["sma_20"] and stats["sma_50"]:
            if stats["sma_20"] > stats["sma_50"]:
                signals.append("golden_cross_forming")
            else:
                signals.append("death_cross_forming")

        if stats["vol_ratio"] and stats["vol_ratio"] > 2.0:
            signals.append("high_volume_spike")

        if stats["price"] and stats["bb_upper"] and stats["price"] > stats["bb_upper"]:
            signals.append("above_upper_bb")
        elif stats["price"] and stats["bb_lower"] and stats["price"] < stats["bb_lower"]:
            signals.append("below_lower_bb")

        # Last 60 rows of OHLCV for charting
        hist_df = df[["Open", "High", "Low", "Close", "Volume"]].tail(60)
        history = [
            {
                "date": idx.strftime("%Y-%m-%d"),
                "open": round(row["Open"], 2),
                "high": round(row["High"], 2),
                "low": round(row["Low"], 2),
                "close": round(row["Close"], 2),
                "volume": int(row["Volume"]),
            }
            for idx, row in hist_df.iterrows()
        ]

        log.info(f"  [{ticker}] ${stats['price']}  {chg_pct:+.2f}%  RSI={stats['rsi']}  signals={signals}")

        return {
            "ticker": ticker,
            "stats": stats,
            "signals": signals,
            "last_5_close": last_5,
            "history": history,
        }

    except Exception as e:
        log.error(f"  [{ticker}] Failed: {e}")
        return {"ticker": ticker, "error": str(e)}


def collect_all_stocks(
    tickers: list[str],
    period: str = "6mo",
) -> tuple[list[dict], dict]:
    """
    Fetch data for all tickers. Returns (stock_list, metadata).
    """
    results = []
    errors = []

    for tk in tickers:
        log.info(f"Fetching stock: {tk}")
        data = fetch_single_stock(tk, period=period)
        results.append(data)
        if "error" in data:
            errors.append(tk)
        time.sleep(0.2)

    meta = {
        "tickers": tickers,
        "successes": len(tickers) - len(errors),
        "failures": errors,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
    log.info(f"Stock collection complete: {meta['successes']}/{len(tickers)} OK")
    return results, meta
