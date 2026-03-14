"""
pipeline/models/stock_predictor.py
═══════════════════════════════════
Multi-factor stock signal generation with composite scoring
and transparent confidence breakdown.

Factor groups:
  - Trend:    SMA crosses, MACD, momentum
  - Reversion: RSI, Bollinger Bands, distance from SMA
  - Volume:   Volume spikes, OBV trend
  - Volatility: ATR, BB width (squeeze detection)

Signal horizon: Swing trading (2-10 day).

Disclaimer:
  This system provides analytical signals, not guarantees.
  Past calibration does not ensure future accuracy.
  Never risk capital you cannot afford to lose.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger("pipeline.models.stock_predictor")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CONFIGURATION — no magic numbers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CONFIG = {
    # Trend factor weights (within trend group)
    "trend_weights": {
        "sma_cross": 0.30,
        "sma200_pos": 0.20,
        "macd_cross": 0.25,
        "price_momentum": 0.25,
    },
    # Reversion factor weights
    "reversion_weights": {
        "rsi_signal": 0.40,
        "bb_signal": 0.35,
        "distance_sma20": 0.25,
    },
    # Volume factor weights
    "volume_weights": {
        "vol_spike": 0.35,
        "vol_trend": 0.30,
        "obv_trend": 0.35,
    },

    # Composite weights (swing trading horizon)
    "composite_weights": {
        "trend": 0.40,
        "reversion": 0.35,
        "volume": 0.25,
    },

    # Signal thresholds
    "strong_buy_threshold": 60,
    "buy_threshold": 30,
    "sell_threshold": -30,
    "strong_sell_threshold": -60,

    # Indicator parameters
    "rsi_overbought": 75,
    "rsi_oversold": 25,
    "sma_cross_tolerance": 0.005,  # 0.5%
    "vol_spike_multiplier": 2.0,
    "min_data_days": 50,
    "ideal_data_days": 200,

    # Confidence weights
    "confidence_weights": {
        "signal_strength": 0.30,
        "trend_alignment": 0.25,
        "volume_confirm": 0.20,
        "volatility_fit": 0.15,
        "data_quality": 0.10,
    },

    # ATR fitness range (percentage of price)
    "atr_min_pct": 0.5,
    "atr_max_pct": 5.0,
    "atr_ideal_pct": 2.0,
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DATA STRUCTURES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@dataclass
class TrendFactors:
    """Individual trend factor values."""
    sma_cross: int = 0        # +1, 0, -1
    sma200_pos: int = 0       # +1, -1
    macd_cross: int = 0       # +1, 0, -1
    price_momentum: float = 0.0  # rate of change
    score: float = 0.0        # scaled to [-100, +100]


@dataclass
class ReversionFactors:
    """Mean reversion factor values."""
    rsi_signal: int = 0       # +1, 0, -1
    bb_signal: int = 0        # +1, 0, -1
    distance_sma20: float = 0.0
    score: float = 0.0


@dataclass
class VolumeFactors:
    """Volume factor values."""
    vol_spike: int = 0        # 0 or 1
    vol_trend: float = 0.0    # slope
    obv_trend: float = 0.0    # OBV slope
    score: float = 0.0        # scaled to [0, 100]


@dataclass
class ConfidenceBreakdown:
    """Transparent stock confidence components."""
    signal_strength: float = 0.0
    trend_alignment: float = 0.0
    volume_confirm: float = 0.0
    volatility_fit: float = 0.0
    data_quality: float = 0.0

    @property
    def total(self) -> float:
        w = CONFIG["confidence_weights"]
        return (
            self.signal_strength * w["signal_strength"]
            + self.trend_alignment * w["trend_alignment"]
            + self.volume_confirm * w["volume_confirm"]
            + self.volatility_fit * w["volatility_fit"]
            + self.data_quality * w["data_quality"]
        )


@dataclass
class StockSignal:
    """Complete stock signal output."""
    ticker: str
    price: float
    signal: str            # STRONG_BUY, BUY, NEUTRAL, SELL, STRONG_SELL
    composite_score: float
    confidence: float
    trend: TrendFactors
    reversion: ReversionFactors
    volume: VolumeFactors
    confidence_breakdown: ConfidenceBreakdown
    atr_pct: float = 0.0
    bb_width: float = 0.0
    data_days: int = 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HELPER: TECHNICAL INDICATORS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def _compute_rsi(series: pd.Series, n: int = 14) -> pd.Series:
    """Compute Relative Strength Index."""
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, min_periods=n).mean()
    rs = gain / loss
    return 100.0 - 100.0 / (1.0 + rs)


def _compute_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Compute Average True Range."""
    high = df["High"]
    low = df["Low"]
    close = df["Close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - close).abs(),
        (low - close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def _compute_obv(df: pd.DataFrame) -> pd.Series:
    """Compute On-Balance Volume."""
    direction = np.sign(df["Close"].diff())
    obv = (direction * df["Volume"]).cumsum()
    return obv


def _add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all technical indicators needed for signal generation.

    Uses only data available at each row (no look-ahead).

    Args:
        df: OHLCV DataFrame with DatetimeIndex.

    Returns:
        DataFrame with indicator columns added.
    """
    c = df["Close"]

    # Moving averages
    df["SMA_20"] = c.rolling(20).mean()
    df["SMA_50"] = c.rolling(50).mean()
    df["SMA_200"] = c.rolling(200).mean()

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # RSI
    df["RSI"] = _compute_rsi(c, 14)

    # Bollinger Bands
    std20 = c.rolling(20).std()
    df["BB_Upper"] = df["SMA_20"] + 2 * std20
    df["BB_Lower"] = df["SMA_20"] - 2 * std20
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["SMA_20"]

    # Volume
    df["Vol_SMA_20"] = df["Volume"].rolling(20).mean()
    df["Vol_Ratio"] = df["Volume"] / df["Vol_SMA_20"]

    # ATR
    df["ATR"] = _compute_atr(df, 14)
    df["ATR_Pct"] = df["ATR"] / c * 100.0

    # OBV
    df["OBV"] = _compute_obv(df)

    # Momentum
    df["ROC_10"] = (c - c.shift(10)) / c.shift(10)

    return df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  2.1  FACTOR COMPUTATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def compute_trend_factors(df: pd.DataFrame) -> TrendFactors:
    """
    Compute trend factors from the latest row of indicator data.

    Factors:
      - sma_cross: +1 if SMA20 > SMA50, -1 if below, 0 if within tolerance
      - sma200_pos: +1 if price > SMA200, -1 otherwise
      - macd_cross: +1 if MACD crossed above signal today, -1 if below, 0 otherwise
      - price_momentum: 10-day rate of change

    Args:
        df: DataFrame with indicators. Uses last 2 rows.

    Returns:
        TrendFactors with scores.
    """
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    factors = TrendFactors()

    # SMA cross
    sma20 = latest.get("SMA_20")
    sma50 = latest.get("SMA_50")
    if pd.notna(sma20) and pd.notna(sma50) and sma50 > 0:
        ratio = (sma20 - sma50) / sma50
        tol = CONFIG["sma_cross_tolerance"]
        if ratio > tol:
            factors.sma_cross = 1
        elif ratio < -tol:
            factors.sma_cross = -1
        else:
            factors.sma_cross = 0

    # SMA200 position
    sma200 = latest.get("SMA_200")
    price = latest["Close"]
    if pd.notna(sma200):
        factors.sma200_pos = 1 if price > sma200 else -1

    # MACD cross
    macd = latest.get("MACD")
    signal = latest.get("MACD_Signal")
    prev_macd = prev.get("MACD")
    prev_signal = prev.get("MACD_Signal")
    if all(pd.notna(v) for v in [macd, signal, prev_macd, prev_signal]):
        if macd > signal and prev_macd <= prev_signal:
            factors.macd_cross = 1
        elif macd < signal and prev_macd >= prev_signal:
            factors.macd_cross = -1

    # Price momentum (10d ROC)
    roc = latest.get("ROC_10")
    if pd.notna(roc):
        factors.price_momentum = round(float(roc), 4)

    # Compute trend score [-100, +100]
    w = CONFIG["trend_weights"]
    raw = (
        factors.sma_cross * w["sma_cross"]
        + factors.sma200_pos * w["sma200_pos"]
        + factors.macd_cross * w["macd_cross"]
        + np.clip(factors.price_momentum * 10, -1, 1) * w["price_momentum"]
    )
    factors.score = round(raw * 100, 1)

    return factors


def compute_reversion_factors(df: pd.DataFrame) -> ReversionFactors:
    """
    Compute mean reversion factors.

    Factors:
      - rsi_signal: +1 if RSI < 25 (oversold), -1 if > 75 (overbought)
      - bb_signal: +1 if price < BB_lower, -1 if > BB_upper
      - distance_sma20: (price - SMA20) / SMA20

    Args:
        df: DataFrame with indicators.

    Returns:
        ReversionFactors with scores.
    """
    latest = df.iloc[-1]
    factors = ReversionFactors()

    # RSI signal
    rsi = latest.get("RSI")
    if pd.notna(rsi):
        if rsi < CONFIG["rsi_oversold"]:
            factors.rsi_signal = 1
        elif rsi > CONFIG["rsi_overbought"]:
            factors.rsi_signal = -1

    # Bollinger Band signal
    price = latest["Close"]
    bb_upper = latest.get("BB_Upper")
    bb_lower = latest.get("BB_Lower")
    if pd.notna(bb_upper) and pd.notna(bb_lower):
        if price < bb_lower:
            factors.bb_signal = 1
        elif price > bb_upper:
            factors.bb_signal = -1

    # Distance from SMA20
    sma20 = latest.get("SMA_20")
    if pd.notna(sma20) and sma20 > 0:
        factors.distance_sma20 = round(float((price - sma20) / sma20), 4)

    # Reversion score [-100, +100]
    # Note: for reversion, signals are contrarian
    w = CONFIG["reversion_weights"]
    raw = (
        factors.rsi_signal * w["rsi_signal"]
        + factors.bb_signal * w["bb_signal"]
        + np.clip(-factors.distance_sma20 * 5, -1, 1) * w["distance_sma20"]
    )
    factors.score = round(raw * 100, 1)

    return factors


def compute_volume_factors(df: pd.DataFrame) -> VolumeFactors:
    """
    Compute volume factors.

    Factors:
      - vol_spike: 1 if volume > 2x SMA20 volume
      - vol_trend: slope of volume over 5 days (normalised)
      - obv_trend: OBV slope over 10 days (normalised)

    Args:
        df: DataFrame with indicators.

    Returns:
        VolumeFactors with scores.
    """
    latest = df.iloc[-1]
    factors = VolumeFactors()

    # Volume spike
    vol_ratio = latest.get("Vol_Ratio")
    if pd.notna(vol_ratio):
        if vol_ratio > CONFIG["vol_spike_multiplier"]:
            factors.vol_spike = 1

    # Volume trend (5-day slope normalised by mean)
    if len(df) >= 5:
        vol_5d = df["Volume"].tail(5)
        vol_mean = vol_5d.mean()
        if vol_mean > 0:
            x = np.arange(5, dtype=float)
            slope = np.polyfit(x, vol_5d.values.astype(float), 1)[0]
            factors.vol_trend = round(float(slope / vol_mean), 3)

    # OBV trend (10-day slope normalised)
    if len(df) >= 10 and "OBV" in df.columns:
        obv_10d = df["OBV"].tail(10).dropna()
        if len(obv_10d) >= 10:
            obv_range = obv_10d.max() - obv_10d.min()
            if obv_range > 0:
                x = np.arange(len(obv_10d), dtype=float)
                slope = np.polyfit(x, obv_10d.values.astype(float), 1)[0]
                factors.obv_trend = round(float(slope / obv_range), 3)

    # Volume score [0, 100]
    w = CONFIG["volume_weights"]
    raw = (
        factors.vol_spike * w["vol_spike"]
        + np.clip(factors.vol_trend * 2, 0, 1) * w["vol_trend"]
        + np.clip(factors.obv_trend + 0.5, 0, 1) * w["obv_trend"]
    )
    factors.score = round(float(np.clip(raw * 100, 0, 100)), 1)

    return factors


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  2.2  COMPOSITE SIGNAL
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def compute_composite_score(
    trend: TrendFactors,
    reversion: ReversionFactors,
    volume: VolumeFactors,
) -> float:
    """
    Compute composite signal score for swing trading.

    COMPOSITE = TREND × 0.40 + REVERSION × 0.35 + VOLUME × 0.25

    Volume contributes directionally: if trend+reversion are bullish
    and volume is high, it confirms; if bearish, volume still confirms.

    Args:
        trend: Trend factor scores.
        reversion: Reversion factor scores.
        volume: Volume factor scores.

    Returns:
        Composite score in [-100, +100] range.
    """
    w = CONFIG["composite_weights"]

    # Volume is [0, 100], convert to directional multiplier
    # If trend+reversion lean bullish, volume adds; if bearish, volume subtracts
    directional = trend.score + reversion.score
    vol_directional = volume.score if directional >= 0 else -volume.score

    composite = (
        trend.score * w["trend"]
        + reversion.score * w["reversion"]
        + vol_directional * w["volume"]
    )

    return round(float(np.clip(composite, -100, 100)), 1)


def score_to_signal(composite: float) -> str:
    """
    Convert composite score to signal label.

    Args:
        composite: Score in [-100, +100].

    Returns:
        Signal string: STRONG_BUY, BUY, NEUTRAL, SELL, STRONG_SELL.
    """
    if composite > CONFIG["strong_buy_threshold"]:
        return "STRONG_BUY"
    if composite > CONFIG["buy_threshold"]:
        return "BUY"
    if composite < CONFIG["strong_sell_threshold"]:
        return "STRONG_SELL"
    if composite < CONFIG["sell_threshold"]:
        return "SELL"
    return "NEUTRAL"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  2.3  STOCK CONFIDENCE SCORING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def compute_stock_confidence(
    composite: float,
    trend: TrendFactors,
    volume: VolumeFactors,
    atr_pct: float,
    data_days: int,
) -> ConfidenceBreakdown:
    """
    Compute stock signal confidence (0-100) with breakdown.

    Components:
      SIGNAL_STRENGTH (30%): abs(composite) / 100 × 100
      TREND_ALIGNMENT (25%): do SMA20, SMA50, SMA200 all agree? 100/66/33/0
      VOLUME_CONFIRM  (20%): vol_ratio > 1.5 = 100, scaled below
      VOLATILITY_FIT  (15%): ATR in sweet spot? Not too high/low
      DATA_QUALITY    (10%): days of data / 200 × 100

    Args:
        composite: Composite signal score.
        trend: Trend factors (for SMA alignment check).
        volume: Volume factors.
        atr_pct: ATR as percentage of price.
        data_days: Number of trading days of data available.

    Returns:
        ConfidenceBreakdown with all components.
    """
    # Signal strength
    signal_strength = abs(composite)

    # Trend alignment: how many SMAs agree on direction
    sma_signals = [trend.sma_cross, trend.sma200_pos]
    if trend.sma_cross != 0 and trend.sma200_pos != 0:
        if trend.sma_cross == trend.sma200_pos:
            trend_alignment = 100.0
        else:
            trend_alignment = 33.0
    elif trend.sma_cross != 0 or trend.sma200_pos != 0:
        trend_alignment = 66.0
    else:
        trend_alignment = 0.0

    # Volume confirmation
    vol_ratio_val = max(0, volume.vol_spike * 2.0 + abs(volume.vol_trend))
    volume_confirm = min(100.0, vol_ratio_val * 50.0)

    # Volatility fitness: bell curve around ideal ATR
    atr_min = CONFIG["atr_min_pct"]
    atr_max = CONFIG["atr_max_pct"]
    atr_ideal = CONFIG["atr_ideal_pct"]
    if atr_pct <= 0:
        volatility_fit = 0.0
    elif atr_min <= atr_pct <= atr_max:
        # Distance from ideal, normalised
        dist = abs(atr_pct - atr_ideal) / (atr_max - atr_min)
        volatility_fit = max(0.0, (1.0 - dist) * 100.0)
    else:
        volatility_fit = 20.0  # Out of range but not zero

    # Data quality
    ideal = CONFIG["ideal_data_days"]
    data_quality = min(100.0, (data_days / ideal) * 100.0)

    return ConfidenceBreakdown(
        signal_strength=round(signal_strength, 1),
        trend_alignment=round(trend_alignment, 1),
        volume_confirm=round(volume_confirm, 1),
        volatility_fit=round(volatility_fit, 1),
        data_quality=round(data_quality, 1),
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  MAIN PREDICTION FUNCTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def predict_ticker(
    ticker: str,
    period: str = "1y",
    df: pd.DataFrame | None = None,
) -> StockSignal | None:
    """
    Generate a full signal for a single ticker.

    Can accept pre-fetched data or fetch via yfinance.

    Args:
        ticker: Stock ticker symbol.
        period: yfinance period if fetching. Ignored if df provided.
        df: Pre-fetched OHLCV DataFrame (optional).

    Returns:
        StockSignal or None if insufficient data.
    """
    if df is None:
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period, interval="1d")
        except Exception as e:
            log.error(f"[{ticker}] Failed to fetch data: {e}")
            return None

    if df is None or df.empty or len(df) < 20:
        log.warning(f"[{ticker}] Insufficient data ({len(df) if df is not None else 0} rows)")
        return None

    data_days = len(df)

    # Add indicators
    df = _add_all_indicators(df.copy())

    # Compute factors
    trend = compute_trend_factors(df)
    reversion = compute_reversion_factors(df)
    volume = compute_volume_factors(df)

    # Degrade gracefully with limited data
    if data_days < CONFIG["min_data_days"]:
        log.info(f"[{ticker}] Limited data ({data_days} days) — reduced confidence")

    # Composite score and signal
    composite = compute_composite_score(trend, reversion, volume)
    signal_label = score_to_signal(composite)

    # Volatility metrics
    latest = df.iloc[-1]
    atr_pct = float(latest.get("ATR_Pct", 0.0)) if pd.notna(latest.get("ATR_Pct")) else 0.0
    bb_width = float(latest.get("BB_Width", 0.0)) if pd.notna(latest.get("BB_Width")) else 0.0

    # Confidence
    conf_breakdown = compute_stock_confidence(
        composite, trend, volume, atr_pct, data_days,
    )
    confidence = conf_breakdown.total

    # Reduce confidence for limited data
    if data_days < CONFIG["min_data_days"]:
        confidence *= 0.70

    result = StockSignal(
        ticker=ticker,
        price=round(float(latest["Close"]), 2),
        signal=signal_label,
        composite_score=composite,
        confidence=round(confidence, 1),
        trend=trend,
        reversion=reversion,
        volume=volume,
        confidence_breakdown=conf_breakdown,
        atr_pct=round(atr_pct, 2),
        bb_width=round(bb_width, 4),
        data_days=data_days,
    )

    log.info(
        f"[{ticker}] ${result.price} signal={signal_label} "
        f"composite={composite:+.1f} conf={confidence:.0f}"
    )

    return result


def predict_all_tickers(
    tickers: list[str],
    stocks_data: list[dict] | None = None,
    period: str = "1y",
) -> list[dict]:
    """
    Generate signals for all tickers.

    Can use pre-fetched stock data from collectors or fetch fresh.

    Args:
        tickers: List of ticker symbols.
        stocks_data: Pre-fetched data from collectors (optional).
        period: yfinance period if fetching fresh.

    Returns:
        List of signal dicts (serialisable).
    """
    results: list[dict] = []

    for ticker in tickers:
        # Try to use pre-fetched data
        df = None
        if stocks_data:
            for sd in stocks_data:
                if sd.get("ticker") == ticker and "history" in sd:
                    hist = sd["history"]
                    if hist:
                        df = pd.DataFrame(hist)
                        if "date" in df.columns:
                            df["date"] = pd.to_datetime(df["date"])
                            df = df.set_index("date")
                        # Rename to expected column names
                        col_map = {
                            "open": "Open", "high": "High",
                            "low": "Low", "close": "Close",
                            "volume": "Volume",
                        }
                        df = df.rename(columns=col_map)
                    break

        signal = predict_ticker(ticker, period=period, df=df)

        if signal:
            results.append(_signal_to_dict(signal))
        else:
            results.append({
                "ticker": ticker,
                "signal": "NO_DATA",
                "error": "insufficient_data",
            })

    buy_count = sum(1 for r in results if r.get("signal") in ("BUY", "STRONG_BUY"))
    sell_count = sum(1 for r in results if r.get("signal") in ("SELL", "STRONG_SELL"))
    log.info(
        f"Stock predictions complete: {len(results)} tickers, "
        f"{buy_count} buy, {sell_count} sell"
    )

    return results


def _signal_to_dict(sig: StockSignal) -> dict:
    """Convert StockSignal to JSON-serialisable dict."""
    return {
        "ticker": sig.ticker,
        "price": sig.price,
        "signal": sig.signal,
        "composite_score": sig.composite_score,
        "confidence": sig.confidence,
        "factors": {
            "trend": {
                "sma_cross": sig.trend.sma_cross,
                "sma200_pos": sig.trend.sma200_pos,
                "macd_cross": sig.trend.macd_cross,
                "price_momentum": sig.trend.price_momentum,
                "score": sig.trend.score,
            },
            "reversion": {
                "rsi_signal": sig.reversion.rsi_signal,
                "bb_signal": sig.reversion.bb_signal,
                "distance_sma20": sig.reversion.distance_sma20,
                "score": sig.reversion.score,
            },
            "volume": {
                "vol_spike": sig.volume.vol_spike,
                "vol_trend": sig.volume.vol_trend,
                "obv_trend": sig.volume.obv_trend,
                "score": sig.volume.score,
            },
        },
        "confidence_breakdown": {
            "signal_strength": sig.confidence_breakdown.signal_strength,
            "trend_alignment": sig.confidence_breakdown.trend_alignment,
            "volume_confirm": sig.confidence_breakdown.volume_confirm,
            "volatility_fit": sig.confidence_breakdown.volatility_fit,
            "data_quality": sig.confidence_breakdown.data_quality,
        },
        "atr_pct": sig.atr_pct,
        "bb_width": sig.bb_width,
        "data_days": sig.data_days,
    }
