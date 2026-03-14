"""
modules/stock_analysis.py
─────────────────────────
Stock data, technical indicators, Plotly terminal charts, portfolio tracker.
"""

from __future__ import annotations
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from config import DEFAULT_PERIOD, DEFAULT_INTERVAL, COLORS, PLOTLY_LAYOUT


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CACHED FETCHING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@st.cache_data(ttl=240, show_spinner=False)
def fetch_stock(ticker: str, period: str = DEFAULT_PERIOD,
                interval: str = DEFAULT_INTERVAL) -> pd.DataFrame:
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval)
        if df.empty:
            return df
        return _add_indicators(df)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_info(ticker: str) -> dict:
    try:
        return yf.Ticker(ticker).info
    except Exception:
        return {}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  INDICATORS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    df["SMA_20"]  = c.rolling(20).mean()
    df["SMA_50"]  = c.rolling(50).mean()
    df["SMA_200"] = c.rolling(200).mean()
    df["EMA_12"]  = c.ewm(span=12, adjust=False).mean()
    df["EMA_26"]  = c.ewm(span=26, adjust=False).mean()
    df["MACD"]    = df["EMA_12"] - df["EMA_26"]
    df["Signal"]  = df["MACD"].ewm(span=9, adjust=False).mean()
    df["Hist"]    = df["MACD"] - df["Signal"]
    df["RSI"]     = _rsi(c, 14)
    df["ATR"]     = _atr(df, 14)
    df["VWAP"]    = (c * df["Volume"]).cumsum() / df["Volume"].cumsum()
    df["Vol_SMA"] = df["Volume"].rolling(20).mean()
    df["Vol_Rat"] = df["Volume"] / df["Vol_SMA"]
    # Bollinger bands
    std = c.rolling(20).std()
    df["BB_Upper"] = df["SMA_20"] + 2 * std
    df["BB_Lower"] = df["SMA_20"] - 2 * std
    return df


def _rsi(series: pd.Series, n: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/n, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/n, min_periods=n).mean()
    return 100 - 100 / (1 + gain / loss)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def quick_stats(df: pd.DataFrame, ticker: str) -> dict:
    if df.empty:
        return {}
    r = df.iloc[-1]
    p = df.iloc[-2] if len(df) > 1 else r
    chg = (r["Close"] - p["Close"]) / p["Close"] * 100
    return dict(
        ticker=ticker,
        price=round(r["Close"], 2),
        chg_pct=round(chg, 2),
        rsi=round(r["RSI"], 1) if pd.notna(r["RSI"]) else None,
        sma20=round(r["SMA_20"], 2) if pd.notna(r["SMA_20"]) else None,
        sma50=round(r["SMA_50"], 2) if pd.notna(r["SMA_50"]) else None,
        vol=int(r["Volume"]),
        vol_ratio=round(r["Vol_Rat"], 2) if pd.notna(r["Vol_Rat"]) else None,
        atr=round(r["ATR"], 2) if pd.notna(r["ATR"]) else None,
        bb_upper=round(r["BB_Upper"], 2) if pd.notna(r["BB_Upper"]) else None,
        bb_lower=round(r["BB_Lower"], 2) if pd.notna(r["BB_Lower"]) else None,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TERMINAL-GRADE CHARTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def chart_price(df: pd.DataFrame, ticker: str, show_bb: bool = True) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.02,
        row_heights=[0.78, 0.22],
    )
    # Candlesticks
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="OHLC",
        increasing_line_color=COLORS["candle_up"],
        decreasing_line_color=COLORS["candle_down"],
        increasing_fillcolor=COLORS["candle_up"],
        decreasing_fillcolor=COLORS["candle_down"],
    ), row=1, col=1)

    # SMAs
    for col, clr, w in [("SMA_20", "#f59e0b", 1), ("SMA_50", "#3b82f6", 1), ("SMA_200", "#a78bfa", 1)]:
        if col in df.columns and df[col].notna().any():
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], name=col,
                line=dict(color=clr, width=w, dash="dot"),
            ), row=1, col=1)

    # Bollinger Bands
    if show_bb and "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Upper"], name="BB Upper",
            line=dict(color=COLORS["text_muted"], width=0.7, dash="dot"),
            showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Lower"], name="BB Band",
            line=dict(color=COLORS["text_muted"], width=0.7, dash="dot"),
            fill="tonexty", fillcolor="rgba(100,116,139,0.07)",
        ), row=1, col=1)

    # Volume
    colors = [COLORS["candle_up"] if c >= o else COLORS["candle_down"]
              for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], marker_color=colors,
        opacity=0.55, name="Vol", showlegend=False,
    ), row=2, col=1)
    if "Vol_SMA" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["Vol_SMA"], name="Vol MA20",
            line=dict(color=COLORS["warn"], width=1),
        ), row=2, col=1)

    fig.update_layout(
        **PLOTLY_LAYOUT, height=520,
        xaxis_rangeslider_visible=False,
        title=dict(text=f"  {ticker}", font=dict(size=13)),
    )
    fig.update_xaxes(gridcolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"])
    return fig


def chart_rsi(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI"], name="RSI(14)",
        line=dict(color=COLORS["accent"], width=1.5),
        fill="tozeroy", fillcolor="rgba(0,212,170,0.06)",
    ))
    fig.add_hline(y=70, line_dash="dash", line_color=COLORS["loss"], line_width=0.8)
    fig.add_hline(y=30, line_dash="dash", line_color=COLORS["profit"], line_width=0.8)
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(100,116,139,0.04)", line_width=0)
    fig.update_layout(**PLOTLY_LAYOUT, height=220, yaxis_range=[0, 100],
                      title=dict(text="  RSI (14)", font=dict(size=11)))
    return fig


def chart_macd(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                             line=dict(color=COLORS["info"], width=1.3)))
    fig.add_trace(go.Scatter(x=df.index, y=df["Signal"], name="Signal",
                             line=dict(color=COLORS["warn"], width=1.3)))
    colors = [COLORS["profit"] if v >= 0 else COLORS["loss"] for v in df["Hist"]]
    fig.add_trace(go.Bar(x=df.index, y=df["Hist"], name="Hist",
                         marker_color=colors, opacity=0.45))
    fig.update_layout(**PLOTLY_LAYOUT, height=220,
                      title=dict(text="  MACD", font=dict(size=11)))
    return fig


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PORTFOLIO TRACKER  (session-state backed)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class Position:
    ticker: str
    shares: float
    avg_cost: float
    added: str = ""

    @property
    def cost_basis(self) -> float:
        return round(self.shares * self.avg_cost, 2)


def _pf_store() -> list[dict]:
    if "portfolio" not in st.session_state:
        st.session_state["portfolio"] = []
    return st.session_state["portfolio"]


def add_position(ticker: str, shares: float, avg_cost: float):
    ts = datetime.now(timezone.utc).isoformat()
    # Merge if ticker already held
    for p in _pf_store():
        if p["ticker"] == ticker.upper():
            total_shares = p["shares"] + shares
            p["avg_cost"] = round(
                (p["shares"] * p["avg_cost"] + shares * avg_cost) / total_shares, 2
            )
            p["shares"] = total_shares
            return
    _pf_store().append(asdict(Position(
        ticker=ticker.upper(), shares=shares, avg_cost=avg_cost, added=ts,
    )))


def remove_position(ticker: str):
    store = _pf_store()
    st.session_state["portfolio"] = [p for p in store if p["ticker"] != ticker.upper()]


def get_portfolio_df() -> pd.DataFrame:
    store = _pf_store()
    if not store:
        return pd.DataFrame(columns=["ticker", "shares", "avg_cost", "cost_basis",
                                      "price", "mkt_value", "pnl", "pnl_pct"])
    rows = []
    for p in store:
        info = fetch_stock(p["ticker"], period="5d", interval="1d")
        price = round(info["Close"].iloc[-1], 2) if not info.empty else 0
        mv = round(p["shares"] * price, 2)
        cb = round(p["shares"] * p["avg_cost"], 2)
        pnl = round(mv - cb, 2)
        pnl_pct = round(pnl / cb * 100, 2) if cb else 0
        rows.append(dict(
            ticker=p["ticker"], shares=p["shares"], avg_cost=p["avg_cost"],
            cost_basis=cb, price=price, mkt_value=mv, pnl=pnl, pnl_pct=pnl_pct,
        ))
    return pd.DataFrame(rows)


def portfolio_chart(pdf: pd.DataFrame) -> go.Figure:
    """Donut chart of portfolio allocation by market value."""
    if pdf.empty:
        return go.Figure()
    fig = go.Figure(go.Pie(
        labels=pdf["ticker"], values=pdf["mkt_value"],
        hole=0.55, textinfo="label+percent",
        marker=dict(colors=[
            COLORS["accent"], COLORS["info"], COLORS["warn"],
            "#a78bfa", "#f472b6", "#fb923c", "#34d399", "#60a5fa",
        ]),
        textfont=dict(size=11, family="JetBrains Mono, monospace"),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT, height=340, showlegend=False,
        title=dict(text="  ALLOCATION", font=dict(size=11)),
    )
    return fig
