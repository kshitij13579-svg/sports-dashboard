"""
modules/ai_insights.py
──────────────────────
Claude API integration for betting & market analysis.
"""

from __future__ import annotations
import json
import anthropic
import pandas as pd
import streamlit as st
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL


def _client() -> anthropic.Anthropic | None:
    if not ANTHROPIC_API_KEY:
        return None
    return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def _call(prompt: str, max_tokens: int = 1200) -> str:
    c = _client()
    if c is None:
        return "⚠ Set ANTHROPIC_API_KEY in .env to enable AI analysis."
    try:
        msg = c.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    except Exception as e:
        return f"❌ API error: {e}"


# ── Pre-built prompts ────────────────────────────────────────────────

def analyze_betting(odds_df: pd.DataFrame, arb_df: pd.DataFrame) -> str:
    odds_csv = odds_df.head(50).to_csv(index=False) if not odds_df.empty else "No data."
    arb_csv = arb_df.to_csv(index=False) if not arb_df.empty else "None."
    return _call(f"""You are a professional sports-betting quant.
Produce a concise TERMINAL-STYLE briefing (≤ 350 words, use bullet points and
bold section headers) covering:

## MARKET OVERVIEW
- Number of events, bookmaker consensus, any unusual line movements.

## ARBITRAGE
- Summarise any arb windows, which books, and estimated edge.

## VALUE BETS
- Which outcomes have the widest book-to-book spread → signal mispriced odds.

## RISK FLAGS
- Events with suspiciously narrow/wide margins.

--- ODDS DATA ---
{odds_csv}

--- ARB SCAN ---
{arb_csv}

End with ⚠ DISCLAIMER: informational only, not gambling advice.""")


def analyze_stocks(stats: list[dict]) -> str:
    blob = json.dumps(stats, indent=2)
    return _call(f"""You are a quant equity analyst writing a terminal-style briefing.
Produce a concise report (≤ 350 words, bullet points, bold headers):

## TECHNICALS SNAPSHOT
- For each ticker: RSI status, SMA alignment (bull/bear), volume anomalies.

## SIGNALS
- Golden/death crosses forming.
- Overbought / oversold extremes.
- Volume spikes vs 20-day avg.

## WATCHLIST
- Top 2-3 names a swing trader should watch and why.

--- DATA ---
{blob}

End with ⚠ DISCLAIMER: informational only, not financial advice.""")


def daily_summary(odds_df: pd.DataFrame, arb_df: pd.DataFrame,
                  stock_stats: list[dict]) -> str:
    odds_csv = odds_df.head(30).to_csv(index=False) if not odds_df.empty else "None."
    arb_csv = arb_df.head(10).to_csv(index=False) if not arb_df.empty else "None."
    stock_blob = json.dumps(stock_stats, indent=2)
    return _call(f"""You are a multi-asset quant analyst.
Write a COMBINED daily terminal briefing (≤ 450 words):

## SPORTS BOOK
{odds_csv}
{arb_csv}

## EQUITIES
{stock_blob}

## CROSS-MARKET
- Any macro themes linking sports events to equity moves.

End with ⚠ DISCLAIMER: informational only.""", max_tokens=1500)


def ask_question(question: str, context: str = "") -> str:
    return _call(f"""Answer concisely in terminal-briefing style (≤ 300 words).

QUESTION: {question}
CONTEXT: {context or "None."}

End with ⚠ DISCLAIMER if touching finance or gambling.""")
