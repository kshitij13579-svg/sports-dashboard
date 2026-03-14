"""
pipeline/report_generator.py
─────────────────────────────
Builds structured prompts from analysis data, calls Claude,
and produces a daily report with multiple sections.
"""

from __future__ import annotations
import json
import logging
import anthropic
from datetime import datetime, timezone

log = logging.getLogger("pipeline.report_generator")

SYSTEM_PROMPT = """You are a quantitative analyst operating a daily briefing terminal
that covers sports betting markets and equity markets. Your audience is
a sharp, analytically-minded individual who understands implied probability,
Kelly criterion, RSI, MACD, and Bollinger Bands.

Write in a concise, terminal-briefing style:
- Use markdown headers (##) for sections
- Use bullet points for key findings
- Bold the most actionable items
- Include specific numbers and tickers/teams
- End every report with a ⚠️ DISCLAIMER section

Be direct. No filler. Every sentence should carry signal."""


def generate_report(
    analysis: dict,
    api_key: str,
    model: str = "claude-sonnet-4-20250514",
) -> dict:
    """
    Send analysis data to Claude and get back a structured daily report.
    Returns dict with sections: summary, betting, stocks, cross_market, raw_response.
    """
    if not api_key:
        log.error("ANTHROPIC_API_KEY not set — skipping report generation")
        return _fallback_report(analysis)

    client = anthropic.Anthropic(api_key=api_key)

    # ── Build the prompt ─────────────────────────────────────────────
    prompt = _build_prompt(analysis)
    log.info(f"Sending prompt to Claude ({model}) — {len(prompt)} chars")

    try:
        message = client.messages.create(
            model=model,
            max_tokens=2500,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = message.content[0].text
        log.info(f"Claude response received — {len(raw_text)} chars, "
                 f"{message.usage.input_tokens} in / {message.usage.output_tokens} out tokens")

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "full_report": raw_text,
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
            "status": "success",
        }

    except anthropic.APIStatusError as e:
        log.error(f"Claude API error (status {e.status_code}): {e.message}")
        report = _fallback_report(analysis)
        report["error"] = f"API status {e.status_code}: {e.message}"
        return report

    except anthropic.APIConnectionError as e:
        log.error(f"Claude connection error: {e}")
        report = _fallback_report(analysis)
        report["error"] = f"Connection failed: {e}"
        return report

    except Exception as e:
        log.error(f"Unexpected error calling Claude: {e}")
        report = _fallback_report(analysis)
        report["error"] = str(e)
        return report


def _build_prompt(analysis: dict) -> str:
    """Assemble a structured prompt from all analysis sections."""

    # ── Odds summary ──
    odds_meta = analysis.get("odds_meta", {})
    arb_data = analysis.get("arbitrage", {})
    vig_data = analysis.get("vig_analysis", {})
    movement = analysis.get("odds_movement", {})

    arb_summary = ""
    for a in arb_data.get("opportunities", [])[:8]:
        legs = ", ".join(
            f"{o['outcome']}@{o['bookmaker']} ({o['odds']})"
            for o in a.get("best_odds", [])
        )
        arb_summary += (
            f"  • {a['home']} v {a['away']} [{a['sport']}/{a['market']}] "
            f"edge={a['edge_pct']}% profit=${a['guaranteed_profit']} — {legs}\n"
        )

    top_spreads = ""
    for m in movement.get("top_spreads", [])[:10]:
        top_spreads += (
            f"  • {m['matchup']} {m['outcome']} [{m['market']}]: "
            f"spread={m['spread']} (best={m['best_book']}, worst={m['worst_book']})\n"
        )

    vig_summary = ""
    for book, vig in vig_data.get("per_book", {}).items():
        vig_summary += f"  • {book}: {vig}%\n"

    # ── Stocks summary ──
    stock_stats = analysis.get("stock_stats", [])
    signals = analysis.get("stock_signals", {})

    stock_table = ""
    for s in stock_stats:
        stock_table += (
            f"  • {s.get('ticker','?')}: ${s.get('price',0)} ({s.get('chg_pct',0):+.2f}%) "
            f"RSI={s.get('rsi','N/A')} SMA20={s.get('sma_20','N/A')} "
            f"SMA50={s.get('sma_50','N/A')} VolRat={s.get('vol_ratio','N/A')}\n"
        )

    signal_summary = ""
    if signals.get("overbought"):
        signal_summary += f"  • Overbought (RSI>70): {', '.join(signals['overbought'])}\n"
    if signals.get("oversold"):
        signal_summary += f"  • Oversold (RSI<30): {', '.join(signals['oversold'])}\n"
    if signals.get("volume_spikes"):
        signal_summary += f"  • Volume spikes (>2x avg): {', '.join(signals['volume_spikes'])}\n"
    if signals.get("golden_crosses"):
        signal_summary += f"  • Golden cross forming (SMA20>50): {', '.join(signals['golden_crosses'])}\n"
    if signals.get("death_crosses"):
        signal_summary += f"  • Death cross forming (SMA20<50): {', '.join(signals['death_crosses'])}\n"
    if signals.get("above_bb"):
        signal_summary += f"  • Above upper BB: {', '.join(signals['above_bb'])}\n"
    if signals.get("below_bb"):
        signal_summary += f"  • Below lower BB: {', '.join(signals['below_bb'])}\n"

    today = datetime.now(timezone.utc).strftime("%A, %B %d, %Y")

    return f"""Generate a DAILY BRIEFING for {today}.

═══ SECTION 1: SPORTS BETTING ═══

Market overview:
  • {odds_meta.get('total_events', 0)} events across {len(odds_meta.get('sport_counts', {}))} sports
  • {odds_meta.get('total_lines', 0)} total odds lines from {len(odds_meta.get('bookmakers', []))} bookmakers

Arbitrage opportunities ({arb_data.get('count', 0)} found, ${arb_data.get('total_potential_profit', 0)} total potential on $1000):
{arb_summary or '  None detected.'}

Odds movement (highest cross-bookmaker spreads):
{top_spreads or '  No significant spreads.'}

Vig by bookmaker (avg {vig_data.get('avg_vig', 0)}%):
{vig_summary or '  No vig data.'}
Sharpest: {vig_data.get('sharpest', 'N/A')} | Softest: {vig_data.get('softest', 'N/A')}

═══ SECTION 2: EQUITIES ═══

Technical snapshot:
{stock_table or '  No stock data.'}

Signals detected:
{signal_summary or '  No signals triggered.'}

═══ SECTION 3: CROSS-MARKET ═══

Identify any notable themes, correlations, or macro observations that
link the sports betting and equity data (e.g., event-related stocks,
sector rotation themes, risk-on/risk-off signals).

═══ FORMAT ═══

Structure the report as:
## Daily briefing — {today}
## Sports betting
## Equities
## Cross-market
## Action items (top 3 most actionable observations)
## ⚠️ Disclaimer"""


def _fallback_report(analysis: dict) -> dict:
    """Generate a basic report without Claude when API is unavailable."""
    arb = analysis.get("arbitrage", {})
    stocks = analysis.get("stock_stats", [])
    signals = analysis.get("stock_signals", {})

    lines = [
        f"## Daily briefing — {datetime.now(timezone.utc).strftime('%B %d, %Y')}",
        "",
        "*(Auto-generated fallback — Claude API unavailable)*",
        "",
        "## Sports betting",
        f"- **{arb.get('count', 0)}** arbitrage opportunities detected",
        f"- Total potential profit: **${arb.get('total_potential_profit', 0):.2f}** on $1,000",
        "",
    ]

    for a in arb.get("opportunities", [])[:5]:
        lines.append(f"- ⚡ {a['home']} v {a['away']} ({a['sport']}) — edge {a['edge_pct']}%")

    lines.extend(["", "## Equities", ""])
    for s in stocks[:6]:
        rsi = s.get("rsi", "N/A")
        lines.append(f"- **{s.get('ticker')}** ${s.get('price')} ({s.get('chg_pct', 0):+.2f}%) RSI={rsi}")

    if signals.get("overbought"):
        lines.append(f"- ⚠️ Overbought: {', '.join(signals['overbought'])}")
    if signals.get("oversold"):
        lines.append(f"- ✅ Oversold: {', '.join(signals['oversold'])}")

    lines.extend([
        "",
        "## ⚠️ Disclaimer",
        "This is for informational purposes only. Not financial or gambling advice.",
    ])

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "fallback",
        "full_report": "\n".join(lines),
        "input_tokens": 0,
        "output_tokens": 0,
        "status": "fallback",
    }
