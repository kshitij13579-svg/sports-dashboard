"""
pipeline/analysis.py
────────────────────
Pure computation — no API calls, no Streamlit.
Takes DataFrames/lists from collectors and produces analysis dicts.
"""

from __future__ import annotations
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timezone

log = logging.getLogger("pipeline.analysis")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ARBITRAGE DETECTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def scan_arbitrage(df: pd.DataFrame) -> list[dict]:
    """
    For each (event, market), take best odds per outcome.
    If Σ(1/best) < 1 → arb exists.
    Returns list of opportunity dicts.
    """
    if df.empty:
        return []

    results = []
    for (eid, mkt), grp in df.groupby(["event_id", "market"]):
        best: dict[str, dict] = {}
        for oc, sub in grp.groupby("outcome"):
            idx = sub["odds"].idxmax()
            best[oc] = {
                "outcome": oc,
                "odds": float(sub.loc[idx, "odds"]),
                "bookmaker": sub.loc[idx, "bookmaker"],
                "point": sub.loc[idx, "point"] if pd.notna(sub.loc[idx, "point"]) else None,
            }

        total_impl = sum(1 / v["odds"] for v in best.values())
        is_arb = total_impl < 1.0
        edge_pct = round((1 - total_impl) * 100, 3) if is_arb else 0.0

        # Optimal stakes for a $1000 bankroll
        stakes = {}
        guaranteed_profit = 0.0
        if is_arb and len(best) >= 2:
            for oc, info in best.items():
                stakes[oc] = round(1000 * (1 / info["odds"]) / total_impl, 2)
            returns = [stakes[oc] * best[oc]["odds"] for oc in best]
            guaranteed_profit = round(min(returns) - 1000, 2)

        results.append({
            "event_id": eid,
            "sport": grp["sport"].iloc[0],
            "home": grp["home"].iloc[0],
            "away": grp["away"].iloc[0],
            "market": mkt,
            "commence": grp["commence"].iloc[0],
            "best_odds": list(best.values()),
            "total_implied": round(total_impl, 4),
            "is_arbitrage": is_arb,
            "edge_pct": edge_pct,
            "stakes": stakes,
            "guaranteed_profit": guaranteed_profit,
        })

    arb_count = sum(1 for r in results if r["is_arbitrage"])
    log.info(f"Arbitrage scan: {arb_count} opportunities found across {len(results)} event-markets")
    return sorted(results, key=lambda x: x["total_implied"])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ODDS MOVEMENT / MARKET DISAGREEMENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def analyze_odds_movement(df: pd.DataFrame) -> list[dict]:
    """Cross-bookmaker spread per outcome per event."""
    if df.empty:
        return []

    results = []
    for (eid, oc, mkt), grp in df.groupby(["event_id", "outcome", "market"]):
        spread = float(grp["odds"].max() - grp["odds"].min())
        std = float(grp["odds"].std()) if len(grp) > 1 else 0
        mean = float(grp["odds"].mean())
        cv = std / mean if mean > 0 else 0

        results.append({
            "event_id": eid,
            "sport": grp["sport"].iloc[0],
            "matchup": f"{grp['home'].iloc[0]} v {grp['away'].iloc[0]}",
            "market": mkt,
            "outcome": oc,
            "min_odds": round(grp["odds"].min(), 2),
            "max_odds": round(grp["odds"].max(), 2),
            "spread": round(spread, 3),
            "std_dev": round(std, 3),
            "coeff_var": round(cv, 4),
            "avg_implied": round(grp["impl_prob"].mean(), 4),
            "n_books": int(grp["bookmaker"].nunique()),
            "best_book": grp.loc[grp["odds"].idxmax(), "bookmaker"],
            "worst_book": grp.loc[grp["odds"].idxmin(), "bookmaker"],
        })

    log.info(f"Odds movement: {len(results)} outcome-markets analysed")
    return sorted(results, key=lambda x: -x["spread"])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  VIG ANALYSIS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def analyze_vig(df: pd.DataFrame) -> dict:
    """Compute overround / vig per bookmaker per event."""
    if df.empty:
        return {"per_book": {}, "avg_vig": 0}

    rows = []
    for (eid, bk, mkt), grp in df.groupby(["event_id", "bookmaker", "market"]):
        total_impl = grp["impl_prob"].sum()
        rows.append({
            "event_id": eid,
            "bookmaker": bk,
            "market": mkt,
            "overround": round(total_impl, 4),
            "vig_pct": round((total_impl - 1) * 100, 2),
        })

    vig_df = pd.DataFrame(rows)
    per_book = vig_df.groupby("bookmaker")["vig_pct"].mean().round(2).sort_values()

    return {
        "per_book": per_book.to_dict(),
        "avg_vig": round(vig_df["vig_pct"].mean(), 2),
        "sharpest": per_book.index[0] if len(per_book) > 0 else None,
        "softest": per_book.index[-1] if len(per_book) > 0 else None,
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STOCK SIGNALS AGGREGATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def aggregate_stock_signals(stocks: list[dict]) -> dict:
    """
    Summarise signal counts across all tickers.
    Returns a digest suitable for Claude prompts and JSON output.
    """
    signal_counts: dict[str, list[str]] = {}
    alerts: list[dict] = []

    for s in stocks:
        if "error" in s:
            continue
        tk = s["ticker"]
        for sig in s.get("signals", []):
            signal_counts.setdefault(sig, []).append(tk)
            alerts.append({"ticker": tk, "signal": sig})

    overbought = signal_counts.get("overbought", [])
    oversold = signal_counts.get("oversold", [])
    volume_spikes = signal_counts.get("high_volume_spike", [])

    return {
        "total_tickers": len([s for s in stocks if "error" not in s]),
        "overbought": overbought,
        "oversold": oversold,
        "volume_spikes": volume_spikes,
        "golden_crosses": signal_counts.get("golden_cross_forming", []),
        "death_crosses": signal_counts.get("death_cross_forming", []),
        "above_bb": signal_counts.get("above_upper_bb", []),
        "below_bb": signal_counts.get("below_lower_bb", []),
        "alerts": alerts,
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  BUILD FULL ANALYSIS PAYLOAD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_analysis(
    odds_df: pd.DataFrame,
    odds_meta: dict,
    stocks: list[dict],
    stock_meta: dict,
) -> dict:
    """
    Run all analyses and return a unified dict ready for
    JSON serialization and Claude prompts.
    """
    log.info("Running analysis pipeline …")

    arb = scan_arbitrage(odds_df)
    movement = analyze_odds_movement(odds_df)
    vig = analyze_vig(odds_df)
    signals = aggregate_stock_signals(stocks)

    # Extract just the stats for the stock summary
    stock_stats = [s["stats"] for s in stocks if "stats" in s]

    arb_opps = [a for a in arb if a["is_arbitrage"]]
    top_movement = movement[:15]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "odds_meta": odds_meta,
        "stock_meta": stock_meta,
        "arbitrage": {
            "count": len(arb_opps),
            "opportunities": arb_opps,
            "total_potential_profit": round(sum(a["guaranteed_profit"] for a in arb_opps), 2),
        },
        "odds_movement": {
            "top_spreads": top_movement,
            "highest_spread": top_movement[0] if top_movement else None,
        },
        "vig_analysis": vig,
        "stock_stats": stock_stats,
        "stock_signals": signals,
        "stocks_detail": stocks,
    }
