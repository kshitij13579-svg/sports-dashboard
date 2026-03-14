"""
modules/sports_betting.py
─────────────────────────
Odds fetching, implied probability, arbitrage scanner,
edge calculator, and betting ROI tracker.
"""

from __future__ import annotations
import requests
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict
from config import (
    ODDS_API_KEY, ODDS_BASE_URL, DEFAULT_REGIONS,
    DEFAULT_MARKETS, DEFAULT_ODDS_FORMAT,
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CACHED DATA FETCHING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@st.cache_data(ttl=55, show_spinner=False)
def fetch_odds(sport_key: str, markets: str = DEFAULT_MARKETS) -> list[dict]:
    """Pull upcoming-game odds — cached for ~55s to support 60s auto-refresh."""
    if not ODDS_API_KEY:
        return []
    url = f"{ODDS_BASE_URL}/sports/{sport_key}/odds"
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": DEFAULT_REGIONS,
        "markets": markets,
        "oddsFormat": DEFAULT_ODDS_FORMAT,
    }
    try:
        resp = requests.get(url, params=params, timeout=12)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return []


@st.cache_data(ttl=300, show_spinner=False)
def fetch_sports_in_season() -> list[dict]:
    """Return in-season sports — cached 5 min."""
    if not ODDS_API_KEY:
        return []
    try:
        resp = requests.get(
            f"{ODDS_BASE_URL}/sports",
            params={"apiKey": ODDS_API_KEY},
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return []


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PARSING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def implied_prob(decimal_odds: float) -> float:
    return round(1.0 / decimal_odds, 4) if decimal_odds > 0 else 0.0


def parse_odds(raw: list[dict]) -> pd.DataFrame:
    """Flatten API response → tidy DataFrame."""
    rows = []
    for ev in raw:
        base = dict(
            event_id=ev.get("id", ""),
            sport=ev.get("sport_title", ""),
            home=ev.get("home_team", ""),
            away=ev.get("away_team", ""),
            commence=ev.get("commence_time", ""),
        )
        for bm in ev.get("bookmakers", []):
            bk = bm.get("title", "")
            for mkt in bm.get("markets", []):
                mkt_key = mkt.get("key", "")
                for oc in mkt.get("outcomes", []):
                    price = oc.get("price", 0)
                    rows.append({
                        **base,
                        "bookmaker": bk,
                        "market": mkt_key,
                        "outcome": oc.get("name", ""),
                        "point": oc.get("point", None),
                        "odds": price,
                        "impl_prob": implied_prob(price),
                    })
    return pd.DataFrame(rows)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ARBITRAGE SCANNER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def scan_arbitrage(df: pd.DataFrame) -> pd.DataFrame:
    """Best-odds-per-outcome across books; flag arb if total implied < 1."""
    if df.empty:
        return pd.DataFrame()

    results = []
    for (eid, mkt), grp in df.groupby(["event_id", "market"]):
        best = {}
        for oc, sub in grp.groupby("outcome"):
            idx = sub["odds"].idxmax()
            best[oc] = {
                "odds": sub.loc[idx, "odds"],
                "book": sub.loc[idx, "bookmaker"],
                "point": sub.loc[idx, "point"],
            }
        tot = sum(1 / v["odds"] for v in best.values())
        is_arb = tot < 1.0
        edge = round((1 - tot) * 100, 3) if is_arb else 0.0
        results.append(dict(
            event_id=eid,
            market=mkt,
            home=grp["home"].iloc[0],
            away=grp["away"].iloc[0],
            commence=grp["commence"].iloc[0],
            best_odds=best,
            total_impl=round(tot, 4),
            is_arb=is_arb,
            edge_pct=edge,
        ))
    return pd.DataFrame(results).sort_values("total_impl")


def odds_movement(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-book spread per outcome per event."""
    if df.empty:
        return pd.DataFrame()
    rows = []
    for (eid, oc, mkt), grp in df.groupby(["event_id", "outcome", "market"]):
        rows.append(dict(
            event_id=eid,
            matchup=f"{grp['home'].iloc[0]} v {grp['away'].iloc[0]}",
            market=mkt,
            outcome=oc,
            min_odds=grp["odds"].min(),
            max_odds=grp["odds"].max(),
            spread=round(grp["odds"].max() - grp["odds"].min(), 3),
            avg_impl=round(grp["impl_prob"].mean(), 4),
            books=grp["bookmaker"].nunique(),
        ))
    return pd.DataFrame(rows).sort_values("spread", ascending=False)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  EDGE & KELLY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def calc_edge(true_prob: float, dec_odds: float) -> dict:
    impl = implied_prob(dec_odds)
    ev = (true_prob * (dec_odds - 1)) - (1 - true_prob)
    kelly = max((true_prob * (dec_odds - 1) - (1 - true_prob)) / (dec_odds - 1), 0) if dec_odds > 1 else 0
    return dict(
        impl_prob=impl,
        true_prob=round(true_prob, 4),
        edge_pct=round(ev * 100, 2),
        kelly=round(kelly, 4),
        half_kelly=round(kelly / 2, 4),
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ROI TRACKER  (session-state backed)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class Bet:
    id: str
    timestamp: str
    event: str
    outcome: str
    odds: float
    stake: float
    result: str = "pending"   # pending | won | lost | void
    pnl: float = 0.0

    def settle(self, result: str):
        self.result = result
        if result == "won":
            self.pnl = round(self.stake * (self.odds - 1), 2)
        elif result == "lost":
            self.pnl = -self.stake
        else:
            self.pnl = 0.0


def _bet_store() -> list[dict]:
    """Get or init the bet log in session state."""
    if "bet_log" not in st.session_state:
        st.session_state["bet_log"] = []
    return st.session_state["bet_log"]


def add_bet(event: str, outcome: str, odds: float, stake: float) -> Bet:
    ts = datetime.now(timezone.utc).isoformat()
    b = Bet(
        id=f"BET-{len(_bet_store()) + 1:04d}",
        timestamp=ts,
        event=event,
        outcome=outcome,
        odds=odds,
        stake=stake,
    )
    _bet_store().append(asdict(b))
    return b


def settle_bet(bet_id: str, result: str):
    for entry in _bet_store():
        if entry["id"] == bet_id:
            b = Bet(**entry)
            b.settle(result)
            entry.update(asdict(b))
            break


def get_bet_log_df() -> pd.DataFrame:
    log = _bet_store()
    if not log:
        return pd.DataFrame(columns=["id", "timestamp", "event", "outcome",
                                      "odds", "stake", "result", "pnl"])
    return pd.DataFrame(log)


def roi_stats(df: pd.DataFrame) -> dict:
    """Aggregate ROI metrics from bet log."""
    if df.empty:
        return dict(total_bets=0, settled=0, total_stake=0, total_pnl=0,
                    roi_pct=0, win_rate=0, avg_odds=0)
    settled = df[df["result"].isin(["won", "lost"])]
    total_stake = settled["stake"].sum()
    total_pnl = settled["pnl"].sum()
    wins = (settled["result"] == "won").sum()
    return dict(
        total_bets=len(df),
        settled=len(settled),
        pending=int((df["result"] == "pending").sum()),
        total_stake=round(total_stake, 2),
        total_pnl=round(total_pnl, 2),
        roi_pct=round(total_pnl / total_stake * 100, 2) if total_stake > 0 else 0,
        win_rate=round(wins / len(settled) * 100, 1) if len(settled) > 0 else 0,
        avg_odds=round(settled["odds"].mean(), 2) if len(settled) > 0 else 0,
    )
