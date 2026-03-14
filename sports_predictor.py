"""
pipeline/models/sports_predictor.py
════════════════════════════════════
Consensus probability model, value bet detection, and confidence scoring
for sports betting markets.

Methods:
  - Shin devig for fair probability extraction
  - Weighted consensus across bookmakers (sharp > soft)
  - +EV detection with minimum edge thresholds
  - Kelly criterion sizing (quarter/half recommended)
  - Composite confidence scoring with transparent breakdown

Disclaimer:
  This system provides analytical signals, not guarantees.
  Past calibration does not ensure future accuracy.
  Never risk capital you cannot afford to lose.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import TypedDict

import numpy as np
import pandas as pd

log = logging.getLogger("pipeline.models.sports_predictor")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CONFIGURATION — no magic numbers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CONFIG = {
    # Sharpness weights for bookmakers
    "sharp_books": ["Pinnacle", "Betfair", "Circa", "Bet365"],
    "mid_books": ["BetOnline.ag", "Bovada", "Unibet", "William Hill"],
    "soft_books": ["DraftKings", "FanDuel", "BetMGM", "PointsBet", "Caesars"],
    "sharp_weight": 3.0,
    "mid_weight": 1.5,
    "soft_weight": 1.0,

    # Value bet thresholds
    "min_edge_pct": 2.0,
    "min_books": 4,
    "min_hours_to_commence": 1.0,

    # Kelly sizing
    "kelly_fraction": 0.25,  # quarter Kelly recommended

    # Market disagreement thresholds
    "cv_threshold": 0.04,
    "sharp_delta_threshold": 0.03,
    "divergence_threshold": 0.05,

    # Confidence weights
    "confidence_weights": {
        "ev": 0.30,
        "consensus": 0.25,
        "agreement": 0.20,
        "sharp": 0.15,
        "timing": 0.10,
    },

    # EV score scaling
    "max_edge_for_scaling": 15.0,
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DATA STRUCTURES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@dataclass
class ConfidenceBreakdown:
    """Transparent breakdown of confidence score components."""
    ev_score: float = 0.0
    consensus_score: float = 0.0
    agreement_score: float = 0.0
    sharp_score: float = 0.0
    timing_score: float = 0.0

    @property
    def total(self) -> float:
        w = CONFIG["confidence_weights"]
        return (
            self.ev_score * w["ev"]
            + self.consensus_score * w["consensus"]
            + self.agreement_score * w["agreement"]
            + self.sharp_score * w["sharp"]
            + self.timing_score * w["timing"]
        )


@dataclass
class ValueBet:
    """A detected +EV betting opportunity."""
    outcome: str
    bookmaker: str
    odds: float
    implied_prob: float
    consensus_prob: float
    edge_pct: float
    kelly_full: float
    kelly_half: float
    kelly_quarter: float
    recommended_stake_pct: float
    confidence: float
    confidence_breakdown: ConfidenceBreakdown


@dataclass
class MarketSignals:
    """Cross-bookmaker disagreement signals for an event."""
    spread: dict[str, float] = field(default_factory=dict)
    cv: dict[str, float] = field(default_factory=dict)
    sharp_delta: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)


@dataclass
class ConsensusResult:
    """Fair probability consensus for an event."""
    probabilities: dict[str, float] = field(default_factory=dict)
    method: str = "shin_devig_weighted"
    n_books: int = 0
    sharp_books_used: list[str] = field(default_factory=list)
    calibrated: bool = False
    low_coverage: bool = False


@dataclass
class SportsPrediction:
    """Full prediction output for a single event."""
    event_id: str
    sport: str
    home: str
    away: str
    commence: str
    market: str
    consensus: ConsensusResult
    value_bets: list[ValueBet]
    market_signals: MarketSignals


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  1.1  SHIN DEVIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def shin_devig(odds: list[float], tol: float = 1e-8, max_iter: int = 100) -> list[float]:
    """
    Remove vig using the Shin method, which accounts for
    favourite-longshot bias.

    For an n-outcome market, solve for z in:
        Σ (√(z² + 4(1-z)·q_i²) - z) / (2(1-z)) = 1
    where q_i = 1/odds_i.

    Args:
        odds: List of decimal odds for all outcomes in a market.
        tol: Convergence tolerance for bisection.
        max_iter: Maximum bisection iterations.

    Returns:
        List of fair (de-vigged) probabilities summing to 1.0.

    Raises:
        ValueError: If odds are invalid (≤1.0 or empty).
    """
    if not odds or any(o <= 1.0 for o in odds):
        raise ValueError(f"Invalid odds: {odds}. All must be > 1.0")

    q = [1.0 / o for o in odds]
    n = len(q)

    def shin_sum(z: float) -> float:
        """Sum of Shin fair probabilities for a given z."""
        if abs(1 - z) < 1e-12:
            return float("inf")
        total = 0.0
        for qi in q:
            discriminant = z * z + 4.0 * (1.0 - z) * qi * qi
            total += (math.sqrt(discriminant) - z) / (2.0 * (1.0 - z))
        return total

    # Bisection: find z where shin_sum(z) = 1
    # z is the "insider trading" parameter, between 0 and 1
    z_lo, z_hi = 0.0, 1.0 - 1e-10

    for _ in range(max_iter):
        z_mid = (z_lo + z_hi) / 2.0
        s = shin_sum(z_mid)
        if abs(s - 1.0) < tol:
            break
        if s > 1.0:
            z_lo = z_mid
        else:
            z_hi = z_mid

    z = (z_lo + z_hi) / 2.0

    # Compute fair probabilities
    fair_probs = []
    for qi in q:
        discriminant = z * z + 4.0 * (1.0 - z) * qi * qi
        p = (math.sqrt(discriminant) - z) / (2.0 * (1.0 - z))
        fair_probs.append(p)

    # Normalise to exactly 1.0 (shouldn't be needed but safety)
    total = sum(fair_probs)
    if total > 0:
        fair_probs = [p / total for p in fair_probs]

    return fair_probs


def naive_devig(odds: list[float]) -> list[float]:
    """
    Fallback: simple proportional vig removal.
    Each fair prob = (1/odds_i) / Σ(1/odds_j).

    Args:
        odds: List of decimal odds.

    Returns:
        List of fair probabilities summing to 1.0.
    """
    if not odds or any(o <= 1.0 for o in odds):
        raise ValueError(f"Invalid odds: {odds}. All must be > 1.0")

    impl = [1.0 / o for o in odds]
    total = sum(impl)
    return [p / total for p in impl]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  1.1  CONSENSUS PROBABILITY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def _get_book_weight(bookmaker: str) -> float:
    """Return sharpness weight for a bookmaker."""
    name = bookmaker.strip()
    if name in CONFIG["sharp_books"]:
        return CONFIG["sharp_weight"]
    if name in CONFIG["mid_books"]:
        return CONFIG["mid_weight"]
    return CONFIG["soft_weight"]


def _is_sharp(bookmaker: str) -> bool:
    """Check if a bookmaker is classified as sharp."""
    return bookmaker.strip() in CONFIG["sharp_books"]


def compute_consensus(
    event_odds: pd.DataFrame,
) -> ConsensusResult:
    """
    Compute weighted consensus probability from multiple bookmakers.

    Steps:
      1. For each bookmaker, extract odds per outcome.
      2. Apply Shin devig to get fair probs per bookmaker.
      3. Weight by inverse vig (sharper books get more weight).
      4. Compute weighted average across bookmakers.

    Args:
        event_odds: DataFrame with columns [bookmaker, outcome, odds]
                    for a single event+market.

    Returns:
        ConsensusResult with fair probabilities per outcome.
    """
    outcomes = sorted(event_odds["outcome"].unique())
    n_books = event_odds["bookmaker"].nunique()

    if n_books == 0:
        return ConsensusResult(n_books=0, low_coverage=True)

    # Group by bookmaker and devig each
    book_probs: list[dict[str, float]] = []
    book_weights: list[float] = []
    sharp_used: list[str] = []

    for bk, grp in event_odds.groupby("bookmaker"):
        bk_str = str(bk)
        bk_outcomes = grp.set_index("outcome")["odds"].to_dict()

        # Need all outcomes present for this bookmaker
        if not all(oc in bk_outcomes for oc in outcomes):
            continue

        odds_list = [bk_outcomes[oc] for oc in outcomes]

        # Skip invalid odds
        if any(o <= 1.0 for o in odds_list):
            continue

        try:
            fair = shin_devig(odds_list)
        except ValueError:
            fair = naive_devig(odds_list)

        prob_dict = dict(zip(outcomes, fair))
        book_probs.append(prob_dict)

        # Weight = book sharpness weight × inverse vig
        overround = sum(1.0 / o for o in odds_list)
        inv_vig = 1.0 / overround if overround > 0 else 1.0
        weight = _get_book_weight(bk_str) * inv_vig
        book_weights.append(weight)

        if _is_sharp(bk_str):
            sharp_used.append(bk_str)

    if not book_probs:
        return ConsensusResult(n_books=0, low_coverage=True)

    # Weighted average
    total_weight = sum(book_weights)
    consensus: dict[str, float] = {oc: 0.0 for oc in outcomes}

    for prob_dict, w in zip(book_probs, book_weights):
        for oc in outcomes:
            consensus[oc] += prob_dict[oc] * w / total_weight

    # Normalise
    prob_total = sum(consensus.values())
    if prob_total > 0:
        consensus = {oc: p / prob_total for oc, p in consensus.items()}

    # Round for output
    consensus = {oc: round(p, 4) for oc, p in consensus.items()}

    low_coverage = len(book_probs) < CONFIG["min_books"]
    if low_coverage:
        log.warning(f"Low coverage: only {len(book_probs)} books (min {CONFIG['min_books']})")

    return ConsensusResult(
        probabilities=consensus,
        method="shin_devig_weighted",
        n_books=len(book_probs),
        sharp_books_used=sorted(set(sharp_used)),
        calibrated=False,
        low_coverage=low_coverage,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  1.2  MARKET DISAGREEMENT SIGNALS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def compute_market_signals(
    event_odds: pd.DataFrame,
    consensus: ConsensusResult,
) -> MarketSignals:
    """
    Compute cross-bookmaker disagreement signals.

    Signals computed per outcome:
      - SPREAD: max(odds) - min(odds)
      - CV: std(odds) / mean(odds)
      - SHARP_DELTA: sharp consensus - soft consensus

    Flags raised when thresholds exceeded.

    Args:
        event_odds: DataFrame for a single event+market.
        consensus: The computed consensus result.

    Returns:
        MarketSignals with per-outcome metrics and flags.
    """
    outcomes = sorted(event_odds["outcome"].unique())
    spreads: dict[str, float] = {}
    cvs: dict[str, float] = {}
    sharp_deltas: dict[str, float] = {}
    flags: list[str] = []

    for oc in outcomes:
        oc_odds = event_odds[event_odds["outcome"] == oc]["odds"]
        if len(oc_odds) < 2:
            continue

        spread = float(oc_odds.max() - oc_odds.min())
        mean_val = float(oc_odds.mean())
        std_val = float(oc_odds.std())
        cv = std_val / mean_val if mean_val > 0 else 0.0

        spreads[oc] = round(spread, 3)
        cvs[oc] = round(cv, 4)

        if cv > CONFIG["cv_threshold"]:
            flags.append(f"high_disagreement_{oc}")

        # Sharp vs soft delta
        oc_df = event_odds[event_odds["outcome"] == oc]
        sharp_odds = oc_df[oc_df["bookmaker"].apply(_is_sharp)]["odds"]
        soft_odds = oc_df[~oc_df["bookmaker"].apply(_is_sharp)]["odds"]

        if len(sharp_odds) > 0 and len(soft_odds) > 0:
            # Convert to implied prob for comparison
            sharp_impl = float((1.0 / sharp_odds).mean())
            soft_impl = float((1.0 / soft_odds).mean())
            delta = abs(sharp_impl - soft_impl)
            sharp_deltas[oc] = round(delta, 4)

            if delta > CONFIG["sharp_delta_threshold"]:
                flags.append(f"sharp_divergence_{oc}")

        # Check individual bookmaker divergence from consensus
        if oc in consensus.probabilities:
            cons_p = consensus.probabilities[oc]
            for _, row in oc_df.iterrows():
                bk_impl = 1.0 / row["odds"] if row["odds"] > 0 else 0
                if abs(bk_impl - cons_p) > CONFIG["divergence_threshold"]:
                    flags.append(f"outlier_{row['bookmaker']}_{oc}")

    # Deduplicate flags
    flags = sorted(set(flags))

    return MarketSignals(
        spread=spreads,
        cv=cvs,
        sharp_delta=sharp_deltas,
        flags=flags,
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  1.3  VALUE BET DETECTION (+EV)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def compute_edge(consensus_prob: float, odds: float) -> float:
    """
    Compute expected value edge.

    edge = consensus_prob × (odds - 1) - (1 - consensus_prob)

    Args:
        consensus_prob: Fair probability of outcome.
        odds: Decimal odds offered by bookmaker.

    Returns:
        Edge as a decimal (multiply by 100 for percentage).
    """
    return consensus_prob * (odds - 1.0) - (1.0 - consensus_prob)


def compute_kelly(consensus_prob: float, odds: float) -> tuple[float, float, float]:
    """
    Compute Kelly criterion stake fractions.

    full_kelly = (p × (odds - 1) - (1 - p)) / (odds - 1)

    Args:
        consensus_prob: Fair probability.
        odds: Decimal odds.

    Returns:
        (full_kelly, half_kelly, quarter_kelly) — clamped to [0, 1].
    """
    if odds <= 1.0 or consensus_prob <= 0:
        return 0.0, 0.0, 0.0

    full = (consensus_prob * (odds - 1.0) - (1.0 - consensus_prob)) / (odds - 1.0)
    full = max(0.0, min(1.0, full))
    half = full / 2.0
    quarter = full / 4.0

    return round(full, 4), round(half, 4), round(quarter, 4)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  1.4  CONFIDENCE SCORING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def compute_confidence(
    edge_pct: float,
    n_books: int,
    max_books: int,
    cv: float,
    sharp_agrees: bool,
    hours_to_commence: float,
) -> ConfidenceBreakdown:
    """
    Compute composite confidence score (0-100) with full breakdown.

    Components:
      EV_SCORE        (30%): edge_pct capped at [0, 15], scaled to [0, 100]
      CONSENSUS_SCORE (25%): n_books / max_books × 100
      AGREEMENT_SCORE (20%): (1 - CV) × 100, capped at [0, 100]
      SHARP_SCORE     (15%): 100 if sharp agrees, 0 if not
      TIMING_SCORE    (10%): >24h=100, <1h=20, linear between

    Args:
        edge_pct: Percentage edge (e.g., 3.5 means 3.5%).
        n_books: Number of bookmakers in consensus.
        max_books: Maximum possible bookmakers.
        cv: Coefficient of variation of odds.
        sharp_agrees: Whether sharp books align with signal.
        hours_to_commence: Hours until event starts.

    Returns:
        ConfidenceBreakdown with all component scores.
    """
    max_edge = CONFIG["max_edge_for_scaling"]

    # EV score: edge_pct in [0, max_edge] → [0, 100]
    ev_score = min(max(edge_pct, 0.0), max_edge) / max_edge * 100.0

    # Consensus score: how many books contribute
    consensus_score = (n_books / max(max_books, 1)) * 100.0

    # Agreement score: lower CV = higher agreement
    agreement_score = max(0.0, min(100.0, (1.0 - cv) * 100.0))

    # Sharp score: binary
    sharp_score = 100.0 if sharp_agrees else 0.0

    # Timing score: linear from 1h (20) to 24h+ (100)
    if hours_to_commence >= 24.0:
        timing_score = 100.0
    elif hours_to_commence <= 1.0:
        timing_score = 20.0
    else:
        timing_score = 20.0 + (hours_to_commence - 1.0) / 23.0 * 80.0

    return ConfidenceBreakdown(
        ev_score=round(ev_score, 1),
        consensus_score=round(consensus_score, 1),
        agreement_score=round(agreement_score, 1),
        sharp_score=round(sharp_score, 1),
        timing_score=round(timing_score, 1),
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  1.5  MAIN PREDICTION FUNCTION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def detect_value_bets(
    event_odds: pd.DataFrame,
    consensus: ConsensusResult,
    market_signals: MarketSignals,
    hours_to_commence: float,
    max_books: int = 10,
) -> list[ValueBet]:
    """
    Detect +EV value bets for a single event.

    Criteria for flagging +EV:
      - edge_pct > min_edge_pct (default 2.0%)
      - consensus derived from >= min_books bookmakers
      - event > min_hours_to_commence away

    Args:
        event_odds: DataFrame for single event+market.
        consensus: Computed consensus probabilities.
        market_signals: Market disagreement signals.
        hours_to_commence: Hours until event starts.
        max_books: Maximum possible bookmakers (for confidence).

    Returns:
        List of ValueBet objects for all +EV opportunities found.
    """
    value_bets: list[ValueBet] = []

    if not consensus.probabilities:
        return value_bets

    min_edge = CONFIG["min_edge_pct"]
    min_books = CONFIG["min_books"]
    min_hours = CONFIG["min_hours_to_commence"]

    for _, row in event_odds.iterrows():
        outcome = row["outcome"]
        odds = row["odds"]
        bookmaker = row["bookmaker"]

        if outcome not in consensus.probabilities:
            continue
        if odds <= 1.0:
            continue

        cons_prob = consensus.probabilities[outcome]
        implied_prob = 1.0 / odds
        edge = compute_edge(cons_prob, odds)
        edge_pct = edge * 100.0

        # Check +EV criteria
        if edge_pct <= min_edge:
            continue
        if consensus.n_books < min_books:
            continue
        if hours_to_commence < min_hours:
            continue

        # Kelly sizing
        full_k, half_k, quarter_k = compute_kelly(cons_prob, odds)

        # Check sharp agreement
        sharp_agrees = len(consensus.sharp_books_used) > 0

        # Get CV for this outcome
        outcome_cv = market_signals.cv.get(outcome, 0.0)

        # Confidence
        breakdown = compute_confidence(
            edge_pct=edge_pct,
            n_books=consensus.n_books,
            max_books=max_books,
            cv=outcome_cv,
            sharp_agrees=sharp_agrees,
            hours_to_commence=hours_to_commence,
        )

        # Reduce confidence if low coverage
        confidence = breakdown.total
        if consensus.low_coverage:
            confidence *= 0.70

        vb = ValueBet(
            outcome=outcome,
            bookmaker=bookmaker,
            odds=round(odds, 3),
            implied_prob=round(implied_prob, 4),
            consensus_prob=round(cons_prob, 4),
            edge_pct=round(edge_pct, 2),
            kelly_full=full_k,
            kelly_half=half_k,
            kelly_quarter=quarter_k,
            recommended_stake_pct=round(quarter_k * 100, 1),
            confidence=round(confidence, 1),
            confidence_breakdown=breakdown,
        )
        value_bets.append(vb)

        log.info(
            f"  +EV: {outcome} @ {bookmaker} odds={odds:.2f} "
            f"edge={edge_pct:.1f}% conf={confidence:.0f} "
            f"kelly_q={quarter_k:.3f}"
        )

    # Sort by edge descending
    value_bets.sort(key=lambda vb: -vb.edge_pct)
    return value_bets


def predict_event(
    event_odds: pd.DataFrame,
    event_info: dict,
    max_books: int = 10,
) -> SportsPrediction:
    """
    Generate full prediction for a single event.

    Orchestrates: consensus → market signals → value bet detection.

    Args:
        event_odds: DataFrame with [bookmaker, outcome, odds] for one event+market.
        event_info: Dict with event_id, sport, home, away, commence, market.
        max_books: Maximum bookmakers for confidence normalisation.

    Returns:
        SportsPrediction with consensus, value bets, and market signals.
    """
    # Compute consensus
    consensus = compute_consensus(event_odds)

    # Compute market signals
    market_signals = compute_market_signals(event_odds, consensus)

    # Hours to commence
    hours_to_commence = 24.0  # default
    commence_str = event_info.get("commence", "")
    if commence_str:
        try:
            commence_dt = datetime.fromisoformat(commence_str.replace("Z", "+00:00"))
            now = datetime.now(timezone.utc)
            delta = (commence_dt - now).total_seconds() / 3600.0
            hours_to_commence = max(0.0, delta)
        except (ValueError, TypeError):
            pass

    # Detect value bets
    value_bets = detect_value_bets(
        event_odds, consensus, market_signals,
        hours_to_commence, max_books,
    )

    return SportsPrediction(
        event_id=event_info.get("event_id", ""),
        sport=event_info.get("sport", ""),
        home=event_info.get("home", ""),
        away=event_info.get("away", ""),
        commence=commence_str,
        market=event_info.get("market", "h2h"),
        consensus=consensus,
        value_bets=value_bets,
        market_signals=market_signals,
    )


def predict_all_events(odds_df: pd.DataFrame) -> list[dict]:
    """
    Generate predictions for all events in the odds DataFrame.

    Args:
        odds_df: Full odds DataFrame from collectors.collect_all_odds().

    Returns:
        List of prediction dicts (serialisable).
    """
    if odds_df.empty:
        log.warning("No odds data — skipping sports predictions")
        return []

    predictions: list[dict] = []
    max_books = odds_df["bookmaker"].nunique()

    for (eid, mkt), grp in odds_df.groupby(["event_id", "market"]):
        event_info = {
            "event_id": eid,
            "sport": grp["sport"].iloc[0],
            "home": grp["home"].iloc[0],
            "away": grp["away"].iloc[0],
            "commence": grp["commence"].iloc[0],
            "market": mkt,
        }

        pred = predict_event(grp, event_info, max_books)
        predictions.append(_prediction_to_dict(pred))

    ev_count = sum(1 for p in predictions if p["value_bets"])
    log.info(
        f"Sports predictions complete: {len(predictions)} events, "
        f"{ev_count} with +EV opportunities"
    )
    return predictions


def _prediction_to_dict(pred: SportsPrediction) -> dict:
    """Convert a SportsPrediction to a JSON-serialisable dict."""
    return {
        "event_id": pred.event_id,
        "sport": pred.sport,
        "home": pred.home,
        "away": pred.away,
        "commence": pred.commence,
        "market": pred.market,
        "consensus": {
            "probabilities": pred.consensus.probabilities,
            "method": pred.consensus.method,
            "n_books": pred.consensus.n_books,
            "sharp_books_used": pred.consensus.sharp_books_used,
            "calibrated": pred.consensus.calibrated,
            "low_coverage": pred.consensus.low_coverage,
        },
        "value_bets": [
            {
                "outcome": vb.outcome,
                "bookmaker": vb.bookmaker,
                "odds": vb.odds,
                "implied_prob": vb.implied_prob,
                "consensus_prob": vb.consensus_prob,
                "edge_pct": vb.edge_pct,
                "kelly_full": vb.kelly_full,
                "kelly_half": vb.kelly_half,
                "kelly_quarter": vb.kelly_quarter,
                "recommended_stake_pct": vb.recommended_stake_pct,
                "confidence": vb.confidence,
                "confidence_breakdown": {
                    "ev_score": vb.confidence_breakdown.ev_score,
                    "consensus_score": vb.confidence_breakdown.consensus_score,
                    "agreement_score": vb.confidence_breakdown.agreement_score,
                    "sharp_score": vb.confidence_breakdown.sharp_score,
                    "timing_score": vb.confidence_breakdown.timing_score,
                },
            }
            for vb in pred.value_bets
        ],
        "market_signals": {
            "spread": pred.market_signals.spread,
            "cv": pred.market_signals.cv,
            "sharp_delta": pred.market_signals.sharp_delta,
            "flags": pred.market_signals.flags,
        },
    }
