"""
app.py — Sports & Markets Trading Terminal
============================================
Run:  streamlit run app.py
"""

from __future__ import annotations
import time
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timezone

from config import (
    ODDS_API_KEY, ANTHROPIC_API_KEY, SPORTS_LIST,
    DEFAULT_TICKERS, COLORS, PLOTLY_LAYOUT,
    ODDS_REFRESH_INTERVAL,
)
from modules.sports_betting import (
    fetch_odds, parse_odds, scan_arbitrage, odds_movement,
    calc_edge, add_bet, settle_bet, get_bet_log_df, roi_stats,
)
from modules.stock_analysis import (
    fetch_stock, quick_stats, fetch_info,
    chart_price, chart_rsi, chart_macd,
    add_position, remove_position, get_portfolio_df, portfolio_chart,
)
from modules.ai_insights import (
    analyze_betting, analyze_stocks, daily_summary, ask_question,
)
from utils.helpers import fmt_pct, pnl_color, rsi_label, utc_fmt, sparkline_html

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE CONFIG & TERMINAL CSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

st.set_page_config(
    page_title="TERMINAL | Betting & Markets",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Terminal-grade CSS injection ─────────────────────────────────────
st.markdown(f"""
<style>
/* ── Import terminal font ── */
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@300;400;500;600&display=swap');

/* ── Root overrides ── */
:root {{
    --bg:           {COLORS["bg"]};
    --surface:      {COLORS["surface"]};
    --surface-alt:  {COLORS["surface_alt"]};
    --border:       {COLORS["border"]};
    --text:         {COLORS["text"]};
    --text-dim:     {COLORS["text_dim"]};
    --text-muted:   {COLORS["text_muted"]};
    --accent:       {COLORS["accent"]};
    --profit:       {COLORS["profit"]};
    --loss:         {COLORS["loss"]};
    --warn:         {COLORS["warn"]};
}}

html, body, [data-testid="stAppViewContainer"],
[data-testid="stApp"] {{
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace !important;
}}
.block-container {{ padding: 0.5rem 1rem 1rem 1rem; max-width: 100%; }}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}}
[data-testid="stSidebar"] * {{
    font-family: 'JetBrains Mono', monospace !important;
}}

/* ── Metrics ── */
[data-testid="stMetric"] {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 10px 14px;
}}
[data-testid="stMetricLabel"] {{
    font-size: 0.65rem !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted) !important;
}}
[data-testid="stMetricValue"] {{
    font-size: 1.15rem !important;
    font-weight: 600 !important;
    font-family: 'JetBrains Mono', monospace !important;
}}

/* ── Tabs ── */
[data-testid="stTabs"] button {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 8px 16px !important;
    border-radius: 2px !important;
}}
[data-testid="stTabs"] button[aria-selected="true"] {{
    border-bottom: 2px solid var(--accent) !important;
    color: var(--accent) !important;
}}

/* ── Dataframes ── */
[data-testid="stDataFrame"] {{
    border: 1px solid var(--border) !important;
    border-radius: 3px !important;
}}

/* ── Expanders ── */
[data-testid="stExpander"] {{
    border: 1px solid var(--border) !important;
    border-radius: 3px !important;
    background: var(--surface) !important;
}}

/* ── Header bar ── */
.terminal-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 0 10px 0;
    border-bottom: 1px solid {COLORS["border"]};
    margin-bottom: 12px;
}}
.terminal-header .logo {{
    font-size: 1.1rem;
    font-weight: 700;
    color: {COLORS["accent"]};
    letter-spacing: 0.12em;
    font-family: 'JetBrains Mono', monospace;
}}
.terminal-header .clock {{
    font-size: 0.72rem;
    color: {COLORS["text_muted"]};
    font-family: 'IBM Plex Mono', monospace;
}}

/* ── Status pill ── */
.pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 2px;
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
}}
.pill-live {{ background: {COLORS["profit"]}22; color: {COLORS["profit"]}; border: 1px solid {COLORS["profit"]}44; }}
.pill-arb  {{ background: {COLORS["warn"]}22; color: {COLORS["warn"]}; border: 1px solid {COLORS["warn"]}44; }}
.pill-loss {{ background: {COLORS["loss"]}22; color: {COLORS["loss"]}; border: 1px solid {COLORS["loss"]}44; }}
.pill-info {{ background: {COLORS["info"]}22; color: {COLORS["info"]}; border: 1px solid {COLORS["info"]}44; }}

/* ── Section dividers ── */
.term-section {{
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {COLORS["text_muted"]};
    border-bottom: 1px solid {COLORS["border"]};
    padding-bottom: 4px;
    margin: 16px 0 10px 0;
    font-family: 'JetBrains Mono', monospace;
}}

/* ── Cards ── */
.t-card {{
    background: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 3px;
    padding: 12px 14px;
    margin-bottom: 8px;
    font-family: 'JetBrains Mono', monospace;
}}
.t-card-accent {{
    border-left: 3px solid {COLORS["accent"]};
}}

/* ── Hide default streamlit header/footer ── */
#MainMenu, header, footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HEADER BAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

now = datetime.now(timezone.utc).strftime("%Y-%m-%d  %H:%M:%S UTC")
st.markdown(f"""
<div class="terminal-header">
    <div class="logo">⬡ TERMINAL</div>
    <div style="display:flex; gap:12px; align-items:center;">
        <span class="pill pill-live">● LIVE</span>
        <span class="clock">{now}</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SIDEBAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with st.sidebar:
    st.markdown(f'<div style="font-size:0.9rem;font-weight:700;color:{COLORS["accent"]}; \
                letter-spacing:0.1em;margin-bottom:8px;">⬡ TERMINAL</div>', unsafe_allow_html=True)

    # ── API status ──
    st.markdown(f'<div class="term-section">CONNECTIONS</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.markdown(f'<span class="pill {"pill-live" if ODDS_API_KEY else "pill-loss"}"> \
                {"● ODDS" if ODDS_API_KEY else "✕ ODDS"}</span>', unsafe_allow_html=True)
    c2.markdown(f'<span class="pill {"pill-live" if ANTHROPIC_API_KEY else "pill-loss"}"> \
                {"● CLAUDE" if ANTHROPIC_API_KEY else "✕ CLAUDE"}</span>', unsafe_allow_html=True)

    # ── Sport filter ──
    st.markdown(f'<div class="term-section">SPORT FILTER</div>', unsafe_allow_html=True)
    selected_sports = st.multiselect(
        "Sports",
        options=list(SPORTS_LIST.keys()),
        default=list(SPORTS_LIST.keys())[:3],
        format_func=lambda k: SPORTS_LIST[k],
        label_visibility="collapsed",
    )

    # ── Market type ──
    market_type = st.selectbox(
        "Market", ["h2h", "spreads", "totals", "h2h,spreads,totals"],
        index=0, help="h2h = Moneyline",
    )

    # ── Auto-refresh toggle ──
    st.markdown(f'<div class="term-section">LIVE FEED</div>', unsafe_allow_html=True)
    auto_refresh = st.toggle("Auto-refresh odds", value=False)
    refresh_sec = st.slider("Interval (s)", 30, 300, 60, 10,
                            disabled=not auto_refresh)

    # ── Stocks ──
    st.markdown(f'<div class="term-section">EQUITIES</div>', unsafe_allow_html=True)
    tickers_raw = st.text_input("Tickers", ", ".join(DEFAULT_TICKERS),
                                label_visibility="collapsed")
    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
    period = st.select_slider("Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], value="6mo")

    st.markdown("---")
    st.caption(f"v2.0 · {now}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TABS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

tab_overview, tab_betting, tab_stocks, tab_portfolio, tab_roi, tab_ai = st.tabs([
    "◎ OVERVIEW",
    "⚡ ODDS BOARD",
    "◈ EQUITIES",
    "▤ PORTFOLIO",
    "▥ ROI TRACKER",
    "◉ AI TERMINAL",
])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HELPER: fetch & cache odds across selected sports
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@st.cache_data(ttl=55, show_spinner=False)
def _load_all_odds(sports: tuple[str, ...], markets: str) -> pd.DataFrame:
    frames = []
    for sk in sports:
        raw = fetch_odds(sk, markets)
        if raw:
            frames.append(parse_odds(raw))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _load_odds():
    """Load odds into session state."""
    df = _load_all_odds(tuple(selected_sports), market_type)
    st.session_state["odds_df"] = df
    if not df.empty:
        st.session_state["arb_df"] = scan_arbitrage(df)
        st.session_state["move_df"] = odds_movement(df)
    else:
        st.session_state["arb_df"] = pd.DataFrame()
        st.session_state["move_df"] = pd.DataFrame()


# ── Load on first run ──
if "odds_df" not in st.session_state:
    _load_odds()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 1 — OVERVIEW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab_overview:
    odds_df: pd.DataFrame = st.session_state.get("odds_df", pd.DataFrame())
    arb_df: pd.DataFrame = st.session_state.get("arb_df", pd.DataFrame())

    # ── Top bar metrics ──
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("EVENTS", odds_df["event_id"].nunique() if not odds_df.empty else 0)
    m2.metric("BOOKMAKERS", odds_df["bookmaker"].nunique() if not odds_df.empty else 0)
    arb_n = int(arb_df["is_arb"].sum()) if not arb_df.empty else 0
    m3.metric("ARB OPPS", arb_n)
    m4.metric("SPORTS", len(selected_sports))
    m5.metric("TICKERS", len(tickers))

    st.markdown(f'<div class="term-section">STOCK TICKER STRIP</div>', unsafe_allow_html=True)

    # ── Stock ticker strip ──
    strip_cols = st.columns(min(len(tickers), 8))
    all_stats: list[dict] = []
    for i, tk in enumerate(tickers):
        df = fetch_stock(tk, period="5d", interval="1d")
        s = quick_stats(df, tk)
        all_stats.append(s)
        if s:
            with strip_cols[i % len(strip_cols)]:
                delta_str = fmt_pct(s["chg_pct"])
                color = COLORS["profit"] if s["chg_pct"] >= 0 else COLORS["loss"]
                st.markdown(f"""<div class="t-card" style="text-align:center;">
                    <div style="font-size:0.62rem;color:{COLORS['text_muted']};letter-spacing:0.08em;">{tk}</div>
                    <div style="font-size:1rem;font-weight:600;">${s['price']}</div>
                    <div style="font-size:0.7rem;color:{color};">{delta_str}</div>
                </div>""", unsafe_allow_html=True)
    st.session_state["stock_stats"] = all_stats

    # ── Arb highlights ──
    if arb_n > 0:
        st.markdown(f'<div class="term-section">⚡ ARBITRAGE ALERTS</div>', unsafe_allow_html=True)
        for _, row in arb_df[arb_df["is_arb"]].head(5).iterrows():
            st.markdown(f"""<div class="t-card t-card-accent">
                <span class="pill pill-arb">ARB {row['edge_pct']}%</span>
                &nbsp; <b>{row['home']}</b> vs <b>{row['away']}</b>
                &nbsp;·&nbsp; {row['market']}
                &nbsp;·&nbsp; Σ impl = {row['total_impl']}
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div class="t-card" style="color:{COLORS['text_muted']};">
            No arbitrage opportunities detected — market is efficient.
        </div>""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 2 — ODDS BOARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab_betting:
    # ── Refresh controls ──
    rc1, rc2, rc3 = st.columns([1, 1, 4])
    with rc1:
        if st.button("↻  Refresh Now", type="primary", use_container_width=True):
            _load_all_odds.clear()
            _load_odds()
    with rc2:
        if auto_refresh:
            st.markdown(f'<span class="pill pill-live">AUTO {refresh_sec}s</span>',
                        unsafe_allow_html=True)

    odds_df = st.session_state.get("odds_df", pd.DataFrame())
    arb_df = st.session_state.get("arb_df", pd.DataFrame())
    move_df = st.session_state.get("move_df", pd.DataFrame())

    if not ODDS_API_KEY:
        st.error("Set **ODDS_API_KEY** in `.env`.")
    elif odds_df.empty:
        st.info("No events. Try selecting different sports or check back later.")
    else:
        # ── Per-sport sub-filter ──
        sport_filter = st.selectbox(
            "Filter by sport",
            options=["ALL"] + sorted(odds_df["sport"].unique().tolist()),
            index=0,
        )
        view = odds_df if sport_filter == "ALL" else odds_df[odds_df["sport"] == sport_filter]

        # ── Odds table ──
        st.markdown(f'<div class="term-section">ODDS FEED — {len(view)} lines</div>',
                    unsafe_allow_html=True)
        st.dataframe(
            view[["sport", "home", "away", "bookmaker", "market", "outcome",
                  "point", "odds", "impl_prob"]]
            .sort_values(["sport", "home", "outcome", "odds"], ascending=[True, True, True, False]),
            use_container_width=True,
            height=420,
        )

        # ── Movement ──
        st.markdown(f'<div class="term-section">ODDS MOVEMENT — book spread</div>',
                    unsafe_allow_html=True)
        if not move_df.empty:
            mv = move_df if sport_filter == "ALL" else move_df[move_df["matchup"].str.contains("|".join(view["home"].unique()), case=False, na=False)]
            st.dataframe(
                mv[["matchup", "market", "outcome", "min_odds", "max_odds",
                    "spread", "avg_impl", "books"]].head(40),
                use_container_width=True,
                height=320,
            )

        # ── Arb panel ──
        st.markdown(f'<div class="term-section">ARBITRAGE SCANNER</div>',
                    unsafe_allow_html=True)
        if not arb_df.empty and arb_df["is_arb"].any():
            for _, row in arb_df[arb_df["is_arb"]].iterrows():
                with st.expander(f"⚡  {row['home']} v {row['away']}  ·  {row['market']}  ·  Edge {row['edge_pct']}%"):
                    st.write(f"**Kickoff:** {utc_fmt(row['commence'])}")
                    st.write(f"**Total implied:** {row['total_impl']}")
                    for oc, info in row["best_odds"].items():
                        pt = f" ({info['point']})" if info.get("point") else ""
                        st.code(f"  {oc}{pt}  →  {info['odds']}  @  {info['book']}")
        else:
            st.markdown(f'<div class="t-card" style="color:{COLORS["text_muted"]};">No arb windows.</div>',
                        unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 3 — EQUITIES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab_stocks:
    if not tickers:
        st.warning("Enter tickers in the sidebar.")
    else:
        # ── Stat cards ──
        st.markdown(f'<div class="term-section">TECHNICALS SNAPSHOT</div>',
                    unsafe_allow_html=True)
        stat_cols = st.columns(min(len(tickers), 6))
        for i, tk in enumerate(tickers):
            s = next((x for x in all_stats if x.get("ticker") == tk), None)
            if not s:
                continue
            with stat_cols[i % len(stat_cols)]:
                color = COLORS["profit"] if s["chg_pct"] >= 0 else COLORS["loss"]
                rsi_txt = rsi_label(s.get("rsi"))
                vol_txt = f"{s['vol_ratio']}x" if s.get("vol_ratio") else "—"
                st.markdown(f"""<div class="t-card">
                    <div style="display:flex;justify-content:space-between;align-items:baseline;">
                        <span style="font-weight:600;">{tk}</span>
                        <span style="color:{color};font-size:0.75rem;">{fmt_pct(s['chg_pct'])}</span>
                    </div>
                    <div style="font-size:1.1rem;font-weight:700;margin:4px 0;">${s['price']}</div>
                    <div style="font-size:0.6rem;color:{COLORS['text_muted']};">
                        RSI {rsi_txt}<br/>VOL {vol_txt} avg
                    </div>
                </div>""", unsafe_allow_html=True)

        # ── Chart selector ──
        st.markdown(f'<div class="term-section">CHARTS</div>', unsafe_allow_html=True)
        sel_tk = st.selectbox("Ticker", tickers, key="chart_tk")
        c_bb = st.checkbox("Bollinger Bands", value=True, key="show_bb")

        cdf = fetch_stock(sel_tk, period=period)
        if cdf.empty:
            st.error(f"No data for {sel_tk}.")
        else:
            st.plotly_chart(chart_price(cdf, sel_tk, show_bb=c_bb), use_container_width=True)
            cc1, cc2 = st.columns(2)
            with cc1:
                st.plotly_chart(chart_rsi(cdf, sel_tk), use_container_width=True)
            with cc2:
                st.plotly_chart(chart_macd(cdf, sel_tk), use_container_width=True)

            with st.expander("Raw OHLCV"):
                st.dataframe(cdf.tail(30), use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 4 — PORTFOLIO TRACKER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab_portfolio:
    st.markdown(f'<div class="term-section">ADD POSITION</div>', unsafe_allow_html=True)

    pc1, pc2, pc3, pc4 = st.columns([2, 1, 1, 1])
    with pc1:
        pf_tk = st.text_input("Ticker", "AAPL", key="pf_tk")
    with pc2:
        pf_shares = st.number_input("Shares", min_value=0.01, value=10.0, step=1.0, key="pf_sh")
    with pc3:
        pf_cost = st.number_input("Avg Cost ($)", min_value=0.01, value=150.0, step=1.0, key="pf_cost")
    with pc4:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("＋ Add", type="primary", use_container_width=True, key="pf_add"):
            add_position(pf_tk, pf_shares, pf_cost)
            st.rerun()

    # ── Portfolio table ──
    pdf = get_portfolio_df()
    if pdf.empty:
        st.info("No positions yet. Add one above.")
    else:
        st.markdown(f'<div class="term-section">POSITIONS</div>', unsafe_allow_html=True)

        # Summary row
        total_cb = pdf["cost_basis"].sum()
        total_mv = pdf["mkt_value"].sum()
        total_pnl = pdf["pnl"].sum()
        total_pnl_pct = round(total_pnl / total_cb * 100, 2) if total_cb else 0

        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("COST BASIS", f"${total_cb:,.2f}")
        pm2.metric("MKT VALUE", f"${total_mv:,.2f}")
        pnl_clr = COLORS["profit"] if total_pnl >= 0 else COLORS["loss"]
        pm3.metric("TOTAL P&L", f"${total_pnl:,.2f}", delta=fmt_pct(total_pnl_pct))
        pm4.metric("POSITIONS", len(pdf))

        # Styled table
        def _style_pnl(val):
            c = COLORS["profit"] if val >= 0 else COLORS["loss"]
            return f"color: {c}"

        styled = pdf.style.map(_style_pnl, subset=["pnl", "pnl_pct"]).format({
            "avg_cost": "${:.2f}", "cost_basis": "${:,.2f}",
            "price": "${:.2f}", "mkt_value": "${:,.2f}",
            "pnl": "${:,.2f}", "pnl_pct": "{:.2f}%",
            "shares": "{:.2f}",
        })
        st.dataframe(styled, use_container_width=True, height=300)

        # Allocation donut
        pch1, pch2 = st.columns([1, 1])
        with pch1:
            st.plotly_chart(portfolio_chart(pdf), use_container_width=True)
        with pch2:
            st.markdown(f'<div class="term-section">REMOVE POSITION</div>', unsafe_allow_html=True)
            rm_tk = st.selectbox("Select", pdf["ticker"].tolist(), key="rm_tk")
            if st.button("✕ Remove", key="rm_btn"):
                remove_position(rm_tk)
                st.rerun()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 5 — ROI TRACKER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab_roi:
    st.markdown(f'<div class="term-section">LOG A BET</div>', unsafe_allow_html=True)

    bc1, bc2, bc3, bc4 = st.columns([3, 2, 1, 1])
    with bc1:
        b_event = st.text_input("Event", placeholder="Lakers v Celtics", key="b_ev")
    with bc2:
        b_outcome = st.text_input("Outcome", placeholder="Lakers ML", key="b_oc")
    with bc3:
        b_odds = st.number_input("Odds", min_value=1.01, value=1.90, step=0.05, key="b_odds")
    with bc4:
        b_stake = st.number_input("Stake ($)", min_value=0.01, value=10.0, step=5.0, key="b_stake")

    if st.button("＋ Log Bet", type="primary", key="log_bet"):
        if b_event and b_outcome:
            add_bet(b_event, b_outcome, b_odds, b_stake)
            st.rerun()

    # ── Bet log & settlement ──
    bdf = get_bet_log_df()
    if bdf.empty:
        st.info("No bets logged yet.")
    else:
        stats = roi_stats(bdf)

        # ROI metrics
        st.markdown(f'<div class="term-section">PERFORMANCE</div>', unsafe_allow_html=True)
        rm1, rm2, rm3, rm4, rm5 = st.columns(5)
        rm1.metric("TOTAL BETS", stats["total_bets"])
        rm2.metric("WIN RATE", f"{stats['win_rate']}%")
        pnl_c = COLORS["profit"] if stats["total_pnl"] >= 0 else COLORS["loss"]
        rm3.metric("NET P&L", f"${stats['total_pnl']:,.2f}")
        rm4.metric("ROI", fmt_pct(stats["roi_pct"]))
        rm5.metric("PENDING", stats.get("pending", 0))

        # ── P&L chart ──
        settled = bdf[bdf["result"].isin(["won", "lost"])].copy()
        if not settled.empty:
            settled = settled.sort_values("timestamp")
            settled["cum_pnl"] = settled["pnl"].cumsum()
            fig_pnl = go.Figure()
            fig_pnl.add_trace(go.Scatter(
                x=list(range(len(settled))), y=settled["cum_pnl"],
                fill="tozeroy",
                line=dict(color=COLORS["accent"], width=2),
                fillcolor=f"{COLORS['accent']}11",
                name="Cum P&L",
            ))
            fig_pnl.update_layout(
                **PLOTLY_LAYOUT, height=250,
                title=dict(text="  CUMULATIVE P&L", font=dict(size=11)),
                xaxis_title="Bet #", yaxis_title="$",
            )
            st.plotly_chart(fig_pnl, use_container_width=True)

        # ── Bet log table ──
        st.markdown(f'<div class="term-section">BET LOG</div>', unsafe_allow_html=True)

        def _result_color(val):
            if val == "won":
                return f"color: {COLORS['profit']}"
            if val == "lost":
                return f"color: {COLORS['loss']}"
            return f"color: {COLORS['text_muted']}"

        styled_bets = bdf.style.map(_result_color, subset=["result"]).format({
            "odds": "{:.2f}", "stake": "${:.2f}", "pnl": "${:.2f}",
        })
        st.dataframe(styled_bets, use_container_width=True, height=300)

        # ── Settle bets ──
        pending = bdf[bdf["result"] == "pending"]
        if not pending.empty:
            st.markdown(f'<div class="term-section">SETTLE BETS</div>', unsafe_allow_html=True)
            sc1, sc2 = st.columns([3, 1])
            with sc1:
                sel_bid = st.selectbox(
                    "Bet",
                    pending["id"].tolist(),
                    format_func=lambda x: f"{x} — {pending[pending['id']==x]['event'].iloc[0]}",
                    key="settle_sel",
                )
            with sc2:
                result = st.radio("Result", ["won", "lost", "void"], horizontal=True, key="settle_res")
            if st.button("Settle", type="primary", key="settle_btn"):
                settle_bet(sel_bid, result)
                st.rerun()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 6 — AI TERMINAL
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

with tab_ai:
    if not ANTHROPIC_API_KEY:
        st.error("Set **ANTHROPIC_API_KEY** in `.env`.")
    else:
        st.markdown(f'<div class="term-section">ANALYSIS MODE</div>', unsafe_allow_html=True)

        ai_mode = st.radio(
            "mode", ["DAILY BRIEF", "ODDS ANALYSIS", "EQUITY ANALYSIS", "FREE QUERY"],
            horizontal=True, label_visibility="collapsed",
        )

        if ai_mode == "DAILY BRIEF":
            if st.button("▶  Generate", type="primary", key="ai_daily"):
                with st.spinner("◌  Claude processing …"):
                    out = daily_summary(
                        st.session_state.get("odds_df", pd.DataFrame()),
                        st.session_state.get("arb_df", pd.DataFrame()),
                        st.session_state.get("stock_stats", []),
                    )
                st.markdown(f'<div class="t-card">{out}</div>', unsafe_allow_html=True)

        elif ai_mode == "ODDS ANALYSIS":
            if st.button("▶  Generate", type="primary", key="ai_odds"):
                with st.spinner("◌  Claude processing …"):
                    out = analyze_betting(
                        st.session_state.get("odds_df", pd.DataFrame()),
                        st.session_state.get("arb_df", pd.DataFrame()),
                    )
                st.markdown(out)

        elif ai_mode == "EQUITY ANALYSIS":
            if st.button("▶  Generate", type="primary", key="ai_eq"):
                with st.spinner("◌  Claude processing …"):
                    out = analyze_stocks(st.session_state.get("stock_stats", []))
                st.markdown(out)

        elif ai_mode == "FREE QUERY":
            q = st.text_area("Query", placeholder="e.g. Which NBA games have the widest odds spreads?",
                             key="ai_q", height=80)
            if st.button("▶  Ask", type="primary", key="ai_ask") and q:
                ctx = ""
                if "stock_stats" in st.session_state:
                    ctx += f"Stock data: {st.session_state['stock_stats']}\n"
                odf = st.session_state.get("odds_df", pd.DataFrame())
                if not odf.empty:
                    ctx += f"Odds snapshot:\n{odf.head(25).to_csv(index=False)}"
                with st.spinner("◌  Claude processing …"):
                    out = ask_question(q, ctx)
                st.markdown(out)

        # ── Edge calculator (inline) ──
        st.markdown(f'<div class="term-section">EDGE CALCULATOR</div>', unsafe_allow_html=True)
        ec1, ec2 = st.columns(2)
        with ec1:
            e_prob = st.slider("True probability (%)", 1, 99, 55, 1, key="e_prob") / 100
        with ec2:
            e_odds = st.number_input("Book odds (decimal)", 1.01, 100.0, 1.90, 0.05,
                                     format="%.2f", key="e_odds")

        edge = calc_edge(e_prob, e_odds)
        em1, em2, em3, em4, em5 = st.columns(5)
        em1.metric("IMPL PROB", f"{edge['impl_prob']*100:.1f}%")
        em2.metric("TRUE PROB", f"{edge['true_prob']*100:.1f}%")
        em3.metric("EDGE", f"{edge['edge_pct']}%")
        em4.metric("KELLY", f"{edge['kelly']*100:.1f}%")
        em5.metric("½ KELLY", f"{edge['half_kelly']*100:.1f}%")

        if edge["edge_pct"] > 0:
            st.success(f"✅  Positive EV. Kelly: **{edge['kelly']*100:.1f}%** of bankroll.")
        else:
            st.error("❌  Negative EV — pass.")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  AUTO-REFRESH
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if auto_refresh:
    time.sleep(refresh_sec)
    _load_all_odds.clear()
    st.rerun()
