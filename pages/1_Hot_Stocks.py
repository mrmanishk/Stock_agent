from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

from shorting import (CURRENCY, DEFAULTS, MARKET_NOTES, UNIT, default_levels, is_candidate,
                      market_kind, short_plan, short_table, squeeze_risk)
from strategies import (ALL_UNIVERSES as UNIVERSES, RATING_ICON, STRATEGY_INFO, STRATEGY_ORDER,
                        run_strategy_scan)

st.set_page_config(page_title="Hot Stocks Today", page_icon="🔥", layout="wide")
st.title("🔥 Today's Hot Stocks")
st.caption("Ratings from four classic strategies + news mood · Educational use only · Not investment advice")

TIMEFRAMES = {
    "1 min · today": ("1d", "1m"),
    "5 min · 5 days": ("5d", "5m"),
    "15 min · 1 month": ("1mo", "15m"),
    "Daily · 6 months": ("6mo", "1d"),
}
RATINGS = list(RATING_ICON.keys())
RATING_COLORS = {"Super Bullish": "#00a86b", "Bullish": "#7bc96f",
                 "Neutral / Hold": "#f4c542", "Bearish": "#e5484d"}
STATE_BADGE = {"active": ":green[ACTIVE]", "watch": ":orange[WATCH]", "none": ":gray[NO SETUP]"}


@st.cache_data(ttl=900, show_spinner=False)  # scan results: refresh at most every 15 minutes
def cached_scan(universe):
    return run_strategy_scan(UNIVERSES[universe])


@st.cache_data(ttl=20, show_spinner=False)  # price data: avoid hammering Yahoo
def fetch_prices(symbol, period, interval):
    try:
        df = yf.Ticker(symbol).history(period=period, interval=interval)
    except Exception:
        return pd.DataFrame()
    if not df.empty and df.index.tz is not None:
        df.index = df.index.tz_localize(None)  # keep exchange wall-clock time
    return df


def build_chart(df, symbol, interval):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price"), row=1, col=1)
    up = df["Close"] >= df["Open"]
    colors = ["rgba(38,166,154,0.7)" if u else "rgba(239,83,80,0.7)" for u in up]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                         marker_color=colors), row=2, col=1)
    if not symbol.endswith("-USD"):  # crypto trades 24/7, so there are no gaps to hide
        breaks = [dict(bounds=["sat", "mon"])]
        if interval != "1d":
            hours = [15.5, 9.25] if symbol.endswith((".NS", ".BO")) else [16, 9.5]
            breaks.append(dict(bounds=hours, pattern="hour"))
        fig.update_xaxes(rangebreaks=breaks)
    fig.update_layout(title=f"{symbol} — live chart", height=520,
                      xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
    return fig


# ---------------------------------------------------------------------------
# Scan controls
# ---------------------------------------------------------------------------
c1, c2 = st.columns([3, 1])
with c1:
    universe = st.selectbox("Market", list(UNIVERSES.keys()))
with c2:
    st.write("")
    st.write("")
    scan = st.button("Scan market", type="primary", use_container_width=True)

if scan:
    with st.spinner("Downloading a year of prices and reading headlines (can take up to a minute)..."):
        st.session_state["hs_scan"] = cached_scan(universe)
        st.session_state["hs_universe"] = universe

if "hs_scan" not in st.session_state:
    st.info("Pick a market and click **Scan market**.")
    st.stop()

df, news = st.session_state["hs_scan"]
if df.empty:
    st.error("No data came back. Check your internet connection and try again.")
    st.stop()

st.caption(f"{st.session_state['hs_universe']} · daily candles up to {df['asof'].max()} · "
           "each stock is checked for Trend Following, Breakout, Mean Reversion and Swing setups.")

# ---------------------------------------------------------------------------
# Rating summary, view switch and filters
# ---------------------------------------------------------------------------
counts = df["Rating"].value_counts()
m1, m2, m3, m4 = st.columns(4)
for col, name in zip((m1, m2, m3, m4), RATINGS):
    col.metric(RATING_ICON[name], int(counts.get(name, 0)))

mode = st.radio("View", ["📈 Ratings & strategies", "🔻 Short-sell candidates"], horizontal=True)
short_mode = mode.startswith("🔻")

with st.expander("How the rating works"):
    st.markdown(
        "Each stock earns points for the setups that are **active** (Trend Following 3, Breakout 3, "
        "Swing 2, Mean Reversion 1), plus small points for RSI, volume, 5-day momentum and news mood. "
        "Bearish setups subtract the same way.\n\n"
        "- **🚀 Super Bullish:** score 7+ and either a confirmed uptrend or a volume-confirmed breakout\n"
        "- **🟢 Bullish:** score 3 to 6\n"
        "- **🟡 Neutral / Hold:** score -2 to 2\n"
        "- **🔴 Bearish:** score -3 or lower\n\n"
        "A rating describes what the chart is doing now. It is not a prediction, and top-rated stocks "
        "can and do fall."
    )

CFG_ALL = {
    "Price": st.column_config.NumberColumn(format="%.2f"),
    "Day %": st.column_config.NumberColumn(format="%+.2f"),
    "5d %": st.column_config.NumberColumn(format="%+.2f"),
    "1m %": st.column_config.NumberColumn(format="%+.2f"),
    "RSI": st.column_config.NumberColumn(format="%.0f"),
    "ADX": st.column_config.NumberColumn(format="%.0f"),
    "Volume x": st.column_config.NumberColumn(format="%.1fx"),
    "ATR %": st.column_config.NumberColumn(format="%.2f"),
    "News mood": st.column_config.NumberColumn(format="%+.2f"),
}
CFG_SHORT = {
    "Price": st.column_config.NumberColumn(format="%.4g"),
    "Day %": st.column_config.NumberColumn(format="%+.2f"),
    "5d %": st.column_config.NumberColumn(format="%+.2f"),
    "RSI": st.column_config.NumberColumn(format="%.0f"),
    "ATR %": st.column_config.NumberColumn(format="%.2f"),
    "Sell at (ref.)": st.column_config.NumberColumn(format="%.4g"),
    "Cover if wrong (stop)": st.column_config.NumberColumn(format="%.4g"),
    "Cover at (target)": st.column_config.NumberColumn(format="%.4g"),
    "Reward : risk": st.column_config.NumberColumn(format="%.1f"),
}

if short_mode:
    st.markdown("#### How short selling works")
    s1, s2, s3 = st.columns(3)
    with s1:
        with st.container(border=True):
            st.markdown("**1. Borrow & sell**")
            st.write("You borrow shares through a margin account or trading platform and sell them at "
                     "the current market price. The cash you receive is held as collateral.")
    with s2:
        with st.container(border=True):
            st.markdown("**2. Wait for a drop**")
            st.write("If the price falls, you wait until it reaches your target. If it rises instead, "
                     "you cover at your stop to limit the loss.")
    with s3:
        with st.container(border=True):
            st.markdown("**3. Buy back (cover)**")
            st.write("You buy the same number of shares back at the lower price and return them to the "
                     "lender. Your profit is the price difference, minus fees and borrowing cost.")
    st.warning("Losses on a short are **not capped**: a price can rise without limit, and short squeezes "
               "can hit fast. Use a stop, keep the size small, and read the rules for your market in "
               "the **Short-sell plan** tab below. In India, retail cash-market shorts must be closed "
               "the same day.")

    cand = short_table(df)
    if cand.empty:
        st.info("No short-sell candidates right now. That is normal when the market is rising.")
        st.stop()
    risk_filter = st.multiselect("Squeeze risk", ["Low", "Medium", "High"],
                                 default=["Low", "Medium", "High"])
    view = cand[cand["Squeeze risk"].isin(risk_filter)].reset_index(drop=True)
    if view.empty:
        st.info("No candidates match that squeeze-risk filter.")
        st.stop()
    table, cfg = view, CFG_SHORT
    st.subheader("Short-sell candidates")
    st.caption("Most bearish first. Stop and target are **buy-back (cover) prices** built from each "
               "stock's own chart levels and volatility. 👆 Click a row for the full plan.")
else:
    f1, f2 = st.columns([3, 2])
    with f1:
        chosen = st.multiselect("Rating", RATINGS, default=RATINGS[:3])
    with f2:
        strategy_filter = st.selectbox("Strategy", ["All setups"] + STRATEGY_ORDER)

    view = df[df["Rating"].isin(chosen)]
    if strategy_filter != "All setups":
        view = view[view[f"has_{strategy_filter}"]].sort_values(f"str_{strategy_filter}", ascending=False)
    view = view.reset_index(drop=True)
    if view.empty:
        st.info("No stocks match these filters right now. That is common on quiet days.")
        st.stop()
    table = view[["Symbol", "Rating label", "Score", "Setups", "Price", "Day %", "5d %", "1m %",
                  "RSI", "ADX", "Volume x", "ATR %", "News mood"]].rename(columns={"Rating label": "Rating"})
    cfg = CFG_ALL
    st.subheader("Ranked list")
    st.caption("👆 Click a row to open its live chart and strategy guidance below.")

event = st.dataframe(
    table, use_container_width=True, hide_index=True,
    on_select="rerun", selection_mode="single-row",
    key="hs_table_short" if short_mode else "hs_table_all", column_config=cfg,
)

selected_rows = event.selection.rows
if selected_rows and selected_rows[0] < len(view):
    symbol = view.iloc[selected_rows[0]]["Symbol"]
else:
    symbol = st.selectbox("…or pick a stock", view["Symbol"].tolist())
row = df[df["Symbol"] == symbol].iloc[0]

# ---------------------------------------------------------------------------
# Selected stock
# ---------------------------------------------------------------------------
st.divider()
st.subheader(f"{symbol} · {row['Rating label']} · score {row['Score']}")
st.caption(f"Strongest active setup: {row['Primary setup']}")

tab_chart, tab_guide, tab_levels, tab_news, tab_short = st.tabs(
    ["📈 Live chart", "🧭 Strategy guidance", "📏 Key levels", "📰 News", "🔻 Short-sell plan"])

with tab_chart:
    t1, t2 = st.columns([2, 1])
    with t1:
        tf_name = st.selectbox("Timeframe", list(TIMEFRAMES.keys()), index=1)
    with t2:
        st.write("")
        st.write("")
        auto = st.checkbox("Auto-refresh (30s)", value=True)
    period, interval = TIMEFRAMES[tf_name]

    @st.fragment(run_every=30 if auto else None)
    def live_chart():
        data = fetch_prices(symbol, period, interval)
        if data.empty:
            st.warning("No price data returned. The market may be closed or the symbol unsupported.")
            return
        last = float(data["Close"].iloc[-1])
        first = float(data["Open"].iloc[0])
        a, b, c, d = st.columns(4)
        a.metric("Last price", f"{last:.2f}", f"{(last / first - 1) * 100:+.2f}% in window")
        b.metric("High", f"{data['High'].max():.2f}")
        c.metric("Low", f"{data['Low'].min():.2f}")
        d.metric("Updated", datetime.now().strftime("%H:%M:%S"))
        st.plotly_chart(build_chart(data, symbol, interval), use_container_width=True)
        st.caption("Data from Yahoo Finance; may be delayed up to ~15 minutes depending on the exchange.")

    live_chart()

with tab_guide:
    st.markdown("**Why this rating**")
    for w in row["why"] or ["No strong readings either way."]:
        st.write(f"• {w}")
    st.caption("Levels below are reference points built from this stock's own volatility (ATR) and "
               "chart levels. They are examples to study, not instructions. Always decide your own "
               "stop and position size first.")

    for name in STRATEGY_ORDER:
        r = row["strategies"][name]
        info = STRATEGY_INFO[name]
        with st.container(border=True):
            side = f" · {r['side'].title()}" if r["side"] else ""
            st.markdown(f"**{name}** {STATE_BADGE[r['state']]}{side}")
            st.caption(f"Typical holding period: {info['horizon']}")
            st.write(r["status"])
            for w in r["why"]:
                st.write(f"• {w}")

            lv = r["levels"]
            if r["state"] != "none" and lv:
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Entry (ref.)", f"{lv['entry']:.2f}")
                k2.metric("Stop (ref.)", f"{lv['stop']:.2f}")
                k3.metric("Target 1", f"{lv['target1']:.2f}")
                k4.metric("Target 2", f"{lv['target2']:.2f}")
                k5.metric("Reward : risk", f"{lv['rr']:.1f} : 1")
                if lv["rr"] < 1.5:
                    st.warning("Reward-to-risk to Target 1 is below 1.5 : 1. Many traders skip setups "
                               "like this or wait for a better entry.")
            elif r["state"] == "none":
                st.caption(f"What would trigger it: {info['trigger']}")

            with st.expander("How this strategy is traded"):
                st.write(f"**Idea:** {info['idea']}")
                st.write(f"**Entry:** {info['entry']}")
                st.write(f"**Exit:** {info['exit']}")
                st.write(f"**Main risk:** {info['risk']}")

with tab_levels:
    last = row["Price"]
    levels = pd.DataFrame(
        [(k, v, (v / last - 1) * 100 if k != "ATR (14 days)" else None)
         for k, v in row["key_levels"].items()],
        columns=["Level", "Price", "Distance from last close %"],
    )
    st.dataframe(levels, hide_index=True, use_container_width=True, column_config={
        "Price": st.column_config.NumberColumn(format="%.2f"),
        "Distance from last close %": st.column_config.NumberColumn(format="%+.2f"),
    })
    st.caption(f"Last close {last:.2f} · ATR is {row['ATR %']:.2f}% of price.")
    st.info("**For intraday traders:** treat these daily levels (previous day high/low, 20-day high/low, "
            "moving averages) as the map, then look for entries on the 5-minute chart. The Intraday "
            "Desk page has a scanner, risk calculator and paper journal for that.")

with tab_news:
    heads = news.get(symbol, [])
    if heads:
        for title, link in heads[:8]:
            st.markdown(f"- [{title}]({link})")
    else:
        st.caption("Headlines are only fetched for the 15 stocks with the strongest readings.")

with tab_short:
    kind = market_kind(symbol)
    cur, unit, dflt = CURRENCY[kind], UNIT[kind], DEFAULTS[kind]
    price = float(row["Price"])
    pf = "%.2f" if price >= 10 else "%.4f" if price >= 0.1 else "%.8f"

    def fp(v):
        return f"{v:,.2f}" if v >= 10 else f"{v:.4f}" if v >= 0.1 else f"{v:.8f}"

    def fm(v):
        return f"{'-' if v < 0 else ''}{cur}{abs(v):,.0f}"

    if not is_candidate(row):
        st.info(f"{symbol} is rated {row['Rating']}, so it is not a short-sell candidate right now. "
                "You can still use the planner below to study a trade.")

    level, reasons = squeeze_risk(row)
    st.markdown(f"**Squeeze risk: {level}**")
    for w in reasons:
        st.write(f"• {w}")
    with st.expander("Rules and costs in this market", expanded=True):
        for note in MARKET_NOTES[kind]:
            st.write(f"• {note}")

    source, e0, s0, t0, _ = default_levels(row)
    st.caption(f"Reference levels come from: {source}. Edit them to your own plan.")
    k1, k2, k3 = st.columns(3)
    entry = k1.number_input("Sell (short) price", min_value=1e-9, value=float(e0), step=price * 0.002,
                            format=pf, key=f"sp_entry_{symbol}")
    stop = k2.number_input("Stop: cover if price rises to", min_value=1e-9, value=float(s0),
                           step=price * 0.002, format=pf, key=f"sp_stop_{symbol}")
    target = k3.number_input("Target: cover if price falls to", min_value=1e-9, value=float(t0),
                             step=price * 0.002, format=pf, key=f"sp_target_{symbol}")

    q1, q2, q3 = st.columns(3)
    capital = q1.number_input(f"Capital ({cur})", min_value=1000.0, value=100000.0, step=10000.0,
                              key="sp_capital")
    risk_pct = q2.number_input("Risk per trade (% of capital)", min_value=0.1, max_value=5.0, value=1.0,
                               step=0.1, key="sp_risk")
    margin_pct = q3.number_input("Margin required (% of position)", min_value=1.0, max_value=100.0,
                                 value=dflt["margin_pct"], step=5.0, key=f"sp_margin_{kind}")
    r1, r2, r3 = st.columns(3)
    borrow = r1.number_input("Borrow / funding cost (% per year)", min_value=0.0, max_value=200.0,
                             value=dflt["borrow_fee_pct_yr"], step=0.5, key=f"sp_borrow_{kind}")
    days = r2.number_input("Days you expect to hold", min_value=0, max_value=365,
                           value=dflt["hold_days"], step=1, key=f"sp_days_{kind}")
    fee = r3.number_input("Trading fees (% per side)", min_value=0.0, max_value=2.0,
                          value=dflt["fee_pct"], step=0.01, format="%.3f", key=f"sp_fee_{kind}")
    st.caption("Margin, borrow cost and fees vary a lot by broker and stock. These are starting guesses, "
               "so replace them with your broker's real numbers.")

    try:
        p = short_plan(entry, stop, target, capital, risk_pct, margin_pct, borrow, days, fee,
                       fractional=(kind == "crypto"))
    except ValueError as err:
        st.error(str(err))
        p = None

    if p:
        if p["qty"] <= 0:
            st.warning("With these rules the position size is zero. Use a tighter stop, a higher risk "
                       "limit, or more margin.")
        else:
            qty_txt = f"{p['qty']:,}" if kind != "crypto" else f"{p['qty']:,.4f}"
            st.markdown("##### Your trade, step by step")
            t1, t2, t3 = st.columns(3)
            with t1:
                with st.container(border=True):
                    st.markdown("**1. Borrow & sell**")
                    st.write(f"Borrow {qty_txt} {unit} and sell at {fp(entry)}. You receive "
                             f"{fm(p['proceeds'])}, which stays as collateral and is not free cash.")
            with t2:
                with st.container(border=True):
                    st.markdown("**2. Wait for a drop**")
                    st.write(f"Plan to take profit if the price falls to {fp(target)}. If it rises to "
                             f"{fp(stop)} instead, cover to cap the loss.")
            with t3:
                with st.container(border=True):
                    st.markdown("**3. Buy back (cover)**")
                    st.write(f"Buy back the same {unit} and return them. At the target you net "
                             f"**{fm(p['net_at_target'])}**; at the stop you net "
                             f"**{fm(p['net_at_stop'])}** (after fees and borrow cost).")

            v1, v2, v3, v4 = st.columns(4)
            v1.metric("Quantity", qty_txt, f"limited by {p['limited_by']}", delta_color="off")
            v2.metric("Margin needed", fm(p["margin_needed"]))
            v3.metric("Reward : risk", f"{p['rr']:.1f} : 1")
            v4.metric("Break-even cover price", fp(p["breakeven_cover"]))
            st.warning(f"Gap risk: if the price jumps {p['gap_pct']:.0f}% past your stop before you can "
                       f"cover (at {fp(p['gap_cover'])}), the loss grows to **{fm(p['net_if_gap'])}**. "
                       "Stops are not guaranteed.")
            if p["rr"] < 1.5:
                st.warning("Reward-to-risk is below 1.5 : 1. Many traders skip setups like this.")

    st.markdown("**What can go wrong**")
    st.write("• Unlimited loss: the price can keep rising. A stop-loss and small size are essential.")
    st.write("• Short squeeze: heavily shorted or oversold stocks can spike when shorts rush to cover.")
    st.write("• Margin call: if the price rises, your broker can demand more money or close the trade.")
    st.write("• Borrow problems: shares can become expensive to borrow or be recalled.")
    st.write("• Dividends, news and gaps against you are your cost while you are short.")
    if kind == "india":
        st.info("Same-day Indian shorts: the Intraday Desk's risk calculator (choose SHORT) applies "
                "Indian brokerage, STT and other charges.")

# ---------------------------------------------------------------------------
# Overview chart
# ---------------------------------------------------------------------------
st.divider()
fig = px.bar(df.head(15), x="Symbol", y="Score", color="Rating",
             color_discrete_map=RATING_COLORS, title="Top 15 by score", height=380)
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "⚠️ Ratings describe recent price action, volume and headline tone. They do not predict future "
    "returns, and the highest-rated stocks can fall. Not financial advice."
)