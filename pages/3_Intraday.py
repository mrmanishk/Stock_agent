from datetime import datetime, timezone

import plotly.graph_objects as go
import streamlit as st

import intraday as it
from screener import UNIVERSES

st.set_page_config(page_title="Intraday Desk", page_icon="⚡", layout="wide")
st.title("⚡ Intraday Desk")
st.caption("Scanner · Risk calculator · Paper-trading journal · Educational use only · Not investment advice")

# ---------------------------------------------------------------------------
# Sidebar: your risk rules and cost model
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Your risk rules")
    capital = st.number_input("Trading capital (₹)", min_value=10000.0, max_value=100000000.0,
                              value=100000.0, step=10000.0)
    risk_pct = st.number_input("Risk per trade (% of capital)", min_value=0.1, max_value=5.0,
                               value=1.0, step=0.1,
                               help="The most you accept to lose if the stop is hit. Many traders use 0.5-1%.")
    daily_loss_pct = st.number_input("Daily loss limit (% of capital)", min_value=0.5, max_value=10.0,
                                     value=2.0, step=0.5,
                                     help="Stop trading for the day once you lose this much.")
    leverage = st.number_input("Leverage / margin multiple", min_value=1.0, max_value=20.0,
                               value=1.0, step=0.5,
                               help="1 = only your own cash. Margin multiplies both gains and losses.")
    with st.expander("Cost model (approximate, editable)"):
        st.caption("Indian equity intraday. Rates change and brokers differ, so check your broker's "
                   "charge calculator.")
        costs = {
            "brokerage_pct": st.number_input("Brokerage % per order", value=it.DEFAULT_COSTS["brokerage_pct"], format="%.4f"),
            "brokerage_cap": st.number_input("Brokerage cap per order (₹)", value=it.DEFAULT_COSTS["brokerage_cap"]),
            "stt_sell_pct": st.number_input("STT % (sell side)", value=it.DEFAULT_COSTS["stt_sell_pct"], format="%.4f"),
            "txn_pct": st.number_input("Exchange charge % (both sides)", value=it.DEFAULT_COSTS["txn_pct"], format="%.5f"),
            "sebi_pct": st.number_input("SEBI fee %", value=it.DEFAULT_COSTS["sebi_pct"], format="%.5f"),
            "stamp_buy_pct": st.number_input("Stamp duty % (buy side)", value=it.DEFAULT_COSTS["stamp_buy_pct"], format="%.4f"),
            "gst_pct": st.number_input("GST % (on brokerage + fees)", value=it.DEFAULT_COSTS["gst_pct"]),
        }

# ---------------------------------------------------------------------------
# Session defaults for the risk calculator (set before its widgets exist)
# ---------------------------------------------------------------------------
st.session_state.setdefault("calc_symbol", "")
st.session_state.setdefault("calc_side", "LONG")
st.session_state.setdefault("calc_entry", 100.0)
st.session_state.setdefault("calc_stop", 99.0)
st.session_state.setdefault("calc_rr", 2.0)


def prefill(symbol, side, entry, stop):
    st.session_state.update(calc_symbol=symbol, calc_side=side,
                            calc_entry=round(float(entry), 2), calc_stop=round(float(stop), 2))
    st.toast(f"{symbol} sent to the Risk calculator tab")


@st.cache_data(ttl=120, show_spinner=False)
def cached_scan(universe):
    return it.run_intraday_scan(UNIVERSES[universe])


@st.cache_data(ttl=60, show_spinner=False)
def cached_bars(symbol):
    return it.intraday_bars(symbol)


def session_chart(symbol, row):
    bars = it.last_session(cached_bars(symbol))
    if bars.empty:
        return None
    bars = it.add_vwap(bars)
    x = bars.index.tz_localize(None) if bars.index.tz is not None else bars.index
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=x, open=bars["Open"], high=bars["High"], low=bars["Low"],
                                 close=bars["Close"], name="5-min"))
    fig.add_trace(go.Scatter(x=x, y=bars["VWAP"], name="VWAP", line=dict(width=2, color="orange")))
    fig.add_hline(y=row["OR High"], line_dash="dot", line_color="green",
                  annotation_text="Opening range high")
    fig.add_hline(y=row["OR Low"], line_dash="dot", line_color="red",
                  annotation_text="Opening range low")
    fig.add_hline(y=row["Prev close"], line_dash="dash", line_color="gray",
                  annotation_text="Prev close")
    fig.update_layout(title=f"{symbol} - latest session (5-minute)", height=480,
                      xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=50, b=10))
    return fig


# ---------------------------------------------------------------------------
# Daily loss limit banner (from the paper journal)
# ---------------------------------------------------------------------------
journal = it.load_journal()
today = datetime.now(timezone.utc).date().isoformat()
closed_today = journal[(journal["status"] == "CLOSED") & (journal["closed_at"].str[:10] == today)]
today_net = float(closed_today["net_pnl"].sum()) if not closed_today.empty else 0.0
limit_amt = capital * daily_loss_pct / 100
if today_net <= -limit_amt:
    st.error(f"🛑 Daily loss limit reached (₹{today_net:,.0f} vs limit ₹{limit_amt:,.0f}). "
             "Stop trading for today.")
elif today_net <= -0.7 * limit_amt:
    st.warning(f"⚠️ You are at {abs(today_net) / limit_amt * 100:.0f}% of your daily loss limit "
               f"(₹{today_net:,.0f}).")

tab_scan, tab_risk, tab_journal = st.tabs(["📡 Scanner", "🧮 Risk calculator", "📒 Paper journal"])

# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------
with tab_scan:
    c1, c2 = st.columns([3, 1])
    with c1:
        universe = st.selectbox("Market", list(UNIVERSES.keys()))
    with c2:
        st.write("")
        st.write("")
        if st.button("Scan now", type="primary", use_container_width=True):
            with st.spinner("Downloading 5-minute data..."):
                st.session_state["id_scan"] = cached_scan(universe)
                st.session_state["id_universe"] = universe

    st.caption("Looks at the latest session: gap, volume vs normal for this time, VWAP, opening-range "
               "breakout and ATR. Yahoo data can be ~15 minutes delayed, so this is a watchlist "
               "builder, not an entry signal.")

    scan = st.session_state.get("id_scan")
    if scan is None:
        st.info("Click **Scan now** to build today's intraday watchlist.")
    elif scan.empty:
        st.warning("No intraday data came back. The market may be closed, or Yahoo is rate-limiting you.")
    else:
        st.caption(f"Latest bar in the data: {scan['Last bar'].max()} (exchange time)")
        biases = ["Long bias", "Short bias", "No clear setup"]
        chosen = st.multiselect("Show", biases, default=["Long bias", "Short bias"])
        view = scan[scan["Bias"].isin(chosen)].reset_index(drop=True)

        if view.empty:
            st.info("No stocks match those filters right now. That is common on quiet days.")
        else:
            st.caption("👆 Click a row for the chart and reasons.")
            event = st.dataframe(
                view[["Symbol", "Bias", "Score", "Last", "Chg %", "Gap %", "vs VWAP %",
                      "RVOL", "ATR %", "ORB"]],
                hide_index=True, use_container_width=True,
                on_select="rerun", selection_mode="single-row", key="id_table",
                column_config={
                    "Last": st.column_config.NumberColumn(format="%.2f"),
                    "Chg %": st.column_config.NumberColumn(format="%+.2f"),
                    "Gap %": st.column_config.NumberColumn(format="%+.2f"),
                    "vs VWAP %": st.column_config.NumberColumn(format="%+.2f"),
                    "RVOL": st.column_config.NumberColumn(format="%.1fx"),
                    "ATR %": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            rows = event.selection.rows
            sym = view.iloc[rows[0]]["Symbol"] if rows else view.iloc[0]["Symbol"]
            row = view[view["Symbol"] == sym].iloc[0]

            st.subheader(f"{sym} · {row['Bias']} · score {row['Score']}")
            left, right = st.columns([3, 2])
            with left:
                fig = session_chart(sym, row)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
            with right:
                st.markdown("**Why it ranks here**")
                for w in row["why"]:
                    st.write(f"• {w}")
                for w in row["warnings"]:
                    st.warning(w)
                st.markdown("**Reference levels**")
                st.write(f"VWAP {row['VWAP']:.2f} · Opening range {row['OR Low']:.2f} - {row['OR High']:.2f} "
                         f"· 5-min ATR {row['ATR']:.2f}")
                side = "SHORT" if row["Bias"] == "Short bias" else "LONG"
                stop = row["Last"] + row["ATR"] if side == "SHORT" else row["Last"] - row["ATR"]
                st.caption("The button below pre-fills entry = last price and a 1×ATR stop as a starting "
                           "example. Change both to your own plan.")
                st.button("Send to Risk calculator", on_click=prefill,
                          args=(sym, side, row["Last"], stop))

# ---------------------------------------------------------------------------
# Risk calculator
# ---------------------------------------------------------------------------
with tab_risk:
    st.write("Work out position size **before** you enter, so one bad trade cannot hurt you much.")
    r1, r2, r3 = st.columns(3)
    with r1:
        symbol = st.text_input("Symbol", key="calc_symbol", placeholder="e.g. TCS.NS")
        side = st.radio("Direction", ["LONG", "SHORT"], horizontal=True, key="calc_side")
    with r2:
        entry = st.number_input("Entry price", min_value=0.01, step=0.05, format="%.2f", key="calc_entry")
        stop = st.number_input("Stop-loss price", min_value=0.01, step=0.05, format="%.2f", key="calc_stop")
    with r3:
        rr = st.number_input("Reward : risk target", min_value=0.5, max_value=10.0, step=0.5, key="calc_rr")

    if symbol and not symbol.upper().endswith((".NS", ".BO")):
        st.caption("Note: the cost model is for Indian equities. Costs for other markets differ.")

    try:
        res = it.position_size(capital, risk_pct, entry, stop, side, rr=rr, leverage=leverage, costs=costs)
    except ValueError as e:
        st.error(str(e))
        res = None

    if res:
        if res["qty"] == 0:
            st.warning("With these rules the position size is 0 shares. Widen your risk %, use a tighter "
                       "stop, or pick a cheaper stock.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Quantity", f"{res['qty']:,}", help=f"Limited by: {res['limited_by']}")
            m2.metric("Position value", f"₹{res['position_value']:,.0f}")
            m3.metric("Target price", f"{res['target']:.2f}")
            m4.metric("Break-even move", f"{res['breakeven_move']:.2f}",
                      f"{res['breakeven_move_pct']:.3f}% of price", delta_color="off")

            n1, n2 = st.columns(2)
            n1.metric("If target hits (after costs)", f"₹{res['net_at_target']:,.0f}",
                      f"costs ₹{res['charges_at_target']:,.0f}", delta_color="off")
            n2.metric("If stop hits (after costs)", f"₹{res['net_at_stop']:,.0f}",
                      f"costs ₹{res['charges_at_stop']:,.0f}", delta_color="off")

            risk_cash = abs(res["net_at_stop"])
            reward_cash = res["net_at_target"]
            if risk_cash > 0:
                st.write(f"After costs, your real reward : risk is **{reward_cash / risk_cash:.2f} : 1** "
                         f"(planned {rr:.1f} : 1). You need to win more than "
                         f"**{risk_cash / (risk_cash + max(reward_cash, 0.01)) * 100:.0f}%** of trades just to break even.")

            if st.button("Open as paper trade"):
                if not symbol:
                    st.error("Enter a symbol first.")
                else:
                    tid = it.open_trade(symbol, side, res["qty"], entry, stop, res["target"])
                    st.success(f"Paper trade {tid} opened. See the Paper journal tab.")

# ---------------------------------------------------------------------------
# Paper journal
# ---------------------------------------------------------------------------
with tab_journal:
    st.write("Practise with **virtual** money and see your real results after costs before risking cash.")
    journal = it.load_journal()
    open_df = journal[journal["status"] == "OPEN"].copy()

    st.subheader("Open trades")
    if open_df.empty:
        st.info("No open paper trades. Use the Risk calculator to open one.")
    else:
        b1, b2 = st.columns([1, 3])
        with b1:
            if st.button("Check prices, stops and targets", type="primary"):
                with st.spinner("Checking 5-minute bars since each trade opened..."):
                    n = it.check_open_trades(costs=costs)
                st.session_state["journal_msg"] = f"{n} trade(s) closed by stop or target."
                st.rerun()
        with b2:
            if st.session_state.get("journal_msg"):
                st.info(st.session_state.pop("journal_msg"))

        prices = {s: it.last_price(s) for s in open_df["symbol"].unique()}
        open_df["Last"] = open_df["symbol"].map(prices)
        open_df["Unrealised P&L"] = [
            it.gross_pnl(r.entry, r.Last, r.qty, r.side) if r.Last else None
            for r in open_df.itertuples()
        ]
        st.dataframe(open_df[["id", "symbol", "side", "qty", "entry", "stop", "target", "Last",
                              "Unrealised P&L"]], hide_index=True, use_container_width=True)
        st.caption("Unrealised P&L is before costs. Prices can be delayed.")

        x1, x2, x3, x4 = st.columns([2, 2, 1, 1])
        with x1:
            tid = st.selectbox("Trade", open_df["id"].tolist(),
                               format_func=lambda i: f"{i} · {open_df[open_df['id'] == i].iloc[0]['symbol']}")
        default_exit = prices.get(open_df[open_df["id"] == tid].iloc[0]["symbol"]) or 0.01
        with x2:
            exit_price = st.number_input("Exit price", min_value=0.01, value=float(default_exit),
                                         step=0.05, format="%.2f")
        with x3:
            st.write("")
            st.write("")
            if st.button("Close trade"):
                it.close_trade(tid, exit_price, "manual", costs)
                st.rerun()
        with x4:
            st.write("")
            st.write("")
            if st.button("Delete"):
                it.delete_trade(tid)
                st.rerun()

    st.divider()
    st.subheader("Results")
    stats = it.journal_stats(journal)
    if not stats:
        st.info("Close some paper trades to see your statistics.")
    else:
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Closed trades", stats["trades"])
        s2.metric("Win rate", f"{stats['win_rate']:.0f}%")
        s3.metric("Net P&L after costs", f"₹{stats['net_total']:,.0f}")
        s4.metric("Costs paid", f"₹{stats['charges_total']:,.0f}")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Avg win", f"₹{stats['avg_win']:,.0f}")
        t2.metric("Avg loss", f"₹{stats['avg_loss']:,.0f}")
        pf = stats["profit_factor"]
        t3.metric("Profit factor", "∞" if pf == float("inf") else f"{pf:.2f}")
        t4.metric("Max drawdown", f"₹{stats['max_drawdown']:,.0f}")
        st.metric("Expectancy per trade", f"₹{stats['expectancy']:,.0f}")

        eq = go.Figure(go.Scatter(y=stats["equity"], mode="lines+markers", name="Net P&L"))
        eq.update_layout(title="Cumulative net P&L (after costs)", height=320,
                         xaxis_title="Trade #", margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(eq, use_container_width=True)
        if stats["trades"] < 30:
            st.caption("⚠️ Fewer than 30 trades: these numbers are mostly luck. Keep logging before "
                       "drawing conclusions.")

        closed_df = journal[journal["status"] == "CLOSED"].sort_values("closed_at", ascending=False)
        with st.expander("Closed trades"):
            st.dataframe(closed_df[["id", "symbol", "side", "qty", "entry", "exit", "exit_reason",
                                    "gross_pnl", "charges", "net_pnl", "closed_at"]],
                         hide_index=True, use_container_width=True)

st.divider()
st.caption("⚠️ Most intraday traders lose money. This tool shows data and tracks practice trades; it "
           "does not predict prices. Not financial advice.")
