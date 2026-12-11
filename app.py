import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from stock_engine import analyze, get_stock_data  # <-- changed from stock_agent

st.set_page_config(page_title="AI Stock Analyst", page_icon="📈", layout="wide")
st.title("📈 AI Stock Analysis Agent")
st.caption("Powered by Gemini + yfinance · Educational use only · Not investment advice")

# ---------------------------------------------------------------------------
# Ticker list
# ---------------------------------------------------------------------------
FALLBACK_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "NFLX", "AMD", "INTC",
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS",
    "ITC.NS", "LT.NS", "BHARTIARTL.NS", "HINDUNILVR.NS", "TATAMOTORS.NS", "WIPRO.NS",
]


@st.cache_data(show_spinner=False)
def load_tickers():
    tickers = set()
    try:
        from yftickers import YahooFinanceTickers

        yft = YahooFinanceTickers()
        for index in ["SP500", "NIFTY50", "NASDAQ100"]:
            try:
                tickers.update(yft.get_tickers(index))
            except Exception:
                continue
    except Exception:
        pass
    if not tickers:
        tickers.update(FALLBACK_TICKERS)
    return sorted(tickers)


# ---------------------------------------------------------------------------
# Indicator helpers
# ---------------------------------------------------------------------------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]

    # Moving averages + Bollinger Bands
    df["SMA20"] = close.rolling(20).mean()
    df["SMA50"] = close.rolling(50).mean()
    std20 = close.rolling(20).std()
    df["BB_up"] = df["SMA20"] + 2 * std20
    df["BB_low"] = df["SMA20"] - 2 * std20

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["Signal"]

    # Returns and drawdown
    df["Return"] = close.pct_change()
    df["CumReturn"] = (1 + df["Return"].fillna(0)).cumprod() - 1
    df["Drawdown"] = close / close.cummax() - 1
    return df


def _naive_daily(s: pd.Series) -> pd.Series:
    s = s.copy()
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
def price_chart(df, ticker, period, show_sma, show_bb):
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.75, 0.25], vertical_spacing=0.03,
    )
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
    ), row=1, col=1)

    if show_sma:
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA20"], name="SMA 20",
                                 line=dict(width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="SMA 50",
                                 line=dict(width=1.5)), row=1, col=1)
    if show_bb:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_up"], name="BB upper",
                                 line=dict(width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_low"], name="BB lower",
                                 line=dict(width=1, dash="dot"),
                                 fill="tonexty", fillcolor="rgba(128,128,128,0.10)"),
                      row=1, col=1)

    up = df["Close"] >= df["Open"]
    colors = np.where(up, "rgba(38,166,154,0.7)", "rgba(239,83,80,0.7)")
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                         marker_color=colors), row=2, col=1)

    fig.update_layout(
        title=f"{ticker} — Price, Trend & Volume ({period})",
        xaxis_rangeslider_visible=False, height=620,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.02, x=0),
    )
    return fig


def rsi_chart(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI (14)"))
    fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.08, line_width=0)
    fig.add_hrect(y0=0, y1=30, fillcolor="green", opacity=0.08, line_width=0)
    fig.add_hline(y=70, line_dash="dash", line_color="red")
    fig.add_hline(y=30, line_dash="dash", line_color="green")
    fig.update_layout(
        title=f"{ticker} — RSI (14)", height=400, yaxis=dict(range=[0, 100]),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def macd_chart(df, ticker):
    colors = np.where(df["MACD_Hist"] >= 0, "rgba(38,166,154,0.7)", "rgba(239,83,80,0.7)")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_Hist"], name="Histogram",
                         marker_color=colors))
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD"))
    fig.add_trace(go.Scatter(x=df.index, y=df["Signal"], name="Signal"))
    fig.update_layout(
        title=f"{ticker} — MACD (12, 26, 9)", height=400,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=1.02, x=0),
    )
    return fig


def cum_return_chart(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["CumReturn"] * 100, name="Cumulative return",
                             fill="tozeroy"))
    fig.update_layout(
        title=f"{ticker} — Cumulative Return (%)", height=350,
        yaxis_title="%", margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def drawdown_chart(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Drawdown"] * 100, name="Drawdown",
                             fill="tozeroy", line=dict(color="crimson")))
    fig.update_layout(
        title=f"{ticker} — Drawdown from Peak (%)", height=350,
        yaxis_title="%", margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def returns_hist_chart(df, ticker):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=df["Return"].dropna() * 100, nbinsx=40,
                               name="Daily returns"))
    fig.update_layout(
        title=f"{ticker} — Distribution of Daily Returns (%)", height=350,
        xaxis_title="Daily return (%)", yaxis_title="Days",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    period = st.selectbox("History period", ["3mo", "6mo", "1y", "2y", "5y"], index=2)
    st.subheader("Price chart overlays")
    show_sma = st.checkbox("Moving averages (20 / 50)", value=True)
    show_bb = st.checkbox("Bollinger Bands", value=False)
    st.divider()
    show_raw = st.checkbox("Show raw price data", value=False)
    st.divider()
    st.markdown(
        "**Tip:** Pick from the list, or type any Yahoo Finance symbol in the "
        "custom box (e.g. `ZOMATO.NS`, `BTC-USD`, `^NSEI`)."
    )

# ---------------------------------------------------------------------------
# Ticker selection
# ---------------------------------------------------------------------------
ticker_list = load_tickers()

c1, c2, c3 = st.columns([3, 2, 1])
with c1:
    selected = st.selectbox(
        "Search for a stock (type to filter)",
        options=ticker_list,
        index=None,
        placeholder="e.g., AAPL, RELIANCE.NS, TCS.NS...",
    )
with c2:
    custom = st.text_input("Or enter any ticker", placeholder="e.g., ZOMATO.NS")
with c3:
    st.write("")
    st.write("")
    run = st.button("Analyze", type="primary", use_container_width=True)

ticker = custom.strip().upper() or selected

# ---------------------------------------------------------------------------
# Run analysis (store in session_state so widget changes don't wipe the results)
# ---------------------------------------------------------------------------
if run:
    if not ticker:
        st.warning("Please select a ticker or type one in the custom box.")
        st.stop()

    with st.spinner(f"Fetching data and analyzing {ticker}..."):
        try:
            res = analyze(ticker, period=period)
        except Exception as e:
            st.exception(e)  # <-- shows the full traceback
            st.stop()
    res["period"] = period
    st.session_state["result"] = res

result = st.session_state.get("result")

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
if result:
    tkr = result["ticker"]
    used_period = result["period"]
    df = add_indicators(result["hist"])

    # Headline metrics
    period_return = df["CumReturn"].iloc[-1] * 100
    ann_vol = df["Return"].std() * np.sqrt(252) * 100
    max_dd = df["Drawdown"].min() * 100

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Last Close", f"{result['last_close']:.2f}")
    m2.metric("Daily Change", f"{result['change_pct']:.2f}%")
    m3.metric("14-day RSI", f"{result['rsi']:.1f}")
    m4.metric(f"Return ({used_period})", f"{period_return:.1f}%")
    m5.metric("Volatility (ann.)", f"{ann_vol:.1f}%")
    m6.metric("Max Drawdown", f"{max_dd:.1f}%")

    st.subheader("🤖 AI Research Note")
    st.write(result["analysis"])

    tab_price, tab_rsi, tab_macd, tab_risk, tab_cmp = st.tabs(
        ["📊 Price & Volume", "📉 RSI", "📈 MACD", "⚖️ Returns & Risk", "🆚 Compare"]
    )

    with tab_price:
        st.plotly_chart(price_chart(df, tkr, used_period, show_sma, show_bb),
                        use_container_width=True)
        if len(df) < 50:
            st.caption("SMA 50 needs at least 50 data points; try a longer period.")

    with tab_rsi:
        st.plotly_chart(rsi_chart(df, tkr), use_container_width=True)
        st.caption("RSI above 70 is commonly read as overbought, below 30 as oversold.")

    with tab_macd:
        st.plotly_chart(macd_chart(df, tkr), use_container_width=True)
        st.caption("MACD crossing above its signal line is often read as bullish momentum, "
                   "and crossing below as bearish. These are heuristics, not predictions.")

    with tab_risk:
        st.plotly_chart(cum_return_chart(df, tkr), use_container_width=True)
        r1, r2 = st.columns(2)
        with r1:
            st.plotly_chart(drawdown_chart(df, tkr), use_container_width=True)
        with r2:
            st.plotly_chart(returns_hist_chart(df, tkr), use_container_width=True)

    with tab_cmp:
        st.write("Compare performance against an index or another stock, rebased to 100.")
        cmp_ticker = st.text_input(
            "Compare with", value="^NSEI",
            help="Examples: ^NSEI (Nifty 50), ^GSPC (S&P 500), AAPL, TCS.NS",
            key="cmp_ticker",
        ).strip().upper()

        if cmp_ticker:
            try:
                other = get_stock_data(cmp_ticker, period=used_period)["Close"]
                base = _naive_daily(df["Close"])
                other = _naive_daily(other)
                joined = pd.concat([base, other], axis=1, join="inner").dropna()
                joined.columns = [tkr, cmp_ticker]

                if joined.empty:
                    st.warning("No overlapping dates between the two symbols.")
                else:
                    rebased = joined / joined.iloc[0] * 100
                    fig = go.Figure()
                    for col in rebased.columns:
                        fig.add_trace(go.Scatter(x=rebased.index, y=rebased[col], name=col))
                    fig.update_layout(
                        title=f"{tkr} vs {cmp_ticker} (rebased to 100)", height=450,
                        margin=dict(l=10, r=10, t=50, b=10),
                        legend=dict(orientation="h", y=1.02, x=0),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    corr = joined.pct_change().corr().iloc[0, 1]
                    st.caption(f"Correlation of daily returns: {corr:.2f}")
            except Exception as e:
                st.error(f"Could not load {cmp_ticker}: {e}")

    if show_raw:
        with st.expander("Raw price data (last 10 rows)"):
            st.dataframe(result["hist"].tail(10), use_container_width=True)

    st.divider()
    st.caption("⚠️ Not financial advice. LLMs cannot reliably predict prices.")
else:
    st.info("Select a stock (or type a ticker) and click **Analyze**.")