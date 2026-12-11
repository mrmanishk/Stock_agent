"""
Strategy engine for the Hot Stocks page (new file - screener.py is not modified).

For every stock it looks at one year of DAILY candles and checks four classic setups:
  Trend Following, Breakout, Mean Reversion, Swing (pullback)
Each setup gets a state (active / watch / none), plain-language reasons and reference levels
(entry, stop, targets, reward:risk). The setups are combined into one rating:
  Super Bullish / Bullish / Neutral / Hold / Bearish

Educational use only. Ratings describe what the chart is doing, not what it will do next.
"""
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import numpy as np
import pandas as pd
import yfinance as yf

from screener import UNIVERSES, fetch_news, news_mood  # reuse the existing helpers (read-only)

STRATEGY_ORDER = ["Trend Following", "Breakout", "Mean Reversion", "Swing"]

RATING_ICON = {
    "Super Bullish": "🚀 Super Bullish",
    "Bullish": "🟢 Bullish",
    "Neutral / Hold": "🟡 Neutral / Hold",
    "Bearish": "🔴 Bearish",
}

STRATEGY_INFO = {
    "Trend Following": {
        "horizon": "Weeks to months",
        "idea": "Trade in the direction of an established trend and stay in until it breaks. "
                "Profits come from a few big winners, so many small stops are normal.",
        "entry": "Buy pullbacks toward the 20-day EMA in an uptrend (price > 50-day > 200-day average, "
                 "ADX above ~20). Avoid chasing a stock that is far above its 20-day EMA.",
        "exit": "Trail the stop (for example 2 x ATR below price, or below the 20-day EMA). "
                "Exit when price closes under the 50-day average.",
        "risk": "Whipsaws in sideways markets; wide stops mean you must keep the position small.",
        "trigger": "Needs price above a rising 50-day average that is above the 200-day, with ADX > 20 and +DI above -DI.",
    },
    "Breakout": {
        "horizon": "Days to weeks (intraday traders confirm on 5-minute charts)",
        "idea": "Price closes beyond a recent range on strong volume, often after a quiet, "
                "tight period (a volatility squeeze).",
        "entry": "Enter on a close beyond the 20-day high (or low for shorts) with volume at least "
                 "1.5x normal, or on a retest of the broken level.",
        "exit": "Stop just back inside the range (about 1 ATR). First target is a measured move "
                "equal to the range height.",
        "risk": "False breakouts are common, especially on low volume or into a news-driven spike.",
        "trigger": "Needs a close above the 20-day high (below the 20-day low) with volume 1.5x normal.",
    },
    "Mean Reversion": {
        "horizon": "1 to 5 days",
        "idea": "Prices stretched far from their average tend to snap back. Works best in range-bound "
                "markets or on oversold dips inside a longer uptrend.",
        "entry": "Oversold: RSI below ~35 and price at or under the lower Bollinger Band, ideally "
                 "while still above the 200-day average. Wait for a stabilising candle.",
        "exit": "Take profit near the 20-day average. Use a tight stop below the recent low.",
        "risk": "Catching a falling knife: a stock can stay oversold while a real downtrend continues.",
        "trigger": "Needs RSI < 35 with price at the lower band (or RSI > 70 at the upper band).",
    },
    "Swing": {
        "horizon": "3 to 10 days",
        "idea": "Buy a short pullback inside an uptrend (or sell a rally inside a downtrend) at a "
                "support area, once the candle turns back in the trend's direction.",
        "entry": "Price within the larger trend, pulled back about 1.5 x ATR or more from its recent "
                 "high, tested the 20-day EMA, and printed a reversal candle (close above open and "
                 "above yesterday's close).",
        "exit": "Stop under the 5-day low. First target is the prior swing high (20-day high).",
        "risk": "The pullback can turn into a trend change; always know your stop before entering.",
        "trigger": "Needs an uptrend, a pullback of about 1.5 x ATR to the 20-day EMA, and a bullish reversal candle.",
    },
}

STATE_RANK = {"active": 2, "watch": 1, "none": 0}

# Yahoo Finance crypto symbols (edit freely; a few may occasionally return no data)
CRYPTO_TICKERS = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD", "ADA-USD", "DOGE-USD", "AVAX-USD",
    "TRX-USD", "LINK-USD", "DOT-USD", "LTC-USD", "BCH-USD", "SHIB-USD", "ATOM-USD", "XLM-USD",
    "NEAR-USD", "ETC-USD",
]
COIN_NAMES = {
    "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "BNB-USD": "BNB", "SOL-USD": "Solana",
    "XRP-USD": "XRP Ripple", "ADA-USD": "Cardano", "DOGE-USD": "Dogecoin", "AVAX-USD": "Avalanche AVAX",
    "TRX-USD": "TRON TRX", "LINK-USD": "Chainlink", "DOT-USD": "Polkadot", "LTC-USD": "Litecoin",
    "BCH-USD": "Bitcoin Cash", "SHIB-USD": "Shiba Inu", "ATOM-USD": "Cosmos ATOM",
    "XLM-USD": "Stellar XLM", "NEAR-USD": "NEAR Protocol", "ETC-USD": "Ethereum Classic",
}
ALL_UNIVERSES = {**UNIVERSES, "Crypto (top coins)": CRYPTO_TICKERS}


def fetch_news_any(symbol, n=8):
    """Headlines for stocks (via screener.fetch_news) and for crypto coins (Google News RSS)."""
    if not symbol.endswith("-USD"):
        return fetch_news(symbol, n)
    name = COIN_NAMES.get(symbol, symbol.split("-")[0])
    url = ("https://news.google.com/rss/search?q=" + quote(f"{name} crypto when:2d")
           + "&hl=en-IN&gl=IN&ceid=IN:en")
    try:
        import feedparser
        feed = feedparser.parse(url)
        return [(e.get("title", ""), e.get("link", "")) for e in feed.entries[:n]]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
def _L(s, i=-1):
    try:
        return float(s.iloc[i])
    except Exception:
        return float("nan")


def _rsi(close, n=14):
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _adx(high, low, close, n=14):
    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr
    mdi = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi, atr


def _features(df):
    c, h, l, o = df["Close"], df["High"], df["Low"], df["Open"]
    v = df["Volume"].astype(float)

    sma20, sma50, sma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    std20 = c.rolling(20).std()
    bb_up, bb_lo = sma20 + 2 * std20, sma20 - 2 * std20
    bw_pct = ((bb_up - bb_lo) / sma20).rolling(120, min_periods=60).rank(pct=True)
    rsi = _rsi(c)
    adx, pdi, mdi, atr = _adx(h, l, c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    mh = macd - macd.ewm(span=9, adjust=False).mean()
    hh20, ll20 = h.shift(1).rolling(20).max(), l.shift(1).rolling(20).min()
    vol_avg = v.shift(1).rolling(20).mean()

    close = _L(c)
    return {
        "close": close, "open": _L(o), "high": _L(h), "low": _L(l),
        "prev_close": _L(c, -2), "prev_high": _L(h, -2), "prev_low": _L(l, -2),
        "sma20": _L(sma20), "sma50": _L(sma50), "sma200": _L(sma200), "sma50_10": _L(sma50, -11),
        "ema20": _L(ema20), "rsi": _L(rsi), "adx": _L(adx), "pdi": _L(pdi), "mdi": _L(mdi),
        "atr": _L(atr), "bb_up": _L(bb_up), "bb_lo": _L(bb_lo), "bw_pct": _L(bw_pct),
        "mh": _L(mh), "mh_prev": _L(mh, -2), "hh20": _L(hh20), "ll20": _L(ll20),
        "vol": _L(v), "vol_avg": _L(vol_avg),
        "low3": float(l.iloc[-3:].min()), "high3": float(h.iloc[-3:].max()),
        "low5": float(l.iloc[-5:].min()), "high5": float(h.iloc[-5:].max()),
        "max10": float(c.iloc[-10:].max()), "min10": float(c.iloc[-10:].min()),
        "day": (close / _L(c, -2) - 1) * 100,
        "ret5": (close / float(c.iloc[-6]) - 1) * 100,
        "ret20": (close / float(c.iloc[-21]) - 1) * 100 if len(c) > 21 else float("nan"),
    }


# ---------------------------------------------------------------------------
# Strategy checks (s = +1 for long, -1 for short)
# ---------------------------------------------------------------------------
def _above(a, b, s):
    return a > b if s == 1 else a < b


def _levels(s, entry, stop, t1, t2=None):
    """Reference levels. Returns None if they cannot be formed sensibly."""
    if not all(np.isfinite(v) for v in (entry, stop, t1)):
        return None
    risk = (entry - stop) * s
    if risk <= 0:
        return None
    if (t1 - entry) * s <= 0:
        t1 = entry + s * 2 * risk
    if t2 is None or not np.isfinite(t2) or (t2 - entry) * s <= (t1 - entry) * s:
        t2 = entry + s * 3 * risk
        if (t2 - entry) * s <= (t1 - entry) * s:
            t2 = t1 + s * risk
    return {"entry": entry, "stop": stop, "target1": t1, "target2": t2,
            "rr": (t1 - entry) * s / risk}


def _result(s, state, strength, status, why, levels):
    return {"state": state, "side": ("LONG" if s == 1 else "SHORT") if state != "none" else "",
            "strength": int(strength), "status": status, "why": why, "levels": levels}


def _trend(x, s):
    a = _above(x["close"], x["sma50"], s) and _above(x["sma50"], x["sma200"], s)
    b = _above(x["sma50"], x["sma50_10"], s)
    c = x["adx"] > 20 and (x["pdi"] > x["mdi"] if s == 1 else x["mdi"] > x["pdi"])
    strength = 2 * int(a) + int(b) + int(c)
    word = "up" if s == 1 else "down"
    why = []
    if a:
        why.append("Price > 50-day > 200-day average" if s == 1 else "Price < 50-day < 200-day average")
    if b:
        why.append(f"50-day average is sloping {word}")
    if c:
        why.append(f"ADX {x['adx']:.0f}: the trend has real strength")
    if not (a and b and c):
        return _result(s, "none", strength, "No clear trend", [], None)

    ext = (x["close"] / x["ema20"] - 1) * 100 * s
    if ext > 6:
        note = f"extended {ext:.1f}% from the 20-day EMA: better to wait for a pullback"
    elif ext <= 3:
        note = "close to the 20-day EMA: this is the usual pullback entry zone"
    else:
        note = f"{ext:.1f}% from the 20-day EMA"
    why.append(note[0].upper() + note[1:])
    lv = _levels(s, x["close"], x["close"] - s * 2 * x["atr"], x["close"] + s * 4 * x["atr"],
                 x["close"] + s * 6 * x["atr"])
    return _result(s, "active", strength, f"{'Uptrend' if s == 1 else 'Downtrend'} intact", why, lv)


def _breakout(x, s):
    lvl = x["hh20"] if s == 1 else x["ll20"]
    avg = x["vol_avg"]
    vol_ok = bool(avg and avg > 0 and x["vol"] >= 1.5 * avg)
    broke = _above(x["close"], lvl, s)
    dist = (lvl - x["close"]) * s / lvl * 100 if lvl else float("nan")
    squeeze = bool(x["bw_pct"] <= 0.30)
    height = x["hh20"] - x["ll20"]
    word = "high" if s == 1 else "low"

    if broke:
        why = [f"Closed beyond the 20-day {word} ({lvl:.2f})"]
        if vol_ok:
            why.append(f"Volume is {x['vol'] / avg:.1f}x its 20-day average")
        else:
            why.append("Volume is NOT above 1.5x normal, so the breakout is unconfirmed")
        if squeeze:
            why.append("Came out of a volatility squeeze (tight Bollinger Bands)")
        entry = x["close"]
        if (x["close"] - lvl) * s > 0.5 * x["atr"]:
            entry = lvl  # already extended: the sensible entry is a retest of the broken level
            why.append(f"Already extended beyond the level: consider waiting for a retest of {lvl:.2f}")
        lv = _levels(s, entry, lvl - s * x["atr"], lvl + s * height, lvl + s * 1.5 * height)
        if vol_ok:
            return _result(s, "active", 3 + int(squeeze), "Breakout confirmed on volume", why, lv)
        return _result(s, "watch", 1, "Breakout, but volume is weak", why, lv)

    if 0 < dist <= 1.5 and _above(x["close"], x["sma50"], s):
        why = [f"Within {dist:.1f}% of the 20-day {word} ({lvl:.2f})"]
        if squeeze:
            why.append("Volatility is squeezed: a move may be near")
        lv = _levels(s, lvl, lvl - s * x["atr"], lvl + s * height, lvl + s * 1.5 * height)
        return _result(s, "watch", 1 + int(squeeze), f"Near the 20-day {word}", why, lv)
    return _result(s, "none", 0, "No breakout setup", [], None)


def _meanrev(x, s):
    if s == 1:
        hit = x["rsi"] < 35 and x["close"] <= x["bb_lo"] * 1.01
        extreme = x["rsi"] < 30
    else:
        hit = x["rsi"] > 70 and x["close"] >= x["bb_up"] * 0.99
        extreme = x["rsi"] > 75
    if not hit:
        return _result(s, "none", 0, "Not stretched", [], None)

    why = [f"RSI {x['rsi']:.0f}: " + ("oversold" if s == 1 else "overbought"),
           "Price is at the " + ("lower" if s == 1 else "upper") + " Bollinger Band"]
    strength = 2 + int(extreme)
    if s == 1 and x["close"] > x["sma200"]:
        strength += 1
        why.append("Still above the 200-day average: a dip inside a longer uptrend (higher quality)")
    elif s == 1:
        why.append("Below the 200-day average: riskier, could be a falling knife")
    if s == 1:
        lv = _levels(s, x["close"], x["low3"] - 0.5 * x["atr"], x["sma20"], x["sma50"])
        status = "Oversold bounce candidate"
    else:
        lv = _levels(s, x["close"], x["high3"] + 0.5 * x["atr"], x["sma20"])
        status = "Overbought: stretched, avoid chasing"
    return _result(s, "active", strength, status, why, lv)


def _swing(x, s):
    trend = _above(x["close"], x["sma50"] * (1 - 0.02 * s), s)
    pullback = (x["max10"] - x["close"]) if s == 1 else (x["close"] - x["min10"])
    pulled = pullback >= 1.5 * x["atr"]
    support = x["low3"] <= x["ema20"] * 1.02 if s == 1 else x["high3"] >= x["ema20"] * 0.98
    rsi_ok = 35 <= x["rsi"] <= 55 if s == 1 else 45 <= x["rsi"] <= 65
    candle = (x["close"] > x["open"] and x["close"] > x["prev_close"]) if s == 1 else \
             (x["close"] < x["open"] and x["close"] < x["prev_close"])
    macd_turn = x["mh"] > x["mh_prev"] if s == 1 else x["mh"] < x["mh_prev"]
    strength = 2 * int(trend) + int(pulled) + int(support) + int(rsi_ok) + int(candle) + int(macd_turn)
    if not (trend and pulled and support):
        return _result(s, "none", strength, "No pullback setup", [], None)

    why = ["At or above the 50-day average (uptrend)" if s == 1 else "At or below the 50-day average (downtrend)",
           (f"Pulled back {pullback / x['atr']:.1f} ATR from the 10-day high" if s == 1
            else f"Rallied {pullback / x['atr']:.1f} ATR from the 10-day low"),
           "Tested the 20-day EMA area"]
    if rsi_ok:
        why.append(f"RSI {x['rsi']:.0f} is in a healthy reset zone")
    if macd_turn:
        why.append("MACD histogram is turning back with the trend")
    stop = x["low5"] - 0.5 * x["atr"] if s == 1 else x["high5"] + 0.5 * x["atr"]
    target = x["hh20"] if s == 1 else x["ll20"]
    lv = _levels(s, x["close"], stop, target)
    if candle:
        why.append("Reversal candle printed (confirmation)")
        return _result(s, "active", strength, "Pullback with reversal candle", why, lv)
    return _result(s, "watch", strength, "Pullback, waiting for a reversal candle", why, lv)


def _best(fn, x):
    a, b = fn(x, 1), fn(x, -1)
    return max((a, b), key=lambda r: (STATE_RANK[r["state"]], r["strength"]))


# ---------------------------------------------------------------------------
# Rating
# ---------------------------------------------------------------------------
def rating_for(net, super_ok):
    if net >= 7 and super_ok:
        return "Super Bullish"
    if net >= 3:
        return "Bullish"
    if net <= -3:
        return "Bearish"
    return "Neutral / Hold"


def _rate(x, S):
    bull = bear = 0
    why = []

    def add(side, pts, text):
        nonlocal bull, bear
        if side == "LONG":
            bull += pts
        else:
            bear += pts
        why.append(text)

    t, b, m, sw = S["Trend Following"], S["Breakout"], S["Mean Reversion"], S["Swing"]
    if t["state"] == "active":
        add(t["side"], 3, f"Trend Following ({t['side'].title()}): {t['status'].lower()}")
    if b["state"] == "active":
        add(b["side"], 3, f"Breakout ({b['side'].title()}): confirmed on volume")
    elif b["state"] == "watch":
        add(b["side"], 1, f"Breakout ({b['side'].title()}): on the watchlist")
    if m["state"] == "active":
        if m["side"] == "LONG" and x["close"] > x["sma200"]:
            add("LONG", 1, "Mean Reversion: oversold dip inside an uptrend")
        elif m["side"] == "SHORT":
            add("SHORT", 1, "Mean Reversion: overbought and stretched")
    if sw["state"] == "active":
        add(sw["side"], 2, f"Swing ({sw['side'].title()}): pullback with reversal candle")

    if 50 <= x["rsi"] <= 70:
        add("LONG", 1, f"RSI {x['rsi']:.0f}: healthy bullish momentum")
    elif x["rsi"] < 50 and x["close"] < x["sma50"]:
        add("SHORT", 1, f"RSI {x['rsi']:.0f} with price under the 50-day average")
    if x["vol_avg"] and x["vol_avg"] > 0 and x["vol"] >= 1.5 * x["vol_avg"]:
        if x["close"] > x["prev_close"]:
            add("LONG", 1, "Heavy volume on an up day")
        elif x["close"] < x["prev_close"]:
            add("SHORT", 1, "Heavy volume on a down day")
    if x["ret5"] > 2:
        add("LONG", 1, f"Up {x['ret5']:.1f}% over 5 days")
    elif x["ret5"] < -2:
        add("SHORT", 1, f"Down {abs(x['ret5']):.1f}% over 5 days")

    super_ok = (t["state"] == "active" and t["side"] == "LONG") or \
               (b["state"] == "active" and b["side"] == "LONG")
    return bull - bear, super_ok, why


def analyze_stock(df):
    df = df.dropna(subset=["Close"])
    if len(df) < 60:
        return None
    x = _features(df)
    if not np.isfinite(x["atr"]) or not np.isfinite(x["rsi"]):
        return None

    S = {
        "Trend Following": _best(_trend, x),
        "Breakout": _best(_breakout, x),
        "Mean Reversion": _best(_meanrev, x),
        "Swing": _best(_swing, x),
    }
    net, super_ok, why = _rate(x, S)

    active = [(n, S[n]) for n in STRATEGY_ORDER if S[n]["state"] == "active"]
    setups = ", ".join(f"{n} ({r['side'].title()})" for n, r in active) or "-"
    want = "LONG" if net >= 0 else "SHORT"
    aligned = [(n, r) for n, r in active if r["side"] == want]
    if aligned:
        n, r = max(aligned, key=lambda p: p[1]["strength"])
        primary = f"{n} ({r['side'].title()})"
    else:
        primary = "-"

    vol_x = x["vol"] / x["vol_avg"] if x["vol_avg"] and x["vol_avg"] > 0 else float("nan")
    row = {
        "net": net, "super_ok": super_ok, "Setups": setups, "Primary setup": primary,
        "Price": x["close"], "Day %": x["day"], "5d %": x["ret5"], "1m %": x["ret20"],
        "RSI": x["rsi"], "ADX": x["adx"], "Volume x": vol_x, "ATR %": x["atr"] / x["close"] * 100,
        "asof": str(df.index[-1])[:10], "strategies": S, "why": why,
        "key_levels": {
            "Previous day high": x["prev_high"], "Previous day low": x["prev_low"],
            "Previous close": x["prev_close"], "20-day high": x["hh20"], "20-day low": x["ll20"],
            "20-day EMA": x["ema20"], "50-day average": x["sma50"], "200-day average": x["sma200"],
            "ATR (14 days)": x["atr"],
        },
    }
    for n in STRATEGY_ORDER:
        row[f"has_{n}"] = S[n]["state"] == "active"
        row[f"str_{n}"] = STATE_RANK[S[n]["state"]] * 10 + S[n]["strength"]
    return row


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------
def _news_points(m):
    if m != m:  # NaN
        return 0
    if m > 0.25:
        return 2
    if m > 0.05:
        return 1
    if m < -0.25:
        return -2
    if m < -0.05:
        return -1
    return 0


def run_strategy_scan(tickers, news_top=15):
    data = yf.download(tickers, period="1y", group_by="ticker", auto_adjust=True,
                       progress=False, threads=True)
    rows = []
    for t in tickers:
        try:
            r = analyze_stock(data[t].dropna(how="all"))
        except Exception:
            r = None
        if r:
            r["Symbol"] = t
            rows.append(r)
    if not rows:
        return pd.DataFrame(), {}

    df = pd.DataFrame(rows)
    df["News mood"] = np.nan

    # Headlines only for the stocks with the strongest readings (either direction)
    order = df["net"].abs().sort_values(ascending=False).index[:news_top]
    top = df.loc[order, "Symbol"].tolist()
    with ThreadPoolExecutor(max_workers=8) as ex:
        news = dict(zip(top, ex.map(fetch_news_any, top)))
    for sym, heads in news.items():
        i = df.index[df["Symbol"] == sym][0]
        mood = news_mood(heads)
        df.at[i, "News mood"] = mood
        pts = _news_points(mood)
        if pts:
            df.at[i, "net"] = df.at[i, "net"] + pts
            tone = "positive" if pts > 0 else "negative"
            df.at[i, "why"] = df.at[i, "why"] + [f"Recent headlines are {tone} (mood {mood:+.2f})"]

    df["Score"] = df["net"].astype(int)
    df["Rating"] = [rating_for(n, ok) for n, ok in zip(df["Score"], df["super_ok"])]
    df["Rating label"] = df["Rating"].map(RATING_ICON)
    df = df.sort_values(["Score", "ADX"], ascending=False).reset_index(drop=True)
    return df, news