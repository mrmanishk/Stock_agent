"""
Intraday tools for the stock app (new file - nothing else is modified):

  * scanner      : gap %, relative volume, VWAP position, opening-range breakout, ATR
  * risk         : position sizing from capital, risk % and stop distance
  * costs        : approximate Indian equity-intraday charges (editable)
  * journal      : paper-trading log saved to paper_trades.csv, with stats

Data comes from Yahoo Finance (free, can be delayed ~15 min). Educational use only.
"""
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

JOURNAL_PATH = Path(__file__).resolve().parent / "paper_trades.csv"
JOURNAL_COLS = ["id", "opened_at", "symbol", "side", "qty", "entry", "stop", "target", "status",
                "closed_at", "exit", "exit_reason", "gross_pnl", "charges", "net_pnl", "notes"]
STR_COLS = ["id", "opened_at", "symbol", "side", "status", "closed_at", "exit_reason", "notes"]
NUM_COLS = ["qty", "entry", "stop", "target", "exit", "gross_pnl", "charges", "net_pnl"]

# Approximate Indian equity-intraday charges. Rates change and brokers differ:
# always confirm with your broker's own charge calculator.
DEFAULT_COSTS = {
    "brokerage_pct": 0.03,      # % of order value ...
    "brokerage_cap": 20.0,      # ... or this flat amount per order, whichever is lower
    "stt_sell_pct": 0.025,      # sell side only
    "txn_pct": 0.00322,         # NSE exchange transaction charge, both sides
    "sebi_pct": 0.0001,         # Rs 10 per crore, both sides
    "stamp_buy_pct": 0.003,     # buy side only
    "gst_pct": 18.0,            # on brokerage + transaction + SEBI charges
}


# ---------------------------------------------------------------------------
# Costs and sizing
# ---------------------------------------------------------------------------
def gross_pnl(entry, exit_, qty, side):
    return (exit_ - entry) * qty if side == "LONG" else (entry - exit_) * qty


def trade_charges(entry, exit_, qty, side, costs=None):
    """Round-trip charges for one intraday trade (both legs)."""
    c = {**DEFAULT_COSTS, **(costs or {})}
    buy_px, sell_px = (entry, exit_) if side == "LONG" else (exit_, entry)
    buy_val, sell_val = buy_px * qty, sell_px * qty

    def brk(value):
        return min(c["brokerage_cap"], value * c["brokerage_pct"] / 100)

    brokerage = brk(buy_val) + brk(sell_val)
    stt = sell_val * c["stt_sell_pct"] / 100
    txn = (buy_val + sell_val) * c["txn_pct"] / 100
    sebi = (buy_val + sell_val) * c["sebi_pct"] / 100
    stamp = buy_val * c["stamp_buy_pct"] / 100
    gst = (brokerage + txn + sebi) * c["gst_pct"] / 100
    total = brokerage + stt + txn + sebi + stamp + gst
    return {"brokerage": brokerage, "stt": stt, "txn": txn, "sebi": sebi,
            "stamp": stamp, "gst": gst, "total": total}


def position_size(capital, risk_pct, entry, stop, side, rr=2.0, leverage=1.0, costs=None):
    """How many shares to trade so that hitting the stop loses at most risk_pct of capital."""
    if min(capital, entry, stop) <= 0:
        raise ValueError("Capital, entry and stop must be positive.")
    if side == "LONG" and stop >= entry:
        raise ValueError("For a LONG trade the stop must be below the entry.")
    if side == "SHORT" and stop <= entry:
        raise ValueError("For a SHORT trade the stop must be above the entry.")

    per_share = abs(entry - stop)
    risk_amount = capital * risk_pct / 100
    qty_by_risk = int(risk_amount // per_share)
    qty_by_capital = int((capital * leverage) // entry)
    qty = max(0, min(qty_by_risk, qty_by_capital))
    target = entry + rr * per_share if side == "LONG" else entry - rr * per_share

    out = {
        "qty": qty, "per_share_risk": per_share, "risk_amount": risk_amount, "target": target,
        "limited_by": "risk limit" if qty_by_risk <= qty_by_capital else "capital / leverage",
        "position_value": qty * entry,
    }
    if qty == 0:
        return out

    ch_target = trade_charges(entry, target, qty, side, costs)["total"]
    ch_stop = trade_charges(entry, stop, qty, side, costs)["total"]
    ch_flat = trade_charges(entry, entry, qty, side, costs)["total"]
    out.update({
        "gross_at_target": gross_pnl(entry, target, qty, side),
        "gross_at_stop": gross_pnl(entry, stop, qty, side),
        "charges_at_target": ch_target,
        "charges_at_stop": ch_stop,
        "net_at_target": gross_pnl(entry, target, qty, side) - ch_target,
        "net_at_stop": gross_pnl(entry, stop, qty, side) - ch_stop,
        "breakeven_move": ch_flat / qty,
        "breakeven_move_pct": ch_flat / qty / entry * 100,
    })
    return out


# ---------------------------------------------------------------------------
# Intraday data and scanner
# ---------------------------------------------------------------------------
def intraday_bars(symbol, interval="5m", period="5d"):
    df = yf.Ticker(symbol).history(period=period, interval=interval)
    return df.dropna(subset=["Close"]) if not df.empty else df


def last_session(df):
    if df.empty:
        return df
    days = np.array(df.index.date)
    return df[days == days[-1]]


def add_vwap(session):
    session = session.copy()
    tp = (session["High"] + session["Low"] + session["Close"]) / 3
    vol = session["Volume"].astype(float)
    cum_vol = vol.cumsum().replace(0, np.nan)
    session["VWAP"] = ((tp * vol).cumsum() / cum_vol).ffill()
    return session


def last_price(symbol):
    try:
        df = intraday_bars(symbol, interval="1m", period="1d")
        return float(df["Close"].iloc[-1]) if not df.empty else None
    except Exception:
        return None


def session_metrics(df, or_bars=3):
    """Scores one stock's latest session using 5-minute bars. Returns a dict or None."""
    df = df.dropna(subset=["Close"])
    if df.empty:
        return None
    days = np.array(df.index.date)
    today_mask = days == days[-1]
    today, prev = df[today_mask], df[~today_mask]
    if len(today) < or_bars or prev.empty:
        return None

    prev_close = float(prev["Close"].iloc[-1])
    last = float(today["Close"].iloc[-1])
    open_ = float(today["Open"].iloc[0])
    gap = (open_ / prev_close - 1) * 100
    chg = (last / prev_close - 1) * 100

    vwap = float(add_vwap(today)["VWAP"].iloc[-1])
    or_high = float(today["High"].iloc[:or_bars].max())
    or_low = float(today["Low"].iloc[:or_bars].min())

    # Relative volume: today's cumulative volume vs the same number of bars on earlier days
    n = len(today)
    today_vol = float(today["Volume"].sum())
    prev_days = np.array(prev.index.date)
    base = []
    for d in sorted(set(prev_days)):
        day = prev[prev_days == d]
        if len(day) >= n:
            base.append(float(day["Volume"].iloc[:n].sum()))
    rvol = today_vol / np.mean(base) if base and np.mean(base) > 0 else np.nan

    # ATR on 5-minute bars
    prev_c = today["Close"].shift(1).copy()
    prev_c.iloc[0] = prev_close
    tr = pd.concat([today["High"] - today["Low"],
                    (today["High"] - prev_c).abs(),
                    (today["Low"] - prev_c).abs()], axis=1).max(axis=1)
    atr = float(tr.tail(14).mean())
    day_range_pct = (float(today["High"].max()) - float(today["Low"].min())) / prev_close * 100

    vs_vwap = (last / vwap - 1) * 100
    if last > or_high:
        orb = "Above range"
    elif last < or_low:
        orb = "Below range"
    else:
        orb = "Inside range"

    long_s = short_s = 0
    long_why, short_why = [], []
    if last > vwap:
        long_s += 2
        long_why.append(f"Price is {vs_vwap:+.2f}% above VWAP (buyers have the upper hand today)")
    elif last < vwap:
        short_s += 2
        short_why.append(f"Price is {vs_vwap:+.2f}% below VWAP (sellers have the upper hand today)")
    if orb == "Above range":
        long_s += 2
        long_why.append("Broke above the opening-range high")
    elif orb == "Below range":
        short_s += 2
        short_why.append("Broke below the opening-range low")
    if pd.notna(rvol) and rvol >= 1.5:
        bump = 2 if rvol >= 2.5 else 1
        if chg >= 0:
            long_s += bump
            long_why.append(f"Volume is {rvol:.1f}x normal for this time of day")
        else:
            short_s += bump
            short_why.append(f"Volume is {rvol:.1f}x normal for this time of day")
    if gap > 0.5 and last > open_:
        long_s += 1
        long_why.append(f"Gapped up {gap:.1f}% and is holding above the open")
    elif gap < -0.5 and last < open_:
        short_s += 1
        short_why.append(f"Gapped down {abs(gap):.1f}% and is staying below the open")
    if chg > 1:
        long_s += 1
        long_why.append(f"Up {chg:.1f}% from yesterday's close")
    elif chg < -1:
        short_s += 1
        short_why.append(f"Down {abs(chg):.1f}% from yesterday's close")

    if long_s >= 4 and long_s >= short_s + 2:
        bias, score, why = "Long bias", long_s, long_why
    elif short_s >= 4 and short_s >= long_s + 2:
        bias, score, why = "Short bias", short_s, short_why
    else:
        bias, score, why = "No clear setup", max(long_s, short_s), long_why + short_why

    warnings = []
    if day_range_pct < 0.8:
        warnings.append("Narrow day range: trading costs could eat most of a normal move")
    if pd.isna(rvol):
        warnings.append("Not enough history to judge relative volume")

    return {
        "Bias": bias, "Score": int(score), "Last": last, "Chg %": chg, "Gap %": gap,
        "vs VWAP %": vs_vwap, "RVOL": rvol, "ATR %": atr / last * 100, "ORB": orb,
        "VWAP": vwap, "OR High": or_high, "OR Low": or_low, "ATR": atr, "Open": open_,
        "Prev close": prev_close, "Last bar": str(today.index[-1])[:16],
        "why": why, "warnings": warnings,
    }


def run_intraday_scan(tickers, interval="5m"):
    data = yf.download(tickers, period="5d", interval=interval, group_by="ticker",
                       auto_adjust=False, progress=False, threads=True)
    rows = []
    for t in tickers:
        try:
            m = session_metrics(data[t].dropna(how="all"))
        except Exception:
            m = None
        if m:
            m["Symbol"] = t
            rows.append(m)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.sort_values(["Score", "RVOL"], ascending=False, na_position="last").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Paper-trading journal
# ---------------------------------------------------------------------------
def load_journal():
    if JOURNAL_PATH.exists():
        df = pd.read_csv(JOURNAL_PATH, dtype={c: str for c in STR_COLS})
    else:
        df = pd.DataFrame(columns=JOURNAL_COLS)
    for c in JOURNAL_COLS:
        if c not in df.columns:
            df[c] = np.nan
    for c in STR_COLS:
        df[c] = df[c].fillna("").astype(str)
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[JOURNAL_COLS]


def save_journal(df):
    df[JOURNAL_COLS].to_csv(JOURNAL_PATH, index=False)


def open_trade(symbol, side, qty, entry, stop, target, notes=""):
    records = load_journal().to_dict("records")
    trade_id = uuid.uuid4().hex[:8]
    records.append({
        "id": trade_id, "opened_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "symbol": symbol.upper(), "side": side, "qty": int(qty), "entry": float(entry),
        "stop": float(stop), "target": float(target), "status": "OPEN", "closed_at": "",
        "exit": np.nan, "exit_reason": "", "gross_pnl": np.nan, "charges": np.nan,
        "net_pnl": np.nan, "notes": notes,
    })
    save_journal(pd.DataFrame(records, columns=JOURNAL_COLS))
    return trade_id


def close_trade(trade_id, exit_price, reason, costs=None, closed_at=None):
    df = load_journal()
    idx = df.index[(df["id"] == trade_id) & (df["status"] == "OPEN")]
    if len(idx) == 0:
        return False
    i = idx[0]
    r = df.loc[i]
    gross = gross_pnl(r["entry"], exit_price, r["qty"], r["side"])
    ch = trade_charges(r["entry"], exit_price, r["qty"], r["side"], costs)["total"]
    df.loc[i, "status"] = "CLOSED"
    df.loc[i, "closed_at"] = closed_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    df.loc[i, "exit"] = float(exit_price)
    df.loc[i, "exit_reason"] = reason
    df.loc[i, "gross_pnl"] = gross
    df.loc[i, "charges"] = ch
    df.loc[i, "net_pnl"] = gross - ch
    save_journal(df)
    return True


def delete_trade(trade_id):
    df = load_journal()
    save_journal(df[df["id"] != trade_id])


def check_open_trades(costs=None, fetch=intraday_bars):
    """Close open paper trades whose stop or target was touched since they were opened.
    If both fall inside one 5-minute bar, the stop is assumed to hit first (conservative)."""
    df = load_journal()
    closed = 0
    for _, t in df[df["status"] == "OPEN"].iterrows():
        try:
            bars = fetch(t["symbol"])
            if bars.empty:
                continue
            if bars.index.tz is None:
                bars.index = bars.index.tz_localize("UTC")
            opened = pd.Timestamp(t["opened_at"])
            if opened.tzinfo is None:
                opened = opened.tz_localize("UTC")
            for ts, bar in bars[bars.index > opened].iterrows():
                if t["side"] == "LONG":
                    hit_stop, hit_target = bar["Low"] <= t["stop"], bar["High"] >= t["target"]
                else:
                    hit_stop, hit_target = bar["High"] >= t["stop"], bar["Low"] <= t["target"]
                if hit_stop:
                    close_trade(t["id"], t["stop"], "stop hit", costs, closed_at=ts.isoformat(timespec="seconds"))
                    closed += 1
                    break
                if hit_target:
                    close_trade(t["id"], t["target"], "target hit", costs, closed_at=ts.isoformat(timespec="seconds"))
                    closed += 1
                    break
        except Exception:
            continue
    return closed


def journal_stats(df):
    closed = df[df["status"] == "CLOSED"].copy()
    if closed.empty:
        return None
    closed = closed.sort_values("closed_at")
    net = closed["net_pnl"].astype(float)
    wins, losses = net[net > 0], net[net <= 0]
    equity = net.cumsum()
    return {
        "trades": int(len(net)),
        "win_rate": float((net > 0).mean() * 100),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf"),
        "expectancy": float(net.mean()),
        "net_total": float(net.sum()),
        "charges_total": float(closed["charges"].astype(float).sum()),
        "max_drawdown": float((equity - equity.cummax()).min()),
        "equity": equity.reset_index(drop=True),
    }