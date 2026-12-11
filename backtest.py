import pandas as pd
import yfinance as yf

from screener import UNIVERSES, _technical, label_for

UNIVERSE = "Nifty 50 (India)"
HORIZON = 5   # days to look ahead
STEP = 3      # test every 3rd day to save time

tickers = UNIVERSES[UNIVERSE]
data = yf.download(tickers, period="3y", group_by="ticker",
                   auto_adjust=True, progress=False, threads=True)

rows = []
for t in tickers:
    try:
        df = data[t].dropna(how="all")
    except Exception:
        continue
    close = df["Close"]
    for i in range(60, len(df) - HORIZON, STEP):
        res = _technical(df.iloc[: i + 1])   # only data known on that day
        if not res:
            continue
        fwd = (close.iloc[i + HORIZON] / close.iloc[i] - 1) * 100
        rows.append({"symbol": t, "date": df.index[i],
                     "score": res["tech_score"], "fwd": fwd})

r = pd.DataFrame(rows)
r["signal"] = r["score"].apply(label_for)

summary = r.groupby("signal")["fwd"].agg(
    samples="count",
    avg_return_pct="mean",
    hit_rate_pct=lambda s: (s > 0).mean() * 100,
).round(2)

print(f"\nAll stocks, all days: avg {r['fwd'].mean():.2f}%, "
      f"hit rate {(r['fwd'] > 0).mean() * 100:.1f}%\n")
print(summary.sort_values("avg_return_pct", ascending=False))