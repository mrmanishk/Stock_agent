import os
import yfinance as yf
import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()

# --- Model configuration ---
# gemini-2.5-flash is retired / unavailable to new keys (causes 404 NOT_FOUND).
# Use a model that's currently served. Change this string if you hit a 404 again.
MODEL_NAME = "gemini-3.5-flash-lite"
# Alternatives if the above fails:
#   "gemini-flash-latest"
#   "gemini-2.0-flash"
#   "gemini-2.0-flash-lite"

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def list_available_models():
    """Print every model your API key can call. Run this if you get a 404."""
    for m in client.models.list():
        print(m.name)


def get_stock_data(ticker: str, period: str = "1mo"):
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)
    if hist.empty:
        raise ValueError(f"No data for {ticker}. Check the symbol (India: add .NS or .BO).")
    return hist


def calc_rsi(df: pd.DataFrame, window: int = 14):
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.iloc[-1] if not rsi.empty and not pd.isna(rsi.iloc[-1]) else None


def build_prompt(ticker: str, hist: pd.DataFrame, rsi: float):
    last_close = hist["Close"].iloc[-1]
    prev_close = hist["Close"].iloc[-2] if len(hist) > 1 else last_close
    change_pct = ((last_close - prev_close) / prev_close) * 100

    return f"""You are a cautious financial analyst. Write a brief research note (3-4 sentences) in English.

Stock: {ticker}
Latest Close: {last_close:.2f}
Daily Change: {change_pct:.2f}%
14-day RSI: {rsi:.1f}

Important: RSI > 70 is overbought, < 30 is oversold. Be balanced, mention risk. Do NOT give buy/sell advice. Just interpret the data."""


def analyze(ticker: str, period: str = "1mo"):
    """Fetch data, compute RSI, and ask Gemini for a short research note."""
    hist = get_stock_data(ticker, period=period)
    rsi = calc_rsi(hist)
    if rsi is None:
        raise ValueError(f"Not enough data to calculate RSI for {ticker}. Try a longer period.")

    last_close = hist["Close"].iloc[-1]
    prev_close = hist["Close"].iloc[-2] if len(hist) > 1 else last_close
    change_pct = ((last_close - prev_close) / prev_close) * 100

    prompt = build_prompt(ticker, hist, rsi)

    # --- 改用 Interactions API ---
    interaction = client.interactions.create(
        model=MODEL_NAME,
        input=prompt,
    )
    analysis_text = interaction.outputs[-1].text

    return {
        "ticker": ticker,
        "hist": hist,
        "rsi": rsi,
        "last_close": last_close,
        "change_pct": change_pct,
        "analysis": analysis_text,
    }


def main():
    """CLI entry point — used only if you run `python stock_agent.py` directly."""
    ticker = input("Enter ticker (e.g. RELIANCE.NS for NSE, AAPL for US): ").strip().upper()
    if not ticker:
        ticker = "RELIANCE.NS"

    print(f"Fetching data for {ticker}...")
    try:
        result = analyze(ticker)
    except Exception as e:
        print(f"Error: {e}")
        return

    print("\n--- Analysis ---")
    print(result["analysis"])


if __name__ == "__main__":
    main()
