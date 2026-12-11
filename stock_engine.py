import os
import yfinance as yf
import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def list_available_models():
    for m in client.models.list():
        print(m.name)


def get_stock_data(ticker: str, period: str = "1mo") -> pd.DataFrame:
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
    if rsi.empty or pd.isna(rsi.iloc[-1]):
        return None
    return float(rsi.iloc[-1])


def build_prompt(ticker, last_close, change_pct, rsi) -> str:
    return f"""You are a cautious financial analyst. Write a brief research note (3-4 sentences) in English.

Stock: {ticker}
Latest Close: {last_close:.2f}
Daily Change: {change_pct:.2f}%
14-day RSI: {rsi:.1f}

Important: RSI > 70 is overbought, < 30 is oversold. Be balanced, mention risk. Do NOT give buy/sell advice. Just interpret the data."""


def generate_note(prompt: str) -> str:
    last_error = None
    for model_name in MODEL_CANDIDATES:
        try:
            response = client.models.generate_content(model=model_name, contents=prompt)
            if response.text:
                return response.text.strip()
            last_error = RuntimeError(f"{model_name} returned an empty response.")
        except Exception as e:
            last_error = e
            print(f"[warn] {model_name} failed: {e}")
    raise RuntimeError(
        f"All models failed. Last error: {last_error}\n"
        "Run list_available_models() to see which models your key can use."
    )


def analyze(ticker: str, period: str = "1mo") -> dict:
    print("stock_engine.py (NEW) is running")
    hist = get_stock_data(ticker, period=period)

    rsi = calc_rsi(hist)
    if rsi is None:
        raise ValueError(f"Not enough data to calculate RSI for {ticker}. Try a longer period.")

    last_close = float(hist["Close"].iloc[-1])
    prev_close = float(hist["Close"].iloc[-2]) if len(hist) > 1 else last_close
    change_pct = ((last_close - prev_close) / prev_close) * 100

    analysis_text = generate_note(build_prompt(ticker, last_close, change_pct, rsi))

    return {
        "ticker": ticker,
        "hist": hist,
        "rsi": rsi,
        "last_close": last_close,
        "change_pct": change_pct,
        "analysis": analysis_text,
    }