import hashlib
import html as html_lib
import json
import subprocess
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Reuse your existing modules and the same Gemini client / API key (read-only).
from stock_engine import analyze, client, MODEL_CANDIDATES
from screener import UNIVERSES, run_screener

st.set_page_config(page_title="J.A.R.V.I.S", page_icon="🤖", layout="wide")

DEFAULT_MARKET = "Nifty 50 (India)"
SOURCE_FILES = ["app.py", "pages/1_Hot_Stocks.py", "stock_engine.py", "screener.py", "backtest.py"]

SPOKEN_STYLE = (
    "Reply in at most 4 short spoken sentences, plain text only: no markdown, no emojis, "
    "no bullet points. Describe signals and data only; never tell the user to buy or sell. "
    "At most once, briefly mention it is not financial advice."
)

INTENT_PROMPT = """You are the command parser for JARVIS, a stock-market voice assistant. The user is in India.
Return ONLY a JSON object with these keys:
  "transcript": exactly what the user said,
  "action": one of "hot_stocks", "analyze", "backtest", "explain", "chat",
  "symbol": Yahoo Finance ticker when action is "analyze" (Indian NSE stocks end with .NS, e.g. RELIANCE.NS, TCS.NS; US stocks are plain, e.g. AAPL), otherwise "",
  "market": "Nifty 50 (India)" or "US large caps" (for hot_stocks; default "Nifty 50 (India)").
Use "hot_stocks" for requests about today's hot, trending, top or best-moving stocks or a market scan.
Use "analyze" when the user asks about one specific stock.
Use "backtest" when asked to run or explain the backtest or accuracy test.
Use "explain" for questions about how this app, its code or its files work.
Use "chat" for anything else."""

# ---------------------------------------------------------------------------
# Styling (Jarvis HUD)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Share+Tech+Mono&display=swap');
.stApp { background: radial-gradient(circle at 50% 0%, #07304a 0%, #020b14 60%); color:#bdefff;
         font-family:'Share Tech Mono', monospace; }
h1,h2,h3,h4 { font-family:'Orbitron', sans-serif !important; color:#00e5ff !important;
              letter-spacing:3px; text-shadow:0 0 12px #00e5ff88; }
[data-testid="stHeader"] { background: transparent; }
.title { text-align:center; font-family:'Orbitron',sans-serif; font-size:2.2rem; color:#00e5ff;
         letter-spacing:12px; text-shadow:0 0 18px #00e5ff; margin-bottom:0; }
.subtitle { text-align:center; color:#5fb9cf; letter-spacing:4px; font-size:.8rem; margin-bottom:12px; }
.hud { border:1px solid #00e5ff55; background:rgba(0,229,255,0.04); border-radius:10px;
       padding:12px 14px; box-shadow:0 0 18px #00e5ff22 inset; }
.stock { display:flex; justify-content:space-between; border:1px solid #00e5ff33; border-radius:8px;
         padding:8px 12px; margin-bottom:8px; background:rgba(0,229,255,0.05); }
.stock small { color:#7fc8da; }
.reactor { position:relative; width:170px; height:170px; margin:8px auto; }
.ring { position:absolute; border-radius:50%; border:2px solid #00e5ff; }
.r1 { inset:0; border-style:dashed; animation:spin 14s linear infinite; }
.r2 { inset:18px; border-color:#00e5ffaa; border-top-color:transparent; animation:spin 6s linear infinite reverse; }
.r3 { inset:38px; border-width:4px; border-bottom-color:transparent; animation:spin 3s linear infinite; }
.core { position:absolute; inset:62px; border-radius:50%;
        background:radial-gradient(circle,#e8ffff 0%,#00e5ff 45%,#006a80 100%);
        box-shadow:0 0 30px #00e5ff,0 0 60px #00e5ff88; animation:pulse 2s ease-in-out infinite; }
@keyframes spin { to { transform:rotate(360deg); } }
@keyframes pulse { 50% { box-shadow:0 0 50px #00e5ff,0 0 90px #00e5ffaa; } }
.status { text-align:center; color:#00ff9c; letter-spacing:4px; font-size:.8rem; margin-bottom:8px; }
.term { height:230px; overflow-y:auto; font-size:.85rem; line-height:1.5; }
.tag { color:#00e5ff; }
.tag.you { color:#ffd166; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def cached_scan(universe):
    return run_screener(universe)


@st.cache_data(ttl=60, show_spinner=False)
def load_sources():
    parts = []
    for name in SOURCE_FILES:
        p = ROOT / name
        if p.exists():
            parts.append(f"===== {name} =====\n{p.read_text(encoding='utf-8', errors='ignore')}")
    return "\n\n".join(parts)


def gemini(contents, json_mode=False):
    cfg = types.GenerateContentConfig(response_mime_type="application/json") if json_mode else None
    last = None
    for model in MODEL_CANDIDATES:
        try:
            r = client.models.generate_content(model=model, contents=contents, config=cfg)
            if r.text:
                return r.text.strip()
        except Exception as e:
            last = e
    raise RuntimeError(f"All Gemini models failed: {last}")


def parse_json(text):
    t = text.strip().strip("`")
    if t.lower().startswith("json"):
        t = t[4:]
    try:
        return json.loads(t)
    except Exception:
        s, e = t.find("{"), t.rfind("}")
        if s != -1 and e != -1:
            try:
                return json.loads(t[s:e + 1])
            except Exception:
                return None
    return None


def clean_speech(text):
    return text.replace("*", "").replace("#", "").replace("`", "").strip()


def run_backtest():
    path = ROOT / "backtest.py"
    if not path.exists():
        return "backtest.py was not found in the project folder."
    p = subprocess.run([sys.executable, str(path)], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=900)
    out = p.stdout or ""
    if p.returncode != 0:
        out += "\n" + (p.stderr or "")[-800:]
    return out.strip()


def speak_component(text, autoplay):
    payload = json.dumps(text).replace("</", "<\\/")
    auto = "say();" if autoplay else ""
    components.html(f"""
    <button id="b" style="background:#031923;color:#00e5ff;border:1px solid #00e5ff;border-radius:6px;
            padding:4px 12px;font-family:monospace;cursor:pointer;">🔊 Replay voice</button>
    <script>
    const text = {payload};
    function say() {{
      const s = window.speechSynthesis; s.cancel();
      const u = new SpeechSynthesisUtterance(text);
      const go = () => {{
        const v = s.getVoices();
        const p = v.find(x => x.lang === 'en-GB') || v.find(x => x.lang === 'en-IN') ||
                  v.find(x => x.lang.startsWith('en'));
        if (p) u.voice = p;
        u.rate = 1.0; u.pitch = 0.85; s.speak(u);
      }};
      if (s.getVoices().length) go(); else s.onvoiceschanged = go;
    }}
    document.getElementById('b').onclick = say;
    {auto}
    </script>""", height=40)


def dark(fig, height=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,229,255,0.03)", height=height,
                      margin=dict(l=10, r=10, t=40, b=10), font=dict(color="#bdefff"))
    return fig


# ---------------------------------------------------------------------------
# Command handling
# ---------------------------------------------------------------------------
def handle(text=None, audio_bytes=None):
    log = st.session_state["log"]
    try:
        if audio_bytes is not None:
            contents = [INTENT_PROMPT, types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav")]
        else:
            contents = f"{INTENT_PROMPT}\n\nUser said: {text}"

        intent = parse_json(gemini(contents, json_mode=True)) or {"transcript": text or "", "action": "chat"}
        said = intent.get("transcript") or text or "(audio unclear)"
        log.append(("YOU", said))
        action = intent.get("action", "chat")

        if action == "hot_stocks":
            market = intent.get("market") if intent.get("market") in UNIVERSES else DEFAULT_MARKET
            st.session_state["market_select"] = market
            with st.spinner("Scanning markets..."):
                st.session_state["hot"] = cached_scan(market)
                st.session_state["hot_market"] = market
            df, _ = st.session_state["hot"]
            facts = "\n".join(
                f"{r['Symbol']}: {r['Signal']}, score {r['Score']}, day {r['Day %']:+.1f}%, "
                f"5-day {r['5d %']:+.1f}%; reasons: {'; '.join(r['why'][:2])}"
                for _, r in df.head(5).iterrows()
            )
            answer = gemini(f"You are JARVIS, a stock-market assistant. {SPOKEN_STYLE}\n"
                            f"Summarize today's top signals in {market}:\n{facts}")
            st.session_state["view"] = "hot"

        elif action == "analyze":
            symbol = (intent.get("symbol") or "").strip().upper()
            if not symbol:
                answer = "Which stock should I analyze?"
            else:
                with st.spinner(f"Analyzing {symbol}..."):
                    res = analyze(symbol, "6mo")
                st.session_state["analysis"] = res
                st.session_state["view"] = "analyze"
                answer = (f"{symbol}. Last close {res['last_close']:.2f}, "
                          f"{res['change_pct']:+.2f} percent on the day, RSI {res['rsi']:.0f}. "
                          f"{res['analysis']}")

        elif action == "backtest":
            with st.spinner("Running the backtest. This can take a few minutes..."):
                out = run_backtest()
            st.session_state["backtest_out"] = out
            st.session_state["view"] = "backtest"
            answer = gemini(f"You are JARVIS. {SPOKEN_STYLE}\nExplain this backtest output plainly and "
                            f"honestly, including whether the signals beat the all-stocks baseline:\n{out[:6000]}")

        elif action == "explain":
            answer = gemini(f"You are JARVIS, the assistant for this stock-analysis app. {SPOKEN_STYLE}\n"
                            f"Answer using the source code below.\n\n{load_sources()}\n\nQUESTION: {said}")

        else:
            answer = gemini(f"You are JARVIS, a calm, concise market assistant. {SPOKEN_STYLE}\n"
                            f"Question: {said}")

        answer = clean_speech(answer)
    except Exception as e:
        answer = f"System fault: {e}"

    log.append(("JARVIS", answer))
    st.session_state["speak"] = answer


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
st.session_state.setdefault("log", [("JARVIS", "Systems online. Tap the mic or type a command.")])
st.session_state.setdefault("view", "hot")
st.session_state.setdefault("market_select", DEFAULT_MARKET)

st.markdown('<div class="title">J.A.R.V.I.S</div>'
            '<div class="subtitle">MARKET INTELLIGENCE INTERFACE</div>', unsafe_allow_html=True)

left, mid, right = st.columns([1.2, 1.4, 2])

# ---------------------------------------------------------------------------
# Middle: reactor, mic, console (processed first so other panels see new state)
# ---------------------------------------------------------------------------
with mid:
    st.markdown('<div class="reactor"><div class="ring r1"></div><div class="ring r2"></div>'
                '<div class="ring r3"></div><div class="core"></div></div>'
                '<div class="status">ALL SYSTEMS ONLINE</div>', unsafe_allow_html=True)

    voice_on = st.checkbox("Voice replies", value=True)
    audio = st.audio_input("🎙️ Tap, speak, then tap stop", key="mic")
    if audio is not None:
        data = audio.getvalue()
        h = hashlib.md5(data).hexdigest()
        if st.session_state.get("last_audio") != h:
            st.session_state["last_audio"] = h
            handle(audio_bytes=data)

typed = st.chat_input("Type a command, e.g. show today's hot stocks")
if typed:
    handle(text=typed)

with mid:
    lines = "".join(
        f'<div><span class="tag {"you" if who == "YOU" else ""}">{who}&gt;</span> '
        f'{html_lib.escape(msg)}</div>'
        for who, msg in st.session_state["log"][-8:]
    )
    st.markdown(f'<div class="hud term">{lines}</div>', unsafe_allow_html=True)

    last_reply = next((m for w, m in reversed(st.session_state["log"]) if w == "JARVIS"), "")
    pending = st.session_state.pop("speak", None)
    if last_reply:
        speak_component(last_reply, autoplay=bool(pending) and voice_on)

    st.caption("Try: “Show today's hot stocks” · “Analyze Reliance” · “Run the backtest” · "
               "“How does the screener score stocks?”")

# ---------------------------------------------------------------------------
# Left: today's hot stocks
# ---------------------------------------------------------------------------
with left:
    st.markdown("### TODAY'S HOT STOCKS")
    market = st.selectbox("Market", list(UNIVERSES.keys()), key="market_select",
                          label_visibility="collapsed")
    if st.button("⟳ Refresh scan", use_container_width=True):
        cached_scan.clear()
        st.session_state.pop("hot_market", None)

    if st.session_state.get("hot_market") != market or "hot" not in st.session_state:
        with st.spinner("Scanning markets..."):
            st.session_state["hot"] = cached_scan(market)
            st.session_state["hot_market"] = market

    df, news = st.session_state["hot"]
    if df.empty:
        st.warning("No market data returned.")
    else:
        for _, r in df.head(8).iterrows():
            chg = r["Day %"]
            color = "#00ff9c" if chg >= 0 else "#ff4d6d"
            st.markdown(
                f'<div class="stock"><div><b>{html_lib.escape(str(r["Symbol"]))}</b><br>'
                f'<small>{html_lib.escape(str(r["Signal"]))} · {r["Score"]}</small></div>'
                f'<div style="text-align:right;color:{color}">{r["Price"]:.2f}<br>{chg:+.2f}%</div></div>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Right: dynamic display
# ---------------------------------------------------------------------------
with right:
    view = st.session_state["view"]

    if view == "analyze" and "analysis" in st.session_state:
        res = st.session_state["analysis"]
        h = res["hist"]
        st.markdown(f"### {res['ticker']} · ANALYSIS")
        a, b, c = st.columns(3)
        a.metric("Last close", f"{res['last_close']:.2f}")
        b.metric("Daily change", f"{res['change_pct']:+.2f}%")
        c.metric("RSI (14)", f"{res['rsi']:.0f}")
        fig = go.Figure(go.Candlestick(x=h.index, open=h["Open"], high=h["High"],
                                       low=h["Low"], close=h["Close"], name="Price"))
        fig.add_trace(go.Scatter(x=h.index, y=h["Close"].rolling(20).mean(), name="SMA 20"))
        fig.update_layout(xaxis_rangeslider_visible=False)
        st.plotly_chart(dark(fig, 400), use_container_width=True)
        st.markdown(f'<div class="hud">{html_lib.escape(res["analysis"])}</div>', unsafe_allow_html=True)

    elif view == "backtest" and st.session_state.get("backtest_out"):
        st.markdown("### BACKTEST OUTPUT")
        st.code(st.session_state["backtest_out"])

    else:
        st.markdown("### SIGNAL OVERVIEW")
        if not df.empty:
            top = df.head(10)
            fig = go.Figure(go.Bar(x=top["Symbol"], y=top["Score"], marker_color="#00e5ff"))
            fig.update_layout(title="Top 10 by score")
            st.plotly_chart(dark(fig, 330), use_container_width=True)
            for _, r in df.head(3).iterrows():
                reasons = "<br>".join("• " + html_lib.escape(x) for x in r["why"][:4])
                st.markdown(f'<div class="hud" style="margin-bottom:8px"><b>{html_lib.escape(str(r["Symbol"]))}</b>'
                            f' · {html_lib.escape(str(r["Signal"]))}<br>{reasons}</div>',
                            unsafe_allow_html=True)

st.caption("⚠️ Educational use only. Signals describe recent price action and headline tone, "
           "not future returns. Not financial advice.")