"""
J.A.R.V.I.S - desktop voice assistant for your stock app.

Put this file in the SAME folder as app.py, stock_engine.py, screener.py and backtest.py.
Run it with:   python jarvis_desktop.py

It only READS/IMPORTS your existing files (nothing is modified) and uses the same
Gemini API key through stock_engine's client (your .env file).
"""
import collections
import io
import json
import math
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import wave
from pathlib import Path

import customtkinter as ctk
import matplotlib
import numpy as np
import sounddevice as sd

matplotlib.use("TkAgg")
from google.genai import types  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Reuse your existing modules and the same Gemini client / API key (read-only).
from stock_engine import analyze, client, MODEL_CANDIDATES  # noqa: E402
from screener import UNIVERSES, run_screener  # noqa: E402

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEFAULT_MARKET = "Nifty 50 (India)"
SOURCE_FILES = ["app.py", "pages/1_Hot_Stocks.py", "stock_engine.py", "screener.py", "backtest.py"]
SAMPLE_RATE = 16000
SCAN_TTL = 900  # seconds

BG, PANEL, EDGE = "#020b14", "#061a26", "#0b4a5f"
CY, GREEN, RED, AMBER, TXT = "#00e5ff", "#00ff9c", "#ff4d6d", "#ffd166", "#bdefff"

SPOKEN_STYLE = (
    "Reply in at most 4 short spoken sentences, plain text only: no markdown, no emojis, "
    "no bullet points. Describe signals and data only; never tell the user to buy or sell. "
    "At most once, briefly mention it is not financial advice."
)

INTENT_PROMPT = """You are the command parser for JARVIS, a stock-market voice assistant. The user is in India.
Return ONLY a JSON object with these keys:
  "transcript": exactly what the user said (empty string if no clear speech),
  "addressed": true if the user addressed the assistant by name ("Jarvis"), otherwise false,
  "action": one of "hot_stocks", "analyze", "backtest", "explain", "chat",
  "symbol": Yahoo Finance ticker when action is "analyze" (Indian NSE stocks end with .NS, e.g. RELIANCE.NS, TCS.NS; US stocks are plain, e.g. AAPL), otherwise "",
  "market": "Nifty 50 (India)" or "US large caps" (for hot_stocks; default "Nifty 50 (India)").
Use "hot_stocks" for requests about today's hot, trending, top or best-moving stocks or a market scan.
Use "analyze" when the user asks about one specific stock.
Use "backtest" when asked to run or explain the backtest or accuracy test.
Use "explain" for questions about how this app, its code or its files work.
Use "chat" for anything else."""

# ---------------------------------------------------------------------------
# Shared state (worker threads talk to the UI through ui_q)
# ---------------------------------------------------------------------------
ui_q = queue.Queue()
cmd_q = queue.Queue()
tts_q = queue.Queue()
busy = threading.Event()
speaking = threading.Event()
listening = threading.Event()
voice_on = threading.Event()
voice_on.set()
stop = threading.Event()
rec_lock = threading.Lock()
audio_state = {"thresh": 0.02, "ok": True}
scan_cache = {}


def ui(kind, payload=None):
    ui_q.put((kind, payload))


def idle_status():
    ui("status", "LISTENING" if listening.is_set() else "STANDBY")


# ---------------------------------------------------------------------------
# Gemini helpers
# ---------------------------------------------------------------------------
def gemini(contents, json_mode=False):
    cfg = types.GenerateContentConfig(response_mime_type="application/json") if json_mode else None
    last = None
    for model in MODEL_CANDIDATES:
        try:
            r = client.models.generate_content(model=model, contents=contents, config=cfg)
            if r.text:
                return r.text.strip()
        except Exception as e:  # try the next model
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


def load_sources():
    parts = []
    for name in SOURCE_FILES:
        p = ROOT / name
        if p.exists():
            parts.append(f"===== {name} =====\n{p.read_text(encoding='utf-8', errors='ignore')}")
    return "\n\n".join(parts)  # .env is never read


def get_scan(market):
    now = time.time()
    cached = scan_cache.get(market)
    if cached and now - cached[0] < SCAN_TTL:
        return cached[1], cached[2]
    df, news = run_screener(market)
    scan_cache[market] = (now, df, news)
    return df, news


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


# ---------------------------------------------------------------------------
# Voice output (one dedicated thread owns the TTS engine)
# ---------------------------------------------------------------------------
def _speak_windows(text):
    """Speak through Windows' built-in speech engine (no extra packages, no COM-thread issues)."""
    import os
    env = dict(os.environ, JARVIS_TEXT=text)
    cmd = ("Add-Type -AssemblyName System.Speech; "
           "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
           "$s.Speak($env:JARVIS_TEXT)")
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd], env=env, check=True,
                   capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def tts_loop():
    engine = None
    if sys.platform != "win32":
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 175)
        except Exception as e:
            ui("log", ("JARVIS", f"Voice output unavailable ({e})."))
            return
    while not stop.is_set():
        text = tts_q.get()
        if text is None:
            break
        speaking.set()
        ui("status", "SPEAKING")
        try:
            if engine is None:
                _speak_windows(text)
            else:
                engine.say(text)
                engine.runAndWait()
        except Exception as e:
            ui("log", ("JARVIS", f"Voice error: {e}"))
        finally:
            speaking.clear()
            idle_status()


# ---------------------------------------------------------------------------
# Voice input
# ---------------------------------------------------------------------------
def calibrate():
    """Measure background noise once so the silence detector fits your room."""
    try:
        with rec_lock:
            data = sd.rec(int(SAMPLE_RATE * 0.8), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
            sd.wait()
        rms = float(np.sqrt(np.mean(data ** 2)))
        audio_state["thresh"] = float(min(max(rms * 3.5, 0.012), 0.08))
    except Exception as e:
        audio_state["ok"] = False
        ui("log", ("JARVIS", f"Microphone unavailable ({e}). Typed commands still work."))


def record_utterance(abort, max_wait=6.0, max_len=12.0, silence_end=1.2):
    """Record one phrase: waits for speech, stops after a pause. Caller must hold rec_lock."""
    chunk = int(SAMPLE_RATE * 0.1)
    thresh = audio_state["thresh"]
    pre = collections.deque(maxlen=3)
    frames, started = [], False
    waited = total = silent = 0.0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=chunk) as stream:
        while not abort():
            data, _ = stream.read(chunk)
            rms = float(np.sqrt(np.mean(data ** 2)))
            if not started:
                pre.append(data)
                waited += 0.1
                if rms > thresh:
                    started = True
                    frames = list(pre)
                elif waited >= max_wait:
                    return None
            else:
                frames.append(data)
                total += 0.1
                silent = 0.0 if rms > thresh else silent + 0.1
                if silent >= silence_end or total >= max_len:
                    break
    if not frames:
        return None
    audio = np.concatenate(frames)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def listener():
    """Always-listening loop: only acts on phrases that start with / contain 'Jarvis'."""
    while not stop.is_set():
        if (not listening.is_set() or not audio_state["ok"] or busy.is_set()
                or speaking.is_set() or not cmd_q.empty()):
            time.sleep(0.2)
            continue
        if not rec_lock.acquire(blocking=False):
            time.sleep(0.2)
            continue
        try:
            ui("status", "LISTENING")
            audio = record_utterance(lambda: stop.is_set() or not listening.is_set() or busy.is_set())
        except Exception as e:
            audio = None
            audio_state["ok"] = False
            ui("log", ("JARVIS", f"Microphone error: {e}"))
        finally:
            rec_lock.release()
        if audio and listening.is_set():
            cmd_q.put(("audio", audio, True))


# ---------------------------------------------------------------------------
# Command processing (single worker thread)
# ---------------------------------------------------------------------------
def reply(answer):
    answer = clean_speech(answer)
    ui("log", ("JARVIS", answer))
    if voice_on.is_set() and answer:
        tts_q.put(answer)


def analyze_symbol(symbol):
    res = analyze(symbol, "6mo")
    ui("analysis", res)
    return (f"{symbol}. Last close {res['last_close']:.2f}, {res['change_pct']:+.2f} percent on the day, "
            f"RSI {res['rsi']:.0f}. {res['analysis']}")


def process(job):
    kind = job[0]

    if kind == "scan":
        _, market, force = job
        if force:
            scan_cache.pop(market, None)
        df, news = get_scan(market)
        ui("hot", (df, news, market, False))
        return

    if kind == "analyze":
        symbol = job[1]
        ui("log", ("YOU", f"Analyze {symbol}"))
        reply(analyze_symbol(symbol))
        return

    if kind == "text":
        contents = f"{INTENT_PROMPT}\n\nUser said: {job[1]}"
        require_wake = False
        fallback = {"transcript": job[1], "action": "chat", "addressed": True}
    else:  # audio
        contents = [INTENT_PROMPT, types.Part.from_bytes(data=job[1], mime_type="audio/wav")]
        require_wake = job[2]
        fallback = {"transcript": "", "action": "chat", "addressed": False}

    intent = parse_json(gemini(contents, json_mode=True)) or fallback
    said = (intent.get("transcript") or "").strip()
    if not said:
        return
    if require_wake and not intent.get("addressed"):
        return  # heard something, but nobody said "Jarvis"

    ui("log", ("YOU", said))
    action = intent.get("action", "chat")

    if action == "hot_stocks":
        market = intent.get("market") if intent.get("market") in UNIVERSES else DEFAULT_MARKET
        ui("market", market)
        df, news = get_scan(market)
        ui("hot", (df, news, market, True))
        facts = "\n".join(
            f"{r['Symbol']}: {r['Signal']}, score {r['Score']}, day {r['Day %']:+.1f}%, "
            f"5-day {r['5d %']:+.1f}%; reasons: {'; '.join(r['why'][:2])}"
            for _, r in df.head(5).iterrows()
        )
        reply(gemini(f"You are JARVIS, a stock-market assistant. {SPOKEN_STYLE}\n"
                     f"Summarize today's top signals in {market}:\n{facts}"))

    elif action == "analyze":
        symbol = (intent.get("symbol") or "").strip().upper()
        reply(analyze_symbol(symbol) if symbol else "Which stock should I analyze?")

    elif action == "backtest":
        ui("status", "BACKTEST RUNNING")
        out = run_backtest()
        ui("backtest", out)
        reply(gemini(f"You are JARVIS. {SPOKEN_STYLE}\nExplain this backtest output plainly and honestly, "
                     f"including whether the signals beat the all-stocks baseline:\n{out[:6000]}"))

    elif action == "explain":
        reply(gemini(f"You are JARVIS, the assistant for this stock-analysis app. {SPOKEN_STYLE}\n"
                     f"Answer using the source code below.\n\n{load_sources()}\n\nQUESTION: {said}"))

    else:
        reply(gemini(f"You are JARVIS, a calm, concise market assistant. {SPOKEN_STYLE}\nQuestion: {said}"))


def worker():
    while not stop.is_set():
        job = cmd_q.get()
        if job is None:
            break
        busy.set()
        ui("status", "PROCESSING")
        try:
            process(job)
        except Exception as e:
            reply(f"System fault: {e}")
        finally:
            busy.clear()
            if not speaking.is_set():
                idle_status()


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
def style_ax(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="#7fc8da", labelsize=8)
    for s in ax.spines.values():
        s.set_color(EDGE)
    ax.grid(color="#0b3345", linewidth=0.5, alpha=0.6)


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class Jarvis(ctk.CTk):
    STATUS_STYLE = {
        "STANDBY": ("#5fb9cf", 0.6),
        "LISTENING": (GREEN, 1.4),
        "PROCESSING": (AMBER, 4.0),
        "SPEAKING": (CY, 2.5),
        "BACKTEST RUNNING": (AMBER, 4.0),
    }

    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("J.A.R.V.I.S - Market Intelligence")
        self.geometry("1420x860")
        self.minsize(1150, 720)
        self.configure(fg_color=BG)

        self.t = 0.0
        self.speed = 0.6
        self.market = DEFAULT_MARKET
        self.view = "hot"
        self.hot_df = None

        self.columnconfigure(0, weight=3, uniform="c")
        self.columnconfigure(1, weight=4, uniform="c")
        self.columnconfigure(2, weight=6, uniform="c")
        self.rowconfigure(0, weight=1)

        self._build_left()
        self._build_mid()
        self._build_right()

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.poll)
        self.after(40, self.animate)
        self.after(SCAN_TTL * 1000, self.auto_refresh)

        self.add_log("JARVIS", "Systems online. Click SPEAK, switch on Always listen, or type a command.")

    # ----- layout -------------------------------------------------------
    def _panel(self, col, padx):
        f = ctk.CTkFrame(self, fg_color=PANEL, border_width=1, border_color=EDGE, corner_radius=12)
        f.grid(row=0, column=col, sticky="nsew", padx=padx, pady=12)
        return f

    def _build_left(self):
        left = self._panel(0, (12, 6))
        ctk.CTkLabel(left, text="TODAY'S HOT STOCKS", font=("Consolas", 16, "bold"),
                     text_color=CY).pack(pady=(14, 6))
        self.market_menu = ctk.CTkOptionMenu(left, values=list(UNIVERSES), command=self.on_market,
                                             fg_color="#08283a", button_color=EDGE, text_color=TXT)
        self.market_menu.set(DEFAULT_MARKET)
        self.market_menu.pack(fill="x", padx=12)
        ctk.CTkButton(left, text="REFRESH SCAN", command=self.refresh, fg_color="#08283a",
                      hover_color=EDGE, border_width=1, border_color=CY, text_color=CY
                      ).pack(fill="x", padx=12, pady=8)
        self.hot_note = ctk.CTkLabel(left, text="Scanning markets...", text_color="#7fc8da",
                                     font=("Consolas", 11))
        self.hot_note.pack()
        self.hot_frame = ctk.CTkScrollableFrame(left, fg_color="transparent")
        self.hot_frame.pack(fill="both", expand=True, padx=8, pady=(4, 10))

    def _build_mid(self):
        mid = self._panel(1, 6)
        ctk.CTkLabel(mid, text="J.A.R.V.I.S", font=("Consolas", 28, "bold"),
                     text_color=CY).pack(pady=(14, 0))
        ctk.CTkLabel(mid, text="MARKET INTELLIGENCE INTERFACE", font=("Consolas", 10),
                     text_color="#5fb9cf").pack()

        self.canvas = tk.Canvas(mid, width=230, height=230, bg=PANEL, highlightthickness=0)
        self.canvas.pack(pady=8)
        c = self.canvas
        self.arc_items, self.arc_cfg = [], []
        for box, width, speed in (((10, 10, 220, 220), 3, 1.2), ((32, 32, 198, 198), 3, -2.0),
                                  ((54, 54, 176, 176), 4, 3.5)):
            for base in (0, 180):
                self.arc_items.append(c.create_arc(*box, start=base, extent=100, style="arc",
                                                   outline=CY, width=width))
                self.arc_cfg.append((base, speed))
        c.create_oval(76, 76, 154, 154, outline=CY, width=2)
        self.core = c.create_oval(89, 89, 141, 141, fill=CY, outline="#e8ffff", width=2)

        self.status = ctk.CTkLabel(mid, text="STANDBY", font=("Consolas", 14, "bold"), text_color="#5fb9cf")
        self.status.pack()

        row = ctk.CTkFrame(mid, fg_color="transparent")
        row.pack(pady=8)
        ctk.CTkButton(row, text="SPEAK", width=90, command=self.on_speak, fg_color="#08283a",
                      hover_color=EDGE, border_width=1, border_color=CY, text_color=CY
                      ).grid(row=0, column=0, padx=6)
        self.sw_listen = ctk.CTkSwitch(row, text="Always listen", command=self.on_listen_toggle,
                                       progress_color=CY, text_color=TXT)
        self.sw_listen.grid(row=0, column=1, padx=6)
        self.sw_voice = ctk.CTkSwitch(row, text="Voice", command=self.on_voice_toggle,
                                      progress_color=CY, text_color=TXT)
        self.sw_voice.select()
        self.sw_voice.grid(row=0, column=2, padx=6)

        self.log = ctk.CTkTextbox(mid, fg_color="#04131c", text_color=TXT, font=("Consolas", 12),
                                  border_width=1, border_color=EDGE, wrap="word")
        self.log.pack(fill="both", expand=True, padx=12, pady=(4, 8))
        self.log.tag_config("you", foreground=AMBER)
        self.log.tag_config("jarvis", foreground=CY)
        self.log.configure(state="disabled")

        bar = ctk.CTkFrame(mid, fg_color="transparent")
        bar.pack(fill="x", padx=12, pady=(0, 12))
        self.entry = ctk.CTkEntry(bar, placeholder_text="Type a command and press Enter...",
                                  fg_color="#04131c", border_color=EDGE, text_color=TXT)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda e: self.send_typed())
        ctk.CTkButton(bar, text="SEND", width=70, command=self.send_typed, fg_color="#08283a",
                      hover_color=EDGE, border_width=1, border_color=CY, text_color=CY
                      ).pack(side="left", padx=(6, 0))

    def _build_right(self):
        right = self._panel(2, (6, 12))
        top = ctk.CTkFrame(right, fg_color="transparent")
        top.pack(fill="x", padx=12, pady=(12, 0))
        self.metrics = {}
        for i, name in enumerate(("SYMBOL", "LAST CLOSE", "DAY CHANGE", "RSI (14)")):
            box = ctk.CTkFrame(top, fg_color="#08283a", border_width=1, border_color=EDGE, corner_radius=8)
            box.grid(row=0, column=i, padx=4, sticky="ew")
            top.columnconfigure(i, weight=1)
            ctk.CTkLabel(box, text=name, font=("Consolas", 10), text_color="#7fc8da").pack(pady=(6, 0))
            lbl = ctk.CTkLabel(box, text="--", font=("Consolas", 18, "bold"), text_color=CY)
            lbl.pack(pady=(0, 6))
            self.metrics[name] = lbl

        self.fig = Figure(figsize=(6.4, 3.8), dpi=100, facecolor=PANEL)
        self.mpl = FigureCanvasTkAgg(self.fig, master=right)
        self.mpl.get_tk_widget().configure(bg=PANEL, highlightthickness=0)
        self.mpl.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=8)

        self.note = ctk.CTkTextbox(right, height=170, fg_color="#04131c", text_color=TXT,
                                   font=("Consolas", 12), border_width=1, border_color=EDGE, wrap="word")
        self.note.pack(fill="x", padx=12, pady=(0, 12))
        self.set_note("Click a stock on the left, or ask me to analyze one.")

    # ----- animation / polling ------------------------------------------
    def animate(self):
        self.t += self.speed
        for item, (base, spd) in zip(self.arc_items, self.arc_cfg):
            self.canvas.itemconfigure(item, start=(base + self.t * spd) % 360)
        r = 26 + 4 * math.sin(self.t / 6)
        self.canvas.coords(self.core, 115 - r, 115 - r, 115 + r, 115 + r)
        self.after(40, self.animate)

    def poll(self):
        try:
            while True:
                kind, payload = ui_q.get_nowait()
                self.dispatch(kind, payload)
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def dispatch(self, kind, payload):
        if kind == "log":
            self.add_log(*payload)
        elif kind == "status":
            color, speed = self.STATUS_STYLE.get(payload, ("#5fb9cf", 1.0))
            self.status.configure(text=payload, text_color=color)
            self.speed = speed
        elif kind == "market":
            self.market = payload
            self.market_menu.set(payload)
        elif kind == "hot":
            df, _news, market, show = payload
            self.hot_df = df
            self.render_hot(df, market)
            if show:
                self.view = "hot"
            if self.view == "hot":
                self.draw_overview(df)
        elif kind == "analysis":
            self.view = "analyze"
            self.draw_analysis(payload)
        elif kind == "backtest":
            self.view = "backtest"
            self.set_note(payload or "(no output)")

    # ----- rendering ----------------------------------------------------
    def add_log(self, who, text):
        self.log.configure(state="normal")
        self.log.insert("end", f"{who}> ", "you" if who == "YOU" else "jarvis")
        self.log.insert("end", text + "\n\n")
        self.log.configure(state="disabled")
        self.log.see("end")

    def set_note(self, text):
        self.note.configure(state="normal")
        self.note.delete("1.0", "end")
        self.note.insert("end", text)
        self.note.configure(state="disabled")

    def render_hot(self, df, market):
        for w in self.hot_frame.winfo_children():
            w.destroy()
        if df is None or df.empty:
            self.hot_note.configure(text="No market data returned.")
            return
        self.hot_note.configure(text=f"{market} - click a stock to analyze")
        for _, r in df.head(12).iterrows():
            sym = str(r["Symbol"])
            chg = float(r["Day %"])
            color = GREEN if chg >= 0 else RED
            signal = str(r["Signal"]).split(" ", 1)[-1]  # drop the emoji prefix
            card = ctk.CTkFrame(self.hot_frame, fg_color="#08283a", border_width=1,
                                border_color=EDGE, corner_radius=8)
            card.pack(fill="x", pady=4, padx=2)
            left = ctk.CTkLabel(card, text=f"{sym}\n{signal} | {r['Score']}", justify="left",
                                anchor="w", font=("Consolas", 12), text_color=TXT)
            left.pack(side="left", padx=10, pady=6)
            right = ctk.CTkLabel(card, text=f"{r['Price']:.2f}\n{chg:+.2f}%", justify="right",
                                 font=("Consolas", 12, "bold"), text_color=color)
            right.pack(side="right", padx=10)
            for w in (card, left, right):
                w.bind("<Button-1>", lambda e, s=sym: self.on_click_stock(s))
                w.configure(cursor="hand2")

    def draw_overview(self, df):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        style_ax(ax)
        top = df.head(10)
        ax.bar(top["Symbol"].str.replace(".NS", "", regex=False), top["Score"], color=CY)
        ax.set_title("Top 10 by score", color=CY, fontsize=10)
        ax.tick_params(axis="x", rotation=45)
        self.fig.tight_layout()
        self.mpl.draw_idle()
        for name in self.metrics:
            self.metrics[name].configure(text="--")
        lines = []
        for _, r in df.head(3).iterrows():
            lines.append(f"{r['Symbol']} - {str(r['Signal']).split(' ', 1)[-1]}")
            lines += [f"  * {x}" for x in r["why"][:4]]
            lines.append("")
        self.set_note("\n".join(lines))

    def draw_analysis(self, res):
        h = res["hist"].tail(130)
        self.fig.clear()
        gs = self.fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
        ax1 = self.fig.add_subplot(gs[0])
        ax2 = self.fig.add_subplot(gs[1], sharex=ax1)
        style_ax(ax1)
        style_ax(ax2)
        x = np.arange(len(h))
        o, hi, lo, c, v = (h[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close", "Volume"))
        cols = np.where(c >= o, GREEN, RED)
        ax1.vlines(x, lo, hi, colors=cols, linewidth=1)
        ax1.bar(x, np.abs(c - o), bottom=np.minimum(o, c), width=0.6, color=cols)
        ax1.plot(x, h["Close"].rolling(20).mean().to_numpy(), color=CY, linewidth=1.2)
        ax2.bar(x, v, color=cols, width=0.6, alpha=0.7)
        ticks = np.linspace(0, len(h) - 1, 6, dtype=int)
        ax2.set_xticks(ticks)
        ax2.set_xticklabels([h.index[i].strftime("%d %b") for i in ticks])
        for lbl in ax1.get_xticklabels():
            lbl.set_visible(False)
        ax1.set_title(f"{res['ticker']}  (candles + 20-day average)", color=CY, fontsize=10)
        self.mpl.draw_idle()

        self.metrics["SYMBOL"].configure(text=str(res["ticker"]))
        self.metrics["LAST CLOSE"].configure(text=f"{res['last_close']:.2f}")
        chg = res["change_pct"]
        self.metrics["DAY CHANGE"].configure(text=f"{chg:+.2f}%", text_color=GREEN if chg >= 0 else RED)
        self.metrics["RSI (14)"].configure(text=f"{res['rsi']:.0f}")
        self.set_note(res["analysis"])

    # ----- actions ------------------------------------------------------
    def send_typed(self):
        text = self.entry.get().strip()
        if text:
            self.entry.delete(0, "end")
            cmd_q.put(("text", text))

    def on_click_stock(self, symbol):
        cmd_q.put(("analyze", symbol))

    def on_market(self, value):
        self.market = value
        self.hot_note.configure(text="Scanning markets...")
        cmd_q.put(("scan", value, False))

    def refresh(self):
        self.hot_note.configure(text="Scanning markets...")
        cmd_q.put(("scan", self.market, True))

    def auto_refresh(self):
        cmd_q.put(("scan", self.market, True))
        self.after(SCAN_TTL * 1000, self.auto_refresh)

    def on_speak(self):
        threading.Thread(target=self._push_to_talk, daemon=True).start()

    def _push_to_talk(self):
        if not audio_state["ok"] or busy.is_set() or speaking.is_set():
            return
        if not rec_lock.acquire(blocking=False):
            return
        try:
            ui("status", "LISTENING")
            audio = record_utterance(lambda: stop.is_set())
        except Exception as e:
            audio = None
            ui("log", ("JARVIS", f"Microphone error: {e}"))
        finally:
            rec_lock.release()
        if audio:
            cmd_q.put(("audio", audio, False))
        else:
            ui("log", ("JARVIS", "I did not catch anything."))
            idle_status()

    def on_listen_toggle(self):
        if self.sw_listen.get():
            listening.set()
            ui("log", ("JARVIS", "Always-listen on. Start commands with 'Jarvis'."))
        else:
            listening.clear()
        idle_status()

    def on_voice_toggle(self):
        if self.sw_voice.get():
            voice_on.set()
        else:
            voice_on.clear()

    def on_close(self):
        stop.set()
        listening.clear()
        cmd_q.put(None)
        tts_q.put(None)
        self.destroy()


if __name__ == "__main__":
    threading.Thread(target=tts_loop, daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=listener, daemon=True).start()
    threading.Thread(target=calibrate, daemon=True).start()
    cmd_q.put(("scan", DEFAULT_MARKET, False))
    tts_q.put("Systems online.")
    Jarvis().mainloop()