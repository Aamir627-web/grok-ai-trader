import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import ccxt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="GROK AI | Live Signal Agent", layout="wide")

st.markdown(
    """
<style>
    .stApp { background-color: #0b0f17; color: #e5e7eb; }
    .top-bar { display: flex; justify-content: space-between; align-items: center; background: #111827; padding: 12px 20px; border: 1px solid #1f2937; border-radius: 10px; margin-bottom: 12px; }
    .brand { font-size: 20px; font-weight: 800; color: #fff; }
    .brand span { color: #22c55e; }
    .badge-live { background: #064e3b; color: #34d399; padding: 4px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; }
    .sig-card { background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 12px; margin-bottom: 8px; }
    .sig-long { border-left: 4px solid #22c55e; }
    .sig-short { border-left: 4px solid #ef4444; }
    .sig-wait { border-left: 4px solid #9ca3af; }
    .green { color: #22c55e; font-weight: 700; }
    .red { color: #ef4444; font-weight: 700; }
    .gray { color: #9ca3af; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_ex():
    return ccxt.binance(
        {
            "enableRateLimit": True,
            "rateLimit": 150,
            "retries": 3,
            "options": {"defaultType": "future", "fetchMarkets": ["linear"]},
        }
    )


def rsi(series, period=6):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = -delta.clip(upper=0).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    val = 100 - (100 / (1 + rs))
    return val.where((gain > 1e-12) | (loss > 1e-12), 50.0)


@st.cache_data(ttl=45)
def get_scan_list(min_vol_m=3, limit=30):
    ex = get_ex()
    markets = ex.load_markets()
    perps = [
        s
        for s, m in markets.items()
        if m.get("swap") and m.get("quote") == "USDT" and m.get("active")
    ]
    try:
        tickers = ex.fetch_tickers(perps)
    except Exception:
        return []

    rows = []
    for s in perps:
        t = tickers.get(s, {})
        vol = float(t.get("quoteVolume") or 0)
        chg = float(t.get("percentage") or 0)
        if vol >= min_vol_m * 1_000_000:
            rows.append({"sym": s, "vol": vol, "chg": chg})

    # Top volume + Top gainers + Top losers mix
    by_vol = sorted(rows, key=lambda x: x["vol"], reverse=True)[: limit // 2]
    by_gain = sorted(rows, key=lambda x: x["chg"], reverse=True)[: limit // 4]
    by_loss = sorted(rows, key=lambda x: x["chg"])[: limit // 4]

    seen = set()
    final = []
    for item in by_vol + by_gain + by_loss:
        if item["sym"] not in seen:
            seen.add(item["sym"])
            final.append(item)
    return final[:limit]


def analyze_symbol(sym, chg=0.0):
    ex = get_ex()
    try:
        ohlcv = ex.fetch_ohlcv(sym, "1h", limit=50)
        if not ohlcv or len(ohlcv) < 20:
            return None
        df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "vol"])

        price = float(df["close"].iloc[-1])
        vwap = float(
            (df["close"] * df["vol"]).cumsum().iloc[-1]
            / (df["vol"].cumsum().iloc[-1] + 1e-9)
        )
        ema9 = float(df["close"].ewm(span=9, adjust=False).mean().iloc[-1])
        ema21 = float(df["close"].ewm(span=21, adjust=False).mean().iloc[-1])
        r_val = float(rsi(df["close"], 6).iloc[-1])
        r_prev = float(rsi(df["close"], 6).iloc[-2])

        # Wick & body
        last = df.iloc[-1]
        rng = last["high"] - last["low"]
        upper_wick = (last["high"] - max(last["open"], last["close"])) / (rng + 1e-9)
        lower_wick = (min(last["open"], last["close"]) - last["low"]) / (rng + 1e-9)

        # Score-based voting (-3 se +3)
        score = 0
        reasons = []

        # 1. Trend (VWAP + EMA)
        if price > vwap and ema9 > ema21:
            score += 1
            reasons.append("Bullish Trend (VWAP+EMA)")
        elif price < vwap and ema9 < ema21:
            score -= 1
            reasons.append("Bearish Trend (VWAP+EMA)")

        # 2. RSI Momentum / Reversal
        if r_val <= 32 and r_val > r_prev:
            score += 1
            reasons.append(f"RSI Oversold Bounce ({r_val:.1f})")
        elif r_val >= 72 and r_val < r_prev:
            score -= 1
            reasons.append(f"RSI Overbought Rejection ({r_val:.1f})")
        elif 45 <= r_val <= 65 and price > vwap:
            score += 1
            reasons.append(f"RSI Healthy Bullish ({r_val:.1f})")
        elif 35 <= r_val <= 55 and price < vwap:
            score -= 1
            reasons.append(f"RSI Weak Bearish ({r_val:.1f})")

        # 3. Wick / Rejection / 24h Pump-Dump Fade
        if lower_wick > 0.45 and price > vwap:
            score += 1
            reasons.append("Strong Lower Wick Support")
        elif upper_wick > 0.45:
            score -= 1
            reasons.append("Strong Upper Wick Rejection")

        if chg > 18 and r_val > 68:
            score -= 1
            reasons.append(f"Pump Overextended (+{chg:.1f}%)")
        elif chg < -15 and r_val < 32:
            score += 1
            reasons.append(f"Dump Oversold ({chg:.1f}%)")

        if score >= 2:
            sig = "LONG"
        elif score <= -2:
            sig = "SHORT"
        else:
            sig = "WAIT"

        sl = price * (0.97 if sig == "LONG" else 1.03)
        tp = price * (1.04 if sig == "LONG" else 0.96)

        return {
            "sym": sym.split("/")[0],
            "full": sym,
            "price": price,
            "chg": chg,
            "vwap": vwap,
            "rsi": r_val,
            "sig": sig,
            "score": score,
            "sl": sl,
            "tp": tp,
            "reasons": "; ".join(reasons),
        }
    except Exception:
        return None


def scan_batch(min_vol=3, limit=30):
    items = get_scan_list(min_vol_m=min_vol, limit=limit)
    if not items:
        return []
    args = [(x["sym"], x["chg"]) for x in items]
    with ThreadPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(lambda a: analyze_symbol(a[0], a[1]), args))
    valid = [r for r in res if r]
    valid.sort(key=lambda x: abs(x["score"]), reverse=True)
    return valid


def format_signal_msg(r):
    if r["sig"] == "LONG":
        icon = "🟢"
    elif r["sig"] == "SHORT":
        icon = "🔴"
    else:
        icon = "⚪"
    return (
        f"{icon} **{r['sig']} {r['sym']}** @ `{r['price']:.6g}`\n"
        f"- RSI: `{r['rsi']:.1f}` | 24h: `{r['chg']:+.2f}%` | Score: `{r['score']}`\n"
        f"- Reasons: {r['reasons']}\n"
        f"- SL: `{r['sl']:.6g}` | TP: `{r['tp']:.6g}`"
    )


def answer_user(query, min_vol=3):
    q = query.upper().strip()
    if any(k in q for k in ["SIGNAL", "SCAN", "MARKET", "TRADE"]):
        res = scan_batch(min_vol=min_vol, limit=30)
        longs = [r for r in res if r["sig"] == "LONG"][:5]
        shorts = [r for r in res if r["sig"] == "SHORT"][:5]
        lines = [f"🤖 **Scan Done** ({len(res)} coins):"]
        if longs:
            lines.append("\n🟢 **Top LONG Signals:**")
            for r in longs:
                lines.append(format_signal_msg(r))
        if shorts:
            lines.append("\n🔴 **Top SHORT Signals:**")
            for r in shorts:
                lines.append(format_signal_msg(r))
        if not longs and not shorts:
            lines.append("\nAbhi strong score wale signals nahi mile. Thoda wait karo.")
        return "\n\n".join(lines)

    if "TOP" in q or "GAINER" in q:
        items = get_scan_list(min_vol_m=min_vol, limit=50)
        gainers = sorted(items, key=lambda x: x["chg"], reverse=True)[:5]
        return "🔥 **Top Gainers (24h):**\n" + "\n".join(
            f"- **{g['sym'].split('/')[0]}**: `{g['chg']:+.2f}%` (Vol ${g['vol']/1e6:.1f}M)"
            for g in gainers
        )

    ex = get_ex()
    markets = ex.load_markets()
    matched = None
    for sym in markets:
        base = sym.split("/")[0].upper()
        if q == base or q in base:
            matched = sym
            break
    if matched:
        r = analyze_symbol(matched)
        if r:
            return "📊 **Coin Analysis:**\n" + format_signal_msg(r)
    return (
        "Coin nahi mila. Example: `BTC`, `KGEN`, `RED`, `signal`, `top gainers` likho."
    )


# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Namaste! Main **GROK AI Trader** hoon. Neeche `signal` likho ya auto-scan on rakho—main live Binance signals dunga.",
        }
    ]
if "last_alerted" not in st.session_state:
    st.session_state.last_alerted = {}
if "last_signals" not in st.session_state:
    st.session_state.last_signals = []

# ---------------- SIDEBAR ----------------
st.sidebar.markdown("### ⚙️ AI Controls")
auto_scan = st.sidebar.toggle("Auto-Scan Live Signals", value=True)
interval = st.sidebar.selectbox("Scan Interval (sec)", [30, 60, 120, 300], index=1)
min_vol = st.sidebar.slider("Min 24h Volume ($M)", 1, 50, 3)
limit_coins = st.sidebar.slider("Coins per Scan", 15, 60, 30)

st.markdown(
    """
<div class="top-bar">
    <div class="brand">🤖 GROK <span>AI</span> | Live Signal Agent</div>
    <div><span class="badge-live">● Binance Futures Live</span></div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------- LIVE SIGNALS + CHAT ----------------
@st.fragment(run_every=interval if auto_scan else None)
def live_panel():
    res = scan_batch(min_vol=min_vol, limit=limit_coins)
    longs = [r for r in res if r["sig"] == "LONG"]
    shorts = [r for r in res if r["sig"] == "SHORT"]
    st.session_state.last_signals = longs[:6] + shorts[:6]

    # New signals chat me add karo
    now = time.time()
    for r in longs + shorts:
        key = f"{r['sym']}_{r['sig']}"
        if now - st.session_state.last_alerted.get(key, 0) > 600:
            st.session_state.last_alerted[key] = now
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"🚨 **LIVE SIGNAL**\n" + format_signal_msg(r),
                }
            )

    # Top Stats
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Scanned Coins", len(res))
    c2.metric("LONG Signals", len(longs))
    c3.metric("SHORT Signals", len(shorts))
    c4.metric("Last Scan", datetime.now().strftime("%H:%M:%S"))

    # Signal Cards
    st.markdown("### 🎯 Active Signals")
    if not st.session_state.last_signals:
        st.info("Abhi koi strong signal nahi. Auto-scan chal raha hai...")
    else:
        cols = st.columns(3)
        for i, r in enumerate(st.session_state.last_signals[:6]):
            with cols[i % 3]:
                cls = (
                    "sig-long"
                    if r["sig"] == "LONG"
                    else ("sig-short" if r["sig"] == "SHORT" else "sig-wait")
                )
                color = (
                    "green"
                    if r["sig"] == "LONG"
                    else ("red" if r["sig"] == "SHORT" else "gray")
                )
                st.markdown(
                    f"""
                <div class="sig-card {cls}">
                    <div style="display:flex;justify-content:space-between;">
                        <b>{r['sym']}</b>
                        <span class="{color}">{r['sig']} ({r['score']:+d})</span>
                    </div>
                    <div style="font-size:15px;font-weight:700;margin:4px 0;">{r['price']:.6g}</div>
                    <div style="font-size:12px;color:#9ca3af;">RSI {r['rsi']:.1f} | 24h {r['chg']:+.2f}%</div>
                    <div style="font-size:11px;color:#9ca3af;margin-top:4px;">{r['reasons']}</div>
                    <div style="font-size:11px;color:#e5e7eb;margin-top:4px;">SL: {r['sl']:.6g} | TP: {r['tp']:.6g}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

    # Chat history
    st.markdown("### 💬 AI Chat & Alerts")
    for m in st.session_state.messages[-20:]:
        with st.chat_message(
            m["role"], avatar="🤖" if m["role"] == "assistant" else "👤"
        ):
            st.markdown(m["content"])


live_panel()

user_q = st.chat_input("Pucho: BTC, KGEN, RED, signal, top gainers...")
if user_q:
    st.session_state.messages.append({"role": "user", "content": user_q})
    st.session_state.messages.append(
        {"role": "assistant", "content": answer_user(user_q, min_vol=min_vol)}
    )
    st.rerun()
