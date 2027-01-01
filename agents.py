import ccxt
import pandas as pd
from config import *

class DataCollectorAgent:
    """Agent 1: Binance se candles, ticker aur funding data laata hai"""
    def __init__(self):
        self.ex = ccxt.binance({"options": {"defaultType": "future"}})

    def fetch(self, symbol):
        ohlcv = self.ex.fetch_ohlcv(symbol, TIMEFRAME, limit=CANDLE_LIMIT)
        df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "vol"])
        ticker = self.ex.fetch_ticker(symbol)
        try:
            funding = self.ex.fetch_funding_rate(symbol).get("fundingRate", 0.0)
        except Exception:
            funding = 0.0
        return df, ticker, funding


class LiquidityFilterAgent:
    """Agent 2: Low-volume / risky coins skip karta hai"""
    def check(self, df, ticker):
        vol_usdt = ticker.get("quoteVolume")
        if not vol_usdt:
            vol_usdt = float((df["close"] * df["vol"]).tail(24).sum())
        return vol_usdt >= MIN_VOL_USDT, float(vol_usdt)


class TrendVWAPAgent:
    """Agent 3: VWAP aur Higher Highs/Lows se trend batata hai"""
    def vote(self, df):
        vwap_series = (df["close"] * df["vol"]).cumsum() / (df["vol"].cumsum() + 1e-9)
        price = df["close"].iloc[-1]
        vwap = vwap_series.iloc[-1]
        recent_high = df["high"].tail(5).max()
        prev_high = df["high"].iloc[-15:-5].max()
        recent_low = df["low"].tail(5).min()
        prev_low = df["low"].iloc[-15:-5].min()

        if price > vwap and recent_high > prev_high:
            return "LONG", price, vwap
        if price < vwap and recent_low < prev_low:
            return "SHORT", price, vwap
        return "WAIT", price, vwap


class MomentumRSIAgent:
    """Agent 4: RSI(6) se overbought/oversold momentum check karta hai"""
    def rsi(self, series, period=6):
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = -delta.clip(upper=0).rolling(period).mean()
        rs = gain / (loss + 1e-9)
        return 100 - (100 / (1 + rs))

    def vote(self, df):
        rsi_val = float(self.rsi(df["close"]).iloc[-1])
        if rsi_val >= RSI_OVERBOUGHT:
            return "SHORT", rsi_val
        if rsi_val <= RSI_OVERSOLD:
            return "LONG", rsi_val
        return "WAIT", rsi_val


class PumpFundingAgent:
    """Agent 5: Pump/rejection wick + crowded funding detect karta hai"""
    def vote(self, df, funding):
        last = df.iloc[-1]
        rng = last["high"] - last["low"]
        upper_wick = last["high"] - max(last["open"], last["close"])
        wick_ratio = upper_wick / (rng + 1e-9)

        if wick_ratio > 0.5 and funding > 0.0002:
            return "SHORT", wick_ratio, funding
        return "WAIT", wick_ratio, funding


class RiskManagerAgent:
    """Agent 6: Position size, SL/TP aur leverage cap calculate karta hai"""
    def plan(self, balance, entry, side):
        risk_amt = balance * MAX_RISK_PER_TRADE
        if side == "LONG":
            sl = entry * (1 - SL_PCT)
            tp = entry * (1 + TP_PCT)
        else:
            sl = entry * (1 + SL_PCT)
            tp = entry * (1 - TP_PCT)

        per_unit_risk = abs(entry - sl)
        qty = round(risk_amt / (per_unit_risk + 1e-9), 6)
        notional = qty * entry
        max_notional = balance * MAX_LEVERAGE
        if notional > max_notional:
            qty = round(max_notional / entry, 6)

        return {"qty": qty, "sl": sl, "tp": tp, "risk_amt": risk_amt}


class ConsensusAgent:
    """Agent 7: Sab agents ke votes se final LONG/SHORT/WAIT decision"""
    def decide(self, votes):
        longs = votes.count("LONG")
        shorts = votes.count("SHORT")
        if longs >= 2 and shorts == 0:
            return "LONG"
        if shorts >= 2 and longs == 0:
            return "SHORT"
        return "WAIT"


class ExecutionAgent:
    """Agent 8: Paper mode me trade execute/simulate karta hai"""
    def execute(self, symbol, side, plan, price):
        trade = {
            "symbol": symbol,
            "side": side,
            "entry": price,
            "qty": plan["qty"],
            "sl": round(plan["sl"], 6),
            "tp": round(plan["tp"], 6),
            "paper": DRY_RUN,
        }
        print(f"[{'PAPER' if DRY_RUN else 'LIVE'}] {side} {symbol} | Entry={price:.6f} Qty={plan['qty']} SL={trade['sl']} TP={trade['tp']}")
        return trade


class PositionMonitorAgent:
    """Agent 9: Open paper positions ko monitor karta hai (SL/TP/trailing)"""
    def __init__(self):
        self.positions = []

    def add(self, trade):
        self.positions.append(trade)

    def update(self, prices):
        closed = []
        still_open = []
        for pos in self.positions:
            sym = pos["symbol"]
            if sym not in prices:
                still_open.append(pos)
                continue
            price = prices[sym]
            hit_tp = (pos["side"] == "LONG" and price >= pos["tp"]) or (pos["side"] == "SHORT" and price <= pos["tp"])
            hit_sl = (pos["side"] == "LONG" and price <= pos["sl"]) or (pos["side"] == "SHORT" and price >= pos["sl"])

            if hit_tp:
                print(f"[TP HIT] {sym} {pos['side']} @ {price:.6f}")
                closed.append((pos, price, "TP"))
            elif hit_sl:
                print(f"[SL HIT] {sym} {pos['side']} @ {price:.6f}")
                closed.append((pos, price, "SL"))
            else:
                still_open.append(pos)
        self.positions = still_open
        return closed


class AuditKillSwitchAgent:
    """Agent 10: PnL track, logs aur daily max loss par stop"""
    def __init__(self):
        self.balance = STARTING_BALANCE
        self.daily_pnl = 0.0
        self.consecutive_losses = 0

    def record(self, pos, exit_price, reason):
        entry = pos["entry"]
        qty = pos["qty"]
        if pos["side"] == "LONG":
            pnl = (exit_price - entry) * qty
        else:
            pnl = (entry - exit_price) * qty

        self.daily_pnl += pnl
        self.balance += pnl

        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        print(f"[AUDIT] {reason} | PnL={pnl:+.2f} USDT | Balance={self.balance:.2f} | DailyPnL={self.daily_pnl:+.2f}")

    def should_kill(self):
        loss_limit = -STARTING_BALANCE * DAILY_MAX_LOSS_PCT
        if self.daily_pnl <= loss_limit:
            print("KILL-SWITCH: Daily max loss hit! Bot stopped.")
            return True
        if self.consecutive_losses >= 3:
            print("KILL-SWITCH: 3 consecutive losses! Bot stopped.")
            return True
        return False