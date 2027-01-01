import time
from config import *
from agents import (
    DataCollectorAgent,
    LiquidityFilterAgent,
    TrendVWAPAgent,
    MomentumRSIAgent,
    PumpFundingAgent,
    RiskManagerAgent,
    ConsensusAgent,
    ExecutionAgent,
    PositionMonitorAgent,
    AuditKillSwitchAgent,
)


def run_once():
    data_a = DataCollectorAgent()
    liq_a = LiquidityFilterAgent()
    trend_a = TrendVWAPAgent()
    mom_a = MomentumRSIAgent()
    pump_a = PumpFundingAgent()
    risk_a = RiskManagerAgent()
    cons_a = ConsensusAgent()
    exec_a = ExecutionAgent()
    monitor_a = PositionMonitorAgent()
    audit_a = AuditKillSwitchAgent()

    print("\n========== SCAN START ==========")
    prices = {}

    for sym in SYMBOLS:
        try:
            df, ticker, funding = data_a.fetch(sym)
        except Exception as e:
            print(f"Fetch error {sym}: {e}")
            continue

        price = float(df["close"].iloc[-1])
        prices[sym] = price

        ok, vol = liq_a.check(df, ticker)
        if not ok:
            print(f"SKIP {sym} | Low volume: {vol:,.0f} USDT")
            continue

        t_vote, _, vwap = trend_a.vote(df)
        m_vote, rsi_val = mom_a.vote(df)
        p_vote, wick, funding = pump_a.vote(df, funding)

        signal = cons_a.decide([t_vote, m_vote, p_vote])
        print(f"{sym} | Price={price:.6f} VWAP={vwap:.6f} RSI={rsi_val:.1f} Votes=[{t_vote},{m_vote},{p_vote}] => {signal}")

        if signal == "WAIT":
            continue

        plan = risk_a.plan(audit_a.balance, price, signal)
        trade = exec_a.execute(sym, signal, plan, price)
        monitor_a.add(trade)

    closed = monitor_a.update(prices)
    for pos, exit_price, reason in closed:
        audit_a.record(pos, exit_price, reason)
        if audit_a.should_kill():
            return False

    print("========== SCAN END ==========")
    return True


if __name__ == "__main__":
    print(f"Starting 10-Agent Bot | DRY_RUN={DRY_RUN} | Symbols={len(SYMBOLS)}")
    run_once()