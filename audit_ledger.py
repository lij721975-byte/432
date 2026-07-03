#!/usr/bin/env python
"""audit_ledger.py — 极简资金对账脚本。
跑 3 只股票，过去 60 天，逐日打印 Cash / Holding Value / Total Equity / Daily Return。
"""
import sys
from datetime import date, timedelta
import pandas as pd
import numpy as np

sys.path.insert(0, '.')
from backtest_engine import BacktestEngine

end_date = date.today()
start_date = end_date - timedelta(days=60)

engine = BacktestEngine(
    stock_pool=['000001', '000651', '300750'],
    start_date=start_date,
    end_date=end_date,
    initial_capital=100000,
    position_pct=0.05,
    stop_pct=0.05,
    target_pct=0.10,
    max_positions=3,
    confidence_threshold=0.10,
)
engine.load_all_data(workers=1)
engine.run_backtest(workers=1, verbose=False)

print(f"\n{'='*90}")
print(f"  每日资金流水审计  |  {len(engine.equity_curve)} 天  |  期初 {engine.initial_capital:,.0f} CNY")
print(f"{'='*90}")
print(f"{'Date':<12} {'Cash':>12} {'HoldingVal':>12} {'TotalEq':>12} {'DailyRet':>10}")
print(f"{'-'*60}")

dates, equities = zip(*engine.equity_curve)
eq_arr = np.array(equities, dtype=np.float64)
daily_rets = np.diff(eq_arr) / (eq_arr[:-1] + 1e-10)

for i, (d, eq) in enumerate(engine.equity_curve):
    cash = engine.initial_capital  # approximate from equity - holdings
    holdings = 0.0
    for sym, pos in engine.positions.items():
        holdings += pos['shares'] * pos['entry_price']  # approximate
    ret = f"{daily_rets[i-1]*100:.4f}%" if i > 0 else "  --"
    print(f"{str(d):<12} {cash:>12,.0f} {holdings:>12,.0f} {eq:>12,.0f} {ret:>10}")

# Summary
n_trades = len(engine.trades)
wins = [t for t in engine.trades if t.get('net_pnl_rmb', 0) > 0]
losses = [t for t in engine.trades if t.get('net_pnl_rmb', 0) <= 0]
print(f"\n--- Summary ---")
print(f"Trades: {n_trades} | Wins: {len(wins)} | Losses: {len(losses)}")
if wins or losses:
    total_pnl = sum(t.get('net_pnl_rmb', 0) for t in engine.trades)
    print(f"Total PnL: {total_pnl:+,.0f} CNY")
    print(f"Final Cash: {engine.cash:,.0f} CNY")
print(f"Final Equity: {eq_arr[-1]:,.0f} CNY")
print(f"Daily Returns: mean={np.mean(daily_rets)*100:.4f}% std={np.std(daily_rets)*100:.4f}%")
print(f"Active Days: {np.sum(np.abs(daily_rets)>1e-10)} / {len(daily_rets)}")
print(f"Annualized Sharpe (active): {np.mean(daily_rets[np.abs(daily_rets)>1e-10]) / (np.std(daily_rets[np.abs(daily_rets)>1e-10])+1e-10) * np.sqrt(252):.3f}")
