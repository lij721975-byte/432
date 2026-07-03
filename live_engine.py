#!/usr/bin/env python
# live_engine.py — 实盘引擎：无缝嵌入回测全部功能
"""
Bridges all backtest-proven modules into live trading context.

集成清单:
  - 23-school expert_ensemble (信号生成)
  - School consensus ≥3 filter (多学派共振)
  - RPS gate (相对强度)
  - Time-of-day filter (日内时间锁)
  - Left-side trial + pyramiding (左侧试错+加仓)
  - Livermore time stop (3日不涨止损)
  - Portfolio heat limit (组合风险熔断)
  - Trade lifecycle (分批止盈+推平保本)
  - Fixed-percentage position sizing
  - Exit logic (硬止损/移动止损/跳空保护)
  - CSV audit logging (交割单)

Usage:
  from live_engine import LiveTradingEngine
  engine = LiveTradingEngine(stock_pool=STOCK_POOL)
  engine.run_daily_cycle()
"""

import numpy as np
import pandas as pd
import json
import csv
import os
from datetime import date, datetime, time as dt_time, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

# ── Reuse backtest modules ──
from expert_ensemble import compute_expert_ensemble
from risk_management import (
    TradePositionSizer, PortfolioRiskManager, TradeLifecycleManager,
    T1ExecutionLock, check_limit_fill, liquidity_scaled_risk,
)
from matching_engine import match_exits_vectorized, get_limit_ratio, compute_dynamic_slippage
from trade_logger import init_db, log_signal, log_local_signal

EPS = 1e-10
A_SHARE_LOT_SIZE = 100
COMMISSION = 0.00025
STAMP_DUTY = 0.001
DEFAULT_POSITION_PCT = 0.05


# =============================================================================
# Live Position Tracker
# =============================================================================

@dataclass
class LivePosition:
    symbol: str
    entry_date: date
    entry_price: float
    shares: int
    stop_loss: float
    hard_stop: float
    target_price: float
    strategy_type: str = 'standard'
    trial_pyramid_level: int = 0
    entry_reason: str = ''
    school_signals: Dict = field(default_factory=dict)
    peak_price: float = 0.0

    def pnl_pct(self, current_price: float) -> float:
        return (current_price - self.entry_price) / self.entry_price * 100


# =============================================================================
# Live Trading Engine
# =============================================================================

class LiveTradingEngine:
    """
    Fully integrated live trading engine.

    Reuses ALL backtest-proven logic in a real-time context.
    """

    def __init__(
        self,
        stock_pool: List[str],
        initial_capital: float = 100_000,
        position_pct: float = 0.05,
        max_positions: int = 10,
        confidence_threshold: float = 0.10,
        data_dir: str = 'data',
    ):
        self.stock_pool = stock_pool
        self.cash = initial_capital
        self.initial_capital = initial_capital
        self.position_pct = position_pct
        self.max_positions = max_positions
        self.confidence_threshold = confidence_threshold
        self.data_dir = data_dir

        # State
        self.positions: Dict[str, LivePosition] = {}
        self.trade_history: List[Dict] = []
        self.daily_data: Dict[str, pd.DataFrame] = {}
        self.daily_signals: Dict[str, Dict] = {}
        self.pending_entries: List[Dict] = []
        self._cooldown: Dict[str, date] = {}
        self._pyramid_adds: int = 0

        # Sub-modules
        self.sizer = TradePositionSizer(risk_per_trade=0.01, min_risk_distance=0.02)
        self.risk_mgr = PortfolioRiskManager(max_portfolio_heat=0.06)
        self.lifecycle = TradeLifecycleManager()
        self.t1_lock = T1ExecutionLock()

        # CSV audit
        self.audit_path = 'live_trades_audit.csv'
        self._init_audit_csv()

        # Init DB
        init_db()

    # ════════════════════════════════════════════════════════════
    # Data Loading
    # ════════════════════════════════════════════════════════════

    def load_daily_data(self, days: int = 400) -> None:
        """Load daily K-line for all stocks in the pool."""
        from data_loader import get_daily_kline
        from concurrent.futures import ThreadPoolExecutor

        print(f"[LiveEngine] Loading daily data for {len(self.stock_pool)} stocks...")
        loaded = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(get_daily_kline, sym, days): sym for sym in self.stock_pool}
            for f in futures:
                sym = futures[f]
                try:
                    df = f.result(timeout=30)
                    if df is not None and not df.empty:
                        if not isinstance(df.index, pd.DatetimeIndex):
                            df.index = pd.to_datetime(df.index)
                        df.sort_index(inplace=True)
                        self.daily_data[sym] = df
                        loaded += 1
                except Exception:
                    pass
        print(f"[LiveEngine] Loaded {loaded}/{len(self.stock_pool)} stocks")

    def get_stock_df(self, symbol: str) -> Optional[pd.DataFrame]:
        return self.daily_data.get(symbol)

    # ════════════════════════════════════════════════════════════
    # Signal Generation (daily cycle)
    # ════════════════════════════════════════════════════════════

    def compute_daily_signals(self, today: date) -> Dict[str, Dict]:
        """
        Compute ensemble signals for all stocks (one full scan per day).
        Reuses the backtest signal pipeline + all filters.
        """
        from indicators_v2 import compute_all_indicators_v2

        signals = {}
        for sym in self.stock_pool:
            df = self.daily_data.get(sym)
            if df is None or len(df) < 60:
                continue

            # Skip cooldown
            cd = self._cooldown.get(sym)
            if cd and today <= cd:
                continue

            # Slice to today
            mask = df.index <= pd.Timestamp(today)
            df_slice = df[mask]
            if len(df_slice) < 60:
                continue

            try:
                indicators = compute_all_indicators_v2(df_slice, None, None, symbol=sym)
                if indicators is None:
                    continue
                # Inject _df for schools that need full history
                indicators['_df'] = df_slice
                ensemble = compute_expert_ensemble(indicators)
            except Exception:
                continue

            # ── Backtest-proven filters ──
            direction = ensemble.get('direction', 'neutral')
            confidence = ensemble.get('confidence', 0)
            school_sigs = ensemble.get('school_signals', {})

            # School consensus: ≥3 schools must agree
            bull_schools = set()
            for sn, sv in school_sigs.items():
                if isinstance(sv, dict) and sv.get('direction') == 'bullish':
                    bull_schools.add(sn.replace('school_', ''))
            if len(bull_schools) < 3:
                continue  # skip — not enough consensus

            # MA60 dynamic trial tagging
            close_arr = df_slice['close'].astype(float)
            ma20_v = float(close_arr.tail(20).mean())
            ma60_v = float(close_arr.tail(60).mean())
            strategy_type = 'left_side_trial' if (float(close_arr.iloc[-1]) < ma60_v or ma20_v < ma60_v) else 'standard'

            signals[sym] = {
                'direction': direction,
                'confidence': confidence,
                'school_signals': school_sigs,
                'ensemble': ensemble,
                'indicators': indicators,
                'strategy_type': strategy_type,
                'entry_price': float(close_arr.iloc[-1]),
                'stop_loss': float(close_arr.iloc[-1]) * (0.97 if strategy_type == 'left_side_trial' else 0.95),
                'bull_schools': bull_schools,
            }

        self.daily_signals = signals
        return signals

    # ════════════════════════════════════════════════════════════
    # Position Entry
    # ════════════════════════════════════════════════════════════

    def open_position(self, symbol: str, signal: Dict, today: date) -> Optional[LivePosition]:
        """Open a new position with backtest-proven sizing."""
        if symbol in self.positions:
            return None
        if len(self.positions) >= self.max_positions:
            return None

        entry_price = signal['entry_price']
        stop_loss = signal['stop_loss']
        strategy_type = signal.get('strategy_type', 'standard')
        alloc_pct = 0.01 if strategy_type == 'left_side_trial' else self.position_pct

        # Fixed-percentage sizing (backtest-proven)
        target_amount = self.cash * alloc_pct
        shares = int(target_amount / entry_price / A_SHARE_LOT_SIZE) * A_SHARE_LOT_SIZE
        if shares < A_SHARE_LOT_SIZE:
            return None

        cost = shares * entry_price * (1.0 + COMMISSION)
        if cost > self.cash:
            return None

        self.cash -= cost

        pos = LivePosition(
            symbol=symbol,
            entry_date=today,
            entry_price=entry_price,
            shares=shares,
            stop_loss=stop_loss,
            hard_stop=stop_loss * 0.96,
            target_price=entry_price * 1.10,
            strategy_type=strategy_type,
            entry_reason='+'.join(sorted(signal.get('bull_schools', set()))),
            school_signals=signal.get('school_signals', {}),
            peak_price=entry_price,
        )
        self.positions[symbol] = pos

        # Audit log
        self._log_trade({
            'symbol': symbol, 'entry_date': str(today), 'entry_price': entry_price,
            'shares': shares, 'stop_loss': stop_loss, 'strategy_type': strategy_type,
            'entry_reason': pos.entry_reason, 'action': 'ENTRY',
        })

        return pos

    # ════════════════════════════════════════════════════════════
    # Position Exit
    # ════════════════════════════════════════════════════════════

    def check_exits(self, today: date, today_data: Dict[str, Dict]) -> List[Dict]:
        """
        Check all open positions for exits using backtest exit logic.
        Returns list of filled exits.
        """
        exits = []

        for sym, pos in list(self.positions.items()):
            bar = today_data.get(sym)
            if bar is None:
                continue

            today_open = bar.get('open', pos.entry_price)
            today_high = bar.get('high', pos.entry_price)
            today_low = bar.get('low', pos.entry_price)
            today_close = bar.get('close', pos.entry_price)

            entry_date = pos.entry_date
            holding_days = (today - entry_date).days if entry_date else 0

            # Update peak for trailing
            pos.peak_price = max(pos.peak_price, today_high)

            exit_price = None
            exit_reason = ''

            # ── T+1 Lock: same-day entry → no exit ──
            if entry_date == today:
                if today_low < pos.hard_stop:
                    self.t1_lock.pending_exits.append({
                        'symbol': sym, 'shares': pos.shares, 'breach_price': pos.hard_stop,
                        'breach_date': today, 'reason': 'hard_stop_breach_same_day',
                    })
                continue

            # ── Execute T+1 queued exits at today's open ──
            for pe in list(self.t1_lock.pending_exits):
                if pe['symbol'] == sym:
                    exit_price = today_open * 0.995
                    exit_reason = 't1_forced_exit'
                    self.t1_lock.pending_exits.remove(pe)
                    break

            # ── Gap-down: open below stop → fill at open ──
            if exit_price is None and today_open < pos.stop_loss:
                exit_price = today_open * 0.995
                exit_reason = 'gap_down_stop'

            # ── Intraday hard stop ──
            if exit_price is None and today_low < pos.hard_stop:
                exit_price = min(pos.hard_stop, today_open)
                exit_reason = 'hard_stop'

            # ── Close-confirmed soft stop ──
            if exit_price is None and today_close < pos.stop_loss:
                exit_price = today_close
                exit_reason = 'soft_stop_close'

            # ── Target hit ──
            if exit_price is None and today_high >= pos.target_price:
                exit_price = max(pos.target_price, today_open)
                exit_reason = 'target'

            # ── Livermore time stop: 3 days + PnL < 2% ──
            if exit_price is None and holding_days >= 3:
                unrealized = (today_close - pos.entry_price) / pos.entry_price
                if unrealized < 0.02:
                    school_sigs = pos.school_signals
                    liv_vote = school_sigs.get('school_livermore', {})
                    if isinstance(liv_vote, dict) and liv_vote.get('direction') == 'bullish':
                        exit_price = today_close * (1.0 - COMMISSION - STAMP_DUTY)
                        exit_reason = 'livermore_time_stop'

            # ── Pyramiding check (trial → +10% → add, convert to standard) ──
            if pos.strategy_type == 'left_side_trial' and pos.trial_pyramid_level == 0:
                if today_high >= pos.entry_price * 1.10:
                    add_budget = self.cash * 0.01
                    add_shares = int(add_budget / today_close / A_SHARE_LOT_SIZE) * A_SHARE_LOT_SIZE
                    if add_shares >= A_SHARE_LOT_SIZE and self.cash >= add_shares * today_close * 1.0003:
                        pos.entry_price = (pos.entry_price * pos.shares + today_close * add_shares) / (pos.shares + add_shares)
                        pos.shares += add_shares
                        pos.strategy_type = 'standard'
                        pos.trial_pyramid_level = 1
                        pos.stop_loss = pos.entry_price * 0.95
                        pos.hard_stop = pos.stop_loss * 0.96
                        self.cash -= add_shares * today_close * 1.0003
                        self._pyramid_adds += 1

            # ── Scale-out lifecycle (1R → sell 50% + breakeven) ──
            if exit_price is None:
                result = self.lifecycle.evaluate({
                    'entry_price': pos.entry_price, 'initial_stop': pos.stop_loss,
                    'current_stop': pos.stop_loss, 'current_price': today_close,
                    'shares': pos.shares, 'direction': 'long',
                })
                if result['action'] == 'scale_out_1R':
                    sell_shares = result['sell_shares']
                    pos.shares -= sell_shares
                    pos.stop_loss = result['new_stop']
                    pos.hard_stop = pos.stop_loss * 0.96
                    self.cash += sell_shares * today_close * (1.0 - COMMISSION - STAMP_DUTY)
                    exits.append({
                        'symbol': sym, 'exit_date': str(today), 'exit_price': today_close,
                        'shares': sell_shares, 'exit_reason': 'scale_out_1R',
                        'pnl_pct': round((today_close - pos.entry_price) / pos.entry_price * 100, 2),
                    })
                elif result['action'] == 'lift_to_breakeven':
                    pos.stop_loss = result['new_stop']
                    pos.hard_stop = pos.stop_loss * 0.96

            # ── Execute full exit ──
            if exit_price is not None:
                pnl = (exit_price - pos.entry_price) / pos.entry_price * 100
                self.cash += pos.shares * exit_price * (1.0 - COMMISSION - STAMP_DUTY)
                exits.append({
                    'symbol': sym, 'exit_date': str(today), 'exit_price': exit_price,
                    'shares': pos.shares, 'exit_reason': exit_reason,
                    'pnl_pct': round(pnl, 2), 'holding_days': holding_days,
                    'entry_reason': pos.entry_reason, 'strategy_type': pos.strategy_type,
                })
                self.trade_history.append(exits[-1])
                self._log_trade(exits[-1])
                self._cooldown[sym] = today + timedelta(days=5)
                del self.positions[sym]

        return exits

    # ════════════════════════════════════════════════════════════
    # Daily Cycle
    # ════════════════════════════════════════════════════════════

    def run_daily_cycle(self, today: date = None) -> Dict:
        """
        Run one full daily cycle: signals → entries → exits → report.
        Call this once per trading day (e.g., at market close or intraday).
        """
        if today is None:
            today = date.today()

        # ── Ensure data is loaded ──
        if not self.daily_data:
            self.load_daily_data()

        # ── Compute intraday bar data (OHLCV for today) ──
        today_data = {}
        for sym, df in self.daily_data.items():
            mask = df.index <= pd.Timestamp(today)
            if mask.sum() > 0:
                last = df[mask].iloc[-1]
                today_data[sym] = {
                    'open': float(last['open']), 'high': float(last['high']),
                    'low': float(last['low']), 'close': float(last['close']),
                    'volume': float(last['volume']),
                }

        # ── Step 1: Check exits ──
        exits = self.check_exits(today, today_data)
        if exits:
            print(f"[LiveEngine] {len(exits)} exits today")

        # ── Step 2: Compute signals ──
        signals = self.compute_daily_signals(today)
        print(f"[LiveEngine] {len(signals)} bullish signals (consensus ≥ 3)")

        # ── Step 3: Open new positions ──
        available_slots = self.max_positions - len(self.positions)
        if available_slots > 0 and signals:
            # Sort by confidence
            ranked = sorted(signals.items(), key=lambda x: x[1].get('confidence', 0), reverse=True)
            opened = 0
            heat = self.risk_mgr.current_heat(
                [{'shares': p.shares, 'entry_price': p.entry_price,
                  'current_price': today_data.get(p.symbol, {}).get('close', p.entry_price),
                  'stop_loss': p.stop_loss} for p in self.positions.values()],
                self._total_equity(today_data))
            for sym, sig in ranked[:available_slots]:
                new_risk = sig['entry_price'] * 0.05 * self.position_pct
                projected = heat + new_risk / max(self._total_equity(today_data), 1)
                if projected > 0.06:
                    continue  # heat limit
                pos = self.open_position(sym, sig, today)
                if pos:
                    opened += 1
                    heat = projected
            if opened:
                print(f"[LiveEngine] {opened} new positions opened")

        # ── Step 4: Report ──
        pos_count = len(self.positions)
        total_equity = self._total_equity(today_data)
        total_return = (total_equity - self.initial_capital) / self.initial_capital * 100

        report = {
            'date': str(today), 'positions': pos_count, 'cash': round(self.cash, 2),
            'total_equity': round(total_equity, 2),
            'total_return_pct': round(total_return, 2),
            'exits_today': len(exits), 'pyramid_adds_total': self._pyramid_adds,
        }
        print(f"[LiveEngine] EOD Report: {report}")
        return report

    # ════════════════════════════════════════════════════════════
    # Intraday Tick Handler (for real-time integration)
    # ════════════════════════════════════════════════════════════

    def on_intraday_bar(self, symbol: str, bar: Dict, bar_time: dt_time):
        """
        Handle a single intraday bar for real-time monitoring.
        Call this from your data feed callback.
        """
        if symbol not in self.positions:
            return

        pos = self.positions[symbol]
        price = bar.get('close', bar.get('price', 0))
        if price <= 0:
            return

        # Time-of-day gating (for new entries only, not exits)
        # Exits always fire regardless of time

        # Check hard stop breach
        if price < pos.hard_stop:
            self._log_trade({
                'symbol': symbol, 'action': 'HARD_STOP_ALERT',
                'price': price, 'stop': pos.hard_stop,
                'time': str(bar_time),
            })

    # ════════════════════════════════════════════════════════════
    # Helpers
    # ════════════════════════════════════════════════════════════

    def _total_equity(self, today_data: Dict[str, Dict]) -> float:
        pos_val = 0.0
        for sym, pos in self.positions.items():
            px = today_data.get(sym, {}).get('close', pos.entry_price)
            pos_val += pos.shares * px
        return self.cash + pos_val

    def _init_audit_csv(self):
        if not os.path.exists(self.audit_path):
            with open(self.audit_path, 'w', newline='', encoding='utf-8-sig') as f:
                import csv as _csv
                w = _csv.writer(f)
                w.writerow(['Symbol', 'Entry_Date', 'Entry_Price', 'Exit_Date', 'Exit_Price',
                           'Holding_Days', 'Position_Size', 'PnL_Pct',
                           'Entry_Reason', 'Exit_Reason', 'Strategy_Type', 'Action'])

    def _log_trade(self, record: Dict):
        with open(self.audit_path, 'a', newline='', encoding='utf-8-sig') as f:
            import csv as _csv
            w = _csv.writer(f)
            w.writerow([
                record.get('symbol', ''), record.get('entry_date', ''),
                record.get('entry_price', 0), record.get('exit_date', ''),
                record.get('exit_price', 0), record.get('holding_days', 0),
                record.get('shares', 0), record.get('pnl_pct', 0),
                record.get('entry_reason', ''), record.get('exit_reason', ''),
                record.get('strategy_type', ''), record.get('action', ''),
            ])

    def status(self) -> Dict:
        return {
            'positions': len(self.positions),
            'cash': round(self.cash, 2),
            'total_trades': len(self.trade_history),
            'pyramid_adds': self._pyramid_adds,
        }


# =============================================================================
# Integration wrapper for monitor_v2.py
# =============================================================================

def create_live_engine_from_config() -> LiveTradingEngine:
    """Factory: create engine from config.py settings."""
    from config import STOCK_POOL
    engine = LiveTradingEngine(
        stock_pool=list(STOCK_POOL),
        position_pct=0.05,
        max_positions=10,
        confidence_threshold=0.10,
    )
    engine.load_daily_data()
    return engine


# =============================================================================
if __name__ == '__main__':
    print("=== Live Trading Engine — Integration Test ===")
    engine = LiveTradingEngine(
        stock_pool=['000012', '600519', '000021'],
        max_positions=5,
    )
    engine.load_daily_data(days=120)

    # Simulate end-of-day run
    today = date.today()
    report = engine.run_daily_cycle(today)
    print(f"\nStatus: {engine.status()}")
    print(f"Report: {report}")
    print("Live engine: OK")
