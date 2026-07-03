#!/usr/bin/env python
# signal_generator.py — 无状态信号发生器（回测策略 API 封装）
"""
Pure "data in → signal out" black box. Zero backtest dependencies.

Usage:
  from signal_generator import AlphaSignalGenerator
  gen = AlphaSignalGenerator()
  signal = gen.generate_signal(daily_data_df, intraday_15m_df, symbol, bar_time)

Input:
  - daily_data_df: 全市场日线 (MultiIndex or dict of DataFrames), ≥60 days
  - intraday_15m_df: 单只股票当天 15 分钟 K 线 (DatetimeIndex, OHLCV)
  - symbol: 股票代码
  - bar_time: 当前 15 分钟 K 线的时间 (datetime.time), 用于日内时间锁

Output:
  {"symbol": "000001", "action": "buy", "confidence": 0.85,
   "stop_loss_price": 10.50, "target_price": 12.00,
   "entry_reason": "classical+busch+gann", "strategy_type": "standard"}
"""

import numpy as np
import pandas as pd
import json
import os
from typing import Dict, List, Optional, Any, Tuple
from datetime import time as dt_time
from pathlib import Path

EPS = 1e-10


class AlphaSignalGenerator:
    """
    Stateless alpha signal generator.

    Cold-start (__init__): loads XGBoost model, school config, RPS config.
    Hot-path (generate_signal): daily whitelist → intraday indicators → 21 schools → XGBoost → signal.

    Fully decoupled from broker API, DuckDB, backtest loop, or position tracking.
    """

    def __init__(
        self,
        model_path: str = None,
        rps_threshold: float = 0.80,
        rps_lookback: int = 60,
        school_consensus_min: int = 3,
        confidence_floor: float = 0.10,
    ):
        """
        Args:
            model_path: path to trained XGBoost model (.json). Auto-detects if None.
            rps_threshold: RPS percentile floor (0.80 = top 20%).
            rps_lookback: lookback days for RPS computation.
            school_consensus_min: minimum schools that must agree (default 3).
            confidence_floor: minimum ensemble confidence to output a signal.
        """
        self.rps_threshold = rps_threshold
        self.rps_lookback = rps_lookback
        self.school_consensus_min = school_consensus_min
        self.confidence_floor = confidence_floor

        # ── Load XGBoost model ──
        self._ml_model = None
        self._ml_ready = False
        if model_path is None:
            model_path = Path(__file__).parent / 'models' / 'xgb_master.json'
        self._model_path = model_path
        self._load_ml_model()

        # ── RPS cache ──
        self._rps_cache: Dict[Any, Dict[str, float]] = {}  # date → {symbol: rps_pct}

        # ── Trend-following schools (for time-of-day gate) ──
        self._trend_schools = {
            'school_tang', 'school_wyckoff', 'school_classical',
            'school_roc_breakout', 'school_busch',
        }

        # ── RPS-gated schools (require top-20% relative strength) ──
        self._rps_gated_schools = {
            'school_wyckoff', 'school_classical', 'school_pattern_features',
        }

    # ════════════════════════════════════════════════════════════
    # Cold-start: model loading
    # ════════════════════════════════════════════════════════════

    def _load_ml_model(self):
        """Lazy-load XGBoost model from disk."""
        try:
            import xgboost as xgb
            if os.path.exists(str(self._model_path)):
                self._ml_model = xgb.XGBClassifier()
                self._ml_model.load_model(str(self._model_path))
                self._ml_ready = True
        except Exception:
            pass  # Model not available → use rule-based only

    # ════════════════════════════════════════════════════════════
    # Hot-path: core signal generation
    # ════════════════════════════════════════════════════════════

    def generate_signal(
        self,
        daily_data: Dict[str, pd.DataFrame],
        intraday_df: pd.DataFrame,
        symbol: str,
        bar_time: Optional[dt_time] = None,
    ) -> Dict[str, Any]:
        """
        Generate a trading signal for a single stock.

        Args:
            daily_data: {symbol: daily DataFrame} for the ENTIRE market (needed for RPS).
            intraday_df: single stock's intraday 15-min bars for TODAY only.
            symbol: stock code.
            bar_time: current intraday bar time (for time-of-day filter).

        Returns:
            {"symbol": str, "action": "buy"/"neutral"/"sell",
             "confidence": float, "stop_loss_price": float or None,
             "target_price": float or None, "entry_reason": str, ...}
        """
        result = {
            'symbol': symbol,
            'action': 'neutral',
            'confidence': 0.0,
            'stop_loss_price': None,
            'target_price': None,
            'entry_reason': '',
            'strategy_type': 'standard',
        }

        # ── Step 1: RPS whitelist check ──
        today = intraday_df.index[-1].date() if len(intraday_df) > 0 else None
        if today is None:
            return result

        rps_pct = self._get_stock_rps(daily_data, symbol, today)
        if rps_pct is None or rps_pct < self.rps_threshold:
            return result  # Not in top percentile — skip

        # ── Step 2: Time-of-day gate ──
        if bar_time is not None:
            morning_trap = dt_time(9, 30) <= bar_time <= dt_time(10, 15)
            if morning_trap:
                return result  # Opening auction — no signals

        # ── Step 3: Daily MA + trend check ──
        stock_daily = daily_data.get(symbol)
        if stock_daily is None or len(stock_daily) < self.rps_lookback:
            return result

        close_arr = stock_daily['close'].astype(float)
        if len(close_arr) < self.rps_lookback:
            return result

        ma60 = float(close_arr.tail(self.rps_lookback).mean())
        today_close = float(close_arr.iloc[-1])
        if today_close <= ma60:
            return result  # Below MA60 — no trend support

        # ── Step 4: Compute indicators + ensemble ──
        try:
            from indicators_v2 import compute_all_indicators_v2
            indicators = compute_all_indicators_v2(stock_daily, None, None, symbol=symbol)
            if indicators is None:
                return result
            indicators['_df'] = stock_daily  # Full history for NaN-safe schools
            # Inject cross-sectional macros
            indicators['_macro_breadth'] = self._compute_breadth(daily_data, today)
            indicators['_roc60_rank_pct'] = rps_pct
            indicators['_intraday_time'] = str(bar_time) if bar_time else ''
        except Exception:
            return result

        try:
            from expert_ensemble import compute_expert_ensemble
            ensemble = compute_expert_ensemble(indicators)
        except Exception:
            return result

        direction = ensemble.get('ensemble_signal') or ensemble.get('direction', 'neutral')
        confidence = ensemble.get('ensemble_confidence') or ensemble.get('confidence', 0)
        school_signals = ensemble.get('school_signals', {})

        if direction != 'bullish' or confidence < self.confidence_floor:
            return result

        # ── Step 5: School consensus check ──
        bull_schools = set()
        for sn, sv in school_signals.items():
            if isinstance(sv, dict) and sv.get('direction') == 'bullish':
                bull_schools.add(sn.replace('school_', ''))
        if len(bull_schools) < self.school_consensus_min:
            return result

        # ── Step 6: MA60 dynamic trial tagging ──
        ma20_v = float(close_arr.tail(20).mean())
        strategy_type = 'left_side_trial' if (today_close < ma60 or ma20_v < ma60) else 'standard'

        # ── Step 7: SL/TP computation ──
        atr_val = float(indicators.get('atr14', indicators.get('atr', today_close * 0.03)) or today_close * 0.03)
        stop_loss = today_close - atr_val * 1.5 if strategy_type != 'left_side_trial' else today_close * 0.97
        target_price = today_close + atr_val * 2.5

        # ── Step 8: XGBoost override ──
        if self._ml_ready:
            try:
                ml_dir, ml_prob, _ = self._ml_model.predict(school_signals)
                if ml_dir == 'bullish':
                    confidence = min(0.99, confidence * (1.0 + ml_prob * 0.3))
            except Exception:
                pass

        # ── Build entry reason ──
        entry_reason = '+'.join(sorted(bull_schools)[:5])

        return {
            'symbol': symbol,
            'action': 'buy' if direction == 'bullish' else 'neutral',
            'confidence': round(float(confidence), 3),
            'stop_loss_price': round(float(stop_loss), 2),
            'target_price': round(float(target_price), 2),
            'entry_reason': entry_reason,
            'strategy_type': strategy_type,
            'schools': list(bull_schools),
            'atr': round(float(atr_val), 3),
            'rps_pct': round(float(rps_pct), 3),
        }

    # ════════════════════════════════════════════════════════════
    # Batch mode: scan all stocks
    # ════════════════════════════════════════════════════════════

    def generate_batch_signals(
        self,
        daily_data: Dict[str, pd.DataFrame],
        intraday_data: Dict[str, pd.DataFrame],
        bar_time: Optional[dt_time] = None,
        verbose: bool = False,
    ) -> List[Dict]:
        """
        Scan all stocks and return signals sorted by confidence descending.

        Args:
            daily_data: {symbol: daily DataFrame} for ALL market stocks.
            intraday_data: {symbol: intraday DataFrame} for today's bars.
            bar_time: current time (for time-of-day filter).

        Returns:
            List of signal dicts, sorted by confidence.
        """
        signals = []
        for sym in daily_data:
            intra_df = intraday_data.get(sym)
            if intra_df is None or intra_df.empty:
                continue
            sig = self.generate_signal(daily_data, intra_df, sym, bar_time)
            if sig['action'] == 'buy':
                signals.append(sig)

        signals.sort(key=lambda s: s['confidence'], reverse=True)
        if verbose and signals:
            print(f"[SignalGen] {len(signals)} buy signals generated")
            for s in signals[:5]:
                print(f"  {s['symbol']}: conf={s['confidence']:.2f} "
                      f"reason={s['entry_reason'][:40]}")
        return signals

    # ════════════════════════════════════════════════════════════
    # Internal helpers
    # ════════════════════════════════════════════════════════════

    def _get_stock_rps(
        self, daily_data: Dict[str, pd.DataFrame], symbol: str, target_date: Any
    ) -> Optional[float]:
        """Compute stock's RPS percentile for a given date. Cached per date."""
        cache_key = str(target_date)
        if cache_key not in self._rps_cache:
            self._compute_rps_for_date(daily_data, target_date)
        cache = self._rps_cache.get(cache_key, {})
        return cache.get(symbol)

    def _compute_rps_for_date(
        self, daily_data: Dict[str, pd.DataFrame], target_date: Any
    ) -> None:
        """Compute RPS percentile for all stocks on a given date."""
        roc_map = {}
        ts = pd.Timestamp(target_date)
        for sym, df in daily_data.items():
            if df is None or len(df) < self.rps_lookback + 1:
                continue
            mask = df.index <= ts
            close_f = df['close'].astype(float)[mask]
            if len(close_f) < self.rps_lookback + 1:
                continue
            roc_map[sym] = float(close_f.iloc[-1]) / float(close_f.iloc[-(self.rps_lookback + 1)]) - 1.0

        if not roc_map:
            self._rps_cache[str(target_date)] = {}
            return

        sorted_vals = sorted(roc_map.values())
        n = len(sorted_vals)
        cache = {}
        for sym, roc in roc_map.items():
            cache[sym] = sum(1 for v in sorted_vals if v <= roc) / n
        self._rps_cache[str(target_date)] = cache

    def _compute_breadth(
        self, daily_data: Dict[str, pd.DataFrame], target_date: Any
    ) -> float:
        """Market breadth: % of stocks above MA20."""
        above = 0; total = 0
        ts = pd.Timestamp(target_date)
        for sym, df in daily_data.items():
            if df is None or len(df) < 21:
                continue
            mask = df.index <= ts
            c = df['close'].astype(float)[mask]
            if len(c) < 21:
                continue
            total += 1
            if float(c.iloc[-1]) > float(c.tail(20).mean()):
                above += 1
        return above / max(total, 1) if total > 0 else 0.50


# =============================================================================
# Quick test
# =============================================================================

if __name__ == '__main__':
    import sys; sys.path.insert(0, '.')
    from data_loader import get_daily_kline
    from datetime import datetime

    print("=== AlphaSignalGenerator Test ===")
    gen = AlphaSignalGenerator()

    # Load test data
    test_data = {}
    for code in ['000012', '600519', '000021', '300750']:
        df = get_daily_kline(code, days=120)
        if df is not None and not df.empty:
            test_data[code] = df

    # Simulate intraday (proxy from last 5 daily bars — real usage would have 15-min data)
    for sym, df in test_data.items():
        intra_proxy = df.iloc[-5:].copy()
        intra_proxy.index = pd.date_range(
            start=f'{df.index[-1].date()} 10:30', periods=5, freq='15min')
        sig = gen.generate_signal(
            test_data, intra_proxy, sym, bar_time=datetime.now().time())
        print(f"  {sym}: action={sig['action']} conf={sig['confidence']:.2f} "
              f"reason={sig['entry_reason'][:30]} rps={sig.get('rps_pct',0):.2f}")

    # Batch test
    print(f"\n=== Batch Scan ===")
    intra_map = {}
    for sym, df in test_data.items():
        intra_map[sym] = df.iloc[-5:].copy()
        intra_map[sym].index = pd.date_range(
            start=f'{df.index[-1].date()} 10:30', periods=5, freq='15min')
    signals = gen.generate_batch_signals(test_data, intra_map, verbose=True)
    print(f"Total signals: {len(signals)}")
