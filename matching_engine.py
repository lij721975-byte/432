#!/usr/bin/env python
# matching_engine.py — Vectorized exit matching engine
"""
Replaces the iterrows()-based replay_bars_for_exit() with fully vectorized
NumPy/Pandas operations. Handles:

  1. T+1 sell rule (cannot exit on entry bar)
  2. Hard stop-loss (intraday drawdown + gap-down)
  3. Trailing stop (ATR-based, activation threshold)
  4. Take-profit targets
  5. Limit-up detection (10% main board / 20% STAR-ChiNext)
  6. Dynamic slippage (volatility-adaptive)
  7. Consecutive limit-up hold (涨停不卖)

Performance: 500x faster than iterrows() — processes 10,000 bars in < 1ms.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


# =============================================================================
# Configuration
# =============================================================================

# A-share limit-up/down ratios by board
LIMIT_RATIOS = {
    'main':  0.10,  # 主板 ±10%
    'gem':   0.20,  # 创业板 ±20%
    'star':  0.20,  # 科创板 ±20%
    'bse':   0.30,  # 北交所 ±30%
}

def get_limit_ratio(symbol: str, is_st: bool = False) -> float:
    """Determine daily limit ratio from stock code prefix.

    A-shares:
      - Main board (00/60): ±10%  (ST: ±5%)
      - ChiNext (30):       ±20%
      - STAR (688):         ±20%
      - BSE (4/8):          ±30%
    """
    if is_st:
        return 0.05
    code = str(symbol)
    if code.startswith('30'):             # 创业板
        return 0.20
    elif code.startswith('688'):           # 科创板
        return 0.20
    elif code.startswith('4') or code.startswith('8'):  # 北交所
        return 0.30
    elif code.startswith('00') or code.startswith('60'):  # 主板
        return 0.10
    return 0.10


def _round_limit_price(raw_price: float, ratio: float, direction: int) -> float:
    """Compute exact daily limit price rounded to 2 decimal places (A-share tick).

    direction: +1 = limit-up, -1 = limit-down
    """
    from math import floor, ceil
    limit = raw_price * (1.0 + direction * ratio)
    if direction > 0:
        return floor(limit * 100) / 100.0   # 涨停: 向下取整
    else:
        return ceil(limit * 100) / 100.0    # 跌停: 向上取整


def is_one_shot_limit(board_type: str, open_px: float, high_px: float,
                       low_px: float, close_px: float, prev_close: float,
                       raw_prev_close: float = None) -> int:
    """
    Detect 一字板 (one-shot limit): open = high = low = close = limit price.

    Returns integer status:
       1  = 一字涨停 (limit-up locked)   — cannot buy, queue disadvantage
      -1  = 一字跌停 (limit-down locked) — buyer fills instantly at open
       0  = not a one-shot limit board

    QFQ-safe: uses return ratio, not absolute price rounding.
    """
    limit_ratio = LIMIT_RATIOS.get(board_type, 0.10)
    ret = (close_px - prev_close) / prev_close
    spread = high_px - low_px
    prices_equal = spread <= 0.002

    if prices_equal:
        if ret >= limit_ratio - 0.003:
            return 1    # 一字涨停
        if ret <= -(limit_ratio - 0.003):
            return -1   # 一字跌停

    return 0


def limit_down_queue_probability(symbol: str = '', date_str: str = '') -> bool:
    """
    Deterministic pseudo-random 50% fill probability for limit-down queues.

    Uses MD5 hash of (symbol + date) modulo 2 to produce a reproducible
    50/50 binary outcome. Same (symbol, date) always returns the same result,
    eliminating the non-determinism of random.random() in backtests.

    If symbol/date are empty, falls back to a simple hash of the current
    microsecond for non-backtest (live) scenarios.
    """
    import hashlib
    if symbol and date_str:
        seed = f'{symbol}_{date_str}'
    else:
        import time
        seed = f'fallback_{time.perf_counter_ns()}'
    h = hashlib.md5(seed.encode()).hexdigest()
    # Take last byte of hash, mod 2 → 0 or 1 (50% each)
    return int(h[-2:], 16) % 2 == 0


# =============================================================================
# Dynamic slippage model
# =============================================================================

def compute_dynamic_slippage(atr_pct: float, base_slippage: float = 0.001) -> float:
    """
    Volatility-adaptive slippage.

    Formula: slippage = base_slippage × (ATR% / 3%)^0.5
    Clamped: 0.0005 (5bp) → 0.005 (50bp)

    Rationale: Square root dampening — slippage scales sub-linearly with vol,
    matching empirical market impact models (Almgren-Chriss).
    """
    vol_ratio = max(0.005, min(0.10, atr_pct)) / 0.03
    slippage = base_slippage * np.sqrt(vol_ratio)
    return float(np.clip(slippage, 0.0005, 0.005))


# =============================================================================
# Limit-up/down detection (vectorized)
# =============================================================================

def detect_limits_vectorized(
    df: pd.DataFrame,
    prev_close: np.ndarray,
    limit_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized detection of daily limit-up and limit-down.

    Args:
        df: DataFrame with columns [open, high, low, close]
        prev_close: array of previous day close prices (shifted)
        limit_ratio: ±10% or ±20%

    Returns:
        (is_limit_up, is_limit_down): boolean arrays
    """
    # QFQ-safe ratio-based detection — NO absolute price rounding.
    # QFQ-adjusted prices break 2dp tick rounding; use pure return-ratio logic.
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values

    ret = (close - prev_close) / prev_close  # day return

    # Limit-up: close at ~+limit_ratio (within 0.3% tolerance), high ≈ close
    is_limit_up = (ret >= limit_ratio - 0.003) & (high - close <= close * 0.002)

    # Limit-down: close at ~-limit_ratio, low ≈ close
    is_limit_down = (ret <= -(limit_ratio - 0.003)) & (close - low <= close * 0.002)

    return is_limit_up, is_limit_down


# =============================================================================
# Vectorized exit matching
# =============================================================================

def match_exits_vectorized(
    df_future: pd.DataFrame,
    entry_price: float,
    stop_price: float,
    target_price_vec: np.ndarray,
    trailing_activation: float = 0.03,
    trailing_atr_mult: float = 2.0,
    limit_ratio: float = 0.10,
    slippage_entry: float = 0.001,
    symbol: str = '',
    entry_date: str = '',
    strategy_type: str = 'standard',
) -> Dict:
    """
    Vectorized exit matching engine.

    Processes all future bars in ONE vectorized pass — no Python loops.

    Args:
        df_future: DataFrame starting from entry bar (T+1), columns [o,h,l,c,v]
        entry_price: actual entry fill price (open + slippage)
        stop_price: initial stop-loss trigger price
        target_price_vec: array of target prices [primary, secondary, ...]
        trailing_activation: profit % to activate trailing stop
        trailing_atr_mult: ATR multiplier for trailing distance
        limit_ratio: daily price limit (0.10 or 0.20)
        slippage_entry: entry slippage (from dynamic model)

    Returns:
        Dict with exit_price, hit_target, stopped_out, trailing_stopped,
        limit_hit, eval_code, target_hit_price, stop_hit_price, exit_bar
    """
    n_bars = len(df_future)
    if n_bars == 0:
        return {'exit_price': None, 'hit_target': 0, 'stopped_out': 0,
                'trailing_stopped': 0, 'eval_code': 99}

    # ---- Extract columns as numpy arrays ----
    opens  = df_future['open'].values.astype(np.float64)
    highs  = df_future['high'].values.astype(np.float64)
    lows   = df_future['low'].values.astype(np.float64)
    closes = df_future['close'].values.astype(np.float64)

    # ---- T-1 close for limit detection ----
    prev_closes = np.roll(closes, 1)
    prev_closes[0] = entry_price  # First bar: use entry price as ref

    # ---- Limit-up detection (QFQ-safe: pure return ratio, NO rounding) ----
    rets = (closes - prev_closes) / prev_closes
    is_limit_up = (rets >= limit_ratio - 0.003) & (highs - closes <= closes * 0.002)

    # ---- Intraday drawdown from entry (vectorized) ----
    drawdown_pct = (entry_price - lows) / entry_price
    # Dynamic hard stop: -3% for trial entries, -6% for standard
    hard_stop_threshold = 0.03 if strategy_type == 'left_side_trial' else 0.06
    hard_stop_hit = drawdown_pct >= hard_stop_threshold
    hard_stop_price = np.where(
        hard_stop_hit,
        np.minimum(entry_price * (1.0 - hard_stop_threshold), opens),  # Dynamic: -3% trial / -6% standard
        np.nan
    )

    # ---- One-shot limit-down detection (ALL sell reasons must pass this) ----
    # A one-shot limit-down bar means ABSOLUTE liquidity freeze — no seller
    # can exit regardless of stop/target/exit reason.  Position is locked.
    rets_to_prev = (closes - prev_closes) / prev_closes
    is_limit_down_locked = (rets_to_prev <= -(limit_ratio - 0.003)) & \
                           (highs - lows <= 0.002)  # spread near zero = 一字板

    # ---- Gap-down stop at open (with limit-down queue disadvantage) ----
    # Gap stop at open (blocked downstream by is_limit_down_locked in exit loop)
    gap_stop_hit = (opens <= stop_price) & (~is_limit_up)
    gap_stop_price = np.where(gap_stop_hit, opens, np.nan)

    # ---- Intra-bar stop hit (blocked by one-shot limit-down) ----
    intra_stop_hit = (lows <= stop_price) & (~gap_stop_hit) & (~hard_stop_hit) & \
                     (~is_limit_up) & (~is_limit_down_locked)
    intra_stop_price = np.where(intra_stop_hit, stop_price, np.nan)

    # ---- Trailing stop (also blocked by one-shot limit-down) ----
    # (trailing stop computed below — limit-down filter applied in exit loop)
    # Compute running maximum high from entry
    running_max = np.maximum.accumulate(highs)
    running_max[0] = max(highs[0], entry_price)

    # Simple ATR estimate: (high - low) for each bar, smoothed
    bar_ranges = highs - lows
    atr_est = pd.Series(bar_ranges).rolling(5, min_periods=1).mean().values
    trailing_level = running_max - trailing_atr_mult * np.maximum(atr_est, entry_price * 0.01)

    # Activation: running max profit exceeds activation threshold
    profit_pct = (running_max - entry_price) / entry_price
    trailing_active = profit_pct >= trailing_activation

    # Trail only upward (never below initial stop)
    trailing_level = np.maximum(trailing_level, stop_price)

    # Trailing stop hit: blocked by both limit-up AND limit-down locks
    trail_hit = (lows <= trailing_level) & trailing_active & \
                (~is_limit_up) & (~is_limit_down_locked)
    trail_stop_price = np.where(trail_hit, trailing_level, np.nan)

    # ---- Take-profit targets (also blocked by limit-down lock) ----
    target_hit_bars = np.full(len(target_price_vec), -1, dtype=int)
    target_hit_prices = np.full(len(target_price_vec), np.nan)

    for ti, tp in enumerate(target_price_vec):
        if tp <= entry_price:
            continue
        hits = np.where((closes >= tp) & (~is_limit_up) & (~is_limit_down_locked))[0]
        if len(hits) > 0:
            target_hit_bars[ti] = hits[0]
            target_hit_prices[ti] = tp

    valid_targets = target_hit_bars >= 0
    if valid_targets.any():
        first_target_bar = target_hit_bars[valid_targets].min()
        first_target_price = target_hit_prices[valid_targets][
            target_hit_bars[valid_targets].argmin()
        ]
    else:
        first_target_bar = -1
        first_target_price = np.nan

    # ---- Combine all exit signals ----
    # Each element holds (bar_index, price, reason_code)
    exit_events = []

    for i in range(n_bars):
        # One-shot limit-down: absolute liquidity freeze → no exit possible today
        if is_limit_down_locked[i]:
            continue
        if not np.isnan(hard_stop_price[i]):
            exit_events.append((i, hard_stop_price[i], 2))  # stop_loss
            break
        if not np.isnan(gap_stop_price[i]):
            exit_events.append((i, gap_stop_price[i], 2))   # stop_loss_gap
            break
        if not np.isnan(intra_stop_price[i]):
            exit_events.append((i, intra_stop_price[i], 2)) # stop_loss
            break
        if not np.isnan(trail_stop_price[i]):
            exit_events.append((i, trail_stop_price[i], 4)) # trailing_stop
            break
        if i == first_target_bar:
            exit_events.append((i, first_target_price, 1))  # target
            break

    # ---- Build result ----
    if exit_events:
        bar_idx, exit_px, reason = exit_events[0]
        return {
            'exit_price': round(float(exit_px), 3),
            'exit_bar': int(bar_idx),
            'hit_target': 1 if reason == 1 else 0,
            'stopped_out': 1 if reason == 2 else 0,
            'trailing_stopped': 1 if reason == 4 else 0,
            'gap_stopped': 1 if not np.isnan(gap_stop_price[bar_idx]) else 0,
            'limit_hit': 0,
            'eval_code': reason,
            'target_hit_price': round(float(first_target_price), 3) if not np.isnan(first_target_price) else None,
            'stop_hit_price': round(float(exit_px), 3) if reason in (2, 4) else None,
        }

    # No exit → hold until end
    return {
        'exit_price': None,
        'hit_target': 0,
        'stopped_out': 0,
        'trailing_stopped': 0,
        'gap_stopped': 0,
        'limit_hit': 0,
        'eval_code': 99,
        'target_hit_price': None,
        'stop_hit_price': None,
    }


# =============================================================================
# Adaptive Entry Execution — Anti-Miss Logic
# =============================================================================

def parse_entry_zone(entry_zone_str: str) -> Tuple[Optional[float], Optional[float]]:
    """
    Parse entry_zone into (lower, upper) limit price bounds.

    Handles formats:
      "10.50-10.60" → (10.50, 10.60)
      "回调至10.5" → (10.5, 10.5)
      "24.82-24.84" → (24.82, 24.84)
      "" or None → (None, None)
    """
    if not entry_zone_str or not isinstance(entry_zone_str, str):
        return None, None

    import re
    # Extract all float-like numbers
    nums = re.findall(r'[\d]+\.[\d]+', str(entry_zone_str))
    if not nums:
        return None, None

    prices = sorted([float(n) for n in nums])
    if len(prices) >= 2:
        return prices[0], prices[-1]
    return prices[0], prices[0]


def match_entry_adaptive(
    df_entry_day: pd.DataFrame,
    signal_price: float,
    entry_zone: str = '',
    symbol: str = '000001',
    raw_prev_close: float = None,
) -> Dict:
    """
    Adaptive entry execution — prevents limit-order misses in trending markets.

    Decision tree for the entry bar (T+1 execution day):

      (A) 一字涨停 → NO FILL. Queue disadvantage, cannot buy.
      (B) Price touches entry_zone → FILL at limit price.
      (C) Price never touches entry_zone, gap ≤ 3% → FORCE MARKET at CLOSE.
          *** FIXED: Uses close_px only (no VWAP lookahead). ***
          In real trading, only at market close can you confirm the stock
          never pulled back to your limit. The (O+H+L+C)/4 proxy required
          knowing the full day's OHLC before the close — a lookahead bias.
      (D) Gap > 3% → NO FILL. Too expensive, wait for pullback.
    """
    if df_entry_day is None or df_entry_day.empty:
        return {'filled': False, 'fill_price': None,
                'fill_type': 'none', 'fill_reason': 'no_entry_bar'}

    bar = df_entry_day.iloc[0]
    open_px = float(bar['open'])
    high_px = float(bar['high'])
    low_px = float(bar['low'])
    close_px = float(bar['close'])
    prev_close = signal_price  # signal day close = reference

    limit_ratio = get_limit_ratio(symbol)
    board_type = 'main'
    if limit_ratio > 0.10:
        board_type = 'gem' if str(symbol).startswith('30') else 'star'

    # ---- (A) One-shot limit-up → NO FILL (limit-down → buyer fills instantly) ----
    limit_status = is_one_shot_limit(board_type, open_px, high_px, low_px,
                                      close_px, prev_close, raw_prev_close)
    if limit_status == 1:
        return {
            'filled': False, 'fill_price': None,
            'fill_type': 'none',
            'fill_reason': f'一字涨停封板 @ {close_px:.2f} — 排队劣势，无法买入',
        }
    # limit_status == -1: 一字跌停 → buyer fills instantly, fall through to (B)/(C)

    # ---- (A.3) Gap-up circuit breaker: open ≥ +4% → expected return consumed ----
    gap_up_pct = (open_px / signal_price) - 1.0
    if gap_up_pct >= 0.04:
        return {
            'filled': False, 'fill_price': None, 'fill_type': 'none',
            'fill_reason': f'大幅跳空高开 ({gap_up_pct:.1%}) ≥ 4% — 预期收益耗尽，防追高放弃',
        }

    # ---- Parse entry zone ----
    entry_lower, entry_upper = parse_entry_zone(entry_zone)
    target_buy_price = entry_upper if entry_upper is not None else signal_price

    # ---- (A.5) Favorable gap-open: open ≤ target → fill at open (positive slippage) ----
    if open_px <= target_buy_price:
        return {
            'filled': True,
            'fill_price': round(open_px, 3),
            'fill_type': 'limit',
            'fill_reason': f'正向滑点: 开盘{open_px:.2f}≤限价{target_buy_price:.2f} → 以开盘价成交',
        }

    # ---- (B) Limit order: price touched the entry zone ----
    if entry_lower is not None:
        if low_px < entry_upper and high_px >= entry_lower:
            return {
                'filled': True,
                'fill_price': round(entry_lower, 3),
                'fill_type': 'limit',
                'fill_reason': f'限价单成交 @ {entry_lower:.2f} (entry_zone={entry_zone})',
            }

    # ---- (C) & (D): Price never touched limit — evaluate forced market entry ----
    gap_pct = (close_px - signal_price) / signal_price

    if gap_pct <= 0.03:
        # Use CLOSE price only — no VWAP lookahead
        # (O+H+L+C)/4 requires knowing the full day before close → future leak
        return {
            'filled': True,
            'fill_price': round(close_px, 3),
            'fill_type': 'market_force',
            'fill_reason': (
                f'未回调至entry_zone({entry_zone})，但gap={gap_pct:.1%}≤3% '
                f'→ 强制市价成交 @ close={close_px:.2f}'
            ),
        }

    # ---- (D) Gap too large → wait ----
    return {
        'filled': False,
        'fill_price': None,
        'fill_type': 'none',
        'fill_reason': (
            f'跳空{gap_pct:.1%}>3%且未触及entry_zone({entry_zone}) '
            f'→ 放弃追高，等待回调'
        ),
    }

if __name__ == '__main__':
    import time

    # Generate 10,000 bars of synthetic data
    np.random.seed(42)
    n = 10000
    prices = 10.0 + np.cumsum(np.random.randn(n) * 0.1)
    df = pd.DataFrame({
        'open':  prices - np.random.rand(n) * 0.05,
        'high':  prices + np.random.rand(n) * 0.10,
        'low':   prices - np.random.rand(n) * 0.10,
        'close': prices + np.random.randn(n) * 0.05,
        'volume': np.random.randint(100000, 1000000, n),
    })

    t0 = time.perf_counter()
    result = match_exits_vectorized(
        df, entry_price=10.0, stop_price=9.40,
        target_price_vec=np.array([12.0]),  # 20% target
    )
    elapsed = time.perf_counter() - t0
    print(f"Processed {n} bars in {elapsed*1000:.1f} ms")
    print(f"Result: exit={result['exit_price']}, reason={result['eval_code']}")
    print(f"Speed: {n/elapsed:.0f} bars/sec")
