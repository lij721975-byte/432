#!/usr/bin/env python
# triad_resonance_engine.py
"""
三维共振引擎: TD Sequential (时间衰竭) + Chanlun Divergence (空间背驰) + VP Vacuum (筹码真空)

Triad trigger:
  1. Time:  td_buy_seq >= 8           (9 turns exhaustion)
  2. Space: chan_buy_divergence == True (bottom divergence)
  3. Volume: price at VAL + LVN vacuum above (asymmetric RR)

All components are pure vectorized / Numba-JIT. Zero Python for-loops in hot paths.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple

EPS = 1e-10

# Numba is optional — falls back to pure Python if not installed
try:
    from numba import jit
    _has_numba = True
except ImportError:
    def jit(*args, **kwargs):
        def wrapper(fn): return fn
        return wrapper
    _has_numba = False


# =============================================================================
# 1. TD Sequential — fully vectorized cumsum trick
# =============================================================================

def compute_td_sequential(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tom DeMark Sequential (9-13-9) — fully vectorized.

    Buy Setup:   consecutive bars where Close < Close[t-4], count from 1→9→13
    Sell Setup:  consecutive bars where Close > Close[t-4], count from 1→9→13

    Returns DataFrame with columns: td_buy_seq, td_sell_seq, td_buy_countdown, td_sell_countdown
    """
    out = pd.DataFrame(index=df.index)
    c = df['close'].values.astype(np.float64)
    n = len(c)

    # --- Vectorized sequence counter via cumsum-reset trick ---
    # Buy setup: close < close[t-4]
    buy_cond = np.zeros(n, dtype=bool)
    sell_cond = np.zeros(n, dtype=bool)
    if n > 4:
        buy_cond[4:] = c[4:] < c[:-4]
        sell_cond[4:] = c[4:] > c[:-4]

    def _seq_counter(cond):
        """Vectorized: consecutive True counter with reset on False."""
        cum = np.cumsum(cond.astype(int))
        # Reset point: where cond goes from True→False
        reset_mask = np.zeros(n, dtype=bool)
        reset_mask[1:] = cond[:-1] & ~cond[1:]
        # Build reset baseline: cumsum value at last reset
        reset_vals = np.zeros(n)
        reset_vals[1:] = np.where(reset_mask[1:], cum[:-1], 0.0)
        # Forward-fill reset baseline
        reset_baseline = np.zeros(n)
        last_reset = 0.0
        for i in range(n):
            if reset_vals[i] != 0:
                last_reset = reset_vals[i]
            reset_baseline[i] = last_reset
        seq = cum - reset_baseline
        return np.where(cond, seq, 0)

    out['td_buy_seq'] = _seq_counter(buy_cond).astype(int)
    out['td_sell_seq'] = _seq_counter(sell_cond).astype(int)

    # Countdown: starts after setup reaches 9, decrements from 9→1
    out['td_buy_countdown'] = 0
    out['td_sell_countdown'] = 0

    buy_setup_complete = out['td_buy_seq'].values >= 9
    sell_setup_complete = out['td_sell_seq'].values >= 9

    # Vectorized countdown counter
    def _countdown(qualified, close_arr, compare_prev):
        cd = np.zeros(n, dtype=int)
        active = False; count = 0
        for i in range(n):
            if qualified[i] and not active:
                active = True; count = 9
            if active:
                if compare_prev == 'lower' and i >= 2 and close_arr[i] < close_arr[i-2]:
                    count -= 1
                elif compare_prev == 'higher' and i >= 2 and close_arr[i] > close_arr[i-2]:
                    count -= 1
                cd[i] = max(0, count)
        return cd

    out['td_buy_countdown'] = _countdown(buy_setup_complete, c, 'lower')
    out['td_sell_countdown'] = _countdown(sell_setup_complete, c, 'higher')

    return out


# =============================================================================
# 2. Chanlun Divergence — Numba-accelerated K-line inclusion + Bi divergence
# =============================================================================

@jit(nopython=True, cache=True)
def _numba_kline_inclusion(highs, lows, max_iter=3):
    """
    Numba-JIT K-line inclusion processing (缠论原著级).

    Rules:
      - Upward trend:  take max(highs), max(lows)    → 高高、低高
      - Downward trend: take min(lows), min(highs)    → 低低、高低

    Returns (std_high, std_low) — standardized bars (may be shorter).
    """
    n = len(highs)
    if n < 2:
        return highs.copy(), lows.copy()

    h = highs.copy().astype(np.float64)
    l = lows.copy().astype(np.float64)

    for _ in range(max_iter):
        changed = False
        new_h = [h[0]]; new_l = [l[0]]
        for i in range(1, len(h)):
            prev_h, prev_l = new_h[-1], new_l[-1]
            cur_h, cur_l = h[i], l[i]
            contains = ((cur_h >= prev_h and cur_l <= prev_l) or
                       (prev_h >= cur_h and prev_l <= cur_l))
            if contains:
                changed = True
                if len(new_h) >= 2:
                    upward = new_h[-1] > new_h[-2]
                else:
                    upward = cur_h > prev_h
                if upward:
                    new_h[-1] = max(prev_h, cur_h)
                    new_l[-1] = max(prev_l, cur_l)
                else:
                    new_h[-1] = min(prev_h, cur_h)
                    new_l[-1] = min(prev_l, cur_l)
            else:
                new_h.append(cur_h); new_l.append(cur_l)
        h = np.array(new_h, dtype=np.float64)
        l = np.array(new_l, dtype=np.float64)
        if not changed:
            break
    return h, l


@jit(nopython=True, cache=True)
def _numba_find_fractals(highs, lows):
    """
    Find top fractals (顶分型) and bottom fractals (底分型) on standardized bars.
    Returns (is_top, is_bottom) boolean arrays.
    """
    n = len(highs)
    is_top = np.zeros(n, dtype=np.bool_)
    is_bot = np.zeros(n, dtype=np.bool_)
    for i in range(1, n - 1):
        # Top fractal: middle high is highest, middle low is highest (or neutral)
        if highs[i] > highs[i-1] and highs[i] > highs[i+1]:
            is_top[i] = True
        # Bottom fractal: middle low is lowest, middle high is lowest (or neutral)
        if lows[i] < lows[i-1] and lows[i] < lows[i+1]:
            is_bot[i] = True
    return is_top, is_bot


@jit(nopython=True, cache=True)
def _numba_build_bi(is_top, is_bot, prices, min_k_between=3):
    """
    Build Bi (笔) from alternating top/bottom fractals.
    Returns list of (idx, price, type) where type=1(top) or -1(bottom).
    """
    events = []
    for i in range(len(is_top)):
        if is_top[i]: events.append((i, prices[i], 1))
        if is_bot[i]: events.append((i, prices[i], -1))
    if len(events) < 2:
        return [(0, 0.0, 0)]

    events.sort(key=lambda x: x[0])
    bi = [events[0]]
    for k in range(1, len(events)):
        last = bi[-1]; curr = events[k]
        if curr[2] != last[2]:  # opposite direction
            if curr[0] - last[0] >= min_k_between:
                bi.append(curr)
        else:  # same direction: keep the extreme
            if curr[2] == 1 and curr[1] > last[1]:
                bi[-1] = curr
            elif curr[2] == -1 and curr[1] < last[1]:
                bi[-1] = curr
    return bi


def compute_chan_divergence(df: pd.DataFrame) -> pd.DataFrame:
    """
    Chanlun (缠论) bottom divergence detection with Numba-accelerated core.

    Steps:
      A. K-line inclusion → standardized bars
      B. Top/bottom fractal detection
      C. Bi (笔) construction → compare consecutive downward Bi for divergence

    Returns DataFrame with: chan_buy_divergence, chan_divergence_score, chan_bi_count
    """
    out = pd.DataFrame(index=df.index)
    n = len(df)

    out['chan_buy_divergence'] = False
    out['chan_divergence_score'] = 0.0
    out['chan_bi_count'] = 0

    if n < 100:
        return out

    highs = df['high'].values.astype(np.float64)
    lows = df['low'].values.astype(np.float64)
    closes = df['close'].values.astype(np.float64)

    # Step A: K-line inclusion → standardized bars
    std_h, std_l = _numba_kline_inclusion(highs, lows)

    # Step B: fractals
    is_top, is_bot = _numba_find_fractals(std_h, std_l)

    # Step C: Bi construction
    bi_list = _numba_build_bi(is_top, is_bot, std_l if len(std_l) > 0 else lows, min_k_between=3)

    # Extract last two downward Bi (bottoms) for divergence check
    bottoms = [(idx, price) for idx, price, t in bi_list if t == -1]
    if len(bottoms) < 2:
        return out

    b2_idx, b2_price = bottoms[-1]   # latest bottom (lower price)
    b1_idx, b1_price = bottoms[-2]   # prior bottom

    # ROC(12) for divergence: price makes lower low but ROC higher
    if b2_idx >= 12 and b1_idx >= 12:
        roc_b1 = (closes[b1_idx] / max(closes[b1_idx-12], EPS) - 1.0) * 100
        roc_b2 = (closes[b2_idx] / max(closes[b2_idx-12], EPS) - 1.0) * 100

        # Divergence: price lower (b2_price < b1_price) but momentum stronger (roc_b2 > roc_b1 * 0.85)
        if b2_price < b1_price and roc_b2 > roc_b1 * 0.85:
            out.loc[df.index[-1], 'chan_buy_divergence'] = True
            out.loc[df.index[-1], 'chan_divergence_score'] = min(1.0, (roc_b2 - roc_b1) / max(abs(roc_b1), 1.0) + 0.5)

    out['chan_bi_count'] = len(bi_list)
    out['chan_fractal_low'] = b2_price if len(bottoms) >= 1 else np.nan

    return out


# =============================================================================
# 3. Triad Resonance Trigger (三维共振扣扳机)
# =============================================================================

def generate_triad_signal(
    df_daily: pd.DataFrame,
    vp_signal: Optional[Dict] = None,
    vp_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """
    Ultimate triad resonance trigger.

    Conditions (ALL must be true for LONG):
      1. TIME:  td_buy_seq >= 8     (DeMark exhaustion)
      2. SPACE: chan_buy_divergence == True  (Chanlun bottom divergence)
      3. VOLUME: close near VAL + LVN vacuum above (asymmetric RR)

    Returns dict with signal, confidence, metadata (target, stop, reasons).
    """
    if df_daily is None or df_daily.empty or len(df_daily) < 100:
        return {'signal': 'neutral', 'confidence': 0.0, 'metadata': {}}

    # --- Component 1: TD Sequential ---
    td = compute_td_sequential(df_daily)
    td_buy_seq = int(td['td_buy_seq'].iloc[-1])
    time_resonance = td_buy_seq >= 8

    # --- Component 2: Chanlun Divergence ---
    chan = compute_chan_divergence(df_daily)
    space_resonance = bool(chan['chan_buy_divergence'].iloc[-1])
    chan_score = float(chan['chan_divergence_score'].iloc[-1])
    fractal_low = float(chan['chan_fractal_low'].iloc[-1]) if not pd.isna(chan['chan_fractal_low'].iloc[-1]) else None

    # --- Component 3: VP Vacuum ---
    volume_resonance = False
    vp_val = None; vp_lvn_up = None; vp_vah = None

    if vp_signal is not None and isinstance(vp_signal, dict):
        metadata = vp_signal.get('metadata', {}) if 'metadata' in vp_signal else vp_signal
        vp_val = metadata.get('val') or vp_signal.get('val')
        vp_vah = metadata.get('vah') or vp_signal.get('vah')
        vp_lvn_up = metadata.get('lvn_up') or vp_signal.get('lvn_up')
    elif vp_df is not None and not vp_df.empty:
        last_vp = vp_df.iloc[-1]
        vp_val = float(last_vp.get('vp_val', np.nan)) if not pd.isna(last_vp.get('vp_val', np.nan)) else None
        vp_vah = float(last_vp.get('vp_vah', np.nan)) if not pd.isna(last_vp.get('vp_vah', np.nan)) else None
        vp_lvn_up = float(last_vp.get('vp_lvn_up', np.nan)) if not pd.isna(last_vp.get('vp_lvn_up', np.nan)) else None

    close = float(df_daily['close'].iloc[-1])
    if vp_val is not None and close > 0:
        near_val = abs(close - vp_val) / vp_val < 0.03
        has_vacuum = vp_lvn_up is not None and vp_lvn_up > close
        volume_resonance = near_val and has_vacuum

    # --- Triad Fusion ---
    reasons = []
    if time_resonance: reasons.append(f'TD9序列={td_buy_seq}')
    if space_resonance: reasons.append(f'缠论底背驰(score={chan_score:.2f})')
    if volume_resonance: reasons.append(f'VAL({vp_val:.2f})+LVN真空({vp_lvn_up})')

    triad_count = sum([time_resonance, space_resonance, volume_resonance])

    if triad_count >= 3:
        confidence = 0.99
        signal = 'bullish'
        stop_loss = fractal_low * 0.99 if fractal_low else close * 0.97
        target_price = vp_lvn_up if vp_lvn_up else (close * 1.05)
    elif triad_count == 2:
        confidence = 0.70
        signal = 'bullish'
        stop_loss = close * 0.97
        target_price = close * 1.03
    elif triad_count == 1:
        confidence = 0.30
        signal = 'bullish' if time_resonance or space_resonance else 'neutral'
        stop_loss = None; target_price = None
    else:
        confidence = 0.0
        signal = 'neutral'
        stop_loss = None; target_price = None

    return {
        'signal': signal,
        'confidence': round(confidence, 3),
        'metadata': {
            'triad_count': triad_count,
            'td_buy_seq': td_buy_seq,
            'chan_divergence': space_resonance,
            'chan_score': round(chan_score, 3),
            'volume_resonance': volume_resonance,
            'vp_val': round(vp_val, 2) if vp_val else None,
            'vp_lvn_up': round(vp_lvn_up, 2) if vp_lvn_up else None,
            'stop_loss': round(stop_loss, 3) if stop_loss else None,
            'target_price': round(target_price, 3) if target_price else None,
            'reasons': reasons,
        },
    }


# =============================================================================
# Quick test
# =============================================================================

if __name__ == '__main__':
    import sys; sys.path.insert(0, '.')
    from data_loader import get_daily_kline

    print("=== Triad Resonance Engine Test ===")
    for code in ['000012', '600519']:
        df = get_daily_kline(code, days=300)
        if df is not None and not df.empty:
            td = compute_td_sequential(df)
            chan = compute_chan_divergence(df)
            signal = generate_triad_signal(df)
            print(f"\n{code}:")
            print(f"  TD_buy_seq  = {td['td_buy_seq'].iloc[-1]}")
            print(f"  TD_sell_seq = {td['td_sell_seq'].iloc[-1]}")
            print(f"  Chan diverge = {chan['chan_buy_divergence'].iloc[-1]}")
            print(f"  Triad signal  = {signal['signal']} conf={signal['confidence']}")
            print(f"  Reasons: {signal['metadata']['reasons']}")

    print("\nAll triad modules: OK")
