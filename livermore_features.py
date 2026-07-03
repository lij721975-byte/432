#!/usr/bin/env python
# livermore_features.py — Livermore 学派 A 股本土化重构 v3
"""
Livermore advanced features — rebuilt for A-share microstructure:

  1. 最小阻力线 v3 (Line of Least Resistance — pragmatic bull/bear alignment)
  2. 成交量枯竭    (Volume Drying Up — VCP-style latent probe)
  3. 整数关口 v3   (Round-Number Pivot — static psychological levels)
  4. 金字塔潜伏    (Pyramiding Probe — pre-breakout drying up near resistance)
  5. 危险信号      (Danger Signals — high-confidence shooting star / hammer)
  6. 假突破/震仓   (Failed Breakout / Shakeout)

All inputs: wide-format DataFrames. Zero for-loops.
"""

import numpy as np
import pandas as pd

EPS = 1e-8


def generate_livermore_features(open_df, high_df, low_df, close_df, volume_df):
    """
    Compute 6 Livermore features (A-share adapted v3).

    Returns: dict[str, DataFrame]
    """
    o, h, l, c, v = open_df, high_df, low_df, close_df, volume_df
    idx, cols = c.index, c.columns

    # ================================================================
    # Shared indicators
    # ================================================================
    ma20  = c.rolling(20, min_periods=10).mean()
    ma60  = c.rolling(60, min_periods=30).mean()

    vol_ma5  = v.rolling(5,  min_periods=2).mean()
    vol_ma10 = v.rolling(10, min_periods=5).mean()
    vol_ma20 = v.rolling(20, min_periods=10).mean()

    body   = (c - o).abs()
    chl    = h - l + EPS
    daily_range_pct = chl / c.replace(0, np.nan)

    # Candle components
    candle_top = c.where(c >= o, o)     # max(close, open)
    candle_bot = c.where(c <= o, o)     # min(close, open)
    upper_shadow = h - candle_top
    lower_shadow = candle_bot - l

    is_bull = c > o
    is_bear = c < o

    # Anti-leak rolling highs/lows
    high_20 = h.shift(1).rolling(20, min_periods=10).max()
    low_20  = l.shift(1).rolling(20, min_periods=10).min()

    def _a2d(s):
        """Convert Series/1D-array to 2D (n, 1) column vector."""
        arr = s.values if hasattr(s, 'values') else np.asarray(s)
        return arr.reshape(-1, 1) if arr.ndim == 1 else arr

    results = {}

    # ================================================================
    # 1. 最小阻力线 v3 (Line of Least Resistance)
    # ================================================================
    # BULL: c > ma20 AND ma20 > ma60 (uptrend) AND >= 6 of last 10 days
    #       are bullish candles AND close within 5% of 20-day high
    trend_up = (c > ma20) & (ma20 > ma60)
    bull_days_10 = is_bull.rolling(10, min_periods=10).sum() >= 6
    near_20h = (high_20 - c) / high_20.replace(0, np.nan) < 0.05
    bull_mask = _a2d(trend_up) & _a2d(bull_days_10) & _a2d(near_20h)

    # BEAR: c < ma20 AND ma20 < ma60 (downtrend) AND >= 6 of last 10 bearish
    trend_dn = (c < ma20) & (ma20 < ma60)
    bear_days_10 = is_bear.rolling(10, min_periods=10).sum() >= 6
    bear_mask = _a2d(trend_dn) & _a2d(bear_days_10)

    lr_out = np.zeros(bull_mask.shape, dtype=float)
    lr_out = np.where(bull_mask, 1.0, lr_out)
    lr_out = np.where(bear_mask & ~bull_mask, -1.0, lr_out)
    results['line_of_least_resistance'] = pd.DataFrame(lr_out, index=idx, columns=cols)

    # ================================================================
    # 2. 成交量枯竭 (Volume Drying Up — VCP-style latent probe)
    # ================================================================
    # Condition A: volume < 60% of 20d average OR volume is 10-day low
    vol_extreme_low = v < vol_ma20 * 0.60
    vol_10d_min = (v.rolling(10, min_periods=10).min() == v)
    vol_dry = vol_extreme_low | vol_10d_min

    # Condition B: daily range < 3% (narrow range day)
    narrow_range = daily_range_pct < 0.03

    # Condition C: close above MA20 (constructive posture, not collapsing)
    above_ma20 = c > ma20

    dry_mask = _a2d(vol_dry) & _a2d(narrow_range) & _a2d(above_ma20)
    # Strength: how extreme the dryness (0 = barely qualifies, 1 = extreme)
    dry_strength = np.where(
        dry_mask,
        np.clip((1.0 - v.values / (vol_ma20.values + EPS)) * 0.8, 0.2, 1.0),
        0.0,
    )
    results['volume_drying_up'] = pd.DataFrame(dry_strength, index=idx, columns=cols)

    # ================================================================
    # 3. 整数关口 v3 (Round-Number Pivot — static psychological levels)
    # ================================================================
    c_flat = c.values.flatten()
    v_flat = v.values.flatten()
    vol_ma10_flat = vol_ma10.values.flatten()

    pivots = np.array([5, 10, 15, 20, 30, 50, 100, 200], dtype=float)

    # For each bar, find nearest pivot and distance
    nearest = np.zeros(len(c_flat))
    min_dist = np.zeros(len(c_flat))
    for i in range(len(c_flat)):
        p = c_flat[i]
        dists = np.abs(pivots - p)
        j = np.argmin(dists)
        nearest[i] = pivots[j]
        min_dist[i] = dists[j]

    dist_pct = min_dist / (nearest + EPS)

    # Breakout: within 1.5% of pivot AND volume > 1.5x 10d avg volume
    near_pivot = dist_pct < 0.015
    vol_surge = v_flat > vol_ma10_flat * 1.50

    break_up = near_pivot & vol_surge & (c_flat > nearest)
    break_down = near_pivot & vol_surge & (c_flat < nearest)

    round_out = np.where(break_up, 1.0, 0.0)
    round_out = np.where(break_down & ~break_up, -1.0, round_out)
    results['round_number_pivot'] = pd.DataFrame(round_out.reshape(-1, 1), index=idx, columns=cols)

    # ================================================================
    # 4. 金字塔潜伏 (Pyramiding Probe — pre-breakout latent buy)
    # ================================================================
    # Price within 3% of 20-day high AND volume_drying_up is active
    near_20h_tight = (high_20 - c) / high_20.replace(0, np.nan) < 0.03
    probe_mask = _a2d(near_20h_tight) & _a2d(dry_mask[:, 0] if dry_mask.ndim > 1 else dry_mask)
    # Strength capped 0.3-1.0: higher when closer to high + drier volume
    probe_strength = np.where(
        probe_mask,
        np.clip((1.0 - v.values / (vol_ma20.values + EPS)) * 0.7, 0.3, 1.0),
        0.0,
    )
    results['pyramiding_probe'] = pd.DataFrame(probe_strength, index=idx, columns=cols)

    # ================================================================
    # 5. 危险信号 (Danger Signals — high-confidence only)
    # ================================================================
    # Shooting star: upper shadow > 2x body AND volume > 2x 20d avg AND > 20% above MA60
    upper_ratio = upper_shadow / (body + EPS)
    shooting_star = (upper_ratio > 2.0) & is_bear
    danger_vol = v > vol_ma20 * 2.0
    danger_ext = c > ma60 * 1.20
    danger_mask = _a2d(shooting_star) & _a2d(danger_vol) & _a2d(danger_ext)

    # Hammer: lower shadow > 2x body AND volume > 1.5x 20d avg AND within 10% of MA60
    lower_ratio = lower_shadow / (body + EPS)
    hammer = (lower_ratio > 2.0) & is_bull
    hammer_vol = v > vol_ma20 * 1.50
    hammer_zone = (c > ma60 * 0.90) & (c < ma60 * 1.10)
    hammer_mask = _a2d(hammer) & _a2d(hammer_vol) & _a2d(hammer_zone)

    danger_out = np.zeros(hammer_mask.shape, dtype=float)
    danger_out = np.where(hammer_mask, 1.0, danger_out)
    danger_out = np.where(danger_mask & ~hammer_mask, -1.0, danger_out)
    results['danger_signals'] = pd.DataFrame(danger_out, index=idx, columns=cols)

    # ================================================================
    # 6. 假突破/震仓 (Failed Breakout / Shakeout)
    # ================================================================
    fake_up_a = c.shift(1) > high_20.shift(1)
    fake_up_b = c < l.shift(1)
    fake_up_c = v > vol_ma20 * 1.50

    fake_down_a = c.shift(1) < low_20.shift(1)
    fake_down_b = c > h.shift(1)
    fake_down_c = v > vol_ma20 * 1.50

    fake_out = np.zeros(_a2d(fake_down_a).shape, dtype=float)
    fake_down = _a2d(fake_down_a) & _a2d(fake_down_b) & _a2d(fake_down_c)
    fake_up   = _a2d(fake_up_a) & _a2d(fake_up_b) & _a2d(fake_up_c)
    fake_out = np.where(fake_down, 1.0, fake_out)
    fake_out = np.where(fake_up & (fake_out == 0), -1.0, fake_out)
    results['failed_breakout'] = pd.DataFrame(fake_out, index=idx, columns=cols)

    return results


# ==========================================================================
# School-compatible interface
# ==========================================================================

class LivermoreAdvancedSchool:
    """利弗莫尔高级形态 — A 股本土化综合评分 v3"""

    def compute_signal(self, df):
        if df is None or len(df) < 70:
            return {'direction': 'neutral', 'score': 0.0, 'confidence': 0.0, 'reasons': []}
        idx = df.index

        def _d(col):
            return pd.DataFrame({'S': df[col].values}, index=idx)

        feats = generate_livermore_features(
            _d('open'), _d('high'), _d('low'), _d('close'), _d('volume')
        )

        def _last(key):
            return feats[key]['S'].iloc[-1]

        score_bull = 0.0; reasons_bull = []
        score_bear = 0.0; reasons_bear = []

        # ── Bullish ──
        v = _last('pyramiding_probe')
        if v > 0:
            score_bull += 0.30 * v
            reasons_bull.append(f'金字塔潜伏({v:.2f})')

        v = _last('volume_drying_up')
        if v > 0:
            score_bull += 0.20 * v
            reasons_bull.append(f'成交量枯竭({v:.2f})')

        v = _last('line_of_least_resistance')
        if v > 0:
            score_bull += 0.25
            reasons_bull.append('最小阻力线(升)')

        v = _last('round_number_pivot')
        if v > 0:
            score_bull += 0.10
            reasons_bull.append('整数关口突破')

        v = _last('failed_breakout')
        if v > 0:
            score_bull += 0.25
            reasons_bull.append('假跌破震仓')

        v = _last('danger_signals')
        if v > 0:
            score_bull += 0.20
            reasons_bull.append('支撑锤子线')

        # ── Bearish ──
        v = _last('line_of_least_resistance')
        if v < 0:
            score_bear += 0.30
            reasons_bear.append('最小阻力线(降)')

        v = _last('round_number_pivot')
        if v < 0:
            score_bear += 0.10
            reasons_bear.append('整数关口跌破')

        v = _last('failed_breakout')
        if v < 0:
            score_bear += 0.25
            reasons_bear.append('假突破诱多')

        v = _last('danger_signals')
        if v < 0:
            score_bear += 0.35
            reasons_bear.append('高位天量射击之星')

        # ── Nonlinear squash ──
        score_bull = 1.0 - np.exp(-score_bull * 1.5)
        score_bear = 1.0 - np.exp(-score_bear * 1.5)

        if score_bull > 0.35 and score_bear > 0.35:
            final_score = 0.0; confidence = 0.10; direction = 'neutral'
            reasons_final = ['多空矛盾→观望']
        elif score_bull > score_bear:
            final_score = np.clip(score_bull - score_bear * 0.5, 0.0, 1.0)
            confidence = min(final_score * 1.3, 0.85)
            direction = 'bullish' if final_score > 0.05 else 'neutral'
            reasons_final = reasons_bull[:5]
        elif score_bear > score_bull:
            final_score = -np.clip(score_bear - score_bull * 0.5, 0.0, 1.0)
            confidence = min(abs(final_score) * 1.3, 0.85)
            direction = 'bearish' if final_score < -0.05 else 'neutral'
            reasons_final = reasons_bear[:5]
        else:
            final_score = 0.0; confidence = 0.05; direction = 'neutral'
            reasons_final = ['无信号']

        return {
            'direction': direction,
            'score': round(float(final_score), 3),
            'confidence': round(float(confidence), 3),
            'reasons': reasons_final,
        }


_liv_school = LivermoreAdvancedSchool()


def compute_livermore_advanced_signal(df_daily, df_hourly=None):
    if df_daily is None or len(df_daily) < 70:
        return None
    try:
        r = _liv_school.compute_signal(df_daily)
        return {
            'signal': r['direction'],
            'confidence': r['confidence'],
            'metadata': {'score': r['score'], 'reasons': r['reasons']},
        }
    except Exception:
        return None


def compute_livermore_signal_score_split(indicators: dict):
    """
    Split-return for polarity-grouped scoring in _compute_school_livermore.

    FIXED: Uses indicators['_df'] (full historical daily K-line) instead of
    fabricating a 1-row DataFrame, so all rolling/shift computations produce
    real values instead of NaN.

    Returns (score_bull, score_bear, reasons_bull, reasons_bear).
    """
    try:
        # ── Extract full historical DataFrame from indicators ──
        df = indicators.get('_df')
        if df is not None and not df.empty and len(df) >= 70:
            # Full history: compute features across entire series, take last row
            idx = df.index
            o_df = pd.DataFrame({'S': df['open'].values}, index=idx)
            h_df = pd.DataFrame({'S': df['high'].values}, index=idx)
            l_df = pd.DataFrame({'S': df['low'].values}, index=idx)
            c_df = pd.DataFrame({'S': df['close'].values}, index=idx)
            v_df = pd.DataFrame({'S': df['volume'].values}, index=idx)
            feats = generate_livermore_features(o_df, h_df, l_df, c_df, v_df)

            # Take the LAST row of each feature (today's signal)
            def _v(key):
                return feats[key]['S'].iloc[-1]
        else:
            # Fallback: single-point fallback (no _df available — all zeros)
            cp = indicators.get('current_price', 0) or 0
            o_v = indicators.get('open', cp) or cp
            h_v = indicators.get('high', cp) or cp
            l_v = indicators.get('low', cp) or cp
            v_v = indicators.get('volume', 0) or 0
            idx = pd.DatetimeIndex([pd.Timestamp.now()])
            o_df = pd.DataFrame({'S': [float(o_v)]}, index=idx)
            h_df = pd.DataFrame({'S': [float(h_v)]}, index=idx)
            l_df = pd.DataFrame({'S': [float(l_v)]}, index=idx)
            c_df = pd.DataFrame({'S': [float(cp)]}, index=idx)
            v_df = pd.DataFrame({'S': [float(v_v)]}, index=idx)
            feats = generate_livermore_features(o_df, h_df, l_df, c_df, v_df)

            def _v(key):
                return feats[key]['S'].iloc[-1]

        score_bull = 0.0; reasons_bull = []
        score_bear = 0.0; reasons_bear = []

        # ── Bullish ──
        val = _v('pyramiding_probe')
        if val > 0:
            score_bull += 0.30 * val
            reasons_bull.append('金字塔潜伏')

        val = _v('volume_drying_up')
        if val > 0:
            score_bull += 0.20 * val
            reasons_bull.append('成交量枯竭')

        val = _v('line_of_least_resistance')
        if val > 0:
            score_bull += 0.25
            reasons_bull.append('最小阻力线(升)')

        val = _v('round_number_pivot')
        if val > 0:
            score_bull += 0.10
            reasons_bull.append('整数关口突破')

        val = _v('failed_breakout')
        if val > 0:
            score_bull += 0.25
            reasons_bull.append('假跌破震仓')

        val = _v('danger_signals')
        if val > 0:
            score_bull += 0.20
            reasons_bull.append('支撑锤子线')

        # ── Bearish ──
        val = _v('line_of_least_resistance')
        if val < 0:
            score_bear += 0.30
            reasons_bear.append('最小阻力线(降)')

        val = _v('round_number_pivot')
        if val < 0:
            score_bear += 0.10
            reasons_bear.append('整数关口跌破')

        val = _v('failed_breakout')
        if val < 0:
            score_bear += 0.25
            reasons_bear.append('假突破诱多')

        val = _v('danger_signals')
        if val < 0:
            score_bear += 0.35
            reasons_bear.append('高位天量射击之星')

        return score_bull, score_bear, reasons_bull, reasons_bear
    except Exception:
        return 0.0, 0.0, [], []


# ==========================================================================
if __name__ == '__main__':
    import sys; sys.path.insert(0, '.')
    from data_loader import get_daily_kline

    print("=== Livermore Features v3 (A-Share Adapted) ===")
    for code in ['000012', '600519', '000021', '300750']:
        df = get_daily_kline(code, days=300)
        if df is not None and not df.empty:
            s = _liv_school.compute_signal(df)
            print(f"{code}: {s['direction']:>8} conf={s['confidence']:.3f} "
                  f"score={s['score']:+.3f} reasons={s['reasons'][:4]}")

    # ── Test split interface with _df (full history) ──
    print("\n=== Split interface test (with _df history) ===")
    df_test = get_daily_kline('000012', days=300)
    if df_test is not None and not df_test.empty:
        indicators = {
            'current_price': float(df_test['close'].iloc[-1]),
            '_df': df_test,
        }
        sb, se, rb, re = compute_livermore_signal_score_split(indicators)
        print(f"Bull: {sb:.3f} reasons={rb}")
        print(f"Bear: {se:.3f} reasons={re}")
