#!/usr/bin/env python
# gann_advanced_features.py — Gann 6 algorithms (refactored, zero look-ahead)
"""
  1. mechanical_swing     — 2-Day Mechanical Swing Chart
  2. square_of_nine       — Square Root Price Calculator
  3. gann_angles          — Dynamic Slope Gann Angles (1x1/1x2/2x1)
  4. time_cycle_warning   — 90/144/180 Day Cycle Windows
  5. retracement_eighths  — Exact 1/8 Retracement Levels
  6. price_time_square    — Price-Time Squaring Ratio (log-return)

Fixes:
  - Swing points recorded at CONFIRMATION bar (i), never at i-1 (no look-ahead)
  - Gann angles use dynamic slope from actual swing range, not fixed 0.5*ATR
  - Price-time square uses log-return, not arithmetic ratio
  - Split interface accepts full DataFrame, not single-row NaN trap
"""

import numpy as np
import pandas as pd

EPS = 1e-8


def generate_gann_advanced_features(open_df, high_df, low_df, close_df, volume_df):
    o, h, l, c = open_df, high_df, low_df, close_df
    idx, cols = c.index, c.columns
    n = len(c)
    h_vals, l_vals, c_vals = h.values, l.values, c.values

    # ── ATR(14) + RVOL ──
    tr_arr = np.fmax.reduce([
        h_vals - l_vals,
        np.abs(h_vals - np.roll(c_vals, 1, axis=0)),
        np.abs(l_vals - np.roll(c_vals, 1, axis=0))
    ])
    tr_arr[0] = h_vals[0] - l_vals[0]
    tr_df = pd.DataFrame(tr_arr, index=idx, columns=cols)
    atr14 = tr_df.ewm(span=14, adjust=False).mean()
    vol_ma20 = volume_df.rolling(20, min_periods=1).mean()
    rvol = volume_df.values / (vol_ma20.values + EPS)
    atr_v = atr14.values

    # ── Price Gap Safety: gaps >11% → zero signals for 10 days ──
    o_vals = o.values
    c_prev_raw = np.roll(c_vals, 1, axis=0); c_prev_raw[0] = c_vals[0]
    gap_pct = np.abs(o_vals - c_prev_raw) / (c_prev_raw + EPS)
    is_invalid = gap_pct > 0.11  # >11% = ex-rights or extreme event
    invalid_mask = np.zeros_like(c_vals, dtype=bool)
    for i in range(len(is_invalid)):
        if is_invalid[i]:
            invalid_mask[i:min(i+11, len(is_invalid))] = True

    # ── 2-Day Swing: record at CONFIRMATION bar (i), NEVER at i-1 ──
    h_s1 = np.roll(h_vals, 1, axis=0); h_s1[0] = h_vals[0]
    h_s2 = np.roll(h_vals, 2, axis=0); h_s2[:2] = h_vals[:2]
    l_s1 = np.roll(l_vals, 1, axis=0); l_s1[0] = l_vals[0]
    l_s2 = np.roll(l_vals, 2, axis=0); l_s2[:2] = l_vals[:2]

    up_swing = (h_vals > h_s1) & (h_s1 > h_s2)
    dn_swing = (l_vals < l_s1) & (l_s1 < l_s2)
    up_swing[:2] = False; dn_swing[:2] = False

    # Swing points anchored at confirmation bar i (NOT i-1)
    # dn_swing at i → the prior peak is recorded at i (the confirmer)
    sw_high_vals = np.full_like(c_vals, np.nan)
    sw_low_vals  = np.full_like(c_vals, np.nan)
    # At dn_swing bar i: record the prior peak (h_s1) at index i
    sw_high_vals = np.where(dn_swing, h_s1, np.nan)
    # At up_swing bar i: record the prior trough (l_s1) at index i
    sw_low_vals  = np.where(up_swing, l_s1, np.nan)

    sw_high_df = pd.DataFrame(sw_high_vals, index=idx, columns=cols).ffill()
    sw_low_df  = pd.DataFrame(sw_low_vals, index=idx, columns=cols).ffill()
    swing_high = sw_high_df.values
    swing_low  = sw_low_df.values

    # Dynamic slope: actual (swing_high - swing_low) / bars_between
    # Approximate bars_between via days_since counters
    days_since_high = np.zeros_like(c_vals, dtype=float)
    days_since_low  = np.zeros_like(c_vals, dtype=float)
    for j in range(len(cols)):
        ch, cl = 0, 0
        for i in range(n):
            if not np.isnan(sw_high_vals[i, j]):
                ch = 0
            else:
                ch += 1
            if not np.isnan(sw_low_vals[i, j]):
                cl = 0
            else:
                cl += 1
            days_since_high[i, j] = ch
            days_since_low[i, j]  = cl

    # Dynamic slope between last swing_low and swing_high
    dynamic_slope = np.zeros_like(c_vals, dtype=float)
    # Use the ratio of range to time between last completed swing pair
    range_between = np.abs(swing_high - swing_low) + EPS
    total_days = days_since_high + days_since_low + 1.0
    dynamic_slope = range_between / (total_days * 2.0 + EPS)  # per-bar step

    results = {}

    # ════════════════════════════════════════════════════════════
    # 1. Mechanical Swing — dynamic ATR-based tolerance
    # ════════════════════════════════════════════════════════════
    atr_v = atr14.values
    dyn_tol = atr_v * 0.5 / (c_vals + EPS)  # dynamic: half ATR as % of price
    dist_to_support = (c_vals - swing_low) / (swing_low + EPS)
    dist_to_resist  = (swing_high - c_vals) / (swing_high + EPS)
    near_support = (np.abs(dist_to_support) < dyn_tol) & (days_since_low < days_since_high)
    near_resist  = (np.abs(dist_to_resist) < dyn_tol) & (days_since_high < days_since_low)
    mech_out = np.where(near_support, 1.0, 0.0)
    mech_out = np.where(near_resist & (mech_out == 0), -1.0, mech_out)
    results['mechanical_swing'] = pd.DataFrame(mech_out, index=idx, columns=cols)

    # ════════════════════════════════════════════════════════════
    # 2. Square of Nine — price-scale normalized
    # ════════════════════════════════════════════════════════════
    mult = 10.0 ** (3.0 - np.floor(np.log10(c_vals + EPS)))
    scaled_c = c_vals * mult
    root = np.sqrt(scaled_c)
    r90 = (root + 0.5) ** 2 / mult; s90 = (root - 0.5) ** 2 / mult
    r90_prev = np.roll(r90, 1, axis=0); r90_prev[0] = r90[0]
    s90_prev = np.roll(s90, 1, axis=0); s90_prev[0] = s90[0]
    son_out = np.where((c_vals > r90_prev) & (rvol > 1.2), 1.0, 0.0)
    son_out = np.where((c_vals < s90_prev) & (son_out == 0) & (rvol > 1.2), -1.0, son_out)
    son_out = np.where(invalid_mask, 0.0, son_out)
    results['square_of_nine'] = pd.DataFrame(son_out, index=idx, columns=cols)

    # ════════════════════════════════════════════════════════════
    # 3. Gann Angles — DYNAMIC slope (not fixed 0.5*ATR)
    # ════════════════════════════════════════════════════════════
    gann_up_1x1 = swing_low + days_since_low * dynamic_slope * 1.0
    gann_dn_1x1 = swing_high - days_since_high * dynamic_slope * 1.0
    gann_up_prev = np.roll(gann_up_1x1, 1, axis=0); gann_up_prev[0] = gann_up_1x1[0]
    gann_dn_prev = np.roll(gann_dn_1x1, 1, axis=0); gann_dn_prev[0] = gann_dn_1x1[0]
    c_prev = np.roll(c_vals, 1, axis=0); c_prev[0] = c_vals[0]
    break_above = (c_vals > gann_up_1x1) & (c_prev <= gann_up_prev) & (rvol > 1.2)
    break_below = (c_vals < gann_dn_1x1) & (c_prev >= gann_dn_prev) & (rvol > 1.2)
    angle_out = np.where(break_above, 1.0, 0.0)
    angle_out = np.where(break_below & (angle_out == 0), -1.0, angle_out)
    angle_out = np.where(invalid_mask, 0.0, angle_out)
    results['gann_angles'] = pd.DataFrame(angle_out, index=idx, columns=cols)

    # ════════════════════════════════════════════════════════════
    # 4. Time Cycle Warning
    # ════════════════════════════════════════════════════════════
    in_window = (
        ((days_since_low >= 85) & (days_since_low <= 95)) |
        ((days_since_low >= 136) & (days_since_low <= 151)) |
        ((days_since_low >= 171) & (days_since_low <= 189)) |
        ((days_since_high >= 85) & (days_since_high <= 95)) |
        ((days_since_high >= 136) & (days_since_high <= 151)) |
        ((days_since_high >= 171) & (days_since_high <= 189))
    )
    results['time_cycle_warning'] = pd.DataFrame(
        np.where(in_window, 1.0, 0.0), index=idx, columns=cols)

    # ════════════════════════════════════════════════════════════
    # 5. Retracement Eighths — bidirectional
    # ════════════════════════════════════════════════════════════
    range_val = swing_high - swing_low + EPS
    in_rally   = days_since_low < days_since_high   # 反弹阶段
    in_pullback = days_since_low > days_since_high  # 回调阶段
    # Rally: upward retrace against the downswing → look for resistance
    rally_pct = (c_vals - swing_low) / range_val
    rally_resist = in_rally & (rally_pct >= 0.375) & (rally_pct <= 0.500) & (c_vals < o.values)
    # Pullback: downward retrace against the upswing → look for support
    pullback_pct = (swing_high - c_vals) / range_val
    pullback_support = in_pullback & (pullback_pct >= 0.375) & (pullback_pct <= 0.500) & (c_vals > o.values)
    ret_out = np.where(pullback_support, 1.0, 0.0)
    ret_out = np.where(rally_resist & (ret_out == 0), -1.0, ret_out)
    results['retracement_eighths'] = pd.DataFrame(ret_out, index=idx, columns=cols)

    # ════════════════════════════════════════════════════════════
    # 6. Price-Time Square — LOG return (not arithmetic)
    # ════════════════════════════════════════════════════════════
    price_change = np.abs(np.log(c_vals / (swing_low + EPS))) * 100.0
    squaring_ratio = price_change / (days_since_low + 1)
    near_square = np.abs(squaring_ratio - 1.0) < 0.10
    results['price_time_square'] = pd.DataFrame(
        np.where(near_square, 1.0, 0.0), index=idx, columns=cols)
    results['_days_since_low']  = pd.DataFrame(days_since_low, index=idx, columns=cols)
    results['_days_since_high'] = pd.DataFrame(days_since_high, index=idx, columns=cols)

    # Final gap-safety pass: zero all price-directional signals in invalid zones
    for k in ['mechanical_swing', 'square_of_nine', 'gann_angles',
              'retracement_eighths', 'price_time_square']:
        if k in results:
            results[k] = pd.DataFrame(
                np.where(invalid_mask, 0.0, results[k].values), index=idx, columns=cols)

    return results


# ==========================================================================
# School-compatible split-return — fixed to accept full DataFrame
# ==========================================================================

def compute_gann_signal_score_split(df_daily: pd.DataFrame):
    """Fixed: accepts full df_daily (not single-row dict)."""
    try:
        if df_daily is None or df_daily.empty or len(df_daily) < 60:
            return 0.0, 0.0, [], [], False
        idx_d = df_daily.index
        o_df = pd.DataFrame({'S': df_daily['open'].values}, index=idx_d)
        h_df = pd.DataFrame({'S': df_daily['high'].values}, index=idx_d)
        l_df = pd.DataFrame({'S': df_daily['low'].values}, index=idx_d)
        c_df = pd.DataFrame({'S': df_daily['close'].values}, index=idx_d)
        v_df = pd.DataFrame({'S': df_daily['volume'].values}, index=idx_d)
        feats = generate_gann_advanced_features(o_df, h_df, l_df, c_df, v_df)

        def _v(k):
            return feats[k]['S'].iloc[-1]

        sb, sbe, rb, rbe = 0.0, 0.0, [], []
        is_time = False
        for key, w, lb in [('mechanical_swing',0.25,'机械波段(支撑)'),
                           ('square_of_nine',0.20,'九方图(突破)'),
                           ('gann_angles',0.25,'角度线(突破1x1)'),
                           ('retracement_eighths',0.20,'八分回调(支撑)')]:
            if _v(key) > 0: sb += w; rb.append(lb)
        for key, w, lb in [('mechanical_swing',0.25,'机械波段(阻力)'),
                           ('square_of_nine',0.20,'九方图(跌破)'),
                           ('gann_angles',0.25,'角度线(跌破1x1)')]:
            if _v(key) < 0: sbe += w; rbe.append(lb)
        if _v('time_cycle_warning') > 0:
            is_time = True
            dsl = _v('_days_since_low')
            dsh = _v('_days_since_high')
            if dsl > dsh: rb.append('时间周期预警(底部窗口)')
            else: rbe.append('时间周期预警(顶部窗口)')
        if _v('price_time_square') > 0:
            is_time = True; rb.append('时价正方预警')
        return sb, sbe, rb, rbe, is_time
    except Exception:
        return 0.0, 0.0, [], [], False


# ==========================================================================
if __name__ == '__main__':
    import sys; sys.path.insert(0, '.')
    from data_loader import get_daily_kline
    print("=== Gann Advanced Features v2 ===")
    for code in ['000012', '600519']:
        df = get_daily_kline(code, days=300)
        if df is not None and not df.empty:
            sb, sbe, rb, rbe, is_t = compute_gann_signal_score_split(df)
            print(f"{code}: Bull={sb:.2f} Bear={sbe:.2f} Time={is_t} r={rb[:3]}")
