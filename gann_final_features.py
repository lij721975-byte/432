#!/usr/bin/env python
# gann_final_features.py — Gann final 3 features (refactored, zero look-ahead)
"""
  1. 3d_swing          — 3-Day Mechanical Swing Chart
  2. gann_fan           — Full Gann Fan Lines (dynamic slope)
  3. seasonal_windows   — Seasonal + Anniversary Date Windows

Fixes:
  - Split interface accepts full DataFrame (not single-row NaN trap)
  - Swing points recorded at confirmation bar, never at past bars
"""

import numpy as np
import pandas as pd

EPS = 1e-8


def compute_gann_final_features(open_df, high_df, low_df, close_df, volume_df):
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

    # ── Price Gap Safety ──
    o_vals = o.values
    c_prev_raw = np.roll(c_vals, 1, axis=0); c_prev_raw[0] = c_vals[0]
    gap_pct = np.abs(o_vals - c_prev_raw) / (c_prev_raw + EPS)
    is_invalid = gap_pct > 0.11
    invalid_mask = np.zeros_like(c_vals, dtype=bool)
    for i in range(len(is_invalid)):
        if is_invalid[i]:
            invalid_mask[i:min(i+11, len(is_invalid))] = True

    # ── Macro Anchor: 60-day absolute low for fan base ──
    macro_low_60 = l.rolling(60, min_periods=10).min().values
    macro_high_60 = h.rolling(60, min_periods=10).max().values
    # Days since macro low/high changed
    days_since_macro_low = np.zeros_like(c_vals, dtype=float)
    days_since_macro_high = np.zeros_like(c_vals, dtype=float)
    for j in range(len(cols)):
        cl, ch = 0, 0
        for i in range(n):
            if i > 0 and macro_low_60[i,j] != macro_low_60[i-1,j]: cl = 0
            else: cl += 1
            if i > 0 and macro_high_60[i,j] != macro_high_60[i-1,j]: ch = 0
            else: ch += 1
            days_since_macro_low[i,j] = cl; days_since_macro_high[i,j] = ch

    # ── 2-day swings (anchored at confirmation bar) ──
    h_s1 = np.roll(h_vals, 1, axis=0); h_s1[0] = h_vals[0]
    h_s2 = np.roll(h_vals, 2, axis=0); h_s2[:2] = h_vals[:2]
    l_s1 = np.roll(l_vals, 1, axis=0); l_s1[0] = l_vals[0]
    l_s2 = np.roll(l_vals, 2, axis=0); l_s2[:2] = l_vals[:2]

    up_2d = (h_vals > h_s1) & (h_s1 > h_s2)
    dn_2d = (l_vals < l_s1) & (l_s1 < l_s2)
    up_2d[:2] = False; dn_2d[:2] = False

    # Record swing point at CONFIRMATION bar i (NOT i-1)
    sw_high_2d = np.where(dn_2d, h_s1, np.nan)
    sw_low_2d  = np.where(up_2d, l_s1, np.nan)
    sw_high_2d_df = pd.DataFrame(sw_high_2d, index=idx, columns=cols).ffill()
    sw_low_2d_df  = pd.DataFrame(sw_low_2d,  index=idx, columns=cols).ffill()
    sw_high_2d = sw_high_2d_df.values; sw_low_2d = sw_low_2d_df.values

    # Dynamic slope from actual swing range
    range_2d = np.abs(sw_high_2d - sw_low_2d) + EPS
    # Approximate bars between (use a rolling proxy)
    days_since_high_2d = np.zeros_like(c_vals, dtype=float)
    days_since_low_2d  = np.zeros_like(c_vals, dtype=float)
    for j in range(len(cols)):
        ch, cl = 0, 0
        for i in range(n):
            if not np.isnan(sw_high_2d[i,j]): ch = 0
            else: ch += 1
            if not np.isnan(sw_low_2d[i,j]): cl = 0
            else: cl += 1
            days_since_high_2d[i,j] = ch; days_since_low_2d[i,j] = cl
    total_days_2d = days_since_high_2d + days_since_low_2d + 1.0
    dynamic_slope_2d = range_2d / (total_days_2d * 2.0 + EPS)

    results = {}

    # ════════════════════════════════════════════════════════════
    # 1. 3-Day Swing
    # ════════════════════════════════════════════════════════════
    h_s3 = np.roll(h_vals, 3, axis=0); h_s3[:3] = h_vals[:3]
    l_s3 = np.roll(l_vals, 3, axis=0); l_s3[:3] = l_vals[:3]
    up_3d = (h_vals > h_s1) & (h_s1 > h_s2) & (h_s2 > h_s3)
    dn_3d = (l_vals < l_s1) & (l_s1 < l_s2) & (l_s2 < l_s3)
    up_3d[:3] = False; dn_3d[:3] = False

    # Record at confirmation bar i
    sw_high_3d = np.where(dn_3d, np.maximum(h_s1, h_s2), np.nan)
    sw_low_3d  = np.where(up_3d, np.minimum(l_s1, l_s2), np.nan)
    sw_high_3d_df = pd.DataFrame(sw_high_3d, index=idx, columns=cols).ffill()
    sw_low_3d_df  = pd.DataFrame(sw_low_3d,  index=idx, columns=cols).ffill()
    sw_high_3d = sw_high_3d_df.values; sw_low_3d = sw_low_3d_df.values

    # Direction tracking
    last_sw_high_idx = np.zeros_like(c_vals, dtype=float)
    last_sw_low_idx  = np.zeros_like(c_vals, dtype=float)
    for j in range(len(cols)):
        lh, ll = 0, 0
        for i in range(n):
            if not np.isnan(sw_high_3d[i,j]): lh = i
            if not np.isnan(sw_low_3d[i,j]):  ll = i
            last_sw_high_idx[i,j] = lh; last_sw_low_idx[i,j] = ll
    uptrend_3d = last_sw_low_idx > last_sw_high_idx
    downtrend_3d = last_sw_high_idx > last_sw_low_idx

    near_support_3d = np.abs(c_vals - sw_low_3d) / (sw_low_3d + EPS) < 0.03
    near_resist_3d  = np.abs(sw_high_3d - c_vals) / (sw_high_3d + EPS) < 0.03
    swing3_out = np.where(near_support_3d & uptrend_3d, 1.0, 0.0)
    swing3_out = np.where(near_resist_3d & downtrend_3d & (swing3_out == 0), -1.0, swing3_out)
    results['3d_swing'] = pd.DataFrame(swing3_out, index=idx, columns=cols)

    # ════════════════════════════════════════════════════════════
    # 2. Gann Fan Lines — MACRO anchored (60-day low)
    # ════════════════════════════════════════════════════════════
    atr_v = atr14.values
    range_macro = np.abs(macro_high_60 - macro_low_60) + EPS
    total_days_macro = days_since_macro_low + days_since_macro_high + 1.0
    macro_slope = range_macro / (total_days_macro * 2.0 + EPS)
    gann_1x1_up = macro_low_60 + days_since_macro_low * macro_slope * 1.0
    gann_2x1_up = macro_low_60 + days_since_macro_low * macro_slope * 0.5
    gann_1x1_prev = np.roll(gann_1x1_up, 1, axis=0); gann_1x1_prev[0] = gann_1x1_up[0]
    gann_2x1_prev = np.roll(gann_2x1_up, 1, axis=0); gann_2x1_prev[0] = gann_2x1_up[0]
    c_prev = np.roll(c_vals, 1, axis=0); c_prev[0] = c_vals[0]
    break_1x1 = (c_vals > gann_1x1_up) & (c_prev <= gann_1x1_prev)
    break_2x1 = (c_vals < gann_2x1_up) & (c_prev >= gann_2x1_prev)
    fan_out = np.where(break_1x1, 1.0, 0.0)
    fan_out = np.where(break_2x1 & (fan_out == 0), -1.0, fan_out)
    fan_out = np.where(invalid_mask, 0.0, fan_out)
    results['gann_fan'] = pd.DataFrame(fan_out, index=idx, columns=cols)

    # ════════════════════════════════════════════════════════════
    # 3. Seasonal Windows
    # ════════════════════════════════════════════════════════════
    m_arr = np.array([d.month for d in idx])[:, None]
    d_arr = np.array([d.day   for d in idx])[:, None]
    m_grid = np.tile(m_arr, (1, len(cols)))
    d_grid = np.tile(d_arr, (1, len(cols)))
    spring = (m_grid == 3)  & (d_grid >= 16) & (d_grid <= 26)
    summer = (m_grid == 6)  & (d_grid >= 16) & (d_grid <= 26)
    autumn = (m_grid == 9)  & (d_grid >= 17) & (d_grid <= 27)
    winter = (m_grid == 12) & (d_grid >= 16) & (d_grid <= 26)
    monthly = (d_grid >= 1) & (d_grid <= 2) | (d_grid >= 14) & (d_grid <= 16)
    seasonal = spring | summer | autumn | winter | monthly
    results['seasonal_windows'] = pd.DataFrame(
        np.where(seasonal, 1.0, 0.0), index=idx, columns=cols)

    # Final gap-safety: zero all price-directional signals
    for k in ['3d_swing', 'gann_fan']:
        if k in results:
            results[k] = pd.DataFrame(
                np.where(invalid_mask, 0.0, results[k].values), index=idx, columns=cols)

    return results


# ==========================================================================
# School split-return — fixed: accepts full DataFrame
# ==========================================================================

def compute_gann_final_score_split(df_daily: pd.DataFrame):
    """Fixed: accepts full df_daily, not single-row dict."""
    try:
        if df_daily is None or df_daily.empty or len(df_daily) < 60:
            return 0.0, 0.0, [], [], False, False
        idx_d = df_daily.index
        o_df = pd.DataFrame({'S': df_daily['open'].values}, index=idx_d)
        h_df = pd.DataFrame({'S': df_daily['high'].values}, index=idx_d)
        l_df = pd.DataFrame({'S': df_daily['low'].values}, index=idx_d)
        c_df = pd.DataFrame({'S': df_daily['close'].values}, index=idx_d)
        v_df = pd.DataFrame({'S': df_daily['volume'].values}, index=idx_d)
        feats = compute_gann_final_features(o_df, h_df, l_df, c_df, v_df)

        def _v(k):
            return feats[k]['S'].iloc[-1]

        sb, sbe, rb, rbe = 0.0, 0.0, [], []
        hp, ht = False, False
        s3 = _v('3d_swing')
        if s3 > 0: sb += 0.20; rb.append('3日波段(支撑)'); hp = True
        elif s3 < 0: sbe += 0.20; rbe.append('3日波段(阻力)'); hp = True
        gf = _v('gann_fan')
        if gf > 0: sb += 0.25; rb.append('扇形突破1x1'); hp = True
        elif gf < 0: sbe += 0.25; rbe.append('扇形跌破2x1'); hp = True
        if _v('seasonal_windows') > 0:
            ht = True; rb.append('江恩时间窗口')
        return sb, sbe, rb, rbe, hp, ht
    except Exception:
        return 0.0, 0.0, [], [], False, False
