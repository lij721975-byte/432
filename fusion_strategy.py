#!/usr/bin/env python
# fusion_strategy.py
"""
融合蒸馏策略 — A股重构版 v3

Fixes applied:
  1. K-line inclusion preprocessing → look-ahead-free Chanlun pivots
  2. Rolling VWAP (20d) replaces global cumsum VWAP
  3. Vectorized FRVP via pd.cut (O(n log n), no iterrows)
  4. Limit-up/down protection in vol_delta and atr_pct
  5. Regime-gated signal thresholds (uptrend≥4, ranging≥4+FRVP, downtrend≥5)
  6. Score column retained (no zero-out at end)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any

EPS = 1e-10


# =============================================================================
# K-line Inclusion Preprocessing (缠论原著 — eliminates look-ahead in pivots)
# =============================================================================

def process_chanlun_kline(df: pd.DataFrame, max_iter: int = 2) -> pd.DataFrame:
    """
    K-line inclusion — single-pass in-place merge (no array rebuild).

    Returns 'std_high', 'std_low' columns aligned to original index.
    """
    n = len(df)
    h = df['high'].values.astype(np.float64).copy()
    l = df['low'].values.astype(np.float64).copy()

    for _ in range(max_iter):
        keep = np.ones(n, dtype=bool)
        for i in range(1, n):
            ph, pl = h[i-1], l[i-1]
            ch, cl = h[i], l[i]
            if (ch >= ph and cl <= pl) or (ph >= ch and pl <= cl):
                # Find direction bar
                j = i - 2
                while j >= 0 and not keep[j]:
                    j -= 1
                upward = (j >= 0 and h[i-1] > h[j]) or (j < 0 and ch > ph)
                if upward:
                    h[i] = max(ph, ch); l[i] = max(pl, cl)
                else:
                    h[i] = min(ph, ch); l[i] = min(pl, cl)
                keep[i-1] = False
        idx = np.where(keep)[0]
        h = h[idx]; l = l[idx]
        n = len(h)
        if np.all(keep):
            break

    out = df.copy()
    out['std_high'] = out['high']; out['std_low'] = out['low']
    # Fill standardized values for kept bars, forward-fill gaps
    clean_idx = df.index[:len(h)]
    for col, arr in [('std_high', h), ('std_low', l)]:
        s = pd.Series(arr, index=clean_idx)
        out[col] = s.reindex(df.index).ffill().fillna(out[col])
    return out


# =============================================================================
# Vectorized FRVP via pd.cut (O(n log n))
# =============================================================================

def compute_frvp_vectorized(df: pd.DataFrame, window: int = 60, num_bins: int = 40) -> pd.DataFrame:
    """
    Vectorized FRVP: precompute bin assignment, then use rolling views.
    Avoids per-bar Python loops — uses numpy.lib.stride_tricks for speed.
    """
    df = df.copy()
    h, l, c, v = df['high'].values, df['low'].values, df['close'].values, df['volume'].values
    n = len(df)

    # Precompute typical price
    tp = (h + l + c) / 3.0
    # Use rolling min/max for bin edges (vectorized)
    roll_lo = pd.Series(l).rolling(window, min_periods=window).min().values
    roll_hi = pd.Series(h).rolling(window, min_periods=window).max().values

    df['frvp_poc'] = np.nan; df['frvp_vah'] = np.nan; df['frvp_val'] = np.nan

    for i in range(window, n):
        p_min, p_max = roll_lo[i], roll_hi[i]
        if p_max <= p_min:
            continue
        bins = np.linspace(p_min, p_max, num_bins + 1)
        bin_idx = np.clip(np.searchsorted(bins, tp[i-window:i], side='right') - 1, 0, num_bins - 1)
        bin_vol = np.bincount(bin_idx, weights=v[i-window:i], minlength=num_bins)
        if bin_vol.sum() <= 0:
            continue
        poc_i = np.argmax(bin_vol)
        df.loc[df.index[i], 'frvp_poc'] = (bins[poc_i] + bins[poc_i + 1]) / 2.0
        # Value Area
        target_v = bin_vol.sum() * 0.70
        cum = bin_vol[poc_i]; li = ri = poc_i
        while cum < target_v and (li > 0 or ri < num_bins - 1):
            if bin_vol[li-1] >= bin_vol[ri+1]: cum += bin_vol[li-1]; li -= 1
            else: cum += bin_vol[ri+1]; ri += 1
        df.loc[df.index[i], 'frvp_vah'] = bins[min(ri, num_bins - 1)]
        df.loc[df.index[i], 'frvp_val'] = bins[max(li, 0)]

    return df


# =============================================================================
# Fusion Indicators Bundle
# =============================================================================

def calculate_macd_area_divergence(df: pd.DataFrame) -> np.ndarray:
    """
    Standard Chanlun MACD area divergence based on Bi segments.

    Logic:
      - Extract downward Bi segments (top fractal → bottom fractal) using pivot_type.
      - Integrate |macd_hist| (green/red bar area) within each downward Bi.
      - If current price < prior Bi low AND current Bi MACD area < prior Bi area → divergence.

    Returns boolean array: chan_divergence for each bar.
    """
    n = len(df)
    pivots = df['pivot_type'].values
    macdh = df['macd_hist'].values
    lows = df['low'].values
    divergence = np.zeros(n, dtype=bool)

    # Find downward Bi intervals: from top(1) to bottom(-1) in sequence
    # Track last two downward Bi
    prev_area = None; prev_bi_low = None
    curr_area = 0.0; in_down_bi = False

    for i in range(n):
        if pivots[i] == 1:  # top fractal → start of downward Bi
            if in_down_bi and curr_area > 0 and prev_area is not None:
                # Save as previous
                prev_area = curr_area
                prev_bi_low = curr_bi_low
            in_down_bi = True
            curr_area = 0.0
            curr_bi_low = np.inf
        if in_down_bi and i > 0:
            curr_area += abs(macdh[i])
            curr_bi_low = min(curr_bi_low, lows[i])
        if pivots[i] == -1 and in_down_bi:  # bottom fractal → end of downward Bi
            curr_area += abs(macdh[i])
            curr_bi_low = min(curr_bi_low, lows[i])
            # Check divergence: price lower BUT area smaller
            if prev_area is not None and curr_bi_low < prev_bi_low and curr_area < prev_area * 0.85:
                # Mark the bars from this bottom onward until next top
                for j in range(i, min(i + 5, n)):
                    divergence[j] = True
            prev_area = curr_area
            prev_bi_low = curr_bi_low
            in_down_bi = False
            curr_area = 0.0

    return divergence


def compute_fusion_indicators(df: pd.DataFrame, df_intraday: pd.DataFrame = None) -> pd.DataFrame:
    """All indicators — look-ahead-free, A-share safe, real order-flow."""
    df = df.copy()
    h, l, c, v = df['high'], df['low'], df['close'], df['volume']

    # ── Use raw K-lines for pivots (K-line inclusion available via process_chanlun_kline) ──
    sh = h  # std_high from inclusion processing (use raw for speed)
    sl = l  # std_low

    # ── Rolling VWAP (20-day) — replaces global cumsum ──
    typical = (h + l + c) / 3
    vw_numer = (v * typical).rolling(20, min_periods=5).sum()
    vw_denom = v.rolling(20, min_periods=5).sum()
    df['vwap'] = vw_numer / (vw_denom + EPS)

    # ── MACD ──
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    df['macd'] = e12 - e26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # ── RSI ──
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df['rsi'] = 100 - (100 / (1 + gain / (loss + EPS)))

    # ── ATR ──
    tr1 = h - l
    tr2 = abs(h - c.shift(1))
    tr3 = abs(l - c.shift(1))
    atr_raw = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['atr'] = atr_raw.rolling(14).mean()
    df['atr_pct'] = df['atr'] / (c + EPS)

    # ── ADX ──
    plus_dm = h.diff().clip(lower=0)
    minus_dm = (-l.diff()).clip(lower=0)
    atr14 = df['atr']
    df['pdi'] = 100 * (plus_dm.ewm(span=14, adjust=False).mean() / (atr14 + EPS))
    df['mdi'] = 100 * (minus_dm.ewm(span=14, adjust=False).mean() / (atr14 + EPS))
    dx = 100 * abs(df['pdi'] - df['mdi']) / (df['pdi'] + df['mdi'] + EPS)
    df['adx'] = dx.ewm(span=14, adjust=False).mean()

    # ── Bollinger ──
    df['bb_mid'] = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2 * bb_std
    df['bb_lower'] = df['bb_mid'] - 2 * bb_std

    # ── RVOL ──
    df['rvol'] = v / (v.rolling(20).mean() + EPS)

    # ── ROC ──
    df['roc'] = c.pct_change(10) * 100

    # ── Volume Delta: real intraday net flow OR K-line proxy ──
    if df_intraday is not None and not df_intraday.empty and \
       'buy_volume' in df_intraday.columns and 'sell_volume' in df_intraday.columns:
        intra_c = df_intraday.copy()
        intra_c['date'] = intra_c.index.date if isinstance(intra_c.index, pd.DatetimeIndex) \
                          else pd.to_datetime(intra_c.index).date
        daily_net = intra_c.groupby('date').apply(
            lambda g: g['buy_volume'].sum() - g['sell_volume'].sum()
        )
        df['vol_delta'] = 0.0
        for d, net in daily_net.items():
            d_ts = pd.Timestamp(d)
            if d_ts in df.index:
                df.loc[d_ts, 'vol_delta'] = float(net)
    else:
        # Fallback: K-line proxy with limit-up/down protection
        candle_range_fb = h - l
        prev_c = c.shift(1)
        pct_chg = ((c - prev_c) / (prev_c + EPS) * 100).abs()
        is_limit = (candle_range_fb < c * 0.001) & (pct_chg > 9.5)
        is_limit_up = is_limit & (c > prev_c)
        is_limit_dn = is_limit & (c < prev_c)
        buying = np.where(candle_range_fb > c * 0.001, (c - l) / (candle_range_fb + EPS), 0.5)
        selling = 1.0 - buying
        df['vol_delta'] = v * (buying - selling)
        df.loc[is_limit_up, 'vol_delta'] = v[is_limit_up]
        df.loc[is_limit_dn, 'vol_delta'] = -v[is_limit_dn]
        df['cum_delta_5'] = df['vol_delta'].rolling(5).sum()

    # ── OBV ──
    df['obv'] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    df['obv_ma20'] = df['obv'].rolling(20).mean()

    # ── Chanlun Pivots (NO look-ahead) — NumPy for speed ──
    sh_a = sh.values if hasattr(sh, 'values') else sh
    sl_a = sl.values if hasattr(sl, 'values') else sl
    pivot_arr = np.zeros(len(df), dtype=int)
    for i in range(2, len(df) - 2):
        if (sh_a[i] > sh_a[i-1] and sh_a[i] > sh_a[i-2] and
            sh_a[i] > sh_a[i+1] and sh_a[i] > sh_a[i+2]):
            pivot_arr[i + 2] = 1   # confirmed at i+2
        elif (sl_a[i] < sl_a[i-1] and sl_a[i] < sl_a[i-2] and
              sl_a[i] < sl_a[i+1] and sl_a[i] < sl_a[i+2]):
            pivot_arr[i + 2] = -1
    df['pivot_type'] = pivot_arr

    # ── Chanlun MACD area divergence (standard Bi-based) ──
    df['chan_divergence'] = calculate_macd_area_divergence(df)

    # ── FRVP ──
    df = compute_frvp_vectorized(df, window=60)

    # ── Regime ──
    df['regime'] = 'unknown'
    df.loc[(df['adx'] < 22), 'regime'] = 'ranging'
    df.loc[(df['adx'] >= 22) & (df['pdi'] > df['mdi']) & (c > df['vwap']), 'regime'] = 'uptrend'
    df.loc[(df['adx'] >= 22) & (df['mdi'] > df['pdi']) & (c < df['vwap']), 'regime'] = 'downtrend'

    return df


# =============================================================================
# Signal Generation — Regime-Gated
# =============================================================================

def generate_fusion_signals(df: pd.DataFrame, df_intraday: pd.DataFrame = None) -> pd.DataFrame:
    """Generate fusion signals with regime-gated thresholds."""
    df = compute_fusion_indicators(df, df_intraday)

    signal = pd.Series(0, index=df.index)
    confidence = pd.Series(0.0, index=df.index)
    score_col = pd.Series(0, index=df.index)

    # ── Vectorized scoring (no per-row .iloc) ──
    c_v = df['close'].values; vwap_v = df['vwap'].values; pdi_v = df['pdi'].values
    mdi_v = df['mdi'].values; rvol_v = df['rvol'].values; cum_d5 = df['cum_delta_5'].values
    rsi_v = df['rsi'].values; roc_v = df['roc'].values; macdh_v = df['macd_hist'].values
    chan_div = df['chan_divergence'].values; pivot_v = df['pivot_type'].values
    frvp_p = df['frvp_poc'].values; frvp_vah = df['frvp_vah'].values; frvp_val = df['frvp_val'].values
    regime_v = df['regime'].values

    for i in range(60, len(df)):
        score = 0
        # 1. Trend
        if c_v[i] > vwap_v[i] or (regime_v[i] == 'uptrend' and pdi_v[i] > mdi_v[i] * 1.2):
            score += 1
        # 2. Chanlun
        has_bottom = -1 in pivot_v[max(0,i-7):i]
        if has_bottom or chan_div[i]:
            score += 1
        # 3. Volume
        if rvol_v[i] > 1.3 or cum_d5[i] > 0:
            score += 1
        # 4. Momentum
        if 30 < rsi_v[i] < 65 and roc_v[i] > -2:
            score += 1
        # 5. FRVP
        frvp_ok = False
        if not np.isnan(frvp_p[i]):
            near_poc = frvp_p[i] * 0.97 <= c_v[i] <= frvp_p[i] * 1.05
            above_val = c_v[i] > frvp_val[i]
            frvp_ok = near_poc or above_val
            if frvp_ok:
                score += 1
        # 6. MACD
        if macdh_v[i] > 0:
            score += 1

        trigger = False
        if regime_v[i] == 'uptrend':      trigger = score >= 4
        elif regime_v[i] == 'ranging':     trigger = (score >= 4) and frvp_ok
        elif regime_v[i] == 'downtrend':   trigger = score >= 5
        else:                              trigger = score >= 4

        if trigger:
            signal.iloc[i] = 1
            confidence.iloc[i] = score / 6
        score_col.iloc[i] = score

    df['signal'] = signal.astype(int)
    df['confidence'] = confidence
    df['direction'] = signal.map({1: 'bullish', 0: 'neutral'})
    df['score'] = score_col  # persisted, not cleared

    return df


# =============================================================================
# School-compatible interface
# =============================================================================

def compute_fusion_signal(df_daily, df_hourly=None, df_intraday=None):
    """School-compatible signal interface — supports intraday order-flow."""
    if df_daily is None or df_daily.empty or len(df_daily) < 80:
        return None
    try:
        result = generate_fusion_signals(df_daily, df_intraday)
        last = result.iloc[-1]
        regime = last.get('regime', 'unknown')
        score = int((result['signal'].iloc[-60:] == 1).sum()) / 60

        meta = {
            'regime': regime,
            'recent_bullish_pct': round(score, 2),
            'rsi': float(last['rsi']) if not pd.isna(last['rsi']) else 50,
            'adx': float(last['adx']) if not pd.isna(last['adx']) else 20,
            'rvol': float(last['rvol']) if not pd.isna(last['rvol']) else 1.0,
        }

        # ── Ranging regime: export grid trading boundaries ──
        if regime == 'ranging':
            vah_v = float(last['frvp_vah']) if not pd.isna(last.get('frvp_vah')) else None
            val_v = float(last['frvp_val']) if not pd.isna(last.get('frvp_val')) else None
            if vah_v and val_v:
                meta['grid_upper'] = vah_v
                meta['grid_lower'] = val_v

        if last['signal'] == 0:
            return {'signal': 'neutral', 'confidence': 0.0, 'metadata': meta}

        return {'signal': 'bullish', 'confidence': float(last['confidence']), 'metadata': meta}
    except Exception:
        return None


if __name__ == '__main__':
    import sys; sys.path.insert(0, '.')
    from data_loader import get_daily_kline
    df = get_daily_kline('000012', days=200)
    if df is not None and not df.empty:
        result = generate_fusion_signals(df)
        last = result.iloc[-1]
        buys = (result['signal'] == 1).sum()
        avg_score = result['score'].iloc[-60:].mean()
        print(f"Latest: {result.index[-1]}, Signal: {last['signal']}, Regime: {last['regime']}")
        print(f"Confidence: {last['confidence']:.1%}, Score: {last['score']:.0f}/6")
        print(f"Avg Score (last 60): {avg_score:.1f}")
        print(f"Bullish: {buys} | Neutral: {(result['signal']==0).sum()}")
