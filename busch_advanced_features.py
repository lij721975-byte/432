#!/usr/bin/env python
# busch_advanced_features.py — Busch 2560 战法 + MACD 水上拒跌 (A 股重构 v2)
"""
Busch advanced features — rebuilt around the 2560 doctrine:

  1. 2560 强势启动   (MA25 crosses MA60 + price hugs MA25 + volume breakout)
  2. MACD 水上拒跌    (Zero-Line Rejection — trend continuation, not chasing)
  3. 波动率压缩突破   (Squeeze + Bollinger breakout — must clear BB upper)
  4. 回调买入法       (Pullback to MA25 in uptrend)
  5. 量价背离增强     (Divergence requiring MA5/MA10 reclaim)
  6. 趋势强度过滤     (ADX trend quality)

All inputs: wide-format DataFrames. Zero for-loops.
"""

import numpy as np
import pandas as pd

EPS = 1e-8


def generate_busch_advanced_features(open_df, high_df, low_df, close_df, volume_df):
    o, h, l, c, v = open_df, high_df, low_df, close_df, volume_df
    idx, cols = c.index, c.columns

    # ================================================================
    # Shared indicators
    # ================================================================
    ma5   = c.rolling(5,  min_periods=3).mean()
    ma10  = c.rolling(10, min_periods=5).mean()
    ma20  = c.rolling(20, min_periods=10).mean()
    ma25  = c.rolling(25, min_periods=12).mean()
    ma60  = c.rolling(60, min_periods=30).mean()

    vol_ma5  = v.rolling(5,  min_periods=2).mean()
    vol_ma20 = v.rolling(20, min_periods=10).mean()

    # BB width (Bollinger Bands 20,2)
    bb_std = c.rolling(20, min_periods=10).std()
    bb_upper = ma20 + 2.0 * bb_std
    bb_lower = ma20 - 2.0 * bb_std
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, np.nan)
    bb_width_ma60 = bb_width.rolling(60, min_periods=30).mean()

    # ── DMI / ADX (14) ──
    tr_parts = np.fmax.reduce([
        (h - l).abs().values,
        (h - c.shift(1)).abs().values,
        (l - c.shift(1)).abs().values,
    ])
    up_move = h.values - h.shift(1).values
    down_move = l.shift(1).values - l.values
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

    atr14 = pd.DataFrame(tr_parts, index=idx, columns=cols).ewm(span=14, adjust=False).mean()
    pdi = 100.0 * pd.DataFrame(plus_dm, index=idx, columns=cols).ewm(span=14, adjust=False).mean() / atr14.replace(0, np.nan)
    mdi = 100.0 * pd.DataFrame(minus_dm, index=idx, columns=cols).ewm(span=14, adjust=False).mean() / atr14.replace(0, np.nan)
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx14 = dx.ewm(span=14, adjust=False).mean()

    # ── MACD (12, 26, 9) ──
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    macd_dif = e12 - e26
    macd_dea = macd_dif.ewm(span=9, adjust=False).mean()
    macd_hist = macd_dif - macd_dea

    # Candle
    is_bull = c > o
    body = (c - o).abs()

    results = {}

    def _a2d(s):
        arr = s.values if hasattr(s, 'values') else np.asarray(s)
        return arr.reshape(-1, 1) if arr.ndim == 1 else arr

    # ================================================================
    # 1. 2560 强势启动 (replaces old multi_tf_resonance + pullback)
    # ================================================================
    # Phase A: MA25 crosses ABOVE MA60 (golden cross) OR already above
    ma25_above_60 = ma25 > ma60
    ma25_cross_60 = ma25_above_60 & (ma25.shift(1) <= ma60.shift(1))
    trend_2560_ok = ma25_cross_60 | (ma25_above_60 & (adx14 > 20))

    # Phase B: Price hugs MA25 (deviation < 3%) — the "50" in 2560
    price_near_ma25 = (c / ma25.replace(0, np.nan) - 1.0).abs() < 0.03

    # Phase C: Bullish volume candle breaking out (放量阳线)
    vol_breakout = (v > vol_ma20 * 1.2) & is_bull

    score_2560 = np.zeros(c.values.shape, dtype=float)
    # Full set: golden cross + near MA25 + volume → 0.90
    mask_full = _a2d(trend_2560_ok) & _a2d(price_near_ma25) & _a2d(vol_breakout)
    score_2560 = np.where(mask_full, 0.90, score_2560)
    # Near MA25 + uptrend but volume not yet surging → 0.50
    mask_probe = _a2d(ma25_above_60) & _a2d(price_near_ma25) & (score_2560 == 0)
    score_2560 = np.where(mask_probe, 0.50, score_2560)
    results['signal_2560'] = pd.DataFrame(score_2560, index=idx, columns=cols)

    # ================================================================
    # 2. MACD 水上拒跌 (Zero-Line Rejection — trend continuation)
    # ================================================================
    # MACD both lines already ABOVE zero (bullish control established)
    macd_above_zero = (macd_dif > 0) & (macd_dea > 0)
    # Histogram turning from red to green (contracting → expanding green)
    hist_turning_green = (macd_hist > 0) & (macd_hist.shift(1) <= 0)
    # OR: Golden cross ABOVE zero (DIF crosses DEA from below, both > 0)
    golden_cross_water = macd_above_zero & (macd_dif > macd_dea) & (macd_dif.shift(1) <= macd_dea.shift(1))
    # Volume confirmation
    macd_vol_ok = v > vol_ma20 * 1.15

    macd_reject_mask = _a2d(macd_above_zero) & (_a2d(hist_turning_green) | _a2d(golden_cross_water)) & _a2d(macd_vol_ok)
    macd_reject_score = np.where(macd_reject_mask, 1.0, 0.0)
    results['macd_zero_rejection'] = pd.DataFrame(macd_reject_score, index=idx, columns=cols)

    # ================================================================
    # 3. 波动率压缩突破 (Squeeze + Bollinger breakout — must clear BB)
    # ================================================================
    squeeze_a = bb_width < bb_width_ma60 * 0.20
    squeeze_b = adx14.values < 18
    # MA convergence: MA25 within 3% of MA60
    ma25_60_bind = (ma25 / ma60.replace(0, np.nan) - 1.0).abs() < 0.03
    squeeze_c = ma25_60_bind.values
    squeeze_d = v.values < vol_ma20.values * 0.60

    # BULLISH ONLY: squeeze + close breaks above BB upper (right-side confirmation)
    squeeze_bull = squeeze_a.values & squeeze_b & squeeze_c & squeeze_d & (c.values > bb_upper.values) & (c.values > ma25.values)
    squeeze_strength = np.clip((1.0 - bb_width.values / bb_width_ma60.values) * 1.2, 0, 1)
    sq_out = np.where(squeeze_bull, squeeze_strength, 0.0)
    results['volatility_squeeze_breakout'] = pd.DataFrame(sq_out, index=idx, columns=cols)

    # ================================================================
    # 4. 回调买入法 (Pullback to MA25 — 量价代数严格约束)
    # ================================================================
    # Condition A: uptrend — MA25 > MA60, close > MA60
    pb_a = _a2d(ma25 > ma60) & _a2d(c > ma60)
    # Condition B: price near MA25 — deviation < 3%
    pb_b = _a2d((c / ma25.replace(0, np.nan) - 1.0).abs() < 0.03)
    # Condition C: extreme volume contraction — v < vol_ma20 * 0.70 (NOT vol_ma5 * 0.75)
    pb_c_low_vol = _a2d(v < vol_ma20 * 0.70)
    # Condition D: prior strong up-wave — last 10 days had v > vol_ma20 * 1.5 (放量上攻痕迹)
    prior_surge = _a2d(v > vol_ma20 * 1.5)
    pb_d_prior = pd.DataFrame(prior_surge.astype(float), index=idx, columns=cols).rolling(10, min_periods=10).max().values > 0
    pb_d_prior = pb_d_prior.reshape(-1, 1)
    # Condition E: narrow K-line — (H-L)/C < 4% (振幅极窄 = 洗盘末期)
    daily_range_pct = (h.values - l.values) / c.values
    pb_e_narrow = daily_range_pct < 0.04
    pb_e_narrow = pb_e_narrow.reshape(-1, 1)

    pb_mask = pb_a & pb_b & pb_c_low_vol & pb_d_prior & pb_e_narrow
    # Quality scores: tighter hug + lighter volume = stronger
    ma_hug = np.clip(1.0 - np.abs(c.values / ma25.values - 1.0) / 0.03, 0, 1).reshape(-1, 1)
    vol_quality = np.clip(1.0 - v.values / (vol_ma20.values * 0.70 + EPS), 0, 1).reshape(-1, 1)
    range_quality = np.clip(1.0 - daily_range_pct.reshape(-1, 1) / 0.04, 0, 1)
    pb_strength = np.where(pb_mask, ma_hug * vol_quality * range_quality, 0.0)
    results['pullback_entry'] = pd.DataFrame(pb_strength, index=idx, columns=cols)

    # ================================================================
    # 7. 加速赶顶 (Parabolic Climax / Momentum Exhaustion) — TOP sell
    # ================================================================
    ma60_dev = c.values / ma60.values - 1.0  # deviation from MA60
    extreme_extended = ma60_dev > 0.30        # >30% above MA60 = unsustainable

    # Volume explosion: > 2.5x 20-day average
    vol_explosion = v.values > vol_ma20.values * 2.5

    # Distribution candle: long upper shadow (wick > 1.5x body) OR bearish engulfing
    body_v = np.abs(c.values - o.values)
    upper_wick = h.values - np.maximum(c.values, o.values)
    long_upper_shadow = (upper_wick > body_v * 1.5) & (body_v > 0)
    big_bearish = (c.values < o.values) & (body_v > atr14.values * 1.5)
    candle_exhaustion = long_upper_shadow | big_bearish

    climax_mask = extreme_extended & vol_explosion & candle_exhaustion
    climax_strength = np.where(
        climax_mask,
        np.clip(ma60_dev / 0.30 * (v.values / (vol_ma20.values * 2.5 + EPS)), 0.5, 1.0),
        0.0
    )
    results['momentum_exhaustion'] = pd.DataFrame(climax_strength.reshape(-1, 1), index=idx, columns=cols)

    # ── ADX level (exposed for gate logic in split function) ──
    results['adx_level'] = adx14  # DataFrame
    results['pdi_level'] = pdi
    results['mdi_level'] = mdi

    # ================================================================
    # 5. 量价背离增强 (MUST reclaim MA5 or MA10 for bottom divergence)
    # ================================================================
    high_20_v = h.shift(1).rolling(20, min_periods=10).max().values
    low_20_v  = l.shift(1).rolling(20, min_periods=10).min().values

    # Top divergence: new high + volume declining (distribution) — bearish
    top_new_high = c.values > high_20_v
    top_vol_decline = (v.values < v.shift(5).values) & (v.shift(5).values < v.shift(10).values)
    top_mask = top_new_high & top_vol_decline

    # Bottom divergence: new low + volume surge (capitulation) + MA5/MA10 reclaim
    bot_new_low = c.values < low_20_v
    bot_vol_surge = v.values > vol_ma20.values * 1.50
    # NEW: must reclaim MA5 or MA10 (right-side reversal confirmation)
    bot_reclaim_ma = (c.values > ma5.values) | (c.values > ma10.values)
    bot_mask = bot_new_low & bot_vol_surge & bot_reclaim_ma

    div_out = np.zeros_like(c.values, dtype=float)
    div_strength = np.abs(v.values / (vol_ma20.values + EPS) - 1.0)
    div_out = np.where(bot_mask, div_strength * 0.8, div_out)
    div_out = np.where(top_mask & (div_out == 0), -div_strength * 0.6, div_out)
    results['enhanced_divergence'] = pd.DataFrame(div_out, index=idx, columns=cols)

    # ================================================================
    # 6. 趋势强度过滤 (Trend Strength Filter)
    # ================================================================
    ts_a = adx14 > 25
    ts_b = adx14 > adx14.shift(5)
    ts_c = (pdi - mdi).abs() > 10
    ts_d = vol_ma5 > vol_ma20

    ts_strong = ts_a & ts_b & ts_c & ts_d
    ts_out = np.where(ts_strong.values, 1.0, 0.60)
    results['trend_strength_filter'] = pd.DataFrame(ts_out, index=idx, columns=cols)

    # ── Trend Age (consecutive days MA25 > MA60) ──
    ma_above_arr = (ma25 > ma60).values.flatten().astype(int)
    trend_age_arr = np.zeros(len(ma_above_arr), dtype=int)
    running = 0
    for i in range(len(ma_above_arr)):
        running = running + 1 if ma_above_arr[i] else 0
        trend_age_arr[i] = running
    results['trend_age'] = pd.DataFrame(trend_age_arr.reshape(-1, 1), index=idx, columns=cols)

    # ── MA25 Slope (3-period momentum) ──
    ma25_slope = (ma25 - ma25.shift(3)) / ma25.shift(3).replace(0, np.nan)
    results['ma25_slope'] = ma25_slope

    # ── 2560 Bias: (ma25 - ma60) / ma60 — rubber band tension ──
    bias_2560 = (ma25 - ma60) / ma60.replace(0, np.nan)
    results['bias_2560'] = bias_2560

    # ── Top Divergence: new 20d high + volume shrinking (虚假动能) ──
    high_20_shift = h.shift(1).rolling(20, min_periods=10).max()
    new_20h = h >= high_20_shift
    vol_shrinking = vol_ma5 < vol_ma20 * 0.90
    top_div_low_vol = _a2d(new_20h) & _a2d(vol_shrinking)
    results['top_div_low_vol'] = pd.DataFrame(top_div_low_vol.astype(float), index=idx, columns=cols)

    # ── Gap Up classification (跳空缺口) ──
    gap_up = l > h.shift(1)
    results['gap_up'] = pd.DataFrame(gap_up.astype(float), index=idx, columns=cols)

    # ── Volatility Ratio (ATR14 / Close) ──
    results['volatility_ratio'] = atr14 / c

    return results


# ==========================================================================
# School-compatible split-return interface
# ==========================================================================

def compute_busch_signal_score_split(indicators: dict):
    """
    Split-return for polarity-grouped scoring in _compute_school_busch.

    FIXED: Uses indicators['_df'] (full historical daily K-line) to avoid NaN.
    Returns (score_bull, score_bear, reasons_bull, reasons_bear, ts_filter).
    """
    try:
        # ── Extract full historical DataFrame ──
        df = indicators.get('_df')
        if df is not None and not df.empty and len(df) >= 70:
            idx_d = df.index
            o_df = pd.DataFrame({'S': df['open'].values}, index=idx_d)
            h_df = pd.DataFrame({'S': df['high'].values}, index=idx_d)
            l_df = pd.DataFrame({'S': df['low'].values}, index=idx_d)
            c_df = pd.DataFrame({'S': df['close'].values}, index=idx_d)
            v_df = pd.DataFrame({'S': df['volume'].values}, index=idx_d)
            feats = generate_busch_advanced_features(o_df, h_df, l_df, c_df, v_df)

            def _v(key):
                return feats[key]['S'].iloc[-1]  # ← real value, not NaN
        else:
            cp = indicators.get('current_price', 0) or 0
            idx_d = pd.DatetimeIndex([pd.Timestamp.now()])
            o_df = pd.DataFrame({'S': [float(indicators.get('open', cp) or cp)]}, index=idx_d)
            h_df = pd.DataFrame({'S': [float(indicators.get('high', cp) or cp)]}, index=idx_d)
            l_df = pd.DataFrame({'S': [float(indicators.get('low', cp) or cp)]}, index=idx_d)
            c_df = pd.DataFrame({'S': [float(cp)]}, index=idx_d)
            v_df = pd.DataFrame({'S': [float(indicators.get('volume', 0) or 0)]}, index=idx_d)
            feats = generate_busch_advanced_features(o_df, h_df, l_df, c_df, v_df)

            def _v(key):
                return feats[key]['S'].iloc[-1]

        score_bull = 0.0; reasons_bull = []
        score_bear = 0.0; reasons_bear = []

        # ── ADX Dead Zone VETO: ADX < 25 → kill ALL bull scores ──
        adx_val = float(feats['adx_level']['S'].iloc[-1])
        pdi_val = float(feats['pdi_level']['S'].iloc[-1])
        mdi_val = float(feats['mdi_level']['S'].iloc[-1])
        adx_alive = (adx_val >= 25) and (pdi_val > mdi_val)

        # ── MA25 Slope VETO: flat/declining lifeline → ZERO all bull ──
        slope_val = float(feats['ma25_slope']['S'].iloc[-1])
        if slope_val <= 0:
            adx_alive = False  # cascade: MA25 slope veto overrides ADX pass
            reasons_bull.append('MA25走平/拐头→清零')

        # ── Trend Age (for pullback entry grading) ──
        trend_age_val = int(feats['trend_age']['S'].iloc[-1])
        trend_prime = (10 <= trend_age_val <= 45)  # golden window
        trend_too_young = trend_age_val < 10
        trend_aged = trend_age_val > 60

        # ── Volatility Ratio penalty ──
        vol_ratio = float(feats['volatility_ratio']['S'].iloc[-1])
        vol_penalty = 0.50 if vol_ratio > 0.08 else 1.0  #妖股砍半

        # ── 2560 Bias Ceiling: rubber band too stretched → veto chase buys ──
        bias_val = float(feats['bias_2560']['S'].iloc[-1])
        bias_stretched = bias_val > 0.15

        # ── Top Divergence: new high + shrinking volume = bearish exhaustion ──
        if _v('top_div_low_vol') > 0:
            score_bear += 0.40; reasons_bear.append('缩量创新高(虚假动能→见顶)')

        # ── Gap Up: breakthrough vs exhaustion based on trend age ──
        gap_now = _v('gap_up') > 0
        if gap_now:
            if trend_age_val < 15:
                score_bull += 0.20; reasons_bull.append('突破缺口(趋势初期)')
            elif trend_age_val > 40:
                score_bear += 0.30; reasons_bear.append('衰竭缺口(趋势末期诱多)')

        # ── Parabolic Climax (TOP sell — unconditional, highest priority) ──
        climax = _v('momentum_exhaustion')
        if climax > 0:
            score_bear += 0.60 * climax; reasons_bear.append(f'加速赶顶(乖离+天量+颓势={climax:.2f})')
            # Climax overrides everything — return immediately
            ts = _v('trend_strength_filter')
            return score_bull, score_bear, reasons_bull, reasons_bear, float(ts)

        # ── 2560 强势启动 (only if ADX alive + bias OK) ──
        s2560 = _v('signal_2560')
        if bias_stretched and s2560 > 0:
            reasons_bull.append(f'2560信号(乖离{bias_val:.1%}>15%→否决)')
        elif adx_alive:
            if s2560 >= 0.90:
                score_bull += 0.35; reasons_bull.append('2560强势启动(金叉+贴MA25+放量)')
            elif s2560 >= 0.50:
                score_bull += 0.20; reasons_bull.append('2560潜伏(贴MA25+趋势OK)')
        elif s2560 > 0:
            score_bull += s2560 * 0.08; reasons_bull.append(f'2560信号(ADX死区降权)')

        # ── MACD 水上拒跌 (only if ADX alive) ──
        mz = _v('macd_zero_rejection')
        if adx_alive and mz > 0:
            score_bull += 0.25; reasons_bull.append('MACD水上拒跌(趋势延续)')
        elif mz > 0:
            score_bull += 0.08; reasons_bull.append('MACD拒跌(ADX不足降权)')

        # ── Squeeze + BB breakout (only if ADX alive + bias OK) ──
        sq = _v('volatility_squeeze_breakout')
        if bias_stretched and sq > 0:
            reasons_bull.append(f'压缩突破(乖离{bias_val:.1%}>15%→否决)')
        elif adx_alive and sq > 0:
            score_bull += 0.20 * sq; reasons_bull.append(f'波动率压缩突破({sq:.2f})')
        elif sq > 0:
            score_bull += 0.06 * sq; reasons_bull.append(f'压缩突破(ADX不足降权)')

        # ── Pullback entry (gated: ADX + bias ceiling + trend age) ──
        pb = _v('pullback_entry')
        if bias_stretched:
            # Rubber band too tight — veto pullback buys entirely
            if pb > 0:
                reasons_bull.append(f'回踩MA25(乖离{bias_val:.1%}>15%→否决)')
        elif adx_alive and pb > 0:
            if trend_prime:
                score_bull += 0.28 * pb; reasons_bull.append(f'缩量回踩MA25(壮年期={trend_age_val}d)')
            elif trend_too_young:
                score_bull += 0.08 * pb; reasons_bull.append(f'回踩MA25(新生趋势={trend_age_val}d)')
            elif trend_aged:
                score_bull += 0.05 * pb; reasons_bull.append(f'回踩MA25(暮年趋势={trend_age_val}d)')
            else:
                score_bull += 0.12 * pb; reasons_bull.append(f'缩量回踩MA25({trend_age_val}d)')
        elif pb > 0:
            score_bull += 0.04 * pb; reasons_bull.append(f'回踩MA25(MA25走平/ADX不足)')

        # ── Divergence (bidirectional — exempt from ADX veto for bear side) ──
        dv = _v('enhanced_divergence')
        if dv > 0:
            score_bull += 0.15; reasons_bull.append('底背离+收复MA(右侧确认)')
        elif dv < 0:
            score_bear += 0.15; reasons_bear.append('顶背离(量价背驰)')

        # ── Volatility penalty: chop妖股 score_bull by 50% ──
        if vol_penalty < 1.0:
            score_bull *= vol_penalty
            reasons_bull.append(f'高波动惩罚(x{vol_penalty:.1f})')

        # ── Trend strength filter (global multiplier) ──
        ts = _v('trend_strength_filter')

        return score_bull, score_bear, reasons_bull, reasons_bear, float(ts)
    except Exception:
        return 0.0, 0.0, [], [], 1.0


# ==========================================================================
if __name__ == '__main__':
    import sys; sys.path.insert(0, '.')
    from data_loader import get_daily_kline
    print("=== Busch 2560 Features v2 ===")

    for code in ['000012', '600519', '000021', '300750']:
        df = get_daily_kline(code, days=300)
        if df is not None and not df.empty:
            indicators = {'current_price': float(df['close'].iloc[-1]), '_df': df}
            sb, sbe, rb, rbe, ts = compute_busch_signal_score_split(indicators)
            print(f"{code}: Bull={sb:.3f} Bear={sbe:.3f} TS={ts:.2f}")
            print(f"  Bull reasons: {rb[:3]}")
            print(f"  Bear reasons: {rbe[:3]}")
