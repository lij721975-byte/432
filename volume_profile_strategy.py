#!/usr/bin/env python
# volume_profile_strategy.py
"""
Pure Volume Profile Strategy — TPO Apportionment + LVN + Dalton 80% Rule
=========================================================================

架构重塑（2025-06）— 彻底废除旧版三大缺陷：
  1. 单日 Volume 100% 压在 Typical Price 一个点 → 虚假 POC
  2. 缺失 LVN（低量节点）→ 无法识别真空区
  3. 无脑 VAH 突破 → 极易被诱多，无 Dalton 80% 法则

新架构四大支柱（Mind Over Markets / Insider's Guide to Trading）:
  A. TPO Volume Apportionment — Volume 均摊到 K 线跨越的所有 bins
  B. LVN 低量真空区 — 局部极小值检测，阻力最小路径
  C. Look Below and Fail — Dalton 80% 法则：假跌破 VAL 后收回
  D. POC Churning 风控 — 价值区中心禁止频繁交易

References:
  - Dalton, J. (2007). Mind Over Markets
  - Dalton, J. (2015). Insider's Guide to Trading
  - Steidlmayer, P. (2002). Steidlmayer on Markets
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any, Tuple, List
from scipy.signal import find_peaks

EPS = 1e-10


# =============================================================================
# A. TPO Volume Profile — AVP锚定 + 分钟级精确堆积 + LVN验证
# =============================================================================

def find_avp_anchor(df: pd.DataFrame, lookback: int = 120) -> Tuple[int, str]:
    """
    Anchored Volume Profile — 自动寻找结构锚定点。

    废除死板 60 日窗口！筹码分布必须尊重市场结构。
    在最近 lookback 个 bar 内找到 Significant High 和 Significant Low，
    根据当前趋势确定锚定方向。

    算法：
      1. 找到 lookback 内最高点的 index（significant_high_idx）
      2. 找到 lookback 内最低点的 index（significant_low_idx）
      3. 确定当前趋势：close vs MA20，MA20 vs MA60
      4. 上涨趋势 → 锚定 significant_low（从起涨点开始算筹码堆积）
      5. 下跌趋势 → 锚定 significant_high（从顶部开始算套牢盘分布）

    Returns:
        (anchor_idx, direction): 锚点 bar 的索引和方向 ('up'/'down')
    """
    if df is None or len(df) < lookback:
        return max(0, len(df) - 60), 'up'

    window = df.iloc[-lookback:]
    n = len(window)

    sig_high_idx = window['high'].idxmax()
    sig_low_idx = window['low'].idxmin()

    # 转为基础 df 的整数位置
    sig_high_pos = df.index.get_loc(sig_high_idx)
    sig_low_pos = df.index.get_loc(sig_low_idx)

    # 趋势判定
    close = df['close'].values
    ma20 = df['close'].rolling(20).mean().values
    ma60 = df['close'].rolling(60).mean().values
    last = len(df) - 1

    is_bull = (close[last] > ma20[last]) and (ma20[last] > ma60[last]) \
              if last > 60 and not np.isnan(ma60[last]) else False

    # 选择锚点
    if is_bull:
        # 上涨趋势：锚定在起涨最低点（支撑测算）
        anchor_pos = min(sig_low_pos, last)  # 取显著低点
    else:
        # 下跌/震荡：锚定在显著高点（阻力测算）
        anchor_pos = min(sig_high_pos, last)  # 取显著高点

    # 确保至少有 20 个 bar
    anchor_pos = min(anchor_pos, last - 20)
    anchor_pos = max(0, anchor_pos)

    direction = 'up' if is_bull else 'down'
    return anchor_pos, direction


# =============================================================================
# A2. 分钟级 TPO 精确堆积
# =============================================================================

def compute_volume_profile_intraday(
    df_intraday: pd.DataFrame,
    num_bins: int = 40,
    va_pct: float = 0.70,
    decay_half_life: int = 10,          # 分钟级用更短半衰期
) -> Dict[str, Any]:
    """
    分钟级 TPO 精确堆积 — 彻底消灭日线 U 型成交量失真。

    直接遍历分钟 K 线，用每根的 (H+L+C)/3 匹配 bin，
    将真实分钟 volume 累加。无需区间均摊近似！

    Args:
        df_intraday: 分钟级 DataFrame (DatetimeIndex, OHLCV)
        num_bins: bins 数量
        va_pct: Value Area 占比
        decay_half_life: 分钟级时间衰减半衰期（默认 10 个交易小时 = 40 bars@15M）

    Returns:
        dict: same format as compute_volume_profile
    """
    if df_intraday is None or df_intraday.empty:
        return {'poc': 0, 'vah': 0, 'val': 0, 'profile': {},
                'lvn_up': None, 'lvn_down': None, 'hvns': [], 'lvns': []}

    df = df_intraday.copy()
    n = len(df)

    price_min = df['low'].min()
    price_max = df['high'].max()

    if price_max <= price_min:
        mid = (price_min + price_max) / 2
        return {'poc': mid, 'vah': mid, 'val': mid, 'profile': {},
                'lvn_up': None, 'lvn_down': None, 'hvns': [], 'lvns': []}

    # Fix #4: Dynamic Bins — 0.5% step, clamp [15, 150]
    tick_size_i = max(0.01, price_min * 0.005)
    dyn_bins_i = int(np.ceil((price_max - price_min) / tick_size_i))
    num_bins = max(15, min(dyn_bins_i, 150))  # reassign parameter
    bin_edges = np.linspace(price_min, price_max, num_bins + 1)
    bin_volumes = np.zeros(num_bins, dtype=np.float64)

    # 分钟级时间衰减
    decay_factor = np.log(2) / decay_half_life
    ages = np.arange(n - 1, -1, -1)
    decay_weights = np.exp(-decay_factor * ages)

    # Fix #3: REMOVED vol_cap — preserve opening-drive liquidity burst
    # 保留一字板虚拟补偿 + 涨停检测
    if isinstance(df.index, pd.DatetimeIndex):
        df['trade_date'] = df.index.date
        daily_high = df.groupby('trade_date')['high'].transform('max')
        daily_prev_close = df.groupby('trade_date')['close'].transform('first').shift(1).fillna(
            df.groupby('trade_date')['open'].transform('first'))
        daily_limit_up_price = daily_prev_close * 1.10  # A股涨停板
    else:
        daily_high = df['high']
        daily_limit_up_price = df['close'].shift(1) * 1.10

    for i in range(n):
        bar_vol = df['volume'].values[i]  # Fix #3: direct vol, no cap
        effective_vol = bar_vol * decay_weights[i]

        # ---- 分钟级一字板虚拟补偿（修复日线补偿在分钟级的缺失！） ----
        bar_high = df['high'].values[i]
        bar_low = df['low'].values[i]
        bar_close = df['close'].values[i]
        is_minute_limit_up = (
            (bar_close == bar_high) and
            (bar_close >= daily_limit_up_price.values[i] * 0.995) and
            (bar_high == bar_low or bar_vol < df['volume'].rolling(40).mean().values[i] * 0.3)
        )
        if is_minute_limit_up:
            effective_vol *= 5.0  # ★ 缩量涨停分钟 K → 虚拟放量 5x

        tp = (bar_high + bar_low + bar_close) / 3.0

        if tp <= bin_edges[0]:
            bin_volumes[0] += effective_vol
        elif tp >= bin_edges[-1]:
            bin_volumes[-1] += effective_vol
        else:
            idx = np.searchsorted(bin_edges, tp, side='right') - 1
            bin_volumes[min(idx, num_bins - 1)] += effective_vol

    total_vol = bin_volumes.sum()
    if total_vol <= 0:
        mid = (price_min + price_max) / 2
        return {'poc': mid, 'vah': mid, 'val': mid, 'profile': {},
                'lvn_up': None, 'lvn_down': None, 'hvns': [], 'lvns': []}

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    poc_idx = np.argmax(bin_volumes)
    poc = bin_centers[poc_idx]

    # Value Area
    l_idx = r_idx = poc_idx
    cum_vol = bin_volumes[poc_idx]
    while cum_vol < total_vol * va_pct and (l_idx > 0 or r_idx < num_bins - 1):
        vl = bin_volumes[l_idx - 1] if l_idx > 0 else 0
        vr = bin_volumes[r_idx + 1] if r_idx < num_bins - 1 else 0
        if vl >= vr and l_idx > 0:
            l_idx -= 1; cum_vol += vl
        elif r_idx < num_bins - 1:
            r_idx += 1; cum_vol += vr
        else: break

    vah = bin_centers[r_idx]
    val = bin_centers[l_idx]

    avg_vol = total_vol / num_bins
    hvns = [float(bin_centers[i]) for i in range(num_bins) if bin_volumes[i] > avg_vol * 1.5]
    lvns = [float(bin_centers[i]) for i in range(num_bins) if bin_volumes[i] < avg_vol * 0.3]

    inverted = -bin_volumes
    peaks_inv, _ = find_peaks(inverted, prominence=avg_vol * 0.2)
    lvn_up, lvn_down = None, None
    for pk in peaks_inv:
        if pk > poc_idx and (lvn_up is None or bin_volumes[pk] < bin_volumes[lvn_up]):
            lvn_up = pk
        elif pk < poc_idx and (lvn_down is None or bin_volumes[pk] < bin_volumes[lvn_down]):
            lvn_down = pk

    return {
        'poc': float(round(poc, 2)), 'vah': float(round(vah, 2)),
        'val': float(round(val, 2)), 'profile': {},
        'total_volume': float(total_vol),
        'hvns': hvns, 'lvns': lvns,
        'lvn_up': float(round(bin_centers[lvn_up], 2)) if lvn_up is not None else None,
        'lvn_down': float(round(bin_centers[lvn_down], 2)) if lvn_down is not None else None,
        'bin_centers': bin_centers, 'bin_volumes': bin_volumes, 'poc_idx': poc_idx,
        'trapped_supply': [], 'demand_support': [],
    }


# =============================================================================
# A3. 日线 TPO Profile（AVP 锚定增强版 + LVN 速度验证）
# =============================================================================

def compute_volume_profile(
    df: pd.DataFrame,
    num_bins: int = 40,
    va_pct: float = 0.70,
    lookback: int = 60,
    df_intraday: pd.DataFrame = None,
    use_avp: bool = True,
    avp_lookback: int = 120,
) -> Dict[str, Any]:
    """
    Volume Profile — AVP 锚定版 + 分钟级降维支持。
    """
    # ---- 分钟级精确堆积（优先） ----
    if df_intraday is not None and not df_intraday.empty:
        return compute_volume_profile_intraday(df_intraday, num_bins, va_pct)

    # ---- AVP 锚定窗口选择 ----
    if use_avp and len(df) > avp_lookback:
        anchor_pos, anchor_dir = find_avp_anchor(df, avp_lookback)
        window = df.iloc[anchor_pos:]
    else:
        window = df.iloc[-lookback:] if len(df) > lookback else df
        anchor_dir = 'up'

    high = window['high'].values
    low = window['low'].values
    volume = window['volume'].values
    closes = window['close'].values
    n = len(window)

    price_min = window['low'].min()
    price_max = window['high'].max()

    if price_max <= price_min:
        mid = (price_min + price_max) / 2
        return {'poc': mid, 'vah': mid, 'val': mid, 'profile': {},
                'lvn_up': None, 'lvn_down': None, 'hvns': [], 'lvns': [],
                'trapped_supply': [], 'demand_support': [], 'anchor_dir': anchor_dir}

    # Fix #4: Dynamic Bins — 0.5% price step, clamp [15, 150]
    tick_size_d = max(0.01, price_min * 0.005)
    dynamic_bins = int(np.ceil((price_max - price_min) / tick_size_d))
    num_bins = max(15, min(dynamic_bins, 150))  # reassign parameter
    bin_edges = np.linspace(price_min, price_max, num_bins + 1)
    bin_volumes = np.zeros(num_bins, dtype=np.float64)

    # Fix #2: AVP mode → disable time decay (respect structural anchor)
    if use_avp:
        decay_weights = np.ones(n)  # AVP: equal weight — anchor structure is absolute
    else:
        decay_factor = np.log(2) / 20.0
        ages = np.arange(n - 1, -1, -1)
        decay_weights = np.exp(-decay_factor * ages)

    # TPO Cap
    vol_ma20 = pd.Series(volume).rolling(20, min_periods=1).mean().values
    vol_cap_mult = 3.0

    prev_close = np.roll(closes, 1)
    prev_close[0] = window['open'].values[0]

    for i in range(n):
        bar_low, bar_high, bar_close = low[i], high[i], closes[i]

        raw_vol = volume[i]
        capped_vol = min(raw_vol, vol_ma20[i] * vol_cap_mult)
        effective_vol = capped_vol * decay_weights[i]

        pct_change = (bar_close - prev_close[i]) / (prev_close[i] + EPS) * 100
        is_limit_up = (bar_close == bar_high) and (pct_change > 9.5)
        is_one_word = (bar_high <= bar_low)
        virtual_mult = 5.0 if (is_limit_up and is_one_word) else (2.5 if is_limit_up else 1.0)
        effective_vol *= virtual_mult

        if bar_high <= bar_low:
            tp = (high[i] + low[i] + bar_close) / 3.0
            if tp <= bin_edges[0]: bin_volumes[0] += effective_vol
            elif tp >= bin_edges[-1]: bin_volumes[-1] += effective_vol
            else: bin_volumes[min(np.searchsorted(bin_edges, tp, side='right') - 1, num_bins - 1)] += effective_vol
            continue

        if bar_low >= bin_edges[-1]: bin_volumes[-1] += effective_vol; continue
        if bar_high <= bin_edges[0]: bin_volumes[0] += effective_vol; continue

        il = max(0, min(num_bins - 1, np.searchsorted(bin_edges, bar_low, side='right') - 1))
        ih = max(0, min(num_bins - 1, np.searchsorted(bin_edges, bar_high, side='right') - 1))
        ns = ih - il + 1
        if ns <= 0:
            bin_volumes[max(0, min(num_bins - 1, il))] += effective_vol
        else:
            vpb = effective_vol / ns
            for k in range(il, ih + 1): bin_volumes[k] += vpb

    total_vol = bin_volumes.sum()
    if total_vol <= 0:
        mid = (price_min + price_max) / 2
        return {'poc': mid, 'vah': mid, 'val': mid, 'profile': {},
                'lvn_up': None, 'lvn_down': None, 'hvns': [], 'lvns': [],
                'trapped_supply': [], 'demand_support': [], 'anchor_dir': anchor_dir}

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    poc_idx = np.argmax(bin_volumes)
    poc = bin_centers[poc_idx]

    # Value Area
    l_idx = r_idx = poc_idx
    cum_vol = bin_volumes[poc_idx]
    while cum_vol < total_vol * va_pct and (l_idx > 0 or r_idx < num_bins - 1):
        vl = bin_volumes[l_idx - 1] if l_idx > 0 else 0
        vr = bin_volumes[r_idx + 1] if r_idx < num_bins - 1 else 0
        if vl >= vr and l_idx > 0: l_idx -= 1; cum_vol += vl
        elif r_idx < num_bins - 1: r_idx += 1; cum_vol += vr
        else: break
    vah, val = bin_centers[r_idx], bin_centers[l_idx]

    # HVN / LVN
    avg_vol_per_bin = total_vol / num_bins
    hvns = [float(bin_centers[i]) for i in range(num_bins) if bin_volumes[i] > avg_vol_per_bin * 1.5]
    lvns_all = [float(bin_centers[i]) for i in range(num_bins) if bin_volumes[i] < avg_vol_per_bin * 0.3]

    # Supply/Demand
    last_close = closes[-1]
    trapped_supply, demand_support = [], []
    for hp in hvns:
        above = (closes[-10:] > hp).sum() if n >= 10 else 0
        below = (closes[-10:] < hp).sum() if n >= 10 else 0
        if last_close < hp and below >= 3: trapped_supply.append(hp)
        elif last_close > hp and above >= 3: demand_support.append(hp)

    # LVN detection with velocity validation
    inverted = -bin_volumes
    peaks_inv, _ = find_peaks(inverted, prominence=avg_vol_per_bin * 0.2)
    lvn_up, lvn_down = None, None

    # 计算价格穿越速度：用于 LVN 有效性验证
    atr14 = pd.Series(
        np.maximum(high - low,
                   np.maximum(abs(high - np.roll(closes, 1)),
                              abs(low - np.roll(closes, 1))))
    ).rolling(14).mean().values
    avg_atr = np.nanmean(atr14) if not np.all(np.isnan(atr14)) else 0

    for pk in peaks_inv:
        lvn_price = bin_centers[pk]
        # LVN 速度验证：该价格区间历史上被穿越时是否快速？
        crossed_bars = (
            ((low <= lvn_price) & (high >= lvn_price))
        )
        if crossed_bars.sum() > 0:
            cross_tr = atr14[crossed_bars.values if hasattr(crossed_bars, 'values') else crossed_bars]
            cross_tr = cross_tr[~np.isnan(cross_tr)]
            if len(cross_tr) > 0 and np.mean(cross_tr) < avg_atr * 0.7:
                continue  # 缓慢阴跌滑过 → 伪真空，跳过！

        if pk > poc_idx and (lvn_up is None or bin_volumes[pk] < bin_volumes[lvn_up]):
            lvn_up = pk
        elif pk < poc_idx and (lvn_down is None or bin_volumes[pk] < bin_volumes[lvn_down]):
            lvn_down = pk

    profile = {float(round(bin_centers[i], 2)): float(bin_volumes[i])
               for i in range(num_bins) if bin_volumes[i] > 0}

    return {
        'poc': float(round(poc, 2)), 'vah': float(round(vah, 2)),
        'val': float(round(val, 2)), 'profile': profile,
        'total_volume': float(total_vol),
        'hvns': hvns, 'lvns': lvns_all,
        'trapped_supply': [float(round(x, 2)) for x in trapped_supply],
        'demand_support': [float(round(x, 2)) for x in demand_support],
        'lvn_up': float(round(bin_centers[lvn_up], 2)) if lvn_up is not None else None,
        'lvn_down': float(round(bin_centers[lvn_down], 2)) if lvn_down is not None else None,
        'bin_centers': bin_centers, 'bin_volumes': bin_volumes,
        'poc_idx': poc_idx, 'anchor_dir': anchor_dir,
    }


# =============================================================================
# B. 纯正 Volume Profile 信号生成器
# =============================================================================

def generate_volume_profile_signals(
    df: pd.DataFrame,
    lookback: int = 60,
    num_bins: int = 40,
    va_pct: float = 0.70,
    df_intraday: pd.DataFrame = None,
    use_avp: bool = True,
) -> pd.DataFrame:
    """
    Pure Volume Profile Signals — Dalton 接受/拒绝法则。

    废除旧版 3/5 积分制！新信号逻辑基于四大 Dalton 原理：

    【做多条件】
      a) LVN 真空抽吸 (LVN Suction):
         价格突破 VAH 且正上方存在宽阔 LVN 真空区 → 阻力最小路径向上
         → base_confidence = 0.85

      b) 价值区假跌破 (Look Below and Fail — Dalton 80% Rule):
         价格在 2 个交易日内跌破 VAL 后强势收回 VAL 之上
         → 目标位直指 VAH（80% 法则）
         → base_confidence = 0.80

    【做空条件】
      a) 价值区假突破 (Look Above and Fail):
         价格突破 VAH 但在 2 个交易日内回落到 VAH 之下
         → base_confidence = 0.75

      b) POC 上方受阻回落:
         价格在 POC 上方但被 POC 引力拉回 + 放量确认

    【风控】
      POC Churning 惩罚: close 在 POC ±2% 内 → confidence -0.20
      价值区中心是公允震荡区，真正的交易机会在边缘！

    Returns:
        DataFrame: signal, confidence, direction, vp_poc, vp_vah, vp_val,
                   lvn_up, lvn_down, signal_path
    """
    df = df.copy()
    n = len(df)

    # ---- 多周期复合 Volume Profile ----
    df['vp_poc'] = np.nan           # Macro (60-day) POC
    df['vp_vah'] = np.nan           # Macro VAH
    df['vp_val'] = np.nan           # Macro VAL
    df['vp_lvn_up'] = np.nan
    df['vp_lvn_down'] = np.nan
    df['vp_trapped_supply'] = None  # list of trapped supply prices
    df['vp_va_width'] = np.nan
    df['vp_va_trend'] = 'neutral'
    df['vp_short_poc'] = np.nan
    # 多周期复合
    df['vp_micro_poc'] = np.nan     # Micro (10-day) POC
    df['vp_micro_vah'] = np.nan     # Micro VAH
    df['vp_micro_val'] = np.nan     # Micro VAL
    # 轮廓形态
    df['vp_profile_shape'] = 'neutral'  # P_Shape / b_Shape / neutral
    df['vp_poc_location'] = np.nan
    # 劣质边界
    df['vp_poor_val'] = 0           # 劣质低点标记
    df['vp_unfinished_high'] = 0    # AMT 平头顶
    df['vp_unfinished_low'] = 0     # AMT 平头底
    df['vp_ib_high'] = np.nan       # Initial Balance High (09:30-10:30)
    df['vp_ib_low'] = np.nan        # Initial Balance Low
    df['vp_dev_poc'] = np.nan       # Developing POC (intraday)
    df['vp_virgin_poc_up'] = np.nan # Nearest untouched POC above
    df['vp_virgin_poc_down'] = np.nan # Nearest untouched POC below
    df['vp_ib_width'] = np.nan      # IB_Width = IB_High - IB_Low
    df['vp_day_type'] = 'neutral'   # Day Type: wide / narrow / normal
    df['vp_open_in_balance'] = 0    # Open inside yesterday's VA
    df['vp_single_print_zone'] = None  # Single Prints vacuum zone [lo, hi]
    df['vp_spike_base'] = np.nan      # Spike Base (14:00+ breakout VAH low)
    df['vp_spike_accepted'] = 0       # Today's open >= yesterday's spike base
    df['vp_spike_rejected'] = 0       # Today's open < yesterday's spike base
    df['vp_inside_value'] = 0         # VAH < prev_VAH AND VAL > prev_VAL
    df['vp_coiled_spring'] = 0        # 2 consecutive inside → day 3 breakout
    df['vp_tpoc'] = np.nan            # Time-based POC (highest TPO count)
    df['vp_tv_divergence'] = 0        # VPOC-TPOC divergence > 3%
    df['vp_open_drive_type'] = ''     # OD / OTD / ORR / none
    df['vp_avwap_upper'] = np.nan     # AVWAP +2 SD upper band
    df['vp_avwap_lower'] = np.nan     # AVWAP -2 SD lower band
    df['vp_limit_buy_price'] = np.nan # Limit buy price (for limit-up next-day entry)

    # ── Virgin POC Tracker: daily POCs that price never revisited ──
    virgin_pocs = []  # list of (price, date)

    for i in range(lookback, n):
        # ---- 60日宏观 VP ----
        window = df.iloc[max(0, i - lookback):i + 1]
        vp = compute_volume_profile(window, num_bins=num_bins,
                                     va_pct=va_pct, lookback=lookback,
                                     df_intraday=df_intraday, use_avp=use_avp)
        df.at[df.index[i], 'vp_poc'] = vp['poc']
        df.at[df.index[i], 'vp_vah'] = vp['vah']
        df.at[df.index[i], 'vp_val'] = vp['val']
        df.at[df.index[i], 'vp_lvn_up'] = vp['lvn_up'] if vp['lvn_up'] else np.nan
        df.at[df.index[i], 'vp_lvn_down'] = vp['lvn_down'] if vp['lvn_down'] else np.nan
        df.at[df.index[i], 'vp_trapped_supply'] = vp['trapped_supply'] if vp['trapped_supply'] else []
        df.at[df.index[i], 'vp_va_width'] = (
            (vp['vah'] - vp['val']) / vp['val'] * 100 if vp['val'] > 0 else 0)

        # ── Unfinished Auction (Excess) Detection ──
        bin_vols = vp.get('bin_volumes', np.zeros(num_bins))
        num_b = len(bin_vols)
        avg_bv = bin_vols.sum() / max(num_b, 1)
        # Top 2 bins = flat high (no excess/tail → auction unfinished upward)
        top2_sum = bin_vols[-1] + (bin_vols[-2] if num_b >= 2 else 0)
        unfinished_high = (num_b >= 2) and (top2_sum > avg_bv * 0.8)
        # Bottom 2 bins = flat bottom (no excess/tail → auction unfinished downward)
        bot2_sum = bin_vols[0] + (bin_vols[1] if num_b >= 2 else 0)
        unfinished_low = (num_b >= 2) and (bot2_sum > avg_bv * 0.8)
        df.at[df.index[i], 'vp_unfinished_high'] = int(unfinished_high)
        df.at[df.index[i], 'vp_unfinished_low'] = int(unfinished_low)

        # ---- P-Shape / b-Shape 轮廓形态分类 (20日) ----
        if i >= 20:
            shape_win = df.iloc[i - 19:i + 1]
            svp20 = compute_volume_profile(shape_win, num_bins=30, va_pct=0.70, lookback=20)
            prof_min = shape_win['low'].min()
            prof_max = shape_win['high'].max()
            if prof_max > prof_min:
                poc_loc = (svp20['poc'] - prof_min) / (prof_max - prof_min)
                df.at[df.index[i], 'vp_poc_location'] = poc_loc
                roc20_val = (df['close'].values[i] - df['close'].values[max(0,i-20)]) / \
                            (df['close'].values[max(0,i-20)] + EPS) * 100
                if poc_loc > 0.65:
                    df.at[df.index[i], 'vp_profile_shape'] = 'P_Shape'  # 筹码在上方→派发
                elif poc_loc < 0.35:
                    df.at[df.index[i], 'vp_profile_shape'] = 'b_Shape'  # 筹码在下方→吸筹
                else:
                    df.at[df.index[i], 'vp_profile_shape'] = 'neutral'

        # ---- 10日微观 VP (Micro) ----
        if i >= 10:
            micro_win = df.iloc[i - 9:i + 1]
            mvp = compute_volume_profile(micro_win, num_bins=20, va_pct=0.70, lookback=10)
            df.at[df.index[i], 'vp_micro_poc'] = mvp['poc']
            df.at[df.index[i], 'vp_micro_vah'] = mvp['vah']
            df.at[df.index[i], 'vp_micro_val'] = mvp['val']

        # ---- 价值区迁移 (VA Trend) — 5日短期窗口 ----
        if i >= 5:
            short_win = df.iloc[i - 4:i + 1]
            svp = compute_volume_profile(short_win, num_bins=20, va_pct=0.70, lookback=5)
            df.at[df.index[i], 'vp_short_poc'] = svp['poc']
            prev_short_win = df.iloc[max(0, i - 9):i - 4]
            if len(prev_short_win) >= 5:
                psvp = compute_volume_profile(prev_short_win, num_bins=20, va_pct=0.70, lookback=5)
                if svp['val'] > psvp['poc']:
                    df.at[df.index[i], 'vp_va_trend'] = 'higher'
                elif svp['vah'] < psvp['poc']:
                    df.at[df.index[i], 'vp_va_trend'] = 'lower'
                else:
                    df.at[df.index[i], 'vp_va_trend'] = 'overlapping'

        # ---- 劣质边界检测 (Poor VAL) ----
        if i >= 3:
            val_now = df.at[df.index[i], 'vp_val']
            if not np.isnan(val_now):
                # 过去 3 天内触及 VAL 的次数
                near_val_3d = ((df['low'].iloc[max(0,i-2):i+1] <= val_now * 1.01) &
                               (df['low'].iloc[max(0,i-2):i+1] >= val_now * 0.99))
                test_count = near_val_3d.sum()
                # 检查是否有长下影线（针尖拒绝）：(close-low)/(high-low) > 0.6
                wicks = ((df['close'].iloc[max(0,i-2):i+1] -
                          df['low'].iloc[max(0,i-2):i+1]) /
                         (df['high'].iloc[max(0,i-2):i+1] -
                          df['low'].iloc[max(0,i-2):i+1] + EPS))
                has_rejection = (wicks > 0.6).any()
                if test_count >= 2 and not has_rejection:
                    df.at[df.index[i], 'vp_poor_val'] = 1  # 劣质低点

    # ---- 基础指标 ----
    df['ma20'] = df['close'].rolling(20).mean()
    df['rvol'] = df['volume'] / (df['volume'].rolling(20).mean() + EPS)

    # ── Initial Balance + Developing POC + IB Width + Single Prints ──
    if df_intraday is not None and not df_intraday.empty and \
       isinstance(df_intraday.index, pd.DatetimeIndex):
        intra = df_intraday.copy()
        intra['trade_date'] = intra.index.date
        intra['time'] = intra.index.time
        ib_cutoff = pd.Timestamp('10:30').time()
        for d in intra['trade_date'].unique():
            day_mask = intra['trade_date'] == d
            day_data = intra[day_mask]
            ib_data = day_data[day_data['time'] <= ib_cutoff]
            if len(ib_data) > 0:
                ib_h = ib_data['high'].max()
                ib_l = ib_data['low'].min()
                ib_w = ib_h - ib_l
                tp_day = (day_data['high'] + day_data['low'] + day_data['close']) / 3
                dev_poc = tp_day.mode().iloc[0] if len(tp_day.mode()) > 0 else tp_day.median()
                # Single Prints: bins with < 10% of avg intraday volume
                tp_vals = tp_day.values
                if len(tp_vals) > 20:
                    bins_v = np.histogram(tp_vals, bins=20)[0]
                    avg_bin_v = bins_v.mean()
                    sp_thin = bins_v < avg_bin_v * 0.10
                    sp_zones = []
                    i_s = 0
                    while i_s < len(sp_thin):
                        if sp_thin[i_s]:
                            j = i_s
                            while j < len(sp_thin) and sp_thin[j]: j += 1
                            lo = tp_vals.min() + (tp_vals.max()-tp_vals.min())*i_s/20
                            hi = tp_vals.min() + (tp_vals.max()-tp_vals.min())*j/20
                            sp_zones.append((lo, hi))
                            i_s = j
                        else:
                            i_s += 1
                    sp_zone = sp_zones[0] if sp_zones else None
                else:
                    sp_zone = None
                d_date = pd.Timestamp(d)
                if d_date in df.index:
                    df.at[d_date, 'vp_ib_high'] = ib_h
                    df.at[d_date, 'vp_ib_low'] = ib_l
                    df.at[d_date, 'vp_ib_width'] = ib_w
                    df.at[d_date, 'vp_dev_poc'] = dev_poc
                    df.at[d_date, 'vp_single_print_zone'] = sp_zone

        # IB Width Day Type classification (compare to 14-day ATR)
        atr14_s = df['high'].rolling(14).max() - df['low'].rolling(14).min()
        atr14_avg = atr14_s.rolling(14).mean()
        wide_ib = df['vp_ib_width'] > atr14_avg * 0.75
        narrow_ib = df['vp_ib_width'] < atr14_avg * 0.40
        df.loc[wide_ib, 'vp_day_type'] = 'wide'
        df.loc[narrow_ib & ~wide_ib, 'vp_day_type'] = 'narrow'
        # Opening Context: is open inside yesterday's VA?
        yest_val = df['vp_val'].shift(1)
        yest_vah = df['vp_vah'].shift(1)
        df['vp_open_in_balance'] = ((df['open'] >= yest_val) & (df['open'] <= yest_vah)).astype(int)

    # ── TPOC (Time POC) + Open Drive Archetypes + AVWAP computation ──
    if df_intraday is not None and not df_intraday.empty and \
       isinstance(df_intraday.index, pd.DatetimeIndex):
        intra2 = df_intraday.copy()
        intra2['trade_date'] = intra2.index.date
        intra2['time'] = intra2.index.time
        half_hour = pd.Timestamp('10:00').time()
        for d in intra2['trade_date'].unique():
            day_mask = intra2['trade_date'] == d
            day_data = intra2[day_mask]
            first30 = day_data[day_data['time'] <= half_hour]
            d_date = pd.Timestamp(d)
            if d_date not in df.index:
                continue
            # --- TPOC: time-at-price histogram ---
            tp_vals = (day_data['high'] + day_data['low'] + day_data['close']) / 3
            all_tp = tp_vals.values
            n_bins_tpo = 30
            tp_min, tp_max = all_tp.min(), all_tp.max()
            if tp_max > tp_min:
                tpo_edges = np.linspace(tp_min, tp_max, n_bins_tpo + 1)
                tpo_counts = np.zeros(n_bins_tpo)
                for tp_i in range(len(all_tp)):
                    idx_t = min(np.searchsorted(tpo_edges, all_tp[tp_i], side='right') - 1, n_bins_tpo - 1)
                    if idx_t >= 0:
                        tpo_counts[idx_t] += 1
                tpoc = (tpo_edges[np.argmax(tpo_counts)] + tpo_edges[np.argmax(tpo_counts) + 1]) / 2
                df.at[d_date, 'vp_tpoc'] = tpoc
                # TV Divergence: VPOC far from TPOC (>3%)
                dev_poc_v = df.at[d_date, 'vp_dev_poc'] if not pd.isna(df.at[d_date, 'vp_dev_poc']) else None
                yest_vah_v = df.at[d_date, 'vp_vah'] if not pd.isna(df.at[d_date, 'vp_vah']) else 0
                if dev_poc_v and dev_poc_v > yest_vah_v * 1.01 and tpoc < dev_poc_v * 0.97:
                    df.at[d_date, 'vp_tv_divergence'] = 1
            # --- Open Drive Archetypes ---
            if len(first30) > 0 and not pd.isna(df.at[d_date, 'open']):
                l30 = first30['low'].min()
                c30 = first30['close'].iloc[-1]
                yesterday_vah_v = df['vp_vah'].shift(1).at[d_date] if d_date in df['vp_vah'].shift(1).index else np.nan
                if not pd.isna(yesterday_vah_v):
                    if l30 > yesterday_vah_v:
                        df.at[d_date, 'vp_open_drive_type'] = 'OD'   # Open Drive
                    elif l30 <= yesterday_vah_v and c30 > yesterday_vah_v:
                        df.at[d_date, 'vp_open_drive_type'] = 'OTD'  # Open Test Drive
                    elif c30 < yesterday_vah_v:
                        df.at[d_date, 'vp_open_drive_type'] = 'ORR'  # Open Rejection Reverse

    # ── AVWAP Bands (anchored to last significant low) ──
    anchor_idx = max(0, len(df) - 60)
    avwap_cumsum = 0.0; avwap_vol_sum = 0.0
    avwap_upper = np.zeros(len(df)) * np.nan
    avwap_lower = np.zeros(len(df)) * np.nan
    for i in range(anchor_idx, len(df)):
        tp_i = (df['high'].iloc[i] + df['low'].iloc[i] + df['close'].iloc[i]) / 3
        vol_i = df['volume'].iloc[i]
        avwap_cumsum += tp_i * vol_i
        avwap_vol_sum += vol_i
        avwap_v = avwap_cumsum / max(avwap_vol_sum, 1)
        # Variance
        var_sum = 0.0; var_vol = 0.0
        for j in range(anchor_idx, i + 1):
            tp_j = (df['high'].iloc[j] + df['low'].iloc[j] + df['close'].iloc[j]) / 3
            v_j = df['volume'].iloc[j]
            var_sum += v_j * (tp_j - avwap_v) ** 2
            var_vol += v_j
        std_v = np.sqrt(var_sum / max(var_vol, 1))
        avwap_upper[i] = avwap_v + 2.0 * std_v
        avwap_lower[i] = avwap_v - 2.0 * std_v
    df['vp_avwap_upper'] = avwap_upper
    df['vp_avwap_lower'] = avwap_lower

    # ── Spike Base: 14:00+ VAH breakout → record low as Spike_Base ──
    afternoon_vah_break = (df['vp_ib_high'].notna()) & (df['close'] > df['vp_vah']) & (df['rvol'] > 1.3)
    # Approximate: mark yesterday's low if yesterday had afternoon VAH breakout
    df['vp_spike_base'] = np.where(
        afternoon_vah_break.shift(1), df['low'].shift(1), np.nan)
    # Today's validation: open vs yesterday's spike base
    yest_spike = df['vp_spike_base'].shift(1)
    df['vp_spike_accepted'] = ((df['open'] >= yest_spike) & yest_spike.notna()).astype(int)
    df['vp_spike_rejected'] = ((df['open'] < yest_spike) & yest_spike.notna()).astype(int)

    # ── Inside Value: VAH < prev_VAH AND VAL > prev_VAL ──
    df['vp_inside_value'] = (
        (df['vp_vah'] < df['vp_vah'].shift(1)) &
        (df['vp_val'] > df['vp_val'].shift(1))
    ).astype(int)
    # Coiled Spring: 2 consecutive inside value + day 3 VAH breakout + volume
    inside_2d = (df['vp_inside_value'] == 1) & (df['vp_inside_value'].shift(1) == 1)
    coil_breakout = inside_2d.shift(1) & (df['close'] > df['vp_vah']) & (df['rvol'] > 1.3)
    df['vp_coiled_spring'] = coil_breakout.astype(int)
    for i in range(len(df)):
        today_date = df.index[i]
        today_high = df['high'].iloc[i]
        today_low = df['low'].iloc[i]
        today_poc = df['vp_poc'].iloc[i] if not pd.isna(df['vp_poc'].iloc[i]) else None

        # 1. FILTER first: remove historical VPOCs crossed by TODAY's price
        virgin_pocs = [(p, d) for p, d in virgin_pocs
                       if p > today_high or p < today_low]

        # 2. APPEND after: today's new POC survives to tomorrow
        if today_poc is not None and not np.isnan(today_poc):
            virgin_pocs.append((today_poc, today_date))

        # 3. TARGET: nearest untouched VPOC above/below current close
        vp_up = [p for p, _ in virgin_pocs if p > df['close'].iloc[i]]
        vp_dn = [p for p, _ in virgin_pocs if p < df['close'].iloc[i]]
        df.at[df.index[i], 'vp_virgin_poc_up'] = min(vp_up) if vp_up else np.nan
        df.at[df.index[i], 'vp_virgin_poc_down'] = max(vp_dn) if vp_dn else np.nan

    # =====================================================================
    # 做多路径 A: LVN 真空抽吸 (LVN Suction)
    # =====================================================================
    # 条件: 价格突破 VAH + 正上方存在 LVN + 放量 + Acceptance
    above_vah = df['close'] > df['vp_vah']
    has_lvn_up = ~df['vp_lvn_up'].isna()
    lvn_above_price = df['vp_lvn_up'] > df['close']  # LVN 在当前价格上方
    volume_ok = df['rvol'] > 1.2

    lvn_suction_long = above_vah & has_lvn_up & lvn_above_price & volume_ok

    # =====================================================================
    # 做多路径 B: Dalton 80% + SMC Sweep 融合 (Liquidity Sweep at VAL)
    # =====================================================================
    # 废除纯日线 LBF（确认慢、止损大）。融合 SMC 流动性猎杀：
    #   价格在盘中刺穿 VAL（sweep），收盘收回，且伴随真实订单流买盘
    below_val_today = df['low'] < df['vp_val']
    recovered_today = df['close'] > df['vp_val']

    # CVD z-score 接口（订单流确认——如果外部传入了精确 CVD）
    cvd_ok = pd.Series(True, index=df.index)  # 默认放行
    if 'cvd_zscore' in df.columns:
        cvd_ok = df['cvd_zscore'] > 0        # ★ 必须有真实买盘介入

    # 今天假跌破+收回+CVD确认
    lbf_today = below_val_today & recovered_today & cvd_ok

    # 昨天假跌破+收回+CVD确认，今天站稳
    below_val_yesterday = df['low'].shift(1) < df['vp_val']
    recovered_yesterday = df['close'].shift(1) > df['vp_val']
    cvd_ok_yesterday = pd.Series(True, index=df.index)
    if 'cvd_zscore' in df.columns:
        cvd_ok_yesterday = df['cvd_zscore'].shift(1) > 0
    lbf_yesterday = below_val_yesterday & recovered_yesterday & cvd_ok_yesterday & (df['close'] > df['vp_val'])

    # Fix #2: LBF requires macro uptrend (no catching knives in downtrend)
    macro_downtrend = (df['close'] < df['ma20']) & (df['ma20'] < df['ma60'])
    look_below_fail = (lbf_today | lbf_yesterday) & ~macro_downtrend

    # =====================================================================
    # 做空路径 A: Look Above and Fail (假突破 VAH)
    # =====================================================================
    above_vah_yesterday = df['high'].shift(1) > df['vp_vah']
    failed_today = df['close'] < df['vp_vah']
    look_above_fail = above_vah_yesterday & failed_today

    # 做空路径 B: POC 引力回落
    above_poc = df['close'] > df['vp_poc']
    near_poc_bear = (df['close'] - df['vp_poc']) / df['vp_poc'] < 0.03
    poc_rejection = above_poc & near_poc_bear & (df['rvol'] > 1.0)

    # ── Value Acceptance: developing POC must confirm breakout ──
    acceptance_ok = df['vp_dev_poc'] > df['vp_vah'].shift(1)

    # ── IB Filter: breakout must clear Initial Balance High ──
    ib_ok = df['close'] > df['vp_ib_high']
    ib_available = ~df['vp_ib_high'].isna()

    # =====================================================================
    # 做多路径 C: 主动性跳空 (Initiative Gap) — 最高优先级多头
    # =====================================================================
    # 条件: 跳空高开于昨日 VAH 之上 + 收阳（未回补缺口）+ 放量
    yesterday_vah = df['vp_vah'].shift(1)
    initiative_gap = (
        (df['open'] > yesterday_vah) &
        (df['close'] > df['open']) &
        (df['rvol'] > 1.5)
    )
    # ── Exhaustion Gap Veto: trend-end gap chasing killer ──
    roc20 = (df['close'] - df['close'].shift(20)) / (df['close'].shift(20) + EPS) * 100
    ma60 = df['close'].rolling(60).mean()
    exhaustion_gap = (roc20 > 30) | (df['close'] > ma60 * 1.35)
    initiative_gap = initiative_gap & ~exhaustion_gap

    # =====================================================================
    # VA Trend 强制过滤 — 价值下移时禁止做多
    # =====================================================================
    va_lower = df['vp_va_trend'] == 'lower'
    p_shape = df['vp_profile_shape'] == 'P_Shape'
    roc20_val = ((df['close'] - df['close'].shift(20)) /
                 (df['close'].shift(20) + EPS)) * 100
    p_shape_overbought = p_shape & (roc20_val > 15)
    micro_breakout = df['close'] > df['vp_micro_vah']
    in_macro_vacuum = (
        (df['close'] > df['vp_poc']) & (df['close'] < df['vp_vah']) &
        ~df['vp_lvn_up'].isna()
    )
    composite_resonance = micro_breakout & in_macro_vacuum & volume_ok
    poor_val = df['vp_poor_val'] == 1

    # signal synthesis (priority: composite > gap > lvn > lbf)
    signal = pd.Series(0, index=df.index)
    signal[composite_resonance & (signal == 0)] = 1
    signal[initiative_gap & (signal == 0)] = 1
    signal[lvn_suction_long & (signal == 0)] = 1
    signal[look_below_fail & (signal == 0)] = 1
    signal[look_above_fail] = -1
    signal[poc_rejection & (signal == 0)] = -1

    # ── IB Veto: breakout buys must clear Initial Balance High ──
    breakout_paths = (df['signal_path'].isin(['composite_resonance', 'lvn_suction']))
    signal[(signal == 1) & breakout_paths & ib_available & ~ib_ok] = 0

    # ── Acceptance Veto: developing POC must confirm breakout ──
    acceptance_needed = breakout_paths | (df['signal_path'] == 'initiative_gap')
    dev_poc_avail = ~df['vp_dev_poc'].isna()
    signal[(signal == 1) & acceptance_needed & dev_poc_avail & ~acceptance_ok] = 0

    # ── Spike Base Accept: yesterday's spike accepted → +0.20 confidence ──
    spike_accepted = df['vp_spike_accepted'] == 1
    confidence[(signal == 1) & spike_accepted] += 0.20
    # ── Spike Base Reject: yesterday's spike rejected → force bearish signal ──
    signal[df['vp_spike_rejected'] == 1] = -1
    df.loc[df['vp_spike_rejected'] == 1, 'signal_path'] = 'spike_rejection'
    confidence[df['vp_spike_rejected'] == 1] = 0.75

    # ── Time/Volume Divergence Veto: VPOC high but TPOC low = bull trap ──
    tv_div = df['vp_tv_divergence'] == 1
    signal[(signal == 1) & tv_div & breakout_paths] = 0

    # ── Open Drive Archetype gating for initiative_gap ──
    od_type = df['vp_open_drive_type']
    is_od = od_type == 'OD'
    is_otd = od_type == 'OTD'
    is_orr = od_type == 'ORR'
    # OD / OTD: full confidence for gap
    confidence[(signal == 1) & (df['signal_path'] == 'initiative_gap') & (is_od | is_otd)] = 0.95
    # ORR: gap rejected → reverse to bearish
    signal[(signal == 1) & (df['signal_path'] == 'initiative_gap') & is_orr] = -1
    df.loc[(signal == -1) & is_orr, 'signal_path'] = 'gap_rejection'
    confidence[(signal == -1) & is_orr] = 0.75

    # ── Coiled Spring Breakout: 2x inside value + VAH breakout → max confidence ──
    coil_active = df['vp_coiled_spring'] == 1
    signal[coil_active & (signal == 0)] = 1
    df.loc[coil_active & (df['signal_path'] == 'none'), 'signal_path'] = 'coiled_spring'
    confidence[coil_active] = 0.95
    atr14_daily = (df['high'] - df['low']).rolling(14).mean()
    df.loc[coil_active, 'target_price'] = df.loc[coil_active, 'vp_vah'] + atr14_daily[coil_active] * 1.5

    # ── Opening Context Veto: open in balance → ban breakout, only LAF/LBF ──
    in_balance = df['vp_open_in_balance'] == 1
    signal[(signal == 1) & in_balance & breakout_paths] = 0

    # ── IB Width Day Type Filter ──
    wide_day = df['vp_day_type'] == 'wide'
    narrow_day = df['vp_day_type'] == 'narrow'
    # Wide IB: ban ALL breakout buys (range day = fade extremes)
    signal[(signal == 1) & wide_day & breakout_paths] = 0
    signal[(signal == 1) & wide_day & (df['signal_path'] == 'initiative_gap')] = 0
    # Narrow IB: trend day → boost confidence for breakouts
    confidence[(signal != 0) & narrow_day] += 0.15

    # ── Single Prints: delay breakout, set limit at SP zone top ──
    has_sp = df['vp_single_print_zone'].notna()
    for i in df.index[has_sp & (signal == 1) & breakout_paths]:
        sp = df.at[i, 'vp_single_print_zone']
        if sp and df.at[i, 'close'] > sp[1]:  # price above SP zone → gap below
            signal.at[i] = 0  # cancel market buy — wait for pullback to SP top
            df.at[i, 'vp_limit_buy_price'] = sp[1]  # limit order at SP zone upper edge

    # ── Unfinished Auction Veto: flat top → block LAF, flat bottom → block LBF ──
    signal[(signal == -1) & (df['signal_path'] == 'look_above_fail') & (df['vp_unfinished_high'] == 1)] = 0
    signal[(signal == 1) & (df['signal_path'] == 'look_below_fail') & (df['vp_unfinished_low'] == 1)] = 0

    # P-Shape veto: no breakout longs when distribution + overbought
    signal[(signal == 1) & p_shape_overbought & (df['close'] > df['vp_vah'])] = 0

    # EOD Defense: VAH breakout long requires close near bar high (no upper wick)
    above_vah_signal = (signal == 1) & (df['close'] > df['vp_vah'])
    upper_wick_fail = ((df['close'] - df['low']) / (df['high'] - df['low'] + EPS)) < 0.80
    eod_fail = above_vah_signal & upper_wick_fail
    signal[eod_fail] = 0

    # Supply/Demand veto: no longs near trapped supply (overhead resistance)
    near_trapped = pd.Series(False, index=df.index)
    for i in range(len(df)):
        ts = df.at[df.index[i], 'vp_trapped_supply']
        if ts and len(ts) > 0:
            cp = df.at[df.index[i], 'close']
            for sp in ts:
                if abs(cp - sp) / (sp + EPS) < 0.03:  # within 3% of trapped supply
                    near_trapped.iloc[i] = True
                    break
    signal[(signal == 1) & near_trapped] = 0
    # VA Trend veto
    signal[(signal == 1) & va_lower] = 0

    # =====================================================================
    # 置信度
    # =====================================================================
    confidence = pd.Series(0.0, index=df.index)

    confidence[composite_resonance] = 0.95                      # ultimate buy
    confidence[initiative_gap & ~composite_resonance] = 0.90                          # 最高优先级
    confidence[lvn_suction_long & ~initiative_gap] = 0.85
    confidence[look_below_fail & ~lvn_suction_long & ~initiative_gap] = 0.80
    confidence[look_above_fail] = 0.75
    confidence[poc_rejection & ~look_above_fail] = 0.65

    # ── Time-of-Day Filter (intraday liquidity zones) ──
    if df_intraday is not None and not df_intraday.empty and hasattr(df_intraday, 'index'):
        if isinstance(df_intraday.index, pd.DatetimeIndex):
            # Map breakout time to daily bars (last intraday bar time of each day)
            intra_times = df_intraday.index.time
            garbage_time = (intra_times[-1] >= pd.Timestamp('10:30').time()) & \
                           (intra_times[-1] <= pd.Timestamp('13:30').time())
            if garbage_time:
                confidence[signal != 0] = (confidence[signal != 0] - 0.20).clip(0.3, 1)

    # ---- POC Churning 惩罚 ----
    poc_dist_pct = abs(df['close'] - df['vp_poc']) / (df['vp_poc'] + EPS) * 100
    in_churning_zone = poc_dist_pct < 2.0
    confidence[in_churning_zone & (signal != 0)] = (
        confidence[in_churning_zone & (signal != 0)] - 0.20
    ).clip(0.3, 1)

    # Poor VAL penalty: repeated tests without rejection
    confidence[(signal == 1) & poor_val & (df['close'] < df['vp_val'] * 1.02)] = (
        confidence[(signal == 1) & poor_val & (df['close'] < df['vp_val'] * 1.02)] - 0.10
    ).clip(0.3, 1)

    # ---- 放量确认加分 ----
    high_volume = df['rvol'] > 2.0
    confidence[(signal != 0) & high_volume] = (
        confidence[(signal != 0) & high_volume] + 0.05
    ).clip(0, 1)

    # ---- VA Higher 趋势加分 ----
    va_higher_mask = df['vp_va_trend'] == 'higher'
    confidence[(signal == 1) & va_higher_mask] = (
        confidence[(signal == 1) & va_higher_mask] + 0.05
    ).clip(0, 1)

    # ---- Narrow VA 弹簧释放加分（压缩弹簧的瞬间爆发！） ----
    # 废除旧版"宽VA加分"——宽阔价值区引力极强，极难突破。
    # 窄VA = 价值区极度压缩 = 多空双方被挤压到极限 = 方向选择在即
    avg_va_width = df['vp_va_width'].rolling(20).mean()
    narrow_va = df['vp_va_width'] < avg_va_width * 0.6
    spring_signal = (signal == 1) & narrow_va & (
        df['signal_path'].isin(['lvn_suction', 'initiative_gap']) if 'signal_path' in df.columns
        else pd.Series(True, index=df.index)
    )
    confidence[spring_signal] = (confidence[spring_signal] + 0.15).clip(0, 1)

    # ---- Trend Gate: 大盘空头时 VP 只能当地图，不能独立开仓 ----
    df['ma60'] = df['close'].rolling(60).mean()
    bear_market = df['ma20'] < df['ma60']
    signal[(signal == 1) & bear_market] = 0

    # ===== 天量派发熔断 (Climax Volume Veto) =====
    # 放量突破是好事，但天量（RVOL > 4.5x）是灾难性派发
    # 在所有做多路径中，天量突破 VAH 的信号清零置信度
    climax_volume = df['rvol'] > 4.5
    climax_at_vah = climax_volume & (signal == 1) & (
        (df['close'] > df['vp_vah']) |
        (df['signal_path'].isin(['lvn_suction', 'initiative_gap'])
         if 'signal_path' in df.columns else pd.Series(False, index=df.index))
    )
    signal[climax_at_vah] = 0  # ★ 天量派发 → 强制否决

    # ===== 结构背驰过滤器 (Momentum Divergence Veto) =====
    # 价格创新高但动量峰值递减 = 强弩之末 → 否决 VAH 突破
        # ===== 结构背驰过滤器 (Momentum Divergence Veto) =====
    # 价格创 20 日新高但 ROC12 动量却低于前高时的动量 → 顶背离
    highest_20 = df['high'].rolling(20).max().shift(1)
    new_high = df['close'] > highest_20
    roc12_raw = (df['close'] - df['close'].shift(12)) / (df['close'].shift(12) + EPS) * 100

    # 追踪 ROC12 在每次创 20 日新高时的峰值
    roc_peak = roc12_raw.copy()
    for i in range(1, len(df)):
        if new_high.iloc[i] and roc12_raw.iloc[i] < roc_peak.iloc[i - 1] * 0.80:
            roc_peak.iloc[i] = roc_peak.iloc[i - 1]
        elif new_high.iloc[i]:
            roc_peak.iloc[i] = roc12_raw.iloc[i]
        else:
            roc_peak.iloc[i] = roc_peak.iloc[i - 1]

    momentum_divergence = new_high & (roc12_raw.abs() < roc_peak.shift(1).abs() * 0.80)

    signal[(signal == 1) & momentum_divergence & (df['close'] > df['vp_vah'])] = 0

    # ===== Fix 1: Liquidity Veto — reject dead-volume stocks =====
    vol_ma5 = df['volume'].rolling(5).mean()
    vol_ma120 = df['volume'].rolling(120).mean()
    illiquid = (df['volume'] < vol_ma120 * 0.5) | (vol_ma5 < vol_ma120 * 0.3)
    illiquid_signal = (signal == 1) & illiquid
    signal[illiquid_signal] = 0
    confidence[illiquid_signal] = 0.0
    df.loc[illiquid_signal, 'signal_path'] = 'illiquid_noise'

    # ===== EOD 收盘形态严控 (Close Conviction Lock) =====
    close_conviction = (df['close'] - df['low']) / (df['high'] - df['low'] + EPS)
    eod_fail = (signal == 1) & (close_conviction < 0.60)
    signal[eod_fail] = 0

    # =====================================================================
    # 先分配 signal + confidence + signal_path
    # =====================================================================
    df['signal'] = signal.astype(int)
    df['confidence'] = confidence
    df['direction'] = signal.map({1: 'bullish', -1: 'bearish', 0: 'neutral'})
    df['signal_path'] = 'none'
    df.loc[composite_resonance, 'signal_path'] = 'composite_resonance'
    df.loc[initiative_gap, 'signal_path'] = 'initiative_gap'
    df.loc[lvn_suction_long & (df['signal_path'] == 'none'), 'signal_path'] = 'lvn_suction'
    df.loc[look_below_fail & (df['signal_path'] == 'none'), 'signal_path'] = 'look_below_fail'
    df.loc[look_above_fail, 'signal_path'] = 'look_above_fail'
    df.loc[poc_rejection & (df['signal_path'] == 'none'), 'signal_path'] = 'poc_rejection'

    # ===== Fix 2: Price Discovery — new highs + no overhead → let profits run =====
    highest_120 = df['high'].rolling(120).max()
    in_discovery = (df['close'] > highest_120.shift(1)) & df['vp_lvn_up'].isna() & df['vp_virgin_poc_up'].isna()
    discovery_signal = (df['signal'] == 1) & in_discovery
    df.loc[discovery_signal, 'target_price'] = np.nan
    df.loc[discovery_signal, 'signal_path'] = df.loc[discovery_signal, 'signal_path'] + '_discovery'

    # ===== Fix 3: Limit-Up Execution Filter → cancel market buy, defer to VAH limit =====
    prev_close = df['close'].shift(1).fillna(df['open'])
    pct_change_lu = (df['close'] - prev_close) / (prev_close + EPS) * 100
    is_limit_up = (df['close'] == df['high']) & (pct_change_lu > 9.5)
    limit_up_signal = (df['signal'] == 1) & is_limit_up
    df.loc[limit_up_signal, 'vp_limit_buy_price'] = df.loc[limit_up_signal, 'vp_vah']
    df.loc[limit_up_signal, 'signal'] = 0
    df.loc[limit_up_signal, 'direction'] = 'neutral'
    df.loc[limit_up_signal, 'signal_path'] = df.loc[limit_up_signal, 'signal_path'] + '_limit_pending'

    # =====================================================================
    # 结构化止损与止盈 — Virgin POC override
    # =====================================================================
    df['stop_loss'] = np.nan
    df['target_price'] = np.nan

    # ── Virgin POC: override targets with nearest untouched POC ──
    has_vpoc_up = ~df['vp_virgin_poc_up'].isna()
    has_vpoc_dn = ~df['vp_virgin_poc_down'].isna()
    # ── AVWAP Iron Wall: target near AVWAP +2SD → set take-profit 0.5% below ──
    for pat in ['lvn_suction', 'initiative_gap', 'composite_resonance', 'coiled_spring']:
        pat_mask = (signal == 1) & (df['signal_path'] == pat)
        aw_upper = df.loc[pat_mask, 'vp_avwap_upper']
        tp_val = df.loc[pat_mask, 'target_price']
        # If target is within AVWAP +1.5SD to +2.5SD range → Iron Wall
        iron_wall = pat_mask & tp_val.notna() & aw_upper.notna() & \
                    (tp_val >= aw_upper * 0.85) & (tp_val <= aw_upper * 1.10)
        df.loc[iron_wall, 'target_price'] = tp_val[iron_wall] * 0.995  # 0.5% below wall
        df.loc[iron_wall, 'target_price'] = df.loc[iron_wall, 'target_price'].clip(
            lower=df.loc[iron_wall, 'close'] * 1.01)  # floor: at least 1% above entry

    # Virgin POC above → magnetic target (price gets sucked upward to fill the gap)
    df.loc[(signal == 1) & has_vpoc_up, 'target_price'] = df.loc[(signal == 1) & has_vpoc_up, 'vp_virgin_poc_up']
    # Virgin POC below LBF → set stop just below it
    lbf_vpoc_dn = has_vpoc_dn & (df['signal_path'] == 'look_below_fail')
    df.loc[(signal == 1) & lbf_vpoc_dn, 'stop_loss'] = df.loc[(signal == 1) & lbf_vpoc_dn, 'vp_virgin_poc_down'] * 0.995

    # -- 主动性跳空 (initiative_gap): SL = 当天 low（缺口下沿） --
    gap_mask = df['signal_path'] == 'initiative_gap'
    df.loc[gap_mask, 'stop_loss'] = df.loc[gap_mask, 'low']
    has_lvn_gap = ~df.loc[gap_mask, 'vp_lvn_up'].isna()
    df.loc[gap_mask & has_lvn_gap, 'target_price'] = df.loc[gap_mask & has_lvn_gap, 'vp_lvn_up']
    df.loc[gap_mask & ~has_lvn_gap, 'target_price'] = (
        df.loc[gap_mask & ~has_lvn_gap, 'vp_vah'] +
        df.loc[gap_mask & ~has_lvn_gap, 'vp_vah'] *
        df.loc[gap_mask & ~has_lvn_gap, 'vp_va_width'] / 100
    )

    # -- Dalton 80% + Sweep (LBF): SL = low * 0.995 (极紧！有 CVD 护航) --
    lbf_mask = df['signal_path'] == 'look_below_fail'
    df.loc[lbf_mask, 'stop_loss'] = df.loc[lbf_mask, 'low'] * 0.995
    df.loc[lbf_mask, 'target_price'] = df.loc[lbf_mask, 'vp_vah']

    # -- LVN 真空抽吸: SL = VAH * 0.98, TP = LVN_Up --
    lvn_mask = df['signal_path'] == 'lvn_suction'
    df.loc[lvn_mask, 'stop_loss'] = df.loc[lvn_mask, 'vp_vah'] * 0.98
    has_lvn_tp = ~df.loc[lvn_mask, 'vp_lvn_up'].isna()
    df.loc[lvn_mask & has_lvn_tp, 'target_price'] = df.loc[lvn_mask & has_lvn_tp, 'vp_lvn_up']
    df.loc[lvn_mask & ~has_lvn_tp, 'target_price'] = (
        df.loc[lvn_mask & ~has_lvn_tp, 'vp_vah'] +
        df.loc[lvn_mask & ~has_lvn_tp, 'vp_vah'] *
        df.loc[lvn_mask & ~has_lvn_tp, 'vp_va_width'] / 100
    )

    # -- Look Above & Fail (做空): SL = VAH * 1.02, TP = VAL --
    laf_mask = df['signal_path'] == 'look_above_fail'
    df.loc[laf_mask, 'stop_loss'] = df.loc[laf_mask, 'vp_vah'] * 1.02
    df.loc[laf_mask, 'target_price'] = df.loc[laf_mask, 'vp_val']

    # -- POC Rejection (做空): SL = POC * 1.01, TP = VAL --
    poc_s_mask = df['signal_path'] == 'poc_rejection'
    df.loc[poc_s_mask, 'stop_loss'] = df.loc[poc_s_mask, 'vp_poc'] * 1.01
    df.loc[poc_s_mask, 'target_price'] = df.loc[poc_s_mask, 'vp_val']

    # ===== Fix 3: Dual-Track Stop Loss — close-confirmed soft + intraday hard =====
    df['hard_stop_loss'] = np.nan
    has_sl = df['stop_loss'].notna()
    # Hard stop = 4% below soft stop (extreme survival space)
    df.loc[has_sl, 'hard_stop_loss'] = df.loc[has_sl, 'stop_loss'] * 0.96
    # For LBF signals: even tighter — hard stop = 2% below (CVD-confirmed, trust the sweep)
    lbf_rows = has_sl & (df['signal_path'].str.contains('look_below_fail', na=False))
    df.loc[lbf_rows, 'hard_stop_loss'] = df.loc[lbf_rows, 'stop_loss'] * 0.98

    # ===== Fix 1: Hard Risk-Reward Veto — never take negative expectancy trades =====
    has_both = df['target_price'].notna() & df['stop_loss'].notna()
    long_with_targets = (df['signal'] == 1) & has_both
    df['rr_ratio'] = (df['target_price'] - df['close']) / (df['close'] - df['stop_loss'] + EPS)
    poor_rr = long_with_targets & (df['rr_ratio'] < 2.0)
    df.loc[poor_rr, 'signal'] = 0
    df.loc[poor_rr, 'direction'] = 'neutral'
    df.loc[poor_rr, 'confidence'] = 0.0
    df.loc[poor_rr, 'signal_path'] = 'poor_reward_risk'
    df.loc[poor_rr, 'target_price'] = np.nan
    df.loc[poor_rr, 'stop_loss'] = np.nan

    return df


# =============================================================================
# C. School-compatible interface
# =============================================================================

def compute_volume_profile_signal(
    df_daily: pd.DataFrame,
    df_hourly: Optional[pd.DataFrame] = None,
) -> Optional[Dict[str, Any]]:
    """Volume Profile signal — expert_ensemble interface."""
    if df_daily is None or df_daily.empty or len(df_daily) < 70:
        return None

    try:
        result = generate_volume_profile_signals(df_daily, df_intraday=df_hourly)
        last = result.iloc[-1]

        metadata = {
            'poc': float(last['vp_poc']) if not pd.isna(last['vp_poc']) else 0,
            'vah': float(last['vp_vah']) if not pd.isna(last['vp_vah']) else 0,
            'val': float(last['vp_val']) if not pd.isna(last['vp_val']) else 0,
            'lvn_up': float(last['vp_lvn_up']) if not pd.isna(last['vp_lvn_up']) else None,
            'lvn_down': float(last['vp_lvn_down']) if not pd.isna(last['vp_lvn_down']) else None,
            'va_width_pct': float(last['vp_va_width']) if not pd.isna(last['vp_va_width']) else 0,
            'va_trend': str(last['vp_va_trend']) if 'vp_va_trend' in last.index else 'neutral',
            'rvol': float(last['rvol']),
            'signal_path': str(last['signal_path']) if 'signal_path' in last.index else 'none',
            'stop_loss': float(last['stop_loss']) if not pd.isna(last.get('stop_loss')) else None,
            'hard_stop_loss': float(last['hard_stop_loss']) if not pd.isna(last.get('hard_stop_loss')) else None,
            'target_price': float(last['target_price']) if not pd.isna(last.get('target_price')) else None,
            'lvn_time_stop_days': 3 if last.get('signal_path') == 'lvn_suction' else 0,
            'coiled_spring': int(last.get('vp_coiled_spring', 0)),
            'rr_ratio': float(last.get('rr_ratio', 0)) if not pd.isna(last.get('rr_ratio', 0)) else 0,
            'limit_buy_price': float(last['vp_limit_buy_price']) if not pd.isna(last.get('vp_limit_buy_price')) else None,
            'price_discovery': '_discovery' in str(last.get('signal_path', '')),
        }

        if last['signal'] == 0:
            return {'signal': 'neutral', 'confidence': 0.0, 'metadata': metadata}

        return {
            'signal': 'bullish' if last['signal'] == 1 else 'bearish',
            'confidence': float(last['confidence']),
            'metadata': metadata,
        }
    except Exception:
        return None


# =============================================================================
# Quick test
# =============================================================================

if __name__ == '__main__':
    import sys; sys.path.insert(0, '.')
    from data_loader import get_daily_kline
    df = get_daily_kline('000012', days=300)
    if df is not None and not df.empty:
        result = generate_volume_profile_signals(df)
        last = result.iloc[-1]
        print("=" * 64)
        print("  Pure Volume Profile — TPO + LVN + Dalton")
        print("=" * 64)
        print(f"\n  [Latest] Date:  {result.index[-1]}")
        print(f"  [Latest] Close: {last['close']:.2f}")
        print(f"\n  -- Volume Profile --")
        print(f"  POC:            {last['vp_poc']:.2f}")
        print(f"  VAH:            {last['vp_vah']:.2f}")
        print(f"  VAL:            {last['vp_val']:.2f}")
        print(f"  VA Width:       {last['vp_va_width']:.1f}%")
        print(f"  LVN Up:         {last['vp_lvn_up'] if not pd.isna(last['vp_lvn_up']) else 'None'}")
        print(f"  LVN Down:       {last['vp_lvn_down'] if not pd.isna(last['vp_lvn_down']) else 'None'}")
        print(f"  VA Trend:       {last['vp_va_trend']}")
        print(f"\n  -- Signal --")
        print(f"  Signal:         {last['signal']} ({last['direction']})")
        print(f"  Path:           {last['signal_path']}")
        print(f"  Confidence:     {last['confidence']:.2%}")
        sl_val = last.get('stop_loss')
        tp_val = last.get('target_price')
        sl_str = f'{sl_val:.2f}' if sl_val is not None and not pd.isna(sl_val) else 'None'
        tp_str = f'{tp_val:.2f}' if tp_val is not None and not pd.isna(tp_val) else 'None'
        print(f"  Stop Loss:      {sl_str}")
        print(f"  Target:         {tp_str}")
        print(f"  RVOL:           {last['rvol']:.1f}x")

        n_bull = (result['signal'] == 1).sum()
        n_bear = (result['signal'] == -1).sum()
        n_neutral = (result['signal'] == 0).sum()
        print(f"\n  -- Distribution ({len(result)} bars) --")
        print(f"  LONG:    {n_bull:4d}  ({n_bull/len(result)*100:5.1f}%)")
        print(f"  SHORT:   {n_bear:4d}  ({n_bear/len(result)*100:5.1f}%)")
        print(f"  NEUTRAL: {n_neutral:4d}  ({n_neutral/len(result)*100:5.1f}%)")

        paths = result[result['signal'] != 0]['signal_path'].value_counts().to_dict()
        print(f"\n  Paths: {paths}")

        recent = result[result['signal'] != 0].tail(5)
        if len(recent) > 0:
            print(f"\n  -- Last 5 Signals --")
            for idx, row in recent.iterrows():
                print(f"  {idx.date()}  {row['direction']:>8s}  {row['signal_path']:>16s}  "
                      f"conf={row['confidence']:.1%}  c={row['close']:.2f}  "
                      f"poc={row['vp_poc']:.2f}")
        print()
    else:
        print("No data loaded")
