#!/usr/bin/env python
# orderflow_strategy.py
"""
Wyckoff 2.0 宏观订单流与筹码分布策略
=======================================

核心重构（2025-06）— 彻底废除旧版三大缺陷：
  1. 用日线开收盘价强行计算微观 CVD → 失真严重，现改用 K线内部 Delta 近似
  2. 无限累加 VWAP → 无意义，现改用 锚定天量柱 AVWAP (Smart Money 真实成本线)
  3. 缺失 Volume Profile 筹码分布 → 现引入 滚动 60 日 POC（筹码控制点）

新架构四大支柱：
  A. Rolling Volume Profile POC — 过去 60 日筹码密集区（机构成本峰）
  B. Anchored VWAP (AVWAP) — 锚定 60 日内天量柱，主力真实成本线
  C. K线内部 Delta CVD — buy_pct/sell_pct 近似日内买卖盘，20 日 Z-Score
  D. 突破/吸收确认信号 — 拒绝左侧接刀，只在突破 POC/AVWAP + CVD 吃货时入场

References:
  - Weis & Devilliers (2016). Wyckoff 2.0: Structures, Volume Profile and Order Flow
  - Dalton, J. (2007). Markets in Profile
  - Steidlmayer, P. (2002). Steidlmayer on Markets
  - Bogomazov & Khavr (2021). Anchored VWAP in High-Volume Nodes
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import date

EPS = 1e-10  # 全局浮点安全常量


# =============================================================================
# A. Rolling Volume Profile — 筹码分布 POC（控制点）
# =============================================================================

def compute_volume_profile_poc(
    df: pd.DataFrame,
    window: int = 60,
    bins: int = 20,
    price_col: str = 'close',
) -> pd.Series:
    """
    Rolling Volume Profile — TPO 区间均摊版（消灭单点堆积导致的虚假 POC）。

    旧版致命 Bug：每天 100% Volume 堆积在 typical_price 一个点上。
    → 一根振幅 10% 的放量 K 线只贡献给一个 bin → POC 剧烈跳动，不可信。

    重构算法（TPO Approximation — 区间均摊）：
      1. 取过去 window 天的最高价 H_max 和最低价 L_min
      2. 将 [L_min, H_max] 等分为 bins 个价格区间
      3. 遍历每一天 K 线：
         a) 找到该 K 线的 low 到 high 跨越了哪些 bin
         b) 将当天 volume 均匀分配到这些 bin 上（volume / n_bins_spanned）
         c) 核心逻辑：只有价格真正「穿越」过的区间才算筹码堆积
      4. 累积 Volume 最大的区间中点 → 平滑的、真实的机构筹码峰 POC

    这对 A 股尤其重要：A 股日振幅大，单点堆积会把太多 noise 误判为 POC。

    Args:
        df: DataFrame with columns 'high', 'low', 'close', 'volume'
        window: 滚动窗口大小 (默认 60 个交易日)
        bins: 价格区间划分数 (默认 20)

    Returns:
        pd.Series: 每个交易日对应的 TPO-smoothed POC 值
    """
    if df is None or df.empty or len(df) < window:
        return pd.Series(np.nan, index=df.index if df is not None else [])

    df = df.copy()
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    volume = df['volume'].values
    typical_price = (high + low + close) / 3.0

    n = len(df)
    poc_values = np.full(n, np.nan)

    for i in range(window - 1, n):
        start = i - window + 1
        end = i + 1

        h_max = np.max(high[start:end])
        l_min = np.min(low[start:end])

        if h_max <= l_min:
            poc_values[i] = typical_price[i]
            continue

        bin_edges = np.linspace(l_min, h_max, bins + 1)
        bin_volumes = np.zeros(bins)

        for j in range(start, end):
            bar_low = low[j]
            bar_high = high[j]
            bar_vol = volume[j]

            # 找到 K 线 low 和 high 跨越的 bin 索引范围
            if bar_low >= bin_edges[-1]:
                # K线整体在所有 bin 之上 → 全部分配给最后一个 bin
                bin_volumes[-1] += bar_vol
                continue
            if bar_high <= bin_edges[0]:
                bin_volumes[0] += bar_vol
                continue

            idx_low = np.searchsorted(bin_edges, bar_low, side='right') - 1
            idx_low = max(0, min(idx_low, bins - 1))
            idx_high = np.searchsorted(bin_edges, bar_high, side='right') - 1
            idx_high = max(0, min(idx_high, bins - 1))

            # 跨越的 bin 数量
            n_spanned = idx_high - idx_low + 1
            if n_spanned <= 0:
                # 退化：单点分配
                tp = typical_price[j]
                if tp <= bin_edges[0]:
                    idx = 0
                elif tp >= bin_edges[-1]:
                    idx = bins - 1
                else:
                    idx = np.searchsorted(bin_edges, tp, side='right') - 1
                    idx = min(idx, bins - 1)
                bin_volumes[idx] += bar_vol
            else:
                # 区间均摊：Volume 均匀分配到跨越的所有 bin
                vol_per_bin = bar_vol / n_spanned
                for k in range(idx_low, idx_high + 1):
                    bin_volumes[k] += vol_per_bin

        # POC = 累积 Volume 最大区间的中点
        max_idx = np.argmax(bin_volumes)
        poc_values[i] = (bin_edges[max_idx] + bin_edges[max_idx + 1]) / 2.0

    return pd.Series(poc_values, index=df.index, name='poc_60')


def compute_volume_profile_metrics(
    df: pd.DataFrame,
    window: int = 60,
    bins: int = 20,
) -> pd.DataFrame:
    """
    扩展 Volume Profile — 除 POC 外，还计算：
      - VA_H (Value Area High): 覆盖 70% 成交量的价格上界
      - VA_L (Value Area Low):  覆盖 70% 成交量的价格下界
      - poc_rank: POC 在当前价格中的相对位置 (0=底部, 1=顶部)
      - profile_skew: 筹码分布偏度 (正=上方筹码多, 负=下方筹码多)

    Returns:
        DataFrame with columns: poc_60, va_high, va_low, poc_rank, profile_skew
    """
    if df is None or df.empty or len(df) < window:
        return pd.DataFrame(index=df.index if df is not None else [])

    df = df.copy()
    high = df['high'].values
    low = df['low'].values
    volume = df['volume'].values
    typical_price = (high + low + df['close'].values) / 3.0

    n = len(df)
    result = pd.DataFrame(index=df.index)
    result['poc_60'] = np.nan
    result['poc_10'] = np.nan       # 战术级短期筹码峰
    result['va_high'] = np.nan
    result['va_low'] = np.nan
    result['poc_rank'] = np.nan
    result['profile_skew'] = np.nan

    for i in range(window - 1, n):
        start = i - window + 1
        end = i + 1

        h_max = np.max(high[start:end])
        l_min = np.min(low[start:end])

        if h_max <= l_min:
            continue

        bin_edges = np.linspace(l_min, h_max, bins + 1)
        bin_volumes = np.zeros(bins)

        for j in range(start, end):
            bar_low = low[j]
            bar_high = high[j]
            bar_vol = volume[j]
            tp = typical_price[j]

            # TPO 区间均摊
            if bar_low >= bin_edges[-1]:
                bin_volumes[-1] += bar_vol
                continue
            if bar_high <= bin_edges[0]:
                bin_volumes[0] += bar_vol
                continue

            idx_low = np.searchsorted(bin_edges, bar_low, side='right') - 1
            idx_low = max(0, min(idx_low, bins - 1))
            idx_high = np.searchsorted(bin_edges, bar_high, side='right') - 1
            idx_high = max(0, min(idx_high, bins - 1))

            n_spanned = idx_high - idx_low + 1
            if n_spanned <= 0:
                if tp <= bin_edges[0]:
                    idx = 0
                elif tp >= bin_edges[-1]:
                    idx = bins - 1
                else:
                    idx = np.searchsorted(bin_edges, tp, side='right') - 1
                    idx = min(idx, bins - 1)
                bin_volumes[idx] += bar_vol
            else:
                vol_per_bin = bar_vol / n_spanned
                for k in range(idx_low, idx_high + 1):
                    bin_volumes[k] += vol_per_bin

        total_vol = bin_volumes.sum()
        if total_vol <= 0:
            continue

        # POC (60-day)
        max_idx = np.argmax(bin_volumes)
        poc = (bin_edges[max_idx] + bin_edges[max_idx + 1]) / 2.0
        result.loc[result.index[i], 'poc_60'] = poc

        # ---- 战术级 10 日 POC（微观筹码峰） ----
        # 60 日 POC 对短线突破太迟钝。10 日 POC 捕捉近期资金堆积，
        # 用于短线突破确认和替代急速拉升行情中失真的 60 日 POC。
        start_10 = max(0, i - 10 + 1)
        end_10 = i + 1
        h_max_10 = np.max(high[start_10:end_10])
        l_min_10 = np.min(low[start_10:end_10])
        if h_max_10 > l_min_10:
            bin_edges_10 = np.linspace(l_min_10, h_max_10, 10 + 1)
            bin_vol_10 = np.zeros(10)
            for j in range(start_10, end_10):
                bar_l = low[j]; bar_h = high[j]; bar_v = volume[j]
                if bar_l >= bin_edges_10[-1]:
                    bin_vol_10[-1] += bar_v; continue
                if bar_h <= bin_edges_10[0]:
                    bin_vol_10[0] += bar_v; continue
                il_10 = max(0, min(9, np.searchsorted(bin_edges_10, bar_l, side='right') - 1))
                ih_10 = max(0, min(9, np.searchsorted(bin_edges_10, bar_h, side='right') - 1))
                n_sp = ih_10 - il_10 + 1
                if n_sp <= 0:
                    tp = typical_price[j]
                    if tp <= bin_edges_10[0]: idx_t = 0
                    elif tp >= bin_edges_10[-1]: idx_t = 9
                    else: idx_t = min(9, np.searchsorted(bin_edges_10, tp, side='right') - 1)
                    bin_vol_10[idx_t] += bar_v
                else:
                    vpb = bar_v / n_sp
                    for k in range(il_10, ih_10 + 1):
                        bin_vol_10[k] += vpb
            max_idx_10 = np.argmax(bin_vol_10)
            result.loc[result.index[i], 'poc_10'] = (bin_edges_10[max_idx_10] + bin_edges_10[max_idx_10 + 1]) / 2.0

        # Value Area (70%)
        sorted_idx = np.argsort(bin_volumes)[::-1]  # 从大到小
        cum_vol = 0
        va_bins = []
        for idx_s in sorted_idx:
            cum_vol += bin_volumes[idx_s]
            va_bins.append(idx_s)
            if cum_vol >= total_vol * 0.70:
                break

        va_min_bin = min(va_bins)
        va_max_bin = max(va_bins)
        result.loc[result.index[i], 'va_high'] = (bin_edges[va_max_bin] + bin_edges[va_max_bin + 1]) / 2.0
        result.loc[result.index[i], 'va_low'] = (bin_edges[va_min_bin] + bin_edges[va_min_bin + 1]) / 2.0

        # POC rank: POC 在价格范围中的相对位置 (0 = 底部, 1 = 顶部)
        result.loc[result.index[i], 'poc_rank'] = (poc - l_min) / (h_max - l_min + EPS)

        # Profile skew: 筹码分布偏度
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        weighted_mean = np.sum(bin_centers * bin_volumes) / total_vol
        weighted_var = np.sum(bin_volumes * (bin_centers - weighted_mean) ** 2) / total_vol
        weighted_std = np.sqrt(weighted_var + EPS)
        weighted_skew = np.sum(bin_volumes * ((bin_centers - weighted_mean) / weighted_std) ** 3) / total_vol
        result.loc[result.index[i], 'profile_skew'] = weighted_skew

    return result


# =============================================================================
# B. Anchored VWAP — 动态锚定天量柱（Smart Money 真实成本线）
# =============================================================================

def compute_anchored_vwap(
    df: pd.DataFrame,
    window: int = 60,
    volume_col: str = 'volume',
) -> pd.Series:
    """
    Anchored VWAP — 锚定持久化版（杜绝 60 日窗口滑动导致的成本线断层瞬移）。

    状态机逻辑（取代旧版每 bar 重新在 window 内找天量）：
      1. 初始化：在第一个 window 天内找到天量柱，设为「当前锚点」
      2. 每日迭代：
         a) 若当日成交量 > 当前锚点的成交量 → 发生更大级别天量，更新锚点
         b) 否则锚点保持不变（即使旧锚点已移出 60 日窗口）
      3. 从锚点开始累加：AVWAP = cumsum(P*V) / cumsum(V)

    这解决了旧版的核心 bug：
      - 旧版：第 61 天 window 滑过天量日 → 锚点突然跳到另一天 → AVWAP 断崖跳变
      - 新版：锚点一旦确立就永久存在，直到被更大的量级取代

    主力成本线的物理意义：
      - 天量柱 = 主力在当前市场周期中最大规模建仓/换手的标志
      - 这个成本线不应该因为"日历窗口滑动"就不存在了
      - 只有更大的换手事件（更大量）才能重新定义主力真实成本

    Args:
        df: DataFrame with 'high', 'low', 'close', 'volume' columns
        window: 初始天量发现窗口 (默认 60 天)
        volume_col: 成交量列名

    Returns:
        pd.Series: 每个交易日对应的 AVWAP 值（前 window-1 天为 NaN）
    """
    if df is None or df.empty or len(df) < window:
        return pd.Series(np.nan, index=df.index if df is not None else [])

    df = df.copy()
    n = len(df)
    typical_price = (df['high'].values + df['low'].values + df['close'].values) / 3.0
    vol = df[volume_col].values

    avwap_values = np.full(n, np.nan)

    # ---- 状态机：持久化锚点 ----
    anchor_idx = -1      # 当前锚点索引 (-1 = 未初始化)
    anchor_vol = -1.0    # 当前锚点的成交量

    for i in range(window - 1, n):
        # Step a: 检查是否需要更新锚点
        # 条件：当日成交量 > 当前锚点成交量（包括初始化场景）
        if vol[i] > anchor_vol:
            anchor_idx = i
            anchor_vol = vol[i]

        # Step b: 从锚点累加到当前 bar
        seg_tp = typical_price[anchor_idx:i + 1]
        seg_vol = vol[anchor_idx:i + 1]

        if seg_vol.sum() <= 0:
            continue

        avwap_values[i] = np.sum(seg_tp * seg_vol) / np.sum(seg_vol)

    return pd.Series(avwap_values, index=df.index, name='avwap_smart_money')


def compute_avwap_distance(
    df: pd.DataFrame,
    avwap: pd.Series,
    atr: pd.Series,
) -> pd.Series:
    """
    计算价格与 AVWAP 的标准化距离（以 ATR 为单位），用于衡量偏离程度。

    Returns:
        pd.Series: avwap_dev_atr = (close - AVWAP) / ATR
    """
    return (df['close'] - avwap) / (atr + EPS)


# =============================================================================
# B2. Liquidity Sweep — 猎杀流动性（SMC 核心微观结构）
# =============================================================================

def detect_liquidity_sweep(
    df: pd.DataFrame,
    swing_lookback: int = 20,
    cvd_zscore: pd.Series = None,
) -> pd.DataFrame:
    """
    流动性猎杀 (Liquidity Sweep) 检测 — SMC (Smart Money Concept) 核心。

    聪敏资金的典型操作：
      1. 砸穿关键支撑位（前低），触发散户止损盘
      2. 在低位用限价单被动吸收 (Absorb) 这些流动性
      3. 收盘价收回支撑位上方 → 假跌破确认
      4. 然后拉升

    检测逻辑：
      swing_low_20  = df['low'].rolling(20).min().shift(1)   # 前 20 日最低点
      is_sweep_long = (low < swing_low_20) & (close > swing_low_20)  # 假跌破+收回
      sweep_confirmed = is_sweep_long & (cvd_zscore > 0)    # 主动买单在吃货

    还检测：
      swing_high_20 = df['high'].rolling(20).max().shift(1)  # 前 20 日最高点
      is_sweep_short = (high > swing_high_20) & (close < swing_high_20)  # 假突破+回落

    返回:
      DataFrame with columns:
        swing_low_20, swing_high_20,
        is_sweep_long, is_sweep_short,
        sweep_long_confirmed, sweep_short_confirmed,
        sweep_long_strength, sweep_short_strength
    """
    result = pd.DataFrame(index=df.index)

    result['swing_low_20'] = df['low'].rolling(swing_lookback).min().shift(1)
    result['swing_high_20'] = df['high'].rolling(swing_lookback).max().shift(1)

    # 假跌破 + 收盘收回
    result['is_sweep_long'] = (
        (df['low'] < result['swing_low_20']) &
        (df['close'] > result['swing_low_20'])
    ).astype(int)

    # 假突破 + 收盘回落
    result['is_sweep_short'] = (
        (df['high'] > result['swing_high_20']) &
        (df['close'] < result['swing_high_20'])
    ).astype(int)

    # CVD 确认：扫止损 + 真实买盘在吃货/出货
    if cvd_zscore is not None:
        result['sweep_long_confirmed'] = (
            (result['is_sweep_long'] == 1) & (cvd_zscore > 0)
        ).astype(int)
        result['sweep_short_confirmed'] = (
            (result['is_sweep_short'] == 1) & (cvd_zscore < 0)
        ).astype(int)
    else:
        result['sweep_long_confirmed'] = result['is_sweep_long']
        result['sweep_short_confirmed'] = result['is_sweep_short']

    # Sweep 强度：收盘价收回支撑/阻力上方的百分比
    result['sweep_long_strength'] = np.where(
        result['is_sweep_long'] == 1,
        (df['close'] - result['swing_low_20']) / (result['swing_low_20'] + EPS),
        0.0
    )
    result['sweep_short_strength'] = np.where(
        result['is_sweep_short'] == 1,
        (result['swing_high_20'] - df['close']) / (result['swing_high_20'] + EPS),
        0.0
    )

    return result


# =============================================================================
# B3. Fair Value Gap — 合理价值失衡区（ICT/SMC 核心概念）
# =============================================================================

def detect_fvg_zones(
    df: pd.DataFrame,
    fvg_lookback: int = 60,
) -> pd.DataFrame:
    """
    Fair Value Gap (FVG) / Imbalance — 买卖失衡的真空区。

    ICT (Inner Circle Trader) 核心概念：
      - 当价格单方向大幅跳跃时（low > high.shift(2) 或 high < low.shift(2)），
        跳过的价格区间没有足够的双向成交，形成「失衡区」
      - 价格有强烈的「回补引力」——会回到失衡区测试支撑/阻力
      - 回踩失衡区 + 守住 = 高胜率入场点

    看涨 FVG (Bullish Imbalance)：
      fvg_bull = today.low > high.shift(2)
      → 过去 2 根 K 线的高点被今天跳空越过
      → 形成未被回补的多头真空区（支撑区）
      → 支撑位 = high.shift(2)，阻力位 = today.low

    看跌 FVG (Bearish Imbalance)：
      fvg_bear = today.high < low.shift(2)
      → 形成空头真空区（阻力区）

    动态追踪：
      - 记录最近一次 fvg_bull 和 fvg_bear
      - forward-fill 支撑/阻力位
      - 当价格回踩进入 FVG 区域时，触发回补信号

    Returns:
      DataFrame with columns:
        fvg_bull_active, fvg_bull_support, fvg_bull_resistance,
        fvg_bear_active, fvg_bear_resistance, fvg_bear_support,
        fvg_bull_retest, fvg_bear_retest
    """
    result = pd.DataFrame(index=df.index)
    n = len(df)

    high = df['high'].values
    low = df['low'].values
    close = df['close'].values

    # ---- FVG 检测 ----
    fvg_bull = np.zeros(n, dtype=int)
    fvg_bear = np.zeros(n, dtype=int)
    fvg_bull_support = np.full(n, np.nan)     # FVG 下沿（支撑位）
    fvg_bull_resistance = np.full(n, np.nan)  # FVG 上沿
    fvg_bear_resistance = np.full(n, np.nan)  # FVG 上沿（阻力位）
    fvg_bear_support = np.full(n, np.nan)     # FVG 下沿

    for i in range(2, n):
        # 看涨 FVG：今天的 low 高于 2 天前的 high
        if low[i] > high[i - 2]:
            fvg_bull[i] = 1
            fvg_bull_support[i] = high[i - 2]     # 失衡区底部 = 被跳过的 K 线高点
            fvg_bull_resistance[i] = low[i]        # 失衡区顶部 = 今天的低点

        # 看跌 FVG：今天的 high 低于 2 天前的 low
        if high[i] < low[i - 2]:
            fvg_bear[i] = 1
            fvg_bear_resistance[i] = low[i - 2]   # 失衡区顶部
            fvg_bear_support[i] = high[i]          # 失衡区底部

    # ---- Forward-fill：保持最近一次 FVG 的有效性 ----
    # 当一个 FVG 被价格回补后（价格进入该区域），该 FVG 失效
    active_bull_support = np.full(n, np.nan)
    active_bull_resistance = np.full(n, np.nan)
    active_bear_resistance = np.full(n, np.nan)
    active_bear_support = np.full(n, np.nan)

    last_bull_sup = np.nan
    last_bull_res = np.nan
    last_bear_res = np.nan
    last_bear_sup = np.nan

    for i in range(n):
        # 看涨 FVG 更新
        if fvg_bull[i] == 1:
            last_bull_sup = fvg_bull_support[i]
            last_bull_res = fvg_bull_resistance[i]
        elif not np.isnan(last_bull_sup):
            # 价格回补了 FVG（价格跌破 FVG 支撑）= FVG 已被填补，失效
            if low[i] <= last_bull_sup:
                last_bull_sup = np.nan
                last_bull_res = np.nan

        active_bull_support[i] = last_bull_sup
        active_bull_resistance[i] = last_bull_res

        # 看跌 FVG 更新
        if fvg_bear[i] == 1:
            last_bear_res = fvg_bear_resistance[i]
            last_bear_sup = fvg_bear_support[i]
        elif not np.isnan(last_bear_res):
            # 价格回补了 FVG（价格涨过 FVG 阻力）= 失效
            if high[i] >= last_bear_res:
                last_bear_res = np.nan
                last_bear_sup = np.nan

        active_bear_resistance[i] = last_bear_res
        active_bear_support[i] = last_bear_sup

    result['fvg_bull_active'] = (~np.isnan(active_bull_support)).astype(int)
    result['fvg_bull_support'] = active_bull_support
    result['fvg_bull_resistance'] = active_bull_resistance
    result['fvg_bear_active'] = (~np.isnan(active_bear_resistance)).astype(int)
    result['fvg_bear_resistance'] = active_bear_resistance
    result['fvg_bear_support'] = active_bear_support

    # ---- FVG 回踩检测 ----
    # 多头：价格回调进入 FVG 区域，且收盘价守住支撑
    result['fvg_bull_retest'] = (
        (result['fvg_bull_active'] == 1) &
        (low <= active_bull_resistance) &          # 最低价进入 FVG 上沿
        (low >= active_bull_support * 0.995) &     # 未有效跌破 FVG 下沿
        (close > active_bull_support)               # 收盘收回支撑之上
    ).astype(int)

    # 空头：价格反弹进入 FVG 区域，且收盘价被阻力压制
    result['fvg_bear_retest'] = (
        (result['fvg_bear_active'] == 1) &
        (high >= active_bear_support) &
        (high <= active_bear_resistance * 1.005) &
        (close < active_bear_resistance)
    ).astype(int)

    return result


# =============================================================================
# INTRAday MTFA Kernel — 分钟级精准微观结构
# =============================================================================

def compute_intraday_cvd(df_intraday: pd.DataFrame) -> pd.Series:
    """
    从分钟级别 K 线计算日内真实净买卖盘 (Intraday CVD) — 微观拆解版。

    废除粗暴的 volume * sign(close-open) 二极管算法！
    即使在分钟线上，长影线也会导致 sign(C-O) 错判（如高开低走被误判为买盘）。

    重构算法（K线内部价格重心法，适配分钟级别）：
      buy_pct  = (close - low)  / (high - low + EPS)
      sell_pct = (high - close) / (high - low + EPS)
      一字板安全处理：如果 high == low，根据 close 与 open 的方向设定
      micro_delta = volume * (buy_pct - sell_pct)
      按交易日 groupby 累加 → 每日精确净买卖盘

    消灭长影线陷阱：
      - 分钟线高开低走大阴线：close 靠近 low → buy_pct ≈ 0.05 → delta 为强负 ✓
      - 分钟线低开高走大阳线：close 靠近 high → buy_pct ≈ 0.95 → delta 为强正 ✓
      - 一字涨停板 (high==low, close>open)：buy_pct=1.0 → delta 为强正 ✓

    Args:
        df_intraday: 分钟级 DataFrame，DatetimeIndex，列: open, high, low, close, volume

    Returns:
        pd.Series: 以日期为 index 的每日净 Delta 序列
    """
    if df_intraday is None or df_intraday.empty:
        return pd.Series(dtype=float)

    df = df_intraday.copy()

    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    open_ = df['open'].values
    volume = df['volume'].values

    n = len(df)
    hl_range = high - low + EPS

    buy_pct = np.zeros(n)
    sell_pct = np.zeros(n)

    for i in range(n):
        if high[i] == low[i]:
            # 一字板 / 停牌：K线无振幅，用 close vs open 方向判定
            if close[i] > open_[i]:
                buy_pct[i] = 1.0
                sell_pct[i] = 0.0
            elif close[i] < open_[i]:
                buy_pct[i] = 0.0
                sell_pct[i] = 1.0
            else:
                buy_pct[i] = 0.5
                sell_pct[i] = 0.5
        else:
            # 正常 K 线：价格重心法（消灭长影线陷阱）
            loc = (close[i] - low[i]) / hl_range[i]
            loc = max(0.0, min(1.0, loc))
            buy_pct[i] = loc
            sell_pct[i] = 1.0 - loc

    df['micro_delta'] = volume * (buy_pct - sell_pct)

    # 提取日期
    if isinstance(df.index, pd.DatetimeIndex):
        df['trade_date'] = df.index.date
    elif 'trade_date' in df.columns:
        df['trade_date'] = df['trade_date']
    else:
        df['trade_date'] = pd.to_datetime(df.index).date

    # 按交易日累加 → 日内真实净买卖盘
    daily_delta = df.groupby('trade_date')['micro_delta'].sum()
    daily_delta.index = pd.to_datetime(daily_delta.index)
    daily_delta.name = 'intraday_delta'

    return daily_delta


def detect_intraday_sweep(
    df_intraday: pd.DataFrame,
    swing_lookback: int = 40,
    vol_spike_mult: float = 2.0,
    vol_ma_bars: int = 20,
) -> pd.DataFrame:
    """
    在分钟级别检测流动性猎杀 (Intraday Sweep)。

    对比日线级别的粗糙 Sweep（一天只有一个 close），分钟级 Sweep 可以
    在日内精确定位「假跌破→放量收回」的瞬间，解决入场太晚的死穴。

    算法：
      1. swing_low = low.rolling(swing_lookback).min().shift(1)
      2. is_sweep = (low < swing_low) & (close > swing_low)  — 假跌破+在K内收回
      3. 确认条件：接下来 1-2 根 K 线内成交量激增（> vol_ma * 2.0）
      4. 按交易日聚合：当天任意一根 K 线触发 sweep_confirmed → 该日为 sweep day

    Args:
        df_intraday: 分钟级 DataFrame (DatetimeIndex, OHLCV)
        swing_lookback: 摆动低点回溯 K 线数 (40 ≈ 10天60M / 2.5天15M)
        vol_spike_mult: 放量确认倍数
        vol_ma_bars: 成交量均线回溯 K 线数

    Returns:
        DataFrame (daily indexed): intraday_sweep_long, intraday_sweep_long_confirmed,
                                   intraday_sweep_count
    """
    if df_intraday is None or df_intraday.empty:
        return pd.DataFrame()

    df = df_intraday.copy()
    n = len(df)

    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    volume = df['volume'].values

    swing_low_vals = df['low'].rolling(swing_lookback).min().shift(1).values
    swing_high_vals = df['high'].rolling(swing_lookback).max().shift(1).values
    vol_ma = df['volume'].rolling(vol_ma_bars).mean().values

    sweep_long = np.zeros(n, dtype=int)
    sweep_short = np.zeros(n, dtype=int)
    sweep_long_confirmed = np.zeros(n, dtype=int)
    sweep_short_confirmed = np.zeros(n, dtype=int)

    # ---- 跨 K 线 Sweep 状态机 ----
    # 旧版致命缺陷：必须在同一根 K 线内完成「跌破+收盘收回」
    # → 错失了「头一根砸破、第二根收回」的经典洗盘形态
    #
    # 新逻辑（3 根 K 线观察窗）：
    #   状态 0: 正常
    #   状态 1: 某 K 线 low < swing_low → 进入 Sweep 观察期（持续 3 根 K）
    #   状态内：任意 K 线 close > swing_low 且 volume > vol_ma * 1.5 → 确认成功
    #   超时未确认 → 恢复状态 0

    # 多头 Sweep 状态机
    sweep_long_observing = False
    sweep_long_obs_start = -1
    sweep_long_obs_sl = np.nan

    for i in range(swing_lookback + 1, n):
        sl = swing_low_vals[i]
        if np.isnan(sl):
            continue

        if not sweep_long_observing:
            # 状态 0 → 检测跌破触发
            if low[i] < sl:
                sweep_long[i] = 1                  # 标记原始 sweep
                sweep_long_observing = True
                sweep_long_obs_start = i
                sweep_long_obs_sl = sl
        else:
            # 状态 1 → 观察窗内：每根 K 线检测收回 + 放量
            if i - sweep_long_obs_start > 3:
                # 超时 3 根 K 线未确认 → 放弃
                sweep_long_observing = False
                continue

            sweep_long[i] = 1
            if close[i] > sweep_long_obs_sl and volume[i] > vol_ma[i] * vol_spike_mult:
                # 收回 + 放量 → 确认！确认信号记录在「收回」发生的这根 K 线上
                sweep_long_confirmed[i] = 1
                sweep_long_observing = False

    # 空头 Sweep 状态机（镜像）
    sweep_short_observing = False
    sweep_short_obs_start = -1
    sweep_short_obs_sh = np.nan

    for i in range(swing_lookback + 1, n):
        sh = swing_high_vals[i]
        if np.isnan(sh):
            continue

        if not sweep_short_observing:
            if high[i] > sh:
                sweep_short[i] = 1
                sweep_short_observing = True
                sweep_short_obs_start = i
                sweep_short_obs_sh = sh
        else:
            if i - sweep_short_obs_start > 3:
                sweep_short_observing = False
                continue

            sweep_short[i] = 1
            if close[i] < sweep_short_obs_sh and volume[i] > vol_ma[i] * vol_spike_mult:
                sweep_short_confirmed[i] = 1
                sweep_short_observing = False

    df['is_sweep_long'] = sweep_long
    df['is_sweep_short'] = sweep_short
    df['sweep_long_confirmed'] = sweep_long_confirmed
    df['sweep_short_confirmed'] = sweep_short_confirmed

    # 提取日期
    if isinstance(df.index, pd.DatetimeIndex):
        df['trade_date'] = df.index.date
    elif 'trade_date' in df.columns:
        pass
    else:
        df['trade_date'] = pd.to_datetime(df.index).date

    daily_agg = df.groupby('trade_date').agg(
        intraday_sweep_long=('is_sweep_long', 'max'),
        intraday_sweep_short=('is_sweep_short', 'max'),
        intraday_sweep_long_confirmed=('sweep_long_confirmed', 'max'),
        intraday_sweep_short_confirmed=('sweep_short_confirmed', 'max'),
        intraday_sweep_count=('is_sweep_long', 'sum'),
    ).astype(int)

    daily_agg.index = pd.to_datetime(daily_agg.index)
    return daily_agg


def detect_intraday_fvg(
    df_intraday: pd.DataFrame,
) -> pd.DataFrame:
    """
    在分钟级别检测 FVG 失衡区 (Intraday Fair Value Gap)。

    日线级别的 FVG 粒度太粗——一天一根 K 线可能错过日内多次
    FVG 形成与回补。分钟级 FVG 可以找到精确的失衡区入口。

    算法：
      fvg_bull = low[i] > high[i-2]  （3 根 K 线跳空越过）
      检测回补：后续 K 线价格进入该 FVG 区域且收盘收回支撑
      聚合到日频：当天有 FVG 形成 + 回补 → fvg_retest_today

    Returns:
        DataFrame (daily indexed): intraday_fvg_bull_formed, intraday_fvg_bull_retest,
                                   intraday_fvg_support
    """
    if df_intraday is None or df_intraday.empty:
        return pd.DataFrame()

    df = df_intraday.copy()
    n = len(df)

    high = df['high'].values
    low = df['low'].values
    close = df['close'].values

    fvg_bull = np.zeros(n, dtype=int)
    fvg_bull_support = np.full(n, np.nan)
    fvg_bull_resistance = np.full(n, np.nan)
    fvg_bull_retest = np.zeros(n, dtype=int)

    for i in range(2, n):
        if low[i] > high[i - 2]:
            fvg_bull[i] = 1
            fvg_bull_support[i] = high[i - 2]
            fvg_bull_resistance[i] = low[i]

    # Forward-fill + 回补检测
    last_bull_sup = np.nan
    last_bull_res = np.nan

    for i in range(n):
        if fvg_bull[i] == 1:
            last_bull_sup = fvg_bull_support[i]
            last_bull_res = fvg_bull_resistance[i]
        elif not np.isnan(last_bull_sup):
            if low[i] <= last_bull_res and low[i] >= last_bull_sup * 0.998:
                if close[i] > last_bull_sup:
                    fvg_bull_retest[i] = 1
            if low[i] < last_bull_sup * 0.995:
                last_bull_sup = np.nan
                last_bull_res = np.nan

    df['fvg_bull_retest'] = fvg_bull_retest
    df['fvg_bull'] = fvg_bull

    # 聚合到日频
    if isinstance(df.index, pd.DatetimeIndex):
        df['trade_date'] = df.index.date
    elif 'trade_date' in df.columns:
        pass
    else:
        df['trade_date'] = pd.to_datetime(df.index).date

    daily_agg = df.groupby('trade_date').agg(
        intraday_fvg_bull_formed=('fvg_bull', 'max'),
        intraday_fvg_bull_retest=('fvg_bull_retest', 'max'),
    ).astype(int)

    daily_agg.index = pd.to_datetime(daily_agg.index)
    return daily_agg


# =============================================================================
# C. K线内部 Delta — 日内价格重心近似 CVD
# =============================================================================

def compute_kline_delta_cvd(
    df: pd.DataFrame,
    cvd_lookback: int = 20,
    zscore_lookback: int = 50,
    gap_weight: float = 0.25,
) -> pd.DataFrame:
    """
    K线内部 Delta — 微观防弹版（修复一字板反转 + 跳空缺口动量）。

    三大改进：
      1. 一字板/停牌 (high == low) 安全处理：
         - 涨板 (close > prev_close) → buy_pct=1.0, sell_pct=0.0
         - 跌板 (close < prev_close) → buy_pct=0.0, sell_pct=1.0
         - 彻底杜绝因 (close-low)/(high-low) → 0/0 → NaN → 0 导致 CVD 反转

      2. 跳空缺口 (Gap) 动能折算：
         - 隔夜订单流不在 K 线内部，必须单独折算：
           gap = open - prev_close
           gap_delta = volume * sign(gap) * min(|gap_pct|, 1.0) * gap_weight
         - 正跳空 = 隔夜买盘压力，负跳空 = 隔夜卖盘压力
         - gap_weight=0.25 保持日内主导 (75%)，但缺口能改变 1/4 的 Delta

      3. K线内部价格重心法（保持）：
         buy_pct  = (close - low)  / (high - low + EPS)
         sell_pct = (high - close) / (high - low + EPS)

    Args:
        df: DataFrame with 'high','low','close','open','volume' columns
        cvd_lookback: CVD 累积窗口 (默认 20 天)
        zscore_lookback: Z-Score 标准化窗口 (默认 50 天)
        gap_weight: 隔夜缺口在 Delta 中的权重 (默认 0.25)

    Returns:
        DataFrame with columns: delta, cvd_20, cvd_zscore, delta_consistency,
                                bull_divergence, bear_divergence, effort_result_ratio
    """
    df = df.copy()

    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    volume = df['volume'].values
    open_ = df['open'].values
    prev_close = np.roll(close, 1)
    prev_close[0] = open_[0]  # 第一天无前收，用当天开盘代替

    n = len(df)
    hl_range = high - low + EPS

    # =====================================================================
    # Step 1: 日内买卖盘估算（一字板安全处理）
    # =====================================================================
    buy_pct = np.zeros(n)
    sell_pct = np.zeros(n)
    price_location = np.zeros(n)

    for i in range(n):
        if high[i] == low[i]:
            # 一字板 / 停牌：K线无振幅，用方向判定
            if close[i] > prev_close[i]:
                buy_pct[i] = 1.0
                sell_pct[i] = 0.0
                price_location[i] = 1.0
            elif close[i] < prev_close[i]:
                buy_pct[i] = 0.0
                sell_pct[i] = 1.0
                price_location[i] = 0.0
            else:
                # 完全平盘（罕见），默认中性
                buy_pct[i] = 0.5
                sell_pct[i] = 0.5
                price_location[i] = 0.5
        else:
            # 正常 K 线：价格重心法
            loc = (close[i] - low[i]) / hl_range[i]
            loc = max(0.0, min(1.0, loc))  # clamp [0, 1]
            price_location[i] = loc
            buy_pct[i] = loc
            sell_pct[i] = 1.0 - loc

    df['price_location'] = price_location
    df['buy_pct'] = buy_pct
    df['sell_pct'] = sell_pct

    # =====================================================================
    # Step 2: 日内 Delta + 跳空缺口动能
    # =====================================================================
    intraday_delta = volume * (buy_pct - sell_pct)

    # 缺口 Delta：还原隔夜订单流失衡
    gap = open_ - prev_close
    gap_pct = gap / (prev_close + EPS)
    gap_strength = np.clip(np.abs(gap_pct), 0.0, 1.0)  # 缺口越大权重越高，封顶 100%
    gap_delta = volume * np.sign(gap) * gap_strength * gap_weight

    df['delta'] = intraday_delta + gap_delta
    df['gap_delta'] = gap_delta  # 保存供调试

    # =====================================================================
    # Step 3: Effort vs Result Ratio（量价阻力系数）
    # =====================================================================
    # effort_result_ratio = volume / (high - low + EPS)
    # 含义：单位价格振幅所需的成交量
    #   - 极高 = 大量成交但价格没动 → 吸收 (Absorption)
    #   - 极低 = 少量成交价格就大幅移动 → 流动性真空
    df['effort_result_ratio'] = volume / hl_range

    # =====================================================================
    # Step 4: 20 日累积 Delta + Z-Score
    # =====================================================================
    df['cvd_20'] = df['delta'].rolling(cvd_lookback).sum()

    cvd_mean = df['cvd_20'].rolling(zscore_lookback).mean()
    cvd_std = df['cvd_20'].rolling(zscore_lookback).std()
    df['cvd_zscore'] = (df['cvd_20'] - cvd_mean) / (cvd_std + EPS)

    # =====================================================================
    # Step 5: Delta 一致性（连续同向天数）
    # =====================================================================
    delta_sign = np.sign(df['delta'].values)
    consistency = np.zeros(n)
    for i in range(1, n):
        if delta_sign[i] == delta_sign[i - 1] and delta_sign[i] != 0:
            consistency[i] = consistency[i - 1] + delta_sign[i]
        else:
            consistency[i] = delta_sign[i]
    df['delta_consistency'] = consistency

    # =====================================================================
    # Step 6: 结构背离 — 基于流动性猎杀 (Sweep) 而非简单价格极值
    # =====================================================================
    # 废除旧版「价格创新低 + CVD 未创新低」的刻舟求剑式背离
    # 新定义（订单流底背离）：
    #   只有在发生 is_sweep（跌破前低但收盘收回）的前提下，
    #   当前 CVD_20 > 上一次 swing_low 发生时的 CVD_20，
    #   才判定为真正的【订单流底背离】— 聪明钱在扫止损后吃货
    #
    # swing_low_20 = 过去 20 日最低价（shift 1 避免 lookahead）
    swing_low_20_vals = df['low'].rolling(20).min().shift(1).values
    cvd_vals = df['cvd_20'].values
    close_vals = df['close'].values
    low_vals = df['low'].values
    high_vals = df['high'].values

    bull_divergence = np.zeros(n, dtype=int)
    bear_divergence = np.zeros(n, dtype=int)

    # 跟踪上一次 swing_low 发生时的 CVD 值
    last_swing_low_cvd = np.nan
    last_swing_high_cvd = np.nan

    for i in range(1, n):
        sl = swing_low_20_vals[i]
        if np.isnan(sl):
            continue

        # 检测流动性猎杀（Sweep）：跌破 swing_low 但收盘收回
        is_sweep_low = (low_vals[i] < sl) and (close_vals[i] > sl)

        if is_sweep_low and not np.isnan(last_swing_low_cvd):
            # 结构底背离：这次 sweep 的 CVD 高于上次 swing_low 时的 CVD
            if cvd_vals[i] > last_swing_low_cvd:
                bull_divergence[i] = 1

        # 更新 swing_low 的 CVD 记录（当 low 触及新低点时）
        if low_vals[i] <= sl:
            last_swing_low_cvd = cvd_vals[i]

        # ---- 镜像：空头结构背离 ----
        swing_high_20 = df['high'].rolling(20).max().shift(1).values[i]
        if np.isnan(swing_high_20):
            continue

        is_sweep_high = (high_vals[i] > swing_high_20) and (close_vals[i] < swing_high_20)

        if is_sweep_high and not np.isnan(last_swing_high_cvd):
            if cvd_vals[i] < last_swing_high_cvd:
                bear_divergence[i] = 1

        if high_vals[i] >= swing_high_20:
            last_swing_high_cvd = cvd_vals[i]

    df['bull_divergence'] = bull_divergence
    df['bear_divergence'] = bear_divergence

    return df


# =============================================================================
# D. ATR — 动态波动率
# =============================================================================

def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    high, low, close = df['high'], df['low'], df['close']
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


# =============================================================================
# E. 综合信号生成 — 突破/吸收确认（拒绝左侧接刀）
# =============================================================================

def generate_orderflow_signals(
    df: pd.DataFrame,
    poc_window: int = 60,
    poc_bins: int = 20,
    avwap_window: int = 60,
    cvd_lookback: int = 20,
    cvd_zscore_window: int = 50,
    rsi_period: int = 7,
    rsi_bull_min: float = 50,
    rsi_bull_max: float = 75,
    rsi_bear_max: float = 50,
    rsi_bear_min: float = 25,
    atr_period: int = 14,
    stop_atr_mult: float = 1.0,
    target_atr_mult: float = 2.0,
) -> pd.DataFrame:
    """
    Wyckoff 2.0 + SMC 宏观订单流、筹码分布、猎杀流动性与 FVG 失衡区综合信号。

    四套并行的做多触发逻辑（满足任一套即可）：

    【路径 A — 标准突破做多（4/4 条件）】
      a) close > AVWAP_SmartMoney
      b) close >= POC_60 * 0.98 且 close <= POC_60 * 1.08
      c) cvd_zscore > 1.0
      d) RSI 在 50~75 强势扩张

    【路径 B — 流动性猎杀吸收 (Liquidity Sweep) 高胜率做多】
      a) is_sweep_long = low < swing_low_20 且 close > swing_low_20（假跌破+收回）
      b) cvd_zscore > 0（真实买盘在吃货）
      → 独立触发买入（即使价格在 POC 下方）
      → base_confidence = 0.80

    【路径 C — FVG 失衡区回补做多】
      a) fvg_bull_retest = 价格回调进入未回补的 FVG 支撑区
      b) cvd_zscore > 0.5（回踩时有买盘支撑）
      c) close > fvg_bull_support（收盘守住 FVG 下沿）
      → base_confidence = 0.75

    【路径 D — Effort vs Result 吸收做多 (+0.15 奖励)】

    【做空条件（全部满足才触发）】
      a) 收盘价跌破 Smart Money 成本线：close < AVWAP_SmartMoney
      b) 价格被 POC 压制 + 乖离率锁：close < POC_60 且 close >= POC_60 * 0.85
      c) 动能确认：cvd_zscore < -1.0
      d) RSI 处于弱势区（< 50）
      e) 加分项：Delta 连续 3+ 日净卖出 (+0.08)
      f) 加分项：长上影线 + 天量 + 近 POC 空头吸收 (+0.15)

    Returns:
        DataFrame with columns:
          signal:       1=bullish, -1=bearish, 0=neutral
          confidence:   float [0, 1]
          direction:    'bullish' / 'bearish' / 'neutral'
          stop_loss:    建议止损价
          target_price: 建议止盈价
          poc_60:       60日筹码控制点
          avwap:        Smart Money 锚定 VWAP
          cvd_zscore:   20日累积 Delta Z-Score
    """
    df = df.copy()

    # 最小数据要求
    min_bars = max(poc_window, avwap_window, cvd_zscore_window) + 10
    if len(df) < min_bars:
        df['signal'] = 0
        df['confidence'] = 0.0
        df['direction'] = 'neutral'
        df['stop_loss'] = np.nan
        df['target_price'] = np.nan
        df['poc_60'] = np.nan
        df['va_high'] = np.nan
        df['va_low'] = np.nan
        df['avwap'] = np.nan
        df['cvd_zscore'] = np.nan
        df['cvd_20'] = np.nan
        df['delta_consistency'] = np.nan
        df['bull_divergence'] = 0
        df['bear_divergence'] = 0
        df['effort_result_ratio'] = np.nan
        df['gap_delta'] = np.nan
        df['bull_absorption'] = 0
        df['bear_absorption'] = 0
        df['is_sweep_long'] = 0
        df['sweep_long_confirmed'] = 0
        df['fvg_bull_retest'] = 0
        df['fvg_bull_support'] = np.nan
        return df

    # ---- A. Volume Profile POC ----
    vp = compute_volume_profile_metrics(df, window=poc_window, bins=poc_bins)
    df['poc_60'] = vp['poc_60']
    df['poc_10'] = vp['poc_10']       # 战术级短期筹码峰
    df['va_high'] = vp['va_high']
    df['va_low'] = vp['va_low']
    df['poc_rank'] = vp['poc_rank']
    df['profile_skew'] = vp['profile_skew']

    # ---- B. Anchored VWAP ----
    df['avwap'] = compute_anchored_vwap(df, window=avwap_window)

    # ---- C. K线内部 Delta CVD ----
    cvd_df = compute_kline_delta_cvd(df, cvd_lookback=cvd_lookback, zscore_lookback=cvd_zscore_window)
    df['cvd_20'] = cvd_df['cvd_20']
    df['cvd_zscore'] = cvd_df['cvd_zscore']
    df['delta_consistency'] = cvd_df['delta_consistency']
    df['bull_divergence'] = cvd_df['bull_divergence']
    df['bear_divergence'] = cvd_df['bear_divergence']
    df['effort_result_ratio'] = cvd_df['effort_result_ratio']
    df['gap_delta'] = cvd_df['gap_delta']

    # ---- C2. Liquidity Sweep (猎杀流动性) ----
    sweep_df = detect_liquidity_sweep(df, swing_lookback=20, cvd_zscore=df['cvd_zscore'])
    df['swing_low_20'] = sweep_df['swing_low_20']
    df['swing_high_20'] = sweep_df['swing_high_20']
    df['is_sweep_long'] = sweep_df['is_sweep_long']
    df['is_sweep_short'] = sweep_df['is_sweep_short']
    df['sweep_long_confirmed'] = sweep_df['sweep_long_confirmed']
    df['sweep_short_confirmed'] = sweep_df['sweep_short_confirmed']
    df['sweep_long_strength'] = sweep_df['sweep_long_strength']

    # ---- C3. Fair Value Gap (FVG 失衡区) ----
    fvg_df = detect_fvg_zones(df)
    df['fvg_bull_active'] = fvg_df['fvg_bull_active']
    df['fvg_bull_support'] = fvg_df['fvg_bull_support']
    df['fvg_bull_resistance'] = fvg_df['fvg_bull_resistance']
    df['fvg_bull_retest'] = fvg_df['fvg_bull_retest']
    df['fvg_bear_active'] = fvg_df['fvg_bear_active']
    df['fvg_bear_resistance'] = fvg_df['fvg_bear_resistance']
    df['fvg_bear_retest'] = fvg_df['fvg_bear_retest']

    # ---- D. ATR ----
    df['atr'] = compute_atr(df, period=atr_period)

    # ---- E. RSI ----
    delta_c = df['close'].diff()
    gain = delta_c.clip(lower=0)
    loss = -delta_c.clip(upper=0)
    avg_gain = gain.rolling(rsi_period).mean()
    avg_loss = loss.rolling(rsi_period).mean()
    rs = avg_gain / (avg_loss + EPS)
    df['rsi'] = 100 - (100 / (1 + rs))

    # ---- F. EMA 趋势过滤 ----
    df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()

    # =====================================================================
    # 信号评分系统 — 4 条件全满足 + POC 乖离率锁 + 吸收检测
    # =====================================================================

    # ---- 做多条件 ----
    long_cond = pd.DataFrame(index=df.index)

    # a) 站上 Smart Money 成本线
    long_cond['above_avwap'] = (df['close'] > df['avwap']).astype(int)

    # b) 突破筹码峰 + POC 乖离率锁（战术级 poc_10 优先）
    #    短线急速拉升行情中，60 日 POC 严重滞后失真。
    #    如果 poc_10 > poc_60（近期资金在更高位置堆积），使用 poc_10 替代。
    #    必须 close >= POC * 0.98（在筹码峰之上或刚突破）
    #    且 close <= POC * 1.08（不超 POC 8% 的真空区）或 close <= VA_High * 1.05
    effective_poc = df[['poc_10', 'poc_60']].max(axis=1)  # 取更紧迫的筹码峰
    long_cond['above_poc'] = (
        (df['close'] >= effective_poc * 0.98) &
        ((df['close'] <= effective_poc * 1.08) | (df['close'] <= df['va_high'] * 1.05))
    ).astype(int)

    # c) 动能确认：真实买盘在吃货
    long_cond['cvd_strong'] = (df['cvd_zscore'] > 1.0).astype(int)

    # d) RSI 处于强势扩张期（50~75），拒绝弱势超卖区接刀
    long_cond['rsi_healthy'] = (
        (df['rsi'] > rsi_bull_min) & (df['rsi'] < rsi_bull_max)
    ).astype(int)

    long_score = long_cond.sum(axis=1)
    long_all_met = long_score >= 4  # 4/4 条件全部满足

    # ---- 做空条件 ----
    short_cond = pd.DataFrame(index=df.index)

    # a) 跌破 Smart Money 成本线
    short_cond['below_avwap'] = (df['close'] < df['avwap']).astype(int)

    # b) 被 POC 压制 + 镜像乖离率锁
    #    拒绝在远离 POC 的低位恐慌区追空：
    #    必须 close < POC（在筹码峰之下）
    #    且 close >= POC * 0.85（不能低于 POC 15%，已严重超卖不宜追空）
    short_cond['below_poc'] = (
        (df['close'] < df['poc_60']) &
        (df['close'] >= df['poc_60'] * 0.85)
    ).astype(int)

    # c) 动能确认：真实卖盘在出货
    short_cond['cvd_weak'] = (df['cvd_zscore'] < -1.0).astype(int)

    # d) RSI 处于弱势区（< 50），拒绝在超买区追空
    short_cond['rsi_weak'] = (df['rsi'] < rsi_bear_max).astype(int)

    short_score = short_cond.sum(axis=1)
    short_all_met = short_score >= 4  # 4/4 条件全部满足

    # =====================================================================
    # 路径 B: 流动性猎杀 (Liquidity Sweep) 独立做多
    # =====================================================================
    # 聪敏资金在跌破前低时吸收止损盘 → 假跌破+收盘收回+CVD确认
    # 这是极高胜率的信号，即使价格在 POC 下方也可以触发买入
    sweep_long_signal = (
        (df['sweep_long_confirmed'] == 1) &
        (df['cvd_zscore'] > 0) &                          # CVD 再次确认
        (df['close'] > df['swing_low_20'])                 # 收盘收回
    )

    # =====================================================================
    # 路径 C: FVG 失衡区回补做多
    # =====================================================================
    # 价格回调进入未回补的看涨 FVG 区域，且收盘守住支撑
    fvg_long_signal = (
        (df['fvg_bull_retest'] == 1) &
        (df['cvd_zscore'] > 0.5) &                         # 回踩时有买盘
        (df['close'] > df['fvg_bull_support']) &            # 守住 FVG 下沿
        (df['rsi'] > 30)                                    # 非极端弱势
    )

    # =====================================================================
    # 宏观顺势锁 — 防备主跌浪接飞刀（一票否决 Sweep / FVG 做多）
    # =====================================================================
    # 核心原则：Sweep 和 FVG 回补在单边主跌浪中一文不值！
    #   当大盘/个股处于明显下降趋势时，微观吸筹信号极大概率是下跌中继。
    #
    # 否决条件（全部满足则否决）：
    #   a) 日线 close < ema_20（价格在均线下方——短线空头排列）
    #   b) ema_20 处于下降趋势：ema_20 < ema_20.shift(5)（均线向下）
    #   c) 没有出现极致的放量吸收（volume < vol_ma20 * 2.0）
    #      → 如果出现天量（2倍以上），可能是恐慌性抛售被主力吸收，
    #         此时允许 Sweep/FVG 信号保留（属于逆势抄底的特殊例外）
    #
    # 注：此锁仅对路径 B(sweep) 和路径 C(fvg_retest) 生效，
    #     路径 A(breakout) 已有 RSI>50 和 CVD>1.0 的双重趋势确认，不额外否决。

    vol_ma20_trend = df['volume'].rolling(20).mean()
    ema_20_declining = df['ema_20'] < df['ema_20'].shift(5)
    in_downtrend = (df['close'] < df['ema_20']) & ema_20_declining
    no_capitulation = df['volume'] < vol_ma20_trend * 2.0  # 无天量吸收
    macro_veto = in_downtrend & no_capitulation

    # 对被否决的 bar，sweep/fvg 信号强制置 False
    sweep_long_signal = sweep_long_signal & ~macro_veto
    fvg_long_signal = fvg_long_signal & ~macro_veto

    # ---- 信号合成（路径 A / B / C 三路做多 + 做空，互斥） ----
    signal = pd.Series(0, index=df.index)

    # 路径 A: 标准突破做多
    long_path_a = long_all_met & ~short_all_met
    # 路径 B: 流动性猎杀做多（独立于 POC 位置）
    long_path_b = sweep_long_signal & ~short_all_met
    # 路径 C: FVG 回补做多
    long_path_c = fvg_long_signal & ~short_all_met

    # 任意路径触发即做多
    long_any = long_path_a | long_path_b | long_path_c
    short_any = short_all_met & ~long_any  # 做空不与做多同时

    signal[long_any] = 1
    signal[short_any] = -1

    # ---- 置信度 ----
    confidence = pd.Series(0.0, index=df.index)

    # 路径 A: 基础置信度 = 满足条件数 / 4
    confidence[long_path_a] = long_score[long_path_a] / 4.0
    # 路径 B (Sweep): 基础置信度 0.80
    confidence[long_path_b] = 0.80
    # 路径 C (FVG): 基础置信度 0.75
    confidence[long_path_c] = 0.70

    # 做空基础置信度
    confidence[short_any] = short_score[short_any] / 4.0

    # ---- CVD 背离加分 ----
    bull_div_mask = (signal == 1) & (df['bull_divergence'] == 1)
    bear_div_mask = (signal == -1) & (df['bear_divergence'] == 1)
    confidence[bull_div_mask] = (confidence[bull_div_mask] + 0.10).clip(0, 1)
    confidence[bear_div_mask] = (confidence[bear_div_mask] + 0.10).clip(0, 1)

    # ---- Delta 一致性加分（连续 3+ 日同向） ----
    bull_consist = (signal == 1) & (df['delta_consistency'] >= 3)
    bear_consist = (signal == -1) & (df['delta_consistency'] <= -3)
    confidence[bull_consist] = (confidence[bull_consist] + 0.08).clip(0, 1)
    confidence[bear_consist] = (confidence[bear_consist] + 0.08).clip(0, 1)

    # ---- Effort vs Result 吸收 (Absorption) 检测加分 ----
    # 计算 Volume MA20 和 Effort/Result 20 日分位数
    vol_ma20 = df['volume'].rolling(20).mean()
    er_ratio = df['effort_result_ratio']
    er_90pct = er_ratio.rolling(20).quantile(0.90)

    # 多头吸收条件：
    #   a) 在下跌趋势/回调中（close < ema_20 或 5日价格低点）
    #   b) 天量或高量（volume > vol_ma20 * 1.5）
    #   c) 量价阻力系数极高（ER Ratio 达 20 天 90% 分位以上）
    #      → 大量成交但价格几乎没动 → 主力限价单在 POC 附近被动吸筹
    #   d) K线留下长下影线（lower_wick_ratio > 0.35）
    #      → 日内卖压被完全吸收，价格收回
    lower_wick = (df['low'].rolling(1).min() - df['low'])  # not quite right
    # 正确计算下影线占比
    true_range = df['high'] - df['low'] + EPS
    lower_wick_ratio = (df['close'] - df['low']) / true_range  # 从 low 到 close 的收复比例
    # 但如果 close 接近 high，下影线实际是 (min(open,close) - low) / true_range
    candle_body_low = df[['open', 'close']].min(axis=1)
    lower_wick_ratio_accurate = (candle_body_low - df['low']) / true_range
    lower_wick_ratio_accurate = lower_wick_ratio_accurate.clip(0, 1)

    # 价格在 POC 附近（±5%），即主力在筹码密集区接货
    near_poc = (df['close'] >= df['poc_60'] * 0.95) & (df['close'] <= df['poc_60'] * 1.05)

    # 下跌/回调环境
    downtrend_context = (df['close'] < df['ema_20']) | (df['close'] < df['close'].rolling(5).max())

    bull_absorption = (
        downtrend_context &
        (df['volume'] > vol_ma20 * 1.5) &
        (er_ratio > er_90pct) &
        (lower_wick_ratio_accurate > 0.35) &
        near_poc
    )

    # 空头吸收条件（镜像）：
    #   a) 在上涨趋势中
    #   b) 天量
    #   c) ER Ratio 极高
    #   d) 长上影线（upper_wick > 0.35）
    #   e) 价格在 POC 附近
    uptrend_context = (df['close'] > df['ema_20']) | (df['close'] > df['close'].rolling(5).min())
    candle_body_high = df[['open', 'close']].max(axis=1)
    upper_wick_ratio_accurate = (df['high'] - candle_body_high) / true_range
    upper_wick_ratio_accurate = upper_wick_ratio_accurate.clip(0, 1)

    bear_absorption = (
        uptrend_context &
        (df['volume'] > vol_ma20 * 1.5) &
        (er_ratio > er_90pct) &
        (upper_wick_ratio_accurate > 0.35) &
        near_poc
    )

    # 吸收加分：这是 Wyckoff 2.0 最核心的微观结构信号，给予重奖 +0.15
    confidence[bull_absorption] = (confidence[bull_absorption] + 0.15).clip(0, 1)
    confidence[bear_absorption] = (confidence[bear_absorption] + 0.15).clip(0, 1)

    # 保存吸收标记到 df
    df['bull_absorption'] = bull_absorption.astype(int)
    df['bear_absorption'] = bear_absorption.astype(int)

    # ---- VA 区间加分：价格突破 Value Area High (强突破) ----
    above_va = (signal == 1) & (df['close'] > df['va_high'])
    below_va = (signal == -1) & (df['close'] < df['va_low'])
    confidence[above_va] = (confidence[above_va] + 0.05).clip(0, 1)
    confidence[below_va] = (confidence[below_va] + 0.05).clip(0, 1)

    # ---- Sweep 强度加分（猎杀信号强度 > 2%） ----
    sweep_strong = (signal == 1) & (df['sweep_long_strength'] > 0.02)
    confidence[sweep_strong] = (confidence[sweep_strong] + 0.05).clip(0, 1)

    # ---- FVG 回踩质量加分（收盘紧贴 FVG 支撑 — 精准回补） ----
    fvg_precise = (
        (signal == 1) &
        (df['fvg_bull_retest'] == 1) &
        (df['close'] <= df['fvg_bull_support'] * 1.03)  # 收盘在支撑上方 3% 内
    )
    confidence[fvg_precise] = (confidence[fvg_precise] + 0.05).clip(0, 1)

    # ---- 记录信号触发路径 ----
    df['signal_path'] = 'none'
    df.loc[long_path_a, 'signal_path'] = 'breakout'
    df.loc[long_path_b, 'signal_path'] = 'sweep'
    df.loc[long_path_c, 'signal_path'] = 'fvg_retest'
    df.loc[short_any, 'signal_path'] = 'breakdown'

    # =====================================================================
    # SMC 专属结构化止损（废除统一 ATR 止损！）
    # =====================================================================
    # 核心原理：SMC 交易的精髓在于极小止损 → 盈亏比巨大
    #   ATR 止损太宽（~2-5%），会摧毁 Sweep/FVG 信号的天生优势
    #   结构止损设置在被证明"错误"的位置下/上方仅 0.5%

    # 初始化
    df['stop_loss'] = np.nan
    df['target_price'] = np.nan

    # -- 路径 A (breakout) 止损：POC_60 下方 1% 或 ATR*stop_atr_mult（取较紧的） --
    breakout_long = signal == 1
    sl_poc = df.loc[breakout_long, 'poc_60'] * 0.99
    sl_atr = df.loc[breakout_long, 'close'] - stop_atr_mult * df.loc[breakout_long, 'atr']
    df.loc[breakout_long, 'stop_loss'] = np.maximum(sl_poc.values, sl_atr.values)
    # TP: VA_High 或 2*ATR（取较近的）
    tp_va = df.loc[breakout_long, 'va_high']
    tp_atr = df.loc[breakout_long, 'close'] + target_atr_mult * df.loc[breakout_long, 'atr']
    df.loc[breakout_long, 'target_price'] = np.minimum(tp_va.values, tp_atr.values)

    # -- 路径 B (sweep) 止损：Sweep 假跌破最低点下方 0.5% --
    sweep_buy = signal == 1
    sweep_buy &= (df['signal_path'] == 'sweep')
    # sweep 的最低点 = swing_low_20 与当日 low 中取较小值（假跌时砸到的极限位置）
    sweep_lowest = df.loc[sweep_buy, ['swing_low_20', 'low']].min(axis=1)
    df.loc[sweep_buy, 'stop_loss'] = sweep_lowest * 0.995
    # TP: 最近阻力位 VA_High 或 2*ATR
    df.loc[sweep_buy, 'target_price'] = np.minimum(
        df.loc[sweep_buy, 'va_high'].values,
        (df.loc[sweep_buy, 'close'] + target_atr_mult * df.loc[sweep_buy, 'atr']).values
    )

    # -- 路径 C (fvg_retest) 止损：FVG 支撑位下方 0.5% --
    fvg_buy = signal == 1
    fvg_buy &= (df['signal_path'] == 'fvg_retest')
    df.loc[fvg_buy, 'stop_loss'] = df.loc[fvg_buy, 'fvg_bull_support'] * 0.995
    # TP: FVG 阻力位（上沿）或 2*ATR
    tp_fvg_res = df.loc[fvg_buy, 'fvg_bull_resistance']
    tp_fvg_atr = df.loc[fvg_buy, 'close'] + target_atr_mult * df.loc[fvg_buy, 'atr']
    df.loc[fvg_buy, 'target_price'] = np.minimum(tp_fvg_res.values, tp_fvg_atr.values)

    # -- 路径 M (mtfa_resonance) 止损：由 MTFA 函数单独设置（此处为日后填充） --

    # -- 做空止损：突破前高（swing_high_20）上方 0.5% --
    short_signal = signal == -1
    df.loc[short_signal, 'stop_loss'] = df.loc[short_signal, 'swing_high_20'] * 1.005
    # TP: VA_Low 或 2*ATR
    df.loc[short_signal, 'target_price'] = np.maximum(
        df.loc[short_signal, 'va_low'].values,
        (df.loc[short_signal, 'close'] - target_atr_mult * df.loc[short_signal, 'atr']).values
    )

    df['signal'] = signal.astype(int)
    df['confidence'] = confidence
    df['direction'] = signal.map({1: 'bullish', -1: 'bearish', 0: 'neutral'})

    return df


# =============================================================================
# F. MTFA 多时间框架信号生成器 — 日线宏观防线 + 分钟线微观扳机
# =============================================================================

def generate_orderflow_signals_mtfa(
    df_daily: pd.DataFrame,
    df_intraday: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """
    MTFA (Multi-Timeframe Analysis) 综合信号生成器。

    时间框架分工：
      【日线 — 宏观战略防线】POC_60, VA_High/Low, AVWAP, RSI, EMA
      【分钟线 — 微观战术扳机】真实 CVD, 微观 Sweep, 微观 FVG

    分钟级 CVD 回填流程：
      1. 从分钟 K 线计算精确 delta = volume * sign(close-open)
      2. 按交易日 groupby 累加 → 每日 net delta
      3. 对齐到日线 index → 计算 cvd_20 和 cvd_zscore（替代日线粗糙估算）
      4. 分钟级 Sweep/FVG 同样聚合到日频 → 替代日线级检测

    宏微观共振做多（路径 M — MTFA Resonance）：
      a) 宏观：日线 close 靠近 AVWAP (±3%) 或 POC (±5%)
      b) 微观扳机：当天分钟线触发 intraday_sweep_confirmed 或 intraday_fvg_retest
      c) 动能确认：分钟级精确 CVD Z-Score > 0

    Returns:
        DataFrame — 与 generate_orderflow_signals 相同的输出 schema
    """
    # Step 1: 日线宏观计算（POC, VA, AVWAP — 主力战略防线）
    result = generate_orderflow_signals(df_daily, **kwargs)

    if df_intraday is None or df_intraday.empty:
        return result

    # Step 2: 分钟级精确 CVD 回填
    intraday_delta = compute_intraday_cvd(df_intraday)
    if not intraday_delta.empty:
        # 对齐到日线 index
        delta_aligned = pd.Series(index=result.index, dtype=float)
        for i, dt in enumerate(result.index):
            d = dt.date() if hasattr(dt, 'date') else pd.Timestamp(dt).date()
            if d in intraday_delta.index:
                delta_aligned.iloc[i] = intraday_delta.loc[d]
        delta_aligned = delta_aligned.fillna(0)

        # 覆盖日线的粗糙 Delta
        result['delta'] = delta_aligned.values
        cvd_lb = kwargs.get('cvd_lookback', 20)
        zs_lb = kwargs.get('cvd_zscore_window', 50)
        result['cvd_20'] = result['delta'].rolling(cvd_lb).sum()
        cvd_mean = result['cvd_20'].rolling(zs_lb).mean()
        cvd_std = result['cvd_20'].rolling(zs_lb).std()
        result['cvd_zscore'] = (result['cvd_20'] - cvd_mean) / (cvd_std + EPS)

    # Step 3: 分钟级 Sweep 回填
    intra_sweep = detect_intraday_sweep(df_intraday)
    if not intra_sweep.empty:
        result['intraday_sweep_long'] = 0
        result['intraday_sweep_long_confirmed'] = 0
        result['intraday_sweep_count'] = 0
        for i, dt in enumerate(result.index):
            d = dt.date() if hasattr(dt, 'date') else pd.Timestamp(dt).date()
            if d in intra_sweep.index:
                row = intra_sweep.loc[d]
                result.loc[result.index[i], 'intraday_sweep_long'] = int(row['intraday_sweep_long'])
                result.loc[result.index[i], 'intraday_sweep_long_confirmed'] = int(row['intraday_sweep_long_confirmed'])
                result.loc[result.index[i], 'intraday_sweep_count'] = int(row['intraday_sweep_count'])

    # Step 4: 分钟级 FVG 回填
    intra_fvg = detect_intraday_fvg(df_intraday)
    if not intra_fvg.empty:
        result['intraday_fvg_bull_retest'] = 0
        for i, dt in enumerate(result.index):
            d = dt.date() if hasattr(dt, 'date') else pd.Timestamp(dt).date()
            if d in intra_fvg.index:
                result.loc[result.index[i], 'intraday_fvg_bull_retest'] = int(
                    intra_fvg.loc[d, 'intraday_fvg_bull_retest'])

    # =========================================================================
    # 路径 M — 宏微观共振做多 (MTFA Resonance)
    # =========================================================================
    # 宏观防线条件：价格靠近 AVWAP 或 POC
    near_avwap = (
        (result['close'] >= result['avwap'] * 0.97) &
        (result['close'] <= result['avwap'] * 1.03)
    )
    near_poc_mtfa = (
        (result['close'] >= result['poc_60'] * 0.95) &
        (result['close'] <= result['poc_60'] * 1.05)
    )
    at_macro_defense = near_avwap | near_poc_mtfa

    # 微观扳机：当天分钟线触发 sweep 或 FVG 回补
    micro_trigger = (
        (result.get('intraday_sweep_long_confirmed', 0) == 1) |
        (result.get('intraday_fvg_bull_retest', 0) == 1)
    )

    # 动能确认：分钟级精确 CVD Z-Score > 0
    micro_cvd_ok = result['cvd_zscore'] > 0

    # 宏观顺势锁（MTFA 版本）：在单边主跌浪中一票否决微观共振做多
    # 与日线 Sweep/FVG 否决逻辑一致，但额外检查日线信号已被否决的情况
    ema_20_declining_mtfa = result['ema_20'] < result['ema_20'].shift(5)
    in_downtrend_mtfa = (result['close'] < result['ema_20']) & ema_20_declining_mtfa
    vol_ma20_mtfa = result['volume'].rolling(20).mean()
    no_capitulation_mtfa = result['volume'] < vol_ma20_mtfa * 2.0
    macro_veto_mtfa = in_downtrend_mtfa & no_capitulation_mtfa

    mtfa_resonance = at_macro_defense & micro_trigger & micro_cvd_ok & ~macro_veto_mtfa

    # 共振信号不与已有路径 A/B/C 重叠（仅在当前无信号时补充）
    existing_signal = result['signal'] != 0
    new_mtfa_signal = mtfa_resonance & ~existing_signal

    # 为共振信号赋值
    result.loc[new_mtfa_signal, 'signal'] = 1
    result.loc[new_mtfa_signal, 'direction'] = 'bullish'
    result.loc[new_mtfa_signal, 'signal_path'] = 'mtfa_resonance'
    result.loc[new_mtfa_signal, 'confidence'] = 0.85

    # 共振加成：如果日内微观 Sweep + FVG 同时触发 → 超高胜率
    double_trigger = (
        new_mtfa_signal &
        (result.get('intraday_sweep_long_confirmed', 0) == 1) &
        (result.get('intraday_fvg_bull_retest', 0) == 1)
    )
    result.loc[double_trigger, 'confidence'] = (
        result.loc[double_trigger, 'confidence'] + 0.10
    ).clip(0, 1)

    # ---- T+1 尾盘安全锁 (A股特性适配) ----
    # A股 T+1 制度下，早盘诱多极为常见——上午买入无法当日止损。
    # 14:00 之后形成的微观信号可靠性显著更高：
    #   - 主力经过全天博弈后在尾盘亮出真实意图
    #   - 避免早盘假突破被套牢到次日
    #
    # 判定：如果日内微观扳机（Sweep/FVG）的触发时间在 14:00 之后，
    # 给予额外置信度加成；如果早盘触发（10:30前），给予轻微降权。

    # 从分钟数据中提取触发时间信息
    if df_intraday is not None and not df_intraday.empty:
        if isinstance(df_intraday.index, pd.DatetimeIndex):
            intra_times = df_intraday.index
        else:
            intra_times = pd.to_datetime(df_intraday.index)

        # 按日聚合：当天最晚的 sweep_confirmed 或 fvg_retest 发生时间
        df_temp = df_intraday.copy()
        df_temp['hour'] = intra_times.hour + intra_times.minute / 60.0
        if 'trade_date' in df_temp.columns:
            pass
        elif isinstance(df_intraday.index, pd.DatetimeIndex):
            df_temp['trade_date'] = df_intraday.index.date
        else:
            df_temp['trade_date'] = pd.to_datetime(df_intraday.index).date

        # 找到每天最后一次 sweep/fvg 触发的时刻
        for i, dt in enumerate(result.index):
            d = dt.date() if hasattr(dt, 'date') else pd.Timestamp(dt).date()
            if not new_mtfa_signal.iloc[i]:
                continue

            day_mask = df_temp['trade_date'] == d
            if not day_mask.any():
                continue

            day_hours = df_temp.loc[day_mask, 'hour']
            last_event_hour = day_hours.max()

            if last_event_hour >= 14.0:
                # 14:00后触发 → 尾盘确认，高可靠性
                result.loc[result.index[i], 'confidence'] = (
                    min(result.loc[result.index[i], 'confidence'] + 0.05, 1.0)
                )
            elif last_event_hour < 10.5:
                # 10:30前触发 → 早盘诱多风险，轻微降权（但不反转信号）
                result.loc[result.index[i], 'confidence'] = (
                    max(result.loc[result.index[i], 'confidence'] - 0.03, 0.55)
                )

    # ---- 共振信号的 SMC 专属结构化止损 ----
    # 共振做多 = 宏观防线上的微观扳机 → 止损设在防线下方
    need_sl = new_mtfa_signal & result['stop_loss'].isna()

    # Sweep 触发的共振 → 止损在 swing_low 下方 0.5%
    sweep_resonance = need_sl & (result.get('intraday_sweep_long_confirmed', 0) == 1)
    result.loc[sweep_resonance, 'stop_loss'] = (
        result.loc[sweep_resonance, ['swing_low_20', 'low']].min(axis=1) * 0.995
    )
    # FVG 触发的共振 → 止损在 fvg_support 下方 0.5%
    fvg_resonance = need_sl & (result.get('intraday_fvg_bull_retest', 0) == 1) & ~sweep_resonance
    if 'fvg_bull_support' in result.columns:
        result.loc[fvg_resonance, 'stop_loss'] = result.loc[fvg_resonance, 'fvg_bull_support'] * 0.995
    # 其余共振 → 止损在 AVWAP 下方 1%
    other_resonance = need_sl & ~sweep_resonance & ~fvg_resonance
    result.loc[other_resonance, 'stop_loss'] = result.loc[other_resonance, 'avwap'] * 0.99

    # TP: VA_High 或 2*ATR（取较近）
    target_mult = kwargs.get('target_atr_mult', 2.0)
    tp_va = result.loc[need_sl, 'va_high']
    tp_atr = result.loc[need_sl, 'close'] + target_mult * result.loc[need_sl, 'atr']
    result.loc[need_sl, 'target_price'] = np.minimum(tp_va.values, tp_atr.values)

    return result


# =============================================================================
# School-compatible interface — MTFA 多时间框架主入口
# =============================================================================

def compute_orderflow_signal(
    df_daily: pd.DataFrame,
    df_hourly: Optional[pd.DataFrame] = None,
) -> Optional[Dict[str, Any]]:
    """
    Wyckoff 2.0 + SMC 多时间框架 (MTFA) 订单流信号 — 主入口。

    时间框架分工：
      df_daily  → 宏观战略防线：POC_60, VA_High/Low, AVWAP_SmartMoney
      df_hourly → 微观战术扳机：真实 CVD, 微观 Sweep, 微观 FVG

    当 df_hourly 为 None 时，退化为纯日线模式（旧版兼容）。
    当 df_hourly 提供时，激活 MTFA 模式：
      - 分钟级精确 CVD 累加 → 回填到日线 cvd_zscore
      - 分钟级 Sweep/FVG → 聚合到日频
      - 开启「宏微观共振」买点（路径 M）

    Returns dict with keys:
      signal:     'bullish' | 'bearish' | 'neutral'
      confidence: float [0, 1]
      metadata:   dict with full MTFA diagnostics
    """
    if df_daily is None or df_daily.empty or len(df_daily) < 70:
        return None

    try:
        has_intraday = df_hourly is not None and not df_hourly.empty

        if has_intraday:
            result = generate_orderflow_signals_mtfa(df_daily, df_hourly)
            source = 'mtfa'
        else:
            result = generate_orderflow_signals(df_daily)
            source = 'daily_only'

        last = result.iloc[-1]

        metadata = {
            'source': source,
            'poc_60': float(last['poc_60']) if not np.isnan(last['poc_60']) else None,
            'avwap': float(last['avwap']) if not np.isnan(last['avwap']) else None,
            'va_high': float(last['va_high']) if not np.isnan(last['va_high']) else None,
            'va_low': float(last['va_low']) if not np.isnan(last['va_low']) else None,
            'cvd_zscore': float(last['cvd_zscore']) if not np.isnan(last['cvd_zscore']) else None,
            'cvd_source': 'intraday_real' if has_intraday else 'daily_estimated',
            'delta_consistency': float(last['delta_consistency']) if not np.isnan(last['delta_consistency']) else 0,
            'rsi': float(last['rsi']) if not np.isnan(last['rsi']) else None,
            'bull_divergence': int(last['bull_divergence']),
            'bear_divergence': int(last['bear_divergence']),
            'bull_absorption': int(last['bull_absorption']) if 'bull_absorption' in last.index else 0,
            'bear_absorption': int(last['bear_absorption']) if 'bear_absorption' in last.index else 0,
            'effort_result_ratio': float(last['effort_result_ratio']) if not np.isnan(last['effort_result_ratio']) else None,
            'profile_skew': float(last['profile_skew']) if not np.isnan(last['profile_skew']) else None,
            'is_sweep_long': int(last['is_sweep_long']) if 'is_sweep_long' in last.index else 0,
            'sweep_long_confirmed': int(last['sweep_long_confirmed']) if 'sweep_long_confirmed' in last.index else 0,
            'fvg_bull_retest': int(last['fvg_bull_retest']) if 'fvg_bull_retest' in last.index else 0,
            'intraday_sweep_confirmed': int(last['intraday_sweep_long_confirmed']) if 'intraday_sweep_long_confirmed' in last.index else -1,
            'intraday_fvg_retest': int(last['intraday_fvg_bull_retest']) if 'intraday_fvg_bull_retest' in last.index else -1,
            'signal_path': str(last['signal_path']) if 'signal_path' in last.index else 'none',
            'stop_loss': float(last['stop_loss']) if not np.isnan(last['stop_loss']) else None,
            'target_price': float(last['target_price']) if not np.isnan(last['target_price']) else None,
            'close': float(last['close']),
            'atr': float(last['atr']) if not np.isnan(last['atr']) else None,
        }

        if last['signal'] == 0:
            return {
                'signal': 'neutral',
                'confidence': 0.0,
                'metadata': metadata,
            }

        return {
            'signal': 'bullish' if last['signal'] == 1 else 'bearish',
            'confidence': float(last['confidence']),
            'metadata': metadata,
        }
    except Exception:
        return None


# =============================================================================
# Quick test / demo
# =============================================================================

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from data_loader import get_daily_kline

    # Test on a single stock
    df = get_daily_kline('000012', days=300)
    if df is not None and not df.empty:
        result = generate_orderflow_signals(df)
        print("=" * 72)
        print("  Wyckoff 2.0 Order Flow + Volume Profile Strategy")
        print("=" * 72)
        last = result.iloc[-1]
        print(f"\n  [Latest] Date:        {result.index[-1]}")
        print(f"  [Latest] Close:       {last['close']:.2f}")
        print(f"\n  -- Volume Profile --")
        print(f"  POC_60:               {last['poc_60']:.2f}  (60-day Point of Control)")
        print(f"  VA_High:              {last['va_high']:.2f}  (Value Area High 70%)")
        print(f"  VA_Low:               {last['va_low']:.2f}  (Value Area Low 70%)")
        print(f"  POC Rank:             {last['poc_rank']:.2%}  (POC relative position)")
        print(f"  Profile Skew:         {last['profile_skew']:.3f}  (volume distribution skew)")
        print(f"\n  -- Order Flow (SMC Kernel) --")
        print(f"  AVWAP:                {last['avwap']:.2f}  (anchored at max-volume bar)")
        print(f"  CVD Z-Score:          {last['cvd_zscore']:.2f}  (20-day cumulative delta)")
        print(f"  Delta Consistency:    {last['delta_consistency']:.0f} days same direction")
        print(f"  Struct Divergence:    Bull={int(last['bull_divergence'])} Bear={int(last['bear_divergence'])}")
        print(f"  Effort/Result Ratio:  {last['effort_result_ratio']:.0f}  (vol/range)")
        print(f"  Absorption:           Bull={int(last['bull_absorption'])} Bear={int(last['bear_absorption'])}")
        print(f"  Gap Delta:            {last['gap_delta']:+.0f}  (overnight order flow)")
        print(f"\n  -- Liquidity Sweep --")
        print(f"  Sweep Long:           {int(last['is_sweep_long'])} (confirmed={int(last['sweep_long_confirmed'])})")
        print(f"  Swing Low 20:         {last['swing_low_20']:.2f}")
        print(f"\n  -- FVG Imbalance --")
        print(f"  FVG Bull Retest:      {int(last['fvg_bull_retest'])} (support={last['fvg_bull_support']:.2f})")
        print(f"  FVG Bull Active:      {int(last['fvg_bull_active'])}")
        print(f"\n  -- Momentum --")
        print(f"  RSI:                  {last['rsi']:.1f}")
        print(f"  ATR:                  {last['atr']:.2f}")
        print(f"\n  -- Signal --")
        print(f"  Signal:               {last['signal']} ({last['direction']})  path={last['signal_path']}")
        print(f"  Confidence:           {last['confidence']:.2%}")
        print(f"  Stop Loss:            {last['stop_loss']:.2f}")
        print(f"  Target:               {last['target_price']:.2f}")

        # Signal distribution
        print(f"\n  -- Signal Distribution ({len(result)} bars) --")
        n_bull = (result['signal'] == 1).sum()
        n_bear = (result['signal'] == -1).sum()
        n_neutral = (result['signal'] == 0).sum()
        print(f"  LONG:                 {n_bull:4d}  ({n_bull/len(result)*100:5.1f}%)")
        print(f"  SHORT:                {n_bear:4d}  ({n_bear/len(result)*100:5.1f}%)")
        print(f"  NEUTRAL:              {n_neutral:4d}  ({n_neutral/len(result)*100:5.1f}%)")

        # 最近 5 个信号
        recent_signals = result[result['signal'] != 0].tail(5)
        if len(recent_signals) > 0:
            print(f"\n  -- Last 5 Signals --")
            for idx, row in recent_signals.iterrows():
                print(f"  {idx.date()}  {row['direction']:>8s}  path={row['signal_path']:>10s}  conf={row['confidence']:.1%}  "
                      f"c={row['close']:.2f}  poc={row['poc_60']:.2f}  avwap={row['avwap']:.2f}  "
                      f"cvd_z={row['cvd_zscore']:.2f}")
        print()
    else:
        print("No data loaded")
