#!/usr/bin/env python
# roc_momentum_strategy.py
"""
Pure Momentum Breakout Strategy — Donchian + VCP + ROC 动能共振
===============================================================

架构重塑（2025-06）— 彻底废除旧版三大缺陷：
  1. 容忍任意 3/5 条件 → 在空头趋势中发出假突破信号
  2. RSI 超卖抄底逻辑 → 与动量策略背道而驰（动量必须强势！）
  3. ROC 阈值过低且无价格新高判定 → 假突破泛滥

新架构四大支柱：
  A. 强制底线（一票否决）— close > MA20 > MA60 + RSI > 55
  B. Donchian 真实价格突破 — close > highest_20.shift(1) + ROC > 5
  C. VCP 波动率收缩 — 突破前蓄势横盘，拒绝宽幅震荡追高
  D. 大阳线低点止损 — 假突破立刻跑路，不硬扛 ATR

References:
  - O'Neil, W. (2009). How to Make Money in Stocks
  - Minervini, M. (2012). Trade Like a Stock Market Wizard
  - Minervini, M. (2021). Think & Trade Like a Champion (VCP)
  - Ryan, D. (2014). Momentum Masters
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any

EPS = 1e-10


# =============================================================================
# A. 基础指标计算
# =============================================================================

def compute_roc(close: pd.Series, period: int = 12) -> pd.Series:
    """Rate of Change: (price - price[N]) / price[N] * 100"""
    return (close - close.shift(period)) / close.shift(period) * 100


def compute_rsi(close: pd.Series, period: int = 7) -> pd.Series:
    """Relative Strength Index — Wilder's smoothing"""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + EPS)
    return 100 - (100 / (1 + rs))


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range"""
    h, l, c = df['high'], df['low'], df['close']
    tr = pd.concat([h - l, abs(h - c.shift(1)), abs(l - c.shift(1))], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_rvol(df: pd.DataFrame, lookback: int = 20) -> pd.Series:
    """Relative Volume = current vol / SMA(vol, lookback)"""
    return df['volume'] / (df['volume'].rolling(lookback).mean() + EPS)


# =============================================================================
# B. VCP — 波动率收缩形态检测（策略灵魂）
# =============================================================================

def detect_vcp(
    df: pd.DataFrame,
    atr_period: int = 14,
    contraction_window: int = 10,
    vcp_atr_ratio: float = 0.70,
    vcp_range_pct_max: float = 0.08,
    vcp_vol_contraction: bool = True,
    atr_macro_window: int = 60,
) -> pd.DataFrame:
    """
    Volatility Contraction Pattern — 相对波动率收缩（A 股实战版）。

    旧版死板 vcp_atr_pct_max=0.04 在 A 股只会选出僵尸股（交易不活跃的死股）。
    A 股高波动性龙头股票的"缩量横盘"阶段，ATR% 通常在 3%~7%。

    重构算法 — 相对 VCP（股票与自己比）：
      1. Relative ATR 收缩：atr14 < atr_macro * vcp_atr_ratio
         atr_macro = atr14.rolling(60).mean()  — 过去 2-3 个月的平均波动率
         当突破前洗盘期，当前波动率比自身历史均值萎缩 ≥30%（默认 0.70）→ 蓄势确认
         → 解决龙头股 ATR% 4% 也被误杀的问题

      2. 价格极差收缩（保持）：
         过去 contraction_window 天的 (max-min)/min < vcp_range_pct_max

      3. 成交量收缩（可选）：
         过去 contraction_window 天的 RVOL 均值 < 1.0

    返回标记：
      vcp_active: 过去 5 天内存在 VCP 收缩
      vcp_quality: VCP 质量评分（越紧凑越高）
      vcp_atr_ratio: 当前 ATR / 宏观 ATR（越小越紧）

    Args:
        df: OHLCV DataFrame
        atr_period: ATR 计算周期
        contraction_window: 收缩检测窗口
        vcp_atr_ratio: ATR 相对收缩比率 (0.70 = 收缩 30%)
        vcp_range_pct_max: 价格极差% 上限
        vcp_vol_contraction: 是否要求缩量
        atr_macro_window: 宏观 ATR 基准窗口 (60 ≈ 一个季度)

    Returns:
        DataFrame: vcp_active, vcp_quality, vcp_atr_ratio_current, vcp_range_pct
    """
    result = pd.DataFrame(index=df.index)

    atr14 = compute_atr(df, atr_period)

    # ---- Relative ATR：股票与自身历史波动率比较 ----
    atr_macro = atr14.rolling(atr_macro_window).mean()
    atr_ratio_current = atr14 / (atr_macro + EPS)
    result['vcp_atr_ratio'] = atr_ratio_current

    # ---- 价格极差 ----
    range_pct = (
        (df['high'].rolling(contraction_window).max() -
         df['low'].rolling(contraction_window).min()) /
        df['low'].rolling(contraction_window).min()
    )
    result['vcp_range_pct'] = range_pct

    # ---- 成交量 ----
    rvol_avg = compute_rvol(df).rolling(contraction_window).mean()

    # ---- VCP 条件（相对版） ----
    vcp_now = (
        (atr_ratio_current < vcp_atr_ratio) &
        (range_pct < vcp_range_pct_max)
    )
    if vcp_vol_contraction:
        vcp_now = vcp_now & (rvol_avg < 1.0)

    result['vcp_now'] = vcp_now.astype(int)

    # 前 1~5 天内是否有 VCP 收缩
    vcp_active = pd.Series(0, index=df.index)
    for i in range(5, len(df)):
        if vcp_now.iloc[i - 5:i].sum() >= 1:
            vcp_active.iloc[i] = 1
    result['vcp_active'] = vcp_active.astype(int)

    # VCP 质量评分（ATR 收缩越深 + 价格越窄 = 分越高）
    atr_score = 1.0 - (atr_ratio_current / vcp_atr_ratio).clip(0, 1)
    range_score = 1.0 - (range_pct / vcp_range_pct_max).clip(0, 1)
    result['vcp_quality'] = ((atr_score + range_score) / 2.0).clip(0, 1)

    return result


# =============================================================================
# C. Donchian 价格突破检测
# =============================================================================

def detect_donchian_breakout(
    df: pd.DataFrame,
    donchian_period: int = 20,
) -> pd.DataFrame:
    """
    Donchian Channel Breakout — 真实价格突破前高。

    旧版仅用 ROC>2 判断突破 → 假突破泛滥。
    Mark Minervini: "价格必须创出新高，才能确认动量突破有效。"

    检测：
      highest_N  = high.rolling(N).max().shift(1)  — N 日最高价（不含当日）
      is_breakout = close > highest_N               — 收盘突破前高
      breakout_strength = (close - highest_N) / highest_N * 100  — 突破力度%

    Returns:
        DataFrame: donchian_high_N, is_donchian_breakout, breakout_strength
    """
    result = pd.DataFrame(index=df.index)
    result['donchian_high_20'] = df['high'].rolling(donchian_period).max().shift(1)
    result['donchian_low_20'] = df['low'].rolling(donchian_period).min().shift(1)

    result['is_donchian_breakout'] = (
        (df['close'] > result['donchian_high_20'])
    ).astype(int)

    result['breakout_strength'] = np.where(
        result['is_donchian_breakout'] == 1,
        (df['close'] - result['donchian_high_20']) /
        (result['donchian_high_20'] + EPS) * 100,
        0.0
    )

    return result


# =============================================================================
# D. 纯正动量突破信号生成器
# =============================================================================

def generate_roc_signals(
    df: pd.DataFrame,
    roc_period: int = 12,
    roc_threshold: float = 12.0,         # 用于做空: ROC12 < -12%
    rsi_period: int = 7,
    rsi_bull_min: float = 55,             # 动量必须强势！拒绝超卖
    rsi_bear_max: float = 45,
    rvol_threshold: float = 1.5,          # 做空放量阈值
    atr_period: int = 14,
    donchian_period: int = 20,
    vcp_contraction_window: int = 10,
    vcp_range_pct_max: float = 0.08,
    target_atr_mult: float = 2.0,
) -> pd.DataFrame:
    """
    Pure Momentum Breakout — Donchian + Relative VCP + ROC 动能共振 (A股实战版)。

    ===== 强制底线（一票否决） =====
      做多底线：
        a) close > MA20 > MA60（均线多头排列）
        b) RSI > 55（动量必须强势）
        c) close > highest_120 * 0.80（★ 距半年高点 < 20%，拒绝深坑死猫跳）

    ===== 做多触发（乘法逻辑：底线 AND 突破 AND 放量 AND VCP AND 坚决度） =====
      a) Donchian 突破：close > highest_20.shift(1)
      b) ROC 爆发力：roc12 > 5%
      c) 放量确认：RVOL > 1.5x
      d) Relative VCP：ATR14 < ATR_macro × 0.70（与自己历史比，非死板 4%）
      e) K线坚决度：(close-low)/(high-low) > 0.70（绞杀长上影避雷针）

    ===== 止损风险敞口锁 =====
      breakout_strength > 8% → 拒绝信号（涨停末端买入 RR 崩塌）
      breakout_strength 6%-8% → 置信度 -0.10

    ===== 专属止损 =====
      做多止损 = 突破当日 K 线最低价

    Returns:
        DataFrame: signal, confidence, stop_loss, target_price, direction, signal_path
    """
    df = df.copy()
    n = len(df)

    # ---- 基础指标 ----
    df['roc12'] = compute_roc(df['close'], roc_period)
    df['roc6'] = compute_roc(df['close'], 6)
    df['roc20'] = compute_roc(df['close'], 20)
    df['roc60'] = compute_roc(df['close'], 60)       # ★ 宏观趋势底蕴
    df['rsi'] = compute_rsi(df['close'], rsi_period)
    df['atr14'] = compute_atr(df, atr_period)
    df['atr_pct'] = df['atr14'] / df['close']
    df['rvol'] = compute_rvol(df, lookback=20)
    df['ma20'] = df['close'].rolling(20).mean()
    df['ma60'] = df['close'].rolling(60).mean()

    # ---- 宏观位置：半年最高价（120 日高点距离） ----
    df['highest_120'] = df['high'].rolling(120).max().shift(1)

    # ---- K 线实体坚决度：一字板安全修复 ----
    # 旧版 Bug: high==low 时 (close-low)/(0+EPS)→0 → 错杀一字涨停板！
    # 修复: 一字板/停牌根据涨跌方向强制设定 conviction
    hl_range = df['high'] - df['low'] + EPS
    prev_close = df['close'].shift(1).fillna(df['open'])

    # 向量化：一字板判定
    is_limit_board = (df['high'] == df['low'])
    is_limit_up = is_limit_board & (df['close'] > prev_close)
    is_limit_down = is_limit_board & (df['close'] < prev_close)

    # 正常 K 线：价格重心法
    df['candle_conviction'] = (df['close'] - df['low']) / hl_range
    df['candle_conviction'] = df['candle_conviction'].clip(0, 1)

    # 一字涨停板 → conviction = 1.0（全天封死涨停，最坚决！）
    df.loc[is_limit_up, 'candle_conviction'] = 1.0
    # 一字跌停板 → conviction = 0.0
    df.loc[is_limit_down, 'candle_conviction'] = 0.0

    # ---- Donchian Breakout ----
    dc = detect_donchian_breakout(df, donchian_period)
    df['donchian_high_20'] = dc['donchian_high_20']
    df['donchian_low_20'] = dc['donchian_low_20']
    df['is_donchian_breakout'] = dc['is_donchian_breakout']
    df['breakout_strength'] = dc['breakout_strength']

    # ---- VCP 波动率收缩（相对版） ----
    vcp = detect_vcp(
        df,
        atr_period=atr_period,
        contraction_window=vcp_contraction_window,
        vcp_atr_ratio=0.70,            # 当前 ATR < 宏观ATR × 70%
        vcp_range_pct_max=vcp_range_pct_max,
    )
    df['vcp_active'] = vcp['vcp_active']
    df['vcp_quality'] = vcp['vcp_quality']
    df['vcp_atr_ratio'] = vcp['vcp_atr_ratio']
    df['vcp_now'] = vcp['vcp_now']           # 用于 tight pivot 判定

    # ---- 当日 TR 爆发（突破日波动必须动若脱兔！） ----
    # 废除滞后的 atr14 > atr14.shift(5) —— 14日均值太迟钝
    # 计算当日真实波幅 vs 过去 14 天平均 TR 的比值
    prev_c = df['close'].shift(1)
    df['current_tr'] = np.maximum(
        df['high'] - df['low'],
        np.maximum(
            abs(df['high'] - prev_c),
            abs(df['low'] - prev_c)
        )
    )
    # 当天波幅 > 过去 14 天平均波幅的 1.5 倍 → 真正的「动若脱兔」
    df['tr_burst'] = df['current_tr'] > df['atr14'].shift(1) * 1.5

    # =====================================================================
    # 强制底线 — 一票否决（不满足则 signal 恒为 0）
    # =====================================================================

    # 做多底线：均线多头 + 动量强势 + 宏观高点距离锁
    # 宏观高点距离锁：真正的动量突破，起跳点必须距离半年高点 < 20%
    #   在深坑里的"突破 20 日新高"一律是死猫跳反弹，拒绝交易！
    bull_trend_ok = (
        (df['close'] > df['ma20']) &
        (df['ma20'] > df['ma60']) &
        (df['rsi'] > rsi_bull_min) &
        (df['close'] > df['highest_120'] * 0.80)              # ★ 距半年高点 < 20%
    )

    # 做空底线：均线空头 + 动量弱势
    bear_trend_ok = (
        (df['close'] < df['ma20']) &
        (df['ma20'] < df['ma60']) &
        (df['rsi'] < rsi_bear_max)
    )

    # =====================================================================
    # 做多触发条件 — 破除 ROC-VCP 互斥悖论
    # =====================================================================
    # 旧版悖论: roc12>12% 要求短期暴涨，但 VCP 要求缩量横盘 → 数学互斥！
    #
    # 新逻辑: 宏观趋势底蕴(roc60) + 微观点火(Donchian+TR burst)
    #   洗盘前该股已是强庄股(roc60>25%) → 不需要洗盘期继续暴涨
    #   突破当天 Donchian+TR burst 已足够证明动能点火

    # 宏观趋势底蕴：洗盘前 60 天已涨 > 25%（强庄股筛选）
    macro_momentum_ok = df['roc60'] > 25.0

    # VCP 紧凑贴合 (Tight Pivot)：突破前 1 或前 2 天必须处于极致收缩
    #   废除 vcp_active==1（5天内1次太宽松） → 必须是临界点爆发
    df['vcp_tight_pivot'] = (
        (df['vcp_now'].shift(1) == 1) |
        (df['vcp_now'].shift(2) == 1)
    ).astype(int)

    # K 线坚决度
    candle_conviction_ok = df['candle_conviction'] > 0.70

    # 天量爆头过滤器: 放量但不能是天量派发
    volume_ok = (df['rvol'] > 1.5) & (df['rvol'] < 4.5)

    # ===== 乘法逻辑 — 全部满足才触发 =====
    long_signal = (
        bull_trend_ok &                                     # [底线] 均线+RSI+宏观位置
        macro_momentum_ok &                                  # [底蕴] roc60 > 25%
        (df['is_donchian_breakout'] == 1) &                 # [价格] Donchian 突破前高
        (df['tr_burst'] == True) &                           # [点火] 当日 TR 爆发
        volume_ok &                                          # [量能] 1.5x < RVOL < 4.5x
        (df['vcp_tight_pivot'] == 1) &                       # [蓄势] 前1-2天极致收缩
        candle_conviction_ok                                  # [形态] 绞杀避雷针
    ).astype(int)

    # =====================================================================
    # 止损风险敞口锁 + T+1 跳空强度标记
    # =====================================================================
    breakout_overextended = df['breakout_strength'] > 6.0

    # 极度超买（> 8%）→ 直接拒绝信号
    long_signal = long_signal & ~(breakout_overextended & (df['breakout_strength'] > 8.0))

    # T+1 跳空/秒板标记: close==high 且突破力度 > 9.5%（涨停板级别）
    df['is_gap_up_breakout'] = (
        (df['close'] == df['high']) &
        (df['breakout_strength'] > 9.5)
    ).astype(int)

    # =====================================================================
    # 做空触发条件
    # =====================================================================
    short_signal = (
        bear_trend_ok &
        (df['close'] < df['donchian_low_20']) &
        (df['roc12'] < -roc_threshold) &
        (df['rvol'] > 1.2)
    ).astype(int)

    # ---- 互斥 ----
    signal = pd.Series(0, index=df.index)
    signal[long_signal == 1] = 1
    signal[(short_signal == 1) & (long_signal == 0)] = -1

    # =====================================================================
    # 置信度计算
    # =====================================================================
    confidence = pd.Series(0.0, index=df.index)

    # 做多基础 = 0.75（4 条件全满足的最低门槛已足够严格）
    confidence[signal == 1] = 0.75

    # 做空基础
    confidence[signal == -1] = 0.70

    # ---- 加分项 ----

    # VCP 紧凑度加分（vcp_quality > 0.7 → 极紧凑蓄势，窒息量）
    high_vcp = df['vcp_quality'] > 0.7
    confidence[(signal == 1) & high_vcp] = (
        confidence[(signal == 1) & high_vcp] + 0.08
    ).clip(0, 1)

    # T+1 跳空秒板加分（close==high 且突破力度 > 9.5% → 极强信号）
    gap_up = (signal == 1) & (df['is_gap_up_breakout'] == 1)
    confidence[gap_up] = (confidence[gap_up] + 0.15).clip(0, 1)

    # ROC60 强庄加分（60 天涨幅 > 50% → 超级龙头）
    roc60_strong = df['roc60'] > 50.0
    confidence[(signal == 1) & roc60_strong] = (
        confidence[(signal == 1) & roc60_strong] + 0.05
    ).clip(0, 1)

    # ---- 减分项：止损风险敞口过大 ----
    # 突破偏离度 6%-8%：置信度扣减 0.10（盈亏比退化但结构仍在）
    confidence[(signal == 1) & breakout_overextended] = (
        confidence[(signal == 1) & breakout_overextended] - 0.10
    ).clip(0.5, 1)

    # =====================================================================
    # 专属结构化止损 — 突破大阳线低点（假突破立刻跑路！）
    # =====================================================================
    df['stop_loss'] = np.nan
    df['target_price'] = np.nan

    # 做多止损 = min(突破bar low, 枢轴点*0.98) — 枢轴点防洗盘
    df.loc[signal == 1, 'stop_loss'] = np.minimum(
        df.loc[signal == 1, 'low'].values,
        df.loc[signal == 1, 'donchian_high_20'].values * 0.98
    )

    # 做空止损 = max(突破bar high, 枢轴点*1.02)
    df.loc[signal == -1, 'stop_loss'] = np.maximum(
        df.loc[signal == -1, 'high'].values,
        df.loc[signal == -1, 'donchian_low_20'].values * 1.02
    )

    # TP: 2*ATR（动量突破之后的空间交给趋势）
    df.loc[signal == 1, 'target_price'] = (
        df.loc[signal == 1, 'close'] + target_atr_mult * df.loc[signal == 1, 'atr14']
    )
    df.loc[signal == -1, 'target_price'] = (
        df.loc[signal == -1, 'close'] - target_atr_mult * df.loc[signal == -1, 'atr14']
    )

    # =====================================================================
    # 输出
    # =====================================================================
    df['signal'] = signal.astype(int)
    df['confidence'] = confidence
    df['direction'] = signal.map({1: 'bullish', -1: 'bearish', 0: 'neutral'})
    df['signal_path'] = 'none'
    df.loc[signal == 1, 'signal_path'] = 'momentum_breakout'
    df.loc[signal == -1, 'signal_path'] = 'momentum_breakdown'

    return df


# =============================================================================
# E. School-compatible interface
# =============================================================================

def compute_roc_breakout_signal(
    df_daily: pd.DataFrame,
    df_hourly: Optional[pd.DataFrame] = None,
) -> Optional[Dict[str, Any]]:
    """
    Pure Momentum Breakout signal — expert_ensemble 学派接口。

    Returns dict: signal, confidence, metadata
    """
    if df_daily is None or df_daily.empty or len(df_daily) < 70:
        return None

    try:
        result = generate_roc_signals(df_daily)
        last = result.iloc[-1]

        metadata = {
            'roc12': float(last['roc12']) if not pd.isna(last['roc12']) else None,
            'roc6': float(last['roc6']) if not pd.isna(last['roc6']) else None,
            'rsi': float(last['rsi']) if not pd.isna(last['rsi']) else None,
            'rvol': float(last['rvol']) if not pd.isna(last['rvol']) else None,
            'atr_pct': float(last['atr_pct']) if not pd.isna(last['atr_pct']) else None,
            'breakout_strength': float(last['breakout_strength']) if not pd.isna(last['breakout_strength']) else 0.0,
            'vcp_active': int(last['vcp_active']) if 'vcp_active' in last.index else 0,
            'vcp_quality': float(last['vcp_quality']) if not pd.isna(last['vcp_quality']) else 0.0,
            'donchian_high_20': float(last['donchian_high_20']) if not pd.isna(last['donchian_high_20']) else None,
            'ma20': float(last['ma20']) if not pd.isna(last['ma20']) else None,
            'ma60': float(last['ma60']) if not pd.isna(last['ma60']) else None,
            'stop_loss': float(last['stop_loss']) if not pd.isna(last['stop_loss']) else None,
            'target_price': float(last['target_price']) if not pd.isna(last['target_price']) else None,
            'signal_path': str(last['signal_path']) if 'signal_path' in last.index else 'none',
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
# Quick test
# =============================================================================

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from data_loader import get_daily_kline

    df = get_daily_kline('000012', days=300)
    if df is not None and not df.empty:
        result = generate_roc_signals(df)
        last = result.iloc[-1]

        print("=" * 64)
        print("  Pure Momentum Breakout — Donchian + VCP + ROC")
        print("=" * 64)
        print(f"\n  [Latest] Date:        {result.index[-1]}")
        print(f"  [Latest] Close:       {last['close']:.2f}")
        print(f"\n  -- Trend --")
        print(f"  MA20:                 {last['ma20']:.2f}")
        print(f"  MA60:                 {last['ma60']:.2f}")
        print(f"  Trend:                {'BULL' if last['ma20'] > last['ma60'] else 'BEAR'}")
        print(f"  Highest 120:          {last['highest_120']:.2f}")
        print(f"  Macro Dist:           {(last['close']/last['highest_120']-1)*100:.1f}% from 120d high")
        print(f"\n  -- Breakout --")
        print(f"  Donchian High 20:     {last['donchian_high_20']:.2f}")
        print(f"  Donchian Breakout:    {int(last['is_donchian_breakout'])}")
        print(f"  Breakout Strength:    {last['breakout_strength']:.2f}%")
        print(f"  Candle Conviction:    {last['candle_conviction']:.2f}  (>0.70=坚决)")
        print(f"  ROC12:               {last['roc12']:.1f}%")
        print(f"  RSI:                 {last['rsi']:.0f}")
        print(f"  RVOL:                {last['rvol']:.1f}x")
        print(f"\n  -- VCP (Relative) --")
        print(f"  VCP Active:           {int(last['vcp_active'])}")
        print(f"  VCP Quality:          {last['vcp_quality']:.2f}")
        print(f"  VCP ATR Ratio:        {last['vcp_atr_ratio']:.3f}  (<0.70=收缩>30%)")
        print(f"\n  -- Signal --")
        print(f"  Signal:               {last['signal']} ({last['direction']})")
        print(f"  Confidence:           {last['confidence']:.2%}")
        print(f"  Stop Loss:            {last['stop_loss']:.2f} (breakout bar low)")
        print(f"  Target:               {last['target_price']:.2f}")

        n_bull = (result['signal'] == 1).sum()
        n_bear = (result['signal'] == -1).sum()
        n_neutral = (result['signal'] == 0).sum()
        print(f"\n  -- Distribution ({len(result)} bars) --")
        print(f"  LONG:    {n_bull:4d}  ({n_bull/len(result)*100:5.1f}%)")
        print(f"  SHORT:   {n_bear:4d}  ({n_bear/len(result)*100:5.1f}%)")
        print(f"  NEUTRAL: {n_neutral:4d}  ({n_neutral/len(result)*100:5.1f}%)")

        recent = result[result['signal'] != 0].tail(5)
        if len(recent) > 0:
            print(f"\n  -- Last 5 Signals --")
            for idx, row in recent.iterrows():
                print(f"  {idx.date()}  {row['direction']:>8s}  conf={row['confidence']:.1%}  "
                      f"c={row['close']:.2f}  sl={row['stop_loss']:.2f}  "
                      f"roc={row['roc12']:.1f}%  vcp_q={row['vcp_quality']:.2f}  "
                      f"conv={row['candle_conviction']:.2f}")
        print()
    else:
        print("No data loaded")
