#!/usr/bin/env python
# mean_reversion_school.py
"""
Mean Reversion School — 进阶自适应均值回归学派 (A股实战版)
=============================================================
核心重构升级 (Anti-Falling-Knife Engine):
  1. 波动率自适应 (Volatility-Adaptive): BIAS 阈值不再固定，基于 ATR 动态伸缩。
  2. 恐慌衰竭确认 (Volume Capitulation): 左侧抄底必须配合爆量或长下影线。
  3. 宏观趋势过滤 (Regime Shift Veto): 均线空头排列下，无极度恐慌盘坚决不抄底。
  4. 盈亏比与网格边界 (Trade Management): 强制输出 target_price 和 stop_loss，
     为网格交易(Grid Trading)提供基准。

Author: Chief Alpha Miner — Wall Street Quant Research
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


class MeanReversionSchool:
    def __init__(
        self,
        bb_period: int = 20,
        bb_std: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 35.0,
        rsi_overbought: float = 65.0,
        bias_period: int = 20,
        adx_period: int = 14,
        adx_trend_threshold: float = 22.0,
        kc_period: int = 20,
        kc_atr_mult: float = 1.5,
        ma60_period: int = 60,       # 宏观趋势周期
        vol_ma_period: int = 20,     # 成交量基准周期(改长以识别爆量)
    ):
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.bias_period = bias_period
        self.adx_period = adx_period
        self.adx_trend_threshold = adx_trend_threshold
        self.kc_period = kc_period
        self.kc_atr_mult = kc_atr_mult
        self.ma60_period = ma60_period
        self.vol_ma_period = vol_ma_period

    # ==================================================================
    # Public API
    # ==================================================================

    def compute_signal(self, df: pd.DataFrame) -> Optional[Dict]:
        if df is None or len(df) < max(self.bb_period, self.adx_period, self.ma60_period) + 5:
            return None

        indicators = self._compute_indicators(df)
        if indicators is None:
            return None

        return self._generate_signal(indicators)

    def compute_signal_series(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        if n < self.ma60_period:
            return pd.DataFrame(index=df.index,
                data={'direction': 'neutral', 'score': 0.0, 'confidence': 0.0})

        ind = self._compute_all_indicators_vectorized(df)
        signals = self._generate_signals_vectorized(ind)
        return signals

    # ==================================================================
    # Indicator computation (fully vectorized / single)
    # ==================================================================

    def _compute_indicators(self, df: pd.DataFrame) -> Optional[Dict]:
        c = df['close'].values.astype(np.float64)
        h = df['high'].values.astype(np.float64)
        l = df['low'].values.astype(np.float64)
        o = df['open'].values.astype(np.float64)
        v = df['volume'].values.astype(np.float64)
        n = len(c)

        # ── 均线与宏观趋势 ──
        ma20 = np.mean(c[-self.bb_period:])
        ma60 = np.mean(c[-self.ma60_period:])
        is_bull_regime = c[-1] > ma60

        # ── Keltner Channel & ATR (用于自适应波动率) ──
        tr_arr = np.maximum(h[-self.kc_period:] - l[-self.kc_period:],
                  np.maximum(np.abs(h[-self.kc_period:] - np.roll(c[-self.kc_period:], 1)),
                             np.abs(l[-self.kc_period:] - np.roll(c[-self.kc_period:], 1))))
        atr_kc = np.mean(tr_arr)
        ema_kc = np.mean(c[-self.kc_period:])
        kc_upper = ema_kc + self.kc_atr_mult * atr_kc
        kc_lower = ema_kc - self.kc_atr_mult * atr_kc

        # 【实战补全1】自适应 BIAS 阈值：高弹性股容忍度高，织布机容忍度低
        atr_pct = atr_kc / (c[-1] + 1e-10)
        dynamic_bias_thresh = max(0.03, min(atr_pct * 1.5, 0.15))

        # ── Bollinger Bands ──
        std20 = np.std(c[-self.bb_period:], ddof=1)
        bb_upper = ma20 + self.bb_std * std20
        bb_lower = ma20 - self.bb_std * std20

        # ── RSI ──
        delta = np.diff(c[-(self.rsi_period + 1):])
        gain = np.sum(delta[delta > 0]) if np.any(delta > 0) else 0.0
        loss = -np.sum(delta[delta < 0]) if np.any(delta < 0) else 0.0
        avg_gain = gain / self.rsi_period
        avg_loss = loss / self.rsi_period
        rsi = 100.0 - 100.0 / (1.0 + avg_gain / (avg_loss + 1e-10)) if avg_loss > 0 else 100.0

        # ── BIAS ──
        ma20_bias = np.mean(c[-self.bias_period:])
        bias = (c[-1] - ma20_bias) / ma20_bias if ma20_bias > 0 else 0.0

        # ── ADX ──
        adx = self._compute_adx_single(h, l, c, self.adx_period)

        # ── 爆量与恐慌确认 (Volume Capitulation) ──
        vol_ma20 = np.mean(v[-self.vol_ma_period:])
        vol_surge = v[-1] / vol_ma20 if vol_ma20 > 0 else 1.0

        # ── Candle geometry ──
        body = abs(c[-1] - o[-1])
        candle_range = h[-1] - l[-1]
        body_pct = body / (candle_range + 1e-10)
        lower_shadow = (min(o[-1], c[-1]) - l[-1]) / (candle_range + 1e-10)
        is_bullish = c[-1] > o[-1]

        # 恐慌盘衰竭确认: 爆量(>1.8倍) 且 有明显的下影线或阳线反击
        capitulation_confirmed = (vol_surge > 1.8) and (lower_shadow > 0.4 or is_bullish)

        squeeze = (bb_upper < kc_upper) and (bb_lower > kc_lower)

        return {
            'close': c[-1], 'low': l[-1], 'ma20': ma20, 'ma60': ma60,
            'bb_upper': bb_upper, 'bb_lower': bb_lower,
            'rsi': rsi, 'bias': bias, 'adx': adx,
            'atr': atr_kc, 'dynamic_bias_thresh': dynamic_bias_thresh,
            'is_bull_regime': is_bull_regime,
            'vol_surge': vol_surge, 'capitulation_confirmed': capitulation_confirmed,
            'kc_upper': kc_upper, 'kc_lower': kc_lower,
            'is_bullish': is_bullish, 'body_pct': body_pct,
            'lower_shadow_pct': lower_shadow, 'squeeze': squeeze,
        }

    # ==================================================================
    # Signal generation (single)
    # ==================================================================

    def _generate_signal(self, ind: Dict) -> Dict:
        score = 0.0
        reasons = []
        c = ind['close']

        buy_conditions = 0
        buy_total = 5

        # 1. 价格跌破动态布林下轨或KC通道
        if c < ind['bb_lower']:
            buy_conditions += 1
            reasons.append(f'击穿BB下轨')
        elif c < ind['kc_lower']:
            buy_conditions += 0.5

        # 2. RSI 与动态乖离共振
        if ind['rsi'] < self.rsi_oversold and ind['bias'] < -ind['dynamic_bias_thresh']:
            buy_conditions += 1
            reasons.append(f'RSI超卖 & 极度乖离(BIAS<{-ind["dynamic_bias_thresh"]:.1%})')
        elif ind['rsi'] < self.rsi_oversold + 10:
            buy_conditions += 0.5

        # 3. K线形态抗跌确认
        if ind['is_bullish'] or ind['lower_shadow_pct'] > 0.5:
            buy_conditions += 1

        # 4. 避免单边强趋势
        if ind['adx'] < self.adx_trend_threshold:
            buy_conditions += 1

        # 【实战补全2 & 4】宏观趋势降维与恐慌爆量过滤
        macro_ok = False
        if ind['is_bull_regime']:
            buy_conditions += 1  # 顺大势的良性回调
            macro_ok = True
        else:
            # 熊市主跌浪中，除非出现史诗级爆量下影线（恐慌衰竭），否则禁止接刀
            if ind['capitulation_confirmed']:
                buy_conditions += 1
                macro_ok = True
                reasons.append(f'熊市爆量衰竭(Vol: {ind["vol_surge"]:.1f}x)')
            else:
                reasons.append('空头排列且无爆量衰竭→拒绝接刀')

        # ── 止盈止损计算 (Trade Management) ──
        # 回归目标位：MA20
        target_price = ind['ma20']
        # 止损位：最低价向下让渡 0.5 倍 ATR，防止被精准扫损
        stop_loss = ind['low'] - ind['atr'] * 0.5
        # 盈亏比计算
        risk = c - stop_loss + 1e-10
        reward = target_price - c
        rr_ratio = reward / risk

        buy_score = buy_conditions / buy_total
        sell_score = 1.0 if (c > ind['bb_upper'] and ind['rsi'] > self.rsi_overbought) else 0.0

        net_score = buy_score - sell_score
        confidence = min(abs(net_score) * 1.2, 0.95)

        # 盈亏比与宏观一票否决
        if not macro_ok or (net_score > 0 and rr_ratio < 1.0):
            net_score = 0
            confidence = 0
            if rr_ratio < 1.0:
                reasons.append(f'盈亏比过低({rr_ratio:.1f})→放弃')

        if net_score > 0.4:
            direction = 'bullish'
        elif net_score < -0.4:
            direction = 'bearish'
        else:
            direction = 'neutral'

        return {
            'direction': direction,
            'score': round(net_score, 3),
            'confidence': round(confidence, 3),
            'reasons': reasons[:5],
            'metadata': {
                'target_price': round(target_price, 2) if direction == 'bullish' else None,
                'stop_loss': round(stop_loss, 2) if direction == 'bullish' else None,
                'rr_ratio': round(rr_ratio, 2) if direction == 'bullish' else 0.0,
                'dynamic_bias_thresh': round(ind['dynamic_bias_thresh'], 3),
                'fallback_strategy': 'grid_trading'  # 通知上层引擎启用网格降本
            }
        }

    @staticmethod
    def _compute_adx_single(h, l, c, period=14):
        n = len(h)
        if n < period + 1: return 20.0
        tr_arr = np.maximum(h[-period:] - l[-period:],
                  np.maximum(np.abs(h[-period:] - np.roll(c[-period:], 1)),
                             np.abs(l[-period:] - np.roll(c[-period:], 1))))
        atr = np.mean(tr_arr)
        if atr <= 0: return 20.0
        up_move = np.diff(h[-(period + 1):])
        down_move = -np.diff(l[-(period + 1):])
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        plus_di = 100.0 * np.mean(plus_dm) / atr
        minus_di = 100.0 * np.mean(minus_dm) / atr
        dx = 100.0 * abs(plus_di - minus_di) / max(plus_di + minus_di, 1e-10)
        return float(dx)

    # ==================================================================
    # Vectorized computation (all bars)
    # ==================================================================

    def _compute_all_indicators_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df['close']
        h = df['high']
        l = df['low']
        o = df['open']
        v = df['volume']

        out = pd.DataFrame(index=df.index)

        ma20 = c.rolling(self.bb_period, min_periods=self.bb_period // 2).mean()
        ma60 = c.rolling(self.ma60_period, min_periods=self.ma60_period // 2).mean()
        std20 = c.rolling(self.bb_period, min_periods=self.bb_period // 2).std(ddof=1)
        
        out['ma20'] = ma20
        out['ma60'] = ma60
        out['is_bull_regime'] = c > ma60

        out['bb_upper'] = ma20 + self.bb_std * std20
        out['bb_lower'] = ma20 - self.bb_std * std20

        delta = c.diff()
        gain = delta.clip(lower=0).rolling(self.rsi_period, min_periods=self.rsi_period // 2).mean()
        loss = (-delta.clip(upper=0)).rolling(self.rsi_period, min_periods=self.rsi_period // 2).mean()
        out['rsi'] = 100.0 - 100.0 / (1.0 + gain / (loss + 1e-10))

        out['bias'] = (c - ma20) / ma20.replace(0, np.nan)

        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        atr_kc = tr.rolling(self.kc_period, min_periods=self.kc_period // 2).mean()
        out['atr'] = atr_kc
        
        # 动态 BIAS 阈值
        atr_pct = atr_kc / c.replace(0, np.nan)
        out['dynamic_bias_thresh'] = (atr_pct * 1.5).clip(lower=0.03, upper=0.15)

        atr_adx = tr.rolling(self.adx_period, min_periods=self.adx_period // 2).mean()
        up = h.diff()
        dn = -l.diff()
        p_dm = np.where((up > dn) & (up > 0), up, 0)
        m_dm = np.where((dn > up) & (dn > 0), dn, 0)
        p_di = 100.0 * pd.Series(p_dm, index=df.index).rolling(self.adx_period, min_periods=self.adx_period // 2).mean() / atr_adx.replace(0, np.nan)
        m_di = 100.0 * pd.Series(m_dm, index=df.index).rolling(self.adx_period, min_periods=self.adx_period // 2).mean() / atr_adx.replace(0, np.nan)
        dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di).replace(0, np.nan)
        out['adx'] = dx.rolling(self.adx_period, min_periods=self.adx_period // 2).mean()

        vol_ma20 = v.rolling(self.vol_ma_period, min_periods=5).mean()
        out['vol_surge'] = v / vol_ma20.replace(0, np.nan)

        body = (c - o).abs()
        candle_range = h - l
        out['is_bullish'] = c > o
        out['lower_shadow_pct'] = (o.combine(c, min) - l) / (candle_range + 1e-10)
        
        out['capitulation_confirmed'] = (out['vol_surge'] > 1.8) & ((out['lower_shadow_pct'] > 0.4) | out['is_bullish'])
        out['close'] = c
        out['low'] = l

        return out.ffill().fillna(0.0)

    def _generate_signals_vectorized(self, ind: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=ind.index)
        out['direction'] = 'neutral'
        c = ind['close']

        cond_a = (c < ind['bb_lower']).astype(float)
        cond_b = ((ind['rsi'] < self.rsi_oversold) & (ind['bias'] < -ind['dynamic_bias_thresh'])).astype(float)
        cond_c = (ind['is_bullish'] | (ind['lower_shadow_pct'] > 0.5)).astype(float)
        cond_d = (ind['adx'] < self.adx_trend_threshold).astype(float)
        
        macro_ok = ind['is_bull_regime'] | ind['capitulation_confirmed']
        cond_e = ind['is_bull_regime'].astype(float) + (ind['capitulation_confirmed'] & ~ind['is_bull_regime']).astype(float)

        buy_score = (cond_a + cond_b + cond_c + cond_d + cond_e) / 5.0
        sell_score = ((c > ind['bb_upper']) & (ind['rsi'] > self.rsi_overbought)).astype(float)

        net_score = buy_score - sell_score
        
        # 止盈止损计算
        out['target_price'] = ind['ma20']
        out['stop_loss'] = ind['low'] - ind['atr'] * 0.5
        risk = c - out['stop_loss'] + 1e-10
        reward = out['target_price'] - c
        out['rr_ratio'] = reward / risk

        confidence = np.clip(np.abs(net_score) * 1.2, 0.0, 0.95)

        # 宏观趋势与盈亏比过滤
        invalid_mask = (~macro_ok) | ((net_score > 0) & (out['rr_ratio'] < 1.0))
        confidence[invalid_mask] = 0.0
        net_score[invalid_mask] = 0.0

        out['score'] = np.round(net_score, 3)
        out['confidence'] = np.round(confidence, 3)
        out.loc[net_score > 0.4, 'direction'] = 'bullish'
        out.loc[net_score < -0.4, 'direction'] = 'bearish'

        return out


_school = MeanReversionSchool()

def compute_mean_reversion_signal(df_daily, df_hourly=None):
    if df_daily is None or df_daily.empty or len(df_daily) < 60:
        return None
    try:
        result = _school.compute_signal(df_daily)
        if result is None:
            return None
        return {
            'signal': result['direction'],
            'confidence': result['confidence'],
            'metadata': result.get('metadata', {})
        }
    except Exception:
        return None