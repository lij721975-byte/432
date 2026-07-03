#!/usr/bin/env python
# volume_profile_school.py — Dalton Volume Profile + LVN + 80% Rule
"""
Volume Profile School (Mind Over Markets Edition).

Core improvements over old version:
  1. TPO Volume Apportionment: spread daily volume across ALL bins spanned
     by [low, high] — not single-point typical_price
  2. LVN detection: find local minima above/below POC for vacuum suction signals
  3. Dalton 80% Rule: Look Below and Fail (LBF) / Look Above and Fail (LAF)
  4. POC Churning penalty: avoid trading in the fair-value center

Standard school interface: compute_vp_signal(df_daily, df_hourly=None)
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from scipy.signal import find_peaks

EPS = 1e-10


class VolumeProfileSchool:
    def __init__(self, window: int = 120, num_bins: int = 40):
        self.window = window
        self.num_bins = num_bins

    def _compute_profile(self, df: pd.DataFrame) -> Dict:
        """
        TPO Volume Profile with LVN detection.

        Returns dict with poc, vah, val, lvn_up, lvn_down, bin_centers, bin_volumes
        """
        h = df['high'].values.astype(np.float64)
        l = df['low'].values.astype(np.float64)
        c = df['close'].values.astype(np.float64)
        v = df['volume'].values.astype(np.float64)
        n = len(h)

        price_min, price_max = np.min(l), np.max(h)
        if price_max <= price_min:
            mid = c[-1] if n > 0 else 0
            return {'poc': mid, 'vah': mid, 'val': mid,
                    'lvn_up': None, 'lvn_down': None}

        bins = np.linspace(price_min, price_max, self.num_bins + 1)
        vol_profile = np.zeros(self.num_bins, dtype=np.float64)

        # ---- TPO Volume Apportionment ----
        for i in range(n):
            bar_low = l[i]
            bar_high = h[i]
            bar_vol = v[i]

            if bar_high <= bar_low:
                # 一字板: 单点分配
                idx = min(self.num_bins - 1,
                          max(0, np.searchsorted(bins, c[i], side='right') - 1))
                vol_profile[idx] += bar_vol
                continue

            if bar_low >= bins[-1]:
                vol_profile[-1] += bar_vol; continue
            if bar_high <= bins[0]:
                vol_profile[0] += bar_vol; continue

            idx_low = max(0, min(self.num_bins - 1,
                           np.searchsorted(bins, bar_low, side='right') - 1))
            idx_high = max(0, min(self.num_bins - 1,
                            np.searchsorted(bins, bar_high, side='right') - 1))

            n_spanned = idx_high - idx_low + 1
            if n_spanned <= 0:
                vol_profile[max(0, min(self.num_bins - 1, idx_low))] += bar_vol
            else:
                vpb = bar_vol / n_spanned
                for k in range(idx_low, idx_high + 1):
                    vol_profile[k] += vpb

        total_vol = vol_profile.sum()
        if total_vol <= 0:
            mid = (price_min + price_max) / 2
            return {'poc': mid, 'vah': mid, 'val': mid,
                    'lvn_up': None, 'lvn_down': None}

        bin_centers = (bins[:-1] + bins[1:]) / 2.0

        # ---- POC ----
        poc_idx = np.argmax(vol_profile)
        poc = bin_centers[poc_idx]

        # ---- Value Area (70%) ----
        l_idx = r_idx = poc_idx
        cum = vol_profile[poc_idx]
        while cum < total_vol * 0.70 and (l_idx > 0 or r_idx < self.num_bins - 1):
            vl = vol_profile[l_idx - 1] if l_idx > 0 else 0
            vr = vol_profile[r_idx + 1] if r_idx < self.num_bins - 1 else 0
            if vl >= vr and l_idx > 0:
                l_idx -= 1; cum += vol_profile[l_idx]
            elif r_idx < self.num_bins - 1:
                r_idx += 1; cum += vol_profile[r_idx]
            elif l_idx > 0:
                l_idx -= 1; cum += vol_profile[l_idx]
            else:
                break

        vah = float(bin_centers[r_idx])
        val = float(bin_centers[l_idx])

        # ---- LVN detection (local minima on inverted profile) ----
        avg_vol = total_vol / self.num_bins
        inverted = -vol_profile
        peaks_inv, _ = find_peaks(inverted, prominence=avg_vol * 0.2)

        lvn_up = None
        lvn_down = None
        for pk in peaks_inv:
            if pk > poc_idx:
                if lvn_up is None or vol_profile[pk] < vol_profile[lvn_up]:
                    lvn_up = pk
            elif pk < poc_idx:
                if lvn_down is None or vol_profile[pk] < vol_profile[lvn_down]:
                    lvn_down = pk

        return {
            'poc': float(poc),
            'vah': vah,
            'val': val,
            'lvn_up': float(bin_centers[lvn_up]) if lvn_up is not None else None,
            'lvn_down': float(bin_centers[lvn_down]) if lvn_down is not None else None,
            'bin_centers': bin_centers,
            'bin_volumes': vol_profile,
            'poc_idx': poc_idx,
        }

    def _generate(self, df: pd.DataFrame) -> Optional[Dict]:
        c = df['close'].values.astype(np.float64)
        h = df['high'].values.astype(np.float64)
        l = df['low'].values.astype(np.float64)
        v = df['volume'].values.astype(np.float64)
        o = df['open'].values.astype(np.float64)
        n = len(c)

        sub = df.iloc[-self.window:]
        profile = self._compute_profile(sub)

        poc = profile['poc']
        vah = profile['vah']
        val = profile['val']
        lvn_up = profile['lvn_up']
        lvn_down = profile['lvn_down']

        cp = c[-1]
        lp = l[-1]
        hp = h[-1]
        op = o[-1]
        vol_now = v[-1]
        vol_ma5 = np.mean(v[-5:]) if n >= 5 else vol_now

        score = 0.0
        reasons = []

        # =================================================================
        # 做多: LVN 真空抽吸 (LVN Suction)
        # =================================================================
        if cp > vah and lvn_up is not None and lvn_up > cp and vol_now > vol_ma5:
            score += 0.35
            reasons.append(f'LVN真空突破: price>{vah:.2f}, LVN_up={lvn_up:.2f}')

        # =================================================================
        # 做多: Look Below and Fail (Dalton 80% Rule)
        # =================================================================
        # 今日: 跌破 VAL 但收盘收回
        lbf_today = (lp < val) and (cp > val)
        # 昨日跌破但昨日收回 + 今日站稳VAL之上
        if n >= 2:
            lbf_yesterday = (l[-2] < val) and (c[-2] > val) and (cp > val)
        else:
            lbf_yesterday = False

        if lbf_today:
            score += 0.30
            reasons.append(f'Look Below & Fail: 假跌破VAL({val:.2f})收回')
        elif lbf_yesterday:
            score += 0.25
            reasons.append(f'LBF confirm: 昨日假跌破，今日站稳VAL之上')

        # =================================================================
        # 做空: Look Above and Fail (假突破 VAH)
        # =================================================================
        if n >= 2:
            laf = (h[-2] > vah) and (cp < vah)
            if laf:
                score -= 0.30
                reasons.append(f'Look Above & Fail: 假突破VAH({vah:.2f})回落')

        # =================================================================
        # POC 引力（保留但降权）
        # =================================================================
        if n >= 2:
            yesterday_close = c[-2]
            # 回踩 POC 获支撑（轻微加分，但被 churning 扣分抵消）
            if yesterday_close > poc and lp <= poc * 1.02 and cp > poc:
                score += 0.10
                reasons.append(f'回踩POC({poc:.2f})获支撑')

            # POC 阻力回落
            if cp < poc and hp >= poc * 0.98 and cp < op:
                score -= 0.15
                reasons.append(f'POC({poc:.2f})受阻回落')

        # =================================================================
        # Value Area 位置
        # =================================================================
        if cp > vah:
            score += 0.10
            reasons.append('价格在VA上方(趋势)')
        elif cp < val:
            score -= 0.10
            reasons.append('价格在VA下方(弱势)')

        # =================================================================
        # POC Churning 惩罚（价值区中心禁止频繁交易）
        # =================================================================
        poc_dist = abs(cp - poc) / (poc + EPS)
        if poc_dist < 0.02:
            if score > 0:
                score -= 0.15
                reasons.append('POC震荡区(churning)-减分')
            elif score < 0:
                score += 0.10
                reasons.append('POC震荡区-空头减分')

        # =================================================================
        # 放量确认
        # =================================================================
        vol_ratio = vol_now / (vol_ma5 + EPS)
        if vol_ratio > 1.5 and score > 0:
            score += 0.08
            reasons.append(f'放量{vol_ratio:.1f}x确认')

        score = np.clip(score, -1.0, 1.0)
        direction = 'bullish' if score > 0.06 else ('bearish' if score < -0.06 else 'neutral')
        conf = min(abs(score) * 1.2, 0.90)

        return {
            'direction': direction,
            'score': round(float(score), 3),
            'confidence': round(float(conf), 3),
            'reasons': reasons[:5],
            'poc': round(poc, 2),
            'vah': round(vah, 2),
            'val': round(val, 2),
            'lvn_up': round(lvn_up, 2) if lvn_up else None,
            'lvn_down': round(lvn_down, 2) if lvn_down else None,
        }

    def compute_signal(self, df: pd.DataFrame) -> Optional[Dict]:
        if df is None or len(df) < self.window:
            return None
        return self._generate(df)

    def compute_signal_series(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        out = pd.DataFrame(index=df.index,
                           columns=['direction', 'confidence', 'score', 'poc', 'vah', 'val'])
        out['direction'] = 'neutral'; out['confidence'] = 0.0; out['score'] = 0.0
        out['poc'] = np.nan; out['vah'] = np.nan; out['val'] = np.nan
        if n < self.window:
            return out
        for i in range(self.window, n):
            r = self._generate(df.iloc[:i + 1])
            if r:
                out.iloc[i, 0] = r['direction']
                out.iloc[i, 1] = r['confidence']
                out.iloc[i, 2] = r['score']
                out.iloc[i, 3] = r['poc']
                out.iloc[i, 4] = r['vah']
                out.iloc[i, 5] = r['val']
        return out


# School-compatible interface
_school = VolumeProfileSchool()


def compute_vp_signal(df_daily, df_hourly=None):
    if df_daily is None or len(df_daily) < 120:
        return None
    try:
        r = _school.compute_signal(df_daily)
        if not r:
            return None
        return {
            'signal': r['direction'],
            'confidence': r['confidence'],
            'metadata': {
                'score': r['score'],
                'reasons': r['reasons'],
                'poc': r['poc'],
                'vah': r['vah'],
                'val': r['val'],
                'lvn_up': r['lvn_up'],
                'lvn_down': r['lvn_down'],
            }
        }
    except Exception:
        return None
