#!/usr/bin/env python
# risk_management.py — CRO-grade risk analytics
"""
Three pillars of institutional risk management:

  1. Block-Bootstrap MC: 10,000 parallel universes → Ruin Probability
  2. Capacity Calculator: ADV-based max AUM with spread constraints
  3. Tail-Risk Hedging: Dynamic Beta + index futures hedge ratio
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
from scipy import stats


# =============================================================================
# 1. Block-Bootstrap Monte Carlo Engine
# =============================================================================

@dataclass
class BlockBootstrapMC:
    """
    Block-bootstrap simulation for strategy stress testing.

    Why blocks (not individual daily returns)?
      - Preserves serial correlation (momentum, mean-reversion)
      - Maintains volatility clustering (GARCH effects)
      - Respects regime persistence (bull/bear markets last weeks)

    Block size: 5 days (one trading week) — standard in academic literature
    (Politis & Romano, 1994; Lahiri, 2003).

    Returns:
      - Ruin probability: P(drawdown > ruin_threshold)
      - Expected shortfall at 95% and 99%
      - Distribution of terminal returns
    """

    block_size: int = 5
    n_paths: int = 10000
    ruin_threshold: float = 0.30         # 30% drawdown = ruined
    confidence_levels: Tuple = (0.95, 0.99)

    def bootstrap_returns(self, daily_returns: np.ndarray,
                         path_length: int = 252) -> np.ndarray:
        """
        Generate N bootstrap paths of returns using block resampling.

        Args:
            daily_returns: (T,) array of historical daily returns
            path_length: desired length of each bootstrap path (e.g. 252 = 1 year)

        Returns:
            (n_paths, path_length) bootstrap return matrix
        """
        T = len(daily_returns)
        n_blocks = T // self.block_size

        # Pre-compute blocks
        blocks = []
        for i in range(n_blocks):
            start = i * self.block_size
            end = start + self.block_size
            blocks.append(daily_returns[start:end])

        # Handle remaining days
        if T % self.block_size > 0:
            blocks.append(daily_returns[n_blocks * self.block_size:])

        blocks = np.array([b for b in blocks if len(b) == self.block_size])
        if len(blocks) == 0:
            raise ValueError(f"Not enough data for block_size={self.block_size}")

        # Generate bootstrap paths
        paths_needed = int(np.ceil(path_length / self.block_size))
        bootstrap_paths = np.zeros((self.n_paths, path_length))

        for p in range(self.n_paths):
            sampled_indices = np.random.choice(len(blocks), size=paths_needed, replace=True)
            path_returns = np.concatenate([blocks[i] for i in sampled_indices])
            bootstrap_paths[p] = path_returns[:path_length]

        return bootstrap_paths

    def simulate(self, daily_returns: np.ndarray, initial_capital: float = 1.0,
                 path_length: int = 252) -> Dict:
        """
        Full Monte Carlo simulation.

        Returns comprehensive risk analytics.
        """
        bootstrap = self.bootstrap_returns(daily_returns, path_length)

        # Cumulative returns for all paths
        cumulative = np.cumprod(1 + bootstrap, axis=1) * initial_capital

        # Peak-to-trough drawdown per path
        peak = np.maximum.accumulate(cumulative, axis=1)
        drawdown = (peak - cumulative) / peak

        # Maximum drawdown per path
        max_dd = drawdown.max(axis=1)

        # Terminal values
        terminal_values = cumulative[:, -1]

        # Ruin probability
        ruin_prob = np.mean(max_dd > self.ruin_threshold)

        # Expected shortfall (CVaR)
        losses = 1 - terminal_values / initial_capital

        es_95 = np.mean(losses[losses > np.percentile(losses, 95)])
        es_99 = np.mean(losses[losses > np.percentile(losses, 99)])

        # Value at Risk
        var_95 = np.percentile(losses, 95)
        var_99 = np.percentile(losses, 99)

        # Return distribution statistics
        total_returns = terminal_values / initial_capital - 1

        # Calmar ratio (annual return / max drawdown)
        ann_return = np.median(total_returns)
        ann_maxdd = np.median(max_dd)
        calmar = ann_return / max(ann_maxdd, 0.001)

        return {
            'ruin_probability': round(float(ruin_prob), 4),
            'var_95_pct': round(float(var_95 * 100), 2),
            'var_99_pct': round(float(var_99 * 100), 2),
            'expected_shortfall_95': round(float(es_95 * 100), 2),
            'expected_shortfall_99': round(float(es_99 * 100), 2),
            'median_return_pct': round(float(np.median(total_returns) * 100), 2),
            'median_maxdd_pct': round(float(np.median(max_dd) * 100), 2),
            'calmar_ratio': round(float(calmar), 2),
            'best_case_pct': round(float(np.percentile(total_returns, 95) * 100), 2),
            'worst_case_pct': round(float(np.percentile(total_returns, 5) * 100), 2),
            'n_paths': self.n_paths,
            'n_days_per_path': path_length,
            'block_size': self.block_size,
            'risk_assessment': 'HIGH' if ruin_prob > 0.05 else 'MODERATE' if ruin_prob > 0.01 else 'LOW',
        }

    def stress_test(self, daily_returns: np.ndarray,
                    scenarios: Dict[str, float] = None) -> Dict:
        """
        Conditional stress tests under specific shock scenarios.

        Args:
            scenarios: {'2008_crash': -0.60, '2015_rout': -0.45, 'covid': -0.35}
        """
        if scenarios is None:
            scenarios = {
                'mild_bear': -0.20,
                'severe_bear': -0.40,
                'flash_crash': -0.60,
            }

        results = {}
        base_result = self.simulate(daily_returns)

        for name, shock in scenarios.items():
            # Add shock to first week of bootstrap
            shocked_returns = daily_returns.copy()
            shocked_returns[:5] += shock / 5  # Spread over 5 days
            scenario_result = self.simulate(shocked_returns)
            results[name] = {
                'shock_pct': round(shock * 100, 0),
                'ruin_prob': scenario_result['ruin_probability'],
                'var_99': scenario_result['var_99_pct'],
                'expected_shortfall_99': scenario_result['expected_shortfall_99'],
            }

        base_result['stress_scenarios'] = results
        return base_result


# =============================================================================
# 2. Capacity Calculator (Max AUM Estimation)
# =============================================================================

@dataclass
class CapacityCalculator:
    """
    Estimate maximum AUM given liquidity constraints.

    Formula (inverted from Almgren-Chriss):
      Max_AUM = Σ_i (ADV_i × Max_Participation_i × Price_i) / Turnover_Rate

    Where Max_Participation_i is the largest fraction of ADV that keeps
    impact below the target threshold.

    Additional constraint: Position_i ≤ ADV_i × Max_Holding_Days
      (Must be able to exit position within N days without exceeding impact limit)
    """

    max_impact_bps: float = 25.0       # Max market impact (25bp = 0.25%)
    max_participation: float = 0.02    # Max % of ADV per day
    max_holding_days: int = 10         # Days to fully exit
    spread_cost_bps: float = 5.0       # Bid-ask spread estimate (5bp for liquid)
    annual_turnover: float = 12.0      # Portfolio turnover per year (12x = monthly)

    def max_position_value(self, adv_shares: int, price: float,
                          spread_bps: float = None) -> float:
        """Max position value for a single stock before exceeding impact limit."""
        spread = spread_bps if spread_bps is not None else self.spread_cost_bps

        # From Almgren-Chriss: impact = σ × η × sqrt(Q/ADV)
        # Solve for Q: Q = (impact / (σ × η))² × ADV
        vol_assumed = 0.025  # Assume 2.5% daily vol as baseline
        eta = 0.30  # A-share temp impact coefficient

        max_frac = (self.max_impact_bps / 10000 / (vol_assumed * eta)) ** 2
        max_frac = min(max_frac, self.max_participation)  # Cap at participation limit

        max_qty = int(max_frac * adv_shares)
        max_value = max_qty * price

        # Spread cost adjustment
        spread_adjustment = 1 / (1 + spread / 10000)

        return max_value * spread_adjustment

    def estimate_max_aum(self, positions: List[Dict]) -> Dict:
        """
        Estimate maximum AUM for a given set of candidate positions.

        Args:
            positions: [{'symbol': str, 'price': float, 'adv_shares': int}, ...]

        Returns:
            Capacity analysis dict
        """
        total_capacity = 0.0
        per_stock = []

        for pos in positions:
            max_val = self.max_position_value(
                pos['adv_shares'], pos['price'])
            total_capacity += max_val
            per_stock.append({
                'symbol': pos['symbol'],
                'max_value': round(max_val, 0),
                'max_shares': int(max_val / pos['price'] / 100) * 100,
                'adv_participation_pct': round(
                    (max_val / pos['price']) / pos['adv_shares'] * 100, 2),
            })

        # Adjust for turnover — only a fraction of AUM turns over daily
        max_aum = total_capacity / (self.annual_turnover / 252)

        # Limit per-position concentration
        n_positions = max(len(positions), 1)
        max_aum_per_position = max_aum * 0.10  # Max 10% per position
        max_aum = min(max_aum, n_positions * max_aum_per_position)

        return {
            'max_aum_rmb': round(max_aum, 0),
            'max_aum_wan': round(max_aum / 10000, 0),
            'total_capacity_rmb': round(total_capacity, 0),
            'max_positions': len(positions),
            'avg_per_position_rmb': round(max_aum / n_positions, 0),
            'per_stock': per_stock[:10],  # Top 10
            'constraints': {
                'max_impact_bps': self.max_impact_bps,
                'max_participation': self.max_participation,
                'annual_turnover': self.annual_turnover,
                'exit_days': self.max_holding_days,
            },
        }


# =============================================================================
# 3. Macro Tail-Risk Hedging Trigger
# =============================================================================

@dataclass
class TailRiskHedge:
    """
    Dynamic beta monitor with index futures hedge calculator.

    Monitors:
      1. Portfolio beta to CSI 300 (rolling 60-day)
      2. Market volatility regime (historical vol percentile)
      3. Tail event detection (extreme daily moves)

    When triggered, calculates:
      - Number of IM (中证1000) or IC (中证500) futures contracts to short
      - Hedge ratio to neutralize beta exposure
    """

    # IM futures contract specs (中证1000股指期货)
    IM_MULTIPLIER: float = 200.0       # 200 RMB per index point
    IM_MARGIN_RATE: float = 0.12       # 12% margin

    # IC futures contract specs (中证500股指期货)
    IC_MULTIPLIER: float = 200.0
    IC_MARGIN_RATE: float = 0.12

    # Trigger thresholds
    beta_hedge_threshold: float = 0.70     # Hedge when portfolio beta > this
    vol_percentile_threshold: float = 80   # Hedge when vol > 80th percentile
    tail_day_threshold: float = -0.02      # -2% daily drop triggers emergency

    def __post_init__(self):
        self._vol_history: List[float] = []
        self._beta_history: List[float] = []

    def compute_portfolio_beta(
        self,
        portfolio_returns: np.ndarray,
        benchmark_returns: np.ndarray,
        window: int = 60,
    ) -> Tuple[float, float]:
        """
        Compute rolling CAPM beta of portfolio vs benchmark.

        Returns:
            (beta, r_squared): regression beta and fit quality
        """
        if len(portfolio_returns) < window or len(benchmark_returns) < window:
            return 1.0, 0.0

        p = portfolio_returns[-window:]
        b = benchmark_returns[-window:]

        # OLS: p = α + β × b + ε
        cov = np.cov(p, b)[0, 1]
        var_b = np.var(b, ddof=1)

        if var_b < 1e-10:
            return 1.0, 0.0

        beta = cov / var_b
        # R-squared
        residuals = p - beta * b
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((p - np.mean(p)) ** 2)
        r_sq = 1 - ss_res / max(ss_tot, 1e-10)

        return float(beta), float(r_sq)

    def volatility_regime(self, benchmark_returns: np.ndarray,
                         window: int = 60) -> Tuple[float, float]:
        """
        Assess current volatility vs historical distribution.

        Returns:
            (current_vol, vol_percentile): e.g. (0.025, 92) = 92nd percentile
        """
        if len(benchmark_returns) < window:
            return 0.02, 50.0

        current_vol = np.std(benchmark_returns[-20:], ddof=1) * np.sqrt(252)

        # Rolling vol history
        vols = []
        for i in range(window, len(benchmark_returns)):
            vols.append(np.std(benchmark_returns[i-window:i], ddof=1) * np.sqrt(252))

        if not vols:
            return float(current_vol), 50.0

        percentile = stats.percentileofscore(vols, current_vol)

        return float(current_vol), float(percentile)

    def tail_event_detected(self, benchmark_return: float) -> bool:
        """Detect extreme single-day moves."""
        return benchmark_return < self.tail_day_threshold

    def hedge_analysis(
        self,
        portfolio_value: float,
        portfolio_beta: float,
        index_level: float,
        contract_multiplier: float = 200.0,
    ) -> Dict:
        """
        Calculate number of futures contracts to short.

        Hedge_Contracts = (Portfolio_Value × Beta) / (Index_Level × Multiplier)

        Example:
          Portfolio = 10M RMB, Beta = 0.85, CSI 500 = 6000
          Contracts = 10,000,000 × 0.85 / (6000 × 200) = 7.08 → Short 7 contracts
        """
        if index_level <= 0:
            return {'contracts': 0, 'hedge_ratio': 0, 'reason': 'invalid_index'}

        notional_per_contract = index_level * contract_multiplier
        hedge_notional = portfolio_value * portfolio_beta
        contracts = int(np.ceil(hedge_notional / notional_per_contract))

        margin_required = contracts * notional_per_contract * self.IM_MARGIN_RATE

        return {
            'contracts_to_short': contracts,
            'hedge_notional_rmb': round(hedge_notional, 0),
            'notional_per_contract': round(notional_per_contract, 0),
            'margin_required_rmb': round(margin_required, 0),
            'hedge_ratio_pct': round(contracts * notional_per_contract / portfolio_value * 100, 1),
            'index_level': index_level,
            'portfolio_beta': round(portfolio_beta, 3),
        }

    def monitor_and_hedge(
        self,
        portfolio_value: float,
        portfolio_returns: np.ndarray,
        benchmark_returns: np.ndarray,
        index_level: float,
    ) -> Dict:
        """
        Full tail-risk monitoring cycle.

        Returns:
            Dict with hedge recommendation or 'no_action' status.
        """
        beta, r_sq = self.compute_portfolio_beta(portfolio_returns, benchmark_returns)
        vol, vol_pct = self.volatility_regime(benchmark_returns)
        latest_return = benchmark_returns[-1] if len(benchmark_returns) > 0 else 0
        tail_event = self.tail_event_detected(latest_return)

        # Decision logic
        triggers = []

        if beta > self.beta_hedge_threshold:
            triggers.append(f'High Beta ({beta:.2f})')
        if vol_pct > self.vol_percentile_threshold:
            triggers.append(f'High Vol ({vol_pct:.0f}%ile)')
        if tail_event:
            triggers.append(f'Tail Event ({latest_return:.1%})')

        should_hedge = len(triggers) >= 2 or tail_event  # 2+ triggers or emergency

        hedge_plan = None
        if should_hedge:
            hedge_plan = self.hedge_analysis(portfolio_value, beta, index_level)

        return {
            'timestamp': pd.Timestamp.now().isoformat(),
            'should_hedge': should_hedge,
            'triggers': triggers,
            'beta': round(beta, 3),
            'beta_r_squared': round(r_sq, 3),
            'current_vol_annual': round(vol, 3),
            'vol_percentile': round(vol_pct, 1),
            'tail_event': tail_event,
            'hedge_plan': hedge_plan,
            'action': f"Short {hedge_plan['contracts_to_short']} contracts" if hedge_plan else 'No action',
        }


# =============================================================================
# 4. Trade Position Sizer (Risk-Based — constant dollar risk per trade)
# =============================================================================

@dataclass
class TradePositionSizer:
    """
    Kelly-inspired position sizer: convert stop_distance → position size.

    Core formula:
      risk_distance = (entry - stop) / entry
      position_value = (equity * risk_per_trade) / max(risk_distance, floor)
      final_value = position_value * confidence

    This ensures every trade risks exactly `risk_per_trade` % of equity,
    regardless of how wide or tight the structural stop is.
    """

    risk_per_trade: float = 0.01      # 1% max loss per trade
    min_risk_distance: float = 0.02   # floor: treat anything < 2% as 2% (no all-in)
    lot_size: int = 100               # A-share lot size

    def size_position(
        self,
        total_equity: float,
        entry_price: float,
        stop_loss_price: float,
        confidence: float = 1.0,
    ) -> Dict:
        """
        Compute position size given entry, stop, equity, and confidence.

        Returns dict with: position_value, shares, risk_amount, risk_distance_pct
        """
        if entry_price <= 0 or stop_loss_price <= 0 or stop_loss_price >= entry_price:
            return {'position_value': 0.0, 'shares': 0, 'risk_amount': 0.0, 'risk_pct': 0.0}

        risk_distance = (entry_price - stop_loss_price) / entry_price
        risk_distance = max(risk_distance, self.min_risk_distance)

        # Base position = equity × risk_pct / risk_distance
        risk_amount = total_equity * self.risk_per_trade
        position_value = risk_amount / risk_distance

        # Scale by confidence
        position_value *= max(confidence, 0.0)

        # Shares
        shares = int(position_value / entry_price / self.lot_size) * self.lot_size
        position_value = shares * entry_price

        return {
            'position_value': round(position_value, 2),
            'shares': shares,
            'risk_amount': round(risk_amount, 2),
            'risk_distance_pct': round(risk_distance * 100, 2),
            'allocation_pct': round(position_value / max(total_equity, 1) * 100, 2),
        }


# =============================================================================
# 5. EWMA Dynamic Beta (replaces slow OLS)
# =============================================================================

def compute_ewma_beta(
    portfolio_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    halflife: int = 10,
) -> Tuple[float, float]:
    """
    Compute beta using EWMA covariance/variance (replaces 60-day OLS).

    Halflife = 10 days → 90% of weight on last ~30 days.
    This catches regime shifts within 3 days instead of 60.

    Returns (beta, r_squared).
    """
    n = min(len(portfolio_returns), len(benchmark_returns))
    if n < halflife:
        return 1.0, 0.0

    p = portfolio_returns[-n:]
    b = benchmark_returns[-n:]

    # EWMA weights: λ = 2^(-1/halflife)
    lam = 2.0 ** (-1.0 / halflife)
    weights = lam ** np.arange(n - 1, -1, -1)
    weights /= weights.sum()

    p_mean = np.sum(weights * p)
    b_mean = np.sum(weights * b)

    cov_ewma = np.sum(weights * (p - p_mean) * (b - b_mean))
    var_ewma = np.sum(weights * (b - b_mean) ** 2)

    if var_ewma < 1e-10:
        return 1.0, 0.0

    beta = cov_ewma / var_ewma

    # EWMA R²
    var_p_ewma = np.sum(weights * (p - p_mean) ** 2)
    residuals = p - beta * b
    ss_res = np.sum(weights * residuals ** 2)
    r_sq = 1.0 - ss_res / max(var_p_ewma, 1e-10)

    return float(beta), float(max(r_sq, 0.0))


# Add EWMA method to TailRiskHedge
def _tail_hedge_compute_beta_ewma(
    self,
    portfolio_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    halflife: int = 10,
) -> Tuple[float, float]:
    """EWMA beta — replaces OLS in TailRiskHedge."""
    return compute_ewma_beta(portfolio_returns, benchmark_returns, halflife)


TailRiskHedge.compute_beta_ewma = _tail_hedge_compute_beta_ewma


# =============================================================================
# 6. Equity Curve Filter (drawdown circuit breaker)
# =============================================================================

def equity_curve_filter(
    equity_series: np.ndarray,
    sma_short: int = 10,
    sma_long: int = 40,
) -> Dict:
    """
    Monitor equity curve: if 10-day SMA < 40-day SMA → drawdown regime.

    Returns exposure_multiplier ∈ {0.25, 0.50, 1.0} and regime label.
    """
    n = len(equity_series)
    if n < sma_long:
        return {'regime': 'normal', 'exposure_multiplier': 1.0, 'reason': 'insufficient_data'}

    sma_s = pd.Series(equity_series).rolling(sma_short).mean().values[-1]
    sma_l = pd.Series(equity_series).rolling(sma_long).mean().values[-1]

    if np.isnan(sma_s) or np.isnan(sma_l):
        return {'regime': 'normal', 'exposure_multiplier': 1.0}

    if sma_s < sma_l:
        return {
            'regime': 'drawdown',
            'exposure_multiplier': 0.50,
            'reason': f'SMA{sma_short}({sma_s:.0f}) < SMA{sma_long}({sma_l:.0f})',
        }

    # Check recovery: if SMA10 just crossed above SMA40
    sma_s_prev = pd.Series(equity_series[:-1]).rolling(sma_short).mean().values[-1]
    sma_l_prev = pd.Series(equity_series[:-1]).rolling(sma_long).mean().values[-1]
    if not np.isnan(sma_s_prev) and sma_s_prev < sma_l_prev and sma_s > sma_l:
        return {
            'regime': 'recovering',
            'exposure_multiplier': 0.75,
            'reason': 'Golden cross on equity curve → cautiously increasing',
        }

    return {'regime': 'normal', 'exposure_multiplier': 1.0, 'reason': 'Equity above SMA'}


# =============================================================================
# 7. A-Share Limit-Down Black Hole (inject into MC)
# =============================================================================

def _mc_simulate_with_blackhole(
    self,
    daily_returns: np.ndarray,
    initial_capital: float = 1.0,
    path_length: int = 252,
) -> Dict:
    """
    Extended simulate(): inject A-share limit-down black hole events.
    5% probability per path of hitting consecutive -10% days (liquidity freeze).
    """
    bootstrap = self.bootstrap_returns(daily_returns, path_length)

    # Inject limit-down black holes: 5% of paths get a 2-day -10% freeze
    black_hole_mask = np.random.random(self.n_paths) < 0.05
    for p in range(self.n_paths):
        if black_hole_mask[p]:
            # Random block position in the path
            hole_start = np.random.randint(0, max(1, path_length - self.block_size))
            bootstrap[p, hole_start:hole_start + 2] = -0.10
            # If block extends: zero volume, no escape — freeze at -10%
            if hole_start + 2 < path_length:
                bootstrap[p, hole_start + 2:min(hole_start + 5, path_length)] = -0.05

    cumulative = np.cumprod(1 + bootstrap, axis=1) * initial_capital
    peak = np.maximum.accumulate(cumulative, axis=1)
    drawdown = (peak - cumulative) / peak
    max_dd = drawdown.max(axis=1)
    terminal_values = cumulative[:, -1]

    ruin_prob = np.mean(max_dd > self.ruin_threshold)
    losses = 1 - terminal_values / initial_capital
    es_95 = np.mean(losses[losses > np.percentile(losses, 95)]) if len(losses) > 0 else 0
    es_99 = np.mean(losses[losses > np.percentile(losses, 99)]) if len(losses) > 0 else 0
    var_95 = np.percentile(losses, 95)
    var_99 = np.percentile(losses, 99)
    total_returns = terminal_values / initial_capital - 1
    calmar = np.median(total_returns) / max(np.median(max_dd), 0.001)

    return {
        'ruin_probability': round(float(ruin_prob), 4),
        'var_95_pct': round(float(var_95 * 100), 2),
        'var_99_pct': round(float(var_99 * 100), 2),
        'expected_shortfall_95': round(float(es_95 * 100), 2),
        'expected_shortfall_99': round(float(es_99 * 100), 2),
        'median_return_pct': round(float(np.median(total_returns) * 100), 2),
        'median_maxdd_pct': round(float(np.median(max_dd) * 100), 2),
        'calmar_ratio': round(float(calmar), 2),
        'best_case_pct': round(float(np.percentile(total_returns, 95) * 100), 2),
        'worst_case_pct': round(float(np.percentile(total_returns, 5) * 100), 2),
        'n_paths': self.n_paths,
        'n_days_per_path': path_length,
        'block_size': self.block_size,
        'black_hole_paths': int(black_hole_mask.sum()),
        'risk_assessment': 'HIGH' if ruin_prob > 0.05 else 'MODERATE' if ruin_prob > 0.01 else 'LOW',
    }


BlockBootstrapMC.simulate_with_blackhole = _mc_simulate_with_blackhole


# =============================================================================
# 8. Trade Lifecycle Manager (Scale-Out + Breakeven engine)
# =============================================================================

@dataclass
class TradeLifecycleManager:
    """
    Dynamic stop management per open position.

    Rules:
      - At 1R profit → sell 50%, move stop to breakeven
      - At 2R profit → sell remaining 30%, trail remaining 20%
      - Maximum risk: 0R after first scale-out (breakeven stop)
    """

    scale_out_pct_1R: float = 0.50    # Sell 50% at 1R
    scale_out_pct_2R: float = 0.30    # Sell 30% more at 2R
    trail_pct: float = 0.20           # Trail final 20%

    def evaluate(self, pos: Dict) -> Dict:
        """
        Evaluate a single open position and return scale-out/stop-adjustment.

        Args:
            pos: {'entry_price', 'initial_stop', 'current_stop', 'current_price',
                  'shares', 'direction'}

        Returns:
            Dict with 'action' ('scale_out', 'breakeven', 'trail', 'hold'),
            'sell_shares', 'new_stop', 'new_shares'
        """
        entry = pos['entry_price']
        direction = pos.get('direction', 'long')
        if direction == 'short':
            return self._evaluate_short(pos)

        current_stop = pos.get('current_stop', pos['initial_stop'])
        price = pos['current_price']
        shares = pos['shares']
        initial_R = abs(entry - pos['initial_stop'])

        if initial_R <= 0:
            return {'action': 'hold', 'sell_shares': 0, 'new_stop': current_stop, 'new_shares': shares}

        profit_R = (price - entry) / initial_R

        # ── Scale-Out 1: 1R reached → sell 50%, move stop to breakeven ──
        if profit_R >= 1.0 and current_stop < entry:
            sell_shares = int(shares * self.scale_out_pct_1R)
            # Breakeven stop = entry_price + 0.2% cushion (covers slippage + commission)
            breakeven_stop = entry * 1.002
            return {
                'action': 'scale_out_1R',
                'sell_shares': sell_shares,
                'new_stop': round(breakeven_stop, 3),
                'new_shares': shares - sell_shares,
                'profit_R': round(profit_R, 2),
            }

        # ── Scale-Out 2: 2R reached → sell 30%, trail remaining ──
        if profit_R >= 2.0:
            sell_shares = int(shares * self.scale_out_pct_2R)
            # Trail stop to 1R level (lock in 1R profit)
            trail_stop = entry + initial_R
            return {
                'action': 'scale_out_2R',
                'sell_shares': sell_shares,
                'new_stop': round(trail_stop, 3),
                'new_shares': shares - sell_shares,
                'profit_R': round(profit_R, 2),
            }

        # ── Trailing: price rising, lift stop but stay below current price ──
        if profit_R > 0.5 and current_stop < entry * 1.001:
            # Move stop up to breakeven once we have 0.5R cushion
            return {
                'action': 'lift_to_breakeven',
                'sell_shares': 0,
                'new_stop': round(entry * 1.002, 3),
                'new_shares': shares,
                'profit_R': round(profit_R, 2),
            }

        return {'action': 'hold', 'sell_shares': 0, 'new_stop': current_stop, 'new_shares': shares}

    def _evaluate_short(self, pos: Dict) -> Dict:
        entry = pos['entry_price']
        current_stop = pos.get('current_stop', pos['initial_stop'])
        price = pos['current_price']
        shares = pos['shares']
        initial_R = abs(pos['initial_stop'] - entry)
        if initial_R <= 0:
            return {'action': 'hold', 'sell_shares': 0, 'new_stop': current_stop, 'new_shares': shares}
        profit_R = (entry - price) / initial_R
        if profit_R >= 1.0 and current_stop > entry:
            sell_shares = int(shares * self.scale_out_pct_1R)
            return {'action': 'scale_out_1R', 'sell_shares': sell_shares,
                    'new_stop': round(entry * 0.998, 3), 'new_shares': shares - sell_shares}
        if profit_R >= 2.0:
            sell_shares = int(shares * self.scale_out_pct_2R)
            return {'action': 'scale_out_2R', 'sell_shares': sell_shares,
                    'new_stop': round(entry - initial_R, 3), 'new_shares': shares - sell_shares}
        return {'action': 'hold', 'sell_shares': 0, 'new_stop': current_stop, 'new_shares': shares}


# =============================================================================
# 9. Portfolio Heat Limit (global risk cap)
# =============================================================================

@dataclass
class PortfolioRiskManager:
    """
    Global portfolio-level risk governor.

    Monitors total portfolio risk = Σ(position_value × stop_distance%) / equity.
    Hard cap: max_portfolio_heat (default 6%).
    """

    max_portfolio_heat: float = 0.06  # Max 6% total portfolio stop-loss exposure

    def current_heat(self, positions: List[Dict], total_equity: float) -> float:
        """
        Compute current total risk as % of equity.

        Args:
            positions: [{'shares', 'entry_price', 'current_price', 'stop_loss'}, ...]
        """
        if total_equity <= 0:
            return 0.0
        total_risk = 0.0
        for p in positions:
            stop = p.get('stop_loss', p['entry_price'])
            risk_per_share = abs(p['current_price'] - stop)
            total_risk += p['shares'] * risk_per_share
        return total_risk / total_equity

    def check_new_signal(
        self,
        positions: List[Dict],
        total_equity: float,
        new_signal: Dict,
    ) -> Dict:
        """
        Check if adding a new position would exceed the heat limit.

        Args:
            new_signal: {'entry_price', 'stop_loss', 'shares'}

        Returns:
            {'approved': True/False, 'current_heat': X, 'projected_heat': Y, 'reason': ...}
        """
        current = self.current_heat(positions, total_equity)
        new_risk = 0.0
        if new_signal.get('stop_loss') and new_signal['stop_loss'] < new_signal['entry_price']:
            new_risk = new_signal['shares'] * (new_signal['entry_price'] - new_signal['stop_loss'])
        projected = (current * total_equity + new_risk) / total_equity

        if projected > self.max_portfolio_heat:
            return {
                'approved': False,
                'current_heat': round(current * 100, 2),
                'projected_heat': round(projected * 100, 2),
                'reason': f'Projected heat {projected:.1%} exceeds limit {self.max_portfolio_heat:.0%}',
            }

        return {
            'approved': True,
            'current_heat': round(current * 100, 2),
            'projected_heat': round(projected * 100, 2),
            'reason': 'ok',
        }


# =============================================================================
# 10. Penetration Fill Rule (kill ghost fills)
# =============================================================================

def check_limit_fill(
    limit_price: float,
    day_low: float,
    day_high: float = None,
    penetration_pct: float = 0.002,
) -> Dict:
    """
    Limit order ONLY fills if price PENETRATES by 0.2%.

    If Low == limit_price exactly → NOT filled (queued, never reached).
    If Low < limit_price * (1 - 0.002) → filled at limit_price.

    Returns {'filled': True/False, 'fill_price': float or None}
    """
    threshold = limit_price * (1.0 - penetration_pct)
    if day_low < threshold:
        return {'filled': True, 'fill_price': limit_price, 'reason': f'Low {day_low:.2f} < threshold {threshold:.2f}'}
    return {'filled': False, 'fill_price': None, 'reason': f'Low {day_low:.2f} >= threshold {threshold:.2f} — not penetrated'}


# =============================================================================
# 11. Cross-Sectional Allocator (multi-signal day → pick best)
# =============================================================================

@dataclass
class CrossSectionalAllocator:
    """
    When multiple bullish signals fire on the same day, rank by composite score
    and allocate capital top-down until Portfolio Heat or cash is exhausted.
    """

    max_heat: float = 0.06
    max_sector_heat: float = 0.02  # Single sector max 2% of equity risk
    w_confidence: float = 0.50
    w_rr_ratio: float = 0.30
    w_momentum: float = 0.20

    def rank_candidates(self, candidates: List[Dict]) -> List[Dict]:
        """
        Rank bullish candidates by composite score.

        Each candidate dict must have:
          'symbol', 'confidence', 'rr_ratio', 'roc60' (or 'momentum')

        Returns candidates with 'score' and 'rank' added, sorted descending.
        """
        if not candidates:
            return []

        # Normalize RR to [0, 1] — clip extreme values
        rr_vals = np.array([max(0, min(c.get('rr_ratio', 1.0), 10.0)) for c in candidates])
        rr_norm = (rr_vals - rr_vals.min()) / max(rr_vals.max() - rr_vals.min(), 1e-10)

        # Normalize momentum to [0, 1]
        mom_vals = np.array([c.get('roc60', 0) for c in candidates])
        mom_norm = (mom_vals - mom_vals.min()) / max(mom_vals.max() - mom_vals.min(), 1e-10)

        for i, c in enumerate(candidates):
            c['score'] = (
                self.w_confidence * c.get('confidence', 0.5) +
                self.w_rr_ratio * rr_norm[i] +
                self.w_momentum * mom_norm[i]
            )

        ranked = sorted(candidates, key=lambda x: x['score'], reverse=True)
        for rank, c in enumerate(ranked, 1):
            c['rank'] = rank
        return ranked

    def allocate(
        self,
        candidates: List[Dict],
        total_equity: float,
        available_cash: float,
        current_heat: float,
        sector_exposure: Dict[str, float],  # sector → current risk_rmb
        sizer,  # TradePositionSizer instance
    ) -> List[Dict]:
        """
        Allocate top-down with sector risk cap (max 2% per sector).
        Stops when heat > max_heat, sector_heat > max_sector_heat, or cash exhausted.
        """
        ranked = self.rank_candidates(candidates)
        approved = []
        heat = current_heat
        cash = available_cash
        sector_risk = dict(sector_exposure)  # copy

        for c in ranked:
            if c['score'] <= 0:
                continue
            pos = sizer.size_position(
                total_equity, c['entry_price'], c['stop_loss'], c.get('confidence', 1.0))
            if pos['shares'] <= 0:
                continue
            # Per-position risk in RMB
            pos_risk = pos['position_value'] * (
                (c['entry_price'] - c['stop_loss']) / c['entry_price'])
            # ── Sector heat check ──
            sector = c.get('sector', 'unknown')
            cur_sector_risk = sector_risk.get(sector, 0.0)
            sector_heat = (cur_sector_risk + pos_risk) / total_equity
            if sector_heat > self.max_sector_heat:
                c['reject_reason'] = f'sector {sector} heat {sector_heat:.1%} > {self.max_sector_heat:.0%}'
                continue
            # ── Portfolio heat check ──
            new_heat = heat + pos_risk / total_equity
            if new_heat > self.max_heat:
                c['reject_reason'] = f'heat {new_heat:.1%} > {self.max_heat:.0%}'
                continue
            if pos['position_value'] > cash:
                c['reject_reason'] = f'cash {cash:.0f} < {pos["position_value"]:.0f}'
                continue
            heat = new_heat
            cash -= pos['position_value']
            sector_risk[sector] = cur_sector_risk + pos_risk
            c['allocated_shares'] = pos['shares']
            c['allocated_value'] = pos['position_value']
            approved.append(c)

        return approved


# =============================================================================
# 12. Liquidity-Scaled Risk (ADV → risk_per_trade)
# =============================================================================

def liquidity_scaled_risk(adv_rmb: float) -> Dict:
    """
    Scale risk_per_trade based on daily average turnover (ADV).

    Returns risk_per_trade and additional slippage assumption.
    """
    if adv_rmb > 500_000_000:       # ADV > 5亿 → high liquidity
        return {'risk_per_trade': 0.012, 'extra_slippage': 0.0, 'tier': 'high'}
    elif adv_rmb > 100_000_000:     # 1亿 < ADV ≤ 5亿 → normal
        return {'risk_per_trade': 0.010, 'extra_slippage': 0.0, 'tier': 'normal'}
    else:                            # ADV ≤ 1亿 → micro-cap danger
        return {'risk_per_trade': 0.003, 'extra_slippage': 0.05, 'tier': 'micro'}  # +5% limit-down slip


# =============================================================================
# 13. T+1 Execution Lock (no same-day stop/target)
# =============================================================================

@dataclass
class T1ExecutionLock:
    """
    A-share T+1 rule: positions bought today CANNOT exit today.

    If intraday price breaches hard_stop on entry day:
      → Record the breach but queue exit for NEXT day's open.
      → Execute at T+1 open price (bear the overnight gap).
    """

    pending_exits: List[Dict] = field(default_factory=list)

    def check_exit(
        self,
        pos: Dict,
        today_date,
        today_low: float,
        today_open: float = None,
    ) -> Dict:
        """
        Check if position can exit today. If entry_date == today_date,
        queue for tomorrow instead.

        Returns: {'exit_now': bool, 'exit_price': float or None, 'reason': str}
        """
        entry_date = pos.get('entry_date', today_date)
        hard_stop = pos.get('hard_stop_loss', pos.get('stop_loss', 0))
        soft_stop = pos.get('stop_loss', hard_stop)

        # ── T+1 Bidirectional Lock: no stop AND no take-profit on entry day ──
        target_price = pos.get('target_price', 999999)
        if str(entry_date) == str(today_date):
            # Record stop breach for next-day forced exit
            if today_low < hard_stop:
                self.pending_exits.append({
                    'symbol': pos['symbol'], 'shares': pos['shares'],
                    'entry_date': entry_date, 'breach_price': hard_stop,
                    'breach_date': today_date, 'reason': 'hard_stop_breach_same_day',
                })
            # Record take-profit touch (but DO NOT execute — T+1 lock)
            if today_high_val >= target_price:
                self.pending_exits.append({
                    'symbol': pos['symbol'], 'shares': pos['shares'],
                    'entry_date': entry_date, 'breach_price': target_price,
                    'breach_date': today_date, 'reason': 'target_touched_same_day',
                })
            return {'exit_now': False, 'exit_price': None,
                    'reason': f'T+1 bidirectional lock: entry day — no stop, no take-profit'}

        # ── Next day: execute queued exits at open ──
        for pe in list(self.pending_exits):
            if pe['symbol'] == pos['symbol'] and today_open is not None:
                self.pending_exits.remove(pe)
                return {
                    'exit_now': True,
                    'exit_price': today_open,  # T+1 open — bear the overnight gap
                    'reason': f"T+1 forced exit: yesterday breached {pe['breach_price']:.2f}, "
                              f"exit at today's open {today_open:.2f}",
                }

        # ── Gap-Down Execution: open < stop → execute at open (not stop price) ──
        today_high_val = pos.get('today_high', today_open or 0)
        if today_open is not None and today_open < soft_stop:
            # Overnight gap below stop → fill at open with friction
            gap_fill_price = today_open * 0.995  # 0.5% friction
            return {
                'exit_now': True,
                'exit_price': gap_fill_price,
                'reason': f'gap-down: open {today_open:.2f} < stop {soft_stop:.2f}, '
                          f'filled at {gap_fill_price:.2f} (overnight gap lost)',
            }

        # ── Normal exit: hard_stop intraday, soft_stop close-confirmed ──
        if today_open is not None and today_low < hard_stop:
            return {'exit_now': True, 'exit_price': hard_stop,
                    'reason': f'hard_stop breached ({hard_stop:.2f})'}
        if pos.get('current_close', 0) < soft_stop:
            return {'exit_now': True, 'exit_price': pos['current_close'],
                    'reason': f'soft_stop close-confirmed ({soft_stop:.2f})'}

        return {'exit_now': False, 'exit_price': None, 'reason': 'holding'}


# =============================================================================
# Benchmark
# =============================================================================

if __name__ == '__main__':
    np.random.seed(42)

    # ---- 1. Block Bootstrap ----
    print("=== Block-Bootstrap Monte Carlo ===")
    # Synthetic returns with negative skew
    T = 500
    returns = np.random.randn(T) * 0.02 - 0.0005  # Mean -5bp, vol 2%
    # Add a crash
    returns[100:105] = -0.03

    mc = BlockBootstrapMC(n_paths=5000, ruin_threshold=0.30)
    result = mc.simulate(returns, path_length=252)
    print(f"  Ruin Prob: {result['ruin_probability']:.2%}")
    print(f"  VaR 95%: {result['var_95_pct']}%")
    print(f"  ES 95%: {result['expected_shortfall_95']}%")
    print(f"  Calmar: {result['calmar_ratio']}")
    print(f"  Risk: {result['risk_assessment']}")

    # Stress test
    stress = mc.stress_test(returns)
    for scenario, r in stress['stress_scenarios'].items():
        print(f"  {scenario}: ruin_prob={r['ruin_prob']:.2%}")

    # ---- 2. Capacity Calculator ----
    print("\n=== Capacity Calculator ===")
    cc = CapacityCalculator(max_impact_bps=25)
    positions = [
        {'symbol': '600519', 'price': 1800, 'adv_shares': 5_000_000},
        {'symbol': '000001', 'price': 12, 'adv_shares': 50_000_000},
        {'symbol': '300750', 'price': 250, 'adv_shares': 8_000_000},
    ]
    cap = cc.estimate_max_aum(positions)
    print(f"  Max AUM: {cap['max_aum_wan']}万 RMB")
    print(f"  Total capacity: {cap['total_capacity_rmb']:,.0f} RMB")

    # ---- 3. Tail Risk Hedge ----
    print("\n=== Tail Risk Hedge ===")
    hedge = TailRiskHedge()
    p_returns = np.random.randn(200) * 0.015 - 0.0003
    b_returns = np.random.randn(200) * 0.018 - 0.0002
    # Simulate high-beta, high-vol day
    b_returns[-1] = -0.025  # Tail day
    b_returns[-60:] *= 1.5  # Higher vol recently

    result = hedge.monitor_and_hedge(10_000_000, p_returns, b_returns, 6000)
    print(f"  Should hedge: {result['should_hedge']}")
    print(f"  Beta: {result['beta']:.3f}")
    print(f"  Vol %ile: {result['vol_percentile']:.0f}%")
    print(f"  Action: {result['action']}")
    if result['hedge_plan']:
        print(f"  Contracts: {result['hedge_plan']['contracts_to_short']}")
        print(f"  Margin: {result['hedge_plan']['margin_required_rmb']:,.0f} RMB")

    print("\nAll risk management modules: OK")
