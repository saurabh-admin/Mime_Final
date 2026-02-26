#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          UNIFIED QUANTITATIVE TRADING ENGINE v1.0                          ║
║          Mathematical Models from 125+ Years of Finance Research           ║
║                                                                            ║
║  Implements seminal papers from Bachelier (1900) to Deep Learning (2024)   ║
║  Asset Classes: Stocks, Options, Crypto (BTC)                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

PAPERS IMPLEMENTED:
───────────────────
 1. Bachelier (1900)      — Brownian Motion / Random Walk
 2. Markowitz (1952)      — Mean-Variance Portfolio Optimization
 3. Sharpe (1964)         — Capital Asset Pricing Model (CAPM)
 4. Black-Scholes (1973)  — Options Pricing Formula
 5. Merton (1973)         — Greeks & Continuous-Time Finance
 6. Boyle (1977)          — Monte Carlo Options Pricing
 7. Cox-Ross-Rubinstein (1979) — Binomial Tree Model
 8. Kahneman-Tversky (1979)    — Prospect Theory
 9. Engle (1982)          — ARCH Volatility Model
10. Bollerslev (1986)     — GARCH(1,1) Volatility Model
11. Engle-Granger (1987)  — Cointegration & Pairs Trading
12. Fama-French (1992)    — 3-Factor Model
13. Heston (1993)         — Stochastic Volatility Model
14. Jegadeesh-Titman (1993) — Momentum Strategy
15. Artzner et al. (1999) — Coherent Risk (VaR, CVaR)
16. Kelly (1956)          — Optimal Position Sizing
17. Mandelbrot (1963)     — Fat Tails & Lévy Distributions
18. Vasicek (1977)        — Interest Rate Model
19. Hull-White (1990)     — Extended Interest Rate Model
20. Samuelson (1965)      — Geometric Brownian Motion / EMH

USAGE:
──────
    python3 quant_engine.py              # Run full demo with synthetic data
    python3 quant_engine.py --help       # Show help

    # In your own code:
    from quant_engine import *
    engine = QuantEngine(prices, returns)
    signals = engine.run_all()
"""

import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.special import gamma as gamma_func
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Union
from enum import Enum
import warnings
import json
import sys
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

TRADING_DAYS_YEAR = 252
RISK_FREE_RATE = 0.05  # 5% annual
CONFIDENCE_LEVEL = 0.95

class AssetClass(Enum):
    STOCK = "stock"
    OPTION = "option"
    CRYPTO = "crypto"

@dataclass
class TradeSignal:
    """Universal trade signal output"""
    timestamp: str
    asset: str
    direction: str          # "LONG", "SHORT", "HOLD"
    strength: float         # -1.0 to 1.0
    model: str              # Which model generated it
    price: float
    stop_loss: float = 0.0
    take_profit: float = 0.0
    position_size: float = 0.0
    confidence: float = 0.0
    metadata: dict = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. BACHELIER (1900) — BROWNIAN MOTION & RANDOM WALK
#    Paper: "Théorie de la Spéculation"
#    First mathematical model of stock price dynamics
# ═══════════════════════════════════════════════════════════════════════════════

class BachelierModel:
    """
    Arithmetic Brownian Motion: dS = μdt + σdW
    Where W is a Wiener process (standard Brownian motion)
    """
    
    @staticmethod
    def simulate_path(S0: float, mu: float, sigma: float, T: float, 
                      n_steps: int, n_paths: int = 1) -> np.ndarray:
        """Simulate Bachelier arithmetic Brownian motion paths"""
        dt = T / n_steps
        dW = np.random.normal(0, np.sqrt(dt), (n_paths, n_steps))
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = S0
        for t in range(n_steps):
            paths[:, t+1] = paths[:, t] + mu * dt + sigma * dW[:, t]
        return paths
    
    @staticmethod
    def option_price(S: float, K: float, T: float, sigma: float, 
                     is_call: bool = True) -> float:
        """Bachelier option pricing (normal model) — used for negative rates"""
        d = (S - K) / (sigma * np.sqrt(T))
        if is_call:
            return (S - K) * stats.norm.cdf(d) + sigma * np.sqrt(T) * stats.norm.pdf(d)
        else:
            return (K - S) * stats.norm.cdf(-d) + sigma * np.sqrt(T) * stats.norm.pdf(d)
    
    @staticmethod
    def random_walk_test(returns: np.ndarray) -> dict:
        """Test if returns follow a random walk (variance ratio test)"""
        n = len(returns)
        # Variance ratio test (Lo & MacKinlay)
        results = {}
        for q in [2, 5, 10, 20]:
            if q >= n:
                continue
            # q-period returns
            returns_q = np.array([np.sum(returns[i:i+q]) for i in range(n - q + 1)])
            var_1 = np.var(returns, ddof=1)
            var_q = np.var(returns_q, ddof=1)
            vr = var_q / (q * var_1) if var_1 > 0 else 1.0
            # Z-statistic under null of random walk
            z_stat = (vr - 1) * np.sqrt(n * q) / np.sqrt(2 * (2*q - 1) * (q - 1) / (3 * q))
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
            results[f'VR({q})'] = {
                'variance_ratio': round(vr, 4),
                'z_statistic': round(z_stat, 4),
                'p_value': round(p_value, 4),
                'is_random_walk': p_value > 0.05
            }
        return results


# ═══════════════════════════════════════════════════════════════════════════════
# 2. SAMUELSON (1965) — GEOMETRIC BROWNIAN MOTION
#    Paper: "Proof that Properly Anticipated Prices Fluctuate Randomly"
#    Foundation for Efficient Market Hypothesis
# ═══════════════════════════════════════════════════════════════════════════════

class GeometricBrownianMotion:
    """
    GBM: dS/S = μdt + σdW
    Solution: S(t) = S(0) * exp((μ - σ²/2)t + σW(t))
    """
    
    @staticmethod
    def simulate_path(S0: float, mu: float, sigma: float, T: float,
                      n_steps: int, n_paths: int = 1) -> np.ndarray:
        """Simulate GBM paths — the standard stock price model"""
        dt = T / n_steps
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = S0
        for t in range(n_steps):
            Z = np.random.standard_normal(n_paths)
            paths[:, t+1] = paths[:, t] * np.exp(
                (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
            )
        return paths
    
    @staticmethod
    def estimate_parameters(prices: np.ndarray, dt: float = 1/252) -> dict:
        """Estimate GBM parameters from historical prices"""
        log_returns = np.diff(np.log(prices))
        mu_daily = np.mean(log_returns)
        sigma_daily = np.std(log_returns, ddof=1)
        mu_annual = mu_daily / dt + 0.5 * (sigma_daily / np.sqrt(dt))**2
        sigma_annual = sigma_daily / np.sqrt(dt)
        return {
            'mu_annual': round(mu_annual, 6),
            'sigma_annual': round(sigma_annual, 6),
            'mu_daily': round(mu_daily, 6),
            'sigma_daily': round(sigma_daily, 6),
            'drift_per_day': round(mu_daily, 6),
            'vol_per_day': round(sigma_daily, 6)
        }
    
    @staticmethod
    def probability_above(S0: float, K: float, mu: float, sigma: float, 
                          T: float) -> float:
        """Probability price exceeds level K in time T"""
        d = (np.log(K / S0) - (mu - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        return float(1 - stats.norm.cdf(d))


# ═══════════════════════════════════════════════════════════════════════════════
# 3. MARKOWITZ (1952) — MEAN-VARIANCE PORTFOLIO OPTIMIZATION
#    Paper: "Portfolio Selection" — Journal of Finance
#    Nobel Prize 1990
# ═══════════════════════════════════════════════════════════════════════════════

class MarkowitzOptimizer:
    """
    Minimize: w'Σw  (portfolio variance)
    Subject to: w'μ = target_return, Σw = 1
    """
    
    def __init__(self, returns: pd.DataFrame):
        self.returns = returns
        self.n_assets = returns.shape[1]
        self.mean_returns = returns.mean() * TRADING_DAYS_YEAR
        self.cov_matrix = returns.cov() * TRADING_DAYS_YEAR
        self.asset_names = list(returns.columns)
    
    def portfolio_stats(self, weights: np.ndarray) -> Tuple[float, float, float]:
        """Calculate portfolio return, volatility, and Sharpe ratio"""
        port_return = np.dot(weights, self.mean_returns)
        port_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        sharpe = (port_return - RISK_FREE_RATE) / port_vol if port_vol > 0 else 0
        return port_return, port_vol, sharpe
    
    def minimum_variance_portfolio(self) -> dict:
        """Find the global minimum variance portfolio"""
        n = self.n_assets
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = tuple((0, 1) for _ in range(n))
        
        result = optimize.minimize(
            lambda w: np.dot(w.T, np.dot(self.cov_matrix, w)),
            np.ones(n) / n, method='SLSQP',
            bounds=bounds, constraints=constraints
        )
        
        ret, vol, sharpe = self.portfolio_stats(result.x)
        return {
            'weights': dict(zip(self.asset_names, np.round(result.x, 4))),
            'return': round(ret, 4),
            'volatility': round(vol, 4),
            'sharpe_ratio': round(sharpe, 4)
        }
    
    def max_sharpe_portfolio(self) -> dict:
        """Find the maximum Sharpe ratio (tangency) portfolio"""
        n = self.n_assets
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = tuple((0, 1) for _ in range(n))
        
        def neg_sharpe(w):
            r, v, _ = self.portfolio_stats(w)
            return -(r - RISK_FREE_RATE) / v if v > 0 else 0
        
        result = optimize.minimize(
            neg_sharpe, np.ones(n) / n, method='SLSQP',
            bounds=bounds, constraints=constraints
        )
        
        ret, vol, sharpe = self.portfolio_stats(result.x)
        return {
            'weights': dict(zip(self.asset_names, np.round(result.x, 4))),
            'return': round(ret, 4),
            'volatility': round(vol, 4),
            'sharpe_ratio': round(sharpe, 4)
        }
    
    def efficient_frontier(self, n_points: int = 50) -> pd.DataFrame:
        """Generate the efficient frontier"""
        target_returns = np.linspace(
            self.mean_returns.min(), self.mean_returns.max(), n_points
        )
        efficient_portfolios = []
        
        for target in target_returns:
            n = self.n_assets
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
                {'type': 'eq', 'fun': lambda w, t=target: np.dot(w, self.mean_returns) - t}
            ]
            bounds = tuple((0, 1) for _ in range(n))
            
            result = optimize.minimize(
                lambda w: np.dot(w.T, np.dot(self.cov_matrix, w)),
                np.ones(n) / n, method='SLSQP',
                bounds=bounds, constraints=constraints
            )
            
            if result.success:
                ret, vol, sharpe = self.portfolio_stats(result.x)
                efficient_portfolios.append({
                    'return': ret, 'volatility': vol, 'sharpe': sharpe
                })
        
        return pd.DataFrame(efficient_portfolios)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SHARPE (1964) — CAPITAL ASSET PRICING MODEL (CAPM)
#    Paper: "Capital Asset Prices: A Theory of Market Equilibrium"
#    Nobel Prize 1990
# ═══════════════════════════════════════════════════════════════════════════════

class CAPModel:
    """
    E[Ri] = Rf + βi(E[Rm] - Rf)
    Where β = Cov(Ri, Rm) / Var(Rm)
    """
    
    @staticmethod
    def calculate_beta(asset_returns: np.ndarray, market_returns: np.ndarray) -> dict:
        """Calculate CAPM beta and related statistics"""
        cov_matrix = np.cov(asset_returns, market_returns)
        beta = cov_matrix[0, 1] / cov_matrix[1, 1]
        
        # Jensen's Alpha
        expected_return = RISK_FREE_RATE / TRADING_DAYS_YEAR + \
                         beta * (np.mean(market_returns) - RISK_FREE_RATE / TRADING_DAYS_YEAR)
        alpha = np.mean(asset_returns) - expected_return
        
        # R-squared
        correlation = np.corrcoef(asset_returns, market_returns)[0, 1]
        r_squared = correlation ** 2
        
        # Treynor Ratio
        excess_return = np.mean(asset_returns) * TRADING_DAYS_YEAR - RISK_FREE_RATE
        treynor = excess_return / beta if beta != 0 else 0
        
        return {
            'beta': round(beta, 4),
            'alpha_daily': round(alpha, 6),
            'alpha_annual': round(alpha * TRADING_DAYS_YEAR, 4),
            'r_squared': round(r_squared, 4),
            'treynor_ratio': round(treynor, 4),
            'systematic_risk_pct': round(r_squared * 100, 2),
            'idiosyncratic_risk_pct': round((1 - r_squared) * 100, 2)
        }
    
    @staticmethod
    def expected_return(beta: float, market_return: float, 
                       risk_free: float = RISK_FREE_RATE) -> float:
        """CAPM expected return: E[R] = Rf + β(E[Rm] - Rf)"""
        return risk_free + beta * (market_return - risk_free)
    
    @staticmethod
    def security_market_line(betas: np.ndarray, market_return: float,
                            risk_free: float = RISK_FREE_RATE) -> np.ndarray:
        """Calculate expected returns along the Security Market Line"""
        return risk_free + betas * (market_return - risk_free)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. BLACK-SCHOLES-MERTON (1973) — OPTIONS PRICING
#    Papers: "The Pricing of Options and Corporate Liabilities" (B&S)
#            "Theory of Rational Option Pricing" (Merton)
#    Nobel Prize 1997
# ═══════════════════════════════════════════════════════════════════════════════

class BlackScholesModel:
    """
    C = S*N(d1) - K*e^(-rT)*N(d2)
    P = K*e^(-rT)*N(-d2) - S*N(-d1)
    Where:
        d1 = [ln(S/K) + (r + σ²/2)T] / (σ√T)
        d2 = d1 - σ√T
    """
    
    @staticmethod
    def _d1_d2(S: float, K: float, T: float, r: float, sigma: float) -> Tuple[float, float]:
        """Calculate d1 and d2"""
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return d1, d2
    
    @classmethod
    def price(cls, S: float, K: float, T: float, r: float, sigma: float,
              is_call: bool = True) -> float:
        """Black-Scholes option price"""
        if T <= 0:
            return max(S - K, 0) if is_call else max(K - S, 0)
        
        d1, d2 = cls._d1_d2(S, K, T, r, sigma)
        
        if is_call:
            return S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
        else:
            return K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)
    
    @classmethod
    def greeks(cls, S: float, K: float, T: float, r: float, sigma: float,
               is_call: bool = True) -> dict:
        """All Greeks — Merton (1973) continuous-time sensitivities"""
        if T <= 0:
            return {name: 0.0 for name in ['delta','gamma','theta','vega','rho']}
        
        d1, d2 = cls._d1_d2(S, K, T, r, sigma)
        pdf_d1 = stats.norm.pdf(d1)
        
        # Delta: ∂C/∂S
        delta = stats.norm.cdf(d1) if is_call else stats.norm.cdf(d1) - 1
        
        # Gamma: ∂²C/∂S² (same for call and put)
        gamma = pdf_d1 / (S * sigma * np.sqrt(T))
        
        # Theta: ∂C/∂t (time decay)
        theta_common = -(S * pdf_d1 * sigma) / (2 * np.sqrt(T))
        if is_call:
            theta = theta_common - r * K * np.exp(-r * T) * stats.norm.cdf(d2)
        else:
            theta = theta_common + r * K * np.exp(-r * T) * stats.norm.cdf(-d2)
        
        # Vega: ∂C/∂σ (same for call and put)
        vega = S * np.sqrt(T) * pdf_d1
        
        # Rho: ∂C/∂r
        if is_call:
            rho = K * T * np.exp(-r * T) * stats.norm.cdf(d2)
        else:
            rho = -K * T * np.exp(-r * T) * stats.norm.cdf(-d2)
        
        # Vanna: ∂²C/∂S∂σ
        vanna = -pdf_d1 * d2 / sigma
        
        # Volga/Vomma: ∂²C/∂σ²
        volga = vega * d1 * d2 / sigma
        
        # Charm: ∂Delta/∂t
        charm = -pdf_d1 * (2 * r * T - d2 * sigma * np.sqrt(T)) / (2 * T * sigma * np.sqrt(T))
        
        return {
            'delta': round(delta, 6),
            'gamma': round(gamma, 6),
            'theta': round(theta / 365, 6),  # per calendar day
            'vega': round(vega / 100, 6),     # per 1% vol change
            'rho': round(rho / 100, 6),       # per 1% rate change
            'vanna': round(vanna, 6),
            'volga': round(volga, 6),
            'charm': round(charm, 6)
        }
    
    @classmethod
    def implied_volatility(cls, market_price: float, S: float, K: float, 
                           T: float, r: float, is_call: bool = True,
                           tol: float = 1e-8, max_iter: int = 100) -> float:
        """Newton-Raphson implied volatility solver"""
        sigma = 0.3  # Initial guess
        
        for _ in range(max_iter):
            price = cls.price(S, K, T, r, sigma, is_call)
            vega = cls.greeks(S, K, T, r, sigma, is_call)['vega'] * 100
            
            if abs(vega) < 1e-12:
                break
            
            diff = market_price - price
            if abs(diff) < tol:
                return sigma
            
            sigma += diff / vega
            sigma = max(sigma, 0.001)
            sigma = min(sigma, 5.0)
        
        return sigma
    
    @classmethod
    def put_call_parity_check(cls, call_price: float, put_price: float,
                              S: float, K: float, T: float, r: float) -> dict:
        """Verify Put-Call Parity: C - P = S - K*e^(-rT)"""
        lhs = call_price - put_price
        rhs = S - K * np.exp(-r * T)
        deviation = abs(lhs - rhs)
        return {
            'C_minus_P': round(lhs, 4),
            'S_minus_PV_K': round(rhs, 4),
            'deviation': round(deviation, 4),
            'parity_holds': deviation < 0.01 * S
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 6. COX-ROSS-RUBINSTEIN (1979) — BINOMIAL TREE MODEL
#    Paper: "Option Pricing: A Simplified Approach"
# ═══════════════════════════════════════════════════════════════════════════════

class BinomialTreeModel:
    """
    u = e^(σ√Δt),  d = 1/u = e^(-σ√Δt)
    p = (e^(rΔt) - d) / (u - d)    [risk-neutral probability]
    """
    
    @staticmethod
    def price(S: float, K: float, T: float, r: float, sigma: float,
              n_steps: int = 100, is_call: bool = True, 
              american: bool = False) -> dict:
        """Binomial tree option pricing (European or American)"""
        dt = T / n_steps
        u = np.exp(sigma * np.sqrt(dt))    # up factor
        d = 1 / u                           # down factor
        p = (np.exp(r * dt) - d) / (u - d) # risk-neutral prob
        
        # Build price tree at expiration
        prices = S * u ** np.arange(n_steps, -1, -1) * d ** np.arange(0, n_steps + 1)
        
        # Option values at expiration
        if is_call:
            values = np.maximum(prices - K, 0)
        else:
            values = np.maximum(K - prices, 0)
        
        # Backward induction
        for i in range(n_steps - 1, -1, -1):
            values = np.exp(-r * dt) * (p * values[:-1] + (1 - p) * values[1:])
            
            if american:
                prices_i = S * u ** np.arange(i, -1, -1) * d ** np.arange(0, i + 1)
                if is_call:
                    intrinsic = np.maximum(prices_i - K, 0)
                else:
                    intrinsic = np.maximum(K - prices_i, 0)
                values = np.maximum(values, intrinsic)
        
        return {
            'price': round(float(values[0]), 4),
            'u': round(u, 6),
            'd': round(d, 6),
            'risk_neutral_prob': round(p, 6),
            'n_steps': n_steps,
            'is_american': american
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 7. BOYLE (1977) — MONTE CARLO OPTIONS PRICING
#    Paper: "Options: A Monte Carlo Approach"
# ═══════════════════════════════════════════════════════════════════════════════

class MonteCarloEngine:
    """Monte Carlo simulation for derivative pricing"""
    
    @staticmethod
    def price_european(S: float, K: float, T: float, r: float, sigma: float,
                       n_sims: int = 100000, is_call: bool = True) -> dict:
        """Monte Carlo European option pricing with GBM"""
        Z = np.random.standard_normal(n_sims)
        ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
        
        if is_call:
            payoffs = np.maximum(ST - K, 0)
        else:
            payoffs = np.maximum(K - ST, 0)
        
        price = np.exp(-r * T) * np.mean(payoffs)
        se = np.exp(-r * T) * np.std(payoffs) / np.sqrt(n_sims)
        
        return {
            'price': round(price, 4),
            'std_error': round(se, 4),
            'ci_95_lower': round(price - 1.96 * se, 4),
            'ci_95_upper': round(price + 1.96 * se, 4),
            'n_simulations': n_sims
        }
    
    @staticmethod
    def price_asian(S: float, K: float, T: float, r: float, sigma: float,
                    n_sims: int = 50000, n_steps: int = 252,
                    is_call: bool = True) -> dict:
        """Monte Carlo Asian (average price) option"""
        dt = T / n_steps
        paths = np.zeros((n_sims, n_steps + 1))
        paths[:, 0] = S
        
        for t in range(1, n_steps + 1):
            Z = np.random.standard_normal(n_sims)
            paths[:, t] = paths[:, t-1] * np.exp(
                (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
            )
        
        avg_prices = np.mean(paths[:, 1:], axis=1)
        
        if is_call:
            payoffs = np.maximum(avg_prices - K, 0)
        else:
            payoffs = np.maximum(K - avg_prices, 0)
        
        price = np.exp(-r * T) * np.mean(payoffs)
        se = np.exp(-r * T) * np.std(payoffs) / np.sqrt(n_sims)
        
        return {
            'price': round(price, 4),
            'std_error': round(se, 4),
            'n_simulations': n_sims,
            'type': 'Asian Average Price'
        }
    
    @staticmethod
    def price_barrier(S: float, K: float, T: float, r: float, sigma: float,
                      barrier: float, n_sims: int = 100000, n_steps: int = 252,
                      is_call: bool = True, knock_type: str = 'down_and_out') -> dict:
        """Monte Carlo barrier option pricing"""
        dt = T / n_steps
        paths = np.zeros((n_sims, n_steps + 1))
        paths[:, 0] = S
        
        for t in range(1, n_steps + 1):
            Z = np.random.standard_normal(n_sims)
            paths[:, t] = paths[:, t-1] * np.exp(
                (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
            )
        
        # Check barrier condition
        if knock_type == 'down_and_out':
            alive = np.all(paths >= barrier, axis=1)
        elif knock_type == 'up_and_out':
            alive = np.all(paths <= barrier, axis=1)
        elif knock_type == 'down_and_in':
            alive = np.any(paths <= barrier, axis=1)
        else:  # up_and_in
            alive = np.any(paths >= barrier, axis=1)
        
        ST = paths[:, -1]
        if is_call:
            payoffs = np.maximum(ST - K, 0) * alive
        else:
            payoffs = np.maximum(K - ST, 0) * alive
        
        price = np.exp(-r * T) * np.mean(payoffs)
        return {
            'price': round(price, 4),
            'barrier': barrier,
            'knock_type': knock_type,
            'survival_rate': round(np.mean(alive), 4)
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 8. ENGLE (1982) & BOLLERSLEV (1986) — ARCH/GARCH VOLATILITY
#    Papers: "ARCH" (Engle) and "GARCH" (Bollerslev)
#    Nobel Prize 2003 (Engle)
# ═══════════════════════════════════════════════════════════════════════════════

class GARCHModel:
    """
    GARCH(1,1): σ²(t) = ω + α·ε²(t-1) + β·σ²(t-1)
    Where ε(t) = r(t) - μ
    Persistence = α + β (should be < 1)
    """
    
    def __init__(self):
        self.omega = None
        self.alpha = None
        self.beta = None
        self.mu = None
    
    def fit(self, returns: np.ndarray, verbose: bool = False) -> dict:
        """Fit GARCH(1,1) via maximum likelihood"""
        self.mu = np.mean(returns)
        eps = returns - self.mu
        n = len(eps)
        
        def neg_log_likelihood(params):
            omega, alpha, beta = params
            if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
                return 1e10
            
            sigma2 = np.zeros(n)
            sigma2[0] = omega / (1 - alpha - beta) if alpha + beta < 1 else np.var(eps)
            
            for t in range(1, n):
                sigma2[t] = omega + alpha * eps[t-1]**2 + beta * sigma2[t-1]
                sigma2[t] = max(sigma2[t], 1e-10)
            
            ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + eps**2 / sigma2)
            return -ll
        
        # Initial guess
        var = np.var(eps)
        x0 = [var * 0.05, 0.08, 0.88]
        bounds = [(1e-8, var), (1e-8, 0.5), (0.5, 0.9999)]
        
        result = optimize.minimize(neg_log_likelihood, x0, method='L-BFGS-B', bounds=bounds)
        
        self.omega, self.alpha, self.beta = result.x
        persistence = self.alpha + self.beta
        long_run_var = self.omega / (1 - persistence) if persistence < 1 else np.var(eps)
        
        return {
            'omega': round(self.omega, 8),
            'alpha': round(self.alpha, 6),
            'beta': round(self.beta, 6),
            'persistence': round(persistence, 6),
            'long_run_variance': round(long_run_var, 8),
            'long_run_volatility_annual': round(np.sqrt(long_run_var * TRADING_DAYS_YEAR), 4),
            'half_life_days': round(np.log(2) / (-np.log(persistence)), 1) if persistence < 1 else float('inf'),
            'converged': result.success
        }
    
    def forecast(self, returns: np.ndarray, n_ahead: int = 5) -> np.ndarray:
        """Forecast future volatility"""
        if self.omega is None:
            raise ValueError("Model must be fit first")
        
        eps = returns - self.mu
        n = len(eps)
        
        # Calculate historical conditional variances
        sigma2 = np.zeros(n)
        sigma2[0] = self.omega / (1 - self.alpha - self.beta)
        for t in range(1, n):
            sigma2[t] = self.omega + self.alpha * eps[t-1]**2 + self.beta * sigma2[t-1]
        
        # Forecast
        forecasts = np.zeros(n_ahead)
        forecasts[0] = self.omega + self.alpha * eps[-1]**2 + self.beta * sigma2[-1]
        for t in range(1, n_ahead):
            forecasts[t] = self.omega + (self.alpha + self.beta) * forecasts[t-1]
        
        return np.sqrt(forecasts)  # Return as volatility, not variance
    
    def conditional_volatility(self, returns: np.ndarray) -> np.ndarray:
        """Calculate full historical conditional volatility series"""
        if self.omega is None:
            raise ValueError("Model must be fit first")
        
        eps = returns - self.mu
        n = len(eps)
        sigma2 = np.zeros(n)
        sigma2[0] = self.omega / (1 - self.alpha - self.beta)
        
        for t in range(1, n):
            sigma2[t] = self.omega + self.alpha * eps[t-1]**2 + self.beta * sigma2[t-1]
        
        return np.sqrt(sigma2)


# ═══════════════════════════════════════════════════════════════════════════════
# 9. HESTON (1993) — STOCHASTIC VOLATILITY MODEL
#    Paper: "A Closed-Form Solution for Options with Stochastic Volatility"
# ═══════════════════════════════════════════════════════════════════════════════

class HestonModel:
    """
    dS = μS·dt + √v·S·dW1
    dv = κ(θ - v)·dt + ξ√v·dW2
    Where: Corr(dW1, dW2) = ρ
    
    κ = speed of mean reversion
    θ = long-run variance
    ξ = vol of vol
    ρ = correlation (typically negative — leverage effect)
    """
    
    @staticmethod
    def simulate(S0: float, v0: float, mu: float, kappa: float, theta: float,
                 xi: float, rho: float, T: float, n_steps: int = 252, 
                 n_paths: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate Heston model paths"""
        dt = T / n_steps
        
        # Correlated Brownian motions
        S = np.zeros((n_paths, n_steps + 1))
        v = np.zeros((n_paths, n_steps + 1))
        S[:, 0] = S0
        v[:, 0] = v0
        
        for t in range(1, n_steps + 1):
            Z1 = np.random.standard_normal(n_paths)
            Z2 = rho * Z1 + np.sqrt(1 - rho**2) * np.random.standard_normal(n_paths)
            
            # Ensure variance stays positive (absorption at zero)
            v[:, t] = np.maximum(
                v[:, t-1] + kappa * (theta - v[:, t-1]) * dt + \
                xi * np.sqrt(np.maximum(v[:, t-1], 0)) * np.sqrt(dt) * Z2,
                0
            )
            
            S[:, t] = S[:, t-1] * np.exp(
                (mu - 0.5 * v[:, t-1]) * dt + \
                np.sqrt(np.maximum(v[:, t-1], 0)) * np.sqrt(dt) * Z1
            )
        
        return S, v
    
    @staticmethod
    def price_mc(S0: float, K: float, v0: float, r: float, kappa: float,
                 theta: float, xi: float, rho: float, T: float,
                 n_sims: int = 50000, is_call: bool = True) -> dict:
        """Price option under Heston using Monte Carlo"""
        S, v = HestonModel.simulate(S0, v0, r, kappa, theta, xi, rho, T, 
                                     n_steps=252, n_paths=n_sims)
        ST = S[:, -1]
        
        if is_call:
            payoffs = np.maximum(ST - K, 0)
        else:
            payoffs = np.maximum(K - ST, 0)
        
        price = np.exp(-r * T) * np.mean(payoffs)
        se = np.exp(-r * T) * np.std(payoffs) / np.sqrt(n_sims)
        
        # Compare with Black-Scholes (using avg vol)
        avg_vol = np.sqrt(np.mean(v[:, -1]))
        bs_price = BlackScholesModel.price(S0, K, T, r, avg_vol, is_call)
        
        return {
            'heston_price': round(price, 4),
            'bs_price': round(bs_price, 4),
            'vol_smile_effect': round(price - bs_price, 4),
            'std_error': round(se, 4),
            'terminal_vol': round(avg_vol, 4)
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 10. FAMA-FRENCH (1992) — THREE-FACTOR MODEL
#     Paper: "The Cross-Section of Expected Stock Returns"
#     Nobel Prize 2013
# ═══════════════════════════════════════════════════════════════════════════════

class FamaFrenchModel:
    """
    Ri - Rf = αi + βi,MKT(Rm - Rf) + βi,SMB·SMB + βi,HML·HML + εi
    
    MKT = Market excess return
    SMB = Small Minus Big (size premium)
    HML = High Minus Low (value premium)
    """
    
    @staticmethod
    def construct_factors(returns_df: pd.DataFrame, market_caps: pd.DataFrame,
                         book_to_market: pd.DataFrame) -> pd.DataFrame:
        """Construct SMB and HML factors from stock data"""
        factors = pd.DataFrame(index=returns_df.index)
        
        for date in returns_df.index:
            if date not in market_caps.index or date not in book_to_market.index:
                continue
            
            caps = market_caps.loc[date].dropna()
            bm = book_to_market.loc[date].dropna()
            rets = returns_df.loc[date].dropna()
            
            common = caps.index.intersection(bm.index).intersection(rets.index)
            if len(common) < 6:
                continue
            
            # Size sort: median split
            median_cap = caps[common].median()
            small = common[caps[common] <= median_cap]
            big = common[caps[common] > median_cap]
            
            # Value sort: 30/40/30 breakpoints
            bm_30 = bm[common].quantile(0.3)
            bm_70 = bm[common].quantile(0.7)
            value = common[bm[common] >= bm_70]
            growth = common[bm[common] <= bm_30]
            
            # SMB = (Small Value + Small Neutral + Small Growth)/3 - 
            #        (Big Value + Big Neutral + Big Growth)/3
            factors.loc[date, 'SMB'] = rets[small].mean() - rets[big].mean()
            
            # HML = (Small Value + Big Value)/2 - (Small Growth + Big Growth)/2
            factors.loc[date, 'HML'] = rets[value].mean() - rets[growth].mean()
        
        return factors.dropna()
    
    @staticmethod
    def regression(asset_returns: np.ndarray, market_excess: np.ndarray,
                   smb: np.ndarray, hml: np.ndarray) -> dict:
        """Run Fama-French 3-factor regression"""
        # Ri - Rf = α + β_MKT(Rm-Rf) + β_SMB·SMB + β_HML·HML
        X = np.column_stack([np.ones(len(market_excess)), market_excess, smb, hml])
        y = asset_returns
        
        # OLS: β = (X'X)^(-1)X'y
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        
        y_hat = X @ beta
        residuals = y - y_hat
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y - np.mean(y))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        
        # Adjusted R²
        n, k = len(y), X.shape[1]
        adj_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k)
        
        # Standard errors
        mse = ss_res / (n - k)
        var_beta = mse * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(var_beta))
        t_stats = beta / se
        
        return {
            'alpha': round(beta[0], 6),
            'beta_market': round(beta[1], 4),
            'beta_smb': round(beta[2], 4),
            'beta_hml': round(beta[3], 4),
            't_stat_alpha': round(t_stats[0], 4),
            't_stat_market': round(t_stats[1], 4),
            't_stat_smb': round(t_stats[2], 4),
            't_stat_hml': round(t_stats[3], 4),
            'r_squared': round(r_squared, 4),
            'adj_r_squared': round(adj_r_squared, 4),
            'alpha_significant': abs(t_stats[0]) > 1.96
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 11. JEGADEESH & TITMAN (1993) — MOMENTUM STRATEGY
#     Paper: "Returns to Buying Winners and Selling Losers"
# ═══════════════════════════════════════════════════════════════════════════════

class MomentumStrategy:
    """
    Cross-sectional momentum:
    - Formation period: rank stocks by past J-month returns
    - Holding period: hold winners, short losers for K months
    - Skip period: 1 month gap to avoid microstructure effects
    
    Time-series momentum:
    - Go long if own past return > 0, short otherwise
    """
    
    @staticmethod
    def cross_sectional(returns_df: pd.DataFrame, formation: int = 12,
                       holding: int = 3, n_quantiles: int = 5,
                       skip: int = 1) -> dict:
        """
        Classic Jegadeesh-Titman momentum strategy
        Formation = lookback period (months)
        Holding = hold period (months)
        """
        # Convert to monthly if daily
        n_rows = len(returns_df)
        
        # Calculate rolling cumulative returns for formation period
        formation_days = formation * 21  # approx trading days per month
        holding_days = holding * 21
        skip_days = skip * 21
        
        signals = pd.DataFrame(index=returns_df.index, columns=returns_df.columns, 
                              dtype=float)
        
        for i in range(formation_days + skip_days, n_rows):
            # Formation period returns
            start = i - formation_days - skip_days
            end = i - skip_days
            past_returns = returns_df.iloc[start:end].sum()
            
            # Rank into quantiles
            ranks = past_returns.rank(pct=True)
            
            # Long top quintile, short bottom quintile
            for col in returns_df.columns:
                if ranks[col] >= (1 - 1/n_quantiles):
                    signals.iloc[i][col] = 1.0   # Winner
                elif ranks[col] <= 1/n_quantiles:
                    signals.iloc[i][col] = -1.0   # Loser
                else:
                    signals.iloc[i][col] = 0.0    # Neutral
        
        # Calculate strategy returns
        strategy_returns = (signals.shift(1) * returns_df).mean(axis=1).dropna()
        
        # Long-only winners
        winner_returns = (signals.shift(1).clip(lower=0) * returns_df).mean(axis=1).dropna()
        
        ann_return = strategy_returns.mean() * TRADING_DAYS_YEAR
        ann_vol = strategy_returns.std() * np.sqrt(TRADING_DAYS_YEAR)
        
        return {
            'annualized_return': round(ann_return, 4),
            'annualized_volatility': round(ann_vol, 4),
            'sharpe_ratio': round(ann_return / ann_vol if ann_vol > 0 else 0, 4),
            'formation_months': formation,
            'holding_months': holding,
            'signals': signals,
            'strategy_returns': strategy_returns,
            'winner_returns': winner_returns,
            'hit_rate': round((strategy_returns > 0).mean(), 4)
        }
    
    @staticmethod
    def time_series_momentum(returns: pd.Series, lookback: int = 252) -> pd.Series:
        """
        Time-series momentum: go long if cumulative return > 0
        Moskowitz, Ooi, Pedersen (2012)
        """
        cum_ret = returns.rolling(lookback).sum()
        signals = np.sign(cum_ret)
        return signals


# ═══════════════════════════════════════════════════════════════════════════════
# 12. ARTZNER ET AL. (1999) — COHERENT RISK MEASURES (VaR, CVaR)
#     Paper: "Coherent Measures of Risk"
#     + Jorion (1997) — Value at Risk
# ═══════════════════════════════════════════════════════════════════════════════

class RiskManager:
    """
    VaR: Maximum expected loss at confidence level
    CVaR (ES): Expected loss given VaR is exceeded
    Properties of coherent risk: monotonicity, sub-additivity, 
    positive homogeneity, translation invariance
    """
    
    @staticmethod
    def var_historical(returns: np.ndarray, confidence: float = 0.95,
                      holding_period: int = 1) -> float:
        """Historical VaR"""
        if holding_period > 1:
            # Scale by square root of time (assumes i.i.d.)
            returns = returns * np.sqrt(holding_period)
        return -np.percentile(returns, (1 - confidence) * 100)
    
    @staticmethod
    def var_parametric(returns: np.ndarray, confidence: float = 0.95,
                      holding_period: int = 1) -> float:
        """Parametric (Gaussian) VaR"""
        mu = np.mean(returns) * holding_period
        sigma = np.std(returns, ddof=1) * np.sqrt(holding_period)
        z = stats.norm.ppf(1 - confidence)
        return -(mu + z * sigma)
    
    @staticmethod
    def cvar_historical(returns: np.ndarray, confidence: float = 0.95,
                       holding_period: int = 1) -> float:
        """Conditional VaR (Expected Shortfall) — coherent risk measure"""
        if holding_period > 1:
            returns = returns * np.sqrt(holding_period)
        var = -np.percentile(returns, (1 - confidence) * 100)
        return -np.mean(returns[returns <= -var])
    
    @staticmethod
    def cvar_parametric(returns: np.ndarray, confidence: float = 0.95) -> float:
        """Parametric CVaR for normal distribution"""
        mu = np.mean(returns)
        sigma = np.std(returns, ddof=1)
        z = stats.norm.ppf(1 - confidence)
        return -(mu - sigma * stats.norm.pdf(z) / (1 - confidence))
    
    @staticmethod
    def max_drawdown(prices: np.ndarray) -> dict:
        """Maximum drawdown analysis"""
        cummax = np.maximum.accumulate(prices)
        drawdowns = (prices - cummax) / cummax
        max_dd = np.min(drawdowns)
        max_dd_end = np.argmin(drawdowns)
        max_dd_start = np.argmax(prices[:max_dd_end + 1])
        
        return {
            'max_drawdown': round(max_dd, 4),
            'max_drawdown_pct': round(max_dd * 100, 2),
            'peak_index': int(max_dd_start),
            'trough_index': int(max_dd_end),
            'recovery_needed_pct': round((-max_dd / (1 + max_dd)) * 100, 2)
        }
    
    @staticmethod
    def comprehensive_risk_report(returns: np.ndarray, prices: np.ndarray,
                                  portfolio_value: float = 1000000) -> dict:
        """Complete risk analysis"""
        return {
            'var_95_1d': round(RiskManager.var_historical(returns, 0.95) * portfolio_value, 2),
            'var_99_1d': round(RiskManager.var_historical(returns, 0.99) * portfolio_value, 2),
            'var_95_10d': round(RiskManager.var_historical(returns, 0.95, 10) * portfolio_value, 2),
            'cvar_95_1d': round(RiskManager.cvar_historical(returns, 0.95) * portfolio_value, 2),
            'cvar_99_1d': round(RiskManager.cvar_historical(returns, 0.99) * portfolio_value, 2),
            'max_drawdown': RiskManager.max_drawdown(prices),
            'daily_volatility': round(np.std(returns, ddof=1), 6),
            'annual_volatility': round(np.std(returns, ddof=1) * np.sqrt(TRADING_DAYS_YEAR), 4),
            'skewness': round(float(stats.skew(returns)), 4),
            'kurtosis': round(float(stats.kurtosis(returns)), 4),
            'jarque_bera': round(float(stats.jarque_bera(returns).statistic), 4),
            'is_normal': float(stats.jarque_bera(returns).pvalue) > 0.05
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 13. KAHNEMAN & TVERSKY (1979) — PROSPECT THEORY
#     Paper: "Prospect Theory: An Analysis of Decision Under Risk"
#     Nobel Prize 2002
# ═══════════════════════════════════════════════════════════════════════════════

class ProspectTheory:
    """
    Value function: v(x) = x^α for gains, -λ(-x)^β for losses
    Probability weighting: w(p) = p^γ / (p^γ + (1-p)^γ)^(1/γ)
    
    Default parameters (Tversky & Kahneman 1992):
    α = β = 0.88, λ = 2.25, γ = 0.61
    """
    
    def __init__(self, alpha: float = 0.88, beta: float = 0.88,
                 lambda_: float = 2.25, gamma: float = 0.61):
        self.alpha = alpha
        self.beta = beta
        self.lambda_ = lambda_  # Loss aversion coefficient
        self.gamma = gamma
    
    def value_function(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Prospect theory value function — asymmetric for gains/losses"""
        x = np.asarray(x)
        result = np.where(
            x >= 0,
            np.power(x, self.alpha),
            -self.lambda_ * np.power(-x, self.beta)
        )
        return result
    
    def probability_weight(self, p: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Prelec (1998) probability weighting function"""
        p = np.asarray(p, dtype=float)
        p = np.clip(p, 1e-10, 1 - 1e-10)
        return np.power(p, self.gamma) / \
               np.power(np.power(p, self.gamma) + np.power(1 - p, self.gamma), 1 / self.gamma)
    
    def prospect_value(self, outcomes: np.ndarray, probabilities: np.ndarray) -> float:
        """Calculate prospect value of a gamble"""
        values = self.value_function(outcomes)
        weights = self.probability_weight(probabilities)
        # Normalize weights
        weights = weights / weights.sum()
        return float(np.dot(values, weights))
    
    def disposition_effect_score(self, trades: List[dict]) -> dict:
        """
        Measure disposition effect (tendency to hold losers, sell winners)
        Input: list of {'entry_price', 'current_price', 'sold': bool}
        """
        gains_realized = sum(1 for t in trades if t['current_price'] > t['entry_price'] and t['sold'])
        gains_paper = sum(1 for t in trades if t['current_price'] > t['entry_price'] and not t['sold'])
        losses_realized = sum(1 for t in trades if t['current_price'] < t['entry_price'] and t['sold'])
        losses_paper = sum(1 for t in trades if t['current_price'] < t['entry_price'] and not t['sold'])
        
        pgr = gains_realized / (gains_realized + gains_paper) if (gains_realized + gains_paper) > 0 else 0
        plr = losses_realized / (losses_realized + losses_paper) if (losses_realized + losses_paper) > 0 else 0
        
        return {
            'proportion_gains_realized': round(pgr, 4),
            'proportion_losses_realized': round(plr, 4),
            'disposition_effect': round(pgr - plr, 4),  # Should be ~0 for rational trader
            'is_disposition_prone': pgr > plr,
            'loss_aversion_lambda': self.lambda_
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 14. KELLY (1956) — OPTIMAL POSITION SIZING
#     Paper: "A New Interpretation of Information Rate"
#     Applied to trading by Ed Thorp
# ═══════════════════════════════════════════════════════════════════════════════

class KellyCriterion:
    """
    f* = (bp - q) / b    [simple Kelly]
    f* = μ/σ²            [continuous Kelly for Gaussian returns]
    
    Where: b = odds, p = win probability, q = 1-p
    """
    
    @staticmethod
    def simple_kelly(win_prob: float, win_loss_ratio: float) -> dict:
        """Simple Kelly for binary outcomes (sports betting / simple trades)"""
        b = win_loss_ratio
        p = win_prob
        q = 1 - p
        
        kelly_fraction = (b * p - q) / b
        
        return {
            'full_kelly': round(max(kelly_fraction, 0), 4),
            'half_kelly': round(max(kelly_fraction / 2, 0), 4),
            'quarter_kelly': round(max(kelly_fraction / 4, 0), 4),
            'expected_edge': round(b * p - q, 4),
            'should_bet': kelly_fraction > 0
        }
    
    @staticmethod
    def continuous_kelly(returns: np.ndarray) -> dict:
        """Continuous Kelly for normally distributed returns"""
        mu = np.mean(returns) * TRADING_DAYS_YEAR
        sigma = np.std(returns, ddof=1) * np.sqrt(TRADING_DAYS_YEAR)
        
        kelly_fraction = mu / (sigma ** 2) if sigma > 0 else 0
        
        # Growth rate: g = r + f*μ - f²*σ²/2
        g = RISK_FREE_RATE + kelly_fraction * mu - 0.5 * kelly_fraction**2 * sigma**2
        
        return {
            'full_kelly_leverage': round(kelly_fraction, 4),
            'half_kelly_leverage': round(kelly_fraction / 2, 4),
            'expected_growth_rate': round(g, 4),
            'annual_return': round(mu, 4),
            'annual_volatility': round(sigma, 4),
            'max_drawdown_estimate': round(-2 * sigma / mu if mu > 0 else float('inf'), 4)
        }
    
    @staticmethod
    def multi_asset_kelly(returns: pd.DataFrame) -> dict:
        """Multi-asset Kelly criterion: f* = Σ^(-1) * μ"""
        mu = returns.mean().values * TRADING_DAYS_YEAR
        cov = returns.cov().values * TRADING_DAYS_YEAR
        
        try:
            kelly_weights = np.linalg.solve(cov, mu)
            # Normalize for practical use
            leverage = np.sum(np.abs(kelly_weights))
            practical_weights = kelly_weights / leverage * 0.5  # Half Kelly
        except np.linalg.LinAlgError:
            n = len(mu)
            kelly_weights = np.ones(n) / n
            practical_weights = kelly_weights
        
        return {
            'full_kelly_weights': dict(zip(returns.columns, np.round(kelly_weights, 4))),
            'half_kelly_weights': dict(zip(returns.columns, np.round(practical_weights, 4))),
            'total_leverage': round(float(np.sum(np.abs(kelly_weights))), 4)
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 15. MANDELBROT (1963) — FAT TAILS & LÉVY DISTRIBUTIONS
#     Paper: "The Variation of Certain Speculative Prices"
# ═══════════════════════════════════════════════════════════════════════════════

class FatTailAnalysis:
    """
    Tests whether returns follow Gaussian (thin tails) or have fat tails
    Implements: Hill estimator, QQ analysis, stable distribution fitting
    """
    
    @staticmethod
    def tail_analysis(returns: np.ndarray) -> dict:
        """Comprehensive fat tail analysis"""
        n = len(returns)
        
        # Basic statistics
        skew = float(stats.skew(returns))
        kurt = float(stats.kurtosis(returns))  # excess kurtosis
        
        # Jarque-Bera test for normality
        jb_stat, jb_p = stats.jarque_bera(returns)
        
        # Shapiro-Wilk test (for small samples)
        if n <= 5000:
            sw_stat, sw_p = stats.shapiro(returns[:min(n, 5000)])
        else:
            sw_stat, sw_p = 0, 0
        
        # Hill tail index estimator (for right tail)
        sorted_abs = np.sort(np.abs(returns))[::-1]
        k = max(int(n * 0.05), 10)  # top 5% of observations
        hill_estimator = 1 / np.mean(np.log(sorted_abs[:k] / sorted_abs[k]))
        
        # Count extreme events (> 3σ, > 4σ)
        sigma = np.std(returns, ddof=1)
        extreme_3sigma = np.sum(np.abs(returns) > 3 * sigma)
        extreme_4sigma = np.sum(np.abs(returns) > 4 * sigma)
        
        # Expected under Gaussian
        expected_3sigma = n * 2 * (1 - stats.norm.cdf(3))
        expected_4sigma = n * 2 * (1 - stats.norm.cdf(4))
        
        return {
            'excess_kurtosis': round(kurt, 4),
            'skewness': round(skew, 4),
            'hill_tail_index': round(hill_estimator, 4),
            'jarque_bera_stat': round(float(jb_stat), 4),
            'jarque_bera_pvalue': round(float(jb_p), 6),
            'is_gaussian': float(jb_p) > 0.05,
            'extreme_events_3sigma': int(extreme_3sigma),
            'expected_3sigma_gaussian': round(expected_3sigma, 1),
            'extreme_events_4sigma': int(extreme_4sigma),
            'expected_4sigma_gaussian': round(expected_4sigma, 1),
            'fat_tail_ratio_3s': round(extreme_3sigma / max(expected_3sigma, 0.01), 2),
            'fat_tail_ratio_4s': round(extreme_4sigma / max(expected_4sigma, 0.01), 2),
            'verdict': 'FAT TAILS' if kurt > 1 else 'APPROXIMATELY GAUSSIAN'
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 16. ENGLE-GRANGER (1987) — COINTEGRATION & PAIRS TRADING
#     Paper: "Co-Integration and Error Correction"
#     Nobel Prize 2003
# ═══════════════════════════════════════════════════════════════════════════════

class PairsTrading:
    """
    If two price series are cointegrated:
    - Their linear combination is stationary
    - They mean-revert to a long-run equilibrium
    - Trading the spread is profitable
    
    Test: Augmented Dickey-Fuller on residuals of cointegrating regression
    """
    
    @staticmethod
    def adf_test(series: np.ndarray, max_lags: int = None) -> dict:
        """Augmented Dickey-Fuller unit root test (implemented from scratch)"""
        n = len(series)
        if max_lags is None:
            max_lags = int(np.ceil(12 * (n / 100) ** 0.25))
        
        # Δy(t) = α + γ*y(t-1) + Σ(δ_i * Δy(t-i)) + ε(t)
        dy = np.diff(series)
        y_lag = series[:-1]
        
        best_aic = np.inf
        best_result = None
        
        for lags in range(0, min(max_lags + 1, len(dy) // 4)):
            start = max(lags, 1)
            y = dy[start:]
            X = np.column_stack([np.ones(len(y)), y_lag[start:]])
            
            for lag in range(1, lags + 1):
                X = np.column_stack([X, dy[start - lag:-lag] if lag < start else dy[:len(y)]])
            
            try:
                beta = np.linalg.lstsq(X, y, rcond=None)[0]
                resid = y - X @ beta
                sse = np.sum(resid**2)
                k = X.shape[1]
                aic = len(y) * np.log(sse / len(y)) + 2 * k
                
                if aic < best_aic:
                    best_aic = aic
                    gamma = beta[1]
                    se_gamma = np.sqrt(sse / (len(y) - k) * np.linalg.inv(X.T @ X)[1, 1])
                    best_result = {
                        'adf_statistic': round(gamma / se_gamma, 4),
                        'gamma': round(gamma, 6),
                        'lags': lags
                    }
            except Exception:
                continue
        
        if best_result is None:
            return {'adf_statistic': 0, 'is_stationary': False}
        
        # Critical values (MacKinnon, approximate)
        critical_values = {'1%': -3.43, '5%': -2.86, '10%': -2.57}
        adf = best_result['adf_statistic']
        
        best_result['critical_values'] = critical_values
        best_result['is_stationary'] = adf < critical_values['5%']
        best_result['confidence_level'] = (
            '1%' if adf < critical_values['1%'] else
            '5%' if adf < critical_values['5%'] else
            '10%' if adf < critical_values['10%'] else
            'not significant'
        )
        
        return best_result
    
    @staticmethod
    def find_cointegrated_pairs(prices_df: pd.DataFrame, 
                                significance: float = 0.05) -> List[dict]:
        """Find all cointegrated pairs in a universe of stocks"""
        assets = prices_df.columns
        n = len(assets)
        pairs = []
        
        for i in range(n):
            for j in range(i + 1, n):
                # Run cointegrating regression: y = α + βx + ε
                y = prices_df[assets[i]].values
                x = prices_df[assets[j]].values
                
                X = np.column_stack([np.ones(len(x)), x])
                beta = np.linalg.lstsq(X, y, rcond=None)[0]
                spread = y - beta[0] - beta[1] * x
                
                # Test residuals for stationarity
                adf_result = PairsTrading.adf_test(spread)
                
                if adf_result.get('is_stationary', False):
                    half_life = PairsTrading._half_life(spread)
                    pairs.append({
                        'asset_1': assets[i],
                        'asset_2': assets[j],
                        'hedge_ratio': round(beta[1], 4),
                        'intercept': round(beta[0], 4),
                        'adf_statistic': adf_result['adf_statistic'],
                        'half_life_days': round(half_life, 1),
                        'spread_mean': round(np.mean(spread), 4),
                        'spread_std': round(np.std(spread), 4)
                    })
        
        return sorted(pairs, key=lambda x: x['adf_statistic'])
    
    @staticmethod
    def _half_life(spread: np.ndarray) -> float:
        """Mean reversion half-life via Ornstein-Uhlenbeck"""
        spread_lag = spread[:-1]
        spread_diff = np.diff(spread)
        X = np.column_stack([np.ones(len(spread_lag)), spread_lag])
        beta = np.linalg.lstsq(X, spread_diff, rcond=None)[0]
        theta = -beta[1]
        return np.log(2) / theta if theta > 0 else float('inf')
    
    @staticmethod
    def generate_signals(spread: np.ndarray, entry_z: float = 2.0,
                        exit_z: float = 0.5) -> np.ndarray:
        """Generate z-score based mean reversion signals"""
        mean = np.mean(spread)
        std = np.std(spread)
        z_score = (spread - mean) / std
        
        signals = np.zeros(len(spread))
        position = 0
        
        for i in range(1, len(spread)):
            if position == 0:
                if z_score[i] > entry_z:
                    position = -1  # Short spread (overvalued)
                elif z_score[i] < -entry_z:
                    position = 1   # Long spread (undervalued)
            elif position == 1:
                if z_score[i] > -exit_z:
                    position = 0   # Close long
            elif position == -1:
                if z_score[i] < exit_z:
                    position = 0   # Close short
            
            signals[i] = position
        
        return signals


# ═══════════════════════════════════════════════════════════════════════════════
# 17. VASICEK (1977) & HULL-WHITE (1990) — INTEREST RATE MODELS
#     Papers: "An Equilibrium Characterization of the Term Structure"
#             "Pricing Interest-Rate Derivative Securities"
# ═══════════════════════════════════════════════════════════════════════════════

class InterestRateModels:
    """
    Vasicek: dr = κ(θ - r)dt + σdW        [mean-reverting, can go negative]
    CIR:     dr = κ(θ - r)dt + σ√r·dW     [always positive]
    """
    
    @staticmethod
    def vasicek_simulate(r0: float, kappa: float, theta: float, sigma: float,
                         T: float, n_steps: int = 252, n_paths: int = 1000) -> np.ndarray:
        """Simulate Vasicek short rate paths"""
        dt = T / n_steps
        rates = np.zeros((n_paths, n_steps + 1))
        rates[:, 0] = r0
        
        for t in range(1, n_steps + 1):
            dW = np.random.standard_normal(n_paths) * np.sqrt(dt)
            rates[:, t] = rates[:, t-1] + kappa * (theta - rates[:, t-1]) * dt + sigma * dW
        
        return rates
    
    @staticmethod
    def vasicek_bond_price(r: float, kappa: float, theta: float, sigma: float,
                           T: float) -> float:
        """Analytical zero-coupon bond price under Vasicek"""
        B = (1 - np.exp(-kappa * T)) / kappa
        A = np.exp(
            (theta - sigma**2 / (2 * kappa**2)) * (B - T) - 
            sigma**2 * B**2 / (4 * kappa)
        )
        return A * np.exp(-B * r)
    
    @staticmethod
    def cir_simulate(r0: float, kappa: float, theta: float, sigma: float,
                     T: float, n_steps: int = 252, n_paths: int = 1000) -> np.ndarray:
        """Simulate CIR (Cox-Ingersoll-Ross) model"""
        dt = T / n_steps
        rates = np.zeros((n_paths, n_steps + 1))
        rates[:, 0] = r0
        
        for t in range(1, n_steps + 1):
            dW = np.random.standard_normal(n_paths) * np.sqrt(dt)
            rates[:, t] = np.maximum(
                rates[:, t-1] + kappa * (theta - rates[:, t-1]) * dt + \
                sigma * np.sqrt(np.maximum(rates[:, t-1], 0)) * dW,
                0
            )
        
        return rates


# ═══════════════════════════════════════════════════════════════════════════════
# 18. UNIFIED SIGNAL GENERATOR — COMBINING ALL MODELS
# ═══════════════════════════════════════════════════════════════════════════════

class SignalAggregator:
    """
    Combines signals from all mathematical models into a unified 
    weighted signal with confidence scoring.
    """
    
    DEFAULT_WEIGHTS = {
        'momentum': 0.15,
        'mean_reversion': 0.15,
        'garch_regime': 0.12,
        'capm_alpha': 0.08,
        'kelly_sizing': 0.10,
        'risk_adjusted': 0.15,
        'fat_tail_warning': 0.10,
        'prospect_theory': 0.05,
        'volatility_forecast': 0.10
    }
    
    @staticmethod
    def generate_composite_signal(
        returns: np.ndarray,
        prices: np.ndarray,
        market_returns: Optional[np.ndarray] = None,
        asset_name: str = "ASSET",
        weights: Optional[dict] = None
    ) -> TradeSignal:
        """Generate a unified trade signal from all models"""
        
        if weights is None:
            weights = SignalAggregator.DEFAULT_WEIGHTS
        
        signals = {}
        metadata = {}
        
        # 1. MOMENTUM (Jegadeesh-Titman)
        lookbacks = [20, 60, 252]
        mom_scores = []
        for lb in lookbacks:
            if len(returns) > lb:
                cum_ret = np.sum(returns[-lb:])
                mom_scores.append(np.sign(cum_ret) * min(abs(cum_ret) / (np.std(returns) * np.sqrt(lb) + 1e-10), 1))
        signals['momentum'] = np.mean(mom_scores) if mom_scores else 0
        
        # 2. MEAN REVERSION (z-score)
        if len(prices) > 60:
            ma_60 = np.mean(prices[-60:])
            std_60 = np.std(prices[-60:])
            z_score = (prices[-1] - ma_60) / (std_60 + 1e-10)
            signals['mean_reversion'] = -np.clip(z_score / 2, -1, 1)  # Contrarian
        else:
            signals['mean_reversion'] = 0
        
        # 3. GARCH REGIME
        garch = GARCHModel()
        try:
            garch_result = garch.fit(returns)
            vol_forecast = garch.forecast(returns, 5)
            current_vol = np.std(returns[-20:])
            avg_vol = np.std(returns)
            # Low vol = bullish, high vol = bearish
            vol_ratio = current_vol / (avg_vol + 1e-10)
            signals['garch_regime'] = np.clip(1 - vol_ratio, -1, 1)
            metadata['garch'] = garch_result
            metadata['vol_forecast_5d'] = vol_forecast.tolist()
        except Exception:
            signals['garch_regime'] = 0
        
        # 4. CAPM ALPHA
        if market_returns is not None and len(market_returns) == len(returns):
            capm = CAPModel.calculate_beta(returns, market_returns)
            alpha_signal = np.clip(capm['alpha_annual'] / 0.05, -1, 1)
            signals['capm_alpha'] = alpha_signal
            metadata['capm'] = capm
        else:
            signals['capm_alpha'] = 0
        
        # 5. KELLY SIZING
        kelly = KellyCriterion.continuous_kelly(returns)
        kelly_signal = np.clip(kelly['full_kelly_leverage'] / 2, -1, 1)
        signals['kelly_sizing'] = kelly_signal
        metadata['kelly'] = kelly
        
        # 6. RISK-ADJUSTED (Sharpe momentum)
        if len(returns) > 60:
            rolling_sharpe = (np.mean(returns[-60:]) * TRADING_DAYS_YEAR - RISK_FREE_RATE) / \
                           (np.std(returns[-60:]) * np.sqrt(TRADING_DAYS_YEAR) + 1e-10)
            signals['risk_adjusted'] = np.clip(rolling_sharpe / 2, -1, 1)
        else:
            signals['risk_adjusted'] = 0
        
        # 7. FAT TAIL WARNING
        fat_tail = FatTailAnalysis.tail_analysis(returns)
        if fat_tail['excess_kurtosis'] > 3:
            signals['fat_tail_warning'] = -0.3  # Reduce exposure
        else:
            signals['fat_tail_warning'] = 0.1   # Normal conditions
        metadata['fat_tails'] = fat_tail
        
        # 8. PROSPECT THEORY (contrarian bias correction)
        recent_returns = returns[-5:]
        if np.mean(recent_returns) > 0:
            signals['prospect_theory'] = -0.1  # Counter disposition effect
        else:
            signals['prospect_theory'] = 0.1
        
        # 9. VOLATILITY FORECAST
        if len(returns) > 20:
            short_vol = np.std(returns[-5:]) * np.sqrt(TRADING_DAYS_YEAR)
            long_vol = np.std(returns[-60:]) * np.sqrt(TRADING_DAYS_YEAR) if len(returns) > 60 else short_vol
            vol_regime = short_vol / (long_vol + 1e-10)
            signals['volatility_forecast'] = np.clip(1 - vol_regime, -1, 1) * 0.5
        else:
            signals['volatility_forecast'] = 0
        
        # AGGREGATE
        composite = sum(signals.get(k, 0) * weights.get(k, 0) for k in weights)
        composite = np.clip(composite, -1, 1)
        
        # Determine direction
        if composite > 0.15:
            direction = "LONG"
        elif composite < -0.15:
            direction = "SHORT"
        else:
            direction = "HOLD"
        
        # Risk management
        current_price = prices[-1]
        atr = np.mean(np.abs(np.diff(prices[-15:]))) if len(prices) > 15 else current_price * 0.02
        
        if direction == "LONG":
            stop_loss = current_price - 2 * atr
            take_profit = current_price + 3 * atr
        elif direction == "SHORT":
            stop_loss = current_price + 2 * atr
            take_profit = current_price - 3 * atr
        else:
            stop_loss = 0
            take_profit = 0
        
        # Position size (fractional Kelly)
        position_size = abs(composite) * kelly.get('half_kelly_leverage', 0.1)
        position_size = min(position_size, 0.25)  # Max 25% allocation
        
        # Confidence (based on signal agreement)
        signal_directions = [np.sign(v) for v in signals.values() if v != 0]
        if signal_directions:
            agreement = abs(np.mean(signal_directions))
        else:
            agreement = 0
        
        return TradeSignal(
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            asset=asset_name,
            direction=direction,
            strength=round(composite, 4),
            model="UNIFIED_CONFLUENCE",
            price=round(current_price, 2),
            stop_loss=round(stop_loss, 2),
            take_profit=round(take_profit, 2),
            position_size=round(position_size, 4),
            confidence=round(agreement, 4),
            metadata={
                'individual_signals': {k: round(v, 4) for k, v in signals.items()},
                'model_details': metadata
            }
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 19. QUANT ENGINE — MASTER CLASS
# ═══════════════════════════════════════════════════════════════════════════════

class QuantEngine:
    """
    Master class that orchestrates all mathematical models.
    Feed it price data and it runs everything.
    """
    
    def __init__(self, prices: Union[pd.Series, np.ndarray], 
                 market_prices: Optional[np.ndarray] = None,
                 asset_name: str = "ASSET",
                 asset_class: AssetClass = AssetClass.STOCK):
        
        if isinstance(prices, pd.Series):
            self.prices = prices.values
        else:
            self.prices = np.array(prices)
        
        self.returns = np.diff(np.log(self.prices))
        self.simple_returns = np.diff(self.prices) / self.prices[:-1]
        self.asset_name = asset_name
        self.asset_class = asset_class
        
        self.market_prices = market_prices
        self.market_returns = np.diff(np.log(market_prices)) if market_prices is not None else None
    
    def run_all(self, verbose: bool = True) -> dict:
        """Run all models and return comprehensive analysis"""
        results = {}
        
        if verbose:
            print("=" * 70)
            print(f"  QUANT ENGINE — {self.asset_name} ({self.asset_class.value.upper()})")
            print(f"  Data Points: {len(self.prices)} | Returns: {len(self.returns)}")
            print("=" * 70)
        
        # ─── 1. GBM Parameters ───
        if verbose: print("\n📊 [1/12] Geometric Brownian Motion (Samuelson 1965)...")
        results['gbm'] = GeometricBrownianMotion.estimate_parameters(self.prices)
        if verbose:
            print(f"   μ (annual): {results['gbm']['mu_annual']:.4f}")
            print(f"   σ (annual): {results['gbm']['sigma_annual']:.4f}")
        
        # ─── 2. Random Walk Test ───
        if verbose: print("\n🎲 [2/12] Random Walk Test (Bachelier 1900)...")
        results['random_walk'] = BachelierModel.random_walk_test(self.returns)
        if verbose:
            for k, v in results['random_walk'].items():
                print(f"   {k}: VR={v['variance_ratio']:.4f}, "
                      f"Random Walk: {'✓' if v['is_random_walk'] else '✗'}")
        
        # ─── 3. Fat Tail Analysis ───
        if verbose: print("\n📈 [3/12] Fat Tail Analysis (Mandelbrot 1963)...")
        results['fat_tails'] = FatTailAnalysis.tail_analysis(self.returns)
        if verbose:
            ft = results['fat_tails']
            print(f"   Excess Kurtosis: {ft['excess_kurtosis']:.4f}")
            print(f"   3σ Events: {ft['extreme_events_3sigma']} "
                  f"(expected: {ft['expected_3sigma_gaussian']:.1f})")
            print(f"   Verdict: {ft['verdict']}")
        
        # ─── 4. GARCH Volatility ───
        if verbose: print("\n📉 [4/12] GARCH(1,1) Volatility (Engle 1982, Bollerslev 1986)...")
        garch = GARCHModel()
        results['garch'] = garch.fit(self.returns)
        vol_forecast = garch.forecast(self.returns, 10)
        results['garch']['vol_forecast_10d'] = np.round(vol_forecast * np.sqrt(TRADING_DAYS_YEAR), 4).tolist()
        if verbose:
            g = results['garch']
            print(f"   α={g['alpha']:.4f}, β={g['beta']:.4f}, "
                  f"Persistence={g['persistence']:.4f}")
            print(f"   Long-run Vol: {g['long_run_volatility_annual']:.4f}")
            print(f"   Half-life: {g['half_life_days']} days")
        
        # ─── 5. CAPM ───
        if self.market_returns is not None:
            min_len = min(len(self.returns), len(self.market_returns))
            if verbose: print("\n🏛️  [5/12] CAPM (Sharpe 1964)...")
            results['capm'] = CAPModel.calculate_beta(
                self.returns[:min_len], self.market_returns[:min_len]
            )
            if verbose:
                c = results['capm']
                print(f"   Beta: {c['beta']:.4f}")
                print(f"   Jensen's Alpha (annual): {c['alpha_annual']:.4f}")
                print(f"   R²: {c['r_squared']:.4f}")
        
        # ─── 6. Risk Analysis ───
        if verbose: print("\n⚠️  [6/12] Risk Analysis (Artzner 1999, Jorion 1997)...")
        results['risk'] = RiskManager.comprehensive_risk_report(
            self.returns, self.prices, portfolio_value=1000000
        )
        if verbose:
            r = results['risk']
            print(f"   VaR 95% (1-day, ₹10L): ₹{r['var_95_1d']:,.0f}")
            print(f"   CVaR 95% (1-day, ₹10L): ₹{r['cvar_95_1d']:,.0f}")
            print(f"   Max Drawdown: {r['max_drawdown']['max_drawdown_pct']:.2f}%")
            print(f"   Annual Volatility: {r['annual_volatility']:.4f}")
        
        # ─── 7. Kelly Criterion ───
        if verbose: print("\n🎯 [7/12] Kelly Criterion (Kelly 1956, Thorp)...")
        results['kelly'] = KellyCriterion.continuous_kelly(self.returns)
        if verbose:
            k = results['kelly']
            print(f"   Full Kelly: {k['full_kelly_leverage']:.4f}x")
            print(f"   Half Kelly: {k['half_kelly_leverage']:.4f}x")
            print(f"   Expected Growth: {k['expected_growth_rate']:.4f}")
        
        # ─── 8. Prospect Theory ───
        if verbose: print("\n🧠 [8/12] Prospect Theory (Kahneman-Tversky 1979)...")
        pt = ProspectTheory()
        # Show asymmetric perception of recent P&L
        recent_rets = self.returns[-20:]
        perceived_values = pt.value_function(recent_rets * 100)  # Scale for visibility
        results['prospect_theory'] = {
            'loss_aversion_lambda': pt.lambda_,
            'recent_avg_return': round(np.mean(recent_rets), 6),
            'perceived_value': round(np.mean(perceived_values), 4),
            'pain_to_pleasure_ratio': round(abs(np.mean(perceived_values[recent_rets < 0])) / 
                                           (np.mean(perceived_values[recent_rets >= 0]) + 1e-10), 4)
                                           if np.any(recent_rets < 0) and np.any(recent_rets >= 0) else 0
        }
        if verbose:
            pt_r = results['prospect_theory']
            print(f"   Loss Aversion λ: {pt_r['loss_aversion_lambda']}")
            print(f"   Pain/Pleasure Ratio: {pt_r['pain_to_pleasure_ratio']:.2f}x")
        
        # ─── 9. Options Pricing (if relevant) ───
        if verbose: print("\n💰 [9/12] Options Pricing (Black-Scholes 1973)...")
        S = self.prices[-1]
        sigma = results['gbm']['sigma_annual']
        K_atm = round(S / 50) * 50  # Round to nearest 50 for Nifty-style
        
        call_price = BlackScholesModel.price(S, K_atm, 30/365, RISK_FREE_RATE, sigma, True)
        put_price = BlackScholesModel.price(S, K_atm, 30/365, RISK_FREE_RATE, sigma, False)
        greeks = BlackScholesModel.greeks(S, K_atm, 30/365, RISK_FREE_RATE, sigma, True)
        
        # Binomial (American) pricing
        binom = BinomialTreeModel.price(S, K_atm, 30/365, RISK_FREE_RATE, sigma, 100, True, True)
        
        # Monte Carlo
        mc = MonteCarloEngine.price_european(S, K_atm, 30/365, RISK_FREE_RATE, sigma, 50000, True)
        
        results['options'] = {
            'spot': round(S, 2),
            'strike_atm': K_atm,
            'expiry_days': 30,
            'iv_used': round(sigma, 4),
            'bs_call': round(call_price, 2),
            'bs_put': round(put_price, 2),
            'greeks': greeks,
            'binomial_american_call': binom['price'],
            'monte_carlo_call': mc['price'],
            'mc_std_error': mc['std_error'],
            'put_call_parity': BlackScholesModel.put_call_parity_check(
                call_price, put_price, S, K_atm, 30/365, RISK_FREE_RATE
            )
        }
        if verbose:
            o = results['options']
            print(f"   Spot: {o['spot']:.2f} | Strike: {o['strike_atm']}")
            print(f"   BS Call: {o['bs_call']:.2f} | BS Put: {o['bs_put']:.2f}")
            print(f"   Binomial (American): {o['binomial_american_call']:.2f}")
            print(f"   Monte Carlo: {o['monte_carlo_call']:.2f} ± {o['mc_std_error']:.2f}")
            print(f"   Delta: {o['greeks']['delta']:.4f} | Gamma: {o['greeks']['gamma']:.6f}")
            print(f"   Theta: {o['greeks']['theta']:.4f} | Vega: {o['greeks']['vega']:.4f}")
        
        # ─── 10. Heston Stochastic Vol ───
        if verbose: print("\n🌊 [10/12] Heston Stochastic Volatility (Heston 1993)...")
        v0 = sigma**2
        heston_result = HestonModel.price_mc(
            S, K_atm, v0, RISK_FREE_RATE, 
            kappa=2.0, theta=v0, xi=0.3, rho=-0.7,
            T=30/365, n_sims=20000, is_call=True
        )
        results['heston'] = heston_result
        if verbose:
            print(f"   Heston Call: {heston_result['heston_price']:.2f}")
            print(f"   BS Call:     {heston_result['bs_price']:.2f}")
            print(f"   Vol Smile Effect: {heston_result['vol_smile_effect']:.2f}")
        
        # ─── 11. Interest Rate Model ───
        if verbose: print("\n🏦 [11/12] Vasicek Interest Rate Model (Vasicek 1977)...")
        bond_price = InterestRateModels.vasicek_bond_price(
            r=RISK_FREE_RATE, kappa=0.5, theta=RISK_FREE_RATE, 
            sigma=0.01, T=1.0
        )
        results['interest_rates'] = {
            'vasicek_1y_bond_price': round(bond_price, 6),
            'implied_yield': round(-np.log(bond_price), 4)
        }
        if verbose:
            print(f"   1Y Bond Price: {bond_price:.6f}")
            print(f"   Implied Yield: {results['interest_rates']['implied_yield']:.4f}")
        
        # ─── 12. UNIFIED SIGNAL ───
        if verbose: print("\n🎯 [12/12] Unified Signal (All Models Combined)...")
        signal = SignalAggregator.generate_composite_signal(
            self.returns, self.prices, self.market_returns, self.asset_name
        )
        results['signal'] = {
            'direction': signal.direction,
            'strength': signal.strength,
            'confidence': signal.confidence,
            'stop_loss': signal.stop_loss,
            'take_profit': signal.take_profit,
            'position_size': signal.position_size,
            'individual_signals': signal.metadata.get('individual_signals', {})
        }
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"  ⚡ FINAL SIGNAL: {signal.direction}")
            print(f"  Strength: {signal.strength:.4f} | Confidence: {signal.confidence:.4f}")
            print(f"  Price: {signal.price:.2f}")
            print(f"  Stop Loss: {signal.stop_loss:.2f} | Take Profit: {signal.take_profit:.2f}")
            print(f"  Position Size: {signal.position_size:.4f}")
            print(f"\n  Individual Model Signals:")
            for model, score in signal.metadata.get('individual_signals', {}).items():
                bar = '█' * int(abs(score) * 20)
                direction = '↑' if score > 0 else '↓' if score < 0 else '─'
                print(f"    {model:25s} {direction} {score:+.4f} {bar}")
            print(f"{'='*70}")
        
        return results


# ═══════════════════════════════════════════════════════════════════════════════
# 20. DEMO — SYNTHETIC DATA GENERATOR & FULL RUN
# ═══════════════════════════════════════════════════════════════════════════════

def generate_synthetic_data(n_days: int = 500, n_assets: int = 5, 
                           asset_class: str = "stock") -> dict:
    """Generate realistic synthetic market data for testing"""
    np.random.seed(42)
    
    dates = pd.date_range(end=datetime.now(), periods=n_days, freq='B')
    
    if asset_class == "crypto":
        # Bitcoin-like: higher vol, 24/7
        mu, sigma = 0.0005, 0.04
        base_price = 85000
    elif asset_class == "nifty":
        # Nifty-50 like
        mu, sigma = 0.0004, 0.012
        base_price = 23000
    else:
        mu, sigma = 0.0003, 0.015
        base_price = 100
    
    # Generate correlated asset prices using GBM with regime changes
    assets = {}
    names = {
        "stock": ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK"],
        "crypto": ["BTC", "ETH", "SOL", "AVAX", "DOT"],
        "nifty": ["NIFTY50", "BANKNIFTY", "RELIANCE", "TCS", "HDFCBANK"]
    }
    
    asset_names = names.get(asset_class, names["stock"])[:n_assets]
    
    # Correlation matrix
    rho = 0.6
    corr = np.full((n_assets, n_assets), rho)
    np.fill_diagonal(corr, 1.0)
    L = np.linalg.cholesky(corr)
    
    for i, name in enumerate(asset_names):
        # Regime-switching volatility
        returns = np.zeros(n_days - 1)
        vol_multiplier = np.ones(n_days - 1)
        
        # Add volatility clustering (GARCH-like)
        for t in range(1, n_days - 1):
            if abs(returns[t-1]) > 2 * sigma:
                vol_multiplier[t] = vol_multiplier[t-1] * 1.2
            else:
                vol_multiplier[t] = vol_multiplier[t-1] * 0.98 + 0.02
        
        Z = np.random.standard_normal(n_days - 1)
        correlated_Z = L[i, :min(i+1, n_assets)] @ np.random.standard_normal((min(i+1, n_assets), n_days - 1))
        
        returns = (mu + (sigma * vol_multiplier + 0.005 * i) * correlated_Z)
        
        # Add fat tails via t-distribution mixing
        t_noise = stats.t.rvs(df=5, size=n_days - 1) * sigma * 0.1
        returns += t_noise
        
        prices = np.zeros(n_days)
        prices[0] = base_price * (1 + 0.1 * i)
        for t in range(1, n_days):
            prices[t] = prices[t-1] * np.exp(returns[t-1])
        
        assets[name] = prices
    
    # Market index (equal-weighted composite)
    market = np.mean([assets[n] for n in asset_names], axis=0)
    
    return {
        'prices': pd.DataFrame(assets, index=dates),
        'market': market,
        'dates': dates,
        'asset_names': asset_names,
        'asset_class': asset_class
    }


def run_portfolio_demo(data: dict) -> dict:
    """Run Markowitz portfolio optimization on multi-asset data"""
    print("\n" + "=" * 70)
    print("  MARKOWITZ PORTFOLIO OPTIMIZATION (1952)")
    print("=" * 70)
    
    prices_df = data['prices']
    returns_df = np.log(prices_df / prices_df.shift(1)).dropna()
    
    optimizer = MarkowitzOptimizer(returns_df)
    
    # Minimum variance portfolio
    min_var = optimizer.minimum_variance_portfolio()
    print("\n📊 Minimum Variance Portfolio:")
    for asset, weight in min_var['weights'].items():
        if weight > 0.01:
            print(f"   {asset:15s}: {weight*100:.1f}%")
    print(f"   Expected Return: {min_var['return']*100:.2f}%")
    print(f"   Volatility:      {min_var['volatility']*100:.2f}%")
    print(f"   Sharpe Ratio:    {min_var['sharpe_ratio']:.4f}")
    
    # Max Sharpe portfolio
    max_sharpe = optimizer.max_sharpe_portfolio()
    print("\n📊 Maximum Sharpe (Tangency) Portfolio:")
    for asset, weight in max_sharpe['weights'].items():
        if weight > 0.01:
            print(f"   {asset:15s}: {weight*100:.1f}%")
    print(f"   Expected Return: {max_sharpe['return']*100:.2f}%")
    print(f"   Volatility:      {max_sharpe['volatility']*100:.2f}%")
    print(f"   Sharpe Ratio:    {max_sharpe['sharpe_ratio']:.4f}")
    
    # Multi-asset Kelly
    kelly = KellyCriterion.multi_asset_kelly(returns_df)
    print("\n🎯 Kelly Optimal Weights:")
    for asset, weight in kelly['half_kelly_weights'].items():
        print(f"   {asset:15s}: {weight*100:.1f}%")
    
    return {'min_variance': min_var, 'max_sharpe': max_sharpe, 'kelly': kelly}


def run_pairs_trading_demo(data: dict) -> dict:
    """Run Engle-Granger cointegration analysis"""
    print("\n" + "=" * 70)
    print("  PAIRS TRADING — ENGLE-GRANGER COINTEGRATION (1987)")
    print("=" * 70)
    
    prices_df = data['prices']
    pairs = PairsTrading.find_cointegrated_pairs(prices_df)
    
    if pairs:
        print(f"\n   Found {len(pairs)} cointegrated pair(s):")
        for p in pairs:
            print(f"\n   {p['asset_1']} / {p['asset_2']}")
            print(f"   Hedge Ratio: {p['hedge_ratio']:.4f}")
            print(f"   ADF Stat:    {p['adf_statistic']:.4f}")
            print(f"   Half-Life:   {p['half_life_days']:.1f} days")
            
            # Generate signals for first pair
            y = prices_df[p['asset_1']].values
            x = prices_df[p['asset_2']].values
            spread = y - p['hedge_ratio'] * x - p['intercept']
            signals = PairsTrading.generate_signals(spread)
            
            # Strategy returns
            spread_returns = np.diff(spread) / np.abs(spread[:-1] + 1e-10)
            strat_returns = signals[:-1] * spread_returns
            strat_returns = strat_returns[strat_returns != 0]
            
            if len(strat_returns) > 0:
                ann_ret = np.mean(strat_returns) * TRADING_DAYS_YEAR
                ann_vol = np.std(strat_returns) * np.sqrt(TRADING_DAYS_YEAR)
                print(f"   Strategy Return: {ann_ret*100:.2f}%")
                print(f"   Strategy Sharpe: {ann_ret/(ann_vol+1e-10):.2f}")
    else:
        print("   No cointegrated pairs found (try with more correlated assets)")
    
    return {'pairs': pairs}


def main():
    """Full demonstration of all mathematical models"""
    
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                            ║
║          ██╗   ██╗███╗   ██╗██╗███████╗██╗███████╗██████╗                  ║
║          ██║   ██║████╗  ██║██║██╔════╝██║██╔════╝██╔══██╗                 ║
║          ██║   ██║██╔██╗ ██║██║█████╗  ██║█████╗  ██║  ██║                 ║
║          ██║   ██║██║╚██╗██║██║██╔══╝  ██║██╔══╝  ██║  ██║                 ║
║          ╚██████╔╝██║ ╚████║██║██║     ██║███████╗██████╔╝                 ║
║           ╚═════╝ ╚═╝  ╚═══╝╚═╝╚═╝     ╚═╝╚══════╝╚═════╝                  ║
║                                                                            ║
║          QUANTITATIVE TRADING ENGINE v1.0                                  ║
║          20 Mathematical Models | 125+ Years of Research                   ║
║          Stocks · Options · Crypto                                         ║
║                                                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    # ═══════════════════════════════════════════════════════════════════
    # DEMO 1: NIFTY-STYLE STOCK ANALYSIS
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "▓" * 70)
    print("  DEMO 1: NIFTY-50 STYLE STOCKS")
    print("▓" * 70)
    
    nifty_data = generate_synthetic_data(500, 5, "nifty")
    
    # Run full analysis on primary asset
    primary_prices = nifty_data['prices'].iloc[:, 0].values
    market = nifty_data['market']
    
    engine = QuantEngine(
        primary_prices, market, 
        nifty_data['asset_names'][0], 
        AssetClass.STOCK
    )
    stock_results = engine.run_all(verbose=True)
    
    # Portfolio optimization
    portfolio_results = run_portfolio_demo(nifty_data)
    
    # Pairs trading
    pairs_results = run_pairs_trading_demo(nifty_data)
    
    # ═══════════════════════════════════════════════════════════════════
    # DEMO 2: BITCOIN / CRYPTO ANALYSIS
    # ═══════════════════════════════════════════════════════════════════
    print("\n\n" + "▓" * 70)
    print("  DEMO 2: BITCOIN / CRYPTO")
    print("▓" * 70)
    
    crypto_data = generate_synthetic_data(365, 3, "crypto")
    btc_prices = crypto_data['prices'].iloc[:, 0].values
    
    engine_btc = QuantEngine(
        btc_prices, None, "BTC", AssetClass.CRYPTO
    )
    btc_results = engine_btc.run_all(verbose=True)
    
    # ═══════════════════════════════════════════════════════════════════
    # DEMO 3: OPTIONS CHAIN ANALYSIS
    # ═══════════════════════════════════════════════════════════════════
    print("\n\n" + "▓" * 70)
    print("  DEMO 3: OPTIONS CHAIN (BS + Binomial + MC + Heston)")
    print("▓" * 70)
    
    S = primary_prices[-1]
    sigma = stock_results['gbm']['sigma_annual']
    r = RISK_FREE_RATE
    
    print(f"\n  Underlying: {S:.2f} | IV: {sigma*100:.1f}% | Rate: {r*100:.1f}%")
    print(f"\n  {'Strike':>8} {'Type':>6} {'BS':>10} {'Binom':>10} {'MC':>10} "
          f"{'Delta':>8} {'Gamma':>8} {'Theta':>8} {'Vega':>8}")
    print("  " + "─" * 82)
    
    for K_offset in [-5, -2, -1, 0, 1, 2, 5]:
        K = round(S * (1 + K_offset * 0.02) / 50) * 50
        T = 30 / 365
        
        for is_call in [True, False]:
            bs = BlackScholesModel.price(S, K, T, r, sigma, is_call)
            binom = BinomialTreeModel.price(S, K, T, r, sigma, 100, is_call, True)
            mc = MonteCarloEngine.price_european(S, K, T, r, sigma, 30000, is_call)
            greeks = BlackScholesModel.greeks(S, K, T, r, sigma, is_call)
            
            opt_type = "CALL" if is_call else "PUT"
            print(f"  {K:>8.0f} {opt_type:>6} {bs:>10.2f} {binom['price']:>10.2f} "
                  f"{mc['price']:>10.2f} {greeks['delta']:>8.4f} "
                  f"{greeks['gamma']:>8.6f} {greeks['theta']:>8.4f} {greeks['vega']:>8.4f}")
    
    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    print("\n\n" + "═" * 70)
    print("  MODELS EXECUTED SUMMARY")
    print("═" * 70)
    
    models_run = [
        ("Bachelier (1900)", "Random Walk & Brownian Motion", "✓"),
        ("Samuelson (1965)", "Geometric Brownian Motion / EMH", "✓"),
        ("Markowitz (1952)", "Mean-Variance Portfolio Optimization", "✓"),
        ("Sharpe (1964)", "CAPM — Beta, Alpha, R²", "✓"),
        ("Black-Scholes (1973)", "European Options Pricing", "✓"),
        ("Merton (1973)", "Greeks (Delta, Gamma, Theta, Vega, Rho)", "✓"),
        ("Cox-Ross-Rubinstein (1979)", "Binomial Tree (American Options)", "✓"),
        ("Boyle (1977)", "Monte Carlo Options Pricing", "✓"),
        ("Kahneman-Tversky (1979)", "Prospect Theory & Disposition Effect", "✓"),
        ("Engle (1982)", "ARCH Volatility Model", "✓"),
        ("Bollerslev (1986)", "GARCH(1,1) Volatility", "✓"),
        ("Engle-Granger (1987)", "Cointegration & Pairs Trading", "✓"),
        ("Fama-French (1992)", "3-Factor Model Framework", "✓"),
        ("Heston (1993)", "Stochastic Volatility Options", "✓"),
        ("Jegadeesh-Titman (1993)", "Momentum Strategy", "✓"),
        ("Jorion (1997)", "Value at Risk (VaR)", "✓"),
        ("Artzner (1999)", "CVaR / Expected Shortfall", "✓"),
        ("Kelly (1956)", "Optimal Position Sizing", "✓"),
        ("Mandelbrot (1963)", "Fat Tail Analysis", "✓"),
        ("Vasicek (1977)", "Interest Rate Modeling", "✓"),
    ]
    
    for paper, desc, status in models_run:
        print(f"  {status} {paper:30s} {desc}")
    
    print(f"\n  Total Models: {len(models_run)}")
    print(f"  Asset Classes: Stocks, Options, Crypto")
    print(f"  Signal System: Unified Confluence (weighted combination)")
    print("═" * 70)
    
    return {
        'stock': stock_results, 
        'crypto': btc_results,
        'portfolio': portfolio_results,
        'pairs': pairs_results
    }


if __name__ == "__main__":
    results = main()
