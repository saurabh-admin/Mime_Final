"""
╔══════════════════════════════════════════════════════════════════════╗
║  MODULE 1: VOLATILITY ENGINE                                       ║
║  Black-Scholes-Merton + GARCH(1,1) + Variance Risk Premium        ║
║  Nobel Prize: Scholes & Merton (1997)                              ║
╚══════════════════════════════════════════════════════════════════════╝

The single most important edge in option selling:
  Implied Volatility > Realized Volatility (most of the time)

This module quantifies that edge and tells you WHEN it's large enough
to sell, and when the market is correctly priced (no edge).
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import datetime, timedelta


class BlackScholesModel:
    """
    Black-Scholes-Merton option pricing and implied vol computation.
    
    This is the foundation — every other module builds on it.
    """

    @staticmethod
    def d1(S, K, T, r, sigma):
        """Compute d1 parameter."""
        if T <= 0 or sigma <= 0:
            return 0.0
        return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))

    @staticmethod
    def d2(S, K, T, r, sigma):
        """Compute d2 parameter."""
        return BlackScholesModel.d1(S, K, T, r, sigma) - sigma * np.sqrt(T)

    @staticmethod
    def call_price(S, K, T, r, sigma):
        """
        European call option price.
        
        S: spot price
        K: strike price  
        T: time to expiry in years
        r: risk-free rate (use India 10Y govt bond yield ~7%)
        sigma: volatility (annualized, as decimal e.g. 0.15 for 15%)
        """
        if T <= 0:
            return max(S - K, 0)
        d1 = BlackScholesModel.d1(S, K, T, r, sigma)
        d2 = d1 - sigma * np.sqrt(T)
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    @staticmethod
    def put_price(S, K, T, r, sigma):
        """European put option price."""
        if T <= 0:
            return max(K - S, 0)
        d1 = BlackScholesModel.d1(S, K, T, r, sigma)
        d2 = d1 - sigma * np.sqrt(T)
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    @staticmethod
    def implied_volatility(market_price, S, K, T, r, option_type="CE", 
                           low=0.01, high=5.0, tol=1e-6):
        """
        Compute implied volatility using Brent's method.
        
        Finds sigma such that BSM_price(sigma) = market_price
        """
        if T <= 0 or market_price <= 0:
            return 0.0
        
        price_func = (BlackScholesModel.call_price if option_type == "CE" 
                      else BlackScholesModel.put_price)
        
        def objective(sigma):
            return price_func(S, K, T, r, sigma) - market_price
        
        try:
            # Check boundaries
            if objective(low) * objective(high) > 0:
                # If both same sign, IV is outside range
                return 0.0
            return brentq(objective, low, high, xtol=tol)
        except (ValueError, RuntimeError):
            return 0.0

    @staticmethod
    def is_mispriced(market_price, S, K, T, r, sigma_model, option_type="CE", 
                     threshold_pct=5.0):
        """
        Check if an option is mispriced relative to model IV.
        
        Returns dict with theoretical price and edge.
        """
        price_func = (BlackScholesModel.call_price if option_type == "CE" 
                      else BlackScholesModel.put_price)
        
        theo_price = price_func(S, K, T, r, sigma_model)
        edge = market_price - theo_price
        edge_pct = (edge / max(theo_price, 0.01)) * 100
        
        return {
            "market_price": round(market_price, 2),
            "theoretical_price": round(theo_price, 2),
            "edge": round(edge, 2),
            "edge_pct": round(edge_pct, 2),
            "is_overpriced": edge_pct > threshold_pct,   # Good to SELL
            "is_underpriced": edge_pct < -threshold_pct,  # Good to BUY
        }


class GARCHForecaster:
    """
    GARCH(1,1) volatility forecaster.
    
    Predicts TOMORROW's realized volatility from today's data.
    Compares with current IV to find variance risk premium.
    
    σ²ₜ = ω + α·ε²ₜ₋₁ + β·σ²ₜ₋₁
    
    where:
      ω = long-run variance weight
      α = reaction to recent shock (news impact)
      β = persistence of previous variance
      α + β < 1 for stationarity
    """

    def __init__(self, omega=0.00001, alpha=0.08, beta=0.88):
        """
        Default params tuned for NIFTY-like behavior.
        
        alpha=0.08: moderate reaction to shocks
        beta=0.88:  high persistence (volatility clusters)
        alpha+beta=0.96: high but stationary
        """
        self.omega = omega
        self.alpha = alpha
        self.beta = beta
        self.current_variance = None
        self.long_run_variance = omega / (1 - alpha - beta) if (alpha + beta) < 1 else omega

    def fit(self, returns: np.ndarray):
        """
        Fit GARCH(1,1) to historical returns using variance targeting.
        
        returns: array of daily log returns
        """
        if len(returns) < 30:
            self.current_variance = np.var(returns)
            return
        
        # Variance targeting: set ω such that unconditional variance = sample variance
        sample_var = np.var(returns)
        self.long_run_variance = sample_var
        self.omega = sample_var * (1 - self.alpha - self.beta)
        
        # Initialize with sample variance
        variance = sample_var
        
        # Run GARCH filter
        for ret in returns:
            variance = self.omega + self.alpha * (ret ** 2) + self.beta * variance
        
        self.current_variance = variance

    def forecast(self, horizon_days: int = 1) -> dict:
        """
        Forecast volatility for next N days.
        
        For multi-step: σ²(h) = V_L + (α+β)^h × (σ²_current - V_L)
        where V_L = long-run variance
        """
        if self.current_variance is None:
            return {"error": "Model not fitted. Call fit() first."}
        
        persistence = self.alpha + self.beta
        forecasts = []
        
        for h in range(1, horizon_days + 1):
            var_h = self.long_run_variance + (persistence ** h) * (
                self.current_variance - self.long_run_variance
            )
            vol_h = np.sqrt(var_h) * np.sqrt(252)  # Annualize
            forecasts.append({
                "day": h,
                "variance": round(var_h, 8),
                "vol_daily": round(np.sqrt(var_h) * 100, 3),
                "vol_annualized": round(vol_h * 100, 2),
            })
        
        # Average forecast over horizon
        avg_vol = np.mean([f["vol_annualized"] for f in forecasts])
        
        return {
            "current_vol_annualized": round(np.sqrt(self.current_variance * 252) * 100, 2),
            "long_run_vol": round(np.sqrt(self.long_run_variance * 252) * 100, 2),
            "forecast_horizon": horizon_days,
            "avg_forecast_vol": round(avg_vol, 2),
            "daily_forecasts": forecasts,
        }

    def fit_from_prices(self, prices: np.ndarray) -> dict:
        """Convenience: fit from price series instead of returns."""
        if len(prices) < 2:
            return {"error": "Need at least 2 prices"}
        
        log_returns = np.diff(np.log(prices))
        self.fit(log_returns)
        return self.forecast(horizon_days=5)


class VarianceRiskPremium:
    """
    Variance Risk Premium (VRP) = Implied Vol - Realized Vol
    
    This is the #1 edge in option selling:
    - VRP is positive ~85% of the time in equity markets
    - Average VRP for NIFTY is ~2-4% annualized
    - When VRP is large → sell premium (edge is fat)
    - When VRP is negative → DON'T sell (market is underpricing risk)
    """

    @staticmethod
    def compute(
        implied_vol: float,        # Current IV (from NSE chain, annualized %)
        realized_vol: float,       # Historical realized vol (annualized %)
        garch_forecast: float = 0, # GARCH predicted vol (annualized %)
    ) -> dict:
        """
        Compute VRP and trading signal.
        
        All inputs as percentages (e.g., 15.0 for 15%).
        """
        vrp_realized = implied_vol - realized_vol
        vrp_garch = implied_vol - garch_forecast if garch_forecast > 0 else vrp_realized
        
        # Use the more conservative (larger) realized vol estimate
        conservative_rv = max(realized_vol, garch_forecast) if garch_forecast > 0 else realized_vol
        vrp_conservative = implied_vol - conservative_rv
        
        # Signal logic
        if vrp_conservative > 4.0:
            signal = "STRONG_SELL_PREMIUM"
            edge_quality = "EXCELLENT"
            confidence = min(95, 60 + vrp_conservative * 5)
        elif vrp_conservative > 2.0:
            signal = "SELL_PREMIUM"
            edge_quality = "GOOD"
            confidence = min(85, 50 + vrp_conservative * 5)
        elif vrp_conservative > 0.5:
            signal = "MILD_SELL"
            edge_quality = "MARGINAL"
            confidence = 40 + vrp_conservative * 5
        elif vrp_conservative > -1.0:
            signal = "NO_EDGE"
            edge_quality = "NONE"
            confidence = 30
        else:
            signal = "BUY_PREMIUM"  # Rare but important — hedging time
            edge_quality = "REVERSE"
            confidence = min(80, 40 + abs(vrp_conservative) * 5)
        
        return {
            "implied_vol": round(implied_vol, 2),
            "realized_vol_20d": round(realized_vol, 2),
            "garch_forecast": round(garch_forecast, 2),
            "vrp_vs_realized": round(vrp_realized, 2),
            "vrp_vs_garch": round(vrp_garch, 2),
            "vrp_conservative": round(vrp_conservative, 2),
            "signal": signal,
            "edge_quality": edge_quality,
            "confidence": round(confidence, 1),
        }

    @staticmethod
    def realized_vol(prices: np.ndarray, window: int = 20) -> float:
        """
        Compute realized (historical) volatility.
        
        Uses close-to-close log returns, annualized.
        """
        if len(prices) < window + 1:
            return 0.0
        
        log_returns = np.diff(np.log(prices[-window - 1:]))
        rv = np.std(log_returns) * np.sqrt(252) * 100
        return round(rv, 2)

    @staticmethod
    def yang_zhang_vol(open_p, high_p, low_p, close_p, window: int = 20) -> float:
        """
        Yang-Zhang volatility estimator — more efficient than close-to-close.
        Uses OHLC data for better estimate with same data window.
        
        5x more efficient than close-to-close estimator.
        """
        if len(close_p) < window + 1:
            return 0.0
        
        n = window
        o = np.log(open_p[-n:])
        h = np.log(high_p[-n:])
        l = np.log(low_p[-n:])
        c = np.log(close_p[-n:])
        c_prev = np.log(close_p[-n-1:-1])
        
        # Overnight returns
        rs = o - c_prev
        # Open-to-close returns  
        oc = c - o
        
        # Rogers-Satchell volatility
        rs_vol = np.mean(
            (h - o) * (h - c) + (l - o) * (l - c)
        )
        
        # Yang-Zhang combination
        k = 0.34 / (1.34 + (n + 1) / (n - 1))
        sigma_sq = (
            np.var(rs, ddof=1)
            + k * np.var(oc, ddof=1)
            + (1 - k) * rs_vol
        )
        
        vol = np.sqrt(sigma_sq * 252) * 100
        return round(vol, 2)


class VolatilityEngine:
    """
    Combined volatility intelligence.
    
    Wraps BSM + GARCH + VRP into a single analysis call.
    """

    def __init__(self, risk_free_rate: float = 0.07):
        """
        risk_free_rate: India 10Y govt bond yield (~7% as of 2024-25)
        """
        self.r = risk_free_rate
        self.bsm = BlackScholesModel()
        self.garch = GARCHForecaster()
        self.vrp = VarianceRiskPremium()

    def full_analysis(
        self,
        spot: float,
        prices_history: np.ndarray,  # Last 60+ daily close prices
        atm_ce_iv: float,            # ATM call IV from NSE (as %)
        atm_pe_iv: float,            # ATM put IV from NSE (as %)
        ohlc: dict = None,           # Optional: {open, high, low, close} arrays
    ) -> dict:
        """
        Complete volatility analysis for trading decisions.
        
        Returns:
          - Realized vol (20-day)
          - GARCH forecast
          - Yang-Zhang vol (if OHLC provided)
          - Variance risk premium
          - BSM mispricing signal
          - Overall vol regime
        """
        # Average IV
        avg_iv = (atm_ce_iv + atm_pe_iv) / 2
        
        # Realized vol
        rv_20d = self.vrp.realized_vol(prices_history, window=20)
        rv_10d = self.vrp.realized_vol(prices_history, window=10)
        rv_5d = self.vrp.realized_vol(prices_history, window=5)
        
        # Yang-Zhang (more efficient estimate)
        yz_vol = 0
        if ohlc and all(k in ohlc for k in ["open", "high", "low", "close"]):
            yz_vol = self.vrp.yang_zhang_vol(
                ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"]
            )
        
        # GARCH forecast
        garch_result = self.garch.fit_from_prices(prices_history)
        garch_vol = garch_result.get("avg_forecast_vol", rv_20d) if "error" not in garch_result else rv_20d
        
        # Variance risk premium
        vrp_result = self.vrp.compute(avg_iv, rv_20d, garch_vol)
        
        # Vol regime classification
        if avg_iv < 12:
            vol_regime = "ULTRA_LOW"
            regime_action = "Sell premium cautiously — low IV = low premium collected"
        elif avg_iv < 16:
            vol_regime = "LOW"
            regime_action = "Good for premium selling — steady decay environment"
        elif avg_iv < 20:
            vol_regime = "MODERATE"
            regime_action = "Standard conditions — check VRP for edge"
        elif avg_iv < 28:
            vol_regime = "HIGH"
            regime_action = "Elevated vol — rich premiums but higher risk"
        else:
            vol_regime = "EXTREME"
            regime_action = "Crisis conditions — avoid naked selling, use hedges"
        
        # Vol term structure signal
        if rv_5d > rv_20d * 1.3:
            vol_momentum = "EXPANDING"
            momentum_signal = "Recent vol spike — wait for stabilization"
        elif rv_5d < rv_20d * 0.7:
            vol_momentum = "CONTRACTING"
            momentum_signal = "Vol calming down — good entry window"
        else:
            vol_momentum = "STABLE"
            momentum_signal = "Stable vol — proceed normally"
        
        return {
            "implied_vol": round(avg_iv, 2),
            "ce_iv": round(atm_ce_iv, 2),
            "pe_iv": round(atm_pe_iv, 2),
            "realized_vol": {
                "rv_5d": rv_5d,
                "rv_10d": rv_10d,
                "rv_20d": rv_20d,
                "yang_zhang": yz_vol,
            },
            "garch": garch_result if "error" not in garch_result else {"forecast": garch_vol},
            "variance_risk_premium": vrp_result,
            "vol_regime": vol_regime,
            "regime_action": regime_action,
            "vol_momentum": vol_momentum,
            "momentum_signal": momentum_signal,
            "sell_premium_score": vrp_result["confidence"],
        }


# ═══════════════════════════════════════════════════════════════
#  TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n🔬 Volatility Engine Test\n")
    
    # Simulate NIFTY-like price history (60 days)
    np.random.seed(42)
    base = 24500
    returns = np.random.normal(0.0003, 0.01, 60)
    prices = base * np.cumprod(1 + returns)
    
    engine = VolatilityEngine(risk_free_rate=0.07)
    
    result = engine.full_analysis(
        spot=prices[-1],
        prices_history=prices,
        atm_ce_iv=14.5,
        atm_pe_iv=15.2,
    )
    
    print(f"  Spot:           ₹{prices[-1]:,.0f}")
    print(f"  Implied Vol:    {result['implied_vol']}%")
    print(f"  Realized 20d:   {result['realized_vol']['rv_20d']}%")
    print(f"  GARCH Forecast: {result['garch'].get('avg_forecast_vol', 'N/A')}%")
    print(f"  VRP:            {result['variance_risk_premium']['vrp_conservative']}%")
    print(f"  VRP Signal:     {result['variance_risk_premium']['signal']}")
    print(f"  Vol Regime:     {result['vol_regime']}")
    print(f"  Vol Momentum:   {result['vol_momentum']}")
    print(f"  Sell Score:     {result['sell_premium_score']}/100")
    
    # BSM test
    print(f"\n  ── BSM Pricing ──")
    bsm = BlackScholesModel()
    call = bsm.call_price(24800, 25000, 7/365, 0.07, 0.15)
    put = bsm.put_price(24800, 24600, 7/365, 0.07, 0.15)
    print(f"  25000 CE (7 DTE): ₹{call:.2f}")
    print(f"  24600 PE (7 DTE): ₹{put:.2f}")
    
    iv = bsm.implied_volatility(call, 24800, 25000, 7/365, 0.07, "CE")
    print(f"  Reverse IV:       {iv*100:.2f}%")
