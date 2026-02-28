"""
╔══════════════════════════════════════════════════════════════════════╗
║  MODULE 10: TAIL RISK SHIELD                                       ║
║  CVaR + Black Swan Protection + Auto-Hedge Triggers                ║
║  Foundation: Markowitz (Nobel 1990), Extreme Value Theory           ║
╚══════════════════════════════════════════════════════════════════════╝

One tail event can wipe out 100 winning trades.
This module ensures you survive the worst days.
"""

import numpy as np
from scipy.stats import norm, genpareto
from datetime import datetime


class TailRiskShield:
    """
    Portfolio-level risk management for naked option selling.
    
    Computes:
    - VaR (Value at Risk): maximum loss at given confidence
    - CVaR (Conditional VaR): expected loss BEYOND VaR (tail expectation)
    - Max drawdown estimation
    - Auto-hedge triggers
    - Position flatten signals
    """

    # Known tail events for Indian markets (for calibration)
    HISTORICAL_SHOCKS = {
        "covid_crash_2020": -0.13,      # -13% single day
        "demonetization_2016": -0.064,   # -6.4%
        "budget_shock_2018": -0.036,     # -3.6%
        "il&fs_crisis_2018": -0.055,     # -5.5%
        "global_financial_2008": -0.10,  # -10%
        "typical_bad_day": -0.025,       # -2.5%
        "flash_crash": -0.08,           # -8%
    }

    def __init__(self, confidence: float = 0.95):
        """
        confidence: VaR/CVaR confidence level (0.95 = 95%)
        """
        self.confidence = confidence

    def compute_var(self, returns: np.ndarray, horizon_days: int = 1) -> dict:
        """
        Value at Risk: "In the worst 5% of days, you'll lose at least this much."
        
        Three methods:
        1. Historical (nonparametric)
        2. Parametric (Gaussian)
        3. Cornish-Fisher (adjusted for skew/kurtosis — better for fat tails)
        """
        if len(returns) < 30:
            return {"error": "Need 30+ return observations"}

        alpha = 1 - self.confidence

        # Method 1: Historical VaR
        var_hist = -np.percentile(returns, alpha * 100)

        # Method 2: Parametric (Gaussian)
        mu = np.mean(returns)
        sigma = np.std(returns)
        z = norm.ppf(alpha)
        var_param = -(mu + z * sigma)

        # Method 3: Cornish-Fisher (skew/kurtosis adjusted)
        skew = float(np.mean(((returns - mu) / sigma) ** 3)) if sigma > 0 else 0
        kurt = float(np.mean(((returns - mu) / sigma) ** 4) - 3) if sigma > 0 else 0

        z_cf = (
            z + (z**2 - 1) * skew / 6
            + (z**3 - 3*z) * kurt / 24
            - (2*z**3 - 5*z) * skew**2 / 36
        )
        var_cf = -(mu + z_cf * sigma)

        # Scale to horizon
        sqrt_horizon = np.sqrt(horizon_days)
        
        # Use the most conservative (highest) estimate
        var_final = max(var_hist, var_param, var_cf) * sqrt_horizon

        return {
            "var_historical": round(var_hist * sqrt_horizon * 100, 3),
            "var_parametric": round(var_param * sqrt_horizon * 100, 3),
            "var_cornish_fisher": round(var_cf * sqrt_horizon * 100, 3),
            "var_conservative": round(var_final * 100, 3),  # As percentage
            "confidence": self.confidence,
            "horizon_days": horizon_days,
            "skewness": round(skew, 3),
            "excess_kurtosis": round(kurt, 3),
            "fat_tails": kurt > 1,
        }

    def compute_cvar(self, returns: np.ndarray, horizon_days: int = 1) -> dict:
        """
        Conditional VaR (Expected Shortfall):
        "GIVEN that we're in the worst 5%, how bad is it ON AVERAGE?"
        
        CVaR is always worse than VaR. It's the true risk measure.
        """
        if len(returns) < 30:
            return {"error": "Need 30+ return observations"}

        alpha = 1 - self.confidence
        var_threshold = np.percentile(returns, alpha * 100)
        
        # CVaR = average of returns below VaR threshold
        tail_returns = returns[returns <= var_threshold]
        cvar = -np.mean(tail_returns) if len(tail_returns) > 0 else -var_threshold

        sqrt_horizon = np.sqrt(horizon_days)

        return {
            "cvar": round(cvar * sqrt_horizon * 100, 3),  # As percentage
            "var": round(-var_threshold * sqrt_horizon * 100, 3),
            "tail_observations": len(tail_returns),
            "worst_observed": round(-np.min(returns) * sqrt_horizon * 100, 3),
            "confidence": self.confidence,
            "horizon_days": horizon_days,
        }

    def portfolio_risk(
        self,
        account_size: float,
        positions: list,      # List of position dicts from GreeksEngine
        returns: np.ndarray,  # Historical daily returns
        spot: float,
    ) -> dict:
        """
        Complete portfolio risk assessment.
        
        Combines VaR/CVaR with Greeks for scenario-based risk.
        """
        var_data = self.compute_var(returns)
        cvar_data = self.compute_cvar(returns)

        if "error" in var_data:
            return {"error": var_data["error"]}

        # Portfolio-level metrics
        net_delta = sum(p.get("position_delta", 0) for p in positions)
        net_gamma = sum(p.get("position_gamma", 0) for p in positions)
        net_vega = sum(p.get("position_vega", 0) for p in positions)
        net_theta = sum(p.get("position_theta", 0) for p in positions)

        # Dollar VaR: how much money you can lose
        var_pct = var_data["var_conservative"] / 100
        dollar_var = account_size * var_pct
        
        # Delta-adjusted loss in a VaR scenario
        spot_move_var = spot * var_pct
        delta_loss = abs(net_delta * spot_move_var)
        gamma_loss = abs(0.5 * net_gamma * spot_move_var**2)
        
        # Stress test: what happens in historical crashes?
        stress_tests = {}
        for event, shock in self.HISTORICAL_SHOCKS.items():
            spot_move = spot * shock
            loss_delta = net_delta * spot_move
            loss_gamma = 0.5 * net_gamma * (spot_move ** 2)
            # Vol typically spikes 2x in a crash
            loss_vega = net_vega * 10  # Assume +10% IV spike
            total_loss = loss_delta + loss_gamma + loss_vega
            stress_tests[event] = {
                "shock_pct": round(shock * 100, 1),
                "estimated_pnl": round(total_loss, 0),
                "pnl_pct_account": round(total_loss / account_size * 100, 2),
            }

        # Worst case from stress tests
        worst_stress = min(stress_tests.values(), key=lambda x: x["estimated_pnl"])
        
        # Risk budget: how much of account is at risk?
        max_loss = max(
            dollar_var,
            delta_loss + gamma_loss,
            abs(worst_stress["estimated_pnl"]),
        )
        risk_utilization = (max_loss / account_size) * 100

        return {
            "var": var_data,
            "cvar": cvar_data,
            "portfolio_greeks": {
                "net_delta": round(net_delta, 1),
                "net_gamma": round(net_gamma, 4),
                "net_vega": round(net_vega, 1),
                "net_theta": round(net_theta, 1),
            },
            "dollar_risk": {
                "var_dollar": round(dollar_var, 0),
                "delta_loss_at_var": round(delta_loss, 0),
                "gamma_loss_at_var": round(gamma_loss, 0),
                "max_estimated_loss": round(max_loss, 0),
            },
            "stress_tests": stress_tests,
            "risk_utilization_pct": round(risk_utilization, 1),
            "risk_level": (
                "CRITICAL" if risk_utilization > 20 else
                "HIGH" if risk_utilization > 10 else
                "MODERATE" if risk_utilization > 5 else
                "LOW"
            ),
        }

    def hedge_recommendation(
        self,
        account_size: float,
        spot: float,
        net_delta: float,
        net_vega: float,
        vix: float,
        regime: str = "LOW_VOL_RANGE",
    ) -> dict:
        """
        Auto-hedge recommendations based on current risk.
        
        Returns specific hedge trades to execute.
        """
        hedges = []
        urgency = "NONE"

        # ── Rule 1: Delta hedge ──
        if abs(net_delta) > 300:
            direction = "PE" if net_delta > 0 else "CE"
            hedge_strike_offset = 200 if "CRISIS" not in regime else 100
            hedges.append({
                "type": "DELTA_HEDGE",
                "action": f"BUY 1 lot far OTM {direction}",
                "strike_offset": hedge_strike_offset,
                "reason": f"Net delta {net_delta:.0f} exceeds ±300 threshold",
                "urgency": "HIGH",
            })
            urgency = "HIGH"

        # ── Rule 2: Vega hedge (vol spike protection) ──
        if net_vega < -3000 and vix < 15:
            hedges.append({
                "type": "VEGA_HEDGE",
                "action": "BUY 1 lot cheap OTM options (both sides) as crash insurance",
                "cost_estimate": "₹500-1500 total",
                "reason": f"Large short vega ({net_vega:.0f}) with low VIX ({vix}) — complacent market",
                "urgency": "MEDIUM",
            })
            if urgency != "HIGH":
                urgency = "MEDIUM"

        # ── Rule 3: Crisis regime ──
        if regime == "CRISIS":
            hedges.append({
                "type": "FLATTEN",
                "action": "Close ALL naked positions immediately",
                "reason": "Crisis regime detected — capital preservation priority",
                "urgency": "CRITICAL",
            })
            urgency = "CRITICAL"

        # ── Rule 4: VIX spike ──
        if vix > 22:
            hedges.append({
                "type": "REDUCE",
                "action": "Reduce position size to 50% of normal",
                "reason": f"VIX {vix} > 22 — elevated risk environment",
                "urgency": "HIGH",
            })
            if urgency not in ("CRITICAL", "HIGH"):
                urgency = "HIGH"

        # ── Rule 5: Portfolio too large relative to account ──
        total_exposure = abs(net_delta) * spot * 0.01  # Rough delta exposure
        if total_exposure > account_size * 0.3:
            hedges.append({
                "type": "SIZE_REDUCTION",
                "action": f"Reduce total delta exposure — currently {total_exposure/account_size*100:.0f}% of account",
                "reason": "Concentration risk — delta exposure too large",
                "urgency": "HIGH",
            })

        # ── Catastrophe insurance ──
        # Always recommend cheap far-OTM protection for naked sellers
        if not any(h["type"] == "FLATTEN" for h in hedges):
            monthly_insurance_cost = account_size * 0.002  # 0.2% of account
            hedges.append({
                "type": "INSURANCE",
                "action": f"Maintain far OTM protection (budget ₹{monthly_insurance_cost:,.0f}/month)",
                "reason": "Standard catastrophe insurance for naked sellers",
                "urgency": "LOW",
            })

        return {
            "hedges": hedges,
            "urgency": urgency,
            "total_recommendations": len(hedges),
        }

    def should_flatten(
        self,
        account_pnl_today: float,  # Today's unrealized P&L
        account_size: float,
        vix: float,
        vix_change: float,  # Change in VIX today (points)
        regime: str,
    ) -> dict:
        """
        Emergency flatten decision.
        
        Returns True if all positions should be closed immediately.
        """
        flatten = False
        reasons = []

        # Daily loss exceeds 3% of account
        if account_pnl_today < -account_size * 0.03:
            flatten = True
            reasons.append(f"Daily loss ₹{account_pnl_today:,.0f} exceeds 3% of account")

        # VIX spikes 3+ points in a day
        if vix_change > 3:
            flatten = True
            reasons.append(f"VIX spiked +{vix_change:.1f} points — panic event")

        # VIX above 28
        if vix > 28:
            flatten = True
            reasons.append(f"VIX {vix} > 28 — extreme fear")

        # Crisis regime
        if regime == "CRISIS":
            flatten = True
            reasons.append("Regime detector flagged CRISIS")

        return {
            "flatten": flatten,
            "reasons": reasons,
            "action": "CLOSE ALL NAKED POSITIONS NOW" if flatten else "Normal operations",
        }


# ═══════════════════════════════════════════════════════════════
#  TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n🛡️ Tail Risk Shield Test\n")

    np.random.seed(42)

    # Simulate NIFTY returns (with fat tails)
    normal_returns = np.random.normal(0.0005, 0.012, 250)
    # Add a few tail events
    tail_events = np.array([-0.05, -0.03, -0.04, 0.04, -0.06])
    returns = np.concatenate([normal_returns, tail_events])
    np.random.shuffle(returns)

    shield = TailRiskShield(confidence=0.95)

    # VaR
    var = shield.compute_var(returns)
    print(f"  VaR (95%, 1-day):")
    print(f"    Historical:     {var['var_historical']}%")
    print(f"    Parametric:     {var['var_parametric']}%")
    print(f"    Cornish-Fisher: {var['var_cornish_fisher']}%")
    print(f"    Conservative:   {var['var_conservative']}%")
    print(f"    Fat tails:      {var['fat_tails']}")

    # CVaR
    cvar = shield.compute_cvar(returns)
    print(f"\n  CVaR (Expected Shortfall):")
    print(f"    VaR:   {cvar['var']}%")
    print(f"    CVaR:  {cvar['cvar']}% (worse than VaR — this is your TRUE risk)")
    print(f"    Worst: {cvar['worst_observed']}%")

    # Hedge recommendations
    hedge = shield.hedge_recommendation(
        account_size=200000, spot=25200,
        net_delta=-450, net_vega=-4000,
        vix=14.5, regime="LOW_VOL_RANGE",
    )
    print(f"\n  Hedge Recommendations ({hedge['urgency']}):")
    for h in hedge["hedges"]:
        print(f"    [{h['urgency']}] {h['type']}: {h['action']}")

    # Flatten check
    flatten = shield.should_flatten(
        account_pnl_today=-7500, account_size=200000,
        vix=23, vix_change=4.5, regime="HIGH_VOL_RANGE",
    )
    print(f"\n  Flatten Signal: {'🚨 YES' if flatten['flatten'] else '✅ NO'}")
    for r in flatten["reasons"]:
        print(f"    → {r}")
