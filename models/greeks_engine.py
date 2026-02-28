"""
╔══════════════════════════════════════════════════════════════════════╗
║  MODULE 3: GREEKS ENGINE                                           ║
║  Full Option Sensitivities + Portfolio Risk Attribution             ║
║  Know exactly WHY you're making or losing money                    ║
╚══════════════════════════════════════════════════════════════════════╝

Delta:  How much you lose per ₹1 spot move
Gamma:  How fast delta changes (danger near expiry)
Theta:  Time decay — your profit engine in selling
Vega:   Volatility exposure — the hidden killer
Rho:    Interest rate sensitivity (minor)

THE KEY RATIO: Theta/Gamma > 0.5 → favorable for selling
"""

import numpy as np
from scipy.stats import norm


class GreeksCalculator:
    """Compute all Greeks for individual options and portfolios."""

    def __init__(self, risk_free_rate: float = 0.07):
        self.r = risk_free_rate

    @staticmethod
    def _d1(S, K, T, r, sigma):
        if T <= 0 or sigma <= 0:
            return 0.0
        return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

    @staticmethod
    def _d2(S, K, T, r, sigma):
        return GreeksCalculator._d1(S, K, T, r, sigma) - sigma * np.sqrt(T)

    def compute_greeks(
        self, S: float, K: float, T: float, sigma: float, 
        option_type: str = "CE", position: str = "SHORT",
        lot_size: int = 25, num_lots: int = 1
    ) -> dict:
        """
        Compute all Greeks for a single option position.
        
        S: spot price
        K: strike price
        T: time to expiry in years (e.g., 7/365)
        sigma: implied volatility as decimal (e.g., 0.15)
        option_type: "CE" or "PE"
        position: "LONG" or "SHORT"
        lot_size: contracts per lot (NIFTY=25, BANKNIFTY=15)
        num_lots: number of lots
        """
        if T <= 1e-10 or sigma <= 0:
            return self._expired_greeks(S, K, option_type, position, lot_size, num_lots)

        d1 = self._d1(S, K, T, self.r, sigma)
        d2 = self._d2(S, K, T, self.r, sigma)
        sqrt_T = np.sqrt(T)
        n_d1 = norm.pdf(d1)  # Standard normal PDF
        qty = lot_size * num_lots
        sign = -1 if position == "SHORT" else 1

        # ── Individual Greeks ──
        if option_type == "CE":
            delta = norm.cdf(d1)
            theta = (
                -(S * n_d1 * sigma) / (2 * sqrt_T)
                - self.r * K * np.exp(-self.r * T) * norm.cdf(d2)
            ) / 365  # Per calendar day
            rho = K * T * np.exp(-self.r * T) * norm.cdf(d2) / 100
        else:  # PE
            delta = norm.cdf(d1) - 1  # Negative for puts
            theta = (
                -(S * n_d1 * sigma) / (2 * sqrt_T)
                + self.r * K * np.exp(-self.r * T) * norm.cdf(-d2)
            ) / 365
            rho = -K * T * np.exp(-self.r * T) * norm.cdf(-d2) / 100

        gamma = n_d1 / (S * sigma * sqrt_T)
        vega = S * n_d1 * sqrt_T / 100  # Per 1% IV change

        # Apply position direction (short flips sign)
        pos_delta = delta * sign * qty
        pos_gamma = gamma * sign * qty
        pos_theta = theta * sign * qty  # Short = positive theta (collecting decay)
        pos_vega = vega * sign * qty    # Short = negative vega (hurt by vol rise)
        pos_rho = rho * sign * qty

        # ── Risk Metrics ──
        theta_gamma_ratio = abs(theta / gamma) if gamma != 0 else 0
        
        # Dollar gamma: how much P&L changes for 1% spot move
        dollar_gamma = 0.5 * gamma * (S * 0.01)**2 * sign * qty
        
        # Speed: rate of change of gamma
        speed = -gamma / S * (d1 / (sigma * sqrt_T) + 1) if sigma * sqrt_T > 0 else 0

        return {
            # Per-unit Greeks
            "delta": round(delta, 6),
            "gamma": round(gamma, 8),
            "theta": round(theta, 4),
            "vega": round(vega, 4),
            "rho": round(rho, 4),
            # Position-level Greeks (what you actually feel)
            "position_delta": round(pos_delta, 2),
            "position_gamma": round(pos_gamma, 4),
            "position_theta": round(pos_theta, 2),  # ₹ per day you collect/pay
            "position_vega": round(pos_vega, 2),     # ₹ per 1% IV change
            "position_rho": round(pos_rho, 2),
            # Risk ratios
            "theta_gamma_ratio": round(theta_gamma_ratio, 3),
            "dollar_gamma_1pct": round(dollar_gamma, 2),
            # Trade info
            "option_type": option_type,
            "position": position,
            "strike": K,
            "qty": qty,
            "days_to_expiry": round(T * 365, 1),
        }

    def _expired_greeks(self, S, K, option_type, position, lot_size, num_lots):
        """Greeks at expiry — only intrinsic value matters."""
        qty = lot_size * num_lots
        sign = -1 if position == "SHORT" else 1
        
        if option_type == "CE":
            delta = 1.0 if S > K else 0.0
        else:
            delta = -1.0 if S < K else 0.0

        return {
            "delta": delta, "gamma": 0, "theta": 0, "vega": 0, "rho": 0,
            "position_delta": round(delta * sign * qty, 2),
            "position_gamma": 0, "position_theta": 0,
            "position_vega": 0, "position_rho": 0,
            "theta_gamma_ratio": 0, "dollar_gamma_1pct": 0,
            "option_type": option_type, "position": position,
            "strike": K, "qty": qty, "days_to_expiry": 0,
        }


class PortfolioGreeks:
    """
    Aggregate Greeks across multiple positions.
    
    This is crucial when you have:
    - Short NIFTY 25500 CE + Short NIFTY 25000 PE (strangle)
    - Positions across NIFTY + BANKNIFTY
    """

    def __init__(self, risk_free_rate: float = 0.07):
        self.calc = GreeksCalculator(risk_free_rate)
        self.positions = []

    def add_position(
        self, S: float, K: float, T: float, sigma: float,
        option_type: str, position: str, lot_size: int, num_lots: int,
        index: str = "NIFTY"
    ):
        """Add a position to the portfolio."""
        greeks = self.calc.compute_greeks(S, K, T, sigma, option_type, position, lot_size, num_lots)
        greeks["index"] = index
        greeks["spot"] = S
        greeks["iv"] = round(sigma * 100, 2)
        self.positions.append(greeks)

    def clear(self):
        """Reset portfolio."""
        self.positions = []

    def portfolio_summary(self) -> dict:
        """
        Aggregate all Greeks at portfolio level.
        Returns total exposure and risk assessment.
        """
        if not self.positions:
            return {"error": "No positions in portfolio"}

        total = {
            "net_delta": 0, "net_gamma": 0, "net_theta": 0,
            "net_vega": 0, "net_rho": 0, "total_dollar_gamma": 0,
        }

        for pos in self.positions:
            total["net_delta"] += pos["position_delta"]
            total["net_gamma"] += pos["position_gamma"]
            total["net_theta"] += pos["position_theta"]
            total["net_vega"] += pos["position_vega"]
            total["net_rho"] += pos["position_rho"]
            total["total_dollar_gamma"] += pos["dollar_gamma_1pct"]

        # Round
        for key in total:
            total[key] = round(total[key], 2)

        # ── Risk Assessment ──
        risks = []
        
        # Delta risk
        if abs(total["net_delta"]) > 500:
            risks.append(f"HIGH DELTA: Net {total['net_delta']:.0f} — large directional exposure")
        
        # Gamma risk (esp near expiry)
        if abs(total["net_gamma"]) > 50:
            risks.append(f"HIGH GAMMA: {total['net_gamma']:.2f} — vulnerable to sharp moves")
        
        # Vega risk
        if total["net_vega"] < -5000:
            risks.append(f"HIGH VEGA SHORT: {total['net_vega']:.0f} — vol spike will hurt")
        
        # Theta/Gamma check
        avg_tg = np.mean([p["theta_gamma_ratio"] for p in self.positions]) if self.positions else 0
        if avg_tg < 0.3:
            risks.append(f"LOW THETA/GAMMA: {avg_tg:.2f} — risk outweighs decay income")

        # Favorable conditions
        favorable = []
        if total["net_theta"] > 0:
            favorable.append(f"Collecting ₹{total['net_theta']:.0f}/day in time decay")
        if abs(total["net_delta"]) < 200:
            favorable.append("Near delta-neutral — low directional risk")
        if avg_tg > 0.5:
            favorable.append(f"Theta/Gamma {avg_tg:.2f} — favorable risk/reward")

        return {
            "portfolio_greeks": total,
            "positions": self.positions,
            "num_positions": len(self.positions),
            "avg_theta_gamma_ratio": round(avg_tg, 3),
            "risks": risks,
            "favorable": favorable,
            "risk_level": "HIGH" if len(risks) >= 2 else "MODERATE" if risks else "LOW",
        }

    def scenario_analysis(self, spot_changes: list = None, vol_changes: list = None) -> list:
        """
        What-if analysis: how does portfolio P&L change under different scenarios?
        
        spot_changes: list of % changes e.g., [-3, -2, -1, 0, 1, 2, 3]
        vol_changes: list of IV changes in % points e.g., [-5, 0, 5, 10]
        """
        if not self.positions:
            return []

        if spot_changes is None:
            spot_changes = [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]
        if vol_changes is None:
            vol_changes = [-3, 0, 3, 5]

        summary = self.portfolio_summary()
        greeks = summary["portfolio_greeks"]

        scenarios = []
        for spot_chg in spot_changes:
            for vol_chg in vol_changes:
                # Approximate P&L using Greeks (Taylor expansion)
                spot_val = self.positions[0]["spot"] if self.positions else 25000
                spot_move = spot_val * (spot_chg / 100)

                pnl_delta = greeks["net_delta"] * spot_move
                pnl_gamma = 0.5 * greeks["net_gamma"] * (spot_move ** 2)
                pnl_vega = greeks["net_vega"] * vol_chg
                pnl_theta = greeks["net_theta"]  # 1 day

                total_pnl = pnl_delta + pnl_gamma + pnl_vega + pnl_theta

                scenarios.append({
                    "spot_change_pct": spot_chg,
                    "vol_change_pct": vol_chg,
                    "pnl_delta": round(pnl_delta, 0),
                    "pnl_gamma": round(pnl_gamma, 0),
                    "pnl_vega": round(pnl_vega, 0),
                    "pnl_theta": round(pnl_theta, 0),
                    "total_pnl": round(total_pnl, 0),
                })

        return scenarios


# ═══════════════════════════════════════════════════════════════
#  TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n📊 Greeks Engine Test\n")

    calc = GreeksCalculator(risk_free_rate=0.07)

    # Short NIFTY 25500 CE, 7 DTE, IV=15%
    ce_greeks = calc.compute_greeks(
        S=25200, K=25500, T=7/365, sigma=0.15,
        option_type="CE", position="SHORT",
        lot_size=25, num_lots=2
    )
    
    print("  SHORT 2 lots NIFTY 25500 CE (7 DTE, IV 15%):")
    print(f"    Delta:     {ce_greeks['position_delta']:+.1f}")
    print(f"    Gamma:     {ce_greeks['position_gamma']:+.4f}")
    print(f"    Theta:     ₹{ce_greeks['position_theta']:+.0f}/day")
    print(f"    Vega:      ₹{ce_greeks['position_vega']:+.0f} per 1% IV")
    print(f"    θ/γ ratio: {ce_greeks['theta_gamma_ratio']:.3f}")

    # Portfolio: short strangle
    print("\n  ── Portfolio: Short Strangle ──")
    port = PortfolioGreeks()
    port.add_position(25200, 25500, 7/365, 0.15, "CE", "SHORT", 25, 1, "NIFTY")
    port.add_position(25200, 24900, 7/365, 0.16, "PE", "SHORT", 25, 1, "NIFTY")

    summary = port.portfolio_summary()
    pg = summary["portfolio_greeks"]
    print(f"    Net Delta:  {pg['net_delta']:+.1f}")
    print(f"    Net Theta:  ₹{pg['net_theta']:+.0f}/day")
    print(f"    Net Vega:   ₹{pg['net_vega']:+.0f}")
    print(f"    Risk Level: {summary['risk_level']}")
    for r in summary["risks"]:
        print(f"    ⚠️  {r}")
    for f in summary["favorable"]:
        print(f"    ✅ {f}")
