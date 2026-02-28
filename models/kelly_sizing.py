"""
╔══════════════════════════════════════════════════════════════════════╗
║  MODULE 4: KELLY CRITERION                                         ║
║  Mathematically Optimal Position Sizing                             ║
║  Foundation: Kelly (1956), Thorp (1962)                             ║
╚══════════════════════════════════════════════════════════════════════╝

The Kelly Criterion is the ONLY sizing method mathematically proven
to maximize long-term wealth growth rate.

Full Kelly is too aggressive for real trading.
We use Fractional Kelly (f*/2 to f*/3) for safety.
"""

import numpy as np
from typing import Optional


class KellyCriterion:
    """
    Kelly-optimal position sizing for option selling.
    
    Adapts bet size based on:
    - Historical win rate
    - Average win/loss ratio
    - Current signal confidence
    - Regime risk multiplier
    """

    def __init__(
        self,
        fraction: float = 0.5,    # Half-Kelly (conservative)
        min_trades: int = 15,      # Minimum history before using Kelly
        max_fraction: float = 0.15, # Never risk more than 15% of account
        min_fraction: float = 0.005, # Always risk at least 0.5%
    ):
        self.fraction = fraction
        self.min_trades = min_trades
        self.max_fraction = max_fraction
        self.min_fraction = min_fraction

    def compute_kelly(
        self,
        win_rate: float,       # e.g., 0.65 for 65%
        avg_win: float,        # Average winning trade P&L (positive)
        avg_loss: float,       # Average losing trade P&L (positive, absolute value)
    ) -> dict:
        """
        Compute Kelly fraction.
        
        f* = (p × b - q) / b
        
        where:
          p = win probability
          q = 1 - p (loss probability)
          b = win/loss ratio (avg_win / avg_loss)
        """
        if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
            return {
                "kelly_full": 0,
                "kelly_fraction": 0,
                "edge": 0,
                "signal": "NO_TRADE",
                "reason": "Invalid parameters",
            }

        p = win_rate
        q = 1 - p
        b = avg_win / avg_loss  # Win/loss ratio

        # Full Kelly
        f_star = (p * b - q) / b

        # Edge = expected value per ₹1 risked
        edge = p * b - q  # = f* × b

        # Fractional Kelly
        f_adjusted = f_star * self.fraction

        # Clamp to bounds
        f_final = np.clip(f_adjusted, self.min_fraction, self.max_fraction)

        if f_star <= 0:
            signal = "NO_TRADE"
            reason = "Negative edge — don't risk capital"
            f_final = 0
        elif f_star < 0.02:
            signal = "MINIMAL"
            reason = "Very thin edge — minimum size only"
        elif f_final < 0.05:
            signal = "SMALL"
            reason = "Moderate edge — conservative sizing"
        elif f_final < 0.10:
            signal = "STANDARD"
            reason = "Good edge — normal sizing"
        else:
            signal = "AGGRESSIVE"
            reason = "Strong edge — max sizing"

        return {
            "kelly_full": round(f_star, 4),
            "kelly_fraction": round(f_adjusted, 4),
            "kelly_applied": round(f_final, 4),
            "fraction_used": self.fraction,
            "win_rate": round(p, 3),
            "win_loss_ratio": round(b, 3),
            "edge": round(edge, 4),
            "signal": signal,
            "reason": reason,
        }

    def optimal_lots(
        self,
        account_size: float,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        premium: float,
        lot_size: int = 25,
        margin_per_lot: float = 100000,
        confidence: float = 1.0,       # Signal confidence 0-1
        regime_multiplier: float = 1.0, # From regime detector
    ) -> dict:
        """
        Compute optimal number of lots to trade.
        
        Combines Kelly with:
        - Margin constraints
        - Signal confidence scaling
        - Regime risk adjustment
        """
        kelly = self.compute_kelly(win_rate, avg_win, avg_loss)

        if kelly["kelly_applied"] <= 0:
            return {
                "lots": 0, "qty": 0, "risk_amount": 0,
                "kelly": kelly,
                "reason": kelly["reason"],
            }

        # Base risk from Kelly
        base_risk = account_size * kelly["kelly_applied"]

        # Scale by confidence and regime
        adjusted_risk = base_risk * confidence * regime_multiplier

        # Risk per lot = potential loss = premium × lot_size × SL multiplier
        # Assume 2x SL (lose 1x premium)
        risk_per_lot = premium * lot_size

        if risk_per_lot <= 0:
            return {
                "lots": 0, "qty": 0, "risk_amount": 0,
                "kelly": kelly,
                "reason": "Invalid premium",
            }

        # Kelly-optimal lots
        kelly_lots = max(1, int(adjusted_risk / risk_per_lot))

        # Margin constraint
        usable_margin = account_size * 0.6  # Use max 60% for margin
        margin_lots = max(1, int(usable_margin / margin_per_lot))

        # Final: minimum of Kelly and margin constraint
        final_lots = min(kelly_lots, margin_lots)

        return {
            "lots": final_lots,
            "qty": final_lots * lot_size,
            "risk_amount": round(final_lots * risk_per_lot, 0),
            "risk_pct": round((final_lots * risk_per_lot / account_size) * 100, 2),
            "margin_required": round(final_lots * margin_per_lot, 0),
            "margin_pct": round((final_lots * margin_per_lot / account_size) * 100, 1),
            "kelly": kelly,
            "adjustments": {
                "confidence": confidence,
                "regime_multiplier": regime_multiplier,
                "kelly_lots": kelly_lots,
                "margin_lots": margin_lots,
                "binding_constraint": "KELLY" if kelly_lots < margin_lots else "MARGIN",
            },
        }

    def from_trade_history(
        self,
        pnl_series: np.ndarray,
        account_size: float,
        premium: float,
        lot_size: int = 25,
        margin_per_lot: float = 100000,
        confidence: float = 1.0,
        regime_multiplier: float = 1.0,
    ) -> dict:
        """
        Compute optimal sizing directly from P&L history.
        
        pnl_series: array of trade P&Ls (positive = win, negative = loss)
        """
        if len(pnl_series) < self.min_trades:
            # Not enough history — use conservative fixed sizing
            conservative_lots = max(1, int(account_size * 0.01 / (premium * lot_size)))
            return {
                "lots": min(conservative_lots, 2),
                "qty": min(conservative_lots, 2) * lot_size,
                "risk_amount": round(min(conservative_lots, 2) * premium * lot_size, 0),
                "risk_pct": round((min(conservative_lots, 2) * premium * lot_size / account_size) * 100, 2),
                "kelly": {"signal": "INSUFFICIENT_DATA", "reason": f"Need {self.min_trades} trades, have {len(pnl_series)}"},
                "using_fixed_sizing": True,
            }

        wins = pnl_series[pnl_series > 0]
        losses = pnl_series[pnl_series < 0]

        win_rate = len(wins) / len(pnl_series)
        avg_win = np.mean(wins) if len(wins) > 0 else 0
        avg_loss = abs(np.mean(losses)) if len(losses) > 0 else 1

        return self.optimal_lots(
            account_size, win_rate, avg_win, avg_loss,
            premium, lot_size, margin_per_lot,
            confidence, regime_multiplier,
        )

    @staticmethod
    def growth_simulation(
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        fraction: float,
        initial_capital: float = 100000,
        n_trades: int = 200,
        n_simulations: int = 1000,
    ) -> dict:
        """
        Monte Carlo simulation of capital growth under given sizing.
        Shows why Kelly is optimal and what over/under-betting costs.
        """
        final_capitals = []
        ruin_count = 0  # Capital drops below 20%

        for _ in range(n_simulations):
            capital = initial_capital
            for _ in range(n_trades):
                bet = capital * fraction
                if np.random.random() < win_rate:
                    capital += bet * (avg_win / avg_loss)
                else:
                    capital -= bet
                
                if capital < initial_capital * 0.2:
                    ruin_count += 1
                    break

            final_capitals.append(capital)

        finals = np.array(final_capitals)
        
        return {
            "fraction": fraction,
            "median_growth": round((np.median(finals) / initial_capital - 1) * 100, 1),
            "mean_growth": round((np.mean(finals) / initial_capital - 1) * 100, 1),
            "worst_case": round((np.percentile(finals, 5) / initial_capital - 1) * 100, 1),
            "best_case": round((np.percentile(finals, 95) / initial_capital - 1) * 100, 1),
            "ruin_probability": round(ruin_count / n_simulations * 100, 2),
            "n_trades": n_trades,
            "n_simulations": n_simulations,
        }


# ═══════════════════════════════════════════════════════════════
#  TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n🎯 Kelly Criterion Test\n")

    kelly = KellyCriterion(fraction=0.5)

    # Example: 65% win rate, avg win ₹3000, avg loss ₹2500
    result = kelly.compute_kelly(win_rate=0.65, avg_win=3000, avg_loss=2500)
    print(f"  Win rate: 65%, W/L ratio: 1.2")
    print(f"  Full Kelly:     {result['kelly_full']:.1%}")
    print(f"  Half Kelly:     {result['kelly_fraction']:.1%}")
    print(f"  Applied:        {result['kelly_applied']:.1%}")
    print(f"  Edge:           {result['edge']:.4f}")
    print(f"  Signal:         {result['signal']}")

    # Optimal lots
    lots = kelly.optimal_lots(
        account_size=200000,
        win_rate=0.65,
        avg_win=3000,
        avg_loss=2500,
        premium=85,
        lot_size=25,
        confidence=0.8,
        regime_multiplier=1.0,
    )
    print(f"\n  Optimal Lots:   {lots['lots']}")
    print(f"  Quantity:       {lots['qty']}")
    print(f"  Risk Amount:    ₹{lots['risk_amount']:,.0f}")
    print(f"  Risk %:         {lots['risk_pct']}%")
    print(f"  Constraint:     {lots['adjustments']['binding_constraint']}")

    # Monte Carlo: compare half-Kelly vs over-betting
    print(f"\n  ── Monte Carlo: 200 trades, 65% WR, 1.2 W/L ──")
    for f in [0.02, 0.05, 0.10, 0.15, 0.25]:
        sim = KellyCriterion.growth_simulation(0.65, 3000, 2500, f, n_trades=200)
        print(f"    Bet {f:4.0%}: median {sim['median_growth']:+7.1f}%  "
              f"worst {sim['worst_case']:+7.1f}%  "
              f"ruin {sim['ruin_probability']:5.1f}%")
