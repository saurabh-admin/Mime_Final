"""
Options Trader — Executes naked option selling with full risk guardrails.
Integrates with Aether signal engine.
"""

from datetime import datetime
from risk_manager import RiskManager
from config import INITIAL_CAPITAL, LOT_SIZES, MARGIN_PER_LOT


class OptionsTrader:
    """Options order manager for naked selling strategies."""

    def __init__(self, capital: float = INITIAL_CAPITAL, max_risk_pct: float = 0.02):
        self.risk = RiskManager(capital, max_risk_pct)
        self.open_trades = []
        self.closed_trades = []

    def create_order(self, aether_signal: dict) -> dict:
        """
        Create an options order from an Aether signal.

        Args:
            aether_signal: Full signal dict from AetherOptionsTrader.generate_signal()
        """
        sig_type = aether_signal.get("signal", "HOLD")
        if sig_type == "HOLD":
            return {"status": "SKIP", "reason": aether_signal.get("reason", "No signal")}

        # Extract trade details
        trade = aether_signal.get("trade", {})
        index = aether_signal.get("index", "NIFTY")
        premium = trade.get("premium", 0)
        strike = trade.get("strike", 0)
        option_type = trade.get("option_type", "CE")

        if premium <= 0 or strike <= 0:
            return {"status": "SKIP", "reason": "Invalid premium or strike"}

        # Risk filters
        vix = aether_signal.get("vix", 15)
        vix_check = self.risk.vix_filter(vix)
        if not vix_check["pass"]:
            return {"status": "BLOCKED", **vix_check}

        prem_check = self.risk.premium_filter(premium)
        if not prem_check["pass"]:
            return {"status": "BLOCKED", **prem_check}

        # Position sizing
        sizing = self.risk.options_position_size(premium, index, sl_multiplier=2.0)
        sl = self.risk.compute_stop_loss(premium, method="premium", multiplier=2.0)

        order = {
            "status": "READY",
            "index": index,
            "signal": sig_type,
            "strike": strike,
            "option_type": option_type,
            "premium": premium,
            "lots": sizing["lots"],
            "qty": sizing["qty"],
            "margin_est": sizing["margin_est"],
            "stop_loss": sl,
            "macro_score": aether_signal.get("macro_score", 50),
            "bias": aether_signal.get("bias", "NEUTRAL"),
            "spot": aether_signal.get("spot", 0),
            "vix": vix,
            "timestamp": datetime.now().isoformat(),
        }

        self.open_trades.append(order)
        return order

    def close_trade(self, trade_idx: int, exit_premium: float) -> dict:
        """Close a trade and compute P&L."""
        if trade_idx >= len(self.open_trades):
            return {"status": "ERROR", "reason": "Trade not found"}

        trade = self.open_trades.pop(trade_idx)
        entry_prem = trade["premium"]
        lots = trade["lots"]
        lot_size = LOT_SIZES.get(trade["index"], 25)

        pnl = (entry_prem - exit_premium) * lots * lot_size  # Selling: profit if premium drops
        trade["exit_premium"] = exit_premium
        trade["pnl"] = round(pnl, 2)
        trade["outcome"] = "WIN" if pnl > 0 else "LOSS"
        trade["status"] = "CLOSED"

        self.closed_trades.append(trade)
        self.risk.close_trade(trade["index"], pnl)
        return trade

    def summary(self) -> dict:
        closed_pnls = [t["pnl"] for t in self.closed_trades]
        wins = [p for p in closed_pnls if p > 0]
        losses = [p for p in closed_pnls if p < 0]
        return {
            "open": len(self.open_trades),
            "closed": len(self.closed_trades),
            "total_pnl": round(sum(closed_pnls), 2) if closed_pnls else 0,
            "win_rate": round(len(wins) / len(closed_pnls) * 100, 1) if closed_pnls else 0,
            **self.risk.portfolio_summary(),
        }
