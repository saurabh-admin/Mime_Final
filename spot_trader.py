"""
Spot Trader — Executes equity trades with risk management.
"""

from datetime import datetime
from risk_manager import RiskManager
from config import INITIAL_CAPITAL, MAX_RISK_PER_TRADE


class SpotTrader:
    """Spot equity order manager with position tracking."""

    def __init__(self, capital: float = INITIAL_CAPITAL):
        self.risk = RiskManager(capital, MAX_RISK_PER_TRADE)
        self.pending_orders = []
        self.executed_orders = []

    def create_order(self, signal: dict, prices: dict = None) -> dict:
        """
        Create an order from a signal.

        Args:
            signal: {symbol, action, confidence, score, close, ...}
            prices: optional {symbol: current_price} for live pricing

        Returns:
            Order dict ready for execution.
        """
        symbol = signal.get("symbol", "")
        action = signal.get("action", "HOLD")
        price = signal.get("close", 0)

        if action == "HOLD" or price <= 0:
            return {"status": "SKIP", "reason": "No actionable signal", "symbol": symbol}

        # Check risk limits
        daily_check = self.risk.check_daily_risk()
        if not daily_check["can_trade"]:
            return {"status": "BLOCKED", "reason": "Daily risk limit breached", "symbol": symbol}

        if len(self.risk.open_positions) >= 5:
            return {"status": "BLOCKED", "reason": "Max positions reached", "symbol": symbol}

        # Volatility-based sizing
        daily_vol = signal.get("quant_features", {}).get("garch_vol", 0.2) / (252 ** 0.5)
        sizing = self.risk.volatility_adjusted_size(price, max(daily_vol, 0.005))

        # Stop loss
        atr_est = price * daily_vol * 2
        sl = self.risk.compute_stop_loss(price, daily_vol=daily_vol, atr=atr_est, method="atr")
        tp = self.risk.compute_take_profit(price, sl["sl_distance"], rr_ratio=2.0)

        order = {
            "status": "READY",
            "symbol": symbol,
            "action": action,
            "price": round(price, 2),
            "shares": sizing["shares"],
            "notional": sizing.get("notional", 0),
            "stop_loss": sl["stop_loss_long"] if action == "BUY" else sl["stop_loss_short"],
            "take_profit": tp["tp_long"] if action == "BUY" else tp["tp_short"],
            "sl_pct": sl["sl_pct"],
            "risk_amount": sizing.get("risk_amount", 0),
            "confidence": signal.get("confidence", 0),
            "score": signal.get("score", 50),
            "timestamp": datetime.now().isoformat(),
        }

        self.pending_orders.append(order)
        return order

    def execute_order(self, order: dict) -> dict:
        """Simulate order execution (for paper trading / backtest)."""
        if order.get("status") != "READY":
            return order

        self.risk.register_trade(
            order["symbol"], order["action"], order["shares"], order["price"]
        )
        order["status"] = "EXECUTED"
        order["executed_at"] = datetime.now().isoformat()
        self.executed_orders.append(order)
        return order

    def close_position(self, symbol: str, exit_price: float, pnl: float):
        """Close a position and update risk tracking."""
        self.risk.close_trade(symbol, pnl)

    def summary(self) -> dict:
        return self.risk.portfolio_summary()
