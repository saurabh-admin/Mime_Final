"""
Futures Trader — Executes futures trades with margin tracking.
"""

from datetime import datetime
from risk_manager import RiskManager
from config import INITIAL_CAPITAL, LOT_SIZES


class FuturesTrader:
    """Futures order manager with leverage-aware risk."""

    def __init__(self, capital: float = INITIAL_CAPITAL, max_risk_pct: float = 0.02):
        self.risk = RiskManager(capital, max_risk_pct)
        self.open_trades = []
        self.closed_trades = []

    def create_order(self, signal: dict, index: str = "NIFTY") -> dict:
        """Create a futures order from a signal."""
        action = signal.get("action", "HOLD")
        if action == "HOLD":
            return {"status": "SKIP", "reason": "No signal"}

        price = signal.get("close", 0)
        lot_size = LOT_SIZES.get(index, 25)

        # Risk-based lot sizing
        daily_vol = signal.get("quant_features", {}).get("garch_vol", 0.2) / (252 ** 0.5)
        sl_distance = price * daily_vol * 2
        risk_budget = self.risk.current_capital * self.risk.max_risk_pct
        lots = max(1, int(risk_budget / (sl_distance * lot_size)))

        order = {
            "status": "READY",
            "index": index,
            "action": action,
            "price": round(price, 2),
            "lots": lots,
            "qty": lots * lot_size,
            "sl_distance": round(sl_distance, 2),
            "stop_loss": round(price - sl_distance if action == "BUY" else price + sl_distance, 2),
            "take_profit": round(price + sl_distance * 2 if action == "BUY" else price - sl_distance * 2, 2),
            "margin_est": round(price * lot_size * lots * 0.15, 2),  # ~15% margin
            "score": signal.get("score", 50),
            "timestamp": datetime.now().isoformat(),
        }

        self.open_trades.append(order)
        return order

    def close_trade(self, trade_idx: int, exit_price: float) -> dict:
        if trade_idx >= len(self.open_trades):
            return {"status": "ERROR"}

        trade = self.open_trades.pop(trade_idx)
        lot_size = LOT_SIZES.get(trade["index"], 25)

        if trade["action"] == "BUY":
            pnl = (exit_price - trade["price"]) * trade["lots"] * lot_size
        else:
            pnl = (trade["price"] - exit_price) * trade["lots"] * lot_size

        trade["exit_price"] = exit_price
        trade["pnl"] = round(pnl, 2)
        trade["status"] = "CLOSED"
        self.closed_trades.append(trade)
        self.risk.close_trade(trade["index"], pnl)
        return trade
