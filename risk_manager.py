"""
╔══════════════════════════════════════════════════════════════╗
║  Risk Manager — Position sizing, drawdown, portfolio risk   ║
║  Kelly criterion, vol-based sizing, correlation adjustment  ║
╚══════════════════════════════════════════════════════════════╝
"""

import numpy as np
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Optional
from config import (
    INITIAL_CAPITAL, MAX_RISK_PER_TRADE, MAX_DAILY_RISK,
    MAX_OPEN_POSITIONS, LOT_SIZES, MARGIN_PER_LOT, TRADING_DAYS,
    MAX_DRAWDOWN_HALT, DD_RECOVERY_RESUME, DD_RECOVERY_RAMPUP,
    MAX_POSITIONS_PER_SECTOR, MAX_CORRELATED_EXPOSURE,
    RAMPUP_INITIAL_MAX_POS, RAMPUP_THRESHOLD_TRADES,
    RAMPUP_FULL_MAX_POS, RAMPUP_MIN_WIN_RATE,
)


class RiskManager:
    """
    Unified risk management for all trading modules.

    Tracks: capital, drawdown, open positions, daily P&L.
    Computes: position sizes, stop losses, risk budgets.
    """

    def __init__(self, capital: float = INITIAL_CAPITAL, max_risk_pct: float = MAX_RISK_PER_TRADE):
        self.initial_capital = capital
        self.current_capital = capital
        self.peak_capital = capital
        self.max_risk_pct = max_risk_pct
        self.max_risk_amount = capital * max_risk_pct

        # Tracking
        self.open_positions = []
        self.daily_pnl = 0.0
        self.daily_pnl_history = []
        self.trade_log = []

    # ── Position Sizing ──────────────────────────────────────

    def kelly_size(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """
        Kelly criterion: f* = (p·b - q) / b
        where p = win_rate, q = 1-p, b = avg_win/avg_loss.

        Returns fraction of capital to risk (capped at half-Kelly for safety).
        """
        if avg_loss == 0 or win_rate <= 0:
            return 0.0
        b = abs(avg_win / avg_loss)
        q = 1 - win_rate
        kelly = (win_rate * b - q) / b
        half_kelly = max(0, kelly / 2)  # Half-Kelly for safety
        return min(half_kelly, self.max_risk_pct)

    def volatility_adjusted_size(
        self,
        price: float,
        daily_vol: float,
        target_risk_pct: float = None,
    ) -> dict:
        """
        Position size based on volatility targeting.
        Size = (risk_budget) / (price × daily_vol × sqrt(holding_days))
        """
        if target_risk_pct is None:
            target_risk_pct = self.max_risk_pct

        risk_budget = self.current_capital * target_risk_pct
        if daily_vol <= 0 or price <= 0:
            return {"shares": 0, "risk_amount": 0, "daily_vol": 0}

        dollar_vol = price * daily_vol
        shares = int(risk_budget / dollar_vol)

        return {
            "shares": max(0, shares),
            "notional": round(shares * price, 2),
            "risk_amount": round(shares * dollar_vol, 2),
            "daily_vol_pct": round(daily_vol * 100, 2),
        }

    def options_position_size(
        self,
        premium: float,
        index: str = "NIFTY",
        sl_multiplier: float = 2.0,
    ) -> dict:
        """
        Position sizing for naked option selling.
        Risk per lot = premium × lot_size × sl_multiplier.
        """
        lot_size = LOT_SIZES.get(index, 25)
        margin = MARGIN_PER_LOT.get(index, 100_000)

        if premium <= 0:
            return {"lots": 0, "qty": 0, "margin_est": 0, "risk": 0}

        # Risk-based sizing
        risk_per_lot = premium * lot_size * sl_multiplier
        max_lots_by_risk = max(1, int(self.max_risk_amount / risk_per_lot))

        # Margin-based sizing (use max 50% of capital for margin)
        max_lots_by_margin = max(1, int(self.current_capital * 0.5 / margin))

        # Concentration limit
        max_lots_by_positions = max(1, MAX_OPEN_POSITIONS - len(self.open_positions))

        final_lots = min(max_lots_by_risk, max_lots_by_margin, max_lots_by_positions)

        return {
            "lots": final_lots,
            "qty": final_lots * lot_size,
            "lot_size": lot_size,
            "margin_est": final_lots * margin,
            "risk_per_lot": round(risk_per_lot, 2),
            "max_risk": round(self.max_risk_amount, 2),
            "sizing_method": "risk_and_margin_constrained",
        }

    # ── Stop Loss / Take Profit ──────────────────────────────

    def compute_stop_loss(
        self,
        entry_price: float,
        daily_vol: float = None,
        atr: float = None,
        multiplier: float = 2.0,
        method: str = "atr",
    ) -> dict:
        """
        Compute stop loss using ATR or volatility.

        Methods:
          - 'atr': SL at entry ± multiplier × ATR
          - 'vol': SL at entry ± multiplier × daily_vol × price
          - 'premium': For options, SL at multiplier × premium
        """
        if method == "premium":
            sl_price = round(entry_price * multiplier, 2)
            return {
                "entry": entry_price,
                "stop_loss": sl_price,
                "multiplier": multiplier,
                "method": "premium_multiple",
                "rule": f"Exit if premium reaches ₹{sl_price} ({multiplier}x entry)",
            }

        if method == "atr" and atr and atr > 0:
            sl_distance = multiplier * atr
        elif daily_vol and daily_vol > 0:
            sl_distance = multiplier * daily_vol * entry_price
        else:
            sl_distance = entry_price * 0.02  # Fallback 2%

        return {
            "entry": entry_price,
            "stop_loss_long": round(entry_price - sl_distance, 2),
            "stop_loss_short": round(entry_price + sl_distance, 2),
            "sl_distance": round(sl_distance, 2),
            "sl_pct": round(sl_distance / entry_price * 100, 2),
            "method": method,
        }

    def compute_take_profit(self, entry: float, sl_distance: float, rr_ratio: float = 2.0) -> dict:
        """Take profit at reward:risk ratio."""
        tp_distance = sl_distance * rr_ratio
        return {
            "tp_long": round(entry + tp_distance, 2),
            "tp_short": round(entry - tp_distance, 2),
            "reward_risk": rr_ratio,
        }

    # ── Risk Filters ─────────────────────────────────────────

    def check_daily_risk(self) -> dict:
        """Check if daily risk limit has been breached."""
        daily_loss_pct = abs(self.daily_pnl) / self.current_capital if self.daily_pnl < 0 else 0
        breached = daily_loss_pct >= MAX_DAILY_RISK
        return {
            "daily_pnl": round(self.daily_pnl, 2),
            "daily_loss_pct": round(daily_loss_pct * 100, 2),
            "limit_pct": MAX_DAILY_RISK * 100,
            "breached": breached,
            "can_trade": not breached,
        }

    def check_drawdown(self) -> dict:
        """Current drawdown from peak capital."""
        dd = (self.peak_capital - self.current_capital) / self.peak_capital
        return {
            "current_capital": round(self.current_capital, 2),
            "peak_capital": round(self.peak_capital, 2),
            "drawdown_pct": round(dd * 100, 2),
            "drawdown_amount": round(self.peak_capital - self.current_capital, 2),
        }

    def vix_filter(self, vix: float, max_vix: float = 22.0) -> dict:
        """Block naked selling when VIX is extreme."""
        return {
            "pass": vix <= max_vix,
            "vix": vix,
            "max_vix": max_vix,
            "reason": f"VIX {vix} {'within' if vix <= max_vix else 'exceeds'} safe range ({max_vix})",
        }

    def expiry_filter(self, expiry_str: str, min_dte: int = 2, max_dte: int = 15) -> dict:
        """Filter by days to expiry."""
        try:
            for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%B-%Y"):
                try:
                    exp_date = datetime.strptime(expiry_str, fmt)
                    break
                except ValueError:
                    continue
            else:
                return {"pass": False, "dte": -1, "reason": "Cannot parse expiry date"}

            dte = (exp_date - datetime.now()).days
            ok = min_dte <= dte <= max_dte
            return {
                "pass": ok,
                "dte": dte,
                "reason": f"DTE {dte} {'within' if ok else 'outside'} [{min_dte}-{max_dte}]",
            }
        except Exception as e:
            return {"pass": False, "dte": -1, "reason": str(e)}

    def premium_filter(self, premium: float, min_premium: float = 30.0) -> dict:
        """Minimum premium filter for option selling."""
        return {
            "pass": premium >= min_premium,
            "premium": premium,
            "min_premium": min_premium,
            "reason": f"Premium ₹{premium} {'acceptable' if premium >= min_premium else f'< min ₹{min_premium}'}",
        }

    # ── Portfolio Tracking ───────────────────────────────────

    def register_trade(self, symbol: str, action: str, size: float, price: float):
        """Register a new open position."""
        self.open_positions.append({
            "symbol": symbol,
            "action": action,
            "size": size,
            "entry_price": price,
            "timestamp": datetime.now().isoformat(),
        })

    def close_trade(self, symbol: str, pnl: float):
        """Close a position and update capital."""
        self.open_positions = [p for p in self.open_positions if p["symbol"] != symbol]
        self.current_capital += pnl
        self.daily_pnl += pnl
        self.peak_capital = max(self.peak_capital, self.current_capital)
        self.trade_log.append({
            "symbol": symbol,
            "pnl": pnl,
            "capital_after": self.current_capital,
            "timestamp": datetime.now().isoformat(),
        })

    def reset_daily(self):
        """Reset daily counters (call at start of each trading day)."""
        self.daily_pnl_history.append(self.daily_pnl)
        self.daily_pnl = 0.0

    def portfolio_summary(self) -> dict:
        """Current portfolio state."""
        return {
            "capital": round(self.current_capital, 2),
            "initial": round(self.initial_capital, 2),
            "total_return_pct": round((self.current_capital / self.initial_capital - 1) * 100, 2),
            "open_positions": len(self.open_positions),
            "max_positions": MAX_OPEN_POSITIONS,
            **self.check_drawdown(),
            **self.check_daily_risk(),
        }


# ══════════════════════════════════════════════════════════════
#  FIX 1: Drawdown Recovery Manager
# ══════════════════════════════════════════════════════════════

class DrawdownRecovery:
    """
    Manages drawdown-based trading halts WITH recovery.

    Old behavior: DD > 20% → halt forever (no recovery path).
    New behavior:
      - DD > 20% → halt new trades
      - DD recovers below 12% → resume with reduced sizing (50%)
      - DD recovers below 8% → resume at full sizing
      - Tracks halt/resume history for analysis
    """

    def __init__(
        self,
        halt_threshold: float = MAX_DRAWDOWN_HALT,
        resume_threshold: float = DD_RECOVERY_RESUME,
        full_resume_threshold: float = 0.08,
        recovery_sizing_mult: float = 0.50,
    ):
        self.halt_threshold = halt_threshold
        self.resume_threshold = resume_threshold
        self.full_resume_threshold = full_resume_threshold
        self.recovery_sizing_mult = recovery_sizing_mult

        self.is_halted = False
        self.is_recovering = False
        self.halt_count = 0
        self.resume_count = 0
        self.last_halt_date: Optional[str] = None
        self.last_resume_date: Optional[str] = None
        self._history: List[dict] = []

    def update(self, current_capital: float, peak_capital: float, date: str = "") -> dict:
        """
        Call each day with current capital and peak.
        Returns dict with trading permission and sizing multiplier.
        """
        if peak_capital <= 0:
            return {"can_trade": False, "sizing_mult": 0, "state": "ERROR"}

        dd = (peak_capital - current_capital) / peak_capital

        if not self.is_halted and dd >= self.halt_threshold:
            # Trigger halt
            self.is_halted = True
            self.is_recovering = False
            self.halt_count += 1
            self.last_halt_date = date
            self._history.append({"event": "HALT", "dd": round(dd * 100, 2), "date": date})
            return {"can_trade": False, "sizing_mult": 0, "state": "HALTED",
                    "dd_pct": round(dd * 100, 2)}

        if self.is_halted:
            if dd <= self.full_resume_threshold:
                # Full recovery
                self.is_halted = False
                self.is_recovering = False
                self.resume_count += 1
                self.last_resume_date = date
                self._history.append({"event": "FULL_RESUME", "dd": round(dd * 100, 2), "date": date})
                return {"can_trade": True, "sizing_mult": 1.0, "state": "FULL_RESUME",
                        "dd_pct": round(dd * 100, 2)}

            elif dd <= self.resume_threshold:
                # Partial recovery — trade with reduced size
                self.is_halted = False
                self.is_recovering = True
                self.resume_count += 1
                self.last_resume_date = date
                self._history.append({"event": "PARTIAL_RESUME", "dd": round(dd * 100, 2), "date": date})
                return {"can_trade": True, "sizing_mult": self.recovery_sizing_mult,
                        "state": "RECOVERING", "dd_pct": round(dd * 100, 2)}

            else:
                # Still halted
                return {"can_trade": False, "sizing_mult": 0, "state": "HALTED",
                        "dd_pct": round(dd * 100, 2)}

        if self.is_recovering:
            if dd <= self.full_resume_threshold:
                self.is_recovering = False
                return {"can_trade": True, "sizing_mult": 1.0, "state": "FULL_RESUME",
                        "dd_pct": round(dd * 100, 2)}
            elif dd >= self.halt_threshold:
                # Re-halt during recovery
                self.is_halted = True
                self.is_recovering = False
                self.halt_count += 1
                self.last_halt_date = date
                self._history.append({"event": "RE_HALT", "dd": round(dd * 100, 2), "date": date})
                return {"can_trade": False, "sizing_mult": 0, "state": "RE_HALTED",
                        "dd_pct": round(dd * 100, 2)}
            else:
                return {"can_trade": True, "sizing_mult": self.recovery_sizing_mult,
                        "state": "RECOVERING", "dd_pct": round(dd * 100, 2)}

        # Normal operation
        return {"can_trade": True, "sizing_mult": 1.0, "state": "NORMAL",
                "dd_pct": round(dd * 100, 2)}

    def summary(self) -> dict:
        return {
            "is_halted": self.is_halted,
            "is_recovering": self.is_recovering,
            "halt_count": self.halt_count,
            "resume_count": self.resume_count,
            "last_halt": self.last_halt_date,
            "last_resume": self.last_resume_date,
            "history": self._history[-10:],
        }


# ══════════════════════════════════════════════════════════════
#  FIX 2: Sector Concentration Limiter
# ══════════════════════════════════════════════════════════════

# Correlated sector groups — these count together for concentration
CORRELATED_GROUPS = {
    "FINANCIAL": ["BANKING", "NBFC", "INSURANCE"],
    "COMMODITY": ["METALS", "ENERGY"],
    "DEFENSIVE": ["FMCG", "PHARMA"],
}


class SectorLimiter:
    """
    Prevents over-concentration in any single sector or correlated group.

    Rules:
      - Max 3 positions in any one sector
      - Max 40% of open positions in correlated sectors (e.g., BANKING+NBFC+INSURANCE)
      - Returns rejection reason if limits breached
    """

    def __init__(
        self,
        max_per_sector: int = MAX_POSITIONS_PER_SECTOR,
        max_correlated_pct: float = MAX_CORRELATED_EXPOSURE,
    ):
        self.max_per_sector = max_per_sector
        self.max_correlated_pct = max_correlated_pct

    def can_add_position(self, sector: str, current_positions: Dict[str, str],
                         max_total: int = MAX_OPEN_POSITIONS) -> dict:
        """
        Check if a new position in `sector` would violate concentration limits.

        Args:
            sector: Sector of the new position (e.g., "BANKING")
            current_positions: Dict of {symbol: sector} for all open positions
            max_total: Current max total positions (may be reduced by ramp-up)

        Returns:
            {"allowed": bool, "reason": str}
        """
        sector_counts = defaultdict(int)
        for sym, sec in current_positions.items():
            sector_counts[sec] += 1

        # Check 1: Per-sector limit
        if sector_counts[sector] >= self.max_per_sector:
            return {"allowed": False,
                    "reason": f"Sector {sector} at limit ({sector_counts[sector]}/{self.max_per_sector})"}

        # Check 2: Correlated group limit
        for group_name, group_sectors in CORRELATED_GROUPS.items():
            if sector in group_sectors:
                group_count = sum(sector_counts.get(s, 0) for s in group_sectors)
                # Adding this new position would make it group_count + 1
                total = len(current_positions)
                if total > 0 and (group_count + 1) / max_total > self.max_correlated_pct:
                    return {"allowed": False,
                            "reason": f"Correlated group {group_name} ({group_sectors}) "
                                      f"would exceed {self.max_correlated_pct*100:.0f}% of portfolio"}

        return {"allowed": True, "reason": "OK"}

    def sector_snapshot(self, current_positions: Dict[str, str]) -> dict:
        """Current sector distribution."""
        counts = defaultdict(int)
        for sym, sec in current_positions.items():
            counts[sec] += 1
        return dict(counts)


# ══════════════════════════════════════════════════════════════
#  FIX 3: Position Ramp-Up Controller
# ══════════════════════════════════════════════════════════════

class PositionRampUp:
    """
    Gradually increases max concurrent positions as the system proves profitable.

    Stages:
      Stage 1 (initial): Max 5 positions — prove the system works
      Stage 2 (after 15 wins, 30% WR): Max 10 positions
      Stage 3 (after 30 wins, 35% WR): Max 15 positions (full capacity)

    Also reduces back on consecutive losses.
    """

    def __init__(
        self,
        initial_max: int = RAMPUP_INITIAL_MAX_POS,
        threshold_trades: int = RAMPUP_THRESHOLD_TRADES,
        full_max: int = RAMPUP_FULL_MAX_POS,
        min_win_rate: float = RAMPUP_MIN_WIN_RATE,
    ):
        self.initial_max = initial_max
        self.threshold_trades = threshold_trades
        self.full_max = full_max
        self.min_win_rate = min_win_rate

        self.total_wins = 0
        self.total_losses = 0
        self.consecutive_losses = 0
        self._current_stage = 1

    @property
    def current_max_positions(self) -> int:
        """Current max positions based on ramp-up stage."""
        # Reduce on consecutive losses
        if self.consecutive_losses >= 5:
            return max(2, self.initial_max - 2)

        total = self.total_wins + self.total_losses
        if total == 0:
            return self.initial_max

        win_rate = self.total_wins / total

        # Stage 3: Full capacity
        if self.total_wins >= self.threshold_trades * 2 and win_rate >= self.min_win_rate + 0.05:
            self._current_stage = 3
            return self.full_max

        # Stage 2: Intermediate
        if self.total_wins >= self.threshold_trades and win_rate >= self.min_win_rate:
            self._current_stage = 2
            return (self.initial_max + self.full_max) // 2  # e.g., 10

        # Stage 1: Conservative
        self._current_stage = 1
        return self.initial_max

    def record_trade(self, is_win: bool):
        """Record a completed trade result."""
        if is_win:
            self.total_wins += 1
            self.consecutive_losses = 0
        else:
            self.total_losses += 1
            self.consecutive_losses += 1

    def summary(self) -> dict:
        total = self.total_wins + self.total_losses
        return {
            "stage": self._current_stage,
            "current_max_positions": self.current_max_positions,
            "total_wins": self.total_wins,
            "total_losses": self.total_losses,
            "win_rate": round(self.total_wins / total * 100, 1) if total > 0 else 0,
            "consecutive_losses": self.consecutive_losses,
        }
