"""
╔══════════════════════════════════════════════════════════════╗
║  Paper Trader — 30-Day Live Validation Engine               ║
║  MIME Trading System v8.0                                   ║
║                                                             ║
║  Consumes daily_signals_v3.py output (JSON) for signals.    ║
║  Tracks virtual positions, P&L, bounce trades, and metrics  ║
║  to validate the full 14-gate pipeline before going live.   ║
║                                                             ║
║  Usage:                                                     ║
║    1. Run daily_signals_v3.py first (produces JSON)         ║
║    2. Then run paper trader: python paper_trader.py --scan   ║
║    3. Check status: python paper_check.py                   ║
╚══════════════════════════════════════════════════════════════╝
"""

import json
import os
import time
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict

import numpy as np
import pandas as pd

from config import (
    NIFTY50_STOCKS, INITIAL_CAPITAL, MAX_RISK_PER_TRADE,
    MAX_DRAWDOWN_HALT, DD_RECOVERY_RESUME,
    MAX_POSITIONS_PER_SECTOR, MAX_CORRELATED_EXPOSURE,
    RAMPUP_INITIAL_MAX_POS, RAMPUP_THRESHOLD_TRADES,
    RAMPUP_FULL_MAX_POS, RAMPUP_MIN_WIN_RATE,
    BACKTEST_SLIPPAGE_BPS,
)
from data_fetcher import DataFetcher
from risk_manager import RiskManager, DrawdownRecovery, SectorLimiter, PositionRampUp
from alerts import send_telegram

logger = logging.getLogger("paper_trader")

# ── Storage ──────────────────────────────────────────────────
PAPER_DIR = Path("paper_trading_data")
TRADES_FILE = PAPER_DIR / "trades.parquet"
EQUITY_FILE = PAPER_DIR / "equity_curve.parquet"
STATE_FILE = PAPER_DIR / "state.json"
DAILY_LOG = PAPER_DIR / "daily_log.json"

# ── Sector Map (same as backtester) ──────────────────────────
SECTOR_MAP = {
    "RELIANCE.NS": "ENERGY", "ONGC.NS": "ENERGY", "BPCL.NS": "ENERGY",
    "IOC.NS": "ENERGY", "COALINDIA.NS": "ENERGY", "NTPC.NS": "ENERGY",
    "POWERGRID.NS": "ENERGY", "ADANIENT.NS": "ENERGY",
    "HDFCBANK.NS": "BANKING", "ICICIBANK.NS": "BANKING", "SBIN.NS": "BANKING",
    "KOTAKBANK.NS": "BANKING", "AXISBANK.NS": "BANKING",
    "BAJFINANCE.NS": "NBFC", "SHRIRAMFIN.NS": "NBFC",
    "HDFCLIFE.NS": "INSURANCE", "SBILIFE.NS": "INSURANCE", "ICICIPRULI.NS": "INSURANCE",
    "INFY.NS": "IT", "TCS.NS": "IT", "HCLTECH.NS": "IT", "WIPRO.NS": "IT",
    "TECHM.NS": "IT", "LTIM.NS": "IT",
    "SUNPHARMA.NS": "PHARMA", "CIPLA.NS": "PHARMA", "DRREDDY.NS": "PHARMA",
    "DIVISLAB.NS": "PHARMA", "APOLLOHOSP.NS": "PHARMA",
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG", "BRITANNIA.NS": "FMCG",
    "TATACONSUM.NS": "FMCG", "TRENT.NS": "FMCG",
    "MARUTI.NS": "AUTO", "M&M.NS": "AUTO",
    "BAJAJ-AUTO.NS": "AUTO", "EICHERMOT.NS": "AUTO", "HEROMOTOCO.NS": "AUTO",
    "TATASTEEL.NS": "METALS", "JSWSTEEL.NS": "METALS", "HINDALCO.NS": "METALS",
    "LT.NS": "INFRA", "ULTRACEMCO.NS": "INFRA", "GRASIM.NS": "INFRA",
    "ADANIPORTS.NS": "INFRA",
    "BHARTIARTL.NS": "TELECOM",
    "TITAN.NS": "CONSUMER", "ASIANPAINT.NS": "CONSUMER",
}


class PaperTrader:
    """
    Virtual trading engine that runs v4.0 signals against live market data.

    Lifecycle:
        1. start()           — Initialize with capital, load any saved state
        2. daily_scan()      — Run at market open: check exits, generate new signals
        3. check_exits()     — Mid-day / close: update positions against current prices
        4. end_of_day()      — Persist state, log daily summary, send Telegram alert
        5. status()          — Anytime: return current positions + metrics
    """

    def __init__(self, capital: float = INITIAL_CAPITAL, slippage_bps: float = BACKTEST_SLIPPAGE_BPS):
        PAPER_DIR.mkdir(exist_ok=True)

        self.initial_capital = capital
        self.capital = capital
        self.slippage_bps = slippage_bps
        self.peak_capital = capital

        # Position tracking: {symbol: position_dict}
        self.positions: Dict[str, dict] = {}
        self.closed_trades: List[dict] = []

        # Risk controls
        self.risk = RiskManager(capital, MAX_RISK_PER_TRADE)
        self.dd_recovery = DrawdownRecovery(
            halt_threshold=MAX_DRAWDOWN_HALT,
            resume_threshold=DD_RECOVERY_RESUME,
        )
        self.sector_limiter = SectorLimiter(
            max_per_sector=MAX_POSITIONS_PER_SECTOR,
            max_correlated_pct=MAX_CORRELATED_EXPOSURE,
        )
        self.rampup = PositionRampUp(
            initial_max=RAMPUP_INITIAL_MAX_POS,
            threshold_trades=RAMPUP_THRESHOLD_TRADES,
            full_max=RAMPUP_FULL_MAX_POS,
            min_win_rate=RAMPUP_MIN_WIN_RATE,
        )

        # Data fetcher (for price checks on exits)
        self.fetcher = DataFetcher()

        # Daily tracking
        self.daily_log: List[dict] = []
        self.start_date: Optional[str] = None
        self.is_running = False

        # Load saved state if exists
        self._load_state()

    def _load_v3_signals(self, signal_date: str = None) -> dict:
        """
        Load signals from daily_signals_v3.py JSON output.

        Reads: daily_output/signals_YYYYMMDD_v3.json
        Falls back to daily_signals_v2 JSON if v3 not found.

        Returns dict with keys: buys, sells, bounce_trades, regime, vix, etc.
        """
        if not signal_date:
            signal_date = datetime.now().strftime('%Y%m%d')

        # Try v3 first, then v2
        candidates = [
            Path(f'daily_output/signals_{signal_date}_v3.json'),
            Path(f'daily_output/signals_{signal_date}_v2.json'),
        ]

        for fpath in candidates:
            if fpath.exists():
                try:
                    with open(fpath) as f:
                        data = json.load(f)
                    logger.info(f"Paper trader: Loaded signals from {fpath} "
                                f"({len(data.get('buys', []))} buys, "
                                f"{len(data.get('bounce_trades', []))} bounce trades)")
                    return data
                except Exception as e:
                    logger.warning(f"Failed to parse {fpath}: {e}")

        logger.warning(f"No signal file found for {signal_date}. "
                        f"Run daily_signals_v3.py first!")
        return {}

    # ── Lifecycle ────────────────────────────────────────────

    def start(self) -> dict:
        """Initialize paper trading session."""
        if self.is_running:
            return {"status": "ALREADY_RUNNING", "started": self.start_date}

        self.is_running = True
        self.start_date = self.start_date or datetime.now().strftime("%Y-%m-%d")

        self._save_state()

        msg = (
            f"🟢 <b>Paper Trading STARTED</b>\n"
            f"Capital: ₹{self.capital:,.0f}\n"
            f"Pipeline: v4.0 A2C-Primary LONG-Only\n"
            f"Universe: {len(NIFTY50_STOCKS)} NIFTY50 stocks\n"
            f"Max positions: {self.rampup.current_max_positions}\n"
            f"Date: {self.start_date}"
        )
        send_telegram(msg)
        logger.info(f"Paper trading started: {self.start_date}")

        return {
            "status": "STARTED",
            "capital": self.capital,
            "start_date": self.start_date,
            "max_positions": self.rampup.current_max_positions,
        }

    def stop(self) -> dict:
        """Pause paper trading (state preserved)."""
        self.is_running = False
        self._save_state()

        msg = f"🔴 <b>Paper Trading STOPPED</b>\nCapital: ₹{self.capital:,.0f}"
        send_telegram(msg)

        return {"status": "STOPPED", "capital": self.capital}

    # ── Core Daily Scan ──────────────────────────────────────

    def daily_scan(self) -> dict:
        """
        Main daily routine — call at/after market open (9:15 AM IST).

        Steps:
            1. Check existing positions for SL/TP/max-hold exits
            2. Check drawdown recovery status
            3. Generate fresh signals for universe
            4. Filter through risk controls
            5. Enter qualifying positions
            6. Persist state + send alerts
        """
        if not self.is_running:
            return {"status": "NOT_RUNNING", "message": "Call /paper/start first"}

        today = datetime.now().strftime("%Y-%m-%d")
        scan_result = {
            "date": today,
            "exits": [],
            "new_entries": [],
            "signals_generated": 0,
            "signals_filtered": 0,
            "dd_status": None,
            "errors": [],
        }

        # ── Step 1: Check exits on existing positions ────────
        exits = self._check_all_exits()
        scan_result["exits"] = exits

        # ── Step 2: Drawdown check ───────────────────────────
        dd_status = self.dd_recovery.update(
            current_capital=self.capital,
            peak_capital=self.peak_capital,
            date=today,
        )
        scan_result["dd_status"] = dd_status

        if not dd_status.get("can_trade", True):
            scan_result["signals_filtered"] = len(NIFTY50_STOCKS)
            self._log_daily(scan_result)
            send_telegram(
                f"🛑 Paper Trading: DD HALT active ({dd_status.get('state', 'HALTED')})\n"
                f"DD: {dd_status.get('dd_pct', 0):.1f}%\n"
                f"No new trades until recovery below {DD_RECOVERY_RESUME:.0%}"
            )
            self._save_state()
            return scan_result

        # ── Step 3: Load signals from v3 pipeline output ─────
        signals_data = self._load_v3_signals()
        if not signals_data:
            scan_result["errors"].append({"error": "No signal file found. Run daily_signals_v3.py first."})
            self._log_daily(scan_result)
            self._save_state()
            return scan_result

        max_pos = self.rampup.current_max_positions
        available_slots = max_pos - len(self.positions)

        if available_slots <= 0:
            scan_result["signals_filtered"] = len(signals_data.get('buys', []))
            scan_result["new_entries"] = []
            self._log_daily(scan_result)
            self._save_state()
            return scan_result

        # Collect candidates from pipeline BUY signals
        candidates = []
        for buy in signals_data.get('buys', []):
            sym = buy['symbol']
            sym_ns = sym if sym.endswith('.NS') else sym + '.NS'
            if sym_ns in self.positions or sym in self.positions:
                continue

            candidates.append({
                'symbol': sym_ns,
                'source': 'PIPELINE',
                'price': buy['price'],
                'signal': buy['signal'],
                'confidence': buy.get('kelly_pct', 2.0) / 5.0,  # Normalize kelly to 0-1 range
                'kelly_pct': buy.get('kelly_pct', 0),
                'kelly_amount': buy.get('kelly_amount', 0),
                'combined_mult': buy.get('combined_mult', 1.0),
                'sl': buy.get('sl', buy['price'] * 0.95),
                'target1': buy.get('target1', buy['price'] * 1.05),
                'sector': SECTOR_MAP.get(sym_ns, 'OTHER'),
                'regime': buy.get('regime', 'UNKNOWN'),
            })

        # Also collect bounce trades (speculative + full conviction)
        for bt in signals_data.get('bounce_trades', []):
            sym = bt['symbol']
            sym_ns = sym if sym.endswith('.NS') else sym + '.NS'
            direction = bt.get('direction', 'LONG')
            if direction != 'LONG':
                continue  # Paper trader is long-only for now
            if sym_ns in self.positions or sym in self.positions:
                continue
            trade = bt.get('trade')
            if not trade:
                continue

            is_speculative = bt.get('grade') == 'S'
            candidates.append({
                'symbol': sym_ns,
                'source': 'BOUNCE_SPEC' if is_speculative else 'BOUNCE',
                'price': trade['entry'],
                'signal': 'BUY',
                'confidence': bt['score'] / 100.0,
                'kelly_pct': trade.get('risk_pct', 1.0),
                'kelly_amount': 0,
                'combined_mult': 0.5 if is_speculative else 1.0,
                'sl': trade['stop_loss'],
                'target1': trade.get('target_1', trade['entry'] * 1.03),
                'sector': SECTOR_MAP.get(sym_ns, bt.get('sector', 'OTHER')),
                'regime': 'BOUNCE',
                'bounce_score': bt['score'],
                'bounce_grade': bt['grade'],
            })

        scan_result["signals_generated"] = len(candidates)

        # Handle SELL signals: close positions the pipeline says to sell
        for sell_sym in signals_data.get('sells', []):
            sell_ns = sell_sym if sell_sym.endswith('.NS') else sell_sym + '.NS'
            if sell_ns in self.positions:
                try:
                    df = self.fetcher.fetch(sell_ns, period="5d", interval="1d")
                    if not df.empty:
                        exit_price = float(df["Close"].iloc[-1])
                        slippage = exit_price * (self.slippage_bps / 10000)
                        result = self._close_position(sell_ns, exit_price - slippage, "PIPELINE_SELL")
                        if result:
                            scan_result["exits"].append(result)
                except Exception as e:
                    logger.warning(f"Sell exit error for {sell_sym}: {e}")

        # Sort: pipeline signals first (higher priority), then bounce
        source_priority = {'PIPELINE': 0, 'BOUNCE': 1, 'BOUNCE_SPEC': 2}
        candidates.sort(key=lambda s: (source_priority.get(s['source'], 9), -s['confidence']))

        # ── Step 4: Risk-filter and enter ────────────────────
        entries = []
        for sig in candidates:
            if len(entries) >= available_slots:
                break

            symbol = sig["symbol"]
            sector = sig["sector"]

            # Sector limit check
            current_sectors = {s: SECTOR_MAP.get(s, "OTHER") for s in self.positions}
            sector_ok = self.sector_limiter.can_add_position(
                sector=sector,
                current_positions=current_sectors,
                max_total=self.rampup.current_max_positions,
            )
            if not sector_ok.get("allowed", False):
                scan_result["signals_filtered"] += 1
                continue

            # DD recovery sizing multiplier
            dd_mult = 1.0
            if dd_status.get("state") == "PARTIAL_RESUME":
                dd_mult = dd_status.get("sizing_mult", 0.5)

            # Enter position
            entry = self._enter_position(sig, dd_mult)
            if entry:
                entries.append(entry)

        scan_result["new_entries"] = entries
        scan_result["signals_filtered"] = scan_result["signals_generated"] - len(entries)

        # ── Step 5: Persist and alert ────────────────────────
        self._log_daily(scan_result)
        self._save_state()
        self._send_scan_alert(scan_result)

        return scan_result

    # ── Position Management ──────────────────────────────────

    def _enter_position(self, signal: dict, dd_mult: float = 1.0) -> Optional[dict]:
        """Create a virtual position from a v3 pipeline signal or bounce trade."""
        symbol = signal.get("symbol", "")
        price = signal.get("price", 0)
        confidence = signal.get("confidence", 0)
        source = signal.get("source", "PIPELINE")

        if price <= 0:
            return None

        # Apply slippage
        slippage = price * (self.slippage_bps / 10000)
        entry_price = price + slippage  # BUY fills higher

        # Use pipeline-provided SL and target (not computed here)
        stop_loss = signal.get("sl", entry_price * 0.95)
        take_profit = signal.get("target1", entry_price * 1.05)

        # Position sizing: risk-based
        risk_per_share = max(entry_price - stop_loss, entry_price * 0.01)
        combined_mult = signal.get("combined_mult", 1.0)
        risk_amount = self.capital * MAX_RISK_PER_TRADE * dd_mult * combined_mult
        shares = max(1, int(risk_amount / risk_per_share))
        notional = shares * entry_price

        # Cap notional at 10% of capital (5% for speculative bounce)
        max_notional_pct = 0.05 if source == 'BOUNCE_SPEC' else 0.10
        max_notional = self.capital * max_notional_pct
        if notional > max_notional:
            shares = max(1, int(max_notional / entry_price))
            notional = shares * entry_price

        # Max hold: pipeline signals 30 days, bounce trades 5 days
        max_hold = 5 if 'BOUNCE' in source else 30

        position = {
            "symbol": symbol,
            "action": "BUY",
            "source": source,
            "entry_price": round(entry_price, 2),
            "shares": shares,
            "notional": round(notional, 2),
            "stop_loss": round(stop_loss, 2),
            "take_profit": round(take_profit, 2),
            "confidence": round(confidence, 4),
            "sector": signal.get("sector", SECTOR_MAP.get(symbol, "OTHER")),
            "regime": signal.get("regime", "UNKNOWN"),
            "entry_date": datetime.now().strftime("%Y-%m-%d"),
            "entry_day": 0,
            "max_hold_days": max_hold,
            "unrealized_pnl": 0.0,
            "current_price": round(entry_price, 2),
            "combined_mult": combined_mult,
            "dd_mult": dd_mult,
            "bounce_score": signal.get("bounce_score"),
            "bounce_grade": signal.get("bounce_grade"),
        }

        self.positions[symbol] = position
        self.risk.register_trade(symbol, "BUY", shares, entry_price)

        source_tag = f"[{source}]" if source != 'PIPELINE' else ""
        logger.info(
            f"PAPER ENTRY: {symbol} {source_tag} @ ₹{entry_price:,.2f} × {shares} "
            f"(SL: ₹{stop_loss:,.2f}, TP: ₹{take_profit:,.2f}, Conf: {confidence:.2%})"
        )
        return position

    def _check_all_exits(self) -> List[dict]:
        """Check all open positions for exit conditions."""
        exits = []
        to_close = []

        for symbol, pos in self.positions.items():
            try:
                df = self.fetcher.fetch(symbol, period="5d", interval="1d")
                if df.empty:
                    continue

                current_price = float(df["Close"].iloc[-1])
                pos["current_price"] = round(current_price, 2)
                pos["entry_day"] += 1

                # Apply slippage on exit
                slippage = current_price * (self.slippage_bps / 10000)
                exit_price = current_price - slippage  # SELL fills lower

                unrealized = (exit_price - pos["entry_price"]) * pos["shares"]
                pos["unrealized_pnl"] = round(unrealized, 2)

                exit_reason = None

                # Check stop loss
                if current_price <= pos["stop_loss"]:
                    exit_reason = "STOPLOSS"

                # Check take profit
                elif current_price >= pos["take_profit"]:
                    exit_reason = "TARGET"

                # Check max hold
                elif pos["entry_day"] >= pos["max_hold_days"]:
                    exit_reason = "MAXHOLD"

                if exit_reason:
                    to_close.append((symbol, exit_price, exit_reason))

            except Exception as e:
                logger.warning(f"Exit check error for {symbol}: {e}")

        # Execute exits
        for symbol, exit_price, reason in to_close:
            exit_result = self._close_position(symbol, exit_price, reason)
            if exit_result:
                exits.append(exit_result)

        return exits

    def _close_position(self, symbol: str, exit_price: float, reason: str) -> Optional[dict]:
        """Close a virtual position and record the trade."""
        pos = self.positions.get(symbol)
        if not pos:
            return None

        pnl = (exit_price - pos["entry_price"]) * pos["shares"]
        pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"]
        is_win = pnl > 0

        trade = {
            "symbol": symbol,
            "action": "BUY",
            "sector": pos["sector"],
            "entry_price": pos["entry_price"],
            "exit_price": round(exit_price, 2),
            "shares": pos["shares"],
            "notional": pos["notional"],
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 4),
            "exit_reason": reason,
            "entry_date": pos["entry_date"],
            "exit_date": datetime.now().strftime("%Y-%m-%d"),
            "hold_days": pos["entry_day"],
            "confidence": pos["confidence"],
            "is_win": is_win,
        }

        self.closed_trades.append(trade)
        self.capital += pnl
        self.peak_capital = max(self.peak_capital, self.capital)

        # Update risk tracking
        self.risk.close_trade(symbol, pnl)
        self.rampup.record_trade(is_win)

        del self.positions[symbol]

        logger.info(
            f"PAPER EXIT: {symbol} @ ₹{exit_price:,.2f} | "
            f"P&L: ₹{pnl:,.0f} ({pnl_pct:+.1%}) | Reason: {reason}"
        )

        # Save trade to parquet
        self._save_trades()

        return trade

    # ── Metrics ──────────────────────────────────────────────

    def status(self) -> dict:
        """Full current status for dashboard."""
        total_unrealized = sum(p.get("unrealized_pnl", 0) for p in self.positions.values())
        total_realized = sum(t["pnl"] for t in self.closed_trades)
        total_pnl = total_realized + total_unrealized

        # Win rate
        wins = sum(1 for t in self.closed_trades if t["is_win"])
        total = len(self.closed_trades)
        win_rate = wins / total if total > 0 else 0

        # Profit factor
        gross_profit = sum(t["pnl"] for t in self.closed_trades if t["pnl"] > 0)
        gross_loss = abs(sum(t["pnl"] for t in self.closed_trades if t["pnl"] < 0))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Drawdown
        drawdown = (self.peak_capital - self.capital) / self.peak_capital if self.peak_capital > 0 else 0

        # Days running
        days_running = 0
        if self.start_date:
            try:
                start = datetime.strptime(self.start_date, "%Y-%m-%d")
                days_running = (datetime.now() - start).days
            except ValueError:
                pass

        # Sector exposure
        sector_counts = defaultdict(int)
        for pos in self.positions.values():
            sector_counts[pos["sector"]] += 1

        return {
            "is_running": self.is_running,
            "start_date": self.start_date,
            "days_running": days_running,
            "days_target": 30,
            "capital": {
                "initial": self.initial_capital,
                "current": round(self.capital, 2),
                "peak": round(self.peak_capital, 2),
                "total_pnl": round(total_pnl, 2),
                "total_return_pct": round(total_pnl / self.initial_capital * 100, 2),
                "realized_pnl": round(total_realized, 2),
                "unrealized_pnl": round(total_unrealized, 2),
            },
            "positions": {
                "open": len(self.positions),
                "max_allowed": self.rampup.current_max_positions,
                "rampup_stage": self.rampup.summary(),
                "details": list(self.positions.values()),
            },
            "performance": {
                "total_trades": total,
                "wins": wins,
                "losses": total - wins,
                "win_rate": round(win_rate, 4),
                "profit_factor": round(profit_factor, 2),
                "gross_profit": round(gross_profit, 2),
                "gross_loss": round(gross_loss, 2),
                "avg_win": round(gross_profit / wins, 2) if wins > 0 else 0,
                "avg_loss": round(gross_loss / (total - wins), 2) if (total - wins) > 0 else 0,
                "best_trade": max((t["pnl"] for t in self.closed_trades), default=0),
                "worst_trade": min((t["pnl"] for t in self.closed_trades), default=0),
            },
            "risk": {
                "drawdown_pct": round(drawdown, 4),
                "dd_recovery": self.dd_recovery.summary(),
                "sector_exposure": dict(sector_counts),
            },
        }

    def trades_history(self) -> List[dict]:
        """Return all closed trades."""
        return self.closed_trades

    # ── Persistence ──────────────────────────────────────────

    def _save_state(self):
        """Save full state to disk."""
        state = {
            "is_running": self.is_running,
            "start_date": self.start_date,
            "capital": self.capital,
            "peak_capital": self.peak_capital,
            "initial_capital": self.initial_capital,
            "positions": self.positions,
            "closed_trades": self.closed_trades,
            "daily_log": self.daily_log[-90:],  # Keep last 90 days
            "rampup": self.rampup.summary(),
            "saved_at": datetime.now().isoformat(),
        }
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2, default=str)

    def _load_state(self):
        """Restore state from disk if available."""
        if not STATE_FILE.exists():
            return

        try:
            with open(STATE_FILE) as f:
                state = json.load(f)

            self.is_running = state.get("is_running", False)
            self.start_date = state.get("start_date")
            self.capital = state.get("capital", self.initial_capital)
            self.peak_capital = state.get("peak_capital", self.capital)
            self.positions = state.get("positions", {})
            self.closed_trades = state.get("closed_trades", [])
            self.daily_log = state.get("daily_log", [])

            logger.info(
                f"Paper trader state loaded: {len(self.positions)} open positions, "
                f"{len(self.closed_trades)} closed trades, capital ₹{self.capital:,.0f}"
            )
        except Exception as e:
            logger.warning(f"Failed to load paper trader state: {e}")

    def _save_trades(self):
        """Append trades to parquet file."""
        if not self.closed_trades:
            return
        try:
            df = pd.DataFrame(self.closed_trades)
            df.to_parquet(TRADES_FILE, index=False)
        except Exception as e:
            logger.warning(f"Failed to save trades parquet: {e}")

    def _log_daily(self, scan_result: dict):
        """Record daily summary."""
        entry = {
            "date": scan_result["date"],
            "capital": round(self.capital, 2),
            "open_positions": len(self.positions),
            "new_entries": len(scan_result.get("new_entries", [])),
            "exits": len(scan_result.get("exits", [])),
            "signals_generated": scan_result.get("signals_generated", 0),
            "dd_pct": round(
                (self.peak_capital - self.capital) / self.peak_capital * 100, 2
            ) if self.peak_capital > 0 else 0,
            "total_trades": len(self.closed_trades),
        }
        self.daily_log.append(entry)

        # Save equity curve
        try:
            eq_df = pd.DataFrame(self.daily_log)
            eq_df.to_parquet(EQUITY_FILE, index=False)
        except Exception:
            pass

    # ── Alerts ───────────────────────────────────────────────

    def _send_scan_alert(self, scan_result: dict):
        """Send Telegram summary of daily scan."""
        entries = scan_result.get("new_entries", [])
        exits = scan_result.get("exits", [])
        dd = scan_result.get("dd_status", {})

        lines = [f"📊 <b>Paper Trading Daily Scan</b>", f"Date: {scan_result['date']}"]

        if entries:
            lines.append(f"\n🟢 <b>{len(entries)} New Entries:</b>")
            for e in entries:
                lines.append(
                    f"  {e['symbol'].replace('.NS','')} @ ₹{e['entry_price']:,.0f} "
                    f"({e['confidence']:.0%} conf)"
                )

        if exits:
            lines.append(f"\n🔴 <b>{len(exits)} Exits:</b>")
            for x in exits:
                emoji = "✅" if x["pnl"] > 0 else "❌"
                lines.append(
                    f"  {emoji} {x['symbol'].replace('.NS','')} "
                    f"₹{x['pnl']:+,.0f} ({x['exit_reason']})"
                )

        total_pnl = sum(t["pnl"] for t in self.closed_trades)
        lines.append(f"\n💰 Capital: ₹{self.capital:,.0f}")
        lines.append(f"📈 Total P&L: ₹{total_pnl:+,.0f}")
        lines.append(f"📊 Open: {len(self.positions)} | Closed: {len(self.closed_trades)}")

        if dd.get("drawdown_pct", 0) > 0.05:
            lines.append(f"⚠️ Drawdown: {dd['drawdown_pct']:.1%}")

        send_telegram("\n".join(lines))

    def send_daily_summary(self) -> dict:
        """Send a comprehensive daily summary via Telegram."""
        s = self.status()

        lines = [
            "━" * 30,
            f"📋 <b>Paper Trading — Day {s['days_running']}/{s['days_target']}</b>",
            "━" * 30,
            f"💰 Capital: ₹{s['capital']['current']:,.0f} ({s['capital']['total_return_pct']:+.1f}%)",
            f"📊 Realized: ₹{s['capital']['realized_pnl']:+,.0f}",
            f"📊 Unrealized: ₹{s['capital']['unrealized_pnl']:+,.0f}",
            f"",
            f"📈 Trades: {s['performance']['total_trades']} "
            f"(W: {s['performance']['wins']} L: {s['performance']['losses']})",
            f"🎯 Win Rate: {s['performance']['win_rate']:.1%}",
            f"⚖️ Profit Factor: {s['performance']['profit_factor']:.2f}",
            f"",
            f"📦 Open Positions: {s['positions']['open']}/{s['positions']['max_allowed']}",
        ]

        if s["positions"]["details"]:
            lines.append("")
            for p in s["positions"]["details"]:
                emoji = "🟢" if p["unrealized_pnl"] >= 0 else "🔴"
                lines.append(
                    f"  {emoji} {p['symbol'].replace('.NS','')} "
                    f"₹{p['unrealized_pnl']:+,.0f} (Day {p['entry_day']})"
                )

        msg = "\n".join(lines)
        send_telegram(msg)
        return s


# ── Module-level singleton (lazy) ────────────────────────────
_paper_trader: Optional[PaperTrader] = None


def get_paper_trader() -> PaperTrader:
    """Get or create the paper trader singleton."""
    global _paper_trader
    if _paper_trader is None:
        _paper_trader = PaperTrader()
    return _paper_trader


# ── CLI ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
    )

    parser = argparse.ArgumentParser(description='MIME Paper Trader')
    parser.add_argument('--start', action='store_true', help='Start paper trading')
    parser.add_argument('--stop', action='store_true', help='Stop paper trading')
    parser.add_argument('--scan', action='store_true', help='Run daily scan (reads v3 JSON)')
    parser.add_argument('--status', action='store_true', help='Print current status')
    parser.add_argument('--summary', action='store_true', help='Send Telegram summary')
    parser.add_argument('--date', type=str, help='Signal date override (YYYYMMDD)')
    args = parser.parse_args()

    pt = get_paper_trader()

    if args.start:
        result = pt.start()
        print(f"\n  {result['status']}: Capital ₹{result.get('capital', 0):,.0f}")

    if args.scan:
        if not pt.is_running:
            pt.start()
        result = pt.daily_scan()
        entries = result.get('new_entries', [])
        exits = result.get('exits', [])
        print(f"\n  Daily Scan: {len(entries)} entries, {len(exits)} exits")
        for e in entries:
            src = e.get('source', 'PIPELINE')
            print(f"    🟢 {e['symbol'].replace('.NS','')} [{src}] "
                  f"@ ₹{e['entry_price']:,.2f} (SL: ₹{e['stop_loss']:,.2f})")
        for x in exits:
            emoji = "✅" if x['pnl'] > 0 else "❌"
            print(f"    {emoji} {x['symbol'].replace('.NS','')} "
                  f"₹{x['pnl']:+,.0f} ({x['exit_reason']})")

    if args.status:
        s = pt.status()
        cap = s['capital']
        perf = s['performance']
        print(f"\n  {'=' * 50}")
        print(f"  MIME Paper Trading — Day {s['days_running']}/{s['days_target']}")
        print(f"  {'=' * 50}")
        print(f"  Capital: ₹{cap['current']:,.0f} ({cap['total_return_pct']:+.1f}%)")
        print(f"  Trades: {perf['total_trades']} | Win Rate: {perf['win_rate']:.1%}")
        print(f"  Profit Factor: {perf['profit_factor']:.2f}")
        print(f"  Open: {s['positions']['open']}/{s['positions']['max_allowed']}")
        for p in s['positions']['details']:
            emoji = "🟢" if p['unrealized_pnl'] >= 0 else "🔴"
            src = p.get('source', 'PIPELINE')
            print(f"    {emoji} {p['symbol'].replace('.NS',''):12s} [{src:12s}] "
                  f"₹{p['unrealized_pnl']:+,.0f} (Day {p['entry_day']})")

    if args.stop:
        result = pt.stop()
        print(f"\n  {result['status']}")

    if args.summary:
        pt.send_daily_summary()
        print("  Telegram summary sent.")

    if not any([args.start, args.stop, args.scan, args.status, args.summary]):
        parser.print_help()