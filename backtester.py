"""
╔══════════════════════════════════════════════════════════════╗
║  Backtester — Walk-forward backtesting for all signal types ║
║  Supports: spot, options (naked selling), futures           ║
║  Tracks: P&L, drawdown, Sharpe, win rate, profit factor     ║
╚══════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Optional
from config import (
    BACKTEST_START_CAPITAL, BACKTEST_COMMISSION_PER_LOT,
    BACKTEST_SLIPPAGE_BPS, TRADING_DAYS, RISK_FREE_RATE, LOT_SIZES,
)
from quant_integration import QuantFeatureExtractor


@dataclass
class Trade:
    """Single trade record."""
    entry_date: str
    exit_date: str
    symbol: str
    direction: str          # BUY or SELL
    entry_price: float
    exit_price: float
    size: float             # shares or lots
    pnl: float
    pnl_pct: float
    commission: float
    signal_score: float
    holding_days: int
    exit_reason: str        # TARGET, STOPLOSS, SIGNAL_REVERSE, END


@dataclass
class BacktestResult:
    """Complete backtest output."""
    # Summary
    total_return_pct: float
    annualized_return_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    calmar_ratio: float

    # Trade stats
    total_trades: int
    win_rate_pct: float
    profit_factor: float
    avg_trade_pnl: float
    avg_winner: float
    avg_loser: float
    max_win: float
    max_loss: float
    avg_holding_days: float
    expectancy: float

    # Series
    equity_curve: list
    drawdown_curve: list
    trades: list
    monthly_returns: dict

    # Meta
    start_date: str
    end_date: str
    trading_days: int
    capital: float


class SpotBacktester:
    """
    Backtest spot/equity signals using quant features.

    For each bar:
      1. Extract quant features from lookback window
      2. Compute composite score → signal (BUY/SELL/HOLD)
      3. If BUY and not in position → enter long
      4. If SELL and in long position → exit
      5. Track equity, drawdown, trades
    """

    def __init__(
        self,
        capital: float = BACKTEST_START_CAPITAL,
        risk_per_trade: float = 0.02,
        sl_atr_mult: float = 2.0,
        tp_atr_mult: float = 4.0,
        commission_per_trade: float = 100,
        slippage_bps: float = BACKTEST_SLIPPAGE_BPS,
        bull_threshold: float = 62,
        bear_threshold: float = 38,
    ):
        self.initial_capital = capital
        self.risk_per_trade = risk_per_trade
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.commission = commission_per_trade
        self.slippage_bps = slippage_bps
        self.bull_threshold = bull_threshold
        self.bear_threshold = bear_threshold
        self.extractor = QuantFeatureExtractor()

    def run(
        self,
        df: pd.DataFrame,
        symbol: str = "NIFTY",
        lookback: int = 100,
        verbose: bool = False,
    ) -> BacktestResult:
        """
        Run backtest on OHLCV DataFrame.

        Args:
            df: DataFrame with Open, High, Low, Close, Volume columns (DatetimeIndex)
            symbol: For labeling
            lookback: Bars of history for feature extraction
            verbose: Print trade-by-trade
        """
        prices = df["Close"].values
        highs = df["High"].values
        lows = df["Low"].values
        volumes = df["Volume"].values if "Volume" in df.columns else None
        dates = df.index.strftime("%Y-%m-%d").tolist() if hasattr(df.index, "strftime") else [str(i) for i in range(len(df))]

        n = len(prices)
        capital = self.initial_capital
        equity_curve = [capital]
        position = None  # {direction, entry_price, entry_date, entry_idx, size, sl, tp}
        trades: List[Trade] = []

        # ATR for stop loss
        atr = self._compute_atr(highs, lows, prices, period=14)

        for i in range(lookback, n):
            price = prices[i]
            date = dates[i]

            # Extract features from lookback window
            window_prices = prices[max(0, i - lookback):i + 1]
            window_volumes = volumes[max(0, i - lookback):i + 1] if volumes is not None else None
            features = self.extractor.extract_all(window_prices, window_volumes)
            comp = features.get("composite_score", {})
            score = comp.get("score", 50)

            # Check existing position for SL/TP
            if position is not None:
                holding_days = i - position["entry_idx"]
                hit_sl = price <= position["sl"] if position["direction"] == "BUY" else price >= position["sl"]
                hit_tp = price >= position["tp"] if position["direction"] == "BUY" else price <= position["tp"]

                if hit_sl or hit_tp:
                    exit_reason = "STOPLOSS" if hit_sl else "TARGET"
                    exit_price = position["sl"] if hit_sl else position["tp"]
                    trade = self._close_trade(position, exit_price, date, i, exit_reason, score)
                    trades.append(trade)
                    capital += trade.pnl - trade.commission
                    if verbose:
                        print(f"  {date} | {exit_reason} | PnL: {trade.pnl:+.0f} | Capital: {capital:.0f}")
                    position = None

            # Signal logic
            if position is None:
                current_atr = atr[i] if i < len(atr) else atr[-1]

                if score >= self.bull_threshold:
                    # Enter LONG
                    sl_dist = self.sl_atr_mult * current_atr
                    tp_dist = self.tp_atr_mult * current_atr
                    risk_amount = capital * self.risk_per_trade
                    size = risk_amount / sl_dist if sl_dist > 0 else 0

                    entry_price = price * (1 + self.slippage_bps / 10000)
                    position = {
                        "direction": "BUY", "entry_price": entry_price, "entry_date": date,
                        "entry_idx": i, "size": size, "sl": entry_price - sl_dist,
                        "tp": entry_price + tp_dist, "score": score,
                    }
                    if verbose:
                        print(f"  {date} | BUY @ {entry_price:.1f} | Score: {score:.1f} | SL: {position['sl']:.1f}")

                elif score <= self.bear_threshold:
                    # Enter SHORT
                    sl_dist = self.sl_atr_mult * current_atr
                    tp_dist = self.tp_atr_mult * current_atr
                    risk_amount = capital * self.risk_per_trade
                    size = risk_amount / sl_dist if sl_dist > 0 else 0

                    entry_price = price * (1 - self.slippage_bps / 10000)
                    position = {
                        "direction": "SELL", "entry_price": entry_price, "entry_date": date,
                        "entry_idx": i, "size": size, "sl": entry_price + sl_dist,
                        "tp": entry_price - tp_dist, "score": score,
                    }
                    if verbose:
                        print(f"  {date} | SELL @ {entry_price:.1f} | Score: {score:.1f} | SL: {position['sl']:.1f}")

            else:
                # Check for signal reversal
                if position["direction"] == "BUY" and score <= self.bear_threshold:
                    trade = self._close_trade(position, price, date, i, "SIGNAL_REVERSE", score)
                    trades.append(trade)
                    capital += trade.pnl - trade.commission
                    position = None
                elif position["direction"] == "SELL" and score >= self.bull_threshold:
                    trade = self._close_trade(position, price, date, i, "SIGNAL_REVERSE", score)
                    trades.append(trade)
                    capital += trade.pnl - trade.commission
                    position = None

            # Mark to market
            if position is not None:
                if position["direction"] == "BUY":
                    mtm = capital + position["size"] * (price - position["entry_price"])
                else:
                    mtm = capital + position["size"] * (position["entry_price"] - price)
                equity_curve.append(mtm)
            else:
                equity_curve.append(capital)

        # Close any remaining position at last price
        if position is not None:
            trade = self._close_trade(position, prices[-1], dates[-1], n - 1, "END", 50)
            trades.append(trade)
            capital += trade.pnl - trade.commission
            equity_curve[-1] = capital

        return self._compute_results(equity_curve, trades, dates[lookback:], symbol)

    def _close_trade(self, pos, exit_price, exit_date, exit_idx, reason, score):
        if pos["direction"] == "BUY":
            pnl = pos["size"] * (exit_price - pos["entry_price"])
        else:
            pnl = pos["size"] * (pos["entry_price"] - exit_price)

        pnl_pct = (exit_price / pos["entry_price"] - 1) * 100 if pos["direction"] == "BUY" else (pos["entry_price"] / exit_price - 1) * 100

        return Trade(
            entry_date=pos["entry_date"], exit_date=exit_date, symbol="",
            direction=pos["direction"], entry_price=round(pos["entry_price"], 2),
            exit_price=round(exit_price, 2), size=round(pos["size"], 2),
            pnl=round(pnl, 2), pnl_pct=round(pnl_pct, 2), commission=self.commission,
            signal_score=pos.get("score", score), holding_days=exit_idx - pos["entry_idx"],
            exit_reason=reason,
        )

    def _compute_atr(self, highs, lows, closes, period=14):
        tr = np.maximum(highs[1:] - lows[1:],
                        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])))
        tr = np.insert(tr, 0, highs[0] - lows[0])
        atr = np.zeros(len(tr))
        atr[:period] = np.mean(tr[:period])
        for i in range(period, len(tr)):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
        return atr

    def _compute_results(self, equity, trades, dates, symbol) -> BacktestResult:
        eq = np.array(equity)
        n_days = len(eq) - 1

        # Returns
        daily_returns = np.diff(eq) / eq[:-1]
        total_return = (eq[-1] / eq[0] - 1) * 100
        ann_return = ((eq[-1] / eq[0]) ** (TRADING_DAYS / max(n_days, 1)) - 1) * 100

        # Sharpe
        excess = daily_returns - RISK_FREE_RATE / TRADING_DAYS
        sharpe = np.mean(excess) / np.std(excess) * np.sqrt(TRADING_DAYS) if np.std(excess) > 0 else 0

        # Sortino
        downside = daily_returns[daily_returns < 0]
        sortino = np.mean(excess) / np.std(downside) * np.sqrt(TRADING_DAYS) if len(downside) > 0 and np.std(downside) > 0 else 0

        # Drawdown
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / peak * 100
        max_dd = np.max(dd)

        # Calmar
        calmar = ann_return / max_dd if max_dd > 0 else 0

        # Trade stats
        pnls = [t.pnl for t in trades]
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p < 0]
        n_trades = len(trades)
        win_rate = len(winners) / n_trades * 100 if n_trades > 0 else 0
        gross_win = sum(winners) if winners else 0
        gross_loss = abs(sum(losers)) if losers else 0
        pf = gross_win / gross_loss if gross_loss > 0 else float("inf") if gross_win > 0 else 0
        avg_w = np.mean(winners) if winners else 0
        avg_l = np.mean(losers) if losers else 0
        expectancy = (win_rate / 100 * avg_w + (1 - win_rate / 100) * avg_l) if n_trades > 0 else 0

        # Monthly returns
        monthly = {}
        if dates and len(dates) == len(daily_returns):
            for d, r in zip(dates, daily_returns):
                month = d[:7]
                monthly[month] = monthly.get(month, 0) + r * 100

        return BacktestResult(
            total_return_pct=round(total_return, 2),
            annualized_return_pct=round(ann_return, 2),
            sharpe_ratio=round(sharpe, 2),
            sortino_ratio=round(sortino, 2),
            max_drawdown_pct=round(max_dd, 2),
            calmar_ratio=round(calmar, 2),
            total_trades=n_trades,
            win_rate_pct=round(win_rate, 1),
            profit_factor=round(pf, 2),
            avg_trade_pnl=round(np.mean(pnls), 2) if pnls else 0,
            avg_winner=round(avg_w, 2),
            avg_loser=round(avg_l, 2),
            max_win=round(max(pnls), 2) if pnls else 0,
            max_loss=round(min(pnls), 2) if pnls else 0,
            avg_holding_days=round(np.mean([t.holding_days for t in trades]), 1) if trades else 0,
            expectancy=round(expectancy, 2),
            equity_curve=eq.tolist(),
            drawdown_curve=dd.tolist(),
            trades=[t.__dict__ for t in trades],
            monthly_returns=monthly,
            start_date=dates[0] if dates else "",
            end_date=dates[-1] if dates else "",
            trading_days=n_days,
            capital=round(eq[-1], 2),
        )


class OptionsBacktester:
    """
    Backtest naked option selling signals (Aether-style).

    Simplified approach: simulates premium decay based on VIX/IV and
    directional movement, without needing actual option chain history.

    For each bar:
      1. Check macro score (simulated from quant features)
      2. If BULLISH → simulate SELL PE (premium decays if market rises)
      3. If BEARISH → simulate SELL CE (premium decays if market falls)
      4. Premium evolves: premium_t = max(0, premium_0 - theta_daily * days + delta * |move|)
    """

    def __init__(
        self,
        capital: float = BACKTEST_START_CAPITAL,
        risk_per_trade: float = 0.02,
        sl_premium_mult: float = 2.0,
        target_decay_pct: float = 0.70,
        max_dte: int = 7,
        lot_size: int = 25,
        bull_threshold: float = 62,
        bear_threshold: float = 38,
    ):
        self.capital = capital
        self.risk_per_trade = risk_per_trade
        self.sl_mult = sl_premium_mult
        self.target_decay = target_decay_pct
        self.max_dte = max_dte
        self.lot_size = lot_size
        self.bull_threshold = bull_threshold
        self.bear_threshold = bear_threshold
        self.extractor = QuantFeatureExtractor()

    def run(self, df: pd.DataFrame, symbol: str = "NIFTY", lookback: int = 100, verbose: bool = False) -> BacktestResult:
        prices = df["Close"].values
        volumes = df["Volume"].values if "Volume" in df.columns else None
        dates = df.index.strftime("%Y-%m-%d").tolist() if hasattr(df.index, "strftime") else [str(i) for i in range(len(df))]
        n = len(prices)

        capital = self.capital
        equity = [capital]
        trades = []
        position = None

        for i in range(lookback, n):
            price = prices[i]
            date = dates[i]

            window = prices[max(0, i - lookback):i + 1]
            window_v = volumes[max(0, i - lookback):i + 1] if volumes is not None else None
            features = self.extractor.extract_all(window, window_v)
            score = features.get("composite_score", {}).get("score", 50)
            vol = features.get("volatility", {}).get("realized_vol", 0.2)

            # Manage existing position
            if position is not None:
                days_held = i - position["entry_idx"]
                move_pct = (price / position["spot_at_entry"] - 1)

                # Simulate premium evolution
                theta = position["entry_premium"] / self.max_dte  # Daily decay
                if position["direction"] == "PE":
                    adverse_move = max(0, -move_pct) * position["spot_at_entry"] * 0.5
                else:
                    adverse_move = max(0, move_pct) * position["spot_at_entry"] * 0.5

                current_premium = max(0, position["entry_premium"] - theta * days_held + adverse_move)
                sl_premium = position["entry_premium"] * self.sl_mult
                tp_premium = position["entry_premium"] * (1 - self.target_decay)

                if current_premium >= sl_premium:
                    pnl = -(current_premium - position["entry_premium"]) * position["lots"] * self.lot_size
                    trade = Trade(position["entry_date"], date, symbol, f"SELL_{position['direction']}", position["entry_premium"], current_premium,
                                  position["lots"], round(pnl, 2), round(pnl / capital * 100, 2), 40, score, days_held, "STOPLOSS")
                    trades.append(trade)
                    capital += pnl - 40
                    position = None
                elif current_premium <= tp_premium or days_held >= self.max_dte:
                    pnl = (position["entry_premium"] - current_premium) * position["lots"] * self.lot_size
                    reason = "TARGET" if current_premium <= tp_premium else "EXPIRY"
                    trade = Trade(position["entry_date"], date, symbol, f"SELL_{position['direction']}", position["entry_premium"], current_premium,
                                  position["lots"], round(pnl, 2), round(pnl / capital * 100, 2), 40, score, days_held, reason)
                    trades.append(trade)
                    capital += pnl - 40
                    position = None

            # New signal
            if position is None:
                est_premium = price * vol / np.sqrt(TRADING_DAYS) * 0.5  # Rough ATM premium estimate
                est_premium = max(30, est_premium)

                if score >= self.bull_threshold:
                    lots = max(1, int(capital * self.risk_per_trade / (est_premium * self.lot_size * self.sl_mult)))
                    position = {
                        "direction": "PE", "entry_premium": est_premium, "entry_date": date,
                        "entry_idx": i, "lots": lots, "spot_at_entry": price, "score": score,
                    }
                elif score <= self.bear_threshold:
                    lots = max(1, int(capital * self.risk_per_trade / (est_premium * self.lot_size * self.sl_mult)))
                    position = {
                        "direction": "CE", "entry_premium": est_premium, "entry_date": date,
                        "entry_idx": i, "lots": lots, "spot_at_entry": price, "score": score,
                    }

            equity.append(capital)

        # Close remaining
        if position is not None:
            pnl = position["entry_premium"] * 0.3 * position["lots"] * self.lot_size
            trade = Trade(position["entry_date"], dates[-1], symbol, f"SELL_{position['direction']}",
                          position["entry_premium"], position["entry_premium"] * 0.7, position["lots"],
                          round(pnl, 2), round(pnl / capital * 100, 2), 40, 50, n - 1 - position["entry_idx"], "END")
            trades.append(trade)
            capital += pnl - 40
            equity[-1] = capital

        bt = SpotBacktester()
        return bt._compute_results(equity, trades, dates[lookback:], symbol)


def print_backtest_report(result: BacktestResult, title: str = "Backtest Report"):
    """Pretty-print backtest results."""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"  {result.start_date} → {result.end_date} ({result.trading_days} days)")
    print(f"{'=' * 60}")
    print(f"\n  ── Performance ──")
    print(f"  Total Return:     {result.total_return_pct:+.2f}%")
    print(f"  Annualized:       {result.annualized_return_pct:+.2f}%")
    print(f"  Sharpe Ratio:     {result.sharpe_ratio:.2f}")
    print(f"  Sortino Ratio:    {result.sortino_ratio:.2f}")
    print(f"  Max Drawdown:     {result.max_drawdown_pct:.2f}%")
    print(f"  Calmar Ratio:     {result.calmar_ratio:.2f}")
    print(f"  Final Capital:    ₹{result.capital:,.0f}")
    print(f"\n  ── Trades ──")
    print(f"  Total Trades:     {result.total_trades}")
    print(f"  Win Rate:         {result.win_rate_pct:.1f}%")
    print(f"  Profit Factor:    {result.profit_factor:.2f}")
    print(f"  Avg Trade P&L:    ₹{result.avg_trade_pnl:+,.0f}")
    print(f"  Avg Winner:       ₹{result.avg_winner:+,.0f}")
    print(f"  Avg Loser:        ₹{result.avg_loser:+,.0f}")
    print(f"  Max Win:          ₹{result.max_win:+,.0f}")
    print(f"  Max Loss:         ₹{result.max_loss:+,.0f}")
    print(f"  Avg Hold Days:    {result.avg_holding_days:.1f}")
    print(f"  Expectancy:       ₹{result.expectancy:+,.0f}")

    if result.monthly_returns:
        print(f"\n  ── Monthly Returns ──")
        for month, ret in sorted(result.monthly_returns.items())[-12:]:
            bar = "█" * int(abs(ret) / 0.5)
            print(f"  {month}  {ret:+6.2f}%  {'▲' if ret > 0 else '▼'} {bar}")

    print(f"\n{'=' * 60}")


def run_backtest_cli():
    """CLI entrypoint for running backtests."""
    import yfinance as yf

    print("Downloading NIFTY 50 data for backtest...")
    df = yf.download("^NSEI", period="2y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if not df.empty:
        print("\n🔄 Running Spot Backtest...")
        spot_bt = SpotBacktester(capital=1_000_000, risk_per_trade=0.02, bull_threshold=60, bear_threshold=40)
        spot_result = spot_bt.run(df, "NIFTY", lookback=100, verbose=False)
        print_backtest_report(spot_result, "NIFTY Spot Backtest (Quant Composite Signal)")

        print("\n🔄 Running Options Backtest...")
        opt_bt = OptionsBacktester(capital=500_000, risk_per_trade=0.02, bull_threshold=60, bear_threshold=40)
        opt_result = opt_bt.run(df, "NIFTY", lookback=100, verbose=False)
        print_backtest_report(opt_result, "NIFTY Options Backtest (Naked Selling Simulation)")
    else:
        print("Failed to download data.")


if __name__ == "__main__":
    run_backtest_cli()
