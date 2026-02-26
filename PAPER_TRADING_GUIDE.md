# MIME Paper Trading — Setup & Operations Guide

## What This Does

Runs the v4.0 A2C-Primary pipeline against **live market data** with virtual capital (₹10L) for 30 days before committing real money. Every signal, entry, exit, and P&L is logged and tracked.

## Files Added

| File | Purpose |
|---|---|
| `paper_trader.py` | Core engine — position tracking, exits, P&L, state persistence |
| `paper_scheduler.py` | APScheduler — runs scans at 09:30 / 15:20 / 15:45 IST Mon-Fri |
| `main.py` | Updated v3.1 — 7 new `/paper/*` endpoints + scheduler startup |
| `requirements.txt` | Added `apscheduler>=3.10`, `pyarrow` |

## Setup (2 Minutes)

```bash
# 1. Install new dependencies
pip install apscheduler pyarrow

# 2. Copy the 3 new/updated files into your repo root
cp paper_trader.py paper_scheduler.py main.py /path/to/MainClaude/

# 3. Set Telegram alerts (optional but recommended)
export TELEGRAM_TOKEN="your-bot-token"
export TELEGRAM_CHAT_ID="your-chat-id"

# 4. Start the server
python main.py
```

That's it. The scheduler auto-starts when the server boots.

## Daily Operation

### Automatic Mode (Default)
The scheduler handles everything:

| Time (IST) | Action |
|---|---|
| **09:30** | Morning scan — exit checks + new signal generation + entries |
| **15:20** | EOD check — final exit sweep before market close |
| **15:45** | Daily summary — Telegram alert with P&L and positions |

### Manual Mode
If you prefer to control timing, or the scheduler isn't installed:

```bash
# Start paper trading session
curl -X POST http://localhost:8000/paper/start

# Trigger a scan manually (same as 09:30 auto-scan)
curl -X POST http://localhost:8000/paper/scan

# Check current status
curl http://localhost:8000/paper/status

# View all closed trades
curl http://localhost:8000/paper/trades

# Send daily summary to Telegram
curl -X POST http://localhost:8000/paper/summary

# Pause (state preserved)
curl -X POST http://localhost:8000/paper/stop

# Nuclear reset (deletes all data)
curl -X POST "http://localhost:8000/paper/reset?confirm=yes"
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/paper/status` | Full dashboard — capital, positions, P&L, win rate, drawdown |
| `POST` | `/paper/start` | Start paper trading session |
| `POST` | `/paper/stop` | Pause session (state preserved on disk) |
| `POST` | `/paper/scan` | Manual signal scan + trade execution |
| `GET` | `/paper/trades` | All closed trades with P&L |
| `POST` | `/paper/summary` | Send Telegram summary + return status |
| `POST` | `/paper/reset?confirm=yes` | Delete all paper trading data |

## What Gets Tracked

### Per Trade
- Symbol, sector, entry/exit price, shares, notional
- P&L (absolute + percentage), exit reason (SL/TP/MAXHOLD)
- Entry confidence, hold duration, filters applied

### Portfolio Level
- Capital curve (initial → current → peak)
- Realized + unrealized P&L
- Win rate, profit factor, average win/loss
- Max drawdown, DD recovery state
- Sector exposure breakdown
- Ramp-up stage progression

### Persistence
All state survives server restarts:
- `paper_trading_data/state.json` — full state snapshot
- `paper_trading_data/trades.parquet` — trade journal
- `paper_trading_data/equity_curve.parquet` — daily equity curve
- `paper_trading_data/daily_log.json` — scan summaries

## Risk Controls Active

All v4.0 risk controls are enforced during paper trading:

- **Drawdown Recovery**: Halts at 20% DD, resumes at 12% with reduced sizing
- **Sector Limits**: Max 3 positions per sector, 40% correlated exposure cap
- **Position Ramp-Up**: Starts at 5 max positions → 10 → 15 as win rate proves out
- **ATR-Based Stops**: 2× ATR stop loss, 2:1 reward-to-risk take profit
- **Max Hold**: 30 days per position
- **Slippage**: 5 bps applied to both entry and exit

## 30-Day Success Criteria

Before going live, validate these benchmarks:

| Metric | Target | Backtest v4.0 |
|---|---|---|
| Win Rate | > 45% | 50.5% |
| Profit Factor | > 1.3 | 1.78 |
| Max Drawdown | < 15% | 15% |
| Sharpe (annualized) | > 0.3 | 0.56 |
| Total Trades | > 15 | ~28/month |

### Go / No-Go Decision
- **GO**: All metrics within 20% of backtest targets → deploy live
- **ADJUST**: Win rate 40-45% or PF 1.0-1.3 → tune thresholds, extend to 60 days
- **NO-GO**: Win rate < 40% or PF < 1.0 → A2C model needs retraining on fresh data

## Telegram Alert Examples

**Morning Scan:**
```
📊 Paper Trading Daily Scan
Date: 2026-02-26

🟢 2 New Entries:
  RELIANCE @ ₹2,845 (62% conf)
  INFY @ ₹1,720 (58% conf)

🔴 1 Exit:
  ✅ HDFCBANK ₹+12,400 (TARGET)

💰 Capital: ₹10,12,400
📈 Total P&L: ₹+12,400
📊 Open: 3 | Closed: 1
```

**Daily Summary:**
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 Paper Trading — Day 5/30
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
💰 Capital: ₹10,24,800 (+2.5%)
📊 Realized: ₹+18,200
📊 Unrealized: ₹+6,600

📈 Trades: 4 (W: 3 L: 1)
🎯 Win Rate: 75.0%
⚖️ Profit Factor: 2.41

📦 Open Positions: 3/5
  🟢 RELIANCE ₹+4,200 (Day 3)
  🟢 INFY ₹+3,100 (Day 2)
  🔴 TATASTEEL ₹-700 (Day 1)
```
