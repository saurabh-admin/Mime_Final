"""
╔══════════════════════════════════════════════════════════════╗
║  MIME Trading System — Central Configuration                ║
║  All constants, symbols, risk parameters in one place       ║
╚══════════════════════════════════════════════════════════════╝
"""
import os

# ── Symbol Universe ──────────────────────────────────────────
NIFTY50_STOCKS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "HINDUNILVR.NS",
    "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "LT.NS",
    "ULTRACEMCO.NS", "BAJFINANCE.NS", "AXISBANK.NS", "SUNPHARMA.NS", "M&M.NS",
    "HCLTECH.NS", "MARUTI.NS", "TCS.NS", "ONGC.NS", "NTPC.NS",
    "POWERGRID.NS", "TITAN.NS", "WIPRO.NS", "ASIANPAINT.NS", "ADANIENT.NS",
    "ADANIPORTS.NS", "APOLLOHOSP.NS", "BAJAJ-AUTO.NS", "BPCL.NS", "BRITANNIA.NS",
    "CIPLA.NS", "COALINDIA.NS", "DIVISLAB.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "GRASIM.NS", "HDFCLIFE.NS", "HEROMOTOCO.NS", "HINDALCO.NS", "ICICIPRULI.NS",
    "IOC.NS", "JSWSTEEL.NS", "LTIM.NS", "SBILIFE.NS", "SHRIRAMFIN.NS",
    "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "TECHM.NS", "TRENT.NS",
]

INDICES = ["^NSEI", "^NSEBANK", "^BSESN"]
ALL_SYMBOLS = NIFTY50_STOCKS + INDICES

YF_INDEX_MAP = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
}

# ── Risk Parameters ──────────────────────────────────────────
INITIAL_CAPITAL = 1_000_000
MAX_RISK_PER_TRADE = 0.02
MAX_DAILY_RISK = 0.05
MAX_OPEN_POSITIONS = 15
RISK_FREE_RATE = 0.07
TRADING_DAYS = 252

# ── Drawdown Recovery ────────────────────────────────────────
MAX_DRAWDOWN_HALT = 0.20       # Halt new trades when DD exceeds 20%
DD_RECOVERY_RESUME = 0.12      # Resume trading when DD recovers below 12%
DD_RECOVERY_RAMPUP = True      # Use reduced sizing when resuming after DD halt

# ── Sector Concentration ─────────────────────────────────────
MAX_POSITIONS_PER_SECTOR = 3   # Max concurrent positions in any one sector
MAX_CORRELATED_EXPOSURE = 0.40 # Max portfolio % in correlated sectors (e.g., BANKING+NBFC+INSURANCE)

# ── Position Ramp-Up ─────────────────────────────────────────
RAMPUP_INITIAL_MAX_POS = 5     # Start with max 5 positions
RAMPUP_THRESHOLD_TRADES = 15   # After 15 profitable trades, increase
RAMPUP_FULL_MAX_POS = 15       # Full capacity after ramp-up
RAMPUP_MIN_WIN_RATE = 0.30     # Need at least 30% win rate to ramp up

# ── FII / India-Specific Macro ───────────────────────────────
FII_STRESS_THRESHOLD = -5000   # FII net selling > Rs.5000 Cr/day = stress
FII_SEVERE_THRESHOLD = -10000  # FII net selling > Rs.10000 Cr/day = severe
USDINR_SPIKE_THRESHOLD = 0.008 # 0.8% daily INR depreciation = stress

LOT_SIZES = {"NIFTY": 25, "BANKNIFTY": 15, "FINNIFTY": 25, "MIDCPNIFTY": 50}
MARGIN_PER_LOT = {"NIFTY": 100_000, "BANKNIFTY": 120_000, "FINNIFTY": 80_000}

# ── Signal Thresholds ────────────────────────────────────────
DEFAULT_BULLISH_THRESHOLD = 65.0
DEFAULT_BEARISH_THRESHOLD = 45.0
MIN_SIGNAL_CONFIDENCE = 0.60

# ── Quant Engine Defaults ────────────────────────────────────
GARCH_WINDOW = 252
HMM_STATES = 3
HURST_MIN_LAGS = 20
EVT_THRESHOLD_PERCENTILE = 95

# ── Data / Cache ─────────────────────────────────────────────
DATA_CACHE_DIR = "data_cache"
CACHE_EXPIRY_MINUTES = 15

# ── Backtester ───────────────────────────────────────────────
BACKTEST_COMMISSION_PER_LOT = 20
BACKTEST_SLIPPAGE_BPS = 5
BACKTEST_START_CAPITAL = 1_000_000

# ── Alerts ───────────────────────────────────────────────────
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
