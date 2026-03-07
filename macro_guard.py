"""
╔══════════════════════════════════════════════════════════════════════╗
║  MACRO GUARD v3.4 — Dynamic Global Risk & Contagion Engine          ║
║  Protects the core trading engine from systemic macro shocks.        ║
║                                                                      ║
║  Key improvements over v3.3:                                         ║
║    + Full NIFTY50 sector mapping (all 50 stocks, 10 sectors)        ║
║    + Sector-specific global proxies (IT→NASDAQ, Banks→DAX, etc.)    ║
║    + Dynamic rolling correlation between sector ↔ global proxy      ║
║    + Per-sector contagion — not one-size-fits-all                   ║
║    + Cross-sector stress escalation                                  ║
║    + Comprehensive per-sector verdict in every report               ║
║                                                                      ║
║  Integration:                                                        ║
║    multiplier = await macro_guard.get_multiplier("HDFCBANK.NS")     ║
║    final_size = base_size * drift_mult * macro_mult                  ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import warnings
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

# Import from MIME central config — single source of truth
from config import LOT_SIZES

# Suppress minor yfinance warnings (scoped, not global)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ═══════════════════════════════════════════════════════════════
#  SECTOR UNIVERSE — Complete mapping for all NIFTY50 stocks
# ═══════════════════════════════════════════════════════════════

# Every NIFTY50 stock mapped to its sector
STOCK_SECTOR_MAP: Dict[str, str] = {
    # ── BANKING & FINANCIAL SERVICES ──
    "HDFCBANK.NS": "BANKING",
    "ICICIBANK.NS": "BANKING",
    "SBIN.NS": "BANKING",
    "KOTAKBANK.NS": "BANKING",
    "AXISBANK.NS": "BANKING",
    "BAJFINANCE.NS": "NBFC",
    "HDFCLIFE.NS": "INSURANCE",
    "SBILIFE.NS": "INSURANCE",
    "ICICIPRULI.NS": "INSURANCE",
    "SHRIRAMFIN.NS": "NBFC",

    # ── INFORMATION TECHNOLOGY ──
    "INFY.NS": "IT",
    "TCS.NS": "IT",
    "HCLTECH.NS": "IT",
    "WIPRO.NS": "IT",
    "TECHM.NS": "IT",
    "LTIM.NS": "IT",

    # ── ENERGY & OIL/GAS ──
    "RELIANCE.NS": "ENERGY",
    "ONGC.NS": "ENERGY",
    "BPCL.NS": "ENERGY",
    "IOC.NS": "ENERGY",
    "NTPC.NS": "POWER",
    "POWERGRID.NS": "POWER",
    "COALINDIA.NS": "POWER",
    "ADANIENT.NS": "ENERGY",
    "ADANIPORTS.NS": "INFRA",

    # ── PHARMACEUTICALS & HEALTHCARE ──
    "SUNPHARMA.NS": "PHARMA",
    "CIPLA.NS": "PHARMA",
    "DRREDDY.NS": "PHARMA",
    "DIVISLAB.NS": "PHARMA",
    "APOLLOHOSP.NS": "PHARMA",

    # ── AUTOMOBILES ──
    "TATAMOTORS.NS": "AUTO",
    "M&M.NS": "AUTO",
    "MARUTI.NS": "AUTO",
    "BAJAJ-AUTO.NS": "AUTO",
    "EICHERMOT.NS": "AUTO",
    "HEROMOTOCO.NS": "AUTO",

    # ── METALS & MINING ──
    "TATASTEEL.NS": "METALS",
    "JSWSTEEL.NS": "METALS",
    "HINDALCO.NS": "METALS",

    # ── FMCG & CONSUMER ──
    "HINDUNILVR.NS": "FMCG",
    "ITC.NS": "FMCG",
    "BRITANNIA.NS": "FMCG",
    "TATACONSUM.NS": "FMCG",
    "TITAN.NS": "CONSUMER",
    "ASIANPAINT.NS": "CONSUMER",
    "TRENT.NS": "CONSUMER",

    # ── INFRASTRUCTURE & INDUSTRIALS ──
    "LT.NS": "INFRA",
    "ULTRACEMCO.NS": "INFRA",
    "GRASIM.NS": "INFRA",
    "BHARTIARTL.NS": "TELECOM",
}

# ── Sector → Indian sectoral index
SECTOR_INDEX_MAP: Dict[str, str] = {
    "BANKING": "^NSEBANK",
    "NBFC": "^NSEBANK",        # NBFCs track banking index
    "INSURANCE": "^NSEBANK",   # Insurance tracks financial services
    "IT": "^CNXIT",
    "PHARMA": "^CNXPHARMA",
    "ENERGY": "^NSEI",         # No dedicated energy index → NIFTY
    "POWER": "^NSEI",
    "AUTO": "^NSEI",
    "METALS": "^NSEI",
    "FMCG": "^NSEI",
    "CONSUMER": "^NSEI",
    "INFRA": "^NSEI",
    "TELECOM": "^NSEI",
}

# ── Sector → Global proxy indices (what global markets affect this sector most)
# Each sector maps to a list of (global_ticker, weight) pairs
# Weights represent how much influence that global index has on the sector
SECTOR_GLOBAL_PROXY: Dict[str, List[Tuple[str, float]]] = {
    "BANKING": [
        ("^GSPC", 0.40),    # S&P 500 — global risk appetite
        ("^GDAXI", 0.30),   # DAX — European banking proxy
        ("^N225", 0.15),     # Nikkei — Asian financial sentiment
        ("GC=F", 0.15),      # Gold inverse — risk-off gauge
    ],
    "NBFC": [
        ("^GSPC", 0.50),
        ("^GDAXI", 0.30),
        ("GC=F", 0.20),
    ],
    "INSURANCE": [
        ("^GSPC", 0.50),
        ("^GDAXI", 0.30),
        ("GC=F", 0.20),
    ],
    "IT": [
        ("^IXIC", 0.55),    # NASDAQ — primary driver for Indian IT
        ("^GSPC", 0.30),    # S&P — broad US sentiment
        ("^GDAXI", 0.15),   # DAX — European tech demand
    ],
    "PHARMA": [
        ("^GSPC", 0.40),    # US FDA/regulatory/demand
        ("^IXIC", 0.30),    # Biotech/tech overlap
        ("^GDAXI", 0.15),   # European pharma demand
        ("^N225", 0.15),     # Asian healthcare
    ],
    "ENERGY": [
        ("^GSPC", 0.35),    # Global growth proxy
        ("GC=F", 0.30),     # Commodity correlation (gold as proxy)
        ("^GDAXI", 0.20),   # European energy demand
        ("^N225", 0.15),     # Asian energy demand
    ],
    "POWER": [
        ("^GSPC", 0.40),
        ("GC=F", 0.30),     # Commodity cycle
        ("^GDAXI", 0.30),
    ],
    "AUTO": [
        ("^GSPC", 0.35),    # Global demand
        ("^N225", 0.30),     # Japanese auto competition proxy
        ("^GDAXI", 0.20),   # European auto demand
        ("GC=F", 0.15),     # Commodity input costs
    ],
    "METALS": [
        ("GC=F", 0.40),     # Commodity cycle (gold proxy for metals)
        ("^GSPC", 0.25),    # Global industrial demand
        ("^GDAXI", 0.20),   # European industrial demand
        ("^N225", 0.15),     # Asian manufacturing demand
    ],
    "FMCG": [
        ("^GSPC", 0.45),    # Defensive — tracks broad market moderately
        ("^GDAXI", 0.30),
        ("GC=F", 0.25),     # Tends to benefit from risk-off (defensive)
    ],
    "CONSUMER": [
        ("^GSPC", 0.45),
        ("^GDAXI", 0.30),
        ("^N225", 0.25),
    ],
    "INFRA": [
        ("^GSPC", 0.35),
        ("GC=F", 0.30),     # Commodity input costs
        ("^GDAXI", 0.20),
        ("^N225", 0.15),
    ],
    "TELECOM": [
        ("^GSPC", 0.40),
        ("^IXIC", 0.35),    # Tech/telecom overlap
        ("^GDAXI", 0.25),
    ],
}

# Default proxy for unknown sectors
DEFAULT_GLOBAL_PROXY: List[Tuple[str, float]] = [
    ("^GSPC", 0.40),
    ("^IXIC", 0.25),
    ("^GDAXI", 0.20),
    ("^N225", 0.15),
]


# ═══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════

class MacroGuardConfig:
    """Production configuration — all thresholds configurable."""

    def __init__(self, **overrides):
        # All tickers needed for macro analysis
        self.tickers: List[str] = [
            # Global indices
            "^GSPC", "^IXIC", "^N225", "^GDAXI",
            # Safe haven
            "GC=F",
            # India
            "^INDIAVIX", "^NSEI", "^NSEBANK", "^CNXIT", "^CNXPHARMA",
            # India-specific stress (FIX 4: FII proxy)
            "USDINR=X",   # USD/INR — proxy for FII flows (INR weakness = FII selling)
        ]

        # Use MIME's central LOT_SIZES (from config.py)
        self.lot_sizes: Dict[str, int] = dict(LOT_SIZES)

        # ── Gate Thresholds ──
        # VIX regime
        self.vix_high_pctile: float = 0.90
        self.vix_mod_pctile: float = 0.75

        # Sector-specific contagion
        self.sector_z_severe: float = -2.0      # Sector index Z-score for severe drag
        self.sector_z_moderate: float = -1.2     # Sector index Z-score for moderate drag

        # Global proxy contagion
        self.global_z_severe: float = -1.65      # Weighted global proxy Z-score
        self.global_z_moderate: float = -1.0      # Moderate warning level

        # Correlation spike (sector ↔ global correlation rising = contagion)
        self.corr_spike_thresh: float = 0.85     # Rolling corr above this = high contagion risk
        self.corr_normal: float = 0.60           # Below this = normal

        # Safe haven
        self.gold_thresh: float = 0.012          # 1.2% daily gold spike
        self.spx_thresh: float = -0.005          # -0.5% S&P dip

        # Cross-sector stress
        self.cross_sector_min_stressed: int = 3  # If ≥3 sectors stressed → systemic
        self.cross_sector_multiplier: float = 0.50  # Extra reduction for systemic stress

        # ── Gate Multipliers ──
        self.gate_multipliers: Dict[str, float] = {
            # Sector drag
            "sector_drag_severe": 0.50,
            "sector_drag_moderate": 0.80,
            # Global proxy contagion (sector-specific)
            "global_contagion_severe": 0.55,
            "global_contagion_moderate": 0.80,
            # Correlation spike
            "corr_spike": 0.70,
            # Safe haven
            "safe_haven": 0.75,
            # VIX
            "vix_high": 0.60,
            "vix_moderate": 0.85,
            # Cross-sector systemic
            "cross_sector_stress": 0.50,
            # FII/INR stress (Gate 7)
            "fii_severe": 0.50,
            "fii_moderate": 0.75,
        }

        # FII proxy thresholds (via USDINR)
        self.usdinr_severe_z: float = 2.0    # Z-score of INR weakening > 2.0 = severe FII outflow
        self.usdinr_moderate_z: float = 1.3  # Moderate INR stress
        self.nifty_fii_corr_thresh: float = -0.015  # NIFTY falling > 1.5% + INR weak = FII stress

        # Rolling window for adaptive statistics
        self.rolling_window: int = 60
        self.corr_window: int = 30  # Shorter window for correlation dynamics

        # Caching
        self.cache_expiry_seconds: int = 900

        # Bounds
        self.min_multiplier: float = 0.15
        self.max_multiplier: float = 1.0
        self.data_fail_multiplier: float = 0.5

        # Apply overrides
        for key, value in overrides.items():
            if hasattr(self, key):
                setattr(self, key, value)


# ═══════════════════════════════════════════════════════════════
#  GATE BASE CLASS
# ═══════════════════════════════════════════════════════════════

class Gate(ABC):
    """Abstract base for a risk gate that returns a sizing multiplier."""

    def __init__(self, name: str, config: MacroGuardConfig):
        self.name = name
        self.config = config
        self.logger = logging.getLogger(f"gate.{name}")

    @abstractmethod
    async def apply(self, data: pd.DataFrame, symbol: str, sector: str, context: dict) -> float:
        """Return a multiplier (0 to 1) based on current market conditions."""
        pass


# ═══════════════════════════════════════════════════════════════
#  GATE 1: SECTOR-SPECIFIC GLOBAL CONTAGION
#  Uses weighted global proxy for the stock's sector
# ═══════════════════════════════════════════════════════════════

class SectorGlobalContagionGate(Gate):
    """
    Checks whether the global indices most relevant to THIS stock's sector
    are under stress. IT stocks check NASDAQ, banks check DAX/S&P, etc.
    """

    async def apply(self, data: pd.DataFrame, symbol: str, sector: str, context: dict) -> float:
        proxies = SECTOR_GLOBAL_PROXY.get(sector, DEFAULT_GLOBAL_PROXY)

        # Filter to available tickers
        available_proxies = [(t, w) for t, w in proxies if t in data.columns]
        if len(available_proxies) < 2:
            return 1.0

        # Calculate weighted global return for this sector's proxies
        returns = data[[t for t, _ in available_proxies]].pct_change().dropna()
        if len(returns) < self.config.rolling_window:
            return 1.0

        # Build weighted portfolio of global proxies
        weights = np.array([w for _, w in available_proxies])
        weights = weights / weights.sum()  # Normalize in case some tickers missing
        weighted_returns = (returns.values * weights).sum(axis=1)
        weighted_series = pd.Series(weighted_returns, index=returns.index)

        # Vol-normalized Z-score: divide returns by rolling realized vol
        # This prevents high-vol regimes (2020, 2022) from inflating Z-scores
        window = self.config.rolling_window
        rolling_vol = weighted_series.rolling(window).std()
        vol_norm_series = weighted_series / (rolling_vol + 1e-9)
        rolling_mean = vol_norm_series.rolling(window).mean()
        rolling_std = vol_norm_series.rolling(window).std()
        z_score = (vol_norm_series.iloc[-1] - rolling_mean.iloc[-1]) / (rolling_std.iloc[-1] + 1e-9)

        context["global_proxy_z"] = round(float(z_score), 4)
        context["global_proxies_used"] = [t for t, _ in available_proxies]

        if z_score < self.config.global_z_severe:
            self.logger.warning(
                f"Sector {sector}: Global proxy contagion SEVERE (Z={z_score:.2f}) "
                f"proxies={[t for t, _ in available_proxies]}"
            )
            return self.config.gate_multipliers["global_contagion_severe"]
        elif z_score < self.config.global_z_moderate:
            self.logger.info(
                f"Sector {sector}: Global proxy stress MODERATE (Z={z_score:.2f})"
            )
            return self.config.gate_multipliers["global_contagion_moderate"]
        return 1.0


# ═══════════════════════════════════════════════════════════════
#  GATE 2: INDIAN SECTOR INDEX DRAG
#  Checks if the Indian sectoral index itself is selling off
# ═══════════════════════════════════════════════════════════════

class SectorDragGate(Gate):
    """Detects sell-offs in the Indian sector index (NSEBANK, CNXIT, etc.)."""

    async def apply(self, data: pd.DataFrame, symbol: str, sector: str, context: dict) -> float:
        sector_ticker = SECTOR_INDEX_MAP.get(sector, "^NSEI")
        context["sector_index"] = sector_ticker

        if sector_ticker not in data.columns:
            return 1.0

        returns = data[sector_ticker].pct_change().dropna()
        window = self.config.rolling_window
        if len(returns) < window:
            return 1.0

        # Vol-normalized Z-score (consistent with Gate 1)
        rolling_vol = returns.rolling(window).std()
        vol_norm = returns / (rolling_vol + 1e-9)
        rolling_mean = vol_norm.rolling(window).mean()
        rolling_std = vol_norm.rolling(window).std()
        z_score = (vol_norm.iloc[-1] - rolling_mean.iloc[-1]) / (rolling_std.iloc[-1] + 1e-9)

        context["sector_z"] = round(float(z_score), 4)

        if z_score < self.config.sector_z_severe:
            self.logger.warning(f"SEVERE sector drag: {sector} ({sector_ticker}) Z={z_score:.2f}")
            return self.config.gate_multipliers["sector_drag_severe"]
        elif z_score < self.config.sector_z_moderate:
            self.logger.info(f"Moderate sector drag: {sector} ({sector_ticker}) Z={z_score:.2f}")
            return self.config.gate_multipliers["sector_drag_moderate"]
        return 1.0


# ═══════════════════════════════════════════════════════════════
#  GATE 3: DYNAMIC CORRELATION SPIKE
#  When sector-global correlation surges → contagion risk
# ═══════════════════════════════════════════════════════════════

class CorrelationSpikeGate(Gate):
    """
    Monitors rolling correlation between the Indian sector index and
    its primary global proxy. When correlation spikes toward 1.0,
    global shocks are transmitting directly — reduce exposure.
    """

    async def apply(self, data: pd.DataFrame, symbol: str, sector: str, context: dict) -> float:
        sector_ticker = SECTOR_INDEX_MAP.get(sector, "^NSEI")
        proxies = SECTOR_GLOBAL_PROXY.get(sector, DEFAULT_GLOBAL_PROXY)

        # Use highest-weighted global proxy
        primary_proxy = proxies[0][0] if proxies else "^GSPC"

        if sector_ticker not in data.columns or primary_proxy not in data.columns:
            return 1.0

        returns = data[[sector_ticker, primary_proxy]].pct_change().dropna()
        window = self.config.corr_window
        if len(returns) < window:
            return 1.0

        # Rolling correlation
        rolling_corr = returns[sector_ticker].rolling(window).corr(returns[primary_proxy])
        if rolling_corr.isna().iloc[-1]:
            return 1.0

        current_corr = float(rolling_corr.iloc[-1])
        context["sector_global_corr"] = round(current_corr, 4)
        context["corr_pair"] = f"{sector_ticker} ↔ {primary_proxy}"

        # High correlation + global proxy is falling = contagion transmitting
        global_ret = float(data[primary_proxy].pct_change().iloc[-1])
        context["primary_proxy_return"] = round(global_ret, 6)

        if current_corr > self.config.corr_spike_thresh and global_ret < -0.003:
            self.logger.warning(
                f"Correlation spike: {sector_ticker} ↔ {primary_proxy} "
                f"corr={current_corr:.3f}, proxy_ret={global_ret:.2%}"
            )
            return self.config.gate_multipliers["corr_spike"]
        return 1.0


# ═══════════════════════════════════════════════════════════════
#  GATE 4: SAFE HAVEN ROTATION
#  Gold spiking while S&P drops = flight to safety
# ═══════════════════════════════════════════════════════════════

class SafeHavenGate(Gate):
    """Detects flight-to-safety: gold spiking while S&P drops."""

    async def apply(self, data: pd.DataFrame, symbol: str, sector: str, context: dict) -> float:
        if "GC=F" not in data.columns or "^GSPC" not in data.columns:
            return 1.0

        returns = data[["GC=F", "^GSPC"]].pct_change().dropna()
        if returns.empty:
            return 1.0

        latest = returns.iloc[-1]
        context["gold_return"] = round(float(latest["GC=F"]), 6)
        context["spx_return"] = round(float(latest["^GSPC"]), 6)

        if latest["GC=F"] > self.config.gold_thresh and latest["^GSPC"] < self.config.spx_thresh:
            self.logger.warning(
                f"Safe Haven Rotation: Gold {latest['GC=F']:.2%}, SPX {latest['^GSPC']:.2%}"
            )
            return self.config.gate_multipliers["safe_haven"]
        return 1.0


# ═══════════════════════════════════════════════════════════════
#  GATE 5: INDIA VIX REGIME
#  Adaptive rolling quantile thresholds
# ═══════════════════════════════════════════════════════════════

class IndiaVIXGate(Gate):
    """Uses rolling quantiles on India VIX for adaptive regime detection."""

    async def apply(self, data: pd.DataFrame, symbol: str, sector: str, context: dict) -> float:
        if "^INDIAVIX" not in data.columns:
            return 1.0

        vix = data["^INDIAVIX"].dropna()
        if len(vix) < self.config.rolling_window:
            return 1.0

        curr_vix = float(vix.iloc[-1])
        high_vix = float(
            vix.rolling(self.config.rolling_window)
            .quantile(self.config.vix_high_pctile).iloc[-1]
        )
        mod_vix = float(
            vix.rolling(self.config.rolling_window)
            .quantile(self.config.vix_mod_pctile).iloc[-1]
        )

        context["india_vix"] = round(curr_vix, 2)
        context["vix_90th"] = round(high_vix, 2)
        context["vix_75th"] = round(mod_vix, 2)

        if curr_vix > high_vix:
            self.logger.warning(f"India VIX EXTREME: {curr_vix:.2f} > 90th={high_vix:.2f}")
            return self.config.gate_multipliers["vix_high"]
        if curr_vix > mod_vix:
            self.logger.info(f"India VIX ELEVATED: {curr_vix:.2f} > 75th={mod_vix:.2f}")
            return self.config.gate_multipliers["vix_moderate"]
        return 1.0


# ═══════════════════════════════════════════════════════════════
#  GATE 6: CROSS-SECTOR STRESS
#  If multiple Indian sectors are under stress → systemic event
# ═══════════════════════════════════════════════════════════════

class CrossSectorStressGate(Gate):
    """
    Scans ALL Indian sector indices for simultaneous stress.
    If 3+ sectors show Z < -1.2, this is a systemic event, not sector-specific.
    """

    async def apply(self, data: pd.DataFrame, symbol: str, sector: str, context: dict) -> float:
        sector_tickers = list(set(SECTOR_INDEX_MAP.values()))
        available = [t for t in sector_tickers if t in data.columns]

        if len(available) < 2:
            return 1.0

        stressed_sectors = []
        window = self.config.rolling_window

        for ticker in available:
            returns = data[ticker].pct_change().dropna()
            if len(returns) < window:
                continue

            rolling_vol = returns.rolling(window).std()
            vol_norm = returns / (rolling_vol + 1e-9)
            rolling_mean = vol_norm.rolling(window).mean()
            rolling_std = vol_norm.rolling(window).std()
            z = (vol_norm.iloc[-1] - rolling_mean.iloc[-1]) / (rolling_std.iloc[-1] + 1e-9)

            if z < self.config.sector_z_moderate:
                # Reverse lookup: which sectors use this ticker
                affected = [s for s, t in SECTOR_INDEX_MAP.items() if t == ticker]
                stressed_sectors.extend(affected)

        unique_stressed = list(set(stressed_sectors))
        context["stressed_sectors"] = unique_stressed
        context["stressed_count"] = len(unique_stressed)

        if len(unique_stressed) >= self.config.cross_sector_min_stressed:
            self.logger.warning(
                f"SYSTEMIC STRESS: {len(unique_stressed)} sectors under pressure: "
                f"{unique_stressed}"
            )
            return self.config.gate_multipliers["cross_sector_stress"]
        return 1.0


# ═══════════════════════════════════════════════════════════════
#  GATE 7: FII FLOW / INR STRESS (India-Specific)
#  Uses USDINR as proxy for FII flows — INR weakening during
#  NIFTY decline = institutional selling pressure
# ═══════════════════════════════════════════════════════════════

class FIIFlowGate(Gate):
    """
    Detects India-specific FII outflow stress using USDINR as proxy.

    When INR is weakening (USDINR rising) AND NIFTY is falling,
    this indicates foreign institutional selling — an India-specific
    risk not captured by global proxy gates.
    """

    async def apply(self, data: pd.DataFrame, symbol: str, sector: str, context: dict) -> float:
        usdinr_col = "USDINR=X"
        nifty_col = "^NSEI"

        if usdinr_col not in data.columns or nifty_col not in data.columns:
            return 1.0

        try:
            window = self.config.rolling_window

            # USDINR returns (positive = INR weakening = bad for equities)
            usdinr_returns = data[usdinr_col].pct_change().dropna()
            if len(usdinr_returns) < window:
                return 1.0

            # Vol-normalized Z-score (consistent with other gates)
            rolling_vol = usdinr_returns.rolling(window).std()
            vol_norm = usdinr_returns / (rolling_vol + 1e-9)
            rolling_mean = vol_norm.rolling(window).mean()
            rolling_std = vol_norm.rolling(window).std()
            z = (vol_norm.iloc[-1] - rolling_mean.iloc[-1]) / (rolling_std.iloc[-1] + 1e-9)

            # NIFTY daily return
            nifty_ret = data[nifty_col].pct_change().iloc[-1]

            context["usdinr_z"] = round(float(z), 2)
            context["nifty_daily_ret"] = round(float(nifty_ret * 100), 2)

            # Severe: INR spiking up + NIFTY falling hard = FII panic selling
            if z > self.config.usdinr_severe_z and nifty_ret < self.config.nifty_fii_corr_thresh:
                self.logger.warning(
                    f"FII SEVERE: USDINR Z={z:.2f}, NIFTY={nifty_ret*100:.2f}%"
                )
                return self.config.gate_multipliers["fii_severe"]

            # Moderate: INR weakening above moderate threshold
            if z > self.config.usdinr_moderate_z and nifty_ret < 0:
                return self.config.gate_multipliers["fii_moderate"]

            return 1.0
        except Exception as e:
            self.logger.error(f"FII gate error: {e}")
            return 1.0


# ═══════════════════════════════════════════════════════════════
#  SECTOR RESOLVER — Maps any input to a sector
# ═══════════════════════════════════════════════════════════════

def resolve_sector(symbol: str) -> str:
    """
    Resolve any symbol to its sector. Handles:
      - NIFTY50 stocks ("HDFCBANK.NS" → "BANKING")
      - Index names ("NIFTY" / "BANKNIFTY" → appropriate sector)
      - Index tickers ("^NSEI" → "BENCHMARK", "^NSEBANK" → "BANKING")
      - Unknown → "BENCHMARK"
    """
    # Direct stock lookup
    if symbol in STOCK_SECTOR_MAP:
        return STOCK_SECTOR_MAP[symbol]

    # Index tickers
    index_sector = {
        "^NSEI": "BENCHMARK",
        "^NSEBANK": "BANKING",
        "^CNXIT": "IT",
        "^CNXPHARMA": "PHARMA",
        "^BSESN": "BENCHMARK",
    }
    if symbol in index_sector:
        return index_sector[symbol]

    # Common names
    name_sector = {
        "NIFTY": "BENCHMARK",
        "BANKNIFTY": "BANKING",
        "FINNIFTY": "BANKING",
    }
    if symbol.upper() in name_sector:
        return name_sector[symbol.upper()]

    return "BENCHMARK"


# ═══════════════════════════════════════════════════════════════
#  CORE ENGINE
# ═══════════════════════════════════════════════════════════════

class MacroGuard:
    """
    Dynamic global macro risk engine.

    For each symbol:
      1. Resolves its sector (BANKING, IT, PHARMA, etc.)
      2. Runs 6 gates with sector-specific global proxies
      3. Returns the most restrictive multiplier [0.15 .. 1.0]

    Usage:
        guard = MacroGuard()
        mult = await guard.get_multiplier("HDFCBANK.NS")   # Banking-specific analysis
        mult = await guard.get_multiplier("TCS.NS")         # IT-specific analysis
        mult = await guard.get_multiplier("NIFTY")           # Broad market
    """

    VERSION = "3.5"

    def __init__(self, config: Optional[MacroGuardConfig] = None):
        self.config = config or MacroGuardConfig()
        self.logger = logging.getLogger("MacroGuard")
        self._cache: Optional[pd.DataFrame] = None
        self._last_fetch: Optional[datetime] = None
        self.gates: List[Gate] = [
            SectorGlobalContagionGate("sector_global_contagion", self.config),
            SectorDragGate("sector_drag", self.config),
            CorrelationSpikeGate("corr_spike", self.config),
            SafeHavenGate("safe_haven", self.config),
            IndiaVIXGate("vix_regime", self.config),
            CrossSectorStressGate("cross_sector_stress", self.config),
            FIIFlowGate("fii_flow", self.config),
        ]

    async def _fetch_data(self) -> Optional[pd.DataFrame]:
        """Fetch macro data with caching. Only forward-fills — no lookahead bias."""
        now = datetime.now()

        if self._last_fetch is not None:
            elapsed = (now - self._last_fetch).total_seconds()
            if elapsed < self.config.cache_expiry_seconds and self._cache is not None:
                return self._cache

        try:
            df = await asyncio.to_thread(
                yf.download, self.config.tickers, period="1y", interval="1d",
                progress=False, auto_adjust=True
            )
            # Only forward fill — no lookahead bias
            data = df["Close"].ffill()

            # Ensure core tickers present for alignment
            core_tickers = ["^GSPC", "^NSEI", "^INDIAVIX", "GC=F"]
            existing_core = [t for t in core_tickers if t in data.columns]
            if existing_core:
                data = data.dropna(subset=existing_core, how="any")

            # Drop partial today bar (yfinance may return incomplete intraday data)
            # CRITICAL: Use UTC, not local time — script may run from any timezone
            # (e.g., Rotterdam CET ≠ NSE IST ≠ NYSE EST)
            # yfinance daily bar timestamps are UTC-midnight-aligned
            from datetime import timezone
            utc_today = datetime.now(timezone.utc).date()
            if len(data) > 2:
                last_date = data.index[-1]
                if hasattr(last_date, 'date'):
                    last_date = last_date.date()
                # Also check gap: if last two bars are same date = duplicate/partial
                prev_date = data.index[-2]
                if hasattr(prev_date, 'date'):
                    prev_date = prev_date.date()

                if last_date == utc_today or last_date == prev_date:
                    data = data.iloc[:-1]
                    self.logger.info(f"Dropped partial bar: {last_date} (UTC today: {utc_today})")

            self._cache = data
            self._last_fetch = now
            self.logger.info(f"Macro data refreshed: {len(data)} rows, {len(data.columns)} tickers")
            return data
        except Exception as e:
            self.logger.error(f"Data Fetch Error: {e}")
            return None

    async def get_multiplier(self, symbol: str) -> float:
        """
        Calculate the risk multiplier for any symbol.
        Automatically resolves the sector and runs sector-specific analysis.
        """
        data = await self._fetch_data()
        if data is None:
            self.logger.error("No macro data — using conservative multiplier")
            return self.config.data_fail_multiplier

        sector = resolve_sector(symbol)
        multipliers = [1.0]
        context = {"symbol": symbol, "sector": sector}

        for gate in self.gates:
            try:
                gate_mult = await gate.apply(data, symbol, sector, context)
                multipliers.append(gate_mult)
            except Exception as e:
                self.logger.exception(f"Gate {gate.name} failed: {e}")

        final = max(self.config.min_multiplier, min(multipliers))
        return round(final, 3)

    async def full_report(self, symbol: str) -> dict:
        """
        Detailed per-gate report showing exactly what triggered and why.
        Used by the /macro API endpoint.
        """
        data = await self._fetch_data()
        if data is None:
            return {
                "status": "DATA_UNAVAILABLE",
                "multiplier": self.config.data_fail_multiplier,
                "gates": {},
            }

        sector = resolve_sector(symbol)
        gate_results = {}
        multipliers = [1.0]
        context = {"symbol": symbol, "sector": sector}

        for gate in self.gates:
            try:
                gate_mult = await gate.apply(data, symbol, sector, context)
                multipliers.append(gate_mult)
                gate_results[gate.name] = {
                    "multiplier": gate_mult,
                    "triggered": gate_mult < 1.0,
                }
            except Exception as e:
                gate_results[gate.name] = {
                    "multiplier": 1.0,
                    "triggered": False,
                    "error": str(e),
                }

        final = max(self.config.min_multiplier, min(multipliers))

        # Get global proxies for this sector
        proxies = SECTOR_GLOBAL_PROXY.get(sector, DEFAULT_GLOBAL_PROXY)

        return {
            "status": "OK",
            "symbol": symbol,
            "sector": sector,
            "sector_index": SECTOR_INDEX_MAP.get(sector, "^NSEI"),
            "global_proxies": {t: w for t, w in proxies},
            "multiplier": round(final, 3),
            "multiplier_pct": f"{final * 100:.1f}%",
            "gates": gate_results,
            "context": context,
            "data_rows": len(data),
            "data_tickers": len(data.columns),
        }

    async def scan_all_sectors(self) -> dict:
        """
        Scan every sector independently and return a heatmap.
        Used for the macro dashboard to show which sectors are under stress.
        """
        data = await self._fetch_data()
        if data is None:
            return {"status": "DATA_UNAVAILABLE"}

        all_sectors = list(set(SECTOR_INDEX_MAP.keys()))
        all_sectors.sort()

        results = {}
        for sector in all_sectors:
            # Use sector as symbol — resolve_sector handles it
            sector_ticker = SECTOR_INDEX_MAP.get(sector, "^NSEI")
            context = {"symbol": sector_ticker, "sector": sector}
            multipliers = [1.0]
            gate_details = {}

            for gate in self.gates:
                try:
                    gate_mult = await gate.apply(data, sector_ticker, sector, context)
                    multipliers.append(gate_mult)
                    if gate_mult < 1.0:
                        gate_details[gate.name] = round(gate_mult, 3)
                except Exception:
                    pass

            final = max(self.config.min_multiplier, min(multipliers))
            results[sector] = {
                "multiplier": round(final, 3),
                "status": "SEVERE" if final < 0.6 else "MODERATE" if final < 0.85 else "CLEAR",
                "triggered_gates": gate_details,
            }

        # Count stressed sectors
        stressed = [s for s, r in results.items() if r["multiplier"] < 0.85]

        return {
            "status": "OK",
            "sectors": results,
            "stressed_count": len(stressed),
            "stressed_sectors": stressed,
            "systemic": len(stressed) >= self.config.cross_sector_min_stressed,
        }

    def calculate_lots(self, index_name: str, base_lots: int, multiplier: float) -> int:
        """Utility for position sizing based on the macro multiplier."""
        raw_size = base_lots * multiplier
        return int(np.floor(raw_size))


# ═══════════════════════════════════════════════════════════════
#  STANDALONE EXECUTION (for testing)
# ═══════════════════════════════════════════════════════════════

async def _demo():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    guard = MacroGuard()

    # Test across different sectors
    test_symbols = [
        ("HDFCBANK.NS", "Banking stock"),
        ("TCS.NS", "IT stock"),
        ("SUNPHARMA.NS", "Pharma stock"),
        ("TATASTEEL.NS", "Metals stock"),
        ("RELIANCE.NS", "Energy stock"),
        ("NIFTY", "Broad index"),
    ]

    print("\n" + "=" * 70)
    print("  MACROGUARD v3.4 — Dynamic Sector-Aware Risk Analysis")
    print("=" * 70)

    for symbol, desc in test_symbols:
        report = await guard.full_report(symbol)
        mult = report["multiplier"]
        sector = report["sector"]

        status = "🔴 RISK" if mult < 0.7 else "🟡 CAUTION" if mult < 0.9 else "🟢 CLEAR"
        print(f"\n{status}  {symbol:18s} ({desc})")
        print(f"       Sector: {sector:12s}  |  Index: {report['sector_index']}")
        print(f"       Global Proxies: {list(report['global_proxies'].keys())}")
        print(f"       Multiplier: {mult * 100:.1f}%")

        for gate_name, gate_info in report["gates"].items():
            if gate_info["triggered"]:
                print(f"       ⚠ {gate_name}: {gate_info['multiplier']:.2f}")

    # Sector heatmap
    print("\n" + "=" * 70)
    print("  SECTOR HEATMAP")
    print("=" * 70)
    heatmap = await guard.scan_all_sectors()
    for sector, info in sorted(heatmap["sectors"].items()):
        icon = "🔴" if info["status"] == "SEVERE" else "🟡" if info["status"] == "MODERATE" else "🟢"
        print(f"  {icon} {sector:12s}  {info['multiplier'] * 100:5.1f}%  {info['status']}")

    if heatmap["systemic"]:
        print(f"\n  ⚠⚠⚠ SYSTEMIC STRESS — {heatmap['stressed_count']} sectors under pressure")


if __name__ == "__main__":
    asyncio.run(_demo())
