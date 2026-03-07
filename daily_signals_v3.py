#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════╗
║  MIME V8 — DAILY SIGNALS v3.0                                          ║
║  14-Gate AetherNEXUS Pipeline (ALL ORIGINAL MODULES)                   ║
║                                                                        ║
║  Gate 0:     Fundamental Pre-Screen                                    ║
║  Gate 1-2:   AutoTrainer PPO+FiLM (primary) + CoreNexusV3 + Ensemble  ║
║  Gate 3:     RegimeDetector (HMM + DFA + multi-regime)                ║
║  Gate 4:     VolatilityEngine (GARCH + VRP + BSM)                     ║
║  Gate 5-7:   QuantFeatureExtractor + OrthogonalFeatureExtractor       ║
║  Gate 8:     TailRiskShield (VaR + CVaR + Cornish-Fisher)            ║
║  Gate 9:     KellyCriterion (dynamic + regime-aware)                  ║
║  Gate 10:    MacroGuard v3.5 (7 global risk gates)                    ║
║  Gate 11:    DriftMonitor (ADWIN on all streams)                      ║
║  Gate 12:    NewsIntelligenceEngine (macro cascade + channels)        ║
║  Gate 13:    TFT + Cross-Asset Attention (optional)                   ║
║  Gate 14:    AI Analyst — Gemini/Claude reasoning (optional)          ║
║                                                                        ║
║  Usage:                                                                ║
║    python daily_signals_v3.py                    # Full 154-stock run  ║
║    python daily_signals_v3.py --nifty50          # NIFTY50 only       ║
║    python daily_signals_v3.py --extended         # NIFTY50 + NEXT50   ║
║    python daily_signals_v3.py --quick            # Minimal output     ║
║    python daily_signals_v3.py --options          # NIFTY options only ║
║    python daily_signals_v3.py --with-analyst     # + Gate 14 AI       ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yfinance as yf
from datetime import datetime, timedelta
from collections import deque
import json
import os
import sys
import asyncio
import warnings
warnings.filterwarnings('ignore')

# ── Add models/ subfolder to Python path ──
# Files like regime_detector.py, volatility_engine.py, tail_risk.py, kelly_sizing.py
# live in C:\ClaudeTrading\models\. This lets direct imports work.
_models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
if os.path.isdir(_models_dir) and _models_dir not in sys.path:
    sys.path.insert(1, _models_dir)
    print(f"  📁 Added models/ to path")

# ============================================================
# IMPORTS FROM ORIGINAL MODULES (your real math)
# ============================================================

# Gate 1-2: A2C Neural Net + Ensemble + AutoTrainer
try:
    from core_nexus_v3 import CoreNexusV3
    HAS_CORE_NEXUS = True
    print("  ✅ CoreNexusV3 (A2C primary signal)")
except ImportError:
    HAS_CORE_NEXUS = False
    print("  ⚠️ core_nexus_v3.py not found — A2C disabled")

try:
    from ensemble_engine import EnsembleEngine
    HAS_ENSEMBLE = True
    print("  ✅ EnsembleEngine (3-model ensemble)")
except ImportError:
    HAS_ENSEMBLE = False
    print("  ⚠️ ensemble_engine.py not found — ensemble disabled")

try:
    from autotrainer_bridge import AutoTrainerSignalEngine
    HAS_AUTOTRAINER = True
except ImportError:
    HAS_AUTOTRAINER = False

# Gate 3: Regime Detection
try:
    from regime_detector import RegimeDetector as OriginalRegimeDetector
    HAS_REGIME = True
    print("  ✅ RegimeDetector (HMM + DFA + multi-regime)")
except Exception as e:
    HAS_REGIME = False
    print(f"  ⚠️ RegimeDetector: {e}")

# Gate 4: Volatility Engine
try:
    from volatility_engine import VolatilityEngine, GARCHForecaster as OrigGARCH, VarianceRiskPremium as OrigVRP
    HAS_VOL_ENGINE = True
    print("  ✅ VolatilityEngine (GARCH + VRP + BSM)")
except Exception as e:
    try:
        from volatility_engine import VolatilityEngine, VarianceRiskPremium as OrigVRP
        OrigGARCH = None
        HAS_VOL_ENGINE = True
        print("  ✅ VolatilityEngine (GARCH + VRP) [partial]")
    except Exception as e2:
        HAS_VOL_ENGINE = False
        print(f"  ⚠️ VolatilityEngine: {e2}")

# Gate 5-7: Feature Extractors
try:
    from quant_integration import QuantFeatureExtractor
    HAS_QUANT = True
    print("  ✅ QuantFeatureExtractor (Kalman, Hurst, O-U)")
except ImportError:
    HAS_QUANT = False
    print("  ⚠️ quant_integration.py not found")

try:
    from features_v2 import OrthogonalFeatureExtractor, FEATURE_DIM
    HAS_FEATURES_V2 = True
    print("  ✅ OrthogonalFeatureExtractor (50-dim temporal)")
except ImportError:
    HAS_FEATURES_V2 = False
    FEATURE_DIM = 50
    print("  ⚠️ features_v2.py not found — using v2 features")

# Gate 8: Tail Risk
try:
    from tail_risk import TailRiskShield as OrigTailRisk
    HAS_TAIL = True
    print("  ✅ TailRiskShield (VaR + CVaR + Cornish-Fisher)")
except Exception as e:
    HAS_TAIL = False
    print(f"  ⚠️ TailRiskShield: {e}")

# Gate 9: Kelly Criterion
try:
    from kelly_sizing import KellyCriterion as OrigKelly
    HAS_KELLY = True
    print("  ✅ KellyCriterion (dynamic + growth simulation)")
except Exception as e:
    HAS_KELLY = False
    print(f"  ⚠️ KellyCriterion: {e}")

# Gate 10: MacroGuard
try:
    from macro_guard import MacroGuard as OrigMacroGuard
    HAS_MACROGUARD = True
    print("  ✅ MacroGuard v3.5 (7 async gates)")
except ImportError:
    HAS_MACROGUARD = False
    print("  ⚠️ macro_guard.py not found — using fallback")

# Gate 11: Drift Detection
try:
    from drift_detector import DriftMonitor as OrigDriftMonitor
    from drift_integration import DriftAwareTrader
    HAS_DRIFT = True
    print("  ✅ DriftMonitor (ADWIN + DriftAwareTrader)")
except ImportError:
    HAS_DRIFT = False
    print("  ⚠️ drift_detector.py not found — using fallback")

# Gate 12: News Intelligence
try:
    from news_intelligence import NewsIntelligenceEngine, integrate_with_macroguard
    HAS_NEWS = True
    print("  ✅ NewsIntelligenceEngine (macro cascade)")
except ImportError:
    HAS_NEWS = False
    print("  ⚠️ news_intelligence.py not found — news disabled")

# Gate 13: TFT + Cross-Asset Attention (optional)
HAS_GATE13 = False
try:
    from gate13_tft_attention import (
        Gate13Engine, prepare_global_asset_features, prepare_known_future_inputs,
    )
    HAS_GATE13 = True
    print("  ✅ Gate 13 (TFT + Cross-Asset Attention)")
except ImportError:
    print("  ℹ️ gate13_tft_attention.py not found — Gate 13 disabled")

# Gate 14: AI Analyst (optional — needs API key)
try:
    from mime_analyst import MIMEAnalyst
    HAS_ANALYST = True
    print("  ✅ MIME Analyst (Gate 14 AI reasoning)")
except ImportError:
    HAS_ANALYST = False
    print("  ℹ️ mime_analyst.py not found — Gate 14 disabled")

# ── AETHER TOP-LEVEL ORCHESTRATORS ──
# AetherNEXUS = the 11-gate options pipeline (wraps everything + drift auto-refit)
# AetherOptionsTrader = live NSE option chain, PCR, max pain, OI, strike selection
try:
    from aether_nexus_wrapper import AetherNEXUS
    HAS_AETHER_NEXUS = True
    print("  ✅ AetherNEXUS v4.1 (11-gate options pipeline + drift auto-refit)")
except Exception as e:
    HAS_AETHER_NEXUS = False
    print(f"  ⚠️ AetherNEXUS: {e}")

try:
    from aether_options_model import AetherOptionsTrader
    HAS_AETHER_OPTIONS = True
    print("  ✅ AetherOptionsTrader v3.0 (NSE chain, PCR, max pain, OI)")
except Exception as e:
    HAS_AETHER_OPTIONS = False
    print(f"  ⚠️ AetherOptionsTrader: {e}")

try:
    from greeks_engine import GreeksCalculator
    HAS_GREEKS = True
    print("  ✅ GreeksCalculator (BSM Greeks + portfolio)")
except ImportError:
    try:
        from models.greeks_engine import GreeksCalculator
        HAS_GREEKS = True
        print("  ✅ GreeksCalculator (BSM) [from models/]")
    except Exception as e:
        HAS_GREEKS = False
        print(f"  ⚠️ GreeksCalculator: {e}")

# scipy for BSM
try:
    from scipy.stats import norm as _norm
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ============================================================
# CONFIGURATION
# ============================================================

ACCOUNT_SIZE = 200_000

NIFTY50 = [
    'RELIANCE.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'INFY.NS', 'HINDUNILVR.NS',
    'ITC.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'KOTAKBANK.NS', 'LT.NS',
    'ULTRACEMCO.NS', 'BAJFINANCE.NS', 'AXISBANK.NS', 'SUNPHARMA.NS', 'M&M.NS',
    'HCLTECH.NS', 'MARUTI.NS', 'TCS.NS', 'ONGC.NS', 'NTPC.NS',
    'POWERGRID.NS', 'TITAN.NS', 'WIPRO.NS', 'ASIANPAINT.NS', 'ADANIENT.NS',
    'ADANIPORTS.NS', 'APOLLOHOSP.NS', 'BAJAJ-AUTO.NS', 'BPCL.NS', 'BRITANNIA.NS',
    'CIPLA.NS', 'COALINDIA.NS', 'DIVISLAB.NS', 'DRREDDY.NS', 'EICHERMOT.NS',
    'GRASIM.NS', 'HDFCLIFE.NS', 'HEROMOTOCO.NS', 'HINDALCO.NS', 'ICICIPRULI.NS',
    'IOC.NS', 'JSWSTEEL.NS', 'LTIM.NS', 'SBILIFE.NS', 'SHRIRAMFIN.NS',
    'TATACONSUM.NS', 'TATASTEEL.NS', 'TECHM.NS', 'TRENT.NS',
]

NIFTY_NEXT50 = [
    'ABB.NS', 'ADANIGREEN.NS', 'ADANIPOWER.NS', 'AMBUJACEM.NS', 'AUROPHARMA.NS',
    'BAJAJHLDNG.NS', 'BANKBARODA.NS', 'BEL.NS', 'BERGEPAINT.NS', 'BOSCHLTD.NS',
    'CANBK.NS', 'CHOLAFIN.NS', 'COLPAL.NS', 'CONCOR.NS', 'DLF.NS',
    'DABUR.NS', 'GODREJCP.NS', 'HAVELLS.NS', 'ICICIGI.NS', 'INDHOTEL.NS',
    'INDUSINDBK.NS', 'INDUSTOWER.NS', 'JIOFIN.NS', 'JSL.NS', 'LICI.NS',
    'MARICO.NS', 'MAXHEALTH.NS', 'NAUKRI.NS', 'NHPC.NS', 'PIDILITIND.NS',
    'PFC.NS', 'PNB.NS', 'POLYCAB.NS', 'RECLTD.NS', 'SIEMENS.NS',
    'SRF.NS', 'TATAPOWER.NS', 'TORNTPHARM.NS', 'TVSMOTOR.NS', 'UNIONBANK.NS',
    'VEDL.NS', 'ZOMATO.NS', 'ZYDUSLIFE.NS', 'MOTHERSON.NS', 'IRFC.NS',
    'LODHA.NS', 'HAL.NS', 'ATGL.NS', 'MANKIND.NS', 'CGPOWER.NS',
]

MIDCAP = [
    'ABCAPITAL.NS', 'ALKEM.NS', 'ASHOKLEY.NS', 'ASTRAL.NS', 'AFFLE.NS',
    'BALKRISIND.NS', 'BIOCON.NS', 'BSE.NS', 'CANFINHOME.NS', 'COFORGE.NS',
    'CROMPTON.NS', 'CUMMINSIND.NS', 'DEEPAKNTR.NS', 'DELHIVERY.NS', 'DIXON.NS',
    'ESCORTS.NS', 'FEDERALBNK.NS', 'GLENMARK.NS', 'GMRAIRPORT.NS', 'GUJGASLTD.NS',
    'IDFCFIRSTB.NS', 'INDIAMART.NS', 'IRB.NS', 'IRCTC.NS', 'JUBLFOOD.NS',
    'KPITTECH.NS', 'L&TFH.NS', 'LALPATHLAB.NS', 'LICHSGFIN.NS', 'LTTS.NS',
    'M&MFIN.NS', 'MANAPPURAM.NS', 'METROPOLIS.NS', 'MPHASIS.NS', 'MRF.NS',
    'MUTHOOTFIN.NS', 'NAM-INDIA.NS', 'NAVINFLUOR.NS', 'OBEROIRLTY.NS', 'PAGEIND.NS',
    'PERSISTENT.NS', 'PETRONET.NS', 'PRESTIGE.NS', 'PVRINOX.NS', 'RAMCOCEM.NS',
    'SAIL.NS', 'SOLARINDS.NS', 'SUNTV.NS', 'SUPREMEIND.NS', 'TATACHEM.NS',
    'TATACOMM.NS', 'TATAELXSI.NS', 'VOLTAS.NS', 'WHIRLPOOL.NS',
]

FULL_UNIVERSE = list(set(NIFTY50 + NIFTY_NEXT50 + MIDCAP))

FNO_LOT_SIZE = {
    # NIFTY50 + NEXT50
    'RELIANCE': 250, 'HDFCBANK': 550, 'ICICIBANK': 1375, 'INFY': 300,
    'SBIN': 750, 'BAJFINANCE': 125, 'AXISBANK': 625, 'LT': 150,
    'TCS': 175, 'MARUTI': 100, 'HCLTECH': 350, 'TITAN': 225,
    'HINDUNILVR': 300, 'ITC': 1600, 'BHARTIARTL': 475, 'SUNPHARMA': 350,
    'KOTAKBANK': 400, 'M&M': 350, 'WIPRO': 1500,
    'TATASTEEL': 1675, 'ONGC': 3850, 'NTPC': 2875, 'POWERGRID': 2700,
    'ADANIPORTS': 500, 'CIPLA': 650, 'DRREDDY': 125, 'COALINDIA': 2100,
    'DIVISLAB': 150, 'JSWSTEEL': 675, 'BPCL': 1800, 'HINDALCO': 1400,
    'HEROMOTOCO': 150, 'EICHERMOT': 150, 'BRITANNIA': 100, 'GRASIM': 475,
    'ASIANPAINT': 300, 'ULTRACEMCO': 100, 'TECHM': 600, 'BAJAJ-AUTO': 125,
    'INDUSINDBK': 500, 'APOLLOHOSP': 125, 'TATACONSUM': 675, 'LTIM': 200,
    # BROADER F&O
    'DLF': 825, 'CHOLAFIN': 575, 'BEL': 3800, 'TATAPOWER': 2700,
    'HAL': 150, 'VEDL': 1550, 'BANKBARODA': 2700, 'PNB': 8000,
    'ZOMATO': 3450, 'IRCTC': 625, 'PERSISTENT': 200, 'COFORGE': 200,
    'MUTHOOTFIN': 1050, 'MANAPPURAM': 4000, 'SHRIRAMFIN': 400,
    'TRENT': 275, 'NESTLEIND': 50, 'BAJAJFINSV': 500, 'HDFCLIFE': 1100,
    'ICICIPRULI': 1500, 'SBILIFE': 750, 'ICICIGI': 300, 'JIOFIN': 1500,
    'LICI': 1000, 'IOC': 4350, 'NHPC': 10000, 'PFC': 1500,
    'RECLTD': 1500, 'PETRONET': 3000, 'ADANIGREEN': 350, 'ADANIPOWER': 1600,
    'ADANIENT': 250, 'SAIL': 5750, 'NMDC': 3350, 'CANBK': 5400,
    'FEDERALBNK': 5000, 'IDFCFIRSTB': 7500, 'MPHASIS': 275,
    'KPITTECH': 500, 'TATAELXSI': 175, 'ABB': 250, 'SIEMENS': 125,
    'HAVELLS': 350, 'VOLTAS': 350, 'ESCORTS': 250, 'ASHOKLEY': 4000,
    'PIIND': 175, 'PAGEIND': 15, 'DIXON': 75, 'POLYCAB': 100,
    'AUROPHARMA': 425, 'LUPIN': 425, 'BIOCON': 2300, 'TORNTPHARM': 250,
    'ALKEM': 150, 'GODREJCP': 500, 'MARICO': 1200, 'DABUR': 1250,
    'COLPAL': 225, 'PIDILITIND': 250, 'SRIRAMCIT': 200,
    'OBEROIRLTY': 300, 'GODREJPROP': 275, 'PRESTIGE': 325,
    'INDHOTEL': 700, 'TATACOMM': 250, 'IDEA': 14000, 'DELHIVERY': 1625,
    'MCX': 150, 'NAUKRI': 75, 'IRFC': 5000, 'PAYTM': 1250,
    'SUNTV': 1000, 'PVR': 550, 'INDUSTOWER': 2250, 'CROMPTON': 1700,
    'CUB': 3500, 'CANFINHOME': 650, 'CONCOR': 800, 'GUJGASLTD': 1250,
    'MGL': 400, 'IGL': 1575, 'HINDPETRO': 2700, 'MRF': 5,
    'DEEPAKNTR': 250, 'ATUL': 75, 'LICHSGFIN': 700, 'RBLBANK': 2500,
    'BANDHANBNK': 3600, 'NATIONALUM': 3000, 'GMRINFRA': 5000,
    'METROPOLIS': 200, 'LAURUSLABS': 1450, 'GRANULES': 1600,
    'BALRAMCHIN': 1600, 'IEX': 3750, 'CHAMBLFERT': 1500,
    'GNFC': 1000, 'EXIDEIND': 1200, 'AMBUJACEM': 750, 'ACC': 300,
    'RAMCOCEM': 750, 'DALMIACEM': 350, 'SHREECEM': 25,
}

CROSS_ASSETS = {
    '^GSPC': 'S&P 500', '^IXIC': 'NASDAQ', '^GDAXI': 'DAX',
    '^N225': 'NIKKEI', '^HSI': 'HANG SENG', '^FTSE': 'FTSE',
    'GC=F': 'GOLD', 'CL=F': 'CRUDE WTI', '^TNX': 'US 10Y',
    'USDINR=X': 'USD/INR', '^INDIAVIX': 'INDIA VIX',
    '^NSEI': 'NIFTY 50', '^NSEBANK': 'BANKNIFTY',
    'DX-Y.NYB': 'DXY',
}

SECTORS = {
    'Banking': ['HDFCBANK.NS','ICICIBANK.NS','SBIN.NS','KOTAKBANK.NS','AXISBANK.NS','INDUSINDBK.NS','BANKBARODA.NS','PNB.NS','CANBK.NS','FEDERALBNK.NS','IDFCFIRSTB.NS'],
    'IT': ['INFY.NS','TCS.NS','HCLTECH.NS','WIPRO.NS','TECHM.NS','LTIM.NS','COFORGE.NS','PERSISTENT.NS','MPHASIS.NS','KPITTECH.NS','TATAELXSI.NS'],
    'FinServ': ['BAJFINANCE.NS','HDFCLIFE.NS','ICICIPRULI.NS','SBILIFE.NS','CHOLAFIN.NS','SHRIRAMFIN.NS','ICICIGI.NS','JIOFIN.NS','LICI.NS','MUTHOOTFIN.NS','MANAPPURAM.NS'],
    'Energy': ['RELIANCE.NS','ONGC.NS','BPCL.NS','IOC.NS','NTPC.NS','POWERGRID.NS','TATAPOWER.NS','COALINDIA.NS','NHPC.NS','ADANIGREEN.NS','ADANIPOWER.NS','PFC.NS','RECLTD.NS','PETRONET.NS'],
    'Metals': ['TATASTEEL.NS','JSWSTEEL.NS','HINDALCO.NS','VEDL.NS','SAIL.NS','COALINDIA.NS','NMDC.NS'],
    'Auto': ['MARUTI.NS','M&M.NS','BAJAJ-AUTO.NS','EICHERMOT.NS','HEROMOTOCO.NS','TVSMOTOR.NS','ASHOKLEY.NS','ESCORTS.NS','MOTHERSON.NS'],
    'Pharma': ['SUNPHARMA.NS','DRREDDY.NS','CIPLA.NS','DIVISLAB.NS','APOLLOHOSP.NS','BIOCON.NS','AUROPHARMA.NS','TORNTPHARM.NS','LALPATHLAB.NS','ALKEM.NS','GLENMARK.NS','MAXHEALTH.NS','ZYDUSLIFE.NS','MANKIND.NS'],
    'Consumer': ['HINDUNILVR.NS','ITC.NS','BRITANNIA.NS','TATACONSUM.NS','MARICO.NS','DABUR.NS','COLPAL.NS','GODREJCP.NS','JUBLFOOD.NS','TRENT.NS','ZOMATO.NS','PVRINOX.NS'],
    'Infra': ['LT.NS','ULTRACEMCO.NS','GRASIM.NS','ADANIENT.NS','ADANIPORTS.NS','DLF.NS','SIEMENS.NS','ABB.NS','CONCOR.NS','POLYCAB.NS','HAVELLS.NS','PIDILITIND.NS','AMBUJACEM.NS','OBEROIRLTY.NS','PRESTIGE.NS','LODHA.NS','GMRAIRPORT.NS','IRB.NS','CGPOWER.NS'],
    'Telecom': ['BHARTIARTL.NS','INDUSTOWER.NS','TATACOMM.NS','IRFC.NS'],
    'Defence': ['HAL.NS','BEL.NS'],
    'Travel': ['INDHOTEL.NS','IRCTC.NS'],
    'Chemicals': ['SRF.NS','NAVINFLUOR.NS','DEEPAKNTR.NS','TATACHEM.NS','ASTRAL.NS'],
    'FMCG': ['HINDUNILVR.NS','ITC.NS','BRITANNIA.NS','MARICO.NS','DABUR.NS','COLPAL.NS','GODREJCP.NS'],
}

STOCK_SECTOR = {}
for _sect, _stks in SECTORS.items():
    for _s in _stks:
        STOCK_SECTOR[_s.replace('.NS', '')] = _sect


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def flatten_cols(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df

def compute_hurst(prices, lag_max=20):
    if len(prices) < 40: return 0.5
    returns = np.diff(np.log(prices + 1e-10))
    lags = range(2, min(lag_max, len(returns)//2))
    tau = [np.std(returns[lag:] - returns[:-lag]) for lag in lags]
    if len(tau) < 3 or min(tau) <= 0: return 0.5
    poly = np.polyfit(np.log(list(lags)), np.log(tau), 1)
    return max(0.01, min(0.99, poly[0]))

def compute_rsi(prices, period=14):
    delta = np.diff(prices)
    gains = np.where(delta > 0, delta, 0)
    losses = np.where(delta < 0, -delta, 0)
    ag = np.mean(gains[-period:]); al = np.mean(losses[-period:])
    if al == 0: return 100.0
    return float(100 - 100/(1 + ag/al))

def compute_macd(prices, fast=12, slow=26, sig=9):
    def ema(p, n):
        e = np.zeros_like(p, dtype=float); e[0] = p[0]; a = 2/(n+1)
        for i in range(1, len(p)): e[i] = a*p[i] + (1-a)*e[i-1]
        return e
    ef = ema(prices, fast); es = ema(prices, slow)
    macd_line = ef - es; sig_line = ema(macd_line, sig)
    return float(macd_line[-1] - sig_line[-1]), float(macd_line[-1] - sig_line[-1])

def compute_bollinger_position(prices, period=20, k=2.0):
    sma = np.mean(prices[-period:]); std = np.std(prices[-period:])
    upper = sma + k*std; lower = sma - k*std
    if upper == lower: return 0.5
    return float((prices[-1] - lower) / (upper - lower))

def compute_atr(df, period=20):
    h = df['High'].values.astype(float)
    l = df['Low'].values.astype(float)
    c = df['Close'].values.astype(float)
    tr = np.maximum(h[-period:]-l[-period:],
                    np.maximum(abs(h[-period:]-c[-period-1:-1]), abs(l[-period:]-c[-period-1:-1])))
    return float(np.mean(tr))

def compute_all_features(df, nifty_df=None, vix_df=None):
    """Compute features — uses OrthogonalFeatureExtractor if available, else v2 fallback."""
    close = df['Close'].values.astype(float)
    volume = df['Volume'].values.astype(float)
    high = df['High'].values.astype(float)
    low = df['Low'].values.astype(float)
    if len(close) < 65: return None, None, None

    idx = len(close) - 1
    f = {}

    # --- 10 BASE FEATURES ---
    f['momentum_20d'] = close[idx] / close[idx-20] - 1
    sma50 = np.mean(close[idx-50:idx]); std50 = np.std(close[idx-50:idx])
    f['mean_rev_z'] = (close[idx] - sma50) / (std50 + 1e-8)
    rets = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
    f['vol_regime'] = np.std(rets[-20:]) / (np.std(rets) + 1e-8)
    f['volume_confirm'] = volume[idx] / (np.mean(volume[idx-20:idx]) + 1e-8)
    f['hurst'] = compute_hurst(close[max(0, idx-100):idx+1])
    f['cross_asset_rotation'] = 0.0
    if nifty_df is not None:
        nc = nifty_df['Close'].values.astype(float)
        if len(nc) > 21:
            f['cross_asset_rotation'] = (close[idx]/close[idx-20]-1) - (nc[-1]/nc[-21]-1)
    f['vix_regime'] = 0.0
    if vix_df is not None:
        vc = vix_df['Close'].values.astype(float)
        if len(vc) > 60:
            f['vix_regime'] = (vc[-1] - np.mean(vc[-60:])) / (np.std(vc[-60:]) + 1e-8)
    f['calendar_effect'] = datetime.now().weekday() / 4.0
    high_52w = np.max(high[max(0, idx-252):idx+1])
    f['dist_52w_high'] = (close[idx] - high_52w) / (high_52w + 1e-8)
    f['sector_rel_strength'] = 0.0
    if nifty_df is not None:
        nc = nifty_df['Close'].values.astype(float)
        if len(nc) > 61:
            s_rets = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
            n_rets = np.diff(nc[-61:]) / nc[-61:-1]
            ml = min(len(s_rets), len(n_rets))
            if ml > 20:
                cov = np.cov(s_rets[:ml], n_rets[:ml])
                f['sector_rel_strength'] = cov[0,1] / (cov[1,1] + 1e-8) - 1.0

    # --- EXTENDED QUANT FEATURES ---
    f['rsi_14'] = compute_rsi(close, 14)
    f['macd'], f['macd_hist'] = compute_macd(close)
    f['bollinger_pos'] = compute_bollinger_position(close)
    f['momentum_5d'] = close[idx] / close[idx-5] - 1
    f['momentum_60d'] = close[idx] / close[max(0, idx-60)] - 1 if idx > 60 else 0
    f['atr_pct'] = float(np.mean(np.maximum(high[-20:]-low[-20:],
                        np.maximum(abs(high[-20:]-close[-21:-1]), abs(low[-20:]-close[-21:-1])))) / close[-1] * 100)
    f['vol_20d_ann'] = float(np.std(np.diff(close[-21:])/close[-21:-1]) * np.sqrt(252) * 100)

    # --- ORIGINAL QUANT FEATURES (Gate 5-7) ---
    quant_features = None
    if HAS_QUANT:
        try:
            qfe = QuantFeatureExtractor()
            quant_features = qfe.extract_all(close, volume)
            # Merge into f
            if quant_features:
                for key in ('trend', 'volatility', 'momentum', 'risk', 'regime', 'mean_reversion'):
                    if key in quant_features and isinstance(quant_features[key], dict):
                        for k, v in quant_features[key].items():
                            f[f'quant_{key}_{k}'] = v
        except Exception as e:
            pass

    # --- ORTHOGONAL FEATURES FOR NEURAL NET ---
    nn_features = None
    if HAS_FEATURES_V2:
        try:
            ofe = OrthogonalFeatureExtractor()
            nifty_prices = nifty_df['Close'].values.astype(float) if nifty_df is not None else None
            vix_series = vix_df['Close'].values.astype(float) if vix_df is not None else None
            nn_features = ofe.extract(close, volume, nifty_prices=nifty_prices,
                                      vix_series=vix_series, day_of_week=datetime.now().weekday())
        except Exception:
            pass

    # Fallback: build 50-dim temporal vector if orthogonal not available
    if nn_features is None:
        base_10 = np.array([
            f['momentum_20d'], f['mean_rev_z'], f['vol_regime'], f['volume_confirm'],
            f['hurst'], f['cross_asset_rotation'], f['vix_regime'], f['calendar_effect'],
            f['dist_52w_high'], f['sector_rel_strength']
        ])
        temporal = [base_10]
        for lag in range(1, 5):
            li = idx - lag
            if li < 60:
                temporal.append(np.zeros(10))
                continue
            lag_f = np.zeros(10)
            lag_f[0] = close[li] / close[li-20] - 1
            sm = np.mean(close[li-50:li]); ss = np.std(close[li-50:li])
            lag_f[1] = (close[li] - sm) / (ss + 1e-8)
            lr = np.diff(close[li-60:li+1]) / close[li-60:li]
            lag_f[2] = np.std(lr[-20:]) / (np.std(lr) + 1e-8)
            lag_f[3] = volume[li] / (np.mean(volume[li-20:li]) + 1e-8)
            lag_f[4] = compute_hurst(close[max(0,li-100):li+1])
            lag_f[7] = ((li % 5) / 4.0)
            hw = np.max(high[max(0,li-252):li+1])
            lag_f[8] = (close[li] - hw) / (hw + 1e-8)
            temporal.append(lag_f)
        nn_features = np.concatenate(temporal)

    return f, nn_features, quant_features


# ============================================================
# FALLBACK CLASSES (used only if originals not found)
# ============================================================

class FallbackRegime:
    """Minimal regime detection when regime_detector.py not available."""
    REGIME_CONFIG = {
        "LOW_VOL_RANGE": {"risk_mult": 1.0}, "LOW_VOL_TREND": {"risk_mult": 0.85},
        "HIGH_VOL_RANGE": {"risk_mult": 0.5}, "CRISIS": {"risk_mult": 0.0},
        "UNKNOWN": {"risk_mult": 0.3},
    }
    def detect(self, prices, high=None, low=None):
        if len(prices) < 60:
            return {"regime": "UNKNOWN", "risk_mult": 0.3, "confidence": 0, "hurst": 0.5, "method": "fallback"}
        returns = np.diff(np.log(prices))
        vol = np.std(returns[-20:]) * np.sqrt(252)
        hurst = compute_hurst(prices)
        if vol > 0.35: regime = "CRISIS"
        elif vol > 0.22: regime = "HIGH_VOL_RANGE"
        elif hurst > 0.55: regime = "LOW_VOL_TREND"
        else: regime = "LOW_VOL_RANGE"
        config = self.REGIME_CONFIG[regime]
        return {"regime": regime, "risk_mult": config["risk_mult"], "confidence": 0.5,
                "hurst": round(hurst, 3), "method": "fallback_statistical",
                "strategy": "TREND_FOLLOW" if hurst > 0.55 else "MEAN_REVERT"}

class FallbackGARCH:
    def fit_and_forecast(self, prices):
        if len(prices) < 60: return None
        rets = np.diff(np.log(prices))
        rv20 = float(np.std(rets[-20:]) * np.sqrt(252) * 100)
        rv60 = float(np.std(rets[-60:]) * np.sqrt(252) * 100)
        return {'garch_forecast': round(rv20*0.8 + rv60*0.2, 2), 'garch_current': round(rv20, 2),
                'realized_20d': round(rv20, 2), 'vol_ratio': round(rv20/(rv60+1e-8), 2)}

class FallbackVRP:
    def compute(self, iv, rv):
        vrp = iv - rv
        if vrp > 5: sig = 'SELL_PREMIUM'
        elif vrp > 2: sig = 'MILD_SELL'
        elif vrp < -3: sig = 'BUY_PREMIUM'
        else: sig = 'NEUTRAL'
        return {'vrp': round(vrp, 2), 'signal': sig, 'edge': 'HIGH' if abs(vrp)>5 else 'LOW'}

class FallbackTailRisk:
    def __init__(self, confidence=0.95): self.confidence = confidence
    def compute(self, returns):
        if len(returns) < 30:
            return {'var_95': 0, 'cvar_95': 0, 'risk_level': 'UNKNOWN', 'max_drawdown': 0}
        var = float(np.percentile(returns, (1-self.confidence)*100))
        cvar = float(np.mean(returns[returns <= var])) if len(returns[returns <= var]) > 0 else var
        cum = np.cumsum(returns); peak = np.maximum.accumulate(cum)
        dd = float(np.min(cum - peak))
        if cvar < -0.05: rl = 'CRITICAL'
        elif cvar < -0.03: rl = 'HIGH'
        elif cvar < -0.02: rl = 'ELEVATED'
        else: rl = 'NORMAL'
        return {'var_95': round(var*100, 2), 'cvar_95': round(cvar*100, 2),
                'risk_level': rl, 'max_drawdown': round(dd*100, 2)}

class FallbackKelly:
    def __init__(self, fraction=0.5, max_risk=0.03):
        self.fraction = fraction; self.max_risk = max_risk
    def compute(self, win_rate, avg_win_pct, avg_loss_pct, confidence=1.0, regime_mult=1.0):
        if avg_loss_pct == 0: return {'pct': 0, 'amount': 0, 'kelly_full': 0, 'kelly_applied': 0}
        b = avg_win_pct / avg_loss_pct; q = 1 - win_rate
        f_full = (win_rate * b - q) / b
        f_adj = f_full * self.fraction * confidence * regime_mult
        f_final = max(0, min(self.max_risk, f_adj))
        return {'pct': round(f_final*100, 2), 'amount': round(ACCOUNT_SIZE * f_final),
                'kelly_full': round(f_full, 4), 'kelly_applied': round(f_final, 4)}

class FallbackMacroGuard:
    """Sync MacroGuard using downloaded cross-asset data."""
    SECTOR_PROXY = {
        'Banking': [('^GSPC',0.30),('USDINR=X',0.30),('^TNX',0.20),('GC=F',0.20)],
        'IT': [('^IXIC',0.40),('USDINR=X',0.30),('^GSPC',0.30)],
        'FinServ': [('^GSPC',0.30),('^TNX',0.30),('USDINR=X',0.20),('GC=F',0.20)],
        'Energy': [('CL=F',0.50),('^GSPC',0.25),('USDINR=X',0.25)],
        'Metals': [('^GSPC',0.30),('GC=F',0.30),('^HSI',0.20),('DX-Y.NYB',0.20)],
        'Auto': [('^GSPC',0.30),('CL=F',0.30),('USDINR=X',0.20),('^TNX',0.20)],
        'Pharma': [('^GSPC',0.30),('USDINR=X',0.40),('^IXIC',0.30)],
        'Consumer': [('^GSPC',0.30),('CL=F',0.20),('USDINR=X',0.25),('^TNX',0.25)],
        'Infra': [('^GSPC',0.30),('^TNX',0.30),('CL=F',0.20),('GC=F',0.20)],
        'Telecom': [('^GSPC',0.40),('^TNX',0.30),('USDINR=X',0.30)],
        'Defence': [('^GSPC',0.50),('CL=F',0.25),('GC=F',0.25)],
        'Travel': [('^GSPC',0.25),('CL=F',0.35),('USDINR=X',0.20),('^IXIC',0.20)],
        'Chemicals': [('^GSPC',0.30),('CL=F',0.30),('USDINR=X',0.20),('^HSI',0.20)],
        'FMCG': [('^GSPC',0.30),('CL=F',0.20),('USDINR=X',0.25),('^TNX',0.25)],
    }

    def __init__(self, cross_data):
        self.cross = cross_data

    def _ret(self, sym, days=5):
        df = self.cross.get(sym)
        if df is None or len(df) < days + 2: return None
        c = df['Close'].values.astype(float)
        return (c[-1] / c[-days-1] - 1) * 100

    def get_multiplier(self, symbol):
        sector = STOCK_SECTOR.get(symbol.replace('.NS', ''), 'Consumer')
        proxies = self.SECTOR_PROXY.get(sector, [('^GSPC',0.50),('GC=F',0.25),('USDINR=X',0.25)])
        stress = 0
        for sym, w in proxies:
            r = self._ret(sym, 5)
            if r is None: continue
            if sym == 'GC=F':
                s = 0.7 if r > 3 else (0.4 if r > 2 else 0.0)
            elif sym == 'USDINR=X':
                s = 0.7 if r > 1 else (0.4 if r > 0.5 else 0.0)
            elif sym == 'CL=F':
                s = 0.7 if abs(r) > 8 else (0.4 if abs(r) > 5 else (0.2 if abs(r) > 3 else 0.0))
            else:
                s = 1.0 if r < -5 else (0.7 if r < -3 else (0.4 if r < -2 else (0.2 if r < -1 else 0.0)))
            stress += s * w
        if stress > 0.7: mult = 0.55
        elif stress > 0.4: mult = 0.75
        elif stress > 0.2: mult = 0.90
        else: mult = 1.0
        return mult, {'sector': sector, 'stress': round(stress, 3)}

class FallbackDrift:
    def update(self, stream, value): pass
    def report(self):
        return {'any_drift': False, 'action': 'NONE', 'risk_mult': 1.0,
                'reason': 'Drift monitoring unavailable', 'streams': {}}


# ============================================================
# RULE-BASED ENSEMBLE FALLBACK
# ============================================================

def _rule_ensemble(features):
    """Fallback when neural net models aren't available."""
    s = 0
    if features['momentum_20d'] > 0.03: s += 2
    elif features['momentum_20d'] > 0.01: s += 1
    elif features['momentum_20d'] < -0.03: s -= 2
    elif features['momentum_20d'] < -0.01: s -= 1
    if features['hurst'] > 0.55: s += 1
    elif features['hurst'] < 0.45: s -= 1
    if features['mean_rev_z'] < -2: s += 1
    elif features['mean_rev_z'] > 2: s -= 1
    if features['volume_confirm'] > 1.5 and features['momentum_20d'] > 0: s += 1
    if features['rsi_14'] < 30: s += 1
    elif features['rsi_14'] > 70: s -= 1

    if s >= 3: return 'STRONG BUY', 'HIGH', {'rule': s}, 0.7
    elif s >= 1: return 'BUY', 'MEDIUM', {'rule': s}, 0.55
    elif s <= -3: return 'STRONG SELL', 'HIGH', {'rule': s}, 0.7
    elif s <= -1: return 'SELL', 'MEDIUM', {'rule': s}, 0.55
    return 'HOLD', 'LOW', {'rule': s}, 0.4


# ============================================================
# OPTIONS HELPERS (BSM)
# ============================================================

def _bsm_price(S, K, T, r, sigma, opt_type='CE'):
    if not HAS_SCIPY or T <= 0: return max(0, (S-K) if opt_type=='CE' else (K-S))
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if opt_type == 'CE':
        return S * _norm.cdf(d1) - K * np.exp(-r*T) * _norm.cdf(d2)
    else:
        return K * np.exp(-r*T) * _norm.cdf(-d2) - S * _norm.cdf(-d1)

def stock_options_recommendation(symbol, price, signal, atr, confidence, vix_val):
    lot = FNO_LOT_SIZE.get(symbol)
    if not lot or not HAS_SCIPY: return None
    iv = vix_val / 100; r = 0.07; T = 5/252
    atm = round(price / 50) * 50
    if 'BUY' in signal:
        K = atm; prem = _bsm_price(price, K, T, r, iv, 'CE')
        return {'type': 'CE', 'strike': K, 'premium': round(prem, 1), 'lot': lot,
                'cost': round(prem * lot), 'sl': round(prem * 0.4, 1), 'target': round(prem * 2.5, 1)}
    elif 'SELL' in signal:
        K = atm; prem = _bsm_price(price, K, T, r, iv, 'PE')
        return {'type': 'PE', 'strike': K, 'premium': round(prem, 1), 'lot': lot,
                'cost': round(prem * lot), 'sl': round(prem * 0.4, 1), 'target': round(prem * 2.5, 1)}
    return None


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    quick = '--quick' in sys.argv
    nifty50_only = '--nifty50' in sys.argv
    extended = '--extended' in sys.argv
    options_only = '--options' in sys.argv
    with_analyst = '--with-analyst' in sys.argv

    if nifty50_only:
        scan_universe = NIFTY50; scan_label = 'NIFTY50'
    elif extended:
        scan_universe = list(set(NIFTY50 + NIFTY_NEXT50)); scan_label = 'NIFTY50 + NEXT50'
    else:
        scan_universe = FULL_UNIVERSE; scan_label = f'FULL {len(FULL_UNIVERSE)}'

    tomorrow = (datetime.now() + timedelta(days=1)).strftime('%B %d, %Y')
    print("\n" + "=" * 78)
    print(f"  MIME V8 FULL PIPELINE v3.0 — DAILY SIGNALS FOR {tomorrow}")
    print(f"  14-Gate AetherNEXUS (ALL ORIGINAL MODULES)")
    print(f"  Scanning: {len(scan_universe)} stocks ({scan_label})")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
    print("=" * 78)

    # ── Initialize ALL modules ──
    print("\n🔧 Initializing modules...")

    # Gate 1-2: Neural Net
    core_nexus = None
    ensemble = None
    if HAS_CORE_NEXUS:
        try:
            core_nexus = CoreNexusV3()
            print(f"  🧠 CoreNexusV3 loaded (A2C primary)")
        except Exception as e:
            print(f"  ⚠️ CoreNexusV3 init failed: {e}")

    if HAS_ENSEMBLE:
        try:
            ensemble = EnsembleEngine()
            print(f"  🧠 EnsembleEngine loaded (3 models)")
        except Exception as e:
            print(f"  ⚠️ EnsembleEngine init failed: {e}")

    # Gate 1-2 upgrade: AutoTrainer PPO+FiLM (primary when available)
    at_engine = None
    if HAS_AUTOTRAINER:
        try:
            at_engine = AutoTrainerSignalEngine()
            if at_engine.model_loaded:
                print(f"  ✅ AutoTrainer PPO+FiLM loaded (step={at_engine.model_step}, "
                      f"sharpe={at_engine.model_sharpe:.2f}, date={at_engine.model_date})")
            else:
                at_engine = None
                print("  ⚠️ AutoTrainer: no model found — using CoreNexus/Ensemble only")
        except Exception as e:
            at_engine = None
            print(f"  ⚠️ AutoTrainer init failed: {e} — using CoreNexus/Ensemble only")

    # Gate 3: Regime (ORIGINAL 759-line HMM)
    if HAS_REGIME:
        regime_det = OriginalRegimeDetector()
        print(f"  📊 RegimeDetector (HMM + DFA, 759 lines)")
    else:
        regime_det = FallbackRegime()

    # Gate 4: Volatility (ORIGINAL 480-line GARCH + VRP + BSM)
    if HAS_VOL_ENGINE:
        vol_engine = VolatilityEngine()
        garch = OrigGARCH()
        vrp_engine = OrigVRP()
        print(f"  📈 VolatilityEngine (GARCH + VRP + BSM, 480 lines)")
    else:
        garch = FallbackGARCH()
        vrp_engine = FallbackVRP()

    # Gate 8: Tail Risk (ORIGINAL 394-line CVaR + Cornish-Fisher)
    if HAS_TAIL:
        tail_risk = OrigTailRisk(confidence=0.95)
        print(f"  🛡️ TailRiskShield (VaR + CVaR + CF, 394 lines)")
    else:
        tail_risk = FallbackTailRisk()

    # Gate 9: Kelly (ORIGINAL 312-line dynamic Kelly)
    if HAS_KELLY:
        kelly = OrigKelly(fraction=0.5, max_fraction=0.03)
        print(f"  📐 KellyCriterion (dynamic + growth sim, 312 lines)")
    else:
        kelly = FallbackKelly()

    # Gate 11: Drift
    if HAS_DRIFT:
        drift = OrigDriftMonitor()
        print(f"  🔍 DriftMonitor (ADWIN, 700+ lines)")
    else:
        drift = FallbackDrift()

    # ── AETHER: Options Pipeline ──
    aether_nexus = None
    aether_options = None
    greeks_calc = None
    if HAS_AETHER_NEXUS:
        try:
            aether_nexus = AetherNEXUS(account_size=ACCOUNT_SIZE)
            print(f"  🔮 AetherNEXUS v4.1 initialized (11-gate options + drift auto-refit)")
        except Exception as e:
            print(f"  ⚠️ AetherNEXUS init failed: {e}")
    if HAS_AETHER_OPTIONS and aether_nexus is None:
        try:
            aether_options = AetherOptionsTrader(account_size=ACCOUNT_SIZE)
            print(f"  🔮 AetherOptionsTrader v3.0 initialized (standalone)")
        except Exception as e:
            print(f"  ⚠️ AetherOptionsTrader init failed: {e}")
    if HAS_GREEKS:
        try:
            greeks_calc = GreeksCalculator()
            print(f"  📐 GreeksCalculator initialized")
        except Exception as e:
            print(f"  ⚠️ GreeksCalculator init failed: {e}")

    # Backtest stats for Kelly
    bt_wr = 0.53; bt_avg_win = 0.02; bt_avg_loss = 0.016
    if os.path.exists('data_cache/train_v3_results.json'):
        try:
            with open('data_cache/train_v3_results.json') as fj:
                tr = json.load(fj)
                bt_wr = tr.get('avg_wr', 53) / 100
                print(f"  📂 Loaded backtest stats: WR={bt_wr:.1%}")
        except: pass

    # ── Gate 0: Fundamentals ──
    fund_scores = {}; fund_blocked = set()
    if os.path.exists('data_cache/fundamentals.json'):
        try:
            with open('data_cache/fundamentals.json') as ff:
                fund_data = json.load(ff)
            for sym, r in fund_data.get('stocks', {}).items():
                fund_scores[sym] = {
                    'score': r['composite_score'], 'grade': r['institutional_grade'],
                    'pe': r['valuation']['pe_ratio'], 'roe': r['profitability']['roe_pct'],
                    'piotroski': r['quality_scores']['piotroski_f_score'],
                    'altman': r['quality_scores']['altman_zone'],
                }
                if r['composite_score'] < 35 or r['quality_scores']['altman_zone'] == 'DISTRESS':
                    fund_blocked.add(sym)
            print(f"  📊 Fundamentals: {len(fund_scores)} stocks, {len(fund_blocked)} blocked")
        except Exception as e:
            print(f"  ⚠️ Fundamentals failed: {e}")

    # ── Download Data ──
    print("\n📡 Downloading market data...")
    start = datetime.now() - timedelta(days=400)
    end = datetime.now()

    cross_data = {}
    for sym, name in CROSS_ASSETS.items():
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 50:
                cross_data[sym] = df
                c = df['Close'].values.astype(float)
                chg = (c[-1] / c[-2] - 1) * 100
                print(f"  ✅ {name:12s} {c[-1]:>10.2f}  ({chg:+.2f}%)")
        except: pass

    nifty_df = cross_data.get('^NSEI')
    vix_df = cross_data.get('^INDIAVIX')
    banknifty_df = cross_data.get('^NSEBANK')

    stock_data = {}
    for sym in scan_universe:
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 65: stock_data[sym] = df
        except: pass
    print(f"  📈 Loaded {len(stock_data)} / {len(scan_universe)} stocks")

    # ── Gate 10: MacroGuard ──
    print("\n" + "=" * 78)
    print("🛡️  GATE 10: MACROGUARD")
    print("=" * 78)

    if HAS_MACROGUARD:
        try:
            mg_original = OrigMacroGuard()
            # Run async MacroGuard for a test symbol
            test_mult = asyncio.run(mg_original.get_multiplier("HDFCBANK.NS"))
            print(f"  ✅ Original MacroGuard v3.5 — 7 async gates (test: {test_mult:.2f})")
            use_original_mg = True
        except Exception as e:
            print(f"  ⚠️ Original MacroGuard failed: {e} — using fallback")
            use_original_mg = False
    else:
        use_original_mg = False

    mg = FallbackMacroGuard(cross_data) if not use_original_mg else None

    # Show sector macro view
    print(f"\n  {'Sector':15s} {'Mult':>5s}  Detail")
    print(f"  {'-'*55}")
    for sector in SECTORS:
        if use_original_mg:
            sample_sym = SECTORS[sector][0] if SECTORS[sector] else 'NIFTY'
            try:
                m = asyncio.run(mg_original.get_multiplier(sample_sym))
                detail = f"Original 7-gate"
            except:
                m = 1.0; detail = "Error"
        else:
            m, info = mg.get_multiplier(SECTORS[sector][0] if SECTORS[sector] else 'RELIANCE.NS')
            detail = f"stress={info['stress']:.2f}"
        icon = "🟢" if m >= 0.95 else "🟡" if m >= 0.80 else "🟠" if m >= 0.65 else "🔴"
        print(f"  {sector:15s} {m:5.2f}  {icon} {detail}")

    # ── Gate 3: Regime ──
    print("\n" + "=" * 78)
    print("📊 GATE 3: REGIME DETECTION")
    print("=" * 78)
    if nifty_df is not None:
        nc = nifty_df['Close'].values.astype(float)
        nh = nifty_df['High'].values.astype(float)
        nl = nifty_df['Low'].values.astype(float)
        if HAS_REGIME:
            regime_result = regime_det.detect(nc, nh, nl)
        else:
            regime_result = regime_det.detect(nc)
        print(f"\n  Regime:     {regime_result.get('regime', 'UNKNOWN')}")
        rm_key = 'risk_multiplier' if 'risk_multiplier' in regime_result else 'risk_mult'
        regime_risk = regime_result.get(rm_key, 0.5)
        print(f"  Risk Mult:  {regime_risk:.2f}")
        print(f"  Strategy:   {regime_result.get('strategy', 'N/A')}")
        # Original returns 'dfa_hurst', fallback returns 'hurst'
        hurst_val = regime_result.get('dfa_hurst', regime_result.get('hurst_dfa', regime_result.get('hurst', 0)))
        print(f"  Hurst:      {hurst_val:.3f}")
        # Original returns 'combined_confidence', fallback returns 'confidence'
        conf_val = regime_result.get('combined_confidence', regime_result.get('confidence', 0))
        print(f"  Confidence: {conf_val:.2f}")
        print(f"  Method:     {regime_result.get('method', 'original')}")
        # Extra diagnostics from original RegimeDetector
        if 'hmm_confidence' in regime_result:
            print(f"  HMM Conf:   {regime_result['hmm_confidence']:.3f}")
            print(f"  DFA Conf:   {regime_result.get('dfa_confidence', 0):.3f}")
            print(f"  Stability:  {regime_result.get('regime_stability', 0):.1f}%")
            print(f"  Next Likely:{regime_result.get('probable_next_regime', '?')}")
            print(f"  Fractal:    {regime_result.get('fractal_regime', '?')}")
    else:
        regime_result = {'regime': 'UNKNOWN', 'risk_mult': 0.5}
        regime_risk = 0.5

    # ── Gate 4: Volatility ──
    print("\n" + "=" * 78)
    print("📈 GATE 4: GARCH VOLATILITY + VRP")
    print("=" * 78)
    garch_result = None; vrp_result = None
    if nifty_df is not None:
        nc = nifty_df['Close'].values.astype(float)
        # Compute realized vol for downstream
        rets_20 = np.diff(np.log(nc[-21:])) if len(nc) >= 21 else np.diff(np.log(nc))
        realized_20d = float(np.std(rets_20) * np.sqrt(252) * 100)

        if HAS_VOL_ENGINE:
            try:
                garch_result = garch.fit_from_prices(nc)
                # Original keys: avg_forecast_vol, current_vol_annualized
                forecast_v = garch_result.get('avg_forecast_vol', garch_result.get('forecast_vol', garch_result.get('garch_forecast', 0)))
                current_v = garch_result.get('current_vol_annualized', garch_result.get('current_vol', 0))
                garch_result['garch_forecast'] = forecast_v
                garch_result['realized_20d'] = realized_20d
                print(f"\n  GARCH (Original 480-line engine):")
                print(f"    Forecast: {forecast_v:.1f}%")
                print(f"    Current:  {current_v:.1f}%")
                print(f"    Realized: {realized_20d:.1f}%")
            except Exception as e:
                print(f"  ⚠️ Original GARCH failed: {e}")
                garch_result = FallbackGARCH().fit_and_forecast(nc)
        else:
            garch_result = garch.fit_and_forecast(nc)
            if garch_result:
                print(f"\n  GARCH Forecast: {garch_result.get('garch_forecast', 0):.1f}%")
                print(f"  Realized 20d:   {realized_20d:.1f}%")
                garch_result['realized_20d'] = realized_20d

        vix_val = 0
        if vix_df is not None:
            vix_val = vix_df['Close'].values.astype(float)[-1]
            rv = garch_result.get('realized_20d', realized_20d) if garch_result else realized_20d
            gf = garch_result.get('garch_forecast', garch_result.get('avg_forecast_vol', 0)) if garch_result else 0
            if HAS_VOL_ENGINE:
                try:
                    vrp_result = vrp_engine.compute(vix_val, rv, gf)
                except TypeError:
                    vrp_result = vrp_engine.compute(vix_val, rv)
                except Exception:
                    vrp_result = FallbackVRP().compute(vix_val, rv)
            else:
                vrp_result = vrp_engine.compute(vix_val, rv)
            if vrp_result:
                vrp_v = vrp_result.get('vrp', vrp_result.get('vrp_conservative', 0))
                print(f"\n  VRP: {vrp_v:+.1f}% ({vrp_result.get('signal', 'N/A')})")

    # ── Gate 8: Market-level Tail Risk ──
    print("\n" + "=" * 78)
    print("🛡️  GATE 8: TAIL RISK")
    print("=" * 78)
    tail_result = {'risk_level': 'UNKNOWN', 'var_95': 0, 'cvar_95': 0}
    if nifty_df is not None:
        nc = nifty_df['Close'].values.astype(float)
        nifty_returns = np.diff(np.log(nc))
        if HAS_TAIL:
            try:
                var_result = tail_risk.compute_var(nifty_returns)
                cvar_result = tail_risk.compute_cvar(nifty_returns)
                cvar_val = cvar_result.get('cvar_conservative', cvar_result.get('cvar_historical', 0))
                tail_result = {
                    'var_95': var_result.get('var_historical', 0),
                    'cvar_95': cvar_val,
                    'risk_level': 'CRITICAL' if cvar_val > 3 else 'HIGH' if cvar_val > 2 else 'NORMAL',
                    'cornish_fisher_var': var_result.get('var_cornish_fisher', 0),
                    'fat_tails': var_result.get('fat_tails', False),
                    'skewness': var_result.get('skewness', 0),
                    'excess_kurtosis': var_result.get('excess_kurtosis', 0),
                }
                print(f"\n  VaR 95%:       {tail_result.get('var_95', tail_result.get('var', 0)):.2f}%")
                print(f"  CVaR 95%:      {tail_result.get('cvar_95', tail_result.get('cvar', 0)):.2f}%")
                print(f"  Risk Level:    {tail_result.get('risk_level', 'UNKNOWN')}")
            except Exception as e:
                print(f"  ⚠️ Original TailRisk failed: {e}")
                tail_result = FallbackTailRisk().compute(nifty_returns)
        else:
            tail_result = tail_risk.compute(nifty_returns)
            print(f"\n  VaR 95%:    {tail_result['var_95']:.2f}%")
            print(f"  CVaR 95%:   {tail_result['cvar_95']:.2f}%")
            print(f"  Risk Level: {tail_result['risk_level']}")

    # ── Gate 11: Drift ──
    drift_report = drift.report() if hasattr(drift, 'report') else FallbackDrift().report()

    # ── Gate 12: News Intelligence ──
    print("\n" + "=" * 78)
    print("📰 GATE 12: NEWS INTELLIGENCE")
    print("=" * 78)
    news_report = None
    news_sector_mults = {}
    if HAS_NEWS:
        try:
            news_engine = NewsIntelligenceEngine()
            news_report = news_engine.run(verbose=True)
            news_sector_mults = news_report.get('sector_multipliers', {})
            print(f"\n  Severity:   {news_report.get('severity_tier', 'UNKNOWN')}")
            print(f"  Confidence: {news_report.get('confidence', 0)}%")
            print(f"  Risk Score: {news_report.get('global_risk_score', 0):+.3f}")
            print(f"  Events:     {len(news_report.get('events_detected', []))}")
        except Exception as e:
            print(f"  ⚠️ News engine failed: {e}")
    else:
        # Try loading latest news JSON
        news_dir = 'daily_output'
        if os.path.exists(news_dir):
            news_files = sorted([f for f in os.listdir(news_dir) if f.startswith('news_intel_')])
            if news_files:
                try:
                    with open(os.path.join(news_dir, news_files[-1])) as nf:
                        news_report = json.load(nf)
                    news_sector_mults = news_report.get('sector_multipliers', {})
                    print(f"  📂 Loaded: {news_files[-1]}")
                    print(f"  Severity: {news_report.get('severity_tier', 'UNKNOWN')}")
                except: pass
        if not news_report:
            print("  ℹ️ No news data available")

    # ── Gate 13: TFT + Attention ──
    gate13 = None; gate13_global = None; gate13_regime = None
    if HAS_GATE13:
        try:
            gate13 = Gate13Engine(model_dir='models/gate13')
            gate13_global, gate13_regime = prepare_global_asset_features(lookback_days=300)
            if len(gate13_global) > 0:
                print(f"\n  🧠 Gate 13 loaded — TFT + Cross-Asset Attention")
        except Exception as e:
            print(f"  ⚠️ Gate 13 failed: {e}")
            gate13 = None

    # ============================================================
    # AETHER OPTIONS PIPELINE — runs BEFORE equity scan
    # Outputs feed into per-stock processing
    # ============================================================
    aether_signals = {}
    nse_live = {}
    aether_regime = None        # Override market regime if Aether has better data
    aether_drift_state = None   # PASS / REDUCE / BLOCK
    aether_drift_mult = 1.0     # Position scaling from drift
    aether_pcr = None           # Market sentiment from NSE chain
    aether_max_pain = None

    if aether_nexus is not None or aether_options is not None:
        print("\n" + "=" * 78)
        print("🔮 AETHER OPTIONS PIPELINE (feeds into equity scan)")
        print("=" * 78)

        for index_name in ['NIFTY', 'BANKNIFTY']:
            try:
                if aether_nexus is not None:
                    price_key = '^NSEI' if index_name == 'NIFTY' else '^NSEBANK'
                    price_df = cross_data.get(price_key)
                    if price_df is not None:
                        aether_nexus.set_price_history(index_name, price_df['Close'].values.astype(float))

                    sig = aether_nexus.generate_signal(index_name)
                    aether_signals[index_name] = sig
                    chain = sig.get('chain_snapshot', {})
                    v4 = sig.get('v4_modules', {})

                    print(f"\n  ═══ {index_name} ═══")
                    print(f"  Signal:    {sig.get('signal', 'HOLD')}")
                    print(f"  Reason:    {sig.get('reason', '')}")
                    print(f"  Spot:      {sig.get('spot', 0):,.0f}")

                    if chain:
                        nse_live[index_name] = chain
                        print(f"  PCR (OI):  {chain.get('pcr_oi', 'N/A')}")
                        print(f"  Max Pain:  {chain.get('max_pain', 'N/A')}")
                        print(f"  ATM IV:    CE={chain.get('atm_ce_iv', 'N/A')}% / PE={chain.get('atm_pe_iv', 'N/A')}%")

                    # Extract NIFTY outputs to feed into equity pipeline
                    if index_name == 'NIFTY':
                        if v4.get('regime'):
                            aether_regime = v4['regime']
                            print(f"  Regime:    {aether_regime.get('regime', '?')} → overrides fallback")
                        if v4.get('drift'):
                            aether_drift_state = v4['drift'].get('action', 'PASS')
                            aether_drift_mult = v4['drift'].get('risk_multiplier', 1.0)
                            print(f"  Drift:     {aether_drift_state} (mult={aether_drift_mult:.2f})")
                        if chain:
                            aether_pcr = chain.get('pcr_oi')
                            aether_max_pain = chain.get('max_pain')

                    if v4.get('volatility'):
                        vol = v4['volatility']
                        print(f"  GARCH:     {vol.get('garch', {}).get('avg_forecast_vol', 'N/A')}")
                    if v4.get('greeks'):
                        g = v4['greeks']
                        print(f"  Greeks:    Δ={g.get('delta', 0):.3f} θ={g.get('theta', 0):.1f} θ/γ={g.get('theta_gamma_ratio', 0):.2f}")
                    if v4.get('kelly'):
                        print(f"  Kelly:     {v4['kelly'].get('lots', 0)} lots")
                    if sig.get('position'):
                        print(f"  Position:  {sig['position'].get('lots', 0)} lots × {sig['position'].get('qty', 0)}")
                    print(f"  Gates:     {sig.get('gates_passed', 0)} passed")

                elif aether_options is not None:
                    sig = aether_options.generate_signal(index_name)
                    aether_signals[index_name] = sig
                    chain = sig.get('chain_snapshot', {})
                    if chain:
                        nse_live[index_name] = chain

                    print(f"\n  ═══ {index_name} ═══")
                    print(f"  Signal:    {sig.get('signal', 'HOLD')}")
                    print(f"  Spot:      {sig.get('spot', 0):,.0f}")
                    if chain:
                        print(f"  PCR (OI):  {chain.get('pcr_oi', 'N/A')}")
                        print(f"  Max Pain:  {chain.get('max_pain', 'N/A')}")
                        if index_name == 'NIFTY':
                            aether_pcr = chain.get('pcr_oi')
                            aether_max_pain = chain.get('max_pain')
                    if sig.get('trade'):
                        t = sig['trade']
                        print(f"  Trade:     {t.get('option_type','')} {t.get('strike','')} @ ₹{t.get('premium','?')}")

            except Exception as e:
                print(f"  ⚠️ {index_name}: {e}")

        # Override regime if AetherNEXUS has drift-aware regime
        if aether_regime:
            ar_name = aether_regime.get('regime', 'UNKNOWN')
            ar_mult = aether_regime.get('risk_multiplier', regime_risk)
            print(f"\n  📌 AetherNEXUS regime ({ar_name}, mult={ar_mult:.2f}) overrides fallback ({regime_result.get('regime','?')})")
            regime_risk = ar_mult
            regime_result['regime'] = ar_name
            regime_result['risk_multiplier'] = ar_mult
            regime_result['source'] = 'AetherNEXUS_drift_aware'

        if aether_drift_state == 'BLOCK':
            print(f"  🚫 AetherNEXUS DRIFT BLOCK active — all equity BUY signals will be suppressed")
    else:
        print("\n  ℹ️ Aether not available — equity pipeline uses standalone modules")

    # ============================================================
    # UNUSUAL ACTIVITY SCANNER
    # ============================================================
    ua_report = None
    try:
        from unusual_activity_scanner import UnusualActivityScanner, get_stock_activity_score
        ua_scanner = UnusualActivityScanner()
        ua_report = ua_scanner.scan_all(list(stock_data.keys()), stock_data=stock_data, verbose=True)
        print(f"  ✅ Activity Scanner: {len(ua_report.get('hot_stocks', []))} hot stocks detected")
    except ImportError:
        print("  ⬜ Activity Scanner: not available — install unusual_activity_scanner.py")
    except Exception as e:
        print(f"  ⚠️ Activity Scanner error: {e}")

    # ============================================================
    # PER-STOCK PROCESSING — ALL 14 GATES
    # ============================================================
    print("\n" + "=" * 78)
    print("🔄 PROCESSING STOCKS (14-gate pipeline)")
    print("=" * 78)

    results = []
    _err_count = 0
    _err_samples = {}
    macro_sector_cache = {}  # Cache MacroGuard results per sector (avoids 154 async calls)
    for sym, df in stock_data.items():
        try:
            # Validate DataFrame has required columns
            required = ['Close', 'High', 'Low', 'Volume']
            missing = [col for col in required if col not in df.columns]
            if missing:
                if _err_count < 3:
                    print(f"  ❌ {sym}: Missing columns {missing}. Has: {list(df.columns)[:8]}")
                _err_count += 1
                continue

            features, nn_feat, quant_feat = compute_all_features(df, nifty_df, vix_df)
            if features is None:
                continue

            c = df['Close'].values.astype(float)
            v = df['Volume'].values.astype(float)
            h = df['High'].values.astype(float)
            l = df['Low'].values.astype(float)
            chg = (c[-1] / c[-2] - 1) * 100
            atr = compute_atr(df)
            stock_returns = np.diff(np.log(c))

            # ── Gate 1-2: Neural Signal (AutoTrainer primary) ──
            nn_result = None; signal = 'HOLD'; conf = 'LOW'; votes = {}; avg_nn_conf = 0.5
            at_result = None

            # PRIMARY: AutoTrainer PPO+FiLM (regime-aware)
            if at_engine is not None:
                try:
                    at_raw = at_engine.generate_signal(c, v, symbol=sym)
                    at_conf = at_raw.get('confidence', 0)
                    at_act = at_raw.get('action', 'HOLD')
                    at_result = {
                        'action': at_act,
                        'confidence': at_conf,
                        'regime': at_raw.get('regime_name', 'UNKNOWN'),
                        'engine': 'autotrainer',
                    }
                    votes['autotrainer'] = at_act
                except Exception:
                    at_result = None

            # SECONDARY: EnsembleEngine (3 A2C models)
            old_nn_result = None
            if ensemble is not None and nn_feat is not None:
                try:
                    old_nn_result = ensemble.generate_signal(nn_feat, symbol=sym)
                except Exception:
                    old_nn_result = None

            # TERTIARY: CoreNexusV3
            if old_nn_result is None and core_nexus is not None:
                try:
                    old_nn_result = core_nexus.generate_signal(c, v, symbol=sym)
                except Exception:
                    old_nn_result = None

            # COMBINE: AutoTrainer takes priority
            if at_result is not None and old_nn_result is not None:
                at_act = at_result['action']
                nn_act = old_nn_result.get('action', 'HOLD')
                at_c = at_result['confidence']
                nn_c = old_nn_result.get('confidence', 0.5)

                # Merge votes
                if old_nn_result.get('ensemble_detail'):
                    votes.update(old_nn_result['ensemble_detail'])

                if at_act == nn_act and at_act != 'HOLD':
                    # Agreement: boost confidence
                    signal = at_act
                    avg_nn_conf = min(at_c * 0.6 + nn_c * 0.4 + 0.08, 0.99)
                elif at_act != 'HOLD' and nn_act == 'HOLD':
                    signal = at_act
                    avg_nn_conf = at_c * 0.85
                elif nn_act != 'HOLD' and at_act == 'HOLD':
                    signal = nn_act
                    avg_nn_conf = nn_c * 0.7
                elif at_act != nn_act and at_act != 'HOLD' and nn_act != 'HOLD':
                    # Disagreement (BUY vs SELL) — HOLD
                    signal = 'HOLD'
                    avg_nn_conf = 0.3
                else:
                    signal = 'HOLD'
                    avg_nn_conf = max(at_c, nn_c) * 0.5
                conf = 'HIGH' if avg_nn_conf > 0.7 else 'MEDIUM' if avg_nn_conf > 0.5 else 'LOW'
                nn_result = at_result

            elif at_result is not None:
                signal = at_result['action']
                avg_nn_conf = at_result['confidence']
                conf = 'HIGH' if avg_nn_conf > 0.7 else 'MEDIUM' if avg_nn_conf > 0.5 else 'LOW'
                nn_result = at_result

            elif old_nn_result is not None:
                nn_result = old_nn_result
                signal = nn_result.get('action', 'HOLD')
                avg_nn_conf = nn_result.get('confidence', 0.5)
                conf = 'HIGH' if avg_nn_conf > 0.7 else 'MEDIUM' if avg_nn_conf > 0.5 else 'LOW'
                if nn_result.get('ensemble_detail'):
                    votes.update(nn_result['ensemble_detail'])

            # Fallback to rules
            if nn_result is None:
                signal, conf, votes, avg_nn_conf = _rule_ensemble(features)

            # Also compute rule signal for comparison (even when NN active)
            rule_signal, rule_conf, rule_votes, rule_score = _rule_ensemble(features)

            # If NN says HOLD but rules have a signal, use rules
            # ONLY when AutoTrainer is not loaded (old A2C models had broken weights)
            # When AutoTrainer is active, trust its regime-aware HOLD signals
            if at_engine is None and signal == 'HOLD' and rule_signal != 'HOLD':
                signal = rule_signal
                conf = rule_conf
                avg_nn_conf = max(avg_nn_conf, rule_score)
                votes['rule_override'] = True

            # Map signal names to v2 format
            signal_map = {'BUY': 'BUY', 'STRONG_BUY': 'STRONG BUY', 'SELL': 'SELL',
                         'STRONG_SELL': 'STRONG SELL', 'HOLD': 'HOLD'}
            signal = signal_map.get(signal, signal)

            # Strengthen signal based on confidence
            if avg_nn_conf > 0.8 and signal == 'BUY': signal = 'STRONG BUY'
            elif avg_nn_conf > 0.8 and signal == 'SELL': signal = 'STRONG SELL'

            # ── Gate 3: Per-stock Regime ──
            if HAS_REGIME:
                try:
                    stock_regime = regime_det.detect(c, h, l)
                except:
                    stock_regime = FallbackRegime().detect(c)
            else:
                stock_regime = regime_det.detect(c)
            sr_key = 'risk_multiplier' if 'risk_multiplier' in stock_regime else 'risk_mult'
            stock_regime_mult = stock_regime.get(sr_key, 0.5)

            # ── Gate 4: Per-stock GARCH ──
            if HAS_VOL_ENGINE:
                try:
                    stock_garch = garch.fit_from_prices(c)
                except:
                    stock_garch = FallbackGARCH().fit_and_forecast(c)
            else:
                stock_garch = garch.fit_and_forecast(c)

            # ── Gate 8: Per-stock Tail Risk ──
            if HAS_TAIL:
                try:
                    var_r = tail_risk.compute_var(stock_returns)
                    cvar_r = tail_risk.compute_cvar(stock_returns)
                    cvar_val = cvar_r.get('cvar', cvar_r.get('cvar_conservative', cvar_r.get('cvar_historical', 0)))
                    var_val = var_r.get('var_historical', var_r.get('var', 0))
                    stock_tail = {
                        'var_95': var_val,
                        'cvar_95': cvar_val,
                        'risk_level': 'CRITICAL' if abs(cvar_val) > 5 else
                                      'HIGH' if abs(cvar_val) > 3 else 'NORMAL',
                    }
                except:
                    stock_tail = FallbackTailRisk().compute(stock_returns)
            else:
                stock_tail = tail_risk.compute(stock_returns)

            # ── Gate 10: MacroGuard (uses pre-computed sector mult) ──
            if use_original_mg and sector in macro_sector_cache:
                macro_mult = macro_sector_cache[sector]
                macro_gates = {'original': True, 'cached': True}
            elif use_original_mg:
                try:
                    macro_mult = asyncio.run(mg_original.get_multiplier(sym))
                    macro_gates = {'original': True}
                    macro_sector_cache[sector] = macro_mult
                except:
                    macro_mult, macro_gates = mg.get_multiplier(sym) if mg else (1.0, {})
            else:
                macro_mult, macro_gates = mg.get_multiplier(sym)

            # ── Gate 12: News sector multiplier ──
            sym_clean = sym.replace('.NS', '')
            sector = STOCK_SECTOR.get(sym_clean, 'Consumer')
            news_mult = news_sector_mults.get(sector, 1.0)

            # ── Combined macro/news floor (needed by Kelly + risk calc) ──
            macro_news_floor = min(macro_mult, news_mult)

            # ── Gate 9: Kelly Sizing ──
            risk_floor = min(regime_risk, macro_news_floor)
            if HAS_KELLY:
                try:
                    kelly_result = kelly.compute_kelly(
                        win_rate=bt_wr, avg_win=bt_avg_win, avg_loss=bt_avg_loss
                    )
                    # Scale by confidence and regime
                    kelly_pct = kelly_result.get('kelly_fraction', 0) * 0.5 * avg_nn_conf * risk_floor
                    kelly_pct = max(0, min(0.03, kelly_pct))
                    kelly_result = {
                        'pct': round(kelly_pct * 100, 2), 'amount': round(ACCOUNT_SIZE * kelly_pct),
                        'kelly_full': kelly_result.get('kelly_fraction', 0),
                        'kelly_applied': round(kelly_pct, 4),
                    }
                except:
                    kelly_result = FallbackKelly().compute(bt_wr, bt_avg_win, bt_avg_loss, avg_nn_conf, risk_floor)
            else:
                kelly_result = kelly.compute(bt_wr, bt_avg_win, bt_avg_loss, avg_nn_conf, risk_floor)

            # ── Gate 11: Feed drift ──
            if HAS_DRIFT and nn_result:
                try:
                    drift.update('signal_accuracy', avg_nn_conf)
                except Exception:
                    pass

            # ── Combined Risk Multiplier ──
            tail_factor = 0.5 if stock_tail['risk_level'] == 'CRITICAL' else 1.0
            combined_mult = max(0.10, macro_news_floor * regime_risk * tail_factor)

            # ── Unusual Activity Scanner (institutional footprint) ──
            activity_score = 0
            activity_signal = 'NOT_SCANNED'
            activity_adj = 1.0
            if ua_report:
                try:
                    activity_score, activity_signal, activity_adj = get_stock_activity_score(
                        ua_report, sym)
                except Exception:
                    pass
            # Apply activity risk adjustment to combined_mult
            combined_mult = max(0.10, combined_mult * activity_adj)

            # ── Apply Gate Blocks ──
            original_signal = signal
            block_reason = ''

            if combined_mult < 0.30 and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'; block_reason = f'risk_mult={combined_mult:.2f}<0.30'
            elif combined_mult < 0.55 and signal == 'STRONG BUY':
                signal = 'BUY'; conf = 'MEDIUM'
            elif stock_tail['risk_level'] == 'CRITICAL' and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'; block_reason = 'CRITICAL_tail'

            # Gate 0: Fundamental block
            fund_info = fund_scores.get(sym, {})
            if sym in fund_blocked and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'
                block_reason = f"FUND_BLOCK(score={fund_info.get('score','?')})"

            # News severity block
            if news_report and news_report.get('severity_tier') in ('BLACK_SWAN', 'CRISIS'):
                if 'BUY' in signal and combined_mult < 0.50:
                    signal = 'HOLD'; conf = 'LOW'
                    block_reason = f"NEWS_{news_report['severity_tier']}"

            # Unusual Activity: Block BUY if institutions are distributing
            if activity_signal == 'DISTRIBUTION' and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'
                block_reason = f'INST_DISTRIBUTION(score={activity_score:.0f})'

            # ── AETHER: Drift gate — blocks ALL buys if AetherNEXUS detects model drift
            if aether_drift_state == 'BLOCK' and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'
                block_reason = 'AETHER_DRIFT_BLOCK'
            elif aether_drift_state == 'REDUCE':
                combined_mult *= aether_drift_mult  # Scale down position

            # ── AETHER: GreeksCalculator for FNO stocks
            stock_greeks = None
            if HAS_GREEKS and greeks_calc is not None and sym_clean in FNO_LOT_SIZE:
                try:
                    iv_decimal = (vix_val if vix_val > 0 else 14) / 100
                    atm_strike = round(c[-1] / 50) * 50
                    dte = max(1, 5)  # Assume weekly expiry
                    opt_type = 'CE' if 'BUY' in signal else 'PE' if 'SELL' in signal else 'CE'
                    stock_greeks = greeks_calc.compute_greeks(
                        S=c[-1], K=atm_strike, T=dte/365,
                        sigma=iv_decimal, option_type=opt_type,
                        position='LONG', lot_size=FNO_LOT_SIZE[sym_clean], num_lots=1,
                    )
                except Exception:
                    stock_greeks = None

            results.append({
                'symbol': sym_clean, 'price': c[-1], 'chg': chg,
                'signal': signal, 'original': original_signal, 'confidence': conf,
                'votes': votes, 'features': features, 'atr': atr,
                'nn_conf': avg_nn_conf, 'nn_active': nn_result is not None,
                'macro_mult': macro_mult, 'macro_gates': macro_gates,
                'news_mult': news_mult, 'news_sector': sector,
                'regime': stock_regime, 'garch': stock_garch, 'tail': stock_tail,
                'kelly': kelly_result, 'combined_mult': combined_mult,
                'blocked': signal != original_signal, 'block_reason': block_reason,
                'fundamental': fund_info,
                'quant_features': quant_feat,
                'has_ensemble': ensemble is not None,
                'has_core_nexus': core_nexus is not None,
                'has_autotrainer': at_engine is not None,
                'at_signal': at_result.get('action', '—') if at_result else '—',
                'at_regime': at_result.get('regime', '—') if at_result else '—',
                'rule_signal': rule_signal, 'rule_score': rule_votes.get('rule', 0),
                'greeks': stock_greeks,
                'aether_drift': aether_drift_state,
                'aether_pcr': aether_pcr,
                'aether_max_pain': aether_max_pain,
                'activity_score': activity_score,
                'activity_signal': activity_signal,
                'activity_adj': activity_adj,
            })
        except Exception as e:
            if len(results) == 0 and _err_count < 5:
                print(f"  ❌ {sym}: {type(e).__name__}: {e}")
            _err_count += 1

    # ── Sort Results ──
    if _err_count > 0:
        print(f"\n  ⚠️ {_err_count}/{len(stock_data)} stocks crashed in pipeline")
    order = {'STRONG BUY': 0, 'BUY': 1, 'HOLD': 2, 'SELL': 3, 'STRONG SELL': 4}
    results.sort(key=lambda x: (order.get(x['signal'], 5), -abs(x['features']['momentum_20d'])))

    buys = [r for r in results if 'BUY' in r['signal']]
    sells = [r for r in results if 'SELL' in r['signal']]
    holds = [r for r in results if r['signal'] == 'HOLD']
    blocked = [r for r in results if r['blocked']]

    # ── Display ──
    print("\n" + "=" * 78)
    vix_val_final = vix_df['Close'].values.astype(float)[-1] if vix_df is not None else 0
    spot = nifty_df['Close'].values.astype(float)[-1] if nifty_df is not None else 0
    print(f"  📊 RESULTS: {len(buys)} BUY | {len(sells)} SELL | {len(holds)} HOLD | {len(blocked)} BLOCKED")
    src = "AutoTrainer PPO+FiLM" if at_engine else ("CoreNexus + Ensemble" if (core_nexus or ensemble) else "Rule-Based")
    print(f"  🧠 Signal Source: {src}")
    print(f"  NIFTY: {spot:.0f} | VIX: {vix_val_final:.1f} | Regime: {regime_result.get('regime','?')}")
    if news_report:
        print(f"  News: {news_report.get('severity_tier','?')} | Confidence: {news_report.get('confidence',0)}%")
    if aether_pcr:
        print(f"  Aether: PCR={aether_pcr} | MaxPain={aether_max_pain} | Drift={aether_drift_state or 'N/A'}")
    print("=" * 78)

    if buys:
        print(f"\n  🟢 TOP BUYS ({len(buys)})")
        print(f"  {'Symbol':12s} {'Price':>8s} {'Signal':>12s} {'Conf':>6s} {'Kelly%':>7s} {'RiskM':>6s} {'Macro':>6s} {'News':>6s} {'Regime':>12s}")
        print(f"  {'-'*85}")
        for r in buys[:20]:
            rg = r['regime'].get('regime', '?')[:10]
            print(f"  {r['symbol']:12s} {r['price']:8.1f} {r['signal']:>12s} {r['confidence']:>6s} "
                  f"{r['kelly']['pct']:6.1f}% {r['combined_mult']:5.2f}x {r['macro_mult']:5.2f}x "
                  f"{r['news_mult']:5.2f}x {rg:>12s}")

    if sells and not quick:
        print(f"\n  🔴 SELLS ({len(sells)})")
        for r in sells[:10]:
            print(f"  {r['symbol']:12s} {r['price']:8.1f} {r['signal']:>12s} {r['confidence']:>6s}")

    if blocked and not quick:
        print(f"\n  ⛔ BLOCKED ({len(blocked)})")
        for r in blocked[:10]:
            print(f"  {r['symbol']:12s} {r['original']:>12s} → HOLD  ({r['block_reason']})")

    # ── FULL STOCK TABLE (always show top movers) ──
    if not quick:
        # Show rule-based watchlist (stocks the technicals like but NN doesn't)
        watchlist = [r for r in results if 'BUY' in r.get('rule_signal', '') and r['signal'] == 'HOLD']
        if watchlist:
            watchlist.sort(key=lambda x: x.get('rule_score', 0), reverse=True)
            print(f"\n  👀 WATCHLIST — Rules say BUY, NN says HOLD ({len(watchlist)} stocks)")
            print(f"  {'Symbol':12s} {'Price':>8s} {'Chg%':>6s} {'RuleSig':>12s} {'Score':>5s} "
                  f"{'Mom20d':>7s} {'RSI':>5s} {'Hurst':>5s} {'RiskM':>6s} {'Sector':>10s}")
            print(f"  {'-'*95}")
            for r in watchlist[:15]:
                f = r['features']
                sect = r.get('news_sector', '?')[:8]
                print(f"  {r['symbol']:12s} {r['price']:8.1f} {r['chg']:+5.1f}% "
                      f"{r['rule_signal']:>12s} {r.get('rule_score', 0):>5d} "
                      f"{f['momentum_20d']:+6.1%} {f['rsi_14']:5.1f} {f['hurst']:4.2f} "
                      f"{r['combined_mult']:5.2f}x {sect:>10s}")

        print(f"\n  📋 ALL STOCKS — sorted by momentum (top 50)")
        print(f"  {'Symbol':12s} {'Price':>8s} {'Chg%':>6s} {'Signal':>12s} {'NN':>4s} {'NNconf':>6s} "
              f"{'Mom20d':>7s} {'RSI':>5s} {'Hurst':>5s} {'RiskM':>6s} {'Sector':>10s}")
        print(f"  {'-'*100}")

        # Sort by absolute momentum for interesting stocks first
        sorted_results = sorted(results, key=lambda x: abs(x['features']['momentum_20d']), reverse=True)

        for i, r in enumerate(sorted_results[:50]):  # Show top 50
            f = r['features']
            nn_flag = '🧠' if r['nn_active'] else '📏'
            sig_color = '🟢' if 'BUY' in r['signal'] else '🔴' if 'SELL' in r['signal'] else '⚪'
            sect = r.get('news_sector', '?')[:8]
            block_tag = f" ← {r['block_reason']}" if r.get('block_reason') else ''

            print(f"  {sig_color}{r['symbol']:11s} {r['price']:8.1f} {r['chg']:+5.1f}% "
                  f"{r['signal']:>12s} {nn_flag} {r['nn_conf']:5.2f} "
                  f"{f['momentum_20d']:+6.1%} {f['rsi_14']:5.1f} {f['hurst']:4.2f} "
                  f"{r['combined_mult']:5.2f}x {sect:>10s}{block_tag}")

        if len(results) > 50:
            print(f"  ... and {len(results)-50} more stocks")

    # ── Module Summary ──
    bounce_trades = []  # Initialized here, populated by bounce scanner below
    print("\n" + "=" * 78)
    print("  📦 MODULE STATUS")
    print("=" * 78)
    modules = [
        ("Gate 0", "Fundamental Pre-Screen", len(fund_scores) > 0),
        ("Gate 1-2", "AutoTrainer PPO+FiLM + CoreNexus + Ensemble", at_engine is not None or HAS_CORE_NEXUS or HAS_ENSEMBLE),
        ("Gate 3", "RegimeDetector (HMM+DFA)", HAS_REGIME),
        ("Gate 4", "VolatilityEngine (GARCH+VRP+BSM)", HAS_VOL_ENGINE),
        ("Gate 5-7", "QuantFeatureExtractor + Orthogonal", HAS_QUANT and HAS_FEATURES_V2),
        ("Gate 8", "TailRiskShield (VaR+CVaR+CF)", HAS_TAIL),
        ("Gate 9", "KellyCriterion (dynamic)", HAS_KELLY),
        ("Gate 10", "MacroGuard v3.5 (7 gates)", use_original_mg if HAS_MACROGUARD else False),
        ("Gate 11", "DriftMonitor (ADWIN)", HAS_DRIFT),
        ("Gate 12", "NewsIntelligence (macro cascade)", HAS_NEWS or news_report is not None),
        ("Gate 13", "TFT + Cross-Asset Attention", HAS_GATE13),
        ("Gate 14", "MIME Analyst (AI reasoning)", HAS_ANALYST and with_analyst),
        ("Aether", "AetherNEXUS v4.1 (options pipeline)", HAS_AETHER_NEXUS and aether_nexus is not None),
        ("Aether", "AetherOptionsTrader v3.0 (NSE live)", HAS_AETHER_OPTIONS or (HAS_AETHER_NEXUS and aether_nexus is not None)),
        ("Aether", "GreeksCalculator (BSM)", HAS_GREEKS),
        ("Bounce", "Mean Reversion Scanner", len(bounce_trades) > 0 if bounce_trades else False),
        ("Activity", "Unusual Activity Scanner", ua_report is not None),
    ]
    original_count = sum(1 for _, _, active in modules if active)
    for gate, name, active in modules:
        icon = "✅" if active else "⚠️ FALLBACK" if gate not in ("Gate 13", "Gate 14") else "⬜ OFF"
        print(f"  {icon} {gate:10s} {name}")
    print(f"\n  {original_count}/{len(modules)} gates using ORIGINAL modules")

    # ── Risk Summary ──
    print("\n" + "=" * 78)
    print("📋 RISK SUMMARY")
    print("=" * 78)
    all_m = [r['combined_mult'] for r in results]
    avg_m = np.mean(all_m) if all_m else 1.0
    if avg_m < 0.50: print(f"  🔴 ALERT: Avg risk mult {avg_m:.2f} — MINIMIZE EXPOSURE")
    elif avg_m < 0.75: print(f"  🟡 CAUTION: Avg risk mult {avg_m:.2f} — reduced sizing")
    else: print(f"  🟢 OK: Avg risk mult {avg_m:.2f}")
    print(f"  Regime: {regime_result.get('regime','?')} | Tail: {tail_result.get('risk_level','?')} | "
          f"Drift: {drift_report.get('action', 'N/A')}")
    if news_report:
        print(f"  News: {news_report.get('severity_tier','NONE')} | "
              f"Channels: {', '.join(news_report.get('transmission_channels', {}).keys()) or 'none'}")

    # ============================================================
    # MEAN REVERSION BOUNCE SCANNER
    # Detects extreme oversold stocks with high bounce probability
    # ============================================================
    try:
        from mean_reversion import MeanReversionScanner
        mr_scanner = MeanReversionScanner()
        mr_vix = vix_val if vix_val > 0 else 15.0
        mr_regime = regime_result.get('regime', 'UNKNOWN')

        # Build VIX history for slope calculation
        mr_vix_hist = None
        if vix_df is not None and len(vix_df) >= 5:
            mr_vix_hist = list(vix_df['Close'].values.astype(float).flatten()[-5:])

        # Build sector map from results
        mr_sectors = {r['symbol']: r.get('news_sector', '') for r in results}

        # Get avg macro multiplier for position sizing
        mr_macro = np.mean(all_m) if all_m else 1.0

        # Build fundamental score map for quality gate
        mr_fund = {sym: info.get('score') for sym, info in fund_scores.items()
                   if info.get('score') is not None}

        mr_candidates = mr_scanner.scan(
            stock_data, vix=mr_vix, regime=mr_regime,
            sector_map=mr_sectors, fno_lot_sizes=FNO_LOT_SIZE,
            macro_mult=mr_macro, vix_history=mr_vix_hist,
            fundamental_scores=mr_fund,
            activity_data=ua_report,
        )
        mr_scanner.print_report(mr_candidates)

        # Collect all actionable trades (both sides) for JSON output
        os_trades = [c for c in mr_candidates.get('oversold', []) if c['grade'] in ('A', 'B', 'C', 'S')]
        ob_trades = [c for c in mr_candidates.get('overbought', []) if c['grade'] in ('A', 'B', 'C', 'S')]
        bounce_trades = os_trades + ob_trades
    except ImportError:
        print("\n  ⚠️ mean_reversion.py not found — bounce scanner disabled")
        bounce_trades = []
    except Exception as e:
        print(f"\n  ⚠️ Bounce scanner error: {e}")
        bounce_trades = []

    # ============================================================
    # NIFTY OPTIONS ANALYSIS (BSM + VRP-Guided)
    # Works even when NSE API is down — uses BSM math
    # ============================================================
    print("\n" + "=" * 78)
    print("🎯 NIFTY OPTIONS ANALYSIS (BSM + VRP-Guided)")
    print("=" * 78)

    try:
        spot = nifty_df['Close'].values.astype(float)[-1] if nifty_df is not None else 24866
        vix_now = vix_val if vix_val > 0 else 17.0
        sigma = vix_now / 100
        R = 0.07  # RBI rate
        rl = round(spot / 50) * 50  # Round to nearest 50

        # DTE
        today = datetime.now()
        weekday = today.weekday()
        dte_weekly = max(1, (3 - weekday) % 7 + 1)  # Next Thursday
        dte_monthly = max(5, 28 - today.day)
        T_w = dte_weekly / 365
        T_m = dte_monthly / 365

        # Realized vol & VRP
        if nifty_df is not None and len(nifty_df) > 25:
            nc = nifty_df['Close'].values.astype(float)
            rv = float(np.std(np.diff(np.log(nc[-21:]))) * np.sqrt(252) * 100)
        else:
            rv = 14.0
        vrp_val = vix_now - rv
        garch_fwd = garch_result.get('garch_forecast', garch_result.get('avg_forecast_vol', rv)) if garch_result else rv

        # Daily/weekly expected move
        dm = spot * sigma / np.sqrt(252)
        wm = spot * sigma / np.sqrt(52)

        print(f"\n  📊 MARKET CONTEXT")
        print(f"  {'─'*60}")
        print(f"  Spot:   {spot:,.1f}  (ATM: {rl})")
        print(f"  IV:     {vix_now:.1f}%    RV(20d): {rv:.1f}%    VRP: {vrp_val:+.1f}%")
        print(f"  GARCH:  {garch_fwd:.1f}%")
        print(f"  Regime: {regime_result.get('regime','?')}")
        print(f"  Daily move: +/-{dm:.0f} pts  |  Weekly: +/-{wm:.0f} pts")
        print(f"  1-sigma range: {spot-dm:.0f} — {spot+dm:.0f}")
        print(f"  2-sigma range: {spot-2*dm:.0f} — {spot+2*dm:.0f}")
        print(f"\n  📅 EXPIRY: Weekly {dte_weekly} DTE  |  Monthly {dte_monthly} DTE")

        # VRP Signal
        print(f"\n  💰 VOLATILITY EDGE")
        print(f"  {'─'*60}")
        if vrp_val > 3:
            print(f"  🟢 STRONG VRP +{vrp_val:.1f}% — IV overpriced, SELL premium")
        elif vrp_val > 1:
            print(f"  🟡 Mild VRP +{vrp_val:.1f}% — slight edge selling premium")
        elif vrp_val > -1:
            print(f"  ⚪ Neutral VRP {vrp_val:+.1f}% — no vol edge")
        else:
            print(f"  🔴 Negative VRP {vrp_val:+.1f}% — BUY premium (straddle/strangle)")

        # Strategy recommendations
        regime_name = regime_result.get('regime', 'UNKNOWN')
        strategies = []

        print(f"\n  📋 STRATEGY RECOMMENDATIONS")
        print(f"  {'─'*60}")

        if 'CRISIS' in regime_name or vix_now > 20:
            # Crisis: Hedge mode
            put_k = rl - 200
            put_prem = _bsm_price(spot, put_k, T_w, R, sigma, 'PE')
            print(f"\n  ⚠️  HIGH VOL REGIME — prioritize hedging")
            print(f"\n  1. PROTECTIVE PUT (Weekly)")
            print(f"     Buy {put_k} PE @ Rs {put_prem:.1f}")
            print(f"     Cost: Rs {put_prem * 75:.0f} (1 lot)")
            print(f"     Protects below {put_k}")

            # Bear Put Spread
            bp_buy = rl
            bp_sell = rl - 300
            bp_buy_p = _bsm_price(spot, bp_buy, T_w, R, sigma, 'PE')
            bp_sell_p = _bsm_price(spot, bp_sell, T_w, R, sigma, 'PE')
            net_debit = bp_buy_p - bp_sell_p
            print(f"\n  2. BEAR PUT SPREAD (Weekly)")
            print(f"     Buy {bp_buy} PE @ Rs {bp_buy_p:.1f}")
            print(f"     Sell {bp_sell} PE @ Rs {bp_sell_p:.1f}")
            print(f"     Net Debit: Rs {net_debit:.1f}  |  Max Profit: Rs {300 - net_debit:.1f}")
            print(f"     Cost: Rs {net_debit * 75:.0f}  |  Max Profit: Rs {(300-net_debit)*75:.0f}")

        elif vrp_val > 1.5:
            # Sell premium mode
            ce_k = rl + round(dm / 50) * 50 + 100
            pe_k = rl - round(dm / 50) * 50 - 100
            ce_prem = _bsm_price(spot, ce_k, T_w, R, sigma, 'CE')
            pe_prem = _bsm_price(spot, pe_k, T_w, R, sigma, 'PE')
            total_prem = ce_prem + pe_prem

            print(f"\n  1. SHORT STRANGLE (Weekly) — VRP edge")
            print(f"     Sell {ce_k} CE @ Rs {ce_prem:.1f}")
            print(f"     Sell {pe_k} PE @ Rs {pe_prem:.1f}")
            print(f"     Total Premium: Rs {total_prem:.1f} (Rs {total_prem*75:.0f} per lot)")
            print(f"     Breakevens: {pe_k-total_prem:.0f} — {ce_k+total_prem:.0f}")
            print(f"     Risk: UNLIMITED | SL: Exit if premium doubles")

            # Iron Condor (defined risk version)
            ic_ce_buy = ce_k + 200
            ic_pe_buy = pe_k - 200
            ic_ce_b_prem = _bsm_price(spot, ic_ce_buy, T_w, R, sigma, 'CE')
            ic_pe_b_prem = _bsm_price(spot, ic_pe_buy, T_w, R, sigma, 'PE')
            ic_credit = total_prem - ic_ce_b_prem - ic_pe_b_prem
            ic_max_loss = 200 - ic_credit

            print(f"\n  2. IRON CONDOR (Weekly) — defined risk")
            print(f"     Sell {ce_k} CE / Buy {ic_ce_buy} CE")
            print(f"     Sell {pe_k} PE / Buy {ic_pe_buy} PE")
            print(f"     Net Credit: Rs {ic_credit:.1f} (Rs {ic_credit*75:.0f} per lot)")
            print(f"     Max Loss: Rs {ic_max_loss:.1f} (Rs {ic_max_loss*75:.0f} per lot)")
            print(f"     RR Ratio: 1:{ic_max_loss/ic_credit:.1f}")

        # Bull Call Spread (if directional up)
        bc_buy = rl
        bc_sell = rl + 300
        bc_buy_p = _bsm_price(spot, bc_buy, T_w, R, sigma, 'CE')
        bc_sell_p = _bsm_price(spot, bc_sell, T_w, R, sigma, 'CE')
        bc_debit = bc_buy_p - bc_sell_p

        print(f"\n  3. BULL CALL SPREAD (Weekly) — if bullish")
        print(f"     Buy {bc_buy} CE @ Rs {bc_buy_p:.1f}")
        print(f"     Sell {bc_sell} CE @ Rs {bc_sell_p:.1f}")
        print(f"     Net Debit: Rs {bc_debit:.1f}  |  Max Profit: Rs {300 - bc_debit:.1f}")
        print(f"     Cost: Rs {bc_debit * 75:.0f}  |  Max Profit: Rs {(300-bc_debit)*75:.0f}")

        # Straddle
        atm_ce = _bsm_price(spot, rl, T_w, R, sigma, 'CE')
        atm_pe = _bsm_price(spot, rl, T_w, R, sigma, 'PE')
        straddle_cost = atm_ce + atm_pe

        print(f"\n  4. LONG STRADDLE (Weekly) — if expecting big move")
        print(f"     Buy {rl} CE @ Rs {atm_ce:.1f}")
        print(f"     Buy {rl} PE @ Rs {atm_pe:.1f}")
        print(f"     Total Cost: Rs {straddle_cost:.1f} (Rs {straddle_cost*75:.0f} per lot)")
        print(f"     Breakevens: {rl-straddle_cost:.0f} / {rl+straddle_cost:.0f}")
        print(f"     Need {straddle_cost/spot*100:.1f}% move to profit")

        # ============================================================
        # STOCK F&O SCANNER — Liquid + High Momentum Only
        # Scans all FNO stocks, filters by liquidity & momentum,
        # recommends options + futures trades
        # ============================================================
        print(f"\n  {'═'*60}")
        print(f"  📊 STOCK F&O SCANNER — Liquid High-Momentum Trades")
        print(f"  {'═'*60}")

        # Build F&O candidates from pipeline results
        fno_candidates = []
        for r in results:
            sym = r['symbol']
            if sym not in FNO_LOT_SIZE:
                continue

            lot = FNO_LOT_SIZE[sym]
            px = r['price']
            f = r['features']
            mom = f['momentum_20d']
            rsi = f['rsi_14']
            vol_ratio = f.get('volume_confirm', 1.0)  # volume vs 20d avg

            # Fetch avg volume from stock data
            sym_ns = sym + '.NS'
            avg_vol = 0
            if sym_ns in stock_data and 'Volume' in stock_data[sym_ns].columns:
                vols = stock_data[sym_ns]['Volume'].values[-20:]
                avg_vol = float(np.mean(vols)) if len(vols) > 0 else 0

            # Lot value (proxy for options liquidity — higher = more institutional interest)
            lot_value = lot * px

            # Liquidity score: avg daily volume * price = daily turnover
            daily_turnover = avg_vol * px

            fno_candidates.append({
                'symbol': sym, 'price': px, 'lot': lot, 'signal': r['signal'],
                'momentum': mom, 'rsi': rsi, 'vol_ratio': vol_ratio,
                'avg_vol': avg_vol, 'lot_value': lot_value,
                'daily_turnover': daily_turnover,
                'combined_mult': r['combined_mult'],
                'sector': r.get('news_sector', '?'),
                'chg': r['chg'], 'features': f,
                'nn_active': r['nn_active'],
            })

        # FILTER 1: Liquidity — avg daily turnover > 50 crore (500M)
        MIN_TURNOVER = 500_000_000  # 50 crore daily
        liquid = [c for c in fno_candidates if c['daily_turnover'] > MIN_TURNOVER]

        # FILTER 2: High Momentum — |20d momentum| > 3%
        MIN_MOM = 0.03
        high_mom = [c for c in liquid if abs(c['momentum']) > MIN_MOM]

        print(f"\n  Scanned: {len(fno_candidates)} FNO stocks")
        print(f"  Liquid (>{MIN_TURNOVER/10000000:.0f}cr turnover): {len(liquid)}")
        print(f"  High Momentum (>{MIN_MOM:.0%}): {len(high_mom)}")

        if not high_mom:
            high_mom = sorted(liquid, key=lambda x: abs(x['momentum']), reverse=True)[:15]
            print(f"  Relaxed filter — showing top {len(high_mom)} by momentum")

        # Split into BULLISH and BEARISH — ONLY stocks with pipeline BUY/SELL signals
        bullish = sorted([c for c in high_mom if c['momentum'] > 0 and 'BUY' in c['signal']],
                         key=lambda x: x['momentum'], reverse=True)
        bearish = sorted([c for c in high_mom if c['momentum'] < 0 and 'SELL' in c['signal']],
                         key=lambda x: x['momentum'])

        # Premium selling: allowed even on HOLD stocks (non-directional strategy)
        # but bullish/bearish directional trades require pipeline confirmation

        # ── BULLISH F&O TRADES (CE + Bull Spreads + Long Futures) ──
        if bullish:
            print(f"\n  🟢 BULLISH F&O TRADES — {len(bullish)} stocks (Buy CE / Bull Spreads / Long Futures)")
            print(f"  {'─'*100}")
            print(f"  {'Symbol':11s} {'Price':>7s} {'Mom':>6s} {'RSI':>5s} {'VolR':>5s} {'Turnover':>10s} "
                  f"{'Signal':>8s} {'CE Strike':>9s} {'Prem':>6s} {'Cost':>8s} {'Futures':>10s}")
            print(f"  {'─'*100}")

            for c in bullish[:15]:
                px = c['price']
                lot = c['lot']
                # ATM CE
                step = 50 if px > 500 else (10 if px > 100 else 5)
                atm = round(px / step) * step
                ce_prem = _bsm_price(px, atm, T_w, R, sigma, 'CE')
                ce_cost = ce_prem * lot

                # Futures P&L estimate (1% move)
                fut_pnl_1pct = px * 0.01 * lot

                # Turnover in crore
                to_cr = c['daily_turnover'] / 10000000

                sig_tag = c['signal'][:8]

                print(f"  {c['symbol']:11s} {px:7.1f} {c['momentum']:+5.1%} {c['rsi']:5.1f} "
                      f"{c['vol_ratio']:4.1f}x {to_cr:8.0f}cr {sig_tag:>8s} "
                      f"{atm:9.0f} {ce_prem:6.1f} {ce_cost:8.0f} {fut_pnl_1pct:9.0f}/1%")

            # Top 3 detailed recommendations
            print(f"\n  {'─'*100}")
            print(f"  🎯 TOP BULLISH PICKS (detailed)")
            for i, c in enumerate(bullish[:3], 1):
                px = c['price']
                lot = c['lot']
                step = 50 if px > 500 else (10 if px > 100 else 5)
                atm = round(px / step) * step
                otm = atm + step * 2  # 2 strikes OTM

                ce_atm = _bsm_price(px, atm, T_w, R, sigma, 'CE')
                ce_otm = _bsm_price(px, otm, T_w, R, sigma, 'CE')
                spread_debit = ce_atm - ce_otm
                spread_max_profit = (otm - atm) - spread_debit

                # Greeks
                d1_val = (np.log(px/atm) + (R + 0.5*sigma**2)*T_w) / (sigma*np.sqrt(T_w)) if T_w > 0 else 0
                delta = float(_norm.cdf(d1_val)) if T_w > 0 else 0.5
                theta_day = -(px * _norm.pdf(d1_val) * sigma) / (2*np.sqrt(T_w)*365) if T_w > 0 else 0

                # Futures margin estimate (~15% of lot value)
                fut_margin = px * lot * 0.15

                print(f"\n  #{i} {c['symbol']} — {c['sector']} | Mom: {c['momentum']:+.1%} | RSI: {c['rsi']:.1f}")
                print(f"     Price: Rs {px:,.1f} | Lot: {lot} | Lot Value: Rs {px*lot:,.0f}")
                print(f"     ── Option A: Buy {atm} CE (ATM) ──")
                print(f"        Premium: Rs {ce_atm:.1f} | Cost: Rs {ce_atm*lot:,.0f} | Delta: {delta:.2f}")
                print(f"        Theta: Rs {abs(theta_day)*lot:.0f}/day decay | SL: Rs {ce_atm*0.4:.1f}")
                print(f"        Target: Rs {ce_atm*2.5:.1f} (2.5x) = Rs {ce_atm*2.5*lot:,.0f}")
                print(f"     ── Option B: Bull Call Spread {atm}/{otm} ──")
                print(f"        Debit: Rs {spread_debit:.1f} | Cost: Rs {spread_debit*lot:,.0f}")
                print(f"        Max Profit: Rs {spread_max_profit:.1f} (Rs {spread_max_profit*lot:,.0f})")
                print(f"        RR: 1:{spread_max_profit/spread_debit:.1f}" if spread_debit > 0 else "")
                print(f"     ── Option C: Long Futures ──")
                print(f"        Margin: ~Rs {fut_margin:,.0f} | 1% move = Rs {px*0.01*lot:,.0f}")
                print(f"        SL: {px*(1-0.015):.1f} (-1.5%) | Target: {px*(1+0.03):.1f} (+3%)")

        # ── BEARISH F&O TRADES (PE + Bear Spreads + Short Futures) ──
        if bearish:
            print(f"\n  🔴 BEARISH F&O TRADES — {len(bearish)} stocks (Buy PE / Bear Spreads / Short Futures)")
            print(f"  {'─'*100}")
            print(f"  {'Symbol':11s} {'Price':>7s} {'Mom':>6s} {'RSI':>5s} {'VolR':>5s} {'Turnover':>10s} "
                  f"{'Signal':>8s} {'PE Strike':>9s} {'Prem':>6s} {'Cost':>8s} {'Futures':>10s}")
            print(f"  {'─'*100}")

            for c in bearish[:15]:
                px = c['price']
                lot = c['lot']
                step = 50 if px > 500 else (10 if px > 100 else 5)
                atm = round(px / step) * step
                pe_prem = _bsm_price(px, atm, T_w, R, sigma, 'PE')
                pe_cost = pe_prem * lot
                fut_pnl_1pct = px * 0.01 * lot
                to_cr = c['daily_turnover'] / 10000000
                sig_tag = c['signal'][:8]

                print(f"  {c['symbol']:11s} {px:7.1f} {c['momentum']:+5.1%} {c['rsi']:5.1f} "
                      f"{c['vol_ratio']:4.1f}x {to_cr:8.0f}cr {sig_tag:>8s} "
                      f"{atm:9.0f} {pe_prem:6.1f} {pe_cost:8.0f} {fut_pnl_1pct:9.0f}/1%")

            # Top 3 detailed recommendations
            print(f"\n  {'─'*100}")
            print(f"  🎯 TOP BEARISH PICKS (detailed)")
            for i, c in enumerate(bearish[:3], 1):
                px = c['price']
                lot = c['lot']
                step = 50 if px > 500 else (10 if px > 100 else 5)
                atm = round(px / step) * step
                otm = atm - step * 2  # 2 strikes OTM

                pe_atm = _bsm_price(px, atm, T_w, R, sigma, 'PE')
                pe_otm = _bsm_price(px, otm, T_w, R, sigma, 'PE')
                spread_debit = pe_atm - pe_otm
                spread_max_profit = (atm - otm) - spread_debit

                d1_val = (np.log(px/atm) + (R + 0.5*sigma**2)*T_w) / (sigma*np.sqrt(T_w)) if T_w > 0 else 0
                delta = float(_norm.cdf(d1_val) - 1) if T_w > 0 else -0.5
                theta_day = -(px * _norm.pdf(d1_val) * sigma) / (2*np.sqrt(T_w)*365) if T_w > 0 else 0

                fut_margin = px * lot * 0.15

                print(f"\n  #{i} {c['symbol']} — {c['sector']} | Mom: {c['momentum']:+.1%} | RSI: {c['rsi']:.1f}")
                print(f"     Price: Rs {px:,.1f} | Lot: {lot} | Lot Value: Rs {px*lot:,.0f}")
                print(f"     ── Option A: Buy {atm} PE (ATM) ──")
                print(f"        Premium: Rs {pe_atm:.1f} | Cost: Rs {pe_atm*lot:,.0f} | Delta: {delta:.2f}")
                print(f"        Theta: Rs {abs(theta_day)*lot:.0f}/day decay | SL: Rs {pe_atm*0.4:.1f}")
                print(f"        Target: Rs {pe_atm*2.5:.1f} (2.5x) = Rs {pe_atm*2.5*lot:,.0f}")
                print(f"     ── Option B: Bear Put Spread {atm}/{otm} ──")
                print(f"        Debit: Rs {spread_debit:.1f} | Cost: Rs {spread_debit*lot:,.0f}")
                print(f"        Max Profit: Rs {spread_max_profit:.1f} (Rs {spread_max_profit*lot:,.0f})")
                print(f"        RR: 1:{spread_max_profit/spread_debit:.1f}" if spread_debit > 0 else "")
                print(f"     ── Option C: Short Futures ──")
                print(f"        Margin: ~Rs {fut_margin:,.0f} | 1% move = Rs {px*0.01*lot:,.0f}")
                print(f"        SL: {px*(1+0.015):.1f} (+1.5%) | Target: {px*(1-0.03):.1f} (-3%)")

        # ── PREMIUM SELLING (High VRP stocks) ──
        if not bullish and not bearish:
            print(f"\n  ⚠️ NO DIRECTIONAL F&O TRADES — Pipeline signals are all HOLD")
            print(f"  Only premium selling (non-directional) shown below if VRP edge exists\n")

        if vrp_val > 1.5:
            # Stocks with low momentum = good for selling strangles
            range_bound = sorted([c for c in liquid if abs(c['momentum']) < 0.03],
                                 key=lambda x: x['daily_turnover'], reverse=True)
            if range_bound:
                print(f"\n  💰 PREMIUM SELLING — Range-bound Liquid Stocks (VRP: +{vrp_val:.1f}%, Monthly expiry)")
                print(f"  {'─'*100}")
                print(f"  {'Symbol':11s} {'Price':>7s} {'Mom':>6s} {'RSI':>5s} {'Turnover':>10s} "
                      f"{'CE Sell':>8s} {'PE Sell':>8s} {'Credit':>7s} {'LotCred':>9s}")
                print(f"  {'─'*100}")

                for c in range_bound[:10]:
                    px = c['price']
                    lot = c['lot']
                    step = 50 if px > 500 else (10 if px > 100 else 5)
                    atm = round(px / step) * step
                    ce_k = atm + step * 2  # 2 strikes OTM (tighter = more premium)
                    pe_k = atm - step * 2
                    ce_p = _bsm_price(px, ce_k, T_m, R, sigma, 'CE')  # Monthly for premium selling
                    pe_p = _bsm_price(px, pe_k, T_m, R, sigma, 'PE')
                    credit = ce_p + pe_p
                    to_cr = c['daily_turnover'] / 10000000

                    print(f"  {c['symbol']:11s} {px:7.1f} {c['momentum']:+5.1%} {c['rsi']:5.1f} "
                          f"{to_cr:8.0f}cr {ce_k:8.0f} {pe_k:8.0f} {credit:6.1f} {credit*lot:9.0f}")

    except Exception as e:
        print(f"  ⚠️ Options analysis error: {e}")
        import traceback; traceback.print_exc()

    # ── Save ──
    os.makedirs('daily_output', exist_ok=True)
    ds = datetime.now().strftime('%Y%m%d')
    out = {
        'date': ds, 'version': 'V8_14GATE_v3',
        'nifty': float(spot), 'vix': float(vix_val_final),
        'regime': {k: v for k, v in regime_result.items() if not callable(v)},
        'tail_risk': tail_result,
        'drift': {k: v for k, v in drift_report.items() if k in ('action', 'risk_mult', 'reason', 'any_drift')},
        'macro_avg': float(avg_m),
        'news': {
            'severity_tier': news_report.get('severity_tier') if news_report else 'NONE',
            'confidence': news_report.get('confidence', 0) if news_report else 0,
            'global_risk_score': news_report.get('global_risk_score', 0) if news_report else 0,
            'sector_multipliers': news_sector_mults,
            'events_detected': news_report.get('events_detected', []) if news_report else [],
            'transmission_channels': news_report.get('transmission_channels', {}) if news_report else {},
            'asset_impacts': news_report.get('asset_impacts', {}) if news_report else {},
        },
        'modules': {name: active for _, name, active in modules},
        'original_module_count': original_count,
        'buys': [{
            'symbol': r['symbol'], 'price': r['price'], 'signal': r['signal'],
            'kelly_pct': r['kelly']['pct'], 'kelly_amount': r['kelly']['amount'],
            'combined_mult': r['combined_mult'], 'macro_mult': r['macro_mult'],
            'news_mult': r['news_mult'], 'news_sector': r['news_sector'],
            'regime': r['regime'].get('regime', '?'),
            'tail': r['tail']['risk_level'],
            'sl': r['price'] - 1.5 * r['atr'],
            'target1': r['price'] + 2.0 * r['atr'],
            'fundamental_score': r.get('fundamental', {}).get('score'),
            'fno_lot': FNO_LOT_SIZE.get(r['symbol']),
            'nn_active': r['nn_active'],
            'has_ensemble': r['has_ensemble'],
            'greeks': r.get('greeks'),
            'aether_drift': r.get('aether_drift'),
            'quant_trend': r.get('quant_features', {}).get('trend', {}).get('direction') if r.get('quant_features') else None,
            'options': stock_options_recommendation(
                symbol=r['symbol'], price=r['price'], signal=r['signal'],
                atr=r['atr'], confidence=r['confidence'],
                vix_val=vix_val_final if vix_val_final > 0 else 14.0,
            ) if r['symbol'] in FNO_LOT_SIZE else None,
        } for r in buys],
        'sells': [r['symbol'] for r in sells],
        'blocked': [{'symbol': r['symbol'], 'reason': r.get('block_reason', '')} for r in blocked],
        'watchlist': [{'symbol': r['symbol'], 'price': r['price'], 'rule_signal': r['rule_signal'],
                       'rule_score': r.get('rule_score', 0), 'momentum': r['features']['momentum_20d'],
                       'rsi': r['features']['rsi_14'], 'combined_mult': r['combined_mult'],
                       'sector': r.get('news_sector', '')} for r in results
                      if 'BUY' in r.get('rule_signal', '') and r['signal'] == 'HOLD'][:15],
        'total_scanned': len(results),
        'aether_options': {idx: {
            'signal': sig.get('signal'), 'reason': sig.get('reason'),
            'spot': sig.get('spot'), 'chain_snapshot': sig.get('chain_snapshot'),
            'trade': sig.get('trade'), 'position': sig.get('position'),
            'gates_passed': sig.get('gates_passed'),
            'v4_modules': {k: v for k, v in sig.get('v4_modules', {}).items()
                          if k in ('regime', 'kelly', 'drift', 'tail_risk')},
        } for idx, sig in aether_signals.items()} if aether_signals else {},
        'nse_live': nse_live,
        'bounce_trades': [{'symbol': c['symbol'], 'score': c['score'], 'grade': c['grade'],
                           'direction': c.get('direction', 'LONG'),
                           'trade': c['trade'], 'metrics': c['metrics'], 'reasons': c['reasons']}
                          for c in bounce_trades] if bounce_trades else [],
    }
    fname = f'daily_output/signals_{ds}_v3.json'
    with open(fname, 'w', encoding='utf-8') as fo:
        json.dump(out, fo, indent=2, default=str)
    print(f"\n  📁 Saved to {fname}")

    # ── Gate 14: AI Analyst (optional) ──
    if with_analyst and HAS_ANALYST:
        print("\n" + "=" * 78)
        print("🧠 GATE 14: AI ANALYST")
        print("=" * 78)
        try:
            analyst = MIMEAnalyst(output_dir='daily_output')
            print("  Running self-critique on pipeline output...")
            critique = analyst.self_critique()
            if critique:
                print(f"\n{critique[:2000]}")  # First 2000 chars
        except Exception as e:
            print(f"  ⚠️ Analyst failed: {e}")

    print("\n" + "=" * 78)
    aether_active = "LIVE" if (aether_nexus or aether_options) else "OFF"
    print(f"  ✅ Done. {original_count}/{len(modules)} gates active | Aether: {aether_active}")
    print(f"  Good luck tomorrow!")
    print("=" * 78)


if __name__ == '__main__':
    main()
