#!/usr/bin/env python3
"""
daily_signals_v2.py — FULL MIME V8 Pipeline

Integrates ALL 13 gates from AetherNEXUS v4.2:
  Gate 1-2:  AutoTrainer PPO+FiLM (primary) + Neural Ensemble (secondary)
  Gate 3:    Regime Detection (HMM or statistical fallback)
  Gate 4:    GARCH Volatility Forecasting + VRP
  Gate 5-7:  Extended Quant Features (Kalman, Bollinger, MACD, RSI, Hill)
  Gate 8:    Tail Risk Shield (CVaR / VaR)
  Gate 9:    Kelly Criterion Position Sizing
  Gate 10:   MacroGuard v3.5 (6 global risk gates)
  Gate 11:   ADWIN Drift Detection
  Gate 12:   News Intelligence (global events + sector sentiment)
  Gate 13A:  Cross-Asset Attention (dynamic macro multiplier)
  Gate 13B:  Temporal Fusion Transformer (multi-horizon directional signal)

Models trained on 154 NSE stocks (NIFTY50 + NEXT50 + MIDCAP).
Signals generated on full 154-stock universe by default.

Usage:
    python daily_signals_v2.py                # All 154 stocks (default)
    python daily_signals_v2.py --nifty50      # NIFTY50 only (34 stocks)
    python daily_signals_v2.py --extended     # NIFTY50 + NEXT50 (90 stocks)
    python daily_signals_v2.py --options      # NIFTY + BANKNIFTY + equity options
    python daily_signals_v2.py --quick        # Signals only, less detail
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yfinance as yf
from datetime import datetime, timedelta
from collections import deque
import json
import os
import sys
import warnings
try:
    from scipy.stats import norm as _norm
except ImportError:
    _norm = None  # Options mode will warn if missing
warnings.filterwarnings('ignore')

# Optional: HMM regime detector
try:
    from hmmlearn.hmm import GaussianHMM
    HAS_HMM = True
except ImportError:
    HAS_HMM = False

# Optional: Gate 12 — News Intelligence
try:
    from news_intelligence import NewsIntelligenceEngine, integrate_with_macroguard
    HAS_GATE12 = True
except ImportError:
    HAS_GATE12 = False

# Optional: AutoTrainer PPO+FiLM (upgrade to Gate 1-2)
try:
    from autotrainer_bridge import AutoTrainerSignalEngine
    HAS_AUTOTRAINER = True
except ImportError:
    HAS_AUTOTRAINER = False

# Optional: Unusual Activity Scanner
try:
    from unusual_activity_scanner import UnusualActivityScanner, get_stock_activity_score
    HAS_ACTIVITY_SCANNER = True
except ImportError:
    HAS_ACTIVITY_SCANNER = False

# Optional: Gate 13 — TFT + Cross-Asset Attention
try:
    from gate13_tft_attention import (
        Gate13Engine, prepare_global_asset_features, prepare_known_future_inputs,
        GLOBAL_ASSETS, SECTOR_TO_IDX, N_FEATURES_PER_DAY,
    )
    HAS_GATE13 = True
except ImportError:
    HAS_GATE13 = False

# ============================================================
# CONFIGURATION
# ============================================================

ACCOUNT_SIZE = 200_000  # ₹2L default — change to your account

NIFTY50 = [
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
    'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'BAJFINANCE.NS', 'ITC.NS',
    'KOTAKBANK.NS', 'LT.NS', 'AXISBANK.NS', 'ASIANPAINT.NS', 'MARUTI.NS',
    'SUNPHARMA.NS', 'WIPRO.NS', 'HCLTECH.NS', 'NTPC.NS', 'POWERGRID.NS',
    'TITAN.NS', 'ULTRACEMCO.NS', 'ADANIENT.NS', 'NESTLEIND.NS', 'M&M.NS',
    'BAJAJFINSV.NS', 'DRREDDY.NS', 'CIPLA.NS', 'APOLLOHOSP.NS', 'TATASTEEL.NS',
    'JSWSTEEL.NS', 'ONGC.NS', 'COALINDIA.NS', 'TECHM.NS',
]

NIFTY_NEXT50 = [
    'ADANIPORTS.NS', 'ADANIGREEN.NS', 'AMBUJACEM.NS', 'BANKBARODA.NS',
    'BERGEPAINT.NS', 'BOSCHLTD.NS', 'BRITANNIA.NS', 'CHOLAFIN.NS',
    'COLPAL.NS', 'DABUR.NS', 'DLF.NS', 'EICHERMOT.NS',
    'GAIL.NS', 'GODREJCP.NS', 'GRASIM.NS', 'HAL.NS',
    'HDFCAMC.NS', 'HEROMOTOCO.NS', 'HINDALCO.NS', 'HINDPETRO.NS',
    'ICICIPRULI.NS', 'ICICIGI.NS', 'INDHOTEL.NS', 'INDUSINDBK.NS',
    'IOC.NS', 'IRCTC.NS', 'JINDALSTEL.NS', 'JSWENERGY.NS',
    'LTIM.NS', 'LUPIN.NS', 'MARICO.NS', 'MAXHEALTH.NS',
    'MCDOWELL-N.NS', 'MOTHERSON.NS', 'NAUKRI.NS', 'NHPC.NS',
    'NMDC.NS', 'OBEROIRLTY.NS', 'OFSS.NS', 'PEL.NS',
    'PERSISTENT.NS', 'PIDILITIND.NS', 'PNB.NS', 'POLYCAB.NS',
    'RECLTD.NS', 'SBICARD.NS', 'SBILIFE.NS', 'SHREECEM.NS',
    'SIEMENS.NS', 'TATACONSUM.NS', 'TATAPOWER.NS',
    'TORNTPHARM.NS', 'TRENT.NS', 'VEDL.NS', 'ZYDUSLIFE.NS',
]

MIDCAP = [
    'ABB.NS', 'ACC.NS', 'AUROPHARMA.NS', 'BALKRISIND.NS',
    'BANDHANBNK.NS', 'BEL.NS', 'BHEL.NS', 'BIOCON.NS',
    'CANBK.NS', 'CONCOR.NS', 'COFORGE.NS', 'CROMPTON.NS',
    'CUMMINSIND.NS', 'DEEPAKNTR.NS', 'DELHIVERY.NS', 'DIVISLAB.NS',
    'DIXON.NS', 'ESCORTS.NS', 'EXIDEIND.NS', 'FEDERALBNK.NS',
    'FORTIS.NS', 'GLENMARK.NS', 'GMRINFRA.NS', 'GODREJPROP.NS',
    'HAVELLS.NS', 'IDFCFIRSTB.NS', 'IGL.NS', 'INDUSTOWER.NS',
    'IPCA.NS', 'IRFC.NS', 'JUBLFOOD.NS', 'LAURUSLABS.NS',
    'LICHSGFIN.NS', 'LTF.NS', 'LTTS.NS', 'MANAPPURAM.NS',
    'MFSL.NS', 'MGL.NS', 'MPHASIS.NS', 'MUTHOOTFIN.NS',
    'NATIONALUM.NS', 'NAVINFLUOR.NS', 'PAGEIND.NS', 'PETRONET.NS',
    'PIIND.NS', 'PFC.NS', 'PHOENIXLTD.NS', 'PRESTIGE.NS',
    'PVRINOX.NS', 'RAMCOCEM.NS', 'SAIL.NS', 'SOLARINDS.NS',
    'SRF.NS', 'SUNDARMFIN.NS', 'SYNGENE.NS', 'TATACHEM.NS',
    'TATAELXSI.NS', 'TATACOMM.NS', 'THERMAX.NS', 'TORNTPOWER.NS',
    'TVSMOTOR.NS', 'UBL.NS', 'UNIONBANK.NS', 'VOLTAS.NS',
]

FULL_UNIVERSE = list(set(NIFTY50 + NIFTY_NEXT50 + MIDCAP))

# F&O lot sizes (NSE, updated periodically — verify at nseindia.com)
FNO_LOT_SIZE = {
    'RELIANCE.NS': 250, 'TCS.NS': 175, 'HDFCBANK.NS': 550, 'INFY.NS': 400,
    'ICICIBANK.NS': 700, 'HINDUNILVR.NS': 300, 'SBIN.NS': 750, 'BHARTIARTL.NS': 475,
    'BAJFINANCE.NS': 125, 'ITC.NS': 1600, 'KOTAKBANK.NS': 400, 'LT.NS': 150,
    'AXISBANK.NS': 625, 'ASIANPAINT.NS': 300, 'MARUTI.NS': 100, 'SUNPHARMA.NS': 300,
    'WIPRO.NS': 1500, 'HCLTECH.NS': 350, 'NTPC.NS': 2850, 'POWERGRID.NS': 2700,
    'TITAN.NS': 175, 'ULTRACEMCO.NS': 100, 'ADANIENT.NS': 250, 'NESTLEIND.NS': 50,
    'M&M.NS': 350, 'BAJAJFINSV.NS': 500, 'DRREDDY.NS': 125, 'CIPLA.NS': 650,
    'APOLLOHOSP.NS': 125, 'TATASTEEL.NS': 5500, 'JSWSTEEL.NS': 900, 'ONGC.NS': 3850,
    'COALINDIA.NS': 2100, 'TECHM.NS': 600, 'HINDALCO.NS': 1075,
    'ADANIPORTS.NS': 500, 'GRASIM.NS': 250, 'BAJAJ-AUTO.NS': 75, 'HEROMOTOCO.NS': 150,
    'EICHERMOT.NS': 150, 'INDUSINDBK.NS': 500, 'VEDL.NS': 1550, 'DLF.NS': 825,
    'TRENT.NS': 100, 'TATACONSUM.NS': 675, 'BRITANNIA.NS': 100, 'PIDILITIND.NS': 250,
    'DABUR.NS': 1250, 'BERGEPAINT.NS': 1300, 'CHOLAFIN.NS': 500, 'HAL.NS': 150,
    'SIEMENS.NS': 100, 'SBILIFE.NS': 375, 'HDFCAMC.NS': 175, 'POLYCAB.NS': 125,
    'BANKBARODA.NS': 2925, 'PNB.NS': 6000, 'LUPIN.NS': 425, 'MARICO.NS': 1200,
    'GODREJCP.NS': 500, 'COLPAL.NS': 275, 'IRCTC.NS': 500, 'HAVELLS.NS': 500,
    'ABB.NS': 125, 'DIXON.NS': 75, 'VOLTAS.NS': 400, 'TATAPOWER.NS': 1350,
    'JINDALSTEL.NS': 1000, 'NMDC.NS': 3350, 'RECLTD.NS': 1500,
    'DIVISLAB.NS': 150, 'AUROPHARMA.NS': 500, 'BIOCON.NS': 2300,
    'PEL.NS': 550, 'PERSISTENT.NS': 150, 'COFORGE.NS': 100, 'MPHASIS.NS': 250,
    'LTIM.NS': 150, 'TORNTPHARM.NS': 250, 'MAXHEALTH.NS': 500,
    'OBEROIRLTY.NS': 375, 'SHREECEM.NS': 25, 'AMBUJACEM.NS': 1000,
    'PFC.NS': 1500, 'SAIL.NS': 5000, 'BHEL.NS': 2750, 'BEL.NS': 1950,
    'EXIDEIND.NS': 1200, 'CANBK.NS': 5400, 'FEDERALBNK.NS': 5000,
    'IDFCFIRSTB.NS': 7500, 'LICHSGFIN.NS': 750, 'MANAPPURAM.NS': 3000,
    'MUTHOOTFIN.NS': 250, 'JUBLFOOD.NS': 1250, 'SBICARD.NS': 800,
    'ICICIPRULI.NS': 1050, 'ICICIGI.NS': 250, 'CROMPTON.NS': 1200,
    'SRF.NS': 250, 'PIIND.NS': 175, 'TATAELXSI.NS': 100, 'LTTS.NS': 100,
    'PETRONET.NS': 3000, 'IGL.NS': 1375, 'MOTHERSON.NS': 5000,
    'GAIL.NS': 3850, 'IOC.NS': 4875, 'HINDPETRO.NS': 1800,
    'GODREJPROP.NS': 250, 'ACC.NS': 250, 'FORTIS.NS': 1000,
    'LAURUSLABS.NS': 1100, 'TATACHEM.NS': 500, 'ZYDUSLIFE.NS': 700,
    'NAUKRI.NS': 75, 'BOSCHLTD.NS': 25, 'NHPC.NS': 7500,
    'JSWENERGY.NS': 1100, 'INDUSTOWER.NS': 2100,
}

CROSS_ASSETS = {
    '^NSEI': 'NIFTY', '^NSEBANK': 'BankNIFTY', '^INDIAVIX': 'VIX',
    'GC=F': 'Gold', '^GSPC': 'S&P500', 'USDINR=X': 'USD/INR',
    '^IXIC': 'NASDAQ', '^GDAXI': 'DAX', '^N225': 'Nikkei',
}

SECTORS = {
    'Banking': ['HDFCBANK', 'ICICIBANK', 'SBIN', 'KOTAKBANK', 'AXISBANK',
                'BANKBARODA', 'INDUSINDBK', 'PNB', 'CANBK', 'FEDERALBNK',
                'IDFCFIRSTB', 'UNIONBANK', 'BANDHANBNK'],
    'IT': ['TCS', 'INFY', 'WIPRO', 'HCLTECH', 'TECHM',
           'LTIM', 'LTTS', 'PERSISTENT', 'COFORGE', 'MPHASIS',
           'NAUKRI', 'OFSS', 'TATAELXSI', 'TATACOMM'],
    'Energy': ['RELIANCE', 'ONGC', 'NTPC', 'POWERGRID', 'COALINDIA', 'ADANIENT',
               'GAIL', 'IOC', 'HINDPETRO', 'TATAPOWER', 'NHPC', 'JSWENERGY',
               'ADANIGREEN', 'PETRONET', 'IGL', 'MGL', 'IRFC', 'TORNTPOWER'],
    'Metals': ['TATASTEEL', 'JSWSTEEL', 'HINDALCO', 'VEDL', 'JINDALSTEL',
               'NMDC', 'SAIL', 'NATIONALUM'],
    'Auto': ['MARUTI', 'M&M', 'EICHERMOT', 'HEROMOTOCO',
             'MOTHERSON', 'TVSMOTOR', 'ESCORTS', 'BALKRISIND', 'EXIDEIND', 'BOSCHLTD'],
    'Pharma': ['SUNPHARMA', 'DRREDDY', 'CIPLA', 'APOLLOHOSP', 'LUPIN', 'TORNTPHARM',
               'MAXHEALTH', 'ZYDUSLIFE', 'BIOCON', 'DIVISLAB', 'AUROPHARMA',
               'GLENMARK', 'IPCA', 'LAURUSLABS', 'SYNGENE', 'FORTIS'],
    'FMCG': ['HINDUNILVR', 'ITC', 'NESTLEIND', 'BRITANNIA', 'DABUR',
             'COLPAL', 'GODREJCP', 'MARICO', 'TATACONSUM', 'MCDOWELL-N',
             'UBL', 'PAGEIND'],
    'FinServ': ['BAJFINANCE', 'BAJAJFINSV', 'CHOLAFIN', 'HDFCAMC',
                'ICICIPRULI', 'ICICIGI', 'SBICARD', 'SBILIFE', 'PEL',
                'MUTHOOTFIN', 'RECLTD', 'MANAPPURAM', 'LICHSGFIN', 'LTF',
                'MFSL', 'SUNDARMFIN', 'PFC'],
    'Infra': ['LT', 'ULTRACEMCO', 'ADANIPORTS', 'AMBUJACEM', 'DLF', 'OBEROIRLTY',
              'SHREECEM', 'GODREJPROP', 'PRESTIGE', 'GRASIM', 'ACC', 'RAMCOCEM',
              'GMRINFRA', 'CONCOR', 'PHOENIXLTD', 'BHEL'],
    'Consumer': ['TITAN', 'ASIANPAINT', 'BERGEPAINT', 'PIDILITIND', 'HAVELLS',
                 'TRENT', 'POLYCAB', 'SIEMENS', 'ABB', 'DIXON', 'VOLTAS',
                 'CROMPTON', 'JUBLFOOD', 'PVRINOX', 'THERMAX', 'CUMMINSIND'],
    'Chemicals': ['SRF', 'PIIND', 'NAVINFLUOR', 'DEEPAKNTR', 'TATACHEM', 'SOLARINDS'],
    'Defence': ['HAL', 'BEL'],
    'Telecom': ['BHARTIARTL', 'INDHOTEL', 'INDUSTOWER'],
    'Travel': ['IRCTC', 'DELHIVERY'],
}

STOCK_SECTOR = {}
for _sect, _stks in SECTORS.items():
    for _s in _stks:
        STOCK_SECTOR[_s] = _sect

def flatten_cols(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


# ============================================================
# MODULE 1: NEURAL NET ENSEMBLE (Gate 1-2)
# ============================================================

class ActorCritic(nn.Module):
    """Same architecture as train_v3.py"""
    def __init__(self, input_dim=50, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.ReLU(), nn.Dropout(dropout))
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 3))
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(), nn.Linear(hidden_dim // 2, 1))
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x):
        shared = self.shared(x)
        logits = self.actor(shared) / torch.clamp(self.temperature, 0.5, 3.0)
        return logits, self.critic(shared)


class NeuralEnsemble:
    """Loads trained models and generates signals"""

    def __init__(self, model_dir='models_ensemble'):
        self.models = {}
        self.normalizer = None
        self.available = False

        if not os.path.exists(model_dir):
            print("  ⚠️ Neural models not found — using rule-based fallback")
            return

        try:
            # Load normalizer
            norm_path = os.path.join(model_dir, 'normalizer.npz')
            if os.path.exists(norm_path):
                d = np.load(norm_path)
                self.norm_mean = d['mean']
                self.norm_var = d['var']
            else:
                print("  ⚠️ Normalizer not found — using rule-based fallback")
                return

            # Load models
            for name in ['momentum', 'mean_rev', 'risk_adj']:
                path = os.path.join(model_dir, f'{name}.pt')
                if os.path.exists(path):
                    model = ActorCritic(50, 128, 0.1)
                    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                    model.eval()
                    self.models[name] = model

            if len(self.models) == 3:
                self.available = True
                print(f"  ✅ Neural ensemble loaded (3 models)")
            else:
                print(f"  ⚠️ Only {len(self.models)}/3 models found")
        except Exception as e:
            print(f"  ⚠️ Failed to load neural models: {e}")

    def normalize(self, features):
        return np.clip((features - self.norm_mean) / np.sqrt(self.norm_var + 1e-8), -5, 5)

    def predict(self, raw_features_50d):
        """Get ensemble prediction from 50-dim temporal feature vector"""
        if not self.available:
            return None

        normed = self.normalize(raw_features_50d)
        state = torch.FloatTensor(normed).unsqueeze(0)

        votes = {}
        probs = {}
        with torch.no_grad():
            for name, model in self.models.items():
                logits, value = model(state)
                p = F.softmax(logits, dim=-1).numpy()[0]
                action = np.argmax(p)
                votes[name] = ['BUY', 'SELL', 'HOLD'][action]
                probs[name] = {
                    'BUY': float(p[0]),
                    'SELL': float(p[1]),
                    'HOLD': float(p[2]),
                    'confidence': float(np.max(p)),
                }

        counts = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
        for v in votes.values():
            counts[v] += 1

        if counts['BUY'] == 3:
            signal, conf = 'STRONG BUY', 'HIGH'
        elif counts['SELL'] == 3:
            signal, conf = 'STRONG SELL', 'HIGH'
        elif counts['BUY'] >= 2:
            signal, conf = 'BUY', 'MEDIUM'
        elif counts['SELL'] >= 2:
            signal, conf = 'SELL', 'MEDIUM'
        else:
            signal, conf = 'HOLD', 'LOW'

        avg_conf = np.mean([probs[n]['confidence'] for n in probs])
        return {
            'signal': signal, 'confidence': conf, 'votes': votes,
            'probs': probs, 'avg_confidence': avg_conf,
        }


# ============================================================
# MODULE 2: REGIME DETECTOR (Gate 3)
# ============================================================

class RegimeDetector:
    """
    HMM-based regime detection (with statistical fallback).
    4 regimes: LOW_VOL_RANGE, LOW_VOL_TREND, HIGH_VOL_RANGE, CRISIS
    """

    REGIME_CONFIG = {
        "LOW_VOL_RANGE":  {"strategy": "STRANGLE",     "risk_mult": 1.0},
        "LOW_VOL_TREND":  {"strategy": "DIRECTIONAL",  "risk_mult": 0.85},
        "HIGH_VOL_RANGE": {"strategy": "WIDE_STRANGLE","risk_mult": 0.5},
        "CRISIS":         {"strategy": "HEDGE_ONLY",   "risk_mult": 0.0},
        "UNKNOWN":        {"strategy": "HOLD",         "risk_mult": 0.3},
    }

    def __init__(self):
        self.hmm_model = None
        self.is_fitted = False
        self.state_map = {}

    def _prepare_features(self, prices):
        """3 orthogonal features: return, volatility, skewness"""
        returns = np.diff(np.log(prices))
        if len(returns) < 30:
            return None
        vol = pd.Series(returns).rolling(15).std().dropna().values
        skew = pd.Series(returns).rolling(15).skew().dropna().values
        min_len = min(len(vol), len(skew))
        rets = returns[-(min_len):]
        vol = vol[-min_len:]
        skew = skew[-min_len:]
        X = np.column_stack([rets, vol, skew])
        mask = np.all(np.isfinite(X), axis=1)
        return X[mask]

    def _map_states(self, model, X):
        """Map HMM states to regime names by volatility"""
        states = model.predict(X)
        means = model.means_
        vol_idx = 1  # Column 1 is volatility
        state_vols = {i: means[i][vol_idx] for i in range(model.n_components)}
        sorted_states = sorted(state_vols.keys(), key=lambda s: state_vols[s])

        mapping = {}
        n = len(sorted_states)
        if n >= 4:
            mapping[sorted_states[0]] = "LOW_VOL_RANGE"
            mapping[sorted_states[1]] = "LOW_VOL_TREND"
            mapping[sorted_states[2]] = "HIGH_VOL_RANGE"
            mapping[sorted_states[3]] = "CRISIS"
        elif n >= 2:
            mapping[sorted_states[0]] = "LOW_VOL_RANGE"
            mapping[sorted_states[-1]] = "HIGH_VOL_RANGE"
            for s in sorted_states[1:-1]:
                mapping[s] = "LOW_VOL_TREND"
        else:
            for s in sorted_states:
                mapping[s] = "LOW_VOL_RANGE"
        return mapping

    def detect(self, prices, high=None, low=None):
        """Full regime detection"""
        default = {
            "regime": "UNKNOWN", "risk_mult": 0.3, "confidence": 0.0,
            "hurst": 0.5, "method": "none",
        }

        if prices is None or len(prices) < 60:
            return default

        prices = np.asarray(prices, dtype=np.float64)

        # Compute Hurst exponent
        hurst = self._compute_hurst(prices)

        # Try HMM first
        if HAS_HMM:
            X = self._prepare_features(prices)
            if X is not None and len(X) > 30:
                try:
                    if not self.is_fitted:
                        self.hmm_model = GaussianHMM(n_components=4, covariance_type='full',
                                                       n_iter=500, random_state=42)
                        self.hmm_model.fit(X)
                        self.state_map = self._map_states(self.hmm_model, X)
                        self.is_fitted = True

                    state = self.hmm_model.predict(X[-1:])
                    regime = self.state_map.get(state[0], "UNKNOWN")
                    posteriors = self.hmm_model.predict_proba(X[-1:])
                    confidence = float(np.max(posteriors))

                    config = self.REGIME_CONFIG.get(regime, self.REGIME_CONFIG["UNKNOWN"])
                    return {
                        "regime": regime, "risk_mult": config["risk_mult"],
                        "strategy": config["strategy"], "confidence": confidence,
                        "hurst": hurst, "method": "HMM",
                    }
                except Exception:
                    pass

        # Statistical fallback
        returns = np.diff(np.log(prices))
        vol_20d = np.std(returns[-20:]) * np.sqrt(252)
        vol_60d = np.std(returns[-60:]) * np.sqrt(252)
        ret_20d = (prices[-1] / prices[-20] - 1) if len(prices) > 20 else 0

        if vol_20d > 0.30 or vol_20d > vol_60d * 1.8:
            regime = "CRISIS"
        elif vol_20d > 0.20:
            regime = "HIGH_VOL_RANGE"
        elif abs(ret_20d) > 0.05 and hurst > 0.55:
            regime = "LOW_VOL_TREND"
        else:
            regime = "LOW_VOL_RANGE"

        config = self.REGIME_CONFIG.get(regime, self.REGIME_CONFIG["UNKNOWN"])
        return {
            "regime": regime, "risk_mult": config["risk_mult"],
            "strategy": config["strategy"], "confidence": 0.6,
            "hurst": hurst, "method": "statistical",
        }

    def _compute_hurst(self, prices, max_lag=20):
        try:
            log_p = np.log(prices[-100:])
            lags = range(2, min(max_lag, len(log_p) // 2))
            tau = [np.std(log_p[lag:] - log_p[:-lag]) for lag in lags]
            if len(tau) < 3:
                return 0.5
            slope, _ = np.polyfit(np.log(list(lags)), np.log(tau), 1)
            return float(np.clip(slope, 0.0, 1.0))
        except:
            return 0.5


# ============================================================
# MODULE 3: GARCH VOLATILITY ENGINE (Gate 4)
# ============================================================

class GARCHForecaster:
    """Simple GARCH(1,1) volatility forecasting"""

    def __init__(self, omega=0.00001, alpha=0.08, beta=0.90):
        self.omega = omega
        self.alpha = alpha
        self.beta = beta

    def fit_and_forecast(self, prices, forecast_days=5):
        """Fit GARCH(1,1) and forecast volatility"""
        if len(prices) < 60:
            return None

        returns = np.diff(np.log(prices))
        returns = returns[np.isfinite(returns)]

        # Estimate GARCH params via variance targeting
        var_target = np.var(returns)
        sigma2 = var_target
        sigma2_series = []

        for r in returns:
            sigma2 = self.omega + self.alpha * r**2 + self.beta * sigma2
            sigma2_series.append(sigma2)

        # Forecast
        forecasts = []
        s2 = sigma2_series[-1]
        for _ in range(forecast_days):
            s2 = self.omega + (self.alpha + self.beta) * s2
            forecasts.append(s2)

        avg_forecast = np.sqrt(np.mean(forecasts)) * np.sqrt(252) * 100  # Annualized %
        current_vol = np.sqrt(sigma2_series[-1]) * np.sqrt(252) * 100
        realized_20d = np.std(returns[-20:]) * np.sqrt(252) * 100

        return {
            'garch_forecast': round(avg_forecast, 2),
            'garch_current': round(current_vol, 2),
            'realized_20d': round(realized_20d, 2),
            'vol_ratio': round(current_vol / (realized_20d + 0.01), 2),
        }


class VarianceRiskPremium:
    """VRP = Implied Vol - Realized Vol"""

    @staticmethod
    def compute(iv, rv):
        vrp = iv - rv
        if vrp > 3:
            signal = "SELL_PREMIUM"
            edge = "Strong positive VRP — good to sell options"
        elif vrp > 0:
            signal = "MILD_SELL"
            edge = "Slight VRP edge"
        elif vrp > -2:
            signal = "NEUTRAL"
            edge = "No vol edge"
        else:
            signal = "BUY_PREMIUM"
            edge = "Negative VRP — options are cheap"
        return {'vrp': round(vrp, 2), 'signal': signal, 'edge': edge}


# ============================================================
# MODULE 4: KELLY CRITERION (Gate 9)
# ============================================================

class KellyCriterion:
    """Mathematically optimal position sizing"""

    def __init__(self, fraction=0.5, max_risk=0.03, min_risk=0.005):
        self.fraction = fraction  # Half-Kelly
        self.max_risk = max_risk  # Max 3% of account per trade
        self.min_risk = min_risk  # Min 0.5%

    def compute(self, win_rate, avg_win_pct, avg_loss_pct, confidence=1.0, regime_mult=1.0):
        """
        Compute Kelly-optimal position size as % of account.

        win_rate: 0.53 = 53%
        avg_win_pct: average winning trade % (e.g., 0.02 = 2%)
        avg_loss_pct: average losing trade % (positive, e.g., 0.015 = 1.5%)
        """
        if avg_loss_pct <= 0 or win_rate <= 0 or win_rate >= 1:
            return {'pct': 0, 'amount': 0, 'signal': 'NO_TRADE', 'reason': 'Invalid params'}

        b = avg_win_pct / avg_loss_pct
        p = win_rate
        q = 1 - p

        # Full Kelly: f* = (p*b - q) / b
        f_full = (p * b - q) / b
        edge = p * b - q

        if f_full <= 0:
            return {
                'pct': 0, 'amount': 0, 'kelly_full': round(f_full, 4),
                'edge': round(edge, 4), 'signal': 'NO_TRADE',
                'reason': 'Negative edge — Kelly says don\'t bet',
            }

        # Half-Kelly, scaled by confidence and regime
        f_adj = f_full * self.fraction * confidence * regime_mult
        f_final = float(np.clip(f_adj, self.min_risk, self.max_risk))
        amount = ACCOUNT_SIZE * f_final

        if f_final <= self.min_risk:
            sig = 'MINIMAL'
        elif f_final < 0.015:
            sig = 'SMALL'
        elif f_final < 0.025:
            sig = 'STANDARD'
        else:
            sig = 'AGGRESSIVE'

        return {
            'pct': round(f_final * 100, 2),
            'amount': round(amount, 0),
            'kelly_full': round(f_full, 4),
            'kelly_applied': round(f_final, 4),
            'edge': round(edge, 4),
            'signal': sig,
            'reason': f'{sig} — {f_final*100:.1f}% of ₹{ACCOUNT_SIZE:,.0f} = ₹{amount:,.0f}',
        }


# ============================================================
# MODULE 5: TAIL RISK SHIELD (Gate 8)
# ============================================================

class TailRiskShield:
    """CVaR / VaR tail risk computation"""

    def __init__(self, confidence=0.95):
        self.confidence = confidence

    def compute(self, returns):
        """Compute VaR and CVaR from return array"""
        if len(returns) < 30:
            return {'risk_level': 'UNKNOWN', 'cvar': 0, 'var': 0}

        alpha = 1 - self.confidence
        var_threshold = np.percentile(returns, alpha * 100)
        tail = returns[returns <= var_threshold]
        cvar = float(-np.mean(tail)) if len(tail) > 0 else float(-var_threshold)
        var = float(-var_threshold)

        if cvar > 0.04:
            level = "CRITICAL"
        elif cvar > 0.025:
            level = "HIGH"
        elif cvar > 0.015:
            level = "MODERATE"
        else:
            level = "NORMAL"

        return {
            'var_95': round(var * 100, 2),
            'cvar_95': round(cvar * 100, 2),
            'worst_day': round(float(-np.min(returns)) * 100, 2),
            'risk_level': level,
        }


# ============================================================
# MODULE 6: ADWIN DRIFT DETECTOR (Gate 11)
# ============================================================

class ADWIN:
    """Simplified ADWIN for drift detection"""

    def __init__(self, delta=0.002, min_window=30, max_window=2000):
        self.delta = delta
        self.min_window = min_window
        self.max_window = max_window
        self._window = deque(maxlen=max_window)
        self.drift_count = 0
        self.last_drift = False

    @property
    def mean(self):
        return np.mean(self._window) if self._window else 0

    @property
    def std(self):
        return np.std(self._window) if len(self._window) > 1 else 0

    def update(self, value):
        if not np.isfinite(value):
            return False
        self._window.append(value)
        self.last_drift = False

        if len(self._window) < self.min_window:
            return False

        # Check for drift: compare first half vs second half
        n = len(self._window)
        mid = n // 2
        w = list(self._window)
        mu1 = np.mean(w[:mid])
        mu2 = np.mean(w[mid:])
        n1, n2 = mid, n - mid

        # Hoeffding bound
        m = 1.0 / (1.0/n1 + 1.0/n2)
        eps = np.sqrt(np.log(4.0/self.delta) / (2.0 * m))

        if abs(mu1 - mu2) >= eps:
            self.drift_count += 1
            self.last_drift = True
            # Shrink window to recent half
            recent = list(self._window)[mid:]
            self._window.clear()
            self._window.extend(recent)
            return True
        return False

    def reset(self):
        self._window.clear()
        self.drift_count = 0


class DriftMonitor:
    """Monitors multiple streams for concept drift"""

    def __init__(self):
        self.streams = {
            'model_accuracy': ADWIN(delta=0.005, min_window=20),
            'vol_forecast_error': ADWIN(delta=0.002, min_window=30),
            'regime_stability': ADWIN(delta=0.002, min_window=30),
        }

    def update(self, stream_name, value):
        if stream_name in self.streams:
            return self.streams[stream_name].update(value)
        return False

    def report(self):
        result = {}
        active_drifts = 0
        for name, adwin in self.streams.items():
            drifted = adwin.last_drift
            if drifted:
                active_drifts += 1
            result[name] = {
                'drifted': drifted,
                'drift_count': adwin.drift_count,
                'mean': round(adwin.mean, 4),
                'std': round(adwin.std, 4),
                'window_size': len(adwin._window),
            }

        if active_drifts >= 2:
            result['action'] = 'BLOCK'
            result['risk_mult'] = 0.0
            result['reason'] = f'{active_drifts} streams drifted — blocking signals'
        elif active_drifts == 1:
            result['action'] = 'REDUCE'
            result['risk_mult'] = 0.7
            result['reason'] = '1 stream drifted — reducing size'
        else:
            result['action'] = 'PASS'
            result['risk_mult'] = 1.0
            result['reason'] = 'No drift detected'

        return result


# ============================================================
# MODULE 7: MACROGUARD v3.5 (Gate 10)
# ============================================================

SECTOR_PROXY = {
    'Banking':  [('^GSPC', 0.40), ('^GDAXI', 0.30), ('^N225', 0.15), ('GC=F', 0.15)],
    'IT':       [('^IXIC', 0.55), ('^GSPC', 0.30), ('^GDAXI', 0.15)],
    'Energy':   [('^GSPC', 0.35), ('GC=F', 0.30), ('^GDAXI', 0.20), ('^N225', 0.15)],
    'Metals':   [('GC=F', 0.40), ('^GSPC', 0.25), ('^GDAXI', 0.20), ('^N225', 0.15)],
    'Auto':     [('^GSPC', 0.35), ('^N225', 0.30), ('^GDAXI', 0.20), ('GC=F', 0.15)],
    'Pharma':   [('^GSPC', 0.40), ('^IXIC', 0.30), ('^GDAXI', 0.15), ('^N225', 0.15)],
    'FMCG':     [('^GSPC', 0.50), ('^GDAXI', 0.30), ('GC=F', 0.20)],
    'FinServ':  [('^GSPC', 0.50), ('^GDAXI', 0.30), ('GC=F', 0.20)],
    'Infra':    [('^GSPC', 0.40), ('GC=F', 0.30), ('^GDAXI', 0.30)],
    'Consumer': [('^GSPC', 0.50), ('^GDAXI', 0.30), ('^N225', 0.20)],
    'Defence':  [('^GSPC', 0.40), ('^GDAXI', 0.30), ('^N225', 0.30)],
    'Telecom':  [('^GSPC', 0.45), ('^IXIC', 0.30), ('^GDAXI', 0.25)],
    'Travel':   [('^GSPC', 0.40), ('^N225', 0.30), ('^GDAXI', 0.30)],
    'Chemicals':[('^GSPC', 0.35), ('GC=F', 0.30), ('^GDAXI', 0.20), ('^N225', 0.15)],
}

class MacroGuard:
    def __init__(self, cross_data):
        self.cross = cross_data

    def _ret(self, sym, days=5):
        df = self.cross.get(sym)
        if df is None or len(df) < days + 2: return None
        c = df['Close'].values.astype(float)
        return (c[-1] / c[-days-1] - 1) * 100

    def gate_contagion(self, sector):
        proxies = SECTOR_PROXY.get(sector, [('^GSPC', 0.50), ('^GDAXI', 0.25), ('GC=F', 0.25)])
        stress = 0
        for sym, w in proxies:
            r = self._ret(sym, 5)
            if r is None: continue
            if sym == 'GC=F':
                s = 0.7 if r > 3 else (0.4 if r > 2 else 0.0)
            else:
                s = 1.0 if r < -5 else (0.7 if r < -3 else (0.4 if r < -2 else (0.2 if r < -1 else 0.0)))
            stress += s * w
        if stress > 0.7: return 0.55, f"SEVERE ({stress:.2f})"
        elif stress > 0.4: return 0.75, f"MODERATE ({stress:.2f})"
        elif stress > 0.2: return 0.90, f"Mild ({stress:.2f})"
        return 1.0, "Clear"

    def gate_vix(self):
        df = self.cross.get('^INDIAVIX')
        if df is None: return 1.0, "No VIX"
        vc = df['Close'].values.astype(float)
        v = vc[-1]; avg = np.mean(vc[-60:]); std = np.std(vc[-60:])
        z = (v - avg) / (std + 1e-8)
        if v > 25 or z > 2.5: return 0.50, f"EXTREME ({v:.1f})"
        elif v > 20 or z > 1.5: return 0.65, f"HIGH ({v:.1f})"
        elif v > 16 or z > 1.0: return 0.85, f"ELEVATED ({v:.1f})"
        return 1.0, f"Normal ({v:.1f})"

    def gate_safe_haven(self):
        g = self._ret('GC=F', 5); i = self._ret('USDINR=X', 5)
        f = 0; d = []
        if g is not None and g > 2: f += 0.4; d.append(f"Gold+{g:.1f}%")
        if i is not None and i > 0.3: f += 0.3; d.append(f"INR weak")
        if f > 0.6: return 0.65, f"RISK-OFF ({', '.join(d)})"
        elif f > 0.3: return 0.80, f"Mild ({', '.join(d)})"
        return 1.0, "Clear"

    def gate_systemic(self):
        stressed = 0; total = 0
        for s in ['^GSPC', '^IXIC', '^GDAXI', '^N225']:
            r = self._ret(s, 5)
            if r is not None:
                total += 1
                if r < -2: stressed += 1
        if total == 0: return 1.0, "No data"
        ratio = stressed / total
        if ratio >= 0.75: return 0.50, f"SYSTEMIC ({stressed}/{total})"
        elif ratio >= 0.50: return 0.70, f"BROAD ({stressed}/{total})"
        elif ratio >= 0.25: return 0.85, f"PARTIAL ({stressed}/{total})"
        return 1.0, f"OK ({stressed}/{total})"

    def gate_nifty_trend(self):
        df = self.cross.get('^NSEI')
        if df is None: return 1.0, "No data"
        c = df['Close'].values.astype(float); s = c[-1]
        s20 = np.mean(c[-20:]); s50 = np.mean(c[-50:])
        if s < s50 and s < s20: return 0.75, "Below 20+50 DMA"
        elif s < s50: return 0.85, "Below 50-DMA"
        elif s < s20: return 0.90, "Below 20-DMA"
        return 1.0, "Above MAs"

    def gate_overnight(self):
        sp = self._ret('^GSPC', 1); nq = self._ret('^IXIC', 1)
        mx = max(abs(sp or 0), abs(nq or 0))
        d = []
        if sp is not None and abs(sp) > 1: d.append(f"S&P {sp:+.1f}%")
        if nq is not None and abs(nq) > 1: d.append(f"NQ {nq:+.1f}%")
        if mx > 3: return 0.60, f"LARGE ({', '.join(d)})"
        elif mx > 2: return 0.80, f"Significant ({', '.join(d)})"
        elif mx > 1.5: return 0.90, f"Notable ({', '.join(d)})"
        return 1.0, "Calm"

    def get_multiplier(self, symbol):
        clean = symbol.replace('.NS', '')
        sector = STOCK_SECTOR.get(clean, 'Consumer')
        gates = {}
        m1, d1 = self.gate_contagion(sector); gates['contagion'] = {'m': m1, 'd': d1}
        m2, d2 = self.gate_vix(); gates['vix'] = {'m': m2, 'd': d2}
        m3, d3 = self.gate_safe_haven(); gates['safe_haven'] = {'m': m3, 'd': d3}
        m4, d4 = self.gate_systemic(); gates['systemic'] = {'m': m4, 'd': d4}
        m5, d5 = self.gate_nifty_trend(); gates['nifty_trend'] = {'m': m5, 'd': d5}
        m6, d6 = self.gate_overnight(); gates['overnight'] = {'m': m6, 'd': d6}
        combined = max(0.10, m1 * m2 * m3 * m4 * m5 * m6)
        return combined, gates


# ============================================================
# MODULE 8: EXTENDED FEATURE COMPUTATION (Gates 5-7)
# ============================================================

def compute_hurst(prices, lag_max=20):
    try:
        log_p = np.log(prices)
        lags = range(2, min(lag_max, len(log_p) // 2))
        tau = [np.std(log_p[lag:] - log_p[:-lag]) for lag in lags]
        if len(tau) < 3: return 0.5
        slope, _ = np.polyfit(np.log(list(lags)), np.log(tau), 1)
        return float(np.clip(slope, 0.0, 1.0))
    except: return 0.5


def compute_rsi(prices, period=14):
    delta = np.diff(prices[-period-1:])
    gains = np.mean([d for d in delta if d > 0]) if any(d > 0 for d in delta) else 0
    losses = abs(np.mean([d for d in delta if d < 0])) if any(d < 0 for d in delta) else 1e-8
    return 100 - (100 / (1 + gains / losses))


def compute_macd(prices, fast=12, slow=26, sig=9):
    def ema(data, n):
        result = np.zeros_like(data, dtype=float)
        result[0] = data[0]
        m = 2 / (n + 1)
        for i in range(1, len(data)):
            result[i] = data[i] * m + result[i-1] * (1 - m)
        return result
    if len(prices) < slow + sig: return 0, 0
    fast_ema = ema(prices, fast)
    slow_ema = ema(prices, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line[-sig*2:], sig)
    return float(macd_line[-1]), float(macd_line[-1] - signal_line[-1])


def compute_bollinger_position(prices, period=20, k=2.0):
    if len(prices) < period: return 0.5
    sma = np.mean(prices[-period:])
    std = np.std(prices[-period:])
    if std < 1e-8: return 0.5
    return float((prices[-1] - (sma - k * std)) / (2 * k * std))


def compute_all_features(df, nifty_df=None, vix_df=None):
    """Compute ALL features — 10 base + extended quant features"""
    close = df['Close'].values.astype(float)
    volume = df['Volume'].values.astype(float)
    high = df['High'].values.astype(float)
    low = df['Low'].values.astype(float)
    if len(close) < 65: return None, None

    idx = len(close) - 1
    f = {}

    # --- 10 BASE FEATURES (for neural net) ---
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

    # --- BUILD 50-DIM TEMPORAL VECTOR FOR NEURAL NET ---
    base_10 = np.array([
        f['momentum_20d'], f['mean_rev_z'], f['vol_regime'], f['volume_confirm'],
        f['hurst'], f['cross_asset_rotation'], f['vix_regime'], f['calendar_effect'],
        f['dist_52w_high'], f['sector_rel_strength']
    ])

    # Build 5-day temporal stack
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
        if nifty_df is not None and len(nc) > 21:
            ni = min(li, len(nc)-1)
            if ni >= 20:
                lag_f[5] = (close[li]/close[li-20]-1) - (nc[ni]/nc[ni-20]-1)
        lag_f[7] = ((li % 5) / 4.0)
        hw = np.max(high[max(0,li-252):li+1])
        lag_f[8] = (close[li] - hw) / (hw + 1e-8)
        temporal.append(lag_f)

    nn_features = np.concatenate(temporal)  # 50-dim
    return f, nn_features


def compute_atr(df, period=20):
    h = df['High'].tail(period).values.astype(float)
    l = df['Low'].tail(period).values.astype(float)
    c = df['Close'].tail(period + 1).values.astype(float)
    tr = np.maximum(h - l, np.maximum(abs(h - c[:-1]), abs(l - c[:-1])))
    return float(np.mean(tr))


# ============================================================
# GATE 13: TFT FEATURE HISTORY BUILDER
# ============================================================

def build_tft_feature_history(df, nifty_df=None, vix_df=None, seq_len=60):
    """
    Build 60-day × 50-dim feature history for TFT input.
    Each row = 10 base features × 5 lookback days = 50 dims.
    Returns (seq_len, 50) numpy array or None if insufficient data.
    """
    close = df['Close'].values.astype(float)
    volume = df['Volume'].values.astype(float)
    high = df['High'].values.astype(float)

    if len(close) < seq_len + 65:
        return None

    nc = nifty_df['Close'].values.astype(float) if nifty_df is not None else None
    vc = vix_df['Close'].values.astype(float) if vix_df is not None else None

    history = []
    for t_offset in range(seq_len):
        idx = len(close) - seq_len + t_offset
        if idx < 65:
            history.append(np.zeros(50))
            continue

        # 10 base features
        base = np.zeros(10)
        base[0] = close[idx] / close[idx-20] - 1  # momentum_20d
        sma50 = np.mean(close[idx-50:idx]); std50 = np.std(close[idx-50:idx])
        base[1] = (close[idx] - sma50) / (std50 + 1e-8)  # mean_rev_z
        rets = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
        base[2] = np.std(rets[-20:]) / (np.std(rets) + 1e-8)  # vol_regime
        base[3] = volume[idx] / (np.mean(volume[idx-20:idx]) + 1e-8)  # volume_confirm
        base[4] = 0.5  # hurst placeholder (expensive to compute 60x)
        if nc is not None and len(nc) > 21:
            ni = min(idx, len(nc) - 1)
            if ni >= 20:
                base[5] = (close[idx]/close[idx-20]-1) - (nc[ni]/nc[ni-20]-1)
        if vc is not None and len(vc) > 60:
            vi = min(idx, len(vc) - 1)
            if vi >= 60:
                base[6] = (vc[vi] - np.mean(vc[vi-60:vi])) / (np.std(vc[vi-60:vi]) + 1e-8)
        base[7] = (idx % 5) / 4.0  # calendar proxy
        hw = np.max(high[max(0, idx-252):idx+1])
        base[8] = (close[idx] - hw) / (hw + 1e-8)  # dist_52w_high
        base[9] = base[5]  # sector_rel as proxy

        # Build 5-day lookback stack (same as compute_all_features)
        temporal = [base]
        for lag in range(1, 5):
            li = idx - lag
            if li < 60:
                temporal.append(np.zeros(10))
                continue
            lf = np.zeros(10)
            lf[0] = close[li] / close[li-20] - 1
            sm = np.mean(close[li-50:li]); ss = np.std(close[li-50:li])
            lf[1] = (close[li] - sm) / (ss + 1e-8)
            lr = np.diff(close[li-60:li+1]) / close[li-60:li]
            lf[2] = np.std(lr[-20:]) / (np.std(lr) + 1e-8)
            lf[3] = volume[li] / (np.mean(volume[li-20:li]) + 1e-8)
            lf[4] = 0.5
            lf[7] = (li % 5) / 4.0
            hw_l = np.max(high[max(0, li-252):li+1])
            lf[8] = (close[li] - hw_l) / (hw_l + 1e-8)
            temporal.append(lf)

        history.append(np.clip(np.concatenate(temporal), -5, 5))

    return np.array(history)  # (seq_len, 50)


# ============================================================
# MAIN PIPELINE
# ============================================================

# ============================================================
# OPTIONS-ONLY ENGINE
# ============================================================

def _bsm_price(S, K, T, r, sigma, opt_type='CE'):
    """Black-Scholes option price"""
    if T <= 0: return max(0, (S - K) if opt_type == 'CE' else (K - S))
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if opt_type == 'CE':
        return S * _norm.cdf(d1) - K * np.exp(-r*T) * _norm.cdf(d2)
    else:
        return K * np.exp(-r*T) * _norm.cdf(-d2) - S * _norm.cdf(-d1)

def _bsm_greeks(S, K, T, r, sigma, opt_type='CE'):
    """Compute delta, gamma, theta, vega for an option"""
    if T <= 0:
        itm = (S > K) if opt_type == 'CE' else (K > S)
        return {'delta': (1.0 if itm else 0.0) * (1 if opt_type=='CE' else -1),
                'gamma': 0.0, 'theta': 0.0, 'vega': 0.0,
                'price': max(0, (S-K) if opt_type=='CE' else (K-S))}
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = _norm.pdf(d1)
    price = _bsm_price(S, K, T, r, sigma, opt_type)

    gamma = pdf_d1 / (S * sigma * np.sqrt(T))
    vega = S * pdf_d1 * np.sqrt(T) / 100  # per 1% vol change

    if opt_type == 'CE':
        delta = _norm.cdf(d1)
        theta = (-(S * pdf_d1 * sigma)/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*_norm.cdf(d2)) / 365
    else:
        delta = _norm.cdf(d1) - 1
        theta = (-(S * pdf_d1 * sigma)/(2*np.sqrt(T)) + r*K*np.exp(-r*T)*_norm.cdf(-d2)) / 365

    return {'price': round(price, 2), 'delta': round(delta, 3), 'gamma': round(gamma, 5),
            'theta': round(theta, 2), 'vega': round(vega, 2)}


def _strategy_pnl(legs, spot_range, lot_size=75):
    """Compute P&L for a multi-leg option strategy across spot range"""
    rows = []
    for spot_at_exp in spot_range:
        total = 0
        for leg in legs:
            K, otype, action, premium = leg['strike'], leg['type'], leg['action'], leg['premium']
            if otype == 'CE':
                intrinsic = max(0, spot_at_exp - K)
            else:
                intrinsic = max(0, K - spot_at_exp)
            if action == 'SELL':
                total += (premium - intrinsic) * lot_size
            else:
                total += (intrinsic - premium) * lot_size
        rows.append({'spot': spot_at_exp, 'pnl': total})
    return rows


def stock_options_recommendation(symbol, price, signal, atr, confidence,
                                  vix_val=14.0, kelly_pct=0.0, account=500000):
    """
    Generate options trade recommendations for individual stocks.
    Returns list of strategy dicts or empty if not F&O eligible.
    """
    if _norm is None:
        return []

    lot_size = FNO_LOT_SIZE.get(symbol)
    if not lot_size:
        return []  # Not F&O eligible

    R = 0.07  # Risk-free rate
    # Estimate stock IV from VIX + beta adjustment (stock vol ≈ 1.2-1.5x index vol)
    stock_iv = vix_val * 1.3  # Rough estimate, could be refined
    sigma = stock_iv / 100

    # Round strike to nearest suitable level
    if price > 5000:
        strike_step = 100
    elif price > 1000:
        strike_step = 50
    elif price > 500:
        strike_step = 20
    elif price > 100:
        strike_step = 10
    else:
        strike_step = 5

    atm = round(price / strike_step) * strike_step

    # DTE — next weekly Thursday
    today = datetime.now()
    days_to_thu = (3 - today.weekday()) % 7
    if days_to_thu == 0 and today.hour >= 15:
        days_to_thu = 7
    dte = max(1, days_to_thu)
    T = dte / 365

    # Monthly DTE
    import calendar
    last_day = calendar.monthrange(today.year, today.month)[1]
    last_date = datetime(today.year, today.month, last_day)
    while last_date.weekday() != 3:
        last_date -= timedelta(days=1)
    dte_monthly = max(1, (last_date - today).days)
    if dte_monthly < 3:
        nm = today.month + 1
        ny = today.year + (nm > 12)
        nm = nm if nm <= 12 else nm - 12
        last_day = calendar.monthrange(ny, nm)[1]
        last_date = datetime(ny, nm, last_day)
        while last_date.weekday() != 3:
            last_date -= timedelta(days=1)
        dte_monthly = max(1, (last_date - today).days)
    T_m = dte_monthly / 365

    strategies = []
    clean_sym = symbol.replace('.NS', '')

    if 'BUY' in signal:
        # === BUY Signal → Bullish Options ===

        # Strategy 1: Bull Call Spread (defined risk, lower cost)
        buy_strike = atm
        sell_strike = atm + 2 * strike_step
        buy_prem = _bsm_price(price, buy_strike, T_m, R, sigma, 'CE')
        sell_prem = _bsm_price(price, sell_strike, T_m, R, sigma, 'CE')
        net_debit = buy_prem - sell_prem
        max_profit = (sell_strike - buy_strike) - net_debit
        lot_cost = net_debit * lot_size

        strategies.append({
            'type': 'Bull Call Spread',
            'symbol': clean_sym,
            'legs': f"Buy {buy_strike} CE + Sell {sell_strike} CE",
            'expiry': f"Monthly ({dte_monthly} DTE)",
            'net_debit': round(net_debit, 2),
            'max_profit': round(max_profit, 2),
            'max_loss': round(net_debit, 2),
            'lot_size': lot_size,
            'lot_cost': round(lot_cost, 0),
            'breakeven': round(buy_strike + net_debit, 2),
            'risk_reward': round(max_profit / net_debit, 2) if net_debit > 0 else 0,
            'risk_level': 'LOW',
        })

        # Strategy 2: Long Call (higher risk, unlimited upside)
        otm_strike = atm + strike_step  # Slightly OTM
        call_prem = _bsm_price(price, otm_strike, T_m, R, sigma, 'CE')
        greeks = _bsm_greeks(price, otm_strike, T_m, R, sigma, 'CE')

        strategies.append({
            'type': 'Long Call',
            'symbol': clean_sym,
            'legs': f"Buy {otm_strike} CE",
            'expiry': f"Monthly ({dte_monthly} DTE)",
            'net_debit': round(call_prem, 2),
            'max_profit': 'Unlimited',
            'max_loss': round(call_prem, 2),
            'lot_size': lot_size,
            'lot_cost': round(call_prem * lot_size, 0),
            'breakeven': round(otm_strike + call_prem, 2),
            'delta': greeks['delta'],
            'theta': greeks['theta'],
            'risk_level': 'MEDIUM',
        })

        # Strategy 3: Sell OTM Put (if high confidence — collect premium)
        if confidence == 'HIGH':
            put_strike = atm - 2 * strike_step
            put_prem = _bsm_price(price, put_strike, T, R, sigma, 'PE')
            strategies.append({
                'type': 'Short Put (Cash Secured)',
                'symbol': clean_sym,
                'legs': f"Sell {put_strike} PE",
                'expiry': f"Weekly ({dte} DTE)",
                'net_credit': round(put_prem, 2),
                'max_profit': round(put_prem, 2),
                'max_loss': round(put_strike - put_prem, 2),
                'lot_size': lot_size,
                'lot_income': round(put_prem * lot_size, 0),
                'breakeven': round(put_strike - put_prem, 2),
                'risk_level': 'HIGH',
            })

    elif 'SELL' in signal:
        # === SELL Signal → Bearish Options ===

        # Strategy 1: Bear Put Spread
        buy_strike = atm
        sell_strike = atm - 2 * strike_step
        buy_prem = _bsm_price(price, buy_strike, T_m, R, sigma, 'PE')
        sell_prem = _bsm_price(price, sell_strike, T_m, R, sigma, 'PE')
        net_debit = buy_prem - sell_prem
        max_profit = (buy_strike - sell_strike) - net_debit
        lot_cost = net_debit * lot_size

        strategies.append({
            'type': 'Bear Put Spread',
            'symbol': clean_sym,
            'legs': f"Buy {buy_strike} PE + Sell {sell_strike} PE",
            'expiry': f"Monthly ({dte_monthly} DTE)",
            'net_debit': round(net_debit, 2),
            'max_profit': round(max_profit, 2),
            'max_loss': round(net_debit, 2),
            'lot_size': lot_size,
            'lot_cost': round(lot_cost, 0),
            'breakeven': round(buy_strike - net_debit, 2),
            'risk_reward': round(max_profit / net_debit, 2) if net_debit > 0 else 0,
            'risk_level': 'LOW',
        })

        # Strategy 2: Long Put
        otm_strike = atm - strike_step
        put_prem = _bsm_price(price, otm_strike, T_m, R, sigma, 'PE')
        greeks = _bsm_greeks(price, otm_strike, T_m, R, sigma, 'PE')

        strategies.append({
            'type': 'Long Put',
            'symbol': clean_sym,
            'legs': f"Buy {otm_strike} PE",
            'expiry': f"Monthly ({dte_monthly} DTE)",
            'net_debit': round(put_prem, 2),
            'max_profit': round(otm_strike - put_prem, 2),
            'max_loss': round(put_prem, 2),
            'lot_size': lot_size,
            'lot_cost': round(put_prem * lot_size, 0),
            'breakeven': round(otm_strike - put_prem, 2),
            'delta': greeks['delta'],
            'theta': greeks['theta'],
            'risk_level': 'MEDIUM',
        })

    return strategies


def run_options_analysis(nifty_df, vix_df, garch_result, regime_result, cross_data,
                         index_name='NIFTY', index_ticker='^NSEI', lot_size=75, strike_step=100):
    """
    Comprehensive INDEX options analysis (NIFTY or BANKNIFTY):
    - INTRADAY-AWARE: fetches live spot + VIX to override stale daily data
    - VRP + GARCH + Regime → Strategy selection
    - BSM Greeks for each leg
    - P&L scenarios at different spot levels
    - Position sizing with risk limits
    """
    if _norm is None:
        print("  ❌ scipy not installed. Run: python -m pip install scipy")
        return
    ACCOUNT = 500000  # Options account size
    MAX_RISK_PCT = 0.02  # 2% max loss per trade
    LOT_SIZE = lot_size
    R = 0.07  # Risk-free rate (India)

    nc = nifty_df['Close'].values.astype(float)
    prev_close = float(nc[-1])  # This may be yesterday's close

    # === INTRADAY AWARENESS ===
    # yfinance daily data lags — fetch intraday to get TODAY's price
    print(f"\n  🔄 Fetching live intraday data for {index_name}...")
    live_spot = prev_close
    live_vix = None
    intraday_move = 0.0
    intraday_move_pct = 0.0

    try:
        # Fetch 5-min data for last 2 days to capture today
        intra_df = flatten_cols(yf.download(index_ticker, period='2d', interval='5m', progress=False))
        if len(intra_df) > 5:
            live_spot = float(intra_df['Close'].iloc[-1])
            print(f"  ✅ Live {index_name}: {live_spot:,.2f}")
        else:
            # Try 1d interval as fallback
            daily_1d = flatten_cols(yf.download(index_ticker, period='5d', interval='1d', progress=False))
            if len(daily_1d) > 1:
                live_spot = float(daily_1d['Close'].iloc[-1])
                print(f"  ✅ {index_name} (latest daily): {live_spot:,.2f}")
    except Exception as e:
        print(f"  ⚠️ Intraday fetch failed ({e}), using daily close: {prev_close:,.2f}")

    try:
        vix_intra = flatten_cols(yf.download('^INDIAVIX', period='2d', interval='5m', progress=False))
        if len(vix_intra) > 5:
            live_vix = float(vix_intra['Close'].iloc[-1])
            print(f"  ✅ Live VIX: {live_vix:.2f}")
        else:
            vix_1d = flatten_cols(yf.download('^INDIAVIX', period='5d', interval='1d', progress=False))
            if len(vix_1d) > 1:
                live_vix = float(vix_1d['Close'].iloc[-1])
                print(f"  ✅ VIX (latest daily): {live_vix:.2f}")
    except:
        pass

    # Compute intraday move from previous daily close
    spot = live_spot
    intraday_move = spot - prev_close
    intraday_move_pct = (intraday_move / prev_close) * 100

    rl = round(spot / strike_step) * strike_step  # Round to nearest strike_step

    # Use live VIX if available, else stale
    vc = vix_df['Close'].values.astype(float) if vix_df is not None else None
    iv = live_vix if live_vix is not None else (float(vc[-1]) if vc is not None else 14.0)
    rv = garch_result['realized_20d'] if garch_result else 14.0
    garch_fwd = garch_result['garch_forecast'] if garch_result else iv

    vrp = iv - rv
    dm = spot * (iv/100) / np.sqrt(252)  # Expected daily move
    wm = dm * np.sqrt(5)  # Expected weekly move

    regime = regime_result.get('regime', 'UNKNOWN')
    strategy_name = regime_result.get('strategy', 'HOLD')

    # === INTRADAY REGIME OVERRIDE ===
    # If today's move exceeds 1σ, override the stale regime
    expected_daily = prev_close * (rv / 100) / np.sqrt(252)
    sigma_move = abs(intraday_move) / expected_daily if expected_daily > 0 else 0

    intraday_override = None
    if sigma_move > 2.0:
        intraday_override = 'CRISIS'
        print(f"  🔴 INTRADAY OVERRIDE: {intraday_move:+.0f}pts ({intraday_move_pct:+.2f}%) = {sigma_move:.1f}σ → CRISIS")
    elif sigma_move > 1.5:
        intraday_override = 'HIGH_VOL' if intraday_move < 0 else 'BREAKOUT'
        print(f"  🟠 INTRADAY OVERRIDE: {intraday_move:+.0f}pts ({intraday_move_pct:+.2f}%) = {sigma_move:.1f}σ → {intraday_override}")
    elif sigma_move > 1.0:
        intraday_override = 'TRENDING'
        direction = 'BEARISH' if intraday_move < 0 else 'BULLISH'
        print(f"  🟡 INTRADAY ALERT: {intraday_move:+.0f}pts ({intraday_move_pct:+.2f}%) = {sigma_move:.1f}σ {direction}")
    else:
        print(f"  ⚪ Intraday: {intraday_move:+.0f}pts ({intraday_move_pct:+.2f}%) = {sigma_move:.1f}σ (normal)")

    # Apply override
    if intraday_override:
        regime = intraday_override
        print(f"  ⚡ Regime overridden: {regime_result.get('regime','?')} → {regime}")

    # Determine DTE for nearest weekly and monthly
    today = datetime.now()
    # Weekly: next Thursday
    days_to_thu = (3 - today.weekday()) % 7
    if days_to_thu == 0 and today.hour >= 15: days_to_thu = 7
    dte_weekly = max(1, days_to_thu)
    # Monthly: last Thursday of current month
    import calendar
    last_day = calendar.monthrange(today.year, today.month)[1]
    last_date = datetime(today.year, today.month, last_day)
    while last_date.weekday() != 3:
        last_date -= timedelta(days=1)
    dte_monthly = max(1, (last_date - today).days)
    if dte_monthly < 3:
        # Use next month
        nm = today.month + 1
        ny = today.year + (nm > 12)
        nm = nm if nm <= 12 else nm - 12
        last_day = calendar.monthrange(ny, nm)[1]
        last_date = datetime(ny, nm, last_day)
        while last_date.weekday() != 3:
            last_date -= timedelta(days=1)
        dte_monthly = max(1, (last_date - today).days)

    T_w = dte_weekly / 365
    T_m = dte_monthly / 365
    sigma = iv / 100

    print("=" * 78)
    print(f"🎯 {index_name} OPTIONS ANALYSIS")
    print(f"   {today.strftime('%Y-%m-%d %H:%M IST')}")
    print("=" * 78)

    # --- Market Context ---
    print(f"\n  📊 MARKET CONTEXT")
    print(f"  {'─'*60}")
    print(f"  Live Spot:  {spot:,.2f}   (Rounded: {rl})")
    print(f"  Prev Close: {prev_close:,.2f}   Intraday: {intraday_move:+.0f}pts ({intraday_move_pct:+.2f}%)")
    print(f"  IV:     {iv:.1f}%    RV(20d): {rv:.1f}%    VRP: {vrp:+.1f}%")
    print(f"  GARCH:  {garch_fwd:.1f}%")
    print(f"  Regime: {regime} → {strategy_name}")
    print(f"  Daily move: ±{dm:.0f} pts    Weekly move: ±{wm:.0f} pts")
    print(f"  1σ range: {spot-dm:.0f} — {spot+dm:.0f}")
    print(f"  2σ range: {spot-2*dm:.0f} — {spot+2*dm:.0f}")

    # DTE info
    print(f"\n  📅 EXPIRY")
    print(f"  Weekly:  {dte_weekly} DTE   |  Monthly: {dte_monthly} DTE")

    # --- VRP Signal ---
    print(f"\n  💰 VOLATILITY EDGE")
    print(f"  {'─'*60}")
    if vrp > 3:
        vrp_signal = 'SELL_PREMIUM'
        print(f"  🟢 STRONG VRP +{vrp:.1f}% — IV overpriced vs realized")
        print(f"     Sell premium strategies favored (Strangle, Iron Condor)")
    elif vrp > 1:
        vrp_signal = 'MILD_SELL'
        print(f"  🟡 Mild VRP +{vrp:.1f}% — slight edge selling premium")
        print(f"     Short Strangle or Iron Condor with tight stops")
    elif vrp > -1:
        vrp_signal = 'NEUTRAL'
        print(f"  ⚪ Neutral VRP {vrp:+.1f}% — no clear vol edge")
        print(f"     Use directional trades or stay flat")
    else:
        vrp_signal = 'BUY_PREMIUM'
        print(f"  🔴 Negative VRP {vrp:+.1f}% — IV cheap vs realized")
        print(f"     Buy premium strategies favored (Straddle, Strangle buy)")

    # --- Strategy Recommendations ---
    strategies = []

    # Intraday direction
    bearish_today = intraday_move_pct < -0.5
    bullish_today = intraday_move_pct > 0.5

    # Build strategies based on regime + VRP + INTRADAY direction
    if regime == 'CRISIS':
        print(f"\n  ⚠️  CRISIS REGIME — hedging only, no new premium selling")
        # Strategy 1: Protective Put
        strategies.append({
            'name': f'Protective Put {rl - 200}',
            'legs': [{'strike': rl - 200, 'type': 'PE', 'action': 'BUY',
                       'premium': _bsm_price(spot, rl-200, T_w, R, sigma, 'PE')}],
            'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
            'bias': 'HEDGE', 'risk_level': 'LOW'
        })
        # Strategy 2: Bear Put Spread (directional + capped cost)
        strategies.append({
            'name': f'Bear Put Spread {rl}/{rl-300}',
            'legs': [
                {'strike': rl, 'type': 'PE', 'action': 'BUY',
                 'premium': _bsm_price(spot, rl, T_w, R, sigma, 'PE')},
                {'strike': rl - 300, 'type': 'PE', 'action': 'SELL',
                 'premium': _bsm_price(spot, rl-300, T_w, R, sigma, 'PE')},
            ],
            'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
            'bias': 'BEARISH', 'risk_level': 'LOW'
        })

    elif regime == 'HIGH_VOL':
        print(f"\n  🟠 HIGH VOL after big drop — directional + vol strategies")
        # Strategy 1: Bear Put Spread (ride momentum)
        strategies.append({
            'name': f'Bear Put Spread {rl}/{rl-200}',
            'legs': [
                {'strike': rl, 'type': 'PE', 'action': 'BUY',
                 'premium': _bsm_price(spot, rl, T_w, R, sigma, 'PE')},
                {'strike': rl - 200, 'type': 'PE', 'action': 'SELL',
                 'premium': _bsm_price(spot, rl-200, T_w, R, sigma, 'PE')},
            ],
            'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
            'bias': 'BEARISH', 'risk_level': 'LOW'
        })
        # Strategy 2: Long Put (if expecting continuation)
        strategies.append({
            'name': f'Long Put {rl-100}',
            'legs': [
                {'strike': rl - 100, 'type': 'PE', 'action': 'BUY',
                 'premium': _bsm_price(spot, rl-100, T_w, R, sigma, 'PE')},
            ],
            'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
            'bias': 'BEARISH', 'risk_level': 'MEDIUM'
        })

    elif regime == 'BREAKOUT':
        print(f"\n  🟢 BREAKOUT after big rally — momentum strategies")
        # Strategy 1: Bull Call Spread
        strategies.append({
            'name': f'Bull Call Spread {rl}/{rl+200}',
            'legs': [
                {'strike': rl, 'type': 'CE', 'action': 'BUY',
                 'premium': _bsm_price(spot, rl, T_w, R, sigma, 'CE')},
                {'strike': rl + 200, 'type': 'CE', 'action': 'SELL',
                 'premium': _bsm_price(spot, rl+200, T_w, R, sigma, 'CE')},
            ],
            'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
            'bias': 'BULLISH', 'risk_level': 'LOW'
        })

    elif regime == 'TRENDING':
        if bearish_today:
            print(f"\n  📉 TRENDING BEARISH — directional put strategies")
            strategies.append({
                'name': f'Bear Put Spread {rl}/{rl-200}',
                'legs': [
                    {'strike': rl, 'type': 'PE', 'action': 'BUY',
                     'premium': _bsm_price(spot, rl, T_w, R, sigma, 'PE')},
                    {'strike': rl - 200, 'type': 'PE', 'action': 'SELL',
                     'premium': _bsm_price(spot, rl-200, T_w, R, sigma, 'PE')},
                ],
                'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
                'bias': 'BEARISH', 'risk_level': 'LOW'
            })
        else:
            print(f"\n  📈 TRENDING BULLISH — directional call strategies")
            strategies.append({
                'name': f'Bull Call Spread {rl}/{rl+200}',
                'legs': [
                    {'strike': rl, 'type': 'CE', 'action': 'BUY',
                     'premium': _bsm_price(spot, rl, T_w, R, sigma, 'CE')},
                    {'strike': rl + 200, 'type': 'CE', 'action': 'SELL',
                     'premium': _bsm_price(spot, rl+200, T_w, R, sigma, 'CE')},
                ],
                'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
                'bias': 'BULLISH', 'risk_level': 'LOW'
            })

    elif vrp_signal == 'SELL_PREMIUM' or vrp_signal == 'MILD_SELL':
        # Check intraday direction — DON'T sell premium into a crash
        if bearish_today and sigma_move > 0.8:
            print(f"\n  ⚠️  VRP says sell premium BUT intraday is bearish ({intraday_move_pct:+.1f}%)")
            print(f"     → Recommending defined-risk strategies only")
            # Iron Condor instead of naked strangle
            pe_strike = rl - 200
            ce_strike = rl + 200
            pe_prem = _bsm_price(spot, pe_strike, T_w, R, sigma, 'PE')
            ce_prem = _bsm_price(spot, ce_strike, T_w, R, sigma, 'CE')
            strategies.append({
                'name': f'Iron Condor {pe_strike-100}/{pe_strike} PE + {ce_strike}/{ce_strike+100} CE',
                'legs': [
                    {'strike': pe_strike - 100, 'type': 'PE', 'action': 'BUY',
                     'premium': _bsm_price(spot, pe_strike-100, T_w, R, sigma, 'PE')},
                    {'strike': pe_strike, 'type': 'PE', 'action': 'SELL', 'premium': pe_prem},
                    {'strike': ce_strike, 'type': 'CE', 'action': 'SELL', 'premium': ce_prem},
                    {'strike': ce_strike + 100, 'type': 'CE', 'action': 'BUY',
                     'premium': _bsm_price(spot, ce_strike+100, T_w, R, sigma, 'CE')},
                ],
                'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
                'bias': 'NEUTRAL', 'risk_level': 'MEDIUM'
            })
            # Also suggest a directional put if momentum is strong
            if sigma_move > 1.0:
                strategies.append({
                    'name': f'Bear Put Spread {rl}/{rl-200}',
                    'legs': [
                        {'strike': rl, 'type': 'PE', 'action': 'BUY',
                         'premium': _bsm_price(spot, rl, T_w, R, sigma, 'PE')},
                        {'strike': rl - 200, 'type': 'PE', 'action': 'SELL',
                         'premium': _bsm_price(spot, rl-200, T_w, R, sigma, 'PE')},
                    ],
                    'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
                    'bias': 'BEARISH', 'risk_level': 'LOW'
                })
        else:
            # Normal sell premium regime
            pe_strike = rl - 200
            ce_strike = rl + 200
            pe_prem = _bsm_price(spot, pe_strike, T_w, R, sigma, 'PE')
            ce_prem = _bsm_price(spot, ce_strike, T_w, R, sigma, 'CE')
            strategies.append({
                'name': f'Short Strangle {pe_strike}/{ce_strike}',
                'legs': [
                    {'strike': pe_strike, 'type': 'PE', 'action': 'SELL', 'premium': pe_prem},
                    {'strike': ce_strike, 'type': 'CE', 'action': 'SELL', 'premium': ce_prem},
                ],
                'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
                'bias': 'NEUTRAL', 'risk_level': 'HIGH'
            })

            # Strategy 2: Iron Condor (weekly) — defined risk
            strategies.append({
                'name': f'Iron Condor {pe_strike-100}/{pe_strike} PE + {ce_strike}/{ce_strike+100} CE',
                'legs': [
                    {'strike': pe_strike - 100, 'type': 'PE', 'action': 'BUY',
                     'premium': _bsm_price(spot, pe_strike-100, T_w, R, sigma, 'PE')},
                    {'strike': pe_strike, 'type': 'PE', 'action': 'SELL', 'premium': pe_prem},
                    {'strike': ce_strike, 'type': 'CE', 'action': 'SELL', 'premium': ce_prem},
                    {'strike': ce_strike + 100, 'type': 'CE', 'action': 'BUY',
                     'premium': _bsm_price(spot, ce_strike+100, T_w, R, sigma, 'CE')},
                ],
                'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
                'bias': 'NEUTRAL', 'risk_level': 'MEDIUM'
            })

            # Strategy 3: Wide strangle (monthly) if high vol
            if regime in ('HIGH_VOL_RANGE',):
                pe_s2 = rl - 400
                ce_s2 = rl + 400
                strategies.append({
                    'name': f'Wide Strangle {pe_s2}/{ce_s2} (Monthly)',
                    'legs': [
                        {'strike': pe_s2, 'type': 'PE', 'action': 'SELL',
                         'premium': _bsm_price(spot, pe_s2, T_m, R, sigma, 'PE')},
                        {'strike': ce_s2, 'type': 'CE', 'action': 'SELL',
                         'premium': _bsm_price(spot, ce_s2, T_m, R, sigma, 'CE')},
                    ],
                    'expiry': 'Monthly', 'dte': dte_monthly, 'T': T_m,
                    'bias': 'NEUTRAL', 'risk_level': 'HIGH'
                })

    elif vrp_signal == 'BUY_PREMIUM':
        # Strategy 1: Long Straddle
        strategies.append({
            'name': f'Long Straddle {rl}',
            'legs': [
                {'strike': rl, 'type': 'CE', 'action': 'BUY',
                 'premium': _bsm_price(spot, rl, T_w, R, sigma, 'CE')},
                {'strike': rl, 'type': 'PE', 'action': 'BUY',
                 'premium': _bsm_price(spot, rl, T_w, R, sigma, 'PE')},
            ],
            'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
            'bias': 'VOLATILITY', 'risk_level': 'MEDIUM'
        })

        # Strategy 2: Long Strangle (cheaper)
        strategies.append({
            'name': f'Long Strangle {rl-100}/{rl+100}',
            'legs': [
                {'strike': rl - 100, 'type': 'PE', 'action': 'BUY',
                 'premium': _bsm_price(spot, rl-100, T_w, R, sigma, 'PE')},
                {'strike': rl + 100, 'type': 'CE', 'action': 'BUY',
                 'premium': _bsm_price(spot, rl+100, T_w, R, sigma, 'CE')},
            ],
            'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
            'bias': 'VOLATILITY', 'risk_level': 'MEDIUM'
        })
    else:
        # Neutral VRP — use intraday direction first, then 5d trend
        nifty_5d_ret = (nc[-1] / nc[-6] - 1) * 100 if len(nc) > 6 else 0
        # Intraday direction overrides 5d trend
        effective_trend = intraday_move_pct if abs(intraday_move_pct) > 0.5 else nifty_5d_ret

        if effective_trend > 0.5:
            # Bullish
            strategies.append({
                'name': f'Bull Call Spread {rl}/{rl+200}',
                'legs': [
                    {'strike': rl, 'type': 'CE', 'action': 'BUY',
                     'premium': _bsm_price(spot, rl, T_w, R, sigma, 'CE')},
                    {'strike': rl + 200, 'type': 'CE', 'action': 'SELL',
                     'premium': _bsm_price(spot, rl+200, T_w, R, sigma, 'CE')},
                ],
                'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
                'bias': 'BULLISH', 'risk_level': 'LOW'
            })
        elif effective_trend < -0.5:
            # Bearish
            strategies.append({
                'name': f'Bear Put Spread {rl}/{rl-200}',
                'legs': [
                    {'strike': rl, 'type': 'PE', 'action': 'BUY',
                     'premium': _bsm_price(spot, rl, T_w, R, sigma, 'PE')},
                    {'strike': rl - 200, 'type': 'PE', 'action': 'SELL',
                     'premium': _bsm_price(spot, rl-200, T_w, R, sigma, 'PE')},
                ],
                'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
                'bias': 'BEARISH', 'risk_level': 'LOW'
            })
        else:
            # Range — small strangle
            strategies.append({
                'name': f'Short Strangle {rl-100}/{rl+100}',
                'legs': [
                    {'strike': rl - 100, 'type': 'PE', 'action': 'SELL',
                     'premium': _bsm_price(spot, rl-100, T_w, R, sigma, 'PE')},
                    {'strike': rl + 100, 'type': 'CE', 'action': 'SELL',
                     'premium': _bsm_price(spot, rl+100, T_w, R, sigma, 'CE')},
                ],
                'expiry': 'Weekly', 'dte': dte_weekly, 'T': T_w,
                'bias': 'NEUTRAL', 'risk_level': 'HIGH'
            })

    # --- Print Each Strategy ---
    for si, strat in enumerate(strategies, 1):
        print(f"\n  {'='*60}")
        print(f"  📋 STRATEGY {si}: {strat['name']}")
        print(f"     Expiry: {strat['expiry']} ({strat['dte']} DTE)  |  Bias: {strat['bias']}  |  Risk: {strat['risk_level']}")
        print(f"  {'─'*60}")

        # Legs with Greeks
        net_premium = 0
        net_delta = 0; net_gamma = 0; net_theta = 0; net_vega = 0
        is_credit = all(l['action'] == 'SELL' for l in strat['legs']) or \
                    sum(1 for l in strat['legs'] if l['action']=='SELL') > sum(1 for l in strat['legs'] if l['action']=='BUY')

        print(f"  {'Leg':<6} {'Strike':>7} {'Type':>4} {'Action':>5} {'Premium':>8}  {'Delta':>6} {'Gamma':>7} {'Theta':>7} {'Vega':>6}")
        print(f"  {'─'*60}")

        for li, leg in enumerate(strat['legs'], 1):
            g = _bsm_greeks(spot, leg['strike'], strat['T'], R, sigma, leg['type'])
            prem = round(g['price'], 2)
            leg['premium'] = prem  # Update with BSM price

            sign = -1 if leg['action'] == 'SELL' else 1
            net_premium += prem * sign
            net_delta += g['delta'] * sign
            net_gamma += g['gamma'] * sign
            net_theta += g['theta'] * sign
            net_vega += g['vega'] * sign

            act_sym = 'S' if leg['action'] == 'SELL' else 'B'
            print(f"  L{li:<4} {leg['strike']:>7} {leg['type']:>4} {act_sym:>5}  ₹{prem:>6.2f}  "
                  f"{g['delta']:>+6.3f} {g['gamma']:>7.5f} {g['theta']:>+7.2f} {g['vega']:>6.2f}")

        # Net Greeks
        print(f"  {'─'*60}")
        net_type = "CREDIT" if net_premium < 0 else "DEBIT"
        abs_prem = abs(net_premium)
        print(f"  NET   {'':>7} {'':>4} {'':>5}  ₹{abs_prem:>6.2f}  "
              f"{net_delta:>+6.3f} {net_gamma:>7.5f} {net_theta:>+7.2f} {net_vega:>6.2f}")
        print(f"  Type: {net_type} ₹{abs_prem:.2f} per unit  |  Per lot: ₹{abs_prem*LOT_SIZE:,.0f}")

        # Theta decay (per day)
        daily_theta = net_theta * LOT_SIZE
        print(f"  Daily θ decay: ₹{daily_theta:+,.0f}/lot  ({dte_weekly}d to expiry: ₹{daily_theta*dte_weekly:+,.0f})")

        # Max profit / Max loss
        if net_type == "CREDIT":
            max_profit = abs_prem * LOT_SIZE
            # For defined risk (iron condor), compute max loss
            strikes = sorted(set(l['strike'] for l in strat['legs']))
            if len(strikes) >= 4:
                spread_width = strikes[1] - strikes[0]
                max_loss = (spread_width - abs_prem) * LOT_SIZE
            else:
                max_loss = float('inf')
            print(f"\n  Max Profit: ₹{max_profit:,.0f}")
            if max_loss == float('inf'):
                print(f"  Max Loss:   UNLIMITED (naked short)")
                print(f"  ⚠️  Use SL at 2x premium collected (₹{abs_prem*2:.0f})")
            else:
                print(f"  Max Loss:   ₹{max_loss:,.0f}")
                ror = max_profit / max_loss * 100 if max_loss > 0 else 0
                print(f"  Risk/Reward: 1:{ror/100:.1f}  ({ror:.0f}% return on risk)")
        else:
            max_loss = abs_prem * LOT_SIZE
            print(f"\n  Max Loss (debit): ₹{max_loss:,.0f}")
            if len(strat['legs']) == 2 and strat['legs'][0]['action'] != strat['legs'][1]['action']:
                strikes = sorted(set(l['strike'] for l in strat['legs']))
                spread_width = strikes[-1] - strikes[0]
                max_profit = (spread_width - abs_prem) * LOT_SIZE
                print(f"  Max Profit:       ₹{max_profit:,.0f}")
            else:
                print(f"  Max Profit:       UNLIMITED (long vol)")

        # Position sizing
        max_risk = ACCOUNT * MAX_RISK_PCT
        if max_loss != float('inf') and max_loss > 0:
            max_lots = int(max_risk / max_loss)
        elif net_type == "CREDIT":
            max_lots = int(max_risk / (abs_prem * 2 * LOT_SIZE))  # SL at 2x
        else:
            max_lots = int(max_risk / (abs_prem * LOT_SIZE)) if abs_prem > 0 else 1
        max_lots = max(1, max_lots)
        print(f"\n  Position Size: {max_lots} lot(s) (₹{ACCOUNT:,.0f} account, {MAX_RISK_PCT:.0%} risk)")

        # P&L Scenarios
        offsets = [-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3]
        spot_range = [spot + off * dm for off in offsets]
        pnl_rows = _strategy_pnl(strat['legs'], spot_range, LOT_SIZE)

        print(f"\n  P&L AT EXPIRY (per lot)")
        print(f"  {'Spot':>10} {'Move':>8} {'P&L':>10}  {'':>10}")
        print(f"  {'─'*45}")
        for row, off in zip(pnl_rows, offsets):
            bar = '█' * min(20, int(abs(row['pnl']) / 200)) if row['pnl'] != 0 else ''
            color = '+' if row['pnl'] >= 0 else ''
            label = f"({off:+.1f}σ)" if off != 0 else "(ATM)"
            print(f"  {row['spot']:>10,.0f} {label:>8} ₹{row['pnl']:>+9,.0f}  "
                  f"{'🟢' if row['pnl'] >= 0 else '🔴'} {bar}")

    # --- Breakeven Summary ---
    print(f"\n  {'='*60}")
    print(f"  📊 KEY LEVELS")
    print(f"  {'─'*60}")
    print(f"  Spot:     {spot:,.2f}")
    print(f"  1σ Day:   {spot-dm:,.0f} — {spot+dm:,.0f}")
    print(f"  2σ Day:   {spot-2*dm:,.0f} — {spot+2*dm:,.0f}")
    print(f"  1σ Week:  {spot-wm:,.0f} — {spot+wm:,.0f}")

    # Max pain estimate (approximate from round levels OI)
    mp = rl  # Simplified max pain = ATM round level
    print(f"  Max Pain: ~{mp} (estimated)")

    print(f"\n  ⚠️  BSM prices are theoretical — actual premiums may differ")
    print(f"  ⚠️  Always check live option chain before trading")
    print("=" * 78)


def main():
    quick = '--quick' in sys.argv
    nifty50_only = '--nifty50' in sys.argv
    extended = '--extended' in sys.argv
    options_only = '--options' in sys.argv

    if nifty50_only:
        scan_universe = NIFTY50
        scan_label = 'NIFTY50'
    elif extended:
        scan_universe = list(set(NIFTY50 + NIFTY_NEXT50))
        scan_label = 'NIFTY50 + NEXT50'
    else:
        scan_universe = FULL_UNIVERSE
        scan_label = 'FULL 154 (NIFTY50 + NEXT50 + MIDCAP)'
    tomorrow = (datetime.now() + timedelta(days=1)).strftime('%B %d, %Y')

    print("=" * 78)
    if options_only:
        print(f"  MIME V8 — FULL OPTIONS ANALYSIS FOR {tomorrow}")
        print(f"  NIFTY + BANKNIFTY Index Options + Equity Stock Options")
        print(f"  GARCH + VRP + Regime + BSM Greeks + 13-Gate Pipeline")
        print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
    else:
        print(f"  MIME V8 FULL PIPELINE — DAILY SIGNALS FOR {tomorrow}")
        print(f"  13-Gate AetherNEXUS v4.2 + MacroGuard v3.5 + TFT/Attention")
        print(f"  Scanning: {len(scan_universe)} stocks ({scan_label})")
        print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
    print("=" * 78)

    # --- Load Modules ---
    print("\n🔧 Initializing modules...")
    neural = NeuralEnsemble('models_ensemble')

    # AutoTrainer PPO+FiLM — regime-aware upgrade to Gate 1-2
    at_engine = None
    if HAS_AUTOTRAINER:
        try:
            at_engine = AutoTrainerSignalEngine()
            if at_engine.model_loaded:
                print(f"  ✅ AutoTrainer PPO+FiLM loaded (step={at_engine.model_step}, "
                      f"sharpe={at_engine.model_sharpe:.2f}, date={at_engine.model_date})")
            else:
                at_engine = None
                print("  ⚠️ AutoTrainer: no model found — using NeuralEnsemble only")
        except Exception as e:
            at_engine = None
            print(f"  ⚠️ AutoTrainer init failed: {e} — using NeuralEnsemble only")

    regime_det = RegimeDetector()
    garch = GARCHForecaster()
    vrp_engine = VarianceRiskPremium()
    kelly = KellyCriterion(fraction=0.5, max_risk=0.03)
    tail_risk = TailRiskShield(confidence=0.95)
    drift = DriftMonitor()

    # Backtest stats for Kelly (from train_v3 results)
    bt_wr = 0.53; bt_avg_win = 0.02; bt_avg_loss = 0.016
    if os.path.exists('data_cache/train_v3_results.json'):
        try:
            with open('data_cache/train_v3_results.json') as fj:
                tr = json.load(fj)
                bt_wr = tr.get('avg_wr', 53) / 100
                print(f"  📂 Loaded backtest stats: WR={bt_wr:.1%}")
        except: pass

    # --- Gate 0: Fundamental Pre-Screen ---
    fund_scores = {}
    fund_blocked = set()
    if not options_only:
        try:
            if os.path.exists('data_cache/fundamentals.json'):
                with open('data_cache/fundamentals.json') as ff:
                    fund_data = json.load(ff)
                age = (datetime.now() - datetime.fromisoformat(fund_data['scan_date'])).days
                for sym, r in fund_data.get('stocks', {}).items():
                    fund_scores[sym] = {
                        'score': r['composite_score'],
                        'grade': r['institutional_grade'],
                        'pe': r['valuation']['pe_ratio'],
                        'roe': r['profitability']['roe_pct'],
                        'piotroski': r['quality_scores']['piotroski_f_score'],
                        'altman': r['quality_scores']['altman_zone'],
                        'fcf_yield': r['valuation']['fcf_yield'],
                        'de': r['financial_health']['debt_to_equity'],
                    }
                    # Block STRONG_SELL + DISTRESS
                    if r['composite_score'] < 35 or r['quality_scores']['altman_zone'] == 'DISTRESS':
                        fund_blocked.add(sym)
                print(f"  📊 Fundamentals loaded: {len(fund_scores)} stocks (age: {age}d)")
                if fund_blocked:
                    print(f"  ⛔ Fundamental blocks: {len(fund_blocked)} stocks (score<35 or DISTRESS)")
                if age > 10:
                    print(f"  ⚠️ Fundamentals are {age} days old — run weekly retrain to refresh")
            else:
                print(f"  ℹ️ No fundamental cache — run weekly_retrain_v2 to enable Gate 0")
        except Exception as e:
            print(f"  ⚠️ Fundamental load failed: {e}")

    # --- Download Data ---
    print("\n📡 Downloading data...")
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

    stock_data = {}
    if not options_only:
        for sym in scan_universe:
            try:
                df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
                if len(df) > 100: stock_data[sym] = df
            except: pass
        print(f"  ✅ {len(stock_data)} stocks loaded")
    else:
        print(f"  ⏩ Options-only mode — skipping {len(scan_universe)} stock downloads")

    nifty_df = cross_data.get('^NSEI')
    vix_df = cross_data.get('^INDIAVIX')
    mg = MacroGuard(cross_data)

    # --- Gate 13: TFT + Cross-Asset Attention ---
    gate13 = None
    gate13_global = None
    gate13_regime = None
    if HAS_GATE13:
        try:
            gate13 = Gate13Engine(model_dir='models/gate13')
            gate13_global, gate13_regime = prepare_global_asset_features(lookback_days=300)
            if len(gate13_global) > 0:
                print(f"  🧠 Gate 13 loaded — TFT + Cross-Asset Attention ({gate13_global.shape[0]} days)")
            else:
                print(f"  ⚠️ Gate 13: Global features empty — attention disabled")
                gate13 = None
        except Exception as e:
            print(f"  ⚠️ Gate 13 init failed: {e} — running without")
            gate13 = None
    else:
        print(f"  ℹ️ Gate 13 not available (gate13_tft_attention.py not found)")

    # --- Gate 3: Market Regime ---
    print("\n" + "=" * 78)
    print("📊 GATE 3: REGIME DETECTION")
    print("=" * 78)
    if nifty_df is not None:
        nc = nifty_df['Close'].values.astype(float)
        regime_result = regime_det.detect(nc, nifty_df['High'].values.astype(float),
                                           nifty_df['Low'].values.astype(float))
        print(f"\n  Regime:     {regime_result['regime']}")
        print(f"  Risk Mult:  {regime_result['risk_mult']:.2f}")
        print(f"  Strategy:   {regime_result.get('strategy', 'N/A')}")
        print(f"  Hurst:      {regime_result['hurst']:.3f}")
        print(f"  Confidence: {regime_result['confidence']:.2f}")
        print(f"  Method:     {regime_result['method']}")
        regime_risk = regime_result['risk_mult']
        drift.update('regime_stability', regime_result['confidence'])
    else:
        regime_result = {'regime': 'UNKNOWN', 'risk_mult': 0.5}
        regime_risk = 0.5

    # --- Gate 4: Volatility ---
    print("\n" + "=" * 78)
    print("📈 GATE 4: GARCH VOLATILITY + VRP")
    print("=" * 78)
    if nifty_df is not None:
        garch_result = garch.fit_and_forecast(nc)
        if garch_result:
            print(f"\n  GARCH Forecast: {garch_result['garch_forecast']:.1f}%")
            print(f"  Current GARCH:  {garch_result['garch_current']:.1f}%")
            print(f"  Realized 20d:   {garch_result['realized_20d']:.1f}%")
            print(f"  Vol Ratio:      {garch_result['vol_ratio']:.2f}x")

        if vix_df is not None:
            vix_val = vix_df['Close'].values.astype(float)[-1]
            rv = garch_result['realized_20d'] if garch_result else 14
            vrp_result = vrp_engine.compute(vix_val, rv)
            print(f"\n  VRP:    {vrp_result['vrp']:+.1f}% ({vrp_result['signal']})")
            print(f"  Edge:   {vrp_result['edge']}")

            # Feed drift monitor
            if garch_result:
                drift.update('vol_forecast_error', abs(garch_result['garch_forecast'] - garch_result['realized_20d']))

    # --- Gate 10: MacroGuard ---
    print("\n" + "=" * 78)
    print("🛡️  GATE 10: MACROGUARD v3.5")
    print("=" * 78)
    _, g2d = mg.gate_vix(); _, g3d = mg.gate_safe_haven()
    _, g4d = mg.gate_systemic(); _, g5d = mg.gate_nifty_trend()
    _, g6d = mg.gate_overnight()
    print(f"\n  VIX:          {g2d}")
    print(f"  Safe Haven:   {g3d}")
    print(f"  Systemic:     {g4d}")
    print(f"  NIFTY Trend:  {g5d}")
    print(f"  Overnight:    {g6d}")

    print(f"\n  {'Sector':15s} {'Mult':>5s}  Detail")
    print(f"  {'-'*55}")
    for sector in SECTORS:
        m, d = mg.gate_contagion(sector)
        icon = "🟢" if m >= 0.95 else "🟡" if m >= 0.80 else "🟠" if m >= 0.65 else "🔴"
        print(f"  {sector:15s} {m:5.2f}  {icon} {d}")

    # --- Market Summary ---
    print("\n" + "=" * 78)
    print("📊 MARKET SUMMARY")
    print("=" * 78)
    spot = 0; ret_5d = 0; vix_val_final = 0
    if nifty_df is not None:
        spot = nc[-1]
        ret_1d = (nc[-1]/nc[-2]-1)*100; ret_5d = (nc[-1]/nc[-5]-1)*100; ret_20d = (nc[-1]/nc[-20]-1)*100
        sma20 = np.mean(nc[-20:]); sma50 = np.mean(nc[-50:])
        rsi = compute_rsi(nc)
        print(f"\n  NIFTY: {spot:,.2f}  |  1D: {ret_1d:+.2f}%  5D: {ret_5d:+.2f}%  20D: {ret_20d:+.2f}%")
        print(f"  RSI: {rsi:.1f}  |  SMA20: {sma20:,.0f} ({'above' if spot>sma20 else 'BELOW'})  SMA50: {sma50:,.0f} ({'above' if spot>sma50 else 'BELOW'})")
        print(f"  Regime: {regime_result['regime']} (risk_mult={regime_risk:.2f})")

    if vix_df is not None:
        vix_val_final = vix_df['Close'].values.astype(float)[-1]
        print(f"  VIX: {vix_val_final:.2f}")

    # --- Gate 8: Tail Risk ---
    print("\n" + "=" * 78)
    print("🛑 GATE 8: TAIL RISK SHIELD")
    print("=" * 78)
    if nifty_df is not None:
        nifty_returns = np.diff(np.log(nc))
        tail_result = tail_risk.compute(nifty_returns)
        print(f"\n  VaR (95%):  {tail_result['var_95']:.2f}% daily")
        print(f"  CVaR (95%): {tail_result['cvar_95']:.2f}% daily")
        print(f"  Worst Day:  {tail_result['worst_day']:.2f}%")
        print(f"  Risk Level: {tail_result['risk_level']}")
        if tail_result['risk_level'] == 'CRITICAL':
            regime_risk *= 0.5
            print(f"  ⚠️ CRITICAL tail risk — halving all position sizes")
    else:
        tail_result = {'risk_level': 'UNKNOWN'}

    # --- Gate 12: News Intelligence ---
    news_report = None
    news_sector_mults = {s: 1.0 for s in SECTORS}
    if HAS_GATE12:
        try:
            print("\n" + "=" * 78)
            news_engine = NewsIntelligenceEngine()
            news_report = news_engine.run(verbose=True)
            if news_report:
                news_sector_mults = news_report.get('sector_multipliers', news_sector_mults)
                global_risk = news_report.get('global_risk_score', 0)
                # Global news risk affects regime_risk
                if global_risk < -0.3:
                    regime_risk *= 0.70
                    print(f"  ⚠️ SEVERE news risk ({global_risk:+.3f}) — reducing all sizing by 30%")
                elif global_risk < -0.15:
                    regime_risk *= 0.85
                    print(f"  ⚠️ Elevated news risk ({global_risk:+.3f}) — reducing all sizing by 15%")
        except Exception as e:
            print(f"  ⚠️ Gate 12 failed ({e}) — using neutral news multipliers")
    else:
        print("\n  ⬜ Gate 12 (News Intelligence): not available — install news_intelligence.py")

    # --- Unusual Activity Scanner ---
    activity_report = None
    if HAS_ACTIVITY_SCANNER:
        try:
            print("\n" + "=" * 78)
            activity_scanner = UnusualActivityScanner()
            activity_report = activity_scanner.scan_all(
                symbols=list(stock_data.keys()),
                stock_data=stock_data,
                verbose=True,
            )
        except Exception as e:
            print(f"  ⚠️ Activity Scanner failed ({e}) — continuing without")
    else:
        print("\n  ⬜ Activity Scanner: not available — install unusual_activity_scanner.py")

    # --- Options Only Mode ---
    if options_only:
        # ═══════════════════════════════════════════════════════════
        # PART 1: NIFTY INDEX OPTIONS
        # ═══════════════════════════════════════════════════════════
        run_options_analysis(nifty_df, vix_df, garch_result, regime_result, cross_data,
                            index_name='NIFTY', index_ticker='^NSEI', lot_size=75, strike_step=100)

        # ═══════════════════════════════════════════════════════════
        # PART 2: BANKNIFTY INDEX OPTIONS
        # ═══════════════════════════════════════════════════════════
        banknifty_df = cross_data.get('^NSEBANK')
        if banknifty_df is not None and len(banknifty_df) > 100:
            print("\n\n")
            # GARCH on BankNIFTY
            bnf_c = banknifty_df['Close'].values.astype(float)
            bnf_garch = garch.fit_and_forecast(bnf_c)
            if bnf_garch:
                print(f"  📈 BANKNIFTY GARCH: Forecast={bnf_garch['garch_forecast']:.1f}%  "
                      f"RV20d={bnf_garch['realized_20d']:.1f}%  "
                      f"Ratio={bnf_garch['vol_ratio']:.2f}x")

            # Regime on BankNIFTY
            bnf_regime = regime_det.detect(bnf_c,
                                           banknifty_df['High'].values.astype(float),
                                           banknifty_df['Low'].values.astype(float))
            print(f"  📊 BANKNIFTY Regime: {bnf_regime['regime']} (risk_mult={bnf_regime['risk_mult']:.2f})")

            run_options_analysis(banknifty_df, vix_df, bnf_garch, bnf_regime, cross_data,
                                index_name='BANKNIFTY', index_ticker='^NSEBANK',
                                lot_size=30, strike_step=100)
        else:
            print("\n  ⚠️ BANKNIFTY data unavailable — skipping index options")

        # ═══════════════════════════════════════════════════════════
        # PART 3: EQUITY STOCK OPTIONS (F&O eligible NIFTY50)
        # ═══════════════════════════════════════════════════════════
        print("\n\n" + "=" * 78)
        print("🏛️  EQUITY STOCK OPTIONS SCAN")
        print(f"   F&O-eligible stocks from NIFTY50 universe")
        print("=" * 78)

        # Download stock data (skipped earlier in --options mode)
        print("\n  📡 Downloading NIFTY50 stock data for options scan...")
        eq_stock_data = {}
        for sym in NIFTY50:
            if sym not in FNO_LOT_SIZE:
                continue  # Skip non-F&O stocks
            try:
                df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
                if len(df) > 100:
                    eq_stock_data[sym] = df
            except:
                pass
        print(f"  ✅ {len(eq_stock_data)} F&O stocks loaded")

        # Run signal pipeline on each stock
        print(f"\n  🧠 Running signal pipeline on {len(eq_stock_data)} stocks...")
        eq_results = []
        for sym, df in eq_stock_data.items():
            try:
                features, nn_feat = compute_all_features(df, nifty_df, vix_df)
                if features is None:
                    continue

                c = df['Close'].values.astype(float)
                chg = (c[-1] / c[-2] - 1) * 100
                atr = compute_atr(df)

                # Gate 1-2: Neural Net + AutoTrainer
                signal = 'HOLD'
                conf = 'LOW'
                nn_result = None

                # PRIMARY: AutoTrainer PPO+FiLM
                if at_engine is not None:
                    try:
                        v = df['Volume'].values.astype(float) if 'Volume' in df.columns else None
                        at_raw = at_engine.generate_signal(c, v, symbol=sym)
                        at_conf = at_raw.get('confidence', 0)
                        at_act = at_raw.get('action', 'HOLD')
                        if at_act != 'HOLD' and at_conf >= 0.55:
                            signal = at_act
                            conf = 'HIGH' if at_conf > 0.70 else 'MEDIUM'
                            nn_result = {'signal': signal, 'confidence': conf,
                                         'avg_confidence': at_conf, 'engine': 'autotrainer'}
                    except Exception:
                        pass

                # SECONDARY: NeuralEnsemble (if AT didn't produce a signal)
                if signal == 'HOLD':
                    old_nn = neural.predict(nn_feat) if nn_feat is not None else None
                    if old_nn:
                        signal = old_nn['signal']
                        conf = old_nn['confidence']
                        nn_result = old_nn
                    else:
                        mom = features.get('momentum_20d', 0)
                        rsi = features.get('rsi', 50)
                        trend_str = features.get('trend_strength', 0)
                        score = (1 if mom > 0.02 else -1 if mom < -0.02 else 0) + \
                                (1 if rsi < 35 else -1 if rsi > 65 else 0) + \
                                (1 if trend_str > 0.5 else -1 if trend_str < -0.5 else 0)
                        if score >= 2: signal, conf = 'STRONG_BUY', 'HIGH'
                        elif score >= 1: signal, conf = 'BUY', 'MEDIUM'
                        elif score <= -2: signal, conf = 'STRONG_SELL', 'HIGH'
                        elif score <= -1: signal, conf = 'SELL', 'MEDIUM'
                        else: signal, conf = 'HOLD', 'LOW'

                # Gate 3: Regime per stock
                stock_regime = regime_det.detect(c, df['High'].values.astype(float),
                                                  df['Low'].values.astype(float))

                # Gate 8: Tail risk
                stock_returns = np.diff(np.log(c))
                stock_tail = tail_risk.compute(stock_returns)

                # Gate 9: Kelly
                kelly_result = kelly.compute(
                    win_rate=bt_wr, avg_win=bt_avg_win, avg_loss=bt_avg_loss,
                    account_size=ACCOUNT_SIZE, price=c[-1]
                )

                # Gate 10: MacroGuard
                clean = sym.replace('.NS', '')
                sector = STOCK_SECTOR.get(clean, 'OTHER')
                macro_mult, _ = mg.get_multiplier(sym)

                # Gate 12: News per-sector
                eq_news_mult = news_sector_mults.get(sector, 1.0)

                # Combined mult — all gates
                combined = min(regime_risk, stock_regime['risk_mult'], macro_mult) * eq_news_mult
                if stock_tail['risk_level'] == 'CRITICAL':
                    combined *= 0.5
                elif stock_tail['risk_level'] == 'ELEVATED':
                    combined *= 0.75

                eq_results.append({
                    'symbol': sym,
                    'clean': clean,
                    'price': float(c[-1]),
                    'chg': chg,
                    'signal': signal,
                    'confidence': conf,
                    'atr': atr,
                    'features': features,
                    'regime': stock_regime,
                    'tail': stock_tail,
                    'kelly': kelly_result,
                    'macro_mult': macro_mult,
                    'combined_mult': combined,
                })
            except Exception as e:
                pass

        # Split by signal
        eq_buys = [r for r in eq_results if 'BUY' in r['signal']]
        eq_sells = [r for r in eq_results if 'SELL' in r['signal']]
        eq_holds = [r for r in eq_results if r['signal'] == 'HOLD']

        eq_buys.sort(key=lambda x: 0 if x['confidence'] == 'HIGH' else (1 if x['confidence'] == 'MEDIUM' else 2))
        eq_sells.sort(key=lambda x: 0 if x['confidence'] == 'HIGH' else (1 if x['confidence'] == 'MEDIUM' else 2))

        vix_now = 14.0
        if vix_df is not None:
            vix_now = float(vix_df['Close'].values.astype(float)[-1])

        # === BUY Signal Options ===
        if eq_buys:
            print(f"\n  🟢 BULLISH OPTIONS TRADES ({len(eq_buys)} stocks with BUY signal)")
            print(f"  {'─'*70}")
            for r in eq_buys:
                lot_sz = FNO_LOT_SIZE.get(r['symbol'])
                if not lot_sz:
                    continue
                opts = stock_options_recommendation(
                    symbol=r['symbol'], price=r['price'], signal=r['signal'],
                    atr=r['atr'], confidence=r['confidence'],
                    vix_val=vix_now, kelly_pct=r['kelly']['pct'], account=ACCOUNT_SIZE
                )
                if opts:
                    print(f"\n  📌 {r['clean']:12s}  ₹{r['price']:>9,.2f}  {r['signal']} ({r['confidence']})")
                    print(f"     RSI: {r['features'].get('rsi', 0):.0f}  "
                          f"Mom20d: {r['features'].get('momentum_20d', 0):+.2%}  "
                          f"Regime: {r['regime']['regime']}  "
                          f"Risk Mult: {r['combined_mult']:.2f}")
                    print(f"     Kelly: ₹{r['kelly']['amount']:,.0f} ({r['kelly']['pct']:.1f}%)  "
                          f"Lot Size: {lot_sz}")
                    for si, so in enumerate(opts, 1):
                        print(f"     [{si}] {so['type']}: {so['legs']}")
                        print(f"         Expiry: {so['expiry']}  |  Risk: {so['risk_level']}")
                        if 'net_debit' in so:
                            print(f"         Debit: ₹{so['net_debit']:.2f}/share  |  Lot Cost: ₹{so.get('lot_cost', 0):,.0f}")
                            print(f"         Max Profit: ₹{so['max_profit']}/share  |  Max Loss: ₹{so['max_loss']}/share")
                            if 'risk_reward' in so:
                                print(f"         Breakeven: ₹{so['breakeven']:,.2f}  |  R:R = 1:{so['risk_reward']:.1f}")
                        elif 'net_credit' in so:
                            print(f"         Credit: ₹{so['net_credit']:.2f}/share  |  Lot Income: ₹{so.get('lot_income', 0):,.0f}")
                            print(f"         Max Profit: ₹{so['max_profit']}/share  |  Breakeven: ₹{so['breakeven']:,.2f}")
                        if 'delta' in so:
                            print(f"         Delta: {so['delta']:.3f}  |  Theta: {so['theta']:.3f}")
        else:
            print(f"\n  ⚠️ No BUY signals — no bullish equity options trades")

        # === SELL Signal Options ===
        if eq_sells:
            print(f"\n  🔴 BEARISH OPTIONS TRADES ({len(eq_sells)} stocks with SELL signal)")
            print(f"  {'─'*70}")
            for r in eq_sells:
                lot_sz = FNO_LOT_SIZE.get(r['symbol'])
                if not lot_sz:
                    continue
                opts = stock_options_recommendation(
                    symbol=r['symbol'], price=r['price'], signal=r['signal'],
                    atr=r['atr'], confidence=r['confidence'],
                    vix_val=vix_now, kelly_pct=0, account=ACCOUNT_SIZE
                )
                if opts:
                    print(f"\n  📌 {r['clean']:12s}  ₹{r['price']:>9,.2f}  {r['signal']} ({r['confidence']})")
                    print(f"     RSI: {r['features'].get('rsi', 0):.0f}  "
                          f"Mom20d: {r['features'].get('momentum_20d', 0):+.2%}  "
                          f"Regime: {r['regime']['regime']}")
                    for si, so in enumerate(opts[:2], 1):  # Top 2 strategies
                        print(f"     [{si}] {so['type']}: {so['legs']}")
                        print(f"         Expiry: {so['expiry']}  |  Risk: {so['risk_level']}")
                        if 'net_debit' in so:
                            print(f"         Debit: ₹{so['net_debit']:.2f}  |  Lot: ₹{so.get('lot_cost', 0):,.0f}  |  R:R = 1:{so.get('risk_reward', 0):.1f}")

        # === HOLD Signal — Neutral ===
        eq_neutral = [r for r in eq_holds if FNO_LOT_SIZE.get(r['symbol'])]
        if eq_neutral:
            print(f"\n  ⚪ NEUTRAL STOCKS ({len(eq_neutral)} HOLDs) — no directional options recommended")
            for r in eq_neutral[:5]:
                print(f"     {r['clean']:12s}  ₹{r['price']:>9,.2f}  HOLD  "
                      f"RSI: {r['features'].get('rsi', 0):.0f}  "
                      f"Regime: {r['regime']['regime']}")

        # Summary
        print("\n" + "=" * 78)
        print("📋 OPTIONS MODE SUMMARY")
        print("=" * 78)
        print(f"  NIFTY Options:    ✅")
        bnf_status = "✅" if banknifty_df is not None and len(banknifty_df) > 100 else "❌"
        print(f"  BANKNIFTY Options:{bnf_status}")
        print(f"  Equity Options:   {len(eq_buys)} BUY / {len(eq_sells)} SELL / {len(eq_holds)} HOLD")
        print(f"  Regime: {regime_result['regime']}  |  Tail: {tail_result['risk_level']}")
        print(f"  Account: ₹{ACCOUNT_SIZE:,.0f}")
        print("=" * 78)
        return

    # --- Scan Stocks (Gates 1-2, 5-7, 9, 11) ---
    print("\n" + "=" * 78)
    print("🧠 FULL 13-GATE STOCK SCAN")
    print("=" * 78)

    results = []
    for sym, df in stock_data.items():
        try:
            features, nn_feat = compute_all_features(df, nifty_df, vix_df)
            if features is None: continue

            c = df['Close'].values.astype(float)
            chg = (c[-1] / c[-2] - 1) * 100
            atr = compute_atr(df)

            # Gate 1-2: Neural Net Ensemble + AutoTrainer
            nn_result = None
            at_result = None

            # PRIMARY: AutoTrainer PPO+FiLM (regime-aware)
            if at_engine is not None:
                try:
                    v = df['Volume'].values.astype(float) if 'Volume' in df.columns else None
                    at_raw = at_engine.generate_signal(c, v, symbol=sym)
                    if at_raw.get('action', 'HOLD') != 'HOLD' or at_raw.get('confidence', 0) > 0:
                        at_conf = at_raw.get('confidence', 0)
                        at_act = at_raw.get('action', 'HOLD')
                        # Map to nn_result format for downstream compatibility
                        at_result = {
                            'signal': at_act,
                            'confidence': 'HIGH' if at_conf > 0.70 else 'MEDIUM' if at_conf > 0.55 else 'LOW',
                            'votes': {'autotrainer': at_act},
                            'avg_confidence': at_conf,
                            'probs': {'autotrainer': {
                                'BUY': at_conf if at_act == 'BUY' else (1 - at_conf) / 2,
                                'SELL': at_conf if at_act == 'SELL' else (1 - at_conf) / 2,
                                'HOLD': at_conf if at_act == 'HOLD' else (1 - at_conf) / 2,
                                'confidence': at_conf,
                            }},
                            'regime': at_raw.get('regime_name', 'UNKNOWN'),
                            'engine': 'autotrainer',
                        }
                except Exception:
                    at_result = None

            # SECONDARY: Old NeuralEnsemble (3 A2C models)
            old_nn_result = neural.predict(nn_feat) if nn_feat is not None else None

            # COMBINE: AutoTrainer takes priority, ensemble is fallback
            if at_result is not None and old_nn_result is not None:
                # Both available — combine votes
                at_act = at_result['signal']
                nn_act = old_nn_result['signal'].replace('STRONG ', '')
                at_c = at_result['avg_confidence']
                nn_c = old_nn_result['avg_confidence']

                combined_votes = dict(old_nn_result.get('votes', {}))
                combined_votes['autotrainer'] = at_act

                if at_act == nn_act:
                    # Agreement: boost confidence
                    signal = at_act
                    avg_nn_conf = min(at_c * 0.6 + nn_c * 0.4 + 0.08, 0.99)
                    conf = 'HIGH' if avg_nn_conf > 0.70 else 'MEDIUM' if avg_nn_conf > 0.55 else 'LOW'
                elif at_act != 'HOLD' and nn_act == 'HOLD':
                    # Only AT has signal — use it
                    signal = at_act
                    avg_nn_conf = at_c * 0.85
                    conf = at_result['confidence']
                elif nn_act != 'HOLD' and at_act == 'HOLD':
                    # Only ensemble has signal — use it but lower confidence
                    signal = old_nn_result['signal']
                    avg_nn_conf = nn_c * 0.7
                    conf = 'MEDIUM' if old_nn_result['confidence'] == 'HIGH' else 'LOW'
                else:
                    # Disagreement (BUY vs SELL) — safer to HOLD
                    signal = 'HOLD'
                    avg_nn_conf = 0.3
                    conf = 'LOW'
                votes = combined_votes
                nn_result = at_result  # for drift monitor
            elif at_result is not None:
                signal = at_result['signal']
                conf = at_result['confidence']
                votes = at_result['votes']
                avg_nn_conf = at_result['avg_confidence']
                nn_result = at_result
            elif old_nn_result is not None:
                nn_result = old_nn_result
                signal = nn_result['signal']
                conf = nn_result['confidence']
                votes = nn_result['votes']
                avg_nn_conf = nn_result['avg_confidence']
            else:
                # Fallback to rule-based
                signal, conf, votes, _ = _rule_ensemble(features)
                avg_nn_conf = 0.5

            # Gate 10: MacroGuard
            macro_mult, macro_gates = mg.get_multiplier(sym)

            # Gate 3: Per-stock regime (using stock's own prices)
            stock_regime = regime_det.detect(c)
            stock_regime_mult = stock_regime['risk_mult']

            # Gate 4: Per-stock GARCH
            stock_garch = garch.fit_and_forecast(c)

            # Gate 8: Per-stock tail risk
            stock_returns = np.diff(np.log(c))
            stock_tail = tail_risk.compute(stock_returns)

            # Gate 9: Kelly Sizing
            kelly_result = kelly.compute(
                win_rate=bt_wr,
                avg_win_pct=bt_avg_win,
                avg_loss_pct=bt_avg_loss,
                confidence=avg_nn_conf,
                regime_mult=min(regime_risk, stock_regime_mult, macro_mult),
            )

            # Gate 11: Feed drift monitor
            if nn_result:
                drift.update('model_accuracy', avg_nn_conf)

            # Gate 13A: Cross-Asset Attention — dynamic macro multiplier
            attn_result = None
            attn_mult = 1.0
            g13_sector = 'BANKING'  # default
            if gate13 is not None and gate13_global is not None and len(gate13_global) > 0:
                try:
                    # Map daily_signals sector name to gate13 sector name
                    ds_sector = STOCK_SECTOR.get(sym.replace('.NS', ''), 'Consumer')
                    g13_sector_map = {
                        'Banking': 'BANKING', 'IT': 'IT', 'Energy': 'ENERGY',
                        'Metals': 'METALS', 'Auto': 'AUTO', 'Pharma': 'PHARMA',
                        'FMCG': 'FMCG', 'FinServ': 'NBFC', 'Infra': 'INFRA',
                        'Consumer': 'CONSUMER', 'Telecom': 'TELECOM',
                        'Chemicals': 'ENERGY', 'Defence': 'INFRA', 'Travel': 'CONSUMER',
                    }
                    g13_sector = g13_sector_map.get(ds_sector, 'BANKING')
                    attn_result = gate13.attention_macro_mult(
                        symbol=sym,
                        global_data=gate13_global[-1],
                        regime_data=gate13_regime[-1],
                        sector=g13_sector,
                    )
                    attn_mult = attn_result['multiplier']
                except Exception:
                    attn_mult = 1.0

            # Gate 13B: TFT directional signal
            tft_result = None
            if gate13 is not None:
                try:
                    feat_hist = build_tft_feature_history(df, nifty_df, vix_df, seq_len=60)
                    if feat_hist is not None:
                        now = datetime.now()
                        known_future = np.array([
                            [now.weekday() / 4.0, np.sin(2 * np.pi * now.month / 12),
                             max(0, 25 - now.day) / 30.0,
                             f.get('vix_regime', 0.0),
                             1.0 if now.month in (1, 2, 3) else 0.0]
                            for _ in range(3)
                        ])
                        tft_result = gate13.tft_predict(
                            symbol=sym,
                            features_history=feat_hist,
                            known_future=known_future,
                            sector=g13_sector,
                        )
                except Exception:
                    tft_result = None

            # Combined risk multiplier — ALL 13 GATES
            # Gate 13A combines with MacroGuard — takes the MORE CONSERVATIVE of the two
            if attn_result:
                effective_macro = min(macro_mult, attn_mult)  # Never less conservative than MacroGuard
            else:
                effective_macro = macro_mult

            # Gate 3 (per-stock): Use most conservative of NIFTY regime and stock regime
            regime_combined = min(regime_risk, stock_regime_mult)

            # Gate 4: GARCH vol ratio — high forecast vol reduces sizing
            garch_mult = 1.0
            if stock_garch:
                vol_ratio = stock_garch.get('vol_ratio', 1.0)
                if vol_ratio > 2.5:
                    garch_mult = 0.60
                elif vol_ratio > 2.0:
                    garch_mult = 0.75
                elif vol_ratio > 1.5:
                    garch_mult = 0.85

            # Gate 8: Tail risk — graduated (not just binary)
            tail_mult = 1.0
            if stock_tail['risk_level'] == 'CRITICAL':
                tail_mult = 0.50
            elif stock_tail['risk_level'] == 'ELEVATED':
                tail_mult = 0.75

            # Gate 11: ADWIN Drift — if model or vol streams drifted, reduce sizing
            drift_snap = drift.report()
            drift_mult = drift_snap.get('risk_mult', 1.0)

            # Gate 12: News Intelligence — per-sector multiplier
            clean_sym = sym.replace('.NS', '')
            stock_sector = STOCK_SECTOR.get(clean_sym, 'Consumer')
            news_mult = news_sector_mults.get(stock_sector, 1.0)

            # Unusual Activity Scanner — institutional footprint adjustment
            activity_score = 0
            activity_signal = 'NOT_SCANNED'
            activity_adj = 1.0
            if activity_report:
                activity_score, activity_signal, activity_adj = get_stock_activity_score(
                    activity_report, sym)

            combined_mult = max(0.10, effective_macro * regime_combined * garch_mult * tail_mult * drift_mult * news_mult * activity_adj)

            # Apply gates — block signals if risk is too high
            original = signal
            block_reason = ''
            if combined_mult < 0.30 and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'; block_reason = 'risk_mult<0.30'
            elif combined_mult < 0.55 and signal == 'STRONG BUY':
                signal = 'BUY'; conf = 'MEDIUM'
            elif stock_tail['risk_level'] == 'CRITICAL' and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'; block_reason = 'CRITICAL_tail'

            # Gate 4: GARCH — block if vol explosion
            if garch_mult <= 0.60 and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'
                vr = stock_garch.get('vol_ratio', 0) if stock_garch else 0
                block_reason = f'GARCH_EXTREME(vol_ratio={vr:.2f}x)'

            # Gate 11: Drift — block if 2+ streams drifted
            if drift_snap.get('action') == 'BLOCK' and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'
                block_reason = f"DRIFT_BLOCK({drift_snap.get('reason', '')})"

            # Gate 12: News — block if severe bearish news for this sector
            if news_mult < 0.70 and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'
                block_reason = f'NEWS_BEARISH({stock_sector},mult={news_mult:.2f})'

            # Activity Scanner: Distribution = institutions selling, don't buy
            if activity_signal == 'DISTRIBUTION' and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'
                block_reason = f'INST_DISTRIBUTION(score={activity_score:.0f})'

            # Gate 0: Fundamental block
            fund_info = fund_scores.get(sym, {})
            if sym in fund_blocked and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'
                block_reason = f"FUND_BLOCK(score={fund_info.get('score','?')},altman={fund_info.get('altman','?')})"

            # Gate 13B: TFT directional block
            if tft_result and 'BUY' in signal and tft_result['direction_1d'] < 0.35:
                signal = 'HOLD'; conf = 'LOW'
                block_reason = f"TFT_BEARISH(1d={tft_result['direction_1d']:.0%})"
            elif tft_result and signal in ('SELL', 'STRONG SELL') and tft_result['direction_1d'] > 0.65:
                signal = 'HOLD'; conf = 'LOW'
                block_reason = f"TFT_BULLISH(1d={tft_result['direction_1d']:.0%})"

            results.append({
                'symbol': sym.replace('.NS', ''), 'price': c[-1], 'chg': chg,
                'signal': signal, 'original': original, 'confidence': conf,
                'votes': votes, 'features': features, 'atr': atr,
                'macro_mult': macro_mult, 'macro_gates': macro_gates,
                'regime': stock_regime, 'garch': stock_garch, 'tail': stock_tail,
                'kelly': kelly_result, 'combined_mult': combined_mult,
                'nn_conf': avg_nn_conf, 'blocked': signal != original,
                'block_reason': block_reason,
                'nn_active': nn_result is not None,
                'fundamental': fund_info,
                'gate13_attn': attn_result,
                'gate13_tft': tft_result,
                'garch_mult': garch_mult,
                'tail_mult': tail_mult,
                'drift_mult': drift_mult,
                'news_mult': news_mult,
                'stock_sector': stock_sector,
                'activity_score': activity_score,
                'activity_signal': activity_signal,
                'activity_adj': activity_adj,
            })
        except Exception as e:
            pass

    # Sort
    order = {'STRONG BUY': 0, 'BUY': 1, 'HOLD': 2, 'SELL': 3, 'STRONG SELL': 4}
    results.sort(key=lambda x: (order.get(x['signal'], 5), -abs(x['features']['momentum_20d'])))

    buys = [r for r in results if 'BUY' in r['signal']]
    sells = [r for r in results if 'SELL' in r['signal']]
    blocked = [r for r in results if r['blocked']]

    # Signal table
    nn_tag = "🧠" if neural.available or at_engine else "📏"
    src = "AutoTrainer PPO+FiLM + Ensemble" if at_engine else ("Neural Net Ensemble" if neural.available else "Rule-Based Fallback")
    print(f"\n  {nn_tag} Signal Source: {src}")
    at_col = "  {'AT':>4s}" if at_engine else ""
    print(f"\n  {'Stock':12s} {'Price':>9s} {'Chg':>7s} {'Signal':>12s} {'Conf':>6s} {'Macro':>5s} {'Kelly':>6s}  {'Mom':>5s} {'MR':>5s} {'RA':>5s}" + (f"  {'AT':>4s}" if at_engine else ""))
    print("  " + "-" * (85 + (6 if at_engine else 0)))
    for r in results:
        mf = f"{r['macro_mult']:.2f}" if r['macro_mult'] < 0.95 else " 1.0 "
        kf = f"{r['kelly']['pct']:.1f}%" if r['kelly']['pct'] > 0 else "  0  "
        bk = " ⛔" if r['blocked'] else ""
        at_vote = f"  {r['votes'].get('autotrainer','—'):>4s}" if at_engine else ""
        print(f"  {r['symbol']:12s} {r['price']:>9.2f} {r['chg']:>+6.2f}% {r['signal']:>12s} {r['confidence']:>6s} {mf:>5s} {kf:>6s}  "
              f"{r['votes'].get('momentum','?'):>5s} {r['votes'].get('mean_rev','?'):>5s} {r['votes'].get('risk_adj','?'):>5s}{at_vote}{bk}")
    print("  " + "-" * (85 + (6 if at_engine else 0)))
    print(f"  Total: {len(buys)} BUY  |  {len(results)-len(buys)-len(sells)} HOLD  |  {len(sells)} SELL")
    if blocked:
        fund_blocks = [r for r in blocked if 'FUND_BLOCK' in r.get('block_reason', '')]
        risk_blocks = [r for r in blocked if 'FUND_BLOCK' not in r.get('block_reason', '')]
        if risk_blocks:
            print(f"  ⛔ {len(risk_blocks)} blocked by risk gates: {', '.join(r['symbol'] for r in risk_blocks)}")
        if fund_blocks:
            print(f"  📊 {len(fund_blocks)} blocked by fundamentals: {', '.join(r['symbol'] for r in fund_blocks)}")

    # --- Detailed BUYs ---
    if buys:
        print("\n" + "=" * 78)
        print("🟢 TRADE CANDIDATES — ALL 13 GATES PASSED")
        print("=" * 78)
        for r in buys:
            f = r['features']; entry = r['price']
            sl = entry - 1.5 * r['atr']; t1 = entry + 2.0 * r['atr']; t2 = entry + 3.0 * r['atr']
            rr = (t1 - entry) / (entry - sl)
            sector = STOCK_SECTOR.get(r['symbol'], '?')

            print(f"\n  {'✅✅' if 'STRONG' in r['signal'] else '✅'} {r['symbol']} @ ₹{entry:,.2f}  |  {r['signal']} ({r['confidence']})  |  {sector}")
            print(f"     Features: Mom={f['momentum_20d']:+.2%}  Z={f['mean_rev_z']:+.2f}  Vol={f['vol_regime']:.2f}x  Hurst={f['hurst']:.3f}  RSI={f['rsi_14']:.1f}")
            print(f"     Technicals: MACD={f['macd']:.2f}  BollPos={f['bollinger_pos']:.2f}  ATR%={f['atr_pct']:.2f}  Vol20d={f['vol_20d_ann']:.1f}%")
            print(f"     Entry: ₹{entry:,.2f}  |  SL: ₹{sl:,.2f} ({(sl-entry)/entry*100:+.1f}%)  |  T1: ₹{t1:,.2f}  |  R:R = 1:{rr:.1f}")

            # Gate results
            print(f"     ── Gate Results (All 13) ──")
            print(f"     Gate 1-2  Ensemble: {r['signal']} (NN conf={r['nn_conf']:.2f})")
            print(f"     Gate 3    Regime:   {r['regime']['regime']} (mult={r['regime']['risk_mult']:.2f})")
            if r['garch']:
                vr = r['garch'].get('vol_ratio', 0)
                g4_icon = "🟢" if r['garch_mult'] >= 0.95 else "🟡" if r['garch_mult'] >= 0.80 else "🔴"
                print(f"     Gate 4    GARCH:    {g4_icon} Forecast={r['garch']['garch_forecast']:.1f}%  Realized={r['garch']['realized_20d']:.1f}%  Ratio={vr:.2f}x  mult={r['garch_mult']:.2f}")
            print(f"     Gate 5-7  Features: Mom={r['features']['momentum_20d']:+.2%}  RSI={r['features']['rsi_14']:.0f}  Hurst={r['features']['hurst']:.3f}  BollPos={r['features']['bollinger_pos']:.2f}")
            tail_icon = "🟢" if r['tail_mult'] >= 0.95 else "🟡" if r['tail_mult'] >= 0.75 else "🔴"
            print(f"     Gate 8    TailRisk: {tail_icon} {r['tail']['risk_level']} (CVaR={r['tail']['cvar_95']:.2f}%)  mult={r['tail_mult']:.2f}")
            print(f"     Gate 9    Kelly:    {r['kelly']['signal']} — {r['kelly']['reason']}")
            print(f"     Gate 10   Macro:    {r['macro_mult']:.2f}x")
            for gn, gi in r['macro_gates'].items():
                if gi['m'] < 0.95:
                    print(f"               ⚠️ {gn}: {gi['m']:.2f}x — {gi['d']}")
            drift_icon = "🟢" if r['drift_mult'] >= 0.95 else "🟡" if r['drift_mult'] >= 0.70 else "🔴"
            print(f"     Gate 11   Drift:    {drift_icon} mult={r['drift_mult']:.2f}")
            news_icon = "🟢" if r['news_mult'] >= 0.95 else "🟡" if r['news_mult'] >= 0.80 else "🔴"
            print(f"     Gate 12   News:     {news_icon} {r.get('stock_sector','?')} mult={r['news_mult']:.2f}")
            # Activity Scanner display
            act_score = r.get('activity_score', 0)
            act_sig = r.get('activity_signal', 'N/A')
            act_adj = r.get('activity_adj', 1.0)
            act_icon = "🔥" if act_score >= 50 else "🟡" if act_score >= 35 else "⚪"
            print(f"     Activity  Scanner:  {act_icon} Score={act_score:.0f}/100  {act_sig}  adj={act_adj:.2f}x")
            # Gate 13 display
            if r.get('gate13_attn'):
                a = r['gate13_attn']
                used = min(r['macro_mult'], a['multiplier'])
                winner = "MacroGuard" if r['macro_mult'] <= a['multiplier'] else "Attention"
                print(f"     Gate 13A  Attn:     {a['multiplier']:.2f}x  Driver: {a['dominant_driver']}  Δ={a['static_vs_dynamic_delta']:.3f}")
                print(f"               Effective: min(macro={r['macro_mult']:.2f}, attn={a['multiplier']:.2f}) = {used:.2f}x  [{winner} wins]")
                top3 = sorted(a['proxy_weights'].items(), key=lambda x: x[1], reverse=True)[:3]
                wt_str = "  ".join(f"{k}={v:.0%}" for k, v in top3)
                print(f"               Weights:  {wt_str}")
            if r.get('gate13_tft'):
                t = r['gate13_tft']
                dir_icon = "🟢" if t['direction_1d'] > 0.55 else "🔴" if t['direction_1d'] < 0.45 else "⚪"
                print(f"     Gate 13B  TFT:      {dir_icon} 1d={t['direction_1d']:.0%}  3d={t['direction_3d']:.0%}  5d={t['direction_5d']:.0%}  ({t['confidence']})")
                print(f"               P50 ret:  1d={t['return_p50_1d']:+.3%}  3d={t['return_p50_3d']:+.3%}  5d={t['return_p50_5d']:+.3%}")
                print(f"               Top feat: {', '.join(f'{n}({w:.2f})' for n, w in t['top_features'])}")
            print(f"     ── Position ──")
            print(f"     Kelly Size: ₹{r['kelly']['amount']:,.0f} ({r['kelly']['pct']:.1f}% of capital)")
            print(f"     Combined Risk Mult: {r['combined_mult']:.2f}x  (macro×regime×garch×tail×drift×news×activity)")
            eff_amount = r['kelly']['amount'] * r['combined_mult']
            print(f"     Effective Size: ₹{eff_amount:,.0f} ({eff_amount/ACCOUNT_SIZE*100:.1f}% of ₹{ACCOUNT_SIZE:,.0f})")

            # Gate 0: Fundamental info (if cached)
            fi = r.get('fundamental', {})
            if fi:
                f_score = fi.get('score', '?')
                f_grade = fi.get('grade', '?')
                f_pe = fi.get('pe')
                f_roe = fi.get('roe')
                f_pio = fi.get('piotroski')
                f_alt = fi.get('altman', '?')
                f_fcf = fi.get('fcf_yield')
                f_de = fi.get('de')
                print(f"     ── Fundamentals ──")
                print(f"     Score: {f_score}/100 ({f_grade})  |  "
                      f"P/E: {f_pe or 'N/A'}  |  ROE: {f'{f_roe:.1f}%' if f_roe else 'N/A'}  |  "
                      f"Piotroski: {f_pio or 'N/A'}/9  |  Altman: {f_alt}")
                print(f"     FCF Yield: {f'{f_fcf:.1f}%' if f_fcf else 'N/A'}  |  "
                      f"D/E: {f_de if f_de else 'N/A'}")

            # === Stock Options Recommendations ===
            vix_now = vix_val_final if vix_val_final > 0 else 14.0
            stock_opts = stock_options_recommendation(
                symbol=r['symbol'], price=entry, signal=r['signal'],
                atr=r['atr'], confidence=r['confidence'],
                vix_val=vix_now, kelly_pct=r['kelly']['pct'],
                account=ACCOUNT_SIZE
            )
            if stock_opts:
                print(f"     ── Options Strategies ──")
                lot_sz = FNO_LOT_SIZE.get(r['symbol'], '?')
                print(f"     F&O Lot Size: {lot_sz}")
                for si, so in enumerate(stock_opts, 1):
                    print(f"     [{si}] {so['type']}: {so['legs']}")
                    print(f"         Expiry: {so['expiry']}  |  Risk: {so['risk_level']}")
                    if 'net_debit' in so:
                        print(f"         Net Debit: ₹{so['net_debit']:.2f}/share  |  Lot Cost: ₹{so.get('lot_cost', 0):,.0f}")
                        print(f"         Max Profit: ₹{so['max_profit']}/share  |  Max Loss: ₹{so['max_loss']}/share")
                        if 'risk_reward' in so:
                            print(f"         Breakeven: ₹{so['breakeven']:,.2f}  |  R:R = 1:{so['risk_reward']:.1f}")
                    elif 'net_credit' in so:
                        print(f"         Net Credit: ₹{so['net_credit']:.2f}/share  |  Lot Income: ₹{so.get('lot_income', 0):,.0f}")
                        print(f"         Max Profit: ₹{so['max_profit']}/share  |  Breakeven: ₹{so['breakeven']:,.2f}")
                    if 'delta' in so:
                        print(f"         Delta: {so['delta']:.3f}  |  Theta: {so['theta']:.3f}")
            elif r['symbol'] not in FNO_LOT_SIZE:
                print(f"     ── Options: Not F&O eligible (cash-only stock) ──")

    else:
        print(f"\n  ⚠️ NO BUY SIGNALS PASSED ALL 13 GATES — Stay in cash.")

    # --- Gate 11: Drift Report ---
    print("\n" + "=" * 78)
    print("🔀 GATE 11: DRIFT DETECTION")
    print("=" * 78)
    drift_report = drift.report()
    print(f"\n  Action: {drift_report['action']}  |  {drift_report['reason']}")
    for stream, info in drift_report.items():
        if isinstance(info, dict) and 'drifted' in info:
            icon = "🔴 DRIFT" if info['drifted'] else "🟢 Stable"
            print(f"  {stream:25s} {icon}  (mean={info['mean']:.4f}, drifts={info['drift_count']})")

    # --- Sells ---
    if sells and not quick:
        print(f"\n  🔴 SELL / AVOID:")
        for r in sells[:5]:
            print(f"     {r['symbol']:12s} ₹{r['price']:>9,.2f}  {r['signal']}  Mom={r['features']['momentum_20d']:+.2%}  "
                  f"Regime={r['regime']['regime']}  Tail={r['tail']['risk_level']}")
            # Stock options for SELL signals
            vix_now = vix_val_final if vix_val_final > 0 else 14.0
            sell_opts = stock_options_recommendation(
                symbol=r['symbol'], price=r['price'], signal=r['signal'],
                atr=r['atr'], confidence=r['confidence'],
                vix_val=vix_now, kelly_pct=0, account=ACCOUNT_SIZE
            )
            if sell_opts:
                for si, so in enumerate(sell_opts, 1):
                    if si == 1:  # Show top strategy only for sells
                        lot_sz = FNO_LOT_SIZE.get(r['symbol'], '?')
                        print(f"       → Options [{so['type']}]: {so['legs']}  (Lot: {lot_sz}, {so['expiry']})")
                        if 'net_debit' in so:
                            print(f"         Cost: ₹{so.get('lot_cost', 0):,.0f}/lot  |  R:R = 1:{so.get('risk_reward', 0):.1f}")

    # --- NIFTY Options Quick View ---
    if nifty_df is not None and vix_df is not None and not quick:
        print("\n" + "=" * 78)
        print("🎯 NIFTY OPTIONS (VRP-Guided)")
        print("=" * 78)
        iv = vix_val_final; rv_val = garch_result['realized_20d'] if garch_result else 14
        vrp_r = vrp_engine.compute(iv, rv_val)
        dm = spot * (iv/100) / np.sqrt(252); rl = round(spot / 100) * 100
        print(f"\n  IV: {iv:.1f}%  RV: {rv_val:.1f}%  VRP: {vrp_r['vrp']:+.1f}%  ({vrp_r['signal']})")
        print(f"  GARCH forecast: {garch_result['garch_forecast']:.1f}%" if garch_result else "  GARCH: N/A")
        print(f"  Daily move: ±{dm:.0f} pts  |  Range: {spot-dm:.0f} — {spot+dm:.0f}")
        print(f"  Regime strategy: {regime_result.get('strategy', 'N/A')}")
        print(f"  ℹ️  For full NIFTY options analysis run: python daily_signals_v2.py --options")

    # --- Summary ---
    print("\n" + "=" * 78)
    print("📋 RISK SUMMARY")
    print("=" * 78)
    all_m = [r['combined_mult'] for r in results]
    avg_m = np.mean(all_m) if all_m else 1.0
    if avg_m < 0.50: print(f"  🔴 ALERT: Avg risk mult {avg_m:.2f} — MINIMIZE EXPOSURE")
    elif avg_m < 0.75: print(f"  🟡 CAUTION: Avg risk mult {avg_m:.2f} — reduced sizing")
    else: print(f"  🟢 OK: Avg risk mult {avg_m:.2f}")
    print(f"  Regime: {regime_result['regime']}  |  Tail: {tail_result['risk_level']}  |  Drift: {drift_report['action']}")
    print(f"  Account: ₹{ACCOUNT_SIZE:,.0f}  |  Max per trade: ₹{ACCOUNT_SIZE*0.03:,.0f} (3%)")

    # ============================================================
    # MEAN REVERSION SCANNER (oversold bounce + overbought reversal)
    # ============================================================
    bounce_trades = []
    try:
        from mean_reversion import MeanReversionScanner
        mr_scanner = MeanReversionScanner()
        mr_vix = vix_val_final if vix_val_final > 0 else 15.0
        mr_regime = regime_result.get('regime', 'UNKNOWN')

        # VIX history for slope calculation
        mr_vix_hist = None
        if vix_df is not None and len(vix_df) >= 5:
            mr_vix_hist = list(vix_df['Close'].values.astype(float).flatten()[-5:])

        # Sector map from results
        mr_sectors = {r['symbol']: r.get('stock_sector', '') for r in results}

        # Clean FNO lot dict (v2 uses .NS suffix, scanner expects clean)
        mr_fno = {k.replace('.NS', ''): v for k, v in FNO_LOT_SIZE.items()}

        # Avg macro mult
        mr_macro = np.mean(all_m) if all_m else 1.0

        # Fundamental scores for quality gate
        mr_fund = {sym: info.get('score') for sym, info in fund_scores.items()
                   if info.get('score') is not None}

        mr_results = mr_scanner.scan(
            stock_data, vix=mr_vix, regime=mr_regime,
            sector_map=mr_sectors, fno_lot_sizes=mr_fno,
            macro_mult=mr_macro, vix_history=mr_vix_hist,
            fundamental_scores=mr_fund,
        )
        mr_scanner.print_report(mr_results)

        os_trades = [c for c in mr_results.get('oversold', []) if c['grade'] in ('A', 'B', 'C', 'S')]
        ob_trades = [c for c in mr_results.get('overbought', []) if c['grade'] in ('A', 'B', 'C', 'S')]
        bounce_trades = os_trades + ob_trades
    except ImportError:
        print("\n  ⚠️ mean_reversion.py not found — bounce scanner disabled")
    except Exception as e:
        print(f"\n  ⚠️ Bounce scanner error: {e}")

    # --- Save ---
    os.makedirs('daily_output', exist_ok=True)
    ds = datetime.now().strftime('%Y%m%d')
    out = {
        'date': ds, 'version': 'V8_FULL_13GATE',
        'nifty': float(spot), 'vix': float(vix_val_final),
        'regime': regime_result, 'tail_risk': tail_result,
        'drift': {k: v for k, v in drift_report.items() if k in ['action', 'risk_mult', 'reason']},
        'macro_avg': float(avg_m),
        'neural_active': neural.available,
        'gate13_active': gate13 is not None,
        'buys': [{
            'symbol': r['symbol'], 'price': r['price'], 'signal': r['signal'],
            'kelly_pct': r['kelly']['pct'], 'kelly_amount': r['kelly']['amount'],
            'combined_mult': r['combined_mult'], 'macro_mult': r['macro_mult'],
            'regime': r['regime']['regime'], 'tail': r['tail']['risk_level'],
            'sl': r['price'] - 1.5 * r['atr'],
            'target1': r['price'] + 2.0 * r['atr'],
            'fundamental_score': r.get('fundamental', {}).get('score'),
            'fundamental_grade': r.get('fundamental', {}).get('grade'),
            'fno_lot': FNO_LOT_SIZE.get(r['symbol']),
            'gate13_attn_mult': r.get('gate13_attn', {}).get('multiplier') if r.get('gate13_attn') else None,
            'gate13_attn_driver': r.get('gate13_attn', {}).get('dominant_driver') if r.get('gate13_attn') else None,
            'gate13_tft_1d': r.get('gate13_tft', {}).get('direction_1d') if r.get('gate13_tft') else None,
            'gate13_tft_3d': r.get('gate13_tft', {}).get('direction_3d') if r.get('gate13_tft') else None,
            'gate13_tft_5d': r.get('gate13_tft', {}).get('direction_5d') if r.get('gate13_tft') else None,
            'gate13_tft_confidence': r.get('gate13_tft', {}).get('confidence') if r.get('gate13_tft') else None,
            'options': stock_options_recommendation(
                symbol=r['symbol'], price=r['price'], signal=r['signal'],
                atr=r['atr'], confidence=r['confidence'],
                vix_val=vix_val_final if vix_val_final > 0 else 14.0,
            ) if r['symbol'] in FNO_LOT_SIZE else None,
        } for r in buys],
        'sells': [r['symbol'] for r in sells],
        'blocked': [{'symbol': r['symbol'], 'reason': r.get('block_reason', '')} for r in blocked],
        'total_scanned': len(results),
        'bounce_trades': [{'symbol': c['symbol'], 'score': c['score'], 'grade': c['grade'],
                           'direction': c.get('direction', 'LONG'),
                           'trade': c['trade'], 'metrics': c['metrics'], 'reasons': c['reasons']}
                          for c in bounce_trades] if bounce_trades else [],
    }
    fname = f'daily_output/signals_{ds}_v2.json'
    with open(fname, 'w') as fo:
        json.dump(out, fo, indent=2, default=str)

    print(f"\n  📁 Saved to {fname}")
    print("=" * 78)
    print(f"  Done. Good luck tomorrow!")
    print("=" * 78)


# ============================================================
# FALLBACK RULE-BASED ENSEMBLE
# ============================================================

def _rule_ensemble(features):
    """Fallback when neural net models aren't available"""
    votes = {}
    s = 0
    if features['momentum_20d'] > 0.03: s += 2
    elif features['momentum_20d'] > 0.01: s += 1
    elif features['momentum_20d'] < -0.03: s -= 2
    elif features['momentum_20d'] < -0.01: s -= 1
    if features['hurst'] > 0.55: s += 1
    if features['volume_confirm'] > 1.2: s += 1
    if features['cross_asset_rotation'] > 0.02: s += 1
    elif features['cross_asset_rotation'] < -0.02: s -= 1
    votes['momentum'] = 'BUY' if s >= 3 else ('SELL' if s <= -2 else 'HOLD')
    s = 0; z = features['mean_rev_z']
    if z < -2.0: s += 3
    elif z < -1.5: s += 2
    elif z < -1.0: s += 1
    elif z > 2.0: s -= 3
    elif z > 1.5: s -= 2
    elif z > 1.0: s -= 1
    if features['hurst'] < 0.45: s += 1 if z < 0 else -1
    if features['dist_52w_high'] < -0.15: s += 1
    votes['mean_rev'] = 'BUY' if s >= 2 else ('SELL' if s <= -2 else 'HOLD')
    s = 0
    if features['vol_regime'] < 0.85: s += 1
    elif features['vol_regime'] > 1.3: s -= 1
    if features['vix_regime'] < -0.5: s += 1
    elif features['vix_regime'] > 1.0: s -= 2
    if features['momentum_20d'] > 0.02 and features['vol_regime'] < 1.0: s += 2
    elif features['momentum_20d'] < -0.02 and features['vol_regime'] > 1.2: s -= 2
    if features['volume_confirm'] > 1.5 and features['momentum_20d'] > 0: s += 1
    votes['risk_adj'] = 'BUY' if s >= 2 else ('SELL' if s <= -2 else 'HOLD')
    counts = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
    for v in votes.values(): counts[v] += 1
    if counts['BUY'] == 3: sig, conf = 'STRONG BUY', 'HIGH'
    elif counts['SELL'] == 3: sig, conf = 'STRONG SELL', 'HIGH'
    elif counts['BUY'] >= 2: sig, conf = 'BUY', 'MEDIUM'
    elif counts['SELL'] >= 2: sig, conf = 'SELL', 'MEDIUM'
    else: sig, conf = 'HOLD', 'LOW'
    return sig, conf, votes, counts


if __name__ == '__main__':
    main()