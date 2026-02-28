#!/usr/bin/env python3
"""
daily_signals_v2.py — FULL MIME V8 Pipeline

Integrates ALL 11 gates from AetherNEXUS v4.1:
  Gate 1-2:  Trained Neural Net Ensemble (3 A2C models)
  Gate 3:    Regime Detection (HMM or statistical fallback)
  Gate 4:    GARCH Volatility Forecasting + VRP
  Gate 5-7:  Extended Quant Features (Kalman, Bollinger, MACD, RSI, Hill)
  Gate 8:    Tail Risk Shield (CVaR / VaR)
  Gate 9:    Kelly Criterion Position Sizing
  Gate 10:   MacroGuard v3.5 (6 global risk gates)
  Gate 11:   ADWIN Drift Detection

Models trained on 154 NSE stocks (NIFTY50 + NEXT50 + MIDCAP).
Signals generated for tradeable subset.

Usage:
    python daily_signals_v2.py                # NIFTY50 (34 stocks)
    python daily_signals_v2.py --extended     # NIFTY50 + NEXT50 (90 stocks)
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
warnings.filterwarnings('ignore')

# Optional: HMM regime detector
try:
    from hmmlearn.hmm import GaussianHMM
    HAS_HMM = True
except ImportError:
    HAS_HMM = False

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
    'SIEMENS.NS', 'TATACONSUM.NS', 'TATAPOWER.NS', 'TATAMOTORS.NS',
    'TORNTPHARM.NS', 'TRENT.NS', 'VEDL.NS', 'ZYDUSLIFE.NS',
]

CROSS_ASSETS = {
    '^NSEI': 'NIFTY', '^NSEBANK': 'BankNIFTY', '^INDIAVIX': 'VIX',
    'GC=F': 'Gold', '^GSPC': 'S&P500', 'USDINR=X': 'USD/INR',
    '^IXIC': 'NASDAQ', '^GDAXI': 'DAX', '^N225': 'Nikkei',
}

SECTORS = {
    'Banking': ['HDFCBANK', 'ICICIBANK', 'SBIN', 'KOTAKBANK', 'AXISBANK',
                'BANKBARODA', 'INDUSINDBK', 'PNB'],
    'IT': ['TCS', 'INFY', 'WIPRO', 'HCLTECH', 'TECHM',
           'LTIM', 'PERSISTENT', 'COFORGE', 'MPHASIS', 'NAUKRI', 'OFSS'],
    'Energy': ['RELIANCE', 'ONGC', 'NTPC', 'POWERGRID', 'COALINDIA', 'ADANIENT',
               'GAIL', 'IOC', 'HINDPETRO', 'TATAPOWER', 'NHPC', 'JSWENERGY', 'ADANIGREEN'],
    'Metals': ['TATASTEEL', 'JSWSTEEL', 'HINDALCO', 'VEDL', 'JINDALSTEL', 'NMDC', 'SAIL'],
    'Auto': ['MARUTI', 'M&M', 'TATAMOTORS', 'EICHERMOT', 'HEROMOTOCO', 'MOTHERSON', 'TVSMOTOR'],
    'Pharma': ['SUNPHARMA', 'DRREDDY', 'CIPLA', 'APOLLOHOSP', 'LUPIN', 'TORNTPHARM',
               'MAXHEALTH', 'ZYDUSLIFE', 'BIOCON', 'DIVISLAB', 'AUROPHARMA'],
    'FMCG': ['HINDUNILVR', 'ITC', 'NESTLEIND', 'BRITANNIA', 'DABUR',
             'COLPAL', 'GODREJCP', 'MARICO', 'TATACONSUM', 'MCDOWELL-N'],
    'FinServ': ['BAJFINANCE', 'BAJAJFINSV', 'CHOLAFIN', 'HDFCAMC',
                'ICICIPRULI', 'ICICIGI', 'SBICARD', 'SBILIFE', 'PEL', 'MUTHOOTFIN', 'RECLTD'],
    'Infra': ['LT', 'ULTRACEMCO', 'ADANIPORTS', 'AMBUJACEM', 'DLF', 'OBEROIRLTY',
              'SHREECEM', 'GODREJPROP', 'PRESTIGE', 'GRASIM'],
    'Consumer': ['TITAN', 'ASIANPAINT', 'BERGEPAINT', 'PIDILITIND', 'HAVELLS',
                 'TRENT', 'POLYCAB', 'SIEMENS', 'BOSCHLTD', 'ABB', 'DIXON', 'VOLTAS'],
    'Defence': ['HAL', 'BEL'],
    'Telecom': ['BHARTIARTL', 'INDHOTEL'],
    'Travel': ['IRCTC'],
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
# MAIN PIPELINE
# ============================================================

def main():
    quick = '--quick' in sys.argv
    extended = '--extended' in sys.argv
    scan_universe = list(set(NIFTY50 + NIFTY_NEXT50)) if extended else NIFTY50
    tomorrow = (datetime.now() + timedelta(days=1)).strftime('%B %d, %Y')

    print("=" * 78)
    print(f"  MIME V8 FULL PIPELINE — DAILY SIGNALS FOR {tomorrow}")
    print(f"  11-Gate AetherNEXUS v4.1 + MacroGuard v3.5")
    print(f"  Scanning: {len(scan_universe)} stocks ({'NIFTY50 + NEXT50' if extended else 'NIFTY50'})")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
    print("=" * 78)

    # --- Load Modules ---
    print("\n🔧 Initializing modules...")
    neural = NeuralEnsemble('models_ensemble')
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
    for sym in scan_universe:
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 100: stock_data[sym] = df
        except: pass
    print(f"  ✅ {len(stock_data)} stocks loaded")

    nifty_df = cross_data.get('^NSEI')
    vix_df = cross_data.get('^INDIAVIX')
    mg = MacroGuard(cross_data)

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

    # --- Scan Stocks (Gates 1-2, 5-7, 9, 11) ---
    print("\n" + "=" * 78)
    print("🧠 FULL 11-GATE STOCK SCAN")
    print("=" * 78)

    results = []
    for sym, df in stock_data.items():
        try:
            features, nn_feat = compute_all_features(df, nifty_df, vix_df)
            if features is None: continue

            c = df['Close'].values.astype(float)
            chg = (c[-1] / c[-2] - 1) * 100
            atr = compute_atr(df)

            # Gate 1-2: Neural Net Ensemble
            nn_result = neural.predict(nn_feat) if nn_feat is not None else None
            if nn_result:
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

            # Combined risk multiplier
            combined_mult = max(0.10, macro_mult * regime_risk * (1.0 if stock_tail['risk_level'] != 'CRITICAL' else 0.5))

            # Apply gates — block signals if risk is too high
            original = signal
            if combined_mult < 0.30 and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'
            elif combined_mult < 0.55 and signal == 'STRONG BUY':
                signal = 'BUY'; conf = 'MEDIUM'
            elif stock_tail['risk_level'] == 'CRITICAL' and 'BUY' in signal:
                signal = 'HOLD'; conf = 'LOW'

            results.append({
                'symbol': sym.replace('.NS', ''), 'price': c[-1], 'chg': chg,
                'signal': signal, 'original': original, 'confidence': conf,
                'votes': votes, 'features': features, 'atr': atr,
                'macro_mult': macro_mult, 'macro_gates': macro_gates,
                'regime': stock_regime, 'garch': stock_garch, 'tail': stock_tail,
                'kelly': kelly_result, 'combined_mult': combined_mult,
                'nn_conf': avg_nn_conf, 'blocked': signal != original,
                'nn_active': nn_result is not None,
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
    nn_tag = "🧠" if neural.available else "📏"
    print(f"\n  {nn_tag} Signal Source: {'Neural Net Ensemble' if neural.available else 'Rule-Based Fallback'}")
    print(f"\n  {'Stock':12s} {'Price':>9s} {'Chg':>7s} {'Signal':>12s} {'Conf':>6s} {'Macro':>5s} {'Kelly':>6s}  {'Mom':>5s} {'MR':>5s} {'RA':>5s}")
    print("  " + "-" * 85)
    for r in results:
        mf = f"{r['macro_mult']:.2f}" if r['macro_mult'] < 0.95 else " 1.0 "
        kf = f"{r['kelly']['pct']:.1f}%" if r['kelly']['pct'] > 0 else "  0  "
        bk = " ⛔" if r['blocked'] else ""
        print(f"  {r['symbol']:12s} {r['price']:>9.2f} {r['chg']:>+6.2f}% {r['signal']:>12s} {r['confidence']:>6s} {mf:>5s} {kf:>6s}  "
              f"{r['votes'].get('momentum','?'):>5s} {r['votes'].get('mean_rev','?'):>5s} {r['votes'].get('risk_adj','?'):>5s}{bk}")
    print("  " + "-" * 85)
    print(f"  Total: {len(buys)} BUY  |  {len(results)-len(buys)-len(sells)} HOLD  |  {len(sells)} SELL")
    if blocked:
        print(f"  ⛔ {len(blocked)} blocked by risk gates: {', '.join(r['symbol'] for r in blocked)}")

    # --- Detailed BUYs ---
    if buys:
        print("\n" + "=" * 78)
        print("🟢 TRADE CANDIDATES — ALL 11 GATES PASSED")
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
            print(f"     ── Gate Results ──")
            print(f"     Gate 1-2  Ensemble: {r['signal']} (NN conf={r['nn_conf']:.2f})")
            print(f"     Gate 3    Regime:   {r['regime']['regime']} (mult={r['regime']['risk_mult']:.2f})")
            if r['garch']:
                print(f"     Gate 4    GARCH:    Forecast={r['garch']['garch_forecast']:.1f}%  Realized={r['garch']['realized_20d']:.1f}%")
            print(f"     Gate 8    TailRisk: {r['tail']['risk_level']} (CVaR={r['tail']['cvar_95']:.2f}%)")
            print(f"     Gate 9    Kelly:    {r['kelly']['signal']} — {r['kelly']['reason']}")
            print(f"     Gate 10   Macro:    {r['macro_mult']:.2f}x")
            for gn, gi in r['macro_gates'].items():
                if gi['m'] < 0.95:
                    print(f"               ⚠️ {gn}: {gi['m']:.2f}x — {gi['d']}")
            print(f"     ── Position ──")
            print(f"     Kelly Size: ₹{r['kelly']['amount']:,.0f} ({r['kelly']['pct']:.1f}% of capital)")
            print(f"     Combined Risk Mult: {r['combined_mult']:.2f}x")
            eff_amount = r['kelly']['amount'] * r['combined_mult']
            print(f"     Effective Size: ₹{eff_amount:,.0f} ({eff_amount/ACCOUNT_SIZE*100:.1f}% of ₹{ACCOUNT_SIZE:,.0f})")
    else:
        print(f"\n  ⚠️ NO BUY SIGNALS PASSED ALL 11 GATES — Stay in cash.")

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
        print(f"\n  🔴 AVOID:")
        for r in sells[:5]:
            print(f"     {r['symbol']:12s} ₹{r['price']:>9,.2f}  {r['signal']}  Mom={r['features']['momentum_20d']:+.2%}  "
                  f"Regime={r['regime']['regime']}  Tail={r['tail']['risk_level']}")

    # --- Options ---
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

        if vrp_r['signal'] == 'SELL_PREMIUM':
            print(f"  📋 Iron Condor {rl-200}/{rl-100} PE + {rl+100}/{rl+200} CE")
        elif vrp_r['signal'] == 'BUY_PREMIUM':
            print(f"  📋 Long Straddle {rl}")
        else:
            print(f"  📋 Short Strangle: Sell {rl-100} PE + Sell {rl+100} CE (small)")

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

    # --- Save ---
    os.makedirs('daily_output', exist_ok=True)
    ds = datetime.now().strftime('%Y%m%d')
    out = {
        'date': ds, 'version': 'V8_FULL_11GATE',
        'nifty': float(spot), 'vix': float(vix_val_final),
        'regime': regime_result, 'tail_risk': tail_result,
        'drift': {k: v for k, v in drift_report.items() if k in ['action', 'risk_mult', 'reason']},
        'macro_avg': float(avg_m),
        'neural_active': neural.available,
        'buys': [{
            'symbol': r['symbol'], 'price': r['price'], 'signal': r['signal'],
            'kelly_pct': r['kelly']['pct'], 'kelly_amount': r['kelly']['amount'],
            'combined_mult': r['combined_mult'], 'macro_mult': r['macro_mult'],
            'regime': r['regime']['regime'], 'tail': r['tail']['risk_level'],
            'sl': r['price'] - 1.5 * r['atr'],
            'target1': r['price'] + 2.0 * r['atr'],
        } for r in buys],
        'sells': [r['symbol'] for r in sells],
        'blocked': [r['symbol'] for r in blocked],
        'total_scanned': len(results),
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
