#!/usr/bin/env python3
"""
weekly_retrain_v2.py — FULL MIME V8 Weekly Retrain

Trains 3 A2C ensemble models on 154 NSE stocks, validates through full pipeline.

Universe:
  Training:  154 stocks (NIFTY50 + NEXT50 + MIDCAP) — learn general patterns
  Signals:   34 stocks (NIFTY50) — daily_signals_v2 targets
  Extended:  90 stocks (+ NEXT50) — daily_signals_v2 --extended

Phases:
  1: Download data (154 stocks + 8 cross-assets)
  2: Train 3 models (momentum, mean_rev, risk_adj)
  3: Basic metrics (WR, PF, regime breakdown)
  4: Full pipeline validation (Regime, GARCH, TailRisk, Drift, Health)
  5: Deploy/Rollback decision
  5b: Fundamental analysis scan
  6: Permutation test (--full only)
  7: Walk-forward out-of-sample test (--walkforward only)

Usage:
    python weekly_retrain_v2.py                           # Quick retrain, last 5Y (default)
    python weekly_retrain_v2.py --full                    # Full + permutation test
    python weekly_retrain_v2.py --validate                # Validate existing models only
    python weekly_retrain_v2.py --nifty50                 # NIFTY50 only (faster)

  Date Range Controls:
    python weekly_retrain_v2.py --from-date 2020-01-01 --to-date 2024-12-31
    python weekly_retrain_v2.py --train-years 4           # Last 4 years from today
    python weekly_retrain_v2.py --train-years 4 --to-date 2024-12-31  # 4Y ending Dec 2024

  Walk-Forward Backtest:
    python weekly_retrain_v2.py --from-date 2020-01-01 --to-date 2024-12-31 --walkforward
        → Trains on 2020-2024, tests on 2025-today (out-of-sample)

    python weekly_retrain_v2.py --from-date 2020-01-01 --to-date 2023-12-31 --walkforward --test-end 2024-12-31
        → Trains on 2020-2023, tests on 2024 only

    python weekly_retrain_v2.py --train-years 3 --to-date 2023-06-30 --walkforward --test-end 2024-06-30
        → Rolling 3Y train window, 1Y test
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import yfinance as yf
from datetime import datetime, timedelta
from collections import deque
import json
import os
import sys
import shutil
import warnings
warnings.filterwarnings('ignore')

# Optional HMM
try:
    from hmmlearn.hmm import GaussianHMM
    HAS_HMM = True
except ImportError:
    HAS_HMM = False

# ============================================================
# CONFIG
# ============================================================

CONFIG = {
    'lr': 0.0005,
    'hidden_dim': 128,
    'entropy_coeff': 0.05,
    'entropy_min': 0.01,
    'entropy_anneal_steps': 5000,
    'batch_size': 32,
    'gamma': 0.95,
    'dropout': 0.1,
    'grad_clip': 0.5,
    'n_epochs': 12,
    'forward_window': 3,
    'collapse_threshold': 0.15,
    'transaction_cost': 0.001,
}

# ── FULL NSE TRAINING UNIVERSE (154 stocks) ──
# Train on broad market to learn general patterns
# Signal generation still targets liquid NIFTY50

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

# Training universe: all 154 stocks
SYMBOLS = list(set(NIFTY50 + NIFTY_NEXT50 + MIDCAP))

CROSS_SYMBOLS = ['^NSEI', '^INDIAVIX', '^GSPC', '^IXIC', '^GDAXI', '^N225', 'GC=F', 'USDINR=X']

# Load saved hyperparams if available
if os.path.exists('data_cache/best_config.json'):
    with open('data_cache/best_config.json') as f:
        saved = json.load(f)
        for k in ['lr', 'hidden_dim', 'batch_size', 'gamma', 'dropout']:
            if k in saved:
                CONFIG[k] = saved[k]
    print("📂 Loaded hyperparameters from data_cache/best_config.json")


def flatten_cols(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


# ============================================================
# NETWORK (same as train_v3 + daily_signals_v2)
# ============================================================

class ActorCritic(nn.Module):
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
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        shared = self.shared(x)
        logits = self.actor(shared) / torch.clamp(self.temperature, 0.5, 3.0)
        return logits, self.critic(shared)

    def get_action(self, state, deterministic=False):
        logits, value = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        action = torch.argmax(probs, -1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


# ============================================================
# FEATURES (10 base × 5 days = 50-dim)
# ============================================================

def compute_hurst(prices, lag_max=20):
    try:
        log_p = np.log(prices)
        lags = range(2, min(lag_max, len(log_p) // 2))
        tau = [np.std(log_p[lag:] - log_p[:-lag]) for lag in lags]
        if len(tau) < 3: return 0.5
        slope, _ = np.polyfit(np.log(list(lags)), np.log(tau), 1)
        return np.clip(slope, 0.0, 1.0)
    except:
        return 0.5

def compute_features_at(close, volume, high, low, nifty, vix, idx):
    if idx < 65: return None
    f = np.zeros(10)
    f[0] = close[idx] / close[idx-20] - 1
    sma = np.mean(close[idx-50:idx]); std = np.std(close[idx-50:idx])
    f[1] = (close[idx] - sma) / (std + 1e-8)
    rets = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
    f[2] = np.std(rets[-20:]) / (np.std(rets) + 1e-8)
    f[3] = volume[idx] / (np.mean(volume[idx-20:idx]) + 1e-8)
    f[4] = compute_hurst(close[max(0, idx-100):idx+1])
    if nifty is not None and idx < len(nifty) and idx >= 20:
        f[5] = (close[idx]/close[idx-20]-1) - (nifty[min(idx,len(nifty)-1)]/nifty[min(idx-20,len(nifty)-21)]-1)
    if vix is not None:
        vi = min(idx, len(vix)-1)
        if vi >= 60:
            f[6] = (vix[vi] - np.mean(vix[vi-60:vi])) / (np.std(vix[vi-60:vi]) + 1e-8)
    f[7] = (idx % 5) / 4.0
    f[8] = (close[idx] - np.max(high[max(0,idx-252):idx+1])) / (np.max(high[max(0,idx-252):idx+1]) + 1e-8)
    if nifty is not None:
        ni = min(idx, len(nifty)-1)
        if ni >= 60:
            sr = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
            nr = np.diff(nifty[ni-60:ni+1]) / nifty[ni-60:ni]
            ml = min(len(sr), len(nr))
            if ml > 20:
                cov = np.cov(sr[:ml], nr[:ml])
                f[9] = cov[0,1] / (cov[1,1] + 1e-8) - 1.0
    return f

def build_temporal(close, volume, high, low, nifty, vix, idx):
    feats = []
    for lag in range(5):
        f = compute_features_at(close, volume, high, low, nifty, vix, idx - lag)
        if f is None: return None
        feats.append(f)
    return np.concatenate(feats)


# ============================================================
# DATA LOADING
# ============================================================

def load_all_data(symbols=None, date_from=None, date_to=None):
    if symbols is None:
        symbols = SYMBOLS
    end = date_to or datetime.now()
    start = date_from or (end - timedelta(days=5*365))

    date_range = f"{start.strftime('%Y-%m-%d')} → {end.strftime('%Y-%m-%d')}"
    print(f"\n📡 Downloading data for {len(symbols)} stocks + {len(CROSS_SYMBOLS)} cross-assets...")
    print(f"   Date range: {date_range}")

    stocks = {}
    for sym in symbols:
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 500:
                stocks[sym] = {
                    'close': df['Close'].values.astype(float),
                    'high': df['High'].values.astype(float),
                    'low': df['Low'].values.astype(float),
                    'volume': df['Volume'].values.astype(float),
                    'df': df,  # Keep full DataFrame for regime/GARCH
                }
                print(f"  ✅ {sym}: {len(df)} days")
        except Exception as e:
            print(f"  ❌ {sym}: {e}")

    cross = {}
    cross_dfs = {}
    for sym in CROSS_SYMBOLS:
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 200:
                cross[sym] = df['Close'].values.astype(float)
                cross_dfs[sym] = df
                print(f"  ✅ {sym}: {len(df)} days")
        except:
            pass

    print(f"\n  📊 Loaded {len(stocks)} stocks, {len(cross)} cross-assets")
    return stocks, cross, cross_dfs


def build_dataset(stocks, cross):
    nifty = cross.get('^NSEI')
    vix = cross.get('^INDIAVIX')
    window = CONFIG['forward_window']

    all_feat, all_ret, all_meta = [], [], []

    for sym, d in stocks.items():
        c, v, h, l = d['close'], d['volume'], d['high'], d['low']
        for idx in range(70, len(c) - window):
            feat = build_temporal(c, v, h, l, nifty, vix, idx)
            if feat is None: continue
            fwd = c[idx + window] / c[idx] - 1
            sma = np.mean(c[idx-50:idx]); std = np.std(c[idx-50:idx])
            z = (c[idx] - sma) / (std + 1e-8)
            rv = np.std(np.diff(c[idx-20:idx+1]) / c[idx-20:idx]) * np.sqrt(252)
            all_feat.append(feat)
            all_ret.append((fwd, z, rv))
            all_meta.append((sym, idx))

    features = np.array(all_feat)
    print(f"  📊 {len(features)} samples, shape {features.shape}")
    return features, all_ret, all_meta


# ============================================================
# NORMALIZER
# ============================================================

class Normalizer:
    def __init__(self):
        self.mean = None; self.var = None; self.n = 0

    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.var = X.var(axis=0) + 1e-8
        self.n = len(X)

    def transform(self, X):
        return np.clip((X - self.mean) / np.sqrt(self.var), -5, 5)

    def fit_transform(self, X):
        self.fit(X); return self.transform(X)

    def save(self, path):
        np.savez(path, mean=self.mean, var=self.var, n=self.n)

    def load(self, path):
        d = np.load(path)
        self.mean = d['mean']; self.var = d['var']; self.n = int(d['n'])


# ============================================================
# REWARDS
# ============================================================

def reward_momentum(a, fwd, cost=0.001):
    if a == 0: return fwd - cost
    elif a == 1: return -fwd - cost
    return 0.0

def reward_mean_rev(a, fwd, z, cost=0.001):
    mult = 2.0 if (a == 0 and z < -1.5) or (a == 1 and z > 1.5) else 1.0
    if a == 0: return (fwd - cost) * mult
    elif a == 1: return (-fwd - cost) * mult
    return 0.0

def reward_risk_adj(a, fwd, rv, cost=0.001):
    if a == 0: raw = fwd - cost
    elif a == 1: raw = -fwd - cost
    else: return 0.0
    return raw / (rv + 1e-8) * 0.01


# ============================================================
# TRAIN ONE MODEL
# ============================================================

def train_model(features, returns, name, config, device='cpu'):
    model = ActorCritic(features.shape[1], config['hidden_dim'], config['dropout']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config['lr'], eps=1e-5)

    n = len(features)
    ent_start = config['entropy_coeff']
    ent_end = config['entropy_min']
    ent_steps = config['entropy_anneal_steps']
    step = 0; resets = 0

    for epoch in range(config['n_epochs']):
        idx = np.random.permutation(n)
        ep_loss = 0; ep_ent = 0; batches = 0; actions = np.zeros(3)

        for s in range(0, n - config['batch_size'], config['batch_size']):
            bi = idx[s:s + config['batch_size']]
            states = torch.FloatTensor(features[bi]).to(device)
            acts, lps, ents, vals = model.get_action(states)

            rewards = []
            for i, b in enumerate(bi):
                fwd, z, rv = returns[b]
                a = acts[i].item()
                if name == 'momentum': r = reward_momentum(a, fwd)
                elif name == 'mean_rev': r = reward_mean_rev(a, fwd, z)
                else: r = reward_risk_adj(a, fwd, rv)
                rewards.append(r)

            rew = torch.FloatTensor(rewards).to(device)
            if rew.std() > 1e-8: rew = (rew - rew.mean()) / (rew.std() + 1e-8)

            adv = rew - vals.squeeze()
            p_loss = -(lps * adv.detach()).mean()
            v_loss = F.mse_loss(vals.squeeze(), rew)
            progress = min(1.0, step / ent_steps)
            ent_c = ent_start - (ent_start - ent_end) * progress
            loss = p_loss + 0.5 * v_loss + ent_c * (-ents.mean())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
            optimizer.step()

            ep_loss += loss.item(); ep_ent += ents.mean().item()
            batches += 1; step += 1
            for a in acts.cpu().numpy(): actions[a] += 1

            if ents.mean().item() < config['collapse_threshold'] and resets < 3:
                resets += 1
                print(f"      ⚠️ Collapse reset #{resets}")
                model.actor[-1].apply(
                    lambda m: nn.init.orthogonal_(m.weight, gain=0.5)
                    if isinstance(m, nn.Linear) else None)
                model.temperature.data.fill_(2.0)

        pct = actions / actions.sum() * 100
        print(f"    [{name:10s}] Ep {epoch+1:2d}/{config['n_epochs']} | "
              f"Loss: {ep_loss/max(batches,1):.4f} | Ent: {ep_ent/max(batches,1):.3f} | "
              f"B={pct[0]:.0f}% S={pct[1]:.0f}% H={pct[2]:.0f}%")

    return model


# ============================================================
# BASIC EVALUATION (Phase 3)
# ============================================================

def evaluate_basic(models, features, returns, config, device='cpu'):
    states = torch.FloatTensor(features).to(device)
    all_acts = {}

    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            logits, _ = model(states)
            all_acts[name] = torch.argmax(F.softmax(logits, -1), -1).cpu().numpy()

    trades = 0; wins = 0; total_pnl = 0; pnls = []
    regime_stats = {'BULL': [], 'SIDEWAYS': [], 'BEAR': []}
    unanimous = {'trades': 0, 'wins': 0}
    majority = {'trades': 0, 'wins': 0}
    action_dist = np.zeros(3)

    for i in range(len(features)):
        votes = np.zeros(3)
        for a in all_acts.values(): votes[a[i]] += 1

        if votes[0] >= 2: action = 0
        elif votes[1] >= 2: action = 1
        else: continue

        fwd = returns[i][0]
        pnl = (fwd if action == 0 else -fwd) - config['transaction_cost']
        trades += 1; total_pnl += pnl; pnls.append(pnl)
        if pnl > 0: wins += 1
        action_dist[action] += 1

        if votes.max() == 3:
            unanimous['trades'] += 1
            if pnl > 0: unanimous['wins'] += 1
        else:
            majority['trades'] += 1
            if pnl > 0: majority['wins'] += 1

        regime = 'BULL' if fwd > 0.01 else ('BEAR' if fwd < -0.01 else 'SIDEWAYS')
        regime_stats[regime].append(pnl)

    wr = wins / max(trades, 1) * 100
    pf_w = sum(p for p in pnls if p > 0)
    pf_l = abs(sum(p for p in pnls if p < 0))
    pf = pf_w / max(pf_l, 1e-8)

    return {
        'trades': trades, 'wr': wr, 'pf': pf, 'pnl': total_pnl,
        'pnls': pnls, 'regime': regime_stats,
        'unanimous': unanimous, 'majority': majority,
        'action_dist': action_dist, 'all_acts': all_acts,
    }


# ============================================================
# POST-TRAINING VALIDATION MODULES (Phase 4)
# ============================================================

# --- 4a: HMM Regime Detector ---

class RegimeValidator:
    """Validate model performance per HMM-detected regime"""

    def __init__(self):
        self.hmm = None
        self.state_map = {}

    def fit_nifty(self, nifty_prices):
        if not HAS_HMM or len(nifty_prices) < 100:
            return False
        try:
            returns = np.diff(np.log(nifty_prices))
            vol = pd.Series(returns).rolling(15).std().dropna().values
            skew = pd.Series(returns).rolling(15).skew().dropna().values
            mn = min(len(vol), len(skew))
            X = np.column_stack([returns[-mn:], vol[-mn:], skew[-mn:]])
            X = X[np.all(np.isfinite(X), axis=1)]
            if len(X) < 60: return False

            self.hmm = GaussianHMM(n_components=4, covariance_type='full',
                                    n_iter=500, random_state=42)
            self.hmm.fit(X)

            # Map states by volatility
            states = self.hmm.predict(X)
            vols = {i: self.hmm.means_[i][1] for i in range(4)}
            sorted_s = sorted(vols.keys(), key=lambda s: vols[s])
            self.state_map = {
                sorted_s[0]: "LOW_VOL", sorted_s[1]: "MED_VOL",
                sorted_s[2]: "HIGH_VOL", sorted_s[3]: "CRISIS",
            }
            self.X = X
            return True
        except:
            return False

    def get_regime_at(self, idx):
        """Get regime for a given index in the fitted data"""
        if self.hmm is None or idx < 0 or idx >= len(self.X):
            return "UNKNOWN"
        state = self.hmm.predict(self.X[idx:idx+1])[0]
        return self.state_map.get(state, "UNKNOWN")

    def validate_per_regime(self, pnls, nifty_len, meta):
        """Break down PnL by HMM regime"""
        if self.hmm is None:
            return None

        regime_pnl = {}
        for i, pnl in enumerate(pnls):
            # Approximate regime based on nifty index
            approx_idx = min(i, len(self.X) - 1)
            regime = self.get_regime_at(approx_idx)
            if regime not in regime_pnl:
                regime_pnl[regime] = []
            regime_pnl[regime].append(pnl)

        results = {}
        for regime, ps in regime_pnl.items():
            if not ps: continue
            wr = sum(1 for p in ps if p > 0) / len(ps) * 100
            pf_w = sum(p for p in ps if p > 0)
            pf_l = abs(sum(p for p in ps if p < 0))
            results[regime] = {
                'trades': len(ps), 'wr': round(wr, 1),
                'pf': round(pf_w / max(pf_l, 1e-8), 2),
                'pnl': round(sum(ps) * 100, 2),
            }
        return results


# --- 4b: GARCH Volatility ---

class GARCHValidator:
    def fit_and_assess(self, prices):
        if len(prices) < 100:
            return None
        returns = np.diff(np.log(prices))
        omega, alpha, beta = 0.00001, 0.08, 0.90
        sigma2 = np.var(returns)
        errors = []
        for i in range(60, len(returns)):
            sigma2 = omega + alpha * returns[i-1]**2 + beta * sigma2
            forecast_vol = np.sqrt(sigma2) * np.sqrt(252) * 100
            realized = np.std(returns[max(0,i-20):i]) * np.sqrt(252) * 100
            errors.append(abs(forecast_vol - realized))
        return {
            'mean_error': round(np.mean(errors), 2),
            'max_error': round(np.max(errors), 2),
            'current_forecast': round(np.sqrt(sigma2) * np.sqrt(252) * 100, 2),
            'current_realized': round(np.std(returns[-20:]) * np.sqrt(252) * 100, 2),
        }


# --- 4c: Tail Risk on Trade PnLs ---

class TailRiskValidator:
    def assess(self, pnls, confidence=0.95):
        if len(pnls) < 30:
            return {'risk_level': 'INSUFFICIENT_DATA'}
        arr = np.array(pnls)
        alpha = 1 - confidence
        var_thresh = np.percentile(arr, alpha * 100)
        tail = arr[arr <= var_thresh]
        cvar = float(-np.mean(tail)) if len(tail) > 0 else float(-var_thresh)
        var = float(-var_thresh)

        # Drawdown
        cumsum = np.cumsum(arr)
        peak = np.maximum.accumulate(cumsum)
        dd = cumsum - peak
        max_dd = float(np.min(dd)) * 100

        # Consecutive losses
        max_consec = 0; curr = 0
        for p in arr:
            if p < 0: curr += 1; max_consec = max(max_consec, curr)
            else: curr = 0

        level = "CRITICAL" if cvar > 0.03 else ("HIGH" if cvar > 0.02 else ("MODERATE" if cvar > 0.01 else "NORMAL"))

        return {
            'var_95': round(var * 100, 2),
            'cvar_95': round(cvar * 100, 2),
            'max_drawdown': round(max_dd, 2),
            'max_consec_losses': max_consec,
            'worst_trade': round(float(np.min(arr)) * 100, 2),
            'best_trade': round(float(np.max(arr)) * 100, 2),
            'risk_level': level,
        }


# --- 4d: ADWIN Drift Detection ---

class ADWIN:
    def __init__(self, delta=0.002, min_window=30, max_window=2000):
        self.delta = delta
        self.min_window = min_window
        self._window = deque(maxlen=max_window)
        self.drift_count = 0

    @property
    def mean(self):
        return float(np.mean(self._window)) if self._window else 0

    def update(self, value):
        if not np.isfinite(value): return False
        self._window.append(value)
        if len(self._window) < self.min_window: return False
        n = len(self._window); mid = n // 2
        w = list(self._window)
        mu1 = np.mean(w[:mid]); mu2 = np.mean(w[mid:])
        m = 1.0 / (1.0/mid + 1.0/(n-mid))
        eps = np.sqrt(np.log(4.0/self.delta) / (2.0 * m))
        if abs(mu1 - mu2) >= eps:
            self.drift_count += 1
            recent = list(self._window)[mid:]
            self._window.clear()
            self._window.extend(recent)
            return True
        return False


class DriftValidator:
    """Compare new vs old model behavior for drift"""

    def check_model_drift(self, new_models, old_path, features, device='cpu'):
        """How different are new model predictions from old?"""
        if not os.path.exists(old_path):
            return {'status': 'NO_OLD_MODEL', 'agreement': 'N/A'}

        results = {}
        states = torch.FloatTensor(features).to(device)

        for name in ['momentum', 'mean_rev', 'risk_adj']:
            old_model = ActorCritic(features.shape[1], CONFIG['hidden_dim'], CONFIG['dropout'])
            try:
                old_model.load_state_dict(
                    torch.load(f'{old_path}/{name}.pt', map_location=device, weights_only=True))
            except:
                results[name] = {'agreement': 'N/A', 'reason': 'old model load failed'}
                continue

            new_model = new_models[name]
            new_model.eval(); old_model.eval()

            with torch.no_grad():
                new_logits, _ = new_model(states)
                old_logits, _ = old_model(states)
                new_acts = torch.argmax(F.softmax(new_logits, -1), -1).numpy()
                old_acts = torch.argmax(F.softmax(old_logits, -1), -1).numpy()

            agreement = np.mean(new_acts == old_acts) * 100
            # Per-action shift
            new_dist = np.bincount(new_acts, minlength=3) / len(new_acts) * 100
            old_dist = np.bincount(old_acts, minlength=3) / len(old_acts) * 100

            results[name] = {
                'agreement': round(agreement, 1),
                'new_dist': f"B={new_dist[0]:.0f}% S={new_dist[1]:.0f}% H={new_dist[2]:.0f}%",
                'old_dist': f"B={old_dist[0]:.0f}% S={old_dist[1]:.0f}% H={old_dist[2]:.0f}%",
            }

        return results

    def check_pnl_drift(self, pnls):
        """ADWIN on rolling PnL to detect regime changes"""
        adwin = ADWIN(delta=0.005, min_window=50)
        drifts = 0
        for p in pnls:
            if adwin.update(p):
                drifts += 1
        return {
            'drift_events': drifts,
            'final_mean': round(adwin.mean * 100, 3),
            'status': 'DRIFTED' if drifts > 2 else ('MILD_DRIFT' if drifts > 0 else 'STABLE'),
        }


# --- 4e: Model Health Diagnostics ---

def model_health_check(models, features, device='cpu'):
    """Check weight norms, entropy distribution, action confidence"""
    results = {}
    states = torch.FloatTensor(features[:1000]).to(device)  # Sample

    for name, model in models.items():
        model.eval()

        # Weight norms
        total_params = 0; total_norm = 0
        for p in model.parameters():
            total_params += p.numel()
            total_norm += p.data.norm(2).item() ** 2
        total_norm = np.sqrt(total_norm)

        # Temperature
        temp = model.temperature.item()

        # Entropy and confidence on sample
        with torch.no_grad():
            logits, values = model(states)
            probs = F.softmax(logits, dim=-1)
            entropy = Categorical(probs).entropy()
            max_probs = probs.max(dim=-1).values
            actions = probs.argmax(dim=-1)

        action_counts = torch.bincount(actions, minlength=3).float() / len(actions) * 100

        results[name] = {
            'params': total_params,
            'weight_norm': round(total_norm, 2),
            'temperature': round(temp, 3),
            'mean_entropy': round(entropy.mean().item(), 3),
            'min_entropy': round(entropy.min().item(), 3),
            'mean_confidence': round(max_probs.mean().item(), 3),
            'max_confidence': round(max_probs.max().item(), 3),
            'action_dist': f"B={action_counts[0]:.0f}% S={action_counts[1]:.0f}% H={action_counts[2]:.0f}%",
            # Collapse = entropy near zero AND one action dominates (>95%)
            # Low entropy alone is fine if action distribution is reasonable
            'collapsed': (entropy.mean().item() < 0.05) or (action_counts.max().item() > 95),
        }

    return results


# ============================================================
# MAIN
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='MIME V8 Weekly Retrain')
    parser.add_argument('--full', action='store_true', help='Full retrain + permutation test')
    parser.add_argument('--validate', action='store_true', help='Validate existing models only')
    parser.add_argument('--nifty50', action='store_true', help='Train on NIFTY50 only (faster)')

    # Date range controls
    parser.add_argument('--from-date', type=str, default=None,
                        help='Training start date YYYY-MM-DD (default: 5 years ago)')
    parser.add_argument('--to-date', type=str, default=None,
                        help='Training end date YYYY-MM-DD (default: today)')
    parser.add_argument('--train-years', type=int, default=None,
                        help='Training window in years (alternative to --from-date)')

    # Walk-forward backtest
    parser.add_argument('--walkforward', action='store_true',
                        help='Walk-forward: train on date range, then test on remaining period')
    parser.add_argument('--test-end', type=str, default=None,
                        help='Walk-forward test end date YYYY-MM-DD (default: today)')

    args = parser.parse_args()

    full = args.full
    validate_only = args.validate
    nifty50_only = args.nifty50
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # --- Parse dates ---
    date_from = None
    date_to = None
    if args.from_date:
        date_from = datetime.strptime(args.from_date, '%Y-%m-%d')
    if args.to_date:
        date_to = datetime.strptime(args.to_date, '%Y-%m-%d')
    if args.train_years and not date_from:
        ref = date_to or datetime.now()
        date_from = ref - timedelta(days=args.train_years * 365)

    # --- Walk-forward setup ---
    wf_test_end = None
    if args.walkforward:
        if not date_to:
            print("❌ Walk-forward requires --to-date (end of training / start of test)")
            return
        wf_test_end = datetime.strptime(args.test_end, '%Y-%m-%d') if args.test_end else datetime.now()

    # Select training universe
    if nifty50_only:
        train_symbols = NIFTY50
        universe_name = "NIFTY50 (34 stocks)"
    else:
        train_symbols = SYMBOLS
        universe_name = f"Full NSE ({len(SYMBOLS)} stocks)"

    # Date range display
    fr_str = date_from.strftime('%Y-%m-%d') if date_from else '5Y ago'
    to_str = date_to.strftime('%Y-%m-%d') if date_to else 'today'
    date_range_str = f"  |  Data: {fr_str} → {to_str}"

    print("=" * 78)
    print(f"  MIME V8 FULL WEEKLY RETRAIN {'(FULL)' if full else '(QUICK)'}")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Device: {device}")
    print(f"  Training Universe: {universe_name}{date_range_str}")
    print(f"  Cross-assets: {len(CROSS_SYMBOLS)}")
    if args.walkforward:
        print(f"  🔄 WALK-FORWARD: Train → {to_str}  |  Test → {wf_test_end.strftime('%Y-%m-%d')}")
    print("=" * 78)

    # ========================================
    # PHASE 1: Data
    # ========================================
    stocks, cross, cross_dfs = load_all_data(train_symbols, date_from, date_to)
    features, returns, meta = build_dataset(stocks, cross)

    norm = Normalizer()
    feat_norm = norm.fit_transform(features)
    print(f"  ✅ Normalized — mean: {feat_norm.mean():.4f}, std: {feat_norm.std():.4f}")

    # --- Validate only ---
    if validate_only:
        print(f"\n{'='*78}")
        print("  VALIDATE EXISTING MODELS")
        print(f"{'='*78}")
        models = {}
        for name in ['momentum', 'mean_rev', 'risk_adj']:
            m = ActorCritic(feat_norm.shape[1], CONFIG['hidden_dim'], CONFIG['dropout'])
            m.load_state_dict(torch.load(f'models_ensemble/{name}.pt',
                                          map_location=device, weights_only=True))
            models[name] = m
        old_norm = Normalizer(); old_norm.load('models_ensemble/normalizer.npz')
        feat_old = old_norm.transform(features)
        result = evaluate_basic(models, feat_old, returns, CONFIG, device)
        print(f"\n  Trades: {result['trades']} | WR: {result['wr']:.1f}% | PF: {result['pf']:.2f}")

        # Run phase 4 validations
        _run_post_validations(models, result, feat_old, features, returns, meta,
                              cross, cross_dfs, stocks, device)
        return

    # ========================================
    # PHASE 2: Train
    # ========================================
    split = int(len(feat_norm) * 0.8)
    embargo = max(600, len(train_symbols) * 20)  # Scale embargo with universe size
    train_f = feat_norm[:split]
    train_r = returns[:split]
    test_f = feat_norm[split + embargo:]
    test_r = returns[split + embargo:]
    test_meta = meta[split + embargo:]

    print(f"\n  Train: {len(train_f)} | Embargo: {embargo} | Test: {len(test_f)}")

    # Backup old models
    if os.path.exists('models_ensemble'):
        backup = f'models_ensemble_backup_{datetime.now().strftime("%Y%m%d")}'
        if not os.path.exists(backup):
            shutil.copytree('models_ensemble', backup)
            print(f"  📦 Backed up to {backup}/")

    models = {}
    for name in ['momentum', 'mean_rev', 'risk_adj']:
        print(f"\n  🏋 Training [{name}]...")
        models[name] = train_model(train_f, train_r, name, CONFIG, device)

    # ========================================
    # PHASE 3: Basic Metrics
    # ========================================
    print(f"\n{'='*78}")
    print("  PHASE 3: TEST SET RESULTS")
    print(f"{'='*78}")
    result = evaluate_basic(models, test_f, test_r, CONFIG, device)

    print(f"\n  Trades:        {result['trades']}")
    print(f"  Win Rate:      {result['wr']:.1f}%")
    print(f"  Profit Factor: {result['pf']:.2f}")
    print(f"  Total PnL:     {result['pnl']*100:+.2f}%")
    print(f"\n  Unanimous: {result['unanimous']['trades']} trades, "
          f"{result['unanimous']['wins']/max(result['unanimous']['trades'],1)*100:.1f}% WR")
    print(f"  Majority:  {result['majority']['trades']} trades, "
          f"{result['majority']['wins']/max(result['majority']['trades'],1)*100:.1f}% WR")

    for regime in ['BULL', 'SIDEWAYS', 'BEAR']:
        rr = result['regime'][regime]
        if rr:
            rwr = sum(1 for p in rr if p > 0) / len(rr) * 100
            pf_w = sum(p for p in rr if p > 0)
            pf_l = abs(sum(p for p in rr if p < 0))
            print(f"  {regime:10s}  {len(rr):5d} trades  {rwr:5.1f}% WR  PF={pf_w/max(pf_l,1e-8):.2f}  {sum(rr)*100:+.2f}%")

    ad = result['action_dist']
    total_a = ad.sum()
    if total_a > 0:
        print(f"\n  Actions: BUY={ad[0]/total_a*100:.0f}%  SELL={ad[1]/total_a*100:.0f}%  HOLD(skipped)={ad[2]/total_a*100:.0f}%")

    # ========================================
    # PHASE 4: Full Pipeline Validation
    # ========================================
    _run_post_validations(models, result, test_f, features, returns, meta,
                          cross, cross_dfs, stocks, device)

    # ========================================
    # PHASE 5: Deploy / Rollback
    # ========================================
    print(f"\n{'='*78}")
    print("  PHASE 5: DEPLOY DECISION")
    print(f"{'='*78}")

    deploy = result['wr'] > 48 and result['pf'] > 1.0 and result['trades'] > 50
    print(f"\n  WR={result['wr']:.1f}% {'✅' if result['wr']>48 else '❌'} (>48%)")
    print(f"  PF={result['pf']:.2f} {'✅' if result['pf']>1.0 else '❌'} (>1.0)")
    print(f"  Trades={result['trades']} {'✅' if result['trades']>50 else '❌'} (>50)")
    print(f"\n  {'✅ DEPLOYING new models' if deploy else '❌ KEEPING old models'}")

    if deploy:
        os.makedirs('models_ensemble', exist_ok=True)
        for name, model in models.items():
            torch.save(model.state_dict(), f'models_ensemble/{name}.pt')
        norm.save('models_ensemble/normalizer.npz')

        os.makedirs('data_cache', exist_ok=True)
        log = {
            'date': datetime.now().isoformat(),
            'trades': result['trades'], 'wr': result['wr'],
            'pf': result['pf'], 'pnl': result['pnl'] * 100,
            'deployed': True,
        }
        hist_file = 'data_cache/training_history.json'
        history = []
        if os.path.exists(hist_file):
            with open(hist_file) as f: history = json.load(f)
        history.append(log)
        with open(hist_file, 'w') as f: json.dump(history, f, indent=2, default=str)

        # Full stats for daily_signals_v2
        regime_wr = {}
        for regime, ps in result['regime'].items():
            if ps:
                regime_wr[regime] = round(sum(1 for p in ps if p > 0) / len(ps), 3)

        v2_stats = {
            'avg_wr': result['wr'],
            'avg_pf': result['pf'],
            'total_trades': result['trades'],
            'unanimous_wr': round(result['unanimous']['wins'] / max(result['unanimous']['trades'], 1) * 100, 1),
            'regime_wr': regime_wr,
            'train_universe': len(train_symbols),
            'date': datetime.now().isoformat(),
        }
        with open('data_cache/train_v3_results.json', 'w') as f:
            json.dump(v2_stats, f, indent=2)

        print(f"  ✅ Models saved to models_ensemble/")
        print(f"  📁 Log → {hist_file}")
        print(f"  📁 Kelly stats → data_cache/train_v3_results.json")
    else:
        print(f"  ⚠️ Keeping previous models")

    # ========================================
    # PHASE 5b: Fundamental Scan (all 154 stocks)
    # ========================================
    print(f"\n{'='*78}")
    print("  PHASE 5b: FUNDAMENTAL ANALYSIS SCAN")
    print(f"{'='*78}")
    try:
        from fundamental_engine import FundamentalEngine as FE
        fe = FE(verbose=True)
        fe.run_weekly_scan()
        print(f"  ✅ Fundamentals cached → data_cache/fundamentals.json")
    except ImportError:
        print(f"  ⚠️ fundamental_engine.py not found — skipping")
        print(f"     Place it in C:\\ClaudeTrading\\ to enable")
    except Exception as e:
        print(f"  ❌ Fundamental scan failed: {e}")
        print(f"     Daily signals will run without fundamental filter")
    if full:
        print(f"\n{'='*78}")
        print("  PHASE 6: PERMUTATION TEST (1000 shuffles)")
        print(f"{'='*78}")
        actual = result['pnl'] * 100
        better = 0
        for p in range(1000):
            shuf_idx = np.random.permutation(len(test_r))[:len(test_r)]
            shuf_r = [returns[i] for i in shuf_idx]
            rpnl = 0
            for i in range(min(len(shuf_r), result['trades'])):
                a = np.random.choice(2)  # random BUY/SELL
                fwd = shuf_r[i][0]
                rpnl += (fwd if a == 0 else -fwd) - CONFIG['transaction_cost']
            if rpnl * 100 >= actual: better += 1
            if (p+1) % 200 == 0: print(f"  {p+1}/1000...")

        p_val = better / 1000
        print(f"\n  Model PnL: {actual:+.2f}%")
        print(f"  Random mean: ~0%")
        print(f"  p-value: {p_val:.4f}")
        print(f"  {'✅ SIGNIFICANT (p < 0.05)' if p_val < 0.05 else '❌ NOT significant'}")

    # ========================================
    # PHASE 7: Walk-Forward Out-of-Sample Test
    # ========================================
    if args.walkforward and wf_test_end and date_to:
        print(f"\n{'='*78}")
        print(f"  PHASE 7: WALK-FORWARD OUT-OF-SAMPLE TEST")
        print(f"  Test period: {date_to.strftime('%Y-%m-%d')} → {wf_test_end.strftime('%Y-%m-%d')}")
        print(f"{'='*78}")

        # Load test-period data
        test_stocks, test_cross, test_cross_dfs = load_all_data(
            train_symbols, date_from=date_to, date_to=wf_test_end)

        if len(test_stocks) > 10:
            test_features_wf, test_returns_wf, test_meta_wf = build_dataset(test_stocks, test_cross)

            if len(test_features_wf) > 0:
                # Normalize with TRAINING normalizer (no re-fitting!)
                test_f_wf = norm.transform(test_features_wf)

                # Evaluate trained models on unseen data
                wf_result = evaluate_basic(models, test_f_wf, test_returns_wf, CONFIG, device)

                print(f"\n  ── Walk-Forward Results (OUT-OF-SAMPLE) ──")
                print(f"  Test samples:   {len(test_features_wf)}")
                print(f"  Trades:         {wf_result['trades']}")
                print(f"  Win Rate:       {wf_result['wr']:.1f}%")
                print(f"  Profit Factor:  {wf_result['pf']:.2f}")
                print(f"  Total PnL:      {wf_result['pnl']*100:+.2f}%")
                print(f"  Avg Trade:      {wf_result['avg_trade']*100:+.3f}%")
                print(f"  Max Drawdown:   {wf_result.get('max_dd',0)*100:.2f}%")

                # Compare train vs test
                train_wr = result['wr']
                test_wr = wf_result['wr']
                train_pf = result['pf']
                test_pf = wf_result['pf']

                print(f"\n  ── Train vs Test Comparison ──")
                print(f"  {'Metric':20s} {'Train':>10s} {'Test(OOS)':>10s} {'Degradation':>12s}")
                print(f"  {'-'*55}")
                wr_deg = train_wr - test_wr
                pf_deg = train_pf - test_pf
                print(f"  {'Win Rate':20s} {train_wr:>9.1f}% {test_wr:>9.1f}% {wr_deg:>+11.1f}%")
                print(f"  {'Profit Factor':20s} {train_pf:>10.2f} {test_pf:>10.2f} {pf_deg:>+12.2f}")

                # Verdict
                if test_wr > 50 and test_pf > 1.0:
                    print(f"\n  ✅ WALK-FORWARD PASSED — Model generalizes to unseen data")
                elif test_wr > 48 and test_pf > 0.9:
                    print(f"\n  🟡 MARGINAL — Model shows weak edge, needs more data or tuning")
                else:
                    print(f"\n  ❌ WALK-FORWARD FAILED — Model may be overfit to training period")
                    print(f"     Consider: longer training window, fewer features, or regularization")

                # Save walk-forward results
                wf_out = {
                    'train_from': date_from.strftime('%Y-%m-%d') if date_from else None,
                    'train_to': date_to.strftime('%Y-%m-%d'),
                    'test_to': wf_test_end.strftime('%Y-%m-%d'),
                    'train_wr': round(train_wr, 2), 'test_wr': round(test_wr, 2),
                    'train_pf': round(train_pf, 2), 'test_pf': round(test_pf, 2),
                    'test_trades': wf_result['trades'],
                    'test_pnl': round(wf_result['pnl'] * 100, 3),
                }
                os.makedirs('data_cache', exist_ok=True)
                with open('data_cache/walkforward_results.json', 'w') as f:
                    json.dump(wf_out, f, indent=2)
                print(f"\n  💾 Results saved to data_cache/walkforward_results.json")
            else:
                print(f"  ⚠️ No test samples generated from test period")
        else:
            print(f"  ⚠️ Too few stocks loaded for test period ({len(test_stocks)})")

    # Done
    print(f"\n{'='*78}")
    print(f"  Weekly retrain complete!")
    print(f"{'='*78}")


# ============================================================
# POST-TRAINING VALIDATION (Phase 4 helper)
# ============================================================

def _run_post_validations(models, result, test_features, all_features, all_returns,
                          meta, cross, cross_dfs, stocks, device):
    """Run all Phase 4 validations"""

    print(f"\n{'='*78}")
    print("  PHASE 4: FULL PIPELINE VALIDATION")
    print(f"{'='*78}")

    # --- 4a: HMM Regime ---
    print(f"\n  ── 4a: HMM Regime Validation ──")
    rv = RegimeValidator()
    nifty = cross.get('^NSEI')
    if nifty is not None and rv.fit_nifty(nifty):
        regime_results = rv.validate_per_regime(result['pnls'], len(nifty), meta)
        if regime_results:
            print(f"  {'Regime':15s} {'Trades':>7s} {'WR':>7s} {'PF':>7s} {'PnL':>10s}")
            print(f"  {'-'*50}")
            for regime, stats in sorted(regime_results.items()):
                print(f"  {regime:15s} {stats['trades']:>7d} {stats['wr']:>6.1f}% {stats['pf']:>6.2f} {stats['pnl']:>+9.2f}%")
        else:
            print(f"  Could not compute regime-specific stats")
    else:
        print(f"  ⚠️ HMM not available (install hmmlearn) — using basic regime stats")
        for regime in ['BULL', 'SIDEWAYS', 'BEAR']:
            rr = result['regime'][regime]
            if rr:
                wr = sum(1 for p in rr if p > 0) / len(rr) * 100
                print(f"  {regime:15s} {len(rr):>7d} {wr:>6.1f}%")

    # --- 4b: GARCH ---
    print(f"\n  ── 4b: GARCH Volatility Assessment ──")
    gv = GARCHValidator()
    if nifty is not None:
        garch_result = gv.fit_and_assess(nifty)
        if garch_result:
            print(f"  GARCH forecast:    {garch_result['current_forecast']:.1f}%")
            print(f"  Realized (20d):    {garch_result['current_realized']:.1f}%")
            print(f"  Mean error:        {garch_result['mean_error']:.1f}%")
            print(f"  Max error:         {garch_result['max_error']:.1f}%")
    else:
        print(f"  ⚠️ No NIFTY data for GARCH")

    # --- 4c: Tail Risk ---
    print(f"\n  ── 4c: Tail Risk on Trade PnLs ──")
    trv = TailRiskValidator()
    tail = trv.assess(result['pnls'])
    print(f"  VaR (95%):            {tail.get('var_95', 'N/A')}%")
    print(f"  CVaR (95%):           {tail.get('cvar_95', 'N/A')}%")
    print(f"  Max Drawdown:         {tail.get('max_drawdown', 'N/A')}%")
    print(f"  Max Consec Losses:    {tail.get('max_consec_losses', 'N/A')}")
    print(f"  Worst Trade:          {tail.get('worst_trade', 'N/A')}%")
    print(f"  Best Trade:           {tail.get('best_trade', 'N/A')}%")
    print(f"  Risk Level:           {tail.get('risk_level', 'N/A')}")
    if tail.get('risk_level') == 'CRITICAL':
        print(f"  ⚠️ CRITICAL tail risk — consider reducing position sizes in daily_signals_v2")

    # --- 4d: Drift Detection ---
    print(f"\n  ── 4d: Drift Detection ──")
    dv = DriftValidator()

    # Model drift (new vs old)
    drift_models = dv.check_model_drift(models, 'models_ensemble', test_features, device)
    if isinstance(drift_models, dict) and 'status' not in drift_models:
        for name, info in drift_models.items():
            agr = info.get('agreement', 'N/A')
            icon = "🟢" if isinstance(agr, (int, float)) and agr > 80 else "🟡" if isinstance(agr, (int, float)) and agr > 60 else "🔴"
            print(f"  {name:12s} Agreement with old: {agr}%  {icon}")
            if 'new_dist' in info:
                print(f"               New: {info['new_dist']}  Old: {info['old_dist']}")
    else:
        print(f"  No old model to compare (first train)")

    # PnL drift
    pnl_drift = dv.check_pnl_drift(result['pnls'])
    print(f"\n  PnL Drift:   {pnl_drift['status']} ({pnl_drift['drift_events']} events)")
    print(f"  Final mean:  {pnl_drift['final_mean']}%")

    # --- 4e: Model Health ---
    print(f"\n  ── 4e: Model Health Diagnostics ──")
    health = model_health_check(models, test_features, device)
    print(f"  {'Model':12s} {'Params':>8s} {'W.Norm':>8s} {'Temp':>6s} {'Entropy':>8s} {'Conf':>6s} {'Actions':>20s} {'Status':>8s}")
    print(f"  {'-'*85}")
    for name, h in health.items():
        status = "❌ COLLAPSED" if h['collapsed'] else "✅ OK"
        print(f"  {name:12s} {h['params']:>8d} {h['weight_norm']:>8.2f} {h['temperature']:>6.3f} "
              f"{h['mean_entropy']:>8.3f} {h['mean_confidence']:>6.3f} {h['action_dist']:>20s} {status:>8s}")

    any_collapsed = any(h['collapsed'] for h in health.values())
    if any_collapsed:
        print(f"\n  🔴 COLLAPSE DETECTED — models should NOT be deployed!")


if __name__ == '__main__':
    main()
