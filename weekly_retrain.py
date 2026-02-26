#!/usr/bin/env python3
"""
STEP 2: weekly_retrain.py — Run every Saturday/Sunday
Retrains all 3 ensemble models with latest data.

Usage:
    python weekly_retrain.py             # Quick retrain (~15 min)
    python weekly_retrain.py --full      # Full retrain + permutation test (~30 min)
    python weekly_retrain.py --validate  # Just validate existing models, no retrain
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
import json
import os
import sys
import shutil
import warnings
warnings.filterwarnings('ignore')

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
    'n_epochs': 15,
    'forward_window': 3,
    'collapse_threshold': 0.15,
    'transaction_cost': 0.001,
}

SYMBOLS = [
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
    'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'BAJFINANCE.NS', 'ITC.NS',
    'KOTAKBANK.NS', 'LT.NS', 'AXISBANK.NS', 'SUNPHARMA.NS', 'MARUTI.NS',
    'WIPRO.NS', 'HCLTECH.NS', 'NTPC.NS', 'POWERGRID.NS', 'TITAN.NS',
]

# Load best config if available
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
# NETWORK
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
                if m.bias is not None: nn.init.zeros_(m.bias)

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
# FEATURES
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
    """10 features at index idx"""
    if idx < 65: return None
    f = np.zeros(10)

    f[0] = close[idx] / close[idx-20] - 1  # momentum
    sma = np.mean(close[idx-50:idx]); std = np.std(close[idx-50:idx])
    f[1] = (close[idx] - sma) / (std + 1e-8)  # z-score
    rets = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
    f[2] = np.std(rets[-20:]) / (np.std(rets) + 1e-8)  # vol regime
    f[3] = volume[idx] / (np.mean(volume[idx-20:idx]) + 1e-8)  # vol confirm
    f[4] = compute_hurst(close[max(0,idx-100):idx+1])  # hurst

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
    """5-day stack → 50-dim"""
    feats = []
    for lag in range(5):
        f = compute_features_at(close, volume, high, low, nifty, vix, idx - lag)
        if f is None: return None
        feats.append(f)
    return np.concatenate(feats)


# ============================================================
# DATA
# ============================================================

def load_all_data():
    print(f"\n📡 Downloading 5Y data for {len(SYMBOLS)} stocks...")
    end = datetime.now()
    start = end - timedelta(days=5*365)

    stocks = {}
    for sym in SYMBOLS:
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 500:
                stocks[sym] = {
                    'close': df['Close'].values.astype(float),
                    'high': df['High'].values.astype(float),
                    'low': df['Low'].values.astype(float),
                    'volume': df['Volume'].values.astype(float),
                }
                print(f"  ✅ {sym}: {len(df)} days")
        except Exception as e:
            print(f"  ❌ {sym}: {e}")

    cross = {}
    for sym in ['^NSEI', '^INDIAVIX']:
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 500:
                cross[sym] = df['Close'].values.astype(float)
                print(f"  ✅ {sym}: {len(df)} days")
        except:
            pass

    return stocks, cross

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
# NORMALIZE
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

            ep_loss += loss.item(); ep_ent += ents.mean().item(); batches += 1; step += 1
            for a in acts.cpu().numpy(): actions[a] += 1

            if ents.mean().item() < config['collapse_threshold'] and resets < 3:
                resets += 1
                print(f"      ⚠️ Collapse reset #{resets}")
                model.actor[-1].apply(lambda m: nn.init.orthogonal_(m.weight, gain=0.5) if isinstance(m, nn.Linear) else None)
                model.temperature.data.fill_(2.0)

        pct = actions / actions.sum() * 100
        print(f"    [{name:10s}] Ep {epoch+1:2d}/{config['n_epochs']} | "
              f"Loss: {ep_loss/max(batches,1):.4f} | Ent: {ep_ent/max(batches,1):.3f} | "
              f"B={pct[0]:.0f}% S={pct[1]:.0f}% H={pct[2]:.0f}%")

    return model


# ============================================================
# EVALUATE
# ============================================================

def evaluate(models, features, returns, config, device='cpu'):
    states = torch.FloatTensor(features).to(device)
    all_acts = {}

    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            logits, _ = model(states)
            all_acts[name] = torch.argmax(F.softmax(logits, -1), -1).cpu().numpy()

    trades = 0; wins = 0; total_pnl = 0; pnls = []
    regime_stats = {'BULL': [], 'SIDEWAYS': [], 'BEAR': []}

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

        regime = 'BULL' if fwd > 0.01 else ('BEAR' if fwd < -0.01 else 'SIDEWAYS')
        regime_stats[regime].append(pnl)

    wr = wins / max(trades, 1) * 100
    pf_w = sum(p for p in pnls if p > 0)
    pf_l = abs(sum(p for p in pnls if p < 0))
    pf = pf_w / max(pf_l, 1e-8)

    return {'trades': trades, 'wr': wr, 'pf': pf, 'pnl': total_pnl,
            'pnls': pnls, 'regime': regime_stats}


# ============================================================
# MAIN
# ============================================================

def main():
    full = '--full' in sys.argv
    validate_only = '--validate' in sys.argv
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("=" * 70)
    print(f"  MIME V8 — {'FULL' if full else 'QUICK'} WEEKLY RETRAIN")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Device: {device}")
    print("=" * 70)

    stocks, cross = load_all_data()
    features, returns, meta = build_dataset(stocks, cross)

    norm = Normalizer()
    feat_norm = norm.fit_transform(features)
    print(f"  ✅ Normalized — mean: {feat_norm.mean():.4f}, std: {feat_norm.std():.4f}")

    if validate_only:
        # Just load and evaluate existing models
        print("\n📊 Validating existing models...")
        models = {}
        for name in ['momentum', 'mean_rev', 'risk_adj']:
            model = ActorCritic(feat_norm.shape[1], CONFIG['hidden_dim'], CONFIG['dropout'])
            model.load_state_dict(torch.load(f'models_ensemble/{name}.pt', map_location=device, weights_only=True))
            models[name] = model
        old_norm = Normalizer(); old_norm.load('models_ensemble/normalizer.npz')
        feat_old = old_norm.transform(features)
        result = evaluate(models, feat_old, returns, CONFIG, device)
        print(f"\n  Trades: {result['trades']} | WR: {result['wr']:.1f}% | PF: {result['pf']:.2f}")
        return

    # --- Split: Train on first 80%, test on last 20% ---
    split = int(len(feat_norm) * 0.8)
    embargo = 600  # ~30 days × 20 stocks
    train_f = feat_norm[:split]
    train_r = returns[:split]
    test_f = feat_norm[split + embargo:]
    test_r = returns[split + embargo:]

    print(f"\n  Train: {len(train_f)} | Embargo: {embargo} | Test: {len(test_f)}")

    # --- Backup old models ---
    if os.path.exists('models_ensemble'):
        backup = f'models_ensemble_backup_{datetime.now().strftime("%Y%m%d")}'
        if not os.path.exists(backup):
            shutil.copytree('models_ensemble', backup)
            print(f"  📦 Old models backed up to {backup}/")

    # --- Train 3 models ---
    models = {}
    for name in ['momentum', 'mean_rev', 'risk_adj']:
        print(f"\n  🏋 Training [{name}]...")
        models[name] = train_model(train_f, train_r, name, CONFIG, device)

    # --- Evaluate ---
    print(f"\n{'='*70}")
    print("  TEST SET RESULTS")
    print(f"{'='*70}")
    result = evaluate(models, test_f, test_r, CONFIG, device)

    print(f"\n  Trades:        {result['trades']}")
    print(f"  Win Rate:      {result['wr']:.1f}%")
    print(f"  Profit Factor: {result['pf']:.2f}")
    print(f"  Total PnL:     {result['pnl']*100:+.2f}%")

    for regime in ['BULL', 'SIDEWAYS', 'BEAR']:
        rr = result['regime'][regime]
        if rr:
            rwr = sum(1 for p in rr if p > 0) / len(rr) * 100
            print(f"  {regime:10s}  {len(rr):5d} trades  {rwr:5.1f}% WR  {sum(rr)*100:+.2f}%")

    # --- Decision: Deploy or Rollback ---
    deploy = result['wr'] > 48 and result['pf'] > 1.0 and result['trades'] > 50
    print(f"\n  {'✅ DEPLOYING new models' if deploy else '❌ KEEPING old models (new ones underperform)'}")

    if deploy:
        os.makedirs('models_ensemble', exist_ok=True)
        for name, model in models.items():
            torch.save(model.state_dict(), f'models_ensemble/{name}.pt')
        norm.save('models_ensemble/normalizer.npz')

        # Save training log
        os.makedirs('data_cache', exist_ok=True)
        log = {
            'date': datetime.now().isoformat(),
            'trades': result['trades'], 'wr': result['wr'],
            'pf': result['pf'], 'pnl': result['pnl'] * 100,
            'deployed': True,
        }
        # Append to training history
        hist_file = 'data_cache/training_history.json'
        history = []
        if os.path.exists(hist_file):
            with open(hist_file) as f: history = json.load(f)
        history.append(log)
        with open(hist_file, 'w') as f: json.dump(history, f, indent=2, default=str)

        # Save stats for daily_signals_v2 Kelly sizing
        v2_stats = {
            'avg_wr': result['wr'],
            'avg_pf': result['pf'],
            'total_trades': result['trades'],
            'date': datetime.now().isoformat(),
        }
        with open('data_cache/train_v3_results.json', 'w') as f:
            json.dump(v2_stats, f, indent=2)

        print(f"  ✅ Models saved to models_ensemble/")
        print(f"  📁 Training log appended to {hist_file}")
        print(f"  📁 Kelly stats saved to data_cache/train_v3_results.json")
    else:
        print(f"  ⚠️ New models didn't meet threshold (WR>48%, PF>1.0, Trades>50)")
        print(f"     Keeping previous models in models_ensemble/")

    # --- Permutation test (full mode only) ---
    if full:
        print(f"\n🔀 Running permutation test (1000 shuffles)...")
        actual = result['pnl'] * 100
        better = 0
        for p in range(1000):
            shuf_r = [returns[i] for i in np.random.permutation(len(test_r))][:len(test_r)]
            rpnl = 0
            for i in range(len(shuf_r)):
                a = np.random.choice(3)
                if a == 0: rpnl += shuf_r[i][0] - 0.001
                elif a == 1: rpnl += -shuf_r[i][0] - 0.001
            if rpnl * 100 >= actual: better += 1
            if (p+1) % 200 == 0: print(f"  {p+1}/1000...")

        p_val = better / 1000
        print(f"\n  Model PnL: {actual:+.2f}% | Random mean: {0:.2f}% | p-value: {p_val:.4f}")
        print(f"  {'✅ SIGNIFICANT' if p_val < 0.05 else '❌ NOT significant'}")

    print(f"\n{'='*70}")
    print(f"  Weekly retrain complete!")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
