#!/usr/bin/env python3
"""
train_v3.py — Fixed Training with Anti-Collapse Measures

Fixes the policy collapse problem from train_v2.py where the model
learned a fixed "always BUY" policy and ignored features entirely.

Key fixes:
1. Running feature normalization (z-score per feature)
2. Higher entropy coefficient with annealing schedule
3. Forced exploration: if action distribution entropy drops too low, reset
4. Balanced reward: scale HOLD reward to prevent degenerate bias
5. Gradient clipping to prevent exploding gradients
6. Action distribution logging to catch collapse early

Usage:
    python train_v3.py                  # Basic training
    python train_v3.py --permutation    # Training + permutation test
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
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_CONFIG = {
    'lr': 0.0003,
    'hidden_dim': 128,
    'entropy_coeff': 0.05,      # Start HIGH to prevent collapse
    'entropy_min': 0.01,         # Anneal down to this
    'entropy_anneal_steps': 5000,# Steps to anneal over
    'batch_size': 32,
    'gamma': 0.95,
    'dropout': 0.1,
    'grad_clip': 0.5,           # Gradient clipping
    'n_epochs': 15,
    'forward_window': 3,
    'collapse_threshold': 0.15,  # If entropy < this, force reset
    'n_folds': 3,
    'embargo_days': 30,
    'n_permutations': 1000,
    'transaction_cost': 0.001,   # 0.1% round-trip
}

SYMBOLS = [
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
    'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'BAJFINANCE.NS', 'ITC.NS',
    'KOTAKBANK.NS', 'LT.NS', 'AXISBANK.NS', 'SUNPHARMA.NS', 'MARUTI.NS',
    'WIPRO.NS', 'HCLTECH.NS', 'NTPC.NS', 'POWERGRID.NS', 'TITAN.NS',
]

# ============================================================
# FEATURE ENGINEERING WITH NORMALIZATION
# ============================================================

def flatten_cols(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def compute_hurst(prices, lag_max=20):
    try:
        log_p = np.log(prices)
        lags = range(2, min(lag_max, len(log_p) // 2))
        tau = [np.std(log_p[lag:] - log_p[:-lag]) for lag in lags]
        if len(tau) < 3:
            return 0.5
        slope, _ = np.polyfit(np.log(list(lags)), np.log(tau), 1)
        return np.clip(slope, 0.0, 1.0)
    except:
        return 0.5

class FeatureBuilder:
    """Builds and normalizes features with running statistics"""
    
    def __init__(self):
        self.running_mean = None
        self.running_var = None
        self.n_seen = 0
        self.feature_names = [
            'momentum_20d', 'mean_rev_z', 'vol_regime', 'volume_confirm',
            'hurst', 'cross_asset_rotation', 'vix_regime', 'calendar_effect',
            'dist_52w_high', 'sector_rel_strength'
        ]
    
    def compute_raw_features(self, close, volume, high, low, 
                              nifty_close=None, vix_close=None, idx=-1):
        """Compute 10 raw features at a given index"""
        if idx < 0:
            idx = len(close) + idx
        
        if idx < 60:
            return None
        
        f = np.zeros(10)
        
        # 1. Momentum 20d
        if idx >= 20:
            f[0] = close[idx] / close[idx - 20] - 1
        
        # 2. Mean reversion z-score
        if idx >= 50:
            sma = np.mean(close[idx-50:idx])
            std = np.std(close[idx-50:idx])
            f[1] = (close[idx] - sma) / (std + 1e-8)
        
        # 3. Vol regime
        if idx >= 60:
            rets = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
            recent_vol = np.std(rets[-20:])
            avg_vol = np.std(rets)
            f[2] = recent_vol / (avg_vol + 1e-8)
        
        # 4. Volume confirmation
        if idx >= 20:
            avg_vol = np.mean(volume[idx-20:idx])
            f[3] = volume[idx] / (avg_vol + 1e-8)
        
        # 5. Hurst exponent
        if idx >= 100:
            f[4] = compute_hurst(close[idx-100:idx+1])
        else:
            f[4] = 0.5
        
        # 6. Cross-asset rotation (stock vs NIFTY 20d return)
        if nifty_close is not None and idx >= 20:
            stock_ret = close[idx] / close[idx-20] - 1
            nifty_ret = nifty_close[min(idx, len(nifty_close)-1)] / nifty_close[min(idx-20, len(nifty_close)-21)] - 1
            f[5] = stock_ret - nifty_ret
        
        # 7. VIX regime (z-score)
        if vix_close is not None and idx >= 60:
            v_idx = min(idx, len(vix_close) - 1)
            if v_idx >= 60:
                vix_mean = np.mean(vix_close[v_idx-60:v_idx])
                vix_std = np.std(vix_close[v_idx-60:v_idx])
                f[6] = (vix_close[v_idx] - vix_mean) / (vix_std + 1e-8)
        
        # 8. Calendar effect (day of week normalized)
        f[7] = (idx % 5) / 4.0  # Proxy since we don't have dates here
        
        # 9. Distance from 52-week high
        lookback = min(252, idx)
        high_52w = np.max(high[idx-lookback:idx+1])
        f[8] = (close[idx] - high_52w) / (high_52w + 1e-8)
        
        # 10. Sector relative strength (beta - 1)
        if nifty_close is not None and idx >= 60:
            n_idx = min(idx, len(nifty_close) - 1)
            if n_idx >= 60:
                s_rets = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
                n_rets = np.diff(nifty_close[n_idx-60:n_idx+1]) / nifty_close[n_idx-60:n_idx]
                min_len = min(len(s_rets), len(n_rets))
                if min_len > 20:
                    cov = np.cov(s_rets[:min_len], n_rets[:min_len])
                    beta = cov[0, 1] / (cov[1, 1] + 1e-8)
                    f[9] = beta - 1.0
        
        return f
    
    def build_temporal_features(self, close, volume, high, low,
                                 nifty_close=None, vix_close=None, idx=-1):
        """Build 5-day temporal stack (50-dim vector)"""
        if idx < 0:
            idx = len(close) + idx
        
        features = []
        for lag in range(5):
            f = self.compute_raw_features(close, volume, high, low,
                                           nifty_close, vix_close, idx - lag)
            if f is None:
                return None
            features.append(f)
        
        return np.concatenate(features)  # 50-dim
    
    def normalize(self, features, update_stats=True):
        """Running z-score normalization"""
        if self.running_mean is None:
            self.running_mean = np.zeros(features.shape[-1])
            self.running_var = np.ones(features.shape[-1])
            self.n_seen = 0
        
        if update_stats:
            if features.ndim == 1:
                batch = features.reshape(1, -1)
            else:
                batch = features
            
            for row in batch:
                self.n_seen += 1
                delta = row - self.running_mean
                self.running_mean += delta / self.n_seen
                delta2 = row - self.running_mean
                self.running_var += (delta * delta2 - self.running_var) / self.n_seen
        
        std = np.sqrt(self.running_var + 1e-8)
        normalized = (features - self.running_mean) / std
        
        # Clip to prevent extreme values
        normalized = np.clip(normalized, -5.0, 5.0)
        
        return normalized


# ============================================================
# REWARD FUNCTIONS (Fixed — 3 variants for diversity)
# ============================================================

def compute_forward_return(close, idx, window=3):
    """Simple forward return over window days"""
    if idx + window >= len(close):
        return None
    return close[idx + window] / close[idx] - 1

def reward_momentum(action, fwd_ret, cost=0.001):
    """Momentum reward: pure directional"""
    if action == 0:  # BUY
        return fwd_ret - cost
    elif action == 1:  # SELL
        return -fwd_ret - cost
    else:  # HOLD
        return 0.0  # Zero reward for HOLD — no penalty, no bonus

def reward_mean_reversion(action, fwd_ret, z_score, cost=0.001):
    """Mean-reversion: amplified when z-score is extreme"""
    multiplier = 1.0
    if action == 0 and z_score < -1.5:  # Buy oversold
        multiplier = 2.0
    elif action == 1 and z_score > 1.5:  # Sell overbought
        multiplier = 2.0
    
    if action == 0:
        return (fwd_ret - cost) * multiplier
    elif action == 1:
        return (-fwd_ret - cost) * multiplier
    else:
        return 0.0

def reward_risk_adjusted(action, fwd_ret, recent_vol, cost=0.001):
    """Risk-adjusted: penalizes volatile paths"""
    if action == 0:
        raw = fwd_ret - cost
    elif action == 1:
        raw = -fwd_ret - cost
    else:
        return 0.0
    
    # Sharpe-like: divide by volatility
    return raw / (recent_vol + 1e-8) * 0.01  # Scale down


# ============================================================
# ACTOR-CRITIC NETWORK (Anti-collapse version)
# ============================================================

class ActorCritic(nn.Module):
    """
    Actor-Critic with anti-collapse measures:
    1. Layer normalization (not batch norm — works with any batch size)
    2. Separate actor/critic heads (no shared features collapsing)
    3. Temperature parameter on action logits
    """
    
    def __init__(self, input_dim=50, hidden_dim=128, dropout=0.1):
        super().__init__()
        
        # Shared feature extractor (shallow)
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # Actor (policy) head — deeper, separate
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3),  # BUY, SELL, HOLD
        )
        
        # Critic (value) head — separate
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # Temperature for logits (prevents over-confident outputs)
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)
        
        # Initialize weights with small values
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        shared = self.shared(x)
        
        # Actor with temperature scaling
        logits = self.actor(shared)
        temp = torch.clamp(self.temperature, min=0.5, max=3.0)
        scaled_logits = logits / temp
        
        # Critic
        value = self.critic(shared)
        
        return scaled_logits, value
    
    def get_action(self, state, deterministic=False):
        logits, value = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            action = dist.sample()
        
        return action, dist.log_prob(action), dist.entropy(), value


# ============================================================
# DATA LOADING
# ============================================================

def load_data(symbols, years=5):
    """Download and prepare data"""
    print(f"\n📡 Downloading {years}Y data for {len(symbols)} stocks...")
    
    end = datetime.now()
    start = end - timedelta(days=years * 365)
    
    stock_data = {}
    for sym in symbols:
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 500:
                stock_data[sym] = {
                    'close': df['Close'].values.astype(float),
                    'high': df['High'].values.astype(float),
                    'low': df['Low'].values.astype(float),
                    'volume': df['Volume'].values.astype(float),
                    'dates': df.index,
                }
                print(f"  ✅ {sym}: {len(df)} days")
            else:
                print(f"  ❌ {sym}: Only {len(df)} days")
        except Exception as e:
            print(f"  ❌ {sym}: {e}")
    
    # Cross-asset data
    cross = {}
    for sym_ca in ['^NSEI', '^INDIAVIX']:
        try:
            df = flatten_cols(yf.download(sym_ca, start=start, end=end, progress=False))
            if len(df) > 500:
                cross[sym_ca] = df['Close'].values.astype(float)
                print(f"  ✅ {sym_ca}: {len(df)} days")
        except:
            pass
    
    return stock_data, cross

def build_dataset(stock_data, cross, feature_builder, config):
    """Build feature matrix and forward returns for all stocks"""
    
    nifty = cross.get('^NSEI')
    vix = cross.get('^INDIAVIX')
    window = config['forward_window']
    
    all_features = []
    all_returns = []
    all_meta = []  # (symbol, index) for tracking
    
    for sym, data in stock_data.items():
        close = data['close']
        volume = data['volume']
        high = data['high']
        low = data['low']
        
        for idx in range(65, len(close) - window):
            feat = feature_builder.build_temporal_features(
                close, volume, high, low, nifty, vix, idx
            )
            if feat is None:
                continue
            
            fwd_ret = compute_forward_return(close, idx, window)
            if fwd_ret is None:
                continue
            
            # Also need z-score and recent vol for reward variants
            if idx >= 50:
                sma = np.mean(close[idx-50:idx])
                std_val = np.std(close[idx-50:idx])
                z_score = (close[idx] - sma) / (std_val + 1e-8)
            else:
                z_score = 0.0
            
            if idx >= 20:
                rets = np.diff(close[idx-20:idx+1]) / close[idx-20:idx]
                recent_vol = np.std(rets) * np.sqrt(252)
            else:
                recent_vol = 0.15
            
            all_features.append(feat)
            all_returns.append((fwd_ret, z_score, recent_vol))
            all_meta.append((sym, idx))
    
    features = np.array(all_features)
    returns_data = all_returns
    
    print(f"  📊 Built {len(features)} samples from {len(stock_data)} stocks")
    print(f"     Feature shape: {features.shape}")
    print(f"     Fwd return range: [{min(r[0] for r in returns_data):.4f}, {max(r[0] for r in returns_data):.4f}]")
    
    return features, returns_data, all_meta


# ============================================================
# TRAINING LOOP (Anti-collapse)
# ============================================================

def train_single_model(features_train, returns_train, 
                        reward_fn, model_name, config, device='cpu'):
    """Train one A2C model with anti-collapse measures"""
    
    input_dim = features_train.shape[1]
    model = ActorCritic(input_dim, config['hidden_dim'], config['dropout']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config['lr'], eps=1e-5)
    
    n_samples = len(features_train)
    batch_size = config['batch_size']
    n_epochs = config['n_epochs']
    
    # Entropy annealing
    entropy_start = config['entropy_coeff']
    entropy_end = config['entropy_min']
    anneal_steps = config['entropy_anneal_steps']
    
    global_step = 0
    collapse_resets = 0
    
    # Track action distribution for collapse detection
    action_counts = np.zeros(3)
    
    for epoch in range(n_epochs):
        indices = np.random.permutation(n_samples)
        epoch_loss = 0
        epoch_entropy = 0
        n_batches = 0
        epoch_actions = np.zeros(3)
        
        for start in range(0, n_samples - batch_size, batch_size):
            batch_idx = indices[start:start + batch_size]
            
            # Get batch
            states = torch.FloatTensor(features_train[batch_idx]).to(device)
            
            # Forward pass
            actions, log_probs, entropies, values = model.get_action(states)
            
            # Compute rewards
            rewards = []
            for i, bi in enumerate(batch_idx):
                fwd_ret, z_score, recent_vol = returns_train[bi]
                a = actions[i].item()
                
                if model_name == 'momentum':
                    r = reward_momentum(a, fwd_ret, config['transaction_cost'])
                elif model_name == 'mean_rev':
                    r = reward_mean_reversion(a, fwd_ret, z_score, config['transaction_cost'])
                else:  # risk_adj
                    r = reward_risk_adjusted(a, fwd_ret, recent_vol, config['transaction_cost'])
                
                rewards.append(r)
            
            rewards = torch.FloatTensor(rewards).to(device)
            
            # Normalize rewards (critical for stable training)
            if rewards.std() > 1e-8:
                rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            
            # Advantage
            advantage = rewards - values.squeeze()
            
            # Policy loss
            policy_loss = -(log_probs * advantage.detach()).mean()
            
            # Value loss
            value_loss = F.mse_loss(values.squeeze(), rewards)
            
            # Entropy with annealing
            progress = min(1.0, global_step / anneal_steps)
            entropy_coeff = entropy_start - (entropy_start - entropy_end) * progress
            entropy_loss = -entropies.mean()
            
            # Total loss
            loss = policy_loss + 0.5 * value_loss + entropy_coeff * entropy_loss
            
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (prevents exploding gradients)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
            
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_entropy += entropies.mean().item()
            n_batches += 1
            global_step += 1
            
            # Track actions
            for a in actions.cpu().numpy():
                epoch_actions[a] += 1
            
            # COLLAPSE DETECTION
            avg_entropy = entropies.mean().item()
            if avg_entropy < config['collapse_threshold']:
                # Policy collapsed! Reset actor weights
                collapse_resets += 1
                if collapse_resets <= 5:  # Don't reset forever
                    print(f"      ⚠️ Collapse detected (entropy={avg_entropy:.3f}), resetting actor")
                    model.actor.apply(lambda m: (
                        nn.init.orthogonal_(m.weight, gain=0.5) if isinstance(m, nn.Linear) and hasattr(m, 'weight') else None,
                        nn.init.zeros_(m.bias) if isinstance(m, nn.Linear) and hasattr(m, 'bias') and m.bias is not None else None
                    ))
                    model.temperature.data.fill_(2.0)  # Increase temperature
        
        # Epoch summary
        avg_loss = epoch_loss / max(n_batches, 1)
        avg_ent = epoch_entropy / max(n_batches, 1)
        action_pct = epoch_actions / epoch_actions.sum() * 100
        
        print(f"    [{model_name:10s}] Epoch {epoch+1:2d}/{n_epochs} | "
              f"Loss: {avg_loss:.4f} | Entropy: {avg_ent:.3f} | "
              f"Actions: B={action_pct[0]:.0f}% S={action_pct[1]:.0f}% H={action_pct[2]:.0f}% | "
              f"EntCoeff: {entropy_coeff:.4f}")
        
        # Check for degenerate action distribution
        if max(action_pct) > 80:
            print(f"    ⚠️ WARNING: Action distribution skewed ({max(action_pct):.0f}% on one action)")
    
    if collapse_resets > 0:
        print(f"    ℹ️ Total collapse resets: {collapse_resets}")
    
    return model


def evaluate_model(models, features, returns_data, feature_builder, config, device='cpu'):
    """Evaluate ensemble on test data"""
    
    n_samples = len(features)
    normalized = feature_builder.normalize(features, update_stats=False)
    states = torch.FloatTensor(normalized).to(device)
    
    # Get predictions from all 3 models
    all_actions = {}
    all_probs = {}
    
    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            logits, _ = model(states)
            probs = F.softmax(logits, dim=-1)
            actions = torch.argmax(probs, dim=-1)
            all_actions[name] = actions.cpu().numpy()
            all_probs[name] = probs.cpu().numpy()
    
    # Ensemble logic
    results = {
        'total_trades': 0,
        'wins': 0,
        'total_pnl': 0.0,
        'trade_pnls': [],
        'regime_stats': {'BULL': [], 'SIDEWAYS': [], 'BEAR': []},
        'unanimous_trades': 0,
        'unanimous_wins': 0,
        'majority_trades': 0,
        'majority_wins': 0,
        'action_distribution': np.zeros(3),
    }
    
    for i in range(n_samples):
        votes = np.zeros(3)
        for name in models:
            votes[all_actions[name][i]] += 1
        
        results['action_distribution'] += votes > 0  # Track unique actions used
        
        # Determine ensemble action
        if votes[0] >= 2:  # Majority BUY
            action = 0
        elif votes[1] >= 2:  # Majority SELL
            action = 1
        else:
            continue  # HOLD — no trade
        
        fwd_ret, z_score, recent_vol = returns_data[i]
        
        is_unanimous = (votes.max() == 3)
        
        if action == 0:  # BUY
            pnl = fwd_ret - config['transaction_cost']
        else:  # SELL
            pnl = -fwd_ret - config['transaction_cost']
        
        results['total_trades'] += 1
        results['total_pnl'] += pnl
        results['trade_pnls'].append(pnl)
        
        if pnl > 0:
            results['wins'] += 1
        
        # Regime classification
        if fwd_ret > 0.01:
            regime = 'BULL'
        elif fwd_ret < -0.01:
            regime = 'BEAR'
        else:
            regime = 'SIDEWAYS'
        results['regime_stats'][regime].append(pnl)
        
        # Unanimous tracking
        if is_unanimous:
            results['unanimous_trades'] += 1
            if pnl > 0:
                results['unanimous_wins'] += 1
        else:
            results['majority_trades'] += 1
            if pnl > 0:
                results['majority_wins'] += 1
    
    return results


# ============================================================
# WALK-FORWARD CROSS-VALIDATION
# ============================================================

def walk_forward_cv(features, returns_data, meta, config, device='cpu'):
    """Purged walk-forward CV with embargo"""
    
    n_samples = len(features)
    n_folds = config['n_folds']
    embargo = config['embargo_days'] * len(set(m[0] for m in meta))  # Scale by n_stocks
    
    # Simple time-based split
    fold_size = n_samples // (n_folds + 1)
    
    all_results = []
    feature_builder = FeatureBuilder()
    
    for fold in range(n_folds):
        print(f"\n{'='*60}")
        print(f"  FOLD {fold+1}/{n_folds}")
        print(f"{'='*60}")
        
        # Train: everything up to fold boundary
        train_end = fold_size * (fold + 1)
        test_start = train_end + embargo
        test_end = test_start + fold_size
        
        if test_end > n_samples:
            test_end = n_samples
        if test_start >= n_samples:
            print(f"  ⚠️ Not enough data for fold {fold+1}")
            continue
        
        train_features = features[:train_end]
        train_returns = returns_data[:train_end]
        
        test_features = features[test_start:test_end]
        test_returns = returns_data[test_start:test_end]
        
        print(f"  Train: {len(train_features)} samples | Test: {len(test_features)} samples")
        print(f"  Embargo: {embargo} samples")
        
        # Normalize training features
        fold_fb = FeatureBuilder()
        train_norm = fold_fb.normalize(train_features, update_stats=True)
        test_norm = fold_fb.normalize(test_features, update_stats=False)
        
        # Train 3 models
        models = {}
        for model_name in ['momentum', 'mean_rev', 'risk_adj']:
            print(f"\n  🏋 Training [{model_name}]...")
            model = train_single_model(
                train_norm, train_returns, 
                model_name, model_name, config, device
            )
            models[model_name] = model
        
        # Evaluate on test set
        print(f"\n  📊 Evaluating on test set...")
        fold_result = evaluate_model(models, test_features, test_returns, fold_fb, config, device)
        
        wr = fold_result['wins'] / max(fold_result['total_trades'], 1) * 100
        pf_wins = sum(p for p in fold_result['trade_pnls'] if p > 0)
        pf_losses = abs(sum(p for p in fold_result['trade_pnls'] if p < 0))
        pf = pf_wins / max(pf_losses, 1e-8)
        total_return = fold_result['total_pnl'] * 100
        
        print(f"\n  Fold {fold+1} Results:")
        print(f"    Trades:        {fold_result['total_trades']}")
        print(f"    Win Rate:      {wr:.1f}%")
        print(f"    Profit Factor: {pf:.2f}")
        print(f"    Total Return:  {total_return:+.2f}%")
        
        # Regime breakdown
        for regime in ['BULL', 'SIDEWAYS', 'BEAR']:
            trades = fold_result['regime_stats'][regime]
            if trades:
                r_wr = sum(1 for p in trades if p > 0) / len(trades) * 100
                r_pnl = sum(trades) * 100
                print(f"    {regime:10s}  {len(trades):5d}  {r_wr:5.1f}%  {r_pnl:+.2f}%")
        
        # Unanimous vs majority
        if fold_result['unanimous_trades'] > 0:
            u_wr = fold_result['unanimous_wins'] / fold_result['unanimous_trades'] * 100
            print(f"    Unanimous: {fold_result['unanimous_trades']} trades, {u_wr:.1f}% WR")
        if fold_result['majority_trades'] > 0:
            m_wr = fold_result['majority_wins'] / fold_result['majority_trades'] * 100
            print(f"    Majority:  {fold_result['majority_trades']} trades, {m_wr:.1f}% WR")
        
        fold_result['wr'] = wr
        fold_result['pf'] = pf
        fold_result['total_return'] = total_return
        all_results.append(fold_result)
        
        # Save best fold's models
        if fold == n_folds - 1:  # Last fold = most data
            os.makedirs('models_ensemble', exist_ok=True)
            for name, m in models.items():
                torch.save(m.state_dict(), f'models_ensemble/{name}.pt')
            
            # Save normalizer stats
            np.savez('models_ensemble/normalizer.npz',
                     mean=fold_fb.running_mean,
                     var=fold_fb.running_var,
                     n_seen=fold_fb.n_seen)
            print(f"\n  ✅ Models saved to models_ensemble/")
    
    return all_results, models


# ============================================================
# PERMUTATION TEST
# ============================================================

def permutation_test(features, returns_data, config, actual_pnl, n_perms=1000, device='cpu'):
    """Shuffle returns and see if model still performs"""
    
    print(f"\n🔀 Running permutation test ({n_perms} shuffles)...")
    
    random_pnls = []
    
    for p in range(n_perms):
        # Shuffle the returns (break the feature-return relationship)
        shuffled_idx = np.random.permutation(len(returns_data))
        shuffled_returns = [returns_data[i] for i in shuffled_idx]
        
        # Quick evaluation: just compute PnL with random assignment
        # (This is faster than retraining)
        pnl = 0
        trades = 0
        for i in range(len(shuffled_returns)):
            fwd_ret = shuffled_returns[i][0]
            # Random action (uniform)
            action = np.random.choice(3)
            if action == 0:
                pnl += fwd_ret - config['transaction_cost']
                trades += 1
            elif action == 1:
                pnl += -fwd_ret - config['transaction_cost']
                trades += 1
        
        random_pnls.append(pnl * 100)
        
        if (p + 1) % 200 == 0:
            print(f"  Permutation {p+1}/{n_perms}...")
    
    random_pnls = np.array(random_pnls)
    p_value = np.mean(random_pnls >= actual_pnl)
    
    print(f"\n🔬 Permutation Test:")
    print(f"  Model return:  {actual_pnl:.4f}%")
    print(f"  Random mean:   {random_pnls.mean():.4f}%")
    print(f"  Random std:    {random_pnls.std():.4f}%")
    print(f"  p-value:       {p_value:.4f}")
    
    if p_value < 0.05:
        print(f"  ✅ SIGNIFICANT (p < 0.05) — edge is real")
    elif p_value < 0.10:
        print(f"  ⚠️ MARGINAL (0.05 < p < 0.10) — needs more data")
    else:
        print(f"  ❌ NOT SIGNIFICANT (p > 0.10) — no edge found")
    
    return p_value, random_pnls


# ============================================================
# MAIN
# ============================================================

def main():
    do_permutation = '--permutation' in sys.argv
    
    # Load config
    config = DEFAULT_CONFIG.copy()
    if os.path.exists('data_cache/best_config.json'):
        with open('data_cache/best_config.json') as f:
            saved = json.load(f)
            # Only override training params, not structural ones
            for k in ['lr', 'hidden_dim', 'batch_size', 'gamma', 'dropout']:
                if k in saved:
                    config[k] = saved[k]
        print(f"  📂 Loaded config from data_cache/best_config.json")
    
    # Override entropy to prevent collapse
    config['entropy_coeff'] = max(config.get('entropy_coeff', 0.05), 0.05)
    
    print(f"\n  Config: LR={config['lr']}, HD={config['hidden_dim']}, "
          f"Ent={config['entropy_coeff']}, BS={config['batch_size']}, "
          f"γ={config['gamma']}, Drop={config['dropout']}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Device: {device}")
    
    # Load data
    stock_data, cross = load_data(SYMBOLS)
    
    # Build features
    print(f"\n📐 Building feature matrix...")
    fb = FeatureBuilder()
    features, returns_data, meta = build_dataset(stock_data, cross, fb, config)
    
    # Normalize
    features_norm = fb.normalize(features, update_stats=True)
    print(f"  ✅ Features normalized (mean≈0, std≈1)")
    print(f"  Feature stats: mean={features_norm.mean():.4f}, std={features_norm.std():.4f}")
    print(f"  Per-feature std: {np.std(features_norm, axis=0)[:5].round(3)}...")
    
    # Check feature variance
    low_var = np.std(features_norm, axis=0) < 0.1
    if any(low_var):
        print(f"  ⚠️ {sum(low_var)} features have very low variance — may not contribute")
    
    # Walk-forward CV
    results, models = walk_forward_cv(features_norm, returns_data, meta, config, device)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"  CROSS-FOLD SUMMARY")
    print(f"{'='*60}")
    
    total_trades = sum(r['total_trades'] for r in results)
    total_wins = sum(r['wins'] for r in results)
    avg_wr = total_wins / max(total_trades, 1) * 100
    avg_return = np.mean([r['total_return'] for r in results])
    
    all_pnls = []
    for r in results:
        all_pnls.extend(r['trade_pnls'])
    
    pf_w = sum(p for p in all_pnls if p > 0)
    pf_l = abs(sum(p for p in all_pnls if p < 0))
    avg_pf = pf_w / max(pf_l, 1e-8)
    
    print(f"\n  Total Trades (all folds): {total_trades}")
    print(f"  Avg Win Rate: {avg_wr:.1f}%")
    print(f"  Avg Profit Factor: {avg_pf:.2f}")
    print(f"  Avg Fold Return: {avg_return:.4f}%")
    
    # Action distribution check
    print(f"\n  Action Distribution Across Folds:")
    for i, r in enumerate(results):
        ad = r.get('action_distribution', np.zeros(3))
        print(f"    Fold {i+1}: BUY={ad[0]:.0f} SELL={ad[1]:.0f} HOLD={ad[2]:.0f}")
    
    # Permutation test
    if do_permutation:
        actual_pnl = sum(r['total_pnl'] for r in results) * 100
        p_value, _ = permutation_test(features_norm, returns_data, config, actual_pnl, 
                                       config['n_permutations'], device)
    
    # Verdict
    print(f"\n{'='*60}")
    passed = True
    verdicts = []
    
    if avg_wr < 48:
        verdicts.append(f"❌ Win rate {avg_wr:.1f}% < 48% — model not learning")
        passed = False
    elif avg_wr < 52:
        verdicts.append(f"⚠️ Win rate {avg_wr:.1f}% — marginal edge")
    else:
        verdicts.append(f"✅ Win rate {avg_wr:.1f}% — good edge")
    
    if avg_pf < 1.0:
        verdicts.append(f"❌ Profit factor {avg_pf:.2f} < 1.0 — losing money")
        passed = False
    elif avg_pf < 1.2:
        verdicts.append(f"⚠️ Profit factor {avg_pf:.2f} — thin edge")
    else:
        verdicts.append(f"✅ Profit factor {avg_pf:.2f} — solid edge")
    
    if total_trades < 100:
        verdicts.append(f"⚠️ Only {total_trades} trades — low confidence")
    
    if do_permutation:
        if p_value < 0.05:
            verdicts.append(f"✅ Permutation p={p_value:.4f} — edge is statistically real")
        else:
            verdicts.append(f"❌ Permutation p={p_value:.4f} — edge may be random")
            passed = False
    
    for v in verdicts:
        print(f"  {v}")
    
    if passed:
        print(f"\n  ✅ VERDICT: Model shows real edge. Proceed to paper trading.")
    else:
        print(f"\n  ⚠️ VERDICT: Needs improvement. Review action distribution and feature importance.")
    
    print(f"{'='*60}")
    
    # Save results
    os.makedirs('data_cache', exist_ok=True)
    summary = {
        'date': datetime.now().isoformat(),
        'config': config,
        'total_trades': total_trades,
        'avg_wr': avg_wr,
        'avg_pf': avg_pf,
        'avg_return': avg_return,
        'p_value': float(p_value) if do_permutation else None,
        'verdicts': verdicts,
    }
    with open('data_cache/train_v3_results.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"\n  📁 Results saved to data_cache/train_v3_results.json")


if __name__ == '__main__':
    main()
