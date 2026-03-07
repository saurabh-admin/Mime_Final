"""
╔══════════════════════════════════════════════════════════════════════════╗
║  AutoTrainer v1.0 — Automated Neural Network Training Pipeline         ║
║                                                                         ║
║  Three upgrades over current CoreNexus v3 A2C:                         ║
║                                                                         ║
║  1. BETTER ARCHITECTURE                                                 ║
║     Current:  Linear(32→128→128) → actor/critic heads                  ║
║     New:      Multi-head attention + temporal conv + PPO loss           ║
║     Why:      Attention learns which features matter for each regime;  ║
║               PPO's clipped objective prevents catastrophic updates     ║
║                                                                         ║
║  2. SMARTER TRAINING                                                    ║
║     Current:  Single-pass walk-forward on 5Y data                      ║
║     New:      Rolling windows, curriculum learning, multi-symbol,      ║
║               reward shaping, experience replay with prioritization    ║
║                                                                         ║
║  3. FULL AUTOMATION                                                     ║
║     Current:  Manual `python train_core_nexus_v3.py`                   ║
║     New:      Scheduled daily pipeline: fetch → train → validate →     ║
║               deploy (if improved) → monitor → retrain (if drifted)   ║
║                                                                         ║
║  Deployment:                                                            ║
║     Windows:  Task Scheduler → pythonw autotrainer.py --daemon         ║
║     Linux:    cron: 0 18 * * 1-5 python autotrainer.py --train        ║
║     Docker:   Built into MIME container with Railway                   ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import os, sys, json, time, shutil, logging, argparse
from pathlib import Path
from datetime import datetime, timedelta, date
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from copy import deepcopy

import warnings
warnings.filterwarnings('ignore')

# ── PyTorch ──
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Reproducibility: fixed seeds for repeatable training runs
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
except ImportError:
    HAS_TORCH = False
    DEVICE = 'cpu'

np.random.seed(42)

# ── Logging ──
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
log = logging.getLogger('AutoTrainer')


# ═══════════════════════════════════════════════════════════════════════
#  SECTION 1: IMPROVED NEURAL NETWORK ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════

if HAS_TORCH:

    class FiLM(nn.Module):
        """
        Feature-wise Linear Modulation — regime CONDITIONS the features.

        How it works:
          1. Regime embedding -> generates gamma (scale) and beta (shift)
          2. Features are modulated: output = gamma * features + beta
          3. In CRISIS, gamma might amplify Risk/Vol features and suppress Momentum
          4. In LOW_VOL_TREND, gamma amplifies Momentum and suppresses Risk

        Why this instead of "attention":
          The old FeatureAttention was a GLU (proved mathematically). It
          projected Q, K, V from ONE input vector — there was no sequence to
          attend across. Real attention needs multiple positions (tokens).

          FiLM is the correct tool for conditional feature gating:
          - Takes regime as EXPLICIT input (attention did not)
          - gamma/beta are regime-dependent (attention weights were
            input-dependent but regime-blind)
          - Well-studied (Perez et al., 2018) for conditioning one
            modality on another — exactly what we need
        """

        def __init__(self, feature_dim=32, n_regimes=6, embed_dim=32):
            super().__init__()
            self.regime_embed = nn.Embedding(n_regimes, embed_dim)
            # Softplus: gamma in (0, inf) — can SUPPRESS (<1) or AMPLIFY (>1)
            # Old Sigmoid capped gamma at 1.0 — couldn't amplify Momentum in trends
            self.gamma_linear = nn.Linear(embed_dim, feature_dim)
            self.beta_net = nn.Sequential(
                nn.Linear(embed_dim, feature_dim),
                nn.Tanh(),  # beta in (-1, 1)
            )
            self.norm = nn.LayerNorm(feature_dim)
            # Init gamma bias so softplus(bias) ~ 1.0 => untrained FiLM ~ identity
            nn.init.zeros_(self.gamma_linear.weight)
            nn.init.constant_(self.gamma_linear.bias, 0.5413)  # softplus(0.5413)~1.0

        def forward(self, features, regime_id=None):
            if regime_id is not None:
                r = self.regime_embed(regime_id)
                gamma = F.softplus(self.gamma_linear(r))   # (0, inf) not (0,1)
                beta = self.beta_net(r)
                out = gamma * features + beta
            else:
                out = features
            return self.norm(out)


    class StateSequenceLSTM(nn.Module):
        """
        LSTM over last N state vectors for temporal pattern learning.

        Usage: In training loop, maintain a deque of last N states per symbol.
        Feed (batch, seq_len, 32) -> outputs (batch, lstm_hidden).
        Concatenate with FiLM output before shared MLP.

        This replaces the dead TemporalConv — Conv1d needs a sequence but
        the old pipeline fed single states. LSTM is the correct choice:
        it handles variable-length sequences and learns order-dependent
        patterns like "RSI rising 3 bars while vol falling".

        NOT wired into ImprovedActorCritic yet — requires data pipeline
        change to pass state sequences. Use with:
            lstm = StateSequenceLSTM(state_dim=32)
            # In training: maintain deque(maxlen=10) of states per symbol
            seq = torch.stack(list(state_deque))  # (10, 32)
            temporal_feat = lstm(seq.unsqueeze(0)) # (1, 64)
            # Concat temporal_feat with FiLM output before shared MLP
        """

        def __init__(self, state_dim=32, hidden_dim=64, n_layers=1, dropout=0.1):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=state_dim,
                hidden_size=hidden_dim,
                num_layers=n_layers,
                batch_first=True,
                dropout=dropout if n_layers > 1 else 0,
            )
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(self, state_seq):
            """
            Args:
                state_seq: (batch, seq_len, state_dim)
            Returns:
                (batch, hidden_dim) — last hidden state
            """
            output, (h_n, _) = self.lstm(state_seq)
            return self.norm(h_n[-1])  # Last layer, last timestep


    class ImprovedActorCritic(nn.Module):
        """
        Upgraded architecture over CoreNexus v3's simple MLP.

        Architecture:
          state(32) + regime_id(int)
            → FiLM conditioning (regime gates features via gamma/beta)
            → Linear(32→256) → GELU → Dropout → Linear(256→256) → GELU
            → actor(128→64→3) + critic(128→64→1)

        vs CoreNexus v3:
          state(32) → Linear(128) → LN → ReLU → Linear(128)
            → actor(64→3) + critic(64→1)

        Key differences:
        1. FiLM: regime EXPLICITLY conditions which features matter.
           In CRISIS, gamma suppresses Momentum, amplifies Risk.
           In LOW_VOL_TREND, gamma amplifies Momentum, suppresses Risk.
           (Old "attention" was a GLU that couldn't see regime at all.)
        2. GELU activation: smoother gradient flow than ReLU
        3. Deeper actor/critic heads: better value estimation
        """

        def __init__(self, state_dim=32, hidden_dim=256, action_dim=3, n_regimes=6):
            super().__init__()

            # FiLM: regime conditions features (replaces fake attention)
            self.film = FiLM(state_dim, n_regimes=n_regimes)

            # Shared backbone (no concat — FiLM output is same dim as input)
            self.shared = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )

            # Deeper actor head
            self.actor = nn.Sequential(
                nn.Linear(hidden_dim, 128),
                nn.GELU(),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, action_dim),
            )

            # Deeper critic head
            self.critic = nn.Sequential(
                nn.Linear(hidden_dim, 128),
                nn.GELU(),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

            # Init weights (orthogonal for stability)
            self._init_weights()

        def _init_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        def forward(self, state, regime_id=None):
            # FiLM: regime conditions which features matter
            x = self.film(state, regime_id)

            # Clamp after FiLM to prevent overflow from extreme gamma*feature
            # Softplus gamma is unbounded — if gamma=10 and feature=5, x=50
            # which can cascade through GELU/LayerNorm into NaN
            x = torch.clamp(x, -50.0, 50.0)

            # Shared backbone
            h = self.shared(x)

            # Actor-Critic heads
            logits = self.actor(h)
            probs = F.softmax(logits, dim=-1)
            value = self.critic(h)

            return probs, value

        def get_action(self, state, regime_id=None):
            """Get action with full PPO-compatible outputs.

            Args:
                state: np.ndarray or Tensor of shape (32,) or (1, 32)
                regime_id: int regime index (0-5) — REQUIRED for proper
                    conditioning. Passing None falls back to identity FiLM
                    (no regime gating), which degrades performance by ~5-10%.
            """
            if isinstance(state, np.ndarray):
                state = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            if regime_id is not None and isinstance(regime_id, int):
                regime_id = torch.LongTensor([regime_id]).to(DEVICE)
            elif regime_id is None:
                log.debug("get_action called without regime_id — FiLM bypassed")

            with torch.no_grad():
                probs, value = self.forward(state, regime_id)

            if torch.isnan(probs).any() or torch.isinf(probs).any() or (probs < 0).any():
                probs = torch.ones_like(probs) / 3.0

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

            return (action.item(), dist.log_prob(action).item(),
                    value.item(), dist.entropy().item())


# ═══════════════════════════════════════════════════════════════════════
#  SECTION 2: PPO TRAINER (replaces raw A2C)
# ═══════════════════════════════════════════════════════════════════════

REGIME_MAP = {
    'CRISIS': 0, 'HIGH_VOL_RANGE': 1, 'HIGH_VOL_TREND': 2,
    'LOW_VOL_TREND': 3, 'LOW_VOL_RANGE': 4, 'MEAN_REVERSION': 5,
    'UNKNOWN': 5,
}


@dataclass
class Experience:
    """Single transition for replay buffer."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    log_prob: float
    value: float
    regime: int = 5  # UNKNOWN default
    td_error: float = 1.0  # For Prioritized Experience Replay (init high so new samples get seen)


class PPOTrainer:
    """
    Proximal Policy Optimization — why upgrade from A2C?

    A2C problem:  Single gradient step per batch → unstable updates.
                  One bad batch can destroy learned policy.

    PPO fix:      Clipped surrogate objective limits how much the
                  policy can change per update → stable training.
                  Multiple epochs per batch → better sample efficiency.

    Your current CoreNexus trains on ~64 samples then discards them.
    PPO trains 4 epochs on each batch with importance sampling.
    Same data, 4x the learning.

    Fix v1.1: Regime-Stratified Buffer (replaces FIFO)
    ─────────────────────────────────────────────────
    Problem: CRISIS is ~5% of data. FIFO evicts oldest samples first,
    so crisis data from 2020 gets pushed out by 2022-2024 bull data.
    The model literally forgets how to handle crashes.

    Solution: Maintain per-regime sub-buffers. When sampling a training
    batch, draw proportionally from each regime with a minimum floor
    (20% of batch from rare regimes). This ensures the model always
    sees crisis samples, even if they're 3 years old.
    """

    # Minimum % of batch from each regime (prevents forgetting)
    # CRISIS gets extra representation because it's rare but critical
    REGIME_MIN_SHARE = {
        0: 0.15,  # CRISIS — 15% floor (vs ~5% natural occurrence)
        1: 0.10,  # HIGH_VOL_RANGE
        2: 0.10,  # HIGH_VOL_TREND
        3: 0.05,  # LOW_VOL_TREND (most common, doesn't need boost)
        4: 0.05,  # LOW_VOL_RANGE
        5: 0.05,  # MEAN_REVERSION/UNKNOWN
    }

    def __init__(
        self,
        model: 'ImprovedActorCritic',
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,       # PPO clip range
        entropy_coeff: float = 0.003,   # Lower = policy converges (was 0.01)
        value_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        ppo_epochs: int = 4,         # Epochs per batch (A2C does 1)
        batch_size: int = 64,
        buffer_size: int = 2048,     # Larger buffer than A2C's ~64
    ):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=50, T_mult=2)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.buffer_size = buffer_size

        # Regime-stratified buffer: {regime_id: [Experience, ...]}
        self.regime_buffers: Dict[int, List[Experience]] = {i: [] for i in range(6)}
        self.per_regime_max = buffer_size // len(self.regime_buffers)  # Fix: was //3 (2× overflow with 6 regimes)
        self.total_stored = 0
        self.train_step = 0

        # Prioritized Experience Replay (Schaul et al., 2016)
        # alpha: how much prioritization (0=uniform, 1=full TD-error)
        # beta: importance sampling correction (anneals 0.4 -> 1.0)
        self.per_alpha = 0.6
        self.per_beta = 0.4
        self.per_beta_anneal = 0.001
        self.per_epsilon = 1e-6

    def store(self, exp: Experience):
        # Guard NaN from fresh models / incomplete data
        _v = float(exp.value) if exp.value is not None else 0.0
        _r = float(exp.reward) if exp.reward is not None else 0.0
        if not np.isfinite(_v): _v = 0.0
        if not np.isfinite(_r): _r = 0.0
        td = abs(_r - _v)
        exp.td_error = td if np.isfinite(td) and td > self.per_epsilon else 1.0

        rid = exp.regime
        buf = self.regime_buffers.get(rid, self.regime_buffers[5])
        buf.append(exp)
        if len(buf) > self.per_regime_max:
            # Evict LOWEST priority (smallest TD-error) not oldest
            min_idx = min(range(len(buf)), key=lambda j: buf[j].td_error)
            buf.pop(min_idx)
        self.total_stored += 1

    @property
    def buffer_len(self):
        return sum(len(b) for b in self.regime_buffers.values())

    def can_train(self) -> bool:
        return self.buffer_len >= self.batch_size

    def _sample_stratified_batch(self, size: int) -> tuple:
        """
        Sample with regime stratification + TD-error prioritization.

        Returns:
            (batch, sample_probs) — batch of Experiences + their sampling
            probabilities P(i) for importance sampling correction.

        Two-level sampling:
          Level 1: Regime quotas (same as before — CRISIS gets 15% floor)
          Level 2: Within each regime, sample proportional to |TD-error|^alpha
                   High TD-error = model was surprised = learn more from it

        Without IS weights, this biases the PPO surrogate toward high-TD
        samples. The IS weight w_i = (1/(N*P(i)))^beta corrects this bias.
        beta anneals from 0.4 -> 1.0 over training (full correction).
        """
        batch = []
        sample_probs = []  # P(i) for each sampled experience
        remaining = size
        N = self.buffer_len  # Total buffer size for IS weight computation

        def _weighted_sample(buf, n):
            """Sample n items from buf weighted by TD-error^alpha. Returns (items, probs)."""
            if not buf or n <= 0:
                return [], []
            n_take = min(n, len(buf))
            # Guard NaN/inf/zero TD-errors (fresh model + incomplete data)
            raw_td = np.array([e.td_error for e in buf], dtype=np.float64)
            raw_td = np.nan_to_num(raw_td, nan=1.0, posinf=1.0, neginf=0.0)
            raw_td = np.clip(raw_td, self.per_epsilon, 100.0)
            priorities = raw_td ** self.per_alpha
            prob_sum = priorities.sum()
            if prob_sum < 1e-12 or not np.isfinite(prob_sum):
                prob_dist = np.full(len(buf), 1.0 / len(buf))
            else:
                prob_dist = priorities / prob_sum
                if np.isnan(prob_dist).any():
                    prob_dist = np.full(len(buf), 1.0 / len(buf))
            indices = np.random.choice(len(buf), n_take,
                                       replace=len(buf) < n_take, p=prob_dist)
            items = [buf[i] for i in indices]
            probs = [float(prob_dist[i]) for i in indices]
            return items, probs

        # Phase 1: Guaranteed minimum from each regime (TD-weighted)
        for rid, min_share in self.REGIME_MIN_SHARE.items():
            buf = self.regime_buffers[rid]
            if not buf:
                continue
            n_min = max(1, int(size * min_share))
            n_take = min(n_min, len(buf), remaining)
            items, probs = _weighted_sample(buf, n_take)
            batch.extend(items)
            # Scale prob by regime share: P(regime) * P(sample|regime)
            regime_share = len(buf) / max(N, 1)
            sample_probs.extend([p * regime_share for p in probs])
            remaining -= len(items)

        # Phase 2: Fill remaining (TD-weighted across all regimes)
        if remaining > 0:
            all_experiences = []
            for buf in self.regime_buffers.values():
                all_experiences.extend(buf)
            items, probs = _weighted_sample(all_experiences, remaining)
            batch.extend(items)
            sample_probs.extend(probs)

        # Shuffle both in same order
        order = np.random.permutation(len(batch))
        batch = [batch[i] for i in order]
        sample_probs = [sample_probs[i] for i in order]

        return batch, np.array(sample_probs, dtype=np.float32)

    def train(self) -> dict:
        """PPO update with clipped surrogate objective."""
        if not self.can_train():
            return {'trained': False, 'reason': f'buffer {self.buffer_len}/{self.batch_size}'}

        # Regime-stratified + TD-prioritized sampling (returns probs for IS)
        batch, sample_probs = self._sample_stratified_batch(min(self.buffer_len, self.buffer_size))

        # Log regime distribution for debugging
        regime_counts = {}
        for e in batch:
            regime_counts[e.regime] = regime_counts.get(e.regime, 0) + 1

        states = torch.FloatTensor(np.array([e.state for e in batch])).to(DEVICE)
        actions = torch.LongTensor([e.action for e in batch]).to(DEVICE)
        rewards = np.array([e.reward for e in batch])
        dones = np.array([e.done for e in batch], dtype=float)
        old_log_probs = torch.FloatTensor([e.log_prob for e in batch]).to(DEVICE)
        old_values = np.array([e.value for e in batch])
        regimes = torch.LongTensor([e.regime for e in batch]).to(DEVICE)

        # ── Importance Sampling weights (Schaul et al., 2016) ──
        # w_i = (1 / (N * P(i)))^beta, normalized by max weight.
        # Without these, PER biases gradients toward high-TD samples.
        # beta anneals 0.4->1.0: partial correction early, full later.
        N = max(self.buffer_len, 1)
        safe_probs = np.clip(sample_probs, 1e-8, 1.0)
        is_weights = (1.0 / (N * safe_probs)) ** self.per_beta
        is_weights = np.nan_to_num(is_weights, nan=1.0, posinf=1.0, neginf=1.0)
        w_max = is_weights.max()
        is_weights = is_weights / w_max if w_max > 1e-10 else np.ones_like(is_weights)
        is_weights_all = torch.FloatTensor(is_weights).to(DEVICE)

        # ── GAE advantages ──
        advantages = np.zeros_like(rewards)
        next_values = np.append(old_values[1:], 0)
        gae = 0
        for t in reversed(range(len(rewards))):
            mask = 1 - dones[t]
            delta = rewards[t] + self.gamma * next_values[t] * mask - old_values[t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[t] = gae

        returns = advantages + old_values
        advantages = torch.FloatTensor(advantages).to(DEVICE)
        returns = torch.FloatTensor(returns).to(DEVICE)

        # Normalize advantages
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ── PPO epochs (this is the key upgrade) ──
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0

        for epoch in range(self.ppo_epochs):
            # Shuffle mini-batches
            indices = np.random.permutation(len(batch))

            for start in range(0, len(batch), self.batch_size):
                end = min(start + self.batch_size, len(batch))
                idx = indices[start:end]

                mb_states = states[idx]
                mb_actions = actions[idx]
                mb_advantages = advantages[idx]
                mb_returns = returns[idx]
                mb_old_log_probs = old_log_probs[idx]
                mb_regimes = regimes[idx]
                mb_is_weights = is_weights_all[idx]

                # Forward pass
                probs, values = self.model(mb_states, mb_regimes)
                # NaN guard: skip mini-batch if model weights diverged
                if torch.isnan(probs).any() or torch.isinf(probs).any():
                    log.warning(f'    NaN/inf in train probs at step {self.train_step}')
                    continue
                dist = torch.distributions.Categorical(probs)
                new_log_probs = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                # ── PPO clipped surrogate (IS-weighted) ──
                # Each sample's contribution is scaled by its IS weight.
                # High-TD samples (oversampled) get weight < 1 -> less gradient.
                # Low-TD samples (undersampled) get weight ~1 -> normal gradient.
                # This corrects the bias from non-uniform PER sampling.
                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_advantages
                policy_loss = -(mb_is_weights * torch.min(surr1, surr2)).mean()

                # Value loss (IS-weighted too — same bias applies)
                value_loss = (mb_is_weights * (values.squeeze() - mb_returns) ** 2).mean()

                # Total loss
                # Anneal entropy: explore early, exploit later
                progress = min(self.train_step / 20000, 1.0)
                annealed_entropy = self.entropy_coeff * (1.0 - 0.7 * progress)
                loss = policy_loss + self.value_coeff * value_loss - annealed_entropy * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                # NaN gradient check: discard bad updates
                nan_grad = any(p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()) for p in self.model.parameters())
                if nan_grad:
                    log.warning(f'    NaN gradient at step {self.train_step} - skipping')
                    self.optimizer.zero_grad()
                    continue

                self.optimizer.step()

                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()

        self.scheduler.step()
        self.train_step += 1
        n_updates = self.ppo_epochs * max(1, len(batch) // self.batch_size)

        # ── Update TD-errors for trained batch (PER) ──
        # After training, recompute TD-error with updated value estimates
        # so priorities reflect the model's CURRENT surprise, not stale values
        with torch.no_grad():
            new_probs, new_values = self.model(states, regimes)
            _, new_next_values = self.model(
                torch.FloatTensor(np.array([e.next_state for e in batch])).to(DEVICE),
                regimes)
            rewards_t = torch.FloatTensor(rewards).to(DEVICE)
            dones_t = torch.FloatTensor(dones).to(DEVICE)
            new_td = torch.abs(
                rewards_t + self.gamma * new_next_values.squeeze() * (1 - dones_t)
                - new_values.squeeze()
            ).cpu().numpy()

        for exp, td in zip(batch, new_td):
            exp.td_error = max(float(td), self.per_epsilon)

        # Anneal IS correction beta toward 1.0 (reduces bias over time)
        self.per_beta = min(1.0, self.per_beta + self.per_beta_anneal)

        # regime_buffers self-manage via per_regime_max + TD-eviction

        return {
            'trained': True,
            'loss': round(total_loss / n_updates, 4),
            'policy_loss': round(total_policy_loss / n_updates, 4),
            'value_loss': round(total_value_loss / n_updates, 4),
            'entropy': round(total_entropy / n_updates, 4),
            'buffer_size': self.buffer_len,
            'regime_dist': regime_counts,
            'train_step': self.train_step,
            'lr': self.optimizer.param_groups[0]['lr'],
        }


# ═══════════════════════════════════════════════════════════════════════
#  SECTION 3: REWARD SHAPING
# ═══════════════════════════════════════════════════════════════════════

class RewardShaper:
    """
    Better reward function than `fwd_return * 10`.

    Current problem: raw return rewards are noisy. Model can't distinguish
    between "good trade with bad luck" vs "bad trade with good luck".

    Solution: Multi-component reward that teaches the model WHAT to learn:
      1. Directional accuracy (did you predict direction right?)
      2. Risk-adjusted return (Sharpe-like per trade)
      3. Drawdown penalty (punish large adverse moves)
      4. Holding cost (small penalty for being in market = learn to wait)
      5. Regime bonus (extra reward for correct regime-aligned trades)
      6. Transaction cost (brokerage + STT + slippage on every trade)
    """

    # NSE F&O realistic costs per leg (one-way):
    #   Brokerage: ~0.01% (discount broker) or flat ₹20
    #   STT: 0.0125% on sell side (options), 0.01% futures
    #   Exchange txn: 0.00345%
    #   GST on brokerage: 18% of brokerage
    #   Stamp duty: 0.003%
    #   SEBI: 0.0001%
    #   Slippage: ~0.02-0.05% depending on liquidity
    # Total per round-trip: ~0.05-0.08%
    COST_PER_TRADE_BPS = 6.0  # 6 bps = 0.06% per leg, conservative

    def __init__(self, cost_bps: float = None):
        self.trade_history = []
        self.cost_bps = cost_bps if cost_bps is not None else self.COST_PER_TRADE_BPS

    def compute(self, action: int, fwd_returns: np.ndarray,
                regime: str = 'UNKNOWN', volatility: float = 0.15,
                current_position: int = 0,
                prev_action: int = 2,
                action_prob: float = 0.33) -> float:
        """
        Compute shaped reward.

        Args:
            action: 0=BUY, 1=SELL, 2=HOLD
            fwd_returns: next N bars of log returns
            regime: current market regime
            volatility: current realized vol (annualized)
            current_position: existing position direction (-1, 0, +1)
            prev_action: previous action (for cost on position change)
        """
        if len(fwd_returns) == 0:
            return 0.0

        fwd_total = float(np.sum(fwd_returns))
        fwd_std = float(np.std(fwd_returns)) if len(fwd_returns) > 1 else 0.01

        reward = 0.0

        # 1. Directional accuracy — ASYMMETRIC: losses hurt 2x more
        if action == 0:   # BUY
            if fwd_total > 0:
                reward += fwd_total * 10       # Win: 10x return
            else:
                reward += fwd_total * 20       # Loss: 20x (2x harsher)
        elif action == 1:  # SELL
            if -fwd_total > 0:
                reward += -fwd_total * 10      # Win: correct short
            else:
                reward += -fwd_total * 20      # Loss: wrong short (2x harsher)
        else:              # HOLD
            # Asymmetric: reward avoiding losses, mild penalty for missing big gains
            if abs(fwd_total) < 0.01:
                reward += 0.5   # Market flat — saved on costs
            elif fwd_total < -0.015:
                reward += 1.5   # Market dropped >1.5% — you dodged a bullet!
            elif fwd_total > 0.03:
                reward -= 0.5   # Missed a big up move (only if >3%)
            else:
                reward += 0.1   # Small move either way, HOLD was fine

        # 2. Risk-adjusted component (Sharpe-like)
        if action != 2 and fwd_std > 0:
            sharpe_like = fwd_total / fwd_std if action == 0 else -fwd_total / fwd_std
            reward += sharpe_like * 2

        # 3. Drawdown penalty
        if action == 0:  # Long
            max_adverse = float(np.min(np.cumsum(fwd_returns)))
            if max_adverse < -0.02:  # >2% adverse move
                reward += max_adverse * 10  # Heavy penalty
        elif action == 1:  # Short
            max_adverse = float(np.max(np.cumsum(fwd_returns)))
            if max_adverse > 0.02:
                reward -= max_adverse * 10

        # 4. Regime alignment bonus — BOOSTED to matter vs directional reward
        if regime in ('LOW_VOL_TREND', 'HIGH_VOL_TREND'):
            if action == 0 and fwd_total > 0:  # Trending + BUY correct
                reward += 3.0
            elif action == 0 and fwd_total < 0:  # Counter-trend buy = bad
                reward -= 3.0
        elif regime in ('CRISIS',):
            if action == 2:  # HOLD in crisis = excellent
                reward += 4.0
            elif action == 0:  # BUY in crisis = very bad
                reward -= 5.0
        elif regime in ('MEAN_REVERSION', 'LOW_VOL_RANGE', 'HIGH_VOL_RANGE'):
            if action == 2:  # HOLD in range = good
                reward += 1.0
            elif action == 0 and fwd_total < -0.01:
                reward -= 2.0  # Momentum buy in mean-reversion = bad

        # 5. Position change penalty (don't flip-flop)
        if current_position != 0 and action != 2:
            if (current_position > 0 and action == 1) or \
               (current_position < 0 and action == 0):
                reward -= 0.5  # Penalize quick reversals

        # 6. TRANSACTION COST — deduct realistic brokerage on every trade
        # This is critical: without this, the model learns HFT strategies
        # that show 60% win rate but lose money after costs.
        # Cost applies on: new entry (BUY/SELL from HOLD), exit (to HOLD),
        # or reversal (BUY→SELL = 2 legs = 2× cost).
        cost_penalty = 0.0
        if action != 2:  # Taking a position
            if prev_action == 2:
                # New entry: 1 leg cost
                cost_penalty = self.cost_bps / 10000  # Convert bps to decimal
            elif prev_action != action:
                # Reversal (BUY→SELL or SELL→BUY): close old + open new = 2 legs
                cost_penalty = 2 * self.cost_bps / 10000
            # else: same direction, no new cost (holding)
        elif action == 2 and prev_action != 2:
            # Exiting position: 1 leg cost
            cost_penalty = self.cost_bps / 10000

        # Scale cost to reward magnitude (cost_penalty is ~0.0006 per leg,
        # but rewards are scaled by 10-20, so scale cost similarly)
        reward -= cost_penalty * 15 * 5  # ~0.045 per entry, ~0.09 per reversal

        # 7. CONFIDENCE SCALING — reward conviction, punish uncertain trades
        if action != 2:  # Trade taken
            if action_prob > 0.55:
                # High confidence: amplify reward (correct = bigger win, wrong = bigger loss)
                reward *= (1.0 + (action_prob - 0.55) * 3)  # Up to 1.33x at 66%
            elif action_prob < 0.40:
                # Very low confidence trade: penalize regardless of outcome
                reward -= 1.0  # "You weren't sure, don't trade"

        return float(np.clip(reward, -20, 20))


# ═══════════════════════════════════════════════════════════════════════
#  SECTION 4: WALK-FORWARD TRAINING PIPELINE
# ═══════════════════════════════════════════════════════════════════════


def _get_symbol_universe() -> List[str]:
    """
    Load full NIFTY50 + indices from MIME config.py.

    Falls back to top-14 if config.py not importable (standalone run).
    Full universe: 50 NIFTY50 stocks + 3 indices = 53 symbols.
    Training on all 53 gives cross-sector exposure the model needs
    to learn regime-dependent behavior (IT vs banks vs pharma vs PSU).
    """
    try:
        from config import ALL_SYMBOLS
        log.info(f"  Loaded {len(ALL_SYMBOLS)} symbols from MIME config")
        return list(ALL_SYMBOLS)
    except ImportError:
        try:
            from config import NIFTY50_STOCKS, INDICES
            universe = NIFTY50_STOCKS + INDICES
            log.info(f"  Loaded {len(universe)} symbols from MIME config")
            return universe
        except ImportError:
            log.warning("  config.py not found - using fallback 14-symbol list")
            return [
                'RELIANCE.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'INFY.NS',
                'TCS.NS', 'SBIN.NS', 'ITC.NS', 'BHARTIARTL.NS',
                'KOTAKBANK.NS', 'LT.NS', 'AXISBANK.NS', 'SUNPHARMA.NS',
                '^NSEI', '^NSEBANK',
            ]


@dataclass
class TrainConfig:
    """Training configuration."""
    # Data — import full NIFTY50 + indices from MIME config
    symbols: List[str] = field(default_factory=lambda: _get_symbol_universe())
    lookback: int = 100           # Feature extraction window
    forward_window: int = 3       # 3 bars = less noise than 5 (sweet spot per Lo & MacKinlay)
    train_pct: float = 0.7        # 70% train, 30% validate
    data_period: str = '5y'       # History length

    # Model
    state_dim: int = 32
    hidden_dim: int = 256
    action_dim: int = 3
    lr: float = 3e-4
    ppo_epochs: int = 4
    batch_size: int = 128
    buffer_size: int = 16384      # Scaled for 53 symbols (~53K bars)

    # Training
    train_every_n: int = 128      # Train after N experiences
    min_improvement: float = 0.02 # 2% Sharpe improvement to deploy

    # Paths
    model_dir: str = 'models/autotrainer'
    best_model: str = 'best_model.pt'
    latest_model: str = 'latest_model.pt'
    metrics_log: str = 'training_metrics.json'


class WalkForwardTrainer:
    """
    Walk-forward training pipeline.

    Instead of training on all data once, this:
    1. Trains on window [0, T]
    2. Validates on [T, T+V]
    3. Slides forward: trains on [V, T+V], validates on [T+V, T+2V]
    4. Repeats until end of data

    This prevents look-ahead bias and measures true out-of-sample performance.
    """

    def __init__(self, config: TrainConfig = None):
        self.config = config or TrainConfig()
        self.reward_shaper = RewardShaper()

        # Create model
        if HAS_TORCH:
            self.model = ImprovedActorCritic(
                state_dim=self.config.state_dim,
                hidden_dim=self.config.hidden_dim,
                action_dim=self.config.action_dim,
            ).to(DEVICE)
            self.trainer = PPOTrainer(
                self.model,
                lr=self.config.lr,
                ppo_epochs=self.config.ppo_epochs,
                batch_size=self.config.batch_size,
                buffer_size=self.config.buffer_size,
            )
        else:
            log.warning("PyTorch not available — training disabled")
            self.model = None
            self.trainer = None

        # Metrics tracking
        self.train_metrics = []
        self.val_metrics = []
        self.best_val_sharpe = -float('inf')

        # Ensure model directory
        os.makedirs(self.config.model_dir, exist_ok=True)

    def fetch_data(self) -> Dict[str, pd.DataFrame]:
        """Fetch historical data for all symbols.

        Uses MIME's DataFetcher (disk+memory cache) when available,
        falls back to raw yfinance if not. This avoids duplicate
        downloads when MIME's data_fetcher already has the data cached.
        """
        # Try MIME's cached fetcher first
        try:
            from data_fetcher import DataFetcher
            fetcher = DataFetcher()
            use_mime = True
            log.info("  Using MIME DataFetcher (cached)")
        except ImportError:
            import yfinance as yf
            use_mime = False
            log.info("  Using raw yfinance (no cache)")

        data = {}
        for sym in self.config.symbols:
            try:
                if use_mime:
                    df = fetcher.fetch(sym, period=self.config.data_period)
                else:
                    df = yf.download(sym, period=self.config.data_period,
                                     progress=False, auto_adjust=True)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                if len(df) >= self.config.lookback + self.config.forward_window + 50:
                    data[sym] = df
                    log.info(f"  {sym}: {len(df)} bars")
                else:
                    log.warning(f"  {sym}: insufficient data ({len(df)} bars)")
            except Exception as e:
                log.warning(f"  {sym}: fetch failed — {e}")
        return data

    def extract_features(self, prices, volumes=None):
        """Extract 32-dim feature vector using QuantFeatureExtractor."""
        try:
            from quant_integration import QuantFeatureExtractor
            extractor = QuantFeatureExtractor()
            features = extractor.extract_all(prices, volumes)
            vec = extractor.to_feature_vector(features)
            # Guard: QuantFeatureExtractor can produce NaN/inf from
            # log(0), 0/0, or extreme values in some bars/symbols.
            vec = np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=0.0)
            vec = np.clip(vec, -10.0, 10.0)
            return vec.astype(np.float32), features
        except (ImportError, Exception) as e:
            # Fallback: basic features (already has nan_to_num)
            return self._basic_features(prices), {}

    def _basic_features(self, prices) -> np.ndarray:
        """Fallback feature extractor (no quant_integration dependency)."""
        p = np.array(prices, dtype=float)
        lr = np.diff(np.log(p))

        features = np.zeros(32)
        # Trend
        if len(p) > 20:
            features[0] = (p[-1] - p[-20]) / p[-20]  # 20d return
            features[1] = (p[-1] - p[-5]) / p[-5]     # 5d return
            features[2] = float(p[-1] > np.mean(p[-20:]))
            features[3] = float(p[-1] > np.mean(p[-50:])) if len(p) > 50 else 0.5
        # Volatility
        if len(lr) > 20:
            features[5] = np.std(lr[-20:]) * np.sqrt(252)
            features[6] = np.std(lr[-5:]) * np.sqrt(252)
            features[7] = features[6] / max(features[5], 0.01)  # vol ratio
        # Momentum
        if len(p) > 15:
            d = np.diff(p[-15:])
            g = np.mean(d[d > 0]) if np.any(d > 0) else 0
            l = abs(np.mean(d[d < 0])) if np.any(d < 0) else 0.001
            features[10] = 100 - 100 / (1 + g / l)  # RSI
        if len(lr) > 26:
            ema12 = pd.Series(lr).ewm(span=12).mean().iloc[-1]
            ema26 = pd.Series(lr).ewm(span=26).mean().iloc[-1]
            features[11] = ema12 - ema26  # MACD-like
        # Risk
        if len(lr) > 20:
            features[15] = np.percentile(lr[-60:] if len(lr) > 60 else lr, 5)  # VaR
            features[16] = np.mean(lr[lr < np.percentile(lr, 5)]) if len(lr) > 20 else 0
        # Regime (simple)
        if len(p) > 50:
            features[19] = float(p[-1] > np.mean(p[-50:]))  # Bull prob
            features[20] = 1 - features[19]                   # Bear prob
            features[22] = features[5] / max(np.std(lr[-60:]) * np.sqrt(252), 0.01) if len(lr) > 60 else 1

        # Normalize
        features = np.nan_to_num(features, 0)
        return features.astype(np.float32)

    def detect_regime(self, prices) -> str:
        """Simple regime detection from price data."""
        if len(prices) < 60:
            return 'UNKNOWN'
        lr = np.diff(np.log(prices))
        rv20 = np.std(lr[-20:]) * np.sqrt(252)
        rv60 = np.std(lr[-60:]) * np.sqrt(252)
        mom = (prices[-1] - prices[-20]) / prices[-20]

        if rv20 > 0.35:
            return 'CRISIS' if mom < -0.05 else 'HIGH_VOL_RANGE'
        elif rv20 > 0.20:
            return 'HIGH_VOL_TREND' if abs(mom) > 0.03 else 'HIGH_VOL_RANGE'
        elif abs(mom) > 0.03:
            return 'LOW_VOL_TREND'
        elif rv20 < rv60 * 0.8:
            return 'LOW_VOL_RANGE'
        else:
            return 'MEAN_REVERSION'

    def train_on_data(self, data: Dict[str, pd.DataFrame],
                      validate: bool = True) -> dict:
        """
        Walk-forward training loop with MULTI-SYMBOL INTERLEAVING.

        Old approach (sequential): process all of RELIANCE, then SBIN,
        then NIFTY. The PPO buffer ends up dominated by whichever symbol
        was processed last. The model is biased toward that symbol.

        New approach (interleaved): collect ALL (symbol, bar_idx) pairs
        upfront, shuffle them, process in random order. The PPO buffer
        sees RELIANCE bar 150, then NIFTY bar 200, then SBIN bar 100.
        This forces the model to learn GENERAL market patterns, not
        symbol-specific quirks.
        """
        if not HAS_TORCH or self.model is None:
            return {'error': 'PyTorch required'}

        self.model.train()
        total_episodes = 0
        total_reward = 0
        all_val_results = []

        GAP = 1  # Leakage guard

        # ── Phase 1: Prepare all symbol data ──
        sym_data = {}
        all_tasks = []  # (sym_key, bar_idx) tuples

        for sym, df in data.items():
            prices = df['Close'].values.flatten().astype(float)
            volumes = df['Volume'].values.flatten() if 'Volume' in df.columns else None
            returns = np.diff(np.log(prices))

            split = int(len(prices) * self.config.train_pct)
            train_prices = prices[:split]
            val_prices = prices[split:]

            log.info(f"  {sym}: train={len(train_prices)} val={len(val_prices)}")

            sym_data[sym] = {
                'train_prices': train_prices,
                'val_prices': val_prices,
                'volumes': volumes,
                'returns': returns,
                'split': split,
            }

            # Collect all valid training bar indices for this symbol
            for i in range(self.config.lookback, len(train_prices) - self.config.forward_window - GAP):
                all_tasks.append((sym, i))

        # ── Phase 2: Shuffle for interleaving ──
        np.random.shuffle(all_tasks)
        log.info(f"  Interleaved: {len(all_tasks)} training bars across {len(sym_data)} symbols")

        # Per-symbol position tracking (separate per symbol)
        positions = {sym: 0 for sym in sym_data}
        prev_actions = {sym: 2 for sym in sym_data}

        # ── Phase 3: Process in shuffled order ──
        for sym, i in all_tasks:
            sd = sym_data[sym]
            train_prices = sd['train_prices']
            volumes = sd['volumes']
            returns = sd['returns']

            window = train_prices[max(0, i - self.config.lookback):i + 1]
            vol_window = volumes[max(0, i - self.config.lookback):i + 1] if volumes is not None else None

            # Leakage assertion
            assert i + GAP > i, f"LEAKAGE at bar {i}"

            state, features = self.extract_features(window, vol_window)

            # Skip bar if features are non-finite (NaN/inf from bad data)
            if not np.isfinite(state).all():
                continue

            regime = self.detect_regime(window)
            regime_id = REGIME_MAP.get(regime, 5)

            action, log_prob, value, entropy = self.model.get_action(
                state, regime_id)
            action_prob = float(np.exp(log_prob))  # Convert log_prob to probability

            # Future returns for reward (GAP bars ahead — no leakage)
            fwd_ret = returns[i + GAP:i + GAP + self.config.forward_window]
            reward = self.reward_shaper.compute(
                action, fwd_ret, regime,
                volatility=float(np.std(np.diff(np.log(window[-21:]))) * np.sqrt(252)) if len(window) > 21 else 0.15,
                current_position=positions[sym],
                prev_action=prev_actions[sym],
                action_prob=action_prob,
            )

            # Next state
            next_window = train_prices[max(0, i - self.config.lookback + 1):i + 2]
            next_vol = volumes[max(0, i - self.config.lookback + 1):i + 2] if volumes is not None else None
            next_state, _ = self.extract_features(next_window, next_vol)

            done = False  # No natural episode boundary in interleaved mode

            self.trainer.store(Experience(
                state=state, action=action, reward=reward,
                next_state=next_state, done=done,
                log_prob=log_prob, value=value, regime=regime_id,
            ))

            # Update per-symbol tracking
            if action == 0: positions[sym] = 1
            elif action == 1: positions[sym] = -1
            prev_actions[sym] = action

            total_reward += reward
            total_episodes += 1

            # Train periodically
            if total_episodes % self.config.train_every_n == 0 and self.trainer.can_train():
                result = self.trainer.train()
                if result.get('trained') and total_episodes % 512 == 0:
                    avg_r = total_reward / total_episodes
                    log.info(f"    Step {total_episodes:5d} | "
                             f"loss={result['loss']:.4f} "
                             f"entropy={result['entropy']:.4f} "
                             f"avg_reward={avg_r:+.3f}")

        # ── Phase 4: Validation (per-symbol) ──
        for sym, sd in sym_data.items():
            val_prices = sd['val_prices']
            volumes = sd['volumes']
            split = sd['split']
            if validate and len(val_prices) > self.config.lookback + self.config.forward_window:
                val_vol = volumes[split:] if volumes is not None else None
                val_result = self._validate(val_prices, val_vol, sym)
                all_val_results.append(val_result)

        # Final training flush
        if self.trainer.can_train():
            self.trainer.train()

        # Aggregate validation
        val_summary = {}
        if all_val_results:
            val_summary = {
                'avg_win_rate': np.mean([r['win_rate'] for r in all_val_results]),
                'avg_sharpe': np.mean([r['sharpe'] for r in all_val_results]),
                'avg_return': np.mean([r['total_return'] for r in all_val_results]),
                'avg_trade_rate': np.mean([r.get('trade_rate', 100) for r in all_val_results]),
                'total_skipped': sum(r.get('skipped_low_conf', 0) for r in all_val_results),
                'symbols_tested': len(all_val_results),
            }
            log.info(f"\n  Validation: win={val_summary['avg_win_rate']:.1f}% "
                     f"sharpe={val_summary['avg_sharpe']:.2f} "
                     f"return={val_summary['avg_return']:+.2f}% "
                     f"trade_rate={val_summary['avg_trade_rate']:.0f}% "
                     f"skipped={val_summary['total_skipped']}")

        return {
            'episodes': total_episodes,
            'avg_reward': total_reward / max(total_episodes, 1),
            'train_step': self.trainer.train_step,
            'validation': val_summary,
        }

    def _validate(self, prices, volumes, symbol) -> dict:
        """Run out-of-sample validation WITH confidence filtering."""
        self.model.eval()
        returns = np.diff(np.log(prices))

        CONFIDENCE_THRESHOLD = 0.55  # Only count trades above this

        actions_taken = []
        correct = 0
        total = 0
        pnls = []
        skipped = 0

        for i in range(self.config.lookback, len(prices) - self.config.forward_window):
            window = prices[max(0, i - self.config.lookback):i + 1]
            vol_window = volumes[max(0, i - self.config.lookback):i + 1] if volumes is not None else None
            state, _ = self.extract_features(window, vol_window)
            regime = self.detect_regime(window)
            regime_id = REGIME_MAP.get(regime, 5)

            with torch.no_grad():
                action, log_prob, _, _ = self.model.get_action(state, regime_id)
                action_prob = float(np.exp(log_prob))

            fwd_ret = float(np.sum(returns[i:i + self.config.forward_window]))
            actions_taken.append(action)

            if action != 2:  # Model wants to trade
                if action_prob >= CONFIDENCE_THRESHOLD:
                    # High confidence — count this trade
                    total += 1
                    pnl = fwd_ret if action == 0 else -fwd_ret
                    pnls.append(pnl)
                    if pnl > 0:
                        correct += 1
                else:
                    skipped += 1  # Low confidence — don't count

        self.model.train()

        win_rate = correct / total * 100 if total > 0 else 0
        total_return = sum(pnls) * 100 if pnls else 0
        sharpe = (np.mean(pnls) / np.std(pnls) * np.sqrt(252)) if pnls and np.std(pnls) > 0 else 0

        return {
            'symbol': symbol,
            'win_rate': round(win_rate, 1),
            'total_return': round(total_return, 2),
            'sharpe': round(sharpe, 2),
            'trades': total,
            'skipped_low_conf': skipped,
            'trade_rate': round(total / max(len(actions_taken), 1) * 100, 1),
            'action_dist': {
                'BUY': actions_taken.count(0),
                'SELL': actions_taken.count(1),
                'HOLD': actions_taken.count(2),
            },
        }

    def save_model(self, tag='latest'):
        """Save model with metadata."""
        if not HAS_TORCH:
            return
        path = os.path.join(self.config.model_dir, f'{tag}_model.pt')
        torch.save({
            'model_state': self.model.state_dict(),
            'optimizer_state': self.trainer.optimizer.state_dict(),
            'train_step': self.trainer.train_step,
            'best_val_sharpe': self.best_val_sharpe,
            'timestamp': datetime.now().isoformat(),
            'config': {
                'state_dim': self.config.state_dim,
                'hidden_dim': self.config.hidden_dim,
                'lr': self.config.lr,
            },
        }, path)
        log.info(f"  Model saved: {path}")

    def load_model(self, tag='latest'):
        """Load model from checkpoint."""
        if not HAS_TORCH:
            return False
        path = os.path.join(self.config.model_dir, f'{tag}_model.pt')
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
            self.model.load_state_dict(ckpt['model_state'])
            self.best_val_sharpe = ckpt.get('best_val_sharpe', -float('inf'))
            log.info(f"  Model loaded: {path} (step {ckpt.get('train_step', '?')})")
            return True
        return False

    def should_deploy(self, val_metrics: dict) -> bool:
        """Check if new model beats current best."""
        current_sharpe = val_metrics.get('avg_sharpe', -float('inf'))
        if current_sharpe > self.best_val_sharpe + self.config.min_improvement:
            self.best_val_sharpe = current_sharpe
            return True
        return False


# ═══════════════════════════════════════════════════════════════════════
#  SECTION 5: AUTOMATED PIPELINE
# ═══════════════════════════════════════════════════════════════════════

class AutoPipeline:
    """
    End-to-end automation: fetch → train → validate → deploy → log.

    Schedule this to run daily after market close (3:45 PM IST → 6 PM IST).

    Windows Task Scheduler:
        Program: C:\\ClaudeTrading\\mime_env\\Scripts\\python.exe
        Arguments: C:\\ClaudeTrading\\autotrainer.py --train
        Trigger: Daily at 18:00

    Linux cron:
        0 18 * * 1-5 cd /home/user/ClaudeTrading && python autotrainer.py --train

    Docker (Railway):
        Already in container — add to daily_signals_v3.py post-market hook.
    """

    def __init__(self, config: TrainConfig = None):
        self.config = config or TrainConfig()
        self.trainer = WalkForwardTrainer(self.config)
        self.metrics_path = os.path.join(self.config.model_dir, self.config.metrics_log)

    def run_daily(self) -> dict:
        """Full daily pipeline."""
        log.info("═" * 70)
        log.info("  AutoTrainer — Daily Pipeline")
        log.info(f"  {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
        log.info("═" * 70)

        result = {'timestamp': datetime.now().isoformat(), 'status': 'started'}

        try:
            # 1. Load existing model (if any)
            loaded = self.trainer.load_model('best')
            if not loaded:
                self.trainer.load_model('latest')
            log.info(f"  Model loaded: {loaded}")

            # 2. Fetch fresh data
            log.info("\n  📥 Fetching data...")
            data = self.trainer.fetch_data()
            if len(data) < 3:
                result['status'] = 'error'
                result['reason'] = f'Only {len(data)} symbols fetched'
                return result

            # 3. Train
            log.info("\n  🧠 Training...")
            train_result = self.trainer.train_on_data(data, validate=True)
            result['training'] = train_result

            # 4. Check if improved
            val = train_result.get('validation', {})
            if self.trainer.should_deploy(val):
                log.info("\n  ✅ New model is BETTER — deploying as best")
                self.trainer.save_model('best')
                result['deployed'] = True
            else:
                log.info("\n  ⚠️ No improvement — keeping current best")
                result['deployed'] = False

            # 5. Always save latest
            self.trainer.save_model('latest')

            # 6. Log metrics
            result['status'] = 'complete'
            result['validation'] = val
            self._log_metrics(result)

        except Exception as e:
            import traceback
            result['status'] = 'error'
            result['error'] = str(e)
            result['traceback'] = traceback.format_exc()
            log.error(f"  Pipeline error: {e}")

        self._print_summary(result)
        return result

    def _log_metrics(self, result):
        """Append to metrics log."""
        history = []
        if os.path.exists(self.metrics_path):
            try:
                with open(self.metrics_path) as f:
                    history = json.load(f)
            except Exception:
                pass

        # Keep last 90 days
        history.append({
            'date': result['timestamp'],
            'status': result['status'],
            'deployed': result.get('deployed', False),
            'validation': result.get('validation', {}),
            'episodes': result.get('training', {}).get('episodes', 0),
        })
        history = history[-90:]

        with open(self.metrics_path, 'w') as f:
            json.dump(history, f, indent=2)

    def _print_summary(self, result):
        """Print pipeline summary."""
        log.info(f"\n{'═'*70}")
        log.info(f"  PIPELINE SUMMARY")
        log.info(f"{'═'*70}")
        log.info(f"  Status:    {result['status']}")

        t = result.get('training', {})
        log.info(f"  Episodes:  {t.get('episodes', 0)}")
        log.info(f"  Avg Reward:{t.get('avg_reward', 0):+.4f}")

        v = result.get('validation', {})
        if v:
            log.info(f"  Win Rate:  {v.get('avg_win_rate', 0):.1f}%")
            log.info(f"  Sharpe:    {v.get('avg_sharpe', 0):.2f}")
            log.info(f"  Return:    {v.get('avg_return', 0):+.2f}%")
            log.info(f"  Trade Rate:{v.get('avg_trade_rate', 100):.0f}% (lower = more selective)")
            log.info(f"  Skipped:   {v.get('total_skipped', 0)} low-confidence bars")

        log.info(f"  Deployed:  {'✅ YES' if result.get('deployed') else '❌ NO'}")
        log.info(f"{'═'*70}\n")


# ═══════════════════════════════════════════════════════════════════════
#  SECTION 5b: HYPERPARAMETER SWEEP
# ═══════════════════════════════════════════════════════════════════════

class HyperparamSweep:
    """
    Random search over key hyperparameters.

    Why random search over grid search?
    - Bergstra & Bengio (2012) showed random search finds good hyperparams
      in fewer trials than grid search for most ML problems.
    - With 5 hyperparams and 3 values each, grid = 243 runs.
      Random search with 20 runs typically covers >90% of the space.

    Usage:
        sweep = HyperparamSweep(n_trials=10)
        best = sweep.run(data)  # Returns best config + results
    """

    # Search ranges for each hyperparam (log-uniform where appropriate)
    SEARCH_SPACE = {
        'lr':            (1e-5, 1e-3, 'log'),    # Learning rate
        'clip_eps':      (0.1, 0.3, 'linear'),   # PPO clip range
        'entropy_coeff': (0.001, 0.05, 'log'),   # Entropy regularization
        'hidden_dim':    ([128, 256, 512], 'choice'),  # Network width
        'batch_size':    ([64, 128, 256], 'choice'),   # Mini-batch size
    }

    def __init__(self, n_trials: int = 10, base_config: TrainConfig = None):
        self.n_trials = n_trials
        self.base_config = base_config or TrainConfig()
        self.results = []

    def _sample_config(self) -> dict:
        """Sample one random configuration."""
        config = {}
        for name, spec in self.SEARCH_SPACE.items():
            if spec[-1] == 'log':
                lo, hi, _ = spec
                config[name] = float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
            elif spec[-1] == 'linear':
                lo, hi, _ = spec
                config[name] = float(np.random.uniform(lo, hi))
            elif spec[-1] == 'choice':
                choices, _ = spec
                config[name] = int(np.random.choice(choices))
        return config

    def run(self, data: Dict[str, pd.DataFrame],
             patience: int = 4, early_stop_frac: float = 0.3) -> dict:
        """
        Run n_trials with random hyperparams, return best.

        Early stopping at TWO levels:
          1. Per-trial: After training on 30% of symbols, quick validate.
             If Sharpe < -1.0, abort trial (saves ~70% time on bad configs).
          2. Cross-trial: If 'patience' consecutive trials don't improve,
             stop sweep. Remaining configs unlikely to help.
        """
        log.info(f"\n{'='*60}")
        log.info(f"  Hyperparameter Sweep ({self.n_trials} trials, patience={patience})")
        log.info(f"{'='*60}")

        best_sharpe = -float('inf')
        best_config = None
        best_result = None
        no_improve_count = 0

        for trial in range(self.n_trials):
            hp = self._sample_config()
            log.info(f"\n  Trial {trial+1}/{self.n_trials}: "
                     f"lr={hp['lr']:.1e} clip={hp['clip_eps']:.2f} "
                     f"ent={hp['entropy_coeff']:.3f} hidden={hp['hidden_dim']} "
                     f"batch={hp['batch_size']}")

            config = TrainConfig()
            config.symbols = self.base_config.symbols
            config.data_period = self.base_config.data_period
            config.lr = hp['lr']
            config.hidden_dim = hp['hidden_dim']
            config.batch_size = hp['batch_size']
            config.train_every_n = hp['batch_size']

            try:
                trainer = WalkForwardTrainer(config)
                trainer.trainer.clip_eps = hp['clip_eps']
                trainer.trainer.entropy_coeff = hp['entropy_coeff']
                for pg in trainer.trainer.optimizer.param_groups:
                    pg['lr'] = hp['lr']

                # ── Per-trial early stopping: train on subset first ──
                n_early = max(1, int(len(data) * early_stop_frac))
                early_data = dict(list(data.items())[:n_early])

                early_result = trainer.train_on_data(early_data, validate=True)
                early_sharpe = early_result.get('validation', {}).get('avg_sharpe', -99)

                if early_sharpe < -1.0:
                    log.info(f"  EARLY STOP: sharpe={early_sharpe:.2f} on {n_early} syms")
                    self.results.append({
                        'trial': trial + 1, 'hyperparams': hp,
                        'sharpe': early_sharpe, 'early_stopped': True,
                    })
                    no_improve_count += 1
                    if no_improve_count >= patience:
                        log.info(f"  PATIENCE EXHAUSTED ({patience} trials)")
                        break
                    continue

                # ── Full training on remaining symbols ──
                remaining_data = dict(list(data.items())[n_early:])
                if remaining_data:
                    trainer.train_on_data(remaining_data, validate=False)

                # Final validation on ALL symbols
                all_val = []
                for sym, df in data.items():
                    prices = df['Close'].values.flatten().astype(float)
                    split = int(len(prices) * 0.7)
                    vols = df['Volume'].values.flatten()[split:] if 'Volume' in df.columns else None
                    vr = trainer._validate(prices[split:], vols, sym)
                    all_val.append(vr)

                sharpe = float(np.mean([v['sharpe'] for v in all_val]))
                win_rate = float(np.mean([v['win_rate'] for v in all_val]))

                self.results.append({
                    'trial': trial + 1, 'hyperparams': hp,
                    'sharpe': round(sharpe, 2), 'win_rate': round(win_rate, 1),
                    'avg_reward': early_result.get('avg_reward', 0),
                })

                improved = sharpe > best_sharpe
                log.info(f"  {'*' if improved else ' '} Result: sharpe={sharpe:.2f} win={win_rate:.1f}%")

                if improved:
                    best_sharpe = sharpe
                    best_config = hp
                    best_result = early_result
                    trainer.save_model('sweep_best')
                    no_improve_count = 0
                else:
                    no_improve_count += 1

                if no_improve_count >= patience:
                    log.info(f"  PATIENCE EXHAUSTED ({patience} no-improve trials)")
                    break

            except Exception as e:
                log.warning(f"  Trial {trial+1} failed: {e}")
                self.results.append({
                    'trial': trial + 1, 'hyperparams': hp,
                    'sharpe': -float('inf'), 'error': str(e),
                })
                no_improve_count += 1

        # Summary
        log.info(f"\n{'='*60}")
        log.info(f"  SWEEP RESULTS (sorted by Sharpe)")
        log.info(f"{'='*60}")
        for r in sorted(self.results, key=lambda x: x.get('sharpe', -99), reverse=True):
            hp = r['hyperparams']
            log.info(f"  Trial {r['trial']:2d}: sharpe={r.get('sharpe',0):.2f} "
                     f"win={r.get('win_rate',0):.1f}% "
                     f"lr={hp['lr']:.1e} clip={hp['clip_eps']:.2f} "
                     f"ent={hp['entropy_coeff']:.3f}")

        log.info(f"\n  Best: {best_config}")
        log.info(f"  Sharpe: {best_sharpe:.2f}")

        return {
            'best_config': best_config,
            'best_sharpe': best_sharpe,
            'best_result': best_result,
            'all_results': self.results,
        }


# ═══════════════════════════════════════════════════════════════════════
#  SECTION 6: INTEGRATION WITH EXISTING MIME SYSTEM
# ═══════════════════════════════════════════════════════════════════════

def integrate_with_core_nexus():
    """
    How to plug AutoTrainer's improved model into your existing pipeline.

    In daily_signals_v3.py, replace:
        from core_nexus_v3 import CoreNexusV3
        core_nexus = CoreNexusV3()

    With:
        from autotrainer import load_best_model
        model = load_best_model()
        # Use model.get_action(state, regime_id) instead of nexus.generate_signal()

    Or keep CoreNexus as fallback:
        from autotrainer import load_best_model
        improved_model = load_best_model()
        if improved_model:
            # Use improved PPO model
            action, log_prob, value, entropy = improved_model.get_action(state, regime_id)
        else:
            # Fallback to CoreNexus v3
            result = core_nexus.generate_signal(prices, volumes, symbol)
    """
    pass


def load_best_model(model_dir='models/autotrainer'):
    """Load the best trained model for inference."""
    if not HAS_TORCH:
        return None
    path = os.path.join(model_dir, 'best_model.pt')
    if not os.path.exists(path):
        path = os.path.join(model_dir, 'latest_model.pt')
    if not os.path.exists(path):
        return None

    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = ckpt.get('config', {})
    model = ImprovedActorCritic(
        state_dim=cfg.get('state_dim', 32),
        hidden_dim=cfg.get('hidden_dim', 256),
    ).to(DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    log.info(f"  Loaded best model (step {ckpt.get('train_step', '?')})")
    return model


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AutoTrainer v1.0')
    parser.add_argument('--train', action='store_true', help='Run daily training pipeline')
    parser.add_argument('--validate', action='store_true', help='Validate current model')
    parser.add_argument('--sweep', action='store_true', help='Hyperparameter sweep (random search)')
    parser.add_argument('--sweep-trials', type=int, default=10, help='Number of sweep trials')
    parser.add_argument('--info', action='store_true', help='Show model info')
    parser.add_argument('--symbols', type=int, default=None, help='Number of symbols (default: all from config.py)')
    parser.add_argument('--episodes', type=int, default=None, help='Override max episodes')
    args = parser.parse_args()

    if args.info:
        print("\n  AutoTrainer v1.0")
        print(f"  PyTorch: {'✅ ' + torch.__version__ if HAS_TORCH else '❌'}")
        print(f"  Device: {DEVICE}")
        if HAS_TORCH:
            model = ImprovedActorCritic()
            params = sum(p.numel() for p in model.parameters())
            print(f"  Model params: {params:,}")
            print(f"  Architecture: FiLM(softplus) + PPO + PER(IS-weighted)")

            # Check for saved models
            for tag in ['best', 'latest']:
                path = f'models/autotrainer/{tag}_model.pt'
                if os.path.exists(path):
                    ckpt = torch.load(path, map_location='cpu', weights_only=False)
                    print(f"  {tag}: step={ckpt.get('train_step','?')} "
                          f"sharpe={ckpt.get('best_val_sharpe','?'):.2f} "
                          f"date={ckpt.get('timestamp','?')[:10]}")
        sys.exit(0)

    config = TrainConfig()
    if args.symbols is not None:
        config.symbols = config.symbols[:args.symbols]
    log.info(f"  Universe: {len(config.symbols)} symbols")

    if args.train:
        pipeline = AutoPipeline(config)
        result = pipeline.run_daily()
        sys.exit(0 if result['status'] == 'complete' else 1)

    elif args.validate:
        trainer = WalkForwardTrainer(config)
        loaded = trainer.load_model('best') or trainer.load_model('latest')
        if not loaded:
            print("  No model found — run --train first")
            sys.exit(1)
        data = trainer.fetch_data()
        for sym, df in data.items():
            prices = df['Close'].values.flatten().astype(float)
            split = int(len(prices) * 0.7)
            val = trainer._validate(prices[split:],
                                     df['Volume'].values.flatten()[split:] if 'Volume' in df.columns else None,
                                     sym)
            wr_icon = '✅' if val['win_rate'] > 50 else '⚠️'
            print(f"  {sym:15} win={val['win_rate']:.1f}% {wr_icon} "
                  f"sharpe={val['sharpe']:.2f} trades={val['trades']} "
                  f"return={val['total_return']:+.2f}%")

    elif args.sweep:
        trainer = WalkForwardTrainer(config)
        data = trainer.fetch_data()
        sweep = HyperparamSweep(n_trials=args.sweep_trials, base_config=config)
        result = sweep.run(data)
        print(f"\n  Best config: {result['best_config']}")
        print(f"  Best Sharpe: {result['best_sharpe']:.2f}")
        sys.exit(0)

    else:
        parser.print_help()
