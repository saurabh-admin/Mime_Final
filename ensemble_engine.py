"""
╔══════════════════════════════════════════════════════════════════════╗
║  Ensemble Engine — 3-Model Ensemble with Disagreement Signal         ║
║                                                                      ║
║  Three A2C models, each trained with a different reward function:    ║
║    Model A: Momentum — trained to capture directional trends         ║
║    Model B: Mean Reversion — trained to buy oversold / sell bought   ║
║    Model C: Risk-Adjusted — trained to maximize Sharpe-like returns  ║
║                                                                      ║
║  Ensemble logic:                                                     ║
║    - All 3 agree → HIGH confidence (trade full size)                 ║
║    - 2/3 agree → MEDIUM confidence (trade reduced size)              ║
║    - All disagree → HOLD (uncertainty = don't trade)                 ║
║                                                                      ║
║  Network: 50-dim input (10 features × 5 days) → 256 → 128 → 3      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    HAS_TORCH = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    HAS_TORCH = False
    device = "cpu"

from features_v2 import OrthogonalFeatureExtractor, FEATURE_DIM, N_FEATURES

ACTION_MAP = {0: "BUY", 1: "SELL", 2: "HOLD"}


# ═══════════════════════════════════════════════════════════════
#  NETWORK — Temporal A2C (50-dim input)
# ═══════════════════════════════════════════════════════════════

if HAS_TORCH:
    class TemporalActorCritic(nn.Module):
        """
        Actor-Critic for 50-dim temporal features.
        Wider hidden layers to handle 5-day stacked input.
        """

        def __init__(self, state_dim: int = FEATURE_DIM, hidden_dim: int = 256, action_dim: int = 3):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.10),
            )
            self.actor = nn.Sequential(
                nn.Linear(hidden_dim // 2, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim),
            )
            self.critic = nn.Sequential(
                nn.Linear(hidden_dim // 2, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, state):
            h = self.shared(state)
            logits = self.actor(h)
            probs = F.softmax(logits, dim=-1)
            # NaN safety
            if torch.isnan(probs).any() or torch.isinf(probs).any():
                probs = torch.ones_like(probs) / probs.shape[-1]
            return probs, self.critic(h)


class EnsembleAgent:
    """
    Single A2C agent that can be trained with any reward function.
    Used as a building block for the 3-model ensemble.
    """

    def __init__(
        self,
        name: str = "agent",
        state_dim: int = FEATURE_DIM,
        lr: float = 3e-4,
        gamma: float = 0.99,
        entropy_coeff: float = 0.01,
        value_coeff: float = 0.5,
    ):
        self.name = name
        self.gamma = gamma
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.states, self.actions, self.rewards = [], [], []
        self.next_states, self.dones = [], []

        if HAS_TORCH:
            self.network = TemporalActorCritic(state_dim).to(device)
            self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        else:
            self.weights = np.random.randn(state_dim, 3) * 0.05
            self.value_weights = np.random.randn(state_dim) * 0.05
            self.lr = lr

    def get_probs(self, state: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return [P(BUY), P(SELL), P(HOLD)] and value estimate."""
        if HAS_TORCH:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                probs, value = self.network(state_t)
            return probs[0].cpu().numpy(), value.item()
        else:
            logits = state @ self.weights
            exp_l = np.exp(logits - np.max(logits))
            probs = exp_l / exp_l.sum()
            value = float(state @ self.value_weights)
            return probs, value

    def get_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """Sample action from policy (for training)."""
        probs, value = self.get_probs(state)
        action = np.random.choice(3, p=probs)
        return int(action), float(probs[action]), value

    def store(self, state, action, reward, next_state, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(float(done))

    def train_batch(self) -> dict:
        if len(self.states) < 8:
            return {"trained": False, "samples": 0}

        if HAS_TORCH:
            result = self._train_torch()
        else:
            result = self._train_numpy()

        self._clear()
        return result

    def _train_torch(self) -> dict:
        states = torch.FloatTensor(np.array(self.states)).to(device)
        actions = torch.LongTensor(self.actions).to(device)
        rewards = torch.FloatTensor(self.rewards).to(device)
        next_states = torch.FloatTensor(np.array(self.next_states)).to(device)
        dones = torch.FloatTensor(self.dones).to(device)

        probs, values = self.network(states)
        _, next_values = self.network(next_states)
        targets = rewards + self.gamma * next_values.squeeze() * (1 - dones)
        advantages = (targets - values.squeeze()).detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)
        policy_loss = -(log_probs * advantages).mean()
        value_loss = F.mse_loss(values.squeeze(), targets.detach())
        entropy = dist.entropy().mean()
        total_loss = policy_loss + self.value_coeff * value_loss - self.entropy_coeff * entropy

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
        self.optimizer.step()

        return {
            "trained": True, "samples": len(self.states),
            "loss": round(total_loss.item(), 4),
            "policy_loss": round(policy_loss.item(), 4),
            "value_loss": round(value_loss.item(), 4),
            "entropy": round(entropy.item(), 4),
        }

    def _train_numpy(self) -> dict:
        states = np.array(self.states)
        actions = np.array(self.actions)
        rewards = np.array(self.rewards)
        if np.std(rewards) > 0:
            rewards = (rewards - np.mean(rewards)) / (np.std(rewards) + 1e-8)
        for s, a, r in zip(states, actions, rewards):
            logits = s @ self.weights
            exp_l = np.exp(logits - np.max(logits))
            probs = exp_l / exp_l.sum()
            grad = -s.reshape(-1, 1) @ np.ones((1, 3)) * probs
            grad[:, a] += s
            self.weights += self.lr * r * grad
            self.value_weights += self.lr * r * s * 0.1
        return {"trained": True, "samples": len(self.states), "loss": 0.0, "entropy": 0.0}

    def _clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states.clear()
        self.dones.clear()

    def save(self, path: str):
        if HAS_TORCH:
            torch.save({"network": self.network.state_dict()}, path)
        else:
            np.savez(path, weights=self.weights, value_weights=self.value_weights)

    def load(self, path: str) -> bool:
        try:
            if HAS_TORCH and path.endswith(".pt"):
                ckpt = torch.load(path, map_location=device, weights_only=True)
                self.network.load_state_dict(ckpt["network"])
                return True
            elif path.endswith(".npz"):
                data = np.load(path)
                self.weights = data["weights"]
                self.value_weights = data["value_weights"]
                return True
        except Exception as e:
            print(f"  [{self.name}] Load failed: {e}")
        return False


# ═══════════════════════════════════════════════════════════════
#  ENSEMBLE ENGINE — 3 Models + Disagreement Logic
# ═══════════════════════════════════════════════════════════════

class EnsembleEngine:
    """
    3-model ensemble with disagreement-based confidence.

    Models:
        A (momentum): Trained with momentum reward
        B (mean_rev): Trained with mean-reversion reward
        C (risk_adj): Trained with risk-adjusted reward

    Decision Logic:
        3/3 agree on BUY → BUY with HIGH confidence
        2/3 agree on BUY → BUY with MEDIUM confidence
        3/3 agree on HOLD or all disagree → HOLD
        Similar logic for SELL (if mode allows)

    The disagreement itself IS information:
        Low disagreement → clear market signal → trade
        High disagreement → uncertain market → stay flat
    """

    VERSION = "1.0"
    MODEL_DIR = "models_ensemble"

    def __init__(self, state_dim: int = FEATURE_DIM, mode: str = "LONG_ONLY"):
        self.mode = mode
        self.feature_extractor = OrthogonalFeatureExtractor()

        # Three specialized agents
        self.agents = {
            "momentum": EnsembleAgent("momentum", state_dim, lr=3e-4),
            "mean_rev": EnsembleAgent("mean_rev", state_dim, lr=2e-4),
            "risk_adj": EnsembleAgent("risk_adj", state_dim, lr=3e-4),
        }

        # Try to load pre-trained models
        os.makedirs(self.MODEL_DIR, exist_ok=True)
        for name, agent in self.agents.items():
            path = os.path.join(self.MODEL_DIR, f"{name}.pt")
            if os.path.exists(path):
                agent.load(path)
                print(f"  ✅ Loaded {name} model from {path}")

        print(f"  EnsembleEngine v{self.VERSION} | mode={mode} | models={list(self.agents.keys())}")

    def generate_signal(
        self,
        features: np.ndarray,
        symbol: str = "",
    ) -> dict:
        """
        Generate ensemble signal from pre-extracted features.

        Args:
            features: 50-dim feature vector from OrthogonalFeatureExtractor
            symbol: Stock symbol

        Returns:
            dict with action, confidence, ensemble_detail, agreement metrics
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Get predictions from all 3 models
        predictions = {}
        for name, agent in self.agents.items():
            probs, value = agent.get_probs(features)
            action_idx = int(np.argmax(probs))
            predictions[name] = {
                "action": ACTION_MAP[action_idx],
                "action_idx": action_idx,
                "probs": {"P_buy": round(float(probs[0]), 4),
                          "P_sell": round(float(probs[1]), 4),
                          "P_hold": round(float(probs[2]), 4)},
                "confidence": round(float(probs[action_idx]), 4),
                "value": round(value, 4),
            }

        # ── Ensemble voting ──
        actions = [p["action"] for p in predictions.values()]
        buy_votes = actions.count("BUY")
        sell_votes = actions.count("SELL")
        hold_votes = actions.count("HOLD")

        # Average probabilities across models
        avg_p_buy = np.mean([p["probs"]["P_buy"] for p in predictions.values()])
        avg_p_sell = np.mean([p["probs"]["P_sell"] for p in predictions.values()])
        avg_p_hold = np.mean([p["probs"]["P_hold"] for p in predictions.values()])

        # Disagreement metric: std of buy probabilities across models
        buy_probs = [p["probs"]["P_buy"] for p in predictions.values()]
        disagreement = float(np.std(buy_probs))

        # ── Decision logic ──
        action = "HOLD"
        confidence = 0.0
        reason = ""

        if buy_votes == 3:
            action = "BUY"
            confidence = avg_p_buy * 1.15  # bonus for unanimous
            reason = f"UNANIMOUS BUY (3/3 models agree, avg P_buy={avg_p_buy:.3f})"
        elif buy_votes == 2 and avg_p_buy > 0.45:
            action = "BUY"
            confidence = avg_p_buy * 0.90  # slight discount for 2/3
            reason = f"MAJORITY BUY (2/3 models, avg P_buy={avg_p_buy:.3f})"
        elif sell_votes == 3 and self.mode != "LONG_ONLY":
            action = "SELL"
            confidence = avg_p_sell * 1.15
            reason = f"UNANIMOUS SELL (3/3, avg P_sell={avg_p_sell:.3f})"
        elif sell_votes == 2 and avg_p_sell > 0.45 and self.mode != "LONG_ONLY":
            action = "SELL"
            confidence = avg_p_sell * 0.90
            reason = f"MAJORITY SELL (2/3, avg P_sell={avg_p_sell:.3f})"
        elif sell_votes >= 2 and self.mode == "LONG_ONLY":
            action = "HOLD"
            confidence = 0.0
            reason = f"SELL blocked (LONG_ONLY mode, {sell_votes}/3 models say SELL)"
        elif disagreement > 0.20:
            action = "HOLD"
            confidence = 0.0
            reason = f"HIGH DISAGREEMENT (σ={disagreement:.3f}) — uncertain market"
        else:
            action = "HOLD"
            confidence = avg_p_hold
            reason = f"No consensus (BUY:{buy_votes} SELL:{sell_votes} HOLD:{hold_votes})"

        confidence = min(float(confidence), 0.95)

        # Severity classification
        if action in ("BUY", "SELL"):
            severity = "HIGH" if confidence > 0.65 else ("MEDIUM" if confidence > 0.50 else "LOW")
        else:
            severity = "NONE"

        return {
            "symbol": symbol,
            "action": action,
            "confidence": round(confidence, 4),
            "severity": severity,
            "reason": reason,
            "ensemble": {
                "buy_votes": buy_votes,
                "sell_votes": sell_votes,
                "hold_votes": hold_votes,
                "disagreement": round(disagreement, 4),
                "avg_probs": {
                    "P_buy": round(avg_p_buy, 4),
                    "P_sell": round(avg_p_sell, 4),
                    "P_hold": round(avg_p_hold, 4),
                },
            },
            "models": predictions,
            "mode": self.mode,
            "version": f"Ensemble v{self.VERSION}",
            "timestamp": timestamp,
        }

    def generate_signals_batch(
        self,
        features_dict: Dict[str, np.ndarray],
    ) -> List[dict]:
        """Generate signals for multiple symbols."""
        signals = []
        for symbol, features in features_dict.items():
            sig = self.generate_signal(features, symbol)
            signals.append(sig)

        # Sort by confidence (highest first)
        signals.sort(key=lambda x: x.get("confidence", 0), reverse=True)
        return signals

    def save_all(self):
        """Save all 3 models."""
        for name, agent in self.agents.items():
            path = os.path.join(self.MODEL_DIR, f"{name}.pt")
            agent.save(path)
        print(f"  ✅ All 3 ensemble models saved to {self.MODEL_DIR}/")

    def load_all(self) -> dict:
        """Load all 3 models. Returns status for each."""
        status = {}
        for name, agent in self.agents.items():
            path = os.path.join(self.MODEL_DIR, f"{name}.pt")
            status[name] = agent.load(path)
        return status


if __name__ == "__main__":
    print("=" * 60)
    print("  Ensemble Engine — Demo")
    print("=" * 60)

    engine = EnsembleEngine()

    # Generate random features for demo
    np.random.seed(42)
    features = np.random.rand(FEATURE_DIM)

    signal = engine.generate_signal(features, "HDFCBANK.NS")
    print(f"\n  Signal: {signal['action']} | Confidence: {signal['confidence']:.4f}")
    print(f"  Reason: {signal['reason']}")
    print(f"  Votes: BUY={signal['ensemble']['buy_votes']} "
          f"SELL={signal['ensemble']['sell_votes']} "
          f"HOLD={signal['ensemble']['hold_votes']}")
    print(f"  Disagreement: {signal['ensemble']['disagreement']:.4f}")

    for name, pred in signal["models"].items():
        print(f"    {name:12s}: {pred['action']:4s} "
              f"[B={pred['probs']['P_buy']:.3f} S={pred['probs']['P_sell']:.3f} H={pred['probs']['P_hold']:.3f}]")
