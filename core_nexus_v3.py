"""
╔══════════════════════════════════════════════════════════════╗
║  Core Nexus v4.0 — A2C-Primary Signal Pipeline              ║
║  Restructured based on engine isolation diagnostic:          ║
║    • A2C neural net = PRIMARY signal (tested +73% over 5Y)  ║
║    • Composite score = DEMOTED to metadata/info only         ║
║    • LONG-ONLY by default (shorts only in confirmed bear)    ║
║    • Trend + Mean Reversion = confirmation filters           ║
╚══════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from config import ALL_SYMBOLS, MIN_SIGNAL_CONFIDENCE
from quant_integration import QuantFeatureExtractor

# ── PyTorch with numpy fallback ──────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    HAS_TORCH = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    HAS_TORCH = False
    device = "cpu"

ACTION_MAP = {0: "BUY", 1: "SELL", 2: "HOLD"}

# ── Signal Pipeline Modes ────────────────────────────────────
MODE_LONG_ONLY = "LONG_ONLY"        # Default: only take BUY signals
MODE_LONG_SHORT = "LONG_SHORT"      # Allow shorts in confirmed bear markets
MODE_A2C_RAW = "A2C_RAW"            # Raw A2C output, no filters (for testing)


if HAS_TORCH:
    class ActorCritic(nn.Module):
        """Actor-Critic: Actor → action probs, Critic → V(s)."""
        def __init__(self, state_dim=32, hidden_dim=128, action_dim=3):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(state_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            )
            self.actor = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, action_dim))
            self.critic = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, state):
            h = self.shared(state)
            return F.softmax(self.actor(h), dim=-1), self.critic(h)


class A2CAgent:
    """
    Advantage Actor-Critic: A(s,a) = r + γ·V(s') - V(s).
    Falls back to numpy-based policy when PyTorch is unavailable.
    """

    def __init__(self, state_dim=32, lr=1e-4, gamma=0.99, entropy_coeff=0.01, value_coeff=0.5):
        self.gamma = gamma
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.states, self.actions, self.rewards, self.next_states, self.dones = [], [], [], [], []

        if HAS_TORCH:
            self.network = ActorCritic(state_dim).to(device)
            self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        else:
            self.weights = np.random.randn(state_dim, 3) * 0.1
            self.value_weights = np.random.randn(state_dim) * 0.1
            self.lr = lr

    def get_action(self, state: np.ndarray):
        if HAS_TORCH:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                probs, value = self.network(state_t)
            if torch.isnan(probs).any() or torch.isinf(probs).any():
                probs = torch.ones(1, 3) / 3.0
            dist = torch.distributions.Categorical(probs)
            action = dist.sample().item()
            return action, probs[0, action].item(), value.item()
        else:
            logits = state @ self.weights
            exp_l = np.exp(logits - np.max(logits))
            probs = exp_l / exp_l.sum()
            action = np.random.choice(3, p=probs)
            value = float(state @ self.value_weights)
            return action, float(probs[action]), value

    def get_probs(self, state: np.ndarray):
        """Return full probability distribution [P(BUY), P(SELL), P(HOLD)]."""
        if HAS_TORCH:
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                probs, value = self.network(state_t)
            if torch.isnan(probs).any() or torch.isinf(probs).any():
                probs = torch.ones(1, 3) / 3.0
            return probs[0].cpu().numpy(), value.item()
        else:
            logits = state @ self.weights
            exp_l = np.exp(logits - np.max(logits))
            probs = exp_l / exp_l.sum()
            value = float(state @ self.value_weights)
            return probs, value

    def store(self, state, action, reward, next_state, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)

    def train_batch(self) -> dict:
        if len(self.states) < 8:
            return {"loss": 0, "trained": False}
        if HAS_TORCH:
            return self._train_torch()
        else:
            return self._train_numpy()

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

        n = len(self.states)
        self._clear_buffer()
        return {"loss": round(total_loss.item(), 4), "policy_loss": round(policy_loss.item(), 4),
                "value_loss": round(value_loss.item(), 4), "entropy": round(entropy.item(), 4),
                "samples": n, "trained": True}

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
        n = len(self.states)
        self._clear_buffer()
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
                "entropy": 0.0, "samples": n, "trained": True}

    def _clear_buffer(self):
        self.states.clear(); self.actions.clear(); self.rewards.clear()
        self.next_states.clear(); self.dones.clear()

    def save(self, path="core_nexus_model.pt"):
        if HAS_TORCH:
            torch.save({"network": self.network.state_dict(), "optimizer": self.optimizer.state_dict()}, path)
        else:
            np.savez(path, weights=self.weights, value_weights=self.value_weights)

    def load(self, path="core_nexus_model.pt"):
        if HAS_TORCH and Path(path).exists():
            ckpt = torch.load(path, map_location=device, weights_only=True)
            self.network.load_state_dict(ckpt["network"])
            return True
        elif not HAS_TORCH and Path(path + ".npz").exists():
            data = np.load(path + ".npz")
            self.weights = data["weights"]
            self.value_weights = data["value_weights"]
            return True
        return False


class CoreNexusV3:
    """
    Core Nexus v4.0 — A2C-Primary Signal Pipeline.

    SIGNAL PRIORITY (based on engine isolation diagnostic):
      1. A2C Neural Net = PRIMARY signal (action + confidence)
      2. Trend = CONFIRMATION filter (UPTREND boosts, DOWNTREND penalizes)
      3. Mean Reversion = BONUS entry (z < -1.5 = oversold conviction boost)
      4. Composite Score = METADATA only (displayed, never used for decisions)

    MODES:
      LONG_ONLY (default) — only BUY signals; tested at +73% over 5Y
      LONG_SHORT — allow SELL in confirmed bear (20d returns < -10%)
      A2C_RAW — unfiltered A2C output (for testing)
    """

    VERSION = "4.0"

    TREND_CONFIRM_STRENGTH = 0.2
    MR_BONUS_ZSCORE = -1.5
    MR_BLOCK_ZSCORE = 2.5
    BEAR_MARKET_THRESHOLD = -0.10
    MIN_BUY_CONFIDENCE = 0.40

    def __init__(self, model_path="core_nexus_model.pt", mode=MODE_LONG_ONLY):
        self.feature_extractor = QuantFeatureExtractor()
        self.agent = A2CAgent(state_dim=32)
        self.model_path = model_path
        self.mode = mode
        self._retrain_count = 0
        loaded = self.agent.load(model_path)
        print(f"[CoreNexus v{self.VERSION}] device={device} | model={'loaded' if loaded else 'untrained'} | mode={mode}")

    def generate_signal(self, prices: np.ndarray, volumes: np.ndarray = None, symbol: str = "") -> dict:
        if len(prices) < 50:
            return {"symbol": symbol, "action": "HOLD", "confidence": 0, "score": 50,
                    "reason": "Insufficient data", "pipeline": f"CoreNexus v{self.VERSION}"}

        features = self.feature_extractor.extract_all(prices, volumes)
        fv = self.feature_extractor.to_feature_vector(features)

        # ── A2C probabilities (PRIMARY SIGNAL) ──
        probs, value = self.agent.get_probs(fv)
        p_buy, p_sell, p_hold = float(probs[0]), float(probs[1]), float(probs[2])
        a2c_action_idx = int(np.argmax(probs))
        a2c_action = ACTION_MAP[a2c_action_idx]
        a2c_confidence = float(probs[a2c_action_idx])

        # ── Quant context (confirmation only) ──
        trend = features.get("trend", {})
        trend_dir = trend.get("direction", "SIDEWAYS")
        trend_strength = trend.get("strength", 0)
        mr = features.get("mean_reversion", {})
        zscore = mr.get("zscore", 0)
        momentum = features.get("momentum", {})
        rsi = momentum.get("rsi", 50)
        vol = features.get("volatility", {})
        garch_vol = vol.get("garch_forecast", 0.25)
        comp_score = features.get("composite_score", {}).get("score", 50)
        daily_chg = (prices[-1] / prices[-2] - 1) * 100 if len(prices) > 1 else 0
        returns_20d = (prices[-1] / prices[-20] - 1) if len(prices) >= 20 else 0
        is_bear = returns_20d < self.BEAR_MARKET_THRESHOLD

        # ── Signal decision ──
        action = "HOLD"
        confidence = 0.0
        filters_applied = []
        conviction_boosts = []

        if self.mode == MODE_A2C_RAW:
            action = a2c_action
            confidence = a2c_confidence
            filters_applied.append("RAW_MODE")

        elif a2c_action == "BUY" and p_buy >= self.MIN_BUY_CONFIDENCE:
            action = "BUY"
            confidence = p_buy

            if trend_dir == "UPTREND" and trend_strength > self.TREND_CONFIRM_STRENGTH:
                confidence = min(0.95, confidence * 1.15)
                conviction_boosts.append(f"trend_confirm(+15%,str={trend_strength:.2f})")
            elif trend_dir == "DOWNTREND" and trend_strength > 0.5:
                confidence *= 0.75
                filters_applied.append(f"downtrend_penalty(-25%,str={trend_strength:.2f})")

            if zscore < self.MR_BONUS_ZSCORE:
                confidence = min(0.95, confidence * 1.10)
                conviction_boosts.append(f"mr_oversold(+10%,z={zscore:.2f})")
            elif zscore > self.MR_BLOCK_ZSCORE:
                confidence *= 0.70
                filters_applied.append(f"mr_overbought(-30%,z={zscore:.2f})")

            if rsi > 80:
                confidence *= 0.80
                filters_applied.append(f"rsi_extreme(-20%,rsi={rsi:.0f})")

        elif a2c_action == "SELL" and self.mode == MODE_LONG_SHORT and is_bear:
            action = "SELL"
            confidence = p_sell
            if trend_dir == "DOWNTREND":
                confidence = min(0.95, confidence * 1.10)
                conviction_boosts.append("bear_trend_confirm(+10%)")
            filters_applied.append(f"bear_market(20d_ret={returns_20d*100:.1f}%)")

        elif a2c_action == "SELL" and self.mode == MODE_LONG_ONLY:
            action = "HOLD"
            confidence = 0
            filters_applied.append(f"long_only_block(P_sell={p_sell:.2f})")

        else:
            action = "HOLD"
            confidence = p_hold
            if p_buy < self.MIN_BUY_CONFIDENCE:
                filters_applied.append(f"low_buy_prob({p_buy:.2f}<{self.MIN_BUY_CONFIDENCE})")

        if action in ("BUY", "SELL"):
            severity = "HIGH" if confidence > 0.70 else ("MEDIUM" if confidence > 0.55 else "LOW")
        else:
            severity = "NONE"

        return {
            "symbol": symbol, "action": action, "confidence": round(confidence, 4),
            "value_estimate": round(value, 4), "severity": severity,
            "score": round(comp_score, 1),
            "close": round(float(prices[-1]), 2), "daily_change": round(daily_chg, 2),
            "pipeline": f"CoreNexus v{self.VERSION}", "mode": self.mode,
            "a2c_probs": {"P_buy": round(p_buy, 4), "P_sell": round(p_sell, 4), "P_hold": round(p_hold, 4)},
            "confirmation": {
                "trend": trend_dir, "trend_strength": round(trend_strength, 3),
                "zscore": round(zscore, 3), "rsi": round(rsi, 1),
                "garch_vol": round(garch_vol, 4), "is_bear_market": is_bear,
                "returns_20d": round(returns_20d * 100, 2),
            },
            "filters_applied": filters_applied, "conviction_boosts": conviction_boosts,
            "quant_features": {
                "trend": trend_dir, "hurst": vol.get("hurst", 0.5),
                "rsi": rsi, "regime": features.get("regime", {}).get("state", "UNKNOWN"),
                "garch_vol": garch_vol, "zscore": zscore,
            },
            "feature_vector_nonzero": int(np.count_nonzero(fv)),
            "_feature_vector": fv,              # For A2C buffer — stored by DriftAwareCoreNexus
            "_action_idx": a2c_action_idx,      # For A2C buffer — the action index chosen
            "type": "A2C-Primary+Confirmation", "timestamp": datetime.now().isoformat(),
        }

    def generate_signals_batch(self, data_dict: dict) -> list:
        signals = []
        for symbol, df in data_dict.items():
            try:
                p = df["Close"].values
                v = df["Volume"].values if "Volume" in df.columns else None
                signals.append(self.generate_signal(p, v, symbol))
            except Exception as e:
                signals.append({"symbol": symbol, "action": "HOLD", "reason": str(e)})
        signals.sort(key=lambda x: x.get("confidence", 0), reverse=True)
        return signals

    def record_outcome(self, state, action, reward, next_state, done=False):
        self.agent.store(state, action, reward, next_state, done)

    def train(self) -> dict:
        result = self.agent.train_batch()
        if result.get("trained"):
            self.agent.save(self.model_path)
            self._retrain_count += 1
        return result


_core_nexus_v3_instance = None

def _get_core_nexus():
    global _core_nexus_v3_instance
    if _core_nexus_v3_instance is None:
        _core_nexus_v3_instance = CoreNexusV3()
    return _core_nexus_v3_instance

def generate_signals() -> list:
    """Backward-compatible wrapper."""
    try:
        import yfinance as yf
        data = yf.download(ALL_SYMBOLS[:10], period="6mo", group_by="ticker", auto_adjust=True, progress=False)
        data_dict = {}
        for sym in ALL_SYMBOLS[:10]:
            try:
                df = data[sym].dropna() if isinstance(data.columns, pd.MultiIndex) else data.dropna()
                if len(df) >= 50:
                    data_dict[sym] = df
            except Exception:
                pass
        return _get_core_nexus().generate_signals_batch(data_dict)
    except Exception as e:
        return [{"error": str(e)}]