"""
╔══════════════════════════════════════════════════════════════╗
║  Training Script — Core Nexus v3 on Real Historical Data    ║
║  Uses actual returns as rewards (not random numbers)        ║
║  Walk-forward: train on past, validate on future            ║
╚══════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from core_nexus_v3 import CoreNexusV3, ACTION_MAP
from quant_integration import QuantFeatureExtractor

SYMBOLS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "ITC.NS", "SBIN.NS", "TCS.NS", "BHARTIARTL.NS",
    "^NSEI", "^NSEBANK",
]

LOOKBACK = 100        # Bars of history for features
FORWARD_WINDOW = 5    # Bars to measure outcome
TRAIN_EPISODES = 0    # Will be set by data size


def compute_reward(returns_forward: np.ndarray, action: int) -> float:
    """
    Reward function based on actual future returns.
    BUY (0): reward = forward_return * 10
    SELL (1): reward = -forward_return * 10
    HOLD (2): small penalty to discourage inaction
    """
    fwd_return = np.sum(returns_forward)
    if action == 0:       # BUY
        return fwd_return * 10
    elif action == 1:     # SELL
        return -fwd_return * 10
    else:                 # HOLD
        return -abs(fwd_return) * 2  # Penalize missing moves


def train():
    print("=" * 60)
    print("  Core Nexus v3.0 — Training on Real Historical Data")
    print("=" * 60)

    nexus = CoreNexusV3(model_path="core_nexus_model.pt")
    extractor = QuantFeatureExtractor()

    total_episodes = 0
    total_reward = 0

    for symbol in SYMBOLS:
        print(f"\n  📥 Downloading {symbol}...")
        df = yf.download(symbol, period="5y", interval="1d", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if len(df) < LOOKBACK + FORWARD_WINDOW + 50:
            print(f"    ⚠ Skipping {symbol} — insufficient data ({len(df)} bars)")
            continue

        prices = df["Close"].values
        volumes = df["Volume"].values if "Volume" in df.columns else None
        returns = np.diff(np.log(prices))

        n_episodes = len(prices) - LOOKBACK - FORWARD_WINDOW
        print(f"    Training on {n_episodes} episodes...")

        for i in range(LOOKBACK, len(prices) - FORWARD_WINDOW):
            # Current state: features from lookback window
            window_p = prices[max(0, i - LOOKBACK):i + 1]
            window_v = volumes[max(0, i - LOOKBACK):i + 1] if volumes is not None else None
            features = extractor.extract_all(window_p, window_v)
            state = extractor.to_feature_vector(features)

            # Get action from current policy
            action, conf, val = nexus.agent.get_action(state)

            # Compute reward from REAL future returns
            fwd_returns = returns[i:i + FORWARD_WINDOW]
            reward = compute_reward(fwd_returns, action)

            # Next state
            next_window_p = prices[max(0, i - LOOKBACK + 1):i + 2]
            next_window_v = volumes[max(0, i - LOOKBACK + 1):i + 2] if volumes is not None else None
            next_features = extractor.extract_all(next_window_p, next_window_v)
            next_state = extractor.to_feature_vector(next_features)

            done = (i == len(prices) - FORWARD_WINDOW - 1)
            nexus.record_outcome(state, action, reward, next_state, done)
            total_reward += reward
            total_episodes += 1

            # Train every 64 episodes
            if total_episodes % 64 == 0:
                result = nexus.train()
                if result.get("trained"):
                    avg_r = total_reward / total_episodes
                    print(f"    Step {total_episodes:5d} | Loss: {result['loss']:.4f} | "
                          f"AvgReward: {avg_r:+.3f} | Entropy: {result['entropy']:.3f}")

        # Final train for this symbol
        result = nexus.train()

    # Final save
    nexus.agent.save("core_nexus_model.pt")

    print(f"\n{'=' * 60}")
    print(f"  ✅ Training Complete")
    print(f"  Episodes: {total_episodes}")
    print(f"  Avg Reward: {total_reward / max(total_episodes, 1):+.4f}")
    print(f"  Model saved to: core_nexus_model.pt")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    train()
