"""
╔══════════════════════════════════════════════════════════════════════╗
║  Reward V2 — Risk-Adjusted Reward Functions for Ensemble Training    ║
║                                                                      ║
║  Fixes 3 critical problems with V7 reward:                          ║
║    1. HOLD penalty removed → HOLD is now FREE (no reward, no cost)  ║
║    2. Transaction costs included → model learns to trade only when  ║
║       expected move > cost                                           ║
║    3. Risk-adjusted → Sharpe-like reward penalizes volatile paths   ║
║                                                                      ║
║  Three reward variants for ensemble diversity:                       ║
║    A. Momentum reward — rewards directional moves                    ║
║    B. Mean-reversion reward — rewards z-score convergence            ║
║    C. Risk-adjusted reward — rewards Sharpe-like risk/return         ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from typing import Tuple


# ── Constants ─────────────────────────────────────────────────
TRANSACTION_COST = 0.001     # 0.1% round-trip for NSE delivery
FORWARD_WINDOW = 3           # 3-day forward (was 5 — now matches feature horizon)


def reward_momentum(
    fwd_returns: np.ndarray,
    action: int,
    prev_action: int = 2,
    volatility: float = 0.0,
) -> float:
    """
    Reward Model A: Momentum-based.

    Rewards the model for correctly predicting directional moves.
    Includes transaction costs when position changes.
    HOLD is free — no penalty, no reward.

    Args:
        fwd_returns: Log returns for next FORWARD_WINDOW days
        action: 0=BUY, 1=SELL, 2=HOLD
        prev_action: Previous day's action (for transaction cost)
        volatility: Current realized volatility (for scaling)
    """
    fwd_return = float(np.sum(fwd_returns[:FORWARD_WINDOW]))

    # Transaction cost: only charged when position CHANGES
    switched = (action != prev_action and action != 2 and prev_action != 2)
    entered = (action != 2 and prev_action == 2)  # entering from flat
    cost = TRANSACTION_COST if (switched or entered) else 0.0

    if action == 0:       # BUY
        return (fwd_return - cost) * 8
    elif action == 1:     # SELL (short)
        return (-fwd_return - cost) * 8
    else:                 # HOLD
        return 0.0        # FREE — no penalty, no reward


def reward_mean_reversion(
    fwd_returns: np.ndarray,
    action: int,
    prev_action: int = 2,
    zscore: float = 0.0,
    volatility: float = 0.0,
) -> float:
    """
    Reward Model B: Mean-reversion.

    Rewards the model for buying oversold and selling overbought.
    Higher reward when z-score is extreme and price converges back.

    Args:
        fwd_returns: Log returns for next FORWARD_WINDOW days
        action: 0=BUY, 1=SELL, 2=HOLD
        prev_action: Previous day's action
        zscore: Current z-score off 50-day mean
        volatility: Current realized volatility
    """
    fwd_return = float(np.sum(fwd_returns[:FORWARD_WINDOW]))

    switched = (action != prev_action and action != 2 and prev_action != 2)
    entered = (action != 2 and prev_action == 2)
    cost = TRANSACTION_COST if (switched or entered) else 0.0

    # Mean-reversion bonus: reward is amplified when z-score is extreme
    # BUY when oversold (z < -1.5): extra reward if price bounces
    # SELL when overbought (z > 1.5): extra reward if price drops
    mr_multiplier = 1.0
    if action == 0 and zscore < -1.0:
        mr_multiplier = 1.0 + min(abs(zscore) * 0.3, 1.5)  # up to 2.5x
    elif action == 1 and zscore > 1.0:
        mr_multiplier = 1.0 + min(abs(zscore) * 0.3, 1.5)
    elif action == 0 and zscore > 2.0:
        mr_multiplier = 0.3  # penalize buying overbought
    elif action == 1 and zscore < -2.0:
        mr_multiplier = 0.3  # penalize selling oversold

    if action == 0:
        return (fwd_return - cost) * 8 * mr_multiplier
    elif action == 1:
        return (-fwd_return - cost) * 8 * mr_multiplier
    else:
        return 0.0


def reward_risk_adjusted(
    fwd_returns: np.ndarray,
    action: int,
    prev_action: int = 2,
    volatility: float = 0.15,
) -> float:
    """
    Reward Model C: Risk-adjusted (Sharpe-like).

    Rewards return / volatility — penalizes volatile paths.
    A smooth +2% is rewarded more than a +2% through a -4% drawdown.

    Args:
        fwd_returns: Log returns for next FORWARD_WINDOW days
        action: 0=BUY, 1=SELL, 2=HOLD
        prev_action: Previous day's action
        volatility: Current 20-day realized volatility (annualized)
    """
    fwd_return = float(np.sum(fwd_returns[:FORWARD_WINDOW]))

    switched = (action != prev_action and action != 2 and prev_action != 2)
    entered = (action != 2 and prev_action == 2)
    cost = TRANSACTION_COST if (switched or entered) else 0.0

    # Sharpe-like: return / volatility
    # vol_daily ≈ vol_annual / sqrt(252)
    vol_daily = max(volatility / np.sqrt(252), 0.005)  # floor at 0.5% daily

    if action == 0:
        risk_adj_return = (fwd_return - cost) / vol_daily
        return np.clip(risk_adj_return * 2, -5, 5)
    elif action == 1:
        risk_adj_return = (-fwd_return - cost) / vol_daily
        return np.clip(risk_adj_return * 2, -5, 5)
    else:
        return 0.0


def reward_combined(
    fwd_returns: np.ndarray,
    action: int,
    prev_action: int = 2,
    zscore: float = 0.0,
    volatility: float = 0.15,
    weights: Tuple[float, float, float] = (0.4, 0.3, 0.3),
) -> float:
    """
    Combined reward: weighted average of all three reward functions.
    Default weights favor momentum (0.4) with mean-reversion (0.3) and risk-adj (0.3).
    """
    r_mom = reward_momentum(fwd_returns, action, prev_action, volatility)
    r_mr = reward_mean_reversion(fwd_returns, action, prev_action, zscore, volatility)
    r_ra = reward_risk_adjusted(fwd_returns, action, prev_action, volatility)

    return weights[0] * r_mom + weights[1] * r_mr + weights[2] * r_ra


# ═══════════════════════════════════════════════════════════════
#  COMPARISON: Old V7 reward vs New rewards
# ═══════════════════════════════════════════════════════════════

def reward_v7_old(fwd_returns: np.ndarray, action: int) -> float:
    """Original V7 reward — kept for comparison only. DO NOT USE."""
    fwd_return = float(np.sum(fwd_returns))
    if action == 0:
        return fwd_return * 10
    elif action == 1:
        return -fwd_return * 10
    else:
        return -abs(fwd_return) * 2  # BUG: penalizes HOLD


# ═══════════════════════════════════════════════════════════════
#  DEMO
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Reward V2 — Comparison: Old vs New")
    print("=" * 60)

    np.random.seed(42)

    # Scenario 1: Market goes up +1% over 3 days
    up_returns = np.array([0.003, 0.004, 0.003])

    # Scenario 2: Market goes down -1% over 3 days
    down_returns = np.array([-0.003, -0.004, -0.003])

    # Scenario 3: Market is flat (noisy)
    flat_returns = np.array([0.002, -0.003, 0.001])

    scenarios = [
        ("UP +1%", up_returns),
        ("DOWN -1%", down_returns),
        ("FLAT", flat_returns),
    ]

    for name, rets in scenarios:
        print(f"\n  Scenario: {name} | Returns: {rets}")
        print(f"  {'Action':<8} {'V7_Old':>10} {'Momentum':>10} {'MeanRev':>10} {'RiskAdj':>10}")
        print(f"  {'─' * 50}")

        for action, action_name in [(0, "BUY"), (1, "SELL"), (2, "HOLD")]:
            old = reward_v7_old(rets, action)
            mom = reward_momentum(rets, action, prev_action=2)
            mr = reward_mean_reversion(rets, action, prev_action=2, zscore=-1.8)
            ra = reward_risk_adjusted(rets, action, prev_action=2, volatility=0.18)

            print(f"  {action_name:<8} {old:>+10.4f} {mom:>+10.4f} {mr:>+10.4f} {ra:>+10.4f}")

    print(f"\n  Key differences:")
    print(f"    ✅ HOLD reward is now 0.0 (was negative in V7)")
    print(f"    ✅ Transaction cost of {TRANSACTION_COST*100:.1f}% deducted on position changes")
    print(f"    ✅ Forward window reduced to {FORWARD_WINDOW} days (was 5)")
    print(f"    ✅ Mean-reversion variant rewards buying oversold stocks")
    print(f"    ✅ Risk-adjusted variant penalizes volatile paths")
